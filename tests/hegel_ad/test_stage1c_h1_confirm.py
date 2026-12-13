"""Pre-release tests. Only nominal fixtures, two Dev shifts and synthetic data."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from math import atan2, cos, pi, sin, sqrt
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from hegel_ad import bicycle2d, h1_confirm as h, h1_screen as dev
from hegel_ad.seeding import derive_seed, episode_seeds
from scripts.hegel_ad import run_stage1c_h1_confirm as cli


FIXTURE = episode_seeds("h1c-fixture", "nominal", 1)
WORKERS = 32


@pytest.fixture(scope="module", autouse=True)
def no_confirmation():
    check = bicycle2d._check_family

    def dev_only(coupling, confirmation):
        assert not confirmation and coupling not in bicycle2d.SEALED_CONFIRMATION_FAMILIES
        check(coupling, confirmation)

    with patch.object(bicycle2d, "_check_family", dev_only):
        yield


@pytest.mark.parametrize("options", [[], ["--release"],
                                     ["--release-confirmation", "--dry-run-manifest"]])
def test_cli_refuses_missing_abbreviated_or_conflicting_modes(options):
    with patch.object(h, "run_confirmation") as run, pytest.raises(SystemExit) as exc:
        cli.main([*options, "--output", "unused"])
    assert exc.value.code != 0
    run.assert_not_called()


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("mode", ["--dry-run-manifest", "--release-confirmation"])
def test_cli_rejects_occupied_output_before_any_run(tmp_path, mode, directory):
    path = tmp_path / "reserved"
    if directory:
        path.mkdir()
    else:
        path.write_text("preserve")
    with (patch.object(h, "run_confirmation") as run,
          patch.object(h, "dry_run_manifest") as dry,
          pytest.raises(FileExistsError)):
        cli.main([mode, "--output", str(path)])
    run.assert_not_called()
    dry.assert_not_called()
    assert path.is_dir() if directory else path.read_text() == "preserve"


def test_cli_reserves_first_and_cleans_up_failed_write(tmp_path):
    path = tmp_path / "subdir" / "output.json"

    def invalid_ledger(workers):
        assert path.is_file() and path.stat().st_size == 0
        return {"bad": float("nan")}

    with patch.object(h, "dry_run_manifest", invalid_ledger), pytest.raises(ValueError):
        cli.main(["--dry-run-manifest", "--output", str(path)])
    assert not path.exists()


def test_runner_and_worker_refuse_before_collection():
    with patch.object(h, "_prepare") as prepare, pytest.raises(PermissionError, match="--release"):
        h.run_confirmation()
    prepare.assert_not_called()
    with patch.object(bicycle2d, "Model") as model, pytest.raises(PermissionError, match="--release"):
        h._score_trial(h.Trial(h.SHIFT, "synthetic", 0))
    model.assert_not_called()
    with pytest.raises(PermissionError, match="--release"):
        h.paired_episode(FIXTURE, 8, SimpleNamespace(confirmation=True, coupling="synthetic"))


def test_seed_manifest_includes_all_clocks_and_dev_overlap(monkeypatch):
    audit = h.verify_stage1c_seeds()
    assert audit["episodes_by_split"] == {"h1c-cal": 15999, "h1c-nom-eval": 16000, "h1c-shift": 1024}
    assert audit["unique_episodes"] == 33023
    assert audit["unique_channel_seeds"] == 66046 and audit["onset_seeds"] == 1024
    assert audit["unique_seeds"] == 67070
    assert audit["dev_channel_seeds"] == 1758 and audit["dev_onset_seeds"] == 128
    assert audit["collisions"] == audit["dev_overlap"] == 0
    assert audit["manifest_sha256"] == "231777739c8f5a8a110130f0e86aaf295fefb6415a947e371218431906b2b293"
    # These are seed records only. Neither family is ever simulated.
    trials = h.design()[h.SHIFT]
    assert {(t.family, t.index) for t in trials} == {
        (f, i) for f in bicycle2d.SEALED_CONFIRMATION_FAMILIES for i in range(512)}
    for t in trials:
        assert t.onset_seed == derive_seed("h1c-shift-onset", t.family, t.index, "clock", "onset")
        assert t.onset == Random(t.onset_seed).choice((6, 8, 10, 12))

    def overlap(split, *key):
        if split == "h1c-shift-onset" and key[1] == 0 and key[0] == h.FAMILIES[0]:
            return derive_seed("h1-shift-onset", "delay", 0, "clock", "onset")
        return derive_seed(split, *key)

    monkeypatch.setattr(h, "derive_seed", overlap)
    with pytest.raises(RuntimeError, match="overlapping"):
        h.verify_stage1c_seeds()


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory):
    # Share the actual CLI rebuild with the parity and pool tests.
    path = tmp_path_factory.mktemp("stage1c") / "manifest.json"
    built = []
    rebuild = h.rebuild

    def capture(workers):
        heads, info = rebuild(workers)
        built.extend(heads)
        return heads, info

    with (patch.object(h, "rebuild", capture),
          patch.object(h, "_score_trial", side_effect=AssertionError("scoring in dry run"))):
        cli.main(["--dry-run-manifest", "--workers", str(WORKERS), "--output", str(path)])
    return json.loads(path.read_text()), tuple(built)


def test_dry_run_rebuilds_every_r4_hash_and_both_scales(dry_run):
    ledger, heads = dry_run
    assert ledger["mode"] == "dry-run-manifest" and ledger["confirmation_episodes_executed"] == 0
    assert "per_episode" not in ledger
    assert ledger["seed_audit"]["unique_seeds"] == 67070
    env, fit = ledger["environment"], ledger["ensemble"]
    assert (env["horizon"], env["control_dt"], len(env["actions"])) == (30, .2, 7)
    assert env["shield_regime"] == "s0_fixed" and env["carried_backup"] and not env["detector_takeover"]
    assert env["code_sha256"]["hegel_ad/bicycle2d.py"] == h.R4_SOURCES["bicycle2d"]
    assert fit["weight_hashes_matched"] == 5
    assert tuple(row["sha256"] for row in fit["heads"]) == h.WEIGHT_SHA256
    assert [row["sha256"] for row in dev.head_manifest(heads)] == list(h.WEIGHT_SHA256)
    np.testing.assert_allclose(fit["scale_phys"], h.SCALE_PHYS, atol=1e-12, rtol=0)
    np.testing.assert_allclose(fit["scale_ens"], h.SCALE_ENS, atol=1e-12, rtol=0)
    assert (fit["train_episodes"], fit["scale_episodes"]) == (120, 32)
    assert fit["parameters"]["per_head"] == [6217] * 5
    assert fit["parameters"]["total_after_calibration"] == 31107
    assert ledger["setup_s"] >= fit["rebuild_s"] >= fit["training_s"] > 0
    assert ledger["preregistration"]["pins_match"] == (ledger["preregistration"]["matches"] == 5)


def test_custody_document_discrepancy_blocks_release_before_rebuild():
    # Exercise both transcriptions in memory, even after the erratum lands.
    doc = next(Path("docs/hegel_autopilot_v2").glob("06_r4_*.md")).read_text(encoding="utf-8")
    corrected = doc.replace(h.PUBLISHED_SHA256[4], h.WEIGHT_SHA256[4])
    original = corrected.replace(h.WEIGHT_SHA256[4], h.PUBLISHED_SHA256[4])
    with patch.object(Path, "read_text", return_value=original):
        audit = h.preregistration_audit()
        assert audit["matches"] == 4 and not audit["pins_match"]
        with pytest.raises(RuntimeError, match="release blocked"):
            h._check_release_pins(audit)
    with patch.object(Path, "read_text", return_value=corrected):
        assert h.preregistration_audit()["pins_match"]
    drift = original.replace(h.WEIGHT_SHA256[0], "0" * 64)
    with patch.object(Path, "read_text", return_value=drift), pytest.raises(RuntimeError, match="hash"):
        h.preregistration_audit()


def test_pins_reject_any_actual_drift(dry_run):
    _, heads = dry_run
    with pytest.raises(RuntimeError, match="SHA-256"):
        h._check_heads(heads[::-1])
    for i in range(2):
        scales = [list(h.SCALE_PHYS), list(h.SCALE_ENS)]
        scales[i][0] += 1.01e-12
        with pytest.raises(RuntimeError, match="scale"):
            h._check_scales(*scales)
    with patch.object(bicycle2d, "HORIZON", 31), pytest.raises(RuntimeError, match="environment"):
        h.verify_environment()


def _naive_star(values, scales):
    offsets = []
    result = []
    for t, forecasts in enumerate(values):
        mean = np.mean(forecasts, axis=0)
        mean[2] = atan2(sum(map(sin, forecasts[:, 2])), sum(map(cos, forecasts[:, 2])))
        delta = forecasts - mean
        delta[:, 2] = [atan2(sin(v), cos(v)) for v in delta[:, 2]]
        offsets.append(delta / scales)
        lengths = (1,) if t < 3 else (1, 4) if t < 15 else (1, 4, 16)
        result.append(max(sqrt(sum(sum(b[m, j] for b in offsets[-w:]) ** 2
                                   for m in range(5)) / (5 * w))
                          for w in lengths for j in range(9)))
    return result


def test_star_circular_mean_and_complete_windows():
    values = np.random.default_rng(42).normal(size=(30, 5, 9)) * .01
    values[:, :, 2] = [pi - .02, pi, -pi + .01, -pi + .02, pi - .01]
    means, offsets = h.ensemble_moments(values)
    assert np.allclose(abs(means[:, 2]), pi) and np.max(abs(offsets[:, :, 2])) < .021
    np.testing.assert_allclose(h.disagreement_star(offsets, h.SCALE_ENS),
                               _naive_star(values, h.SCALE_ENS), rtol=0, atol=1e-12)
    constant = np.zeros_like(values)
    constant[:, :, 0] = [-1., -1., 0., 1., 1.]
    expected = sqrt(.8) * np.repeat([1., 2., 4.], [3, 12, 15])
    np.testing.assert_allclose(h.disagreement_star(constant, np.ones(9)), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("family,onset", [("nominal", None), ("low_mu_box", 8), ("delay", 10)])
def test_batched_predictions_and_scores_equal_r4_stepwise(dry_run, family, onset):
    _, heads = dry_run
    trace = dev.run_onset_episode(*FIXTURE, family, onset).trace
    assert len(trace) == 30
    history, expected = (), []
    for step in trace:
        expected.append(dev.predictions(heads, step.packet, step.action, history))
        history = (*history[-1:], step.action)
    with patch.object(h, "_batched_head", wraps=h._batched_head) as calls:
        values = h.batched_predictions(trace, heads)
    assert calls.call_count == 5
    assert all(c.args[1].shape == (30, 22) and c.args[1].dtype == torch.float64
               for c in calls.call_args_list)
    np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0)
    ticks = h.score_trace(trace, heads)
    online = h.OnlineMonitor(heads)
    history = ()
    for step in trace:
        online.decide(step.packet, step.action, history)
        online.observe(step.arrived)
        history = (*history[-1:], step.action)
    for d in h.DETECTORS:
        np.testing.assert_allclose(online.raw_scores[d], [t.raw_scores[d] for t in ticks],
                                   atol=1e-12, rtol=0)
        assert abs(online.maxima[d] - ticks[-1].scores[d]) <= 1e-12
    reference = dev.score_trace(trace, heads, h.SCALE_PHYS, h.SCALE_ENS)
    for d in dev.DETECTORS:
        np.testing.assert_allclose([t.scores[d] for t in ticks], [t.scores[d] for t in reference],
                                   atol=1e-12, rtol=0)
    np.testing.assert_allclose([t.raw_scores[h.D] for t in ticks], [t.disagreement for t in reference],
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose([t.raw_scores[h.D_STAR] for t in ticks],
                               _naive_star(expected, h.SCALE_ENS), atol=1e-12, rtol=0)
    for d in h.DETECTORS:
        np.testing.assert_array_equal(np.maximum.accumulate([t.raw_scores[d] for t in ticks]),
                                      [t.scores[d] for t in ticks])


def test_star_is_bit_identical_before_mutated_arrival(dry_run):
    _, heads = dry_run
    trace = dev.run_onset_episode(*FIXTURE).trace
    original = h.score_trace(trace, heads)
    for t in (0, 3, 15, 29):
        edited = replace(trace[t], arrived=replace(trace[t].arrived, y=500.))
        after = h.score_trace((*trace[:t], edited), heads)[-1]
        assert (after.decision_t, after.arrival_t) == (t, t + 1)
        assert after.raw_scores[h.D_STAR].hex() == original[t].raw_scores[h.D_STAR].hex()
        assert after.scores[h.D_STAR] == original[t].scores[h.D_STAR]
        assert after.raw_scores[h.S] > original[t].raw_scores[h.S]


@pytest.mark.parametrize("paired", [False, True])
def test_star_issued_before_every_environment_step(dry_run, monkeypatch, paired):
    _, heads = dry_run
    events = []
    issue, step = h.OnlineMonitor._issue, bicycle2d.Environment.step

    def watch_issue(self, detector, t, score):
        issue(self, detector, t, score)
        if detector == h.D_STAR:
            assert self.decision_t[-1] == t
            assert len(self.raw_scores[detector]) == t + 1
            assert self.raw_scores[detector][t] == score
            events.append(("issue", t))

    def watch_step(self, action):
        events.append(("step", self.t))
        return step(self, action)

    monkeypatch.setattr(h.OnlineMonitor, "_issue", watch_issue)
    monkeypatch.setattr(bicycle2d.Environment, "step", watch_step)
    monkeypatch.setattr(h, "score_trace", lambda *a, **kw: pytest.fail("retrospective scoring"))
    if paired:
        monitor = h.OnlineMonitor(heads)
        trace, _, evidence = h.paired_episode(
            FIXTURE, 8, bicycle2d.DEV_REGIMES["low_mu_box"], monitor=monitor)
        ticks, shadow_ticks = len(trace), evidence["shadow_final_t"]
    else:
        monkeypatch.setattr(h, "_WORKER_HEADS", heads)
        row = h._score_trial(h.Trial("h1c-fixture", "nominal", 1),
                             thresholds=dict.fromkeys(h.DETECTORS, 0.))
        ticks, shadow_ticks = row["ticks"], 0
        for d, record in row["detectors"].items():
            assert record == dict(false_alarm=True, tau=0 if d == h.D_STAR else 1)
    assert ticks == 30
    expected = []
    for t in range(ticks):
        expected.extend([("issue", t), ("step", t)])
        if t < shadow_ticks:
            expected.append(("step", t))
    assert events == expected


def test_nominal_pool_collects_and_scores_1000_unique_fixtures(dry_run, record_property):
    """Time the actual worker path with a separate nominal-only fixture key."""
    _, heads = dry_run
    states = tuple(head.state_dict() for head in heads)
    trials = [h.Trial("h1c-benchmark-nominal", "nominal", i) for i in range(1000)]
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=h._init_worker,
                             initargs=(states,)) as pool:
        rows, timing = h._score_split(pool, trials)
    assert [r["index"] for r in rows] == list(range(1000))
    assert len({r["seeds"] for r in rows}) == 1000
    assert all(r["family"] == "nominal" and r["ticks"] == 30 for r in rows)
    assert all(v > 0 for v in timing.values())
    for name, seconds in timing.items():
        record_property(name, seconds)
    print(f"1000 nominal episodes, {WORKERS} workers, {timing}")
    trace = dev.run_onset_episode(*trials[0].seeds).trace
    assert rows[0]["maxima"] == h.score_trace(trace, heads)[-1].scores


@pytest.mark.parametrize("family", ["nominal", "low_mu_box"])
def test_paired_prefix_frozen_action_and_shadow_excitation(family):
    nominal = dev.run_onset_episode(*FIXTURE).trace
    trace, failed, evidence = h.paired_episode(FIXTURE, 8, bicycle2d.DEV_REGIMES[family])
    assert trace[:8] == nominal[:8] and trace[8].action == nominal[8].action
    assert evidence["prefix_sha256"] == evidence["nominal_prefix_sha256"]
    assert evidence["prefix_matched"]
    assert evidence["exposed_to_onset"] and not evidence["pre_onset_terminal"]
    assert evidence["paired_arrivals"] == evidence["shadow_final_t"] - 8
    diffs = np.asarray(evidence["shadow_abs_diff"])
    assert diffs.shape[1] == 9 and evidence["max_abs_diff"] == diffs.max()
    np.testing.assert_array_equal(evidence["max_abs_diff_by_channel"], diffs.max(axis=0))
    assert evidence["physical_excitation"] == (family == "low_mu_box")
    if family == "low_mu_box":
        original = dev.run_onset_episode(*FIXTURE, family, 8)
        assert (trace, failed) == (original.trace, original.terminal_failure)
        # On these tapes the same-command shadow ends first. Keep every
        # remaining Dev transition while measuring only actual paired arrivals.
        assert evidence["shadow_terminal_failure"] and evidence["shadow_final_t"] < len(trace)
        assert evidence["max_abs_diff_first5"] > 1e-10
    else:
        assert evidence["shadow_final_t"] == len(trace)
        assert trace == nominal and evidence["max_abs_diff"] == 0.


def test_matched_step_one_contact_before_onset_is_an_assigned_miss(dry_run, monkeypatch):
    _, heads = dry_run
    step = bicycle2d.Environment.step

    def contact(self, action):
        packet = step(self, action)
        self._contact = True
        return packet

    monkeypatch.setattr(bicycle2d.Environment, "step", contact)
    q = dict.fromkeys(h.DETECTORS, 0.)
    monitor = h.OnlineMonitor(heads, thresholds=q)
    trace, failed, evidence = h.paired_episode(
        FIXTURE, 8, bicycle2d.DEV_REGIMES["low_mu_box"], monitor=monitor)
    assert failed and evidence["failures"]["contact"] and evidence["shadow_terminal_failure"]
    assert len(trace) == evidence["shadow_final_t"] == 1
    assert evidence["prefix_matched"] and evidence["pre_onset_terminal"]
    assert evidence["prefix_sha256"] == evidence["nominal_prefix_sha256"]
    assert not evidence["exposed_to_onset"] and evidence["onset_action"] is None
    assert evidence["paired_arrivals"] == 0 and not evidence["physical_excitation"]
    row = dict(evidence, t_onset=8, ticks=1, terminal_failure=failed, decision_t=monitor.decision_t,
               arrival_t=monitor.arrival_t, raw_scores=monitor.raw_scores,
               first_alarm_t=monitor.first_alarm_t)
    # Even an early D★ crossing at decision zero cannot avert censoring.
    h.record_shift(row, q)
    assert row["detectors"][h.D_STAR]["tau"] == 0
    for alarm in row["detectors"].values():
        assert alarm["censored"] and not alarm["hit5"] and not alarm["hit_any"]
        assert alarm["restricted_detection_delay"] == 6
    row["first_alarm_t"][h.D_STAR] = 1
    with pytest.raises(RuntimeError, match="first alarm"):
        h.record_shift(row, q)


@pytest.mark.parametrize("difference", ["arrival", "cause", "duration"])
def test_divergent_truncated_prefix_is_fatal(monkeypatch, difference):
    step = bicycle2d.Environment.step
    plants = []

    def mismatch(self, action):
        packet = step(self, action)
        plants.append(self)
        self._contact = True
        if len(plants) == 2:
            if difference == "arrival":
                return replace(packet, y=packet.y + .01)
            self._contact = False
            self._outside = difference == "cause"
        return packet

    monkeypatch.setattr(bicycle2d.Environment, "step", mismatch)
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        h.paired_episode(FIXTURE, 8, bicycle2d.DEV_REGIMES["low_mu_box"])


def test_prefix_mismatch_on_the_onset_command_is_fatal(monkeypatch):
    select = h.nominal_step
    calls = 0

    def perturb(packet, *args, **kwargs):
        nonlocal calls
        action, backup = select(packet, *args, **kwargs)
        if packet.t == 8:
            calls += 1
            if calls == 2:
                action = replace(action, accel_mps2=action.accel_mps2 + .01)
        return action, backup

    monkeypatch.setattr(h, "nominal_step", perturb)
    with pytest.raises(RuntimeError, match="prefix mismatch at decision 8"):
        h.paired_episode(FIXTURE, 8, bicycle2d.Model())


def test_rank_strict_exceedance_sensitivity_and_paired_far():
    arrays = [{d: i + j for j, d in enumerate(h.DETECTORS)} for i in range(15999, 0, -1)]
    q = h.calibrate(arrays)
    assert q == {d: 15520 + j for j, d in enumerate(h.DETECTORS)}
    with pytest.raises(ValueError):
        h.calibrate(arrays[1:])
    counts = {h.P: 800, h.S: 640, h.D_STAR: 740, h.D: 16000}
    rows = [{"maxima": {d: q[d] + (i < counts[d]) for d in h.DETECTORS}} for i in range(16000)]
    summary = h.nominal_summary(rows, q)
    assert summary["false_alarms"] == counts and summary["far_gate_passed"]
    assert set(summary["primary"]) == set(h.PRIMARY)
    assert summary["sensitivity"][h.D]["ci95"] == pytest.approx((.025 ** (1 / 16000), 1.))
    pairs = summary["paired_far_differences"]
    assert len(pairs) == 6
    ps = next(r for r in pairs if (r["a"], r["b"]) == (h.P, h.S))
    assert (ps["w"], ps["l"], ps["difference"]) == (160, 0, .01)
    assert ps["ci95"] == pytest.approx((h.cp_lower(160, 16000, .0125)
                                        - h.cp_upper(0, 16000, .0125),
                                        h.cp_upper(160, 16000, .0125)))


def test_nominal_readback_from_saved_first_alarm_flags_and_ticks(dry_run, monkeypatch):
    _, heads = dry_run
    monkeypatch.setattr(h, "_WORKER_HEADS", heads)
    trials = [h.Trial("h1c-fixture", "nominal", i) for i in range(6)]
    monkeypatch.setattr(h, "N_NOM_EVAL", len(trials))
    # A tie at the reference maximum is never a strict exceedance.
    q = h._score_trial(trials[0])["maxima"]
    rows = json.loads(json.dumps([h._score_trial(t, thresholds=q) for t in trials]))
    summary = h.nominal_summary(rows, q)
    for trial, row in zip(trials, rows, strict=True):
        ticks = h.score_trace(dev.run_onset_episode(*trial.seeds).trace, heads)
        for d, alarm in row["detectors"].items():
            tau = next((t.decision_t if d == h.D_STAR else t.arrival_t
                        for t in ticks if t.raw_scores[d] > q[d]), None)
            assert alarm == dict(false_alarm=tau is not None, tau=tau)
    assert all(not a["false_alarm"] for a in rows[0]["detectors"].values())
    n = len(rows)
    flags = {d: {i for i, row in enumerate(rows) if row["detectors"][d]["false_alarm"]}
             for d in h.DETECTORS}
    for d, stat in (summary["primary"] | summary["sensitivity"]).items():
        k = len(flags[d])
        assert stat["count"] == k and stat["far"] == k / n
        assert stat["ci95"] == (h.cp_lower(k, n, .025), h.cp_upper(k, n, .025))
    for pair in summary["paired_far_differences"]:
        a, b = flags[pair["a"]], flags[pair["b"]]
        w, l = len(a - b), len(b - a)
        assert (pair["w"], pair["l"]) == (w, l)
        assert pair["ci95"] == (h.cp_lower(w, n, .0125) - h.cp_upper(l, n, .0125),
                               h.cp_upper(w, n, .0125) - h.cp_lower(l, n, .0125))


@pytest.mark.parametrize("counts,expected", [
    ((800, 640, 750), True), ((801, 643, 750), False), ((800, 639, 750), False),
    ((700, 700, 800), True), ((700, 700, 801), False), ((0, 0, 0), True),
])
def test_primary_far_gate(counts, expected):
    assert h.far_gate(dict(zip(h.PRIMARY, counts)) | {h.D: 16000}) is expected


def test_exact_cp_endpoints_and_stratified_bound():
    a = .0125
    assert h.cp_lower(0, 512, a) == 0 and h.cp_upper(512, 512, a) == 1
    assert abs(h.cp_lower(512, 512, a) - a ** (1 / 512)) <= 1e-12
    assert abs(h.cp_upper(0, 512, a) - (1 - a ** (1 / 512))) <= 1e-12
    # For one success in two trials, P(X>=1) = 1-(1-p)^2 and P(X<=1) = 1-p^2.
    assert abs(h.cp_lower(1, 2, a) - (1 - sqrt(1 - a))) <= 1e-12
    assert abs(h.cp_upper(1, 2, a) - sqrt(1 - a)) <= 1e-12
    assert abs(h.stratified_cp_lcb([(0, 0, 512)] * 2) - (a ** (1 / 512) - 1)) <= 1e-12
    hand = ((sqrt(a) - (1 - sqrt(a))) + (1 - sqrt(1 - a) - sqrt(1 - a))) / 2
    assert abs(h.stratified_cp_lcb([(2, 0, 2), (1, 1, 2)]) - hand) <= 1e-12
    with pytest.raises(ValueError):
        h.stratified_cp_lcb([(2, 1, 2)])


@pytest.mark.parametrize("far,pss,sss,ps,primary,ni", [
    (801, .1, .1, .1, False, False), (800, 0., .1, .1, False, False),
    (800, .1, 0., .1, False, False), (800, .1, .1, -.03, True, False),
    (800, .1, .1, -.029999, True, True),
])
def test_conjunctive_primary_and_strict_gated_ni(far, pss, sss, ps, primary, ni):
    result = h.decision_flags(dict.fromkeys(h.PRIMARY, far), pss, sss, ps)
    assert result == dict(far_gate_passed=far <= 800, h1c_primary_passed=primary,
                          h1c_ni_tested=primary, h1c_ni_passed=ni)


def _synthetic_row():
    return dict(t_onset=8, ticks=30, terminal_failure=False, prefix_matched=True,
                pre_onset_terminal=False, exposed_to_onset=True,
                physical_excitation=False, max_abs_diff=0., decision_t=list(range(30)),
                arrival_t=list(range(1, 31)), raw_scores={d: [1.] * 30 for d in h.DETECTORS})


def test_first_alarm_distinct_clocks_terminal_censoring_and_pre_onset_stratum():
    row = _synthetic_row()
    q = dict.fromkeys(h.DETECTORS, 1.)
    h.record_shift(row, q)
    assert row["pre_onset_low_spread"] and all(r["tau"] is None for r in row["detectors"].values())
    for d in h.DETECTORS:
        row["raw_scores"][d][9] = 2.
    row["raw_scores"][h.P][7] = 2.  # early alarm at arrival 8 overrides later detection
    h.record_shift(row, q)
    assert row["pre_onset_low_spread"]
    alarms = row["detectors"]
    assert alarms[h.P]["pre_onset_fa"] and alarms[h.P]["restricted_detection_delay"] == 6
    assert alarms[h.P]["detection_delay"] is None
    assert alarms[h.D_STAR]["tau"] == 9 and alarms[h.D_STAR]["detection_delay"] == 1
    for d in (h.S, h.D):
        assert alarms[d]["tau"] == 10 and alarms[d]["detection_delay"] == 2
    row["raw_scores"][h.D_STAR][8] = 2.
    h.record_shift(row, q)
    assert not row["pre_onset_low_spread"] and not row["detectors"][h.D_STAR]["hit5"]
    row["raw_scores"][h.D_STAR][0] = 2.
    h.record_shift(row, q)
    assert row["detectors"][h.D_STAR]["tau"] == 0
    assert h.classify(13, 8, 14, True)["hit5"]
    assert not h.classify(14, 8, 30, False)["hit5"]
    for tau in (None, 13):
        alarm = h.classify(tau, 8, 13, True)
        assert alarm["censored"] and not alarm["hit5"] and alarm["restricted_detection_delay"] == 6


def test_synthetic_all_assigned_strata_and_readback(monkeypatch):
    monkeypatch.setattr(h, "FAMILIES", ("synthetic_a", "synthetic_b"))
    rows = []
    for j, family in enumerate(h.FAMILIES):
        for i in range(512):
            row = dict(_synthetic_row(), family=family, index=i)
            if i < 256 + j * 128:
                row["raw_scores"][h.P][8] = row["raw_scores"][h.S][8] = 2.
            if i >= 500:
                row["raw_scores"][h.D_STAR][9] = 2.
            if i == 499:
                row.update(terminal_failure=True, ticks=1, pre_onset_terminal=True,
                           exposed_to_onset=False, decision_t=[0], arrival_t=[1],
                           raw_scores={d: [1.] for d in h.DETECTORS})
            rows.append(row)
    restored = json.loads(json.dumps(rows, allow_nan=False))
    for row in restored:
        h.record_shift(row, dict.fromkeys(h.DETECTORS, 1.))
    counts = dict.fromkeys(h.PRIMARY, 500)
    summary = h.shifted_summary(restored, counts)
    assert all(summary["verdict"].values())
    overall = summary["overall"]
    assert overall["n"] == overall["matched_prefixes"] == 1024
    assert overall["pre_onset_terminal"] == 2 and overall["exposed_to_onset"] == 1022
    assert overall["terminal_failures"] == 2 and overall["physical_excitation"] == 0
    assert summary["pre_onset_low_spread"]["overall"]["n"] == 1024
    assert overall["detectors"][h.P]["censored"] == 2
    assert overall["detectors"][h.P]["mean_restricted_detection_delay"] == (640 + 384 * 6) / 1024
    pair = summary["comparisons"]["P_minus_D_star"]
    assert pair["heterogeneity_gap"] == .25
    assert pair["by_family"]["synthetic_a"]["w"] == 256
    assert pair["by_family"]["synthetic_b"]["l"] == 12
    assert pair["lcb"] == h.stratified_cp_lcb([(256, 12, 512), (384, 12, 512)])
    blocked = h.shifted_summary(restored, dict.fromkeys(h.PRIMARY, 801))
    assert not any(blocked["verdict"].values())
    assert blocked["comparisons"]["P_minus_S"]["lcb"] is None
    with pytest.raises(RuntimeError, match="incomplete"):
        h.shifted_summary(restored[:-1], counts)
