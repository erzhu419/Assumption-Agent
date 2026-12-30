"""Protocol checks using independent oracles for scoring and release times."""

import gzip
import json
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# The standalone pytest entry point does not put the repository on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from hegel_v2 import contracts, imm_a3, real_replays as real
    from hegel_v2 import phase2_adaptive_silent as path_c
    from hegel_v2 import phase2_path_a_diagnosis as diagnosis
    from hegel_v2 import phase2_path_a_economics as econ
    from hegel_v2 import phase2_path_a_real as replay
    from hegel_v2.controllers import retro_adj
    from hegel_v2.env import Environment
    from hegel_v2.ledger import OneSidedGroupLedger, verify_interval_invariant
finally:
    sys.path.pop(0)


def test_split_sizes_and_no_seed_reuse():
    new = (diagnosis.DEV_A1, diagnosis.EVAL_A1, replay.STREAM_TRAIN,
           replay.STREAM_DEV, replay.STREAM_EVAL, econ.ECON_BUNDLES)
    bounds = ((50000, 50032), (51000, 51128), (51900, 51916),
              (51916, 51932), (52000, 52064), (53000, 53256))
    for ids, limits in zip(new, bounds, strict=True):
        assert tuple(ids) == tuple(range(*limits))
    splits = (contracts.DEV_BUNDLES, contracts.EVAL_BUNDLES, *path_c.SPLITS.values(), *new)
    assert all(set(a).isdisjoint(b) for a, b in combinations(splits, 2))
    assert all(set(ids).isdisjoint(range(19000, 40256)) for ids in new)


def _engine(mode="marginal"):
    return diagnosis.DecoupledA8(mode=mode, tau_m=.3, alarm_threshold=.4, dev_pool=()).engine


def test_marginal_alert_cannot_override_joint_evidence(monkeypatch):
    engine = _engine()
    # Both marginal odds exceed .3, but no joint changed class has 80% mass.
    masses = np.array([.4, .25, .25, .1])
    monkeypatch.setattr(engine, "_finish_alarm", lambda: masses)
    engine.odds = max(masses[1:]) / masses[0]
    assert engine._diagnose() == ("BOTH", frozenset())
    assert engine.alarm_raw == "UNKNOWN"
    # Even 100% conditional mass cannot override the strict joint odds cutoff.
    masses[:] = (.75, .25, 0., 0.)
    engine.odds = masses[1]/masses[0]
    assert engine._diagnose() == ("H", frozenset())
    assert engine.alarm_raw == "NONE"


def test_clean_evidence_gate_and_strict_sse_margin():
    engine = _engine()
    prior = engine.state
    atoms = engine.model.targets(1., 0.)
    clean = SimpleNamespace(atoms=atoms, audit=atoms[1])
    pending = SimpleNamespace(atoms=atoms, audit=None)
    quiet = SimpleNamespace(atoms=atoms, audit=atoms[0])
    n, candidate, unchanged, _ = engine._validate("H", [clean, pending], 1)
    assert n == 1 and candidate < unchanged
    assert not engine._passes(n, candidate, unchanged)
    assert engine._passes(*engine._validate("H", [clean, clean, pending], 1)[:3])
    assert not engine._passes(*engine._validate("H", [clean, clean, quiet, quiet], 1)[:3])
    assert not engine._passes(2, 1. - 1e-9, 1.)
    assert engine._passes(2, 1. - 2e-9, 1.)

    # Only standards and released (audit, ordinary) pairs witness the sensor.
    def standard(name, value):
        return contracts.ProbeResult(name, 0., value, contracts.PROBE_COST)

    frame = SimpleNamespace(probes=(standard("boundary_1", .4), standard("std_0", .4)),
                            audit=None, y=1., sensor=engine.sensor)
    mode = engine.model.sensors.index("bias_pos")
    n, candidate, unchanged, _ = engine._validate("V", [frame], mode)
    assert n == 1 and not engine._passes(n, candidate, unchanged)
    frame.audit = .6
    assert engine._passes(*engine._validate("V", [frame], mode)[:3])
    assert engine.state is prior and engine.law == 0 and not engine.confirmed


def test_commit_waits_for_two_post_fork_releases():
    engine = _engine()
    prior = engine.state
    engine._candidate = {"H": 1, "V": 1}
    atoms = engine.model.targets(1., 0.)
    engine.frames.append(SimpleNamespace(tick=1, atoms=atoms, audit=atoms[1]))
    for tick in range(2, 6):
        engine.frames.append(SimpleNamespace(tick=tick, atoms=atoms, audit=None))
        if tick > 3:
            engine.frames[-3].audit = atoms[1]
        writes = engine._repair(SimpleNamespace(tick=tick), "H", frozenset("H"))
        assert writes == (frozenset("H") if tick == 5 else frozenset())
        assert engine.law == int(tick == 5) and engine.state is prior
    assert engine.repairs[-1]["checkpoint"] == 2


def test_calibration_only_accepts_development_null_episodes(monkeypatch):
    requested = []

    def controlled_maxima(job):
        bundle, pending, thresholds = job
        assert bundle in diagnosis.DEV_A1
        requested.append(bundle)
        # The slow delay determines the ceiling. The first finite cutoff
        # changes acquisition, so a second increase is required.
        return {(k, delay): (.01 if delay == 2 else
                             .271 if np.isinf(thresholds[k]) else .302)
                for k in pending for delay in (2, 20)}

    monkeypatch.setattr(diagnosis, "_null", controlled_maxima)
    cutoffs, history = diagnosis._calibrate(SimpleNamespace(map=map), diagnosis.DEV_A1)
    assert set(requested) == set(diagnosis.DEV_A1)
    for key, cutoff in cutoffs.items():
        assert cutoff == .31 and [r["cutoff"] for r in history[key]] == [.28, .31, .31]


def test_calibration_rejects_eval_ids_before_dispatch():
    with pytest.raises(ValueError, match="DEV_A1"):
        diagnosis._calibrate(None, (diagnosis.DEV_A1[0], diagnosis.EVAL_A1[0]))


def test_persist_requires_public_crossing_and_expires():
    engine = _engine("persist")
    for tick, raw in enumerate(("NONE", "UNKNOWN", "H", "V"), 1):
        assert engine._persist(tick, raw, 1) == raw
    assert engine._persist(5, "BOTH", 1) == "BOTH"
    assert engine._persist(6, "H", 1) == "BOTH"
    assert engine._persist(7, "UNKNOWN", 1) == "BOTH"
    assert engine._persist(8, "V", 1) == "BOTH"
    assert engine._persist(9, "H", 1) == "H"
    assert engine._persist(10, "NONE", 1) == "NONE"
    assert engine._persist(11, "BOTH", 1) == "BOTH"
    for tick in range(12, 31):
        assert engine._persist(tick, "NONE", 0) == "BOTH"
    assert engine._persist(31, "NONE", 0) == "NONE"
    atoms = engine.model.targets(1., 0.)
    assert engine._persist(32, "BOTH", 1) == "BOTH"
    compatible = SimpleNamespace(tick=31, atoms=atoms, audit=atoms[1])
    assert engine._persist(33, "NONE", 0, (compatible,)) == "BOTH"
    incompatible = SimpleNamespace(tick=32, atoms=atoms, audit=atoms[0])
    assert engine._persist(34, "NONE", 0, (incompatible,)) == "NONE"


def test_persist_audit_veto_blocks_same_tick_relatch():
    engine = _engine("persist")
    atoms = engine.model.targets(1., 0.)
    incompatible = SimpleNamespace(tick=1, atoms=atoms, audit=atoms[0])
    assert engine._persist(1, "BOTH", 1) == "BOTH"
    assert engine._persist(2, "H", 1) == "BOTH"
    assert engine._persist(3, "BOTH", 1, (incompatible,)) == "BOTH"
    assert engine._latch_tick is None
    assert engine._persist(4, "NONE", 0) == "NONE"


def _check_sham():
    def episode(mode, trace=None):
        env = Environment(diagnosis.DEV_A1[0], "R4", delay=2)
        policy = diagnosis.DecoupledA8(mode=mode, tau_m=.3, alarm_threshold=.4,
                                       fixed_trace=trace, probe_phase=env.probe_phase)
        initial = policy.engine.sensor
        log = env.run(policy)
        assert policy.ledger.verify_invariant()
        if mode == "sham":
            assert not any(event.report.write_mask for event in log)
            assert not policy.engine.forks and not policy.engine.repairs
            assert policy.engine.sensor == initial and policy.engine.law == 0
        return log

    live = episode("marginal")
    trace = {e.view.tick: tuple(p.probe_id for p in e.probes) for e in live if e.probes}
    assert trace
    sham = episode("sham", trace)
    for a, b in zip(live, sham, strict=True):
        assert a.probes == b.probes
        assert a.report.alarm_class == b.report.alarm_class


def test_sham_replays_actual_observations_without_repairs():
    _check_sham()


def _read_artifacts(folder, name):
    data = json.loads((folder / f"{name}_metrics.json").read_text())
    json.dumps(data, allow_nan=False)
    summary = (folder / f"{name}_summary.md").read_text()
    assert summary.strip().startswith("#") and "|" in summary
    return data


def test_r5_gate_allows_twenty_cents_per_episode_but_no_more():
    row = dict(accuracy=1, first=0, r20=1., null_call=0, coverage=1., probes=0,
               wrong_write_full=0, false_declaration=0, false_declaration_full=0,
               ledger_breach=0, validation=dict.fromkeys(diagnosis.COUNTS, 0),
               trace_matched=True, forgetting=0., failed_reactivations=0, return_r20=.70)
    # Satisfy the R3 comparison so only the R5 gate separates the two arms.
    data = {a: {s: [dict(row, wrong_write=int(a == "A4" and s == "R3")) for _ in range(2)]
                for s in diagnosis.SCENARIOS} for a in diagnosis.ARMS}
    for arm in (diagnosis.MARGINAL, diagnosis.PERSIST):
        for episode in data[arm]["R5"]:
            episode["return_r20"] = .90
    data[diagnosis.PERSIST]["R5"][1]["return_r20"] = .91
    result = diagnosis._summarize(data, np.array([[0, 1]]))
    boundary = result["arms"][diagnosis.MARGINAL]
    assert boundary["r5_return_r20"] == .90
    assert boundary["r5_return_loss"] == .90 / 20
    assert not boundary["r5_return_sum_strict_001"]
    assert result["checks"][diagnosis.MARGINAL]["r5_return"]
    assert not result["checks"][diagnosis.PERSIST]["r5_return"]
    assert result["passing_arms"] == [diagnosis.MARGINAL]


def test_diagnosis_smoke(tmp_path):
    diagnosis.run(tmp_path, workers=2, fast_smoke=True)
    data = _read_artifacts(tmp_path, "a1")
    assert data["ledger_breaches"] == 0 and data["sham_trace_matches"] == 24
    assert all(arm["paired_null"] <= .05 for arm in data["dev_rates"].values())
    for key in ("tau_j", "tau_m"):
        rounds = data["calibration"][key]
        assert rounds[-1]["cutoff"] == data["thresholds"][key]
        assert rounds[-1]["cutoff"] >= rounds[-1]["quantile"]
    for delay in ("d2", "d20"):
        arms = data["delays"][delay]["arms"]
        assert set(arms) == {"A3", "A4", "A8_orig", "A8_sham_no_repair",
                             "A8_decoupled_marginal", "A8_decoupled_persist"}
        assert arms["A8_sham_no_repair"]["validation"]["writes_committed"] == 0
        for name in ("A8_decoupled_marginal", "A8_decoupled_persist"):
            counters = arms[name]["validation"]
            assert counters["writes_proposed"] == sum(counters[k] for k in (
                "writes_committed", "writes_rejected_insufficient", "writes_rejected_sse"))
    with gzip.open(tmp_path / "a1_raw_sample.jsonl.gz", "rt") as raw:
        assert {json.loads(line)["bundle"] for line in raw} == set(diagnosis.EVAL_A1[:2])


def test_noaa_join_train_only_quartiles_and_polarity():
    sizes = {"MLO": 305, "BRW": 311, "SMO": 302, "SPO": 307}
    train = real.noaa_pairs("train")
    dev, evaluation = real.noaa_pairs("dev"), real.noaa_pairs("eval")
    assert sum(sizes.values()) == 1225
    calibration = list(replay.noaa_detrended_episodes("train"))
    assert len(calibration) == 4 and not any(e.injected for e in calibration)
    residuals = [r for episode in calibration for r in episode.targets]
    assert len(replay.train_detrended_retro_prefixes()) == len(residuals)
    episodes = list(replay.noaa_detrended_episodes("eval"))
    for site, size in sizes.items():
        assert sum(len(s[site]) for s in (train, dev, evaluation)) == size
        group = [e for e in episodes if e.cluster == site]
        assert len(group) == 10
        null = next(e for e in group if not e.injected)
        flip = next(e for e in group if e.variant.startswith("polarity_flip"))
        base, _, _ = real._noaa_fit(train[site])
        expected = [z-base(real._month(date)) for date, (z, _) in evaluation[site].items()]
        np.testing.assert_allclose(null.targets, expected, atol=1e-12)
        np.testing.assert_allclose(null.thresholds, real._quartiles(residuals), atol=1e-12)
        oracle = np.array(null.targets)[:, None] > null.thresholds
        assert any(0 < ones < null.horizon for ones in oracle.sum(axis=0))
        assert all(e.targets == null.targets and e.thresholds == null.thresholds for e in group)
        for tick, point in enumerate(flip.points, 1):
            sign = -1 if tick >= flip.onset else 1
            assert point.observation == pytest.approx(sign * null.targets[tick-1])


def _check_fd003():
    prefixes = real.train_retro_prefixes()["FD003"]
    for episode in list(real.fd003_episodes("dev"))[:2]:
        prefix = prefixes[episode.task]
        controller = replay.A8SignedCal(scenario="FD003", scale=episode.scale,
                                        retro_prefix=prefix, jump_threshold=.1)
        cohort = real.ReplayCohort()
        event, = episode.run(controller, cohort=cohort)
        probe, = event.probes
        assert episode.probes_spent == episode.probe_cap == 1
        assert probe.probe_id == "std_0" and "s4" in probe.level_or_mode
        anchor = event.view.x_t - probe.value
        design, labels = zip(*prefix)
        delta, band, _, _ = retro_adj(design, labels, (1., probe.value / episode.scale))
        single = tuple(anchor + side for side in band)
        report = event.report
        assert report.z_hat == pytest.approx(anchor + delta)
        assert (report.base_low, report.base_high) == pytest.approx(single)
        ledger = OneSidedGroupLedger()
        guarded = ledger.issue(1, single, event.view.demand_bin, report.source_role)
        assert (report.band_low, report.band_high) == pytest.approx(guarded)
        assert cohort.ledger.verify_invariant()


def test_fd003_signed_interval_matches_one_retro_adj_proposal():
    _check_fd003()


def test_signed_stream_updates_only_after_audit_and_pays_for_jump():
    ep = next(e for e in replay.continuous_episodes(replay.STREAM_EVAL[0])
              if e.variant == "abrupt_offset")
    prefix = list(replay._prefix(replay._streams(replay.STREAM_TRAIN[:1]), scheduled=True))
    policy = replay.A8SignedCal(scenario="NOAA", scale=ep.scale,
                                retro_prefix=prefix, jump_threshold=.5)
    alpha, pending = contracts.ALPHA, {}

    def issue(view, buy):
        nonlocal alpha
        assert tuple(a.tick for a in view.new_audits) == (
            () if view.tick <= 2 else (view.tick-2,))
        for audit in view.new_audits:
            features, anchor, lo, hi = pending.pop(audit.tick)
            prefix.append((features, audit.z_clean - anchor))
            miss = not lo <= audit.z_clean <= hi
            alpha = np.clip(alpha + .01*(.1 - miss), .001, .49)
        report = policy(view, buy)
        assert policy.alpha == alpha and policy.prefix == prefix
        anchor = view.x_t - policy.bias
        pending[view.tick] = ((1., policy.bias/ep.scale), anchor, report.base_low, report.base_high)
        return report

    log = ep.run(issue)
    assert ep.probes_spent == ep.probe_cap
    change = next(e for e in log if e.view.tick > ep.onset and e.probes)
    assert change.probes[0].value > .5
    features, residual = policy.prefix[-(ep.horizon-1-change.view.tick)]
    assert features[1] == change.probes[0].value/ep.scale
    assert residual == pytest.approx(ep.targets[change.view.tick-1]
                                     - (change.view.x_t-change.probes[0].value))


def test_stream_common_noise_and_lagged_offer():
    episodes = list(replay.continuous_episodes(replay.STREAM_EVAL[0]))
    assert {e.variant for e in episodes} == {
        "null", "smooth_drift", "abrupt_offset", "abrupt_polarity_flip"}
    null = next(e for e in episodes if e.variant == "null")
    for episode in episodes:
        assert episode.targets == null.targets and episode.horizon == 120
        assert 35 <= episode.onset == null.onset <= 55
        assert episode.points[:episode.onset-1] == null.points[:episode.onset-1]
        offered = [tick for tick, p in enumerate(episode.points, 1) if p.offers]
        assert len(offered) == 20 and np.all(np.diff(offered) == 6)
        assert all(p.offers[0][0] == "std_0" for p in episode.points if p.offers)
        if episode.variant == "abrupt_offset":
            for tick in offered:
                delta = episode.points[tick-1].offers[0][2] - null.points[tick-1].offers[0][2]
                assert delta == pytest.approx(1.5 if tick > episode.onset else 0.)


def test_rekey_failure_aborts_stream_evaluation(monkeypatch):
    point = real._Point(1, (0.,), .6, .6)
    ep = replay._Stream("continuous", "test", "null", (.6,), (point,), (.1, .5, .9), 1, False)
    monkeypatch.setattr(real, "rekey_invariance_check", lambda *args, **kwargs: False)
    with pytest.raises(RuntimeError, match="rekey"):
        replay._sweep(([ep], replay._Fit(1., (), (), 0.)))


def test_real_smoke_and_twin_leakage(tmp_path):
    replay.run(tmp_path, workers=2, fast_smoke=True)
    data = _read_artifacts(tmp_path, "a2")
    assert data["archive_counts"] == {"MLO": 305, "BRW": 311, "SMO": 302, "SPO": 307}
    for family in ("FD003/level", "FD003/change", "NOAA", "Airfoil", "Yacht",
                   "NOAA_detrended_2sided", "continuous"):
        result = data["lineages"][family]
        assert {"A1", "A2", "A3_orig", "A8_orig", "A8_signed_cal"} <= result["arms"].keys()
        if family not in ("NOAA_detrended_2sided", "continuous"):
            assert {"A8_orig_single", "A8_signed_hull"} <= result["arms"].keys()
        assert result["rekey_invariance_check"] == 1.
        assert result["twin_id_classifier_auc"] == .5
        for arm in result["arms"].values():
            assert arm["ledger_breaches"] == 0
            if family.startswith("FD003") or family == "continuous":
                assert .9 <= arm["coverage"] <= 1.
    detrended = data["lineages"]["NOAA_detrended_2sided"]
    assert detrended["two_sided"]
    assert set(detrended["oracle_actions"]) == set(data["archive_counts"])
    for counts in detrended["oracle_actions"].values():
        assert any(0 < ones < counts["months"] for ones in counts["ones_by_cut"])
    stream = data["lineages"]["continuous"]
    for key in ("NOAA", "NOAA_detrended_2sided"):
        assert set(data["lineages"][key]["per_station"]) == set(data["archive_counts"])
        assert set(data["lineages"][key]["leave_one_station_out"]) == set(data["archive_counts"])
    for measure in ("utility", "coverage", "service"):
        delta = {k: row["arms"]["A8_signed_cal"][measure]-row["arms"]["A2"][measure]
                 for k, row in stream["variants"].items()}
        expected = .5*(delta["abrupt_offset"]+delta["abrupt_polarity_flip"])-delta["smooth_drift"]
        assert stream["interaction"]["pooled_abrupt"][measure] == pytest.approx(expected)


@pytest.mark.parametrize("hold", [2000, 5000])
def test_integer_accounting_for_every_tariff(hold):
    assert econ.SCALE == 10000 and econ.PROBE_MICRO == (5, 10, 20, 50, 100, 200)
    for price in econ.PROBE_MICRO:
        for wrong, holds, reads in ((0, 0, 0), (1, 1, 1), (413, 6903, 320)):
            units = econ.utility_micro(wrong, holds, reads, hold, price)
            expected = -(Fraction(wrong, 4) + Fraction(holds, 4)*Fraction(hold, 10000)
                         + reads*Fraction(price, 10000))
            assert isinstance(units, int) and Fraction(units, 10000) == expected
            assert units / 10000 == float(expected)
    with pytest.raises(ValueError):
        econ.utility_micro(1, 1, 1, 1999, 5)


def _check_release(delay):
    public, _ = econ.delayed_episode([19004, 19005, 19006], "BOTH", delay)
    assert np.isnan(public.audit[:, :delay]).all()
    expected = []
    for audits, readings in zip(public.audit, public.ordinary, strict=True):
        last, write = False, 0
        for issue in range(1, path_c.T-delay+1):
            # Reading for issue t is public at t+1. Its audit arrives at t+delay.
            z = audits[issue+delay-1]
            corroborates = z == 1.2 and readings[issue] - z < -.3
            if last and corroborates:
                write = issue + delay
                break
            last = corroborates
        expected.append(write)
    assert any(expected)
    np.testing.assert_array_equal(econ.delayed_write_ticks(public, delay), expected)
    one, tau = econ.delayed_episode([19004], "BOTH", delay)
    free = np.zeros(path_c.T, bool)
    out, tick, ledger = econ._decide(one, ([()]*path_c.T, free, free), None, True, delay)
    assert tick == expected[0]
    target = np.where(np.arange(1, path_c.T+1) >= tau[0], 1.2, .6)
    assert ledger.verify_invariant(dict(enumerate(target, 1)))
    assert verify_interval_invariant((target < out[:, 0]) | (target > out[:, 1]))


@pytest.mark.parametrize("delay", [20, 100])
def test_write_tick_and_full_path_reserves(delay):
    _check_release(delay)
    ordinary = np.full((4, path_c.T), 1.2)
    audit = np.full_like(ordinary, .6)
    audit[:, :delay] = np.nan
    audit[:, delay:delay+4] = 1.2
    ordinary[0, 1:3] = .6
    ordinary[1, 3:5] = .6
    ordinary[2, delay:delay+4] = .6
    ordinary[3, 1:3] = .6
    audit[3, delay] = .6
    tape = path_c.Episode(np.zeros((4, path_c.SLOTS)), ordinary, audit)
    np.testing.assert_array_equal(econ.delayed_write_ticks(tape, delay),
                                  [delay+2, delay+4, 0, 0])


def test_slow_confirmation_expires_before_its_audit_and_clears_early():
    # Confirm two exits, including one followed by a contrary observation.
    delay = 100
    ordinary = np.full((1, path_c.T), .6)
    ordinary[0, 0] = np.nan
    ordinary[0, 415] = 1.1
    audit = np.full_like(ordinary, .6)
    audit[:, :delay] = np.nan
    tape = path_c.Episode(np.zeros((1, path_c.SLOTS)), ordinary, audit)
    trace = path_c.Trace(np.array([[2, 800]]), np.ones((1, 2), dtype=bool))
    calls = path_c.confirmations(trace, ordinary)[0]
    paid = (*path_c._purchases(tape.reference[0], trace), calls)
    output, tick, ledger = econ._decide(tape, paid, None, True, delay)
    assert not tick and ledger.verify_invariant()
    # A confirmed exit of zero-based tick 1 is active on [2,101).
    # The second exit is cancelled at 415, before its normal expiry of 500.
    active = np.arange(path_c.T)
    high = ((active >= 2) & (active < 101)) | ((active >= 401) & (active < 415))
    proper = output[:, 0] == output[:, 1]
    assert np.any(proper & high) and np.any(proper[415:500])
    np.testing.assert_array_equal(output[proper, 0], np.where(high[proper], 1.2, .6))
    assert max(np.convolve(proper, np.ones(delay, int), mode="valid")) <= 12


@pytest.mark.parametrize("arm", ["A3", "A8"])
def test_checkpoint_replay_matches_locked_filter_and_slow_audits(arm):
    locked = path_c._Continuation(arm)
    actual = econ._DelayedContinuation(arm, 20)
    slow = econ._DelayedContinuation(arm, 100)
    # Identical issued observations until d20, followed by differently timed
    # clean releases. The d100 checkpoint may not advance ahead of an audit.
    for i in range(111):
        probes = (contracts.ProbeResult("std_0", 0., -.7, .02),) * (i % 3)
        y = .6 + .1*np.sin(i) if i else None
        for predictor in (locked, actual, slow):
            delay = 100 if predictor is slow else 20
            predictor.ingest(probes, y, None if i < delay else .6)
        if i in (0, 9, 45, 99, 100, 110):
            assert actual.proposal() == pytest.approx(locked.proposal(), abs=1e-11)
            for field in ("weights", "mean", "cov"):
                np.testing.assert_allclose(getattr(actual.checkpoint, field),
                                           getattr(locked.checkpoint, field), atol=1e-11)
            if i >= 100:
                assert slow.pending[-101].audit == .6
            lo, hi = slow.proposal()
            assert lo <= hi and len(slow.pending) == min(i+1, 100)


@pytest.mark.parametrize("arm", ["A3", "A8"])
def test_d100_native_and_numpy_continuation_parity(arm, monkeypatch):
    if imm_a3._native is None or (arm == "A3" and econ._flat_kernel() is None):
        pytest.skip(f"Native {arm} replay unavailable")
    delay = 100
    probes = tuple(contracts.ProbeResult("std_0", 0., z, contracts.PROBE_COST)
                   for z in (-.55, -.7))

    def snapshots():
        predictor = econ._DelayedContinuation(arm, delay)
        for i in range(delay + 14):
            ordinary = .6 + .05*np.sin(i) if i else None
            audit = None if i < delay else (.6 if i < delay + 4 else 1.2)
            predictor.ingest(probes[:i % 3], ordinary, audit)
            # Skip proposals across the change so several audits finalize together.
            if i in (0, 17, 99, 100, 105, 113):
                band = predictor.proposal()
                assert len(predictor.pending) == min(i+1, delay)
                state = predictor.checkpoint
                yield band, state.weights.copy(), state.mean.copy(), state.cov.copy()

    native = list(snapshots())
    monkeypatch.setattr(imm_a3, "_native", None)
    for actual, expected in zip(native, snapshots(), strict=True):
        for left, right in zip(actual, expected, strict=True):
            np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-10, equal_nan=False)


def test_economic_frontier_smoke(tmp_path):
    econ.run(tmp_path, workers=2, fast_smoke=True)
    data = _read_artifacts(tmp_path, "a3")
    frontier = json.loads((tmp_path / "a3_frontier_data.json").read_text())
    assert data["ledger_breaches"] == 0 and data["minimum_world_coverage"] >= .90
    assert set(data["regimes"]) == set(econ.REGIMES)
    assert data["gate"]["reproduced_negative_reference"]
    for name, cell in data["regimes"].items():
        assert set(cell["arms"]) == set(econ.ARMS) and len(cell["arms"]) == 9
        for method in econ.DETECTORS:
            key = f"{method}/A8 - {method}/A3"
            assert cell["contrasts"][key]["macro"]["reads"]["estimate"] == 0.
        for arm, row in cell["arms"].items():
            values = frontier["regimes"][name]["arms"][arm]["utility"]
            utility = [v["estimate"] for v in values]
            assert all(b <= a for a, b in zip(utility, utility[1:]))
            numerators = [r["totals"] for r in row["worlds"].values()]
            for price, estimate in zip(econ.PROBE_MICRO, utility, strict=True):
                total = sum(econ.utility_micro(r["wrong"], r["holds"], r["reads"],
                                               cell["hold_micro"], price) for r in numerators)
                assert estimate == total / (data["n"] * 4 * econ.SCALE * path_c.T)
            if name == "E0_frozen_ref" and arm in econ.PAID:
                for control in econ.FREE:
                    be = cell["contrasts"][f"{arm} - {control}"]["break_even"]
                    crossing = Fraction(be["saved_micro"], econ.SCALE*be["incremental_reads"])
                    assert crossing == Fraction(be["exact"]) and float(crossing) == be["price"] < 0


def test_numpy_only_key_paths(monkeypatch):
    monkeypatch.setattr(imm_a3, "_native", None)
    _check_sham()
    _check_fd003()
    _check_release(100)
    for arm in ("A3", "A8"):
        continuation = econ._DelayedContinuation(arm, 100)
        for i in range(102):
            probe = contracts.ProbeResult("std_0", 0., -.6, .02)
            continuation.ingest((probe,) if i % 6 == 0 else (), .6 if i else None,
                                .6 if i >= 100 else None)
            if i in (0, 101):
                lo, hi = continuation.proposal()
                assert np.isfinite([lo, hi]).all() and lo <= hi
        assert len(continuation.pending) == 100


def test_e3_defensive_alarms_hold_until_expiry_and_yield_to_writes(monkeypatch):
    # Isolate routing from the posterior. A quiet A8 proposal serves every cut.
    monkeypatch.setattr(econ._DelayedContinuation, "proposal", lambda self: (.6, .6))
    delay, n = path_c.DELAY, path_c.T
    ordinary = np.full((1, n), .6)
    ordinary[:, 0] = np.nan
    audit = np.full_like(ordinary, .6)
    audit[:, :delay] = np.nan
    tape = path_c.Episode(np.zeros((1, path_c.SLOTS)), ordinary, audit)
    probes, quiet = [()] * n, np.zeros(n, bool)
    # Provisional on column zero, confirmed on one, expired on column delay.
    phase = np.arange(n) % (2 * delay)
    alarms = probes, phase == 0, phase == 1
    zero, _, _ = econ._decide(tape, (probes, quiet, quiet), "A8", False, delay)
    active, _, _ = econ._decide(tape, alarms, "A8", False, delay)
    out, tick, ledger = econ._decide(tape, alarms, "A8", False, delay, defensive=True)
    assert not tick and ledger.verify_invariant(dict.fromkeys(range(1, n+1), .6))
    assert tuple(active[1]) == (1.2, 1.2)  # The reserve permits a point here.
    assert np.all(out[phase < delay] == path_c.SUPPORT)
    assert all(issue.band == econ.WHOLE_SPACE for issue in ledger.history[:delay])
    assert np.any(np.all(out[phase >= delay] == .6, axis=1))
    cuts = np.asarray(econ.EXPOSED)
    # Every null target lies below every exposed cut.
    assert (out[:, :1] > cuts).sum() == (zero[:, :1] > cuts).sum() == 0
    assert np.mean((out[:, 0] <= .6) & (.6 <= out[:, 1])) >= np.mean(
        (zero[:, 0] <= .6) & (.6 <= zero[:, 1]))

    # Two newly released high labels and their aligned residuals override a live alarm.
    audit[:, delay:] = 1.2
    alarms[2][delay+1] = True
    out, tick, _ = econ._decide(tape, alarms, "A8", True, delay, defensive=True)
    assert tick == delay+2
    assert np.all(out[:tick-1, 0] == .6)
    assert np.any(np.all(out[tick-1:tick+delay-2] == 1.2, axis=1))


def test_e3_integer_cost_grid_and_price_monotonicity():
    assert econ.WRONG_COSTS[econ.E3] == (1., 5., 10., 20.)
    assert econ.WRONG_COSTS[econ.E4] == (1., 5., 10.)
    for cost, unit in zip(econ.WRONG_COSTS[econ.E3], (2500, 12500, 25000, 50000), strict=True):
        wrong_micro = int(cost * econ.SCALE)
        assert wrong_micro == 4 * unit
        for reads in (0, 317):
            values = []
            for price in econ.PROBE_MICRO:
                total = econ.utility_micro(413, 6903, reads, 2000, price, wrong_micro=wrong_micro)
                expected = -(Fraction(413, 4)*Fraction(str(cost)) + Fraction(6903, 4)*Fraction("0.20")
                             + reads*Fraction(price, 10000))
                assert isinstance(total, int) and total == -(413*unit + 6903*500 + reads*price)
                assert Fraction(total, econ.SCALE) == expected
                assert total / econ.SCALE == float(expected)
                values.append(total)
            assert all((b < a if reads else b == a) for a, b in zip(values, values[1:]))
    with pytest.raises(ValueError):
        econ.utility_micro(1, 0, 0, 2000, 5, wrong_micro=10001)


def test_e4_dev_lifetime_rates_and_six_hundred_read_cap():
    from inspect import signature

    assert not signature(econ.calibrate_lifetime).parameters
    assert tuple(econ.DEV) == tuple(range(19000, 19256))
    result = econ.calibrate_lifetime()
    params, rates = result["params"], result["dev"]
    ids, cap = path_c.DEV, 600
    assert set(rates) == set(econ.DETECTORS)
    burst = params[path_c.BURST]
    assert burst["h"] >= 13 and burst["d"] == 10
    wait = (path_c._uniform(ids, 4)*10).astype(int)
    slots = path_c.lattice(ids, cap, path_c.FIXED)
    for world in ("null", "BOTH"):
        public, tau = path_c.make_episode(ids, world)
        reference = public.reference
        traces = {
            path_c.FIXED: path_c.Trace(slots, path_c.window_lr(reference, slots)
                                      >= params[path_c.FIXED]),
            path_c.BURST: path_c.burst(reference, cap, burst["h"], 10, wait),
            path_c.DE: path_c._decusum(reference, cap, **params[path_c.DE]),
        }
        for method, trace in traces.items():
            calls = path_c.confirmations(trace, public.ordinary)
            if world == "null":
                observed = calls.any(axis=1).mean()
                assert observed == rates[method]["null_false_both_rate"] <= .042
            else:
                hits = [row[t-1:t-1+path_c.W].any() for row, t in zip(calls, tau, strict=True)]
                assert np.mean(hits) == rates[method]["matched_both_recall"]

    public, _ = path_c.make_episode([ids[0]], "null")
    inputs = econ._inputs([ids[0]], public, params, cap=cap)
    probes = inputs[path_c.FIXED][0]
    assert sum(map(len, probes)) == 600 and max(map(len, probes)) <= 2
    assert all(sum(map(len, inputs[method][0])) <= cap for method in econ.DETECTORS)
    with pytest.raises(ValueError):
        econ._purchases(public.reference[0], path_c.Trace(slots[:1], np.zeros((1, cap), bool)),
                        cap=320)


def test_e3_grid_reselects_free_control_and_pairs_both_comparisons():
    # Audit loses 1/4 of the wrong cost. Zero-Probe holds 20 cuts for a unit loss.
    # Identical bundles make each interval collapse onto its exact paired contrast.
    def counts(arm):
        wrong = int(arm == "Audit-Only")
        holds = {"Zero-Probe": 20, f"{path_c.FIXED}/A8": 8}.get(arm, 0)
        reads = 0 if arm in econ.FREE else 100
        row = dict.fromkeys(econ._UNITS, 0)
        row.update(wrong=wrong, holds=holds, reads=reads, coverage=path_c.T,
                   service=4*path_c.T-holds, event_service=4*path_c.W,
                   non_probe_loss=2500*wrong+500*holds, event_wrong=0, event_holds=0)
        return row

    bundle = {econ.E3: {arm: {w: counts(arm) for w in path_c.WORLDS} for arm in econ.ARMS}}
    weights = np.array([[1, 1], [2, 0], [0, 2]], dtype=np.int64)
    metrics, frontier = econ._summarize_regime(econ.E3, [bundle, bundle], weights)
    arm = f"{path_c.BURST}/A8"
    for cost in econ.WRONG_COSTS[econ.E3]:
        table = metrics["by_wrong_cost"][str(cost)]
        curve = frontier["by_wrong_cost"][str(cost)]["arms"][arm]
        saved = min(2500*cost, 10000)
        assert table["best_free_control"] == ("Audit-Only" if cost == 1 else "Zero-Probe")
        assert Fraction(curve["break_even_exact"]) == Fraction(saved, 100*econ.SCALE)
        for i, price in enumerate(econ.PROBE_MICRO):
            point = table["grid"][arm]["points"][i]
            vs_free = (saved-100*price)/(econ.SCALE*path_c.T)
            vs_fixed = 4000/(econ.SCALE*path_c.T)
            assert curve["ci_vs_best_free"][i] == [vs_free, vs_free]
            assert curve["ci_vs_fixed"][i] == [vs_fixed, vs_fixed]
            assert point["passed"] == (vs_free > 0)
