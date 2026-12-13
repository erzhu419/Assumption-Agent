"""Pre-release checks. All live plants and fitted heads use s2-smoke-* only."""

from dataclasses import asdict, replace
from hashlib import sha256
from inspect import getsource
import json
from math import comb, sqrt
from pathlib import Path
from random import Random

import numpy as np
import pytest

from hegel_ad import sumo_h1_external as s
from hegel_ad.bicycle2d import candidates
from hegel_ad.contracts import ObservationPacket
from hegel_ad.seeding import derive_seed
from hegel_ad.sumo_adapter import SumoNeighbor, sumo_forecast
from scripts.hegel_ad import run_stage2_sumo_external as cli


SMOKE_PAIR = "s2-smoke-pair-eval"


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def test_installed_version_and_all_three_hashes(monkeypatch):
    env = s.verify_environment()
    assert "1.27.1" in env["version"]
    assert env["hashes"] == {
        "sumocfg": "cb042af478605473ad3fb063b619a6f8825ff84846c145b06bdd22eb9430a8f3",
        "net.xml": "51194519fd4d69726612d38b44606637c31389b86079f909139ba8f1aaffd2a8",
        "rou.xml": "25cab1cc0d98d91bc12176743b57bc9710cd18d712f46c221b54131ee35ca646",
    }
    assert env["route"] == ("-186623965#18", "-186623965#16", "-186623965#14")
    assert (env["begin_time"], env["warmup_steps"], env["dt"],
            env["control_substeps"], env["decisions"]) == (25200, 150, .1, 2, 30)
    with monkeypatch.context() as patch:
        patch.setattr(s.sumo, "getVersion", lambda: (22, "SUMO 1.27.10"))
        with pytest.raises(RuntimeError, match="1.27.1"):
            s.verify_environment()
    for name in env["hashes"]:
        monkeypatch.setattr(s, "sumo_map_hashes", lambda: {**env["hashes"], name: "bad"})
        with pytest.raises(RuntimeError, match="Cologne8"):
            s.verify_environment()


def test_manifest_and_cli_never_start_a_session(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("dry verification attempted execution")

    monkeypatch.setattr(s.sumo, "start", forbidden)
    monkeypatch.setattr(s, "run_stage2", forbidden)
    path = tmp_path / "manifest.json"
    for flags in ([], ["--release"], ["--dry-run-manifest", "--release-stage2"]):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--output", str(path), *flags])
        assert exc.value.code == 2
        assert not path.exists()
    cli.main(["--output", str(path), "--dry-run-manifest"])
    data = json.loads(path.read_text())
    assert data["released"] is False and data["registered_runs"] == 0
    preflight = {k: data[k] for k in ("environment", "seed_audit", "code_sha256",
                                     "source_manifest_sha256", "nominal_step_sha256")}
    assert data["manifest_sha256"] == _digest(preflight)
    hashes = data["code_sha256"]
    assert {"hegel_ad/sumo_adapter.py", "hegel_ad/sumo_h1_external.py", "hegel_ad/baselines.py",
            "scripts/hegel_ad/run_stage2_sumo_external.py"} <= hashes.keys()
    root = Path(__file__).resolve().parents[2]
    assert hashes == {path: sha256((root / path).read_bytes()).hexdigest() for path in hashes}
    assert data["source_manifest_sha256"] == _digest(hashes)
    assert data["nominal_step_sha256"] == sha256(getsource(s.nominal_step).encode()).hexdigest()
    audit = data["seed_audit"]
    assert audit["reference_counts"] == dict(dev_channels=1758, dev_onsets=128, stage1c=67070)
    assert audit["collisions"] == audit["bicycle_overlap"] == 0
    assert (audit["primary_slots"], audit["reserve_slots"], audit["paired_clocks"],
            audit["scheduled_runs"]) == (2407, 4814, 256, 2663)
    assert audit["episodes_by_split"] == {
        "s2-train": 120, "s2-scale": 32, "s2-cal": 999,
        "s2-nom-eval": 1000, "s2-pair-eval": 256,
    }
    manifest = audit["manifest"]
    assert _digest(manifest) == audit["manifest_sha256"]
    assert audit["manifest_sha256"] == "df99e8377325769c6d1ddf4196e21f716dc2830bccd5ceb9420acf8a490bfe81"
    seeds = []
    for split, groups in manifest["splits"].items():
        n = audit["episodes_by_split"][split]
        assert [g["lane"] for g in groups] == [0, 1]
        for group, count in zip(groups, ((n + 1) // 2, n // 2), strict=True):
            assert len(group["primary"]) == count
            assert len(group["reserve"]) == 2 * count
            for layout, traffic, effective in group["primary"] + group["reserve"]:
                assert effective == traffic % (2**31)
                seeds.extend((layout, traffic, effective))
            expected = ([derive_seed("s2-pair-onset", group["lane"], i, "clock", "onset")
                         for i in range(count)] if split == "s2-pair-eval" else [])
            assert group["onset"] == expected
            seeds.extend(expected)
    for head in manifest["heads"]:
        seeds.extend(head.values())
    assert len(set(seeds)) == len(seeds) == 7221 * 3 + 256 + 15
    references = s._bicycle_seeds()
    assert set(seeds).isdisjoint(v for group in references.values() for v in group)
    smoke = [v for split in ("s2-smoke-train", "s2-smoke-scale", "s2-smoke-cal", SMOKE_PAIR)
             for lane in (0, 1) for i in range(21) for v in s._candidate_seeds(split, lane, i)]
    smoke.extend(s._onset_seed(SMOKE_PAIR, lane, i) for lane in (0, 1) for i in range(21))
    smoke.extend(v for m in range(5) for v in s._head_seeds(m, smoke=True).values())
    assert set(seeds).isdisjoint(smoke)
    with pytest.raises(FileExistsError):
        cli.main(["--output", str(path), "--dry-run-manifest"])


def test_fail_closed_for_duplicate_seed_and_unreleased_jobs(monkeypatch):
    monkeypatch.setattr(s.sumo, "start", lambda *a: pytest.fail("custody violation"))
    with pytest.raises(PermissionError, match="--release-stage2"):
        s.run_stage2()
    for split in s.SPLITS:
        with pytest.raises(PermissionError, match="--release-stage2"):
            s.collect_candidate(s.Candidate(split, 0, 0, 0))
    with pytest.raises(ValueError, match="unknown split"):
        s.collect_candidate(s.Candidate("s2-smoke", 0, 0, 0))
    monkeypatch.setattr(s, "_candidate_seeds", lambda *a: (1, 2, 1))
    with pytest.raises(AssertionError, match="collision"):
        s.verify_stage2_seeds()


@pytest.mark.parametrize("lane,slot", [(0, 8), (1, 0)])
def test_real_smoke_prefix_departures_and_divergence(lane, slot, monkeypatch):
    v = s.sumo.vehicle
    set_tau, set_lc = v.setTau, v.setLaneChangeMode
    calls = []

    def watch_tau(vid, tau):
        assert vid != "ego"
        set_tau(vid, tau)
        assert v.getTau(vid) == tau
        calls.append((s.sumo.simulation.getTime(), tau))

    def watch_lc(vid, mode):
        assert (vid, mode) == ("ego", 0)
        set_lc(vid, mode)

    monkeypatch.setattr(v, "setTau", watch_tau)
    monkeypatch.setattr(v, "setLaneChangeMode", watch_lc)
    trial = s.Candidate(SMOKE_PAIR, lane, slot, slot)
    row = s.collect_candidate(trial)
    o = row["onset"]
    assert o == Random(derive_seed("s2-smoke-pair-onset", lane, slot, "clock", "onset")).choice(
        (6, 8, 10, 12))
    layout = row["layout"]
    assert 16 <= layout["ego_pos_m"] <= 24
    assert 7.5 <= layout["depart_speed_mps"] <= 9.5
    assert 16 <= layout["lead_pos_m"] - layout["ego_pos_m"] - s.EGO_LENGTH <= 24
    assert 12 <= layout["front_pos_m"] - layout["lead_pos_m"] - s.EGO_LENGTH <= 18
    assert .62 <= layout["front_speed_factor"] <= .72
    sham, native = row["sham"], row["native"]
    assert native["prefix_sha256"] == sham["prefix_sha256"]
    for key in ("observations", "commands"):
        assert native[key][:o+1] == sham[key][:o+1]
    for arm, tau in ((sham, 1.), (native, .65)):
        assert len(arm["commands"]) == 30 and len(arm["observations"]) == 31
        assert arm["actual_substeps"] == [2] * 30
        assert not arm["terminal_failure"] and arm["terminal_time_s"] is None
        assert arm["observations"][0][4] == 1.
        assert all(len(y) == 7 and all(type(x) is float for x in y) for y in arm["observations"])
        assert all(len(x) == 16 and all(type(v) is float for v in x) for x, _ in arm["training"])
        assert arm["subsequent_departures"] > 0
        for key in ("onset_readback", "final_readback"):
            readback = arm[key]
            assert readback["n_non_ego_set"] > 0
            assert readback["min_tau_readback"] == readback["max_tau_readback"] == tau
        prefix = arm["visible_prefix"]
        assert _digest(prefix) == arm["prefix_sha256"]
        assert len(prefix["decisions"]) == o + 1
        for t, decision in enumerate(prefix["decisions"]):
            obs, packet = decision["observation"], decision["packet"]
            assert packet["t"] == obs["t"] == t
            assert packet["lane_max_speed_mps"] == obs["lane_max_speed_mps"]
            assert packet["valid_action_mask"][3:5] == (obs["can_lane_left"], obs["can_lane_right"])
            tls = obs["next_tls"]
            assert packet["next_tls"] == (tls["present"], tls["dist_m"], tls["state_char"])
            assert decision["command"] == arm["commands"][t]
            assert decision["channels"] == arm["observations"][t]
            assert decision["inputs"] == arm["training"][t][0]
    switched_at = 25215.1 + .2 * o
    assert any(t < 25215 and tau == 1. for t, tau in calls)
    shifted = [t for t, tau in calls if tau == .65]
    assert min(shifted) == pytest.approx(switched_at)
    assert len(shifted) == native["onset_readback"]["n_non_ego_set"] + native["subsequent_departures"]
    assert max(shifted) > switched_at
    assert row["divergence_5"]["ticks"] == 5
    assert row["divergence_full"]["ticks"] == 30
    for metric in ("max_abs_lead_gap_diff", "max_abs_lead_rel_speed_diff"):
        assert row["divergence_full"][metric] >= row["divergence_5"][metric] > 0.
    assert not s.sumo.isLoaded()


def test_native_first_post_onset_substep_collision_has_no_paired_divergence(monkeypatch):
    intervene, events = s._Traffic.intervene, s._ego_events

    def collide_after_intervention(traffic):
        intervene(traffic)
        monkeypatch.setattr(s, "_ego_events", lambda: replace(events(), collision=True))

    monkeypatch.setattr(s._Traffic, "intervene", collide_after_intervention)
    monkeypatch.setattr(s, "_predictions", lambda heads, x, y: np.tile(y, (5, 1)))
    row = s.collect_candidate(s.Candidate(SMOKE_PAIR, 0, 0, 0),
                              heads=(object(),) * 5, scales=((1.,) * 7,) * 2)
    sham, native = row["sham"], row["native"]
    assert row["onset"] == 8
    assert sham["actual_substeps"] == [2] * 30
    assert native["collision"] and native["actual_substeps"] == [2] * 8 + [1]
    assert native["terminal_time_s"] == 25216.8
    assert native["observations"][9][5:] != sham["observations"][9][5:]
    summary = s._summarize_pairs([row], dict.fromkeys(s.DETECTORS, 1.))
    for key, ticks in (("divergence_5", 0), ("divergence_full", 8)):
        assert row[key] == dict(ticks=ticks, max_abs_lead_gap_diff=0.,
                                max_abs_lead_rel_speed_diff=0.)
        assert summary[key] == 0


def test_blocked_insertion_consumes_reserve_with_original_slot_clock(monkeypatch):
    add = s.sumo.vehicle.add
    blocked = False

    def block_one(vid, *args, **kwargs):
        nonlocal blocked
        if vid == "nat_lead" and not blocked:
            blocked = True
            return
        add(vid, *args, **kwargs)

    monkeypatch.setattr(s.sumo.vehicle, "add", block_one)
    result = s.recruit(SMOKE_PAIR, (1, 0), lambda jobs: map(s.collect_candidate, jobs))
    assert result["exclusion_log"] == [dict(split=SMOKE_PAIR, lane=0, slot=0, candidate_idx=0,
                                            reason="blocked_departure")]
    assert not result["incomplete_execution"]
    row, = result["episodes"]
    assert (row["lane"], row["slot"], row["candidate_idx"]) == (0, 0, 1)
    assert row["onset"] == s.Candidate(SMOKE_PAIR, 0, 0, 0).onset


def test_exhaustion_is_lane_local_and_never_replaces_post_insertion_outcomes():
    def dispatch(jobs):
        for job in jobs:
            if job.lane == 0:
                yield dict(**asdict(job), reason="no_initial_leader")
            else:
                yield dict(**asdict(job), collision=True, missing_leader_ticks=17)

    result = s.recruit(SMOKE_PAIR, (2, 1), dispatch)
    assert result["incomplete_execution"]
    assert [(e["slot"], e["candidate_idx"]) for e in result["exclusion_log"]] == [
        (0, 0), (0, 2), (0, 3), (0, 4), (0, 5), (1, 1)]
    assert result["missing_slots"] == [dict(split=SMOKE_PAIR, lane=0, slot=i) for i in (0, 1)]
    kept, = result["episodes"]
    assert kept["collision"] and kept["candidate_idx"] == 0


def test_engineering_failures_abort_instead_of_replacing(monkeypatch):
    trial = s.Candidate(SMOKE_PAIR, 1, 0, 0)
    with monkeypatch.context() as patch:
        patch.setattr(s._Traffic, "intervene", lambda self: None)
        with pytest.raises(RuntimeError, match="tau readback"):
            s.collect_candidate(trial)
    unequal = iter(("first", "different"))
    monkeypatch.setattr(s, "_digest", lambda _: next(unequal))
    with pytest.raises(RuntimeError, match="unequal paired prefix"):
        s.collect_candidate(trial)
    assert not s.sumo.isLoaded()


@pytest.mark.parametrize("mutation", ["lane_limit", "truncated_lane_limit", "onset_features"])
def test_unequal_visible_inputs_abort_pair_even_with_equal_channels_and_commands(monkeypatch, mutation):
    trial = s.Candidate(SMOKE_PAIR, 1, 0, 0)
    drive, features, events = s._drive, s.features, s._ego_events
    arms = {}

    def forecasts(heads, inputs, channels):
        predictions = np.tile(channels, (5, 1))
        predictions[:, 0] += np.arange(-2, 3) * inputs[-1]
        return predictions

    def alter_features(packet, *args):
        inputs = features(packet, *args)
        return (*inputs[:-1], inputs[-1] + 1.) if packet.t == trial.onset else inputs

    def run(traffic, obs, onset, native, heads, scales):
        if native:
            if mutation == "onset_features":
                monkeypatch.setattr(s, "features", alter_features)
            else:
                obs = replace(obs, lane_max_speed_mps=obs.lane_max_speed_mps + 1.)
        arms[native] = drive(traffic, obs, onset, native, heads, scales)
        return arms[native]

    if mutation == "truncated_lane_limit":
        monkeypatch.setattr(s, "_ego_events", lambda: replace(events(), collision=True))
    monkeypatch.setattr(s, "_drive", run)
    monkeypatch.setattr(s, "_predictions", forecasts)
    with pytest.raises(RuntimeError, match="unequal paired prefix"):
        s.collect_candidate(trial, heads=(object(),) * 5, scales=((1.,) * 7,) * 2)
    sham, native = arms[False], arms[True]
    for key in ("observations", "commands"):
        assert sham[key][:trial.onset + 1] == native[key][:trial.onset + 1]
    t = trial.onset if mutation == "onset_features" else 0
    assert native["scores"][s.STAR][t] > sham["scores"][s.STAR][t]
    assert native["prefix_sha256"] != sham["prefix_sha256"]
    assert not s.sumo.isLoaded()


@pytest.mark.parametrize("event", ["collision", "arrived"])
def test_early_terminal_pair_is_retained_as_unexposed_misses(monkeypatch, event):
    events = s._ego_events
    monkeypatch.setattr(s, "_ego_events", lambda: replace(events(), **{event: True}))
    monkeypatch.setattr(s, "_predictions", lambda heads, x, y: np.tile(y, (5, 1)))
    row = s.collect_candidate(s.Candidate(SMOKE_PAIR, 0, 0, 0),
                              heads=(object(),) * 5, scales=((1.,) * 7,) * 2)
    summary = s._summarize_pairs([row], dict.fromkeys(s.DETECTORS, 1.))
    assert summary["exposed"] == summary["matched_prefixes"] == 0
    assert summary["matched_truncated_prefixes"] == 1
    for arm in ("native", "sham"):
        assert row[arm]["terminal_t"] == 1
        assert row[arm]["terminal_failure"] and row[arm]["actual_substeps"] == [1]
        prefix = row[arm]["visible_prefix"]
        assert _digest(prefix) == row[arm]["prefix_sha256"]
        assert prefix["terminal"]["time_s"] == row[arm]["terminal_time_s"] == 25215.2
        assert [step["command"] for step in prefix["decisions"]] == row[arm]["commands"]
        assert row[arm]["onset_readback"] is None
        assert row[arm]["final_readback"]["min_tau_readback"] == 1.
        assert all(a["censored"] and not a["hit5"] and a["restricted_detection_delay"] == 6
                   for a in row[arm]["detectors"].values())


@pytest.mark.parametrize("collision_substep", [1, 2, 3])
def test_terminal_collision_contributes_only_complete_control_intervals(monkeypatch, collision_substep):
    events = s._ego_events
    monkeypatch.setattr(s, "_predictions", lambda heads, x, y: np.tile(y, (5, 1)))

    def collect(split, **kwargs):
        steps = iter(range(1, collision_substep + 1))
        monkeypatch.setattr(s, "_ego_events",
                            lambda: replace(events(), collision=next(steps) == collision_substep))
        arm = s.collect_candidate(s.Candidate(split, 1, 0, 0), **kwargs)["nominal"]
        assert arm["terminal_failure"] and arm["collision"]
        assert arm["terminal_time_s"] == pytest.approx(25215.1 + .1 * collision_substep, abs=1e-9)
        assert arm["actual_substeps"] == [2] * full + [1] * partial
        assert arm["terminal_t"] == len(arm["commands"]) == full + partial
        return arm

    full, partial = divmod(collision_substep, 2)
    heads = (object(),) * 5
    cal = collect("s2-smoke-cal", heads=heads, scales=((1.,) * 7,) * 2)
    assert len(cal["scores"][s.STAR]) == full + partial
    assert all(len(cal["scores"][d]) == full for d in (s.P, s.S, s.D))
    scale = collect("s2-smoke-scale", heads=heads)
    assert all(len(scale["errors"][d]) == full for d in (s.P, s.S))
    assert len(collect("s2-smoke-train")["training"]) == full


def _packet(speed=8.):
    return ObservationPacket(0, 12., -3.7, 0., speed, 0., 0., 0., 0.)


@pytest.mark.parametrize("speed", [8., .7, .3])
def test_physics_two_substeps_clipping_missing_leader_and_raw_tolerance(speed):
    packet = _packet(speed)
    action = candidates(packet)[2]  # -6 m/s², including saturation at zero
    channels = s.public_channels(packet, SumoNeighbor(True, 16., 2.))
    predicted = s.physics_forecast(packet, action, channels)
    reference = sumo_forecast(packet, action, None, ())
    assert predicted[:4] == tuple(reference[j] for j in (0, 1, 3, 7))
    v1 = max(0., speed - .6)
    v2 = max(0., v1 - .6)
    assert predicted[4:] == pytest.approx((1., 16. + .2 * (speed + 2.) - .1 * (v1 + v2),
                                           speed + 2. - v2))
    absent = s.public_channels(packet, SumoNeighbor(False, 0., 0.))
    assert absent[4:] == s.physics_forecast(packet, action, absent)[4:] == (0., 120., 0.)
    clipped = s.public_channels(packet, SumoNeighbor(True, 130., 40.))
    assert clipped[4:] == s.physics_forecast(packet, action, clipped)[4:] == (1., 120., 30.)
    assert s.public_channels(packet, SumoNeighbor(True, -1., -35.))[4:] == (1., 0., -30.)
    errors = s.physics_error((1e-9, -1e-9, 8., 1.01e-9, 0., 0., 0.), (0.,) * 7)
    assert errors == (0., 0., 8., 1.01e-9, 0., 0., 0.)
    assert s._window_score([errors[:2]], (1e-6, 1e-6)) == 0.


def test_multiscale_linear_clocks_and_predivision_zeroing(monkeypatch):
    packet = _packet()
    channels = s.public_channels(packet, SumoNeighbor(True, 20., 0.))
    action = candidates(packet)[0]
    inputs = s.features(packet, channels, action, ())
    forecasts = np.tile(channels, (5, 1))
    forecasts[:, 2] += [-8., -4., 0., 4., 8.]  # velocity is not an angle
    monkeypatch.setattr(s, "_predictions", lambda *args: forecasts)
    monitor = s.Monitor((), ((1e-6,) * 7, (2.,) * 7))
    arrived = list(s.physics_forecast(packet, action, channels))
    arrived[3] = 1e-9
    for t in range(16):
        monitor.decide(packet, channels, action, inputs)
        assert len(monitor.scores[s.STAR]) == t + 1
        assert all(len(monitor.scores[d]) == t for d in (s.P, s.S, s.D))
        w = max(w for w in (1, 4, 16) if w <= t + 1)
        assert monitor.scores[s.STAR][-1] == pytest.approx(sqrt(8 * w))
        monitor.observe(tuple(arrived))
        assert monitor.scores[s.D][-1] == pytest.approx(sqrt(8))
        assert monitor.scores[s.P][-1] == 0.
        assert monitor.errors[s.P][-1] == (0.,) * 7
    assert s.first_alarm(monitor.scores[s.STAR], 3., s.STAR) == 3
    assert s.first_alarm(monitor.scores[s.D], 2., s.D) == 1


def test_multiprocess_smoke_training_and_causal_arrival_mutation(monkeypatch):
    with s.ProcessPoolExecutor(2, initializer=s._init_worker, initargs=((),)) as pool:
        training = s._collect_split(pool, "s2-smoke-train", (1, 1))["episodes"]
    assert len(training) == 2
    heads, meta = s.build_ensemble(training)
    assert s.build_ensemble(training)[1] == meta
    assert len({m["sha256"] for m in meta}) == len(heads) == 5
    for head in heads:
        assert not head.training and not any(p.requires_grad for p in head.parameters())
        assert [layer.out_features for layer in head.net if hasattr(layer, "out_features")] == [64, 64, 7]
    with s.ProcessPoolExecutor(2, initializer=s._init_worker, initargs=(heads,)) as pool:
        scale = s._collect_split(pool, "s2-smoke-scale", (1, 1))["episodes"]
        scales = s.fit_scales(scale)
        assert np.shape(scales) == (2, 7) and np.all(np.asarray(scales) >= 1e-6)
        with pytest.raises(ValueError):
            s.build_ensemble(scale)
        with pytest.raises(ValueError):
            s.fit_scales(training)
        pairs = s._collect_split(pool, SMOKE_PAIR, (1, 1), scales)
    assert not pairs["exclusion_log"]
    rows = pairs["episodes"]
    # Preserve the known zero-response fixture, including the leader change.
    assert rows[0]["native"]["leader_turnover_count"] > 0
    assert rows[0]["divergence_full"]["max_abs_lead_gap_diff"] == 0.
    summary = s._summarize_pairs(rows, dict.fromkeys(s.DETECTORS, 1.))
    assert summary["matched_prefixes"] == summary["exposed"] == 2
    assert summary["native"]["n"] == 2
    assert all(len(scores) == 30 for row in rows for scores in row["native"]["scores"].values())
    json.dumps(rows, allow_nan=False)

    trial = s.Candidate("s2-smoke-cal", 1, 0, 0)
    baseline = s.collect_candidate(trial, heads=heads, scales=scales)["nominal"]
    observe = s._observe
    decision = 15

    def corrupt_arrival(t):
        obs = observe(t)
        return replace(obs, speed_mps=obs.speed_mps + 5.) if t == decision + 1 else obs

    monkeypatch.setattr(s, "_observe", corrupt_arrival)
    altered = s.collect_candidate(trial, heads=heads, scales=scales)["nominal"]
    before, after = baseline["scores"], altered["scores"]
    assert before[s.STAR][decision].hex() == after[s.STAR][decision].hex()
    assert before[s.P][decision] != after[s.P][decision]
    assert before[s.STAR][decision+1] != after[s.STAR][decision+1]


def test_calibration_rank_strict_exceedance_and_first_alarm_only():
    maxima = [dict.fromkeys(s.DETECTORS, i) for i in reversed(range(1, 1000))]
    assert s.calibrate(maxima) == dict.fromkeys(s.DETECTORS, 970)
    with pytest.raises(ValueError):
        s.calibrate(maxima[:-1])
    assert s.first_alarm([970., 971.], 970., s.STAR) == 1
    assert s.first_alarm([970., 971.], 970., s.S) == 2
    assert s.first_alarm([970.], 970., s.P) is None
    for tau, terminal in ((None, None), (8, None), (14, None), (10, 10), (11, 10)):
        result = s.classify(tau, 8, terminal)
        assert not result["hit5"] and result["restricted_detection_delay"] == 6
    assert s.classify(13, 8, 14)["hit5"]
    assert s.classify(9, 8, 10)["restricted_detection_delay"] == 1


def _indicators(n):
    return [[i < n for i in range(128)] for _ in (0, 1)]


def test_exact_lane_bound_by_inverting_binomial_tails():
    a, b = _indicators(32), _indicators(0)
    b[0][55:60] = [True] * 5
    a[1] = [False] * 128
    b[1] = [True] * 128
    result = s.paired_contrast(a, b)
    lane0, lane1 = result["by_lane"]
    assert result["alpha_s"] == .0125
    assert (lane0["wins"], lane0["losses"]) == (32, 5)
    lo, hi = lane0["cp_lo_w"], lane0["cp_hi_l"]
    assert sum(comb(128, i) * lo**i * (1-lo)**(128-i) for i in range(32, 129)) == pytest.approx(.0125)
    assert sum(comb(128, i) * hi**i * (1-hi)**(128-i) for i in range(6)) == pytest.approx(.0125)
    assert (lane1["wins"], lane1["losses"], lane1["lower_bound"]) == (0, 128, -1.)
    assert result["lower_bound"] == (lo - hi - 1.) / 2
    assert result["difference"] == (32 - 5 - 128) / 256
    with pytest.raises(ValueError):
        s.paired_contrast(a[:1], b[:1])


def test_conjunctive_claim_requires_all_five_conditions_and_ignores_sensitivity():
    false_alarms = {s.P: 40, s.S: 50, s.STAR: 45, s.D: 1000}
    native = {s.P: _indicators(90), s.S: _indicators(80),
              s.STAR: _indicators(32), s.D: _indicators(0)}
    sham = {d: _indicators(0) for d in s.DETECTORS}
    sham[s.D] = _indicators(128)
    passed = s.external_decision(false_alarms, native, sham)
    assert passed["stage2_external_passed"] and passed["far_gate_passed"]
    assert passed["native_minus_sham"][s.D]["difference"] == -1.
    for bad in ({s.P: 41, s.S: 51}, {s.P: 39}):
        result = s.external_decision({**false_alarms, **bad}, native, sham)
        assert not result["far_gate_passed"] and not result["stage2_external_passed"]
    for d in (s.P, s.S):
        result = s.external_decision(false_alarms, {**native, d: native[s.STAR]}, sham)
        assert result["native_minus_disagreement"][d]["lower_bound"] < 0
        assert result["native_minus_sham"][d]["lower_bound"] > 0
        assert not result["stage2_external_passed"]
        result = s.external_decision(false_alarms, native, {**sham, d: native[d]})
        assert result["native_minus_sham"][d]["lower_bound"] < 0
        assert result["native_minus_disagreement"][d]["lower_bound"] > 0
        assert not result["stage2_external_passed"]
