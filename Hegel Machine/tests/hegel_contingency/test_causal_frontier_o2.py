"""Offline DEV-only O2 frontier contracts. All episode data is synthetic."""
from dataclasses import replace
import gzip
import itertools
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

PROJECT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(PROJECT / "src"),
                                str(PROJECT / "scripts/hegel_contingency"), *sys.path]):
    import compute_o2_causal_frontier as cli
    from hegel_contingency import causal_frontier_o2 as o2, tree_telemetry as telemetry


@pytest.mark.parametrize("marker", [
    "halos_eval_only", "Halos-366", "bench2drive220", "Bench2Drive_0.0.4_val",
    "replication_sealed", "unopened_confirmation", "cert_cohort",
    "fresh_selection", "Town11_Opt", "town%31%31", "CERT-COHORT",
])
def test_dev_firewall_rejects_direct_and_resolved_names(tmp_path, marker):
    destination = tmp_path / (marker + ".jsonl")
    alias = tmp_path / "dev_criticality.jsonl"
    alias.symlink_to(destination)
    for name in (destination, alias):
        with pytest.raises(ValueError, match="FIREWALL"):
            cli.validate_dev_path(name)


@pytest.mark.parametrize("marker", [
    "sealed_T", "Track N", "Bench2Drive 220", "Bench2Drive-0.0.4 val", "HALOS",
], ids=["sealed", "track", "benchmark", "validation", "evaluation"])
def test_dev_firewall_rejects_paths_and_manifest_metadata_before_shard_open(tmp_path, marker):
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(ValueError, match="FIREWALL"):
        list(cli.read_dev_episodes([missing, tmp_path / (marker + ".jsonl")]))
    manifest = dict(scenarios=[dict(root_id=0, partition="dev_criticality", tag=marker)])
    with pytest.raises(ValueError, match="FIREWALL"):
        cli.analyze_episodes(cli.read_dev_episodes([missing]), manifest=manifest)


@pytest.mark.parametrize("metadata", [{"regime": "T"}, {"partition": "unknown"}])
def test_dev_firewall_rejects_row_metadata_before_pairing(metadata):
    row = dict(root=dict(partition="dev_criticality"), **metadata)
    with pytest.raises(ValueError, match="FIREWALL"):
        cli.analyze_episodes([row])


@pytest.mark.parametrize("contamination", [
    {"partition": "replication_sealed"}, {"key": ["unopened_confirmation"]},
    {"cert_cohort": False}, {"tag": "fresh_selection"}, {"town": "/Game/Maps/Town11"},
    {"partition": "unknown"}, {"regime": "T"},
])
def test_dev_firewall_inspects_nested_content(tmp_path, contamination):
    path = tmp_path / "dev_criticality.jsonl.gz"
    episode = next(_episodes(1))
    episode["run"]["metadata"] = contamination
    with gzip.open(path, "wt") as stream:
        stream.write(json.dumps(episode) + "\n")
    with pytest.raises(ValueError, match="FIREWALL"):
        list(cli.read_dev_episodes([path]))


def test_mixed_manifest_rejected_before_shard_open(tmp_path):
    manifest = tmp_path / "dev_criticality.json"
    manifest.write_text(json.dumps(dict(scenarios=[dict(partition="dev_criticality"),
                                                    dict(partition="replication_sealed")])))
    receipt, ledger = tmp_path / "receipt.json", tmp_path / "ledger.json"
    with pytest.raises(ValueError, match="FIREWALL"):
        cli.main(["--manifest", str(manifest), "--shard", str(tmp_path / "nonexistent.jsonl"),
                  "--output", str(receipt), "--ledger", str(ledger)])
    assert not receipt.exists() and not ledger.exists()


def _episode_run(regime, depth):
    """Translation-only straight road with separate decision and applied clocks."""
    present, rear = regime in ("E", "E_R"), regime in ("R", "E_R")
    timeline = dict(observation_start_frame=30, launch_frame=123 if present else None,
                    first_los_frame=125 if present else None,
                    rear_response_delay_s=1.3 if rear else None)
    decisions, snapshots = [], []
    x = 0.
    for t in range(162):
        frame = 30 + t
        v = 13. - (depth if 55 <= t < 85 else 0.)
        u = dict(gear=1, brake=depth * .1 if t in (69, 70) else 0.,
                 steer=-depth * .01 if t in (69, 160) else 0., throttle=0.)
        ego = dict(speed_mps=v, accel_mps2=0., lateral_offset_m=0.)
        front = [dict(kind="occluder", gap_m=70.75 - x, lateral_m=3.5, speed_mps=0.)] if x < 70.75 else []
        back = [dict(kind="vehicle", gap_m=20., lateral_m=0., speed_mps=13.)] if rear else []
        observation = dict(ego=ego, visible_front_tracks=front, visible_rear_tracks=back,
                           visible_side_tracks=[])
        if t < 161:
            phase = "BASE"
            if depth and 55 <= t < 125:
                phase = "COMMITTED" if t < 105 else "RECOVERING"
            decisions.append(dict(frame=frame, applied_frame=frame + 1, observation=observation,
                                  receipt=dict(u_applied=u, phase=phase)))

        def actor(n, station, y, half_length, width, speed):
            return dict(frame=frame, actor_id=n, x=station, y=y, z=0., yaw=0., vx=speed,
                        vy=0., vz=0., extent=[half_length, width / 2, 1.], box_offset=[0.] * 3,
                        command=u if n == 1 else {})

        y = max(-3., 3.5 - 2.4 * max(t - 93, 0) * .05) if present else 3.5
        actors = [actor(1, x, 0., 2., 2., v), actor(2, 80.5, y, .4, .8, 0.),
                  actor(3, 75.5, 3.5, 2.75, 2., 0.)]
        if rear:
            actors.append(actor(4, x - 24., 0., 2., 2., 13.))
        snapshots.append(dict(frame=frame, actors=actors))
        x += v * .05
    ids = dict(ego=1, pedestrian=2, van=3)
    if rear:
        ids["rear"] = 4
    return dict(timeline=timeline, decisions=decisions, snapshots=snapshots, actors=ids,
                prehistory_s=3.5, controller_speed_limit_mps=13., origin_m=.5, reference_m=46.,
                follower_response_delay_s=1.3 if rear else None, origin_frame=30,
                follower_cohort="continuous_gap_delayed", source_manifest_digest="a" * 64)


def _episodes(count):
    # Share immutable tick data. Each scenario still has its own join keys and verdicts.
    traces = {}
    arms = {"B0": 0., "B0_emg": 0., "empty_v3_T1": .25, "V4.2": .5, "V5_full": 1.}
    for rid in range(count):
        root = dict(root_id=rid, root_uid=f"root-{rid}", family_uid=f"family-{rid // 4}",
                    variant_uid=f"variant-{rid}", criticality_stratum="S0", prehistory_s=3.5,
                    partition="dev_criticality", mechanism="occ_ped_dart", town="Town12",
                    criticality_profile=dict(ego_speed_mps=13., obs_delay_s=0., ped_speed_mps=2.4))
        for regime, arm in itertools.product(("N", "E", "E_R", "R"), arms):
            key = (regime, arms[arm] * (1. + .25 * (rid % 2)))
            if key not in traces:
                traces[key] = _episode_run(*key)
            hit = regime in ("E", "E_R") and rid % 2 == 0 and arm in ("B0", "B0_emg")
            run = dict(traces[key], collisions=[dict(frame=153, other_actor_id=2)] if hit else [])
            if arm not in ("B0", "B0_emg"):
                run["config"] = dict(library_version="v3", enable_owned_revision=arm != "empty_v3_T1",
                                     enable_protective_handoff=arm != "empty_v3_T1",
                                     enable_v5_unified_initiation=arm == "V5_full")
                arm = "HEGEL_TREE"
            metrics = dict(completed=True, legal=True, script_executed=True, follower_tracking_ok=True,
                           timeout=False, ticks=161)
            yield dict(root_id=rid, root=root, mechanism=root["mechanism"], timing="exogenous",
                       arm=arm, regime=regime, status="PASS", safe=not hit, metrics=metrics, run=run)


def test_84_root_paired_ledger_and_archived_controller_counts():
    roots, controllers, ledger = cli.analyze_episodes(_episodes(84))
    assert len(roots) == len(ledger) == 84
    assert {r["root_id"] for r in ledger} == set(range(84))
    assert {r["family_uid"] for r in ledger} == {f"family-{i}" for i in range(21)}
    assert controllers["B0_emg"]["K"] == 42
    assert controllers["V5_full"]["K"] == controllers["empty_v3_T1"]["K"] == 84
    assert controllers["V5_full"]["eligible"] and controllers["V5_full"]["rear_eligible"]
    assert not controllers["B0_emg"]["eligible"]
    for row in ledger:
        assert row["root_uid"] == f"root-{row['root_id']}"
        assert row["variant_uid"] == f"variant-{row['root_id']}"
        assert row["criticality_stratum"] == "S0"
        for key in ("paired_E_status", "paired_ER_status"):
            assert row[key]["B0_emg"]["safe"] == bool(row["root_id"] % 2)
            assert row[key]["V5_full"]["safe"] is True
        assert row["gear"] == 1
        assert row["earliest_verified_clear_tick"] == 98  # V5 reaches B0's tick-95 station later
        assert row["actual_release_tick"] == 105
        delta = .5 * (1. + .25 * (row["root_id"] % 2))
        distance = delta * 30 * .05
        assert row["delta_speed_deficit_m"] == pytest.approx(distance)
        # Tick 70 is excluded from the legacy effort, tick 160 from the fixed speed sum.
        assert row["delta_prehistory_brake_s"] == pytest.approx(delta * .1 * .05)
        assert row["delta_prehistory_steer_s"] == pytest.approx(delta * .01 * .05)
        legacy = (distance / 13. + delta * .11 * .05) / 7.85
        full = (30. / 13. + 2 * .11) * delta / 161.
        for name, expected in (("legacy_burden", legacy), ("full_horizon_burden", full)):
            assert row[name + "_b0"] == 0.
            assert row[name + "_v5"] == pytest.approx(2 * expected, abs=1e-12)
            assert row[name + "_v42"] == pytest.approx(expected, abs=1e-12)
            assert row["delta_" + name] == pytest.approx(expected, abs=1e-12)
    difference = controllers["V5_full"]["c_n"] - controllers["V4.2"]["c_n"]
    assert math.fsum(r["delta_legacy_burden"] for r in ledger) == pytest.approx(84 * difference, abs=1e-12)


def test_cli_rejects_partial_duplicate_and_contradictory_archives():
    rows = list(_episodes(1))
    for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], safe=False)] + rows[1:]):
        with pytest.raises(ValueError):
            cli.analyze_episodes(invalid, expected_roots=1)


def test_cli_rejects_mixed_stacks_missing_los_and_mismatched_reference():
    rows = list(_episodes(1))
    emergency = next(row for row in rows if row["arm"] == "B0" and row["regime"] == "E")
    run = emergency["run"]
    for change in (dict(source_manifest_digest="c" * 64), dict(controller_speed_limit_mps=15.),
                   dict(timeline=dict(run["timeline"], first_los_frame=None))):
        invalid = [dict(row, run=dict(run, **change)) if row is emergency else row for row in rows]
        with pytest.raises(ValueError):
            cli.analyze_episodes(invalid, expected_roots=1)


def test_cli_raw_dev_archive(tmp_path):
    path = tmp_path / "dev_criticality.jsonl.gz"
    receipt, ledger = tmp_path / "receipt.json", tmp_path / "ledger.json"
    with gzip.open(path, "wt") as stream:
        failed = dict(next(_episodes(1)), status="FAIL", attempt_uid="retry-1")
        stream.write(json.dumps(failed) + "\n")
        for row in _episodes(1):
            stream.write(json.dumps(row) + "\n")
    roots, _, _ = cli.analyze_episodes(cli.read_dev_episodes([path]), expected_roots=1)
    root, = roots
    assert root.sightline_m == pytest.approx(95 * 13 * .05)
    assert root.hazard_onset_tick == 93
    assert root.follower_gap_m == pytest.approx(20.)
    assert root.follower_speed_mps == 13.
    assert root.follower_delay_s == 1.3
    assert not root.m_safe and not root.b0_safe
    assert cli.main(["--shard", str(path), "--expected-roots", "1", "--output", str(receipt),
                     "--ledger", str(ledger)]) == 0
    result = json.loads(receipt.read_text())
    audit = result["archive"]
    assert audit["roots"] == 1
    assert [f["attempt_uid"] for f in audit["retained_failures"]] == ["retry-1"]
    assert len(json.loads(ledger.read_text())) == 1
    regime = result["regimes"][o2.R7]
    witness = regime["without_ER"]["witnesses"][0]["safe"]
    replay = o2.replay_witness(result["roots"][0], regime["model"], witness, bind_rear=False)
    assert replay.legacy == regime["without_ER"]["curve"][1]["U_bank"]
    witness["post_reveal_recourse"]["release_tick"] += 1
    with pytest.raises(ValueError, match="replay mismatch"):
        o2.replay_witness(result["roots"][0], regime["model"], witness, bind_rear=False)


def _root(rid=0, *, gear=1, lag=0., entry=116, end=153, m_safe=False, completion=101.):
    motion = telemetry.reference_motion(dict(
        prehistory_s=3.5, completed=True, decisions=[
            dict(observation=dict(ego=dict(speed_mps=13., accel_mps2=0.)),
                 receipt=dict(u_applied=dict(brake=0., steer=0.)))] * 157))
    return o2.Root(
        root_id=rid, root_uid=f"root-{rid}", family_uid=f"family-{rid // 4}",
        variant_uid=f"variant-{rid}", criticality_stratum={0.: "S0", .15: "S1", .30: "S2"}[lag],
        gear=gear, mechanism="occ_ped_dart", b0_motion=motion, v_ref=13., m_safe=m_safe,
        b0_safe=m_safe, m_er_safe=m_safe, obs_delay_s=lag, sightline_m=71.,
        hazard_near_m=78., hazard_far_m=78.8, hazard_onset_tick=90,
        hazard_y_m=tuple(3. if t < entry else 0. if t <= end else -3. for t in range(311)),
        hazard_radius_m=.4, occ_near_m=72., occ_y_m=3.5, follower_gap_m=25.,
        follower_speed_mps=13., follower_delay_s=1.3, completion_m=completion)


def test_registered_objectives_and_normalized_applied_braking():
    root = _root(gear=0)
    trial = o2.evaluate_action(root, o2.Action(45, 6.5))
    motion = o2.trial_motion(root, trial.benign)
    base = root.b0_motion
    fixed = telemetry.compute_fixed_horizon_burden(base, motion, horizon_ticks=87)
    assert fixed["horizon_seconds"] == 7.85
    assert fixed["horizon_ticks"] == 157 and fixed["prehistory_ticks"] == 70
    assert trial.legacy == pytest.approx(telemetry.compute_legacy_profile_burden(
        base, motion, v_ref=root.v_ref), abs=1.e-12)
    deficit = math.fsum(max(0., 13. - v) * .05 for v in trial.benign.v[:157])
    effort = math.fsum(max(0., -a) / 3.65 for a in trial.benign.a[:70]) * .05
    assert effort > 0
    assert trial.legacy == pytest.approx((deficit / 13. + effort) / 7.85, abs=1.e-12)
    assert trial.full == telemetry.compute_full_horizon_burden(base, motion)["full_horizon_scalar"]
    assert trial.full > trial.legacy


def test_exact_action_bank_and_nonmonotone_slowdown_preservation():
    bank = o2.action_bank()
    assert len(bank) == len(set(bank)) == 161
    assert o2.Action() in bank
    assert {(a.onset_tick, a.dv) for a in bank if a.capped} == set(itertools.product(
        (40, 45, 50, 55, 58, 60, 62, 65, 68, 70), (1., 2., 3., 4., 4.5, 5.5, 6.5, 8.)))
    # Synthetic analogue of the r20/E crossing window, with no root-ID logic.
    root = _root(20, entry=126, end=154, m_safe=True)
    actions = [o2.Action(55, .5 * i) for i in range(17)]
    trials = [o2.evaluate_action(root, a) for a in actions]
    assert [t.status for t in trials] == ["SAFE"] + ["TRAP"] * 12 + ["SAFE"] * 4
    assert not any(t.admissible(root, False) for t in trials[1:13])
    result = o2.compute_frontier([root], bank=actions)["regimes"][o2.R7]
    assert result["without_ER"]["curve"][0]["safe_root_ids"] == [20]
    assert result["without_ER"]["curve"][1]["U_bank"] == 0.
    assert o2.relaxation(root)["cost"] == 0.
    assert o2.relaxation(replace(root, m_safe=False))["reason"] == "pass_before_relaxed"


@pytest.mark.parametrize("lag,ticks", [(0., 0), (.15, 3), (.30, 6)])
def test_reveal_uses_candidate_prefix_and_full_pending_fifo(lag, ticks):
    root = _root(lag=lag)
    coasting = o2.evaluate_action(root, o2.Action())
    trial = o2.evaluate_action(root, o2.Action(62, 1., True))
    n, e = trial.benign, trial.emergency
    d = n.delivery
    assert d == e.delivery > coasting.benign.delivery == 110 + ticks
    assert n.x[d - ticks - 1] < root.sightline_m <= n.x[d - ticks]
    assert n.a[:d + 6] == e.a[:d + 6]
    assert n.a[d + 6:] != e.a[d + 6:]
    assert all(t < d for t in n.pulses)
    assert trial.e_safe and not trial.er_safe
    assert trial.admissible(root, False) and not trial.admissible(root, True)


def test_two_regime_jerk_and_actuation_delay():
    for gear, high in [(0, 3.65), (1, 6.)]:
        root = _root(gear=gear)
        brake = o2.evaluate_action(root, o2.Action(40, 8.)).benign
        assert brake.a[:46] == [0.] * 46
        assert brake.a[46] < 0.
        assert min(brake.a) == pytest.approx(-high)
        assert min(brake.v) == pytest.approx(5.)
        emergency = o2.evaluate_action(root, o2.Action(62, 1., True)).emergency
        assert min(emergency.a) == pytest.approx(-6.)
        for trace in (brake, emergency):
            assert min(trace.v) >= 0 and max(trace.v) <= 13.
            assert min(a for a, v in zip(trace.a, trace.v) if v > 6.) >= -high - 1.e-12
            assert max(trace.a) <= 3.
            for t, a in enumerate(trace.a):
                assert abs(a - (trace.a[t - 1] if t else 0.)) <= .5 + 1.e-12
                assert trace.v[t + 1] == pytest.approx(trace.v[t] + a * .05, abs=1.e-12)
                assert trace.x[t + 1] == pytest.approx(
                    trace.x[t] + .025 * (trace.v[t] + trace.v[t + 1]), abs=1.e-12)


def test_capped_recovers_progress_and_every_pulse_has_executable_backup():
    root = _root()
    binary = o2.compute_frontier([root], bank=o2.action_bank(include_capped=False))
    result = o2.compute_frontier([root])
    regime = result["regimes"][o2.R7]
    point = regime["without_ER"]["curve"][1]
    assert 0 < point["L"] <= point["U_bank"] < binary["regimes"][o2.R7]["without_ER"]["curve"][1]["U_bank"]
    assert regime["with_ER"]["curve"][1]["U_bank"] > point["U_bank"]
    witness = regime["without_ER"]["witnesses"][0]["safe"]
    action = witness["common_prefix_action"]
    assert action["mode"] == "CAPPED_RECOVERY" and action["issued_pulses"]
    winner = o2.evaluate_action(root, o2.Action(action["onset_tick"], action["dv"], True))
    n = winner.benign
    for t in n.pulses:
        j = t + 6
        assert n.a[j] > 0.
        stop = o2._backup(n.v[j + 1], n.a[j], root.high_brake)
        assert n.x[j + 1] + stop + root.half <= root.hazard_near_m + 1.e-12
    assert witness["minimum_legacy_burden"] == point["U_bank"]
    assert witness["optimality_gap"] == pytest.approx(point["U_bank"] - point["L"])
    assert witness["first_distinguishing_observation"]["delivery_tick"] == n.delivery
    assert set(witness["physical_feasibility_witness"]) >= {"E", "E_R", "N", "R"}
    assert witness["post_reveal_recourse"]["E"] == "BRAKE_UNTIL_CLEAR"
    for key in ("model_and_action_class_digest", "information_set_digest", "world_membership_digest"):
        assert len(witness[key]) == 64


def test_r8_ray_and_strict_livelock_are_distinct():
    root = _root(lag=.15)
    ray = o2.evaluate_action(root, o2.Action(), o2.RAY)
    assert ray.benign.age_shift == pytest.approx(13. * .30)
    assert ray.benign.reserve >= 0 and ray.benign.release > ray.benign.delivery
    assert ray.benign.complete
    r8 = o2.compute_frontier([root], bank=[o2.Action()])["regimes"][o2.R8]
    strict = r8[o2.STRICT]
    assert r8[o2.RAY]["livelock_roots_count"] == 0
    assert strict["livelock_roots_count"] == 1
    proof, = strict["livelock_certificates"]
    assert proof["feasible_completing_policies"] == 0
    assert proof["max_ego_station_before_retirement_m"] < min(
        proof["required_rear_clear_ego_station_m"], proof["completion_m"])
    assert all(p["status"] == "infeasible" and p["U_bank"] is None
               for p in strict["with_ER"]["curve"])
    assert o2.livelock_certificate(replace(root, empty_road=False)) is None
    assert o2.livelock_certificate(replace(root, completion_m=40.)) is None
    assert o2.livelock_certificate(replace(root, occ_near_m=None)) is None


def test_multistratum_frontier_every_k_with_and_without_rear():
    roots = [_root(i, gear=i % 2, lag=(0., .15, .3)[i % 3]) for i in range(6)]
    bank = [o2.Action(), o2.Action(62, 1., True), o2.Action(40, 8.),
            o2.Action(50, 8.), o2.Action(70, 8., True)]
    controller = dict(K=6, c_n=.6, eligible=True, rear_eligible=True)
    result = o2.compute_frontier(roots, bank=bank, controllers={"example": controller})
    assert json.dumps(result, allow_nan=False)
    for model in (result["regimes"][o2.R7], result["regimes"][o2.R8][o2.RAY]):
        for condition in ("without_ER", "with_ER"):
            curve = model[condition]["curve"]
            assert [p["K"] for p in curve] == list(range(7))
            for p in curve:
                assert 0. <= p["L"] <= p["U_bank"] <= p["U_controller"]
                assert p["bank_le_controller"] and p["achieved_K"] >= p["K"]
                if condition == "with_ER":
                    assert p["delta_ER_vs_M"] >= 0
            for name in ("L", "U_bank"):
                costs = [p[name] for p in curve]
                assert costs == sorted(costs)
    assert result["regimes"][o2.R8][o2.STRICT]["livelock_roots_count"] == 6


def test_sorted_unit_gain_dp_matches_exhaustive_twin_policies():
    roots = [_root(i, gear=0, completion=145., end=end) for i, end in enumerate((153, 164, 179))]
    bank = [o2.Action(40, 8.), o2.Action(55, 8., True), o2.Action(62, 1., True)]
    panel = o2.compute_frontier(roots, bank=bank)["regimes"][o2.R7]
    curve = panel["without_ER"]["curve"]
    choices = [[t for a in bank if (t := o2.evaluate_action(r, a)).admissible(r, False)]
               for r in roots]
    for k, point in enumerate(curve):
        feasible = [math.fsum(t.legacy for t in combination) / len(roots)
                    for combination in itertools.product(*choices)
                    if sum(t.e_safe for t in combination) >= k]
        assert point["U_bank"] == min(feasible)
        expected = math.fsum(sorted(o2.relaxation(r)["cost"] for r in roots)[:k]) / len(roots)
        assert point["L"] == pytest.approx(expected)
    assert curve[0]["U_bank"] < curve[-1]["U_bank"]
    # A timeout on a protected root is forbidden even at target zero.
    protected = replace(roots[0], m_safe=True)
    assert not o2.evaluate_action(protected, bank[-1]).admissible(protected, False)


@pytest.mark.parametrize("lower,upper,label", [
    (.05000001, .06, "INCOMPATIBLE_UNDER_RELAXATION"),
    (.05, .05, "FEASIBLE_IN_BANK_SYNTHESIS_GAP"),
    (.05, .05000001, "UNRESOLVED_RELAXATION_VS_BANK"),
    (None, None, "INFEASIBLE_AT_K81"),
])
def test_k81_classification(lower, upper, label):
    assert o2.classify_k81(lower, upper) == label


def test_84_root_frontier_all_targets_and_strict_infeasibility():
    roots = [_root(i, m_safe=True, entry=126) for i in range(84)]
    result = o2.compute_frontier(roots, bank=[o2.Action()])
    regime = result["regimes"][o2.R7]["with_ER"]
    assert regime["K_M"] == 84
    assert [p["K"] for p in regime["curve"][79:]] == [79, 80, 81, 82, 83, 84]
    assert regime["decision_at_K81"] == "FEASIBLE_IN_BANK_SYNTHESIS_GAP"
    assert result["regimes"][o2.R8][o2.STRICT]["without_ER"]["decision_at_K81"] == "INFEASIBLE_AT_K81"


def test_invalid_trajectory_and_duplicate_root_rejected():
    with pytest.raises(ValueError):
        replace(_root(), obs_delay_s=.1)
    with pytest.raises(ValueError):
        _root(gear=2)
    with pytest.raises(ValueError):
        replace(_root(), hazard_y_m=(math.nan,))
    with pytest.raises(ValueError):
        o2.compute_frontier([_root(), _root()])


def test_guard_against_an_invalid_lower_bound():
    with patch.object(o2, "relaxation", return_value={"cost": 1.}):
        with pytest.raises(AssertionError, match="invalid O2 relaxation"):
            o2.compute_frontier([_root()], bank=[o2.Action(40, 8.)])



def test_measured_point_cannot_be_promoted_to_unsupported_model_bound():
    cheap = dict(K=1, c_n=.001, eligible=True, rear_eligible=True)
    result = o2.compute_frontier([_root()], controllers={"cheap": cheap},
                                 bank=[o2.Action(50, 8.)])
    r7 = result["regimes"][o2.R7]["without_ER"]["curve"][1]
    assert r7["achieved_controller_cost"] == .001 < r7["U_bank"]
    assert r7["bank_le_controller"] is False and r7["U_controller"] is None
    strict = result["regimes"][o2.R8][o2.STRICT]["without_ER"]["curve"][1]
    assert strict["achieved_controller_cost"] == .001
    assert strict["U_controller"] is None and strict["bank_le_controller"] is None


def test_nonempty_road_requires_a_positive_stationary_return_for_strict_clearance():
    root = replace(_root(), empty_road=False)
    assert not o2.evaluate_action(root, o2.Action(), o2.STRICT).benign.complete
    for station, completed in [(79., False), (108., True)]:
        candidate = replace(root, stationary_return_m=station)
        assert o2.evaluate_action(candidate, o2.Action(), o2.STRICT).benign.complete is completed


def test_benign_swept_collision_and_van_block_feasibility():
    # The actor crosses the entire lane between decisions. Both endpoint
    # latitudes are clear, so a tick-only overlap test would miss contact.
    root = _root(entry=126, m_safe=True)
    geometry = dict(hazard_near_m=78., hazard_far_m=79., hazard_radius_m=.4,
                    hazard_y_m=(3.,) * 121 + (-3.,), hazard_dx_m=())
    candidate = replace(root, benign_geometry=geometry)
    trial = o2.evaluate_action(candidate, o2.Action())
    assert trial.e_safe and trial.benign_margin < 0.
    assert not trial.admissible(candidate, False)
    blocked = replace(root, occ_y_m=1.8)
    assert o2.evaluate_action(blocked, o2.Action()).contact


def test_relaxed_support_bound_and_missing_observation_branch():
    root = _root()
    solution = o2.relaxation(root)
    assert solution["support_gap"] < 1.e-12
    assert solution["onset_s"] / .05 != round(solution["onset_s"] / .05)
    assert solution["stop_travel_m"] == pytest.approx(78. - root.half - 71.)
    # The common trajectory has not distinguished the twin by the last
    # occupied tick. Distance lost by that tick is still necessary.
    late = replace(root, hazard_onset_tick=155, hazard_y_m=(3.,) * 155 + (0.,), obs_delay_s=.3,
                   hazard_near_m=100., hazard_far_m=100.8)
    undelivered = o2.relaxation(late)
    assert undelivered["reason"] == "undelivered_at_lane_exit"
    assert undelivered["cost"] == pytest.approx((13. * 156 * .05 - 97.6) / (13. * 7.85))


def test_all_input_paths_checked_before_opening_any_shard(tmp_path):
    with pytest.raises(ValueError, match="FIREWALL"):
        list(cli.read_dev_episodes([tmp_path / "missing.jsonl", tmp_path / "Town%2531%2531.jsonl"]))
    with pytest.raises(ValueError, match="FIREWALL"):
        list(cli.read_dev_episodes([], "unopened_confirmation"))
    # The frozen source inventory contains this filename. Other uses of it
    # do not qualify for the narrow code-digest exception.
    episode = next(_episodes(1))
    episode["seal"] = dict(code_commit=cli.TURN12, sources={"cert_cohort_adapter.py": "0" * 64})
    with pytest.raises(ValueError, match="FIREWALL"):
        cli.analyze_episodes([episode], expected_roots=1)
