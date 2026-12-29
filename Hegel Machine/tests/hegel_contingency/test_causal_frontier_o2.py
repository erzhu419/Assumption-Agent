"""Offline O2 contracts using synthetic episodes and the pinned DEV receipt."""
from dataclasses import replace
import gzip
from hashlib import sha256
import itertools
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import patch

import pytest

PROJECT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(PROJECT / "src"),
                                str(PROJECT / "scripts/hegel_contingency"), *sys.path]):
    import compute_o2_causal_frontier as cli
    from hegel_contingency import causal_frontier_o2 as o2, tree_telemetry as telemetry
    from hegel_contingency.dev_criticality_v1 import STRATA


@pytest.mark.parametrize("marker", [
    "halos_eval_only", "Halos-366", "bench2drive220", "Bench2Drive_0.0.4_val",
    "replication_sealed", "unopened_confirmation", "cert_cohort",
    "fresh_selection", "Town11_Opt", "town%31%31", "CERT-COHORT",
    "devSelectionHoldout", "dev%2563ertificationSuffix", "BENCH-2-DRIVE_220",
])
def test_dev_firewall_rejects_direct_and_resolved_names(tmp_path, marker):
    assert cli.validate_dev_path is o2.validate_dev_path
    destination = tmp_path / (marker + ".jsonl")
    alias = tmp_path / "dev_criticality.jsonl"
    alias.symlink_to(destination)
    for name in (destination, alias):
        with pytest.raises(ValueError, match="FIREWALL"):
            cli.validate_dev_path(name)


@pytest.mark.parametrize("marker", [
    "selection", "selection_v3", "selection_v4", "certification", "replication_sealed",
    "unopened_confirmation", "SELECTION-v12", "selection%255fv4", "selectionHoldout",
])
def test_sealed_partition_never_opened(tmp_path, marker):
    with patch("builtins.open") as plain, patch.object(gzip, "open") as compressed:
        for suffix in (".jsonl", ".jsonl.gz"):
            paths = [tmp_path / "discover" / "first.jsonl", tmp_path / marker / ("data" + suffix)]
            with pytest.raises(ValueError, match="FIREWALL"):
                list(cli.read_dev_episodes(paths))
        plain.assert_not_called()
        compressed.assert_not_called()


@pytest.mark.parametrize("name", [
    "v5_dev_ablation_a7c6ba6/crit_v1", "discover", "dev_stress", "dev_criticality",
    "compute_o2_causal_frontier.py", "t15_o2_v2_shared_frontier_dev_crit_receipt.json",
])
def test_valid_dev_paths_pass_firewall(tmp_path, name):
    assert cli.validate_dev_path(tmp_path / name) == tmp_path / name


def test_turn12_source_pins_apply_only_to_exact_dev_seal_entries():
    sources = {
        "cert_cohort_adapter.py": "c04b87ce1d3b227b1a1c4e2a07d904970d1fcc9b848eae4ac2ec27e30cba5c5b",
        "track_n_vad.py": "9a6301c982618e39809fb1525e23fa1f2de147006a468d9249ab3264296d1f0c",
        "certification.py": "95294b81e29ca09f61cdd782ed0f5633b92792155d1dc4f8c623525364b656de",
        "selection_v3.py": "4c788f8e0c3cf9f89d3cab3c463cee77d985e6f721b741557b2f88e925fe2a0b",
    }
    partition = "dev_criticality"
    row = dict(root=dict(partition=partition), seal=dict(code_commit=cli.TURN12, sources=sources))
    cli._check_document(row, partition, episode=True)
    for name, digest in sources.items():
        for invalid in (dict(row, seal=dict(code_commit=cli.TURN12, sources={name: "0" * 64})),
                        dict(row, seal=dict(code_commit="0" * 40, sources={name: digest})),
                        dict(row, extra={name: digest}), dict(row, input_path=name)):
            with pytest.raises(ValueError, match="FIREWALL"):
                cli._check_document(invalid, partition, episode=True)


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
                                  receipt=dict(u_applied=u, u_selected=u.copy(), phase=phase)))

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
            row["seal"] = dict(code_commit=cli.TURN12, sources=cli.TURN12_SOURCE_HASHES,
                               settings=row["run"].get("config", {}))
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
    # Exercise the reduced-panel API separately from the publication CLI.
    v2 = json.loads(json.dumps(o2.compute_frontier_v2(
        roots, controllers=result["controllers"], archive=result["archive"], bank=[o2.Action()])))
    assert v2["version"] == "o2-longitudinal/2"
    assert v2["archive"] == result["archive"]
    assert v2["provenance"]["source_archive_executable_commit"] == cli.TURN12
    assert o2.verify_o2_v2_receipt_consistency(v2)["without_ER"]["checked_members"] == 1
    assert v2["achieved_controller_points"] == result["controllers"]
    assert set(v2["regimes"][o2.R8][o2.RAY]) == {o2.EXACT, o2.UNKNOWN, o2.WORST}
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

    # A verifier rejection must precede even the v1 and ledger writes.
    outputs = [tmp_path / name for name in ("other.json", "ledger2.json", "bad.json")]
    with patch.dict(os.environ, HEGEL_CODE_COMMIT="d" * 40), patch.object(
            o2, "verify_o2_v2_receipt_consistency", wraps=o2.verify_o2_v2_receipt_consistency) as verify:
        with pytest.raises(ValueError, match="84-root"):
            cli.main(["--shard", str(path), "--expected-roots", "1", "--output", str(outputs[0]),
                      "--ledger", str(outputs[1]), "--v2-output", str(outputs[2])])
        assert verify.call_args.kwargs == dict(strict_publication=True, expected_archive_commit=cli.TURN12,
                                               expected_analysis_commit="d" * 40, require_clean_commit_blob=True)
        assert verify.call_args.args[0]["provenance"]["analysis_executable_commit"] == "d" * 40
    assert not any(path.exists() for path in outputs)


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


@pytest.fixture(scope="module")
def dev_receipt():
    path = PROJECT / "docs/hegel_contingency/turn14_receipts/t14_o2_causal_frontier_dev_crit_receipt.json"
    data = json.loads(cli.validate_dev_path(path).read_bytes())
    assert data["archive"]["partition"] == "dev_criticality"
    return data, {r["root_id"]: o2.root_from_receipt(r) for r in data["roots"]}


@pytest.fixture(scope="module")
def archived_v2():
    path = PROJECT / "docs/hegel_contingency/turn15_receipts/t15_o2_v2_shared_frontier_dev_crit_receipt.json"
    original = json.loads(cli.validate_dev_path(path).read_bytes())
    assert original["archive"]["partition"] == "dev_criticality"
    return original


@pytest.fixture(scope="module")
def dev_v2(archived_v2):
    original = archived_v2
    roots = [o2.root_from_receipt(r) for r in original["roots"]]
    # Retain every published primary witness in the regression bank. Re-solve
    # all branches on all 84 worlds without depending on stale class digests.
    selected = [m["action"] for branch in ("without_ER", "with_ER")
                for c in original["regimes"][o2.R7][branch]["equivalence_classes"]
                for m in c["member_actions"]]
    bank = [a for a in o2.action_bank() if a.record() in selected]
    result = o2.compute_frontier_v2(roots, bank=bank, archive=original["archive"])
    return original, json.loads(json.dumps(result, allow_nan=False))


def test_v2_provenance_and_all_shared_witnesses(dev_v2):
    original, fresh = dev_v2
    provenance = fresh["provenance"]
    assert provenance["source_archive_executable_commit"] == cli.TURN12
    assert provenance["analysis_executable_commit"] == (os.environ.get("HEGEL_CODE_COMMIT")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip())
    assert provenance["analysis_module_sha256"] == {
        Path(m.__file__).name: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (o2, cli)}
    assert provenance["information_clock_version"] == o2.INFORMATION_CLOCK_VERSION
    assert o2.INFORMATION_CLOCK_VERSION == "obs_current_applied_feedback_1tick_delayed/1"
    assert provenance["input_world_digest"] == o2.canonical_digest(fresh["roots"])
    assert provenance["action_bank_digest"] == o2.canonical_digest(fresh["actions"])
    assert provenance["solver_configuration_digest"] == o2.canonical_digest(provenance["solver_configuration"])
    assert "84" in fresh["k_flatness_note"] and "every root" in fresh["contact_veto_semantics"]
    checks = o2.verify_o2_v2_receipt_consistency(fresh)
    for branch in ("without_ER", "with_ER"):
        assert checks[branch] == dict(checked_classes=43, checked_members=84,
                                      distinct_shared_plans=1, compatible_pairs=3486)
        expected = original["regimes"][o2.R7][branch]["curve"][-1]["U_shared_bank"]
        curve = fresh["regimes"][o2.R7][branch]["curve"]
        assert [p["K"] for p in curve] == list(range(51, 85))
        assert all(p["U_shared_bank"] == expected and p["shared_achieved_K"] == 84 for p in curve)


@pytest.fixture
def small_v2():
    return o2.compute_frontier_v2(
        [_root(entry=126, completion=145.)], bank=[o2.Action(), o2.Action(62, 1., True)],
        archive=dict(partition="dev_criticality", code_commit=cli.TURN12))


@pytest.fixture(scope="module")
def archived_provenance(archived_v2):
    return o2._v2_provenance(archived_v2["roots"], archived_v2["actions"], archived_v2["archive"],
                             analysis_commit=o2._analysis_commit())


@pytest.fixture
def publication_input(archived_v2, archived_provenance):
    """Full DEV inputs for testing publication gates before the stale bank witnesses."""
    original = archived_v2
    return dict(original, provenance=archived_provenance.copy(), archive=original["archive"].copy(),
                roots=list(original["roots"]), achieved_controller_points={
                    k: point.copy() for k, point in original["achieved_controller_points"].items()})


def _publish(receipt, **pins):
    pins.setdefault("expected_analysis_commit", o2._analysis_commit())
    return o2.verify_o2_v2_receipt_consistency(receipt, strict_publication=True, **pins)


def test_publication_needs_independent_commit_pins(publication_input):
    with pytest.raises(ValueError, match="expected_analysis_commit"):
        o2.verify_o2_v2_receipt_consistency(publication_input, strict_publication=True)
    publication_input["archive"]["partition"] = "discover"
    with pytest.raises(ValueError, match="expected_archive_commit"):
        _publish(publication_input)
    with pytest.raises(ValueError, match="DEV-Criticality-21"):
        _publish(publication_input, expected_archive_commit=cli.TURN12)


@pytest.mark.parametrize("strict", [False, True])
def test_reject_placeholder_archive_even_when_pinned(publication_input, strict):
    publication_input["archive"]["code_commit"] = "0" * 40
    publication_input["provenance"]["source_archive_executable_commit"] = "0" * 40
    with pytest.raises(ValueError, match="source_archive_executable_commit"):
        o2.verify_o2_v2_receipt_consistency(publication_input, strict_publication=strict,
                                            expected_analysis_commit=o2._analysis_commit(),
                                            expected_archive_commit="0" * 40 if strict else None)


@pytest.mark.parametrize("key,pin", [
    ("analysis_executable_commit", "expected_analysis_commit"),
    ("source_archive_executable_commit", "expected_archive_commit"),
])
def test_publication_checks_git_object_even_when_pinned(publication_input, key, pin):
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=PROJECT, text=True).strip()
    for revision in ("0123456789abcdef" * 2 + "01234567", tree):
        publication_input["provenance"][key] = revision
        if pin == "expected_archive_commit":
            publication_input["archive"]["code_commit"] = revision
        with pytest.raises(ValueError, match="Git object|not a Git commit"):
            _publish(publication_input, **{pin: revision})


def test_publication_authenticates_both_committed_sources(publication_input):
    recorded = publication_input["provenance"]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    hashes = {}
    for module in (o2, cli):
        path = Path(module.__file__).resolve()
        blob = subprocess.check_output(["git", "show", f"{head}:{path.relative_to(PROJECT.parent)}"],
                                       cwd=PROJECT)
        hashes[path.name] = sha256(blob).hexdigest()
    clean = dict(recorded, analysis_executable_commit=head, analysis_module_sha256=hashes)
    o2._verify_git_revisions(clean, strict=True, require_clean_commit_blob=True)
    for name in hashes:
        forged = dict(clean, analysis_module_sha256={**hashes, name: "0" * 64})
        with pytest.raises(ValueError, match=name):
            o2._verify_git_revisions(forged, strict=True, require_clean_commit_blob=True)
    # A different real commit cannot borrow the worktree's local-edit exception.
    stale = "1b09a35e53b0768cf0d82ea09f813c6ec8095867"
    recorded["analysis_executable_commit"] = stale
    with pytest.raises(ValueError, match="analysis_module_sha256 differs"):
        _publish(publication_input, expected_analysis_commit=stale)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("commit", ["not-a-commit", "a" * 39, "z" * 40, 1,
                                    "0" * 40, "f" * 40, "b" * 40, "Aa" * 20])
def test_v2_rejects_malformed_analysis_revision(publication_input, strict, commit):
    publication_input["provenance"]["analysis_executable_commit"] = commit
    with pytest.raises(ValueError, match="analysis_executable_commit"):
        o2.verify_o2_v2_receipt_consistency(publication_input, strict_publication=strict,
                                            expected_analysis_commit=commit if strict else None)


@pytest.mark.parametrize("key", ["analysis_executable_commit", "source_archive_executable_commit"])
def test_v2_publication_rejects_null_and_wrong_revision(publication_input, key):
    for value in (None, "3" * 40, "12ab" * 10):
        publication_input["provenance"][key] = value
        if key == "source_archive_executable_commit":
            publication_input["archive"]["code_commit"] = value
        with pytest.raises(ValueError, match=key):
            _publish(publication_input)


@pytest.mark.parametrize("field", ["input_world_digest", "action_bank_digest",
                                   "information_clock_version", "analysis_module_sha256",
                                   "solver_configuration_digest"])
def test_v2_publication_rejects_changed_provenance(publication_input, field):
    publication_input["provenance"][field] = "0" * 64
    with pytest.raises(ValueError, match=field):
        _publish(publication_input)


def test_v2_publication_binds_external_inputs_and_canonical_bank(publication_input, small_v2):
    verify = o2.verify_o2_v2_receipt_consistency
    for pin in ("expected_world_digest", "expected_bank_digest"):
        with pytest.raises(ValueError, match="unexpected O2"):
            _publish(publication_input, **{pin: "0" * 64})
    publication_input["actions"] = small_v2["actions"]
    publication_input["provenance"]["action_bank_digest"] = o2.canonical_digest(small_v2["actions"])
    with pytest.raises(ValueError, match="161-action"):
        _publish(publication_input, expected_world_digest=o2.canonical_digest(publication_input["roots"]),
                 expected_bank_digest=o2.canonical_digest(small_v2["actions"]))
    with pytest.raises(ValueError, match="source_archive_executable_commit"):
        _publish(publication_input, expected_archive_commit="4" * 40)
    small_v2["regimes"][o2.R7]["model"]["regime"] = o2.STRICT
    with pytest.raises(ValueError, match="solver model"):
        verify(small_v2)


@pytest.mark.parametrize("digest", [None, "0" * 64, "0123456789abcdef" * 4])
def test_publication_pins_dev_manifest(publication_input, digest):
    publication_input["archive"]["source_manifest_digest"] = digest
    with pytest.raises(ValueError, match="source_manifest_digest"):
        _publish(publication_input)


@pytest.mark.parametrize("field", ["root_id", "family_uid", "variant_uid", "mechanism",
                                   "criticality_stratum", "order", "root_uid", "metadata"])
def test_publication_rejects_world_changes_even_with_new_digest(publication_input, field):
    roots = publication_input["roots"]
    if field == "order":
        roots[0], roots[1] = roots[1], roots[0]
    else:
        first = roots[0].copy()
        first[field] = (dict(first[field], v5_gear_tick=999) if field == "metadata"
                        else 1000 if field == "root_id" else "fabricated")
        roots[0] = first
    digest = o2.canonical_digest(roots)
    publication_input["provenance"]["input_world_digest"] = digest
    with pytest.raises(ValueError, match="panel identities|root inputs or metadata"):
        _publish(publication_input, expected_world_digest=digest)


@pytest.mark.parametrize("arm,field,value", [
    ("B0", "K", -1), ("V5_full", "K", 85), ("V5_full", "K", True),
    ("V4.2", "c_n", 10.1), ("V4.2", "c_n", -.1), ("B0_emg", "K", 50),
    ("V5_full", "K", 80), ("V5_full", "c_n", .01),
])
def test_publication_rejects_fabricated_controller_points(publication_input, arm, field, value):
    publication_input["achieved_controller_points"][arm][field] = value
    with pytest.raises(ValueError, match="controller"):
        _publish(publication_input)


def test_publication_requires_real_replays_even_with_forged_counts(publication_input):
    audit = o2.m_safe_discrepancy_audit(o2.root_from_receipt(r) for r in publication_input["roots"])
    publication_input["m_safe_discrepancy_audit"] = audit
    assert audit["n_discrepancy_roots"] == 20 and audit["n_measured_attribution_roots"] == 0
    with pytest.raises(ValueError, match="complete measured factorial"):
        _publish(publication_input)
    audit["n_measured_attribution_roots"] = 20
    audit["factorial_attribution_summary"].update(total_replays=320, missing_root_ids=[])
    with pytest.raises(ValueError, match="complete measured factorial"):
        _publish(publication_input)


def _synthetic_emergency_trace(root):
    """Use the producer's complete schema with a short, high-speed brake pulse."""
    run = dict(_episode_run("E", 0.), collisions=[])
    x, speed = 0., root.b0_motion.speed_mps[0]
    for t, snapshot in enumerate(run["snapshots"]):
        ego = snapshot["actors"][0]
        ego.update(x=x, vx=speed, pitch=0.)
        ego["extent"][0] = root.half
        if t < len(run["decisions"]):
            step = run["decisions"][t]
            step["observation"]["ego"]["speed_mps"] = speed
            pedal = float(95 <= t < 105)
            receipt = step["receipt"]
            receipt["u_applied"]["brake"] = pedal
            receipt.update(u_selected=receipt["u_applied"].copy(), emergency_active=bool(pedal))
            x += speed * o2.DT
            speed -= .25 * pedal
    return cli._emergency_trace(run, "occ_ped_dart")


@pytest.fixture
def controlled_publication_input(publication_input):
    # Synthetic identities and traces are never treated as archived observations.
    records = publication_input["roots"]
    roots = [o2.root_from_receipt(r) for r in records]
    ids = {r["root_id"] for r in o2.m_safe_discrepancy_audit(roots)["roots"]}
    for i, root in enumerate(roots):
        trace = _synthetic_emergency_trace(root) if root.root_id in ids else root.b0_emg_trace
        # r77 alone has 350 samples, more than one arm can supply.
        records[i] = dict(records[i], b0_emg_trace=trace, brake_samples=[
            dict(s, arm=("V4.2", "V5_full")[j % 2], root_uid=root.root_uid, interval_end_tick=j // 2 + 1)
            for j, s in enumerate(root.brake_samples)])
    roots = [o2.root_from_receipt(r) for r in records]
    publication_input["provenance"]["input_world_digest"] = o2.canonical_digest(records)
    publication_input["m_safe_discrepancy_audit"] = o2.m_safe_discrepancy_audit(roots)
    publication_input["braking_sensitivity"] = o2._braking_sensitivity(roots, o2.calibrate_braking(roots))
    return publication_input


def _synthetic_pins(receipt):
    records = {r["root_id"]: r for r in receipt["roots"]}
    ids = sorted(row["root_id"] for row in receipt["m_safe_discrepancy_audit"]["roots"])
    return dict(expected_arm_samples_digest=o2.canonical_digest(
                    [records[i]["brake_samples"] for i in sorted(records)]),
                expected_measured_channels_digest=o2.canonical_digest(
                    [(i, records[i]["b0_emg_trace"]) for i in ids]))


@pytest.mark.parametrize("field", ["actual_applied_brake_by_tick", "actual_brake_cmd_by_tick"])
def test_publication_rejects_one_missing_pedal_tape(controlled_publication_input, field):
    receipt = controlled_publication_input
    assert receipt["m_safe_discrepancy_audit"]["n_measured_attribution_roots"] == 20
    record = next(r for r in receipt["roots"] if r["root_id"] == 3)
    del record["b0_emg_trace"][field]
    receipt["provenance"]["input_world_digest"] = o2.canonical_digest(receipt["roots"])
    with pytest.raises(ValueError, match="complete measured factorial"):
        _publish(receipt)


@pytest.mark.parametrize("change", ["anonymous", "unknown_arm", "duplicate", "reported_count",
                                    "cell", "recomputed"])
def test_publication_recomputes_arm_tagged_calibration(controlled_publication_input, change):
    receipt = controlled_publication_input
    samples = receipt["roots"][0]["brake_samples"]
    report = receipt["braking_sensitivity"]
    if change == "anonymous":
        for key in ("arm", "root_uid", "interval_end_tick"):
            del samples[0][key]
    elif change == "unknown_arm":
        samples[0]["arm"] = "fabricated"
    elif change == "duplicate":
        samples.append(samples[0])
    elif change == "reported_count":
        report["anonymous_legacy_samples_excluded"] = 1
    elif change == "recomputed":
        samples[0]["decel_mps2"] = 1.
        roots = [o2.root_from_receipt(r) for r in receipt["roots"]]
        receipt["braking_sensitivity"] = o2._braking_sensitivity(roots, o2.calibrate_braking(roots))
    else:
        report["calibration"][0]["samples"] += 1
    receipt["provenance"]["input_world_digest"] = o2.canonical_digest(receipt["roots"])
    with pytest.raises(ValueError, match="calibration"):
        _publish(receipt)


def test_publication_rejects_synthetic_replays_and_changed_observations(controlled_publication_input):
    receipt = controlled_publication_input
    assert receipt["m_safe_discrepancy_audit"]["factorial_attribution_summary"]["total_replays"] == 320
    pins = _synthetic_pins(receipt)
    with pytest.raises(ValueError, match="calibration samples differ"):
        _publish(receipt)
    with pytest.raises(ValueError, match="factorial inputs differ"):
        _publish(receipt, expected_arm_samples_digest=pins["expected_arm_samples_digest"])
    trace = receipt["roots"][0]["b0_emg_trace"]
    speeds = trace.pop("actual_speed_by_tick_mps")
    receipt["provenance"]["input_world_digest"] = o2.canonical_digest(receipt["roots"])
    with pytest.raises(ValueError, match="measured speeds"):
        _publish(receipt, **_synthetic_pins(receipt))
    trace["actual_speed_by_tick_mps"] = speeds
    trace["actual_front_gap_by_tick_m"] = [0.] * len(trace["actual_front_gap_by_tick_m"])
    receipt["provenance"]["input_world_digest"] = o2.canonical_digest(receipt["roots"])
    with pytest.raises(ValueError, match="factorial inputs differ"):
        _publish(receipt, **pins)


@pytest.mark.parametrize("tick", [True, 1., 0, 310, 10_000])
def test_calibration_tick_must_be_an_integer_inside_the_episode(archived_v2, tick):
    root = o2.root_from_receipt(archived_v2["roots"][0])
    sample = dict(root.brake_samples[0], arm="V5_full", root_uid=root.root_uid, interval_end_tick=309)
    assert o2.calibrate_braking([replace(root, brake_samples=[sample])])
    sample["interval_end_tick"] = tick
    with pytest.raises(ValueError, match="unbound brake calibration"):
        o2.calibrate_braking([replace(root, brake_samples=[sample])])


def test_measured_horizon_and_emergency_sample_endpoint(archived_v2):
    root = o2.root_from_receipt(archived_v2["roots"][0])
    trace = _synthetic_emergency_trace(root)
    end = len(trace["actual_speed_by_tick_mps"])
    sample = dict(root.brake_samples[0], arm="B0_emg", root_uid=root.root_uid, interval_end_tick=end)
    with pytest.raises(ValueError, match="B0_emg calibration interval outside"):
        o2._verify_measured_channels(replace(root, b0_emg_trace=trace, brake_samples=[sample]))
    trace.update(actual_speed_by_tick_mps=[root.b0_motion.speed_mps[0]] * 311,
                 brake_response_by_tick_mps2=[0.] * 311)
    with pytest.raises(ValueError, match="misaligned measured speeds"):
        o2._verify_measured_channels(replace(root, b0_emg_trace=trace, brake_samples=[]))


@pytest.mark.parametrize("change", ["impossible_ticks", "all_v5", "arm", "tick"])
def test_publication_binds_all_1559_sample_identities(controlled_publication_input, change):
    receipt = controlled_publication_input
    pins = _synthetic_pins(receipt)
    samples = [s for r in receipt["roots"] for s in r["brake_samples"]]
    assert len(samples) == 1559
    if change == "impossible_ticks":
        for j, sample in enumerate(samples):
            sample.update(arm="V5_full", interval_end_tick=10_000 + j)
    elif change == "all_v5":
        for sample in samples:
            sample["arm"] = "V5_full"
    elif change == "arm":
        samples[0]["arm"] = "B0"
    else:
        samples[0]["interval_end_tick"] ^= 128  # Still unique and in range.
    receipt["provenance"]["input_world_digest"] = o2.canonical_digest(receipt["roots"])
    reason = {"impossible_ticks": "unbound brake calibration", "all_v5": "duplicate"}.get(
        change, "calibration samples differ")
    with pytest.raises(ValueError, match=reason):
        _publish(receipt, **pins)


def test_publication_binds_every_measured_channel(controlled_publication_input):
    receipt = controlled_publication_input
    roots = [o2.root_from_receipt(r) for r in receipt["roots"]]
    args = receipt, roots, receipt["m_safe_discrepancy_audit"], o2.calibrate_braking(roots)
    pins = _synthetic_pins(receipt)
    o2._verify_publication_evidence(*args, **pins)

    def flip(value):
        if isinstance(value, tuple):
            return (flip(value[0]), *value[1:])
        if isinstance(value, float):
            bits, = struct.unpack(">Q", struct.pack(">d", value))
            return struct.unpack(">d", struct.pack(">Q", bits ^ 1))[0]
        return 0 if value is None else value ^ 1

    trace = roots[0].b0_emg_trace
    assert len(trace) == 31 and "actual_brake_cmd_by_tick" in trace
    for field, original in trace.items():
        trace[field] = flip(original)
        with pytest.raises(ValueError, match="factorial inputs differ"):
            o2._verify_publication_evidence(*args, **pins)
        trace[field] = original


def test_round3_r0_preserved_clearances_and_response_cannot_authorize_fabricated_mask(archived_v2):
    root = _controlled_geometry(o2.root_from_receipt(archived_v2["roots"][0]))
    trace = root.b0_emg_trace
    speeds = [30.]
    for decel in trace["brake_response_by_tick_mps2"][1:]:
        speeds.append(speeds[-1] - o2.DT * decel)
    assert min(speeds) == pytest.approx(19.856371)
    trace.update(actual_speed_by_tick_mps=speeds, actual_min_speed_mps=min(speeds))
    # Keep the archived unsigned gaps fixed as the two boxes move apart.
    for length, mask in ((trace["actual_ego_length_m"], 45984), (40., 13088)):
        hx = length / 2
        trace.update(actual_ego_length_m=length,
                     actual_ego_half_extents_by_tick_m=[(hx, 1.)] * len(speeds),
                     actual_hazard_half_extents_by_tick_m=[(.4, 1.6)] * len(speeds),
                     actual_hazard_center_by_tick_m=[
                         (gap + hx + .4, lateral + 1. + 1.6) for gap, lateral in zip(
                             trace["actual_front_gap_by_tick_m"], trace["lateral_clearance_by_tick_m"])])
        row, = o2.m_safe_discrepancy_audit([root])["roots"]
        assert row["factorial_attribution"]["combinations_safe_mask"] == mask
        with pytest.raises(ValueError, match="measured speeds"):
            o2._verify_measured_channels(replace(root, brake_samples=()))


@pytest.mark.parametrize("field,value,reason", [
    ("actual_ego_length_m", 40., "ego length"),
    ("actual_ego_half_extents_by_tick_m", (20., 1.), "half-extents"),
    ("actual_ego_half_extents_by_tick_m", (2.4, 1.51), "half-extents"),
    ("actual_hazard_half_extents_by_tick_m", (.19, .4), "half-extents"),
    ("actual_hazard_half_extents_by_tick_m", (.4, 2.01), "half-extents"),
    ("actual_min_speed_mps", 19.856371, "minimum speed"),
    ("actual_speed_by_tick_mps", 13.3, "measured speeds"),
    ("actual_ego_center_by_tick_m", (1., 0.), "longitudinal motion"),
])
def test_measured_limits_even_with_matching_test_pins(controlled_publication_input, field, value, reason):
    receipt = controlled_publication_input
    trace = receipt["roots"][0]["b0_emg_trace"]
    if isinstance(trace[field], tuple):
        trace[field] = (value, *trace[field][1:])
    else:
        trace[field] = value
    if field == "actual_ego_center_by_tick_m":
        # Preserve the relative gap, but shift only the first tick.
        centres = trace["actual_hazard_center_by_tick_m"]
        trace["actual_hazard_center_by_tick_m"] = ((centres[0][0] + 1., centres[0][1]), *centres[1:])
    receipt["provenance"]["input_world_digest"] = o2.canonical_digest(receipt["roots"])
    with pytest.raises(ValueError, match=reason):
        _publish(receipt, **_synthetic_pins(receipt))


@pytest.mark.parametrize("name", ["without_ER", "with_ER"])
def test_v2_verifier_rejects_empty_plans_even_with_all_points_infeasible(small_v2, name):
    branch = small_v2["regimes"][o2.R7][name]
    for item in branch["equivalence_classes"]:
        item.update(options=[], member_actions=[], achieved_K=None)
    for point in branch["curve"]:
        point.update(status="shared_bank_infeasible", U_shared_bank=None, shared_achieved_K=None,
                     shared_class_gains=None, nonanticipativity_price=None)
    with pytest.raises(ValueError, match="feasible class plan"):
        o2.verify_o2_v2_receipt_consistency(small_v2)


def test_v2_rejects_omitted_unselected_class_plan(small_v2):
    branch = small_v2["regimes"][o2.R7]["without_ER"]
    assert branch["equivalence_classes"][0]["options"].pop(0)["achieved_K"] == 0
    assert all(p["shared_achieved_K"] == 1 for p in branch["curve"])
    with pytest.raises(ValueError, match="feasible class plan"):
        o2.verify_o2_v2_receipt_consistency(small_v2)


@pytest.mark.parametrize("null_witness", [True, False])
def test_v2_rejects_false_infeasible_point(small_v2, null_witness):
    point = small_v2["regimes"][o2.R7]["with_ER"]["curve"][0]
    point["status"] = "shared_bank_infeasible"
    if null_witness:
        point.update(U_shared_bank=None, shared_achieved_K=None, shared_class_gains=None)
    with pytest.raises(ValueError, match="feasibility"):
        o2.verify_o2_v2_receipt_consistency(small_v2)


def test_v2_does_not_trust_empty_verification_counts(small_v2):
    small_v2["consistency_verification"] = o2.verify_o2_v2_receipt_consistency(small_v2)
    small_v2["consistency_verification"]["with_ER"]["distinct_shared_plans"] = 0
    with pytest.raises(ValueError, match="stored primary"):
        o2.verify_o2_v2_receipt_consistency(small_v2)


def test_v2_replays_gear_curve_and_attribution_summary(small_v2):
    branch = small_v2["causal_gear_uncertainty_sensitivity"]["without_ER"]
    assert branch["shared_witnesses"]
    with patch.dict(branch, shared_witnesses=[]):
        with pytest.raises(ValueError, match="cross-plant"):
            o2.verify_o2_v2_receipt_consistency(small_v2)
    branch["curve"][-1]["U_shared_bank_gear_robust"] = None
    with pytest.raises(ValueError, match="cross-plant"):
        o2.verify_o2_v2_receipt_consistency(small_v2)
    summary = small_v2["m_safe_discrepancy_audit"]["factorial_attribution_summary"]
    summary["attribution_status_counts"]["interaction_only"] += 1
    with pytest.raises(ValueError, match="factorial"):
        o2.verify_o2_v2_receipt_consistency(small_v2)


@pytest.mark.parametrize("branch", ["without_ER", "with_ER"])
def test_v2_verifier_rejects_stale_pre_decision_digest(dev_v2, branch):
    original, fresh = dev_v2
    current = fresh["regimes"][o2.R7][branch]["equivalence_classes"][-1]
    stale = original["regimes"][o2.R7][branch]["equivalence_classes"][-1]
    assert current["root_ids"] == stale["root_ids"]
    with patch.dict(current, pre_decision_info_digest=stale["pre_decision_info_digest"]):
        with pytest.raises(ValueError, match="pre_decision_info_digest"):
            o2.verify_o2_v2_receipt_consistency(fresh)


def test_v2_verifier_checks_pairs_across_launch_classes(dev_v2):
    _, fresh = dev_v2
    compatible = o2._compatible

    def reject_pair(left, right, a, b, split):
        if {left.root_id, right.root_id} == {0, 95}:
            return False
        return compatible(left, right, a, b, split)

    with patch.object(o2, "_compatible", reject_pair), pytest.raises(ValueError, match="incompatible"):
        o2.verify_o2_v2_receipt_consistency(fresh)


def test_v2_legacy_traces_cannot_supply_unrecorded_geometry_or_speeds(dev_v2):
    _, fresh = dev_v2
    audit = fresh["m_safe_discrepancy_audit"]
    summary = audit["factorial_attribution_summary"]
    assert audit["conflict_count"] == audit["measured_trace_count"] == 20
    assert audit["model_min_prefix_speed_mps"] == pytest.approx(6.916097)
    assert audit["actual_min_prefix_speed_mps"] is None and audit["actual_prefix_speed_count"] == 0
    assert fresh["braking_sensitivity"]["anonymous_legacy_samples_excluded"] == 1559
    assert fresh["braking_sensitivity"]["calibration"] == []
    assert audit["n_measured_attribution_roots"] == 0
    assert audit["n_discrepancy_roots"] == 20
    assert summary["total_replays"] == 0
    assert summary["missing_root_ids"] == [r["root_id"] for r in audit["roots"]]
    for row in audit["roots"]:
        assert "primary_discrepancy_cause" not in row
        assert row["factorial_attribution"] is None
        if row["root_id"] in (0, 12, 29, 36, 41, 60):
            assert 26.88 < row["actual_peak_prefix_decel_mps2"] < 27.08
            assert row["actual_speed_before_peak_decel_mps"] is None


def _controlled_geometry(root):
    """Synthetic geometry and a held emergency pedal on historical clocks."""
    trace = root.b0_emg_trace.copy()
    size = len(trace["brake_response_by_tick_mps2"])
    issued = trace["first_emergency_decision_tick"]
    applied = issued + trace["actuation_delay_ticks"]
    y = [o2._at(root.hazard_y_m, t) for t in range(size)]
    if root.root_id == 0:
        y = [-5.] * size
    hx = trace["actual_ego_length_m"] / 2
    ox = trace["actual_hazard_length_m"] / 2
    trace.update(actual_brake_cmd_by_tick=[float(t >= issued) for t in range(size - 1)],
                 actual_applied_brake_by_tick=[float(t >= applied) for t in range(size - 1)],
                 actual_ego_center_by_tick_m=[(0., 0.)] * size,
                 actual_hazard_center_by_tick_m=[(50., v) for v in y],
                 actual_ego_half_extents_by_tick_m=[(hx, root.ego_width_m / 2)] * size,
                 actual_hazard_half_extents_by_tick_m=[(ox, root.hazard_radius_m)] * size)
    return replace(root, b0_emg_trace=trace)


def _reference_response(root, nominal, fifo, end):
    """Apply the measured speed drops at equal elapsed emergency time."""
    trace = root.b0_emg_trace
    first = trace["first_emergency_decision_tick"] + trace["actuation_delay_ticks"] + 1
    x, v, a = [0.], [nominal.v[0]], []
    for j, command in enumerate(nominal.a[:end]):
        elapsed = j - fifo - nominal.delivery
        if (elapsed >= 0 and j < (nominal.emergency_end_tick or end) and command < 0.
                and trace["actual_applied_brake_by_tick"][first + elapsed - 1] > .01):
            command = -trace["brake_response_by_tick_mps2"][first + elapsed]
        speed = min(root.speed_limit, max(0., v[-1] + o2.DT * command))
        x.append(x[-1] + (speed + v[-1]) * o2.DT / 2)
        a.append((speed - v[-1]) / o2.DT)
        v.append(speed)
    return replace(nominal, x=x, v=v, a=a)


@pytest.fixture
def measured_r3(dev_v2):
    original, _ = dev_v2
    record = next(r for r in original["roots"] if r["root_id"] == 3)
    root = _controlled_geometry(o2.root_from_receipt(record))
    # Only three intervals of applied brake. The remaining zero drops are
    # from released pedals, not measurements of failed brake commands.
    trace = root.b0_emg_trace
    release = trace["first_emergency_decision_tick"] + 3
    trace["actual_brake_interval_end_ticks"] = (111, 112, 113)
    pedals = trace["actual_applied_brake_by_tick"]
    pedals[release:] = [0.] * (len(pedals) - release)
    trace["actual_brake_cmd_by_tick"] = pedals.copy()  # r3 has zero physical delay.
    response = trace["brake_response_by_tick_mps2"]
    trace["brake_response_by_tick_mps2"] = list(response[:release + 1]) + [0.] * (len(pedals) - release)
    return root


def test_r3_missing_pedal_tape_is_never_treated_as_pressed(measured_r3):
    root = measured_r3
    nominal = o2._drive(root, o2.Action(), o2.R7, True, fifo=0, historical=True)
    replay = o2._response_replay(root, nominal, 0, root.horizon - 1)
    assert o2._front(root, replay) == pytest.approx(.038464, abs=1e-6)
    row, = o2.m_safe_discrepancy_audit([root])["roots"]
    assert row["measured_attribution_available"] is True
    assert row["factorial_attribution"]["combinations_safe_mask"] == 41120

    del root.b0_emg_trace["actual_applied_brake_by_tick"]
    with pytest.raises(ValueError, match="measured brake tape"):
        o2._response_replay(root, nominal, 0, root.horizon - 1)
    with patch.object(o2, "_factorial_safe", side_effect=AssertionError("unexpected replay")):
        audit = o2.m_safe_discrepancy_audit([root])
    row, = audit["roots"]
    assert row["measured_attribution_available"] is False
    assert row["attribution_status"] == "missing_measured_tape"
    assert row["factorial_attribution"] is None
    assert audit["n_discrepancy_roots"] == audit["measured_trace_count"] == 1
    assert audit["n_measured_attribution_roots"] == 0
    assert audit["factorial_attribution_summary"]["total_replays"] == 0
    assert audit["factorial_attribution_summary"]["missing_root_ids"] == [3]


@pytest.mark.parametrize("field", [
    "actual_applied_brake_by_tick", "actual_brake_cmd_by_tick", "brake_response_by_tick_mps2",
    "actual_ego_center_by_tick_m", "actual_hazard_center_by_tick_m",
    "actual_ego_half_extents_by_tick_m", "actual_hazard_half_extents_by_tick_m",
])
def test_incomplete_or_misaligned_tapes_exclude_the_entire_root(measured_r3, field):
    trace = measured_r3.b0_emg_trace
    tape = trace.pop(field)
    for replacement in (None, tape[:-1], [*tape[:111], None, *tape[112:]]):
        if replacement is not None:
            trace[field] = replacement
        audit = o2.m_safe_discrepancy_audit([measured_r3])
        row, = audit["roots"]
        assert row["measured_attribution_available"] is False
        assert row["attribution_status"] == "missing_measured_tape"
        assert audit["n_measured_attribution_roots"] == 0
        assert audit["factorial_attribution_summary"]["total_replays"] == 0


@pytest.mark.parametrize("field", ["actual_applied_brake_by_tick", "actual_brake_cmd_by_tick"])
def test_r3_pedal_shift_must_agree_with_recorded_brake_intervals(measured_r3, field):
    pedals = measured_r3.b0_emg_trace[field]
    pedals[:] = [0., *pedals[:-1]]
    row, = o2.m_safe_discrepancy_audit([measured_r3])["roots"]
    assert row["attribution_status"] == "missing_measured_tape"


@pytest.mark.parametrize("missing", ["u_applied", "u_selected", "all_commands", "extent", "x"])
def test_incomplete_b0_emg_episode_cannot_produce_measured_attribution(missing):
    rows = list(_episodes(2))
    episode = next(r for r in rows if r["root_id"] == 1 and r["regime"] == "E" and r["arm"] == "B0_emg")
    run = episode["run"] = dict(_episode_run("E", 0.), collisions=[])
    for tick, step in enumerate(run["decisions"]):
        receipt = step["receipt"]
        receipt["u_applied"]["brake"] = float(100 <= tick < 121)
        receipt.update(u_selected=receipt["u_applied"].copy(), emergency_active=tick >= 100)
    if missing == "all_commands":
        for step in run["decisions"]:
            del step["receipt"]["u_selected"]
    elif missing == "u_selected":
        del run["decisions"][112]["receipt"][missing]
    elif missing == "u_applied":
        del run["decisions"][112]["receipt"][missing]["brake"]
    else:
        del run["snapshots"][112]["actors"][1][missing]
    roots, _, _ = cli.analyze_episodes(rows, expected_roots=2)
    row, = o2.m_safe_discrepancy_audit(roots)["roots"]
    assert row["root_id"] == 1 and row["measured_attribution_available"] is False
    assert row["attribution_status"] == "missing_measured_tape"


def test_v2_all_320_masks_against_independent_interventions(dev_v2):
    original, fresh = dev_v2
    ids = {row["root_id"] for row in fresh["m_safe_discrepancy_audit"]["roots"]}
    roots = {r["root_id"]: _controlled_geometry(o2.root_from_receipt(r))
             for r in original["roots"] if r["root_id"] in ids}
    audit = o2.m_safe_discrepancy_audit(roots.values())
    summary = audit["factorial_attribution_summary"]
    assert audit["n_measured_attribution_roots"] == audit["n_discrepancy_roots"] == 20
    assert summary["total_replays"] == 320 and not summary["missing_root_ids"]
    assert summary["factor_order"] == ("brake_response", "actor_dimensions", "actuation_delay",
                                        "lateral_trajectory")
    counts = dict(singleton_sufficient=0, interaction_only=0, unresolved_attribution=0)
    for row in audit["roots"]:
        root = roots[row["root_id"]]
        trace = root.b0_emg_trace
        result = row["factorial_attribution"]
        bits = result["combinations_safe_mask"]
        assert 0 <= bits < 1 << 16 and not bits & 1
        end = result["replay_end_tick"]
        for mask in range(16):
            # Reconstruct a plain model with the requested geometry. Keep
            # the original policy tape independent of all geometry swaps.
            fifo = trace["actuation_delay_ticks"] if mask & 4 else o2.FIFO
            tape = o2._drive(root, o2.Action(), o2.R7, True, fifo=fifo, historical=True)
            if mask & 1:
                tape = _reference_response(root, tape, fifo, end)
            model = root
            if mask & 2:
                centre = (root.hazard_near_m + root.hazard_far_m) / 2
                radius = trace["actual_hazard_length_m"] / 2
                model = replace(model, ego_length_m=trace["actual_ego_length_m"],
                                hazard_near_m=centre - radius, hazard_far_m=centre + radius)
            if mask & 8:
                model = replace(model, hazard_y_m=tuple(y for _, y in trace["actual_hazard_center_by_tick_m"]))
            gap = o2._front(model, replace(tape, x=tape.x[:end + 1], v=tape.v[:end + 1], a=tape.a[:end]))
            assert bool(bits & (1 << mask)) == (gap is None or gap > 0.), (root.root_id, mask)
        safe = [{factor for i, factor in enumerate(summary["factor_order"]) if mask & (1 << i)}
                for mask in range(16) if bits & (1 << mask)]
        assert set(result["necessary_factors"]) == (set.intersection(*safe) if safe else set())
        assert [set(s) for s in result["minimal_sufficient_sets"]] == [
            s for s in safe if not any(other < s for other in safe)]
        status = ("singleton_sufficient" if any(len(s) == 1 for s in safe)
                  else "interaction_only" if safe else "unresolved_attribution")
        assert result["attribution_status"] == status and "interaction_required" not in result
        counts[status] += 1
    assert all(counts.values()) and summary["attribution_status_counts"] == counts
    assert sum(counts.values()) == 20


def test_factorial_all_off_and_delay_only_reproduce_swept_baseline_on_every_root(dev_v2):
    original, _ = dev_v2
    for record in original["roots"]:
        root = o2.root_from_receipt(record)
        for fifo, factors in ((o2.FIFO, ()), (0, ("actuation_delay",))):
            trial = o2.evaluate_action(root, o2.Action(), fifo=fifo, historical=True)
            tape = trial.emergency
            assert o2._factorial_safe(root, tape, fifo, len(tape.a), factors) == (not trial.contact)
            if root.root_id == 63 and fifo == 0:
                assert trial.front_margin == pytest.approx(.06286742945)


def test_factorial_response_respects_nonbraking_and_trigger_offset(dev_v2):
    original, fresh = dev_v2
    roots = {w["root_id"]: _controlled_geometry(o2.root_from_receipt(w))
             for w in original["roots"] if w["root_id"] in (20, 48)}
    row = next(r for r in fresh["m_safe_discrepancy_audit"]["roots"] if r["root_id"] == 20)
    assert row["measured_minus_model_trigger_ticks"] == 10
    for rid, root in roots.items():
        tape = o2._drive(root, o2.Action(), o2.R7, True, fifo=0, historical=True)
        actual = o2._response_replay(root, tape, 0, 156)
        assert actual.a[:103] == tape.a[:103]
        if rid == 48:
            assert root.b0_emg_trace["brake_response_by_tick_mps2"][104] == pytest.approx(.47020, abs=1e-5)
            assert actual.a[103] == tape.a[103] == pytest.approx(.0481324951)
        else:
            assert actual.a[103] == -root.b0_emg_trace["brake_response_by_tick_mps2"][114]
            assert actual.a[103] == pytest.approx(-.5840434493)


def test_factorial_lateral_centres_do_not_import_measured_widths():
    root = replace(_root(), occ_near_m=None, hazard_y_m=(5.,))
    tape = o2._drive(root, o2.Action(), o2.R7, True, historical=True)
    n = len(tape.x)
    trace = dict(actual_ego_center_by_tick_m=[(0., .1)] * n,
                 actual_hazard_center_by_tick_m=[(77., 2.)] * n,
                 actual_ego_half_extents_by_tick_m=[(root.half, 1.)] * n,
                 actual_hazard_half_extents_by_tick_m=[(.4, .4)] * n,
                 lateral_clearance_by_tick_m=[-10.] * n)
    root = replace(root, b0_emg_trace=trace)
    lateral = ("lateral_trajectory",)
    assert o2._factorial_safe(root, tape, o2.FIFO, n - 1, lateral)
    trace["actual_hazard_half_extents_by_tick_m"][120] = (.4, 2.)
    assert o2._factorial_safe(root, tape, o2.FIFO, n - 1, lateral)
    assert o2._factorial_safe(root, tape, o2.FIFO, n - 1, ("actor_dimensions",))
    assert not o2._factorial_safe(root, tape, o2.FIFO, n - 1, (*lateral, "actor_dimensions"))
    # A between-frame crossing has positive clearance at both endpoints.
    trace["actual_hazard_center_by_tick_m"][120] = (77., -2.)
    assert not o2._factorial_safe(root, tape, o2.FIFO, n - 1, lateral)


def test_factorial_time_varying_length_and_width_share_the_swept_interval():
    root = replace(_root(), occ_near_m=None, hazard_near_m=3.6, hazard_far_m=4.4,
                   hazard_y_m=(2., 0.))
    tape = o2._drive(root, o2.Action(), o2.R7, True, historical=True)
    tape = replace(tape, a=tape.a[:1], v=tape.v[:2], x=tape.x[:2])
    trace = dict(actual_ego_half_extents_by_tick_m=[(2., 1.)] * 2,
                 actual_hazard_half_extents_by_tick_m=[(1.2, .5), (1.4, .25)])
    root = replace(root, b0_emg_trace=trace)
    # At t=1 the ego has advanced 0.65 m and combined half-length is
    # 3.4 m. At t=0 the boxes are separated by 0.8 m longitudinally.
    assert o2._front(root, tape, actor_dimensions=True) == pytest.approx(-.05)
    assert o2._front(root, tape) == pytest.approx(.55)
    # Reverse lateral motion. Overlap ends at 2/3 of the interval,
    # before the longitudinal faces can meet.
    departing = replace(root, hazard_y_m=(0., 2.))
    assert o2._front(departing, tape, actor_dimensions=True) == pytest.approx(.8 - .85 * 2 / 3)


def test_unresolved_attribution_is_excluded_from_interactions():
    root = _root(1, m_safe=True)
    trial = o2.evaluate_action(root, o2.Action(), historical=True)
    assert trial.contact
    tape = trial.emergency
    # Each intervention is the identity. Every combination must still collide.
    trace = dict(actual_ego_length_m=root.ego_length_m,
                 actual_hazard_length_m=root.hazard_far_m - root.hazard_near_m,
                 first_emergency_decision_tick=tape.delivery, actuation_delay_ticks=o2.FIFO,
                 brake_response_by_tick_mps2=[0.] + [max(0., -a) for a in tape.a])
    root = _controlled_geometry(replace(root, b0_emg_trace=trace))
    audit = o2.m_safe_discrepancy_audit([root])
    result = audit["roots"][0]["factorial_attribution"]
    assert result["combinations_safe_mask"] == 0 and not result["minimal_sufficient_sets"]
    assert result["attribution_status"] == "unresolved_attribution"
    assert audit["factorial_attribution_summary"]["attribution_status_counts"] == dict(
        singleton_sufficient=0, interaction_only=0, unresolved_attribution=1)


def test_v2_r60_preserves_recourse_and_exposes_gear_flips(dev_v2):
    _, fresh = dev_v2
    sensitivity = fresh["causal_gear_uncertainty_sensitivity"]
    for branch, flips in (("without_ER", [8, 12, 32, 40, 44, 56, 60, 64, 68, 80, 88, 92]),
                          ("with_ER", [8, 9, 33, 41, 45, 57, 60, 65, 69, 80, 81, 89, 93])):
        report = sensitivity[branch]
        assert len(report["roots"]) == 84 and report["gear_0_safety_flip_root_ids"] == flips
        assert all(r["b0_feedback_tick"] == r["decision_tick"] - 1 for r in report["roots"])
        assert any(r["b0_decision_tick_plant"] != r["adverse_gear_envelope"]["transition_max"]
                   for r in report["roots"])
    rows = {r["root_id"]: r for r in sensitivity["with_ER"]["roots"]}
    row = rows[60]
    assert row["action"] == o2.Action(40, 2.).record() and row["E_recourse"] == "BRAKE_UNTIL_CLEAR"
    assert row["nominal_gear"] == 1 and row["nominal_historical_plant"]["E_safe"]
    assert row["b0_feedback_tick"] == 39 and row["b0_decision_tick_gear"] == 0
    weak = row["adverse_gear_envelope"]["gear_0"]
    assert weak == row["b0_decision_tick_plant"] and not weak["E_safe"]
    assert weak["front_margin_m"] == pytest.approx(-.47912384)
    assert row["fixed_from_launch_gear_0"]["front_margin_m"] == pytest.approx(-.47912384)
    # r60's B0 gear remains zero throughout the entire pre-onset prefix.
    assert row["fixed_from_launch_gear_0"] == weak
    assert not row["gear_robust_admissible"]
    strong = rows[48]["adverse_gear_envelope"]["gear_1"]
    assert strong["E_safe"] and strong["er_gap_m"] < 0. and not strong["admissible"]


def test_full_bank_gear_robust_witnesses(dev_v2):
    original, _ = dev_v2
    roots = {r["root_id"]: o2.root_from_receipt(r) for r in original["roots"]
             if r["root_id"] in (60, 61, 63)}
    result = o2.compute_frontier_v2(roots.values(), archive=original["archive"])
    assert len(result["actions"]) == 161
    assert result["provenance"]["action_bank_digest"] == o2.canonical_digest(original["actions"])
    # One family supplies no independent training data. Both prospective
    # gear endpoints bind under the common command law.
    stress = result["causal_gear_uncertainty_sensitivity"]
    assert not stress["transition_envelopes"][0]["maximum"]
    for branch, independent, shared in (("without_ER", .060203748783, .081833322235),
                                        ("with_ER", .072697128815, .094820957430)):
        report = stress[branch]
        assert report["U_root_bank_gear_robust"] == pytest.approx(independent)
        assert report["U_shared_bank_gear_robust"] == pytest.approx(shared)
        plans = []
        prices = []
        for witness in report["shared_witnesses"]:
            root = roots[witness["root_id"]]
            action = o2._action_from_record(witness["action"])
            tick, _ = o2._decision_gear(root, action, 40)
            trials = []
            for gear in (0, 1):
                choices = list(o2._continuations(root, action, gear_transition=(tick, gear, {}),
                                                 common_envelope=True))
                trial = choices[int(witness["E_recourse"] != "KEEP")]
                assert trial.e_safe and trial.admissible(root, branch == "with_ER")
                for other, previous in plans:
                    assert o2._compatible(root, other, trial, previous, o2._history_split(root, other))
                plans.append((root, trial))
                trials.append(trial)
            prices.append(max(t.legacy for t in trials))
            assert prices[-1] == witness["worst_burden"]
        assert len(prices) == 3 and math.fsum(prices) / 3 == pytest.approx(shared)


@pytest.mark.parametrize("common", [False, True])
def test_r4_gear_feedback_cannot_rewrite_issued_or_pending_commands(dev_v2, common):
    original, _ = dev_v2
    root = o2.root_from_receipt(next(w for w in original["roots"] if w["root_id"] == 4))
    action = o2.Action(60, 6.5)
    nominal = list(o2._continuations(root, action))
    # In r4 the only binding pre-onset brake limit occurs before B0 shifts.
    weak = list(o2._continuations(replace(root, gear=0), action))
    end = 60 + o2.FIFO
    histories = []
    for gear in (0, 1):
        gears = list(root.metadata["b0_gears"])
        gears[59] = gear
        world = replace(root, metadata=dict(root.metadata, b0_gears=gears))
        histories.append(world)
        assert o2._decision_gear(world, action, 40) == (60, gear)
        variants = list(o2._gear_choices(world, action, nominal, 40, ({}, {}), common_envelope=common))
        for ref, choice in zip(weak, variants, strict=True):
            for trial in choice.variants:
                for actual, expected in ((trial.benign, ref.benign), (trial.emergency, ref.emergency)):
                    assert actual.a[45] == -o2.GEAR_ZERO_BRAKE
                    assert actual.a[:end] == expected.a[:end]
                    assert actual.v[:end + 1] == expected.v[:end + 1]
                    assert actual.x[:end + 1] == expected.x[:end + 1]
            observed = choice.variants[2].benign
            # B0[45] is first available to decision 46, applied at 52.
            shift = 46 + o2.FIFO
            assert observed.high_by_tick[:shift] == [o2.GEAR_ZERO_BRAKE] * shift
            assert observed.high_by_tick[shift:end] == [o2.BRAKE] * (end - shift)
            assert observed.high_by_tick[end] == (o2.BRAKE if gear else o2.GEAR_ZERO_BRAKE)
    assert o2._history_split(*histories) == 60


def test_cross_plant_nonanticipativity_including_singleton_classes():
    root = _root(entry=126)
    twin = replace(root, root_id=1)
    first, second = [o2.evaluate_action(root, a) for a in (o2.Action(), o2.Action(62, 1., True))]
    assert first.admissible(root, False) and second.admissible(root, False)
    assert o2._history_split(root, twin) == math.inf
    # Every matching index agrees. The first mismatch is between plants.
    choice = o2._GearChoice(first.action, "KEEP", (first, second))
    assert all(o2._compatible(root, twin, t, t, math.inf) for t in choice.variants)
    assert not o2._gear_compatible(root, twin, choice, choice, math.inf)
    assert not choice.admissible(root, False)
    shorter = replace(choice, variants=(first,))
    assert not o2._gear_compatible(root, twin, shorter, choice, math.inf)
    assert o2._gear_compatible(root, twin, shorter, shorter, math.inf)


def test_gear_transition_training_and_pre_decision_feedback():
    held_out = replace(_root(), metadata=dict(b0_gears=[0] * 40 + [1] * 117))
    sibling = replace(held_out, root_id=1)
    train = replace(_root(4), metadata=dict(b0_gears=[1, 0, 0, 0]))
    lo, hi = o2._gear_training([held_out, sibling, train], held_out.family_uid)
    assert lo == hi == {(1, 7): 0}
    assert o2._decision_gear(held_out, o2.Action(40, 2.), 40) == (40, 0)
    assert o2._decision_gear(held_out, o2.Action(41, 2.), 40) == (41, 1)
    assert o2._decision_gear(held_out, o2.Action(0, 2.), 0) == (0, None)


def test_historical_510_points_and_witnesses_and_s2_attribution(dev_receipt):
    original, roots = dev_receipt
    result = o2.compute_frontier(roots.values(), controllers=original["controllers"])
    ray = result["regimes"][o2.R8][o2.RAY]
    failures = [r for r in ray["rejection_attribution"] if not r["admissible_without_er_count"]]
    assert [r["root_id"] for r in failures] == [20, 21, 23, 92, 93, 95]
    assert sum(r["both_reserves_nonnegative_count"] for r in failures) == 882
    for row in failures:
        assert row["e_safe_count"] == row["n_complete_and_front_clear_count"] == 161
        assert row["positive_r_gap_count"] == row["admissible_with_er_count"] == 0
        assert row["best_r_gap_m"] < 0. and row["both_reserves_nonnegative_count"] > 0
        assert row["binding_rejection_reason"] == "rear_r_gap"
    assert ray["with_ER"]["feasible_roots_count"] == 78
    assert ray["with_ER"]["feasible_roots_min_burden_sum_over_N"] == pytest.approx(.281114851)
    for row in failures:
        for extra in (o2.Action(28, 8.), o2.Action(40, 11.)):
            assert extra not in o2.action_bank()
            root = roots[row["root_id"]]
            assert o2.evaluate_action(root, extra, o2.RAY, historical=True).admissible(root, True)
    points = witnesses = 0
    for regime in (result["regimes"][o2.R7], *result["regimes"][o2.R8].values()):
        assert len(regime.pop("rejection_attribution")) == 84
        for name in ("with_ER", "without_ER"):
            regime[name].pop("feasible_roots_count")
            regime[name].pop("feasible_roots_min_burden_sum_over_N")
            points += len(regime[name]["curve"])
            witnesses += sum(row[status] is not None for row in regime[name]["witnesses"]
                             for status in ("safe", "timeout"))
    assert (points, witnesses) == (510, 324)
    assert json.loads(json.dumps(result, allow_nan=False)) == {k: original[k] for k in result}


def test_rejection_attribution_distinguishes_front_contact_reserve_and_livelock():
    root = replace(_root(), occ_near_m=15., ray_clear_m=2., follower_gap_m=200., hazard_y_m=(4.,))
    panel = o2.compute_frontier([root, _root(1)], bank=[o2.Action()])["regimes"]
    assert panel[o2.R7]["rejection_attribution"][1]["binding_rejection_reason"] == "e_contact"
    ray = panel[o2.R8][o2.RAY]["rejection_attribution"][0]
    assert ray["both_reserves_nonnegative_count"] == 0 and ray["positive_r_gap_count"] == 1
    assert ray["binding_rejection_reason"] == "front_stop_reserve"
    strict = panel[o2.R8][o2.STRICT]["rejection_attribution"][0]
    assert strict["binding_rejection_reason"] == "empty_road_livelock"


def test_m_safe_conflict_prefixes_and_independent_actuation_clock(dev_receipt):
    _, roots = dev_receipt
    audit = o2.m_safe_discrepancy_audit(roots.values())
    assert audit["m_safe_count"] == 51 and audit["conflict_count"] == 20
    assert len(audit["additional_er_only_root_ids"]) == 10
    assert audit["fifo_zero_conflict_count"] == 18
    assert audit["model_at_or_below_low_speed_count"] == 0
    assert audit["model_min_prefix_speed_mps"] == pytest.approx(6.916097)
    assert audit["actual_min_prefix_speed_mps"] is audit["actual_at_or_below_low_speed_count"] is None
    assert audit["factorial_attribution_summary"]["total_replays"] == 0
    assert audit["measured_trace_count"] == 0
    row = next(r for r in audit["roots"] if r["root_id"] == 20)
    assert row["first_conflict_interval_end_tick"] == 113
    assert row["actual_min_front_gap_m"] is None
    assert row["model_min_prefix_speed_mps"] == pytest.approx(15.67202044)


@pytest.mark.parametrize("marker", ["sealed_T_dev", "Track_N_dev", "regime_T", "Town%2531%2531"])
def test_v2_firewall_before_input_open(tmp_path, marker):
    with pytest.raises(ValueError, match="FIREWALL"):
        cli.main(["--shard", str(tmp_path / "missing.jsonl"),
                  "--output", str(tmp_path / "v1.json"), "--ledger", str(tmp_path / "ledger.json"),
                  "--v2-output", str(tmp_path / (marker + ".json"))])


def test_pre_decision_key_uses_only_delivered_history(dev_receipt):
    records, roots = dev_receipt
    key = o2.pre_decision_info_key
    prefix = [0.] * 45
    a, b = roots[20], roots[21]
    assert a.m_safe != b.m_safe and a.mechanism != b.mechanism
    assert key(a, prefix + [-3.], 45) == key(b, prefix + [2.], 45)
    assert key(a, prefix, 45) != key(a, [1.] + prefix, 45)
    short = replace(a, occ_gaps_m=(None,) * 45)
    long = replace(a, occ_gaps_m=(None,) * 46)
    assert key(short, prefix, 44) == key(long, prefix, 44)
    assert key(short, prefix, 45) != key(long, prefix, 45)
    assert o2._history_split(short, long) == 45
    assert key(a, prefix, 45) != key(replace(a, v_ref=a.v_ref + 1.), prefix, 45)
    changed = dict(next(r for r in records["roots"] if r["root_id"] == 20))
    for field in ("b0_speed_mps", "b0_accel_mps2", "occ_gaps_m"):
        future = list(changed[field])
        future[45] += .01
        other = o2.root_from_receipt(dict(changed, **{field: future}))
        assert key(a, prefix, 44) == key(other, prefix, 44)
        assert key(a, prefix, 45) != key(other, prefix, 45)
        assert o2._history_split(a, other) == 45
    with pytest.raises(ValueError):
        key(a, [], -1)


@pytest.mark.parametrize("tick", [0, 40, 80, 156])
def test_applied_b0_feedback_arrives_at_next_decision(dev_receipt, tick):
    records, roots = dev_receipt
    a = roots[20]
    record = next(r for r in records["roots"] if r["root_id"] == a.root_id)
    gears = list(a.metadata["b0_gears"])
    gears[tick] = 1 - gears[tick]
    variants = [replace(a, metadata=dict(a.metadata, b0_gears=gears))]
    for field in ("b0_brake", "b0_steer"):
        values = list(record[field])
        values[tick] += .01
        variants.append(o2.root_from_receipt(dict(record, **{field: values})))
    key = o2.pre_decision_info_key
    for other in variants:
        assert key(a, (), tick) == key(other, (), tick)
        assert key(a, (), tick + 1) != key(other, (), tick + 1)
        assert o2._history_split(a, other) == tick + 1


def test_future_v5_gear_cannot_separate_otherwise_identical_histories():
    roots = [replace(_root(i, gear=gear, end=138), sightline_m=61.7, follower_gap_m=60.,
                     hazard_near_m=80.5, hazard_far_m=81.3,
                     metadata=dict(v5_gear_tick=99, b0_gears=[1] * 157))
             for i, gear in enumerate((1, 0))]
    bank = [o2.Action(40, 8.), o2.Action(70, 1., True), o2.Action(70, 3.)]
    left, right = roots
    assert o2.pre_decision_info_key(left, (), 40) == o2.pre_decision_info_key(right, (), 40)
    assert o2._history_split(left, right) == math.inf
    # The two independent optima first differ at issue 76, well before either delivery.
    a, b = (o2.evaluate_action(r, action) for r, action in zip(roots, bank[1:]))
    assert a.admissible(left, True) and b.admissible(right, True)
    assert (a.benign.delivery, b.benign.delivery) == (96, 98)
    assert next(j for j, pair in enumerate(zip(a.benign.a, b.benign.a))
                if pair[0] != pair[1]) == 76 + o2.FIFO
    assert not o2._compatible(left, right, a, b, math.inf)
    arm = o2.compute_frontier_v2(roots, bank=bank)["regimes"][o2.R7]["with_ER"]
    group, = arm["equivalence_classes"]
    assert group["root_ids"] == [0, 1]
    point = arm["curve"][-1]
    assert point["K"] == 2 and point["U_root_bank"] == pytest.approx(.029894949209405)
    assert point["U_shared_bank"] is None and point["status"] == "shared_bank_infeasible"


def test_dev_cruise_issues_share_every_observed_prefix(dev_receipt):
    records, roots = dev_receipt
    a, b = roots[4], roots[7]
    split = o2._history_split(a, b)
    assert split == 36  # sample 36 is the first difference, before the bank opens
    assert o2.pre_decision_info_key(a, (), split - 1) == o2.pre_decision_info_key(b, (), split - 1)
    for model in (o2.R7, o2.RAY, o2.STRICT):
        for action in (o2.Action(), o2.Action(40, 8.)):
            ta, tb = (o2.evaluate_action(r, action, model) for r in (a, b))
            assert o2._compatible(a, b, ta, tb, split)
            for x, y in ((ta.benign, tb.benign), (ta.emergency, tb.emergency)):
                assert x.a[:split + o2.FIFO] == y.a[:split + o2.FIFO]

    # A future peak must not change the launch ceiling or early age displacement.
    record = next(r for r in records["roots"] if r["root_id"] == 4)
    speeds = list(record["b0_speed_mps"])
    speeds[99] = 25.
    other = o2.root_from_receipt(dict(record, b0_speed_mps=speeds))
    assert o2._history_split(a, other) == 99
    first, second = (o2.evaluate_action(r, o2.Action(), o2.RAY) for r in (a, other))
    assert o2._compatible(a, other, first, second, 99)
    assert first.benign.age_shift == second.benign.age_shift


def test_tied_threat_delivery_requires_common_brake_even_if_keep_is_safe():
    roots = [replace(_root(i, entry=entry), sightline_m=0., hazard_onset_tick=80,
                     follower_gap_m=60.) for i, entry in enumerate((116, 126))]
    action = o2.Action()
    (keep_a, brake_a), (keep_b, brake_b) = [list(o2._continuations(r, action)) for r in roots]
    assert keep_a.contact and keep_b.admissible(roots[1], True)
    assert not o2._compatible(*roots, brake_a, keep_b, math.inf)
    assert o2._compatible(*roots, brake_a, brake_b, math.inf)
    for r, brake in zip(roots, (brake_a, brake_b)):
        assert brake.admissible(r, True) and brake.front_margin == pytest.approx(2.04)
    arm = o2.compute_frontier_v2(roots, bank=[action])["regimes"][o2.R7]["with_ER"]
    assert arm["curve"][-1]["K"] == 2 and arm["curve"][-1]["U_shared_bank"] == 0.
    plan, = arm["equivalence_classes"]
    assert [(m["delivery_tick"], m["E_recourse"]) for m in plan["member_actions"]] == [
        (80, "BRAKE_UNTIL_CLEAR"), (80, "BRAKE_UNTIL_CLEAR")]


@pytest.mark.parametrize("gear_tick", [79, 80])
def test_tied_threat_at_80_can_only_branch_on_prior_applied_gear(gear_tick):
    # The early crossing requires BRAKE. At the later, persistent crossing
    # only KEEP clears the lane in time. Both threats look identical at 80.
    roots = []
    for i, (entry, end) in enumerate(((116, 153), (126, 310))):
        gears = [1] * 157
        gears[gear_tick] = i
        roots.append(replace(_root(i, entry=entry, end=end), sightline_m=0., hazard_onset_tick=80,
                             follower_gap_m=60., metadata=dict(b0_gears=gears)))
    arm = o2.compute_frontier_v2(roots)["regimes"][o2.R7]["with_ER"]
    point = arm["curve"][-1]
    assert point["K"] == 2 and point["U_root_bank"] == 0.
    if gear_tick == 80:
        assert point["U_shared_bank"] is None and point["status"] == "shared_bank_infeasible"
    else:
        assert point["U_shared_bank"] == 0.
    plan, = arm["equivalence_classes"]
    assert [(m["delivery_tick"], m["E_recourse"]) for m in plan["member_actions"]] == [
        (80, "BRAKE_UNTIL_CLEAR"), (80, "BRAKE_UNTIL_CLEAR" if gear_tick == 80 else "KEEP")]
    assert o2._history_split(*roots) == gear_tick + 1


def test_later_b0_split_cannot_authorize_different_earlier_recourse():
    # The bank opens at 90. An observation at 85 cannot justify KEEP
    # versus BRAKE at a tied threat delivered five decisions earlier.
    roots = [replace(_root(i, entry=entry), sightline_m=0., hazard_onset_tick=80,
                     follower_gap_m=60., metadata=dict(b0_gears=[1] * 84 + [i]))
             for i, entry in enumerate((116, 126))]
    assert o2._history_split(*roots) == 85
    bank = [o2.Action(), o2.Action(90, 1.)]
    arm = o2.compute_frontier_v2(roots, bank=bank)["regimes"][o2.R7]["with_ER"]
    assert arm["curve"][-1]["U_shared_bank"] == 0.
    assert [m["E_recourse"] for c in arm["equivalence_classes"] for m in c["member_actions"]] == [
        "BRAKE_UNTIL_CLEAR", "BRAKE_UNTIL_CLEAR"]


def test_singleton_price_compares_at_least_gain_even_for_costly_timeout():
    root = _root(entry=126, completion=145.)
    bank = [o2.Action(), o2.Action(62, 1., True)]
    result = o2.compute_frontier_v2([root], bank=bank)["regimes"][o2.R7]["without_ER"]
    group, = result["equivalence_classes"]
    timeout, safe = group["options"]
    assert timeout["achieved_K"] == 0 and timeout["shared_sum_burden"] == pytest.approx(.190847325)
    assert safe["achieved_K"] == 1 and safe["shared_sum_burden"] == 0.
    for option in group["options"]:
        assert option["independent_sum_burden"] == option["shared_at_least_sum_burden"] == 0.
        assert option["nonanticipativity_price"] == 0.


def test_shared_dev_trio_and_hierarchy(dev_receipt):
    records, roots = dev_receipt
    group = [roots[i] for i in (23, 20, 21)]
    result = o2.compute_frontier_v2(group, controllers=records["controllers"])
    assert result["achieved_controller_points"] == records["controllers"]
    assert result["primary_regime"] == o2.R7 and o2.ABS in result["regimes"]
    for bind, cost, shared, tick in (("without_ER", .544018661, .840040331, 110),
                                     ("with_ER", .743214715, 1.011843763, 115)):
        arm = result["regimes"][o2.R7][bind]
        plan, = arm["equivalence_classes"]
        assert plan["root_ids"] == [20, 21, 23]
        assert plan["earliest_distinguishing_delivery_tick"] == tick
        assert plan["shared_prefix_action"]["applied_end_exclusive"] == tick + o2.FIFO
        assert plan["independent_sum_burden"] == pytest.approx(cost)
        assert plan["shared_sum_burden"] == pytest.approx(shared)
        assert plan["nonanticipativity_price"] == pytest.approx(shared - cost)
        for p in arm["curve"]:
            assert p["L_relax"] <= p["U_root_bank"] <= p["U_shared_bank"]
            assert p["U_shared_bank"] == pytest.approx(shared / 3.)
            assert p["shared_achieved_K"] == 3
            assert "U_controller" not in p


def test_shared_dp_matches_exhaustive_legal_timeouts_across_classes():
    roots = [_root(i, gear=0, completion=145., end=end) for i, end in enumerate((153, 164, 179))]
    roots[2] = replace(roots[2], occ_gaps_m=(69.6,))  # delivered B0 discriminator
    bank = [o2.Action(40, 8.), o2.Action(55, 8., True), o2.Action(62, 1., True)]
    panel = o2.compute_frontier_v2(roots, bank=bank)["regimes"][o2.R7]["without_ER"]
    assert [c["root_ids"] for c in panel["equivalence_classes"]] == [[0, 1], [2]]
    trials = [[t for a in bank for t in o2._continuations(r, a)] for r in roots]
    feasible = []
    for items in itertools.product(*trials):
        if not all(t.admissible(r, False) for r, t in zip(roots, items)):
            continue
        a, b = items[:2]
        # Same benign signals, and identical threats until capture 154.
        # Different bank onsets already diverge before any possible reveal.
        if a.benign.a != b.benign.a or a.emergency.a[:154 + o2.FIFO] != b.emergency.a[:154 + o2.FIFO]:
            continue
        feasible.append((sum(t.e_safe for t in items), math.fsum(t.legacy for t in items) / 3))
    for p in panel["curve"]:
        assert p["U_shared_bank"] == min(cost for k, cost in feasible if k >= p["K"])
    assert panel["curve"][0]["shared_achieved_K"] == 0
    assert panel["curve"][-1]["nonanticipativity_price"] > 0.


def test_shared_prefix_allows_distinct_actions_only_after_pairwise_delivery():
    # The first root splits at issue 50. The other two must keep sharing.
    roots = [replace(_root(i), sightline_m=0., hazard_onset_tick=d) for i, d in enumerate((50, 70, 80))]
    labels = [o2.Action(40, 1.), o2.Action(40, 2.), o2.Action(40, 3.)]
    base = o2.evaluate_action(roots[0], o2.Action())

    def row(i, first_change):
        commands = list(base.benign.a)
        commands[first_change + o2.FIFO] += .25 * (i + 1)
        trace = replace(base.benign, a=commands, delivery=roots[i].hazard_onset_tick)
        return [replace(base, action=labels[i], benign=trace, emergency=trace, front_margin=1.)]

    good = [row(0, 50), row(1, 70), row(2, 80)]
    assert 3 in o2._shared_choices(roots, good)
    report = o2._class_options(roots, good, o2.pre_decision_info_key(roots[0], [], 0))[0]
    assert report["shared_prefix_action"]["mode"] == "SHARED_COMMAND_PREFIX"
    assert len(report["shared_prefix_action"]["applied_commands"]) == 50 + o2.FIFO
    assert not o2._shared_choices(roots, [row(0, 49), *good[1:]])
    assert not o2._shared_choices(roots, [good[0], row(1, 69), good[2]])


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


def test_b0_emg_archive_separates_delivery_decision_actuation_and_response():
    rows = list(_episodes(2))
    for row in rows:
        if row["root_id"] == 1:
            row["root"]["criticality_profile"].update(obs_delay_s=.15, rear_speed_mps=14.)
            # The fixture shares source traces across arms, so replace the timeline per row.
            row["run"]["timeline"] = dict(row["run"]["timeline"], obs_delay_ticks=3, obs_delay_s=.15)
    episode = next(r for r in rows if r["root_id"] == 1 and r["regime"] == "E" and r["arm"] == "B0_emg")
    run = episode["run"] = dict(_episode_run("E", 0.), collisions=[])
    run["timeline"].update(first_delivered_los_frame=128, obs_delay_ticks=3, obs_delay_s=.15,
                           actuation_delay_ticks=2)
    x = 0.
    for t, snapshot in enumerate(run["snapshots"]):
        # One extra tick passes between the first feedback and a measured speed drop.
        speed = max(3., 13. - .5 * max(0, t - 101))
        snapshot["actors"][0].update(x=x, vx=speed)
        x += speed * telemetry.DT
        if t < len(run["decisions"]):
            step = run["decisions"][t]
            step["observation"]["ego"]["speed_mps"] = speed
            applied = step["receipt"]["u_applied"]
            step["receipt"].update(u_base=dict(applied),
                                   u_selected=dict(applied, brake=float(98 <= t < 119)))
            applied["brake"] = float(100 <= t < 121)
    roots, _, _ = cli.analyze_episodes(rows, expected_roots=2)
    assert roots[1].follower_speed_mps == 13. and roots[1].follower_cruise_speed_mps == 14.
    assert len(roots[1].brake_samples) == 6
    trace = roots[1].b0_emg_trace
    assert trace["actual_ego_center_by_tick_m"][0] == (0., 0.)
    assert trace["actual_hazard_center_by_tick_m"][0] == (80.5, 3.5)
    assert trace["actual_hazard_center_by_tick_m"][-1] == (80.5, -3.)
    assert trace["actual_ego_half_extents_by_tick_m"] == ((2., 1.),) * 162
    assert trace["actual_hazard_half_extents_by_tick_m"] == ((.4, .4),) * 162
    assert trace["actual_speed_by_tick_mps"][101:103] == (13., 12.5)
    assert trace["actual_applied_brake_by_tick"][99:101] == (0., 1.)
    assert trace["actual_brake_cmd_by_tick"][97:99] == (0., 1.)
    assert trace["actual_applied_gear_by_tick"] == (1,) * 161
    assert trace["actual_grade_by_tick"] == (None,) * 162
    assert trace["actual_longitudinal_accel_by_tick"][100:102] == (0., -10.)
    assert trace["actual_brake_interval_end_ticks"] == tuple(range(101, 122))
    assert trace["actual_brake_interval_start_speed"] == trace["actual_speed_by_tick_mps"][100:121]
    assert trace["actual_brake_interval_end_speed"] == trace["actual_speed_by_tick_mps"][101:122]
    o2._verify_measured_channels(roots[1])
    retagged = [dict(sample, arm="V5_full") for sample in roots[1].brake_samples]
    with pytest.raises(ValueError, match="B0_emg calibration"):
        o2._verify_measured_channels(replace(roots[1], brake_samples=retagged))
    with pytest.raises(ValueError, match="archived clearances"):
        boxes = dict(trace, actual_hazard_center_by_tick_m=[(0., 0.)] * 162)
        o2._verify_measured_channels(replace(roots[1], b0_emg_trace=boxes))
    with pytest.raises(ValueError, match="archived braking"):
        released = dict(trace, actual_applied_brake_by_tick=[0.] * 161)
        o2._verify_measured_channels(replace(roots[1], b0_emg_trace=released))
    for sample in roots[1].brake_samples:
        assert sample["arm"] == "B0_emg" and sample["root_uid"] == roots[1].root_uid
        endpoint = sample["interval_end_tick"]
        assert sample["speed_mps"] == trace["actual_speed_by_tick_mps"][endpoint - 1]
        assert sample["decel_mps2"] == trace["brake_response_by_tick_mps2"][endpoint]
    audit = o2.compute_frontier_v2(roots, bank=[o2.Action()])["m_safe_discrepancy_audit"]
    assert audit["conflict_count"] == audit["measured_trace_count"] == 1
    record, = audit["roots"]
    assert record["root_id"] == 1 and record["physical_los_tick"] == 95
    assert record["delivered_obs_tick"] == record["first_b0_emg_brake_decision_tick"] == 98
    assert record["first_applied_brake_tick"] == 101 and record["first_measured_brake_response_tick"] == 102
    assert record["actual_min_speed_mps"] == 3. and record["actual_min_front_gap_m"] > 0.
    assert record["first_contact_tick"] is record["first_overlap_tick"] is None
    assert record["actual_peak_prefix_decel_mps2"] == 10. > record["model_peak_prefix_decel_mps2"]
    assert record["first_conflict_interval_end_tick"] == 123 and record["model_min_prefix_speed_mps"] > 6.
    assert record["fifo_zero_still_conflicts"] is True
    assert record["ranked_diagnostic_evidence"] == ["stronger_measured_prefix_braking"]
    assert "primary_discrepancy_cause" not in record
    assert record["actual_min_prefix_speed_mps"] == audit["actual_min_prefix_speed_mps"] == 3.
    assert record["actual_peak_prefix_decel_tick"] == audit["actual_peak_prefix_decel_tick"] == 102
    assert record["actual_speed_before_peak_decel_mps"] == audit["actual_speed_before_peak_decel_mps"] == 13.
    assert audit["actual_at_or_below_low_speed_count"] == 1
    assert audit["model_at_or_below_low_speed_count"] == 0
    assert audit["factorial_attribution_summary"]["total_replays"] == 16
    result = record["factorial_attribution"]
    assert result["combinations_safe_mask"] == 0xaaaa
    assert result["necessary_factors"] == ["brake_response"]
    assert result["minimal_sufficient_sets"] == [result["necessary_factors"]]
    assert result["attribution_status"] == "singleton_sufficient"
    assert result["sufficient_single_factors"] == ["brake_response"]


def test_actual_prefix_peak_includes_conflict_endpoint_and_excludes_later_spike():
    run = dict(_episode_run("E", 0.), collisions=[])
    for t, step in enumerate(run["decisions"]):
        # The modeled conflict ends at 117. The larger drop to 1.5 m/s
        # immediately afterwards must not enter either prefix statistic.
        speed = 13. - .5 * max(0, t - 99) if t <= 116 else 3.15 if t == 117 else 1.5
        step["observation"]["ego"]["speed_mps"] = speed
        step["receipt"]["u_applied"]["brake"] = float(99 <= t <= 117)
        step["receipt"]["u_selected"]["brake"] = float(99 <= t <= 117)
    trace = cli._emergency_trace(run, "occ_ped_dart")
    root = replace(_root(m_safe=True), b0_emg_trace=trace)
    row, = o2.m_safe_discrepancy_audit([root])["roots"]
    assert row["first_conflict_interval_end_tick"] == row["actual_peak_prefix_decel_tick"] == 117
    assert row["actual_min_prefix_speed_mps"] == 3.15 > row["actual_min_speed_mps"]
    assert row["actual_speed_before_peak_decel_mps"] == 4.5
    assert row["actual_peak_prefix_decel_mps2"] == pytest.approx(27.)
    assert row["actual_peak_decel_mps2"] > row["actual_peak_prefix_decel_mps2"]
    assert row["actual_at_or_below_low_speed"] and not row["model_at_or_below_low_speed"]


def test_ego_posted_limit_is_never_a_follower_cruise_target():
    run = dict(posted_speed_limit_mps=8.333)
    assert cli._follower_cruise(run, {}) is None
    assert cli._follower_cruise(dict(run, config=None), None) is None
    assert cli._follower_cruise(run, dict(rear_speed_mps=17.)) == 17.
    for key in ("rear_speed_mps", "follower_cruise_speed_mps", "cruise_speed_mps"):
        for parent in ("profile", "criticality_profile", "follower_control", "config"):
            assert cli._follower_cruise(dict(run, **{parent: {key: 14.}}), {}) == 14.
        assert cli._follower_cruise(dict(run, config={"follower_control": {key: 15.}}), {}) == 15.
        assert cli._follower_cruise(dict(run, **{key: 16.}), {}) == 16.


def test_r92_measured_launch_cruise_ceiling_and_scripted_target(dev_receipt):
    _, roots = dev_receipt
    root = replace(roots[92], follower_cruise_speed_mps=17.)
    result = o2.compute_frontier_v2([root], bank=[o2.Action(40, 8.)])
    row, = result["follower_sensitivity"]["roots"]
    assert row["follower_speed_mps"] == pytest.approx(16.643206, abs=1.e-6)
    assert row["follower_cruise_speed_mps"] == 17.
    assert row["measured_launch_target"] == pytest.approx(-.002305, abs=5.e-7)
    assert row["configured_cruise_target"] == pytest.approx(-.000129, abs=5.e-7)
    # The Turn-14 sign flip resets the command on interval zero as the runner does.
    assert row["scripted_target_velocity"] == pytest.approx(.008361, abs=5.e-7)
    historical = o2.evaluate_action(root, o2.Action(40, 8.), o2.RAY, historical=True)
    assert historical.r_gap == row["configured_cruise_target"]
    with pytest.raises(ValueError):
        replace(root, follower_cruise_speed_mps=-1.)


def test_stationary_lag_eliminates_only_inconsistent_histories():
    fit = o2._StationaryLag()
    x, v = [], []
    for t in range(7):
        x.append(.65 * t)
        v.append(13.)
        # Frame zero repeats for three ticks, then one measurement goes missing.
        gap = None if t == 5 else 70. - x[max(0, t - 3)]
        assert fit.update(t, gap, x, v) == pytest.approx(69.95)
        assert set(fit.ranges) == (set(range(t, 7)) if t <= 3 else {3})
    # A late first return at constant velocity cannot distinguish lag from station.
    late = o2._StationaryLag()
    assert late.update(6, 70., x, v) == pytest.approx(69.95)
    assert set(late.ranges) == set(range(7))


def test_measurement_age_variants_and_missing_return():
    root = _root(lag=.15)
    edge = root.occ_near_m - root.half
    gaps = tuple(edge - .65 * max(0, t - root.lag) for t in range(root.horizon))
    root = replace(root, occ_gaps_m=gaps)

    def shift(variant, r=root):
        return o2.evaluate_action(r, o2.Action(), o2.RAY, measurement_age=variant).benign.age_shift

    assert shift(o2.EXACT) == 0.
    assert shift(o2.UNKNOWN) == pytest.approx(.05)
    assert shift(o2.WORST) == pytest.approx(3.9)
    assert shift(o2.UNKNOWN, replace(root, occ_gaps_m=(None,) * root.horizon)) == pytest.approx(3.9)
    ray = o2.compute_frontier_v2([root], bank=[o2.Action()])["regimes"][o2.R8][o2.RAY]
    assert set(ray) == {"exact_timestamp_odometry", "unknown_age_set_membership",
                        "worst_case_6tick_displacement"}


def _physical_reserves(root, trace):
    """Recompute the committed endpoint independently of _age_shift and _pulse."""
    limit, ray = o2._crossing_limit(root), o2._ray_station(root)
    for j, command in enumerate(trace.a):
        capture = j - o2.FIFO - root.lag
        if capture >= 0 and trace.x[capture] > ray:
            break
        endpoint = trace.x[j + 1] + o2._backup(trace.v[j + 1], command, root.high_brake)
        yield j, limit - endpoint


@pytest.mark.parametrize("rid", [56, 57, 59])
def test_unknown_age_cannot_move_the_physical_crossing_downstream(dev_receipt, rid):
    _, roots = dev_receipt
    root = replace(roots[rid], follower_cruise_speed_mps=17.)
    action = o2.Action(40, 8.)
    for historical in (True, False):
        trial = o2.evaluate_action(root, action, o2.RAY, measurement_age=o2.UNKNOWN,
                                   historical=historical)
        assert trial.admissible(root, True)
        margins = dict(_physical_reserves(root, trial.benign))
        assert min(margins.values()) >= 0.
        if historical:
            # Hold the original cruise schedule fixed to exercise the exact
            # interval where the odometry residual used to allow -0.013470 m.
            assert margins[192] == pytest.approx(.00002877226758)


@pytest.mark.parametrize("age", [o2.EXACT, o2.UNKNOWN, o2.WORST])
def test_all_dev_admissible_ray_continuations_have_physical_clearance(dev_receipt, age):
    _, roots = dev_receipt
    assert len(roots) == 84
    checked = 0
    for original in roots.values():
        cruise = STRATA[original.criticality_stratum]["rear_speed_mps"]
        root = replace(original, follower_cruise_speed_mps=cruise)
        for action in o2.action_bank():
            for trial in o2._continuations(root, action, o2.RAY, measurement_age=age):
                # ER binding can only remove trials from this set.
                if not trial.admissible(root, False) or root.occ_near_m is None:
                    continue
                for trace in (trial.benign, trial.emergency):
                    for j, margin in _physical_reserves(root, trace):
                        assert margin >= 0., (root.root_id, age, action, j, margin)
                        checked += 1
                    if trial.emergency is trial.benign:
                        break
    assert checked > 0


def test_abs_calibration_conditions_on_speed_gear_pedal_history_and_grade():
    run = _episode_run("E", 0.)
    run["snapshots"][0]["actors"][0]["pitch"] = -1.2
    for t, speed in enumerate((13., 5.5, 5.4, 4.0)):
        step = run["decisions"][t]
        step["receipt"]["u_applied"]["brake"] = float(t < 3)
        step["receipt"]["u_selected"]["brake"] = float(t < 3)
        step["observation"]["ego"]["speed_mps"] = speed
    samples = tuple(cli._brake_samples(run, arm="V5_full", root_uid="root-0"))
    assert [s["interval_end_tick"] for s in samples] == [2, 3]
    assert all(s["arm"] == "V5_full" and s["root_uid"] == "root-0" for s in samples)
    assert cli._emergency_trace(dict(run, collisions=[]), "occ_ped_dart")["actual_grade_by_tick"][0] == -1.2
    assert [s["decel_mps2"] for s in samples] == pytest.approx([2., 28.])
    cells = o2.calibrate_braking([replace(_root(), brake_samples=samples)])
    with pytest.raises(ValueError, match="unbound"):
        o2.calibrate_braking([replace(_root(1), brake_samples=samples)])
    assert o2.braking_envelope(5., 1, 1., 1., -1.2, cells) == pytest.approx((2., 28.))
    for gear, history, grade in ((0, 1., -1.2), (1, 0., -1.2), (1, 1., 1.2)):
        assert o2.braking_envelope(5., gear, 1., history, grade, cells) == (6., o2.STRONG_LOW)
    assert o2.braking_envelope(5., 1, .5, 1., -1.2, cells) == (3., o2.STRONG_LOW * .5)
    assert o2.braking_envelope(6.1, 0, 1.) == (3.65, 3.65)
    assert o2.braking_envelope(6.1, 1, 1.) == (6., 6.)


def test_abs_sensitivity_strong_braking_stresses_rear_on_same_pedals():
    root, action = _root(), o2.Action(40, 8.)
    primary = o2.evaluate_action(root, action, o2.R7)
    sensitivity = o2.evaluate_action(root, action, o2.ABS)
    assert sensitivity.benign.a == primary.benign.a
    assert sensitivity.front_margin == primary.front_margin > 0.
    assert sensitivity.r_gap < 0. < primary.r_gap
    assert primary.admissible(root, True) and not sensitivity.admissible(root, False)


def test_prospective_gear_witnesses_r4_to_r7_ignore_future_v5(dev_v2):
    original, _ = dev_v2
    roots = [o2.root_from_receipt(r) for r in original["roots"]]
    # Solve both launch groups on the full bank with all other families
    # available for training. No other launch can constrain their choices.
    panel = [r for r in roots if 4 <= r.root_id <= 7]
    assert [r.metadata["v5_gear_tick"] for r in panel] == [67, 67, 69, 67]
    report = o2._GearReport(roots, 40)
    primary = o2._BankReport(o2.R7, 40, None, o2.CONFIGURED)
    groups = {}
    for root in panel:
        groups.setdefault(o2.pre_decision_info_key(root, (), 0), []).append(root)
    for group in groups.values():
        rows = [[t for a in o2.action_bank() for t in o2._continuations(r, a)] for r in group]
        first_class = len(primary.classes[False])
        for key, members, trials in o2._issue_groups(group, rows, 40):
            primary.add(members, trials, key)
        report.add(group, rows, primary, first_class)
    sensitivity = report.finish(panel)
    for branch in ("without_ER", "with_ER"):
        witnesses = {w["root_id"]: w for w in sensitivity[branch]["shared_witnesses"]}
        assert set(witnesses) == {4, 5, 6, 7}
        for root in panel:
            witness = witnesses[root.root_id]
            action = o2._action_from_record(witness["action"])
            training = report.training[root.family_uid]
            trials = []
            for world in (root, replace(root, gear=1 - root.gear)):
                nominal = list(o2._continuations(world, action))
                candidates = o2._gear_choices(world, action, nominal, 40, training)
                choice = next(c for c in candidates if c.recourse == witness["E_recourse"])
                assert choice.admissible(world, branch == "with_ER")
                assert choice.legacy == witness["worst_burden"]
                for trial in choice.variants:
                    for path in (trial.benign, trial.emergency):
                        assert path.a[39 + o2.FIFO] == -o2.GEAR_ZERO_BRAKE
                trials.append(choice)
            # Exact equality covers every command, including the pending FIFO.
            assert trials[0] == trials[1]


def test_prospective_gear_unknown_launch_and_delayed_update(dev_v2):
    original, _ = dev_v2
    root = o2.root_from_receipt(next(r for r in original["roots"] if r["root_id"] == 4))
    action = o2.Action(60, 6.5)
    for tape in ([], [None] * 60, [0] * 38 + [1], [0] * 39 + [1]):
        world = replace(root, metadata=dict(root.metadata, b0_gears=tape))
        trial = next(o2._continuations(world, action, gear_transition=(60, 1, {})))
        # At issue 39, only B0[38] can supply strong brake authority.
        expected = -3.7194573497 if len(tape) == 39 else -o2.GEAR_ZERO_BRAKE
        assert trial.benign.a[45] == pytest.approx(expected)


@pytest.fixture(scope="module")
def r4_replay():
    source = (Path(__file__).resolve().parents[2] / "docs/hegel_contingency/turn15_receipts"
              / "t15_o2_v2_shared_frontier_dev_crit_receipt.json")
    record = json.loads(o2.validate_dev_path(source).read_bytes())["roots"][0]
    panel = o2.compute_frontier_v2([o2.root_from_receipt(record)],
                                   bank=[o2.Action(), o2.Action(40, 8.)])
    receipt = json.loads(json.dumps(panel, allow_nan=False))
    o2.verify_o2_v2_receipt_consistency(receipt)
    return receipt


@pytest.mark.parametrize("path,value", [
    (("budget",), 0.),
    (("primary_regime",), o2.ABS),
    (("k_flatness_note",), "changed"),
    (("nominal_historical_plant",), "changed"),
    (("contact_veto_semantics",), "changed"),
    (("hierarchy",), []),
    (("objective",), "changed"),
    (("information_model",), "changed"),
    (("controller_scope",), "changed"),
    (("braking_sensitivity", "threshold_mps"), 0.),
    (("follower_sensitivity", "assumptions"), "changed"),
    (("follower_sensitivity", "roots", 0, "configured_cruise_target"), -1.),
    (("follower_sensitivity", "measured_launch_target_ray_bank", "with_ER",
      "feasible_roots_min_burden_sum_over_N"), -1.),
    (("regimes", o2.R7, "without_ER", "feasible_roots_count"), 0),
    (("regimes", o2.ABS, "rejection_attribution", 0, "best_r_gap_m"), -100.),
    (("regimes", o2.R8, o2.RAY, o2.EXACT, "model", "fifo_ticks"), float(o2.FIFO)),
    (("regimes", o2.R8, o2.RAY, o2.UNKNOWN, "with_ER", "feasible_roots_min_burden_sum_over_N"), -1.),
    (("regimes", o2.R8, o2.RAY, o2.WORST, "rejection_attribution", 0, "action_count"), 0),
    (("regimes", o2.R8, o2.STRICT, "livelock_certificates", 0, "separation_m"), -1.),
    (("causal_gear_uncertainty_sensitivity", "transition_envelopes"), []),
])
def test_r4_replay_binds_complete_reports(r4_replay, path, value):
    from copy import deepcopy

    receipt = deepcopy(r4_replay)
    target = receipt
    for key in path[:-1]:
        target = target[key]
    assert o2.canonical_digest(target[path[-1]]) != o2.canonical_digest(value)
    target[path[-1]] = value
    with pytest.raises(ValueError, match="inconsistent"):
        o2.verify_o2_v2_receipt_consistency(receipt)


def test_r4_replay_rejects_rehashed_relaxation_and_consistently_removed_livelock(r4_replay):
    from copy import deepcopy

    receipt = deepcopy(r4_replay)
    receipt["roots"][0]["relaxation"]["cost"] = 1.
    receipt["provenance"]["input_world_digest"] = o2.canonical_digest(receipt["roots"])
    with pytest.raises(ValueError, match="relaxation"):
        o2.verify_o2_v2_receipt_consistency(receipt)

    receipt = deepcopy(r4_replay)
    strict = receipt["regimes"][o2.R8][o2.STRICT]
    assert strict["livelock_roots_count"] == len(strict["livelock_certificates"]) == 1
    strict.update(livelock_roots_count=0, livelock_certificates=[])
    with pytest.raises(ValueError, match="regime"):
        o2.verify_o2_v2_receipt_consistency(receipt)
