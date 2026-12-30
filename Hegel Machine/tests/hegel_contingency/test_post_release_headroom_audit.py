"""Synthetic post-handoff tapes with real delivered-IPC and terminal geometry checks."""
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

PROJECT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(PROJECT / "src"), str(PROJECT / "scripts/hegel_contingency"), *sys.path]):
    import audit_post_release_headroom as cli
    from hegel_contingency import post_release_headroom_audit as audit
    from hegel_contingency.canonical import canonical_digest
    from hegel_contingency.ipc_protocol import make_step


def _actor(actor_id, x, y):
    return dict(actor_id=actor_id, x=x, y=y, yaw=0., box_offset=[0., 0., 0.], extent=[2., 1., 1.])


def _run(world="N", *, release=58, delay=0, speed=10., ticks=300, cue=True, threat=30):
    decisions, snapshots = [], []
    idle = dict(steer=0., brake=0., throttle=0., gear=1)
    for t in range(ticks):
        x = speed * t * .05
        ego = dict(speed_mps=speed, accel_mps2=0., ego_half_width_m=1., geometry_valid=True, lane_width_m=3.5,
                   lateral_offset_m=0., relative_heading_rad=0., ego_half_length_m=2., speed_limit_mps=13.)
        front = []
        if cue:
            gap = max(0., 20. - max(0, t - 2) * speed * .05)
            front.append(dict(kind="occluder", gap_m=gap, lateral_m=3.5, speed_mps=0.))
        if "E" in world and t == threat:
            front.append(dict(kind="pedestrian", gap_m=5., lateral_m=2.8, speed_mps=2.))
        rear = [dict(kind="vehicle", gap_m=24., speed_mps=9., lateral_m=0.)] if "R" in world else []
        obs = make_step(t * 50_000_000, ego, front, rear, [], [], [])
        phase = "BASE"
        if 10 <= t < release + 3:
            phase = "COMMITTED" if t < release else "RECOVERING"
        receipt = dict(phase=phase, u_applied=idle.copy(), u_selected=idle.copy(), emergency_active=False,
                       arbitration_reason="base" if phase == "BASE" else "preventive_braking")
        decisions.append(dict(receipt=receipt, observation=obs))
        snapshots.append(dict(frame=t, actors=[_actor(1, x, 0.), _actor(2, 24., 3.5)]))
    return dict(decisions=decisions, actors=dict(ego=1, van=2), snapshots=snapshots, prehistory_s=3.5,
                timeline=dict(observation_start_frame=0, obs_delay_ticks=2, actuation_delay_ticks=delay,
                              launch_control=idle, rear_response_delay_s=1.3),
                criticality_profile=dict(rear_speed_mps=9.), follower_response_delay_s=1.3,
                controller_speed_limit_mps=13.)


def _twins(**kwargs):
    return {w: _run(w, **kwargs) for w in audit.recovery.WORLDS}


def _apply(run, k, **control):
    delay = run["timeline"]["actuation_delay_ticks"]
    run["decisions"][k-delay]["receipt"]["u_selected"].update(control)
    run["decisions"][k]["receipt"]["u_applied"].update(control)


def _audit(runs):
    return audit.audit_root(_run(speed=13.), runs)


def test_saturated_incumbent_despite_positive_deficit_stops():
    runs = _twins()
    for k in range(58, 156):
        _apply(runs["N"], k, throttle=1.)
    row = _audit(runs)
    assert row["post_release_spend"] > 0.
    assert row["blocking_reason"] == "NO_ACCELERATION_HEADROOM"
    assert row[audit.STRICT] == row[audit.UNCONDITIONAL] == 0.
    summary = audit._summary([dict(row, root_id=20)], {})
    assert summary["gate_verdict"] == "STOP_POST_RELEASE_HEADROOM"
    assert summary["unconditional_at_or_below_threshold"]
    assert not summary["controller_edit_authorized"]


def test_clear_fifo_and_slew_limited_ramp_credits_only_mutable_effort():
    runs = _twins(delay=3)
    n = runs["N"]
    n["timeline"]["actuation_limits"] = {"throttle": .5}
    for k in (60, 61, 62, 63, 64, 69, 70):
        _apply(n, k, brake=.05)
    before = canonical_digest(runs)
    row = _audit(runs)
    assert canonical_digest(runs) == before
    assert row["incumbent_release_tick"] == 58
    assert row["t_star"] == 61
    assert row["first_mutable_application"] == 64 and row["first_speed_tick"] == 65
    assert row["committed_accelerations_mps2"] == pytest.approx([-.3] * 3)
    a = [row["previous_acceleration_mps2"]] + row["mutable_accelerations_mps2"]
    assert a[:3] == pytest.approx([-.3, .2, .7])
    assert max(a) == 1.5 and all(abs(x - y) <= .5 + 1.e-10 for x, y in zip(a, a[1:]))
    speeds = row["optimistic_speed_mps"]
    assert len(speeds) == 157 - 64 and max(speeds) <= 13.
    assert row["headroom_bound_speed"] == pytest.approx(math.fsum(v - 10. for v in speeds[1:]) / (157 * 13.))
    assert row["headroom_bound_effort"] == pytest.approx(.10 / 157)
    assert row[audit.STRICT] == pytest.approx(row["headroom_bound_speed"] + row["headroom_bound_effort"])
    assert 0. < row[audit.STRICT] <= row[audit.UNCONDITIONAL] <= row["post_release_spend"]
    summary = audit._summary([dict(row, root_id=i) for i in audit.REVIEW_ROOTS], {})
    assert summary["r20_21_23_post_release_subtotal"] == pytest.approx(3 * row["post_release_spend"])
    assert summary["gate_verdict"] == audit.REVIEW
    assert not row["controller_edit_authorized"] and not summary["controller_edit_authorized"]
    assert summary.pop("sha256") == canonical_digest(summary)


@pytest.mark.parametrize("blocker", ["lead", "side", "red", "monitor", "ownership"])
def test_obligations_veto_both_bounds(blocker):
    runs = _twins(release=145)
    for step in runs["N"]["decisions"][148:]:
        obs = step["observation"]
        vehicle = dict(kind="vehicle", speed_mps=0., lateral_m=0., gap_m=.1)
        if blocker == "lead":
            obs["visible_front_tracks"].append(vehicle)
        if blocker == "side":
            obs["visible_side_tracks"].append(vehicle)
        if blocker == "red":
            obs["ego"]["red_light_stop_dist_m"] = 2.
        if blocker == "monitor":
            step["receipt"]["monitor_record"] = {"unresolved_conflict": True}
        if blocker == "ownership":
            step["receipt"]["phase"] = "RECOVERING"
    row = _audit(runs)
    assert row[audit.STRICT] == row[audit.UNCONDITIONAL] == 0.
    assert row["unconditional"]["blocking_reason"]


@pytest.mark.parametrize("reentry", ["override", "reacquire"])
def test_t17_p1_09_tick_154_intervention_cannot_retime_tick_61(reentry):
    runs = _twins()
    original = _audit(runs)
    assert original["authority_sensitivity"] is None
    steps = runs["N"]["decisions"]
    if reentry == "override":
        steps[154]["receipt"]["monitor_record"] = {"override_applied": True}
    else:
        for step in steps[154:]:
            step["receipt"]["phase"] = "COMMITTED"
    row = _audit(runs)
    assert row["t_star"] == row["unconditional_first_eligible_tick"] == 61
    assert row["headroom_bound_legacy"] == original[audit.STRICT] == pytest.approx(.121999020088, abs=1.e-12)
    sensitivity = row["authority_sensitivity"]
    assert sensitivity["incumbent_reentry_tick"] == 154
    assert sensitivity["uninterrupted_authority_bound_legacy"] == row[audit.STRICT]
    assert sensitivity["pre_reentry_credit_legacy"] == pytest.approx(row[audit.STRICT] - 6. / (157 * 13.))
    summary = audit._summary([dict(row, root_id=20)], {})
    assert summary["authority_sensitivity"] == [dict(root_id=20, t_star=61, **sensitivity)]
    assert summary["gate_verdict"] == audit.REVIEW
    assert not summary["controller_edit_authorized"] and summary["simulator_rollouts_executed"] == 0


@pytest.mark.parametrize("launch_speed", [10., 13.])
def test_t17_p1_09_delayed_issue_uses_no_future_speed_or_observer_veto(launch_speed):
    runs = _twins(delay=3)
    steps = runs["N"]["decisions"]
    steps[64]["observation"]["ego"]["speed_mps"] = launch_speed
    steps[156]["observation"]["front_cues"].append(dict(kind="hazard", score=1.))
    row = _audit(runs)
    assert row["t_star"] == 61 and row["first_mutable_application"] == 64
    assert row["support_relaxed"] and row["later_observer_veto_tick"] == 156
    if launch_speed == 13.:
        assert row["support_veto_reason"] == "NO_ACCELERATION_HEADROOM"
        assert row["headroom_bound_legacy"] == pytest.approx((156 - 64) * 3. / (157 * 13.))
    else:
        assert row["support_veto_reason"] == "ACTIVE_HAZARD_CUE"
        assert row["headroom_bound_legacy"] == _audit(_twins(delay=3))[audit.STRICT]


def test_t17_p1_10_218_ticks_supported_11_5_mps_witness_cannot_be_lost():
    runs = _twins(ticks=218)
    run = runs["N"]
    steps = run["decisions"]
    motion = audit.reference_motion(run)
    follower = audit.recovery._follower(runs["R"])
    full, reason = audit._envelope(steps, 61, 61, 13., {})
    assert reason is None
    assert audit._support_veto(run, motion, follower, 61, 61, full, 1.) == "INSUFFICIENT_LANE_SUFFIX_SUPPORT"
    witness, reason = audit._envelope(steps, 61, 61, 11.5, {})
    assert reason is None
    assert audit._support_veto(run, motion, follower, 61, 61, witness, 1.) is None
    # Both tapes have zero brake and steering effort. B0 cruises at 13 m/s.
    savings = math.fsum(v - 10. for v in witness.speeds[1:]) / (157 * 13.)
    assert savings == pytest.approx(.064674179324, abs=1.e-12)
    row = _audit(runs)
    assert row["t_star"] == row["bound_issue_tick"] == row["unconditional_first_eligible_tick"] == 61
    assert row["support_relaxed"] and not row["supported_fastest_ramp_ok"]
    assert row["support_veto_reason"] == "INSUFFICIENT_LANE_SUFFIX_SUPPORT"
    best = row["best_supported_cap_witness"]
    assert 11.5 <= best["cap_mps"] < 13.
    sampled, reason = audit._envelope(steps, 61, 61, best["cap_mps"], {})
    assert reason is None and audit._support_veto(run, motion, follower, 61, 61, sampled, 1.) is None
    assert row["headroom_bound_legacy"] >= best["speed_savings_legacy"] >= savings > audit.REQUIRED_RECOVERY
    assert row["headroom_bound_legacy"] == pytest.approx(.121999020088, abs=1.e-12)
    summary = audit._summary([dict(row, root_id=20)], {})
    assert summary["support_relaxed_roots"] == [20]
    assert summary["gate_verdict"] == audit.REVIEW


@pytest.mark.parametrize("veto", ["REAR_OBLIGATION", "INSUFFICIENT_LANE_SUFFIX_SUPPORT",
                                  "LEAD_SIDE_OR_RED_LIGHT_OBLIGATION"])
def test_t17_p1_10_failed_ramp_retains_even_a_small_physical_ceiling(veto):
    runs = _twins(release=145, ticks=157 if veto == "INSUFFICIENT_LANE_SUFFIX_SUPPORT" else 300)
    obs = runs["N"]["decisions"][155]["observation"]
    if veto == "REAR_OBLIGATION":
        obs["visible_rear_tracks"].append(dict(kind="vehicle", gap_m=.1, speed_mps=22., lateral_m=0.))
    if veto == "LEAD_SIDE_OR_RED_LIGHT_OBLIGATION":
        obs["ego"]["red_light_stop_dist_m"] = 5.
    row = _audit(runs)
    assert row["t_star"] == 148
    assert row["support_relaxed"] and row["support_veto_reason"] == veto
    assert 0. < row[audit.STRICT] == row[audit.UNCONDITIONAL] < audit.REQUIRED_RECOVERY
    assert audit._summary([dict(row, root_id=20)], {})["gate_verdict"] == audit.STOP


def test_t17_p1_10_current_red_reserve_blocks_issue_and_survives_dropout_in_support_check():
    runs = _twins(release=145)
    runs["N"]["decisions"][148]["observation"]["ego"]["red_light_stop_dist_m"] = 2.
    row = _audit(runs)
    assert row["blocking_reason_counts"]["LEAD_SIDE_OR_RED_LIGHT_OBLIGATION"] == 1
    assert row["t_star"] == 149
    assert row["support_veto_reason"] == "LEAD_SIDE_OR_RED_LIGHT_OBLIGATION"
    assert row["best_supported_cap_witness"] is None


def test_strict_uses_a_current_cue_even_after_recovery_scan_would_close():
    runs = _twins(release=42)
    assert audit.recovery.scan_clearance(runs["N"]["decisions"]).clear is None
    row = _audit(runs)
    assert row["unconditional_first_eligible_tick"] == 45
    assert row["t_star"] == row["first_valid_clear_tick"] > 45
    assert row["clearance_rules"] == [audit.recovery.SIGHTLINE]


@pytest.mark.parametrize("world", ["E", "E_R"])
def test_premature_rule_fails_closed_across_twins(world):
    runs = _twins(release=148)
    runs[world] = _run(world, release=148, threat=65)
    row = _audit(runs)
    assert row["disqualified_rules"] == [audit.recovery.SIGHTLINE]
    assert row[audit.STRICT] == 0. < row[audit.UNCONDITIONAL]


def test_no_cue_is_a_strict_stop_even_with_large_physical_ceiling():
    row = _audit(_twins(cue=False))
    assert row[audit.STRICT] == 0. and row["blocking_reason"] == "NO_VALID_CAUSAL_CLEARANCE"
    assert row[audit.UNCONDITIONAL] > audit.REQUIRED_RECOVERY
    summary = audit._summary([dict(row, root_id=20)], {})
    assert summary["gate_verdict"] == audit.STOP and not summary["unconditional_at_or_below_threshold"]
    assert summary["controller_edit_authorized"] is False


def test_last_useful_speed_tick_and_inclusive_stop():
    for release, expected in ((149, 152), (150, None)):
        row = _audit(_twins(delay=3, release=release))
        assert row["t_star"] == expected
        if expected is not None:
            assert row["first_speed_tick"] == 156
            assert row[audit.STRICT] == pytest.approx(.025 / (157 * 13.))
        else:
            assert row[audit.UNCONDITIONAL] == 0.
    row = dict(row, root_id=20, strict_cue_post_release_headroom=audit.REQUIRED_RECOVERY,
               unconditional_post_handoff_headroom=audit.REQUIRED_RECOVERY)
    assert audit._summary([row], {})["gate_verdict"] == audit.STOP


def test_t17_p1_10_later_cleared_splice_can_dominate_without_retiming_first_issue():
    runs = _twins(release=148)
    # An archived acceleration spike gives a later splice a higher launch speed.
    for step in runs["N"]["decisions"][152:]:
        step["observation"]["ego"]["speed_mps"] = 10.5
    row = _audit(runs)
    assert row["t_star"] == row["unconditional_first_eligible_tick"] == 151
    assert row["unconditional"]["t_star"] == row["bound_issue_tick"] == 152
    assert row[audit.UNCONDITIONAL] == row[audit.STRICT] > row["first_issue_bound_legacy"]
    assert row["later_dominating_issue"]["headroom_bound_legacy"] == row[audit.STRICT]


@pytest.mark.parametrize("name", ["unopened_confirmation", "replication", "cert_cohort", "sealed_T", "Track N",
                                  "Town11", "se%256cection", "stage_1b_12_2a", "heldout", "Halos"])
def test_inventory_rejected_before_first_read(tmp_path, name):
    (tmp_path / "a.jsonl").touch()
    (tmp_path / name).mkdir()
    with patch.object(audit.recovery, "read_dev_episodes") as reader:
        with pytest.raises(ValueError, match="FIREWALL"):
            audit.audit_archive(tmp_path)
        reader.assert_not_called()


def test_cli_read_only_and_rejects_incomplete_panel(tmp_path, capsys):
    archive = tmp_path / "dev"
    archive.mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        audit.audit_archive(archive)
    with patch.object(cli, "audit_archive", return_value={"gate_verdict": audit.STOP, "sha256": "test"}) as run:
        with pytest.raises(SystemExit):
            cli.main(["--archive", str(archive), "--output", str(archive / "out.json")])
        with pytest.raises(ValueError, match="FIREWALL"):
            cli.main(["--archive", str(archive), "--output", str(tmp_path / "certification.json")])
        run.assert_not_called()
        output = tmp_path / "report.json"
        args = ["--archive", str(archive), "--output", str(output)]
        assert cli.main(args) == 0
        with pytest.raises(SystemExit):
            cli.main(args)
        assert json.loads(output.read_text()) == run.return_value
        assert run.call_count == 1
    assert not list(archive.iterdir())


def test_invalid_pending_slew_cannot_be_repaired_in_place():
    runs = _twins(delay=3, release=149)
    _apply(runs["N"], 153, brake=1.)
    row = _audit(runs)
    assert row["blocking_reason_counts"]["INFEASIBLE_COMMITTED_FIFO"] == 1
    assert row[audit.STRICT] == row[audit.UNCONDITIONAL] == 0.


def test_queue_discontinuity_defers_issue_until_after_both_slew_jumps():
    runs = _twins(delay=3, release=144)
    _apply(runs["N"], 148, brake=1.)
    row = _audit(runs)
    # Ticks 147, 148 and 149 see one or both jumps in the immutable
    # prefix, including the jump from the previous application at 148.
    assert row["blocking_reason_counts"]["INFEASIBLE_COMMITTED_FIFO"] == 3
    assert row["t_star"] == row["unconditional_first_eligible_tick"] == 150
    assert row["first_speed_tick"] == 154 and row[audit.STRICT] > 0.


def test_join_uses_all_sixteen_cells_and_the_published_sparse_dev_identities():
    from hegel_contingency.dev_criticality_v1 import STRATA

    ledger = PROJECT / "docs/hegel_contingency/turn16_receipts/t16_o2_v2_paired_ledger.json"
    identities = json.loads(ledger.read_text())
    runs = _twins(release=156, ticks=157)
    evidence = audit._evidence(runs)
    keys = ("root_id", "root_uid", "family_uid", "variant_uid", "mechanism", "criticality_stratum")
    records = []
    for identity in identities:
        root = {k: identity[k] for k in keys}
        root.update(partition=audit.recovery.DEV, criticality_profile=STRATA[root["criticality_stratum"]])
        for arm in audit.recovery.ARMS:
            for world in audit.recovery.WORLDS:
                row = dict(root, root=root, regime=world, timing="exogenous", status="PASS")
                records.append((row, audit.recovery.TURN15, arm, {"run": runs[world]}))
    with patch.object(audit, "_evidence", return_value=evidence):
        summary = audit._join_panel(records)
        assert summary["roots"] == 84 and summary["archive"]["pass_episodes"] == 1344
        assert tuple(r["root_id"] for r in summary["requested_roots"]) == audit.REVIEW_ROOTS
        assert summary["gate_verdict"] == audit.STOP and not summary["controller_edit_authorized"]
        with pytest.raises(ValueError, match="incomplete"):
            audit._join_panel(records[1:])
        with pytest.raises(ValueError, match="duplicate PASS"):
            audit._join_panel([records[0], *records])
        row, _, arm, cell = records[1]
        with pytest.raises(ValueError, match="mixed archive revisions"):
            audit._join_panel([records[0], (row, audit.recovery.TURN12, arm, cell)])
