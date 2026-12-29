"""Synthetic Track S twins. No archived trajectories or CARLA installation required."""
import gzip
import math
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

PROJECT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(PROJECT / "src"), str(PROJECT / "scripts/hegel_contingency"), *sys.path]):
    import audit_v5_causal_recovery as cli
    from hegel_contingency import causal_recovery_audit as audit, tree_telemetry
    from hegel_contingency.canonical import canonical_digest
    from hegel_contingency.ipc_protocol import make_step


def _actor(key, x, y):
    return dict(actor_id=key, x=x, y=y, yaw=0., box_offset=[0., 0., 0.], extent=[2., 1., 1.])


def _run(*, threat=None, rear=False, start=72, release=135, speed=10., lag=2):
    steps, snapshots = [], []
    for t in range(170):
        x = t * speed * .05
        gap = max(0., 45. - max(0, t - lag) * speed * .05)
        tracks = [dict(kind="occluder", gap_m=gap, lateral_m=3.5, speed_mps=0.)]
        if t == threat:
            tracks.append(dict(kind="pedestrian", gap_m=5., lateral_m=2.8, speed_mps=2.))
        follower = [dict(kind="vehicle", gap_m=24., lateral_m=0., speed_mps=11.)] if rear else []
        ego = dict(speed_mps=speed, accel_mps2=0., ego_half_width_m=1., geometry_valid=True, lane_width_m=3.5,
                   lateral_offset_m=0., relative_heading_rad=0.)
        obs = make_step(t * 50_000_000, ego, tracks, follower, [], [], [])
        phase = "BASE"
        if start is not None and t >= start:
            phase = "COMMITTED" if t < release else "RECOVERING"
        control = dict(steer=0., brake=0., throttle=0., gear=1)
        receipt = dict(phase=phase, u_applied=control.copy(), u_selected=control.copy(),
                       emergency_active=False, arbitration_reason="preventive_braking")
        steps.append(dict(receipt=receipt, observation=obs))
        snapshots.append(dict(frame=t + 5, actors=[_actor(1, x, 0.), _actor(2, 49., 3.5)]))
    return dict(decisions=steps, timeline=dict(obs_delay_ticks=lag, observation_start_frame=5,
                                             rear_response_delay_s=1.3),
                actors=dict(ego=1, van=2), snapshots=snapshots, origin_m=0., reference_m=30.,
                criticality_profile=dict(rear_speed_mps=11.), follower_response_delay_s=1.3,
                controller_speed_limit_mps=13., prehistory_s=3.5)


def _twins(threat=86, rear_threat=86, **kwargs):
    return dict(N=_run(**kwargs), E=_run(threat=threat, **kwargs),
                R=_run(rear=True, **kwargs), E_R=_run(rear=True, threat=rear_threat, **kwargs))


@pytest.mark.parametrize("start,release", [(None, 0), (72, 73), (72, 92)])
def test_no_opportunity(start, release):
    runs = _twins(start=start, release=release)
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["first_recovery_eligible_tick"] is None
    assert row["first_actual_recovery_tick"] == (None if start is None else release)
    assert row["incumbent_preserved"]
    assert row["maximum_recoverable_cost"] == row["remaining_legacy_cost"] == 0.
    assert row["fifo_prefix_hash"] == audit.fifo_prefix_hash(runs["N"]["decisions"], 170)


def test_positive_release_preserves_both_prefixes_and_the_six_committed_commands():
    base, runs = _run(speed=13.), _twins()
    decisions = runs["N"]["decisions"]
    for d in decisions[86:92]:
        d["receipt"]["u_selected"]["brake"] = .05
    decisions[91]["receipt"]["u_applied"]["steer"] = -0.
    row = audit.audit_root(base, runs)
    assert row["first_causal_clear_tick"] == row["first_recovery_eligible_tick"] == 92
    assert row["clearance_evidence_kind"] == "delivered_occluder_cleared_no_threat"
    assert row["first_actual_recovery_tick"] == 135
    assert row["oracle_distinction_tick"] == 86
    assert row["optimistic_oracle_recoverable_cost"] >= row["maximum_recoverable_cost"] > 0.
    assert row["best_verified_recovery_cost"] + row["maximum_recoverable_cost"] == pytest.approx(
        row["v5_legacy_cost"])
    assert row["remaining_legacy_cost"] == pytest.approx(65 * 3 / (157 * 13))
    assert row["remaining_full_horizon_cost"] == pytest.approx(78 * 3 / (170 * 13))
    assert row["remaining_legacy_cost_after_incumbent_release"] == pytest.approx(22 * 3 / (157 * 13))
    assert row["rear_margin_min"] >= row["incumbent_rear_margin_min"] > 0.
    assert row["front_margin_min"] == pytest.approx(1.5)
    prefix = [{k: d["receipt"][k] for k in ("u_selected", "u_applied")} for d in decisions[:92]]
    assert row["fifo_prefix_hash"] == canonical_digest(prefix)
    decisions[92]["receipt"]["u_applied"]["gear"] = 0
    assert row["fifo_prefix_hash"] == audit.fifo_prefix_hash(decisions, 92)
    decisions[91]["receipt"]["u_applied"]["steer"] = 0.
    assert row["fifo_prefix_hash"] != audit.fifo_prefix_hash(decisions, 92)
    accels = row["recovery_accelerations_mps2"]
    assert accels[:6] == pytest.approx([-.3] * 6)
    assert accels[6] == pytest.approx(.2)
    assert all(-6 <= a <= 3 for a in accels)
    assert all(abs(a - b) <= .5 + 1.e-10 for a, b in zip(accels, accels[1:]))
    assert all(0 <= 10. + .05 * math.fsum(accels[:t]) <= 13.000000001 for t in range(len(accels) + 1))


@pytest.mark.parametrize("world", ["E", "E_R"])
def test_premature_rule_is_rejected_and_never_retimed(world):
    runs = _twins(**({"threat": 99} if world == "E" else {"rear_threat": 99}))
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["false_early_clear_on_" + world]
    assert row["raw_n_clear_tick"] == 92
    assert row["first_causal_clear_tick"] is row["first_recovery_eligible_tick"] is None
    assert row["clearance_evidence_kind"] == "E_UNSAFE_CLEARANCE"
    assert row["maximum_recoverable_cost"] == 0.
    assert row["optimistic_oracle_recoverable_cost"] > 0.


def test_no_distinction_means_no_oracle_release():
    row = audit.audit_root(_run(speed=13.), _twins(threat=None))
    assert row["oracle_distinction_tick"] is None
    assert row["maximum_recoverable_cost"] == row["optimistic_oracle_recoverable_cost"] == 0.


def test_delivery_age_and_missing_observations_do_not_manufacture_evidence():
    steps = _run(lag=6)["decisions"]
    for step in steps[95:]:
        step["observation"]["visible_front_tracks"] = []
    scan = audit.scan_clearance(steps, 6)
    assert scan.passed is None
    assert scan.clear == scan.sightline == 107
    assert scan.kind == "delivered_sightline_cleared_no_threat"
    assert audit.scan_clearance(steps[:107], 6).clear is None
    for step in steps[95:]:
        step["observation"]["packets"] = []
    assert audit.scan_clearance(steps, 6).clear is None


def test_fallback_emergency_and_monitor_override_are_excluded():
    steps = _run()["decisions"]
    steps[92]["receipt"]["phase"] = "PHYSICAL_FALLBACK"
    steps[93]["receipt"]["emergency_active"] = True
    steps[94]["receipt"]["monitor_record"] = {"override_applied": True}
    assert audit.scan_clearance(steps, 2).eligible == 95
    # Both geometry and ownership are invariant to current/future applied feedback.
    steps[95]["receipt"]["u_applied"].clear()
    assert audit.scan_clearance(steps[:96], 2).eligible == 95


def test_identical_information_different_retrospective_metadata():
    runs = _twins()
    before = audit.audit_root(_run(speed=13.), runs)
    for run in runs.values():
        run["timeline"].update(first_los_frame=5, launch_frame=30, first_delivered_los_frame=11)
        run.update(root_id=600, family_uid="other", mechanism="different", m_safe=False)
    assert audit.audit_root(_run(speed=13.), runs) == before


def test_legacy_prehistory_and_full_effort_reconcile_to_frozen_scores():
    base, trial = _run(speed=13.), _run()
    for t in (55, 69, 70, 92, 156, 159):
        trial["decisions"][t]["receipt"]["u_applied"].update(brake=.25, steer=-.2)
    b, n = map(tree_telemetry.reference_motion, (base, trial))
    assert audit._remaining(b, n, 13., 0) == pytest.approx(audit._scores(b, n, 13.))
    assert audit._remaining(b, n, 13., 70)[0] == pytest.approx(87 * 3 / (157 * 13))
    assert audit._remaining(b, n, 13., 157) == pytest.approx((0., (13 * 3 / 13 + .45) / 170))


@pytest.mark.parametrize("marker", [
    "replication_sealed", "unopened_confirmation", "cert_cohort", "fresh_selection",
    "selection", "selection_v3", "selection_v4", "certification", "town11",
    "sealed_T", "Track N", "Bench2Drive 220", "Halos", "town%2531%2531", "SELECTION-v4",
])
def test_firewall_preflights_entire_inventory_before_open(marker):
    with patch("builtins.open") as plain, patch.object(gzip, "open") as compressed:
        with pytest.raises(ValueError, match="FIREWALL"):
            list(audit.read_dev_episodes(["first.jsonl", Path(marker) / "file.jsonl.gz"]))
        plain.assert_not_called()
        compressed.assert_not_called()


@pytest.mark.parametrize("commit", [audit.TURN12, audit.TURN15])
def test_source_exception_is_exact_and_local_to_frozen_inventory(monkeypatch, commit):
    sources = {"selection_v3.py": "0" * 64}
    monkeypatch.setitem(audit.SOURCE_HASHES, commit, canonical_digest(sources))
    valid = dict(root=dict(partition=audit.DEV), regime="N", seal=dict(code_commit=commit, sources=sources))
    audit._check_document(valid)
    for bad in (dict(valid, extra=sources), dict(valid, regime="T"), dict(valid, regime="unknown"),
                dict(valid, root=dict(partition="discover")), dict(valid, run=dict(regime="T")),
                dict(valid, seal=dict(code_commit=commit, sources={"selection_v3.py": "1" * 64}))):
        with pytest.raises(ValueError, match="FIREWALL"):
            audit._check_document(bad)


def test_exact_gate_and_summary_seal():
    gate = .052301909185
    below = math.nextafter(gate, 0.)
    assert audit.gate_verdict(gate, gate) == "PASS_TO_BOUNDED_MECHANISM"
    assert audit.gate_verdict(below, gate) == "ORACLE_ONLY_FEASIBLE"
    assert audit.gate_verdict(0., below) == "STOP_INSUFFICIENT_RECOVERABLE_BURDEN"
    receipt = dict(ledger=[dict(root_id=i, maximum_recoverable_cost=i * .001, optimistic_oracle_recoverable_cost=.1)
                           for i in range(86)],
                   archive={}, summary={}, sha256="sample")
    summary = cli.build_summary(receipt)
    assert summary.pop("sha256") == canonical_digest(summary)
    assert len(summary["top20"]) == 20
    assert [r["root_id"] for r in summary["requested_roots"]] == [20, 21, 23, 25, 49, 85]


def test_an_unsafe_rule_cannot_be_reused_on_a_different_root():
    base = _run(speed=13.)
    safe = audit.audit_root(base, _twins())
    failing = audit.audit_root(base, _twins(rear_threat=101))
    assert safe["maximum_recoverable_cost"] > 0.
    audit._exclude_unsafe_rules([safe, failing])
    assert all(r["maximum_recoverable_cost"] == r["maximum_recoverable_full_horizon_cost"] == 0.
               and r["clearance_evidence_kind"] == "E_UNSAFE_CLEARANCE"
               and r["fifo_prefix_hash"] == r["incumbent_hash"] for r in (safe, failing))


def test_new_locus_and_dropouts_invalidate_a_previous_clear():
    steps = _run()["decisions"]
    steps[92]["receipt"]["emergency_active"] = True
    steps[93]["observation"]["packets"] = []
    for step in steps[94:]:
        step["observation"]["visible_front_tracks"][0]["gap_m"] = 12.
    signal = audit.scan_clearance(steps, 2)
    assert signal.clear == 92 and signal.eligible is None


def test_fifo_and_speed_violations_cannot_be_repaired_by_clipping():
    prefix = _run()["decisions"][:92]
    prefix[-3]["receipt"]["u_selected"]["brake"] = 1.
    assert audit.fastest_release(prefix, 10., 0., 13., 50.) is None
    for step in prefix:
        step["receipt"]["u_selected"].update(brake=0., throttle=1.)
    assert audit.fastest_release(prefix, 12.8, 0., 13., 50.) is None
    assert audit.fastest_release(prefix, 13.1, 0., 13., 50.) is None


def test_oracle_can_wait_for_a_feasible_fifo_and_reports_nonhazard_split():
    runs = _twins()
    for run in runs.values():
        run["decisions"][80]["receipt"]["u_selected"]["brake"] = 1.
    runs["E"]["decisions"][81]["observation"]["ego"]["accel_mps2"] = -0.
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["oracle_distinction_tick"] == 81
    assert row["oracle_distinction_channels"] == ["ego"]
    assert row["oracle_recovery_tick"] == 87
    assert row["first_causal_clear_tick"] == 92
    assert row["first_e_threat_tick"] == 86


def test_r_uses_its_own_ownership_and_unmodified_prefix():
    runs = _twins()
    runs["R"], runs["E_R"] = _run(start=None, rear=True), _run(start=None, rear=True, threat=86)
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["maximum_recoverable_cost"] > 0.
    assert row["r_recovery_tick"] is None
    assert row["rear_margin_delta"] == 0.
    assert row["n_with_r_follower_margin_delta"] > 0.


def test_swept_clearance_rejects_a_blocking_box_between_samples():
    boxes = dict(ego=[(0., 0., 1., 1.)], van=[(5., 0., .5, .5)])
    assert audit._front_margin(boxes, 0, [0., 10.]) < 0.
    incumbent = audit.Estimate(.2, .1, 2., 5.)
    assert audit._best(incumbent, audit.Estimate(.1, .1, -.1, 4.)) is incumbent
    assert audit._best(incumbent, audit.Estimate(.1, .1, 1., 0.)) is incumbent


def test_cli_preflights_outputs_and_rejects_incomplete_archives(tmp_path):
    with patch.object(cli, "audit_archive") as read:
        with pytest.raises(ValueError, match="FIREWALL"):
            cli.main(["--archive", str(tmp_path), "--output", str(tmp_path / "receipt.json"),
                      "--summary-output", str(tmp_path / "sealed_T" / "summary.json")])
        read.assert_not_called()
    with pytest.raises(ValueError, match="incomplete"):
        audit.audit_archive(tmp_path)
