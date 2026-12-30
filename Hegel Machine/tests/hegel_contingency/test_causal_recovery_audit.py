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
    from hegel_contingency.causal_frontier_o2 import _backup as longitudinal_backup
    from hegel_contingency.canonical import canonical_digest
    from hegel_contingency.ipc_protocol import make_step, validate_step


def _actor(key, x, y):
    return dict(actor_id=key, x=x, y=y, yaw=0., box_offset=[0., 0., 0.], extent=[2., 1., 1.])


def _run(*, threat=None, rear=False, start=72, release=135, speed=10., lag=2, ticks=170,
         rear_speed=9., rear_gap=24.):
    steps, snapshots = [], []
    for t in range(ticks):
        x = t * speed * .05
        gap = max(0., 45. - max(0, t - lag) * speed * .05)
        tracks = [dict(kind="occluder", gap_m=gap, lateral_m=3.5, speed_mps=0.)]
        if t == threat:
            tracks.append(dict(kind="pedestrian", gap_m=5., lateral_m=2.8, speed_mps=2.))
        follower = [dict(kind="vehicle", gap_m=rear_gap, lateral_m=0., speed_mps=rear_speed)] if rear else []
        ego = dict(speed_mps=speed, accel_mps2=0., ego_half_width_m=1., geometry_valid=True, lane_width_m=3.5,
                   lateral_offset_m=0., relative_heading_rad=0., ego_half_length_m=2., speed_limit_mps=13.,
                   left_boundary_m=-1.75, right_boundary_m=1.75, ego_box_offset_x_m=0., ego_box_offset_y_m=0.)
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
                criticality_profile=dict(rear_speed_mps=rear_speed), follower_response_delay_s=1.3,
                controller_speed_limit_mps=13., prehistory_s=3.5)


def _twins(threat=86, rear_threat=86, **kwargs):
    # Positive controls need observed lane stations through the weak stop
    # and a follower slow enough to remain clear through its own stop.
    kwargs.setdefault("ticks", 300)
    return dict(N=_run(**kwargs), E=_run(threat=threat, **kwargs),
                R=_run(rear=True, **kwargs), E_R=_run(rear=True, threat=rear_threat, **kwargs))


@pytest.mark.parametrize("start,release", [(None, 0), (72, 73), (72, 92)])
def test_no_opportunity(start, release):
    runs = _twins(start=start, release=release, ticks=170)
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["first_recovery_eligible_tick"] is None
    assert row["first_actual_recovery_tick"] == (None if start is None else release)
    assert row["incumbent_preserved"]
    assert row["maximum_recoverable_cost"] == row["remaining_legacy_cost"] == 0.
    assert row["fifo_prefix_hash"] == audit.fifo_prefix_hash(runs["N"]["decisions"], 170)


def test_positive_release_preserves_both_prefixes_and_the_six_committed_commands():
    base, runs = _run(speed=13.), _twins()
    decisions = runs["N"]["decisions"]
    for d in decisions[97:103]:
        d["receipt"]["u_selected"]["brake"] = .05
    decisions[102]["receipt"]["u_applied"]["steer"] = -0.
    row = audit.audit_root(base, runs, audit.CONSERVATIVE)
    assert row["first_causal_clear_tick"] == row["first_recovery_eligible_tick"] == 103
    assert row["clearance_evidence_kind"] == "verified_sightline_cleared_no_threat"
    assert row["first_actual_recovery_tick"] == 135
    assert row["oracle_distinction_tick"] == 86
    assert row["optimistic_oracle_recoverable_cost"] >= row["maximum_recoverable_cost"] > 0.
    assert row["best_verified_recovery_cost"] + row["maximum_recoverable_cost"] == pytest.approx(
        row["v5_legacy_cost"])
    assert row["remaining_legacy_cost"] == pytest.approx(54 * 3 / (157 * 13))
    assert row["remaining_full_horizon_cost"] == pytest.approx(67 * 3 / (170 * 13))
    assert row["remaining_legacy_cost_after_incumbent_release"] == pytest.approx(22 * 3 / (157 * 13))
    assert row["rear_margin_min"] >= row["incumbent_rear_margin_min"] > 0.
    assert row["front_margin_min"] == pytest.approx(1.5)
    prefix = [{k: d["receipt"][k] for k in ("u_selected", "u_applied")} for d in decisions[:103]]
    assert row["fifo_prefix_hash"] == canonical_digest(prefix)
    decisions[103]["receipt"]["u_applied"]["gear"] = 0
    assert row["fifo_prefix_hash"] == audit.fifo_prefix_hash(decisions, 103)
    decisions[102]["receipt"]["u_applied"]["steer"] = 0.
    assert row["fifo_prefix_hash"] != audit.fifo_prefix_hash(decisions, 103)
    accels = row["recovery_accelerations_mps2"]
    assert accels[:6] == pytest.approx([-.3] * 6)
    assert accels[6] == pytest.approx(.2)
    assert all(-6 <= a <= 3 for a in accels)
    assert all(abs(a - b) <= .5 + 1.e-10 for a, b in zip(accels, accels[1:]))
    assert all(0 <= 10. + .05 * math.fsum(accels[:t]) <= 13.000000001 for t in range(len(accels) + 1))


@pytest.mark.parametrize("world", ["E", "E_R"])
def test_premature_rule_is_rejected_and_never_retimed(world):
    runs = _twins(**({"threat": 110} if world == "E" else {"rear_threat": 110}))
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["false_early_clear_on_" + world]
    assert row["raw_n_clear_tick"] == 103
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
    scan = audit.scan_clearance(steps)
    assert scan.passed is None
    assert scan.clear == scan.sightline == 107
    assert scan.kind == "verified_sightline_cleared_no_threat"
    assert audit.scan_clearance(steps[:107]).clear is None
    for step in steps[95:]:
        step["observation"]["packets"] = []
    assert audit.scan_clearance(steps).clear is None


def test_fallback_emergency_and_monitor_override_are_excluded():
    steps = _run()["decisions"]
    steps[103]["receipt"]["phase"] = "PHYSICAL_FALLBACK"
    steps[104]["receipt"]["emergency_active"] = True
    steps[105]["receipt"]["monitor_record"] = {"override_applied": True}
    assert audit.scan_clearance(steps).eligible == 106
    # Both geometry and ownership are invariant to current/future applied feedback.
    steps[106]["receipt"]["u_applied"].clear()
    assert audit.scan_clearance(steps[:107]).eligible == 106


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
    "selectionHoldout", "preSeLEcTiOnHoldout", "prefixCERTIFICATIONx", "certificationPanel",
    "se%256cectionHoldout", "certific%2541tionSide", "selection", "selection_v3", "selection_v4", "certification", "town11",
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
    assert audit.gate_verdict(below, gate) == "OPPORTUNITY_ONLY_OR_ORACLE_FEASIBLE"
    assert audit.gate_verdict(0., below, upper_bound=below) == "STOP_INSUFFICIENT_RECOVERABLE_BURDEN"
    assert audit.gate_verdict(0., below, upper_bound=gate) == "BOUNDED_SEARCH_INCONCLUSIVE"
    assert audit.gate_verdict(0., below) == "BOUNDED_SEARCH_INCONCLUSIVE"
    receipt = dict(ledger=[dict(root_id=i, maximum_recoverable_cost=i * .001, optimistic_oracle_recoverable_cost=.1)
                           for i in range(86)],
                   archive={}, summary={}, sha256="sample")
    summary = cli.build_summary(receipt)
    assert summary.pop("sha256") == canonical_digest(summary)
    assert len(summary["top20"]) == 20
    assert [r["root_id"] for r in summary["requested_roots"]] == [20, 21, 23, 25, 49, 85]


def test_new_locus_and_dropouts_invalidate_a_previous_clear():
    steps = _run()["decisions"]
    steps[103]["receipt"]["emergency_active"] = True
    steps[104]["observation"]["packets"] = []
    for step in steps[105:]:
        step["observation"]["visible_front_tracks"][0]["gap_m"] = 12.
    signal = audit.scan_clearance(steps)
    assert signal.clear == 103 and signal.eligible is None


def test_fifo_and_speed_violations_cannot_be_repaired_by_clipping():
    prefix = _run()["decisions"][:92]
    prefix[-3]["receipt"]["u_selected"]["brake"] = 1.
    assert audit.fastest_release(prefix, 10., 0., 13., 50.) is None
    for step in prefix:
        step["receipt"]["u_selected"].update(brake=0., throttle=1.)
    assert audit.fastest_release(prefix, 12.8, 0., 13., 50.) is None
    assert audit.fastest_release(prefix, 13.1, 0., 13., 50.) is None
    # Netting a simultaneous pedal pair to zero would hide the brake exposure.
    for step in prefix[-6:]:
        step["receipt"]["u_selected"]["brake"] = .5
    assert audit.fastest_release(prefix, 10., 0., 13., 50.) is None


def test_oracle_can_wait_for_a_feasible_fifo_and_reports_nonhazard_split():
    runs = _twins()
    for run in runs.values():
        run["decisions"][80]["receipt"]["u_selected"]["brake"] = 1.
    runs["E"]["decisions"][81]["observation"]["ego"]["accel_mps2"] = -0.
    row = audit.audit_root(_run(speed=13.), runs, audit.CONSERVATIVE)
    assert row["oracle_distinction_tick"] == 81
    assert row["oracle_distinction_channels"] == ["ego"]
    assert row["oracle_recovery_tick"] == 87
    assert row["first_causal_clear_tick"] == 103
    assert row["first_e_threat_tick"] == 86


def test_r_uses_its_own_ownership_and_unmodified_prefix():
    runs = _twins()
    runs["R"], runs["E_R"] = _run(start=None, rear=True), _run(start=None, rear=True, threat=86)
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["maximum_recoverable_cost"] > 0.
    assert row["r_recovery_tick"] is None
    assert row["rear_margin_delta"] == 0.
    assert 0. < row["n_with_r_follower_margin_min"] < row["incumbent_n_with_r_follower_margin_min"]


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


@pytest.mark.parametrize("workers", [1, 2])
def test_parallel_and_serial_shards_enforce_the_same_dev_firewall(tmp_path, workers):
    (tmp_path / "first.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "second.jsonl").write_text('{"root":{"partition":"discover"}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="second.jsonl:1: FIREWALL_VIOLATION"):
        audit.audit_archive(tmp_path, workers=workers)


def test_selection_holdout_and_resolved_targets_rejected_before_any_open(tmp_path):
    target = tmp_path / "prefixCertificationArchive"
    target.mkdir()
    alias = tmp_path / "dev"
    alias.symlink_to(target, target_is_directory=True)
    for bad in ("selectionHoldout/example.jsonl", alias / "example.jsonl"):
        with patch("builtins.open") as plain, patch.object(gzip, "open") as compressed:
            with pytest.raises(ValueError, match="FIREWALL"):
                list(audit.read_dev_episodes(iter(["first.jsonl.gz", bad])))
            plain.assert_not_called()
            compressed.assert_not_called()


def test_zero_gap_is_censored_and_evaluator_delay_cannot_change_clearance():
    run = _run()
    steps = run["decisions"]
    signal = audit.scan_clearance(steps)
    assert signal.passed == 92 and signal.clear == 103
    assert all(not rules for rules in signal.rules[:103])
    for lag in (0, 3, 6):
        run["timeline"]["obs_delay_ticks"] = lag
        assert audit.scan_clearance(steps) == signal
    for step in steps:
        step["observation"]["visible_front_tracks"][0]["gap_m"] = 0.
    assert audit.scan_clearance(steps).clear is None


def _positive(run, t=103):
    steps = run["decisions"]
    for d, snapshot in zip(steps, run["snapshots"]):
        actor = next(a for a in snapshot["actors"] if a["actor_id"] == run["actors"]["ego"])
        d["observation"]["ego"]["ego_half_length_m"] = actor["extent"][0] = 5.
    steps[t]["observation"]["visible_front_tracks"] = [
        dict(kind="vehicle", lateral_m=0., speed_mps=0., gap_m=200.)]


@pytest.mark.parametrize("veto", ["side", "near", "stale", "blocked_ray", "unknown"])
def test_informative_negative_requires_unblocked_complete_sector_and_positive_return(veto):
    run = _run()
    steps = run["decisions"]
    _positive(run)
    assert audit.scan_clearance(steps).rules[103] == {audit.NEGATIVE}
    obs = steps[103]["observation"]
    if veto == "side":
        obs["visible_side_tracks"].append(dict(kind="vehicle", gap_m=10., lateral_m=3., speed_mps=0.))
    elif veto == "near":
        obs["visible_front_tracks"][0]["gap_m"] = 2.
    elif veto == "stale":
        obs["packets"][1]["capture_ns"] -= 1
    elif veto == "blocked_ray":
        _positive(run, 102)
        assert not audit.scan_clearance(steps).rules[102]
        return
    else:
        obs["visible_front_tracks"][0].pop("kind")
    assert not audit.scan_clearance(steps).rules[103]


@pytest.mark.parametrize("world", ["E", "E_R"])
def test_panel_excludes_actual_second_rule_after_emergency_on_first_rule(world):
    first = _twins(rear_gap=1.5, rear_speed=8.)
    for w in ("N", "R"):
        _positive(first[w])
        first[w]["decisions"][103]["receipt"]["emergency_active"] = True
    second = _twins(**{"threat" if world == "E" else "rear_threat": 110})
    evidence = [audit._evidence(runs) for runs in (first, second)]
    before = audit.audit_root(_run(speed=13.), first, evidence=evidence[0])
    assert before["raw_evidence_kind"] == audit.NEGATIVE
    assert before["recovery_tick"] == before["r_recovery_tick"] == 104
    assert before["intervention_rules"] == before["r_intervention_rules"] == [audit.SIGHTLINE]
    assert before["maximum_recoverable_cost"] > 0.
    banned = audit._exclude_unsafe_rules(evidence)
    assert banned == {audit.SIGHTLINE}
    ledger = [audit.audit_root(_run(speed=13.), runs, evidence=e, banned=banned)
              for e, runs in zip(evidence, (first, second))]
    assert ledger[0]["first_causal_clear_tick"] == 103
    assert ledger[0]["first_recovery_eligible_tick"] is None
    for row in ledger:
        assert row["maximum_recoverable_cost"] == row["maximum_recoverable_full_horizon_cost"] == 0.
        assert row["r_recovery_tick"] is row["frozen_online_causal_policy_tick"] is None
        assert not row["r_recovery_accelerations_mps2"] and not row["recovery_accelerations_mps2"]
        assert row["rear_margin_delta"] == 0.
        assert row["fifo_prefix_hash"] == row["incumbent_hash"]
    summary = audit._summary(ledger)
    assert summary["strict_admissible_opportunity_sum"] == summary["frozen_online_causal_policy_signed_sum"] == 0.


def test_cross_world_exclusion_preserves_independent_safe_r_action():
    runs = _twins(rear_gap=1.5, rear_speed=8.)
    _positive(runs["R"])
    row = audit.audit_root(_run(speed=13.), runs, banned={audit.SIGHTLINE})
    assert row["recovery_tick"] is None
    assert row["r_intervention_rules"] == [audit.NEGATIVE]
    assert row["r_recovery_tick"] == 103
    assert row["r_fifo_prefix_hash"] == audit.fifo_prefix_hash(runs["R"]["decisions"], 103)


def _crossing(steps):
    for t in range(50, len(steps)):
        actor = dict(kind="pedestrian", gap_m=max(0., 27. - .5 * (t - 50)),
                     lateral_m=2.8 - .16 * (t - 50), speed_mps=3.2)
        steps[t]["observation"]["visible_front_tracks"].append(actor)


def _refresh_ipc(steps):
    """Bind edited synthetic payloads to the same wire checks as archived IPC."""
    for t, step in enumerate(steps):
        obs = step["observation"]
        for name, value in (("yaw_rad", 0.), ("curvature_inv_m", 0.), ("red_light_stop_dist_m", None)):
            obs["ego"].setdefault(name, value)
        step["observation"] = make_step(obs["decision_ns"], obs["ego"], obs["visible_front_tracks"],
                                        obs["visible_rear_tracks"], obs["visible_side_tracks"],
                                        obs["route_waypoints_local"], obs["front_cues"])
        validate_step(step["observation"], last_ns=(t - 1) * 50_000_000)


@pytest.mark.parametrize("side", [1., -1.])
def test_sightline_moves_with_ego_after_last_van_return(side):
    runs = _twins(lag=0, release=99)
    for run in runs.values():
        steps = run["decisions"]
        for t, step in enumerate(steps):
            tracks = step["observation"]["visible_front_tracks"]
            run["snapshots"][t]["actors"][1]["y"] = side * 3.5
            if t <= 10:
                tracks[0]["lateral_m"] = side * 3.5
            else:
                tracks.pop(0)
        _refresh_ipc(steps)
    steps = runs["N"]["decisions"]
    assert audit.scan_clearance(steps).eligible == 101
    baseline = audit.audit_root(_run(speed=13.), runs)
    assert baseline["maximum_recoverable_cost"] == pytest.approx(.063204311612)
    for run in runs.values():
        for t, step in enumerate(run["decisions"]):
            offset = side * .6 * max(0, min(t - 10, 90)) / 90.
            step["observation"]["ego"]["lateral_offset_m"] = offset
            run["snapshots"][t]["actors"][0]["y"] = offset
        _refresh_ipc(run["decisions"])
    ray = 4.3 * (.55 - .1) / (1.05 - .1)
    assert ray == pytest.approx(2.0368421) and 1.9 < ray < 3.9
    signal = audit.scan_clearance(steps)
    assert not signal.rules[101] and signal.eligible is None
    assert audit.audit_root(_run(speed=13.), runs)["maximum_recoverable_cost"] == 0.


def test_delayed_sightline_uses_lateral_pose_at_capture_not_delivery():
    steps = _run(lag=6, release=105)["decisions"]
    for step in steps[11:]:
        step["observation"]["visible_front_tracks"] = []
    _refresh_ipc(steps)
    assert audit.scan_clearance(steps).eligible == 107

    steps[101]["observation"]["ego"]["lateral_offset_m"] = .6
    _refresh_ipc(steps)
    assert steps[107]["observation"]["ego"]["lateral_offset_m"] == 0.
    ray = 4.3 * (.55 - .1) / (1.05 - .1)
    assert ray == pytest.approx(2.0368421) and 1.9 < ray < 3.9
    signal = audit.scan_clearance(steps)
    assert not signal.rules[107] and signal.eligible is None
    assert signal.sightline == 108  # Capture 102 is clear, past the handoff window.


def test_delayed_sightline_checks_capture_heading_for_every_compatible_age():
    steps = _run(lag=6)["decisions"]
    # One return after FIFO fill leaves all seven capture ages possible.
    for t, step in enumerate(steps):
        if t != 6:
            step["observation"]["visible_front_tracks"] = []
    _refresh_ipc(steps)
    assert audit.scan_clearance(steps).sightline == 107
    steps[104]["observation"]["ego"]["relative_heading_rad"] = .05  # age 3
    _refresh_ipc(steps)
    assert audit.scan_clearance(steps).sightline == 108


def test_sightline_accumulates_heading_drift_without_new_returns():
    steps = _run(lag=0)["decisions"]
    for t, step in enumerate(steps[11:], 11):
        step["observation"]["visible_front_tracks"] = []
        if t < 101:
            step["observation"]["ego"]["relative_heading_rad"] = .01
    _refresh_ipc(steps)
    assert not audit.scan_clearance(steps).rules[101]


def test_stationary_pedestrian_dropout_cannot_be_retired_by_distant_vehicle():
    run = _run()
    steps = run["decisions"]
    _positive(run)
    _refresh_ipc(steps)
    assert audit.scan_clearance(steps).rules[103] == {audit.NEGATIVE}
    steps[102]["observation"]["visible_front_tracks"].append(
        dict(kind="pedestrian", gap_m=5., lateral_m=2.8, speed_mps=0.))
    _refresh_ipc(steps)
    signal = audit.scan_clearance(steps)
    assert not signal.rules[103] and signal.eligible is None


def test_clipped_brake_keeps_a_dropped_vehicle_within_the_stopping_obligation():
    runs = _twins()
    steps = runs["N"]["decisions"]
    _positive(runs["N"])
    _refresh_ipc(steps)
    assert audit._evidence(runs).scans["N"].rules[103] == {audit.NEGATIVE}
    steps[0]["actuation_limits"] = {"brake": .05}
    assert audit._evidence(runs).scans["N"].eligible is None


def test_positive_retirement_requires_continuous_track_and_reachable_set_exclusion():
    runs = _twins(threat=45, rear_threat=45)
    steps = runs["N"]["decisions"]
    _crossing(steps)
    scan = audit.scan_clearance(steps)
    assert scan.threat == 50 and scan.kind == audit.RETIREMENT
    assert scan.clear >= 103 and not scan.rules[102]
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["positive_retirement_increment"] == row["maximum_recoverable_cost"] > 0.
    assert row["recovering_handoff_increment"] == 0.
    steps[80]["observation"]["visible_front_tracks"].pop()
    assert audit.scan_clearance(steps).clear is None
    steps = _run()["decisions"]
    _crossing(steps)
    steps[103]["observation"]["visible_front_tracks"][-1]["lateral_m"] = -25.
    assert audit.scan_clearance(steps).clear is None


@pytest.mark.parametrize("model", [audit.MATCHED, audit.CONSERVATIVE])
def test_handoff_after_release_is_eligible_and_can_improve_both_oracles(model):
    runs = _twins(threat=103, rear_threat=103, release=102)
    for run in runs.values():
        for t, step in enumerate(run["decisions"][102:], 102):
            step["receipt"]["u_selected"]["throttle"] = .1
            if t >= 105:
                step["receipt"]["phase"] = "BASE"
    steps = runs["N"]["decisions"]
    assert audit.scan_clearance(steps).handoff == [102, 103, 104]
    row = audit.audit_root(_run(speed=13.), runs, model)
    assert row["first_actual_recovery_tick"] == 102
    assert row["first_recovery_eligible_tick"] == row["oracle_distinction_tick"] == 103
    assert row["first_e_threat_tick"] == row["sightline_cleared_delivered"] == 103
    assert row["recovery_status"] == audit.ADMISSIBLE
    assert row["corrected_first_eligible"] == row["later_causal_retry_increment"] == 0.
    assert row["recovering_handoff_increment"] == row["maximum_recoverable_cost"] > 0.
    assert row["optimistic_oracle_recoverable_cost"] >= row["threat_delivery_oracle_recoverable_cost"] > 0.
    for t in (103, 104):
        steps[t]["receipt"]["monitor_record"] = {"override_applied": True}
    for step in steps[106:]:
        step["receipt"].update(phase="COMMITTED")
        step["receipt"]["u_selected"]["throttle"] = 0.
    assert audit.scan_clearance(steps).eligible is None


@pytest.mark.parametrize("model,delay", [(audit.MATCHED, 2), (audit.CONSERVATIVE, 6)])
def test_boundary_veto_retries_and_credits_only_the_later_witness(model, delay):
    runs = _twins()
    for run in runs.values():
        run["timeline"]["actuation_delay_ticks"] = 2
        run["decisions"][102]["receipt"]["u_applied"]["brake"] = 1.
    row = audit.audit_root(_run(speed=13.), runs, model)
    assert row["fifo_boundary_infeasible_ticks"]["N"] == [103]
    assert row["fifo_boundary_infeasibility_count"] == 2
    assert row["first_recovery_eligible_tick"] == 103
    assert row["first_eligible_status"] == audit.INFEASIBLE
    assert row["recovery_tick"] == row["frozen_online_causal_policy_tick"] == 104
    assert row["recovery_fifo_ticks"] == delay
    assert row["recovery_accelerations_mps2"][:delay + 1] == [0.] * delay + [.5]
    assert row["corrected_first_eligible"] == 0.
    assert row["later_causal_retry_increment"] == row["maximum_recoverable_cost"] > 0.
    assert row["fifo_prefix_hash"] == audit.fifo_prefix_hash(runs["N"]["decisions"], 104)


def test_zero_delay_starts_at_applied_boundary_without_replaying_old_offers():
    prefix = _run()["decisions"][:103]
    prefix[-1]["receipt"]["u_applied"]["brake"] = .05
    matched = audit.fastest_release(prefix, 10., 0., 13., 50., delay=0)
    assert matched.accelerations[0] == pytest.approx(.2)
    assert audit.fastest_release(prefix, 10., 0., 13., 50.).accelerations[:6] == [0.] * 6
    prefix[-1]["receipt"]["u_applied"]["brake"] = 1.
    assert audit.fastest_release(prefix, 10., 0., 13., 50.) is None


@pytest.mark.parametrize("timeline_delay", [None, 0])
def test_matched_fifo_preserves_initial_delay_and_clipped_queue_through_compaction(timeline_delay):
    # A 5% clip needs over 424 m of verified lane after the recovery.
    runs = _twins(release=101, threat=103, rear_threat=103, ticks=1100)
    for world, run in runs.items():
        steps = run["decisions"]
        if timeline_delay is not None:
            run["timeline"].update(actuation_delay_ticks=timeline_delay, actuation_delay_s=0.)
        steps[0].update(actuation_delay_ticks=2, launch_control=steps[0]["receipt"]["u_applied"].copy(),
                        actuation_limits={"brake": .05, "throttle": .25})
        steps[101]["receipt"]["u_selected"]["brake"] = 1.
        steps[103]["receipt"]["u_applied"]["brake"] = .05
        _refresh_ipc(steps)
        row = dict(run=run, safe=True, metrics={})
        fifo = audit._actuation(row)
        fifo.verify(steps)
        assert fifo.delay == 2
        assert dict(fifo.limits) == {"brake": .05, "throttle": .25}
        if world == "N":
            plans, chosen, delay = audit._plans(run, audit.scan_clearance(steps), frozenset(), audit.MATCHED)
            assert chosen == 103 and delay == 2
            assert plans[chosen].suffix.accelerations[:3] == pytest.approx([-.3, 0., .5])
        runs[world] = audit._compact_cell(row, "V5_full", world)["run"]
    result = audit.audit_root(_run(speed=13.), runs)
    assert result["actuation_delay_ticks"] == result["recovery_fifo_ticks"] == 2
    for key in ("recovery_accelerations_mps2", "oracle_accelerations_mps2",
                "frozen_online_causal_policy_accelerations_mps2"):
        assert result[key][:3] == pytest.approx([-.3, 0., .5])
        assert max(result[key]) == .75
    assert runs["N"]["decisions"][101]["receipt"]["u_selected"]["brake"] == 1.


def test_matched_fifo_rejects_conflicting_nonzero_delay_and_clipping():
    run = _run()
    run["decisions"][0].update(actuation_delay_ticks=2, actuation_limits={"brake": .05})
    run["timeline"]["actuation_delay_ticks"] = 3
    with pytest.raises(ValueError, match="FIFO"):
        audit._actuation({"run": run})
    run["timeline"]["actuation_delay_ticks"] = 2
    run["decisions"][-1]["receipt"]["actuation_limits"] = {"brake": .25}
    with pytest.raises(ValueError, match="asymmetric_actuation_limits"):
        audit._actuation({"run": run})


@pytest.mark.parametrize("geometry", [
    {"relative_heading_rad": .5},
    {"relative_heading_rad": .04},  # Fits initially, leaves the lane during the suffix.
    {"left_boundary_m": -.95, "right_boundary_m": 2.55},
    {"ego_box_offset_y_m": .8},
    {"ego_box_yaw_rad": .5},
])
def test_projected_swept_lane_veto(geometry):
    assert 2 * math.sin(.5) + math.cos(.5) == pytest.approx(1.83643, abs=1.e-5)
    runs = _twins()
    for step in runs["N"]["decisions"][103:]:
        step["observation"]["ego"].update(geometry)
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["maximum_recoverable_cost"] == 0.


def test_pending_steering_and_unreachable_terminal_veto():
    steps = _run()["decisions"]
    obs = steps[103]["observation"]
    assert audit._release(steps[:103], obs, 13., 300., 6).status == audit.INFEASIBLE
    steps[97]["receipt"]["u_selected"]["steer"] = 1.
    assert audit._release(steps[:103], obs, 13., 30., 6).status == "LANE_GEOMETRY_VETO"


def test_weak_front_and_low_speed_strong_rear_are_independent_vetoes():
    steps = _run(speed=5.)["decisions"]
    for d in steps[97:103]:
        d["receipt"]["u_selected"]["brake"] = .05
    prefix, obs = steps[:103], steps[103]["observation"]
    good = audit._release(prefix, obs, 13., 20., 6)
    assert good.status == audit.ADMISSIBLE
    assert good.suffix.strong_speeds[1] == pytest.approx(5. - 8.5 * .05)
    assert audit._brake_step(10., -6., strong=False)[1] == pytest.approx(10. - 3.65 * .05)
    assert audit._brake_step(5., -6., strong=False)[1] == pytest.approx(5. - 6. * .05)
    assert audit._brake_step(6.15, -6., strong=True)[1] == pytest.approx(6. - 27. * .025)
    obs["ego"]["red_light_stop_dist_m"] = 51.
    assert good.suffix.stations[-1] + longitudinal_backup(13., 0., 6.) < 49.
    assert audit._release(prefix, obs, 13., 20., 6).status == "ADVERSE_BRAKE_VETO"
    obs["ego"]["red_light_stop_dist_m"] = 5.
    assert audit._release(prefix, obs, 13., 20., 6).status == "FRONT_MARGIN_VETO"
    obs["ego"]["red_light_stop_dist_m"] = None
    obs["visible_rear_tracks"] = [dict(speed_mps=6., gap_m=2.)]
    assert audit._release(prefix, obs, 13., 20., 6).status == "ADVERSE_BRAKE_VETO"
    obs["visible_rear_tracks"][0]["gap_m"] = .1
    assert audit._release(prefix, obs, 13., 20., 6).status == "REAR_MARGIN_VETO"


def test_weak_terminal_stop_slews_the_pedal_through_the_low_speed_transition():
    steps = _run()["decisions"]
    prefix, obs = steps[:103], steps[103]["observation"]
    trace = audit._release(prefix, obs, 13., 50., 0).suffix
    assert trace.weak[-1] == pytest.approx(50.125)
    assert trace.weak_speed == 13.
    assert longitudinal_backup(13., 0., 3.65) == pytest.approx(23.606438, abs=1.e-6)
    assert audit._weak_backup(13., 0.) == pytest.approx(24.830903, abs=1.e-6)
    assert trace.weak_stop == pytest.approx(74.955903, abs=1.e-6)
    obs["ego"]["red_light_stop_dist_m"] = 75.831438
    _refresh_ipc(steps)
    assert audit._release(prefix, steps[103]["observation"], 13., 50., 0).status == "ADVERSE_BRAKE_VETO"
    assert audit._weak_backup(13., 0., brake_cap=.05) == pytest.approx(424.383602, abs=1.e-6)
    assert math.isinf(audit._weak_backup(13., 0., brake_cap=0.))


def _terminal_case(**kwargs):
    runs = _twins(release=101, threat=103, rear_threat=103, **kwargs)
    n = runs["N"]
    n["reference_m"] = 45.5
    trace = audit._plan_at(n, 103, 0).suffix
    assert len(trace.accelerations) == 183 - 103
    return n, audit._follower(runs["R"]), trace


def _verify_terminal(n, follower, trace):
    return audit._verify(n, audit._boxes(n), follower, tree_telemetry.reference_motion(n), 103, trace)


@pytest.mark.parametrize("ticks", [253, 255])
def test_straight_lane_evidence_exhaustion_is_distinct_from_lane_exit(ticks):
    # A single eligible tick. At 253 samples even the weak stop is unsupported.
    # At 255 the centre fits but the projected front corner needs more road.
    base = _run(speed=13.)
    runs = _twins(release=101, threat=103, rear_threat=103)
    for run in runs.values():
        run["reference_m"] = 45.5
    short = {w: dict(run, decisions=run["decisions"][:ticks], snapshots=run["snapshots"][:ticks])
             for w, run in runs.items()}
    truncated = audit.audit_root(base, short)
    assert truncated["lane_veto_reason_counts"] == truncated["r_lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 1, "VERIFIED_LANE_EXIT": 0}

    extended = audit.audit_root(base, runs)
    assert extended["recovery_status"] == audit.ADMISSIBLE
    assert extended["maximum_recoverable_cost"] > 0.
    assert extended["lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 0, "VERIFIED_LANE_EXIT": 0}

    # Measured incumbent footprint crosses the right edge during the stop.
    runs["N"]["snapshots"][201]["actors"][0]["y"] = 1.
    crossing = audit.audit_root(base, runs)
    assert crossing["lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 0, "VERIFIED_LANE_EXIT": 1}
    for row in (truncated, crossing):
        assert row["frozen_online_causal_policy_tick"] == extended["frozen_online_causal_policy_tick"] == 103
        assert row["witness_status_counts"] == {"LANE_GEOMETRY_VETO": 1}
        assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
        assert row["maximum_recoverable_cost"] == 0.
    summary = audit._summary([truncated, crossing])
    assert summary["lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 1, "VERIFIED_LANE_EXIT": 1}
    assert summary["strict_admissible_opportunity_sum"] == 0.
    assert summary["gate_verdict"] == "BOUNDED_SEARCH_INCONCLUSIVE"
    historical = [{k: v for k, v in row.items() if not k.endswith("lane_veto_reason_counts")}
                  for row in (truncated, crossing)]
    assert audit._summary(historical) == dict(summary, lane_veto_reason_counts=None, r_lane_veto_reason_counts=None)


def test_online_swept_lane_exit_counts_each_rejected_witness_once():
    runs = _twins()
    for step in runs["N"]["decisions"][103:]:
        step["observation"]["ego"]["relative_heading_rad"] = .04
    row = audit.audit_root(_run(speed=13.), runs)
    vetoes = row["witness_status_counts"]["LANE_GEOMETRY_VETO"]
    assert vetoes > 1 and row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 0, "VERIFIED_LANE_EXIT": vetoes}


@pytest.mark.parametrize("field", ["lane_width_m", "left_boundary_m", "ego_half_width_m", "ego_box_offset_y_m"])
def test_t17_p1_11_missing_lane_geometry_at_tick_201_is_insufficient_support(field):
    runs = _twins(release=101, threat=103, rear_threat=103)
    for run in runs.values():
        steps = run["decisions"]
        del steps[201]["observation"]["ego"][field]
        _refresh_ipc(steps)  # Optional on the wire, required to verify the terminal sweep.
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["frozen_online_causal_policy_tick"] == 103
    assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["maximum_recoverable_cost"] == 0.
    summary = audit._summary([row])
    assert row["controller_edit_authorized"] is summary["controller_edit_authorized"] is False
    assert row["simulator_rollouts_executed"] == summary["simulator_rollouts_executed"] == 0
    for key in ("lane_veto_reason_counts", "r_lane_veto_reason_counts"):
        assert row[key] == summary[key] == {
            "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 1, "VERIFIED_LANE_EXIT": 0}


def test_t17_p1_11_measured_boundary_crossing_at_tick_201_is_verified():
    runs = _twins(release=101, threat=103, rear_threat=103)
    steps = runs["N"]["decisions"]
    steps[201]["observation"]["ego"]["lateral_offset_m"] = .85
    runs["N"]["snapshots"][201]["actors"][0]["y"] = .85
    for run in runs.values():
        _refresh_ipc(run["decisions"])
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["oracle_distinction_tick"] == 103
    assert row["frozen_online_causal_policy_tick"] == 103
    assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["maximum_recoverable_cost"] == 0.
    assert row["lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 0, "VERIFIED_LANE_EXIT": 1}


def test_t17_p1_11_online_missing_or_invalid_geometry_is_a_binding_support_veto():
    steps = _run()["decisions"]
    obs = steps[103]["observation"]
    plans = {}
    for field in ("lane_width_m", "left_boundary_m", "right_boundary_m", "ego_half_length_m",
                  "ego_half_width_m", "relative_heading_rad", "lateral_offset_m"):
        ego = obs["ego"].copy()
        del ego[field]
        plans[field] = audit._release(steps[:103], dict(obs, ego=ego), 13., 50., 0)
    for field, value in (("yaw_rad", math.nan), ("right_boundary_m", "unknown")):
        ego = {**obs["ego"], field: value}
        plans["invalid_" + field] = audit._release(steps[:103], dict(obs, ego=ego), 13., 50., 0)
    assert all(p.status == "LANE_GEOMETRY_VETO" and p.suffix is None for p in plans.values())
    assert audit._online_lane_counts(plans) == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": len(plans), "VERIFIED_LANE_EXIT": 0}


def test_t17_p1_11_multi_tick_lane_dropout_cannot_earn_recovery_credit():
    runs = _twins(release=101, threat=103, rear_threat=103)
    for run in runs.values():
        steps = run["decisions"]
        for step in steps[:102]:
            # The right face was at 1.90 m, beyond the explicit 1.75 m edge.
            step["observation"]["ego"]["lateral_offset_m"] = .9
        for step in steps[102:104]:
            obs = step["observation"]
            del obs["ego"]["left_boundary_m"], obs["ego"]["right_boundary_m"]
            # End van returns at 101 so the sightline still clears at 103.
            obs["visible_front_tracks"].pop(0)
        _refresh_ipc(steps)

    row = audit.audit_root(_run(speed=13.), runs)
    assert row["first_recovery_eligible_tick"] == row["oracle_distinction_tick"] == 103
    assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["frozen_online_causal_policy_tick"] is row["oracle_recovery_tick"] is None
    assert row["maximum_recoverable_cost"] == row["optimistic_oracle_recoverable_cost"] == 0.
    assert row["witness_status_counts"] == row["r_witness_status_counts"] == {"LANE_GEOMETRY_VETO": 1}
    assert row["lane_veto_reason_counts"] == row["r_lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 1, "VERIFIED_LANE_EXIT": 0}


def test_t17_p1_11_box_offset_dropout_from_tick_102_vetoes_recovery():
    runs = _twins(release=101, threat=103, rear_threat=103)
    for run in runs.values():
        steps = run["decisions"]
        for step in steps:
            ego = step["observation"]["ego"]
            ego.update(lateral_offset_m=.70, ego_half_width_m=1.)
            del ego["ego_box_offset_x_m"], ego["ego_box_offset_y_m"]
        _refresh_ipc(steps)
    control = audit.audit_root(_run(speed=13.), runs)
    assert control["maximum_recoverable_cost"] == pytest.approx(.060264576188)

    for run in runs.values():
        steps = run["decisions"]
        for step in steps[:102]:
            # Right face at 1.77 m, beyond the 1.75 m edge.
            step["observation"]["ego"]["ego_box_offset_y_m"] = .07
        _refresh_ipc(steps)

    row = audit.audit_root(_run(speed=13.), runs)
    assert row["first_recovery_eligible_tick"] == row["oracle_distinction_tick"] == 103
    assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["maximum_recoverable_cost"] == row["optimistic_oracle_recoverable_cost"] == 0.
    assert row["lane_veto_reason_counts"] == row["r_lane_veto_reason_counts"] == {
        audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT: 1, audit.VERIFIED_LANE_EXIT: 0}


@pytest.mark.parametrize("zero_from", [None, 102, 0])
def test_r4_box_offset_substitution_cannot_hide_measured_lane_exit(zero_from):
    runs = _twins(release=101, threat=103, rear_threat=103)
    for run in runs.values():
        for t, (step, snapshot) in enumerate(zip(run["decisions"], run["snapshots"])):
            snapshot["actors"][0]["box_offset"][1] = .07
            step["observation"]["ego"].update(
                lateral_offset_m=.70, ego_half_width_m=1.,
                ego_box_offset_y_m=.07 if zero_from is None or t < zero_from else 0.)
        _refresh_ipc(run["decisions"])
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["first_recovery_eligible_tick"] == row["oracle_distinction_tick"] == 103
    assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["maximum_recoverable_cost"] == row["optimistic_oracle_recoverable_cost"] == 0.
    assert row["lane_veto_reason_counts"] == row["r_lane_veto_reason_counts"] == {
        audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT: int(zero_from is not None),
        audit.VERIFIED_LANE_EXIT: int(zero_from is None)}


def _lane_sweep_twins(measured, ipc, *, shifted=False):
    runs = _twins(release=101, threat=103, rear_threat=103)
    for run in runs.values():
        steps = run["decisions"]
        for step, snapshot in zip(steps, run["snapshots"]):
            actor = snapshot["actors"][0]
            actor["extent"][1], actor["box_offset"][1] = measured, .07
            step["observation"]["ego"].update(
                lateral_offset_m=.66, ego_half_width_m=ipc, ego_box_offset_y_m=.07)
            if shifted:
                step["observation"]["ego"].update(left_boundary_m=-1.65, right_boundary_m=1.85)
        for key in ("u_selected", "u_applied"):
            steps[120]["receipt"][key]["steer"] = .007
        _refresh_ipc(steps)
    return runs


@pytest.mark.parametrize("measured,ipc,reason", [
    (1., 1., audit.VERIFIED_LANE_EXIT),
    (1., .90, audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT),
    (.90, .90, None),
])
def test_r5_constant_width_substitution_cannot_restore_recovery_credit(measured, ipc, reason):
    row = audit.audit_root(_run(speed=13.), _lane_sweep_twins(measured, ipc))
    assert row["frozen_online_causal_policy_tick"] == row["oracle_distinction_tick"] == 103
    assert row["recovery_status"] == ("LANE_GEOMETRY_VETO" if reason else audit.ADMISSIBLE)
    credit = 0. if reason else pytest.approx(.060264576188)
    assert row["maximum_recoverable_cost"] == row["optimistic_oracle_recoverable_cost"] == credit
    assert row["lane_veto_reason_counts"] == row["r_lane_veto_reason_counts"] == {
        audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT: int(reason == audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT),
        audit.VERIFIED_LANE_EXIT: int(reason == audit.VERIFIED_LANE_EXIT)}


def test_r6_shifted_lane_boundaries_cannot_restore_recovery_credit():
    row = audit.audit_root(_run(speed=13.), _lane_sweep_twins(1., 1., shifted=True))
    assert row["first_recovery_eligible_tick"] == row["oracle_distinction_tick"] == 103
    assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["maximum_recoverable_cost"] == row["optimistic_oracle_recoverable_cost"] == 0.
    assert row["lane_veto_reason_counts"] == row["r_lane_veto_reason_counts"] == {
        audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT: 1, audit.VERIFIED_LANE_EXIT: 0}


@pytest.mark.parametrize("tick", [102, 103, 104])
@pytest.mark.parametrize("edge", ["left_boundary_m", "right_boundary_m"])
def test_r6_lane_edges_follow_the_current_waypoint_width(tick, edge):
    run = _run()
    steps, boxes = run["decisions"], audit._boxes(run)
    ego = steps[tick]["observation"]["ego"]
    ego.update(lane_width_m=3.8, left_boundary_m=-1.9, right_boundary_m=1.9)
    ego[edge] += 5.e-7
    assert audit._lane_profile(steps, boxes, 103, 1.)[1] is None
    ego[edge] += 1.e-6
    assert audit._lane_profile(steps, boxes, 103, 1.) == (None, audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT)


@pytest.mark.parametrize("axis,tick", [(0, 0), (1, 103), (0, 104)])
def test_r5_local_extents_bind_prefix_and_suffix_even_when_rotated(axis, tick):
    run = _run()
    actor = run["snapshots"][tick]["actors"][0]
    actor["yaw"] = 12.
    actor["extent"][axis] += 5.e-7
    assert audit._lane_profile(run["decisions"], audit._boxes(run), 103, .5)[1] is None
    actor["extent"][axis] += 1.e-6
    assert audit._lane_profile(run["decisions"], audit._boxes(run), 103, .5) == (
        None, audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT)


def test_r5_prior_projection_cannot_attest_substituted_half_length():
    run = _run()
    boxes = audit._boxes(run)
    for step in run["decisions"]:
        step["observation"]["ego"]["ego_half_length_m"] = 1.9
    assert audit._lane_profile(run["decisions"], boxes, 103, .5) == (
        None, audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT)


@pytest.mark.parametrize("field", ["ego_half_length_m", "ego_half_width_m", "ego_box_offset_x_m",
                                   "ego_box_offset_y_m", "ego_box_yaw_rad"])
def test_r4_lane_suffix_requires_a_rigid_box(field):
    run = _run()
    steps = run["decisions"]
    for step in steps:
        step["observation"]["ego"]["ego_box_yaw_rad"] = 0.
    baseline = steps[103]["observation"]["ego"]
    ego = steps[104]["observation"]["ego"]
    ego[field] += 5.e-7
    assert audit._lane_geometry_valid(ego, baseline=baseline)
    ego[field] += .001
    assert not audit._lane_geometry_valid(ego, baseline=baseline)
    assert audit._lane_profile(steps, audit._boxes(run), 103, 1.) == (None, audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT)
    assert audit._lane_ego(steps, 106) is None


@pytest.mark.parametrize("axis,tick", [(0, 103), (1, 104)])
def test_r4_lane_suffix_cross_checks_measured_box_offset_at_each_station(axis, tick):
    run = _run()
    run["snapshots"][tick]["actors"][0]["box_offset"][axis] = .07
    assert audit._lane_profile(run["decisions"], audit._boxes(run), 103, 1.) == (
        None, audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT)


def test_r4_lane_suffix_keeps_first_box_measurement_across_splice_without_raw_actors():
    run = _run()
    steps, boxes = run["decisions"], dict(audit._boxes(run))
    steps[103]["observation"]["ego"]["ego_half_width_m"] += 7.e-7
    assert audit._lane_profile(steps, boxes, 103, .5)[1] is None
    steps[104]["observation"]["ego"]["ego_half_width_m"] += 1.4e-6
    assert audit._lane_profile(steps, boxes, 103, .5) == (None, audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT)


def test_t17_p1_11_width_only_lane_from_tick_zero_remains_admissible():
    runs = _twins(release=101, threat=103, rear_threat=103)
    for run in runs.values():
        for step in run["decisions"]:
            ego = step["observation"]["ego"]
            del ego["left_boundary_m"], ego["right_boundary_m"]
        _refresh_ipc(run["decisions"])

    row = audit.audit_root(_run(speed=13.), runs)
    assert row["recovery_status"] == audit.ADMISSIBLE
    assert row["frozen_online_causal_policy_tick"] == row["recovery_tick"] == 103
    assert row["maximum_recoverable_cost"] == pytest.approx(.060264576188)
    assert row["lane_veto_reason_counts"] == row["r_lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 0, "VERIFIED_LANE_EXIT": 0}


@pytest.mark.parametrize("fields", [("left_boundary_m", "right_boundary_m"), ("lateral_offset_m",),
                                    ("ego_box_offset_x_m",), ("ego_box_offset_y_m",), ("ego_box_yaw_rad",)])
@pytest.mark.parametrize("missing", [(103,), (102, 103), (100, 101)])
def test_t17_p1_11_lane_geometry_cannot_disappear_before_or_at_the_splice(fields, missing):
    run = _run()
    steps = run["decisions"]
    for step in steps[99:]:
        step["observation"]["ego"]["ego_box_yaw_rad"] = 0.
    obs = steps[103]["observation"]
    stations = [0., .5]
    sweep = audit._sweep(obs["ego"], stations, [0.])
    assert sweep is not None
    for t in missing:
        for field in fields:
            del steps[t]["observation"]["ego"][field]
    plan = audit._release(steps[:103], obs, 13., 50., 0)
    assert plan.suffix is None and plan.lane_veto_reason == audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT
    boxes = audit._boxes(run)
    assert audit._lane_profile(steps, boxes, 103, .5) == (None, audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT)
    veto = audit._incumbent_lane_veto(steps, boxes, tree_telemetry.reference_motion(run),
                                     103, [(stations, sweep)], [0.])
    assert veto == audit.INSUFFICIENT_LANE_SUFFIX_SUPPORT


def test_t17_p1_11_geometry_dropout_preserves_preemption_clock():
    runs = _twins(release=101, threat=103, rear_threat=103)
    runs["N"]["decisions"][120]["observation"]["ego"]["geometry_valid"] = False
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["frozen_online_causal_policy_tick"] == 103
    assert row["frozen_online_causal_policy_preempted_tick"] == 120
    assert row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["lane_veto_reason_counts"] == {
        "INSUFFICIENT_LANE_SUFFIX_SUPPORT": 1, "VERIFIED_LANE_EXIT": 0}


@pytest.mark.parametrize("rear_speed", [12., 11.])
def test_strong_terminal_brake_keeps_delayed_follower_running_to_rest(rear_speed):
    from hegel_contingency.overlay_screen import _scripts

    n, follower, trace = _terminal_case(rear_speed=rear_speed)
    weak, fast = trace.terminal.weak, trace.terminal.weak_speeds
    strong, slow = trace.terminal.strong, trace.terminal.strong_speeds
    assert len(weak) == len(strong) == 253 - 103 + 1
    assert fast[-2] > fast[-1] == 0. and slow.index(0.) + 103 == 217
    assert any(a - b == pytest.approx(27. * .05) for a, b in zip(slow, slow[1:]))
    # Independently replay the matrix driver on the audit's sampled-speed clock.
    driver = _scripts().matrix._GapFollower(1.3, rear_speed)
    speeds = [10.] * 103 + slow
    gaps = [24.]
    for v, after in zip(speeds, speeds[1:]):
        gaps.append(gaps[-1] + .05 * (.5 * (v + after) - driver.step(v, gaps[-1])))
    if rear_speed == 12.:
        assert min(gaps[:184]) == pytest.approx(13.521503, abs=3.e-6)
        assert min(gaps[:242]) > 0. > gaps[242]
        assert gaps[253] == pytest.approx(-3.727742, abs=1.e-6)
    else:
        assert min(gaps) > 0.  # This one collides only after the weak stop.
    status, front, rear = _verify_terminal(n, follower, trace)
    assert status == "ADVERSE_BRAKE_VETO" and front > 0.
    assert rear == pytest.approx(-6.176297 if rear_speed == 12. else -2.414375, abs=1.e-6)


@pytest.mark.parametrize("extrapolate", [False, True])
def test_moving_pedestrian_intersects_weak_terminal_stop_at_198(extrapolate):
    n, follower, trace = _terminal_case(ticks=190 if extrapolate else 300)
    n["actors"]["pedestrian"] = 3
    for i, snapshot in enumerate(n["snapshots"]):
        if extrapolate and i > 103:
            # The incumbent covers the lane sooner than the slow terminal stop.
            snapshot["actors"][0]["x"] = 51.5 + .9 * (i - 103)
        actor = _actor(3, 113.1, .75 + .8 * (198 - i) / 14.)
        snapshot["actors"].append(dict(actor, extent=[.3, .3, .9]))
    weak = trace.terminal.weak
    dx = 113.1 - (51.5 + weak[198 - 103]) - 2.3
    assert dx == pytest.approx(-.108865, abs=1.e-6)
    assert .75 - 1.3 == pytest.approx(-.55)
    status, front, rear = _verify_terminal(n, follower, trace)
    assert status == "ADVERSE_BRAKE_VETO" and front < 0. < rear


def test_actor_velocity_uses_the_last_applied_frame_beyond_decision_tape():
    n, follower, trace = _terminal_case(ticks=198)
    n["actors"]["pedestrian"] = 3
    for i, snapshot in enumerate(n["snapshots"]):
        if i > 103:
            snapshot["actors"][0]["x"] = 51.5 + .9 * (i - 103)
        snapshot["actors"].append(dict(_actor(3, 113.1, 1.4), extent=[.3, .3, .9]))
    assert _verify_terminal(n, follower, trace)[0] == audit.ADMISSIBLE
    n["snapshots"].append(dict(frame=203, actors=[_actor(1, 137., 0.), _actor(2, 49., 3.5),
                                                  dict(_actor(3, 113.1, 1.25), extent=[.3, .3, .9])]))
    assert _verify_terminal(n, follower, trace)[0] == "ADVERSE_BRAKE_VETO"


@pytest.mark.parametrize("change", ["bend", "boundary", "curvature", "unknown", "overhang"])
def test_station_indexed_lane_veto_past_incumbent_tick_183(change):
    n, follower, trace = _terminal_case()
    assert _verify_terminal(n, follower, trace)[0] == audit.ADMISSIBLE
    assert (51.5 + trace.stations[-1]) / .5 == pytest.approx(203.25)
    if change in ("unknown", "overhang"):
        ticks = 253 if change == "unknown" else 255
        n["decisions"] = n["decisions"][:ticks]
        n["snapshots"] = n["snapshots"][:ticks]
        assert 51.5 + trace.weak_stop > 252 * .5
        assert 51.5 + trace.weak_stop < 254 * .5 < 51.5 + trace.weak_stop + 2.
    else:
        for i in range(184, len(n["decisions"])):
            ego = n["decisions"][i]["observation"]["ego"]
            if change == "bend":
                offset = 1.4 * min(1., (i - 183) / 20.)
                n["snapshots"][i]["actors"][0]["y"] = offset
            elif change == "boundary" and i == 201:
                ego.update(left_boundary_m=-.95, right_boundary_m=2.55)
            elif change == "curvature":
                ego["curvature_inv_m"] = .02
        _refresh_ipc(n["decisions"])
        if change == "bend":
            centre = n["snapshots"][203]["actors"][0]["y"]
            assert 1.75 - 1. - centre == pytest.approx(-.65)
    assert _verify_terminal(n, follower, trace)[0] == "LANE_GEOMETRY_VETO"


def test_six_pending_full_pedals_expose_low_speed_follower_to_27_mps2_stop():
    run = _run(speed=5., rear=True)
    steps = run["decisions"]
    for d in steps[97:103]:
        d["receipt"]["u_selected"]["brake"] = 1.
    steps[102]["receipt"]["u_applied"]["brake"] = 1.
    run["criticality_profile"]["rear_speed_mps"] = 5.
    for step in steps:
        step["observation"]["visible_rear_tracks"][0].update(speed_mps=5., gap_m=6.)
    _refresh_ipc(steps)
    trace = audit.fastest_release(steps[:103], 5., 0., 13., 20., delay=6)
    assert trace.strong_speeds[:5] == pytest.approx([5., 3.65, 2.3, .95, 0.])
    follower = audit._follower(run)
    assert audit._rear_margin(follower, trace.speeds) > 0.
    assert audit._rear_margin(follower, trace.strong_speeds) == pytest.approx(-.930625)
    assert audit._release(steps[:103], steps[103]["observation"], 13., 20., 6).status == "ADVERSE_BRAKE_VETO"


@pytest.mark.parametrize("change", ["offset", "yaw_rad", "relative_heading_rad", "steering", "boundary", "snapshot"])
def test_offline_lane_sweep_rejects_motion_after_last_handoff_without_retiming(change):
    runs = _twins(release=101, threat=103, rear_threat=103)
    steps = runs["N"]["decisions"]
    ego = steps[120]["observation"]["ego"]
    if change == "offset":
        ego["lateral_offset_m"] = 1.
        assert ego["right_boundary_m"] - ego["lateral_offset_m"] - ego["ego_half_width_m"] == -.25
    elif change in ("yaw_rad", "relative_heading_rad"):
        for d in steps[120:]:
            d["observation"]["ego"][change] = .025
    elif change == "steering":
        for key in ("u_selected", "u_applied"):
            steps[120]["receipt"][key]["steer"] = .5
    elif change == "boundary":
        ego.update(left_boundary_m=-.75, right_boundary_m=2.75)
    else:
        runs["N"]["snapshots"][120]["actors"][0]["y"] = 1.
    _refresh_ipc(steps)
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["frozen_online_causal_policy_tick"] == 103
    assert row["first_eligible_status"] == row["recovery_status"] == "LANE_GEOMETRY_VETO"
    assert row["maximum_recoverable_cost"] == row["optimistic_oracle_recoverable_cost"] == 0.


def test_frozen_choice_does_not_depend_on_future_scores_and_keeps_regressions():
    base, runs = _run(speed=13.), _twins()
    for d in runs["N"]["decisions"][104:]:
        d["observation"]["ego"]["speed_mps"] = 13.
    regression = audit.audit_root(base, runs)
    for d in base["decisions"][104:]:
        d["observation"]["ego"]["speed_mps"] = 9.
    unchanged = audit.audit_root(base, runs)
    assert regression["frozen_online_causal_policy_tick"] == unchanged["frozen_online_causal_policy_tick"] == 103
    key = "frozen_online_causal_policy_accelerations_mps2"
    assert regression[key] == unchanged[key] and regression[key]
    assert regression["frozen_online_causal_policy_signed"] < 0. == unchanged["frozen_online_causal_policy_signed"]
    assert regression["recovery_status"] == "INCUMBENT_NO_WORSE"
    improved = audit.audit_root(_run(speed=13.), _twins())
    summary = audit._summary([regression, unchanged, improved])
    assert summary["frozen_online_causal_policy_signed_sum"] == pytest.approx(
        regression["frozen_online_causal_policy_signed"] + improved["frozen_online_causal_policy_signed"])
    for outcome in ("improved", "unchanged", "regressed"):
        assert summary[f"frozen_online_causal_policy_{outcome}_roots"] == 1


def test_future_margin_and_preemption_cannot_reselect_frozen_issue():
    runs = _twins()
    before = audit.audit_root(_run(speed=13.), runs)
    runs["N"]["decisions"][120]["receipt"]["emergency_active"] = True
    after = audit.audit_root(_run(speed=13.), runs)
    assert after["first_eligible_status"] == audit.INFEASIBLE
    assert before["frozen_online_causal_policy_tick"] == after["frozen_online_causal_policy_tick"] == 103
    assert after["frozen_policy_unverified"]
    assert after["frozen_online_causal_policy_preempted_tick"] == 120
    # Only the modeled speeds at ticks 103..119 survive. Starting with
    # emergency tick 120 the replay passes through the archived trajectory.
    v = 10.
    gain = 0.
    for i in range(120 - 103):
        gain += v - 10.
        v += .05 * min(3., .5 * (i + 1))
    assert after["frozen_online_causal_policy_signed"] == pytest.approx(gain / (157 * 13))
    assert 0. < after["frozen_online_causal_policy_signed"] < before["frozen_online_causal_policy_signed"]
    assert audit._summary([after])["gate_verdict"] != "PASS_TO_BOUNDED_MECHANISM"


def test_preemption_before_first_delayed_application_scores_no_recovery():
    runs = _twins()
    runs["N"]["decisions"][104]["receipt"]["monitor_record"] = {"override_applied": True}
    row = audit.audit_root(_run(speed=13.), runs, audit.CONSERVATIVE)
    assert row["frozen_online_causal_policy_tick"] == 103
    assert row["frozen_online_causal_policy_preempted_tick"] == 104
    assert row["frozen_online_causal_policy_signed"] == 0.
    assert row["frozen_policy_unverified"]


def test_preemption_preserves_already_issued_offer_through_two_tick_fifo():
    runs = _twins(release=101, threat=103, rear_threat=103)
    n = runs["N"]
    steps = n["decisions"]
    steps[0].update(actuation_delay_ticks=2, launch_control=steps[0]["receipt"]["u_applied"].copy())
    steps[104]["receipt"]["emergency_active"] = True
    steps[104]["receipt"]["u_selected"]["brake"] = 1.
    steps[106]["receipt"]["u_applied"]["brake"] = 1.
    fifo = audit.ActuationFIFOV4.from_row(dict(run=n))
    fifo.verify(steps)
    trace = audit._plan_at(n, 103, 2).suffix
    replay = list(audit._replay(steps, 103, trace, 2))
    assert replay[103]["u_selected"]["throttle"] == pytest.approx(.5 / 3.)
    assert replay[104]["u_selected"] == steps[104]["receipt"]["u_selected"]
    assert replay[104]["u_applied"] == steps[104]["receipt"]["u_applied"]
    assert replay[105]["u_applied"] == replay[103]["u_selected"]
    assert replay[106]["u_applied"] == replay[104]["u_selected"]
    fifo.verify([dict(receipt=pair) for pair in replay])
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["frozen_online_causal_policy_preempted_tick"] == 104
    assert row["frozen_policy_unverified"] and row["maximum_recoverable_cost"] == 0.
    assert row["frozen_online_causal_policy_accelerations_mps2"] == [0., 0., .5]


def test_conservative_fifo_delays_handback_even_when_archive_is_immediate():
    runs = _twins(release=101, threat=103, rear_threat=103)
    n = runs["N"]
    steps = n["decisions"]
    steps[104]["receipt"]["emergency_active"] = True
    for key in ("u_selected", "u_applied"):
        steps[104]["receipt"][key]["brake"] = 1.
    fifo = audit.ActuationFIFOV4.from_row(dict(run=n))
    assert fifo.delay == 0
    trace = audit._plan_at(n, 103, 6).suffix
    replay = list(audit._replay(steps, 103, trace, 6, fifo=fifo))
    assert replay[104]["u_applied"]["brake"] == 0.
    assert replay[109]["u_applied"] == replay[103]["u_selected"]
    assert replay[110]["u_applied"]["brake"] == 1.
    row = audit.audit_root(_run(speed=13.), runs, audit.CONSERVATIVE)
    assert row["frozen_online_causal_policy_accelerations_mps2"] == [0.] * 6 + [.5]


def _v5_transcript(*, delayed=False, emergency=False, steer_override=None, lateral_offset=0.,
                   ticks=12, box_y=0., zero_from=None, ipc_half_width=1., shifted=False):
    from hegel_contingency.overlay_screen import _scripts

    config = dict(arm="HEGEL_TREE", library_version="v3", lane_verifier_version="actual_v1",
                  monitor_version="predictive_v1", enable_owned_revision=True, enable_protective_handoff=True,
                  enable_track_memory=True, enable_v5_hidden_physics=True, enable_v5_locus_latch=True,
                  enable_v5_unified_initiation=True)
    worker = _scripts().matrix._tree_worker()
    ack = worker.handle(dict(cmd="reset", mode="contingency", episode_id="no-evidence", config=config))
    run = _run(start=None, lag=0, ticks=ticks + 1)
    for snap in run["snapshots"]:
        snap["actors"][0]["box_offset"][1] = box_y
    ego = dict(run["decisions"][0]["observation"]["ego"], lateral_offset_m=lateral_offset,
               ego_half_width_m=ipc_half_width,
               yaw_rad=0., curvature_inv_m=0.,
               red_light_stop_dist_m=None)
    if shifted:
        ego.update(left_boundary_m=-1.65, right_boundary_m=1.85)
    run.update(ack, config=config, decisions=[], source_manifest_digest=audit.MANIFEST, collisions=[],
               follower_cohort="continuous_gap_delayed", versions=dict(client="0.9.15", server="0.9.15"))
    run["criticality_profile"].update(ego_speed_mps=13., obs_delay_s=0.)
    if delayed:
        ego["speed_mps"] = 14.  # The PID offers more brake than the actuator permits.
        launch = dict(throttle=0., brake=0., steer=0., hand_brake=False,
                      reverse=False, manual_gear_shift=False, gear=0)
        pending = [launch, launch]
        run["timeline"]["actuation_delay_ticks"] = 0
    for t in range(ticks):
        tracks = [dict(kind="pedestrian", gap_m=4., lateral_m=2.1, speed_mps=2.)] if emergency and t == 11 else []
        state = dict(ego, ego_box_offset_y_m=box_y if zero_from is None or t < zero_from else 0.)
        obs = make_step(t * 50_000_000, state, tracks, [], [], [], [])
        offer = worker.handle(obs)
        applied = offer["u_selected"]
        if emergency and t == 11 and steer_override is not None:
            applied = dict(applied, steer=steer_override)
        if delayed:
            pending.append(applied)
            queued = pending.pop(0)
            applied = dict(queued, brake=min(.05, queued["brake"]))
        final = worker.handle(dict(cmd="feedback", applied=applied))
        run["decisions"].append(dict(frame=5 + t, applied_frame=6 + t, observation=obs,
                                     offered_trace=offer["trace_digest"], receipt=final))
    if delayed:
        run["decisions"][0].update(actuation_delay_ticks=2, actuation_limits={"brake": .05}, launch_control=launch)
    root = dict(source_manifest_digest=audit.MANIFEST, criticality_profile=run["criticality_profile"],
                prehistory_s=3.5)
    metrics = dict(ticks=ticks, horizon_seconds=ticks * audit.DT, timeout=False, completed=True,
                   legal=True, script_executed=True, follower_tracking_ok=True)
    return dict(run=run, root=root, arm="HEGEL_TREE", seal=dict(settings=config), metrics=metrics, safe=True)


def test_r4_box_offset_contradiction_rejected_by_v5_episode_and_compaction():
    from hegel_contingency.overlay_screen import _scripts

    matrix = _scripts().matrix
    row = _v5_transcript(ticks=157, lateral_offset=.70, box_y=.07)
    verified = audit._validate_episode(row, "V5_full")
    assert len(verified.commands) == 157
    assert matrix._verify_physical_trajectory(row) == 162
    assert len(audit._compact_cell(row, "V5_full", "N", verified=verified)["run"]["decisions"]) == 157
    row["run"]["snapshots"][102]["actors"][0]["box_offset"][1] = 0.
    with pytest.raises(ValueError, match="ego box offset"):
        audit._compact_cell(row, "V5_full", "N", verified=verified)

    # Generate genuine worker receipts for the substituted input, including the speed packet digest.
    row = _v5_transcript(ticks=157, lateral_offset=.70, box_y=.07, zero_from=102)
    with pytest.raises(ValueError, match="ego box offset"):
        matrix._verify_physical_trajectory(row)
    with pytest.raises(ValueError, match="ego box offset"):
        audit._validate_episode(row, "V5_full")
    with pytest.raises(ValueError, match="ego box offset"):
        audit._compact_cell(row, "V5_full", "N")


def test_r5_substituted_width_rejected_by_physical_episode_and_cached_compaction():
    from hegel_contingency.overlay_screen import _scripts

    matrix = _scripts().matrix
    row = _v5_transcript(ticks=157, lateral_offset=.66, box_y=.07, ipc_half_width=.90)
    # The worker signed a consistent 0.90 m input from tick zero. Bind the
    # resulting transcript to a matching car, then restore the 1.00 m tape.
    for snapshot in row["run"]["snapshots"]:
        snapshot["actors"][0]["extent"][1] = .90
    verified = audit._validate_episode(row, "V5_full")
    assert matrix._verify_physical_trajectory(row) == 162
    assert len(audit._compact_cell(row, "V5_full", "N", verified=verified)["run"]["decisions"]) == 157
    for snapshot in row["run"]["snapshots"]:
        snapshot["actors"][0]["extent"][1] = 1.
    with pytest.raises(ValueError, match="ego box .*frame 5"):
        matrix._verify_physical_trajectory(row)
    with pytest.raises(ValueError, match="ego box .*frame 5"):
        audit._validate_episode(row, "V5_full")
    with pytest.raises(ValueError, match="ego box .*frame 5"):
        audit._compact_cell(row, "V5_full", "N")
    with pytest.raises(ValueError, match="ego box .*frame 5"):
        audit._compact_cell(row, "V5_full", "N", verified=verified)


def test_r6_shifted_lane_boundaries_rejected_by_physical_episode_and_both_compaction_paths():
    from hegel_contingency.overlay_screen import _scripts

    row = _v5_transcript(ticks=157, lateral_offset=.66, box_y=.07, shifted=True)
    # The wire accepts these edges and the worker signs them. The map writer cannot emit them.
    verified = audit._verified_v5_commands(row["run"], audit._actuation(row), row["seal"]["settings"])
    assert len(verified.commands) == 157
    with pytest.raises(ValueError, match="lane boundaries .*frame 5"):
        _scripts().matrix._verify_physical_trajectory(row)
    with pytest.raises(ValueError, match="lane boundaries .*frame 5"):
        audit._validate_episode(row, "V5_full")
    with pytest.raises(ValueError, match="lane boundaries .*frame 5"):
        audit._compact_cell(row, "V5_full", "N")
    with pytest.raises(ValueError, match="lane boundaries .*frame 5"):
        audit._compact_cell(row, "V5_full", "N", verified=verified)


def test_signed_v5_feedback_and_compacted_planning_share_the_verified_fifo():
    row = _v5_transcript(delayed=True)
    verified = audit._validate_episode(row, "V5_full")
    run = audit._compact_cell(row, "V5_full", "N", verified=verified)["run"]
    fifo, launch = audit._plant(run)
    assert fifo is verified.fifo and fifo.delay == 2
    assert launch["brake"] == 0. and dict(fifo.limits) == {"brake": .05}
    steps = run["decisions"]
    assert steps[0]["receipt"]["u_selected"]["brake"] > .05
    assert [d["receipt"]["u_applied"]["brake"] for d in steps[:3]] == [0., 0., .05]
    audit._prefix_proof(steps, audit._replay(steps, None, None, 2), len(steps))


def test_no_evidence_archive_rejects_joint_steering_mutation_and_prefix_divergence():
    row = _v5_transcript()
    verified = audit._validate_episode(row, "V5_full")
    steps = audit._compact_cell(row, "V5_full", "N", verified=verified)["run"]["decisions"]
    assert audit.scan_clearance(steps).clear is None
    audit._prefix_proof(steps, audit._replay(steps, None, None, 0), len(steps))
    raw = row["run"]["decisions"]
    for key in ("u_selected", "u_applied"):
        raw[11]["receipt"][key]["steer"] = .9
        steps[11]["receipt"][key]["steer"] = .9
    audit.ActuationFIFOV4.from_row(row).verify(raw)
    with pytest.raises(ValueError, match="worker trace"):
        audit._validate_episode(row, "V5_full")
    with pytest.raises(AssertionError, match="divergence at 11"):
        audit._prefix_proof(steps, audit._replay(steps, None, None, 0), len(steps))


def test_causal_state_replay_rejects_resealed_feedback_memory():
    from hegel_contingency.contracts import Command
    from hegel_contingency.receipts import CommandReceipt

    row = _v5_transcript()
    step = row["run"]["decisions"][11]
    final = step["receipt"]
    final["controller_memory_digest"] = "0" * 64
    state = {k: final[k] for k in ("observation_digest", "front_history_digest", "prior_sha256", "settings_digest")}
    state.update(decision=step["offered_trace"], memory_after=final["controller_memory_digest"])
    controls = [Command(**final[k]) for k in ("u_base", "u_proposed", "u_selected", "u_applied")]
    final["trace_digest"] = CommandReceipt.create(
        *controls, final["arbitration_reason"], final["guard_state"], causal_state=state).trace_digest
    with pytest.raises(ValueError, match="causal state divergence at 11"):
        audit._validate_episode(row, "V5_full")


@pytest.mark.parametrize("ulps", [-2, 2, 3])
def test_worker_replays_exact_pid_feedback_across_pursuit_rounding(ulps):
    from hegel_contingency import track_s

    pursuit = track_s._pursuit

    def collector_pursuit(obs):
        error = pursuit(obs)
        if obs.decision_ns == 5 * 50_000_000:
            for _ in range(abs(ulps)):
                error = math.nextafter(error, ulps)
        return error

    with patch.object(track_s, "_pursuit", collector_pursuit):
        row = _v5_transcript(lateral_offset=-.3)
    if ulps == 3:
        with pytest.raises(ValueError, match="causal state divergence at 5"):
            audit._validate_episode(row, "V5_full")
        return
    # All later receipts must retain the exact integral and previous error.
    verified = audit._validate_episode(row, "V5_full")
    steps = audit._compact_cell(row, "V5_full", "N", verified=verified)["run"]["decisions"]
    audit._prefix_proof(steps, audit._replay(steps, None, None, 0), len(steps))


def test_independent_worker_rejects_resealed_visible_emergency_at_tick_11():
    from hegel_contingency.contracts import Command
    from hegel_contingency.overlay_screen import _scripts
    from hegel_contingency.receipts import CommandReceipt

    genuine = _v5_transcript(emergency=True)
    verified = audit._validate_episode(genuine, "V5_full")
    assert verified.commands[11][0] == Command(0., 0., 1.)
    assert audit.scan_clearance(genuine["run"]["decisions"]).clear is None

    # Let the real planner commit the altered feedback, including its PID
    # digest, then sign both command records with the same forged selection.
    row = _v5_transcript(emergency=True, steer_override=.9)
    run = row["run"]
    step = run["decisions"][11]
    final = step["receipt"]
    assert final["arbitration_reason"] == "visible_emergency"
    final["u_selected"] = dict(final["u_applied"])
    controls = [Command(**final[k]) for k in ("u_base", "u_proposed", "u_selected", "u_applied")]
    state = {k: final[k] for k in ("observation_digest", "front_history_digest", "prior_sha256", "settings_digest")}
    step["offered_trace"] = CommandReceipt.create(
        *controls, final["arbitration_reason"], final["guard_state"],
        causal_state=dict(state, decision_state_digest=final["decision_state_digest"])).trace_digest
    final["trace_digest"] = CommandReceipt.create(
        *controls, final["arbitration_reason"], final["guard_state"],
        causal_state=dict(state, decision=step["offered_trace"], memory_after=final["controller_memory_digest"])
    ).trace_digest
    _scripts().matrix._trace(run["decisions"], "HEGEL_TREE", run["prior_sha256"], run["tree_sha256"],
                             settings_digest=run["settings_digest"], fifo=audit._actuation(row))
    with pytest.raises(ValueError, match="worker replay divergence at 11"):
        audit._validate_episode(row, "V5_full")


def test_no_evidence_replay_checks_every_historical_command_and_full_trajectory():
    runs = _twins(start=None)
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["zero_prefix_divergence_where_no_evidence"]
    for w in audit.WORLDS:
        steps, proof = runs[w]["decisions"], row["prefix_replay"][w]
        assert proof["full_trajectory_unchanged"] and proof["no_evidence"]
        assert proof["fifo_prefix_hash"] == audit.fifo_prefix_hash(steps, len(steps))
        replay = list(audit._replay(steps, None, None, 0))
        replay[11]["u_applied"]["steer"] = -0.
        with pytest.raises(AssertionError, match="divergence at 11"):
            audit._prefix_proof(steps, replay, len(steps))


def test_summary_reconciliation_and_safety_gate(capsys):
    runs = _twins(release=102)
    ledgers = {m: [dict(audit.audit_root(_run(speed=13.), runs, m), root_id=20)]
               for m in (audit.MATCHED, audit.CONSERVATIVE)}
    summaries = {m: audit._summary(rows) for m, rows in ledgers.items()}
    for summary in summaries.values():
        assert summary["strict_admissible_opportunity_sum"] == (
            summary["corrected_first_eligible_sum"] + summary["later_causal_retry_increment"]
            + summary["recovering_handoff_increment"] + summary["positive_retirement_increment"])
        assert summary["admissible_optimistic_envelope_sum"] >= summary["strict_admissible_opportunity_sum"]
    receipt = dict(ledger=ledgers[audit.MATCHED], conservative_6tick_fifo_ledger=ledgers[audit.CONSERVATIVE],
                   summary=dict(summaries[audit.MATCHED], **summaries), sha256="sample", archive={})
    cli.print_report(receipt)
    text = capsys.readouterr().out
    assert all(m in text for m in summaries)
    assert "best_found_admissible_oracle_sum" in text and "unconstrained_envelope_upper_bound_sum" in text
    assert cli.build_summary(receipt)["conservative_6tick_fifo_requested_roots"] == ledgers[audit.CONSERVATIVE]
    gate = audit.REQUIRED_RECOVERY
    assert audit.gate_verdict(0., gate, gate) == "OPPORTUNITY_ONLY_OR_ORACLE_FEASIBLE"
    for key in ("premature", "unsafe_credits"):
        assert audit.gate_verdict(gate, gate, gate, **{key: 1}) != "PASS_TO_BOUNDED_MECHANISM"


def test_round2_red_light_search_recovers_the_last_handoff_and_keeps_the_stop_bound_independent():
    base, runs = _run(speed=13.), _twins(release=101, threat=103, rear_threat=103)
    for run in runs.values():
        run["reference_m"] = 45.5
        run["decisions"][103]["observation"]["ego"]["red_light_stop_dist_m"] = 75.6
        _refresh_ipc(run["decisions"])
    n = runs["N"]
    assert audit._plan_at(n, 103, 0).status == "ADVERSE_BRAKE_VETO"
    slow = audit._plan_at(n, 103, 0, v_cap=12.6)
    assert slow.status == audit.ADMISSIBLE
    assert slow.suffix.stations[-1] == pytest.approx(50.2075)
    assert slow.suffix.weak_stop == pytest.approx(73.524974, abs=1.e-6)
    b, motion = map(tree_telemetry.reference_motion, (base, n))
    trial = audit._candidate(n, audit._boxes(n), audit._follower(runs["R"]), b, motion, 103, slow.suffix)
    assert trial.status == audit.ADMISSIBLE
    assert trial.front == pytest.approx(1.5) and trial.rear == pytest.approx(1.7757, abs=1.e-4)
    gain = audit._scores(b, motion, 13.)[0] - trial.legacy
    assert gain == pytest.approx(.053919647232, abs=1.e-12)
    row = audit.audit_root(base, runs)
    assert row["first_actual_recovery_tick"] == 101
    assert row["oracle_distinction_tick"] == row["oracle_recovery_tick"] == 103
    assert 12.6 <= row["oracle_speed_cap_mps"] < 13.
    assert row["recovering_handoff_increment"] >= gain > audit.REQUIRED_RECOVERY
    assert row["frozen_online_causal_policy_tick"] is None
    summary = audit._summary([row])
    assert summary["best_found_admissible_oracle_sum"] >= gain
    assert summary["unconstrained_envelope_upper_bound_sum"] == pytest.approx(54 * 3 / (157 * 13))
    assert summary["gate_verdict"] == "OPPORTUNITY_ONLY_OR_ORACLE_FEASIBLE"

    # Even a search that misses every feasible cap cannot justify STOP.
    with patch.object(audit, "_search_caps", return_value=None):
        missed = audit._summary([audit.audit_root(base, runs)])
    assert missed["best_found_admissible_oracle_sum"] == 0.
    assert missed["unconstrained_envelope_upper_bound_sum"] == summary["unconstrained_envelope_upper_bound_sum"]
    assert missed["gate_verdict"] == "BOUNDED_SEARCH_INCONCLUSIVE"


@pytest.mark.parametrize("observed", [100, 104, 199])
def test_transient_red_light_uses_absolute_station_across_the_entire_episode(observed):
    n, follower, trace = _terminal_case()
    steps = n["decisions"]
    # The stop line is always 75.6 m beyond the tick-103 position.
    steps[observed]["observation"]["ego"]["red_light_stop_dist_m"] = 75.6 - .5 * (observed - 103)
    _refresh_ipc(steps)
    assert audit._plan_at(n, 103, 0).suffix.accelerations == trace.accelerations
    assert trace.weak_stop == pytest.approx(74.955903, abs=1.e-6)
    assert trace.weak_stop > 75.6 - 2. > trace.stations[-1]
    assert _verify_terminal(n, follower, trace)[0] == "ADVERSE_BRAKE_VETO"
    slow = audit._plan_at(n, 103, 0, v_cap=12.6).suffix
    assert _verify_terminal(n, follower, slow)[0] == audit.ADMISSIBLE


def test_post_issue_stationary_front_obligation_survives_dropout():
    n, follower, trace = _terminal_case()
    n["decisions"][104]["observation"]["visible_front_tracks"].append(
        dict(kind="vehicle", lateral_m=0., speed_mps=0., gap_m=73.1))
    _refresh_ipc(n["decisions"])
    assert _verify_terminal(n, follower, trace)[0] == "ADVERSE_BRAKE_VETO"


def test_tick_104_red_light_vetoes_frozen_issue_without_retiming_or_losing_safe_cap():
    base = _run(speed=13.)
    runs = _twins(release=101, threat=103, rear_threat=103, rear_speed=8., rear_gap=1.5)
    for run in runs.values():
        _refresh_ipc(run["decisions"])
    before = audit.audit_root(base, runs)
    assert audit._summary([before])["gate_verdict"] == "PASS_TO_BOUNDED_MECHANISM"
    steps = runs["N"]["decisions"]
    steps[104]["observation"]["ego"]["red_light_stop_dist_m"] = 75.1
    _refresh_ipc(steps)
    row = audit.audit_root(base, runs)
    assert row["frozen_online_causal_policy_tick"] == before["frozen_online_causal_policy_tick"] == 103
    key = "frozen_online_causal_policy_accelerations_mps2"
    assert row[key] == before[key]
    assert row["oracle_distinction_tick"] == 103
    assert row["frozen_online_causal_policy_status"] == "ADVERSE_BRAKE_VETO"
    assert row["frozen_policy_unverified"]
    assert row["oracle_speed_cap_mps"] == pytest.approx(12.6109375)
    assert audit._summary([row])["gate_verdict"] == "OPPORTUNITY_ONLY_OR_ORACLE_FEASIBLE"


def test_offline_front_constraint_can_improve_the_oracle_without_replacing_the_frozen_issue():
    base, runs = _run(speed=13.), _twins(release=101, threat=103, rear_threat=103)
    original = audit.audit_root(base, runs)
    n = runs["N"]
    n["actors"]["obstacle"] = 3
    for snapshot in n["snapshots"]:
        # A 73.6 m clear distance at tick 103, disclosed only in offline geometry.
        snapshot["actors"].append(_actor(3, 51.5 + 4. + 73.6, 0.))
    row = audit.audit_root(base, runs)
    for key in ("tick", "accelerations_mps2", "signed"):
        field = "frozen_online_causal_policy_" + key
        assert row[field] == original[field]
    assert row["frozen_online_causal_policy_status"] == "ADVERSE_BRAKE_VETO"
    assert row["frozen_policy_unverified"]
    assert 12.6 <= row["oracle_speed_cap_mps"] < 13.
    assert row["oracle_front_margin_min"] > 0.
    assert row["best_found_admissible_oracle"] > audit.REQUIRED_RECOVERY
    assert audit._summary([row])["gate_verdict"] == "OPPORTUNITY_ONLY_OR_ORACLE_FEASIBLE"


def test_no_distinction_or_a_late_distinction_can_prove_insufficient_burden():
    for t in (None, 140):
        row = audit.audit_root(_run(speed=13.), _twins(threat=t, rear_threat=t))
        summary = audit._summary([row])
        assert summary["unconstrained_envelope_upper_bound_sum"] < audit.REQUIRED_RECOVERY
        assert summary["gate_verdict"] == "STOP_INSUFFICIENT_RECOVERABLE_BURDEN"


def test_round2_three_root_retry_totals_reconcile_across_one_ulp_only_after_grouping():
    ledger = []
    for speed in (9., 9.5, 11.5):
        runs = _twins(speed=speed, lag=0)
        first = audit.scan_clearance(runs["N"]["decisions"]).eligible
        for run in runs.values():
            run["decisions"][first - 1]["receipt"]["u_applied"]["brake"] = 1.
            _refresh_ipc(run["decisions"])
        row = audit.audit_root(_run(speed=13.), runs)
        assert row["recovery_tick"] == first + 1
        assert row["corrected_first_eligible"] + row["later_causal_retry_increment"] == row["maximum_recoverable_cost"]
        ledger.append(row)
    summary = audit._summary(ledger)
    grouped = summary["corrected_first_eligible_sum"] + summary["later_causal_retry_increment"]
    assert grouped == .1552180303772662
    assert summary["strict_admissible_opportunity_sum"] == math.nextafter(grouped, math.inf)
    ledger[0]["recovering_handoff_increment"] = 1.e-14
    with pytest.raises(AssertionError, match="within root"):
        audit._summary(ledger)


def test_within_root_retry_reconciles_one_ulp_on_b0_ramp_from_tick_99():
    runs = _twins(speed=9.5, lag=0)
    first = audit.scan_clearance(runs["N"]["decisions"]).eligible
    assert first == 107
    for run in runs.values():
        run["decisions"][first - 1]["receipt"]["u_applied"]["brake"] = 1.
        _refresh_ipc(run["decisions"])
    base = _run(speed=9.5)
    for t, step in enumerate(base["decisions"]):
        step["observation"]["ego"]["speed_mps"] = min(13., 9.5 + .1 * max(0, t - 99))
    row = audit.audit_root(base, runs)
    assert row["corrected_first_eligible"] == .007186121999020169
    assert row["later_causal_retry_increment"] == .05168207986281233
    parts = math.fsum((row["corrected_first_eligible"], row["later_causal_retry_increment"]))
    assert parts == math.nextafter(row["maximum_recoverable_cost"], math.inf)
    assert audit._summary([row])["strict_admissible_opportunity_sum"] == .05886820186183249
    row["later_causal_retry_increment"] += 2.e-12
    with pytest.raises(AssertionError, match="within root"):
        audit._summary([row])


def test_every_intermediate_fifo_hash_matches_canonical_digest():
    steps = _run()["decisions"][:24]
    replay = audit._replay(steps, None, None, 0)
    for stop, digest in enumerate(audit._prefix_hashes(replay), 1):
        assert digest.hex() == audit.fifo_prefix_hash(steps, stop)


def test_uncertain_pose_and_unassociated_blocker_veto_clearance():
    steps = _run()["decisions"]
    for step in steps[92:]:
        step["observation"]["visible_front_tracks"][0]["lateral_m"] = 3.
    assert audit.scan_clearance(steps).clear > 103
    steps = _run()["decisions"]
    steps[103]["observation"]["visible_front_tracks"].append(dict(gap_m=2., lateral_m=3., speed_mps=0.))
    assert audit.scan_clearance(steps).clear is None
    run = _run()
    steps = run["decisions"]
    _positive(run)
    steps[101]["observation"]["ego"]["relative_heading_rad"] = .05
    assert audit.NEGATIVE not in audit.scan_clearance(steps).rules[103]


def test_swept_terminal_braking_path_must_also_fit_lane():
    steps = _run()["decisions"]
    obs = steps[103]["observation"]
    obs["ego"]["relative_heading_rad"] = .011
    trace = audit.fastest_release(steps[:103], 10., 0., 13., 50., delay=0)
    assert audit._sweep(obs["ego"], trace.stations, trace.steers) is not None
    assert audit._release(steps[:103], obs, 13., 50., 0).status == "LANE_GEOMETRY_VETO"


def test_every_premature_rule_is_disqualified_even_after_a_different_first_clear():
    runs = _twins(threat=110)
    for w in ("N", "E"):
        _positive(runs[w])
    evidence = audit._evidence(runs)
    assert evidence.scans["E"].rules[103] == {audit.NEGATIVE}
    assert evidence.scans["E"].rules[104] == {audit.SIGHTLINE}
    assert evidence.premature["E"] == {audit.NEGATIVE, audit.SIGHTLINE}
    row = audit.audit_root(_run(speed=13.), runs, evidence=evidence)
    assert row["recovery_status"] == "E_UNSAFE_CLEARANCE"
    assert row["maximum_recoverable_cost"] == 0.


def test_retries_end_when_the_evidence_is_no_longer_valid():
    runs = _twins(release=103)
    for run in runs.values():
        run["decisions"][102]["receipt"]["u_applied"]["brake"] = 1.
        run["decisions"][104]["observation"]["packets"] = []
    row = audit.audit_root(_run(speed=13.), runs, audit.CONSERVATIVE)
    assert row["first_recovery_eligible_tick"] == 103
    assert row["first_eligible_status"] == audit.INFEASIBLE
    assert row["maximum_recoverable_cost"] == 0.
    assert row["frozen_online_causal_policy_tick"] is None


def test_nested_opportunities_only_credit_marginal_improvements():
    signal = audit.Clearance(holding=[0, 1], handoff=[2, 3],
                             rules=[frozenset([k]) for k in (
                                 audit.NEGATIVE, audit.SIGHTLINE, audit.SIGHTLINE, audit.RETIREMENT)])
    incumbent = audit.Estimate(.5, .5, 1., 1.)
    candidates = {i: audit.Estimate(cost, cost, 1., 1., i)
                  for i, cost in enumerate((.375, .25, .125, 0.))}
    winner, parts = audit._decomposition(incumbent, candidates, signal, frozenset())
    assert winner.start == 3
    assert list(parts.values()) == [.125] * 4
    assert sum(parts.values()) == incumbent.legacy - winner.legacy
    winner, parts = audit._decomposition(incumbent, candidates, signal, {audit.SIGHTLINE})
    assert parts["later_causal_retry_increment"] == parts["recovering_handoff_increment"] == 0.
    assert parts["positive_retirement_increment"] == .375
    assert sum(parts.values()) == incumbent.legacy - winner.legacy


def test_replay_leaves_emergency_and_fallback_authority_untouched():
    steps = _run()["decisions"]
    trace = audit.fastest_release(steps[:103], 10., 0., 13., 50., delay=0)
    steps[105]["receipt"]["emergency_active"] = True
    steps[105]["receipt"]["u_selected"]["brake"] = 1.
    steps[106]["receipt"]["phase"] = "PHYSICAL_FALLBACK"
    replay = list(audit._replay(steps, 103, trace, 0))
    assert replay[103]["u_selected"]["throttle"] > 0.
    for t in (105, 106):
        for key in ("u_selected", "u_applied"):
            assert replay[t][key] == steps[t]["receipt"][key]


def test_unresolved_in_lane_occluder_and_censored_only_track_never_authorize_issue():
    steps = _run()["decisions"]
    for step in steps:
        step["observation"]["visible_front_tracks"][0]["lateral_m"] = .3
    assert audit.scan_clearance(steps[:108]).eligible is None
    for step in steps:
        step["observation"]["visible_front_tracks"][0]["gap_m"] = 0.
    assert audit.scan_clearance(steps).clear is None


def test_adverse_braking_decelerating_ipc_history_is_timeline_invariant():
    run = _run()
    for i, d in enumerate(run["decisions"][92:]):
        d["observation"]["ego"].update(speed_mps=max(5., 10. - .15 * i), accel_mps2=-3.)
    scans = []
    for lag in (0, 3, 6):
        run["timeline"]["obs_delay_ticks"] = lag
        scans.append(audit.scan_clearance(run["decisions"]))
    assert scans[0] == scans[1] == scans[2]
    assert scans[0].clear > 103


def _r4_rejected_candidate(run, follower, trace):
    """Score this exact issue in isolation from any slower, independently safe retries."""
    base, motion = map(tree_telemetry.reference_motion, (_run(speed=13.), run))
    incumbent = audit.Estimate(*audit._scores(base, motion, 13.), front=1.5, rear=1.)
    trial = audit._candidate(run, audit._boxes(run), follower, base, motion, 103, trace)
    assert incumbent.legacy - trial.legacy == pytest.approx(.060264576188, abs=1.e-12)
    assert trial.status == "ADVERSE_BRAKE_VETO"
    signal = audit.scan_clearance(run["decisions"])
    assert signal.eligible == 103
    winner, increments = audit._decomposition(incumbent, {103: trial}, signal, set())
    assert winner is incumbent and sum(increments.values()) == 0.
    return trial


def test_r4_weak_terminal_follower_first_overlaps_at_tick_306():
    from hegel_contingency.overlay_screen import _scripts

    run, follower, trace = _terminal_case(rear_speed=12., rear_gap=42.)
    stop = trace.terminal
    driver = _scripts().matrix._GapFollower(1.3, 12.)
    gaps = [42.]
    for i, speed in enumerate([10.] * 103 + stop.weak_speeds + [0.] * 100):
        j = i - 103
        distance = .5 if j < 0 else 0.
        if 0 <= j < len(stop.weak) - 1:
            distance = stop.weak[j+1] - stop.weak[j]
        gaps.append(gaps[-1] + distance - .05 * driver.step(speed, gaps[-1]))
    assert next(i for i, gap in enumerate(gaps) if gap < 0.) == 306
    assert min(gaps) == pytest.approx(-.137396, abs=1.e-6)
    assert audit._stopped_rear_margin(follower, [10.] * 103, stop.strong_speeds, stop.strong) == pytest.approx(
        .288267, abs=1.e-6)
    assert _r4_rejected_candidate(run, follower, trace).rear == pytest.approx(min(gaps))


def test_r4_only_nominal_terminal_braking_can_violate_the_rear_margin():
    run, follower, trace = _terminal_case(rear_speed=10.25, rear_gap=22.15)
    follower.follower_delay_s = 1.5
    stop = trace.terminal
    for speeds, stations in ((stop.weak_speeds, stop.weak), (stop.strong_speeds, stop.strong)):
        assert audit._stopped_rear_margin(follower, [10.] * 103, speeds, stations) > 0.
    assert _r4_rejected_candidate(run, follower, trace).rear == pytest.approx(-.005515204, abs=1.e-9)


def test_r4_pedestrian_overlaps_only_the_nominal_terminal_path_at_tick_228():
    run, follower, trace = _terminal_case()
    run["actors"]["pedestrian"] = 3
    for i, snapshot in enumerate(run["snapshots"]):
        actor = _actor(3, 119.5, 1.25 + .15 * (228 - i))
        snapshot["actors"].append(dict(actor, extent=[.3, .3, .9]))
    stop = trace.terminal
    assert stop.nominal[:len(trace.stations)] == trace.stations
    assert stop.nominal_speeds[:len(trace.speeds)] == trace.speeds
    assert stop.nominal_speeds.index(0.) + 103 == 232
    assert stop.nominal[-1] - stop.nominal[231 - 103] == pytest.approx(.25 ** 2 / (2. * 6.))
    boxes, ego = audit._boxes(run), run["decisions"][103]["observation"]["ego"]
    x, y, hx, hy = boxes["ego"][103]
    px, py, phx, phy = boxes["pedestrian"][228]
    assert px - (x + stop.nominal[228 - 103]) - hx - phx == pytest.approx(-1.88375)
    assert py - y - hy - phy == pytest.approx(-.05)
    assert audit._projected_margin(boxes, 103, ego, stop.weak, stop.weak_swept) == pytest.approx(.55)
    assert audit._projected_margin(boxes, 103, ego, stop.strong, stop.strong_swept) == pytest.approx(.339375)
    assert _r4_rejected_candidate(run, follower, trace).front < 0.


def _r4_stop_limit(run, trace, anchor=0):
    stop = trace.terminal
    sweeps = (trace.swept, stop.weak_swept, stop.nominal_swept, stop.strong_swept)
    return audit._episode_front_limit(run, audit._boxes(run, anchor=anchor), 103, sweeps, anchor=anchor)


def test_r4_delayed_stationary_front_obligation_preserves_capture_time_reserve():
    run, follower, trace = _terminal_case()
    obs = run["decisions"][105]["observation"]
    obs["visible_front_tracks"].append(dict(kind="vehicle", gap_m=74.98, lateral_m=0., speed_mps=0.))
    run["actors"]["obstacle"] = 3
    for snapshot in run["snapshots"]:
        snapshot["actors"].append(_actor(3, 51.5 + 4. + 74.98, 0.))
    _refresh_ipc(run["decisions"])
    assert trace.weak_stop == pytest.approx(74.955903, abs=1.e-6)
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93)
    status, front, rear = _verify_terminal(run, follower, trace)
    assert status == "ADVERSE_BRAKE_VETO" and min(front, rear) > 0.
    assert front == pytest.approx(.024096875, abs=1.e-9)
    run["criticality_profile"]["obs_delay_s"] = .1
    del run["timeline"]["obs_delay_ticks"]
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93)
    run["timeline"]["obs_delay_ticks"] = 0
    run["criticality_profile"]["obs_delay_s"] = 0.
    assert _r4_stop_limit(run, trace) == pytest.approx(75.93)
    assert _verify_terminal(run, follower, trace)[0] == audit.ADMISSIBLE


@pytest.mark.parametrize("channel,sensor", [("visible_front_tracks", "front"), ("visible_side_tracks", "lidar")])
def test_r4_older_packet_and_intermediate_lateral_pose_can_establish_overlap(channel, sensor):
    run, follower, trace = _terminal_case()
    run["snapshots"][184]["actors"][0]["y"] = -.3
    step = run["decisions"][186]
    step["observation"][channel].append(dict(kind="vehicle", gap_m=34.98, lateral_m=2.25, speed_mps=.1))
    _refresh_ipc(run["decisions"])
    packet = next(p for p in step["observation"]["packets"] if p["sensor"] == sensor)
    packet["capture_ns"] = 183 * 50_000_000 + 1
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"


@pytest.mark.parametrize("sensor", ["front", "lidar", "speed"])
def test_r4_red_light_respects_older_packet_clock(sensor):
    run, follower, trace = _terminal_case()
    step = run["decisions"][186]
    step["observation"]["ego"]["red_light_stop_dist_m"] = 36.93
    _refresh_ipc(run["decisions"])
    packet = next(p for p in step["observation"]["packets"] if p["sensor"] == sensor)
    packet["capture_ns"] = 183 * 50_000_000 + 1
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"


@pytest.fixture(scope="module")
def r4_conflict_episode():
    from hegel_contingency.ipc_protocol import decode_msg, encode_msg
    from hegel_contingency.overlay_screen import _scripts

    row = _v5_transcript()
    run = row["run"]
    worker = _scripts().matrix._tree_worker()
    worker.handle(dict(cmd="reset", mode="contingency", episode_id="conflict", config=run["config"]))
    ego = run["decisions"][0]["observation"]["ego"]
    obs = make_step(0, ego, [dict(kind="vehicle", gap_m=5.45, lateral_m=0., speed_mps=0.)], [], [], [], [])
    offer = worker.handle(obs)
    final = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
    run["decisions"] = [dict(frame=5, applied_frame=6, observation=obs,
                             offered_trace=offer["trace_digest"], receipt=final)]
    row["metrics"]["ticks"] = 1
    return decode_msg(encode_msg(row))


def test_r4_verified_compaction_keeps_worker_conflict_and_explicit_nulls(r4_conflict_episode):
    from copy import deepcopy

    row = deepcopy(r4_conflict_episode)
    final = row["run"]["decisions"][0]["receipt"]
    monitor = final["monitor_record"]
    assert monitor["front_margin_m"] == pytest.approx(-2.9)
    assert monitor["unresolved_conflict"] is True and monitor["override_applied"] is False
    assert monitor["rear_margin_m"] is final["protective_handoff_mode"] is None
    compact = audit._compact_cell(row, "V5_full", "N")["run"]["decisions"][0]
    assert compact["verified_commands"] is not None
    for key in ("monitor_record", "protective_handoff_mode", "trigger_reason"):
        assert compact["receipt"][key] == final[key]
    monitor["unresolved_conflict"] = False
    assert not audit._preempted(final)
    assert audit._preempted(compact["receipt"])


def _r4_reseal_worker_decision(row):
    from hegel_contingency.contracts import Command
    from hegel_contingency.overlay_screen import _scripts
    from hegel_contingency.receipts import CommandReceipt

    matrix = _scripts().matrix
    run = row["run"]
    step = run["decisions"][0]
    final = step["receipt"]
    final["decision_state_digest"] = matrix._tree_decision_digest(final)
    state = {k: final[k] for k in ("observation_digest", "front_history_digest", "prior_sha256", "settings_digest")}
    base, proposed, selected, applied = (Command(**final[k])
                                         for k in ("u_base", "u_proposed", "u_selected", "u_applied"))
    step["offered_trace"] = CommandReceipt.create(
        base, proposed, selected, selected, final["arbitration_reason"], final["guard_state"],
        causal_state=dict(state, decision_state_digest=final["decision_state_digest"])).trace_digest
    final["trace_digest"] = CommandReceipt.create(
        base, proposed, selected, applied, final["arbitration_reason"], final["guard_state"],
        causal_state=dict(state, decision=step["offered_trace"], memory_after=final["controller_memory_digest"])
    ).trace_digest
    matrix._trace(run["decisions"], "HEGEL_TREE", run["prior_sha256"], run["tree_sha256"],
                  settings_digest=run["settings_digest"], fifo=audit._actuation(row))


@pytest.mark.parametrize("field,value", [
    ("unresolved_conflict", False), ("override_applied", True), ("override_applied", 0),
    ("selected_mode", "pass"), ("rear_margin_m", 1.), ("front_margin_m", 0.), ("extra", False),
    ("monitor_record", None), ("monitor_record", "omit"), ("protective_handoff_mode", "omit"),
    ("protective_handoff_mode", "PHYSICAL_FALLBACK"), ("trigger_reason", "stale_observation"),
])
def test_r4_resealed_preemption_fields_must_match_independent_worker(r4_conflict_episode, field, value):
    from copy import deepcopy

    row = deepcopy(r4_conflict_episode)
    final = row["run"]["decisions"][0]["receipt"]
    if value == "omit":
        del final[field]
    elif field in ("monitor_record", "protective_handoff_mode", "trigger_reason"):
        final[field] = value
    else:
        final["monitor_record"][field] = value
    _r4_reseal_worker_decision(row)
    with pytest.raises(ValueError, match="V5 worker replay divergence at 0"):
        audit._validate_episode(row, "V5_full")


def test_r4_full_archive_cannot_bypass_replay_by_dropping_first_offer(r4_conflict_episode):
    from copy import deepcopy

    row = deepcopy(r4_conflict_episode)
    del row["run"]["decisions"][0]["offered_trace"]
    with pytest.raises(ValueError, match="missing offer"):
        audit._compact_cell(row, "V5_full", "N")


@pytest.mark.parametrize("lag,theta", [(2, -.01), (3, -.01), (2, .01)])
def test_r5_capture_heading_excursion_preserves_delayed_stationary_obligation(lag, theta):
    run, follower, trace = _terminal_case(lag=lag)
    # Place stationary vehicle at world (130.48, 1.97 * sign) so ego-local
    # lateral_m appears shifted outside the lane under capture heading theta.
    capture, delivery = 111, 111 + lag
    ego_x = run["snapshots"][capture]["actors"][0]["x"]
    target_y = 1.97 if theta < 0. else -1.97
    gap = 51.5 + 74.98 - ego_x
    dx = gap + 4.
    c, s = math.cos(theta), math.sin(theta)
    local_lateral = c * target_y - s * dx
    run["snapshots"][capture]["actors"][0]["yaw"] = math.degrees(theta)
    ego_cap = run["decisions"][capture]["observation"]["ego"]
    ego_cap["relative_heading_rad"] = theta
    ego_cap["yaw_rad"] = theta
    run["decisions"][delivery]["observation"]["visible_front_tracks"].append(
        dict(kind="vehicle", gap_m=gap, lateral_m=local_lateral, speed_mps=0.))
    _refresh_ipc(run["decisions"])
    assert _r4_stop_limit(run, trace) <= 74.93 + 1e-9
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93, abs=1e-9)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"
    if lag == 2 and theta == -.01:
        assert _r4_rejected_candidate(run, follower, trace).status == "ADVERSE_BRAKE_VETO"


def test_r5_mutated_r_follower_response_delay_is_rejected(r4_conflict_episode):
    from copy import deepcopy
    from hegel_contingency.dev_criticality_v1 import STRATA, validate_criticality_profile

    # Direct _follower check rejects 1.30 -> 1.25 mutation even when both copies agree.
    run = _run(rear=True)
    run["follower_response_delay_s"] = 1.25
    run["timeline"]["rear_response_delay_s"] = 1.25
    with pytest.raises(ValueError, match="missing or inconsistent R follower"):
        audit._follower(run)

    s0_profile = validate_criticality_profile(STRATA["S0"], "S0")

    def _with_s0(row):
        row["root"]["criticality_stratum"] = "S0"
        row["root"]["criticality_profile"] = deepcopy(s0_profile)
        row["run"]["criticality_profile"] = deepcopy(s0_profile)
        row["run"]["controller_speed_limit_mps"] = s0_profile["ego_speed_mps"]
        row["run"]["timeline"]["obs_delay_s"] = s0_profile["obs_delay_s"]
        row["run"]["timeline"]["obs_delay_ticks"] = round(s0_profile["obs_delay_s"] / audit.DT)
        return row

    # Archive _validate_episode rejects 1.30 -> 1.25 on R/E_R and non-null on N/E.
    for regime, bad_delay in (("R", 1.25), ("E_R", 1.25), ("N", 1.25), ("N", 1.3), ("E", 1.3)):
        row = _with_s0(deepcopy(r4_conflict_episode))
        row["regime"] = regime
        row["run"]["follower_response_delay_s"] = bad_delay
        row["run"]["timeline"]["rear_response_delay_s"] = bad_delay
        with pytest.raises(ValueError, match="unexpected follower response delay"):
            audit._validate_episode(row, "V5_full")

    # Matching registered delays pass cleanly for both R (1.3) and N (None).
    for regime, good_delay in (("R", 1.3), ("N", None)):
        row = _with_s0(deepcopy(r4_conflict_episode))
        row["regime"] = regime
        row["run"]["follower_response_delay_s"] = good_delay
        row["run"]["timeline"]["rear_response_delay_s"] = good_delay
        assert audit._validate_episode(row, "V5_full") is not None


def test_r6_nonzero_ego_box_offset_preserves_straight_stationary_obligation():
    run, follower, trace = _terminal_case(lag=2)
    for step in run["decisions"]:
        ego = step["observation"]["ego"]
        ego["lateral_offset_m"] = .20
        ego["ego_box_offset_y_m"] = -.20
    for snap in run["snapshots"]:
        snap["actors"][0]["y"] = .20
        snap["actors"][0]["box_offset"] = [0., -.20, 0.]
    capture, delivery = 111, 113
    ego_x = run["snapshots"][capture]["actors"][0]["x"]
    gap = 51.5 + 74.98 - ego_x
    # Stationary vehicle at world (130.48, 1.97) -> ego-local lateral is 1.97 - 0.20 = 1.77.
    run["decisions"][delivery]["observation"]["visible_front_tracks"].append(
        dict(kind="vehicle", gap_m=gap, lateral_m=1.77, speed_mps=0.))
    _refresh_ipc(run["decisions"])
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93, abs=1e-9)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"
    assert _r4_rejected_candidate(run, follower, trace).status == "ADVERSE_BRAKE_VETO"


def test_r6_mutated_s0_follower_cruise_speed_is_rejected(r4_conflict_episode):
    from copy import deepcopy
    from hegel_contingency.dev_criticality_v1 import STRATA, validate_criticality_profile

    bad_profile = deepcopy(validate_criticality_profile(STRATA["S0"], "S0"))
    bad_profile["rear_speed_mps"] = 10.
    row = deepcopy(r4_conflict_episode)
    row["regime"] = "R"
    row["root"]["criticality_stratum"] = "S0"
    row["root"]["criticality_profile"] = deepcopy(bad_profile)
    row["run"]["criticality_profile"] = deepcopy(bad_profile)
    row["run"]["controller_speed_limit_mps"] = bad_profile["ego_speed_mps"]
    row["run"]["follower_response_delay_s"] = 1.3
    row["run"]["timeline"]["rear_response_delay_s"] = 1.3
    with pytest.raises(ValueError):
        audit._validate_episode(row, "V5_full")

    run = _run(rear=True)
    run["criticality_stratum"] = "S0"
    run["criticality_profile"] = deepcopy(bad_profile)
    with pytest.raises(ValueError):
        audit._follower(run)


@pytest.mark.parametrize("lag", [2, 3])
def test_r6_stationary_crossing_vehicle_uses_measured_lateral_extent(lag):
    run, follower, trace = _terminal_case(lag=lag)
    # Vehicle at (129.23, 2.30), yaw -90 deg, extents (1.32, 0.75) projects 1.32 m laterally.
    run["actors"]["crossing"] = 3
    for snap in run["snapshots"]:
        snap["actors"].append(dict(actor_id=3, x=129.23, y=2.30, yaw=-90.,
                                   box_offset=[0., 0., 0.], extent=[1.32, .75, .8]))
    capture, delivery = 111, 111 + lag
    ego_x = run["snapshots"][capture]["actors"][0]["x"]
    gap = 129.23 - .75 - 2. - ego_x
    run["decisions"][delivery]["observation"]["visible_front_tracks"].append(
        dict(kind="vehicle", gap_m=gap, lateral_m=2.30, speed_mps=0.))
    _refresh_ipc(run["decisions"])
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93, abs=1e-9)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"


def _r7_matrix_track(ego, other):
    from types import SimpleNamespace
    from hegel_contingency.overlay_screen import _scripts

    def actor(snap):
        tf = SimpleNamespace(location=SimpleNamespace(x=snap["x"], y=snap["y"]),
                             rotation=SimpleNamespace(yaw=snap["yaw"]))
        ox, oy, _ = snap["box_offset"]
        hx, hy, _ = snap["extent"]
        box = SimpleNamespace(location=SimpleNamespace(x=ox, y=oy), extent=SimpleNamespace(x=hx, y=hy))
        return SimpleNamespace(get_transform=lambda: tf, bounding_box=box)

    matrix = _scripts().matrix
    own, crossing = actor(ego), actor(other)
    x, lateral = matrix.fixtures.project(own.get_transform(), crossing.get_transform().location)
    gap = matrix._Episode.gap(SimpleNamespace(ego=own), crossing)
    channel = "visible_front_tracks" if x >= 0. else "visible_rear_tracks"
    if abs(lateral) > max(2., abs(x)):
        channel = "visible_side_tracks"
    return channel, dict(kind="vehicle", gap_m=max(0., gap), lateral_m=lateral, speed_mps=0.)


def _r7_crossing_case(lag, yaw0, crossing, capture_y, heading, exit_y, capture=191, expected_margin=.024097):
    def shift(x, start, end, y1, y2):
        # Join straight segments with zero slope and curvature at both ends.
        u = max(0., min(1., (x - start) / (end - start)))
        y = y1 + (y2 - y1) * u**3 * (10. - 15. * u + 6. * u**2)
        return y, math.atan((y2 - y1) * 30. * u**2 * (1. - u)**2 / (end - start))

    run, follower, trace = _terminal_case(lag=lag)
    run["actors"]["crossing"] = crossing["actor_id"]
    slope = math.tan(heading)
    c, s = math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0))
    for i, (snap, step) in enumerate(zip(run["snapshots"], run["decisions"])):
        ego, van = snap["actors"]
        obs = step["observation"]
        # Preserve the tick-103 sightline when the front FIFO is one tick longer.
        van["x"] -= .5 * (lag - 2)
        van_x = van["x"] - .5 * max(0, i - lag)
        if van_x >= abs(van["y"]):
            obs["visible_front_tracks"][0]["gap_m"] = max(0., van_x - 4.)
        else:
            obs["visible_front_tracks"] = []

        # A cosine pulse in dy/dx peaks at capture tick 191. The incumbent
        # then clears the stationary box while the proposed stop stays straight.
        x = ego["x"]
        if x < 90.5:
            y, psi = shift(x, 51.5, 90.5, 0., capture_y - 2.5 * slope)
        elif x > 100.5:
            y, psi = shift(x, 100.5, 125.5, capture_y + 2.5 * slope, exit_y)
        else:
            phase = math.pi * (x - 95.5) / 5.
            y = capture_y + 2.5 * slope * (phase + math.sin(phase)) / math.pi
            psi = math.atan(.5 * slope * (1. + math.cos(phase)))
        ego.update(y=y, yaw=math.degrees(psi))
        obs["ego"].update(lateral_offset_m=y, relative_heading_rad=psi, yaw_rad=math.radians(yaw0) + psi,
                          lane_width_m=8., left_boundary_m=-4., right_boundary_m=4.)
        snap["actors"].append(crossing.copy())
        for actor in snap["actors"]:
            x, y = actor["x"], actor["y"]
            actor.update(x=c * x - s * y, y=s * x + c * y, yaw=actor["yaw"] + yaw0)

    ego, _, other = run["snapshots"][capture]["actors"]
    channel, track = _r7_matrix_track(ego, other)
    delivery = capture + lag if channel == "visible_front_tracks" else capture
    run["decisions"][delivery]["observation"][channel].append(track)
    _refresh_ipc(run["decisions"])
    boxes = audit._boxes(run)
    assert audit._front_margin(boxes, 0, [b[0] for b in boxes["ego"]]) > 0.
    assert trace.weak_stop == pytest.approx(74.955903, abs=1.e-6)
    stop = trace.terminal
    margin = audit._projected_margin(boxes, 103, run["decisions"][103]["observation"]["ego"],
                                     stop.weak, stop.weak_swept)
    assert margin == pytest.approx(expected_margin, abs=1.e-6)
    return run, follower, trace


def _d11_crossing(lag, yaw0, offset=.05):
    crossing = dict(actor_id=3, x=129.23, y=2.30 + offset, yaw=-90.,
                    box_offset=[offset, 0., 0.], extent=[1.32, .75, .8])
    return _r7_crossing_case(lag, yaw0, crossing, capture_y=0., heading=0., exit_y=-.2)


def _d12_crossing(lag, yaw0):
    crossing = dict(actor_id=3, x=129.27573124, y=-.35, yaw=-87.994648,
                    box_offset=[0., 0., 0.], extent=[1.32, .75, .8])
    return _r7_crossing_case(lag, yaw0, crossing, capture_y=-.4508, heading=.035, exit_y=2.3)


@pytest.mark.parametrize("lag", [2, 3])
@pytest.mark.parametrize("yaw0", [0., 37.])
def test_r7_crossing_offset_uses_measured_lateral_center(lag, yaw0):
    run, follower, trace = _d11_crossing(lag, yaw0)
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93, abs=1.e-9)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"
    assert _r4_rejected_candidate(run, follower, trace).status == "ADVERSE_BRAKE_VETO"


@pytest.mark.parametrize("lag", [2, 3])
@pytest.mark.parametrize("yaw0", [0., 37.])
def test_r7_crossing_capture_heading_uses_corridor_near_face(lag, yaw0):
    run, follower, trace = _d12_crossing(lag, yaw0)
    assert 74.929999 <= _r4_stop_limit(run, trace) <= 74.930001
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"
    assert _r4_rejected_candidate(run, follower, trace).status == "ADVERSE_BRAKE_VETO"


def test_r7_rotated_side_track_matches_actor_origin_and_box_center_independently():
    crossing = dict(actor_id=3, x=129.23, y=2.50, yaw=-90., box_offset=[.20, 0., 0.], extent=[1.32, .75, .8])
    run, _, trace = _r7_crossing_case(3, 37., crossing, capture_y=0., heading=0., exit_y=-.2, capture=260)
    # The actor is now beside the incumbent, behind its origin. Both projections
    # have zero gap, but their laterals differ by more than the match tolerance.
    track = run["decisions"][260]["observation"]["visible_side_tracks"][0]
    assert track["gap_m"] == 0. and track["lateral_m"] == pytest.approx(2.70)
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93, abs=1.e-9)
    track["lateral_m"] = 2.50
    _refresh_ipc(run["decisions"])
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93, abs=1.e-9)


@pytest.mark.parametrize("lag", [2, 3])
@pytest.mark.parametrize("velocity", [True, False], ids=["measured", "synthetic"])
@pytest.mark.parametrize("case", ["D11-zero", "D11-offset", "D12"])
def test_r8_first_stationary_capture_after_braking(lag, velocity, case):
    if case == "D12":
        run, follower, trace = _d12_crossing(lag, 0.)
    else:
        run, follower, trace = _d11_crossing(lag, 0., offset=0. if case == "D11-zero" else .05)
    # Cruise until half a second before the sole capture, then brake to rest
    # along the vehicle's own heading. The observed pose at k stays unchanged.
    k = 191
    for i, snap in enumerate(run["snapshots"]):
        actor = snap["actors"][-1]
        yaw = math.radians(actor["yaw"])
        remaining = max(0., (k - i) * audit.DT)
        braking = min(.5, remaining)
        speed = 4.1 * braking
        distance = speed * (remaining - .5 * braking)
        actor["x"] -= distance * math.cos(yaw)
        actor["y"] -= distance * math.sin(yaw)
        if velocity:
            actor.update(vx=speed * math.cos(yaw), vy=speed * math.sin(yaw))
    before, stopped, after = [snap["actors"][-1] for snap in run["snapshots"][k-1:k+2]]
    assert math.hypot(before["x"] - stopped["x"], before["y"] - stopped["y"]) == pytest.approx(.005125)
    assert stopped == after
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93, abs=1.e-8)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"
    assert _r4_rejected_candidate(run, follower, trace).front == pytest.approx(.024096875, abs=1.e-8)


@pytest.mark.parametrize("velocity", [True, False])
def test_r8_moving_crossing_cannot_supply_a_stationary_box(velocity):
    run, _, trace = _d11_crossing(2, 0.)
    # Keep the stationary IPC return to exercise association, not the track speed filter.
    for i, snap in enumerate(run["snapshots"]):
        actor = snap["actors"][-1]
        actor["y"] -= 2. * (i - 191) * audit.DT
        if velocity:
            actor.update(vx=0., vy=-2.)
    assert math.isinf(_r4_stop_limit(run, trace))


def test_r8_stationarity_uses_any_measured_velocity_component():
    run, _, trace = _d11_crossing(2, 0.)
    actor = run["snapshots"][191]["actors"][-1]
    actor["vz"] = 2.
    assert math.isinf(_r4_stop_limit(run, trace))
    actor["vz"] = 0.
    for i in (190, 192):
        run["snapshots"][i]["actors"][-1]["y"] += .01
    assert _r4_stop_limit(run, trace) == pytest.approx(74.93, abs=1.e-9)


def _r8_approach(run, yaw0, deviation, *, lane_turn=False):
    # y = x tan(deviation) (1 - x/L)^3 joins the straight at L with zero
    # slope and curvature. Either the ego or the lane itself follows the bend.
    yaw = math.radians(yaw0)
    slope = math.tan(deviation)
    for i, (snap, step) in enumerate(zip(run["snapshots"], run["decisions"])):
        x = .5 * i
        if x >= 20.:
            break
        u = x / 20.
        y = x * slope * (1. - u)**3
        psi = math.atan(slope * (1. - u)**2 * (1. - 4. * u))
        ego = snap["actors"][0]
        ego["x"] -= y * math.sin(yaw)
        ego["y"] += y * math.cos(yaw)
        ego["yaw"] += math.degrees(psi)
        step["observation"]["ego"].update(yaw_rad=yaw + psi, relative_heading_rad=0. if lane_turn else psi,
                                          lateral_offset_m=0. if lane_turn else y)
    _refresh_ipc(run["decisions"])


@pytest.mark.parametrize("lag", [2, 3])
@pytest.mark.parametrize("yaw0", [0., 37., -143.])
@pytest.mark.parametrize("deviation", [-.001, .001])
def test_r8_initial_heading_cannot_hide_terminal_overlap(lag, yaw0, deviation):
    side = -math.copysign(1., deviation)
    crossing = dict(actor_id=3, x=129.18, y=side * 2.35, yaw=-side * 90.,
                    box_offset=[.05, 0., 0.], extent=[1.32, .75, .8])
    run, follower, _ = _r7_crossing_case(lag, yaw0, crossing, capture_y=0., heading=0.,
                                         exit_y=-side * .2, expected_margin=-.02)
    _r8_approach(run, yaw0, deviation)
    trace = audit._plan_at(run, 103, 0).suffix
    headings, _, lane_yaw = audit._capture_geometry(run, run["decisions"])
    assert lane_yaw == pytest.approx(math.radians(yaw0), abs=1.e-12)
    assert all(abs(theta - deviation) < 1.e-12 for theta in headings[0])
    assert all(abs(theta) < 1.e-12 for theta in headings[103])
    boxes = audit._boxes(run)
    ego = run["decisions"][103]["observation"]["ego"]
    stop = trace.terminal
    assert audit._front_margin(boxes, 0, [b[0] for b in boxes["ego"]]) > 0.
    margin = audit._projected_margin(boxes, 103, ego, stop.weak, stop.weak_swept)
    assert margin == pytest.approx(-.02, abs=1.e-9)
    assert _r4_stop_limit(run, trace) == pytest.approx(74.88, abs=1.e-9)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"
    assert _r4_rejected_candidate(run, follower, trace).front == pytest.approx(-.02, abs=1.e-9)


def test_r8_verify_uses_issue_lane_after_pre_issue_turn():
    run, follower, trace = _d11_crossing(3, 37.)
    _r8_approach(run, 37., -.001, lane_turn=True)
    # Positive physical clearance means only the re-anchored stop reserve can veto.
    assert _r4_stop_limit(run, trace, anchor=103) == pytest.approx(74.93, abs=1.e-9)
    status, front, _ = _verify_terminal(run, follower, trace)
    assert front == pytest.approx(.024096875, abs=1.e-9)
    assert status == "ADVERSE_BRAKE_VETO"
    _r4_rejected_candidate(run, follower, trace)


def _r9_twins(lag, yaw0, turn, width=8., speed=9.981, offset=0.):
    # The last handoff tick is the first distinction. Keep the lane tape
    # through the weak stop so completion is the only disputed condition.
    runs = _twins(release=101, threat=103, rear_threat=103, speed=speed, lag=lag)
    ds = speed * audit.DT
    yaw = math.radians(yaw0)
    c, s = math.cos(yaw), math.sin(yaw)

    def heading(station):
        return turn * math.sin(math.pi * (station - 55.) / 20.)**2 if 55. < station < 75. else 0.

    for run in (runs["N"], runs["E"]):
        run.update(origin_m=14.5, reference_m=60.)
        x, y = run["origin_m"], offset
        van_x = 48.8 - (lag - 2) * ds  # Preserve the sightline at tick 103 for both delays.
        for i, (snap, step) in enumerate(zip(run["snapshots"], run["decisions"])):
            ego, van = snap["actors"]
            obs = step["observation"]
            van["x"] = run["origin_m"] + van_x
            dx = van_x - ds * max(0, i - lag)
            if dx < 3.5:
                obs["visible_front_tracks"].pop(0)
            else:
                obs["visible_front_tracks"][0]["gap_m"] = max(0., dx - 4.)

            # Follow a smooth bend, sampling the lane at the nearest 5 m waypoint.
            station = run["origin_m"] + i * ds
            angle = heading(station)
            lane = heading(5. * round(station / 5.))
            ego.update(x=x, y=y, yaw=math.degrees(angle), box_offset=[0., -offset, 0.])
            obs["ego"].update(relative_heading_rad=angle - lane, yaw_rad=yaw + angle,
                              lateral_offset_m=offset, ego_box_offset_y_m=-offset,
                              lane_width_m=width, left_boundary_m=-width / 2., right_boundary_m=width / 2.)
            for actor in snap["actors"]:
                ax, ay = actor["x"], actor["y"]
                actor.update(x=c * ax - s * ay, y=s * ax + c * ay, yaw=actor["yaw"] + yaw0)
            mid = heading(station + ds / 2.)
            x += ds * math.cos(mid)
            y += ds * math.sin(mid)
        _refresh_ipc(run["decisions"])
    return runs


def _r9_matrix_position(run, yaw0, stations, steers):
    """Integrate actor-origin chords in world coordinates, independently of Sweep."""
    from types import SimpleNamespace
    from hegel_contingency.overlay_screen import _scripts

    ego = run["snapshots"][103]["actors"][0]
    x, y, yaw = ego["x"], ego["y"], math.radians(ego["yaw"])
    for a, b, steer in zip(stations, stations[1:], steers):
        ds = b - a
        half = .5 * ds * math.tan(.65 * steer) / 2.8
        chord = ds * math.sin(half) / half if half else ds
        x += chord * math.cos(yaw + half)
        y += chord * math.sin(yaw + half)
        yaw += 2. * half
    route = SimpleNamespace(location=SimpleNamespace(x=0., y=0.), rotation=SimpleNamespace(yaw=yaw0))
    return _scripts().matrix.fixtures.project(route, SimpleNamespace(x=x, y=y))[0]


@pytest.mark.parametrize("lag", [2, 3])
@pytest.mark.parametrize("yaw0", [0., 37.])
@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("turn,width,speed,old,actual,gain", [
    (.020, 8., 9.981, 116.004368, 115.994747, .060548505634),
    (.008, 3.5, 9.9803, 116.000741, 115.999201, .060558966193),
])
def test_r9_completion_rejects_short_route_endpoint(lag, yaw0, sign, turn, width, speed, old, actual, gain):
    runs = _r9_twins(lag, yaw0, sign * turn, width, speed)
    run, follower = runs["N"], audit._follower(runs["R"])
    boxes = audit._boxes(run)
    trace = audit._plan_at(run, 103, 0).suffix
    mixed = run["origin_m"] + boxes["ego"][103][0] - boxes["ego"][0][0] + trace.strong_swept.progress
    endpoint = _r9_matrix_position(run, yaw0, trace.strong, trace.steers)
    assert mixed == pytest.approx(old, abs=5.e-7)
    assert endpoint == pytest.approx(actual, abs=5.e-7)
    assert endpoint < 56. + run["reference_m"] == 116. <= mixed
    status, front, rear = _verify_terminal(run, follower, trace)
    assert min(front, rear) > 0. and status == audit.INFEASIBLE

    base = _run(speed=13.)
    b, motion = map(tree_telemetry.reference_motion, (base, run))
    trial = audit._candidate(run, boxes, follower, b, motion, 103, trace)
    incumbent = audit.Estimate(*audit._scores(b, motion, 13.), front, rear)
    assert incumbent.legacy - trial.legacy == pytest.approx(gain, abs=1.e-12)
    assert trial.status == audit.INFEASIBLE
    winner, increments = audit._decomposition(incumbent, {103: trial}, audit.scan_clearance(run["decisions"]), set())
    assert winner is incumbent and sum(increments.values()) == 0.
    row = audit.audit_root(base, runs)
    assert row["frozen_online_causal_policy_tick"] == row["oracle_distinction_tick"] == 103
    assert row["frozen_online_causal_policy_status"] == row["recovery_status"] == audit.INFEASIBLE
    assert row["maximum_recoverable_cost"] == row["best_found_admissible_oracle"] == 0.
    assert audit._summary([row])["gate_verdict"] == "BOUNDED_SEARCH_INCONCLUSIVE"


def test_r9_straight_completion_retains_credit():
    runs = _r9_twins(2, 0., 0.)
    run = runs["N"]
    trace = audit._plan_at(run, 103, 0).suffix
    assert _r9_matrix_position(run, 0., trace.strong, trace.steers) == pytest.approx(116.0053, abs=1.e-9)
    assert _verify_terminal(run, audit._follower(runs["R"]), trace)[0] == audit.ADMISSIBLE
    row = audit.audit_root(_run(speed=13.), runs)
    assert row["maximum_recoverable_cost"] == pytest.approx(.060548505634, abs=1.e-12)
    assert audit._summary([row])["gate_verdict"] == "PASS_TO_BOUNDED_MECHANISM"


@pytest.mark.parametrize("yaw0", [0., 37., -143.])
@pytest.mark.parametrize("turn", [-.020, .020])
@pytest.mark.parametrize("steer", [-.04, .04])
def test_r9_steered_offset_completion_matches_matrix_projection(yaw0, turn, steer):
    runs = _r9_twins(2, yaw0, turn, offset=.15)
    run, follower = runs["N"], audit._follower(runs["R"])
    run["decisions"][102]["receipt"]["u_selected"]["steer"] = steer
    trace = audit._plan_at(run, 103, 1).suffix
    endpoint = _r9_matrix_position(run, yaw0, trace.strong, trace.steers)
    assert endpoint > 56. + run["reference_m"]
    assert _verify_terminal(run, follower, trace)[0] == audit.ADMISSIBLE
    # Bracket the independent endpoint tightly enough to detect either sign
    # error, a missing lateral term, or credit for only one finishing plant.
    run["reference_m"] = endpoint - 56. - 1.e-7
    assert _verify_terminal(run, follower, trace)[0] == audit.ADMISSIBLE
    for sweep in (trace.strong_swept, trace.swept):
        assert sweep.lateral_delta * steer > 0.
        sweep.progress -= 1.e-6
        assert _verify_terminal(run, follower, trace)[0] == audit.INFEASIBLE
        sweep.progress += 1.e-6


def _r9_rotating_offset(offset):
    run, follower, _ = _terminal_case()
    for snap, step in zip(run["snapshots"], run["decisions"]):
        snap["actors"][0]["box_offset"][1] = offset
        step["observation"]["ego"]["ego_box_offset_y_m"] = offset
    _r8_approach(run, 0., .020)
    return run, follower, audit._plan_at(run, 103, 0).suffix


@pytest.mark.parametrize("offset,finish,expected", [
    (.2, 101.627, audit.INFEASIBLE), (-.2, 101.623, audit.ADMISSIBLE),
])
def test_r9_rotating_box_cannot_move_the_finish(offset, finish, expected):
    run, follower, trace = _r9_rotating_offset(offset)
    run["reference_m"] = finish - 56.
    boxes = audit._boxes(run)["ego"]
    mixed = boxes[103][0] - boxes[0][0] + trace.strong_swept.progress
    endpoint = _r9_matrix_position(run, 0., trace.strong, trace.steers)
    assert endpoint == pytest.approx(101.625, abs=1.e-9)
    assert (mixed >= finish) != (endpoint >= finish)
    assert _verify_terminal(run, follower, trace)[0] == expected


def test_r9_rotating_box_cannot_move_the_red_light_reserve():
    run, follower, trace = _r9_rotating_offset(-.2)
    limit = trace.weak_stop - .002
    run["decisions"][0]["observation"]["ego"]["red_light_stop_dist_m"] = 51.5 + limit + 2.
    _refresh_ipc(run["decisions"])
    assert _r4_stop_limit(run, trace) == pytest.approx(limit, abs=1.e-9)
    assert _verify_terminal(run, follower, trace)[0] == "ADVERSE_BRAKE_VETO"
