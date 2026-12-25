"""Offline Sprint A regressions for paired admission and CARLA instrumentation."""
from dataclasses import replace
from itertools import islice
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from hegel_contingency import tree_promotion as promotion, tree_telemetry as telemetry
from hegel_contingency.contact_adjudication import extract_contact_profile
from test_dev_criticality_v1 import dev, evaluator, excluded, matrix, observation, small, synthetic_rows
from test_v4_1_orchestration_repairs import _f10_trial

loop = evaluator.loop
fixtures = matrix.fixtures


def _outcomes(*failures):
    return [promotion.DevEpisodeOutcome(r, "root", r, r not in failures) for r in evaluator.REGIMES]


def test_emergency_loss_vetoes_all_three_gates_despite_native_win():
    base, emg, trial = _outcomes("E", "E_R"), _outcomes("E"), _outcomes("E_R")
    for gate in (promotion.evaluate_t0_qualification, promotion.evaluate_dev_promotion,
                 promotion.evaluate_search_advancement):
        args = (trial, base) if gate is promotion.evaluate_t0_qualification else (base, trial, base)
        entry = gate(*args, b5_rescue_ids=(), b0_emg_outcomes=iter(emg), support_ok=True, panel_complete=True)
        assert entry.vs_b0.wins == {"E"} and not entry.vs_b0.protected_harms
        assert entry.vs_b0_emg.protected_harms == {"E_R"}
        assert entry.status == promotion.PromotionStatus.REJECTED
        assert entry.failed_gates == ("b0_emg_protected_harm",)


@pytest.mark.parametrize("gate", [promotion.evaluate_t0_qualification, promotion.evaluate_dev_promotion])
def test_emergency_reference_optional_required_and_unverified(gate):
    base, trial = _outcomes("E"), _outcomes()
    args = (trial, base) if gate is promotion.evaluate_t0_qualification else (base, trial, base)
    options = dict(b5_rescue_ids=(), support_ok=True, panel_complete=True)
    assert not gate(*args, **options).failed_gates
    missing = gate(*args, require_b0_emg=True, **options)
    assert missing.status == promotion.PromotionStatus.REJECTED
    assert "missing_emergency_reference" in missing.failed_gates
    assert not gate(*args, require_b0_emg=True, b0_emg_outcomes=base, **options).failed_gates
    unverified = [*base[:-1], replace(base[-1], verified=False)]
    result = gate(*args, b0_emg_outcomes=iter(unverified), **options)
    assert not result.panel_complete and result.status == promotion.PromotionStatus.REJECTED
    assert set(result.failed_gates) == {"unverified_emergency_pair", "incomplete_panel"}
    with pytest.raises(ValueError, match="paired"):
        gate(*args, b0_emg_outcomes=base[:-1], **options)


def _motion(speed, brake=0., steer=0.):
    tick = dict(observation=dict(ego=dict(speed_mps=speed, accel_mps2=0.)),
                receipt=dict(u_applied=dict(brake=brake, steer=steer)))
    return telemetry.reference_motion(dict(decisions=[tick] * 157, prehistory_s=3.5, completed=True))


@pytest.mark.parametrize("speed", [13., 15., 16.])
def test_legacy_burden_profile_parity_and_default(speed):
    base, trial = dict(motion=_motion(speed)), _motion(speed - 1., .1, -.2)
    roots = {"0": dict(criticality_profile=dict(ego_speed_mps=speed))}
    panels = {("0", "N", "exogenous"): {"B0": base, "trial": dict(motion=trial)}}
    legacy, _ = evaluator._burdens(roots, panels, "trial", "N")
    assert legacy == loop._burden(base, trial, v_ref=speed) == pytest.approx(1 / speed + 70 * .3 / 157)
    assert loop._burden(base, trial) == pytest.approx(1 / 13 + 70 * .3 / 157)
    assert telemetry.compute_legacy_profile_burden([(0., speed)], [(0., speed - 1.)],
                                                    v_ref=speed, horizon_ticks=1) == pytest.approx(1 / speed)


@pytest.mark.parametrize("speed", [0., -1., float("nan"), float("inf"), True])
def test_invalid_profile_speed_rejected(speed):
    with pytest.raises(ValueError, match="positive finite"):
        loop._burden(dict(motion=[]), [], v_ref=speed)


def _episode():
    args = NS(worker_python="unused", prehistory_s=3.5, tm_port=8000, follower_cohort="nonresponsive")
    run = matrix._new_run(args, dict(root_id=20), "20/E_R", "E_R", {}, {}, "manifest")
    assert run["scene_contacts"] == []
    lane = NS(transform=Mock(location=NS(z=6.)))
    api = NS(Location=NS, Transform=Mock(), VehicleControl=NS)
    harness = NS(world=Mock(), api=api, args=args, path=[lane] * 26, sign=1)
    e = fixtures.Episode(harness, run)
    e.apply_controls = Mock()
    e.world.try_spawn_actor.side_effect = [Mock(id=1), Mock(id=2), Mock(id=3)]
    e.world.spawn_actor.side_effect = [Mock(), Mock()]
    e.spawn("ego", fixtures.SEDAN, 0.)
    e.spawn("pedestrian", fixtures.PERSON, 35.)
    e.log.drain = Mock()
    return e


def test_rear_sensor_preserves_raw_counts_and_keeps_ego_pairs_separate():
    e = _episode()
    e.run["timeline"] = dict(observation_start_frame=136)
    rear = e.spawn("rear", fixtures.SEDAN, -22.)
    sensor, log = e.scene_sensors["rear"], e.scene_logs["rear"]
    assert e.world.spawn_actor.call_args.kwargs["attach_to"] is rear
    sensor.listen.assert_called_once_with(log)
    assert log.run_id == "20/E_R:rear"
    log.drain = Mock()

    def hit(actor, other, frame):
        return NS(actor=actor, other_actor=other, frame=frame, timestamp=frame * .05,
                  normal_impulse=NS(x=1., y=2., z=3.))

    for frame in (136, 136, 137):
        log(hit(rear, e.actors["pedestrian"], frame))
    log(hit(rear, e.ego, 137))
    e.log(hit(e.ego, rear, 137))
    e.close()
    log.drain.assert_called_once()
    sensor.stop.assert_called_once()
    sensor.destroy.assert_called_once()
    assert e.run["collisions"] == e.log.snapshot() and len(e.run["collisions"]) == 1
    contacts = e.run["scene_contacts"]
    assert [(c["frame"], c["other_role"], c["raw_event_count"]) for c in contacts] == [
        (136, "pedestrian", 2), (137, "pedestrian", 1), (137, "ego", 1)]
    assert contacts[0] == dict(log.snapshot()[0], actor_role="rear", other_role="pedestrian", raw_event_count=2)
    assert len(log.snapshot()) == 4


def test_rear_sensor_cleanup_continues_after_failure():
    e = _episode()
    rear = e.spawn("rear", fixtures.SEDAN, -22.)
    e.scene_logs["rear"].drain = Mock(side_effect=RuntimeError("drain failed"))
    with pytest.raises(AssertionError, match="drain failed"):
        e.close()
    e.scene_sensors["rear"].stop.assert_called_once()
    e.scene_sensors["rear"].destroy.assert_called_once()
    rear.destroy.assert_called_once()


def test_rear_spawn_without_sensor_api():
    e = _episode()
    del e.world.spawn_actor
    e.spawn("rear", fixtures.SEDAN, -22.)
    e.close()
    assert not e.scene_sensors and not e.scene_logs and e.run["scene_contacts"] == []


def test_root_20_rear_pedestrian_impact_restores_geometric_completion(monkeypatch):
    root = dict(mechanism="occ_ped_dart", criticality_stratum="S2", criticality_profile=dev.STRATA["S2"],
                prehistory_s=3.5)
    van, ped, rear = NS(id=2), NS(id=3), NS(id=4, speed=17.)
    run = dict(origin_m=0., actors=dict(ego=1, pedestrian=3, rear=4), collisions=[], prior_sha256=None,
               rays=[dict(frame=0, actor_id=3, hits=[dict(van_hit=True)])])
    e = NS(run=run, ego=object(), actors={"rear": rear}, frame=0, path=[], sign=1, base_speed_limit_mps=16.,
           gap=lambda _: 23., position=lambda _: (e.frame * .8, 0.))
    e.observe = lambda: (observation(e.frame, 16.), {van.id, rear.id})

    def drive(step, target_velocities):
        e.frame += 1
        rear.speed = target_velocities[-1][1] - (.825 if e.frame == 136 else 0.)
        return dict(u_applied=dict(brake=0.))

    e.drive = drive
    monkeypatch.setattr(matrix, "_setup", lambda *_: (van, ped))
    monkeypatch.setattr(matrix, "_hazard", lambda *_: [])
    monkeypatch.setattr(matrix, "_lane_footprint", lambda *_: (0., True))
    monkeypatch.setattr(fixtures, "speed", lambda actor: actor.speed)
    metrics = matrix._rollout(e, root, "E_R", "exogenous", follower_cohort="nonresponsive")
    assert metrics["geometric_completed"] is True and metrics["completed"] is False
    assert not metrics["follower_tracking_ok"] and run["timeline"]["rear_brake_frame"] == 135
    matrix._finalize_rear_tracking(run, metrics, "E_R", e._rear_samples)
    assert not metrics["completed"]  # No impact evidence yet.
    run["scene_contacts"] = [dict(frame=136, actor_role="rear", other_role="pedestrian")]
    matrix._finalize_rear_tracking(run, metrics, "E_R", e._rear_samples)
    tl = run["timeline"]
    assert tl["tracking_cutoff_frame"] == tl["first_scene_collision_frame"] == 136
    assert "first_collision_frame" not in tl and "rear_collision_frame" not in tl
    assert tl["rear_speed_error_mps"] == tl["rear_prebrake_error_mps"] == 0.
    assert tl["rear_brake_frame"] is None and metrics["follower_tracking_ok"] and metrics["completed"]
    assert not run["collisions"] and not extract_contact_profile(run).all_roles
    assert matrix._adjudicate(run, metrics, {})


@pytest.mark.parametrize("ego,scene", [(136, 139), (140, 136)])
def test_earliest_cutoff_preserves_ego_clock_and_preimpact_faults(ego, scene):
    tl = dict(follower_cohort="continuous_gap_delayed", observation_start_frame=100, rear_response_delay_s=1.3,
              ego_brake_frame=None, rear_brake_frame=135)
    run = dict(timeline=tl, actors=dict(rear=4), collisions=[dict(frame=145, other_actor_id=4),
                                                            dict(frame=ego, other_actor_id=3)],
               scene_contacts=[dict(frame=112, actor_role="van"), dict(frame=scene, actor_role="rear")])
    samples = [(120, .02, True, .03, False), (135, .1, False, .3, True), (136, .9, True, .9, True)]
    for metrics in (dict(completed=False), dict(geometric_completed=False, completed=False)):
        matrix._finalize_rear_tracking(run, metrics, "E_R", samples)
        assert metrics["follower_tracking_ok"] and not metrics["completed"]
        assert tl["tracking_cutoff_frame"] == 136 and tl["rear_brake_frame"] == 134
        assert tl["first_collision_frame"] == ego and tl["first_scene_collision_frame"] == scene
        assert tl["rear_collision_frame"] == 145
        assert tl["rear_speed_error_mps"] == .1 and tl["rear_prebrake_error_mps"] == .03
    metrics = dict(geometric_completed=True, completed=True)
    samples[0] = (120, .8, True, .8, False)
    matrix._finalize_rear_tracking(run, metrics, "E_R", samples)
    assert not metrics["follower_tracking_ok"] and not metrics["completed"]


@pytest.mark.parametrize("role", ["ego", "pedestrian", "van"])
@pytest.mark.parametrize("assertion", [False, True])
def test_floor_drop_retries_even_when_settle_asserts(role, assertion):
    actors = {name: Mock() for name in ("ego", "pedestrian", "van")}
    for name, actor in actors.items():
        actor.get_location.return_value.z = 3.99 if name == role else 6.
    e = NS(run={}, ego=actors["ego"], actors=actors, ego_spawn_transform=NS(location=NS(z=6.25)),
           spawn=Mock(), settle=Mock(side_effect=AssertionError("ego failed to settle") if assertion else None))
    with pytest.raises(matrix._PhysXT0Mismatch, match="actor dropped through largemap floor during settle"):
        matrix._setup(e, dict(mechanism="occ_ped_dart", adjacent_m=3.5, emergence_m=3.5), False)


def test_settle_assertion_preserved_on_grade_and_at_floor_tolerance():
    original = AssertionError("ego failed to settle")
    e = NS(run={}, ego=Mock(), actors=dict(lead=Mock()), ego_spawn_transform=NS(location=NS(z=6.25)),
           spawn_road_z={"lead": 3.}, spawn=Mock(), settle=Mock(side_effect=original))
    e.ego.get_location.return_value.z = 4.
    e.actors["lead"].get_location.return_value.z = 3.
    with pytest.raises(AssertionError) as caught:
        matrix._setup(e, dict(mechanism="lead_hard_brake", adjacent_m=3.5), False)
    assert caught.value is original


def test_r2_outcome_reversal_without_reference_contact_is_never_a_rescue():
    clean = extract_contact_profile(dict(actors={}, collisions=[], timeline=dict(observation_start_frame=0)))
    ref = dict(family_uid="f", safe=False, rescue_eligible=False, contact_profile=clean)
    panel = dict(B0=ref, B0_emg=ref, trial=dict(safe=True, contact_profile=clean))
    comparison = evaluator._comparison({("0", "E", "exogenous"): panel}, "trial", "B0_emg")
    assert comparison["wins"] == comparison["r2_outcome_reversals"] == 1
    assert comparison["r2_outcome_reversal_ids"] == ["0/E/exogenous"]
    assert comparison["r2_rescues"] == comparison["r2_families"] == 0
    assert comparison["r2_episode_ids"] == []


def test_r2_rescues_require_eligibility_contact_no_regression_and_reference_divergence():
    hit = extract_contact_profile(dict(actors=dict(pedestrian=2), timeline=dict(observation_start_frame=0),
                                       collisions=[dict(frame=5, other_actor_id=2)]))
    clean = extract_contact_profile(dict(actors={}, collisions=[], timeline=dict(observation_start_frame=0)))
    panels = {}
    for i, regime in enumerate(("E", "E_R", "E", "E_R", "E", "E", "E_R", "N")):
        ref = dict(family_uid=str(i // 2), safe=False, rescue_eligible=i != 2,
                   contact_profile=clean if i == 3 else hit)
        trial = dict(safe=True, contact_profile=clean, diverged_vs_ref={"B0": True, "B0_emg": True})
        if i == 4:
            trial["diverged_vs_ref"] = {"B0": True, "B0_emg": False}
        elif i == 5:
            trial["diverged_vs_ref"] = {}
        elif i == 6:
            trial["contact_profile"] = extract_contact_profile(
                dict(actors=dict(rear=3), timeline=dict(observation_start_frame=0),
                     collisions=[dict(frame=4, other_actor_id=3)]))
        panels[str(i), regime, "exogenous"] = dict(B0=ref, B0_emg=ref, trial=trial)
    result = evaluator._comparison(panels, "trial", "B0_emg")
    assert result["wins"] == 8 and result["r2_outcome_reversals"] == 7
    assert result["r2_outcome_reversal_families"] == 4
    assert result["r2_outcome_reversal_ids"] == sorted("/".join(k) for k in panels if k[1] != "N")
    assert result["r2_rescues"] == 2 and result["r2_families"] == 1
    assert result["r2_episode_ids"] == ["0/E/exogenous", "1/E_R/exogenous"]
    assert result["r2_by_regime"] == {"E": 1, "E_R": 1} and result["H_full"] == 1
    assert evaluator._comparison(panels, "trial", "B0")["r2_rescues"] == 3


def test_settle_count_preserves_contact_profile_trajectory_and_criticality(tmp_path, small, monkeypatch):
    manifest = tmp_path / "manifest.json"
    dev.save_manifest_criticality_v1(manifest, small)
    rows = [row for arm in ("B0", "B5", "B0_emg") for row in islice(synthetic_rows(small, arm), 4)]
    monkeypatch.setattr(matrix, "iter_jsonl", lambda path: iter(rows))

    def evaluate():
        return evaluator.evaluate(manifest, b0_b5_emg_shards=["combined"], exclude_roots="1-11")

    baseline = evaluate()
    for row in rows:
        run = row["run"]
        before = extract_contact_profile(run)
        run["timeline"]["settle_ground_contacts_cleared"] = 2
        assert extract_contact_profile(run) == before
        loop._verify_trajectory(row["root"], run, row["metrics"], "dev_criticality")
    assert evaluate() == baseline


def test_scene_contact_reports_and_legacy_shards(tmp_path, small, monkeypatch):
    manifest = tmp_path / "manifest.json"
    dev.save_manifest_criticality_v1(manifest, small)
    rows = [row for arm in ("B0", "B5", "B0_emg") for row in islice(synthetic_rows(small, arm), 4)]
    rear_hit = dict(frame=146, actor_role="rear", other_role="pedestrian")
    for row in rows:
        if row["arm"] == "B5" and row["regime"] in ("R", "E_R"):
            sc = row["run"]["scene_contacts"] = [dict(rear_hit, other_role="ego")]
            if row["regime"] == "E_R":
                sc.append(rear_hit)
    monkeypatch.setattr(matrix, "iter_jsonl", lambda path: iter(rows))
    report, markdown = tmp_path / "report.json", tmp_path / "report.md"
    assert evaluator.main(["--manifest-criticality-v1", str(manifest), "--b0-b5-emg-shards", "combined",
                           "--exclude-roots", "1-11", "--strict-no-f10",
                           "--out-json", str(report), "--out-md", str(markdown)]) == 0
    data = json.loads(report.read_text())
    for summary in (data["overall"], data["strata"]["S0"]):
        arms = summary["arms"]
        assert arms["B0"]["scene_contacts"] == dict(episodes=0, non_ego_episodes=0, total_events=0, episode_ids=[])
        assert arms["B5"]["scene_contacts"] == dict(episodes=2, non_ego_episodes=1, total_events=3,
                                                   episode_ids=["0/E_R/exogenous", "0/R/exogenous"])
        assert arms["B5"]["safety"]["E_R"]["safe"] == 1
    assert "Scene contacts (episodes)" in markdown.read_text()
    assert "| B5 | 2 | 1 | 3 | 0/E_R/exogenous, 0/R/exogenous |" in markdown.read_text()


def test_per_reference_divergence_and_strict_f10_cli(tmp_path, small, monkeypatch):
    panel = dict(B0=_f10_trial(None), B0_emg=_f10_trial(), candidate=_f10_trial(drift=146))
    with pytest.raises(ValueError, match="uncoupled B0_emg"):
        evaluator._couple_panel({("0", "E_R", "exogenous"): panel})
    audit = evaluator._couple_panel({("0", "E_R", "exogenous"): panel}, allow_diagnostic_f10=True)
    assert len(audit) == 1 and audit[0]["raw_failure_tick"] == 146
    assert panel["candidate"]["diverged_vs_ref"] == {"B0": True, "B0_emg": False}
    manifest = tmp_path / "manifest.json"
    dev.save_manifest_criticality_v1(manifest, small)
    monkeypatch.setattr(evaluator, "_load_groups", lambda *args: ({}, {}, {}, audit))
    assert evaluator.evaluate(manifest, b0_b5_emg_shards=["combined"])["post_emergency_physx_drift"] == audit
    with pytest.raises(ValueError, match="F10"):
        evaluator.main(["--manifest-criticality-v1", str(manifest), "--b0-b5-emg-shards", "combined",
                        "--strict-no-f10"])


def _tick(immediate, overlap=6000, **overrides):
    receipt = dict(history_ready=True, bound=True, route_status="PASS", phase="BASE", j_base=0.,
                   leaf_support_state="ACTIVE", library_complete=True, j_imm_full=immediate, w_wait_full=1.,
                   snapshot=dict(overlap_bp=overlap, edge_proximity_bp=9300))
    return dict(receipt=dict(receipt, **overrides))


def test_causal_anchor_stops_before_suffix_and_preserves_discover_diagnostic():
    left, right = [_tick(.8), _tick(.8)], [_tick(.8), _tick(1.2)]
    assert loop.choose_anchor_v2(left) == 0 and loop.choose_anchor_v2(right) == 1
    assert loop.choose_anchor_causal(left) == loop.choose_anchor_causal(right) == 0
    assert loop.choose_anchor_causal([_tick(.8), None]) == 0  # Any read of the next tick fails.


def test_causal_anchor_requires_active_complete_entry_and_respects_tolerance():
    prefix = [_tick(1.2, library_complete=False), _tick(1.2, leaf_support_state="GRAY"),
              _tick(1.2), _tick(1. + 1e-9, 6001), _tick(None, 6001), _tick(2., 6001, w_wait_full=None)]
    del prefix[2]["receipt"]["library_complete"]
    assert loop.choose_anchor_causal(prefix) is None
    assert loop.choose_anchor_causal([*prefix, _tick(1. + 2e-9, 6001), None]) == len(prefix)
    assert loop.choose_anchor_causal([*prefix, _tick(None, w_wait_full=None), None]) == len(prefix)
