"""Turn-4 calibration, physical execution, Discover and engineering screen regressions."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts" / "hegel_contingency")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import evaluate_v4_engineering_screen as screen
import run_carla_dev12_matrix as matrix
import run_v4_online_hegel_loop as loop
from hegel_contingency import contingency_arms as arms, continuation_bank as bank, lattice as lat
from hegel_contingency import tree_guard as tg, tree_promotion as promotion, tree_revision as revision
from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer
from hegel_contingency.contracts import Command, Observation, Packet
from hegel_contingency.guard import SupportSample, fit_regularized_support
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.receipts import CommandReceipt, TickReceipt, canonical_digest
from hegel_contingency.seal import PARTS, PolicySeal
from hegel_contingency.track_s import TrackSConfig, TrackSObservation
from hegel_contingency.tree_compile import compile_tree
from hegel_contingency.tree_guard import LeafGuardSample, fit_leaf_guards
from hegel_contingency.tree_promotion import DevEpisodeOutcome, compute_admitted_aulc, evaluate_t0_qualification
from hegel_contingency.tree_schema import EMPTY_TREE, parse


def _turn4_router(tree, support):
    executor = SimpleNamespace(tree=SimpleNamespace(compiled=tree), tree_sha256=tree.tree_sha256,
                               compiled_bytecode_digest=tree.compiled_bytecode_digest)
    return matrix._TreeRouter(executor, json.loads(json.dumps(support)), None, None)


def test_G01_calibrated_runtime_radii_and_legacy_fallback():
    compiled = compile_tree(EMPTY_TREE)
    leaf = dict(status="ACTIVE_ELIGIBLE", eligible=True, n_families=4, n_independent_roots=4,
                n_towns=2, n_distinct_towns=2, category=["tree"], dimensions=["overlap_bp"],
                center=[0], shrinkage=.2, covariance=[[100.]])
    doc = dict(tree_sha256=compiled.tree_sha256, compiled_bytecode_digest=compiled.compiled_bytecode_digest,
               leaves={"": leaf})

    def guard():
        return _turn4_router(compiled, doc).guards[""]

    assert (guard().enter, guard().exit) == (.7, .9)
    leaf.update(calibration_version="family-oof-anchor/1")
    with pytest.raises(ValueError):
        guard()
    leaf.update(enter_radius=2.)
    with pytest.raises(ValueError):
        guard()
    for exit_radius in (0., 1., float("nan"), float("inf"), "2"):
        leaf.update(exit_radius=exit_radius)
        with pytest.raises(ValueError):
            guard()
    leaf.update(exit_radius=2.)
    calibrated = guard()
    assert calibrated.enter == calibrated.exit == 1.
    assert calibrated.assess(("tree",), {"overlap_bp": 20})[0] == "ACTIVE"
    leaf.update(exit_radius=4.)
    calibrated = guard()
    point = {"overlap_bp": 30}
    assert calibrated.assess(("tree",), point)[0] == "GRAY"
    assert calibrated.assess(("tree",), point, "root")[0] == "ACTIVE"


def test_G02_four_family_lofo_geometry_disjointness_and_provenance(monkeypatch):
    compiled = compile_tree(EMPTY_TREE)
    rows = [tg.LeafGuardSample(str(i), ("tree",), "", (i * 2., 0.), chr(97 + i % 4)) for i in range(6)]
    towns = {r.root_id: str(i % 2) for i, r in enumerate(rows)}
    assert not tg.fit_leaf_guards(rows[:3], compiled=compiled, training_roots=towns,
                                  root_to_town=towns, min_roots=1)[""].eligible
    assert tg.fit_leaf_geometry(rows[:2], leaf_id="", training_roots=towns).independent_roots == 2
    options = dict(compiled=compiled, leaf_id="", training_roots=towns)
    with pytest.raises(ValueError):
        tg.crossfit_leaf_radii(rows[:3], **options)

    folds, expected = [], []
    fit = tg.fit_leaf_geometry

    def audit(samples, **kwargs):
        fit_families = sorted({r.family_uid for r in samples})
        val, = set("abcd").difference(fit_families)
        held = [r for r in rows if r.family_uid == val]
        assert set(kwargs["training_roots"]).isdisjoint(r.root_id for r in held)
        folds.append((val, fit_families))
        region = fit(samples, **kwargs)
        assert region.independent_roots == 3
        expected.append(np.mean([np.linalg.norm(np.asarray(region.whitener) @
                                               (np.array(r.point) - region.center)) for r in held]))
        return region

    monkeypatch.setattr(tg, "fit_leaf_geometry", audit)
    result = tg.crossfit_leaf_radii(reversed(rows), **options)
    assert [val for val, _ in folds] == list("abcd")
    assert result["fold_manifest_sha256"] == canonical_digest(folds)
    assert result["anchor_manifest_sha256"] == canonical_digest(
        sorted((r.family_uid, r.root_id, r.point) for r in rows))
    assert result["oof_family_scores"] == pytest.approx(expected)
    assert (result["enter_radius"], result["exit_radius"]) == pytest.approx(
        np.quantile(expected, [.7, .9]))
    assert tg.crossfit_leaf_radii(rows, **options) == result


def test_G03_anchor_covariance_uses_within_family_spread_at_equal_family_mass():
    samples = [SupportSample("a", ("tree",), "leaf", (x, x * 2)) for x in (-2., 2.)] * 20
    samples.append(SupportSample("b", ("tree",), "leaf", (4., 8.)))
    options = dict(training_roots={"a", "b"}, min_independent_roots=2, shrinkage=.25)
    legacy, = fit_regularized_support(samples, **options)
    region, = fit_regularized_support(samples, **options, covariance_mode="anchor", measurement_floor=(2., 3.))
    assert legacy.center == region.center == (2., 4.)
    # Between-family population variance is 4, within-family contributes (4 + 0)/2.
    np.testing.assert_allclose(region.covariance, [[8.000001, 9.], [9., 27.000001]])
    np.testing.assert_allclose(legacy.covariance, [[8.000001, 12.], [12., 32.000001]])
    for floor in ((1.,), (-1., 2.), (0., float("inf")), (0., float("nan"))):
        with pytest.raises(ValueError):
            fit_regularized_support(samples, **options, measurement_floor=floor)
    with pytest.raises(ValueError):
        fit_regularized_support(samples, **options, covariance_mode="unsupported")


def test_G04_eligible_anchors_include_first_divergence_ignore_gear_and_outcomes():
    base = dict(throttle=0., brake=0., steer=0., gear=0, hand_brake=False, reverse=False)
    applied = dict(base, gear=1, steer=5e-10)
    ticks = []
    for i in range(11):
        receipt = dict(u_applied=applied, u_base=base, history_ready=True, bound=True, route_status="PASS",
                       snapshot=dict(overlap_bp=i, edge_proximity_bp=0), j_base=0.,
                       emergency_active=False, phase="BASE", node_path="")
        ticks.append(dict(receipt=receipt))
    ticks[1]["receipt"].update(history_ready=False)
    ticks[2]["receipt"].update(route_status="UNKNOWN")
    ticks[3]["receipt"].update(snapshot={})
    ticks[4]["receipt"].update(j_base=None)
    ticks[5]["receipt"].update(emergency_active=True, phase="RECOVERING")
    ticks[7]["receipt"].update(route_status="REQUEST")
    for key in ("throttle", "brake", "steer", "hand_brake", "reverse"):
        ticks[8]["receipt"]["u_applied"] = dict(applied, **{key: True if type(base[key]) is bool else .2})
        for safe in (True, False):
            row = dict(root_id=7, root=dict(family_uid="family"), safe=safe, run=dict(decisions=ticks))
            samples = list(loop._sample_rows(row))
            assert [s.point[0] for s in samples] == [0, 7, 8]
            assert all(s.family_uid == "family" and s.root_id == "7" for s in samples)


def test_G05_online_anchor_floor_and_ood_rejection():
    rows = [LeafGuardSample(str(i), ("tree",), "", (500 * i + x, 0), str(i))
            for i in range(4) for x in (0, 500)]
    towns = {r.root_id: str(int(r.root_id) % 2) for r in rows}
    support = loop._fit_support(EMPTY_TREE, rows, towns, "v2")
    leaf = support["leaves"][""]
    assert leaf["calibration_version"] == "family-oof-anchor/1"
    assert leaf["geometry_version"] == "anchor-covariance/1"
    assert tuple(leaf["measurement_floor"]) == (62500., 62500.)
    assert leaf["covariance"][1][1] == 62500.000001
    compiled = loop.compile_tree(EMPTY_TREE, library_version="v2")
    runtime = _turn4_router(compiled, support).guards[""]
    fit = fit_leaf_guards(rows, compiled=compiled, training_roots=towns, root_to_town=towns,
                          covariance_mode="anchor", measurement_floor=leaf["measurement_floor"])[""]
    assert runtime == fit.as_guard(loop.DIMENSIONS, radii=(leaf["enter_radius"], leaf["exit_radius"]))
    assert runtime.assess(("tree",), dict(overlap_bp=1000, edge_proximity_bp=250))[0] == "ACTIVE"
    assert runtime.assess(("tree",), dict(overlap_bp=1000, edge_proximity_bp=8000))[0] == "OUT"
    coincident = loop._fit_support(EMPTY_TREE, [replace(s, point=(1, 0)) for s in rows], towns, "v2")
    exact = _turn4_router(compiled, coincident).guards[""]
    assert exact.assess(("tree",), dict(overlap_bp=1, edge_proximity_bp=0))[0] == "ACTIVE"
    assert exact.assess(("tree",), dict(overlap_bp=2, edge_proximity_bp=0))[0] == "OUT"


def _monitor_step(tick, tracks, rear=18., speed=13., accel=0., rear_speed=14.):
    ego = dict(speed_mps=speed, accel_mps2=accel, yaw_rad=0., lateral_offset_m=0.,
               speed_limit_mps=13., curvature_inv_m=0., red_light_stop_dist_m=None)
    back = [] if rear is None else [dict(kind="vehicle", gap_m=rear, speed_mps=rear_speed)]
    return make_step(tick * 50_000_000, ego, tracks, back, [], [[10., .2]], [])


def _crossing_track(gap, y=2.4, speed=2.4):
    return dict(kind="pedestrian", gap_m=gap, lateral_m=y, speed_mps=speed)


def _monitor_probe(tracks, rear=18.):
    config = TrackSConfig(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
    executor = arms.UnifiedContingencyExecutor("B0_emg", config, monitor_version="predictive_v1")
    obs = TrackSObservation.from_step(_monitor_step(0, tracks, rear))
    scene = arms.observation_to_scene_geometry(obs, config, rear_mode=executor.rear_mode)
    base, selected = arms.Command(.1, 0., 0.), arms.Command(0., .23, 0.)
    command, record = executor._shared_predictive_monitor(obs, base, selected, scene)
    assert command.steer == selected.steer
    assert record["override_applied"] == (command != selected)
    return selected, command, record


def test_M01_predictive_empty_tree_matches_emergency_reference_on_every_feedback():
    reference, tree = UnifiedPolicyWorkerServer(), UnifiedPolicyWorkerServer()
    config = dict(library_version="v2", monitor_version="predictive_v1",
                  ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
    reference.handle(dict(cmd="reset", episode_id="m1", mode="contingency",
                          config=dict(config, arm="B0_emg")))
    raw = json.dumps(dict(EMPTY_TREE, library_version="v2")).encode()
    with patch.object(Path, "read_bytes", return_value=raw):
        tree.handle(dict(cmd="reset", episode_id="m1", mode="contingency",
                         config=dict(config, arm="HEGEL_TREE", tree_json_path="empty-tree.json")))
    rng = random.Random(417)
    frames = [_monitor_step(i, [dict(kind="vehicle", gap_m=rng.uniform(3., 34.),
                                    lateral_m=rng.uniform(-2., 2.), speed_mps=rng.uniform(3., 18.))],
                            rng.uniform(4., 27.), rng.uniform(9., 14.), rng.uniform(-1., .5))
              for i in range(16)]
    frames += [_monitor_step(16 + i, [_crossing_track(18. - .65 * i, 2.4 - .12 * i)])
               for i in range(17)]
    frames.append(_monitor_step(33, [dict(_crossing_track(15., speed=4.), kind="cyclist")]))
    overrides = []
    for step in frames:
        a, b = reference.handle(step), tree.handle(step)
        assert a["u_selected"] == b["u_selected"]
        for worker in (reference, tree):
            assert worker.executor.preparation is None
            assert worker.executor.conditional_recovery
        a = reference.handle(dict(cmd="feedback", applied=a["u_selected"]))
        b = tree.handle(dict(cmd="feedback", applied=b["u_selected"]))
        assert a["u_applied"] == b["u_applied"]
        assert reference.planner.memory == tree.planner.memory
        assert a["controller_memory_digest"] == b["controller_memory_digest"]
        assert a["monitor_record"] == b["monitor_record"]
        assert a["emergency_active"] == a["monitor_record"]["override_applied"]
        overrides.append(a["emergency_active"])
    assert any(overrides) and not all(overrides)
    assert reference.executor._rear_history == tree.executor._rear_history


def test_conditional_worker_commits_and_replays_the_same_profile_and_rear_history():
    config = dict(arm="B5", library_version="v2", monitor_version="predictive_v1", follower_tail=True,
                  ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
    worker = UnifiedPolicyWorkerServer()
    seal = PolicySeal("S", "a" * 40, tuple((part, "b" * 64) for part in PARTS))
    digests = set()
    for settings in (dict(config, monitor_version="legacy_v0"), dict(config, conditional_recovery=False), config):
        worker.handle(dict(cmd="reset", episode_id="bank", mode="contingency", config=settings))
        digests.add(worker.executor.bind_policy_seal(seal).digest())
    assert len(digests) == 3
    for gap, mode, rear_speed in ((16.5, "CONTINUE_CLEAR", 13.), (37., "YIELD_RELEASE", 14.)):
        worker.handle(dict(cmd="reset", episode_id="bank", mode="contingency", config=config))
        ticks = []
        for i, phase in enumerate(("PREPARING", "COMMITTED")):
            van = dict(kind="occluder", speed_mps=0., lateral_m=3.5, gap_m=gap - .65 * i)
            step = _monitor_step(i, [van], rear=18. - (rear_speed - 13.) * .05 * i,
                                 rear_speed=rear_speed)
            offer = worker.handle(step)
            row = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
            assert row["phase"] == phase and row["continuation_mode"] == mode
            assert row["rear_margin_m"] >= 0. and row["hard_stop_rear_gap_m"] < 2.1
            ticks.append(dict(observation=step, receipt=row, replay=bool(i), anchor=bool(i)))
        expected = worker.executor._immediate[row["selected_contract_id"]]
        _, replay = matrix._bank_diagnostics(dict(config=config, ticks=ticks))
        evaluated = next(r for r in replay["full_bank"]["evaluations"] if r["policy_id"] == expected.policy_id)
        assert evaluated["continuation_mode"] == mode and evaluated["recovery_ok"] is True
        assert evaluated["continuous_rear_gap"] == expected.continuous_rear_gap
        for i, phase in enumerate(("RECOVERING", "RECOVERING", "RECOVERING", "BASE"), 2):
            offer = worker.handle(_monitor_step(i, []))
            assert worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))["phase"] == phase


def test_M02_crossing_that_clears_without_braking_preserves_the_selected_command():
    for actor in (_crossing_track(24.), _crossing_track(1., y=3.4, speed=1.)):
        selected, command, record = _monitor_probe([actor])
        assert record["prefilter_triggered"] and record["selected_mode"] == "base"
        assert not record["unresolved_conflict"]
        assert record["front_margin_m"] > 0. and record["rear_margin_m"] >= 0.
        assert command is selected


def test_M03_predictive_yield_and_front_protection_include_every_solid():
    actor = _crossing_track(20.)
    _, command, record = _monitor_probe([actor], rear=None)
    assert record["selected_mode"] == "yield2" and command.brake == .5
    assert record["front_margin_m"] > 0. and not record["unresolved_conflict"]
    for kind in ("occluder", "vehicle"):
        solid = dict(kind=kind, gap_m=10., speed_mps=0., lateral_m=0.)
        _, command, record = _monitor_probe([actor, solid], rear=None)
        assert command.brake == 1. and command.throttle == 0.
        assert record["unresolved_conflict"] and record["front_margin_m"] < 0.


def test_M04_comoving_and_receding_vehicles_preserve_base_also_with_active_prefilter():
    for speed in (13., 16.):
        lead = dict(kind="vehicle", gap_m=5., speed_mps=speed, lateral_m=0.)
        selected, command, record = _monitor_probe([lead])
        assert command is selected and not record["prefilter_triggered"]
        selected, command, record = _monitor_probe([lead, _crossing_track(25.)])
        assert command is selected and record["prefilter_triggered"]
        assert record["selected_mode"] == "base" and record["front_margin_m"] > 0.


def test_M05_unresolved_rear_conflict_keeps_the_gentlest_front_safe_response():
    for gap, mode, brake in ((24., "base", 0.), (20., "yield2", .5), (10., "emergency", 1.)):
        _, command, record = _monitor_probe([_crossing_track(gap)], rear=.5)
        assert record["unresolved_conflict"] and record["rear_margin_m"] < 0.
        assert record["selected_mode"] == mode
        assert (record["front_margin_m"] > 0.) == (mode != "emergency")
        assert command.brake == brake and command.throttle == 0.


def _p_van(gap, *, rear_gap=18., tail=True, rear_speed=14.):
    """Occluded lateral crossing in the ego-centred frame."""

    s = 2.25 + gap
    return lat.SceneGeometry(
        lat.KinematicEnvelope(v0=13.),
        lat.CorridorObstacle(s + 6.5, s + 7.3, 4.1, 4.9, v_y=-1.5),
        lat.RearFollowerState(rear_gap, rear_speed, 5., 1.3, evidence_delay_fn="candidate_evidence",
                              ensemble=((5., 1.6),) if tail else ()),
        lat.OccluderBox(s, s + 5.5, 2.5, 4.5))


def _check_owned_rolling_mode(gap, mode):
    """Exercise the deployed worker including the three-tick steering handoff."""

    worker = UnifiedPolicyWorkerServer()
    config = dict(arm="B5", library_version="v2", monitor_version="predictive_v1", follower_tail=True,
                  ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
    worker.handle(dict(cmd="reset", episode_id="owned", mode="contingency", config=config))
    phases = ("PREPARING", "COMMITTED", "COMMITTED", "RECOVERING", "RECOVERING", "RECOVERING", "BASE")
    for i, phase in enumerate(phases):
        van = dict(kind="occluder", gap_m=gap - .65 * i, lateral_m=3.5, speed_mps=0.)
        rear_speed = 13. if mode == "CONTINUE_CLEAR" else 14.
        offer = worker.handle(_monitor_step(i, [van] if i < 3 else [], rear_speed=rear_speed))
        row = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        assert row["phase"] == phase
        if phase != "BASE":
            assert row["continuation_mode"] == mode
            assert row["hard_stop_rear_gap_m"] < 0. < row["rear_margin_m"]
            assert row["rear_feasible"] and not row["emergency_active"]


def test_P01_stop_rear_diagnostics_and_legacy_result():
    for verify in (lat.evaluate_backward_library, lat.evaluate_forward_library):
        row = verify(_p_van(25., tail=False), lat.GRID_V2)[9]
        assert row.continuation_mode == "STOP"
        assert row.binding_rear_model == "continuous"
        assert row.analytic_rear_gap == pytest.approx(7.05567181005)
        assert row.continuous_rear_gap == pytest.approx(-5.49404819776)
        assert row.rear_gap == min(row.analytic_rear_gap, row.continuous_rear_gap)
        assert row.rear_margin == pytest.approx(row.rear_gap - 2.1)
        assert not row.recovery_ok
        # The analytic and continuous minima can come from distinct tracks.
        scene = _p_van(16.5)
        other = replace(scene.rear, gap0=14., v_f=12.)
        multi = replace(scene, additional_rears=(other,))
        row = verify(multi, lat.GRID_V2, conditional_recovery=True)[25]
        assert row.analytic_rear_gap == -float("inf")  # first track closes indefinitely
        assert row.continuous_rear_gap == pytest.approx(14.)


def test_P02_cannot_combine_stop_front_and_continue_clear_rear():
    scene = _p_van(30., rear_speed=13.)
    stop = lat.evaluate_backward_library(scene, lat.GRID_V2)[25]
    assert stop.front_margin > 0. > stop.rear_margin
    for forward in (False, True):
        bank = lat.build_nested_delay_library(scene, lat.GRID_V2, forward=forward, conditional_recovery=True)
        row = bank.evaluations[25]
        assert row.continuation_mode == "CONTINUE_CLEAR"
        assert row.front_margin == pytest.approx(-11.566666667)
        assert row.rear_margin > 0. and row.reason == "front"
        assert not row.recovery_ok and row.policy_id not in bank.pools[0.]
    assert lat.committed_front_contact(scene, lat.GRID_V2[25], .1, 0., 0.,
                                       continuation_mode="CONTINUE_CLEAR")


def test_P03_pure_shift_clears_early_and_preserves_trajectory_on_recheck():
    # A pure shift offers no brake cue, so this positive control needs a nonclosing rear.
    scene = _p_van(16.5, rear_speed=13.)
    q = lat.GRID_V2[25]
    rows = lat.evaluate_backward_library(scene, lat.GRID_V2, conditional_recovery=True)
    assert rows[0].front_margin == pytest.approx(-1.533333333)
    assert rows[0].status == lat.Feasibility.PHYSICALLY_INFEASIBLE
    row = rows[25]
    assert q.contract_id == "dv0/y-0.4/early"
    assert row.continuation_mode == "CONTINUE_CLEAR"
    assert row.front_margin == pytest.approx(1.933333333)
    assert row.status == lat.Feasibility.FEASIBLE and row.recovery_ok
    assert row.analytic_rear_gap > 2.1 and row.continuous_rear_gap > 2.1
    assert lat.recompute_reveal_time(scene, q) == pytest.approx(1.08)
    assert row.reveal_time == pytest.approx(1.10)
    assert lat.committed_front_contact(scene, q, .1, 0., 0.)
    assert lat.committed_front_contact(scene, q, .1, 0., 0., continuation_mode=row.continuation_mode) is False
    assert lat.committed_rear_gap(scene, q, .1, 0.) < 0.
    assert lat.committed_rear_gap(scene, q, .1, 0., continuation_mode=row.continuation_mode) > 2.1
    _check_owned_rolling_mode(16.5, "CONTINUE_CLEAR")


def test_P04_yield_release_holds_speed_and_sweeps_all_solids():
    scene = _p_van(40.)
    rows = lat.evaluate_backward_library(scene, lat.GRID_V2, conditional_recovery=True)
    assert rows[0].front_margin < 0.
    row = rows[21]
    assert row.contract_id == "dv3/y0/early"
    assert row.continuation_mode == "YIELD_RELEASE"
    assert row.recovery_ok and row.rear_margin > 0.
    # At exit the ego has long since reached 10 m/s. Integrate its actual
    # reduction over 1.5 s and hold 10 m/s through the crossing.
    assert row.front_margin == pytest.approx(46.4 - (10. * (5.9 / 1.5) + 3. * .75))
    blocked = replace(scene, extra_solids=(lat.OccluderBox(80., 85., -.1, 2.),))
    solid = lat.evaluate_backward_library(blocked, lat.GRID_V2, conditional_recovery=True)[21]
    assert solid.front_margin < 0. and not solid.recovery_ok and solid.benign_utility == 0.
    free = replace(scene, rear=None)
    preferred = lat.evaluate_backward_library(free, lat.GRID_V2, conditional_recovery=True)[21]
    assert preferred.recovery_ok and preferred.continuation_mode == "STOP"
    _check_owned_rolling_mode(40., "YIELD_RELEASE")


def test_P05_conditional_backward_forward_parity():
    rng = np.random.default_rng(405)
    scenes = [_p_van(16.5), _p_van(30.), _p_van(40.)]
    for _ in range(8):
        scene = _p_van(rng.uniform(10., 45.))
        scenes.append(replace(scene, ego=replace(scene.ego, a0=rng.uniform(-.8, .8),
                                                v0=rng.uniform(9., 17.), sigma=rng.uniform(0., .2)),
                              rear=replace(scene.rear, gap0=rng.uniform(6., 30.), v_f=rng.uniform(9., 18.))))
    for scene in scenes:
        b = lat.evaluate_backward_library(scene, lat.GRID_V2, conditional_recovery=True)
        f = lat.evaluate_forward_library(scene, lat.GRID_V2, conditional_recovery=True)
        assert len(b) == len(f) == 113
        assert all(x.status != lat.Feasibility.SEARCH_UNRESOLVED for x in b)
        assert [(x.policy_id, x.status, x.continuation_mode) for x in b] == [
            (x.policy_id, x.status, x.continuation_mode) for x in f]
        for key in ("front_margin", "analytic_rear_gap", "continuous_rear_gap"):
            np.testing.assert_allclose([getattr(x, key) for x in b], [getattr(x, key) for x in f],
                                       rtol=0., atol=1.e-8)


def test_P06_recovery_rejects_closing_tail_and_unsettled_follower(monkeypatch):
    scene = _p_van(16.5, rear_speed=13.)
    # An additional 14 m/s track is clear at 2.5 s, but consumes the
    # required 2.1 m as it keeps closing without a brake cue.
    rear = replace(scene.rear, gap0=8.05, v_f=14.)
    assert rear.gap0 + (scene.ego.v0 - rear.v_f) * scene.T > 2.1
    blocked = replace(scene, additional_rears=(rear,))
    for verify in (lat.evaluate_backward_library, lat.evaluate_forward_library):
        row = verify(blocked, lat.GRID_V2, conditional_recovery=True)[25]
        assert row.front_margin > 0. and row.analytic_rear_gap == -float("inf")
        assert row.reason == "rear" and not row.recovery_ok and row.binding_rear_model == "analytic"
        # Tiny nonzero lateral motion produces an enormous finite window.
        # Neither solver can admit a truncated proof of recovery.
        slow = replace(scene, occluder=None,
                       obstacle=lat.CorridorObstacle(12., 13., -.5, .5, v_y=1.e-10))
        exhausted = verify(slow, lat.GRID_V2, conditional_recovery=True)[0]
        assert exhausted.status == lat.Feasibility.SEARCH_UNRESOLVED and not exhausted.recovery_ok
    monkeypatch.setattr(lat, "continuous_gap_follower_min_gap", lambda *args: float("-inf"))
    unsettled = lat.evaluate_backward_library(scene, lat.GRID_V2, conditional_recovery=True)[25]
    assert unsettled.binding_rear_model == "continuous"
    assert unsettled.rear_gap == float("-inf") and not unsettled.recovery_ok


def test_H01_mixed_leaf_repairs_bind_all_worlds_and_only_change_the_requested_leaf():
    tree = dict(EMPTY_TREE, library_version="v2")
    action = "FIRM_ZERO_EARLY"
    evidence = []
    for name, choice, heavy in (("a", "PASS", 0), ("b", action, 1), ("d", None, 0)):
        records = [bank.ContinuationRecord(name, name, 0, "f" * 64, p, bank.FEASIBLE, 0., True)
                   if p == choice else bank.ContinuationRecord(name, name, 0, "f" * 64, p, bank.INFEASIBLE)
                   for p in bank.CONTINUATION_BANK_V2]
        evidence.append(dict(group_key=(loop.tree_digest(tree), ""), partition="discover", regime="E",
                             world_id=name, current_loss=1., library_version="v2",
                             snapshot=dict(heavy=heavy), records=[vars(r) for r in records]))
    bundle = loop._diagnose_group("", evidence, "v2", return_bundle=True)
    assert bundle.primary_diagnosis.residual_class == revision.ResidualClass.CLASS_D_LIBRARY_LIMIT
    assert bundle.v2_evidence_status == revision.V2EvidenceStatus.TESTED_UNRESOLVED
    assert bundle.library_limited_worlds == ("d",) and bundle.repairable_world_ids == ("a", "b")
    assert bundle.repairable_diagnosis.residual_class == revision.ResidualClass.CLASS_B_SPLIT
    proposer = loop._proposer(SimpleNamespace(rounds=1, proposer_backend="deterministic"))
    edited = deepcopy(evidence)
    edited[-1]["current_loss"] += .5
    for stale in (edited, evidence[:-1]):
        with pytest.raises(ValueError, match="unbound"):
            loop._propose(proposer, tree, [bundle], stale, "v2")
    split = loop._propose(proposer, tree, [bundle], evidence, "v2")
    assert split["root"]["yes"]["leaf"] == bank.continuation_action(action)
    assert proposer.total_patches == 1
    record, = proposer.provenance
    assert record["patch"]["evidence"] == record["bound_evidence_sha256"]
    compiled = loop.compile_tree(split)
    config = SimpleNamespace(library_version="v2", tree=SimpleNamespace(compiled=compiled))
    router = loop.matrix._TreeRouter(config, None, "PASS", 1, continuation_leaf_path="1")
    router.tick = 0
    assert router.route(compiled, {"heavy": 1}, 1).status == "REQUEST"
    router.tick = 1
    assert router.route(compiled, {"heavy": 1}, 1).status == "PASS" and router.intervened
    router.tick = 2
    assert router.route(compiled, {"heavy": 0}, 1) == loop.tree_runtime.route(compiled, {"heavy": 0}, 1)
    assert not router.intervened


def test_H02_v2_evidence_state_and_all_information_limited_groups():
    def world(name, policy, value):
        states = {p: "FEASIBLE" if p == policy else "INFEASIBLE" for p in "ab"}
        feasible = frozenset(p for p in states if p == policy)
        return revision.ContinuationWorld(name, name, "group", dict.fromkeys(feasible, 0.), feasible,
                                          {}, states, {"rear_ref_mm": value}, target_loss=1.)

    rows = [world("d1", None, 1), world("d2", None, 1), world("a", "a", 3),
            world("x", "a", 4), world("y", "b", 4), world("u", "a", 5), world("v", "b", 5)]
    for covered, expected in zip((None, set(), {"d1"}, {"d1", "d2", "extra"}), revision.V2EvidenceStatus):
        bundle = revision.diagnose_leaf_bundle("", rows, policy_universe=frozenset("ab"),
                                                v2_feasible_worlds=covered)
        assert bundle.v2_evidence_status == bundle.primary_diagnosis.v2_evidence_status == expected
        assert bundle.primary_diagnosis.v2_resolves == (expected.value == "RESOLVED")
        assert bundle.information_limited_worlds == ("u", "v", "x", "y")
        assert bundle.repairable_world_ids == ("a",)
        assert bundle.repairable_diagnosis.replacement_policy == "a"
    unknown = replace(rows[0], policy_states={"a": "INFEASIBLE", "b": "UNTESTED"})
    incomplete = revision.diagnose_leaf_bundle("", [unknown, *rows[1:]], policy_universe=frozenset("ab"))
    assert incomplete.incomplete_worlds == ("d1",) and incomplete.library_limited_worlds == ("d2",)
    assert incomplete.actionable is None


def _turn4_panel():
    return [DevEpisodeOutcome("0/" + r + "/exogenous", "family", r, r != "E") for r in ("E", "N", "R", "E_R")]


def test_H03_t0_qualification_is_absolute_and_can_enter_the_engineering_screen():
    b0 = _turn4_panel()
    t0 = [replace(e, safe=True, burden=.05 if e.regime in ("N", "R") else 0.) for e in b0]
    options = dict(support_ok=True, panel_complete=True, b0_emg_outcomes=t0, b5_outcomes=t0)
    entry = promotion.evaluate_t0_qualification(t0, b0, **options)
    assert entry.status == promotion.PromotionStatus.QUALIFIED_T0 and not entry.failed_gates
    assert entry.vs_b0.d_e == 1. and entry.vs_b0_emg.d_e == 0.
    assert entry.b5_retention == 1.
    for changed in (dict(support_ok=False), dict(panel_complete=False)):
        assert promotion.evaluate_t0_qualification(t0, b0, **dict(options, **changed)).failed_gates
    for trial in ([*t0[:1], replace(t0[1], burden=.051), *t0[2:]], t0[:-1],
                  [replace(t0[0], protected_harm=True), *t0[1:]]):
        assert promotion.evaluate_t0_qualification(trial, b0, **options).failed_gates
    selection = [replace(e, root_id="selection") for e in t0]
    native = [replace(e, root_id="confirmation") for e in b0] + [
        promotion.DevEpisodeOutcome("T", "confirmation", "T", True)]
    confirmed = [replace(e, safe=True) for e in native]
    screen = promotion.evaluate_engineering_screen(entry, selection, confirmed, native, confirmed,
                                                    policy_digest="f" * 64)
    assert screen.status == promotion.PromotionStatus.PASSED_ENGINEERING_SCREEN


def test_H04_rejected_revision_preserves_qualified_t0_and_stepwise_area(tmp_path, monkeypatch):
    from test_v4_carla_dev29_and_telemetry import design

    points = [(0, 0.), (0, .5), (4, 1.)]
    assert compute_admitted_aulc(points, final_budget=10) == .8
    assert compute_admitted_aulc(points, final_budget=10, normalize=False) == 8.
    for bad in ([(0, 0.)], [(-1, 1.), (1, 1.)], [(2, 1.), (1, 1.)]):
        with pytest.raises(ValueError):
            compute_admitted_aulc(bad)
    initial = dict(EMPTY_TREE, library_version="v2")
    init = loop._write(tmp_path / "input.json", initial)
    reference = loop._write(tmp_path / "frozen.json", {})
    out = tmp_path / "out"
    args = loop.parse_args(["--init-tree-json", str(init), "--manifest-v2", str(reference),
                            "--official-xmls", str(tmp_path / "routes.xml"), "--b0-b5-shard", str(reference),
                            "--out-dir", str(out), "--rounds", "1", "--arm-name", "test"])
    assert args.monitor_version == "predictive_v1" and args.conditional_recovery
    manifest = design(1)
    root = loop.matrix._partition_roots(manifest, "discover")[0]
    panel = object.__new__(loop.DiscoverPanel)
    panel.out, panel.cost = out, 0
    panel.manifest_digest = manifest["sha256"]
    panel.reference_digest = loop._digest(reference)
    panel.seal_digests = dict(B0="0" * 64, B5="5" * 64)
    panel.stack = ("continuous_gap_delayed", dict(client="0.9.15", server="0.9.15"), {}, "f" * 40)
    panel.execution_options = ("predictive_v1", True)
    panel.b0 = [replace(e, root_id=root["family_uid"]) for e in _turn4_panel()]
    panel.b5, panel.b0_emg, panel.noncontact_failures = set(), None, set()
    panel.keys = {tuple(e.episode_id.split("/")) for e in panel.b0}
    panel.parent_coupling, panel.emergency_coupling = {}, {}
    panel.last_trials = {}
    panel.diagnose = lambda *args: ([], [])

    def probe(stem, tree, path):
        panel.cost += 4
        return loop._fit_support(tree, [], {}, "v2")

    def evaluate(stem, *args, **kwargs):
        panel.cost += 4
        good = stem == "incumbent_0"
        panel.policy_digest = ("a" if good else "b") * 64
        return [replace(e, safe=good or e.regime != "E_R") for e in panel.b0], [], []

    panel.evaluate, panel.probe = evaluate, probe
    monkeypatch.setattr(loop, "DiscoverPanel", lambda _: panel)
    replacement = dict(initial, root=dict(test=dict(feature="heavy", ge=1),
                                          yes=initial["root"], no=initial["root"]))
    monkeypatch.setattr(loop, "_propose", lambda *args: replacement)
    ledger = loop.run_loop(args)
    assert ledger["discover_root_ids"] == [root["root_id"]]
    assert (ledger["monitor_version"], ledger["conditional_recovery"]) == panel.execution_options
    assert ledger["admitted_round"] == 0 and ledger["admitted_tree"] == initial
    assert ledger["time_to_first_admission"] == 8 and ledger["admitted_status"] == "QUALIFIED_T0"
    assert ledger["admitted_curve"] == [[0, 0.], [8, .5], [16, .5]]
    assert ledger["rejected_revisions"] == ledger["cumulative_unsafe_proposals"] == 1
    assert ledger["AULC_admitted"] == .25 and ledger["AULC"] == 1.
    assert ledger["final_admitted_rescue_rate"] == 1. and ledger["improved_upon_b0"]
    row = json.loads((out / "round_0.json").read_text())
    assert row["status"] == "REJECTED" and len(row["candidate"]) == len(panel.keys)
    _, replay, seal = screen._admission(out, manifest)
    assert replay.status == "QUALIFIED_T0" and seal == "a" * 64


def test_H05_balanced_endpoint_is_root_weighted_and_vetoes_protected_harm():
    b0 = _turn4_panel()
    b0[-1] = replace(b0[-1], safe=False)
    b0 += [replace(b0[-1], episode_id="second"), replace(b0[-1], episode_id="third", root_id="other")]
    new = [replace(e, safe=i in (0, 1, 2, 3), burden=.02) for i, e in enumerate(b0)]
    entry = evaluate_t0_qualification(new, b0, support_ok=True, panel_complete=True)
    assert entry.d_er == .25 and entry.d_e == 1.
    assert entry.balanced_safety_score() == .625 - .02 - .02
    assert entry.safety_score() == 1. - .02 - .02
    legacy = evaluate_t0_qualification(new[:3], b0[:3], support_ok=True, panel_complete=True)
    assert legacy.d_er is None and legacy.balanced_safety_score() == legacy.safety_score()
    new[1] = replace(new[1], safe=False)
    harm = evaluate_t0_qualification(new, b0, support_ok=True, panel_complete=True)
    assert harm.balanced_safety_score() == -float("inf")


def test_H06_direct_parent_coupling_fails_despite_two_coupled_b0_traces(monkeypatch):
    def raw(brake, suffix):
        trace = []
        for i, digest in enumerate(("a", suffix)):
            ns = i * 50_000_000
            obs = Observation(ns, (Packet("speed", ns, ns, digest * 64),))
            u = Command(0., 0., brake)
            trace.append(TickReceipt(obs, CommandReceipt.create(u, u, u, u, "base", "ACTIVE"), "f" * 64))
        return dict(trace=trace, safe=True, contacts=set(), family_uid="family")

    base, parent, trial = raw(0., "a"), raw(.5, "b"), raw(.5, "c")
    key = ("0", "E", "exogenous")
    panel = object.__new__(loop.DiscoverPanel)
    panel.reference, panel.emergency_reference = {key: {"B0": base}}, None
    monkeypatch.setattr(panel, "run", lambda *a, **kw: None)
    monkeypatch.setattr(panel, "_load", lambda *a, **kw: {key: {loop.ARM: trial}})
    for row in (parent, trial):
        assert loop.matrix._couple(base, row.copy()).coupled_through_divergence
    results, _, _ = panel.evaluate("candidate", None, None, None, parent_trials={key: parent})
    assert not results[0].verified and not panel.parent_coupling[results[0].episode_id].coupled_through_divergence
    assert len(trial["trace"]) == 2


def test_v4_replays_a_separately_sealed_emergency_reference_with_no_tree_edit(tmp_path):
    from test_v4_carla_dev29_and_telemetry import design, official_xmls

    manifest = design(1)
    root = matrix._partition_roots(manifest, "discover")[0]
    xmls = []
    for name, source in zip(("routes.xml", "val.xml"), official_xmls()):
        path = tmp_path / name
        path.write_text(source.read())
        xmls.append(str(path))
    manifest_path = tmp_path / "manifest.json"
    loop.dev_manifest_v2.save_manifest_v2(manifest_path, manifest)
    tree = dict(EMPTY_TREE, library_version="v2")
    tree_file = loop._write(tmp_path / "initial.json", tree)
    support = loop._write(tmp_path / "support.json", loop._fit_support(tree, [], {}, "v2"))
    options = SimpleNamespace(prior_model_json=None, library_version="v2", tree_json=tree_file,
                              rear_mode="hard_stop_legacy", clean_projection=False,
                              leaf_support_json=support, partition="discover")
    out = tmp_path / "results"
    args = loop.parse_args(["--init-tree-json", str(tree_file), "--arm-name", "empty",
                            "--manifest-v2", str(manifest_path), "--official-xmls", *xmls,
                            "--b0-b5-shard", str(tmp_path / "references.jsonl"),
                            "--b0-emg-shard", str(tmp_path / "emergency.jsonl"),
                            "--out-dir", str(out), "--roots", "0", "--rounds", "1", "--dry-run-replay"])

    def shard(path, arms, probe=False):
        with path.open("x") as stream:
            for arm in arms:
                options.discover_prior_probe = probe
                options.leaf_support_json = None if probe else support
                config = matrix._policy_config(options, arm)
                if arm != "B0":
                    assert config["monitor_version"] == "predictive_v1" and config["conditional_recovery"]
                seal = matrix.policy_seal(arm, config)
                worker = matrix._tree_worker() if arm == loop.ARM else UnifiedPolicyWorkerServer()
                ack = worker.handle(dict(cmd="reset", config=config, episode_id="turn4", mode="contingency"))
                decisions = []
                for i in range(157):
                    step = _monitor_step(i, [], rear=None)
                    offer = worker.handle(step)
                    receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
                    decisions.append(dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"]))
                for regime in loop.REGIMES:
                    timing = dict(ego_brake_frame=None, rear_brake_frame=None,
                                  rear_response_delay_s=matrix.REAR_DELAYS.get(regime),
                                  rear_speed_error_mps=0., rear_prebrake_error_mps=0.)
                    run = dict(ack, config=config, seed=matrix.fixtures.SEED + root["root_id"], actors={},
                               collisions=[], decisions=decisions, prehistory_s=root["prehistory_s"],
                               source_manifest_digest=manifest["sha256"], follower_cohort="irreversible_legacy",
                               timeline=timing, versions=dict(client="0.9.15", server="0.9.15"))
                    metrics = dict(script_executed=True, legal=True, completed=True, timeout=False,
                                   follower_tracking_ok=True, ticks=157, horizon_seconds=157 * .05)
                    stream.write(matrix.encode_msg(dict(root_id=root["root_id"], root=root, regime=regime,
                                                        arm=arm, mechanism=root["mechanism"], timing="exogenous",
                                                        safe=True, status="PASS", metrics=metrics, run=run, seal=seal)))

    shard(args.b0_b5_shard, ["B0", "B5"])
    shard(args.b0_emg_shard, ["B0_emg"])
    shard(tmp_path / "T_0_probe.jsonl", [loop.ARM], probe=True)
    shard(tmp_path / "incumbent_0.jsonl", [loop.ARM])
    ledger = loop.run_loop(args)
    assert ledger["admitted_status"] == "QUALIFIED_T0" and ledger["admitted_tree"] == tree
    assert ledger["b0_emg_sha256"] == loop._digest(args.b0_emg_shard)
    assert len({ledger[k + "_seal_digest"] for k in ("b0", "b5", "b0_emg")}) == 3
    _, entry, digest = screen._admission(out, manifest)
    assert digest == ledger["admitted_policy_digest"]
    assert entry.vs_b0_emg.d_e == entry.vs_b0_emg.d_er == 0.
    assert not entry.vs_b0_emg.wins and not entry.vs_b0_emg.losses


def test_P1_09_nonuniform_arc_probe_matches_actual_spawn():
    def geometry(route):
        return dict(route=route, rotations=[(0., 0., 0.)] * len(route), lane_widths=[3.5] * len(route))

    api = SimpleNamespace(Location=SimpleNamespace, Rotation=SimpleNamespace, VehicleControl=SimpleNamespace,
                          Transform=lambda loc=None, rot=None: SimpleNamespace(location=loc, rotation=rot))
    route = [(5. * i, 0., 0.) for i in range(36)]
    route[10:12] = [(46.5, 2., 0.), (46.5, 5., 4.)]
    root = dict(geometry(route[10:]), upstream_extension=geometry(route[:10]), town="mock", sign=1)
    world = Mock()
    world.get_actors.return_value = []
    world.get_settings.side_effect = lambda: SimpleNamespace(synchronous_mode=False)
    run = dict(name="geometry", seed=419, prehistory_s=3.5, actors={}, models={})
    with patch.object(matrix.fixtures, "verify_corridor_transparent_triggers", return_value=[]), \
            patch.object(matrix.fixtures, "detect_largemap_ray_origin_at_point", return_value=(0., 0.)), \
            patch.object(matrix._Episode, "apply_controls"), patch.object(matrix._Episode, "close"):
        with matrix._episode(api, Mock(), world, Mock(), root, run):
            # Arc length 4.5 m from waypoint 9 traverses one 2.5 m segment and 2/5 of the next.
            probe = world.ground_projection.call_args_list[3].args[0]
            spawned = world.try_spawn_actor.call_args.args[1].location
            assert (probe.x, probe.y, probe.z) == pytest.approx((46.5, 3.2, 3.6))
            assert (spawned.x, spawned.y, spawned.z) == pytest.approx((46.5, 3.2, 1.85))


def test_turn4_explicit_json_container_depth_limit():
    for start, end in ((b"[", b"]"), (b'{"x":', b"}")):
        value = start * 15 + b"0" + end * 15
        assert parse(b'{"root":' + value + b"}")
        with pytest.raises(ValueError, match="excessive JSON nesting"):
            parse(b'{"root":' + start + value + end + b"}")


def _turn4_confirmation(request, monkeypatch):
    """Run the screen's real shard, seal and receipt checks on a small verified trace per cell."""
    from test_v4_carla_dev29_and_telemetry import EngineeringScreenTests

    class Fixture(EngineeringScreenTests):
        pass

    request.addfinalizer(Fixture.doClassCleanups)
    Fixture.setUpClass()
    fixture = Fixture()
    partition = "unopened_confirmation"
    rows = list(fixture.rows(partition, short=True))
    monkeypatch.setattr(screen.matrix, "iter_jsonl", lambda _: iter(rows))
    ledger = dict(fixture.ledger)
    for arm in ("B0", "B5"):
        seal = screen.matrix._recorded_seal(arm, fixture.runs[arm], fixture.seals[arm])
        ledger[arm.lower() + "_seal_digest"] = seal.digest()

    def verify():
        return screen._partition(["confirmation"], fixture.data, partition, ledger, fixture.digest)

    panels, _ = verify()
    assert len(panels) == 240
    return rows, verify


def test_P1_01_confirmation_rejects_an_internally_consistent_but_changed_b5(request, monkeypatch):
    rows, verify = _turn4_confirmation(request, monkeypatch)
    # Change the comparator across the *whole* shard, keeping each run consistent
    # with its own seal and leaving the candidate, code and manifest untouched.
    original = next(row["run"] for row in rows if row["arm"] == "B5")
    config = dict(original["config"], follower_tail=not original["config"]["follower_tail"])
    worker = UnifiedPolicyWorkerServer()
    ack = worker.handle(dict(cmd="reset", config=config, episode_id="changed", mode="contingency"))
    decisions = []
    for tick in original["decisions"]:
        offer = worker.handle(tick["observation"])
        final = worker.handle(dict(cmd="feedback", applied=tick["receipt"]["u_applied"]))
        decisions.append(dict(tick, offered_trace=offer["trace_digest"], receipt=final))
    for row in rows:
        if row["arm"] == "B5":
            row["run"].update(ack, config=config, decisions=decisions)
            row["seal"] = dict(row["seal"], settings=config)
    with pytest.raises(ValueError, match="B5 PolicySeal disagrees with Discover"):
        verify()


def test_P1_02_confirmation_rejects_one_tick_e_even_with_matching_metrics(request, monkeypatch):
    rows, verify = _turn4_confirmation(request, monkeypatch)
    trial = next(r for r in rows if r["regime"] == "E" and r["arm"] == "HEGEL_TREE")
    run, metrics = trial["run"], trial["metrics"]
    original_horizon = metrics["horizon_seconds"]
    for horizon in (0., original_horizon + 1.):
        metrics["horizon_seconds"] = horizon
        with pytest.raises(ValueError, match="trajectory"):
            verify()
    run["decisions"] = run["decisions"][:1]
    metrics.update(ticks=1, horizon_seconds=.05)
    if "frames" in run["timeline"]:
        run["timeline"]["frames"] = run["timeline"]["frames"][:1]
    with pytest.raises(ValueError, match="trajectory"):
        verify()


def test_P1_03_aulc_comparison_binds_manifest_cohort_and_reference_stack(tmp_path):
    from test_v4_carla_dev29_and_telemetry import admitted_rounds

    common = dict(partition="discover", regimes=screen.loop.REGIMES, timing="exogenous",
                  manifest_sha256="a" * 64, follower_cohort="irreversible_legacy", code_commit="b" * 40,
                  sources_sha256="c" * 64, b0_b5_sha256="d" * 64, discover_root_ids=[0, 4],
                  monitor_version="predictive_v1", conditional_recovery=True,
                  cumulative_rollouts=[0, 10, 20, 30], V_k=[0., .25, .5, 1.], AULC=1.25 / 3,
                  admitted_curve=[[0, 0.], [10, .25], [20, .5], [30, 1.]], AULC_admitted=.25)
    directories = [tmp_path / "first", tmp_path / "second"]
    for directory in directories:
        directory.mkdir()
        common.update(admitted_rounds(directory, common["admitted_curve"]))
        (directory / "ledger.json").write_text(json.dumps(dict(common, arm_name=directory.name)))
    report = screen.compare_aulc_dirs(directories)
    for arm in report["arms"].values():
        assert arm["AULC"] == pytest.approx(1.25 / 3)
        assert arm["AULC_admitted"] == arm["matched_budget_aulc_admitted"] == .25
    changes = dict(partition="selection", regimes=["E", "N"], timing="native",
                   manifest_sha256="e" * 64, follower_cohort="continuous_gap_delayed", code_commit="f" * 40,
                   sources_sha256="0" * 64, b0_b5_sha256="1" * 64, discover_root_ids=[0, 8],
                   monitor_version="legacy_v0", conditional_recovery=False)
    for field, replacement in changes.items():
        altered = dict(common, arm_name="second", **{field: replacement})
        (directories[1] / "ledger.json").write_text(json.dumps(altered))
        with pytest.raises(ValueError, match="cohort"):
            screen.compare_aulc_dirs(directories)


def test_p1_12_aulc_requires_complete_metadata_and_recomputes_admitted_area(tmp_path):
    from test_v4_carla_dev29_and_telemetry import admitted_rounds

    directories = [tmp_path / "a", tmp_path / "b"]
    for directory in directories:
        directory.mkdir()
    base = dict(cumulative_rollouts=[0, 10, 20, 30], V_k=[0., .25, .5, 1.])
    full = dict(base, partition="discover", regimes=screen.loop.REGIMES, timing="exogenous",
                manifest_sha256="a" * 64, follower_cohort="irreversible_legacy", code_commit="b" * 40,
                sources_sha256="c" * 64, b0_b5_sha256="d" * 64, discover_root_ids=[0, 4],
                monitor_version="legacy_v0", conditional_recovery=False,
                admitted_curve=[[0, 0.], [10, .25], [20, .5], [30, 1.]])
    for directory in directories:
        full.update(admitted_rounds(directory, full["admitted_curve"]))

    def compare(ledger):
        for directory in directories:
            (directory / "ledger.json").write_text(json.dumps(dict(ledger, arm_name=directory.name)))
        return screen.compare_aulc_dirs(directories)

    assert compare(full)["arms"]["a"]["AULC_admitted"] == .25
    with pytest.raises(ValueError, match="cohort"):
        compare(base)
    for field in ("discover_root_ids", "monitor_version", "conditional_recovery", "admitted_curve"):
        incomplete = dict(full, AULC_admitted=.25)
        del incomplete[field]
        with pytest.raises(ValueError, match="cohort|admitted_curve"):
            compare(incomplete)
    with pytest.raises(ValueError, match="admitted area"):
        compare(dict(full, AULC_admitted=.99))


def test_turn4_control_diverged_detects_first_tick_quintic_steer_while_ignoring_float32_rounding():
    import numpy as np
    from hegel_contingency.contracts import Command, Observation, Packet
    from hegel_contingency.receipts import CommandReceipt, TickReceipt
    from hegel_contingency.tree_telemetry import control_diverged

    # Worst-case float32 round-trip error across [-1, 1] is <= 2^-24 (~5.96e-8) and must stay coupled.
    for val in (0.15833333333333333, 0.50000003, 0.99999997, -0.75000004):
        base = dict(throttle=val, brake=0., steer=val, hand_brake=False, reverse=False, gear=1)
        f32 = dict(base, throttle=float(np.float32(val)), steer=float(np.float32(val)), gear=2)
        assert not control_diverged(f32, base)

    # First-tick quintic lateral onset (e.g. dv3/y-0.4/full -> steer delta ~1.79788e-6) must diverge.
    for steer0 in (0.0, 0.05, 0.25, -0.8):
        base = dict(throttle=0.2, brake=0.0, steer=steer0, hand_brake=False, reverse=False, gear=1)
        onset = dict(base, steer=float(np.float32(steer0 + 1.79788e-6)))
        assert control_diverged(onset, base)

    def _trace(steer, obs1_digest):
        cmd = Command(0.2, 0.0, steer, gear=1)
        rcpt = CommandReceipt.create(cmd, cmd, cmd, cmd, "base", "ACTIVE")
        return dict(safe=True, contacts=set(), trace=[
            TickReceipt(Observation(0, (Packet("speed", 0, 0, "a" * 64),)), rcpt, "f" * 64),
            TickReceipt(Observation(50_000_000, (Packet("speed", 50_000_000, 50_000_000, obs1_digest * 64),)), rcpt, "f" * 64),
        ])

    outcome = matrix._couple(_trace(0.0, "b"), _trace(float(np.float32(1.79788e-6)), "c"))
    assert outcome.coupled_through_divergence and outcome.diverged
    assert outcome.first_divergence_tick == 0 and outcome.reason == "applied_divergence"


def test_turn4_largemap_physx_t0_retry_does_not_reload_town(tmp_path):
    from contextlib import contextmanager
    import sys
    from test_v4_carla_dev29_and_telemetry import design

    manifest = design(1)
    for sc in manifest["scenarios"]:
        sc["town"] = "Town13"
    manifest_path = tmp_path / "manifest.json"
    load_calls = []
    rollout_calls = [0]

    def fake_load(client, town, *, fresh=False):
        load_calls.append((town, fresh))
        return SimpleNamespace(town=town, loads=len(load_calls))

    @contextmanager
    def fake_episode(*args, **kwargs):
        yield SimpleNamespace(_rear_samples=())

    def fake_rollout(*args, **kwargs):
        rollout_calls[0] += 1
        if rollout_calls[0] <= 2:
            raise matrix._PhysXT0Mismatch("settle drift")
        return dict(script_executed=True, legal=True, completed=True, timeout=False,
                    follower_tracking_ok=True, ticks=1, horizon_seconds=0.05)

    args = SimpleNamespace(
        arms="B0", regimes="E", timing_twins="exogenous", roots="0",
        out_jsonl=tmp_path / "out.jsonl", resume=False, telemetry_dir=None,
        t0_reference_jsonl=None, worker_python=sys.executable, tm_port=8000,
        manifest_v2=manifest_path, prehistory_s=3.5, partition="discover",
        follower_cohort="continuous_gap_delayed", rear_mode="candidate_conditioned",
        clean_projection=True, action_consistent=False,
        prior_model_json=None, library_version="v2", tree_json=None, leaf_support_json=None,
        discover_prior_probe=False, monitor_version="predictive_v1", conditional_recovery=True,
    )
    with patch.object(matrix, "_connect", return_value=(SimpleNamespace(), SimpleNamespace(), dict(client="0.9.15", server="0.9.15"))), \
            patch.object(matrix, "_v2_manifest", return_value=manifest), \
            patch.object(matrix, "_load_town", side_effect=fake_load), \
            patch.object(matrix, "_episode", side_effect=fake_episode), \
            patch.object(matrix, "_rollout", side_effect=fake_rollout), \
            patch.object(matrix, "_finalize_rear_tracking"), \
            patch.object(matrix, "_adjudicate", return_value=True), \
            patch.object(matrix, "_freeze_b0_t0"):
        matrix._run_matrix(args)
    assert rollout_calls[0] == 3
    # Load Town13 once; never call reload_world() mid-shard (CARLA 0.9.15 LargeMap reload hangs >180s).
    assert load_calls == [("Town13", True)]


def test_turn4_finalize_rear_tracking_excludes_post_pedestrian_crash_debris():
    tl = dict(follower_cohort="continuous_gap_delayed", rear_response_delay_s=1.3,
              observation_start_frame=5960, ego_brake_frame=6002, rear_brake_frame=6040,
              rear_speed_error_mps=0.522, rear_prebrake_error_mps=0.007)
    # Ego hit pedestrian (4819) at frame 6084; follower (4820) later hit debris at 6120.
    run = dict(actors=dict(ego=4816, pedestrian=4819, rear=4820), timeline=tl,
               collisions=[dict(frame=6084, other_actor_id=4819)])
    metrics = dict(completed=False, follower_tracking_ok=False, legal=True,
                   script_executed=True, timeout=False)
    samples = [
        (6000, 0.007, True, 0.007, False),
        (6041, 0.04, False, 0.25, True),
        (6083, 0.11, False, 0.35, False),
        (6120, 0.522, False, 1.80, False),
    ]
    matrix._finalize_rear_tracking(run, metrics, "E_R", samples)
    assert metrics["follower_tracking_ok"] is True
    assert tl["first_collision_frame"] == 6084
    assert "rear_collision_frame" not in tl
    assert tl["rear_speed_error_mps"] == pytest.approx(0.11)
    assert tl["rear_brake_frame"] == 6040
    # Safety adjudication still marks the pedestrian crash unsafe.
    assert matrix._is_safe(metrics, run["collisions"]) is False

    # Pre-collision follower malfunction MUST still fail tracking.
    bad = list(samples)
    bad[2] = (6083, 0.85, False, 0.35, False)
    matrix._finalize_rear_tracking(run, metrics, "E_R", bad)
    assert metrics["follower_tracking_ok"] is False


