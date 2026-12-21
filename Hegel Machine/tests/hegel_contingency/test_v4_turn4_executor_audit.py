"""Adversarial 20 Hz probes of the deployed monitor, guard and ownership clock."""
import json

import pytest

from hegel_contingency import contingency_arms as arms
from hegel_contingency.contracts import Command
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.track_s import TrackSObservation
from hegel_contingency.tree_compile import compile_tree

from test_v4_p0_phys_exec import drive, step
from test_v4_turn4_repairs import _crossing_track, _monitor_probe, _monitor_step, matrix


def _predictive(arm):
    config = dict(arm=arm, library_version="v2", monitor_version="predictive_v1",
                  follower_tail=True, **matrix.fixtures.F08_CONFIG)
    worker = arms.UnifiedPolicyWorkerServer()
    worker.handle(dict(cmd="reset", config=config, episode_id="audit", mode="contingency"))
    return worker


def test_p0_01_outside_legacy_prefilter_brakes_by_last_safe_crossing_frame():
    worker = _predictive("B0_emg")
    rows = []
    # Hold the measured state on the unbraked approach to expose the deadline.
    for i, (gap, y) in enumerate(((18.65, 3.72), (18., 3.60), (17.35, 3.48))):
        msg = _monitor_step(i, [_crossing_track(gap, y)], rear=None)
        obs = TrackSObservation.from_step(msg)
        previous = worker.executor.previous
        assert arms._lateral_velocity(obs.visible_front_tracks[0], obs, previous) == pytest.approx(-2.4)
        assert arms._imminent_visible_threat(obs, previous) == (i == 2)
        rows.append(drive(worker, msg))
    for row in rows[:2]:
        assert row["monitor_record"]["prefilter_triggered"]
        assert row["monitor_record"]["selected_mode"] == "emergency"
        assert row["u_base"]["brake"] == 0. and row["u_selected"]["brake"] == 1.
        assert row["monitor_record"]["front_margin_m"] > 0.
    assert rows[2]["monitor_record"]["front_margin_m"] < 0.


def test_p0_01_predictive_sweep_covers_all_35_metres_and_preserves_clear_coast():
    lead = dict(kind="vehicle", lateral_m=0., speed_mps=13., gap_m=20.)
    for y, speed, intervention in ((5., 1.6, True), (5., 4., False)):
        selected, command, record = _monitor_probe([lead, _crossing_track(35., y, speed)], rear=None)
        assert record["prefilter_triggered"] and record["front_margin_m"] > 0.
        assert (command != selected) == intervention


def test_close_comoving_lead_inside_padded_corridor_brakes_without_a_second_trigger():
    lead = dict(kind="vehicle", gap_m=4.5, lateral_m=2.01, speed_mps=13.)
    worker = _predictive("B0_emg")
    row = drive(worker, _monitor_step(0, [lead], rear=None))
    # Equal braking consumes 3.9 m if requested now, 4.55 m after a coast tick.
    assert row["monitor_record"]["prefilter_triggered"]
    assert row["u_base"]["brake"] == 0. and row["u_selected"]["brake"] == 1.
    assert row["monitor_record"]["front_margin_m"] == pytest.approx(4.5 - 13. * .3 - .1)

    for gap, expected in ((5.55, True), (5.551, False)):
        obs = TrackSObservation.from_step(_monitor_step(0, [dict(lead, gap_m=gap)], rear=None))
        assert arms._predictive_monitor_prefilter(obs, None, worker.executor.config) is expected

    for speed in (13., 16.):
        distant = dict(lead, gap_m=15., speed_mps=speed)
        row = drive(_predictive("B0_emg"), _monitor_step(0, [distant], rear=None))
        assert not row["monitor_record"]["prefilter_triggered"] and not row["emergency_active"]
        assert row["u_selected"] == row["u_base"] and row["u_selected"]["brake"] == 0.


def test_p0_02_coasting_ego_cannot_trigger_analytic_follower_braking():
    selected, command, record = _monitor_probe([_crossing_track(24.)], rear=4.)
    assert command == selected and selected.brake == selected.throttle == 0.
    assert record["selected_mode"] == "base" and record["unresolved_conflict"]
    assert record["rear_margin_m"] == pytest.approx(4. + (13. - 14.) * 3. - 2.1)
    obs = TrackSObservation.from_step(_monitor_step(0, [], rear=4.))
    config = arms.TrackSConfig(**matrix.fixtures.F08_CONFIG)
    coast, brake = [arms._monitor_motion(obs, config, a) for a in (-.499, -.5)]
    assert coast.braking_onset == float("inf")
    assert brake.braking_onset == config.ego_delay_s


def test_p1_03_standalone_and_matrix_apply_identical_calibrated_support(tmp_path):
    action = dict(mode="PREP", dv="ANY", lat="ANY", duration="ANY", gate="STANDARD")
    doc = dict(schema="hegel-tree/1", library_version="v2", root=dict(leaf=action))
    compiled = compile_tree(doc)
    tree = tmp_path / "tree.json"
    tree.write_text(json.dumps(doc))
    leaf = dict(status="ACTIVE_ELIGIBLE", eligible=True, n_families=4, n_independent_roots=4,
                n_towns=2, n_distinct_towns=2, category=["tree"], dimensions=["heavy"],
                shrinkage=.2, covariance=[[.01]], enter_radius=2., exit_radius=4.)
    for center, state in ((0., "OUT"), (1., "ACTIVE")):
        support = dict(tree_sha256=compiled.tree_sha256,
                       compiled_bytecode_digest=compiled.compiled_bytecode_digest,
                       leaves={"": dict(leaf, center=[center])})
        config = dict(arm="HEGEL_TREE", tree_json_path=str(tree), library_version="v2",
                      leaf_support=support, **matrix.fixtures.F08_CONFIG)
        results = []
        for worker in (arms.UnifiedPolicyWorkerServer(), matrix._tree_worker()):
            worker.handle(dict(cmd="reset", config=config, episode_id="guard", mode="contingency"))
            for i in range(0, 31, 2):
                row = drive(worker, step(i, van=25.))
            assert row["bound"] and row["history_ready"]
            assert row["authority_mode"] == "CALIBRATED_GUARD" and row["leaf_support_state"] == state
            if state == "OUT":
                assert row["command_guard_state"] == "OUT" and row["phase"] == "BASE"
                assert row["route_status"] == "UNSUPPORTED_LEAF_PASS" and row["u_selected"] == row["u_base"]
            else:
                assert row["phase"] == "PREPARING" and row["trigger_activate"]
            results.append((row["route_status"], row["phase"], row["u_selected"]))
        assert results[0] == results[1]


def test_p1_04_track_s_full_brake_is_replaced_with_joint_yield_and_current_margins():
    worker = _predictive("B0_emg")
    row = drive(worker, _monitor_step(0, [_crossing_track(19., 1.99)], rear=18.))
    record = row["monitor_record"]
    assert row["u_base"]["brake"] == 1.
    assert row["u_selected"] == dict(row["u_base"], brake=.25)
    assert record["selected_mode"] == "yield1" and not record["unresolved_conflict"]
    assert record["front_margin_m"] == pytest.approx(.76, abs=.01)
    assert record["rear_margin_m"] == pytest.approx(5.96, abs=.01)
    assert row["emergency_active"] and row["physically_feasible"]
    assert row["continuation_mode"] == "yield1" and row["rear_margin_m"] == record["rear_margin_m"]


def _approach(i, distance, dv, shift, rear_speed, rear_distance, reveal_tick, initial_y=0.):
    """Sample the selected full-duration F08 reference in the moving ego frame."""
    t = i / 20.
    u = min(t / 2.5, 1.)
    y = initial_y + shift * arms._quintic(u)
    x = 13. * t - dv * (2.5 * u**4 * (2.5 - 3. * u + u*u) + max(0., t - 2.5))
    speed = 13. - dv * arms._quintic(u)
    accel = -dv * 30. / 2.5 * u*u * (1. - u)**2
    ego = dict(_monitor_step(i, [], None, speed, accel)["ego"], lateral_offset_m=y)
    tracks = []
    if distance >= x:
        tracks.append(dict(kind="occluder", speed_mps=0., gap_m=distance - x, lateral_m=3.5 - y))
    if i >= reveal_tick:
        tracks.append(_crossing_track(distance + 6.5 - x, 4.5 - 1.5 * t - y, 1.5))
    rear = dict(kind="vehicle", speed_mps=rear_speed, gap_m=18. + x - rear_distance)
    return make_step(i * 50_000_000, ego, tracks, [rear], [], [[10., .2]], [])


@pytest.mark.parametrize("rear_speed,dv,initial_y,mode", [
    (13., 0., 0., "CONTINUE_CLEAR"),
    (14., 1., -.1, "YIELD_RELEASE"),
])
def test_p1_05_committed_f08_pass_clears_at_reveal_where_frozen_lateral_motion_fails(
        rear_speed, dv, initial_y, mode):
    worker = _predictive("B5")
    # The closing follower requires a genuine yield. A tenth of a metre
    # of initial offset leaves clearance even with that speed reduction.
    for i in range(23):
        msg = _approach(i, 16.5, dv, -.4, rear_speed, rear_speed * i / 20., 22, initial_y)
        previous = worker.executor.previous
        row = drive(worker, msg)
        assert row["selected_contract_id"] == f"dv{dv:g}/y-0.4/full"
    assert msg["decision_ns"] == 1_100_000_000
    obs = TrackSObservation.from_step(msg)
    scene = arms.observation_to_scene_geometry(obs, worker.executor.config, previous=previous)
    profile = arms._monitor_motion(obs, worker.executor.config, -6. * row["u_proposed"]["brake"])
    frozen, = arms._monitor_front_margins(obs, previous, scene, [profile])
    assert frozen < 0. < row["monitor_record"]["front_margin_m"]
    assert row["phase"] == "COMMITTED" and row["continuation_mode"] == mode
    assert row["monitor_record"]["selected_mode"] == "base" and not row["emergency_active"]
    assert row["u_selected"] == row["u_proposed"] and row["u_selected"]["brake"] < 1.
    assert (worker.executor.preparation.braking_ns is not None) == bool(dv)


def test_p1_05_committed_yield_does_not_bypass_an_actual_monitor_overlap():
    worker = _predictive("B5")
    for i in range(23):
        row = drive(worker, _approach(i, 16.5, 1., -.4, 14., 14. * i / 20., 22))
    # At t=2.25 s the yielding ego has not passed the far face. Check
    # simultaneous overlap directly with the monitor's 4.8 x 2.1 m footprint.
    u = 2.25 / 2.5
    x = 13. * 2.25 - 2.5 * u**4 * (2.5 - 3. * u + u*u)
    y = -.4 * arms._quintic(u)
    assert 23. < x < 23. + .8 + 4.8
    assert abs(4.5 - 1.5 * 2.25 - y) < 1.05 + .4 + .1
    assert row["selected_contract_id"] == "dv1/y-0.4/full"
    assert row["emergency_active"] and row["continuation_mode"] == "emergency"
    assert row["monitor_record"]["unresolved_conflict"] and not row["physically_feasible"]
    assert row["rear_margin_m"] == row["monitor_record"]["rear_margin_m"] < 0.


def test_p1_06_f08_executor_holds_verified_40m_yield_until_3750_ms():
    executor = _predictive("B5").executor
    follower = matrix._GapFollower(1.3)
    rear_speed, rear_distance = 14., 0.
    overrides = 0
    # Hold the base request fixed to isolate ownership from Track S. Reveal
    # early so the measured crossing is available throughout the yield.
    for i in range(76):
        msg = _approach(i, 40., 3., .4, rear_speed, rear_distance, 10)
        obs = TrackSObservation.from_step(msg)
        rear_speed = follower.step(obs.ego["speed_mps"], obs.visible_rear_tracks[0]["gap_m"])
        rear_distance += rear_speed * .05
        receipt = executor.evaluate(obs, Command(.1, 0., 0.))
        executor.advance(receipt.u_selected)
        if i == 0:
            assert executor.preparation.handback_s == pytest.approx(3.75)
            assert executor.preparation.continuation_mode == "YIELD_RELEASE"
        elif i < 75:
            assert executor.machine.phase.value == "COMMITTED"
            assert executor.selected_contract_id == "dv3/y0.4/full"
            if i >= 50:
                assert receipt.u_proposed.throttle == receipt.u_proposed.brake == 0.
                assert receipt.u_proposed.steer > 0.
        else:
            assert executor.machine.phase.value == "RECOVERING" and executor.preparation is None
        record = executor.monitor_record
        if record["override_applied"]:
            overrides += 1
            assert executor.emergency_active and executor.rear_margin_m == record["rear_margin_m"]
            assert executor.physically_feasible == (not record["unresolved_conflict"])
            assert executor.continuation_mode == record["selected_mode"]
    assert overrides > 0
