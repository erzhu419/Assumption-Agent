"""Offline V7 mechanism probes. No simulator, torch or route labels required."""
from dataclasses import replace
import json
import math
from pathlib import Path
import struct
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from hegel_contingency.track_n_vad import VadContingencyAdapter, VadPIDController
from hegel_contingency.v7 import (
    MapPolylineV7, ManeuverPlannerV7, NavigationIntentV7, ObservationV7, ObstacleV7,
    PathConsistentTrackerV7, TemporalMemoryV7, build_corridor, vad_map_v7,
    vad_obstacles_v7, verify_trajectory_poststop_safety,
)
from hegel_contingency.v7.poststop_verifier import sat_gaps

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency/v7"))
    import b2d_v7_vad_agent as live


def _bytes(command):
    return struct.pack("ddd", command.throttle, command.brake, command.steer)


def test_native_multi_tick_bit_identity():
    adapter = VadContingencyAdapter(mode="base")
    tracker = PathConsistentTrackerV7("VAD_NATIVE")
    for k in range(55):
        steps = np.tile([.08 * ((k % 9) - 4), 2. - .1*(k % 5)], (6, 6, 1)).astype(np.float32)
        inputs = dict(timestamp_ns=50_000_000*k, command_near=k % 6 + 1, SPEED=2.8 + .25*(k % 8),
                      ego_fut_preds=steps, local_command_xy=[4., 15.])
        expected = adapter.propose(inputs)
        adapter.apply_feedback(expected)
        assert _bytes(tracker.issue(inputs)) == _bytes(expected)
        assert tracker.adapter.controller_memory_digest == adapter.controller_memory_digest


def test_target_substitution_erases_lateral_steering():
    steering = []
    for y in (-1., 0., 1.):
        native = np.column_stack((np.arange(2., 13., 2.), np.full(6, y)))
        steer = VadPIDController().control_pid(native[:, ::-1], 3., [0., 20.])[0]
        assert steer == 0.
        steering.append(PathConsistentTrackerV7().track(native, 3.).steer)
    assert steering[0] < -.05 and steering[1] == 0. and steering[2] > .05


def test_all_sensor_classes_and_bounded_motion_compensated_memory():
    boxes = np.tile([2., 9., 0., 1.8, 4.2, 1.6, -1., .3, .4], (9, 1))
    boxes[1, 8] = 1.
    obs = vad_obstacles_v7(boxes, np.ones(9), np.arange(9))
    assert [o.classification for o in obs] == [
        "stationary_vehicle", "moving_vehicle", "stationary_vehicle", "cyclist",
        "traffic_sign", "traffic_cone", "traffic_light", "pedestrian", "static_barrier"]
    assert all(o.occluder_capable for o in obs[:3])
    assert obs[1].velocity_xy == (1., .3) and obs[1].center_xy == (8.61, 2.)
    assert obs[0].yaw_rad == pytest.approx(math.pi-1.)
    raw = np.tile([[1., 0.], [1., 20.]], (6, 1, 1))
    lines = vad_map_v7(raw, np.ones(6), np.arange(6))
    assert [m.kind for m in lines] == ["broken_divider", "solid_boundary", "double_solid",
                                        "centerline", "traffic_light_line", "stop_sign_line"]
    np.testing.assert_allclose(lines[0].points_xy, [[-.39, 1.], [19.61, 1.]])
    assert raw[0, 0, 1] == 0.
    digests = []
    for _ in range(2):
        memory = TemporalMemoryV7()
        memory.update((obs[5], obs[3]), lines, 2.)
        for k in range(1, 6):
            (cone,), held = memory.update((), (), 2.)
            assert cone.confidence == pytest.approx(.8**k)
            assert cone.center_xy[0] == pytest.approx(8.61-.1*k)
            assert held[0].points_xy[0, 0] == pytest.approx(-.39-.1*k)
        digests.append(memory.temporal_memory_digest)
        assert memory.update((), (), 2.) == ((), ())
        for _ in range(75):
            memory.update((), (), 0.)
        assert memory.progress_m == 0.
    assert digests[0] == digests[1]


def _road_xy(s, l, curvature):
    h = s * curvature
    if not curvature:
        return np.stack((s, np.zeros_like(s)+l), axis=-1)
    return np.stack((np.sin(h)*(1./curvature - l),
                     (1. - np.cos(h))/curvature + l*np.cos(h)), axis=-1)


def _scene(curvature=0., kind="stationary_vehicle", distance=0., lateral=0., speed=0.,
           divider="double_solid", length=60.):
    def xy(s, offset):
        return _road_xy(s, offset, curvature) - [0., lateral]

    stations = np.linspace(0., length, 31)
    lines = tuple(MapPolylineV7(xy(stations, d), name) for d, name in (
        (-5.25, "solid_boundary"), (-1.75, divider), (1.75, "solid_boundary"), (0., "centerline")))
    nav = NavigationIntentV7(4, tuple(xy(20., 0.)), xy(stations, 0.))
    vehicle = kind == "stationary_vehicle"
    block = ObstacleV7("block", tuple(xy(14.-distance, 0.)), kind, (14.-distance)*curvature,
                       4.8 if vehicle else .55, 2. if vehicle else .55, occluder_capable=vehicle)
    return ObservationV7(speed, np.zeros((6, 2)), nav, (block,), lines, distance_m=distance,
                         capture_frame=round(5.*distance))


def test_clean_road_native_anchor_and_no_timer_release():
    obs = replace(_scene(), obstacles=())
    assert build_corridor(obs).progress_stalled
    planner = ManeuverPlannerV7()
    assert planner.plan(obs).target_speed_mps == 0.
    path = np.column_stack((np.arange(2., 13., 2.), np.zeros(6)))
    native = planner.plan(replace(obs, native_trajectory_xy=path))
    assert native.maneuver == "native"
    np.testing.assert_array_equal(native.trajectory_xy, path)


@pytest.mark.parametrize("curvature,kind", [(0., "stationary_vehicle"), (.012, "traffic_cone")])
def test_pass_and_verified_return(curvature, kind):
    planner = ManeuverPlannerV7()
    obs = _scene(curvature, kind)
    road = build_corridor(obs)
    assert road.native_corridor_blocked and road.progress_stalled
    first = planner.plan(obs)
    assert first.maneuver == "bypass-left" and first.maneuver_owner == "BYPASS_COMMITTED"
    assert first.verified_return_or_abort and not first.verified_progress_recovery
    assert "opposing:abort" in first.contingencies
    if kind == "stationary_vehicle":
        assert any(h.startswith("pedestrian:") for h in first.contingencies)
    control = PathConsistentTrackerV7().track(first.trajectory_xy, 0., first.target_speed_mps)
    assert control.steer < -.05 and control.throttle > 0.
    # Check the complete spatial return even if it extends past the forecast clock.
    path = first.trajectory_xy
    yaw = np.arctan2(np.gradient(path[:, 1]), np.gradient(path[:, 0]))
    assert sat_gaps(*path.T, yaw, 0., obs.obstacles).min() >= .25
    stations, lateral = road.project(path)
    offset = float(np.interp(14., stations, lateral))
    assert offset <= -1.95 and abs(lateral[-1]) < .1
    # Replay the ego at the far end of the obstacle and then after the merge.
    passing = planner.plan(_scene(curvature, kind, 14., offset, 4.))
    assert passing.maneuver_owner == "BYPASS_COMMITTED" and not passing.verified_progress_recovery
    merge = planner.plan(_scene(curvature, kind, 21., offset, 4.))
    assert merge.maneuver == "return" and merge.maneuver_owner == "RETURNING"
    assert merge.verified_return_or_abort and not merge.verified_progress_recovery
    assert PathConsistentTrackerV7().track(merge.trajectory_xy, 4., merge.target_speed_mps).steer > .05
    resumed = _scene(curvature, kind, 34., 0., 3.)
    done = planner.plan(resumed)
    assert done.maneuver_owner == "NATIVE" and done.verified_progress_recovery
    assert not planner.plan(resumed).verified_progress_recovery


@pytest.mark.parametrize("actor", [
    ObstacleV7("opp", (28., -3.5), "moving_vehicle", math.pi, velocity_xy=(-10., 0.)),
    ObstacleV7("walker", (13., -2.6), "pedestrian", math.pi/2, .6, .6),
])
def test_visible_hazard_prevents_entry_and_aborts_during_departure(actor):
    planner = ManeuverPlannerV7()
    obs = _scene()
    conflict = replace(obs, obstacles=obs.obstacles + (actor,))
    assert planner.plan(conflict).maneuver in ("native", "wait")
    assert planner.plan(obs).maneuver == "bypass-left"
    changed = replace(conflict, distance_m=.8, speed_mps=1.6)
    abort = planner.plan(changed)
    assert abort.maneuver == "abort" and abort.maneuver_owner == "ABORTING"
    assert abort.verified_return_or_abort and abort.min_obb_gap_m >= .25
    assert not abort.verified_progress_recovery
    control = PathConsistentTrackerV7().track(abort.trajectory_xy, 1.6, abort.target_speed_mps)
    assert control.brake == 1. and control.throttle == 0.
    assert verify_trajectory_poststop_safety(abort.trajectory_xy, 1.6, changed.obstacles,
                                              horizon_s=6.).safe


def test_unsupported_route_solid_edge_and_blocked_return():
    obs = _scene()
    second = replace(obs.obstacles[0], center_xy=(26., 0.), track_id="second")
    for scene in (replace(obs, navigation=NavigationIntentV7(4, None)),
                  replace(obs, map_polylines=()), _scene(divider="solid_boundary"),
                  _scene(length=24.), replace(obs, obstacles=obs.obstacles + (second,))):
        decision = ManeuverPlannerV7().plan(scene)
        assert decision.maneuver in ("native", "wait") and decision.target_speed_mps == 0.
        assert not decision.verified_progress_recovery
    same_direction = ManeuverPlannerV7().plan(_scene(divider="broken_divider"))
    assert same_direction.maneuver == "bypass-left"
    assert not any(h.startswith("opposing:") for h in same_direction.contingencies)


@pytest.mark.parametrize("kind", ["stop_sign_line", "traffic_light_line"])
def test_mandatory_stop_survives_elapsed_wait(kind):
    obs = _scene()
    signal = ObstacleV7("lamp", (11., -3.), "traffic_light")
    line = MapPolylineV7(((10., -2.), (10., 2.)), kind)
    scene = replace(obs, map_polylines=obs.map_polylines + (line,),
                    obstacles=obs.obstacles + ((signal,) if kind == "traffic_light_line" else ()))
    planner, tracker, memory = ManeuverPlannerV7(), PathConsistentTrackerV7(), TemporalMemoryV7()
    for _ in range(110):
        memory.update(scene.obstacles, scene.map_polylines, 0.)
        result = planner.plan(replace(scene, progress_m=memory.progress_m))
        assert result.legal_hold and result.maneuver == "wait"
        u = tracker.track(result.trajectory_xy, 0., result.target_speed_mps)
        assert u.throttle == 0. and u.brake > 0.


@pytest.mark.parametrize("curved", [False, True])
def test_turn23_full_horizon_crossing(curved):
    if curved:
        # _turn and _incoming(43.) in test_v62_design_a.
        radius = 16.4
        path = _road_xy(np.arange(1., 37.), 0., -1./radius)
        normal = np.array([math.sin(10./radius), math.cos(10./radius)])
        center, velocity = path[9] - 43.*normal, 15.*normal
        speed, heading = 8., math.pi/2 - 10./radius
    else:
        # turn23_probe in b2d_v6_poststop_audit.
        path = _road_xy(np.arange(4., 25., 4.), 0., 0.)
        center, velocity = (6.5, -31.2), (0., 12.)
        speed, heading = 6.5365, math.pi/2
    car = ObstacleV7("cross", tuple(center), "moving_vehicle", heading, velocity_xy=tuple(velocity))
    report = verify_trajectory_poststop_safety(path, speed, [car], horizon_s=4.)
    assert not report.safe and report.worst_actor_id == "cross"
    assert report.ego_stop_time_s < report.first_overlap_time_s <= report.worst_overlap_time_s
    assert report.min_poststop_obb_gap_m == report.min_obb_gap_m < 0.
    trials = {(trial.plant, trial.delay_ticks): trial for trial in report.per_delay_plant}
    for delay in (0, 1):
        weak, strong = trials["weak", delay], trials["strong", delay]
        assert not weak.safe and weak.min_poststop_obb_gap_m < 0.
        assert strong.min_poststop_obb_gap_m > 0.
        assert strong.safe == (strong.min_poststop_obb_gap_m >= .25)
        if not curved:
            gap = 6.5 - 3.4 - speed**2/9. - .05*delay*speed
            assert weak.min_poststop_obb_gap_m == pytest.approx(gap)
            assert strong.min_poststop_obb_gap_m == pytest.approx(
                6.5 - 3.4 - speed**2/16. - .05*delay*speed)


class _Replay:
    def __init__(self, route):
        if route:
            self.planner = self
            self.route = [((i + 2., 3.), 4) for i in range(0, 71, 2)]
        self.features = []

    def gps_to_location(self, gps):
        return gps

    def infer(self, sensors, ns, feature):
        self.features.append(feature)
        # A stationary car and a perpendicular crossing vehicle.
        pts = dict(boxes_3d=np.array([[0., 14.39, 0., 2., 4.8, 1.6, math.pi, 0., 0.],
                                      [-31., 44.39, 0., 2., 4., 2., 1.5*math.pi, 12., 0.]]),
                   labels_3d=np.array([0, 2]), scores_3d=np.ones(2),
                   map_pts_3d=np.array([[[y, .39], [y, 60.39]] for y in (-5.25, -1.75, 1.75)]),
                   map_labels_3d=np.array([1, 2, 1]), map_scores_3d=np.ones(3))
        return dict(pts_bbox=pts, command_near=4, ego_fut_preds=np.zeros((6, 6, 2)),
                    local_command_xy=[0., 20.])


@pytest.mark.parametrize("arm", ["VAD_NATIVE", "VAD_TRACKER_ONLY", "VAD_V7_MANEUVER"])
def test_live_three_arm_attempt_isolation(tmp_path, arm):
    assert live.get_entry_point() == "HegelB2DV7VadAgent"
    dest = tmp_path / arm / "attempt_2" / "trace.json"
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(arm=arm, telemetry_path=str(dest), telemetry_dir=str(tmp_path))))
    agent = live.HegelB2DV7VadAgent()
    has_route = arm != "VAD_TRACKER_ONLY"
    backend = _Replay(has_route)
    agent.setup(str(config)+"+same_save", vad_backend=backend)
    image = np.zeros((5, 9, 4), dtype=np.uint8)
    for k in range(12):
        image[0, 0, 0] = k
        sensors = {cam[0]: (29+k, image) for cam in live._CAMERAS}
        sensors.update(GPS=(30+k, [2., 3.]), IMU=(30+k, [0.]*6 + [math.pi/2]),
                       SPEED=(30+k, {"speed": 0.}))
        control = agent.run_step(sensors, .05*k)
    agent.destroy()
    assert not (tmp_path / "same_save_telemetry.json").exists()
    trace = json.loads(dest.read_text())
    assert trace["schema"] == "hc-ipc/3" and trace["arm_name"] == arm
    rows = trace["steps"]
    assert len(rows) == 12 and backend.features[-1] == rows[1]["u_issued"]["steer"]
    row = rows[-1]
    assert set("""decision_frame capture_frame camera_frame_digests temporal_memory_digest
        native_trajectory_xy navigation_waypoints_local tracker_state u_native u_issued
        maneuver_id maneuver_owner verified_return_or_abort verified_progress_recovery
        legal_hold crossing_actors_kinematics plan_ms vad_infer_ms step_ms vram_peak_mb
        worker_binding_digest""".split()) <= row.keys()
    assert row["capture_frame"] == 40 and row["decision_frame"] == 41
    assert row["worker_binding_digest"] == trace["worker_binding_digest"]
    assert len(row["worker_binding_digest"]) == len(row["temporal_memory_digest"]) == 64
    assert len(row["camera_frame_digests"]) == 6
    assert rows[0]["camera_frame_digests"] != row["camera_frame_digests"]
    assert row["u_issued"] == dict(throttle=control.throttle, brake=control.brake, steer=control.steer)
    actor = row["crossing_actors_kinematics"][1]
    assert actor["cls"] == "moving_vehicle"
    np.testing.assert_allclose([actor[k] for k in ("x", "y", "yaw", "vx", "vy", "length", "width")],
                               [44., -31., math.pi/2, 0., 12., 4., 2.])
    np.testing.assert_allclose(row["navigation_waypoints_local"][-1],
                               [60. if has_route else 20., 0.], atol=1.e-10)
    if arm == "VAD_V7_MANEUVER":
        assert row["maneuver_id"] == "bypass-left" and row["verified_return_or_abort"]
        assert control.steer < 0. and control.throttle > 0.
    else:
        assert row["u_native"] == row["u_issued"] and control.brake == 1.


def test_dense_planning_latency_and_determinism():
    scene = _scene(.008)
    obstacles = tuple(ObstacleV7("side-%d" % i, (2.*i, 6.+i % 3), "static_barrier",
                                 length_m=1., width_m=.8) for i in range(1, 33))
    lines = tuple(MapPolylineV7(_road_xy(np.linspace(i, i+20., 20), -5.25, .008),
                                 "solid_boundary") for i in range(0, 40, 2))
    obs = replace(scene, obstacles=scene.obstacles + obstacles,
                  map_polylines=scene.map_polylines + lines)
    expected = ManeuverPlannerV7().plan(obs)
    assert expected.maneuver.startswith("bypass")
    elapsed = []
    for _ in range(50):
        planner = ManeuverPlannerV7()
        start = perf_counter()
        plan = planner.plan(obs)
        elapsed.append(1000.*(perf_counter() - start))
        assert plan.maneuver == expected.maneuver and plan.contingencies == expected.contingencies
        np.testing.assert_array_equal(plan.trajectory_xy, expected.trajectory_xy)
    p50, p95 = np.percentile(elapsed, [50, 95])
    print("V7 50 ticks p50_plan_ms=%.3f p95_plan_ms=%.3f" % (p50, p95))
    assert p95 < 25.  # 20 ms target plus headroom for sharing a CI CPU.


def test_bicycle_replay_of_issued_controls():
    """Move the sensor frame with a 20 Hz bicycle plant for the entire pass."""
    planner, tracker = ManeuverPlannerV7(), PathConsistentTrackerV7()
    x = y = yaw = speed = distance = 0.
    for tick in range(260):
        # Use the same spatial geometry at every tick, in the current ego frame.
        scene = _scene(distance=x, lateral=y, speed=speed)
        c, sn = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -sn], [sn, c]])
        nav = scene.navigation
        actor = replace(scene.obstacles[0], center_xy=tuple(scene.obstacles[0].center_xy @ rotation),
                        yaw_rad=-yaw)
        obs = replace(scene, obstacles=(actor,), distance_m=distance, capture_frame=tick,
                      navigation=replace(nav, local_command_xy=tuple(nav.local_command_xy @ rotation),
                                         navigation_waypoints_local=nav.navigation_waypoints_local @ rotation),
                      map_polylines=tuple(replace(line, points_xy=line.points_xy @ rotation)
                                          for line in scene.map_polylines))
        plan = planner.plan(obs)
        assert sat_gaps(0., 0., 0., 0., [actor])[0] >= .25
        if plan.verified_progress_recovery:
            assert x > 19.4 and abs(y) < .25
            return
        assert plan.maneuver in ("bypass-left", "return"), (tick, x, y, yaw, speed, plan.maneuver)
        u = tracker.track(plan.trajectory_xy, speed, plan.target_speed_mps)
        speed = max(0., speed + .05*(3.*u.throttle - 4.5*u.brake - .06*speed))
        ds = .05 * speed
        distance += ds
        yaw += ds * math.tan(math.radians(70.)*u.steer) / 2.875
        x, y = x + ds*math.cos(yaw), y + ds*math.sin(yaw)
    pytest.fail("no verified return during the drive")


def test_repeated_observation_and_lost_support_cannot_certify_recovery():
    planner = ManeuverPlannerV7()
    initial = _scene()
    for frame in range(12):
        approach = planner.plan(replace(initial, capture_frame=frame))
        assert "opposing:abort" in approach.contingencies
        assert not approach.verified_progress_recovery
    interrupted = planner.plan(replace(initial, map_polylines=(), capture_frame=12))
    assert interrupted.maneuver == "abort" and not interrupted.verified_progress_recovery

    # Odometry alone cannot prove that the ego went around the obstruction.
    planner = ManeuverPlannerV7()
    planner.plan(initial)
    for station in (22., 35.):
        assert not planner.plan(_scene(distance=station)).verified_progress_recovery


def test_right_hand_pass_and_queue_at_signal():
    obs = _scene()
    markings = tuple(MapPolylineV7(np.asarray(line.points_xy)*[1., -1.], line.kind)
                     for line in obs.map_polylines)
    right = ManeuverPlannerV7().plan(replace(obs, map_polylines=markings))
    assert right.maneuver == "bypass-right" and right.verified_return_or_abort
    assert PathConsistentTrackerV7().track(right.trajectory_xy, 0., right.target_speed_mps).steer > .05
    line = MapPolylineV7(((16., -2.), (16., 2.)), "traffic_light_line")
    queue = replace(obs.obstacles[0], classification="moving_vehicle", velocity_xy=(1., 0.))
    stopped = replace(obs, obstacles=(queue,), map_polylines=obs.map_polylines + (line,))
    result = ManeuverPlannerV7().plan(stopped)
    assert result.legal_hold and result.maneuver == "wait"


def test_abort_steers_home_when_straight_braking_would_block_oncoming_lane():
    planner = ManeuverPlannerV7()
    assert planner.plan(_scene()).maneuver == "bypass-left"
    partial = _scene(distance=4., lateral=-1.1, speed=3.)
    opposing = ObstacleV7("approach", (25., -2.4), "moving_vehicle", math.pi,
                          velocity_xy=(-10., 0.))
    scene = replace(partial, obstacles=partial.obstacles + (opposing,))
    decision = planner.plan(scene)
    assert decision.maneuver == "abort" and decision.verified_return_or_abort
    assert 0. < decision.target_speed_mps < scene.speed_mps and decision.min_obb_gap_m >= .25
    u = PathConsistentTrackerV7().track(decision.trajectory_xy, scene.speed_mps,
                                        decision.target_speed_mps)
    assert u.brake > 0. and u.steer > .05
    refuge = _scene(distance=8., lateral=-.1, speed=1.)
    stop = planner.plan(replace(refuge, obstacles=refuge.obstacles + (
        replace(opposing, center_xy=(6., -3.4)),)))
    assert stop.maneuver == "abort" and stop.target_speed_mps == 0.
    assert stop.verified_return_or_abort and not stop.verified_progress_recovery


def test_follow_has_a_braking_reserve_and_failed_wait_is_not_certified():
    road = _scene()
    native = np.column_stack((np.arange(3., 19., 3.), np.zeros(6)))
    lead = ObstacleV7("slow", (13., 0.), "moving_vehicle", velocity_xy=(1., 0.))
    result = ManeuverPlannerV7().plan(replace(road, native_trajectory_xy=native, speed_mps=4.,
                                              obstacles=(lead,)))
    assert result.maneuver == "follow" and 0. < result.target_speed_mps < 6.
    assert result.verified_return_or_abort and result.min_obb_gap_m >= .25
    cross = ObstacleV7("cross", (6.5, -31.2), "moving_vehicle", math.pi/2, velocity_xy=(0., 12.))
    wait = ManeuverPlannerV7().plan(replace(road, speed_mps=6.5365, obstacles=(cross,)))
    assert wait.maneuver == "wait" and not wait.verified_return_or_abort
    assert wait.min_obb_gap_m < 0.

