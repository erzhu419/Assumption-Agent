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
from hegel_contingency.v7 import maneuver_planner as maneuvers
from hegel_contingency.v7.corridor import _bounds, _markings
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


def test_standstill_launch_after_braking_and_immediate_stop():
    tracker = PathConsistentTrackerV7()
    path = np.column_stack((np.arange(7.), np.zeros(7)))
    tracker.track(path, 0., 0.)
    launch = tracker.track(path, 0., 3.)
    assert launch.throttle >= .35 and launch.brake == 0.
    stop = tracker.track(path, 0., 0.)
    assert stop.brake == 1. and stop.throttle == 0.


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


def test_temporal_memory_suppresses_brief_stationary_velocity_spike_and_promotes_real_departure():
    parked = ObstacleV7("car", (8.3, 1.1), "stationary_vehicle")
    spike = replace(parked, classification="moving_vehicle", velocity_xy=(3., 0.))

    def observe(memory, vehicle, speed=0.):
        (actual,), _ = memory.update((vehicle,), (), speed)
        return actual

    def replay(second):
        memory = TemporalMemoryV7()
        assert observe(memory, parked) == parked
        assert observe(memory, second) == parked
        assert observe(memory, spike) == parked
        return memory

    memory = replay(spike)
    # Same odometry and emitted vehicle, but two moving ticks versus one.
    assert memory.temporal_memory_digest == replay(spike).temporal_memory_digest
    assert memory.temporal_memory_digest != replay(parked).temporal_memory_digest
    assert observe(memory, spike) == spike
    assert memory.update((), (), 0.) == ((), ())
    assert observe(memory, spike) == spike

    observe(memory, parked)
    fast = replace(spike, velocity_xy=(3.6, 0.))
    assert observe(memory, fast) == fast
    assert observe(memory, spike) == spike

    # Two 20 cm shifts exceed the original anchor despite a close frame-to-frame match.
    observe(memory, parked)
    shifted = replace(spike, center_xy=(8.5, 1.1))
    assert observe(memory, shifted) == replace(parked, center_xy=shifted.center_xy)
    departing = replace(spike, center_xy=(8.7, 1.1))
    assert observe(memory, departing) == departing

    # Ego motion alone moves the measured center by 40 cm over two ticks.
    observe(memory, parked)
    for x in (8.1, 7.9):
        measured = replace(spike, track_id="new-row", center_xy=(x, 1.1))
        assert observe(memory, measured, 4.) == replace(parked, track_id="new-row", center_xy=(x, 1.1))
    assert observe(memory, parked) == parked
    assert observe(memory, spike) == parked


@pytest.mark.parametrize("ego_speed", [0., 3.])
def test_temporal_memory_kinematic_velocity_floor_catches_underestimated_rear_approach(ego_speed):
    def replay(world_x):
        memory = TemporalMemoryV7()
        for tick, x in enumerate(world_x):
            center = (x - ego_speed * .05 * tick, -2.6)
            raw = ObstacleV7("rear", center, "moving_vehicle", velocity_xy=(2., 0.))
            (tracked,), _ = memory.update((raw,), (), ego_speed)
            if tick < 3:
                assert tracked == raw
            else:
                assert tracked.velocity_xy == pytest.approx((13.2, 0.))
        return raw, tracked, memory.temporal_memory_digest

    world_x = np.linspace(-21.8, -18.5, 6)
    raw, tracked, digest = replay(world_x)
    assert replay(world_x) == (raw, tracked, digest)
    world_x[1] += .1  # Change only an interior sample, keeping both endpoints and speed.
    assert replay(world_x)[2] != digest

    scene = _scene(distance=5.6, speed=ego_speed, divider="broken_divider")

    def plan(rear):
        return ManeuverPlannerV7().plan(replace(scene, obstacles=scene.obstacles + (rear,)))

    assert plan(raw).maneuver == "bypass-left"
    assert plan(tracked).maneuver == "wait"


@pytest.mark.parametrize("ego_speed", [0., 3.])
@pytest.mark.parametrize("world_speed", [0., 1.])
def test_temporal_memory_demotes_zero_displacement_noisy_moving_vehicle_to_stationary(
        ego_speed, world_speed):
    memory = TemporalMemoryV7()
    for tick in range(12):
        center = (-8.8 + (world_speed - ego_speed) * .05 * tick, -4.)
        raw = ObstacleV7("rear", center, "moving_vehicle", velocity_xy=(1.6, 0.))
        (tracked,), _ = memory.update((raw,), (), ego_speed)
        if tick < 5 or world_speed == 1.:
            assert tracked == raw
        else:
            assert tracked == replace(raw, classification="stationary_vehicle", velocity_xy=(0., 0.))


def test_temporal_memory_retains_near_end_map_truncation():
    memory = TemporalMemoryV7()
    # Equal centroids and far ends isolate the near-end coverage check.
    full = MapPolylineV7(((-10., 0.), (27., 0.), (29., 0.)), "centerline")
    short = replace(full, points_xy=((8., 0.), (9., 0.), (29., 0.)))
    memory.update((), (full,), 2.)
    for tick in range(1, 6):
        _, (current, remembered) = memory.update((), (short,), 2.)
        assert current is short
        assert remembered.points_xy[0, 0] == pytest.approx(-10. - .1*tick)
        assert remembered.confidence == pytest.approx(.8**tick)
    assert memory.update((), (short,), 2.)[1] == (short,)


def test_map_memory_deduplicates_full_replacement_but_keeps_truncated_tip():
    memory = TemporalMemoryV7()
    full = MapPolylineV7(((0., -1.75), (29., -1.75)), "double_solid")
    short = replace(full, points_xy=((0., -1.75), (26.5, -1.75)))
    memory.update((), (full,), 2.)
    assert memory.update((), (full,), 2.)[1] == (full,)

    for tick in range(1, 6):
        _, (current, remembered) = memory.update((), (short,), 2.)
        assert current is short
        assert remembered.points_xy[-1, 0] == pytest.approx(29. - .1*tick)
        assert remembered.confidence == pytest.approx(.8**tick)
    assert memory.update((), (short,), 2.)[1] == (short,)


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


def test_markings_retain_cyclic_folded_maptr_polylines():
    x = np.r_[np.arange(15., 30., .5), np.arange(-30., 15., .5)]
    lines = tuple(MapPolylineV7(_road_xy(x, y, 0.), kind) for y, kind in (
        (0., "centerline"), (-1.75, "broken_divider")))
    road = build_corridor(replace(_scene(), map_polylines=lines))
    assert maneuvers._road_support(road) == pytest.approx(29.5)

    crossing = MapPolylineV7(((10., -2.), (10.5, 2.)), "broken_divider")
    assert not list(_markings((crossing,), road.s, road.x, road.y, road.heading))


def test_camera_bounds_bridge_only_short_interior_occlusions():
    s = np.arange(0., 36.5, .5)
    zero = np.zeros_like(s)
    lines = (MapPolylineV7(((4., -1.5), (8., -1.5)), "double_solid"),
             MapPolylineV7(((4., 1.5), (8., 1.5)), "broken_divider"),
             MapPolylineV7(((18., -2.), (20., -2.)), "broken_divider"),
             MapPolylineV7(((18., 2.), (34., 2.)), "double_solid"),
             MapPolylineV7(((30.5, -2.), (33.9, -2.)), "broken_divider"))
    left, right, ll, lr, opp_l, opp_r = _bounds(lines, s, s, zero, zero)
    measured_or_bridged = (s <= 20.) | ((s >= 30.5) & (s <= 33.9))
    for bound in (left, right, ll, lr):
        assert np.isfinite(bound[measured_or_bridged]).all()
        assert np.isnan(bound[~measured_or_bridged]).all()
    assert [a[s == 13.].item() for a in (left, right, ll, lr)] == [-1.75, 1.75, -1.75, 1.75]
    gap = (s > 8.) & (s < 18.)
    assert opp_l[gap].all() and opp_r[gap].all()


@pytest.mark.parametrize("left,right,stray", [
    (-1.75, 1.75, .25),
    (-2.75, 1.75, .25),  # A narrower pair with the stray would also be valid.
    (-1.75, 1.75, .7),   # The nearest pair is too narrow even after filtering.
    (-.35, 3.15, .7),    # Only the near-edge fallback can form a valid pair.
])
def test_camera_bounds_select_valid_lane_despite_stray_divider(left, right, stray):
    lines = tuple(MapPolylineV7(((4., d), (29., d)), kind) for d, kind in (
        (left, "double_solid"), (right, "solid_boundary"), (stray, "broken_divider")))
    road = build_corridor(replace(_scene(length=29.), map_polylines=lines))
    assert maneuvers._road_support(road) == pytest.approx(29.)
    np.testing.assert_allclose(road.y_left_lane, left)
    np.testing.assert_allclose(road.y_right_lane, right)
    assert road.opposing_left.all() and not road.opposing_right.any()


def test_bounds_prefers_normal_width_pair_over_noisy_inner_duplicate():
    s = np.arange(0., 30.5, .5)
    zero = np.zeros_like(s)
    # The 2.53 m duplicate overlaps a 3.25 m lane. Beyond it only a 2.55 m lane remains.
    lines = (MapPolylineV7(((0., -1.09), (15., -1.09)), "double_solid"),
             MapPolylineV7(((0., -1.81), (15., -1.81)), "double_solid"),
             MapPolylineV7(((15.5, -1.11), (30., -1.11)), "double_solid"),
             MapPolylineV7(((0., 1.44), (30., 1.44)), "solid_boundary"))
    _, _, ll, lr, _, _ = _bounds(lines, s, s, zero, zero)
    np.testing.assert_allclose(ll, np.where(s <= 15., -1.81, -1.11))
    np.testing.assert_allclose(lr, 1.44)


def test_duplicate_double_solid_keeps_adjacent_lane_for_bypass():
    obs = _scene(distance=5.6, length=29.5)
    parked = replace(obs.obstacles[0], center_xy=(8.4, .75))
    # The two detections overlap from 5 m onward, alongside the parked car.
    lines = tuple(MapPolylineV7(((start, y), (29.5, y)), kind) for start, y, kind in (
        (0., .75, "centerline"), (0., 2.5, "solid_boundary"),
        (5., -.78, "double_solid"), (0., -1.07, "double_solid"),
        (0., -2.55, "centerline"), (0., -4.45, "solid_boundary")))
    obs = replace(obs, obstacles=(parked,), map_polylines=lines)
    road = build_corridor(obs)
    assert (road.y_left_road <= -4.3).all()
    plan = ManeuverPlannerV7().plan(obs)
    assert plan.maneuver == "bypass-left" and plan.maneuver_owner == "BYPASS_COMMITTED"


def test_sparse_gps_chord_follows_measured_bend_then_rejoins_route():
    gps = np.array([[1.37, -.05], [40.48, 26.85], [41.77, 42.96]])
    nav = NavigationIntentV7(4, tuple(gps[0]), gps)
    x = np.linspace(-22.3, 29.5, 41)
    y = .0068 * x**2
    lines = tuple(MapPolylineV7(np.column_stack((x, y + offset)), kind, .98)
                  for offset, kind in ((0., "centerline"), (-1.75, "broken_divider"),
                                       (1.75, "solid_boundary"), (-3.5, "centerline")))
    obs = replace(_scene(), navigation=nav, map_polylines=lines)
    road = build_corridor(obs)
    assert maneuvers._road_support(road) >= 28.
    assert np.interp(14., road.x, road.y) == pytest.approx(1.34, abs=.1)
    assert road.s[-1] > 59. and road.y[-1] > gps[1, 1]

    straight = MapPolylineV7(((0., 0.), (29.5, 0.)), "centerline", .98)
    for command in (1, 2):
        turn = build_corridor(replace(obs, navigation=replace(nav, command_near=command),
                                      map_polylines=(straight,)))
        assert np.interp(14., turn.x, turn.y) == pytest.approx(np.interp(14., *gps.T))


def test_missing_right_curb_only_allows_bypass_on_measured_left():
    obs = _scene(distance=5.6, length=29.5)
    parked = replace(obs.obstacles[0], center_xy=(8.4, .75))
    lines = tuple(MapPolylineV7(((0., y), (29.5, y)), kind, confidence)
                  for y, kind, confidence in (
                      (.75, "centerline", .99), (-1., "broken_divider", .92),
                      (-2.70, "centerline", .99), (-4.45, "broken_divider", .97)))
    obs = replace(obs, obstacles=(parked,), map_polylines=lines)
    road = build_corridor(obs)
    assert maneuvers._road_support(road) == pytest.approx(29.5)
    assert (road.y_left_road <= -4.4).all()
    np.testing.assert_allclose(road.y + road.y_right_lane, 2.5)
    np.testing.assert_array_equal(road.y_right_road, road.y_right_lane)
    assert not road.opposing_right.any()
    plan = ManeuverPlannerV7().plan(obs)
    assert plan.maneuver == "bypass-left" and plan.maneuver_owner == "BYPASS_COMMITTED"

    left = replace(parked, track_id="left", center_xy=(8.4, -2.70))
    blocked = replace(obs, obstacles=(parked, left))
    assert ManeuverPlannerV7().plan(blocked).maneuver == "wait"


def test_offset_gps_route_keeps_lane_when_left_divider_reaches_route():
    # GPS runs at y=0.05, 1.3 m left of the detected lane center.
    obs = _scene(distance=5.6, lateral=-.05, length=29.5)
    parked = replace(obs.obstacles[0], center_xy=(8.4, 1.35))
    lines = (MapPolylineV7(((0., 1.35), (29.5, 1.35)), "centerline", .98),
             MapPolylineV7(((0., -.35), (4.5, .05), (8., .05), (20., -.35), (29.5, -.35)),
                           "broken_divider", .98),
             MapPolylineV7(((0., 3.05), (29.5, 3.05)), "solid_boundary", .98),
             MapPolylineV7(((0., -2.2), (29.5, -2.2)), "centerline", .98))
    obs = replace(obs, obstacles=(parked,), map_polylines=lines)
    road = build_corridor(obs)
    assert maneuvers._road_support(road) == pytest.approx(29.5)
    np.testing.assert_allclose(road.y + road.y_right_lane, 3.05)
    divider = np.interp(road.s, *np.asarray(lines[1].points_xy).T)
    np.testing.assert_allclose(road.y + road.y_left_lane, divider, atol=1.e-9)
    plan = ManeuverPlannerV7().plan(obs)
    assert plan.maneuver == "bypass-left" and plan.maneuver_owner == "BYPASS_COMMITTED"

    # Isolate bracketing before fusion, with the divider on the route at 4.5 m.
    s = np.array([0., 4.5, 29.5])
    left, _, ll, lr, _, _ = _bounds(lines, s, s, np.full_like(s, .05), np.zeros_like(s))
    np.testing.assert_allclose(ll, [-.4, 0., -.4], atol=1.e-9)
    np.testing.assert_allclose(lr, 3.)
    np.testing.assert_allclose(left, [-4.1, -4.5, -4.1])


def test_nearest_center_closes_inferred_left_even_with_adjacent_center():
    lines = tuple(MapPolylineV7(((0., y), (29.5, y)), kind) for y, kind in (
        (-1.75, "centerline"), (.2, "centerline"), (1.7, "double_solid"), (3.45, "centerline")))
    road = build_corridor(replace(_scene(length=29.5), map_polylines=lines))
    np.testing.assert_allclose(road.y, .1)
    np.testing.assert_allclose(road.y + road.y_left_lane, -1.3)
    np.testing.assert_array_equal(road.y_left_road, road.y_left_lane)
    np.testing.assert_allclose(road.y + road.y_right_road, 5.2)
    assert not road.opposing_left.any() and road.opposing_right.all()


def test_inferred_edge_keeps_adjacent_lane_when_double_solid_is_visible():
    lines = tuple(MapPolylineV7(((0., y), (29.5, y)), kind, confidence)
                  for y, kind, confidence in (
                      (0., "centerline", .99), (-1.15, "double_solid", .91),
                      (1.28, "solid_boundary", .53), (-3.5, "centerline", .97)))
    obs = replace(_scene(length=29.5), map_polylines=lines)
    road = build_corridor(obs)
    np.testing.assert_allclose(road.y_left_lane, -1.28)
    assert (road.y_left_road <= -4.5).all() and road.opposing_left.all()

    no_divider = tuple(line for line in lines if line.kind != "double_solid")
    closed = build_corridor(replace(obs, map_polylines=no_divider))
    np.testing.assert_array_equal(closed.y_left_road, closed.y_left_lane)
    assert not closed.opposing_left.any()


def test_centerline_without_dividers_has_no_road_support():
    center = MapPolylineV7(((0., .75), (29.5, .75)), "centerline")
    road = build_corridor(replace(_scene(length=29.5), map_polylines=(center,)))
    assert maneuvers._road_support(road) == 0.
    for bound in (road.y_left_lane, road.y_right_lane, road.y_left_road, road.y_right_road):
        assert np.isnan(bound).all()


@pytest.mark.parametrize("first", [2.5, 6., 7.5])
def test_camera_bounds_backfill_only_missing_near_bumper_bracket(first):
    # Individual markings extend to the axle before forming a usable pair.
    lines = tuple(MapPolylineV7(((0., 1.2*d), (first-.5, 1.2*d), (first, 1.75*d), (29., 1.75*d)),
                                "double_solid") for d in (-1., 1.))
    road = build_corridor(replace(_scene(), map_polylines=lines))
    assert maneuvers._road_support(road) == pytest.approx(29.)
    seen = road.s <= 29. + 1.e-9
    for bound in (road.y_left_lane, road.y_right_lane, road.y_left_road, road.y_right_road):
        np.testing.assert_allclose(np.abs(bound[seen]), 1.75)
        assert np.isnan(bound[~seen]).all()
    assert road.opposing_left[seen].all() and road.opposing_right[seen].all()


def test_camera_half_lane_backfills_only_within_near_blind_spot():
    s = np.arange(0., 30.5, .5)
    zero = np.zeros_like(s)
    for start in (8.5, 9.):
        lines = tuple(MapPolylineV7(((start, y), (29.5, y)), kind) for y, kind in (
            (0., "centerline"), (-1.28, "broken_divider")))
        left, right, _, _, _, _ = _bounds(lines, s, s, zero, zero)
        supported = (s <= 29.5) & ((s >= start) | (start <= 8.5))
        np.testing.assert_allclose(left[supported], -1.28)
        np.testing.assert_allclose(right[supported], 1.28)
        assert np.isnan(left[~supported]).all() and np.isnan(right[~supported]).all()

        narrow = MapPolylineV7(((start, -1.18), (29.5, -1.18)), "double_solid")
        left, right, _, _, _, _ = _bounds((lines[0], narrow), s, s, zero, zero)
        assert np.isnan(left).all() and np.isnan(right).all()


@pytest.mark.parametrize("kind", ["stop_sign_line", "traffic_light_line"])
@pytest.mark.parametrize("near,far,confidence,hold", [
    (5., 12., .8, False), (-2., 2., .38, False), (-2., 2., .8, True),
])
def test_stop_line_requires_confidence_and_route_overlap(kind, near, far, confidence, hold):
    obs = _scene()  # A stopped ego behind a queued vehicle also responds to a light line.
    line = MapPolylineV7(((8., near), (8., far)), kind, confidence)
    road = build_corridor(replace(obs, map_polylines=obs.map_polylines + (line,)))
    assert road.legal_hold is hold


def test_short_bev_stages_inside_six_metres_on_continuing_route():
    obs = replace(_scene(distance=5.6), map_polylines=_scene(length=24.).map_polylines)
    approach = ManeuverPlannerV7().plan(obs)
    assert approach.maneuver == "follow" and approach.verified_return_or_abort
    assert 5.2 <= approach.min_obb_gap_m + 2.4 < 6.


def test_return_and_follow_target_measured_home_lane_center_under_gps_drift():
    # The home lane drifts left of the GPS chord before the return.
    lines = (MapPolylineV7(((0., -5.25), (40., -5.25)), "solid_boundary"),
             MapPolylineV7(((0., -1.75), (20., -2.45), (40., -2.45)), "broken_divider"),
             MapPolylineV7(((0., 1.75), (20., .85), (40., .85)), "solid_boundary"))
    obs = replace(_scene(), map_polylines=lines)
    road = build_corridor(obs)
    i = np.searchsorted(road.s, 20.)
    assert (road.y_left_lane[i], road.y_right_lane[i]) == pytest.approx((-2.45, .85))
    bypass = ManeuverPlannerV7().plan(obs, road=road)
    assert bypass.maneuver == "bypass-left" and bypass.verified_return_or_abort
    station, lateral = road.project(bypass.trajectory_xy)
    end = road.obstruction_end_s + 3. + maneuvers._RETURN_LENGTH
    np.testing.assert_allclose(lateral[station >= end], -.8)

    # Ego starts inside the lane, but the native path along the GPS chord clips the left edge.
    lines = (MapPolylineV7(((0., -1.25), (30., -1.25)), "solid_boundary"),
             MapPolylineV7(((0., 1.85), (30., 1.85)), "solid_boundary"))
    native = _road_xy(np.arange(3., 19., 3.), -.35, 0.)
    obs = replace(_scene(lateral=.35, speed=4.), obstacles=(), map_polylines=lines,
                  native_trajectory_xy=native)
    road = build_corridor(obs)
    assert (road.y_left_lane[0], road.y_right_lane[0]) == pytest.approx((-.9, 2.2))
    follow = ManeuverPlannerV7().plan(obs, road=road)
    assert follow.maneuver == "follow" and follow.verified_return_or_abort
    assert 0. < follow.target_speed_mps < 6.
    station, lateral = road.project(follow.trajectory_xy)
    np.testing.assert_allclose(lateral[station >= maneuvers._RETURN_LENGTH], .65)


def test_compact_return_and_braking_refuge_fit_measured_bev():
    scene = _scene(distance=5.3)
    obs = replace(scene, obstacles=(replace(scene.obstacles[0], length_m=5.4),),
                  map_polylines=_scene(length=28.5).map_polylines)
    road = build_corridor(obs)
    assert (road.obstruction_start_s, road.obstruction_end_s) == pytest.approx((6., 11.4))
    support = maneuvers._road_support(road)
    assert support == pytest.approx(28.5)
    plan = ManeuverPlannerV7().plan(obs)
    assert plan.maneuver == "bypass-left" and plan.maneuver_owner == "BYPASS_COMMITTED"
    assert plan.verified_return_or_abort and "nominal:return" in plan.contingencies
    assert plan.min_obb_gap_m >= .25
    clear = road.obstruction_end_s + 3.
    station, lateral = road.project(plan.trajectory_xy)
    np.testing.assert_allclose(lateral[station >= clear + 9.5], 0., atol=1.e-8)
    tail = maneuvers.brake_distances(plan.target_speed_mps, np.array([6.])).max()
    assert clear + 9.5 + tail + 2.4 <= support < clear + 11.5 + tail + 2.4


@pytest.mark.parametrize("support,expected", [(29., 9.5), (29.5, 11.5)])
def test_bypass_stops_after_first_verified_length(support, expected):
    obs = _scene(distance=5.6, length=support)
    with patch.object(maneuvers, "_screen", wraps=maneuvers._screen) as screen:
        plan = ManeuverPlannerV7().plan(obs)
    assert plan.maneuver == "bypass-left" and plan.verified_return_or_abort
    assert {call.kwargs["return_length"] for call in screen.call_args_list} == {expected}


@pytest.mark.parametrize("speed", [0., .9, 1.8])
def test_active_bypass_keeps_three_mps_when_remaining_departure_is_too_sharp(speed):
    heading = .18
    forward = np.array([math.cos(heading), math.sin(heading)])
    right = np.array([-forward[1], forward[0]])
    route = np.array([[0., 0.], 28. * forward])
    nav = NavigationIntentV7(4, tuple(route[-1]), route)
    lines = tuple(MapPolylineV7(route + d*right, kind) for d, kind in (
        (-5.25, "solid_boundary"), (-2.3, "double_solid"), (1.75, "solid_boundary")))
    car = ObstacleV7("block", tuple(7.7*forward + .2*right), "stationary_vehicle",
                     heading, length_m=5., occluder_capable=True)
    obs = ObservationV7(speed, np.zeros((6, 2)), nav, (car,), lines, capture_frame=1)
    road = build_corridor(obs)
    assert road.heading[0] > .15
    assert maneuvers._road_support(road) == pytest.approx(28.)
    assert (road.obstruction_start_s, road.obstruction_end_s) == pytest.approx((5.2, 10.2))

    planner = ManeuverPlannerV7()
    first = planner.plan(obs, road=road)
    assert first.maneuver == "bypass-left" and first.maneuver_owner == "BYPASS_COMMITTED"
    assert first.target_speed_mps == 3.

    # Freeze perception and advance odometry so the 7.5 m departure shrinks to 6.3 m.
    next_obs = replace(obs, distance_m=1.2 / forward[0], capture_frame=2)
    second = planner.plan(next_obs, road=road)
    assert second.maneuver == "bypass-left" and second.maneuver_owner == "BYPASS_COMMITTED"
    assert second.target_speed_mps == 3. and second.verified_return_or_abort


def test_bounded_bev_stages_then_commits_with_verified_return():
    planner = ManeuverPlannerV7()
    lines = _scene(length=29.5).map_polylines
    far = replace(_scene(distance=1.), map_polylines=lines)
    road = build_corridor(far)
    assert road.obstruction_start_s == pytest.approx(10.6)
    assert maneuvers._road_support(road) == pytest.approx(29.5)
    approach = planner.plan(far)
    assert approach.maneuver == "follow" and approach.maneuver_owner == "NATIVE"
    assert approach.target_speed_mps > 0. and approach.verified_return_or_abort
    # On this straight path the minimum box gap plus the front overhang is axle standoff.
    assert approach.min_obb_gap_m + 2.4 >= 5.2
    assert ManeuverPlannerV7().plan(replace(far, speed_mps=6.)).maneuver == "wait"
    # A crossing at six seconds clears the initial pose but conflicts with every approach.
    cross = ObstacleV7("cross", (3.7, -30.), "moving_vehicle", math.pi/2, velocity_xy=(0., 5.))
    conflict = replace(far, obstacles=far.obstacles + (cross,))
    assert ManeuverPlannerV7().plan(conflict).maneuver == "wait"

    staged = replace(_scene(distance=5.6), map_polylines=lines)
    road = build_corridor(staged)
    assert road.obstruction_start_s == pytest.approx(6.)
    bypass = planner.plan(staged)
    assert bypass.maneuver == "bypass-left" and bypass.maneuver_owner == "BYPASS_COMMITTED"
    assert bypass.verified_return_or_abort and "nominal:return" in bypass.contingencies
    end = road.obstruction_end_s + 3. + maneuvers._RETURN_LENGTH
    tail = maneuvers.brake_distances(bypass.target_speed_mps, np.array([6.])).max()
    assert end + 2.4 + tail <= maneuvers._road_support(road)


@pytest.mark.parametrize("lead_speed", [7., 3.])
def test_native_moving_traffic_no_spurious_wait(lead_speed):
    # With the slower lead, the old weak-brake tail conflicts only after 3 s.
    path = _road_xy(np.arange(1, 7) * 3.25, 0., 0.)
    lead = ObstacleV7("lead", (16., 0.), "moving_vehicle", velocity_xy=(lead_speed, 0.))
    obs = replace(_scene(speed=6.5), native_trajectory_xy=path, obstacles=(lead,))
    assert not build_corridor(obs).native_corridor_blocked
    plan = ManeuverPlannerV7().plan(obs)
    assert plan.maneuver == "native" and plan.target_speed_mps == 6.5
    np.testing.assert_array_equal(plan.trajectory_xy, path)
    assert PathConsistentTrackerV7().track(plan.trajectory_xy, 6.5).brake == 0.


@pytest.mark.parametrize("distance,speed", [(25., 6.), (25., .5), (10., 6.)])
def test_unobstructed_junction_left_turn_preserves_native(distance, speed):
    obs = _scene(curvature=-.02, speed=speed)
    path = _road_xy(np.arange(1, 7) * (.5 * speed), 0., -.02)
    car = ObstacleV7("oncoming", (distance, 0.), "moving_vehicle", math.pi, velocity_xy=(-10., 0.))
    obs = replace(obs, navigation=replace(obs.navigation, command_near=1),
                  native_trajectory_xy=path, obstacles=(car,), map_polylines=())
    road = build_corridor(obs)
    assert road.navigation_valid and not road.native_corridor_blocked and not road.legal_hold
    assert np.isnan(road.y_left_road).all() and np.isnan(road.y_right_road).all()
    plan = ManeuverPlannerV7().plan(obs)
    assert plan.maneuver == "native" and plan.maneuver_owner == "NATIVE"
    np.testing.assert_array_equal(plan.trajectory_xy, path)
    assert plan.target_speed_mps == pytest.approx(speed, rel=.001)


@pytest.mark.parametrize("kind", ["pedestrian", "cyclist", "traffic_cone"])
def test_open_native_checks_visible_hazards_through_point_eight_seconds(kind):
    # The short reference leaves no verified corridor beyond the cone.
    path = _road_xy(np.arange(1, 7) * 2.5, 0., 0.)
    actor = ObstacleV7("hazard", (6.65, 0.), kind, length_m=.6, width_m=.6)
    obs = replace(_scene(length=8., speed=5.), native_trajectory_xy=path,
                  obstacles=(actor,), map_polylines=())
    assert not build_corridor(obs).native_corridor_blocked
    assert ManeuverPlannerV7().plan(obs).maneuver == "wait"
    later = replace(obs, obstacles=(replace(actor, center_xy=(7.2, 0.)),))
    assert ManeuverPlannerV7().plan(later).maneuver == "native"


def test_short_horizon_35m_return_not_rejected():
    obs = _scene(kind="traffic_cone", distance=6.775, lateral=-2., speed=4.5,
                 divider="broken_divider", length=34.)
    road = build_corridor(obs)
    clear = road.obstruction_end_s + 3.
    assert clear + maneuvers._RETURN_LENGTH == pytest.approx(22.)
    assert maneuvers._road_support(road) == pytest.approx(34.)
    # Pin the fast candidate so a slower fallback cannot mask a rejected return.
    paths = maneuvers._screen(road, obs.speed_mps, obs.obstacles, 5., clear, False, -2.8)
    assert paths and all(-3.8 <= path.offset <= -1.8 for path in paths)
    path = next(p for p in paths if p.offset == -2. and p.target == 6.5)
    assert maneuvers._motion(obs.speed_mps, path.target, 6.)[0] > path.arc[-1]

    def verify(corridor, actors):
        return maneuvers._verify_pass(path, corridor, obs.speed_mps, actors, clear,
                                      -1., 34., None, 0.)

    assert verify(road, obs.obstacles) is not None
    short = replace(road, y_left_road=np.where(road.s <= 26., road.y_left_road, np.nan))
    assert verify(short, obs.obstacles) is None
    # A car crossing the stopped pose at 6 s must still invalidate the pass.
    cross = ObstacleV7("cross", (27., -30.), "moving_vehicle", math.pi/2, velocity_xy=(0., 5.))
    assert verify(road, obs.obstacles + (cross,)) is None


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


def test_aborting_in_adjacent_lane_recovers_to_home_lane():
    def parked(distance, lateral):
        obs = _scene(distance=distance, lateral=lateral, divider="broken_divider", length=39.)
        # The parked car is 1.7 m to the right of the route center, near the curb.
        car = replace(obs.obstacles[0], center_xy=(14. - distance, 1.7 - lateral))
        return replace(obs, obstacles=(car,))

    planner = ManeuverPlannerV7()
    assert planner.plan(parked(0., 0.)).maneuver == "bypass-left"
    stopped = parked(14.65, -1.8)
    assert stopped.obstacles[0].center_xy[0] == pytest.approx(-.65)
    road = build_corridor(stopped)
    assert road.l0 == pytest.approx(-1.8) and not road.native_corridor_blocked
    abort = planner.plan(replace(stopped, map_polylines=()))
    assert abort.maneuver_owner == "ABORTING" and not abort.verified_progress_recovery
    for tick in (1, 2):
        plan = planner.plan(replace(stopped, capture_frame=stopped.capture_frame + tick))
        assert plan.maneuver == "return" and plan.maneuver_owner == "RETURNING"
        assert plan.verified_return_or_abort and not plan.verified_progress_recovery
        assert plan.min_obb_gap_m >= .25 and plan.target_speed_mps > 0.
        u = PathConsistentTrackerV7().track(plan.trajectory_xy, 0., plan.target_speed_mps)
        assert u.throttle > 0. and u.brake == 0. and u.steer > 0.
    home = parked(27., 0.)
    done = planner.plan(home)
    assert done.maneuver_owner == "NATIVE" and done.verified_progress_recovery
    assert not planner.plan(home).verified_progress_recovery


def _stopped_opposing_return_scene(parked):
    scene = _scene(lateral=-1.3, length=29.)
    # The divider is 1.1 m left of the route, 0.2 m right of ego.
    lines = tuple(MapPolylineV7(((0., .2), (29., .2)), line.kind)
                  if line.kind == "double_solid" else line for line in scene.map_polylines)
    return replace(scene, obstacles=(parked,), map_polylines=lines)


def test_stopped_opposing_return_escapes_only_a_projected_oncoming_car():
    parked = ObstacleV7("parked", (-1.12, 2.8), "stationary_vehicle", length_m=4.)
    obs = _stopped_opposing_return_scene(parked)
    road = build_corridor(obs)
    assert (road.l0, road.obstruction_end_s, maneuvers._road_support(road)) == pytest.approx(
        (-1.3, .88, 29.))
    assert not road.native_corridor_blocked and road.opposing_left[0]
    assert road.y_left_lane[0] == pytest.approx(-1.1)

    planner = ManeuverPlannerV7()
    planner.maneuver_owner = "RETURNING"
    plan = planner.plan(obs)
    assert plan.maneuver == "return" and plan.maneuver_owner == "RETURNING"
    assert plan.target_speed_mps > 0. and plan.verified_return_or_abort
    assert plan.min_obb_gap_m >= .25
    assert plan.contingencies == ("nominal:return", "opposing:escape")
    station, lateral = road.project(plan.trajectory_xy)
    np.testing.assert_allclose(lateral[station >= maneuvers._RETURN_LENGTH], .325)

    # A detection on the same approach participates in the full nominal SAT check.
    car = ObstacleV7("oncoming", (29., -1.55), "moving_vehicle", math.pi, velocity_xy=(-10., 0.))
    blocked = planner.plan(replace(obs, obstacles=(parked, car)))
    assert blocked.maneuver == "abort" and blocked.target_speed_mps == 0.
    assert "opposing:escape" not in blocked.contingencies

    # A pedestrian emerging from a longer vehicle is an independent conflict.
    van = replace(parked, center_xy=(.2, 2.8), length_m=4.98, occluder_capable=True)
    assert maneuvers._occlusion(road, (van,))[0] == pytest.approx(3.09)
    obscured = planner.plan(replace(obs, obstacles=(van,)))
    assert "opposing:escape" not in obscured.contingencies


def test_passed_parked_car_does_not_spawn_pedestrian_inside_ego_during_return():
    # 25753 at 53.3 m. The emergence point is alongside ego, behind its front bumper.
    parked = ObstacleV7("parked", (-1.61, 2.8), "stationary_vehicle", length_m=4.98,
                        occluder_capable=True)
    obs = _stopped_opposing_return_scene(parked)
    road = build_corridor(obs)
    assert road.obstruction_end_s + .4 == pytest.approx(1.28)
    assert maneuvers._occlusion(road, obs.obstacles) is None

    planner = ManeuverPlannerV7()
    planner.maneuver_owner = "RETURNING"
    plan = planner.plan(obs, road=road)
    assert plan.maneuver == "return" and plan.verified_return_or_abort
    assert plan.contingencies == ("nominal:return", "opposing:escape")
    assert plan.target_speed_mps > 0. and plan.min_obb_gap_m >= .25
    station, lateral = road.project(plan.trajectory_xy)
    settled = station >= maneuvers._RETURN_LENGTH
    np.testing.assert_allclose(lateral[settled], .325)
    assert maneuvers._inside_lane(road, station[settled], lateral[settled], 0.)
    # At handoff the ego is centered between the markings while GPS is still offset.
    home = replace(_scene(distance=12., lateral=.325, length=29.), obstacles=(),
                   map_polylines=_scene(length=29.).map_polylines[:3])
    assert planner.plan(home).maneuver_owner == "NATIVE"


def test_return_holds_measured_offset_until_rear_clears_bumper():
    scene = _scene(lateral=-.9, divider="broken_divider", length=29.)
    parked = ObstacleV7("parked", (-.1, 2.26), "stationary_vehicle", length_m=4.)
    obs = replace(scene, obstacles=(parked,))
    road = build_corridor(obs)
    planner = ManeuverPlannerV7()
    planner.maneuver_owner = "RETURNING"
    for frame in (1, 2):
        plan = planner.plan(replace(obs, capture_frame=frame))
        assert plan.maneuver == "return" and plan.maneuver_owner == "RETURNING"
        assert plan.verified_return_or_abort and plan.target_speed_mps > 0. and plan.min_obb_gap_m >= .25
        station, lateral = road.project(plan.trajectory_xy)
        np.testing.assert_allclose(lateral[station <= road.obstruction_end_s + 2.6], road.l0, atol=1.e-8)
        assert lateral[-1] == pytest.approx(0.)


def test_already_offset_abort_holds_lane_and_passes_obstacle():
    def parked(distance, lateral):
        obs = _scene(distance=distance, lateral=lateral, divider="broken_divider")
        car = replace(obs.obstacles[0], center_xy=(14. - distance, 1.6 - lateral))
        return replace(obs, obstacles=(car,))

    planner = ManeuverPlannerV7()
    assert planner.plan(parked(0., 0.)).maneuver == "bypass-left"
    stopped = parked(6.5, -1.9)
    road = build_corridor(stopped)
    assert stopped.speed_mps == 0. and stopped.obstacles[0].center_xy == (7.5, 3.5)
    assert road.l0 == pytest.approx(-1.9) and road.native_corridor_blocked
    assert planner.plan(replace(stopped, map_polylines=())).maneuver_owner == "ABORTING"

    plan = planner.plan(replace(stopped, capture_frame=stopped.capture_frame + 1))
    assert plan.maneuver == "bypass-left" and plan.maneuver_owner == "BYPASS_COMMITTED"
    assert plan.verified_return_or_abort and not plan.verified_progress_recovery
    assert plan.target_speed_mps > 0. and plan.min_obb_gap_m >= .25
    station, lateral = road.project(plan.trajectory_xy)
    np.testing.assert_allclose(lateral[station <= road.obstruction_end_s + 3.], road.l0, atol=1e-8)
    assert lateral[-1] == pytest.approx(0.)
    merge = planner.plan(parked(21., -1.9))
    assert merge.maneuver == "return" and merge.verified_return_or_abort
    done = planner.plan(parked(34., 0.))
    assert done.maneuver_owner == "NATIVE" and done.verified_progress_recovery


def test_stopped_abort_can_retry_a_blocked_pass_or_escape_to_refuge():
    planner = ManeuverPlannerV7()
    assert planner.plan(_scene()).maneuver == "bypass-left"
    partial = _scene(distance=9., lateral=-2.8)
    assert planner.plan(replace(partial, map_polylines=())).maneuver == "abort"
    retry = planner.plan(partial)
    assert retry.maneuver == "bypass-left" and retry.verified_return_or_abort
    assert not retry.verified_progress_recovery

    # This short stretch supports a low-speed escape but not a full return.
    short = replace(_scene(distance=10., lateral=-1.8, length=12.), obstacles=())
    line = MapPolylineV7(((8., -2.), (8., 2.)), "stop_sign_line")
    hold = planner.plan(replace(short, map_polylines=short.map_polylines + (line,)))
    assert hold.legal_hold and hold.target_speed_mps == 0. and not hold.verified_progress_recovery
    escape = planner.plan(short)
    assert escape.maneuver == "abort" and escape.target_speed_mps in (2., 3.)
    assert escape.verified_return_or_abort and not escape.verified_progress_recovery
    # Losing sight of the blocker and steering home before its original far
    # edge is a retreat, even if the return trajectory itself was verified.
    retreat = replace(_scene(distance=11., lateral=-1.2, divider="broken_divider"), obstacles=())
    assert planner.plan(retreat).maneuver == "return"
    home = planner.plan(replace(_scene(distance=15.), obstacles=()))
    assert home.maneuver_owner == "NATIVE" and not home.verified_progress_recovery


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
                  _scene(distance=5.6, length=24.), replace(obs, obstacles=obs.obstacles + (second,))):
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


def test_route_horizon_starts_at_ego_after_passed_waypoints():
    planner = _Replay(True)
    sensors = dict(GPS=np.zeros(2), IMU=np.zeros(7))
    target = (10., 0.)
    planner.route = [((0., -x), 4) for x in (-42., 10., 50., 90.)]
    points = live._route_local(planner, sensors, target)
    nav = NavigationIntentV7(4, target, points)
    assert nav.navigation_waypoints_local[-1][0] == pytest.approx(65.)
    assert build_corridor(replace(_scene(), navigation=nav)).navigation_valid is True
    planner.route.insert(0, ((0., 60.), 4))
    assert live._route_local(planner, sensors, target) == points
    planner.route = planner.route[:2]
    assert live._route_local(planner, sensors, target) == (target,)


def test_route_gps_fuses_stationary_noise_and_moving_odometry(tmp_path):
    config = tmp_path / "native.json"
    config.write_text(json.dumps(dict(arm="VAD_NATIVE")))
    backend = _Replay(True)
    agent = live.HegelB2DV7VadAgent()
    agent.setup(str(config), vad_backend=backend)
    compass = math.atan2(3., 4.)
    forward, right = np.array([.6, -.8]), np.array([.8, .6])
    backend.route = [(x * forward, 4) for x in (-4., 20., 90.)]

    def observe(tick, gps, speed):
        sensors = dict(GPS=gps, IMU=[0.]*6 + [compass], SPEED=speed)
        ns = tick * live._TICK_NS
        inputs, obs = agent._observe(sensors, ns, tick, backend.infer(sensors, ns, 0.))
        np.testing.assert_array_equal(inputs["GPS"], gps)
        return obs.navigation.navigation_waypoints_local[1]

    np.testing.assert_allclose(observe(0, np.zeros(2), 0.), (20., 0.), atol=1.e-12)
    np.testing.assert_allclose(observe(1, right, 0.), (20., -.15))
    np.testing.assert_allclose(observe(2, -right, 0.), (20., .0225))
    # Two ticks at 10 m/s advance one metre along (+sin, -cos), with new lateral noise.
    lateral = .15 - .85 * .0225
    np.testing.assert_allclose(observe(4, forward + right, 10.), (19., -lateral))
    np.testing.assert_allclose(agent._gps_pos, forward + lateral * right)
    observe(5, 12. * forward, 0.)
    np.testing.assert_allclose(agent._gps_pos, 12. * forward)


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
                               [65. if has_route else 20., 0.], atol=1.e-10)
    assert row["corridor_summary"] == dict(
        navigation_valid=True, road_support_m=pytest.approx(60. if has_route else 20.),
        yl_road_0=-5.25, yl_lane_0=-1.75, yr_lane_0=1.75, yr_road_0=1.75,
        yl_road_20=-5.25, yr_lane_20=1.75, valid_frac=1.,
        l0=0., native_corridor_blocked=True, obstruction_start_s=11.6, obstruction_end_s=16.4,
        n_map_lines=3, map_s_max=60.)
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
    assert p95 < 20.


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
    road = _scene(divider="solid_boundary")
    native = np.column_stack((np.arange(3., 19., 3.), np.zeros(6)))
    lead = ObstacleV7("slow", (13., 0.), "moving_vehicle", velocity_xy=(1., 0.))
    traffic = replace(road, native_trajectory_xy=native, speed_mps=4., obstacles=(lead,))
    assert ManeuverPlannerV7().plan(traffic).maneuver == "native"
    # A blocked corridor with no passing lane still needs a safe follow option.
    block = replace(road.obstacles[0], center_xy=(24., 0.))
    result = ManeuverPlannerV7().plan(replace(traffic, obstacles=(lead, block)))
    assert result.maneuver == "follow" and 0. < result.target_speed_mps < 6.
    assert result.verified_return_or_abort and result.min_obb_gap_m >= .25
    cross = ObstacleV7("cross", (6.5, -31.2), "moving_vehicle", math.pi/2, velocity_xy=(0., 12.))
    wait = ManeuverPlannerV7().plan(replace(road, speed_mps=6.5365, obstacles=(cross,)))
    assert wait.maneuver == "wait" and not wait.verified_return_or_abort
    assert wait.min_obb_gap_m < 0.

