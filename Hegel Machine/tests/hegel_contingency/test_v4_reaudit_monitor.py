"""Adversarial F08 monitor decisions, including feedback and actuation delay."""
from collections import deque

import pytest

from hegel_contingency import contingency_arms as arms
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.track_s import TrackSConfig, TrackSObservation
from test_v4_p0_phys_exec import drive
from test_v4_turn4_executor_audit import _predictive
from test_v4_turn4_repairs import _crossing_track, _monitor_probe, _monitor_step, matrix


@pytest.mark.parametrize("kind,edge", [
    ("vehicle", 2.15), ("occluder", 2.15), ("pedestrian", 1.55), ("cyclist", 1.65),
])
def test_p0_01_prefilter_uses_each_closed_swept_corridor(kind, edge):
    for y, expected in ((edge, True), (-edge, True), (edge + .001, False)):
        actor = dict(kind=kind, gap_m=18.65, lateral_m=y, speed_mps=0.)
        obs = TrackSObservation.from_step(_monitor_step(0, [actor], rear=None))
        assert arms._predictive_monitor_prefilter(obs, None, TrackSConfig()) is expected


def _advance(speed, accel):
    # Integrate only the moving part of the 50 ms interval at the last stop.
    duration = min(.05, speed / -accel) if accel < 0. else .05
    return max(0., speed + accel * duration), duration * (speed + .5 * accel * duration)


def _approach_until_stopped(kind, gap, y, lead_speed, rear_gap):
    worker = _predictive("B0_emg")
    config = worker.executor.config
    delay = deque([0.] * round(config.ego_delay_s / .05))
    rear = matrix._GapFollower(config.follower_delay_s)
    speed, accel, rear_speed = 13., 0., 14.
    minimum = gap
    for tick in range(100):
        lead = dict(kind=kind, gap_m=gap, lateral_m=y, speed_mps=lead_speed)
        row = drive(worker, _monitor_step(tick, [lead], rear_gap, speed, accel, rear_speed))
        if tick == 0:
            first = row
        applied = row["u_applied"]
        delay.append(3. * applied["throttle"] - config.ego_brake_mps2 * applied["brake"])
        next_speed, dx = _advance(speed, delay.popleft())
        lead_speed, lead_dx = _advance(lead_speed, -6.)
        if rear_gap is not None:
            rear_speed = rear.step(speed, rear_gap)
            rear_gap += dx - .05 * rear_speed
        gap += lead_dx - dx
        minimum = min(minimum, gap)
        assert gap > 0., (tick, gap)
        if next_speed == lead_speed == 0.:
            return first, minimum
        speed, accel = next_speed, (next_speed - speed) / .05
    pytest.fail("vehicles did not come to rest")


@pytest.mark.parametrize("kind", ["vehicle", "occluder"])
def test_p0_01_lone_stationary_solid_at_201_cm_brakes_in_time(kind):
    row, minimum = _approach_until_stopped(kind, 18.65, 2.01, 0., None)
    assert row["monitor_record"]["prefilter_triggered"]
    assert row["u_base"]["brake"] == 0. and row["u_selected"]["brake"] == 1.
    assert row["monitor_record"]["front_margin_m"] > 0. and minimum > 0.


def test_stationary_lead_keeps_clearance_through_queued_brake_relaxation():
    # With six delayed commands, holding the measured -6 m/s² instead of
    # accounting for the weaker brakes in flight caused contact at tick 53.
    row, minimum = _approach_until_stopped("vehicle", 18.2, 0., 0., None)
    assert row["u_applied"]["brake"] == 1.
    assert minimum > 0.

    # An actuator override must enter the queue in place of the offer.
    worker = _predictive("B0_emg")
    offer = worker.handle(_monitor_step(0, [], rear=None))
    assert not worker.executor._queued_accels
    worker.handle(dict(cmd="feedback", applied=dict(offer["u_selected"], throttle=.5)))
    assert tuple(worker.executor._queued_accels) == (1.5,)


@pytest.mark.parametrize("kind", ["vehicle", "cyclist"])
def test_new_p0_02_braking_lead_preserves_positive_clearance_through_stop(kind):
    row, minimum = _approach_until_stopped(kind, 14.3925, 0., 7.3, 30.)
    # The constant-speed forecast used to select 25% braking, colliding
    # at tick 35. The binding margin assumes the lead brakes immediately.
    assert row["u_selected"]["brake"] == row["u_base"]["brake"] == 1.
    margin = 14.3925 + 7.3**2 / 12. - (13. * .3 + 13.**2 / 12.) - .1
    assert row["monitor_record"]["front_margin_m"] == pytest.approx(margin)
    assert minimum > 0.


def test_new_p0_02_observed_lead_deceleration_vetoes_even_a_front_safe_yield():
    worker = _predictive("B0_emg")
    for i, (gap, speed) in enumerate(((25.3, 7.3), (25., 7.))):
        lead = dict(kind="vehicle", gap_m=gap, lateral_m=0., speed_mps=speed)
        row = drive(worker, _monitor_step(i, [lead], rear=30.))
    assert row["u_base"]["brake"] == row["u_selected"]["brake"] == 1.
    assert row["monitor_record"]["front_margin_m"] > 0.
    assert row["monitor_record"]["unresolved_conflict"]


def test_new_p0_02_first_coast_tick_must_leave_room_for_emergency_lead_braking():
    # A separate crossing triggers the sweep of a previously unseen,
    # co-moving lead. One coast tick plus delay consumes 13 * .35 metres.
    for gap in (4.5, 5.):
        lead = dict(kind="vehicle", gap_m=gap, lateral_m=0., speed_mps=13.)
        _, command, record = _monitor_probe([lead, _crossing_track(25.)])
        if gap == 5.:
            assert command.brake == 0.
            assert record["front_margin_m"] == pytest.approx(gap - 13. * .35 - .1)
        else:
            assert command.brake == 1.
            assert record["front_margin_m"] == pytest.approx(gap - 13. * .3 - .1)


@pytest.mark.parametrize("rear", [None, 4.])
def test_p1_05_unresolved_no_override_replaces_optimistic_b5_telemetry(rear):
    row = drive(_predictive("B5"), _monitor_step(0, [_crossing_track(15., 1.95)], rear))
    record = row["monitor_record"]
    assert record["prefilter_triggered"] and record["unresolved_conflict"]
    assert not record["override_applied"] and not row["emergency_active"]
    assert row["physically_feasible"] is False
    assert row["continuation_mode"] == record["selected_mode"] == "emergency"
    assert row["rear_margin_m"] == record["rear_margin_m"]


def test_new_p1_01_yield3_is_scored_at_the_actual_brake_limit(monkeypatch):
    config = TrackSConfig(ego_brake_mps2=3., ego_delay_s=.3)
    executor = arms.UnifiedContingencyExecutor("B0_emg", config, monitor_version="predictive_v1")
    solid = dict(kind="vehicle", gap_m=24., lateral_m=0., speed_mps=0.)
    obs = TrackSObservation.from_step(_monitor_step(0, [solid], rear=30.))
    scene = arms.observation_to_scene_geometry(obs, config)
    front, rear = arms._monitor_front_margins, arms._monitor_rear_margins
    observed = {}

    def front_probe(obs, previous, scene, profiles, *args, **kwargs):
        observed["profiles"] = profiles
        margins = front(obs, previous, scene, profiles, *args, **kwargs)
        observed["yield3"] = margins[3]
        return margins

    def rear_probe(obs, config, profiles, history):
        assert profiles is observed["profiles"]
        assert [min(p.a) for p in profiles] == [0., -1.5, -3., -3., -3.]
        return rear(obs, config, profiles, history)

    monkeypatch.setattr(arms, "_monitor_front_margins", front_probe)
    monkeypatch.setattr(arms, "_monitor_rear_margins", rear_probe)
    coast = arms.Command(0., 0., 0.)
    command, record = executor._shared_predictive_monitor(obs, coast, coast, scene)
    assert observed["yield3"] == pytest.approx(24. - .1 - (13. * 3. - 1.5 * 2.7**2))
    assert observed["yield3"] == record["front_margin_m"] < 0.
    assert command.brake == 1. and record["unresolved_conflict"]


@pytest.mark.parametrize("stop,brake", [(18.2, 1.), (50., .25)])
def test_new_p1_02_crossing_yield_must_preserve_red_light_stop(stop, brake):
    msg = _monitor_step(0, [_crossing_track(19., 1.99)], rear=18.)
    ego = dict(msg["ego"], red_light_stop_dist_m=stop)
    step = make_step(0, ego, msg["visible_front_tracks"], msg["visible_rear_tracks"], [], [[10., .2]], [])
    row = drive(_predictive("B0_emg"), step)
    assert row["monitor_record"]["prefilter_triggered"] and row["u_base"]["brake"] == 1.
    assert row["u_selected"]["brake"] == brake
    # Even switching from yield1 to full braking after just one tick
    # crosses the near stop line, before accounting for Track S's buffer.
    required = .3 * 13. + .05 * (13. - .5 * .05 * 1.5) + (13. - .05 * 1.5)**2 / 12.
    assert 18.2 < required < 50.
