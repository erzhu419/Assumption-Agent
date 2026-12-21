"""Turn-4 adversarial checks for evidence, recovery and committed geometry."""
from dataclasses import replace
from math import inf, sqrt

import numpy as np
import pytest

from hegel_contingency import lattice as lat
from hegel_contingency.contingency_arms import observation_to_scene_geometry
from hegel_contingency.track_s import TrackSConfig, TrackSObservation
from test_v4_turn4_repairs import _monitor_step, _p_van, matrix


VERIFIERS = (lat.evaluate_backward_library, lat.evaluate_forward_library)


def test_stop_rejects_moving_cyclist_overlapping_after_sweep_horizon():
    def observe(tick, gap, lateral):
        cyclist = dict(kind="cyclist", gap_m=gap, lateral_m=lateral, speed_mps=sqrt(10.))
        return TrackSObservation.from_step(_monitor_step(tick, [cyclist], rear=None))

    scene = observation_to_scene_geometry(
        observe(1, 3.75, 4.25), TrackSConfig(**matrix.fixtures.F08_CONFIG),
        previous=observe(0, 4.25, 4.30))
    ego, actor = scene.ego, scene.obstacle
    assert (scene.T, actor.v_x, actor.v_y) == pytest.approx((2.5, 3., -1.))
    # The ego stops beyond the 2.5 s sweep, but the cyclist catches its rear.
    t = 2.90
    assert ego.rho + ego.v0 / ego.max_decel < scene.T < t
    rear = ego.v0 * ego.rho + ego.v0**2 / (2. * ego.max_decel) - ego.length / 2.
    assert actor.s_hi + ego.pos_margin_s < rear
    assert actor.s_lo + actor.v_x * t < rear < actor.s_hi + actor.v_x * (t - scene.T)
    assert actor.y_lo + actor.v_y * t < ego.width / 2. < actor.y_hi + actor.v_y * t
    stationary = replace(scene, obstacle=replace(actor, v_x=0.))
    for verify in VERIFIERS:
        row = verify(scene)[0]
        assert row.status == lat.Feasibility.PHYSICALLY_INFEASIBLE
        assert row.continuation_mode == "STOP" and row.reason == "front"
        assert row.status == lat.Feasibility.PHYSICALLY_INFEASIBLE
        assert row.front_margin == -inf and not row.recovery_ok
        assert not any(lo <= ego.v0 <= hi for lo, hi in row.speed_intervals)
        assert verify(stationary)[0].front_margin == pytest.approx(rear - actor.s_hi - ego.pos_margin_s)
    lat.compare_backward_vs_forward(scene, lat.GRID_V2).assert_exact_parity()


def test_p0_02_p03_unbraked_pass_has_no_finite_follower_response():
    scene = _p_van(16.5, rear_gap=8.2)
    assert scene.ego.v0 == 13. and scene.rear.v_f == 14.
    for verify in VERIFIERS:
        rows = verify(scene, lat.GRID_V2, conditional_recovery=True)
        # Neither the pure shift nor a reduction peaking at 0.375 m/s²
        # supplies the threshold crossing needed by the analytic follower.
        for i in (25, 2):
            row = rows[i]
            assert row.front_margin > 0. and row.continuous_rear_gap > 2.1
            assert row.analytic_rear_gap == row.rear_margin == -inf
            assert row.status == lat.Feasibility.PHYSICALLY_INFEASIBLE
            assert row.reason == "rear" and not row.recovery_ok
    assert lat.committed_rear_gap(scene, lat.GRID_V2[25], .1, 0.,
                                  continuation_mode="CONTINUE_CLEAR", initial_y=0.) == -inf


@pytest.mark.parametrize("clock", ["origin", "candidate_evidence"])
def test_p0_02_yield_rejects_a_response_that_arrives_after_handback(clock):
    scene = _p_van(16.5, rear_gap=35., tail=False)
    rear = replace(scene.rear, rho_f=4.1, evidence_delay_fn=clock)
    scene = replace(scene, rear=rear)
    # Even at a generous initial gap the 4.1 s delay plus the 0.30 s
    # first observed brake misses the verified handback at 4.3 s.
    for verify in VERIFIERS:
        rows = verify(scene, lat.GRID_V2, conditional_recovery=True)
        for i in (7, 25):
            row = rows[i]
            assert row.handback_s == pytest.approx(4.3)
            assert row.front_margin > 0. and row.continuous_rear_gap > 2.1
            assert row.analytic_rear_gap == -inf
            assert row.reason == "rear" and not row.recovery_ok


@pytest.mark.parametrize("rear_gap", [18., 25., 35.])
@pytest.mark.parametrize("front_gap,index", [(16.5, 7), (40., 11)])
def test_p0_02_p04_genuine_f08_yield_has_two_safe_rear_models(rear_gap, front_gap, index):
    config = TrackSConfig(**matrix.fixtures.F08_CONFIG)
    van = dict(kind="occluder", gap_m=front_gap, lateral_m=3.5, speed_mps=0.)
    obs = TrackSObservation.from_step(_monitor_step(0, [van], rear=rear_gap))
    scene = observation_to_scene_geometry(obs, config, follower_tail=True,
                                          rear_mode="candidate_conditioned")
    assert scene.rear.realizations == ((5., 1.3), (5., 1.6))
    assert scene.rear.buffer_m + scene.ego.pos_margin_s == 2.1
    # dv=1 over L=1.5 yields a peak of 1.25. The slowest response starts
    # after the profile ends, so the exact minimum is at v_f(t) = 12.
    onset = .30  # The first sampled deceleration >= 0.5 follows the 0.2953 s crossing.
    minimum = rear_gap + .75 - 2. * (onset + 1.6) - 2.**2 / (2. * 5.)
    for verify in VERIFIERS:
        row = verify(scene, lat.GRID_V2, conditional_recovery=True)[index]
        assert row.continuation_mode == "YIELD_RELEASE"
        assert row.status == lat.Feasibility.FEASIBLE and row.recovery_ok
        assert row.analytic_rear_gap == pytest.approx(minimum, abs=1.e-9)
        assert row.continuous_rear_gap > 12. and row.rear_margin > 0.
        assert row.handback_s == pytest.approx(4.3 if index == 7 else 3.75)


@pytest.mark.parametrize("rear_gap,expected_min", [(5.84, 1.99), (5.86, 2.01)])
def test_p0_02_p05_both_solvers_sweep_past_the_handback_until_closing_ceases(rear_gap, expected_min):
    scene = replace(_p_van(30., rear_gap=rear_gap), occluder=None,
                    obstacle=lat.CorridorObstacle(27., 28., 5., 6.))
    # dv=1 over L=2.5. At handback the follower is braking but still faster.
    response = 1.6 + .75  # First visible evidence after the 0.7145 s crossing.
    gap_at_handback = rear_gap + 1.25 - 2. * 2.55 + 2.5 * (2.55 - response)**2
    assert gap_at_handback > expected_min
    if rear_gap == 5.86:
        assert gap_at_handback > 2.1 > expected_min
    for verify in VERIFIERS:
        row = verify(scene, lat.GRID_V2, conditional_recovery=True)[10]
        assert row.handback_s == pytest.approx(2.55)
        assert row.analytic_rear_gap == pytest.approx(expected_min)
        assert row.continuous_rear_gap > 2.1
        assert not row.recovery_ok and row.reason == "rear"
    lat.compare_backward_vs_forward(scene, lat.GRID_V2, conditional_recovery=True).assert_exact_parity()


def test_p0_03_committed_checks_share_tracking_lag_and_handback(monkeypatch):
    scene, contract = _p_van(9., rear_gap=8.), lat.GRID_V2[25]
    windows = lat._front_windows
    swept = []

    def record(suffix, p, *, connected):
        result = windows(suffix, p, connected=connected)
        swept.append((suffix.ego.y0, suffix.ego.pos_margin_y, result[2][-1],
                      lat._handback(suffix, result, np.zeros_like(p.dv))[1]))
        return result

    monkeypatch.setattr(lat, "_front_windows", record)
    args = dict(initial_y=0., continuation_mode="CONTINUE_CLEAR", conditional_recovery=True)
    assert lat.committed_front_contact(scene, contract, 1.5, 0., **args) is False
    gap = lat.committed_rear_gap(scene, contract, 1.5, 0., **args)
    front, rear = swept
    assert front == rear == pytest.approx((.2, .3, 4.2, 4.3))
    # Even a hypothetical brake at handback + 1.6 would leave just 2 m.
    # With no cue, the actual analytic tail instead keeps closing forever.
    witness = scene.rear.gap0 - (rear[3] + 1.6) - .5 / 5.
    assert witness == pytest.approx(2.) and witness < scene.rear.buffer_m + scene.ego.pos_margin_s
    assert gap == -inf


def test_p1_06_measured_suffix_holds_terminal_speed_and_offset_through_handback():
    scene, contract = _p_van(40.), lat.GRID_V2[11]
    for verify in VERIFIERS:
        stop = verify(replace(scene, rear=None), lat.GRID_V2, conditional_recovery=True)[11]
        assert stop.continuation_mode == "STOP"
        assert stop.handback_s == pytest.approx(stop.reveal_time + .3 + 12. / 6.)
    measured = replace(scene, ego=replace(scene.ego, v0=12., y0=.4, a0=.2))
    args = dict(initial_y=0., continuation_mode="YIELD_RELEASE", conditional_recovery=True)
    for elapsed in (2.5, 3., 3.75):
        suffix, profile, _, _, _ = lat._committed_suffix(measured, contract, elapsed, .2, None, **args)
        x, v = lat._prefix(suffix.ego, suffix.T, profile.start, profile.duration, profile.dv, 1.)
        assert (x[1], v[1], suffix.ego.y0 + profile.lat[1]) == pytest.approx((12., 12., .4))
        assert lat.committed_front_contact(measured, contract, elapsed, .2, **args) is False
        gap = lat.committed_rear_gap(measured, contract, elapsed, .2, evidence_age=elapsed - .35,
                                     **args)
        assert gap > 2.1
        # Past planned braking cannot substitute for a missing measurement.
        assert lat.committed_rear_gap(measured, contract, elapsed, .2, **args) == -inf
