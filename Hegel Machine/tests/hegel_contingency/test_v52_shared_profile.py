"""Opt-in executable braking, owned escalation, and native primitive dispatch."""
from dataclasses import FrozenInstanceError, asdict, replace
from functools import partial
from math import inf, sqrt
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pytest

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency._native_kernel import use_lattice_backend
from hegel_contingency.braking_profile import (
    V52_LOW_SPEED_BRAKE_THRESHOLD_MPS, BrakingProfile, authorized_profile_horizon, trapezoid_jerk,
)
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.track_s import DT

import test_ctrl02_witness as witness
import test_perf01_native_kernel as native
import test_v5_controller_mechanisms as v5


_YIELD = lattice.PreventiveContract("dv8/y0/yield", 8., 0., 1.)
_OPTS = dict(use_executable_profile=True, front_stop_decel=3.8)


@pytest.mark.parametrize("weak", [False, True])
def test_unowned_base_at_rest_ignores_distant_lead_jitter(weak):
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", v5._CONFIG, lane_verifier_version="actual_v1", monitor_version="predictive_v1",
        enable_v52_shared_profile=True, **v5._V5_FULL)
    if weak:
        # Even genuine prior evidence does not turn on an unlatched BASE monitor.
        e._measured_brake_gear, e._measured_brake_decel = 0, 3.5
    rear = v5._track("occluder", 5., 3.2)
    with patch.object(e, "_executable_front_margins", wraps=e._executable_front_margins) as sweep:
        for tick in range(4):
            lead = v5._track("vehicle", 105., .01 * tick * DT, .1)
            obs = replace(v5._observation(lead, tick=tick, speed_mps=0.), visible_rear_tracks=(rear,))
            if tick:
                assert arms._lateral_velocity(lead, obs, e.previous) == pytest.approx(.01)
            receipt = v5._step(e, obs)
            assert e.machine.phase == ManeuverPhase.BASE and e.preparation is None
            assert e.last_applied.gear == 0 and receipt.u_selected == v5._BASE
            assert e.monitor_record["selected_mode"] != "yield1"
        sweep.assert_not_called()


def test_active_sweep_bounds_lateral_exit_and_held_throttle():
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", v5._CONFIG, lane_verifier_version="actual_v1", enable_v52_shared_profile=True)
    for speed, vy in ((0., .01), (0., .3), (24., .3)):
        lead = v5._track("vehicle", 105., -5., vy)
        obs = v5._observation(lead, speed_mps=speed)
        prev = v5._observation(dict(lead, lateral_m=-5. - vy * DT), tick=0, speed_mps=speed)
        stop = arms._v42_stop_horizon(obs, e.config, (), front_stop_decel=3.65)
        horizon = arms._v42_sweep_horizon(obs, prev, e.config, (), front_stop_decel=3.65, v52=True)
        assert horizon == (stop if vy < .3 else max(stop, arms._MONITOR_HORIZON + 4.))
    # At 3 m/s² for ten seconds the uncapped path hits the lead. A cruise
    # at 5 m/s reaches less than half that distance.
    obs = v5._observation(v5._track("vehicle", 105., -1.1, .3), speed_mps=0., speed_limit_mps=5.)
    e.previous = v5._observation(v5._track("vehicle", 105., -1.1 - .3 * DT, .3), tick=0, speed_mps=0.)
    margin, = e._executable_front_margins(
        obs, v5._scene(obs), (3.,), (), (), horizon=10., include_hidden=False, front_stop_decel=3.65)
    assert margin > 50.


@pytest.mark.parametrize("gain", [None, 6., 7., 3.8, 3.75])
def test_quintic_keeps_operation_order(gain):
    p = BrakingProfile(3., 1.5, gain, max_decel=6.)
    assert p.mode == "quintic"
    t = np.arange(-3, 61) * DT
    u = np.clip(t / 1.5, 0., 1.)
    integral = 1.5 * u**4 * (2.5 + u * (-3 + u)) + np.maximum(t - 1.5, 0.)
    assert p.drop(t).tobytes() == (3. * lattice._quintic(u)).tobytes()
    assert p.integrated_drop(t).tobytes() == (3. * integral).tobytes()
    for s in t.tolist():
        assert p.drop(s) == 3. * arms._quintic(s / 1.5)


def test_trapezoid_jerk_scalar_and_broadcast_feasibility():
    # With a short authorization, the triangle and trapezoid fits dominate
    # the nominal jerk. An impossible fit must never be silently clipped.
    drops = np.array([-1., 0., 1., 2., 3., 3.75, 4.])
    horizons = np.array([[2.], [1.]])
    expected = [[0., 0., 1., 2., 4., inf, inf], [0., 0., 4., inf, inf, inf, inf]]
    with np.errstate(all="raise"):
        actual = trapezoid_jerk(drops, 4., 2., 10., authorized_horizon=horizons)
    np.testing.assert_array_equal(actual, expected)
    for horizon, row in zip(horizons[:, 0].tolist(), expected):
        assert [trapezoid_jerk(d, 4., 2., 10., horizon) for d in drops.tolist()] == row


def test_trapezoid_knots_coasting_and_authorized_duration():
    p = BrakingProfile(8., 2.5, 3.8)
    assert p.mode == "trapezoid"
    # The gentlest feasible ramp uses the whole 2.5 s authorization.
    length, end_hold = 2.5, 8. / 3.8
    ramp = length - end_hold
    assert p.knots() == pytest.approx((0., ramp, end_hold, length))
    assert p.peak_decel == pytest.approx(3.8)
    assert p.peak_jerk == pytest.approx(3.8 / ramp)
    assert p.completion_duration == pytest.approx(length)
    t = np.array([-.1, 0., .2, ramp, 1.75, end_hold, 2.4, p.completion_duration, 1.e9])
    for f in (p.drop, p.integrated_drop, p.decel, p.jerk):
        np.testing.assert_allclose(f(t), [f(s) for s in t.tolist()], rtol=1.e-14, atol=1.e-14)
    for s in t.tolist():
        assert p.drop(s) == pytest.approx(arms._trapezoid_dv(s, 8., 3.8, 3.8 / ramp), abs=2.e-15)
    for s in (p.completion_duration, 1.e9):
        assert (p.decel(s), p.drop(s), p.integrated_drop(s)) == (0., 8., 8.*(s-p.completion_duration/2))
    with pytest.raises(FrozenInstanceError):
        p.delta_v = 7.
    with pytest.raises(ValueError, match="braking profile exceeds authorized duration"):
        BrakingProfile(8., 2.5, 3.65, authorized_horizon=2.5)
    extended = BrakingProfile(8., 2.5, 3.65, authorized_horizon=2.6)
    assert extended.completion_duration == pytest.approx(2.6)
    triangular = BrakingProfile(.45, .2, 3.8, authorized_horizon=.5)
    assert triangular.completion_duration == pytest.approx(2*sqrt(.45/10))
    assert triangular.peak_decel == pytest.approx(sqrt(4.5))


@pytest.mark.parametrize("remaining,initial", [(.5, 1.25), (5., 1.25), (5., 3.8), (5., 0.)])
def test_residual_is_continuous_at_every_segment(remaining, initial):
    b, j = 3.8, 10.
    p = BrakingProfile.residual(remaining, 2.5, b, j, initial)
    assert p.mode == "residual_trapezoid"
    fit = p.peak_jerk
    assert 0. < fit < j and p.completion_duration <= 2.5 + 1.e-12
    peak = min(b, sqrt(fit*remaining + .5*initial**2))
    hold = max(0., (remaining - (2*peak**2-initial**2)/(2*fit)) / peak)
    assert p.peak_decel == pytest.approx(peak)
    assert p.completion_duration == pytest.approx((2*peak - initial) / fit + hold)
    assert (p.decel(0.), p.drop(0.), p.integrated_drop(0.)) == (initial, 0., 0.)
    assert p.decel(p.completion_duration) == 0.
    assert p.drop(p.completion_duration) == remaining
    t = np.linspace(0., 3., 1021)
    assert np.max(np.abs(p.jerk(t))) == fit
    assert np.min(p.decel(t)) >= 0. and np.max(p.decel(t)) <= b + 1.e-12
    for f in (p.drop, p.integrated_drop, p.decel, p.jerk):
        np.testing.assert_allclose(f(t), [f(s) for s in t.tolist()], atol=1.e-13, rtol=1.e-13)
    for knot in p.knots():
        if knot > 0.:
            for f in (p.decel, p.drop, p.integrated_drop):
                assert abs(f(knot - 1.e-9) - f(knot + 1.e-9)) < 3.e-8
    # Simpson quadrature is exact for the segment-local quadratics.
    x = v = 0.
    a = 0.
    for z in (*p.knots(), 3.):
        m = (a+z)/2
        x += (z-a) * (p.drop(a) + 4*p.drop(m) + p.drop(z)) / 6
        v += (z-a) * (p.decel(a) + p.decel(z)) / 2
        assert p.integrated_drop(z) == pytest.approx(x, abs=1.e-12)
        assert p.drop(z) == pytest.approx(v, abs=1.e-12)
        a = z
    for d, duration, c in ((remaining, .05, initial), (.05, 2.5, 1.25), (3., 2.5, b+.01)):
        with pytest.raises(ValueError):
            BrakingProfile.residual(d, duration, b, j, c)


def test_residual_zero_and_minimum_drop_at_maximum_jerk():
    zero = BrakingProfile.residual(0., 2., 3.65, 10., 0.)
    assert zero.completion_duration == zero.peak_jerk == zero.peak_decel == 0.
    for f in (zero.drop, zero.integrated_drop, zero.decel, zero.jerk):
        assert f(1.) == 0.
    p = BrakingProfile.residual(.2, 2., 3.65, 10., 2.)
    assert p.peak_jerk == pytest.approx(10.)
    assert p.completion_duration == pytest.approx(.2)
    assert p.decel(.1) == pytest.approx(1.) and p.drop(.2) == pytest.approx(.2)
    assert p.integrated_drop(.2) == pytest.approx(.4 / 15.)


def _turn12():
    # On the 50 Hz clock 1.46 s reveal plus .29 s reaction gives exactly 1.75 s.
    ego = lattice.KinematicEnvelope(v0=16., rho=.29)
    obstacle = lattice.CorridorObstacle(38.35, 39.15, -.4, .4, t_onset=1.46)
    return lattice.SceneGeometry(ego, obstacle)


def _command_stop(prep):
    p = prep.execution_envelope.owned_profile
    gain = p.brake_gain

    def speed(t):
        return prep.v0 + prep.a0*t - arms._trapezoid_dv(t, p.delta_v, gain, p.peak_jerk)

    # Check the actual pedal average every 50 ms. Integrate the continuous
    # command speed independently on the two pieces up to the STOP switch.
    actual = prep.v0
    for tick in range(round(prep.override_s / DT)):
        obs = v5._observation(tick=prep.start_ns // arms._TICK_NS + tick, speed_mps=actual)
        command = prep.command(obs, v5._BASE, v5._CONFIG)
        actual += DT * (3.*command.throttle - gain*command.brake)
        assert abs(actual - speed((tick+1)*DT)) < 1.e-12
    knots = [t for t in p.knots() if t < prep.override_s] + [prep.override_s]
    distance = sum((b-a)*(speed(a) + 4*speed((a+b)/2) + speed(b))/6
                   for a, b in zip(knots, knots[1:]))
    return distance + actual**2 / (2*gain)


def _check_owned_stops(scene, prep, elapsed, expected, *, conditional):
    gain = prep.execution_envelope.owned_profile.brake_gain
    options = dict(front_stop_decel=gain, use_executable_profile=True)
    _, _, _, x, v = lattice._committed_suffix(
        scene, prep.contract, elapsed, prep.a0, prep.override_s, "STOP", conditional, prep.y0, **options)
    motion, _, _ = rv._owned_motion(scene, prep, elapsed, conditional, (), **options)
    assert abs(x[1] + v[1]**2 / (2*gain) - expected) < 1.e-12
    assert abs(motion.x(motion.stop) - expected) < 1.e-12


def test_turn12_false_safe_rejected_by_both_verifiers_and_owned_suffix():
    scene = _turn12()
    grid = lattice.GRID[:1] + (_YIELD,)
    executor = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    prep = arms._Preparation(_YIELD, 0, 16., 0., 0., override_s=1.75, handback_s=5.)
    prep = executor._with_envelope(prep, 3.8, "extended_fallback")
    command_stop = _command_stop(prep)
    # Using the full ramp time moves STOP 0.116 m farther down the lane.
    assert abs(command_stop - 36.81743421052632) < 1.e-12
    p = prep.execution_envelope.owned_profile
    x_stop = 16.*1.75 - p.integrated_drop(1.75) + (16.-p.drop(1.75))**2/(2*3.8)
    assert abs(x_stop - command_stop) < 1.e-12
    for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
        old = verify(scene, grid, (0.,), front_stop_decel=3.8)[1]
        new = verify(scene, grid, (0.,), **_OPTS)[1]
        assert new == verify(scene, grid, (0.,), low_speed_brake_threshold_mps=0., **_OPTS)[1]
        assert old.status == lattice.Feasibility.FEASIBLE
        assert 36. - old.front_margin == pytest.approx(35.117842, abs=5.e-7)
        assert new.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE and new.reason == "front"
        assert abs(36. - new.front_margin - command_stop) < 1.e-12
        late = verify(replace(scene, obstacle=replace(scene.obstacle, s_lo=99., s_hi=100.)), grid,
                      (0., .25), **_OPTS)
        assert late[1].status == lattice.Feasibility.FEASIBLE
        assert late[2].status == lattice.Feasibility.FEASIBLE
    for elapsed in (0., .15, .55, 1.4):
        ego = replace(scene.ego, v0=16. - p.drop(elapsed), a0=-p.decel(elapsed))
        x = 16.*elapsed - p.integrated_drop(elapsed)
        o = replace(scene.obstacle, s_lo=38.35-x, s_hi=39.15-x, t_onset=1.46-elapsed)
        suffix = replace(scene, ego=ego, obstacle=o)
        _check_owned_stops(suffix, prep, elapsed, command_stop - x, conditional=False)
        assert lattice.committed_front_contact(suffix, _YIELD, elapsed, 0., 0., 1.75, **_OPTS)
        assert rv.revised_front_contact(suffix, prep, elapsed, **_OPTS)


@pytest.mark.parametrize("speed", [4., 6., 10.])
def test_front_stop_tail_matches_both_lattices_owned_suffix_and_fifo(speed):
    threshold = V52_LOW_SPEED_BRAKE_THRESHOLD_MPS
    assert threshold == 6.
    opts = dict(front_stop_decel=3.65, use_executable_profile=True, low_speed_brake_threshold_mps=threshold)
    low = min(speed, threshold)
    high_time = (speed - low) / 3.65
    stop = high_time + low / 6.
    distance = (speed**2 - low**2) / (2.*3.65) + low**2 / 12.
    if speed == 10.:
        uniform = lattice._stop_distance(speed, 3.65, 6.)
        assert abs(uniform - 13.698630136986301) < 1.e-12
        assert abs(distance - 11.767123287671232) < 1.e-12
        assert abs(uniform - distance - 1.931506849315069) < 1.e-12
    scene = lattice.SceneGeometry(lattice.KinematicEnvelope(v0=speed, rho=0.),
                                  lattice.CorridorObstacle(24., 25., -.4, .4))
    q = next(q for q in lattice.GRID_V3 if q.contract_id == "dv2/y0/early")
    prep = arms._Preparation(q, 0, speed, 0., 0., override_s=0.)
    motion, _, (margin, _, _) = rv._owned_motion(scene, prep, 0., False, (), **opts)
    assert abs(motion.stop - stop) < 1.e-12 and abs(21.65 - margin - distance) < 1.e-12
    # Start above the desired switch speed. The queue and issued tick
    # retain their weak gains even when the speed is already below 6 m/s.
    prefix = [(.15, -2.)]
    initial = speed + .15*2. + DT*3.
    obs = v5._observation(speed_mps=initial)
    scheduled = arms._scheduled_motion(obs, .15, prefix, -3.65, (-3.,), command_start=.15,
                                       max_decel=6., low_speed_brake_threshold_mps=threshold)
    times = np.array([0., high_time, high_time + low/12., stop, stop + .1])
    x, v = scheduled.sample(times + .2)
    assert np.max(np.abs(motion.x(times) - (x - x[0]))) < 1.e-12
    assert np.max(np.abs(motion.v(times) - v)) < 1.e-12
    assert abs(motion.v(high_time) - low) < 1.e-12
    assert abs(motion.v(stop)) < 1.e-12 and abs(x[-1] - x[0] - distance) < 1.e-12
    for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
        row, = verify(scene, lattice.GRID[:1], (0.,), **opts)
        assert abs(row.front_margin - margin) < 1.e-12
        assert abs(row.handback_s - stop) < 1.e-12
    # The finite window closes during the second segment. Check the
    # inverse speed band at contact as well as the direct sweeps.
    exit_s = high_time + low/12.
    face = distance - (low/2.)**2 / 12. + 2.35
    scene = replace(scene, obstacle=replace(scene.obstacle, s_lo=face, t_clear=exit_s))
    row, = lattice.evaluate_backward_library(scene, lattice.GRID[:1], (0.,), **opts)
    assert abs(row.speed_intervals[0][1] - speed) < 1.e-12
    assert abs(row.front_margin) < 1.e-12 and row.reason == "front"
    assert lattice.committed_front_contact(scene, prep.contract, 0., 0., 0., 0., **opts)
    assert rv.revised_front_contact(scene, prep, 0., **opts)


def test_extended_yield_completes_after_nominal_clock_with_exact_profile_parity():
    gain = 3.65
    horizon = 8. / gain + gain / 10. + 1.e-6
    assert authorized_profile_horizon(8., 2.5, gain, 10.) == horizon
    assert authorized_profile_horizon(3., 1., gain, 10.) == 1.
    assert authorized_profile_horizon(8., 1., 6., 10.) == 1.
    assert authorized_profile_horizon(14., 2.5, gain, 10.) == 3.5
    with pytest.raises(ValueError):
        BrakingProfile(14., 2.5, gain)

    scene = _turn12()
    # Reveal after the final ramp so the position at STOP includes all
    # 57 ms of additional braking and the short coast before the switch.
    scene = replace(scene, obstacle=replace(scene.obstacle, s_lo=99., s_hi=100., t_onset=2.66))
    grid = (lattice.GRID[0], _YIELD)
    options = dict(front_stop_decel=gain, use_executable_profile=True)
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    prep = e._with_envelope(arms._Preparation(_YIELD, 0, 16., 0., 0., override_s=2.95),
                            gain, "extended_fallback")
    p = prep.execution_envelope.owned_profile
    assert p == BrakingProfile(8., 2.5, gain)
    assert abs(p.completion_duration - horizon) < 1.e-12
    assert prep.handback_s >= p.completion_duration and p.drop(2.5) < 8.
    bank = lattice._executable_profiles(lattice._profiles(grid, (0.,), scene.T, 0., None),
                                        scene.ego, gain, True)
    assert abs(bank.completion[1] - horizon) < 1.e-12
    profile = rv.combined_profile(scene, prep, 0., **options)
    assert abs(profile.T - horizon) < 1.e-12
    for t in (*p.knots(), *np.arange(56) * DT, 2.53):
        x, v = lattice._profile_prefix(scene, bank, t)
        distance, speed = 16.*t - p.integrated_drop(t), 16. - p.drop(t)
        assert max(abs(x[1] - distance), abs(profile.x(t) - distance)) < 1.e-12
        assert max(abs(v[1] - speed), abs(profile.v(t) - speed)) < 1.e-12
    stop = _command_stop(prep)
    for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
        row = verify(scene, grid, (0.,), **options)[1]
        assert row.status == lattice.Feasibility.FEASIBLE and row.handback_s >= p.completion_duration
        assert abs(99. - 2.35 - row.front_margin - stop) < 1.e-12
    for elapsed in (0., .3, 2.5, 2.52, 2.6):
        distance = 16.*elapsed - p.integrated_drop(elapsed)
        ego = replace(scene.ego, v0=16. - p.drop(elapsed), a0=-p.decel(elapsed))
        obstacle = replace(scene.obstacle, t_onset=round((2.66 - elapsed) * 50) * .02)
        _check_owned_stops(replace(scene, ego=ego, obstacle=obstacle), prep, elapsed, stop - distance,
                           conditional=False)


def test_delayed_yield_uses_longitudinal_jerk_even_with_a_sharper_lateral_move():
    scene = _turn12()
    straight = lattice.PreventiveContract("dv5.5/y0/yield", 5.5, 0., 1.)
    shifted = replace(straight, contract_id="dv5.5/y1.5/yield", lateral=1.5)
    grid = (lattice.GRID[0], straight, shifted)
    bank = lattice._profiles(grid, (0., .25), scene.T, 0., None)
    bank = lattice._executable_profiles(bank, scene.ego, 3.65, True)
    # A 250 ms wait leaves 2.25 s. Lateral jerk can reduce comfort, but
    # both delayed vehicles must shed exactly the same speed and distance.
    p = BrakingProfile(5.5, 2.25, 3.65)
    assert p.peak_jerk == pytest.approx(6.272447369)
    assert 1. - p.peak_jerk / scene.ego.j_max == pytest.approx(.373, abs=.001)
    assert bank.jerk[-1] > bank.jerk[-2] == p.peak_jerk
    assert np.all(bank.long_jerk[-2:] == p.peak_jerk)
    x, v = lattice._profile_prefix(scene, bank, 1.75)
    assert np.max(abs(x[-2:] - (16.*1.75 - p.integrated_drop(1.5)))) < 1.e-12
    assert np.max(abs(v[-2:] - (16. - p.drop(1.5)))) < 1.e-12


def test_saturated_yield_rechecks_visible_backup_after_weak_brake_revision(tmp_path):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait",
                       enable_v52_shared_profile=True, **v5._V5_FULL)
    # Reconstruct the rounded 21/E approach on a straight lane, with the
    # observed weak gear and acceleration. Derive the prior from front data.
    base = Command(.10 / 3., 0., 0., gear=0)
    for tick in range(30, 57):
        e._record_front(v5._approach(tick, 36.18 + (59-tick)*DT*16.16, 3.5, 16.16, .10))
    for tick, gap in enumerate((37.80, 36.99, 36.18, 35.38, 34.57, 33.76, 32.96, 32.15), 57):
        obs = v5._approach(tick, gap, 3.5, 16.16, .10)
        if tick == 64:
            # The earlier grant still has a safe KEEP at 3.65. Inject
            # weaker evidence to exercise replacement at the same splice.
            e._measured_brake_decel, e._measured_brake_gear = 3.5, 0
            e._latch_brake_decel(3.5, fresh=True)
        receipt = v5._step(e, obs, base=base)
        assert e.last_applied.gear == 0 and e._front_stop_decel() == (3.65 if tick < 64 else 3.5)
        if tick < 59:
            assert e.machine.phase == ManeuverPhase.BASE and e.preparation is None
            continue
        assert e.selected_contract_id == ("dv5.5/y0/yield" if tick < 64 else "dv6.5/y0/yield")
        if tick > 59:
            assert e.machine.phase == ManeuverPhase.COMMITTED
            assert e._physical_checks["front_ok"] and e.protective_handoff_mode is None
            if tick == 61:
                assert e.front_prior_score == pytest.approx(.4182, abs=.0003)
            if tick == 64:
                assert e.revision_applied
                assert not e._executable_stop_clear(obs, v5._scene(obs), receipt.u_selected,
                                                    **e._front_stop_options(3.5))
                assert e._executable_stop_clear(obs, v5._scene(obs), receipt.u_selected,
                                                include_hidden=False, **e._front_stop_options(3.5))
            continue

        assert e.machine.phase == ManeuverPhase.PREPARING and receipt.u_selected.brake > 0.
        assert e.front_prior_score == pytest.approx(.3816, abs=.0003)
        assert e.config.ego_delay_s == .30
        assert e.trigger_activate and e.vop_b0 >= .05
        assert e._immediate["dv8/y0/yield"].status == lattice.Feasibility.FEASIBLE
        row = e._immediate[e.selected_contract_id]
        prep = e.preparation
        p = prep.execution_envelope.owned_profile
        # The immediate yield has the full 2.5 s clock, unlike the delayed row.
        assert p.mode == "trapezoid" and p.duration == 2.5
        assert p.peak_jerk == pytest.approx(10. / sqrt(3.) * 5.5 / 2.5**2)
        scene = v5._scene(obs)
        comfort = 1. - p.peak_jerk / p.j_max
        progress = 1. - p.integrated_drop(scene.T) / (prep.v0*scene.T + .5*prep.a0*scene.T**2)
        assert comfort > 0. and row.benign_utility == pytest.approx(.5 * (comfort + progress))
        assert row.front_margin > 0.
        _check_owned_stops(scene, prep, 0., _command_stop(prep), conditional=True)
        forward = lattice.evaluate_forward_library(
            scene, (lattice.GRID[0], prep.contract), (0.,), **e._library_physics(3.65))[1]
        assert abs(row.front_margin - forward.front_margin) < 1.e-12


@pytest.mark.parametrize("speed,accel,gaps,start,initial", [
    pytest.param(16.16, .10, (36.99, 36.18, 35.38, 34.57), 59, "dv5.5/y0/yield", id="r21-E"),
    # Continue the two reported gaps at constant speed through tick 64.
    pytest.param(14.9, 0., (34.32, *(33.57 - 14.9 * DT * i for i in range(6))), 58, "dv2/y0/early", id="r64-E"),
])
def test_arrival_window_preserves_standard_or_extended_grant(tmp_path, speed, accel, gaps, start, initial):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait",
                       enable_v52_shared_profile=True, enable_v52_arrival_window=True, **v5._V5_FULL)
    base = Command(accel / 3., 0., 0., gear=0)
    # Prime both clocks from the straight-lane approach before the decision window.
    for tick in range(30, 58):
        obs = v5._approach(tick, gaps[0] + (58 - tick) * DT * speed, 3.5, speed, accel)
        e._record_front(obs)
        e._update_arrival_locus(obs)
    for tick, gap in enumerate(gaps, 58):
        v5._step(e, v5._approach(tick, gap, 3.5, speed, accel), base=base)
        assert e.last_applied.gear == 0 and e._hidden_sweeps()
        if tick < start:
            assert e.machine.phase == ManeuverPhase.BASE
            continue
        if tick == start:
            assert e.machine.phase == ManeuverPhase.PREPARING
            assert e.trigger_activate and e.vop_b0 >= .05
            assert e._immediate[initial].front_margin > 0.
        else:
            assert e.machine.phase == ManeuverPhase.COMMITTED
        assert e.selected_contract_id == initial and e.protective_handoff_mode is None
        mode = "nominal" if initial == "dv2/y0/early" else "extended_fallback"
        assert e.preparation.execution_envelope.authority_mode == mode
        assert e.tree.ownership.revision_count == 0


@pytest.mark.parametrize("speed", [16., 16.15])
def test_delayed_yield_holds_until_the_emerging_pedestrian_clears(tmp_path, speed):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait",
                       enable_v52_shared_profile=True, **v5._V5_FULL)
    gap, van_y, accel = 37., 3.2, .1
    for tick in range(30, 58):
        e._record_front(v5._approach(tick, gap + (58 - tick) * DT * speed, van_y, speed, accel))
    # Instantiate A's own hidden pedestrian at the initial observation.
    # Keep the actor moving independently of the subsequent ego trajectory.
    scene = v5._scene(v5._approach(58, gap, van_y, speed, accel))
    actor = scene.obstacle
    offset = actor.s_lo - scene.occluder.s_lo
    exit_s = (actor.y_hi + .5 * scene.ego.width) / -actor.v_y
    base = Command(accel / 3., 0., 0., gear=0)
    pending = [base] * round(e.config.ego_delay_s / DT)
    assert len(pending) == 6
    activated = guarded = emerged = False
    for tick in range(58, 58 + int(np.ceil(exit_s / DT))):
        t = (tick - 58) * DT
        obs = v5._approach(tick, max(0., gap), van_y, speed, accel)
        if gap <= .8:
            if not emerged:
                assert gap > 0.
            emerged = True
            y = .5 * (actor.y_lo + actor.y_hi) + actor.v_y * t
            ped = v5._track("pedestrian", gap + offset, y, abs(actor.v_y))
            obs = replace(obs, visible_front_tracks=obs.visible_front_tracks + (ped,))
        applied = pending.pop(0)
        selected = v5._step(e, obs, base=base, applied=applied).u_selected
        pending.append(selected)
        if e.machine.phase == ManeuverPhase.PREPARING:
            assert 58 <= tick <= 61 and e.selected_contract_id == "dv5.5/y0/yield"
            assert e._immediate["dv8/y0/yield"].status == lattice.Feasibility.FEASIBLE
            activated = True
        if e.protective_handoff_mode == "BOUNDED_DECEL" and not e._physical_checks["front_ok"]:
            assert selected.brake > 0. and selected.throttle == 0.
            # The brake may already be in flight when the actor appears.
            guarded |= speed + e._queued_braking_dv(obs) <= e.preparation.speed_floor_mps
        accel = 3. * applied.throttle - 3.65 * applied.brake
        dt = min(DT, exit_s - t)
        gap -= dt * (speed + .5 * accel * dt)
        speed += accel * dt
        # Positive speed makes the end of the interval the closest approach.
        assert speed > 0. and gap + offset > 0.
    assert activated and guarded and emerged


@pytest.mark.parametrize("gain,duration", [(3.8, 2.6), (3.65, 2.1)])
def test_saturated_revision_replaces_remaining_drop_and_reanchors_once(gain, duration):
    scene = _turn12()
    q = next(c for c in lattice.GRID if c.contract_id == "dv2/y0/early")
    owned = BrakingProfile(2., 1.5, gain)
    prep = arms._Preparation(q, 0, 16., 0., 0.)
    elapsed = .1
    ego = replace(scene.ego, v0=16.-owned.drop(elapsed), a0=-owned.decel(elapsed))
    revision = rv.RevisionOverlay(100_000_000, duration, 6., 0., _YIELD.contract_id, "",
                                  horizon_s=elapsed + duration)
    options = dict(use_executable_profile=True, front_stop_decel=gain)
    profile = rv.combined_profile(replace(scene, ego=ego), prep, elapsed, revision, **options)
    residual = profile.revision_profile
    assert residual.mode == "residual_trapezoid"
    assert profile.a_long(0.) == pytest.approx(ego.a0)
    assert profile.v(0.) == pytest.approx(ego.v0)
    assert profile.v(profile.T) == pytest.approx(8.)
    extrema = rv.combined_profile_extrema(profile)
    assert extrema.min_a_long == pytest.approx(-gain)
    assert extrema.max_abs_j_long == pytest.approx(residual.peak_jerk)
    assert 0. < residual.peak_jerk < residual.j_max
    assert set(residual.knots()) <= set(profile.knots)
    assert abs(profile.T - residual.completion_duration) < 1.e-12
    assert profile.anchor_T == scene.T - elapsed
    revision = replace(revision, revision_profile=residual, horizon_s=elapsed + profile.T)
    prep = replace(prep, revision=revision, handback_s=revision.horizon_s)
    executor = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    prep = executor._with_envelope(prep, gain, "degraded_escalated")
    assert prep.execution_envelope.revision_profile == residual
    for tick in range(55):
        t = tick * DT
        speed = profile.v(t)
        obs = v5._observation(tick=tick+2, speed_mps=speed)
        command = prep.command(obs, v5._BASE, v5._CONFIG, brake_gain=gain)
        assert abs(speed + DT*(3.*command.throttle - gain*command.brake) - profile.v(t+DT)) < 1.e-12
        measured = replace(scene.ego, v0=speed, a0=profile.a_long(t))
        suffix = rv.combined_profile(replace(scene, ego=measured), prep, elapsed+t, **options)
        assert abs(suffix.x(.25) - (profile.x(t+.25)-profile.x(t))) < 1.e-12
        assert abs(suffix.v(.25) - profile.v(t+.25)) < 1.e-12


@pytest.mark.parametrize("name", [
    "enable_v52_shared_profile", "enable_v52_certified_recovery", "enable_v52_obligation_monitor",
])
def test_switch_default_cli_batch_reset_and_seal(tmp_path, name):
    factory = arms.UnifiedContingencyExecutor.from_reset_config
    parser = v5.matrix._matrix_parser()
    assert getattr(parser.parse_args([]), name) is False
    legacy = v5._batch(tmp_path)
    assert name not in legacy and v5._batch(tmp_path, **{name: False}) == legacy
    args = parser.parse_args(["--" + name.replace("_", "-")])
    enabled = v5.matrix._policy_config(args, "HEGEL_TREE")
    assert enabled == v5._batch(tmp_path, **{name: True})
    assert enabled[name] is True and name not in v5.matrix._policy_config(args, "G6")
    with pytest.raises(ValueError, match=name):
        v5._batch(tmp_path, arm="G6", **{name: True})
    for bad in (None, 0, 1, "true"):
        with pytest.raises(ValueError, match=name):
            factory(dict(legacy, **{name: bad}))
        with pytest.raises(ValueError, match=name):
            v5._batch(tmp_path, **{name: bad})
        with pytest.raises(ValueError, match=name):
            v5.matrix.policy_seal("HEGEL_TREE", dict(enabled, **{name: bad}))
    e = factory(enabled)
    assert factory(legacy).settings_digest == factory(dict(legacy, **{name: False})).settings_digest
    assert e.settings_digest != factory(legacy).settings_digest
    assert e.authority_settings()[name] and e.settings[name]
    manifest = v5.matrix.policy_seal("HEGEL_TREE", enabled)
    assert manifest["settings"][name] and "braking_profile.py" in manifest["sources"]
    worker = v5.matrix._tree_worker()
    ack = worker.handle(dict(cmd="reset", mode="contingency", episode_id="v52", config=enabled))
    assert ack["settings_digest"] == e.settings_digest
    run = dict(ack, config=enabled)
    v5.matrix._recorded_seal("HEGEL_TREE", run, manifest)
    with pytest.raises(ValueError, match="braking profile"):
        v5.matrix._recorded_seal("HEGEL_TREE", dict(run, **{name: False}), manifest)
    with pytest.raises(ValueError, match="incompatible"):
        factory(legacy).restore_state(e.snapshot_state())


@pytest.mark.parametrize("name", [None, "enable_v52_certified_recovery", "enable_v52_obligation_monitor"])
def test_r8_opt_in_worker_diagnostics_on_decision_sidecar(tmp_path, name):
    matrix = v5.matrix
    config = v5._tree_config(tmp_path, **asdict(v5._CONFIG), **v5._V5_FULL,
                             enable_v52_shared_profile=True, **({name: True} if name else {}))
    worker = matrix._tree_worker()
    ack = worker.handle(dict(cmd="reset", episode_id="sidecar", mode="contingency", config=config))
    observation = v5.make_step(0, v5._observation().ego, [v5._track("occluder", 37., 3.85)], [], [], [], [])
    offer = worker.handle(observation)
    receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
    ticks = [dict(observation=observation, receipt=receipt, offered_trace=offer["trace_digest"])]
    v5._round_trip_trace_and_seal(config, ack, ticks, matrix.policy_seal("HEGEL_TREE", config))
    run = dict(config=config, decisions=ticks)
    manifest = matrix.telemetry.build_episode_manifest(run=run)
    decision, = matrix._decision_records(manifest, run, None, None)
    if name:
        assert decision["r8"] == offer["r8"] == receipt["r8"]
        assert decision["r8"] is not receipt["r8"]
        assert decision["r8"]["front_measurement_age_bound_s"] == .30
    else:
        assert all("r8" not in row for row in (offer, receipt, decision))


@pytest.mark.parametrize("gear", [0, 1])
@pytest.mark.parametrize("pedal,decel", [(.45, -.1), (.45, 0.), (.45, .49), (.45, 1.62), (.9, 3.1)])
def test_weak_response_needs_sustained_strong_braking(gear, pedal, decel):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG,
                                       enable_v5_hidden_physics=True, enable_v52_shared_profile=True)
    assert e._front_stop_decel() == 3.65
    brake = Command(0., 0., pedal, gear=gear)
    for tick in range(7):
        v5._step(e, v5._observation(tick=tick, speed_mps=16.), applied=brake)
        assert e._measured_brake_decel is None
    v5._step(e, v5._observation(tick=7, speed_mps=16. - decel*DT), applied=brake)
    assert e._front_stop_decel() == pytest.approx(max(3.2, decel/pedal))


def test_alternating_braking_integrates_applied_pedals_and_replays_mid_cycle():
    factory = partial(arms.UnifiedContingencyExecutor, "HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    e, replay = factory(), factory()
    full = Command(0., 0., 1.)
    speed = 16.
    for tick in range(7):
        v5._step(e, v5._observation(tick=tick, speed_mps=speed), applied=full)
    for tick, decel in enumerate((5.48, 2.20, 5.85, 2.01, 4.32), 7):
        speed -= DT * decel
        obs = v5._observation(tick=tick, speed_mps=speed)
        applied = replace(full, brake=.8) if tick == 10 else full
        with patch.object(e, "_offer", wraps=e._offer) as offer:
            receipt = v5._step(e, obs, applied=applied)
        assert e._front_stop_decel() == 3.65
        assert offer.call_args.args[-1]["v52_brake_samples"] == tuple(e._v52_brake_samples)
        if tick == 7:
            replay.restore_state(e.snapshot_state())
        else:
            assert v5._step(replay, obs, applied=applied) == receipt
        if tick == 8:
            assert e._measured_brake_decel == pytest.approx((5.48 + 2.20) / 2.)
        if tick == 10:
            assert e._measured_brake_decel == pytest.approx((5.48 + 2.20 + 5.85 + 2.01) / 4.)
    assert len(e._v52_brake_samples) == 4
    assert e._measured_brake_decel == pytest.approx((2.20 + 5.85 + 2.01 + 4.32) / 3.8)


@pytest.mark.parametrize("weak", [3.5, 0.])
def test_sustained_loss_after_strong_braking_is_detected_in_one_cycle(weak):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    speed = 16.
    for tick, decel in enumerate([6.] * 11 + [weak] * 2):
        speed -= decel * DT
        v5._step(e, v5._observation(tick=tick, speed_mps=speed), applied=Command(0., 0., 1.))
    assert e._measured_brake_decel == pytest.approx(max(3.2, weak))


@pytest.mark.parametrize("interruption", ["gear", "pedal", "throttle", "low_speed", "stale", "skipped"])
def test_brake_samples_do_not_span_invalid_intervals(interruption):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    full = Command(0., 0., 1.)
    for tick in range(8):
        applied = full if tick < 7 else {
            "gear": replace(full, gear=1), "pedal": replace(full, brake=.44),
            "throttle": replace(full, throttle=.02),
        }.get(interruption, full)
        v5._step(e, v5._observation(tick=tick, speed_mps=16. - tick * .25), applied=applied)
    assert e._measured_brake_decel == pytest.approx(5.)
    obs = v5._observation(tick=9 if interruption == "skipped" else 8,
                          speed_mps=6.49 if interruption == "low_speed" else 14.25)
    if interruption == "stale":
        obs = replace(obs, packets=tuple(p for p in obs.packets if p.sensor != "speed"))
    v5._step(e, obs, applied=applied)
    if interruption == "gear":
        assert len(e._v52_brake_samples) == 1 and e._measured_brake_decel == 3.2
    else:
        assert not e._v52_brake_samples and e._measured_brake_decel == pytest.approx(5.)


@pytest.mark.parametrize("pedals", [(.38,) * 7, (.45,) * 6 + (.449,), (.45,) * 3 + (.41,) + (.45,) * 3])
def test_gentle_or_interrupted_pedal_cannot_supply_weak_evidence(pedals):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG,
                                       enable_v5_hidden_physics=True, enable_v52_shared_profile=True)
    for tick, pedal in enumerate((*pedals, .45)):
        v5._step(e, v5._observation(tick=tick, speed_mps=16.), applied=Command(0., 0., pedal))
    assert e._measured_brake_decel is None


def _witness_observation(tick):
    # Recorded 28/E speed, acceleration, and nominal STOP margin (mm).
    measurements = (
        (14.608, .251, 12531), (14.593, -.301, 11842), (14.605, .253, 11077),
        (14.590, -.302, 10388), (14.599, .171, 9635), (14.573, -.524, 8977),
        (14.564, -.161, 8269), (14.521, -.865, 7657), (14.496, -.513, 6997),
        (14.434, -1.227, 6435), (14.392, -.841, 5822), (14.314, -1.556, 5306),
        (14.259, -1.100, 4731), (14.168, -1.820, 4253), (14.106, -1.239, 3701),
        (14.005, -2.020, 3253), (13.945, -1.207, 2702), (13.836, -2.177, 2280),
        (13.787, -.976, 1705), (13.673, -2.277, 1301), (13.643, -.614, 686),
    )
    if tick < 58:
        return witness._observation(tick, 34.696 + .73 * (58 - tick), 14.608, .251)
    speed, accel, mm = measurements[tick - 58]
    gap = mm / 1000. + speed*witness.CONFIG.ego_delay_s + speed**2/(2*witness.CONFIG.ego_brake_mps2)
    return witness._observation(tick, gap, speed, accel)


def _witness_executor(tmp_path):
    # Keep the FIRM EARLY leaf eligible after tick 66 to exercise escalation.
    options = v5._tree_config(tmp_path, dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait",
                              enable_v52_shared_profile=True, **asdict(witness.CONFIG), **v5._V5_FULL)
    return arms.UnifiedContingencyExecutor.from_reset_config(options)


def _committed_witness(tmp_path, *, two_leaf=False):
    if two_leaf:
        # Reuse the original expansion split and both measured support windows.
        factory = partial(arms.UnifiedContingencyExecutor, enable_v52_shared_profile=True)
        with patch.object(arms, "UnifiedContingencyExecutor", factory):
            _, executor = v5._standard_approach_executors(tmp_path)
    else:
        executor = _witness_executor(tmp_path)
    for tick in range(28, 58):
        executor._record_front(_witness_observation(tick))
    for tick in (58, 59):
        v5._step(executor, _witness_observation(tick), base=witness.BASE)
    assert executor.machine.phase == ManeuverPhase.COMMITTED
    assert executor.tree.ownership.revision_count == 0
    assert executor.preparation.contract.contract_id == "dv2/y0/early"
    assert executor._owned_front_stop_decel(executor.preparation) is None
    return executor


def _weak_witness(e, gain=3.65):
    # Introduce evidence after a nominal GRID_V3 grant. Gear alone no longer
    # establishes this authority for an ordinary owner.
    e._measured_brake_gear, e._measured_brake_decel = 0, gain
    e._latch_brake_decel(gain, fresh=True)


def test_standard_search_stays_nominal_until_a_yield_needs_weak_verification(tmp_path):
    # At the rounded 20.29 m final gap both extended yields now clear.
    e = _committed_witness(tmp_path, two_leaf=True)
    for tick in range(60, 79):
        obs = _witness_observation(tick)
        with patch.object(arms, "evaluate_owned_revision_bank", wraps=rv.evaluate_owned_revision_bank) as bank:
            receipt = v5._step(e, obs, base=witness.BASE)
        if tick < 78:
            assert all(call.kwargs["front_stop_decel"] is None for call in bank.call_args_list)
            assert e.preparation.execution_envelope.authority_mode == "nominal"
            assert e.selected_contract_id == "dv2/y0/early" and e.tree.ownership.revision_count == 0
    assert [c.kwargs["front_stop_decel"] for c in bank.call_args_list] == [None, 3.65]
    assert bank.call_args.kwargs["low_speed_brake_threshold_mps"] == 6.
    assert e.revision_applied and e.tree.ownership.revision_count == 1
    assert e.preparation.execution_envelope.authority_mode == "degraded_escalated"
    row, = (r for r in e._revision_decision.evaluations
            if r.target.contract_id == "dv6.5/y-0.15/yield" and r.delay_s == 0.)
    assert row.reason == "verified" and row.front_margin == pytest.approx(.29651, abs=1.e-5)
    assert e.selected_contract_id == row.target.contract_id
    assert receipt.u_selected.brake > 0.
    scene = witness._scene(obs)
    assert e._executable_stop_clear(obs, scene, receipt.u_selected)
    assert not e._executable_stop_clear(obs, scene, receipt.u_selected, **e._front_stop_options(3.65))


@pytest.mark.parametrize("rears", [(), (30.,)])
def test_r64_front_stop_unlocks_dv65_without_relaxing_rear_settlement(rears):
    # Rounded tick-75 geometry with a synthetic acceleration anchor and
    # a second replay in which the follower vetoes the same revision.
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", replace(v5._CONFIG, ego_delay_s=.15), library_version="v3",
        monitor_version="predictive_v1", lane_verifier_version="actual_v1",
        enable_v52_shared_profile=True, **v5._V5_FULL)
    e.advance(Command(0., 0., .25, gear=0))
    obs = v5._approach(75, 21.8, 3.5, 14.13, -1.5, rears=rears)
    scene = e._decision_scene(obs, None, owned=True)
    q = next(q for q in e.grid if q.contract_id == "dv2/y0/early")
    prep = arms._Preparation(q, 58*arms._TICK_NS, 14.9, .32, 0., override_s=1.6, handback_s=3.8)
    prep = e._with_envelope(prep, None, "nominal")
    allowed = tuple(q for q in e.grid if q.delta_v == 3. and q.lateral == .15)
    e.front_prior_score, e.authority_path = .8, ""
    assert e._front_stop_decel() == 3.65 and not e._measured_weak()
    with patch.object(arms, "evaluate_owned_revision_bank", wraps=rv.evaluate_owned_revision_bank) as bank:
        decision = e._revision_bank(obs, scene, prep, .85, allowed, v5._BASE, e._front_stop_decel(),
                                    yield_bank=True, escalate_yield=True, check_wait=True)
    assert bank.call_args.kwargs["low_speed_brake_threshold_mps"] == 6.
    uniform = rv.evaluate_owned_revision_bank(
        *bank.call_args.args, **dict(bank.call_args.kwargs, low_speed_brake_threshold_mps=0.))
    assert not uniform.activate and uniform.best_eval is None
    for old, new in zip(uniform.evaluations, decision.evaluations, strict=True):
        assert (old.rear_margin, old.analytic_rear_gap, old.continuous_rear_gap, old.evidence_s) == (
            new.rear_margin, new.analytic_rear_gap, new.continuous_rear_gap, new.evidence_s)
    before, after = (next(r for r in d.evaluations if r.delay_s == 0. and r.target.contract_id == "dv6.5/y0.15/yield")
                     for d in (uniform, decision))
    assert before.reason == "front" and before.front_margin == pytest.approx(-.98684, abs=1.e-5)
    assert after.front_margin == pytest.approx(.94466, abs=1.e-5)
    if rears:
        assert after.reason == "rear" and after.rear_margin < 0. and not decision.activate
    else:
        assert decision.activate and after.status == lattice.Feasibility.FEASIBLE
        revised = replace(prep, revision=after.overlay, handback_s=after.handback_s)
        revised = e._with_envelope(revised, 3.65, "degraded_escalated")
        assert e._front_solid_check(obs, scene, revised)
        assert rv.revised_front_contact(scene, revised, .85, conditional_recovery=True,
                                        front_stop_decel=3.65, use_executable_profile=True)


def test_unmeasured_gear_zero_dv3_cannot_escalate_in_fallback(tmp_path):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY", lat="AWAY"),
                       wait_mode="masked_wait", enable_v52_shared_profile=True, **v5._V5_FULL)
    q = next(q for q in e.grid if q.contract_id == "dv3/y0/early")
    prep = arms._Preparation(q, 58*arms._TICK_NS, 13., 0., 0., override_s=1.6, handback_s=4.)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.owner_leaf = e.tree.ownership.update("COMMITTED", "")
    e.preparation = e._with_envelope(prep, None, "nominal")
    for tick in range(48, 78):
        e._record_front(v5._approach(tick, 18. + .65*(78-tick), 3.5, 13., 0.))
    with patch.object(arms, "evaluate_owned_revision_bank", wraps=rv.evaluate_owned_revision_bank) as bank:
        v5._step(e, v5._approach(78, 18., 3.5, 13., 0.))
    assert e.last_applied.gear == 0 and not e._measured_weak()
    assert [c.kwargs["front_stop_decel"] for c in bank.call_args_list] == [None, 3.65]
    assert not bank.call_args.kwargs["allow_v5_yield_escalation"]
    assert all(r.target.delta_v <= 3. for r in e._revision_decision.evaluations)
    assert e.selected_contract_id == q.contract_id and not e.revision_applied


@pytest.mark.parametrize("delay", [.25, .5])
def test_heavier_delayed_yield_cannot_veto_a_verified_lighter_yield(delay):
    keep = rv.RevisionEvaluation(None, 0., lattice.Feasibility.PHYSICALLY_INFEASIBLE, "front")
    lower = lattice.PreventiveContract("dv6.5/y-0.15/yield", 6.5, -.15, 1.)
    now = rv.RevisionEvaluation(lower, 0., lattice.Feasibility.FEASIBLE, "verified", .3347, front_margin=.294)
    wait = replace(now, target=_YIELD, delay_s=delay, mixed_utility=.3972, front_margin=1.311)
    options = dict(thresholds=rv.TriggerThresholds(), revision_cost=0., eps_exec=1.e-9)
    assert not rv._decide(keep, (now, wait), **options).activate
    decision = rv._decide(keep, (now, wait), **options, use_executable_profile=True)
    assert decision.activate and decision.best_eval == now and decision.j_wait == 0.
    assert decision.evaluations == (now, wait)
    # A wait with the same speed loss retains the full veto.
    equal = replace(wait, target=lower)
    assert not rv._decide(keep, (now, equal), **options, use_executable_profile=True).activate


@pytest.mark.parametrize("gap", [witness.GAP, witness.GAP - .5])
def test_verified_shifted_revision_does_not_require_a_straight_hidden_backup(tmp_path, gap):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, lat="AWAY"), wait_mode="masked_wait",
                       enable_v52_shared_profile=True, **v5._V5_FULL)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.owner_leaf = e.tree.ownership.update("COMMITTED", "")
    e.preparation = e._with_envelope(witness._executor().preparation, None, "nominal")
    for tick in range(48, 78):
        e._record_front(witness._observation(tick, gap + .7 * (78 - tick)))
    obs = witness._observation(78, gap)
    scene = witness._scene(obs)
    with patch.object(arms, "evaluate_owned_revision_bank", wraps=rv.evaluate_owned_revision_bank) as bank:
        receipt = e.evaluate(obs, witness.BASE)
    assert [c.kwargs["front_stop_decel"] for c in bank.call_args_list] == [None, 3.65]
    assert bank.call_args.kwargs["use_executable_profile"]
    assert e.revision_applied and e.tree.ownership.revision_count == 1
    rows = {r.target.delta_v: r for r in e._revision_decision.evaluations
            if r.target.lateral == -.15 and r.delay_s == 0.}
    assert rows[8.].reason == "verified" and e.protective_handoff_mode is None
    if gap == witness.GAP:
        assert rows[6.5].reason == "verified" and rows[6.5].mixed_utility < rows[8.].mixed_utility
        assert rows[8.].front_margin > 1.
        assert e.selected_contract_id == "dv6.5/y-0.15/yield"
    else:
        assert rows[6.5].reason == "front" and rows[6.5].front_margin < 0.
        assert e.selected_contract_id == "dv8/y-0.15/yield"
    grant = e.preparation.execution_envelope
    assert grant.authority_mode == "degraded_escalated" and grant.brake_lower_mps2 == 3.65
    assert grant.revision_profile == e._revision_decision.overlay.revision_profile
    assert grant.revision_profile.peak_jerk < 10.
    assert e._front_solid_check(obs, scene, e.preparation)
    options = e._front_stop_options(3.65)
    assert e._executable_stop_clear(obs, scene, receipt.u_selected, include_hidden=False, **options)
    assert not e._executable_stop_clear(obs, scene, receipt.u_selected, **options)


def test_zero_response_to_sustained_partial_pedal_escalates_in_the_same_tick(tmp_path):
    e = _committed_witness(tmp_path)
    v5._step(e, _witness_observation(60), base=witness.BASE)
    obs = _witness_observation(68)
    # Fill the entire delay window from *applied* pedals. The final two
    # speed samples are equal despite the sustained 45% request.
    for tick in range(61, 68):
        sample = _witness_observation(tick)
        if tick == 67:
            sample = replace(sample, ego=dict(sample.ego, speed_mps=obs.ego["speed_mps"]))
        v5._step(e, sample, base=witness.BASE, applied=Command(0., 0., .45))
        assert e._measured_brake_decel is None and e._owned_front_stop_decel(e.preparation) is None
    prior = e.preparation.execution_envelope
    v5._step(e, obs, base=witness.BASE)
    assert prior.authority_mode == "nominal" and prior.evidenced_brake_mps2 is None
    grant = e.preparation.execution_envelope
    assert grant.owner_epoch == prior.owner_epoch and grant.owned_profile == prior.owned_profile
    assert e._measured_brake_decel == grant.evidenced_brake_mps2 == grant.brake_lower_mps2 == 3.2
    assert e.revision_applied and grant.authority_mode == "degraded_escalated"
    assert e.tree.ownership.revision_count == 1 and grant.effective_delta_v > 3.


def test_28e_tick_60_keeps_owner_while_emergency_reserve_is_positive(tmp_path):
    e = _committed_witness(tmp_path, two_leaf=True)
    _weak_witness(e)
    prep = e.preparation
    obs = _witness_observation(60)
    scene = witness._scene(obs)
    b = e._front_stop_decel()
    assert b == 3.65
    assert lattice.committed_front_contact(scene, prep.contract, .1, prep.a0, prep.y0, prep.override_s,
                                           conditional_recovery=True, **e._front_stop_options(b),
                                           use_executable_profile=True)
    command = e._owned_command(obs, scene, prep, witness.BASE)
    assert e._executable_stop_clear(obs, scene, command, **e._front_stop_options(b))
    with patch.object(arms, "evaluate_owned_revision_bank", wraps=rv.evaluate_owned_revision_bank) as bank:
        receipt = v5._step(e, obs, base=witness.BASE)
    assert bank.call_args.kwargs["front_stop_decel"] == b
    assert bank.call_args.kwargs["allow_v5_yield_escalation"] and bank.call_args.kwargs["use_executable_profile"]
    assert receipt.u_selected == receipt.u_proposed
    assert e.machine.phase == ManeuverPhase.COMMITTED
    assert e.owner_leaf == "0"
    assert e._revision_decision.keep_eval.reason == "front"
    assert e._revision_decision.best_eval.target.delta_v > 3.
    assert e._revision_decision.best_eval.front_margin > 0.
    assert not e.revision_applied and e.tree.ownership.revision_count == 0
    assert e.preparation == prep
    # The improved reserve permits a verified revision before the leaf
    # changes. Keep the owner and protect the first weaker measurement.
    for tick in range(61, 79):
        obs = _witness_observation(tick)
        receipt = v5._step(e, obs, base=witness.BASE)
        assert e.machine.phase == ManeuverPhase.COMMITTED and e.owner_leaf == "0"
        assert e.preparation.execution_envelope.owner_epoch == prep.execution_envelope.owner_epoch
        assert e.revision_applied == (tick == 63)
        assert e.tree.ownership.revision_count == int(tick >= 63)
        if tick >= 73:
            assert e._measured_brake_decel == 3.2 and receipt.u_selected.brake == 1.
            assert e.protective_handoff_mode == "BOUNDED_DECEL"
        else:
            assert e.protective_handoff_mode is None


def _pre_revision_witness(tmp_path, gain=3.65):
    e = _committed_witness(tmp_path)
    for tick in range(60, 68):
        v5._step(e, _witness_observation(tick), base=witness.BASE)
        assert e.machine.phase == ManeuverPhase.COMMITTED
        assert not e.revision_applied and e.tree.ownership.revision_count == 0
    _weak_witness(e, gain)
    return e


def test_atomic_escalation_and_snapshot_replay_through_bounded_handoff(tmp_path):
    # Require a saturated residual. At 3.65 the smaller quintic dv4.5
    # also clears and wins this bank.
    e = _pre_revision_witness(tmp_path, gain=3.5)
    prep = e.preparation
    v5._step(e, _witness_observation(68), base=witness.BASE)
    assert e.revision_applied and e.tree.ownership.revision_count == 1
    assert e.owner_leaf == e.preparation.revision.leaf_path
    assert all(e._physical_checks[k] for k in ("front_ok", "lane_ok", "side_ok", "rear_ok"))
    envelope = e.preparation.execution_envelope
    assert envelope.authority_mode == "degraded_escalated"
    assert envelope.brake_lower_mps2 == 3.5 and envelope.brake_upper_mps2 == 6.
    assert envelope.owner_epoch == prep.execution_envelope.owner_epoch
    assert envelope.profile_kind == "residual_trapezoid"
    assert envelope.revision_profile == e.preparation.revision.revision_profile
    assert envelope.start_ns == prep.start_ns and envelope.handback_s == e.preparation.handback_s
    assert envelope.effective_delta_v == prep.contract.delta_v + e.preparation.revision.delta_v
    assert envelope.effective_delta_v == 5.5
    assert envelope.revision_profile.peak_jerk < 10.
    splice = (e.preparation.revision.start_ns - prep.start_ns) * 1.e-9
    completion = splice + envelope.revision_profile.completion_duration
    assert completion <= e.preparation.revision.horizon_s + 1.e-12
    assert completion <= envelope.handback_s
    with pytest.raises(FrozenInstanceError):
        envelope.brake_lower_mps2 = 6.

    state = e.snapshot_state()
    restored = _witness_executor(tmp_path)
    restored.restore_state(state)
    assert restored.preparation == e.preparation
    assert restored.tree.ownership.revision_history == e.tree.ownership.revision_history
    for tick in range(69, 79):
        obs = _witness_observation(tick)
        actual, replay = (item.evaluate(obs, witness.BASE) for item in (e, restored))
        assert replay == actual
        for item in (e, restored):
            item.advance(replace(actual.u_selected, gear=int(tick == 69)))
            # The revised pedal fills the lowered detector window by tick 75.
            evidence = 3.2 if tick >= 75 else 3.5
            assert item.preparation.execution_envelope == replace(envelope, evidenced_brake_mps2=evidence)
            assert item._owned_front_stop_decel(item.preparation) == evidence
            assert item.tree.ownership.revision_count == 1
            assert item.protective_handoff_mode == ("BOUNDED_DECEL" if tick >= 75 else None)
    restored.restore_state(state)
    assert restored.previous.decision_ns == 68*witness.TICK_NS
    assert restored.preparation.execution_envelope == envelope


@pytest.mark.parametrize("veto", ["_lane_check", "_command_rear_check", "_front_solid_check"])
def test_rejected_replacement_keeps_owner_and_revision_budget(tmp_path, veto):
    e = _pre_revision_witness(tmp_path)
    previous = e.preparation
    owner = e.owner_leaf
    check = getattr(e, veto)
    rejected = []

    def reject_revision(obs, scene, prep, *args, **kwargs):
        if prep is not None and prep.revision is not None:
            assert e.preparation is previous and e.tree.ownership.revision_count == 0
            rejected.append(prep.revision)
            return False
        return check(obs, scene, prep, *args, **kwargs)

    with patch.object(e, veto, side_effect=reject_revision):
        v5._step(e, _witness_observation(68), base=witness.BASE)
    assert rejected and e.machine.phase == ManeuverPhase.COMMITTED
    assert e.owner_leaf == owner and e.tree.ownership.revision_count == 0
    assert not e.revision_applied and e.preparation.revision is None
    assert e.preparation.execution_envelope == previous.execution_envelope
    v5._step(e, _witness_observation(69), base=witness.BASE)
    assert e.revision_applied and e.tree.ownership.revision_count == 1


def test_recovery_reentry_retains_envelope_across_a_gear_change(tmp_path):
    e = _pre_revision_witness(tmp_path)
    v5._step(e, _witness_observation(68), base=witness.BASE)
    envelope = e.preparation.execution_envelope
    for tick in (69, 70, 71):
        obs = _witness_observation(tick)
        receipt = e.evaluate(obs if tick == 70 else v5._stale_rear(obs), witness.BASE)
        assert e.machine.phase == (ManeuverPhase.RECOVERING if tick == 70 else ManeuverPhase.PHYSICAL_FALLBACK)
        assert e.preparation is None and e._recovery_envelope == envelope
        assert e._owned_front_stop_decel(None) == 3.65
        e.advance(replace(receipt.u_selected, gear=int(tick == 69)))
    for tick in range(72, 76):
        v5._step(e, witness._observation(tick, -1.), base=witness.BASE)
    assert e.machine.phase == ManeuverPhase.BASE and e._recovery_envelope is None


def test_recovery_backup_expiry_protects_every_tick_through_base(tmp_path):
    e = _pre_revision_witness(tmp_path)
    v5._step(e, _witness_observation(68), base=witness.BASE)
    envelope = e.preparation.execution_envelope
    v5._step(e, v5._stale_rear(_witness_observation(69)), base=witness.BASE,
             applied=Command(0., 0., 1., gear=1))
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    for tick in range(70, 74):
        obs = witness._observation(tick, 21. - .7*(tick-70), 14.3, -1.5)
        assert e._recovery_envelope == envelope
        assert not e._executable_stop_clear(obs, witness._scene(obs), witness.BASE,
                                           **e._front_stop_options(envelope.brake_lower_mps2))
        receipt = e.evaluate(obs, witness.BASE)
        assert e.machine.phase == (ManeuverPhase.RECOVERING if tick < 73 else ManeuverPhase.BASE)
        assert e.monitor_record["prefilter_triggered"]
        assert receipt.u_selected.brake == 1. and receipt.u_selected.throttle == 0.
        e.advance(replace(receipt.u_selected, gear=1))


def test_backup_expiry_has_no_unprotected_tick(tmp_path):
    e = _committed_witness(tmp_path)
    _weak_witness(e)
    obs = witness._observation(60, 21., 14.605, .253)
    scene = witness._scene(obs)
    command = e._owned_command(obs, scene, e.preparation, witness.BASE)
    assert not e._executable_stop_clear(obs, scene, command, **e._front_stop_options(e._front_stop_decel()))
    receipt = v5._step(e, obs, base=witness.BASE)
    assert receipt.u_selected.brake > 0. and receipt.u_selected.throttle == 0.
    assert e.protective_handoff_mode == "BOUNDED_DECEL" or receipt.u_selected.brake == 1.
    assert not e.revision_applied and e.tree.ownership.revision_count == 0


@pytest.mark.parametrize("rears", [(), (24., 19.)])
def test_fallback_expansion_reuses_degraded_standard_rows(tmp_path, rears):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"),
                       enable_v52_shared_profile=True, **v5._V5_FULL)
    obs = v5._approach(30, 32.5, 3.85, 16., 0., rears=rears)
    scene = v5._scene(obs)
    with patch.object(e, "_verified_library", wraps=e._verified_library) as verify, patch.object(
            e, "_initiation_banks", wraps=e._initiation_banks) as banks:
        v5._step(e, obs)
    expanded, yields = banks.call_args.args
    degraded = [call.kwargs.get("contracts", e.grid) for call in verify.call_args_list
                if call.kwargs.get("front_stop_decel") == 3.65]
    assert degraded == [e.grid, (e.grid[0], *yields)]
    full = e._verified_library(obs, scene, contracts=e.grid + yields, front_stop_decel=3.65)
    native.NativeParityTests().assertExact(expanded, full)


def _degraded_bank(scene, gain, grid):
    return lattice.build_nested_delay_library(scene, contracts=grid, conditional_recovery=True,
                                              allow_hidden_rolling=False, front_stop_decel=gain,
                                              use_executable_profile=True)


@pytest.mark.parametrize("gap,gain,anchor,expected", [
    (7.5, 3.2, -.5, "dv3/y0/early"), (8., 3.65, -.5, "dv3/y0/early"), (10., 3.65, -.5, "dv3/y0/early"),
    (8., 3.65, -.7, "dv3/y0/early"), (8., 3.65, -1.3, "dv2/y0/early"), (7., 3.2, -1.9, None),
])
@pytest.mark.parametrize("measured", [False, True])
def test_standard_activation_rechecks_degraded_dynamics_only_on_evidence(tmp_path, gap, gain, anchor, expected, measured):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait",
                       enable_v52_shared_profile=True, **v5._V5_FULL)
    if measured:
        e._measured_brake_gear, e._measured_brake_decel = 0, gain
    obs = v5._approach(30, gap, 3.85, 9., anchor)
    scene = v5._scene(obs)
    nominal = e._verified_library(obs, scene, front_stop_decel=None)
    with patch.object(e, "_route", wraps=e._route) as route, patch.object(
            e, "_initiation_expansion", wraps=e._initiation_expansion) as expand:
        v5._step(e, obs)
    assert route.call_count == 1 and route.call_args.args[3] == nominal
    decision = expand.call_args.args[3]
    assert decision.activate and decision.contract_id == "dv3/y0/early"
    if not measured:
        assert e.selected_contract_id == decision.contract_id and e.last_applied.gear == 0
        grant = e.preparation.execution_envelope
        assert grant.authority_mode == "nominal" and grant.evidenced_brake_mps2 is None
        assert grant.brake_lower_mps2 == grant.brake_upper_mps2 == 6.
        assert e._owned_front_stop_decel(e.preparation) is None
        return
    # The measured grant reserves the feedforward. Fall back only if the
    # remaining capacity cannot fit the requested drop on this clock.
    assert e._immediate[decision.contract_id].reason == ("verified" if expected == decision.contract_id else "dynamics")
    assert e.selected_contract_id == expected
    if expected is None:
        assert e.preparation is None and e.machine.phase == ManeuverPhase.BASE
    else:
        p = e.preparation
        assert p.execution_envelope.brake_lower_mps2 == gain
        assert p.execution_envelope.owned_profile.peak_decel - p.a0 <= gain
        assert e._immediate[expected].status == lattice.Feasibility.FEASIBLE


def test_dynamics_only_degradation_searches_authorized_firm_yields(tmp_path):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait",
                       enable_v52_shared_profile=True, **v5._V5_FULL)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.owner_leaf = e.tree.ownership.update("COMMITTED", "")
    q = next(c for c in e.grid if c.contract_id == "dv3/y0/early")
    # The old STOP deadline preempts the 500 ms wait. The original healthy
    # grant remains front-safe, but its peak cannot be delivered in gear zero.
    prep = arms._Preparation(q, 1_400_000_000, 9., 0., 0., override_s=.55)
    e.preparation = e._with_envelope(prep, None, "nominal")
    obs = v5._approach(30, 9., 3.85, 9., 0.)
    scene = v5._scene(obs)
    assert e._front_solid_check(obs, scene, e.preparation)
    suffix = rv.combined_profile(scene, e.preparation, .1)
    assert rv.combined_profile_extrema(suffix).min_a_long == pytest.approx(-3.75)
    assert e._owned_front_stop_decel(e.preparation) is None
    e._measured_brake_gear, e._measured_brake_decel = 0, 3.65
    assert e._owned_front_stop_decel(e.preparation) == 3.65
    v5._step(e, obs)
    assert e._revision_decision.keep_eval.reason == "dynamics"
    assert e._revision_decision.best_eval.front_margin == pytest.approx(2.68868, abs=1.e-5)
    assert e.machine.phase == ManeuverPhase.COMMITTED and e.revision_applied
    assert e.selected_contract_id == "dv4.5/y0/yield"
    assert e.tree.ownership.revision_count == 1


@pytest.mark.parametrize("gain", [3.65, 3.8, 4.2])
def test_primitive_dispatch_exactly_matches_degraded_python_bank(gain):
    scene = native._multi_rear_scene()
    grid = lattice.GRID_V3 + (_YIELD, replace(_YIELD, contract_id="dv5.5/y0.15/yield", delta_v=5.5, lateral=.15))
    with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND="0"), use_lattice_backend("python_reference"):
        expected = _degraded_bank(scene, gain, grid)
    with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND="1"), use_lattice_backend("c99_lattice_v1"):
        lib = lattice._native_kernel._library()
        with patch.object(lib, "hc_lane_segment_ok", wraps=lib.hc_lane_segment_ok) as lane, patch.object(
                lib, "hc_continuous_gap_follower_min_gap", wraps=lib.hc_continuous_gap_follower_min_gap) as rear:
            actual = _degraded_bank(scene, gain, grid)
        assert lane.called and rear.called
        for call in lane.call_args_list:
            params = call.args[3]
            assert np.all(1.875*params[:, 6]/params[:, 1] <= gain)
    native.NativeParityTests().assertExact(actual, expected)


def test_degraded_two_follower_median_latency():
    scene = native._multi_rear_scene()
    samples = {"python_reference": [], "c99_lattice_v1": []}
    # Alternate the two backends and exclude selection, import, and warm-up.
    for iteration in range(16):
        for backend, timings in samples.items():
            required = "1" if backend == "c99_lattice_v1" else "0"
            with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND=required), use_lattice_backend(backend):
                start = perf_counter_ns()
                _degraded_bank(scene, 3.65, lattice.GRID_V3)
                elapsed = (perf_counter_ns() - start) / 1.e6
            if iteration:
                timings.append(elapsed)
    before, after = map(median, samples.values())
    print(f"Degraded two-follower V3 p50 in ms, Python {before:.3f}, C99 {after:.3f}, {before/after:.2f}x")
    assert before / after >= 3.


def _upper_gain_hold(floor, grant=3.65):
    config = replace(v5._CONFIG, ego_brake_mps2=8.)
    executor = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", config, lane_verifier_version="actual_v1", enable_v52_shared_profile=True)
    executor.machine.phase = ManeuverPhase.COMMITTED
    q = lattice.PreventiveContract("dv5.5/y0/yield", 5.5, 0., 1.)
    prep = arms._Preparation(q, 0, floor + q.delta_v, 0., 0., handback_s=4., speed_floor_mps=floor,
                             protective_decel_mps2=-5., lateral_dropped=True)
    executor.preparation = executor._with_envelope(prep, grant, "extended_fallback")
    return executor


def _shift_after_weak_response(grant):
    e = _upper_gain_hold(5.5, grant)
    initial = e.preparation.execution_envelope
    coast = Command(0., 0., 0., gear=1)
    # The eighth speed sample proves a weak response under sustained braking.
    # Gear changes immediately afterwards with no replacement measurement.
    for tick in range(8):
        obs = v5._approach(tick, 24., 3.85, 11. - tick * .15, -3.)
        v5._step(e, obs, applied=coast if tick == 7 else Command(0., 0., 1., gear=0))
        assert e.machine.phase == ManeuverPhase.COMMITTED
    assert initial.evidenced_brake_mps2 is None and e._measured_brake_decel == 3.2
    assert e.preparation.causal_state()["execution_envelope"]["evidenced_brake_mps2"] == 3.2
    assert e._owned_front_stop_decel(e.preparation) == 3.2
    return e


def test_brake_authority_can_recover_only_after_a_fresh_measured_response():
    e = _shift_after_weak_response(3.65)
    for tick in range(8, 16):
        obs = v5._approach(tick, 24., 3.85, 9.95 - .2 * (tick - 7), -4.)
        v5._step(e, obs, applied=Command(0., 0., 1., gear=1))
        assert e.machine.phase == ManeuverPhase.COMMITTED
        # The coast at the shift must age out of the entire actuator window.
        assert e._owned_front_stop_decel(e.preparation) == (3.2 if tick < 15 else 3.65)
    assert e._measured_brake_gear == 1 and e._measured_brake_decel == pytest.approx(4.)


def test_rediscovered_pre_grant_brake_measurement_survives_return_to_gear_zero():
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", v5._CONFIG, lane_verifier_version="actual_v1", enable_v52_shared_profile=True)
    coast = Command(0., 0., 0.)
    for tick in range(8):
        obs = v5._observation(tick=tick, speed_mps=10.55 - tick * .15)
        v5._step(e, obs, base=coast, applied=coast if tick == 7 else Command(0., 0., 1., gear=1))
    assert (e._measured_brake_gear, e._measured_brake_decel) == (1, 3.2)
    assert e.preparation is None and e.last_applied.gear == 0

    q = next(q for q in lattice.GRID_V3 if q.contract_id == "dv3/y0/full")
    prep = arms._Preparation(q, 400_000_000, 9.5, 0., 0.)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = e._with_envelope(prep, e._front_stop_decel(), "nominal")
    gains = [e._owned_front_stop_decel(e.preparation)]
    for tick, gear in enumerate((1, 0), 8):
        obs = v5._approach(tick, 24., 3.85, 9.5, 0.)
        v5._step(e, obs, base=coast, applied=replace(coast, gear=gear))
        assert e.machine.phase == ManeuverPhase.COMMITTED
        gains.append(e._owned_front_stop_decel(e.preparation))
    assert gains == [None, 3.2, 3.2]
    assert e.preparation.execution_envelope.evidenced_brake_mps2 == 3.2

    obs = v5._approach(10, 11., 3.85, 9.5, 0.)
    scene = e._decision_scene(obs, e.previous, owned=True)
    assert e._executable_stop_clear(obs, scene, coast, front_stop_decel=3.65)
    margin, = e._executable_front_margins(
        obs, scene, (0.,), *e._v42_delay_bounds(obs), horizon=8., include_hidden=True,
        stop_only=True, front_stop_decel=gains[-1])
    assert margin == pytest.approx(-.0265625)


@pytest.mark.parametrize("grant", [None, 3.65])
def test_owned_weaker_measurement_survives_gear_change_fallback_and_recovery(grant):
    e = _shift_after_weak_response(grant)
    coast = Command(0., 0., 0., gear=1)
    obs = v5._approach(8, 9.3, 3.85, 9.8, -3.)
    scene = e._decision_scene(obs, e.previous, owned=True)
    assert e._executable_stop_clear(obs, scene, coast, front_stop_decel=grant)
    assert not e._executable_stop_clear(obs, scene, coast, front_stop_decel=3.2)
    chosen, record = e._shared_predictive_monitor(obs, coast, coast, scene, e.preparation, include_hidden=True)
    assert chosen.brake == 1. and record["front_margin_m"] > 0.
    v5._step(e, obs, applied=coast)
    v5._step(e, v5._stale_rear(v5._approach(9, 9., 3.85, 9.65, -3.)), applied=coast)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    assert e.preparation is None and e._recovery_envelope.evidenced_brake_mps2 == 3.2
    replay = _upper_gain_hold(5.5, grant)
    replay.restore_state(e.snapshot_state())
    for tick in range(10, 14):
        obs = v5._observation(tick=tick, speed_mps=9.5)
        assert v5._step(e, obs, applied=coast) == v5._step(replay, obs, applied=coast)
        for item in (e, replay):
            if tick < 13:
                assert item.machine.phase == ManeuverPhase.RECOVERING
                assert item._owned_front_stop_decel(None) == 3.2
            else:
                assert item.machine.phase == ManeuverPhase.BASE and item._recovery_envelope is None
                assert item._owned_front_stop_decel(None) is None


@pytest.mark.parametrize("applied,pending", [(0., 0.), (.5, .25), (.25, .5)])
def test_bounded_decel_reserves_upper_gain_fifo_and_pedal_but_checks_weak_stop(applied, pending):
    e = _upper_gain_hold(10.)
    upper = e.config.ego_brake_mps2
    e.advance(Command(0., 0., applied))
    e._v42_pending_accels.append(-upper * pending)
    reserved = DT * upper * max(applied, pending)
    obs = v5._approach(8, 24., 3.85, 10.1 + reserved, 0.)
    assert e._queued_braking_dv(obs, brake_gain=3.65) == pytest.approx(-reserved)
    with patch.object(e, "_protective_front_checks", wraps=e._protective_front_checks) as check:
        receipt = v5._step(e, obs)
    assert check.call_args.kwargs["front_stop_decel"] == 3.65
    assert e.protective_handoff_mode == "BOUNDED_DECEL"
    assert receipt.u_proposed == receipt.u_selected
    # Sizing the pedal with 3.65 would reach 9.88082 m/s under the upper gain.
    assert receipt.u_selected.brake == pytest.approx(.25)
    assert obs.ego["speed_mps"] - reserved - DT * upper * receipt.u_selected.brake == pytest.approx(10.)


@pytest.mark.parametrize("gap,release", [(24., False), (45., True)])
def test_bounded_decel_entry_caps_both_owned_hold_and_single_tick_release(gap, release):
    e = _upper_gain_hold(10.)
    e.advance(Command(0., 0., .5))
    obs = v5._approach(8, gap, 3.85, 10.25, 0.)
    scene = e._decision_scene(obs, e.previous, owned=True)
    mode, prep, command = e._protective_handoff(
        obs, v5._BASE, scene, e.preparation, front_ok=False, rear_ok=True, side_ok=True, lane_ok=True)
    assert mode == "BOUNDED_DECEL" and (prep is None) is release
    assert command.brake == pytest.approx(.125)
    assert obs.ego["speed_mps"] - DT * 8. * (.5 + command.brake) == pytest.approx(10.)


@pytest.mark.parametrize("first,last,gap,y,speed,v0", [
    pytest.param(85, 119, 16., 3.85, 12.6, 16.14, id="r20-N"),
    pytest.param(78, 124, witness.GAP, 3.2, 13.643, 14.608, id="r28-N"),
])
def test_bounded_decel_at_floor_brakes_only_while_hidden_stop_is_negative(first, last, gap, y, speed, v0):
    # Reconstruct both nominal approaches with a stationary van and no
    # emerging actor. Feed the selected pedal back after the actuator delay.
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", v5._CONFIG, library_version="v3", monitor_version="predictive_v1",
        lane_verifier_version="actual_v1", enable_v52_shared_profile=True, **v5._V5_FULL)
    q = lattice.PreventiveContract("dv6.5/y0/yield", 6.5, 0., 1.)
    prep = arms._Preparation(q, 58 * witness.TICK_NS, v0, 0., 0., handback_s=4.,
                             speed_floor_mps=v0 - q.delta_v, protective_decel_mps2=-5., lateral_dropped=True)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = e._with_envelope(prep, 3.65, "extended_fallback")
    queue = [Command(0., 0., 1.)] * round(e.config.ego_delay_s / DT)
    for command in queue:
        e.advance(command)
    accel = 0.
    protected = released = False
    for tick in range(first, last + 1):
        obs = v5._approach(tick, max(0., gap), y, speed, accel)
        floor_command = e.preparation.command(obs, v5._BASE, e.config, queued_dv=e._queued_braking_dv(obs))
        deficit = not e._executable_stop_clear(obs, v5._scene(obs), floor_command, **e._front_stop_options(3.65))
        receipt = e.evaluate(obs, v5._BASE)
        assert e.machine.phase == ManeuverPhase.COMMITTED
        assert e.protective_handoff_mode == "BOUNDED_DECEL"
        if floor_command.brake < .9 and deficit:
            assert not e._physical_checks["front_ok"]
            assert receipt.u_selected.brake > floor_command.brake and not receipt.u_selected.throttle
            protected = True
        else:
            assert e._physical_checks["front_ok"] and receipt.u_selected == floor_command
            if protected and not deficit:
                assert receipt.u_selected.brake == 0.
                released = True
        queue.append(receipt.u_selected)
        applied = queue.pop(0)
        e.advance(applied)
        accel = -e.config.ego_brake_mps2 * applied.brake
        gap -= DT * (speed + .5 * DT * accel)
        speed += DT * accel
    assert protected and released
    assert 6. < speed < prep.speed_floor_mps


def test_negative_anchor_reserves_preventive_capacity_and_preserves_full_stop_gain():
    scene = v5._scene(v5._approach(57, 35.06, 3.5, 14.87, -.06))
    q = next(c for c in lattice.GRID_V3 if c.contract_id == "dv3/y0/early")
    grid = (lattice.GRID[0], q)
    opts = dict(use_executable_profile=True, front_stop_decel=3.65)
    bank = lattice._executable_profiles(lattice._profiles(grid, (0.,), scene.T, 0., None), scene.ego, **opts)
    assert bank.brake_gain == 3.65 and bank.peak[1] == 3.65 - .06
    assert lattice.initiation_dynamics_ok(scene, q, 3.65)
    rows = [verify(scene, grid, (0.,), conditional_recovery=True, allow_hidden_rolling=False,
                   low_speed_brake_threshold_mps=6., **opts)[1]
            for verify in (lattice.evaluate_forward_library, lattice.evaluate_backward_library)]
    assert all(r.status == lattice.Feasibility.FEASIBLE and r.front_margin > 0. for r in rows)
    assert abs(rows[0].front_margin - rows[1].front_margin) < 1.e-12

    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    switch = rows[0].reveal_time + scene.ego.rho
    prep = e._with_envelope(arms._Preparation(q, 0, 14.87, -.06, 0., override_s=switch), 3.65, "degraded_escalated")
    owned = prep.execution_envelope.owned_profile
    assert owned.peak_decel == bank.peak[1] and prep.execution_envelope.brake_lower_mps2 == 3.65
    curve = rv.combined_profile(scene, prep, 0., **opts)
    for t in (*owned.knots(), switch):
        x, v = lattice._profile_prefix(scene, bank, t)
        assert max(abs(curve.x(t) - x[1]), abs(curve.v(t) - v[1])) < 1.e-12
    # The last instant of lateral overlap precedes rest on this approach.
    crossing = scene.obstacle
    exit_s = (crossing.y_hi + scene.ego.width / 2 + scene.ego.pos_margin_y + lattice._ROUND_OFF_M) / -crossing.v_y
    x_exit = curve.x(switch) + lattice._stop_distance(curve.v(switch), 3.65, 6., 6., elapsed=exit_s - switch)
    assert abs(crossing.s_lo - 2.35 - rows[0].front_margin - x_exit) < 1.e-12
    # During the hold, measured acceleration includes the entire brake.
    # Reconstruct the original curve from the committed anchor.
    t = .65
    suffix = replace(scene, ego=replace(scene.ego, v0=curve.v(t), a0=curve.a_long(t)))
    _, _, _, x, v = lattice._committed_suffix(suffix, q, t, prep.a0, switch, "STOP", True, **opts)
    assert abs(x[1] + curve.x(t) - curve.x(switch)) < 1.e-12
    assert abs(v[1] - curve.v(switch)) < 1.e-12


def test_residual_release_reserves_jerk_at_negative_anchor_cutoff():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    q = lattice.PreventiveContract("dv4.5/y0/yield", 4.5, 0., 1.)
    prep = e._with_envelope(arms._Preparation(q, 0, 14.87, -.231, 0.), 3.65, "extended_fallback")
    owned, elapsed = prep.execution_envelope.owned_profile, 1.10
    speed = prep.v0 + prep.a0 * elapsed - owned.drop(elapsed)
    scene = v5._scene(v5._approach(79, 18.7, 3.5, speed, prep.a0 - owned.decel(elapsed)))
    target = next(c for c in lattice.GRID_V3 if c.contract_id == "dv3/y0/early")
    opts = dict(use_executable_profile=True, front_stop_decel=3.65)
    decision = rv.evaluate_owned_revision_bank(
        scene, prep, elapsed, (target,), leaf_path="", prior=.8, allow_yield_bank=True, allow_v5_yield_escalation=True,
        conditional_recovery=True, allow_hidden_rolling=False, low_speed_brake_threshold_mps=6., **opts)
    rows = [r for r in decision.evaluations if not r.delay_s]
    assert [r.target.delta_v for r in rows] == [5.5, 6.5, 8.]
    assert 0. < rows[0].front_margin < rows[1].front_margin < rows[2].front_margin
    for row in rows:
        assert row.status == lattice.Feasibility.FEASIBLE
        p = rv.combined_profile(scene, prep, elapsed, row.overlay, **opts)
        assert p.anchor_end == 1.4 and p.a_anchor == -.231
        limits = rv.combined_profile_extrema(p)
        assert limits.ok(scene.ego, brake_limit=3.65) and limits.max_abs_j_long <= scene.ego.j_max
        residual = p.revision_profile
        assert residual.completion_duration <= residual.authorized_horizon + 1.e-12
        assert abs(p.v(p.T) - (prep.v0 + prep.a0 * scene.T - row.target.delta_v)) < 1.e-12
        if row.target.delta_v == 6.5:
            assert residual.jerk(p.anchor_end) < 0.
            assert residual.peak_jerk + abs(p.a_anchor) / DT <= scene.ego.j_max


@pytest.mark.parametrize("speed", [4., 6., 8.99, 10.])
def test_r8_strong_rear_tail_only_changes_the_low_speed_segment(speed):
    from hegel_contingency.braking_profile import (
        V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2, strong_stop_distance, strong_stop_speed,
    )

    low = V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2
    assert low == 27.
    cut = min(speed, 6.)
    high_time = (speed - cut) / 6.
    stop = high_time + cut / low
    expected = (speed**2 - cut**2) / 12. + cut**2 / (2. * low)
    assert strong_stop_distance(speed, 6.) == pytest.approx(expected)
    assert strong_stop_speed(speed, 6., elapsed=stop) == pytest.approx(0.)
    times = np.array([0., high_time / 2, high_time, high_time + cut / (2 * low), stop, stop + .1])
    # The threshold can lie inside a FIFO slot or the full-pedal suffix.
    motion = arms._LongitudinalMotion.strong_brake(speed, ((.17, -6.), (2., -6.)), 6.)
    x, v = motion.sample(times)
    np.testing.assert_allclose(strong_stop_distance(speed, 6., elapsed=times), x, atol=1.e-12)
    np.testing.assert_allclose(strong_stop_speed(speed, 6., elapsed=times), v, atol=1.e-12)
    assert x[2] == pytest.approx((speed**2 - cut**2) / 12.)
    assert x[-1] == pytest.approx(expected)
    if speed >= 6.:
        assert speed**2 / 12. - x[-1] == pytest.approx(7. / 3.)
    # A partial pedal cannot rule out the measured spike during release.
    partial = arms._LongitudinalMotion.strong_brake(6.1, ((.2, -3.),), 6.)
    assert partial.sample(.1)[1] == pytest.approx(6. - low * (.1 - .1/3.))


def test_r8_strong_tail_rejects_previously_feasible_low_speed_stop():
    # A one-metre test buffer isolates the low-speed effect from the
    # delayed controller's 2 m standstill equilibrium.
    config = replace(v5._CONFIG, rear_buffer_m=1.)
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", config, enable_v52_obligation_monitor=True)
    obs = v5._approach(86, 15.5, 3.5, 6., 0.)
    obs = replace(obs, visible_rear_tracks=(v5._track("vehicle", 8.5, 0., 2.),))
    nominal = arms._rear_monitor_motion(obs, config, -6.)
    strong = arms._rear_monitor_motion(obs, config, -6., **e._rear_options())
    assert nominal.x[-1] == pytest.approx(1.8 + 3.)
    assert strong.x[-1] == pytest.approx(1.8 + 2./3.)
    before, after = arms._monitor_rear_margins(obs, config, [nominal, strong], ())
    margin, fifo = e._certified_rear_margin(obs, v5._scene(obs), (), [(.30, 0.)], 13.)
    assert before > 0. > after and margin == pytest.approx(after)
    assert fifo == arms.canonical_digest([(.30, 0.)])


def test_r8_certified_rear_bank_covers_all_fifo_prefix_and_fractional_switch_clocks():
    config = replace(v5._CONFIG, ego_delay_s=.22, rear_buffer_m=1.)
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", config, enable_v52_certified_recovery=True)
    e._v42_pending_accels.extend((-2., -1.5, -1., -.5, 0.))
    e._v42_applied_accels.extend((-.5, -1., -.5, 0., .5))
    e._queued_accels.extend((.25, .5, .75, 1.))
    obs = v5._approach(86, 15.5, 3.5, 8.99, .1)
    obs = replace(obs, visible_rear_tracks=(v5._track("vehicle", 30., 0., 2.), v5._track("vehicle", 40., 0., 3.)))
    scene = arms.observation_to_scene_geometry(obs, config, lane_verifier_version="actual_v1")
    scene = replace(scene, ego=replace(scene.ego, sigma=.013))
    fast, slow = e._v42_delay_bounds(obs)
    upper = e._front_delay_schedule(obs, fast, 1.)
    queues = arms._rear_schedules(obs, config, slow, *e._v42_rear_fifos())
    if upper not in queues:
        queues.append(upper)
    assert len(queues) >= 3
    accels = (.5, 1., .5, 0., -.5, -1.)
    clocks = sorted([.22 + k*DT for k in range(7)] + [.22 + .013 + k*DT for k in range(6)])
    with patch.object(arms, "_release_stop", wraps=arms._release_stop) as stop, patch.object(
            arms, "_monitor_rear_margins", wraps=arms._monitor_rear_margins) as sweep:
        margin, uid = e._certified_rear_margin(obs, scene, accels, upper, 13.)
    assert sweep.call_count == 1 and sweep.call_args.kwargs["batch_stops"]
    assert [c.args[1] for c in stop.call_args_list] == pytest.approx(clocks * len(queues))
    assert all(c.args[2:] == (6., 27., 6.) for c in stop.call_args_list)
    profiles = sweep.call_args.args[2]
    assert all(p.v[-1] == 0. for p in profiles)
    assert len(profiles) == len(clocks) * len(queues)
    unbatched = arms._monitor_rear_margins(*sweep.call_args.args)
    assert margin == pytest.approx(min(unbatched), abs=1.e-12)
    assert uid == arms.canonical_digest(queues[np.argmin(unbatched) // len(clocks)])
    bank = arms._rear_stop_knots(profiles)
    for speed in (6., 10.):
        analytic = arms._stopped_rear_minima(bank, speed, .22, 4.)
        for p, minimum in zip(profiles, analytic, strict=True):
            follower = arms._LongitudinalMotion(speed, ((p.braking_onset + .22, 0.), (speed / 4., -4.)))
            exact = p.relative_range(follower, 0., max(p.t[-1], follower.t[-1]))[0]
            assert minimum == pytest.approx(exact, abs=1.e-12)


def test_r8_handback_recomputes_reveals_per_physical_continuation():
    # With a short remaining sightline the slower queue gets its own
    # later reveal. A switch copied from the fastest queue misses it.
    scene = v5._scene(v5._approach(94, .25, 3.5, 10., 0.))
    motions = [arms._LongitudinalMotion(10., ((.3, a), (3.7, 0.))) for a in (3., 0., -6.)]
    targets = (scene.obstacle,)
    actual = arms._release_switch_bank(scene, motions, targets)
    assert actual == tuple(arms._release_switches(scene, motion, targets) for motion in motions)
    assert actual[0][0] < actual[-1][0]
    delayed = arms._release_switch_bank(scene, motions, targets, .3)
    for original, row in zip(actual, delayed, strict=True):
        assert row == pytest.approx([original[0] + k * DT for k in range(7)])

    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", replace(v5._CONFIG, rear_buffer_m=1.), lane_verifier_version="actual_v1",
        enable_v52_shared_profile=True, enable_v52_early_handback=True, enable_v52_certified_recovery=True)
    q = next(q for q in e.grid if q.contract_id == "dv2/y0/early")
    e.machine.phase = ManeuverPhase.COMMITTED
    prep = arms._Preparation(q, 64*arms._TICK_NS, 12., 0., 0., override_s=1.6)
    e.preparation = e._with_envelope(prep, None, "nominal")
    for _ in range(6):
        e.advance(Command(.3, 0., 0., gear=1))
    e._v42_pending_accels.extend([-5.] * 6)
    obs = v5._approach(94, 43., 3.5, 9., .9)
    obs = replace(obs, visible_rear_tracks=(v5._track("vehicle", 30., 0., 2.), v5._track("vehicle", 40., 0., 3.)))
    with patch.object(arms, "_release_switch_bank", wraps=arms._release_switch_bank) as bank, patch.object(
            arms, "_monitor_rear_margins", wraps=arms._monitor_rear_margins) as sweep:
        assert e._preview_early_handback(obs, v5._BASE, v5._scene(obs), e.preparation)
    prefixes, holds = [call.args[2] for call in sweep.call_args_list]
    assert all(p.v[-1] == 0. for p in prefixes)
    assert len(prefixes) >= 2 * 5   # immediate, three ramp slots, BASE, per FIFO
    assert bank.call_count == 2 and bank.call_args.args[1] == holds
    clocks = arms._release_switch_bank(*bank.call_args.args)
    # Cross-check batched knots against the independent scalar STOP replay.
    clocks = tuple((row[0], row[len(row)//2], row[-1]) for row in clocks)
    reveals = [arms._release_stop(m, t, 6., 27., 6.) for m, row in zip(holds, clocks, strict=True) for t in row]
    slow = arms._monitor_rear_margins(obs, e.config, reveals, ())
    fast = arms._release_rear_margins(obs, e.config, holds, clocks, ())
    np.testing.assert_allclose(fast, slow, rtol=0., atol=1.e-11)
