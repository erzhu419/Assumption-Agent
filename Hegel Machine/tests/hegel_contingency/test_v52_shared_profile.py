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
from hegel_contingency.braking_profile import BrakingProfile, trapezoid_jerk
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.track_s import DT

import test_ctrl02_witness as witness
import test_perf01_native_kernel as native
import test_v5_controller_mechanisms as v5


_YIELD = lattice.PreventiveContract("dv8/y0/yield", 8., 0., 1.)
_OPTS = dict(use_executable_profile=True, front_stop_decel=3.8)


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
        BrakingProfile(8., 2.5, 3.65)
    extended = BrakingProfile(8., 2.5, 3.65, authorized_horizon=2.6)
    assert extended.completion_duration == pytest.approx(2.6)
    triangular = BrakingProfile(.45, .2, 3.8, authorized_horizon=.5)
    assert triangular.completion_duration == pytest.approx(2*sqrt(.45/10))
    assert triangular.peak_decel == pytest.approx(sqrt(4.5))


@pytest.mark.parametrize("remaining", [.5, 5.])
def test_residual_is_continuous_at_every_segment(remaining):
    initial, b, j = 1.25, 3.8, 10.
    p = BrakingProfile.residual(remaining, 2.5, b, j, initial)
    assert p.mode == "residual_trapezoid"
    peak = min(b, sqrt(j*remaining + .5*initial**2))
    hold = max(0., (remaining - (2*peak**2-initial**2)/(2*j)) / peak)
    assert p.peak_decel == pytest.approx(peak)
    assert p.completion_duration == pytest.approx((2*peak - initial) / j + hold)
    assert (p.decel(0.), p.drop(0.), p.integrated_drop(0.)) == (initial, 0., 0.)
    assert p.decel(p.completion_duration) == 0.
    assert p.drop(p.completion_duration) == remaining
    t = np.linspace(0., 3., 1021)
    assert np.max(np.abs(p.jerk(t))) <= j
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
    for d, duration, c in ((remaining, .05, initial), (.05, 2.5, initial), (3., 2.5, b+.01)):
        with pytest.raises(ValueError):
            BrakingProfile.residual(d, duration, b, j, c)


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
        assert old.status == lattice.Feasibility.FEASIBLE
        assert 36. - old.front_margin == pytest.approx(35.117842, abs=5.e-7)
        assert new.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE and new.reason == "front"
        assert abs(36. - new.front_margin - command_stop) < 1.e-12
        late = verify(replace(scene, obstacle=replace(scene.obstacle, s_lo=99., s_hi=100.)), grid,
                      (0., .25), **_OPTS)
        assert late[1].status == lattice.Feasibility.FEASIBLE
        assert late[2].reason == "dynamics"  # completion exceeds the remaining 2.25 seconds
    for elapsed in (0., .15, .55, 1.4):
        ego = replace(scene.ego, v0=16. - p.drop(elapsed), a0=-p.decel(elapsed))
        x = 16.*elapsed - p.integrated_drop(elapsed)
        o = replace(scene.obstacle, s_lo=38.35-x, s_hi=39.15-x, t_onset=1.46-elapsed)
        suffix = replace(scene, ego=ego, obstacle=o)
        _check_owned_stops(suffix, prep, elapsed, command_stop - x, conditional=False)
        assert lattice.committed_front_contact(suffix, _YIELD, elapsed, 0., 0., 1.75, **_OPTS)
        assert rv.revised_front_contact(suffix, prep, elapsed, **_OPTS)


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


def test_r21_e_saturated_yield_clears_the_base_gain_at_tick_59(tmp_path):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait",
                       enable_v52_shared_profile=True, **v5._V5_FULL)
    # Reconstruct the rounded 21/E approach on a straight lane, with the
    # observed weak gear and acceleration. Derive the prior from front data.
    base = Command(.10 / 3., 0., 0., gear=0)
    for tick in range(30, 57):
        e._record_front(v5._approach(tick, 36.18 + (59-tick)*DT*16.16, 3.5, 16.16, .10))
    for tick, gap in enumerate((37.80, 36.99, 36.18, 35.38, 34.57, 33.76, 32.96, 32.15), 57):
        obs = v5._approach(tick, gap, 3.5, 16.16, .10)
        receipt = v5._step(e, obs, base=base)
        assert e.last_applied.gear == 0 and e._front_stop_decel() == 3.65
        if tick < 59:
            assert e.machine.phase == ManeuverPhase.BASE and e.preparation is None
            continue
        assert e.selected_contract_id == "dv5.5/y0/yield"
        if tick > 59:
            assert e.machine.phase == ManeuverPhase.COMMITTED
            if tick == 61:
                assert e.front_prior_score == pytest.approx(.4182, abs=.0003)
            continue

        assert e.machine.phase == ManeuverPhase.PREPARING and receipt.u_selected.brake > 0.
        assert e.config.ego_delay_s == .30
        assert e.front_prior_score == pytest.approx(.3816, abs=.0003)
        assert e.trigger_activate and e.vop_b0 >= .05
        assert e._immediate["dv8/y0/yield"].reason == "dynamics"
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


@pytest.mark.parametrize("speed,accel,gaps,initial", [
    pytest.param(16.16, .10, (36.99, 36.18, 35.38, 34.57), "dv5.5/y0/yield", id="r21-E"),
    # Continue the two reported gaps at constant speed through tick 64.
    pytest.param(14.9, 0., (34.32, *(33.57 - 14.9 * DT * i for i in range(6))), "dv2/y0/early", id="r64-E"),
])
def test_arrival_window_preserves_activation_and_owned_escalation(tmp_path, speed, accel, gaps, initial):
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
        if tick == 58:
            assert e.machine.phase == ManeuverPhase.PREPARING
            assert e.trigger_activate and e.vop_b0 >= .05
            assert e._immediate[initial].front_margin > 0.
        else:
            assert e.machine.phase == ManeuverPhase.COMMITTED
        if tick <= 59:
            assert e.selected_contract_id == initial and e.protective_handoff_mode is None
        if e.revision_applied:
            assert e._revision_decision.best_eval.front_margin > 0.
            assert e.preparation.execution_envelope.authority_mode == "degraded_escalated"
    assert e.selected_contract_id == "dv5.5/y0/yield"
    assert e.tree.ownership.revision_count == (1 if initial == "dv2/y0/early" else 0)


def test_saturated_revision_replaces_remaining_drop_and_reanchors_once():
    scene = _turn12()
    q = next(c for c in lattice.GRID if c.contract_id == "dv2/y0/early")
    owned = BrakingProfile(2., 1.5, 3.8)
    prep = arms._Preparation(q, 0, 16., 0., 0.)
    elapsed = .1
    ego = replace(scene.ego, v0=16.-owned.drop(elapsed), a0=-owned.decel(elapsed))
    revision = rv.RevisionOverlay(100_000_000, 2.6, 6., 0., _YIELD.contract_id, "", horizon_s=2.7)
    profile = rv.combined_profile(replace(scene, ego=ego), prep, elapsed, revision, **_OPTS)
    residual = profile.revision_profile
    assert residual.mode == "residual_trapezoid"
    assert profile.a_long(0.) == pytest.approx(ego.a0)
    assert profile.v(0.) == pytest.approx(ego.v0)
    assert profile.v(profile.T) == pytest.approx(8.)
    extrema = rv.combined_profile_extrema(profile)
    assert extrema.min_a_long == pytest.approx(-3.8)
    assert extrema.max_abs_j_long == pytest.approx(10.)
    assert set(residual.knots()) <= set(profile.knots)
    revision = replace(revision, revision_profile=residual)
    prep = replace(prep, revision=revision)
    executor = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG, enable_v52_shared_profile=True)
    prep = executor._with_envelope(prep, 3.8, "degraded_escalated")
    assert prep.execution_envelope.revision_profile == residual
    for tick in range(52):
        t = tick * DT
        speed = profile.v(t)
        obs = v5._observation(tick=tick+2, speed_mps=speed)
        command = prep.command(obs, v5._BASE, v5._CONFIG, brake_gain=3.8)
        assert speed + DT*(3.*command.throttle - 3.8*command.brake) == pytest.approx(
            profile.v(t+DT), abs=1.e-11)
        if tick in (3, 25, 46):
            measured = replace(scene.ego, v0=speed, a0=profile.a_long(t))
            suffix = rv.combined_profile(replace(scene, ego=measured), prep, elapsed+t, **_OPTS)
            assert suffix.x(.25) == pytest.approx(profile.x(t+.25)-profile.x(t), abs=1.e-11)
            assert suffix.v(.25) == pytest.approx(profile.v(t+.25), abs=1.e-11)


def test_switch_default_cli_batch_reset_and_seal(tmp_path):
    factory = arms.UnifiedContingencyExecutor.from_reset_config
    parser = v5.matrix._matrix_parser()
    name = "enable_v52_shared_profile"
    assert getattr(parser.parse_args([]), name) is False
    legacy = v5._batch(tmp_path)
    assert name not in legacy and v5._batch(tmp_path, **{name: False}) == legacy
    args = parser.parse_args(["--enable-v52-shared-profile"])
    enabled = v5.matrix._policy_config(args, "HEGEL_TREE")
    assert enabled == v5._batch(tmp_path, **{name: True})
    assert enabled[name] is True and name not in v5.matrix._policy_config(args, "G6")
    with pytest.raises(ValueError, match=name):
        v5._batch(tmp_path, arm="G6", **{name: True})
    with pytest.raises(ValueError, match=name):
        factory(dict(legacy, **{name: 1}))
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


@pytest.mark.parametrize("gear", [0, 1])
@pytest.mark.parametrize("decel", [-.1, 0., .49, 3.1])
def test_weak_response_needs_sustained_strong_braking(gear, decel):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", v5._CONFIG,
                                       enable_v5_hidden_physics=True, enable_v52_shared_profile=True)
    assert e._front_stop_decel() == 3.65
    brake = Command(0., 0., .90, gear=gear)
    for tick in range(7):
        v5._step(e, v5._observation(tick=tick, speed_mps=16.), applied=brake)
        assert e._measured_brake_decel is None
    v5._step(e, v5._observation(tick=7, speed_mps=16. - decel*DT), applied=brake)
    assert e._front_stop_decel() == pytest.approx(max(3.2, decel/.90))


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
    return executor


def test_28e_tick_60_keeps_owner_while_emergency_reserve_is_positive(tmp_path):
    e = _committed_witness(tmp_path, two_leaf=True)
    prep = e.preparation
    obs = _witness_observation(60)
    scene = witness._scene(obs)
    b = e._front_stop_decel()
    assert b == 3.65
    assert lattice.committed_front_contact(scene, prep.contract, .1, prep.a0, prep.y0, prep.override_s,
                                           conditional_recovery=True, front_stop_decel=b,
                                           use_executable_profile=True)
    command = e._owned_command(obs, scene, prep, witness.BASE)
    assert e._executable_stop_clear(obs, scene, command, front_stop_decel=b)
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
    # The second leaf no longer authorizes a FIRM yield. Keep the original
    # owner until the first unsafe queued command, then brake on that tick.
    for tick in range(61, 79):
        obs = _witness_observation(tick)
        if tick <= 74:
            scene = witness._scene(obs)
            command = e._owned_command(obs, scene, e.preparation, witness.BASE)
            assert e._executable_stop_clear(obs, scene, command, front_stop_decel=b) == (tick < 74)
        if tick == 74:
            queued = e._queued_braking_dv(obs)
        receipt = v5._step(e, obs, base=witness.BASE)
        assert e.machine.phase == ManeuverPhase.COMMITTED and e.owner_leaf == "0"
        assert e.preparation.execution_envelope == prep.execution_envelope
        assert not e.revision_applied and e.tree.ownership.revision_count == 0
        assert e.protective_handoff_mode == ("BOUNDED_DECEL" if tick >= 74 else None)
        if tick == 74:
            # Full pedal would overspend the remaining 0.234858 m/s at 6 m/s².
            assert receipt.u_selected.brake == pytest.approx(.7828600964) and receipt.u_selected.throttle == 0.
            speed = obs.ego["speed_mps"] + queued - DT * witness.CONFIG.ego_brake_mps2 * receipt.u_selected.brake
            assert speed == pytest.approx(e.preparation.speed_floor_mps)
            assert e.monitor_record["selected_mode"] == "base" and receipt.u_selected == receipt.u_proposed
            assert e.monitor_record["front_margin_m"] is None  # no visible overlap


def _pre_revision_witness(tmp_path):
    e = _committed_witness(tmp_path)
    for tick in range(60, 68):
        v5._step(e, _witness_observation(tick), base=witness.BASE)
        assert e.machine.phase == ManeuverPhase.COMMITTED
        assert not e.revision_applied and e.tree.ownership.revision_count == 0
    return e


def test_atomic_escalation_and_snapshot_replay_through_bounded_handoff(tmp_path):
    e = _pre_revision_witness(tmp_path)
    prep = e.preparation
    v5._step(e, _witness_observation(68), base=witness.BASE)
    assert e.revision_applied and e.tree.ownership.revision_count == 1
    assert e.owner_leaf == e.preparation.revision.leaf_path
    assert all(e._physical_checks[k] for k in ("front_ok", "lane_ok", "side_ok", "rear_ok"))
    envelope = e.preparation.execution_envelope
    assert envelope.authority_mode == "degraded_escalated"
    assert envelope.brake_lower_mps2 == 3.65 and envelope.brake_upper_mps2 == 6.
    assert envelope.owner_epoch == prep.execution_envelope.owner_epoch
    assert envelope.profile_kind == "residual_trapezoid"
    assert envelope.revision_profile == e.preparation.revision.revision_profile
    assert envelope.start_ns == prep.start_ns and envelope.handback_s == e.preparation.handback_s
    assert envelope.effective_delta_v == prep.contract.delta_v + e.preparation.revision.delta_v
    assert envelope.effective_delta_v == 6.5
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
            # Only the last speed sample has a full window of strong braking.
            evidence = 3.2 if tick == 78 else None
            assert item.preparation.execution_envelope == replace(envelope, evidenced_brake_mps2=evidence)
            assert item._owned_front_stop_decel(item.preparation) == (evidence or 3.65)
            assert item.tree.ownership.revision_count == 1
            assert item.protective_handoff_mode == ("BOUNDED_DECEL" if tick >= 76 else None)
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
                                           front_stop_decel=envelope.brake_lower_mps2)
        receipt = e.evaluate(obs, witness.BASE)
        assert e.machine.phase == (ManeuverPhase.RECOVERING if tick < 73 else ManeuverPhase.BASE)
        assert e.monitor_record["prefilter_triggered"]
        assert receipt.u_selected.brake == 1. and receipt.u_selected.throttle == 0.
        e.advance(replace(receipt.u_selected, gear=1))


def test_backup_expiry_has_no_unprotected_tick(tmp_path):
    e = _committed_witness(tmp_path)
    obs = witness._observation(60, 21., 14.605, .253)
    scene = witness._scene(obs)
    command = e._owned_command(obs, scene, e.preparation, witness.BASE)
    assert not e._executable_stop_clear(obs, scene, command, front_stop_decel=e._front_stop_decel())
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


@pytest.mark.parametrize("gap,alternative", [(8., None), (10., "dv2/y0/early")])
def test_nominal_activation_rechecks_anchored_degraded_dynamics(tmp_path, gap, alternative):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait",
                       enable_v52_shared_profile=True, **v5._V5_FULL)
    obs = v5._approach(30, gap, 3.85, 9., -.5)
    scene = v5._scene(obs)
    nominal = e._verified_library(obs, scene, front_stop_decel=None)
    with patch.object(e, "_route", wraps=e._route) as route, patch.object(
            e, "_initiation_expansion", wraps=e._initiation_expansion) as expand:
        v5._step(e, obs)
    assert route.call_count == 1 and route.call_args.args[3] == nominal
    decision = expand.call_args.args[3]
    assert decision.activate and decision.contract_id == "dv3/y0/early"
    rejected = e._immediate[decision.contract_id]
    assert rejected.reason == "dynamics"
    assert e.selected_contract_id == alternative
    if alternative is None:
        assert e.preparation is None and e.machine.phase == ManeuverPhase.BASE
    else:
        p = e.preparation
        assert p.execution_envelope.brake_lower_mps2 == 3.65
        assert p.execution_envelope.owned_profile.peak_decel - p.a0 <= 3.65
        assert e._immediate[alternative].status == lattice.Feasibility.FEASIBLE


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
    assert e._owned_front_stop_decel(e.preparation) == 3.65
    v5._step(e, obs)
    assert e._revision_decision.keep_eval.reason == "dynamics"
    assert e._revision_decision.best_eval.front_margin > 2.87
    assert e.machine.phase == ManeuverPhase.COMMITTED and e.revision_applied
    assert e.selected_contract_id == "dv5.5/y0/yield"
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
    assert gains == [3.65, 3.2, 3.2]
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
    pytest.param(78, 121, witness.GAP, 3.2, 13.643, 14.608, id="r28-N"),
])
def test_bounded_decel_does_not_chatter_on_hidden_stop_deficit(first, last, gap, y, speed, v0):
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
    for tick in range(first, last + 1):
        obs = v5._approach(tick, max(0., gap), y, speed, accel)
        receipt = e.evaluate(obs, v5._BASE)
        assert e.machine.phase == ManeuverPhase.COMMITTED
        assert e.protective_handoff_mode == "BOUNDED_DECEL" and e._physical_checks["front_ok"]
        assert receipt.u_selected == receipt.u_proposed and not e.emergency_active
        queue.append(receipt.u_selected)
        applied = queue.pop(0)
        e.advance(applied)
        accel = -e.config.ego_brake_mps2 * applied.brake
        gap -= DT * (speed + .5 * DT * accel)
        speed += DT * accel
    assert speed == pytest.approx(prep.speed_floor_mps)
    assert e.monitor_record["selected_mode"] == "base"
    assert not e._executable_stop_clear(obs, v5._scene(obs), receipt.u_selected, front_stop_decel=3.65)
