"""The IDM and rescue policies see only public history and their command queue."""
from __future__ import annotations

from dataclasses import replace
from math import pi

import numpy as np
import pytest

from hegel_drive_tm import policies
from hegel_drive_tm.blocks import Block
from hegel_drive_tm.kinematics import Control, State, validate
from hegel_drive_tm.policies import Track, _risk, observe, replay, shield
from hegel_drive_tm.road import Road
from hegel_drive_tm.scenarios import CAR, EGO, WALKER, REGIMES, bounds, follow_dist, nominal, reference
from hegel_drive_tm.verifier import Status, check, counts, integrate


def block(i, follower=True):
    width = (3.4, 4., 7., 3.4)[i]
    road = Road.synthetic(.02 if i == 3 else 0.)
    return Block("fixture", "fixture", i, road, 0., 7., 1, width, follower, bounds(i, 7., width))


def test_sightline_and_anonymity():
    ego = State(0., 0., 0., 7.)
    ped = State(15., 4., -pi/2, 2.)
    other = State(7., 2., pi/6, 0.)
    hidden = observe([ego, ped, other], [EGO, WALKER, CAR], ped=True)
    assert len(hidden) == 1 and hidden[0].length == CAR.length
    assert hidden == observe([ego, other], [EGO, CAR])
    shifted = State(7., -3., pi/6, 0.)
    clear = observe([ego, ped, shifted], [EGO, WALKER, CAR], ped=True)
    assert len(clear) == 2
    assert clear == observe([ego, shifted, ped], [EGO, CAR, WALKER])
    assert Track._fields == ("x", "y", "heading", "speed", "length", "width")


def test_linear_oriented_sweep_and_exact_horizon():
    extent = (EGO.length + .6)/2
    assert _risk(5., 0., Track(extent+7.5, 0., 0., 0., .6, .6), counts())
    assert not _risk(5., 0., Track(extent+7.501, 0., 0., 0., .6, .6), counts())
    assert _risk(5., 0., Track(4., 3., -pi/2, 3., .6, .6), counts())
    assert not _risk(5., 0., Track(4., 3., pi/2, 3., .6, .6), counts())
    track = Track(6., 3.5, 0., 0., .6, .6)
    assert not _risk(6., 0., track, counts())
    assert _risk(6., .12, track, counts())


def test_current_public_observation_and_one_tick_fifo_for_both_policies(monkeypatch):
    b = block(0, follower=False)
    eta = nominal(b)
    base = reference(b, eta)
    # One lead appears at takeover. It is close enough for IDM braking
    # but has zero closing speed, so no rescue override should occur.
    tick = iter(list(range(100)) * 2)
    lead = Track(12., 0., 0., b.speed, CAR.length, CAR.width)
    monkeypatch.setattr(policies, "_observe", lambda *args: {1: lead} if next(tick) == 20 else {})
    a = replay(b, eta, "A", "B0_commit")
    r = replay(b, eta, "R", "B0_commit")
    assert a.prefix == r.prefix and a.fork == r.fork
    assert a.log == r.log and len(r.log) == 100
    assert policies.LOCK["A"]["perception_ticks"] == policies.LOCK["R"]["perception_ticks"] == 0
    for branch in (a, r):
        assert branch.log[20][0][1] == (lead,)
        np.testing.assert_array_equal(branch.plan.commands[0, :21], base.commands[0, :21])
        assert branch.plan.commands[0, 21, 0] == -1.2
        assert branch.plan.commands[0, 22, 0] == 0.
        for previous, current in zip(branch.log, branch.log[1:]):
            assert previous[2][0] == current[1]


def test_rescue_releases_on_fifth_clear_tick(monkeypatch):
    b = block(0, follower=False)
    tick = iter(range(100))
    stopped = Track(12., 0., 0., 0., CAR.length, CAR.width)
    monkeypatch.setattr(policies, "_observe", lambda *args: {1: stopped} if next(tick) == 20 else {})
    r = replay(b, nominal(b), "R", "B0_commit")
    assert r.cue_tick == r.log[-1][2][2] == 20
    # Jerk-limited commands issued on ticks 20..24 take effect on 21..25.
    # Tick 25 has seen a full 0.5 s clear and starts unwinding the brake.
    np.testing.assert_allclose(r.plan.commands[0, 20:27, 0], [0., -1.2, -2.4, -3.6, -4.8, -5., -3.8])


@pytest.mark.parametrize("speed", [5., 7., 8.5, 9.])
def test_follower_reset_is_idm_equilibrium(speed):
    b = replace(block(0), speed=speed, box=bounds(0, speed, 3.4))
    plan = reference(b, nominal(b))
    spacing = plan.reset[0, 0] - plan.reset[plan.follower, 0]
    assert spacing == follow_dist(speed) == max(7., round(speed, 1))
    assert policies._follow(speed, speed, spacing, speed) == pytest.approx(0.)
    assert policies.LOCK["follower"]["delay_ticks"] == 6
    assert check(b, replay(b, nominal(b), "A", "B0_commit").plan, counts()).status == Status.VERIFIED


def test_emergency_braking_can_cause_delayed_rear_contact():
    # A slightly slower car merges ahead. Both policies see the same traffic.
    b = replace(block(0), speed=9., box=bounds(0, 9., 3.4))
    eta = [7.5, 8.5, 1.4, 3.6, 0.]
    a = replay(b, eta, "A", "B0_commit")
    r = replay(b, eta, "R", "B0_commit")
    assert a.prefix == r.prefix and a.fork == r.fork
    assert min(a.plan.commands[0, :, 0]) >= -3.
    assert min(r.plan.commands[0, :, 0]) == -5.
    assert check(b, a.plan, counts()).status == Status.VERIFIED
    impact = check(b, r.plan, counts())
    assert impact.status == Status.EVENT_MISS
    assert impact.event["pair"] == [0, r.plan.follower]
    # A braking command changes the observed leader speed at the next tick.
    # The follower acts six ticks after that first changed observation.
    first_slow = next(i for i, ((ego, _), _, _) in enumerate(r.log) if ego.v < b.speed)
    first_brake = np.flatnonzero(r.plan.commands[r.plan.follower, :, 0] < -.01)[0]
    assert first_brake == first_slow + 6


def test_delayed_cue_before_takeover_reconstructs_distinct_pasts():
    # The zero-width straight limit supplies an immediately visible lead.
    b = replace(block(0), width=0.)
    eta = [6., 4., 2., 3.6, 0.]
    committed, fast, slow = [replay(b, eta, "A", key) for key in REGIMES]
    for reaction, ticks in [(fast, 4), (slow, 8)]:
        assert reaction.cue_tick == 0
        assert reaction.prefix[:ticks+1] == committed.prefix[:ticks+1]
        assert reaction.prefix[ticks+1] != committed.prefix[ticks+1]
        assert reaction.plan.commands[1, ticks, 0] == -1.2
    assert len({committed.prefix, fast.prefix, slow.prefix}) == 3


def test_hidden_trajectories_and_changed_metadata_cannot_affect_ego_until_reveal():
    b = block(1)
    moving = [b.box[0][0], 2., 1.3, 3.]
    waiting = moving.copy()
    waiting[2] = 2.3
    p = replay(b, moving, "R", "B0_commit")
    q = replay(b, waiting, "R", "B0_commit")
    assert p.prefix != q.prefix
    assert p.log[:21] == q.log[:21] and p.fork == q.fork
    assert p.log[21:] != q.log[21:]
    disguised = replace(b, token="unrelated", parent="unrelated", timepoint=999999)
    assert replay(disguised, moving, "R", "B0_commit").log == p.log


@pytest.mark.parametrize("i", range(4))
def test_public_replay_agrees_with_independent_fine_step(i):
    b = block(i)
    for regime in REGIMES:
        branch = replay(b, nominal(b), "R", regime)
        trace = integrate(branch.plan, 10., .01, counts())
        actual = [[s.x, s.y, s.theta, s.v] for (s, _), _, _ in branch.log]
        np.testing.assert_allclose(actual, trace[0, :-1:10], atol=2e-10)
        assert branch.calls["geometry"] > 0
        assert branch.calls["dynamics"] == (len(branch.plan.bodies) - int(branch.plan.static >= 0))*200
        for j in (0, branch.plan.follower):
            previous = None
            for tick, command in enumerate(branch.plan.commands[j]):
                control = Control(*command)
                validate(State(*trace[j, tick*10]), control, previous, .1)
                previous = control


def test_shield_saturates_on_friction_and_rates():
    cmd = shield(12., Control(-2.4, .04), -5., .2)
    validate(State(0., 0., 0., 12.), cmd, Control(-2.4, .04), .1)
    assert cmd.a == pytest.approx(-3.6)
    assert cmd.a**2 + (cmd.kappa*12**2)**2 == pytest.approx(64.)


def test_unlocked_policy_or_regime_rejected():
    b = block(0)
    for policy, regime in (("lattice", "B0_commit"), ("A", "adaptive")):
        with pytest.raises(ValueError, match="unlocked"):
            replay(b, nominal(b), policy, regime)
