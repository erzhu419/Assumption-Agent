"""E3 sensor and actuator causality, physical replay and rate constraints."""
from __future__ import annotations

from dataclasses import replace
from math import exp, hypot

import numpy as np
import pytest

from hegel_drive_tm import panel_a, scenarios, verifier
from hegel_drive_tm.phase1 import alt_sim as e3
from hegel_drive_tm.phase1 import policies_v3 as v3
from hegel_drive_tm.policies import Track


def test_keyed_noise_and_reacquisition_require_no_future_tracks():
    p = Track(9., 3., .05, 6., 4., 1.8)
    sensor = e3.Sensor("token")
    assert sensor.read(0, {1: p})
    assert not sensor.read(1, {})
    assert not sensor.read(2, {1: p})
    seen = sensor.read(3, {1: p})[1]
    assert seen == e3._perturb(p, "token", 3, 1)
    assert seen != e3._perturb(p, "token", 3, 2)
    assert seen != e3._perturb(p, "token", 4, 1)
    assert seen != e3._perturb(p, "token2", 3, 1)
    for tick in range(100):
        track = e3._perturb(p, "token", tick, 1)
        assert hypot(track.x-p.x, track.y-p.y) <= .12
        assert abs(track.speed-p.speed) <= .15
        assert track.heading == p.heading


def test_rk4_actuator_lag_tracks_first_order_solution():
    a = integral = 0.
    for _ in range(15):
        a, held = e3._servo(a, -1., 12.)
        integral += held*e3.DT
    assert e3.TAU_LAG == .15
    assert a == pytest.approx(exp(-1.)-1., abs=1e-7)
    assert integral == pytest.approx(-.15*exp(-1.), abs=2e-8)
    assert e3._Execution.lookahead(2.) == 5.
    assert e3._Execution.lookahead(10.) == 11.


@pytest.mark.parametrize("kind, eta", [(1, [6., 2., 1., 3.]), (2, [17., 4., 0.])])
def test_subtick_response_and_opponent_jerk(kind, eta):
    block = panel_a.fixture(kind, 1)
    base = e3.replay(block, eta, "A", e3.REGIMES[0])
    assert base.response_s is None
    for regime, delay in zip(e3.REGIMES[1:], (.35, .65, 1.05)):
        branch = e3.replay(block, eta, "A", regime)
        assert branch.response_s == pytest.approx(branch.cue_tick/10+delay)
        i = round(100*branch.response_s)
        original, actual = base.plan.commands[1, :, 0], branch.plan.commands[1, :, 0]
        np.testing.assert_array_equal(actual[:i], original[:i])
        assert actual[i] < original[i]
        assert np.max(np.abs(np.diff(actual))) <= .06+1e-12


@pytest.mark.parametrize("kind", [0, 1, 2, 3])
def test_independent_vehicle_and_swept_microcommand_verification(monkeypatch, kind):
    block = replace(panel_a.fixture(kind, 0), follower=True)
    eta = scenarios.nominal(block)

    def fail(*args):
        pytest.fail("E3 should not invoke the primary arc integrator")

    monkeypatch.setattr(v3, "advance", fail)
    branch = e3.replay(block, eta, "R_L", e3.REGIMES[0])
    plan = branch.plan
    assert plan.commands.shape[1] == 1000 and plan.command_period == .01
    checked = verifier.check(block, plan, verifier.counts())
    assert checked.trace.shape[1] == 2001
    np.testing.assert_allclose(branch.sampled, checked.trace[:, ::20], atol=1e-7, rtol=0.)
    if kind == 0:
        assert checked.status == verifier.Status.VERIFIED
        # .3 in 10 ms would pass the Gate 0 per-100-ms threshold.
        plan.commands[0, 25, 0] = .3
        assert verifier.check(block, plan, verifier.counts()).violation


def test_alternative_replay_is_deterministic_and_checks_every_action(monkeypatch):
    block = panel_a.fixture(2, 1)
    eta = [17., 4., 0.]
    action = e3.replay(block, eta, "R_F", e3.REGIMES[0])
    repeated = e3.replay(block, eta, "R_F", e3.REGIMES[0])
    assert action.log == repeated.log
    np.testing.assert_array_equal(action.plan.commands, repeated.plan.commands)
    calls, original = [], verifier.check

    def watch(b, plan, ledger, **kwargs):
        calls.append((kwargs["duration"], plan.command_period))
        return original(b, plan, ledger, **kwargs)

    monkeypatch.setattr(verifier, "check", watch)
    world = e3.evaluate(block, eta)
    assert calls.count((10., .01)) == 28
    assert tuple(world["modes"]) == e3.REGIMES
    for outcomes in world["modes"].values():
        assert tuple(outcomes) == v3.ACTIONS_V3
        assert all(o["public_prefix_hash"] == world["public_prefix_hash"] for o in outcomes.values())
        assert all(o["status"] != "REPLAY_MISMATCH" for o in outcomes.values())
