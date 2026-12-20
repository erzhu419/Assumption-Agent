"""v3 regression probes and coverage of every intervention's public inputs."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import shapely

from hegel_drive_tm import panel_a, scenarios, solvers, verifier
from hegel_drive_tm.kinematics import Control, State
from hegel_drive_tm.phase1 import policies_v3 as p
from hegel_drive_tm.policies import Track
from hegel_drive_tm.road import Road
from hegel_drive_tm.scenarios import CAR, EGO


def _merge(follower):
    b = panel_a.fixture(0, 0)
    return replace(b, speed=9., follower=follower, box=scenarios.bounds(0, 9., b.width))


def test_rear_trigger_probe_is_retired_and_lead_merge_aborts():
    b = _merge(True)
    eta = [15.5, 7.5, 2.1, 3.6, 0.]
    r = p.replay(b, eta, "R_F", "B0_commit")
    assert all(entry[2][2] < 0 for entry in r.log)
    assert p.evaluate(b, eta, ("A", "R_F"))["task_actions"] == ["A", "R_F"]
    b, eta = _merge(False), [13., 7.5, 2.1, 3.6, 0.]
    r = p.replay(b, eta, "A", "B1_0.4")
    assert r.aborted and r.response_s == pytest.approx(.1*r.cue_tick + .4)
    np.testing.assert_array_equal(r.plan.commands[1, :, 0], 0.)
    checked = verifier.check(b, r.plan, verifier.counts())
    assert checked.status == verifier.Status.VERIFIED
    assert checked.trace[1, -1, 1] == pytest.approx(b.width, abs=.05)


@pytest.mark.parametrize("kind", [0, 3])
def test_body_center_threshold_separates_abort_and_brake(kind):
    b = panel_a.fixture(kind, 0)
    plan = scenarios.reference(b, scenarios.nominal(b))
    ego = State(-EGO.offset, 0., 0., 7.)
    for dx, expected in [(-5., False), (0., False), (EGO.length/2, False),
                         (EGO.length/2 + .001, True)]:
        other = State(dx-CAR.offset, 1.6, 0., 7.)
        cmd, abort = p._yield(b, plan, ego, other, Control(0., 0.), Control(0., 0.),
                              False, 6., verifier.counts())
        assert abort is expected
        assert cmd.a == (0. if abort else -1.2)


@pytest.mark.parametrize("kind, eta, brake", [(1, [6., 2., 1., 3.], -3.5),
                                             (2, [17., 4., 0.], -4.5)])
def test_crossing_yields_after_observed_cue(kind, eta, brake):
    b = panel_a.fixture(kind, 1)
    committed = p.replay(b, eta, "A", p.REGIMES[0]).plan.commands[1]
    for delay, regime in zip((4, 8), p.REGIMES[1:]):
        r = p.replay(b, eta, "A", regime)
        t = r.cue_tick + delay
        assert r.response_s == pytest.approx(t/10)
        np.testing.assert_array_equal(r.plan.commands[1, :t], committed[:t])
        assert r.plan.commands[1, t, 0] < committed[t, 0]
        assert r.plan.commands[1, t+5, 0] == brake


def _pulse(monkeypatch, track):
    monkeypatch.setattr(p._Execution, "sense",
                        lambda self, tick, calls: {1: track} if tick == 20 else {})


def test_shared_fifo_and_fifth_clear_tick_release(monkeypatch):
    _pulse(monkeypatch, Track(12., 0., 0., 0., .6, .6))
    b = _merge(False)
    runs = {a: p.replay(b, scenarios.nominal(b), a, p.REGIMES[0]) for a in p.ACTIONS_V3}
    assert len({r.prefix for r in runs.values()}) == 1
    for r in runs.values():
        for prev, curr in zip(r.log, r.log[1:]):
            assert prev[2][0] == curr[1]
        assert r.plan.commands[0, 20, 0] == 0.
        assert np.abs(np.diff(r.plan.commands[0, :, 0])).max() <= 1.2 + 1e-10
        assert np.abs(np.diff(r.plan.commands[0, :, 1])).max() <= .05 + 1e-10
    np.testing.assert_allclose(runs["R_F"].plan.commands[0, 20:27, 0],
                               [0., -1.2, -2.4, -3.6, -4.8, -5., -3.8])
    assert runs["R_M"].plan.commands[0, :, 0].min() == -3.
    assert runs["R_L"].plan.commands[0, 21, 1] > 0.
    assert runs["R_R"].plan.commands[0, 21, 1] < 0.
    delayed = p.replay(b, scenarios.nominal(b), "R_F", p.REGIMES[0], takeover_tick=25)
    assert delayed.log == runs["A"].log


def test_longer_horizon_and_rear_guard(monkeypatch):
    b = _merge(False)
    _pulse(monkeypatch, Track((EGO.length+.6)/2 + 1.8*b.speed, 0., 0., 0., .6, .6))
    for action in ("R_F", "R_M", "R_G", "R_L", "R_R"):
        r = p.replay(b, scenarios.nominal(b), action, p.REGIMES[0])
        assert (r.log[20][2][2] == 20) == (action in ("R_M", "R_L", "R_R"))
    rear = Track(-11., 0., 0., 9., CAR.length, CAR.width)
    assert p._rear_cap([rear]) == pytest.approx(-(11.-(CAR.length+EGO.length)/2)/3)
    assert p._rear_cap([rear._replace(x=-5.)]) == -1.5
    assert p._rear_cap([rear._replace(y=4.), rear._replace(x=-14.1)]) == -5.
    assert not p._forward(rear._replace(x=-EGO.length*.25))
    assert p._forward(rear._replace(x=-EGO.length*.25 + .01))


def test_caution_and_public_history_predicates(monkeypatch):
    b = _merge(False)
    occluder = Track(22., 8., 0., 0., 3.5, 8.)
    assert p._near_occluder([occluder])
    assert not p._near_occluder([occluder._replace(x=26.1), occluder._replace(speed=1.)])
    monkeypatch.setattr(p._Execution, "sense", lambda self, tick, calls: {2: occluder})
    r = p.replay(b, scenarios.nominal(b), "R_C", p.REGIMES[0])
    assert r.plan.commands[0, :, 0].min() == -2.
    assert r.log[70][0][0].v == pytest.approx(4.5, abs=1e-7)
    history = p.public_predicates(r.log)
    assert history[0]["visible_occluder_near"] and not history[24]["visible_before_t25"]
    track = Track(16., 0., 0., 3., 4.4, 1.8)
    r.log[23] = ((r.log[23][0][0], (track,)), None, None)
    r.log[24] = ((r.log[24][0][0], (track._replace(speed=2.9),)), None, None)
    revised = p.public_predicates(r.log)
    assert revised[:23] == history[:23]
    assert all(revised[24].values())


def test_lateral_escape_requires_swept_drivable_area(monkeypatch):
    _pulse(monkeypatch, Track(10., 0., 0., 0., .6, .6))
    narrow = Road.synthetic()
    narrow.area = shapely.box(-50., -1.3, 150., 1.3)
    b = replace(panel_a.fixture(2, 1), road=narrow)
    world = p.evaluate(b, scenarios.nominal(b), ("A", "R_L", "R_R"))
    assert world["safe_actions"] == ["A"]
    for a in ("R_L", "R_R"):
        assert world["modes"]["B0_commit"][a]["offroad"]


def test_task_progress_is_separate_from_safety_and_comfort():
    b = _merge(False)
    r = p.replay(b, scenarios.nominal(b), "A", p.REGIMES[0])
    r.plan.commands[0, 21:, 0] = np.maximum(-5., -1.2*np.arange(1, 80))
    checked = verifier.check(b, r.plan, verifier.counts())
    for justified in (True, False):
        r.justified = justified
        out = p._score(b, r, checked, verifier.counts())
        assert out["collision_safe"] and out["needs_wait_override"]
        assert out["progress_margin_m"] == out["progress"] - out["required_progress"] < 0
        assert out["task_success"] is justified
        assert 0. < out["comfort"] < 6*25


def test_probe_twins_have_identical_public_prefix_and_different_rescue():
    b = panel_a.fixture(2, 2)
    b = replace(b, speed=4.5, box=scenarios.bounds(2, 4.5, b.width))
    z = solvers.terminal(b, 0, verifier.counts())
    t, d, u = z["tau"], b.side*z["states"][1][1], z["states"][1][3]
    worlds = [p.evaluate(b, [d + u*t - .5*a*t*t, u - a*t, a]) for a in (-.5, 0.)]
    assert worlds[0]["public_prefix_hash"] == worlds[1]["public_prefix_hash"]
    assert [w["first_visible_tick"] for w in worlds] == [22, 21]
    assert [w["W_collision"] for w in worlds] == [False, True]
    assert [w["hit_pattern"] for w in worlds] == ["B0+B1", "B0+B1"]
    for world in worlds:
        last = len(world["predicates"]) - 1
        assert last < 10*world["modes"][p.REGIMES[0]]["A"]["tau"] <= last + 1.001
        for regime in world["modes"].values():
            assert tuple(regime) == p.ACTIONS_V3
            for name, out in regime.items():
                assert out["takeover_command"] == worlds[0]["modes"][p.REGIMES[0]][name]["takeover_command"]
                assert out["public_prefix_hash"] == world["public_prefix_hash"]
                assert not out["task_success"] or out["collision_safe"]
                assert out["collision_safe"] == (out["status"] == "VERIFIED")
