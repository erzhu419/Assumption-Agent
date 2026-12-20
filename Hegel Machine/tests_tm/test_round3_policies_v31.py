"""Round 3 replay, response timing and causality tests on synthetic fixtures."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hegel_drive_tm import panel_a, scenarios, solvers, verifier
from hegel_drive_tm.kinematics import Control
from hegel_drive_tm.phase1 import alt_sim, fibers, policies_v3
from hegel_drive_tm.round3 import alt_sim_v31 as e3, policies_v31 as p
from hegel_drive_tm.round3.lane_auth import LaneAuth


@pytest.mark.parametrize("sim, frozen", [(p, policies_v3), (e3, alt_sim)])
def test_frozen_bank_parity_and_independent_plan_branches(sim, frozen):
    block = replace(panel_a.fixture(0, 0), follower=True)
    eta = [13., 5.4, 2.1, 3.6, 0.]
    plan = scenarios.reference(block, eta)
    original = plan.commands.copy()
    for action in policies_v3.ACTIONS_V3:
        expected = frozen.replay(block, eta, action, sim.REGIMES[1])
        branch = sim.replay_plan(block, plan, action, sim.REGIMES[1])
        assert expected.log == branch.log and expected.prefix == branch.prefix
        np.testing.assert_array_equal(expected.plan.commands, branch.plan.commands)
        np.testing.assert_array_equal(plan.commands, original)
    assert p.ACTIONS_V31 == policies_v3.ACTIONS_V3 + ("P_10", "P_15", "P_20")


@pytest.mark.parametrize("issue", [20, 43])
@pytest.mark.parametrize("pulse, length", list(p.PULSES.items()))
def test_pulse_requests_count_from_issue_and_transit_fifo(issue, pulse, length):
    block = panel_a.fixture(0, 1)
    eta = scenarios.nominal(block)
    branch = p.replay(block, eta, pulse, p.REGIMES[0], takeover_tick=issue)
    baseline = p.replay(block, eta, "A", p.REGIMES[0])
    assert branch.log[:issue] == baseline.log[:issue]
    assert branch.plan.commands[0, issue, 0] == baseline.plan.commands[0, issue, 0]
    for k in range(issue, 99):
        _, prev, (cmd, target, _) = branch.log[k]
        activation = branch.sampled[0, k+1, 3]
        if k < issue + length:
            target = -4.
        elif pulse == "P_15":
            target = 2.5 if activation < 6.3 else 0.
        assert cmd == p.shield(activation, prev, target, 0.)
        assert cmd == branch.log[k+1][1]


@pytest.mark.parametrize("sim, expected", [(p, 24), (e3, 32)])
def test_turn4_pulse_is_robust_on_all_eight_narrow_histories(sim, expected):
    b = panel_a.fixture(2, 6)
    target = fibers.terminal_target(b)
    histories = fibers.histories(b, target)
    outcomes = []
    for hist in histories:
        plan = scenarios.reference(b, hist["eta"])
        world = sim.evaluate_plan(b, plan, ("A", "P_15"))
        assert world["supported"] and world["feasible"]
        assert world["task_actions"] == ["P_15"]
        assert world["modes"][sim.REGIMES[0]]["A"]["ego_collision"]
        for regime, row in world["modes"].items():
            assert all(o["lane_authorized"] for o in row.values())
            outcomes.append(row["P_15"])
            a = row["A"]
            bits = world["predicates_by_regime"][regime]
            assert .1*(len(bits)-1) <= a["bracket"][0] < .1*len(bits)
        if sim is e3:
            drift = e3.terminal_drift(b, plan, target)
            assert drift["tau"] == target["tau"] and len(drift["states"]) == 2
            assert drift["position_m"] < .02
    assert len(outcomes) == expected
    assert all(o["progress_margin_m"] > 0. and not o["justified_wait"] for o in outcomes)
    minimum = 6.4624999999998 if sim is p else 6.643617383443889
    assert min(o["progress_margin_m"] for o in outcomes) == pytest.approx(minimum, abs=1e-9)


@pytest.mark.parametrize("sim", [p, e3])
def test_censoring_removes_postcontact_responses_and_wait_observations(sim):
    b = panel_a.fixture(2, 6)
    eta = fibers.histories(b, fibers.terminal_target(b))[0]["eta"]
    regime = sim.REGIMES[1]
    out = sim.evaluate(b, eta, ("A",))["modes"][regime]["A"]
    assert out["assigned_delay_ticks"] == sim.DELAYS[regime]
    assert out["assigned_regime"] == regime
    assert out["realized_cue_tick"] == out["raw_cue_tick"]
    assert out["raw_scheduled_response_s"] > out["tau"]
    for name in ("scheduled_response_s", "first_issued_response_s", "first_physically_changed_s"):
        assert out["raw_"+name] is not None and out["realized_"+name] is None
    assert not out["wait_window_valid"] and not out["justified_wait"]
    assert set(out["wait_tick_ok"]) == set(range(60, 81))


def test_exact_lo_boundary_and_all_twenty_one_valid_wait_ticks_required():
    b = panel_a.fixture(0, 1)
    r = p.replay(b, scenarios.nominal(b), "A", p.REGIMES[1])
    r.wait_tick_ok = {k: True for k in range(60, 81)}
    r.raw_cue_tick = r.first_visible_tick = 80
    r.raw_first_abort_s = 8.
    r.raw_first_physically_changed_s = 8.000001
    diag = p._diagnostics(r, 8.)
    assert diag["wait_window_valid"] and diag["justified_wait"]
    assert diag["realized_first_abort_s"] == 8.
    assert diag["realized_first_physically_changed_s"] is None
    assert diag["realized_cue_tick"] == diag["first_visible_tick"] == 80
    diag = p._diagnostics(r, 7.999999)
    assert not diag["wait_window_valid"] and not diag["justified_wait"]
    assert diag["realized_cue_tick"] is diag["realized_first_abort_s"] is None
    r.raw_cue_tick = 0
    assert p._diagnostics(r, 0.)["realized_cue_tick"] is None
    for k in range(60, 81):
        r.wait_tick_ok[k] = False
        assert not p._diagnostics(r, 10.)["justified_wait"]
        r.wait_tick_ok[k] = True


@pytest.mark.parametrize("sim", [p, e3])
def test_physical_response_compares_executed_nominal_trajectory(sim):
    b = panel_a.fixture(1, 1)
    eta = [6., 2., 1., 3.]
    committed = sim.replay(b, eta, "A", sim.REGIMES[0])
    assert committed.raw_first_physically_changed_s is None
    for mode in sim.REGIMES[1:]:
        r = sim.replay(b, eta, "A", mode)
        assert r.raw_first_issued_response_s == pytest.approx((r.raw_cue_tick+sim.DELAYS[mode])/10)
        delta = np.abs(r.plan.commands[1]-committed.plan.commands[1])
        first = np.flatnonzero((delta > 1e-12).any(axis=1))[0]
        assert r.raw_first_physically_changed_s == pytest.approx(10.*first/len(delta))


@pytest.mark.parametrize("pair, tie", [([0, 1], False), ([1, 2], False), ([0, 1], True)])
def test_collision_pair_and_tie_classification(monkeypatch, pair, tie):
    b = panel_a.fixture(2, 2)
    block = replace(b, speed=4.5, box=scenarios.bounds(2, 4.5, b.width))
    z = solvers.terminal(block, 0, verifier.counts())
    t, d, v = z["tau"], block.side*z["states"][1][1], z["states"][1][3]
    original = verifier.check

    def event_check(b, plan, calls, **kwargs):
        checked = original(b, plan, calls, **kwargs)
        if checked.event is not None:
            checked.event.update(pair=pair, tie=tie)
        return checked

    monkeypatch.setattr(verifier, "check", event_check)
    w = p.evaluate(block, [d + v*t, v, 0.], ("A", "R_F"))
    o = w["modes"][p.REGIMES[0]]["A"]
    assert o["all_pair_collision"] and w["W_allpair"]
    assert w["W_ego"] == (0 in pair and not tie)
    assert o["ego_collision"] == (0 in pair and not tie)
    assert o["external_only_collision"] == (0 not in pair and not tie)
    assert o["collision_tie_censored"] is tie


def test_unknown_authorization_preserves_drivable_sensitivity(monkeypatch):
    b = panel_a.fixture(2, 1)
    monkeypatch.setattr(p.lane_auth, "for_block", lambda b: LaneAuth(b.token, []))
    world = p.evaluate(b, scenarios.nominal(b), ("A",))
    assert world["drivable_task_actions"] == ["A"] and world["safe_actions"] == []
    assert not world["eligible_ego"]
    for m in world["modes"].values():
        assert m["A"]["lane_auth_unknown"] and m["A"]["lane_failure"]
        assert not m["A"]["road_offroad"] and m["A"]["drivable_collision_safe"]


def test_external_shadow_state_uses_only_public_observations_and_new_branch_memory():
    b = panel_a.fixture(0, 1)
    eta = scenarios.nominal(b)
    memories = []

    def planner(obs):
        if obs.tick == 20:
            assert not obs.memory
            memories.append(obs.memory)
        assert set(vars(obs)) == {"tick", "ego", "tracks", "queue", "activation_speed",
                                  "history", "route", "memory"}
        assert not hasattr(obs.route, "token") and obs.tracks == tuple(sorted(obs.tracks))
        assert len(obs.history) == obs.tick
        obs.memory[obs.tick] = True
        return Control(-.1, 0.)

    w = p.evaluate(b, eta, ("A", "PDM"), takeover_tick=43, external_policy_fn=planner)
    assert len({id(m) for m in memories}) == 3
    for m in w["modes"].values():
        o = m["PDM"]
        assert o["first_action_tick"] == 43 and o["planner_calls"] == 80
        assert not o["planner_failures"] and o["planner_cpu_s"] > 0.
    def fail(_):
        raise RuntimeError("no plan")

    w = p.evaluate(b, eta, ("PDM", "R_F"), external_policy_fn=fail)
    assert all(m["PDM"]["censored"] and m["PDM"]["planner_failures"] == 1
               for m in w["modes"].values())
    assert not w["W_ego"] and "PDM" not in w["safe_actions"]
    with pytest.raises(ValueError):
        p.evaluate(b, eta, ("PDM",))
