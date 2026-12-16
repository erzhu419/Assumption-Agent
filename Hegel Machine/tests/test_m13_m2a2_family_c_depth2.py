"""Offline checks for Family C and metered depth-two sub-calibration."""
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from itertools import product
import math
from random import Random
from statistics import NormalDist

import pytest

from hegel_machine.cognition.m13_contracts import IndependentTrialLedger
from hegel_machine.cognition.m13_credit import M13CreditLedger
from hegel_machine.cognition.m13_investigation import (
    ExponentialRelaxationInstrument, InvestigationFrame, InvestigationObligation,
    InvestigationResult, InvestigationStatus as Status, LocalNonlinearInstrument,
    RecursiveInvestigationExecutor, enumerate_local_nonlinear_benchmark,
    run_adaptive_flat_nonlinear_planner, run_exponential_relaxation_investigation,
    run_local_nonlinear_investigation, test_single_exponential_joint_residual as joint_residual,
)
from m13_family_c_traffic import (
    ACTIONS, CHANNELS, REGIMES, ArterialBottleneckEnv, FamilyCScenarioGenerator,
    TrafficObjective, TrafficState, family_c_aliasing_witness, family_c_negative_control_witness,
    gaussian_bin_probabilities, solve_family_c_belief_dp, tv_coupling_bound,
)


def test_family_c_exact_flow_conservation_and_no_leakage():
    rng = Random(700)
    for i in range(24):
        horizon = rng.randint(3, 15)
        env = ArterialBottleneckEnv(FamilyCScenarioGenerator(37, horizon).sample(i))
        for t in range(horizon):
            before = env.state
            k = rng.choice(ACTIONS)
            public, reward = env.step(k)
            after = env.state
            arrivals = before.arrivals[t]
            assert after.N == before.N + sum(arrivals) - before.D
            for branch, green in enumerate((k, 4 - k)):
                d = min(before.n[branch], before.r[branch])
                room = before.K[branch] - before.n[branch] + d
                f = min(before.q[branch], green, before.c[branch], room)
                assert after.f[branch] == f
                assert after.q[branch] == before.q[branch] + arrivals[branch] - f >= 0
                assert 0 <= after.n[branch] == before.n[branch] - d + f <= after.K[branch]
            assert reward == F(after.D, 6)
            assert public == env.public_view() == dict(N=after.N, D=after.D, k_prev=k,
                                                       prev_reward=float(reward), t=t + 1)

    # A blocked full cell keeps its entire queue. Probe pulses and waits share one clock.
    state = TrafficState((9, 5), (3, 2), r=(0, 3), arrivals=((2, 1), (0, 0), (1, 1)),
                         offset=F(-2), drift=F(1, 7), gains=(F(-2), F(1)), installation=F(1, 2))
    objective = TrafficObjective(dt=2, lambda_s=3, lambda_T=4, scale=500)
    env = ArterialBottleneckEnv(state, objective=objective, perturb_cost=F(1, 50))
    assert env.public_view() == dict(N=19, D=2, k_prev=2, prev_reward=0, t=0)
    env.record_proposal(F(1, 8))
    env.step_perturb(3, duration=2)
    assert env.state.t == 2 and env.state.n[0] == 3 and env.state.q[0] == 11
    assert env.read_reference(0) == -2 + F(2, 7)
    assert env.read_channel("n0") - env.read_reference(0) == F(-3, 2)
    assert env.read_channel("f1") - env.read_reference(0, 1) == F(1, 2)
    env.wait()
    assert env.state.t == 3 and env.state.k_prev == 2 and env.state.q[0] == 12
    loss = 2 * (19 + 20 + 19) + 3 * 2 + 4 * env.state.N
    outcome = env.outcome()
    assert (outcome.raw_loss, outcome.utility) == (loss, -F(loss, 500))
    assert (outcome.measurement_cost, outcome.perturbation_cost, outcome.proposal_cost) == (
        F(15, 100), F(2, 50), F(1, 8),
    )
    primitives = env.primitives(branch=1)
    assert set(primitives) == {"read_channel", "read_reference", "step_perturb", "wait"}
    for index, name in enumerate(CHANNELS):
        assert primitives["read_channel"](index) == float(env.read_channel(name))
    assert primitives["read_reference"](1) == float(env.read_reference(1, 1))
    for bad in (0, 4, True, 1.5):
        with pytest.raises(ValueError):
            env.step_perturb(bad)
    with pytest.raises(ValueError):
        env.read_channel("c0")
    with pytest.raises(ValueError):
        env.read_reference(1.01)
    assert env.state.t == 3


def test_family_c_three_way_aliasing_exact_witness():
    for offset in (F(2, 7), F(-101, 3)):
        w = family_c_aliasing_witness(offset)
        assert all(s.public_view() == dict(N=10, D=3, k_prev=2, prev_reward=0, t=0) for s in w.states)
        assert w.payoffs == tuple(tuple(F(x, 6) for x in row)
                                  for row in ((2, 3, 4), (3, 4, 3), (5, 4, 3)))
        assert all(row.count(max(row)) == 1 for row in w.payoffs)
        assert w.optimal_actions == w.protocol_actions == (3, 2, 1)
        assert w.differences == (1, F(5, 6), F(1, 2))
        assert w.V_passive == F(11, 18) and w.V_revealed == F(13, 18)
        assert w.VOI_C == F(1, 9) and w.NVOI_C == F(23, 450)
        assert w.VOI_C - w.NVOI_C == 2 * F(3, 100)
        assert all(type(x) is F for x in (w.V_passive, w.V_revealed, w.VOI_C, w.NVOI_C))


def test_family_c_negative_control_zero_queue_voi():
    w = family_c_negative_control_witness()
    assert w.queue_probe_voi == F(0)
    assert w.V_passive == F(7, 6) and w.V_clairvoyant == F(8, 6)
    assert all(type(x) is F for x in (w.V_passive, w.V_clairvoyant, w.queue_probe_voi))
    assert w.extreme_discharges == ((4, 2), (2, 4))
    assert {s.q for s in w.states} == {(6, 6)}
    assert {s.transition(2).D for s in w.states} == {3}
    for k in (1, 3):
        returns = []
        for s in w.states:
            env = ArterialBottleneckEnv(s)
            public, first = env.step(k)
            # A full discharge means the extreme matched the capacity orientation.
            second_action = k if public["D"] == 4 else 4 - k
            assert (second_action, 4 - second_action) == s.c
            _, second = env.step(second_action)
            returns.append(first + second)
        assert sum(returns) / 2 == w.V_passive


def test_family_c_belief_state_dp_exact_and_quantized_noise():
    a = family_c_aliasing_witness(offset=0)
    b = family_c_negative_control_witness()
    solve = solve_family_c_belief_dp
    for w, horizon, revealed in ((a, 1, a.V_revealed), (b, 2, b.V_clairvoyant)):
        passive = solve(w.states, horizon)
        assert type(passive) is F and passive == w.V_passive
        assert sum(solve([s], horizon) for s in w.states) / len(w.states) == revealed
    assert solve(b.states, 2, reads=1, measurements=("q0", "q1"), read_cost=0) == b.V_passive
    assert solve(a.states, 1, reads=1) == a.V_revealed - F(3, 100)
    assert solve(a.states, 1, reads=1, read_cost=1) == a.V_passive
    assert solve(a.states, 1, prior=(F(9, 10), F(1, 10), F(0))) == F(39, 60)

    # Unknown offsets give overlapping channel readings. A second probe resolves the alias.
    prior = tuple(replace(s, offset=bias) for s in a.states for bias in (F(0), F(1, 6)))
    probes = ("q0", ("reference", F(0), 0))
    assert [solve(prior, 1, reads=i, measurements=probes, read_cost=0) for i in range(3)] == [
        a.V_passive, F(25, 36), a.V_revealed,
    ]
    # With four offsets, three of twelve signals identify the action on the first read.
    prior = tuple(replace(s, offset=F(i, 6)) for s in a.states for i in range(4))
    assert solve(prior, 1, reads=2, measurements=probes) == a.V_revealed - F(7, 4) * F(3, 100)
    paths = [TrafficState((1, 1), (1, 1), arrivals=(arrival,)) for arrival in ((3, 0), (0, 3))]
    assert solve(paths, 2) == F(2, 3)
    assert solve(paths, 2, reads=1, read_cost=0) == F(5, 6)
    objective = TrafficObjective(lambda_T=2, lambda_s=F(1, 4))
    returns = []
    for sequence in product(ACTIONS, repeat=2):
        env = ArterialBottleneckEnv(a.states[0], objective=objective)
        for action in sequence:
            env.step(action)
        returns.append(env.outcome().utility)
    assert solve(a.states[:1], 2, objective=objective) == max(returns)

    # Integrate the optimal public-bin decision directly, including both infinite tails.
    edges, sigma = (2 / 3, 11 / 12), 0.05
    masses = []
    for mean in a.differences:
        p = gaussian_bin_probabilities(mean, sigma, edges)
        cdf = NormalDist(float(mean), sigma).cdf
        assert p == pytest.approx((cdf(edges[0]), cdf(edges[1]) - cdf(edges[0]), 1 - cdf(edges[1])))
        assert sum(p) == pytest.approx(1) and min(p) >= 0
        masses.append(p)
    direct = sum(max(sum(p[y] * row[k] for p, row in zip(masses, a.payoffs))
                     for k in range(3)) for y in range(3)) / 3
    noisy = solve(a.states, 1, reads=1, read_cost=0, sigma=sigma, bin_edges=edges)
    assert a.V_passive < noisy < a.V_revealed and noisy == pytest.approx(direct)
    epsilon = max(1 - p[2 - i] for i, p in enumerate(masses))
    assert a.V_revealed - noisy <= tv_coupling_bound(1, 1, epsilon, 1)
    assert tv_coupling_bound(3, 4, 0.01, 2) == pytest.approx(0.14)
    with pytest.raises(ValueError):
        solve(a.states, 1, reads=1, sigma=sigma, bin_edges=edges[::-1])


def test_family_c_generator_orthogonal_drift_and_rng_independence():
    generator = FamilyCScenarioGenerator("traffic", horizon=9)
    assert set(REGIMES) == {"normal", "demand", "capacity", "spillback"}
    for regime in REGIMES:
        for index in range(6):
            base = generator.sample(index, regime=regime, drift=False, mirror=False)
            drift = generator.sample(index, regime=regime, drift=True, mirror=False)
            assert drift.drift and replace(drift, drift=0) == base
            mirror = generator.sample(index, regime=regime, drift=True, mirror=True)
            for name in ("q", "n", "c", "r", "K", "gains"):
                assert getattr(mirror, name) == getattr(drift, name)[::-1]
            assert mirror.arrivals == tuple(x[::-1] for x in drift.arrivals)
            assert drift.arrivals[:4] == replace(generator, horizon=4).sample(
                index, regime=regime, drift=True, mirror=False,
            ).arrivals
            paid, passive = (ArterialBottleneckEnv(drift, seed=index, sigma=0.01) for _ in range(2))
            for t in range(generator.horizon):
                paid.read_channel(CHANNELS[t % 6])
                paid.read_reference(0)
                assert paid.step(1 + t % 3) == passive.step(1 + t % 3)
                assert paid.state == passive.state
            assert paid.outcome().measurement_cost > passive.outcome().measurement_cost == 0
    left, right = generator.capacity_pair(1)
    assert left.c != right.c and replace(left, c=right.c) == right
    assert generator.sample(17) == generator.sample(17)
    assert len({generator.sample(i).arrivals for i in range(16)}) > 8
    assert {bool(generator.sample(i).drift) for i in range(16)} == {True, False}


def test_depth2_recursion_invariants_budget_and_no_rollback():
    root = InvestigationObligation("trial", None, 1, "target", ("a", "b"), ("unique",),
                                   ("reference", "target"), (), 6, 0.18, 6)
    child = replace(root, obligation_id="child", parent_id="trial", depth=2,
                    allowed_protocol_ids=("reference",), remaining_reads=1,
                    remaining_cost=0.03, remaining_time=1)
    for bad in (dict(depth=0), dict(parent_id="trial"), dict(depth=2), dict(depth=True)):
        with pytest.raises(ValueError):
            replace(root, **bad)
    with pytest.raises(ValueError, match="Recursion depth cap exceeded"):
        replace(child, depth=3, parent_id="child", obligation_id="grandchild")
    with pytest.raises(FrozenInstanceError):
        root.depth = 2
    with pytest.raises(ValueError):
        RecursiveInvestigationExecutor(child)

    executor = RecursiveInvestigationExecutor(root)
    assert executor.frame.active_child_id is None

    def failed_read():
        assert executor.cost == executor.credit.explore_spent == 0.03
        raise RuntimeError("sensor failed")

    with pytest.raises(RuntimeError, match="sensor failed"):
        executor.read("target", failed_read)
    assert executor.read("target", lambda: 0.5) == 0.5
    frame = executor.reserve_child_budget(child)
    assert isinstance(frame, InvestigationFrame) and frame.active_child_id == "child"
    with pytest.raises(ValueError, match="Recursion depth cap exceeded"):
        executor.reserve_child_budget(child)
    with pytest.raises(ValueError, match="Unauthorized"):
        executor.read("target", lambda: 1, frame=frame)
    assert executor.read("reference", lambda: 1, frame=frame) == 1
    denied = executor.read("reference", lambda: pytest.fail("overspent child"), frame=frame)
    assert isinstance(denied, InvestigationResult) and denied.status == Status.BUDGET_EXHAUSTED
    assert denied.cost == 0.03 and denied.receipt_ids == ("trial/read/3",)
    assert executor.reads == executor.elapsed_time == 3
    assert executor.cost == executor.credit.payoff().C == 0.09
    assert executor.receipt_ids == ("trial/read/2", "trial/read/3")
    assert executor.frame.active_child_id is None
    with pytest.raises(ValueError):
        executor.reserve_child_budget(child)
    with pytest.raises(ValueError):
        executor.read("reference", lambda: 1, frame=frame)
    with pytest.raises(ValueError):
        replace(denied, llm_calls=1)

    # Hold two dimensions above the next tariff to isolate each individual cap.
    for limits in ((1, 0.06, 2), (2, 0.059, 2), (2, 0.06, 1)):
        executor = RecursiveInvestigationExecutor(root)
        frame = executor.reserve_child_budget(replace(
            child, remaining_reads=limits[0], remaining_cost=limits[1], remaining_time=limits[2],
        ))
        assert executor.read("reference", lambda: 0.1, frame=frame) == 0.1
        denied = executor.read("reference", lambda: pytest.fail("over budget"), frame=frame)
        assert denied.status == Status.BUDGET_EXHAUSTED
        assert executor.cost == denied.cost == 0.03 and executor.elapsed_time == 1

    for budget in (dict(max_reads=3), dict(max_time=3), dict(max_cost=0.119)):
        credit, trials = M13CreditLedger(), IndependentTrialLedger()
        run = run_local_nonlinear_investigation(
            LocalNonlinearInstrument(2, 0.6, (0, 0, 0, 1)), credit=credit, trials=trials, **budget,
        )
        assert run.result.status == run.child.status == Status.BUDGET_EXHAUSTED
        assert not run.eligible and run.result.posterior_summary == (("X=0.4", 0.5), ("X=0.6", 0.5))
        assert run.child.receipt_ids == () and run.child.cost == run.child.llm_calls == 0
        assert run.reads == len(credit.events) == len(trials.independent_trials) == 3
        assert credit.explore_spent == run.result.cost == 0.09
        assert tuple(e.event_id for e in credit.events) == run.result.receipt_ids
        assert tuple(r.receipt_id for r in trials.receipts) == run.result.receipt_ids
        assert [r.acquisition_time for r in trials.receipts] == [1, 2, 3]
        assert {r.experimental_unit_id for r in trials.receipts} == {"local"}
        flat = run_adaptive_flat_nonlinear_planner(LocalNonlinearInstrument(2, 0.6, (0, 0, 0, 1)),
                                                  **budget)
        assert flat.result.status == run.result.status and flat.action == run.action
        assert flat.result.posterior_summary == run.result.posterior_summary


def test_local_nonlinear_ambiguity_exact_128_enumeration():
    scores = enumerate_local_nonlinear_benchmark()
    expected = {
        "parent_only_3_reads": (F(3, 4), 3, F("0.6600")),
        "parent_plus_fixed_local_ref_4_reads": (F(13, 16), 4, F("0.6925")),
        "nonadaptive_4_read_upper_bound": (F(15, 16), 4, F("0.8175")),
        "adaptive_recursive_depth2": (1, F(7, 2), F("0.8950")),
        "adaptive_flat_planner": (1, F(7, 2), F("0.8950")),
    }
    assert scores.keys() == expected.keys()
    for name, score in scores.items():
        assert score.states == 128 and score.llm_calls == 0
        assert score.child_triggers == (64 if name == "adaptive_recursive_depth2" else 0)
        assert (score.accuracy, score.reads, score.net_payoff) == expected[name]

    for j in range(4):
        linear = LocalNonlinearInstrument(j, 0.6, (0,) * 4)
        nonlinear = LocalNonlinearInstrument(j, 0.4, (1,) * 4)
        assert linear.read_channel() == nonlinear.read_channel() == (j + 0.6) / 4

    # Check conditional parity state by state at a different signed calibration.
    for j, x, modes in product(range(4), (0.4, 0.6), product((0, 1), repeat=4)):
        credit, trials = M13CreditLedger(), IndependentTrialLedger()
        recursive = run_local_nonlinear_investigation(
            LocalNonlinearInstrument(j, x, modes, offset=-0.9, gain=2.5), credit=credit, trials=trials,
        )
        flat = run_adaptive_flat_nonlinear_planner(
            LocalNonlinearInstrument(j, x, modes, offset=-0.9, gain=2.5),
        )
        ambiguous = (x == 0.6 and modes[j] == 0) or (x == 0.4 and modes[j] == 1)
        assert recursive.eligible and flat.eligible
        assert recursive.action == flat.action == (j + (x > 0.5)) / 4
        assert recursive.result.posterior_summary == flat.result.posterior_summary == ((f"X={x}", 1.0),)
        assert recursive.reads == flat.reads == 3 + ambiguous
        assert flat.child is None and (recursive.child is not None) == ambiguous
        assert credit.explore_spent == recursive.result.cost == flat.result.cost
        assert all(e.llm_calls == 0 for e in credit.events)
        if ambiguous:
            child = recursive.child
            assert child.status == Status.RESOLVED and child.llm_calls == 0
            assert child.established_premises == (f"M[{j}]={modes[j]}",)
            assert child.receipt_ids == recursive.result.receipt_ids[3:] and child.cost == 0.03
            last = trials.receipts[-1]
            assert last.public_view["depth"] == 2 and last.protocol_id == "reference"
            response = 17 / 24 if modes[j] else 0.5
            assert last.raw_telemetry["reference"] == pytest.approx(-0.9 + 2.5 * (j + response) / 4)


def test_exponential_relaxation_ratio_and_joint_noisy_residual():
    def instrument(second, sigma=0):
        return ExponentialRelaxationInstrument(2, 1, -math.log(0.8), B=second,
                                               k2=-math.log(0.2), sigma=sigma, seed=78)

    for second, expected in ((0, Status.RESOLVED), (1, Status.REFUTED)):
        run = run_exponential_relaxation_investigation(instrument(second))
        assert run.reads == 4 and run.result.status == run.child.status == expected
        assert run.result.cost == 0.12 and run.child.cost == 0.03 and run.child.llm_calls == 0
        assert run.eligible == (not second)
        assert bool(run.result.invalidated_versions) == bool(second)
        r1, r2 = run.ratios
        assert 0 < r1 < 1
        assert (r1, r2) == pytest.approx((0.32, 0.5) if second else (0.8, 0.8))
        noisy = run_exponential_relaxation_investigation(instrument(second, 0.001))
        assert noisy.result.status == noisy.child.status == expected
        physical = instrument(second, 0.001)
        y = [physical.read(t) for t in range(4)]
        assert joint_residual(y, sigma=0.001) == expected
        assert joint_residual([100 - 2 * v for v in y], sigma=0.002) == expected

    # These two signals agree up to roundoff through the third sample.
    false = instrument(1)
    amplitude = 1 / (1 - 0.32)
    plausible = ExponentialRelaxationInstrument(4 - amplitude, amplitude, -math.log(0.32))
    assert [false.read(t) for t in range(3)] == pytest.approx([plausible.read(t) for t in range(3)])
    assert abs(false.read(3) - plausible.read(3)) > 0.05
    for values in ((2, 2, 1, 0), (2, 1, 1.00001, 0), (1, 1.001, 0.8, 0.1)):
        assert joint_residual(values, sigma=0.01) == Status.UNRESOLVED
    tiny = ExponentialRelaxationInstrument(1, 1e-9, 1, sigma=0.01, seed=1)
    weak = run_exponential_relaxation_investigation(tiny)
    assert weak.result.status == Status.UNRESOLVED and not weak.eligible
    assert weak.ratios == () and weak.reads == 3
    denied = run_exponential_relaxation_investigation(instrument(1), max_time=3)
    assert denied.result.status == denied.child.status == Status.BUDGET_EXHAUSTED
    assert denied.result.cost == 0.09 and denied.reads == 3 and not denied.eligible
