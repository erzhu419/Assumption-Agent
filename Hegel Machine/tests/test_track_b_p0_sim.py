"""Offline contract, physics, blinding and statistical checks for Track B."""

from dataclasses import fields, replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HM / "src"))

from hegel_machine.track_b import blind_proxy as proxy
from hegel_machine.track_b.controllers import (
    Controller, MICRO_MOVES, forced_crossover, forced_workload, optimize_period,
)
from hegel_machine.track_b.power_sim import (
    CACHE_MARGIN, DELTA_NI, STRESSES, _summarize, _tracking_null, analytical_crossover, analyze_crossover,
    analyze_trial, calibrate_type_i, crossover_power, empirical_bernstein_ucb, estimate_power,
    run_block, sparse_spike_null, studentized_bootstrap, williams_randomization,
)
from hegel_machine.track_b.protocol import (
    ARMS, FAULT_PRIOR, STATES, FailureAccounting, Ledgers, Streams, Task,
    check_williams, create_salted_commitment, fault_schedule, matched_offset_deg,
    routine_rate, session_plans, transition_matrix, validate_command,
    verify_salted_commitment, williams_cycle,
)
from hegel_machine.track_b.simulator import (
    LightTunnel, calibrate_pilot, pilot_from_calibration, sensitivity, transmission,
    verify_official_model,
)


@pytest.fixture(scope="module")
def pilot():
    return calibrate_pilot(20261218)


@pytest.mark.parametrize("alpha,k", [(.5, .024), (.4, .1), (1., .05), (.5, 0.)])
def test_physical_matching(alpha, k):
    d = matched_offset_deg(alpha, k)
    np.testing.assert_allclose(transmission(np.array([d, -d]), k), alpha, atol=1e-14)
    if alpha == .5 and k > 0:
        assert d > 45


@pytest.mark.parametrize("alpha,k", [(.5, -.01), (1.001, 0), (.5, .5), (.4, .6), (np.nan, .1)])
def test_invalid_matching(alpha, k):
    with pytest.raises(ValueError):
        matched_offset_deg(alpha, k)


def test_official_modes_and_held_out_reference(pilot):
    assert verify_official_model() < 1e-12
    assert sensitivity(1, 3) == 1 and sensitivity(0, 3) == sensitivity(1, 2) == .5
    with pytest.raises(ValueError):
        sensitivity(2, 3)
    checks = pilot.diagnostics
    ir = checks["ir_validation"]
    assert max(ir["absolute_bias_upper95"]) < ir["epsilon_loss"] / 4
    assert ir["clipped_rows"] == 0 and ir["p99_absolute_error"] < ir["epsilon_loss"]
    assert pilot.model.primitive == "one_sided"
    assert pilot.model.one_sided < pilot.model.two_sided
    assert set(checks["diagnostic_macros"]) == {"one_sided", "two_sided"}
    assert checks["washout_seconds"] in (1, 3, 6)
    a, b = [LightTunnel(pilot, i, i) for i in (5, 6)]
    assert a._bench.params != b._bench.params
    assert a._bench.params.k_ext != pilot.model.k_ext
    assert not hasattr(pilot.model, "reference")
    # Detector B changes the visible response at fixed physical delivery.
    aligned = [LightTunnel(pilot, 1, 2).deliver(s, Task(1), (0.,)) for s in ("healthy", "B")]
    assert aligned[0].reference == aligned[1].reference
    assert aligned[0].losses == aligned[1].losses
    assert aligned[0].vis_3[0] > 1.8 * aligned[1].vis_3[0]


def test_pricing_and_disjoint_intervals(pilot):
    traces = pilot.diagnostics["routine_seconds"]
    s0, gamma = routine_rate(traces)
    assert np.median(np.mean(traces, axis=1)) == s0 == pilot.model.s0
    assert gamma == 1 / s0 == pilot.model.gamma
    for invalid in (traces[:2], np.ones((3, 15)), np.zeros((3, 16))):
        with pytest.raises(ValueError):
            routine_rate(invalid)
    clocks = Ledgers()
    clocks.charge(service=4, diagnostic=2, administrative=3)
    assert (clocks.diagnostic.seconds, clocks.operational.seconds, clocks.billed.seconds) == (2, 6, 9)
    with pytest.raises(ValueError):
        clocks.charge(service=-1)
    assert 1 < analytical_crossover(pilot.model)["K_star"] < 4


@pytest.mark.parametrize("timing_key", ["timings", "diagnostic_seconds"])
def test_pilot_fit_controls_timing_physics_and_prediction(monkeypatch, timing_key):
    k, alpha = .020119621199534806, .499634575775696
    d, s0 = matched_offset_deg(alpha, k), .3695
    durations = {"one_sided": .566, "two_sided": 1.029}
    if timing_key == "timings":
        durations = {name: {"median_seconds": t} for name, t in durations.items()}
    data = {
        "mode": "dry-run",
        "L0": {"motion_overhead_s": .36},
        "L1": {"k": k, "alpha_hw": alpha, "d_match_deg": d, "command_bound_deg": 90 - d},
        "L3": {"cheapest_primitive": "one_sided", timing_key: durations},
        "L4": {"s_0": s0, "gamma_star": 1 / s0, "washout_s": 1,
               "workload": [[0, 1], [35, 2]] * 8},
    }
    pilot = pilot_from_calibration(data, 45)
    m = pilot.model
    assert m.k_ext == k and m.alpha_hw == alpha and m.d_match == m.d_max == d
    assert m.gamma == 1 / s0 and m.motion == pytest.approx(.004)
    assert analytical_crossover(m)["K_star"] == pytest.approx(6.12816, abs=.0001)
    env = LightTunnel(pilot, 22, 33)
    assert env.reset_seconds == pytest.approx(1.6)
    assert env._bench.b_gain == alpha and abs(env._bench.params.k_ext - k) <= .002
    # Remove only the synthetic jitter and verify the actual physical ledger.
    monkeypatch.setattr(env._bench, "duration", lambda base, travel: base + travel * m.motion)
    assert env.probe("B", "one_sided")[1] == pytest.approx(.566)
    assert env.probe("B", "two_sided")[1] == pytest.approx(1.029)
    timings = [env.deliver("healthy", Task(1, t), (t,)).seconds for t, _ in data["L4"]["workload"]]
    assert np.mean(timings) == pytest.approx(s0)
    assert env.probe("B", m.primitive)[1] == pytest.approx(.566 + 140 * m.motion)
    data["L4"]["gamma_star"] = 1.
    with pytest.raises(ValueError, match="gamma_star"):
        pilot_from_calibration(data, 45)


def test_state_law_and_independent_random_streams():
    k = transition_matrix()
    assert FAULT_PRIOR == (0., .25, .25, .5)
    assert (k > 0).all()
    np.testing.assert_allclose(k.sum(axis=1), 1.)
    np.testing.assert_allclose(k[0, 1:] / (1 - k[0, 0]), FAULT_PRIOR[1:])
    np.testing.assert_array_equal(transition_matrix(0, 0, 0), np.eye(4))
    a, b = Streams.from_seed(8), Streams.from_seed(8)
    a.preview.random(50)
    a.order.random(50)
    a.controller.random(50)
    a.analysis.random(50)
    assert fault_schedule(a.fault, 100, k) == fault_schedule(b.fault, 100, k)
    shifting = session_plans(Streams.from_seed(4), 10, k)
    stationary = session_plans(Streams.from_seed(4), 10, np.eye(4))
    assert [s.tasks for s in shifting] == [s.tasks for s in stationary]
    assert all(len(set(s.states)) == 1 for s in stationary)
    assert all(sum(t.k for t in s.tasks) == 16 for s in shifting)
    assert sum(any(t.k == 4 for t in s.tasks[:2]) for s in shifting) == 5


def test_williams_and_salted_reveal():
    rng = np.random.default_rng(4)
    labels = williams_cycle(rng)
    assert check_williams(labels) and not np.array_equal(labels, williams_cycle(rng))
    for a in ARMS:
        assert (np.sum(labels == a, axis=0) == 2).all()
        for b in ARMS:
            assert np.sum((labels[:, :-1] == a) & (labels[:, 1:] == b)) == 2 * (a != b)
    salt = bytes(range(32))
    slot = session_plans(Streams.from_seed(17), 10, transition_matrix())[0]
    digest = create_salted_commitment(slot, salt)
    assert verify_salted_commitment(slot, salt, digest)
    assert not verify_salted_commitment(slot, salt[::-1], digest)
    for bad in (replace(slot, states=("healthy",) * 8),
                replace(slot, allocation=slot.allocation[::-1]),
                replace(slot, reserve_queue=slot.reserve_queue[::-1])):
        assert not verify_salted_commitment(bad, salt, digest)
    with pytest.raises(ValueError):
        create_salted_commitment(slot, b"")


@pytest.mark.parametrize("state", STATES)
def test_common_domain_and_atomic_batch(pilot, state):
    env = LightTunnel(pilot, 19, 42)
    limit = 90 - pilot.model.d_max
    for p in (-limit, limit):
        assert validate_command(p, pilot.model.d_max) == p
    for bad in (limit + .01, -limit - .01, float("nan")):
        with pytest.raises(ValueError, match="common"):
            env.deliver(state, Task(2), (0., bad))
        assert env._bench.clock == 0
    with pytest.raises(ValueError):
        env.deliver(state, Task(4), (1.,))
    for k in (1, 2, 4):
        batch = env.deliver(state, Task(k), (2.,) * k)
        assert len(batch.vis_3) == len(batch.reference) == len(batch.losses) == k
        np.testing.assert_allclose(batch.losses, np.minimum(1., abs(1 - np.array(batch.reference))))
    start = env._bench.p, env._bench.theta
    for primitive, rows in (("one_sided", 1), ("two_sided", 2)):
        readings, seconds = env.probe(state, primitive)
        assert len(readings) == rows and seconds > 0
        assert (env._bench.p, env._bench.theta) == start


def test_state_machine_and_private_reference(pilot, monkeypatch):
    assert {f.name for f in fields(proxy.PublicRecord)} == {"task", "commands", "vis_3", "diagnostic"}
    assert proxy.verify_transcript_invariance(pilot)
    events = []

    class LoggedTunnel(LightTunnel):
        def probe(self, state, primitive):
            events.append(("macro", state))
            return super().probe(state, primitive)

        def deliver(self, state, task, commands):
            events.append(("commit", state, len(commands)))
            batch = super().deliver(state, task, commands)
            events.append(("scored", len(batch.losses)))
            return batch

    class LoggedPolicy(Controller):
        def begin(self, preview):
            events.append(("preview", len(preview)))
            return super().begin(preview)

        def observe(self, vis_3):
            events.append(("release", len(vis_3)))
            return super().observe(vis_3)

    monkeypatch.setattr(proxy, "Controller", LoggedPolicy)
    machine = proxy.BlindChamberProxy(LoggedTunnel(pilot, 11, 13), pilot,
                                      [Task(4), Task(2)], ["A_plus", "B"])
    result = machine.run("Always-Probe", transition_matrix(), 50)
    assert events == [
        ("preview", 2), ("macro", "A_plus"), ("commit", "A_plus", 4), ("scored", 4), ("release", 4),
        ("preview", 1), ("macro", "B"), ("commit", "B", 2), ("scored", 2), ("release", 2),
    ]
    assert len(result.losses) == 6
    with pytest.raises(RuntimeError):
        machine.run("P", transition_matrix(), 13)


def test_progressive_audit(pilot):
    audit = proxy.progressive_leakage_check(pilot, 16, per_class=64)
    stages = audit["stages"]
    assert stages["metadata"]["calibrated"]["balanced_accuracy"] == pytest.approx(1 / 3)
    assert stages["first_check"]["qda"]["balanced_accuracy"] < .6
    for name in ("calibrated", "qda"):
        assert stages["dual_control"][name]["balanced_accuracy"] > .85
        assert stages["active_probe"][name]["balanced_accuracy"] > .95
    for p in ("+2", "-2"):
        assert audit["dual_separation"][p]["min_pairwise_pooled_sd"] > 1.5


@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("first", [.025, .25, 1.])
def test_gr_same_eligibility_and_initialization(pilot, k, first):
    # Compare the very same public history, before policy paths can diverge.
    g, r = [Controller(a, pilot.model, transition_matrix(), 53) for a in "GR"]
    for c in (g, r):
        assert c.begin((Task(1), Task(k), Task(4)))
        with pytest.raises(RuntimeError):
            c.begin((Task(1),))
        cmd = c.commit((first,))
        with pytest.raises(RuntimeError):
            c.commit((first,))
        c.observe((.9,))
        assert len(cmd) == 1
    assert g.command == r.command and g.residual == r.residual
    preview = (Task(k), Task(4))
    acquire_g, acquire_r = g.begin(preview), r.begin(preview)
    assert g.eligible == r.eligible == acquire_r
    assert g.level == r.level
    np.testing.assert_array_equal(g.belief, r.belief)
    assert acquire_g == (g.eligible and g.q0 > g.q1)
    if g.eligible:
        _, passive_only = g._solve(g.belief, future_probe=False)
        assert g.q0 < passive_only
    if first == 1. and k in (1, 4):
        assert acquire_g == (k == 4)


def test_no_trigger_and_two_sided_release(pilot):
    model = replace(pilot.model, primitive="two_sided")
    for arm in ("G", "R"):
        policy = Controller(arm, model, np.eye(4), 1)
        assert policy.begin((Task(1), Task(4)))
        with pytest.raises(RuntimeError):
            policy.commit((.25,))
        policy.commit((.25, .25))
        policy.observe((model.alpha_hw,))
        assert not policy.begin((Task(4),))
        assert not policy.eligible
    alt = replace(pilot, model=model)
    result = proxy.BlindChamberProxy(LightTunnel(alt, 2, 3), alt, [Task(1), Task(4)],
                                     ["A_plus", "B"]).run("G", transition_matrix(), 34)
    assert len(result.history[0].diagnostic) == 2
    assert result.time.diagnostic.seconds > model.one_sided


def test_cache_and_noextra_use_all_deliveries(pilot):
    cache = Controller("C", pilot.model, transition_matrix(), 5)
    for i in range(3):
        assert cache.begin((Task(1),)) == (i == 0)
        cache.commit((1.,) if i == 0 else ())
        cache.observe((.5,))
        np.testing.assert_array_equal(cache.belief, [0, 1, 0, 0])
    assert cache.level != 1.
    posteriors = []
    for last in (.48, .52):
        policy = Controller("P", pilot.model, transition_matrix(), 5)
        assert not policy.begin((Task(4),))
        with pytest.raises(RuntimeError):
            policy.commit((1.,))
        policy.commit(())
        with pytest.raises(RuntimeError):
            policy.observe((.5,))
        policy.observe((.5, .5, .5, last))
        posteriors.append(policy.belief)
    assert not np.array_equal(*posteriors)


def test_dual_moves_change_policy_and_cost_real_service(pilot):
    policy = Controller("P", pilot.model, np.eye(4), 33)
    grid = policy.action_grid(Task(1))
    assert set(MICRO_MOVES) <= set(grid)
    assert max(abs(grid)) <= 90 - pilot.model.d_max
    assert not policy.begin((Task(1), Task(4)))
    assert abs(policy.commit(())[0]) > 0
    stay = Controller("P", pilot.model, np.eye(4), 33)
    assert not stay.begin((Task(1),))
    assert abs(stay.commit(())[0]) < .01
    for p in (-2., 2.):
        still, moved = [LightTunnel(pilot, 20, 21).deliver("B", Task(1), (cmd,))
                        for cmd in (0., p)]
        assert moved.seconds > still.seconds
        assert len(moved.losses) == 1
    episode = proxy.BlindChamberProxy(LightTunnel(pilot, 20, 21), pilot, [Task(1), Task(4)],
                                      ["B", "B"]).run("P", np.eye(4), 33)
    assert episode.time.diagnostic.seconds == 0.
    replay = LightTunnel(pilot, 20, 21)
    assert episode.time.operational.seconds == sum(
        replay.deliver("B", r.task, r.commands).seconds for r in episode.history)
    assert episode.score(pilot.model.gamma) > episode.score(pilot.model.gamma, diagnostic_only=True)


def test_period_phase_and_forced_randomization():
    assert optimize_period(lambda period, phase: abs(phase - 1) + abs(period - 3)) == (3, 1)
    visits = []

    def score(k, arm):
        visits.append((k, arm))
        assert sum(t.k for t in forced_workload(k)) == 15
        return k if arm == "DeferNow" else 2

    np.testing.assert_array_equal(forced_crossover(score, np.random.default_rng(1)), [-1, 0, 2])
    assert len(set(visits)) == 6


def test_verified_outages_only_and_safe_failure(pilot, monkeypatch):
    accounting = FailureAccounting()
    with pytest.raises(ValueError):
        accounting.outage(verified=False)
    assert accounting.fallback("saturation", 2) == (0., 0.)
    assert accounting.failed_deliveries == 2 and not accounting.verified_outages
    env = LightTunnel(pilot, 154, 201)
    monkeypatch.setattr(env._bench, "duration", lambda base, travel: 7.)
    failed = proxy.BlindChamberProxy(env, pilot, [Task(2)], ["B"]).run("P", np.eye(4), 33)
    assert failed.losses == [1., 1.]
    assert failed.failures.failed_deliveries == 2 and failed.time.operational.seconds >= 14
    assert env._bench.p == 0
    env = LightTunnel(pilot, 154, 201)
    monkeypatch.setattr(Controller, "commit", lambda self, readings: (89.,))
    failed = proxy.BlindChamberProxy(env, pilot, [Task(1)], ["A_minus"]).run("P", np.eye(4), 3)
    assert failed.history[0].commands == (0.,) and failed.losses == [1.]
    assert failed.failures.policy_failures == ["inadmissible command"]


def test_timeout_during_diagnostic_preserves_every_attempt(pilot, monkeypatch):
    env = LightTunnel(pilot, 3, 4)
    original = env._bench.duration
    monkeypatch.setattr(env._bench, "duration",
                        lambda base, travel: 7. if base < 1. else original(base, travel))
    result = proxy.BlindChamberProxy(env, pilot, [Task(1), Task(4)],
                                     ["B", "A_minus"]).run("G", transition_matrix(), 35)
    assert result.failures.policy_failures == ["timeout", "retired"]
    assert result.failures.failed_deliveries == 5
    assert result.losses == [1.] * 5
    assert result.time.billed.seconds > result.time.operational.seconds > 7.
    assert result.time.diagnostic.seconds == 7.
    assert all(set(record.commands) == {0.} for record in result.history)


def test_reserve_replacement_preserves_assignment(pilot):
    k = transition_matrix()
    slot = session_plans(Streams.from_seed(8), 10, k)[0]
    stress = STRESSES[-1]
    bad = next(i for i in range(500) if LightTunnel(pilot, i, 0, stress).outage)
    good = next(i for i in range(500) if not LightTunnel(pilot, i, 0, stress).outage)
    slot = replace(slot, session_seed=bad, reserve_queue=(good,))
    block = run_block(pilot, slot, k, stress, (4, 1))
    assert block.assignment == slot.allocation and block.attempts == 2
    assert block.outage_seconds > 0 and all(len(e.losses) == 16 for e in block.outcomes.values())
    with pytest.raises(RuntimeError):
        run_block(pilot, replace(slot, reserve_queue=()), k, stress, (4, 1))


@pytest.mark.parametrize("stress", STRESSES)
def test_complete_arms_under_stress(pilot, stress):
    k = transition_matrix()
    slot = session_plans(Streams.from_seed(9), 10, k)[1]
    block = run_block(pilot, slot, k, stress, (4, 2), benchmarks=True)
    assert len(block.outcomes) == 7
    count = {a: sum(bool(r.diagnostic) for r in e.history) for a, e in block.outcomes.items()}
    assert count["P"] == count["Never-Probe"] == 0
    assert count["Always-Probe"] == len(slot.tasks) and count["C"] == 1
    assert count["F"] == 2 and count["R"] == sum(block.outcomes["R"].eligible)
    for ep in block.outcomes.values():
        loss, operational, diagnostic, billed = ep.coordinates()
        assert 0 <= loss <= 1 and 0 <= diagnostic < operational < billed
        assert len(ep.losses) == 16 and len(ep.long_loss) == 8


def test_whole_block_bootstrap_matches_direct_indexing():
    z = np.random.default_rng(25).normal(size=(30, 3))
    draws = 1000
    result = studentized_bootstrap(z, np.random.default_rng(41), draws)
    resample = z[np.random.default_rng(41).integers(30, size=(draws, 30), dtype=np.int32)]
    t = (resample.mean(axis=1) - z.mean(axis=0)) / resample.std(axis=1, ddof=1)
    expected = z.mean(axis=0) - np.quantile(t, .95, axis=0, method="higher") * z.std(axis=0, ddof=1)
    np.testing.assert_allclose([r["lcb95"] for r in result], expected)
    assert studentized_bootstrap(np.zeros(10), np.random.default_rng(31))[0]["p_positive"] == 1


def test_iut_hierarchy_and_noninferiority_boundaries():
    rng = np.random.default_rng(312)
    assignment = np.vstack([williams_cycle(rng) for _ in range(3)])
    j = np.tile([0., 1., 1., 1., 1.], (30, 1))
    tau, loss = j.copy(), np.zeros_like(j)
    # A clear tracking advantage can pass the finite-range penalty at N=30.
    loss[:, 4] = .8
    stationary = np.zeros((10, 5))

    def analyze():
        return analyze_trial(j, tau, loss, assignment, stationary, rng, draws=500)

    success = analyze()
    assert all(success[h]["passed"] for h in ("H1", "H2", "H3a"))
    tracking = success["H2"]["long_loss"]
    assert tracking["ucb95"] == pytest.approx(empirical_bernstein_ucb(loss[:, 0] - loss[:, 4]))
    for idx in (1, 2, 3):
        j[:, idx] = 0.
        result = analyze()
        assert not result["H1"]["passed"] and result["H1"]["p_iut"] == 1
        assert result["H2"]["exploratory"] and not result["H2"]["passed"]
        assert result["H2"]["conditions_met"]
        j[:, idx] = 1.
    j[:, 4] = 0.
    assert not analyze()["H2"]["passed"]
    j[:, 4] = 1.
    tau[:, 4] = 0.
    assert not analyze()["H2"]["passed"]
    tau[:, 4] = 1.
    loss[:, 4] = 0.
    assert not analyze()["H2"]["passed"]  # No observed spikes cannot certify NI.
    loss[:, 0] = DELTA_NI
    assert not analyze()["H2"]["passed"]
    stationary[:, 2] = CACHE_MARGIN
    assert not analyze()["H3a"]["passed"]
    broken = assignment.copy()
    broken[0, 0] = broken[0, 1]
    with pytest.raises(ValueError):
        williams_randomization(j, broken, rng)
    assert williams_randomization(np.zeros_like(j), assignment, rng)["p_min_contrast"] == 1


def test_crossover_requires_both_signs():
    rng = np.random.default_rng(51)
    data = rng.normal((-.02, 0., .04), .01, size=(40, 3))
    result = analyze_crossover(data, rng)
    assert result["passed"] and result["interaction"]["lcb95"] > 0
    data[:, 0] = 0
    assert not analyze_crossover(data, rng)["passed"]


def test_crossover_power_and_billing_resample_paired_blocks():
    rng = np.random.default_rng(173)
    data = np.tile([-.05, 0., .05], (120, 1))
    plan = {"paired_A": data, "billed_seconds": [200.] * len(data)}
    for n in (20, 30, 40):
        result = crossover_power(plan, n, 17, replicates=100, draws=100)
        assert result["power_gate"] and result["power"]["rate"] == 1.
        assert result["budget"]["p95_credits"] == n * 200
        assert result["budget"]["p95_usd_with_reserve"] == pytest.approx(n * 200 * .016 / .85)
    data[:, 2] = -1
    assert not crossover_power(plan, 40, 17, replicates=100, draws=100)["power_gate"]
    # A shared row index for K1 and K4 is essential when the two signed
    # contrasts are exactly opposite. Both signs then cannot pass together.
    data[:, 2] = data[:, 0] = rng.normal(size=len(data))
    assert crossover_power(plan, 20, 17, replicates=200, draws=100)["power"]["hits"] == 0


def test_bounded_tracking_ucb_uses_unbiased_variance_and_fixed_support():
    x = np.array([[-1., 0., 1., .25], [0., 0., 0., 0.]])
    expected = x.mean(axis=1) + np.sqrt(2 * x.var(axis=1, ddof=1) * np.log(40) / 4)
    expected += 14 * np.log(40) / 9
    np.testing.assert_allclose(empirical_bernstein_ucb(x), expected)
    for bad in ([0.], [-1.01, 0.], [0., 1.1], [0., np.nan]):
        with pytest.raises(ValueError):
            empirical_bernstein_ucb(bad)
    assert empirical_bernstein_ucb(np.zeros(40)) > .05
    assert empirical_bernstein_ucb(np.zeros(1000)) < DELTA_NI
    centered = _tracking_null(np.array([-1., -.9, 1.]))
    assert centered.mean() == pytest.approx(DELTA_NI)
    assert np.max(np.abs(centered)) <= 1.


def test_exact_sparse_spike_null_no_spike_free_false_confirmations():
    null = sparse_spike_null(40, np.random.default_rng(451))
    assert null["replicates"] == 10_000 and null["rate"] <= .055
    assert 3400 < null["spike_free_trials"] < 3900
    assert null["spike_free_rejections"] == 0


def test_monte_carlo_calibration_and_power():
    rng = np.random.default_rng(20261218)
    null = calibrate_type_i(30, rng)
    assert null["replicates"] == 10_000 and null["max_type_i"] <= .055
    assert len(null["least_favorable"]) == 6 and null["global_null"]["rate"] < .05
    assert null["validation"]["locked_draws"] == 10_000
    assert null["validation"]["endpoint_agreement"] > .95
    j = rng.normal([0., 1., 1., 1., 1.], .1, size=(40, 5))
    loss = np.zeros_like(j)
    loss[:, 4] = .6
    result = estimate_power(j, j, loss, rng, replicates=200)
    assert result["power_gate"] and result["lcb95"] > .8
    assert result["ni_sensitivity"]["0.03"]["joint"]["rate"] == result["joint_power"]
    assert not estimate_power(j, j, 1 - loss, rng, replicates=200)["power_gate"]
    # Only the alternative margin passes. The primary gate must stay closed.
    loss[:, 4] = 14 * np.log(40) / (3 * 39) - .04
    sensitivity = estimate_power(j, j, loss, rng, replicates=200, whole_cycles=True)
    assert sensitivity["ni_sensitivity"]["0.05"]["joint"]["rate"] == 1.
    assert not sensitivity["power_gate"] and sensitivity["joint_power"] == 0.


def test_skewed_empirical_tracking_boundary_controls_direct_type_i():
    rng = np.random.default_rng(451)
    j = rng.normal([0., 1., 1., 1., 1.], .1, size=(200, 5))
    loss = rng.normal(.1, .001, size=(200, 5))
    loss[:5, 0] += .25
    result = estimate_power(j, j, loss, rng, replicates=10_000, sample_size=40)
    assert result["long_tracking_tail"]["blocks_above_0.10"] == 5
    null = result["empirical_null"]
    assert null["long_tracking_NI"]["rate"] <= .055
    assert null["least_favorable"]["long_tracking_NI"]["rate"] <= .055
    assert result["component_power"]["long_tracking_NI"] == 0.
    assert not result["power_gate"]


def test_balanced_sensitivity_preserves_tail_clusters():
    # Two discordant sessions belong to the first of two Williams cycles.
    j = np.tile([0., 1., 1., 1., 1.], (20, 1))
    loss = np.zeros_like(j)
    loss[:2, 0] = .25
    result = estimate_power(j, j, loss, np.random.default_rng(9), 20, whole_cycles=True)
    assert result["resampling_unit"] == "Williams cycle"
    assert result["long_tracking_tail"]["probability_none_in_trial"] == .25
    loss[0, 0] = 1.1
    with pytest.raises(ValueError, match="tracking"):
        estimate_power(j, j, loss, np.random.default_rng(9), 1)


def test_fast_cli_and_physical_crossover():
    command = [sys.executable, str(HM / "scripts/track_b/run_p0_sim.py"), "--mode", "fast"]
    proc = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60,
                          env={**os.environ, "PYTHONWARNINGS": "error", "PYTHONDONTWRITEBYTECODE": "1"})
    assert not proc.stderr
    r = json.loads(proc.stdout)
    assert r["credits_spent"] == r["live_calls"] == 0 and r["commitment"]["verified"]
    assert r["audit"]["transcript_invariant"] and r["summary_md"].startswith("# Track B")
    assert r["audit"]["controller_no_clock_imports"]
    assert proxy.ISOLATION_SCOPE in r["summary_md"] and "R (Trigger-Only)" in r["summary_md"]
    forced = r["forced_crossover"]
    assert forced["passed"] and forced["by_k"]["1"]["ucb95"] < 0 < forced["by_k"]["4"]["lcb95"]
    candidates = forced["candidates"]
    assert set(candidates) == {"20", "30", "40"}
    minimum = min(int(n) for n, row in candidates.items() if row["power"]["lcb95"] >= .8)
    assert minimum == forced["minimum_powered_N_cross"] == forced["blocks"]
    nominal = r["scenarios"]["nominal"]
    assert len(nominal["raw"]["stationary"]) == 10
    run = nominal["designs"]["10"]
    for arm in ARMS:
        result = run["changing"][arm]
        assert len(result["fixed_policy_J_op"]) == 5
        assert result["fixed_policy_J_op"]["1.0"] == pytest.approx(
            result["tracking_loss"] + r["calibration"]["gamma_star"] * result["operational_seconds"])
    costs = run["budget"]["core"]
    assert run["budget"]["N_cross"] == minimum
    assert run["budget"]["including_forced_substudy"]["p95_credits"] > costs["p95_credits"]
    assert set(run["power"]["ni_sensitivity"]) == {"0.03", "0.05"}
    assert costs["p95_usd_with_reserve"] == pytest.approx(costs["p95_credits"] * .016 / .85)


@pytest.mark.parametrize("arm", ["P", "Always-Probe"])
@pytest.mark.parametrize("fault", ["ir_3 saturation", "audit timeout"])
def test_private_ir_failure_preserves_execution_and_public_bits(pilot, monkeypatch, arm, fault):
    def run(inject):
        env = LightTunnel(pilot, 11, 13)
        executed = []
        service, read = env._bench.service, env._bench.read

        def log_service(p, *args):
            executed.append(p)
            return service(p, *args)

        def timeout(*args):
            raise TimeoutError

        monkeypatch.setattr(env._bench, "service", log_service)
        if inject and fault == "ir_3 saturation":
            # Replace only the IR channel, including on unscored probe rows.
            monkeypatch.setattr(env._bench, "read",
                                lambda *args: replace(read(*args), ir_3=65535))
        elif inject:
            monkeypatch.setattr(type(env._reference), "estimate", timeout)
        result = proxy.BlindChamberProxy(env, pilot, (Task(4), Task(4), Task(1)),
                                         ("A_plus", "A_minus", "B")).run(arm, transition_matrix(), 33)
        assert executed == [p for row in result.history for p in row.commands]
        if arm == "P":
            assert executed[:4] == [-2.] * 4
        return result, np.asarray(executed).tobytes()

    clean, original = run(False)
    failed, actual = run(True)
    assert original == actual
    assert failed.history == clean.history and failed.eligible == clean.eligible
    for a, b in zip(clean.history, failed.history, strict=True):
        public = np.asarray(a.diagnostic + a.vis_3).tobytes()
        assert public == np.asarray(b.diagnostic + b.vis_3).tobytes()
    assert failed.time == clean.time and not failed.failures.policy_failures
    assert failed.failures.reference_failures == [fault] * 9
    assert failed.failures.failed_deliveries == 9 and failed.losses == [1.] * 9
    assert not clean.failures.failed_deliveries


def test_private_reference_missingness_keeps_public_audit_intact(pilot):
    invalid = replace(pilot, reference=replace(pilot.reference, ir_range=(0, 1)))
    clean, failed = (proxy.progressive_leakage_check(p, 17, per_class=8)["stages"]
                     for p in (pilot, invalid))
    assert failed.pop("private_positive_control") == {
        "unavailable": True, "missing_references": 8 * 3 * 2 * 6,
    }
    clean.pop("private_positive_control")
    assert failed == clean
    assert proxy.verify_transcript_invariance(invalid)
    kernel = transition_matrix()
    slot = session_plans(Streams.from_seed(5), 10, kernel)[0]
    block = run_block(invalid, slot, kernel, "nominal", (4, 1))
    for record in _summarize([block], pilot.model.gamma).values():
        assert not record["policy_incidents"]
        assert sum(record["reference_failures"].values()) == record["deliveries"] == 16
        assert record["J_if_failed_loss_one"] == record["fixed_policy_J_op"]["1.0"]
        assert record["J_if_failed_loss_one"] - record["J_if_failed_loss_zero"] == pytest.approx(1.)


def test_single_ir_saturation_marks_only_that_delivery(pilot, monkeypatch):
    clean, injected = [LightTunnel(pilot, 11, 13) for _ in range(2)]
    original = injected._bench.service
    calls = []

    def saturate_first(p, *args):
        calls.append(p)
        frame, elapsed = original(p, *args)
        return (replace(frame, ir_3=65535) if len(calls) == 1 else frame), elapsed

    monkeypatch.setattr(injected._bench, "service", saturate_first)
    a, b = [env.deliver("A_plus", Task(4), (-2.,) * 4) for env in (clean, injected)]
    assert calls == [-2.] * 4 and b.executed_commands == a.executed_commands
    assert b.vis_3 == a.vis_3 and b.seconds == a.seconds
    assert b.failed_deliveries == 1 and not b.failures
    assert b.reference == (None, *a.reference[1:])
    assert b.losses == (1., *a.losses[1:])


@pytest.mark.parametrize("reason", ["timeout", "saturation"])
def test_public_service_failure_records_safe_path_and_retires(pilot, monkeypatch, reason):
    env = LightTunnel(pilot, 11, 13)
    executed = []
    service = env._bench.service

    def fail_first(p, *args):
        executed.append(p)
        frame, elapsed = service(p, *args)
        if len(executed) == 1:
            if reason == "timeout":
                return frame, 7.
            frame = replace(frame, vis_3=0)
        return frame, elapsed

    monkeypatch.setattr(env._bench, "service", fail_first)
    monkeypatch.setattr(Controller, "observe", lambda *args: pytest.fail("retired policy updated"))
    result = proxy.BlindChamberProxy(env, pilot, (Task(4), Task(4), Task(1)),
                                     ("A_plus", "A_minus", "B")).run("P", transition_matrix(), 33)
    assert executed == [-2.] + [0.] * 8
    assert executed == [p for row in result.history for p in row.commands]
    assert result.failures.policy_failures == [reason, "retired", "retired"]
    assert result.failures.failed_deliveries == 9 and result.losses == [1.] * 9


def test_bundled_controller_no_clock_audit():
    assert proxy.audit_controller_no_clock_imports()
    for code in (
        "import time as t", "from datetime import datetime as dt", "import timeit",
        "import os", "from sys import modules", "from inspect import currentframe",
        "from .blind_proxy import BlindChamberProxy", "np.datetime64('now')",
        "os.environ['HOME']", "globals()", "__import__('time')", "ctrl.__dict__",
        "getattr(proxy, '_env')", "proxy._states", "self._env", "proxy._index",
        "clock_module.perf_counter_ns()", "process.environb", "process.getppid()",
    ):
        assert not proxy.audit_controller_no_clock_imports(code), code

