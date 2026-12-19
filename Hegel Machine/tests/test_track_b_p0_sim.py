"""Offline contract, physics, blinding and statistical checks for Track B."""

from dataclasses import FrozenInstanceError, fields, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HM / "src"))

from hegel_machine.track_b import blind_proxy as proxy, simulator
from hegel_machine.track_b.controllers import (
    Controller, MICRO_MOVES, forced_crossover, forced_workload, optimize_period,
)
from hegel_machine.track_b.power_sim import (
    _project_budget, forced_plans, run_forced,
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
    HardwarePhysicsProfile, _Bench, run2_mk2_profile,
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



@pytest.fixture(scope="module")
def run2_pilot():
    return calibrate_pilot(20261218, run2_mk2_profile(.0467, 6, lag1_rho=.15))


def test_run2_profile_is_opt_in_and_frozen(pilot, run2_pilot):
    assert calibrate_pilot(20261218, profile=None) == pilot
    assert pilot.model.d_match == matched_offset_deg(pilot.model.alpha_hw, pilot.model.k_ext)
    assert pilot.model.d_max == pilot.model.d_match + .5
    assert "d_match_continuous_deg" not in pilot.diagnostics
    assert pilot.model.s0 == pytest.approx(1.7189238246571263)
    assert pilot.model.probe_seconds == pytest.approx(.833055906921947)
    assert "hardware_profile" not in pilot.diagnostics and "boot_seconds" not in pilot.diagnostics
    assert LightTunnel(pilot, 7, 11)._bench.profile is None
    profile = run2_mk2_profile(.0467, 6, lag1_rho=.15)
    assert isinstance(profile, HardwarePhysicsProfile)
    assert profile.calibrated_center_deg == -1.9125
    with pytest.raises(FrozenInstanceError):
        profile.averaging_m = 1
    assert (profile.k_ext, profile.k_ir, profile.motion_s_per_deg) == (.00352, .00648, .009854)
    assert run2_pilot.diagnostics["sigma_eff"] == profile.sigma_eff
    assert run2_pilot.diagnostics["ir_validation"]["validated"]
    assert run2_pilot.model.primitive == "one_sided"
    assert run2_pilot.model.s0 == routine_rate(run2_pilot.diagnostics["routine_seconds"])[0]
    assert run2_pilot.model.motion == pytest.approx(profile.motion_s_per_deg, rel=.05)
    assert run2_pilot.model.k_ext == pytest.approx(profile.k_ext, rel=.05)
    a = LightTunnel(run2_pilot, 17, 20)
    b = LightTunnel(run2_pilot, 17, 21, period=4)
    assert a._bench.profile == b._bench.profile == profile
    assert a._bench.params == b._bench.params
    assert {LightTunnel(run2_pilot, i, 33)._bench.params.angle_zero for i in range(32)} == {-.1, .1}


@pytest.mark.parametrize("field,value", [
    ("averaging_m", 0), ("averaging_m", 2), ("averaging_m", 4.), ("averaging_m", True),
    ("single_frame_cv", .0009), ("single_frame_cv", .251), ("single_frame_cv", np.nan),
    ("lag1_rho", -.01), ("lag1_rho", .9), ("residual_center_error_deg", -.01),
    ("residual_center_error_deg", 1.01), ("cadence_seconds", 0), ("boot_seconds", np.inf),
    ("motion_s_per_deg", -.01), ("routine_command_overhead_s", -1),
    ("calibrated_center_deg", np.nan), ("calibrated_center_deg", -90.),
])
def test_run2_invalid_profile(field, value):
    with pytest.raises(ValueError):
        run2_mk2_profile(**{"single_frame_cv": .01, field: value})


@pytest.mark.parametrize("m", [6, 9])
def test_run2_single_slip_at_every_command(monkeypatch, m):
    pilot = calibrate_pilot(20261218, run2_mk2_profile(.0467, m))
    env = LightTunnel(pilot, 17, 20)
    step = .1125
    continuous = matched_offset_deg(pilot.model.alpha_hw, pilot.model.k_ext)
    imposed = round(continuous / step) * step
    assert pilot.diagnostics["d_match_continuous_deg"] == continuous
    assert pilot.model.d_match == pilot.diagnostics["imposed_deg"] == imposed

    # Observe the actual optical angles before either channel adds noise.
    angles = []

    def record_angle(angle, k_ext):
        angles.append(angle)
        return transmission(angle, k_ext)

    monkeypatch.setattr(simulator, "transmission", record_angle)
    ties = (np.arange(-373, 373) + .5) * step
    commands = np.concatenate((np.arange(-42., 43.), [-21.431250000000006, 21.431250000000006],
                               np.random.default_rng(17).uniform(-42., 42., 256),
                               ties, np.nextafter(ties, -np.inf), np.nextafter(ties, np.inf)))
    for p in commands:
        base = round(p / step) * step
        for state, offset in (("healthy", 0.), ("A_plus", imposed), ("A_minus", -imposed)):
            angles.clear()
            executed, = env.deliver(state, Task(1), (p,)).executed_commands
            assert round(executed / step) * step == base
            assert abs(round((executed + offset) / step) * step - base - offset) < 1e-12
            vis, ir = angles
            assert vis == ir
            assert abs(vis - env._bench.params.angle_zero - base - offset) < 1e-12


def test_run2_custom_center_reserves_motor_travel():
    profile = run2_mk2_profile(.01, calibrated_center_deg=2.25)
    pilot = calibrate_pilot(20261218, profile)
    bound = 90. - max(pilot.diagnostics["d_match_continuous_deg"], pilot.model.d_match) - 2.25
    assert pilot.diagnostics["command_bound_deg"] == 90. - pilot.model.d_max == bound
    env = LightTunnel(pilot, 17, 20)
    for p in (-bound, bound):
        assert env.deliver("healthy", Task(1), (p,)).executed_commands == (p,)
        with pytest.raises(ValueError, match="common"):
            env.deliver("healthy", Task(1), (np.nextafter(p, 2 * p),))
    with pytest.raises(ValueError, match="common command domain"):
        calibrate_pilot(20261218, replace(profile, calibrated_center_deg=50.))


def test_run2_half_step_at_centered_limit(run2_pilot):
    step = .1125
    bound = 357.5 * step
    center = 90. - bound - run2_pilot.diagnostics["d_match_continuous_deg"]
    profile = run2_mk2_profile(.0467, 6, lag1_rho=.15, calibrated_center_deg=center)
    pilot = calibrate_pilot(20261218, profile)
    assert pilot.diagnostics["command_bound_deg"] == bound
    env = LightTunnel(pilot, 17, 20)
    for p in (-bound, bound):
        executed, = env.deliver("healthy", Task(1), (p,)).executed_commands
        assert abs(executed) <= bound and abs(executed - p) < 1e-12
        for state, sign in (("A_plus", 1), ("A_minus", -1)):
            assert env.deliver(state, Task(1), (p,)).executed_commands == (executed,)
            offset = sign * pilot.model.d_match
            slip = step * (round((executed + offset) / step) - round(executed / step))
            assert abs(slip - offset) < 1e-12


@pytest.mark.parametrize("m", [1, 4, 6, 9])
@pytest.mark.parametrize("rho", [0., .15])
def test_run2_stationary_frame_mean_and_serial_correlation(m, rho):
    profile = run2_mk2_profile(.0467, m, lag1_rho=rho)
    # Directly average the entries of the two adjacent bursts' covariance matrix.
    index = np.arange(2 * m)
    cov = profile.single_frame_cv ** 2 * rho ** abs(index[:, None] - index)
    variance = cov[:m, :m].mean()
    assert profile.sigma_eff ** 2 == pytest.approx(variance, rel=1e-14)
    # Hold the optical signal at half scale, excluding session and thermal drift.
    # This exercises the actual ADC average and AR state carried between bursts.
    bench = _Bench(77, 12, "nominal", 0, profile=profile)
    readings = np.array([bench._burst(.5, .5, .5).vis_3 for _ in range(8192)])
    assert readings.std(ddof=1) / 16_000 == pytest.approx(np.sqrt(variance), rel=.035)
    adjacent = np.corrcoef(readings[:-1], readings[1:])[0, 1]
    assert adjacent == pytest.approx(cov[:m, m:].mean() / variance, abs=.04)
    if m > 1:
        assert np.any(readings != readings.round())


@pytest.mark.parametrize("m", [4, 6, 9])
def test_run2_every_delivery_and_macro_row_pays_cadence(run2_pilot, m):
    observations = []
    for frames in (1, m):
        profile = run2_mk2_profile(.0467, frames)
        env = LightTunnel(run2_pilot, 32, 91, profile=profile)
        delivery = env.deliver("A_plus", Task(4, 2.), (5.,) * 4)
        left, one = env.probe("A_plus", "one_sided")
        both, two = env.probe("A_plus", "two_sided")
        assert (len(delivery.vis_3), len(left), len(both)) == (4, 1, 2)
        assert (env._bench.p, env._bench.theta) == (5., 2.)
        assert env._bench.clock == pytest.approx(delivery.seconds + one + two)
        observations.append(np.array([delivery.seconds, one, two]))
    np.testing.assert_allclose(observations[1] - observations[0],
                               (m - 1) * .11917 * np.array([4, 1, 2]), atol=1e-12)


def test_run2_motion_and_restoration_charges(monkeypatch):
    profile = run2_mk2_profile(.01, 4, routine_command_overhead_s=.31, motion_s_per_deg=.012)
    bench = _Bench(6, 7, "nominal", 0, profile=profile)
    monkeypatch.setattr(bench, "duration", lambda base, travel: base + travel * profile.motion_s_per_deg)
    row = .31 + 4 * .11917
    assert bench.service(10., -5., 0., 1)[1] == pytest.approx(row + 15 * .012)
    for macro, n in (("one_sided", 1), ("two_sided", 2)):
        _, elapsed = bench.diagnostic(0., 1, macro)
        assert elapsed == pytest.approx(n * row + .31 + .11917 + .012 * (90 * n + 30))


@pytest.mark.parametrize("channel", ["visible", "ir"])
def test_run2_clipping_in_one_constituent_frame_is_preserved(run2_pilot, monkeypatch, channel):
    env = LightTunnel(run2_pilot, 20, 41)

    def innovations(count):
        rows = np.zeros((count, 3))
        rows[1, 0 if channel == "visible" else 2] = 2000.
        return rows

    monkeypatch.setattr(env._bench, "_frame_noise", innovations)
    batch = env.deliver("healthy", Task(1), (0.,))
    assert batch.failed_deliveries == 1 and batch.losses == (1.,)
    if channel == "visible":
        assert batch.failures == ("saturation",) and not batch.reference_failures
    else:
        assert batch.reference_failures == ("ir_3 saturation",) and not batch.failures


def test_run2_boot_only_affects_session_billing(run2_pilot):
    assert run2_pilot.diagnostics["boot_seconds"] == 26.6
    default = replace(run2_pilot, diagnostics={k: v for k, v in run2_pilot.diagnostics.items()
                                              if k != "boot_seconds"})
    streams = Streams.from_seed(352)
    kernel = transition_matrix()
    slot = session_plans(streams, 10, kernel)[0]
    plans = forced_plans(streams, 3)
    blocks = [run_block(p, slot, kernel, "nominal", (4, 1)) for p in (default, run2_pilot)]
    forced = [run_forced(p, plans, np.random.default_rng(10), draws=100) for p in (default, run2_pilot)]
    assert blocks[1].bill() - blocks[0].bill() == pytest.approx(24.6)
    assert forced[0]["paired_A"] == forced[1]["paired_A"]
    np.testing.assert_allclose(np.subtract(forced[1]["billed_seconds"], forced[0]["billed_seconds"]), 24.6)
    costs = [crossover_power(f, 30, 22, 50, 100)["budget"] for f in forced]
    assert costs[1]["p95_credits"] - costs[0]["p95_credits"] == 738
    budgets = [_project_budget([b] * 4, [b], np.random.default_rng(4), 100, f["billed_seconds"], 5)
               for b, f in zip(blocks, forced, strict=True)]
    for key, seconds in (("core", 123), ("including_forced_substudy", 246)):
        delta = budgets[1][key]["p95_usd_with_reserve"] - budgets[0][key]["p95_usd_with_reserve"]
        assert delta == pytest.approx(seconds * .016 / .85)


def test_run2_public_transcripts_and_no_clocks(run2_pilot):
    assert proxy.verify_transcript_invariance(run2_pilot)
    assert proxy.audit_controller_no_clock_imports()
    assert not hasattr(run2_pilot.model, "hardware_profile")
    assert not hasattr(run2_pilot.model, "boot_seconds")
    env = LightTunnel(run2_pilot, 4, 5)
    result = proxy.BlindChamberProxy(env, run2_pilot, (Task(2),), ("B",)).run("G", np.eye(4), 2)
    record, = result.history
    assert len(record.diagnostic) == 1 and len(record.vis_3) == 2
    assert all(isinstance(x, float) for x in (*record.diagnostic, *record.vis_3))


@pytest.fixture(scope="module")
def run2_fast_report():
    command = [sys.executable, "-W", "error", str(HM / "scripts/track_b/run_run2_sensitivity.py"),
               "--mode", "fast"]
    output = subprocess.run(command, capture_output=True, text=True, check=True, timeout=90,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert not output.stderr
    return json.loads(output.stdout)


def test_run2_changing_commands_within_centered_domain(run2_fast_report):
    # The CLI audits each executed command in all 40 sessions and five trial arms.
    for case in run2_fast_report["cases"].values():
        assert case["profile"]["calibrated_center_deg"] == -1.9125
        cal = case["calibration"]
        model = cal["model"]
        continuous = matched_offset_deg(model["alpha_hw"], model["k_ext"])
        imposed = round(continuous / .1125) * .1125
        assert cal["d_match_continuous_deg"] == continuous
        assert model["d_match"] == cal["imposed_deg"] == imposed
        d_max = max(continuous, imposed) + abs(-1.9125)
        assert model["d_max"] == d_max
        assert cal["command_bound_deg"] == 90. - d_max
        checks = case["audit"]["changing_commands"]
        assert checks["deliveries"] == 40 * len(ARMS) * 16
        assert checks["max_abs_command_deg"] <= 90. - d_max
        assert checks["out_of_domain"] == 0
        assert checks["a_deliveries"] == 1295
        assert checks["single_slip_violations"] == 0


def test_run2_fast_offline_cli(run2_fast_report):
    report = run2_fast_report
    json.dumps(report, allow_nan=False)
    assert report["live_calls"] == report["credits_spent"] == 0
    assert report["seed"] == 20261218 and report["summary_md"].startswith("# Track B Run-2")
    assert "0.604° VIS–IR phase separation" in report["summary_md"]
    assert set(report["cases"]) == {"dc_1p0_m1", "dc_1p5_m1", "pwm_4p67_m4",
                                    "pwm_4p67_m6", "pwm_4p67_m9", "pwm_4p67_m6_rho15"}
    for name, case in report["cases"].items():
        assert name in report["summary_md"]
        cal, cross, core, audit = (case[k] for k in ("calibration", "forced_crossover", "core", "audit"))
        assert cal["boot_seconds"] == 26.6 and cal["gamma_star"] == 1 / cal["s_0"]
        assert set(cross["candidates"]) == {"20", "30", "40"}
        assert set(cross["by_k"]) == {"1", "2", "4"}
        assert cross["passed"] == (cross["by_k"]["1"]["ucb95"] < 0 < cross["by_k"]["4"]["lcb95"])
        assert core["N"] == 40 and core["stationary_N"] == 10
        assert core["budget"]["N_cross"] == 30 and set(core["arms"]) == set(ARMS)
        assert core["budget"]["including_forced_substudy"]["p95_credits"] > core["budget"]["core"]["p95_credits"]
        for row in core["arms"].values():
            assert row["J_op"] == pytest.approx(row["tracking_loss"] + cal["gamma_star"] * row["operational_s"])
        assert audit["transcript_invariant"] and audit["controller_no_clock_imports"]
        assert "zero" in audit["aligned_controls"]
        for stage in ("first_check", "passive_history", "dual_control", "active_probe"):
            for clf in ("calibrated", "qda"):
                assert 0 <= audit["stages"][stage][clf]["balanced_accuracy"] <= 1


@pytest.fixture(scope="module")
def compact_pilot():
    return calibrate_pilot(20261218, run2_mk2_profile(.015, probe_angle_deg=35.))


def test_redesign_initial_gate_prices_only_discretionary_probes(compact_pilot):
    m = compact_pilot.model
    assert 1 < analytical_crossover(m)["K_star"] < 12
    kernel = transition_matrix()
    assert Controller("G", m, kernel, 37).begin((Task(1),))
    for k, acquire in ((1, False), (12, True)):
        g = Controller("G", m, kernel, 37, gate_initial_step=True)
        assert g.begin((Task(k), Task(1))) is acquire
        assert g.eligible and (g.q0 > g.q1) == acquire
    for arm, acquire in (("C", True), ("ProbeNow", True), ("DeferNow", False)):
        policy = Controller(arm, m, kernel, 37, gate_initial_step=True)
        if arm != "C":
            policy.prefix(m.alpha_hw)
        assert policy.begin((Task(1 if acquire else 12),)) is acquire
        assert policy.q0 is policy.q1 is None


def test_redesign_four_state_separation(compact_pilot):
    m = compact_pilot.model
    assert m.probe_angle_deg == 35.
    g = Controller("G", m, transition_matrix(), 1)
    expected = transmission(np.array([0., m.d_match, -m.d_match, 0.]) - 35., m.k_ext)
    expected[-1] *= m.alpha_hw
    np.testing.assert_allclose(g._probe_response[0], expected, rtol=1e-14)
    assert np.min(np.diff(np.sort(expected))) > .28
    for scores in compact_pilot.diagnostics["diagnostic_macros"].values():
        assert scores["trials"] == 128 and scores["accuracy"] >= .95


@pytest.mark.parametrize("phi", [35., 45.])
@pytest.mark.parametrize("macro,n", [("one_sided", 1), ("two_sided", 2)])
def test_redesign_quantized_probe_and_restoration(monkeypatch, compact_pilot, run2_pilot, phi, macro, n):
    pilot = compact_pilot if phi == 35. else run2_pilot
    m = replace(pilot.model, primitive=macro)
    g = Controller("G", m, transition_matrix(), 11)
    bench = LightTunnel(pilot, 17, 20)._bench
    profile = bench.profile
    assert profile.probe_angle_deg == m.probe_angle_deg == phi
    np.testing.assert_array_equal(g._angles, (phi, -phi)[:n])
    # Timing charges commanded travel. Optical response uses integer motor steps.
    travels, angles = [], []

    def duration(base, travel):
        travels.append(travel)
        return base + travel * profile.motion_s_per_deg

    def record(angle, k_ext):
        angles.append(angle)
        return transmission(angle, k_ext)

    monkeypatch.setattr(bench, "duration", duration)
    monkeypatch.setattr(simulator, "transmission", record)
    for p, theta in ((0., 0.), (5., -2.)):
        bench.move(p, theta)
        before = bench.clock
        angles.clear()
        frames, elapsed = bench.diagnostic(m.d_match, 1, macro)
        assert len(frames) == n and (bench.p, bench.theta) == (p, theta)
        travel = 2 * (abs(p) + abs(theta)) + 2 * phi * n
        assert travels[-1] == travel
        expected = (n + 1) * .25 + (n * profile.averaging_m + 1) * .11917 + travel * .009854
        assert elapsed == pytest.approx(expected, abs=1e-12)
        assert bench.clock - before == pytest.approx(elapsed, abs=1e-12)
        optical = m.d_match - .1125 * np.rint(g._angles / .1125) + bench.params.angle_zero
        np.testing.assert_allclose(angles, np.repeat(optical, 2), rtol=0, atol=1e-12)


@pytest.mark.parametrize("long_k,high,total", [(8, 10, 24), (10, 12, 28)])
def test_redesign_balanced_sessions_and_normalization(compact_pilot, long_k, high, total):
    kernel = transition_matrix()
    half = (1, 1, 2, long_k)
    plans = session_plans(Streams.from_seed(14), 20, kernel, batch_halves=half)
    for cycle in (plans[:10], plans[10:]):
        assert check_williams([s.allocation for s in cycle])
        for i in (0, 4):
            assert sum(any(t.k == long_k for t in s.tasks[i:i + 2]) for s in cycle) == 5
    for s in plans:
        for part in (s.tasks[:4], s.tasks[4:]):
            assert sorted(t.k for t in part) == list(half)
        assert sorted(t.theta for t in s.tasks) == [-5, -2, 0, 0, 0, 0, 2, 5]
        assert sum(t.k for t in s.tasks) == total
    pilot = compact_pilot
    assert proxy.verify_transcript_invariance(pilot, gate_initial_step=True, long_k=long_k)
    # The forced grid's maximum differs from the long request in each half.
    slot = replace(plans[0], states=("A_plus", "A_minus") * 4)
    block = run_block(pilot, slot, kernel, "nominal", (4, 1), batch_sizes=(1, 4, high),
                      long_k=long_k, gate_initial_step=True)
    for ep in block.outcomes.values():
        assert len(ep.losses) == total and len(ep.long_loss) == 2 * long_k
        cost = sum(ep.losses) + pilot.model.gamma * ep.time.operational.seconds
        assert ep.score(pilot.model.gamma) == cost / total
        assert ep.coordinates()[1] == ep.time.operational.seconds / total
        for state, row in zip(slot.states, ep.history, strict=True):
            offset = pilot.model.d_match * (1 if state == "A_plus" else -1)
            for p in row.commands:
                assert abs(p) <= pilot.diagnostics["command_bound_deg"]
                slip = .1125 * (round((p + offset) / .1125) - round(p / .1125))
                assert abs(slip - offset) < 1e-12


@pytest.mark.parametrize("grid", [(1, 4, 10), (1, 4, 12)])
def test_redesign_forced_grid_and_quantized_crossover(pilot, compact_pilot, grid):
    legacy = analytical_crossover(pilot.model)
    assert abs(legacy["common_loss"] - .5 * (1. - pilot.model.alpha_hw)) < 1e-14
    m = compact_pilot.model
    total = 14
    prediction = analytical_crossover(m, batch_sizes=grid, total_deliveries=total)
    assert prediction["common_loss"] == .5 * (1. - transmission(m.d_match, m.k_ext))
    assert prediction["common_loss"] != .5 * (1. - m.alpha_hw)
    for k in grid:
        assert forced_workload(k, total) == (Task(k),) + (Task(1),) * (total - 1 - k)
        expected = (k * prediction["loss_saved_per_delivery"] - m.gamma * m.probe_seconds) / total
        assert prediction["predicted_A"][str(k)] == expected
    effects = forced_crossover(lambda k, arm: k if arm == "DeferNow" else 5,
                               np.random.default_rng(9), batch_sizes=grid)
    np.testing.assert_array_equal(effects, np.array(grid) - 5)
    plans = forced_plans(Streams.from_seed(17), 3)
    result = run_forced(compact_pilot, plans, np.random.default_rng(23), 100, batch_sizes=grid,
                        total_forced_deliveries=total, gate_initial_step=True)
    assert result["deliveries_per_path"] == total
    assert list(result["by_k"]) == list(map(str, grid))
    paired = np.array(result["paired_A"])
    assert result["interaction"]["mean"] == pytest.approx((paired[:, -1] - paired[:, 0]).mean())
    np.testing.assert_allclose([row["mean"] for row in result["by_k"].values()], paired.mean(axis=0))
    # Recompute one high-K pair, counting the aligned prefix in both denominators.
    slot = plans[0]
    tasks = forced_workload(grid[-1], total)
    scores = []
    for arm in ("DeferNow", "ProbeNow"):
        env = LightTunnel(compact_pilot, slot.session, slot.noise)
        chamber = proxy.BlindChamberProxy(env, compact_pilot, tasks, (slot.state,) * len(tasks))
        ep = chamber.run(arm, np.eye(4), slot.policy, gate_initial_step=True)
        assert len(ep.losses) == total and ep.history[0].commands == (0.,)
        scores.append((sum(ep.losses) + m.gamma * ep.time.operational.seconds) / total)
    assert paired[0, -1] == scores[0] - scores[1]


def test_redesign_workload_limits():
    for k in (1, 2, 4, 6, 8, 10, 12):
        assert 1 + sum(task.k for task in forced_workload(k)) == 16
    assert forced_workload(12, 13) == (Task(12),)
    for k in (0, 3, 12, 13, True):
        with pytest.raises(ValueError):
            forced_workload(k, 12)
    for half in ((1, 1, 2), (1, 1, 8, 8), (1, 1, 2, 9)):
        with pytest.raises(ValueError):
            session_plans(Streams.from_seed(1), 10, transition_matrix(), batch_halves=half)


def test_redesign_fast_offline_cli():
    proc = subprocess.run(
        [sys.executable, "-W", "error", str(HM / "scripts/track_b/run_run2_redesign_study.py"),
         "--mode", "fast", "--workers", "5"],
        capture_output=True, text=True, check=True, timeout=120,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert not proc.stderr
    report = json.loads(proc.stdout)
    assert report["mode"] == "fast" and report["seed"] == 20261218
    assert report["credits_spent"] == report["live_calls"] == 0
    assert report["summary_md"].startswith("# Track B Run-2 design recovery")
    expected = {
        "C0_legacy_grid_gated": (4, 4, 45.), "C1_k10_phi45": (10, 10, 45.),
        "C2_k8_phi35": (8, 10, 35.), "C3_k10_phi35": (10, 12, 35.),
    }
    primary = {"dc_1p5_m1", "pwm_4p67_m4"}
    assert report["part1"].keys() == expected.keys()
    for name, (long_k, high, phi) in expected.items():
        assert set(report["part1"][name]) == primary
        assert name in report["summary_md"] and report["candidates"][name]["gate_initial_step"]
        for case in report["part1"][name].values():
            audit, cal, cross = case["audit"], case["calibration"], case["forced_crossover"]
            assert audit["controller_no_clock_imports"] and audit["transcript_invariant"]
            assert audit["a_deliveries"] > 0 and audit["single_slip_violations"] == audit["out_of_domain"] == 0
            assert cal["model"]["probe_angle_deg"] == phi and cal["boot_seconds"] == 26.6
            assert cross["deliveries_per_path"] == 16
            assert list(cross["by_k"]) == ["1", "2" if high == 4 else "4", str(high)]
            assert set(cross["candidates"]) == {"20", "30", "40"}
            low, upper = cross["by_k"]["1"], cross["by_k"][str(high)]
            assert cross["passed"] == (low["ucb95"] < 0 < upper["lcb95"] and cross["interaction"]["mean"] > 0)
            minimum = next((int(n) for n, q in cross["candidates"].items() if q["power"]["lcb95"] >= .8), None)
            assert minimum == cross["minimum_powered_N_cross"]
            assert cross["blocks"] == (minimum or 40)
            assert set(case["core"]) == {"30", "40", "50"}
            for n, row in case["core"].items():
                counts, budget = row["H2_counts"], row["budget"]
                assert counts["first_long_early"] == counts["first_long_late"] == int(n) // 2
                assert counts["K_long_deliveries_per_arm"] == 2 * long_k * int(n)
                assert budget["N_cross"] == minimum
                assert ("including_forced_substudy" in budget) == (minimum is not None)
                assert row["type_i"]["max"] == max(row["power"]["empirical_null"]["max_type_i"],
                                                   report["type_i_benchmarks"][n]["sparse_spike_null"]["rate"])
                for arm in ARMS:
                    data = row["changing"][arm]
                    assert data["deliveries"] == 2 * (4 + long_k) * int(n)
                    expected_j = data["tracking_loss"] + cal["gamma_star"] * data["operational_seconds"]
                    assert row["J_op"][arm] == pytest.approx(expected_j)
    selection = report["selection"]
    assert selection["exploratory"] == (selection["winner"] is None)
    assert selection["part2_candidate"] in expected
    stress, gains = report["part2"]["stress"], report["part2"]["alpha_hw"]
    assert set(stress) == primary and set(gains) == {"dc_1p5_m1", "dc_1p0_m1", "pwm_4p67_m6"}
    for group in stress.values():
        assert set(group) == set(STRESSES)
        for key, case in group.items():
            assert case["stress"] == key and case["candidate"] == selection["part2_candidate"]
            assert case["periodic_training"] == group["nominal"]["periodic_training"]
    for group in gains.values():
        assert set(group) == {"0.30", "0.50", "0.65"}
        for level, case in group.items():
            assert case["profile"]["alpha_hw"] == float(level)
            assert case["candidate"] == selection["part2_candidate"]


def test_redesign_selection_requires_both_regimes_before_ranking(monkeypatch):
    monkeypatch.syspath_prepend(str(HM / "scripts/track_b"))
    from run_run2_redesign_study import CANDIDATES, PRIMARY, _select

    def case(lcb, usd, powered=20):
        return {
            "forced_crossover": {"minimum_powered_N_cross": powered,
                                 "candidates": {"30": {"power": {"lcb95": .90}}}},
            "core": {n: {"power": {"lcb95": lcb}, "passed": lcb >= .8,
                         "budget": {"including_forced_substudy": {"p95_usd_with_reserve": usd}}}
                     for n in ("30", "40")},
        }

    matrix = {name: {r: case(.85, 210) for r in PRIMARY} for name in CANDIDATES}
    c0, c1, c2, c3 = CANDIDATES
    assert _select(matrix)["winner"] == c3
    matrix[c3][PRIMARY[1]] = case(.79, 150)
    matrix[c2][PRIMARY[0]] = case(.85, 200, powered=40)
    matrix[c1][PRIMARY[0]] = case(.85, 230)
    assert _select(matrix)["winner"] == c0
    matrix[c1] = {r: case(.86, 230) for r in PRIMARY}
    assert _select(matrix)["winner"] == c1
    for pair in matrix.values():
        pair[PRIMARY[0]] = case(0., 100)
    assert _select(matrix)["winner"] is None


def test_p1_replay_uses_a_separate_policy_stream(monkeypatch, compact_pilot):
    calls = []

    class LoggedController(Controller):
        def __init__(self, arm, model, kernel, seed, **kwargs):
            calls.append((arm, seed))
            super().__init__(arm, model, kernel, seed, **kwargs)

    monkeypatch.setattr(proxy, "Controller", LoggedController)
    seed = 77
    expected = int(np.random.default_rng([seed, 99]).integers(2**62))
    assert proxy.audit_controller_no_clock_imports()
    assert proxy.verify_transcript_invariance(compact_pilot, seed, long_k=16, gate_initial_step=True)
    assert {s for _, s in calls} == {expected}
    for arm in (*ARMS, "G_no_renewal", "ProbeNow", "DeferNow"):
        assert calls.count((arm, expected)) == 2


def test_p1_independent_paths_preserve_assignment_and_advance_period(monkeypatch, compact_pilot):
    from hegel_machine.track_b import power_sim

    plans = forced_plans(Streams.from_seed(761), 2)
    grid, salt = (1, 4, 12), 103
    environments, executions = [], []

    def chamber(pilot, session, noise, stress, period=0, **kwargs):
        env = LightTunnel(pilot, session, noise, stress, period, **kwargs)
        environments.append((session, noise, env._bench.period, env._bench.drift))
        return env

    class LoggedProxy(proxy.BlindChamberProxy):
        def run(self, arm, kernel, seed, **kwargs):
            ep = super().run(arm, kernel, seed, **kwargs)
            assert len(ep.losses) == 16 and ep.eligible[0]
            assert bool(ep.history[1].diagnostic) == (arm == "ProbeNow")
            executions.append((ep.history[1].task.k, arm, seed, set(self._states), ep.history[0]))
            return ep

    monkeypatch.setattr(power_sim, "LightTunnel", chamber)
    monkeypatch.setattr(power_sim, "BlindChamberProxy", LoggedProxy)

    def simulate(**kwargs):
        environments.clear()
        executions.clear()
        return run_forced(compact_pilot, plans, np.random.default_rng(5), 60,
                          batch_sizes=grid, gate_initial_step=True, **kwargs)

    legacy = simulate()
    assert legacy == simulate(execution_mode="common_noise_mechanism", salt=salt)
    assert environments[:6] == [(plans[0].session, plans[0].noise, 0, 0.)] * 6
    assert len({entry[-1] for entry in executions[:6]}) == 1
    assignments = [entry[:-1] for entry in executions]
    fresh = simulate(execution_mode="independent_execution_power", salt=salt)
    assert fresh["paired_A"] != legacy["paired_A"]
    assert [entry[:-1] for entry in executions] == assignments
    for i, slot in enumerate(plans):
        rows = slice(6 * i, 6 * i + 6)
        assert len({entry[-1].vis_3 for entry in executions[rows]}) > 1
        for pos, (env, path) in enumerate(zip(environments[rows], executions[rows], strict=True)):
            noise = int(np.random.default_rng([slot.noise, pos, salt]).integers(2**63))
            assert env[:3] == (slot.session, noise, pos)
            assert (env[3] > 0) == (pos > 0)
            _, _, policy, states, prefix = path
            assert policy == slot.policy and states == {slot.state}
            assert prefix.task == Task(1) and prefix.commands == (0.,) and not prefix.diagnostic
    with pytest.raises(ValueError, match="execution mode"):
        simulate(execution_mode="unknown")

    class MisalignedCheck(LoggedProxy):
        def run(self, *args, **kwargs):
            ep = super().run(*args, **kwargs)
            ep.history[0] = replace(ep.history[0], commands=(1.,))
            return ep

    monkeypatch.setattr(power_sim, "BlindChamberProxy", MisalignedCheck)
    with pytest.raises(RuntimeError, match="forced intervention"):
        simulate(execution_mode="independent_execution_power")


def test_p1_forced_billing_counts_all_paths_and_probes(compact_pilot):
    slots = forced_plans(Streams.from_seed(44), 2)
    episodes = []

    def simulate(**kwargs):
        return run_forced(compact_pilot, slots, np.random.default_rng(8), 60,
                          batch_sizes=(1, 4, 12), execution_mode="independent_execution_power",
                          gate_initial_step=True, **kwargs)

    baseline = simulate(audit=lambda ep, states: episodes.append(ep))
    priced = simulate(request_overhead_s=.5, evaluator_overhead_s=.896)
    assert priced["paired_A"] == baseline["paired_A"]
    # Two paths per K. Each path includes the aligned check, a K-batch
    # and 15-K unit batches. Count additional diagnostic submissions.
    for i, bill in enumerate(priced["billed_seconds"]):
        block = episodes[6 * i:6 * i + 6]
        probes = sum(bool(row.diagnostic) for ep in block for row in ep.history)
        assert probes >= 3 and priced["requests"][i] == 68 + probes
        assert baseline["billed_seconds"][i] == pytest.approx(
            26.6 + sum(ep.time.billed.seconds for ep in block))
        assert bill - baseline["billed_seconds"][i] == pytest.approx(.5 * (68 + probes) + .896 * 96)


def test_p1_lean_williams_and_incremental_core_billing(compact_pilot):
    from hegel_machine.track_b.protocol import LEAN_ARMS

    kernel = transition_matrix()
    streams = Streams.from_seed(42)
    slots = session_plans(streams, 12, kernel, (1, 1, 2, 10), arms=LEAN_ARMS)
    for cycle in (slots[:6], slots[6:]):
        rows = [slot.allocation for slot in cycle]
        assert check_williams(rows, arms=LEAN_ARMS)
        assert len(set(rows)) == 6 and all(set(row) == set("GPR") for row in rows)
        for offset in (0, 4):
            assert sum(any(t.k == 10 for t in s.tasks[offset:offset + 2]) for s in cycle) == 3
    with pytest.raises(ValueError):
        session_plans(streams, 10, kernel, arms=LEAN_ARMS)

    def simulate(**kwargs):
        return run_block(compact_pilot, slots[0], kernel, "nominal", (4, 0),
                         long_k=10, gate_initial_step=True, **kwargs)

    core = simulate()
    assert set(core.outcomes) == set("GPR")
    eps = list(core.outcomes.values())
    assert core.bill() == pytest.approx(26.6 + sum(ep.time.billed.seconds for ep in eps))
    requests = 3 * 8 + sum(bool(row.diagnostic) for ep in eps for row in ep.history)
    assert simulate(request_overhead_s=1.).bill() - core.bill() == pytest.approx(requests)
    assert simulate(evaluator_overhead_s=.896).bill() - core.bill() == pytest.approx(.896 * 3 * 28)
    with pytest.raises(ValueError):
        simulate(request_overhead_s=-.1)
    with pytest.raises(ValueError):
        simulate(evaluator_overhead_s=np.nan)


def _p1_calibration(mode):
    step, k, alpha, center = .1125, .00352, .50, -1.9125
    continuous = matched_offset_deg(alpha, k)
    slip = round(continuous / step) * step
    vis = mode == "vis_3_symmetric_fallback"
    return {
        "status": "complete",
        "session_boot_s": 27.2,
        "operating_contract": {"frames_per_observation": 4, "discard_frames_per_change": 2,
                               "recipe": "G255", "single_frame_cv": .0467},
        "L0": {"cadence_s": .12, "motion_s_per_deg": .009, "motion_overhead_s": .81},
        "L1": {"pol_1_center_deg": center, "theta_0_vis_deg": 1.93, "imposed_deg": slip,
               "d_match_deg": continuous, "k": k, "alpha_hw": alpha, "command_bound_deg": 40.},
        "L2": {"qualified_reference": mode, "phase_gap_deg": .604},
        "L3": {"probe_angle_deg": 35., "cheapest_primitive": "one_sided",
               "diagnostic_seconds": {"one_sided": 1.94, "two_sided": 3.21}},
        "L4": {"s_0": 1.25, "gamma_star": .8, "washout_s": 3., "request_overhead_s": 1.28,
               "paired_k_values": [1, 4], "paired_wall_s": 32.,
               "paired_trial": {
                   "1": {"wall_s": 18., "public_batches": [[1.]] * 4, "private_reference": [1.] * 4},
                   "4": {"wall_s": 14., "public_batches": [[1.] * 4], "private_reference": [1.] * 4},
               },
               "evaluator_timing": {"reference": mode, "simultaneous_ir": not vis,
                                    "device_s": 7.3268 if vis else 0., "compute_s": .08}},
    }


@pytest.mark.parametrize("mode", ["ir_3_branch_aware", "ir_3_fixed", "vis_3_symmetric_fallback"])
def test_p1_calibration_round_trip_and_realized_angles(monkeypatch, mode):
    data = _p1_calibration(mode)
    step, center, slip = .1125, data["L1"]["pol_1_center_deg"], data["L1"]["imposed_deg"]
    pilot = pilot_from_calibration(data, 95)
    m, diag = pilot.model, pilot.diagnostics
    assert diag["calibration"] == data and diag["operating_contract"] == data["operating_contract"]
    assert pilot_from_calibration(json.loads(json.dumps(diag["calibration"])), 95) == pilot
    assert (m.k_ext, m.alpha_hw, m.d_match, m.d_max, m.motion) == (.00352, .50, slip, 50., .009)
    assert (m.s0, m.gamma, m.probe_angle_deg, m.primitive) == (1.25, .8, 35., "one_sided")
    assert (m.probe_seconds, m.two_sided) == (1.94, 3.21)
    assert diag["request_overhead_s"] == 1.28 and diag["command_bound_deg"] == 40.
    evaluator = .915850 if mode == "vis_3_symmetric_fallback" else 0.
    assert pilot.evaluator_overhead_s == pytest.approx(evaluator)
    env = LightTunnel(pilot, 17, 20)
    bench = env._bench
    profile = bench.profile
    assert profile.calibrated_center_deg == center
    assert profile.boot_seconds == diag["boot_seconds"] == 27.2
    assert profile.cadence_seconds == .12 and profile.sigma_eff == pytest.approx(.0467 / 2)
    assert (profile.averaging_m, profile.discard_frames_per_change) == (4, 2)
    assert env.reset_seconds == 3.6 and env.reference_mode == diag["qualified_reference"] == mode
    assert bench.symmetric_vis == (mode == "vis_3_symmetric_fallback")
    angles, counts = [], []
    frame_noise = bench._frame_noise

    def record_angle(angle, extinction):
        angles.append(angle)
        return transmission(angle, extinction)

    def count_frames(n):
        counts.append(n)
        return frame_noise(n)

    monkeypatch.setattr(simulator, "transmission", record_angle)
    monkeypatch.setattr(bench, "_frame_noise", count_frames)
    monkeypatch.setattr(bench, "duration", lambda base, travel: base + m.motion * travel)
    # Imported L3 and L4 timings already include settling and averaging.
    assert env.probe("A_plus", m.primitive)[1] == pytest.approx(1.94)
    assert angles[0] == pytest.approx(slip - step * round(35. / step) + center + 1.93)
    angles.clear()
    counts.clear()
    batch = env.deliver("A_minus", Task(1), (40.,))
    assert counts == [2, 4] and not batch.failures
    assert batch.overhead == pytest.approx(.35 + .02 + 2 * 1.28 + evaluator)
    assert angles[0] == pytest.approx(step * round(40. / step) - slip + center + 1.93)
    assert batch.seconds == pytest.approx(m.s0 + 40 * m.motion)
    with pytest.raises(ValueError, match="common"):
        env.deliver("healthy", Task(1), (40.01,))
    data["operating_contract"]["recipe"] = "B255"
    assert diag["calibration"]["operating_contract"]["recipe"] == "G255"
    data["L1"]["imposed_deg"] += .01
    with pytest.raises(ValueError, match="motor step"):
        pilot_from_calibration(data, 95)


def test_p1_measured_vis_billing_reaches_execution_and_selector():
    from hegel_machine.track_b import power_sim as ps

    data = _p1_calibration("vis_3_symmetric_fallback")
    pilot = pilot_from_calibration(data, 95)
    assert pilot.diagnostics["evaluator_overhead_source"] == "measured"
    assert pilot.evaluator_overhead_s == pytest.approx(7.3268 / 8)
    batch = LightTunnel(pilot, 17, 20).deliver("healthy", Task(1), (0.,))
    assert batch.overhead == pytest.approx(.35 + .02 + 1.28 + .915850)
    override = LightTunnel(pilot, 17, 20, evaluator_overhead_s=0.)
    assert override.deliver("healthy", Task(1), (0.,)).overhead == pytest.approx(.35 + .02 + 1.28)

    # Identical seeded paths and bootstrap draws isolate the per-delivery
    # charge in the actual selection budgets, up to whole-credit rounding.
    data["L4"].pop("evaluator_timing")
    data["L4"]["evaluator_overhead_s_per_delivery"] = .5
    cheaper = pilot_from_calibration(data, 95)
    assert cheaper.evaluator_overhead_s == .5
    assert ps.calibration_fingerprint(pilot) != ps.calibration_fingerprint(cheaper)
    options = dict(planning_blocks=8, replicates=20, draws=20)
    measured = ps.select_p1_design(pilot, **options)
    control = ps.select_p1_design(cheaper, **options)
    assert measured["evaluator_overhead_s"] == pytest.approx(.915850)
    assert len(measured["candidates"]) == len(ps.P1_CROSS_SIZES)
    per_block = 2 * len(measured["batch_sizes"]) * measured["total_deliveries"]
    for row, other in zip(measured["candidates"], control["candidates"], strict=True):
        extra = row["p95_usd_with_reserve"] - other["p95_usd_with_reserve"]
        expected_seconds = row["N_cross"] * per_block * (.915850 - .5)
        assert extra * .85 / .016 == pytest.approx(expected_seconds, abs=1.)


def test_p1_legacy_vis_without_measured_evaluator():
    data = _p1_calibration("vis_3_symmetric_fallback")
    del data["L4"]["evaluator_timing"]
    with pytest.raises(ValueError):
        pilot_from_calibration(data, 95)
    del data["status"], data["operating_contract"], data["L3"]["probe_angle_deg"]
    del data["L1"]["pol_1_center_deg"], data["L1"]["theta_0_vis_deg"]
    pilot = pilot_from_calibration(data, 95)
    assert pilot.evaluator_overhead_s == .896
    assert pilot.diagnostics["evaluator_overhead_source"] == "fallback_default"


def test_p1_vis_audit_timing_excludes_matched_control():
    data = _p1_calibration("vis_3_symmetric_fallback")
    del data["L4"]["evaluator_timing"]
    data["L2"]["audits"] = [
        {"paths": {"real": {"seconds": 2.5}, "control": {"seconds": 1.5}}},
        {"paths": {"sham": {"seconds": 2.8}, "control": {"seconds": 2.0}}},
    ]
    pilot = pilot_from_calibration(data, 95)
    assert pilot.evaluator_overhead_s == pytest.approx(.9)
    assert pilot.diagnostics["evaluator_overhead_source"] == "measured"


@pytest.mark.parametrize("status", ["partial", "interrupted", None])
def test_p1_rejects_incomplete_calibration_status(status):
    data = _p1_calibration("ir_3_branch_aware")
    data["status"] = status
    with pytest.raises(ValueError):
        pilot_from_calibration(data, 95)


@pytest.mark.parametrize("missing", ["L2", "qualified_reference", "paired_wall_s", "paired_trial",
                                     "paired_arm"])
def test_p1_rejects_incomplete_calibration_blocks(missing):
    data = _p1_calibration("ir_3_branch_aware")
    if missing == "L2":
        del data["L2"]
    elif missing == "qualified_reference":
        data["L2"]["qualified_reference"] = None
    elif missing == "paired_arm":
        del data["L4"]["paired_trial"]["1"]
    else:
        del data["L4"][missing]
    with pytest.raises(ValueError):
        pilot_from_calibration(data, 95)


def test_p1_rejects_truncated_vis_private_reference():
    data = _p1_calibration("vis_3_symmetric_fallback")
    paired = data["L4"]["paired_trial"]
    paired["4"]["private_reference"].pop()
    assert sum(len(arm["private_reference"]) for arm in paired.values()) == 7
    with pytest.raises(ValueError, match="private_reference"):
        pilot_from_calibration(data, 95)


@pytest.mark.parametrize("field,values", [
    ("public_batches", []),
    ("public_batches", [[1., 1.], [1., 1.]]),
    ("public_batches", [[1., 1., 1., np.inf]]),
    ("public_batches", [[1., 1., 1., "1"]]),
    ("private_reference", [1., 1., 1., np.nan]),
    ("private_reference", [1., 1., 1., True]),
])
def test_p1_rejects_malformed_paired_deliveries(field, values):
    data = _p1_calibration("ir_3_fixed")
    data["L4"]["paired_trial"]["4"][field] = values
    with pytest.raises(ValueError, match=field):
        pilot_from_calibration(data, 95)


def test_p1_paired_arms_must_complete_the_same_workload():
    data = _p1_calibration("vis_3_symmetric_fallback")
    paired = {
        1: {"public_batches": [[1.]] * 12, "private_reference": [1.] * 12},
        10: {"public_batches": [[1.] * 10, [1.] * 2], "private_reference": [1.] * 12},
        12: {"public_batches": [[1.] * 12], "private_reference": [1.] * 12},
    }
    data["L4"].update(paired_k_values=[1, 10, 12], paired_trial=paired)
    assert pilot_from_calibration(data, 95).evaluator_overhead_s == pytest.approx(7.3268 / 36)
    # Removing both sides of the short final batch still breaks arm matching.
    paired[10]["public_batches"].pop()
    del paired[10]["private_reference"][-2:]
    with pytest.raises(ValueError, match="public_batches"):
        pilot_from_calibration(data, 95)


@pytest.mark.parametrize("k", [8, 10])
def test_p1_larger_design_propagates_workload_and_gate(compact_pilot, monkeypatch, k):
    from hegel_machine.track_b import power_sim as ps

    slots = session_plans(Streams.from_seed(131), 10, transition_matrix(), (1, 1, 2, k))
    seen = []

    def check(*args, **options):
        block = run_block(*args, **options)
        assert all(len(ep.long_loss) == 2 * k for ep in block.outcomes.values())
        seen.append((options["long_k"], options["gate_initial_step"]))
        return block

    monkeypatch.setattr(ps, "run_block", check)
    result = ps.larger_design_power(compact_pilot, slots, (4, 0), 57, 20, gate_initial_step=True)
    assert seen == [(k, True)] * 10 and result["resampling_unit"] == "Williams cycle"
    with pytest.raises(ValueError, match="long batches"):
        ps.larger_design_power(compact_pilot, slots, (4, 0), 57, 20, long_k=4)


def test_p1_stratified_calendar_and_paired_bootstrap():
    from hegel_machine.track_b import power_sim as ps

    for n in (24, 32, 40):
        plans = ps.stratified_forced_plans(Streams.from_seed(97), n)
        states = [s.state for s in plans]
        assert [states.count(s) for s in STATES[1:]] == [n // 4, n // 4, n // 2]
        assert states != sorted(states) and len(set(s.order for s in plans)) == n
        assert ps.stratified_forced_plans(Streams.from_seed(97), n) == plans
    with pytest.raises(ValueError):
        ps.stratified_forced_plans(Streams.from_seed(97), 30)

    # Compare the vectorized pivots against independent within-stratum indexing.
    states = np.repeat(STATES[1:], [8, 8, 16])
    rng = np.random.default_rng(21)
    x = rng.normal([-.10, .01, .10], .02, size=(32, 3))
    x[:, 2] += np.repeat([.2, .2, -.2], [8, 8, 16])
    grid = (1, 4, 12)
    result = ps.analyze_stratified_crossover(x, states, np.random.default_rng(31), 400,
                                             batch_sizes=grid)
    direct = np.random.default_rng(31)
    mean, variance, resampled, resampled_var = 0., 0., 0., 0.
    for label, weight in zip(STATES[1:], FAULT_PRIOR[1:], strict=True):
        rows = x[states == label]
        n = len(rows)
        y = rows[direct.integers(n, size=(400, n), dtype=np.int32)]
        mean += weight * rows.mean(axis=0)
        variance += weight ** 2 * rows.var(axis=0, ddof=1) / n
        resampled += weight * y.mean(axis=1)
        resampled_var += weight ** 2 * y.var(axis=1, ddof=1) / n
    t = (resampled - mean) / np.sqrt(resampled_var)
    expected = mean - np.quantile(t, .95, axis=0, method="higher") * np.sqrt(variance)
    assert result["passed"]
    for i, interval in enumerate(result["by_k"].values()):
        assert interval["mean"] == pytest.approx(mean[i])
        assert interval["se"] == pytest.approx(np.sqrt(variance[i]))
        assert interval["lcb95"] == pytest.approx(expected[i])

    # Heterogeneous deterministic strata have zero within-stratum variance.
    labels = np.repeat(STATES[1:], [3, 4, 30])
    effects = np.tile([-.1, 0., -.1], (len(labels), 1))
    effects[labels != "B", 2] = .3
    law = dict(paired_A=effects, states=labels, billed_seconds=np.where(labels == "B", 1., 2.))
    power = ps.stratified_crossover_power(law, 32, 18, replicates=100, draws=100)
    assert power["power"]["hits"] == 100 and power["budget"]["p95_credits"] == 48
    interval = ps.analyze_stratified_crossover(effects, labels, rng, 100)["by_k"]["4"]
    assert interval["mean"] == pytest.approx(.10) and interval["se"] == 0
    with pytest.raises(ValueError):
        ps.stratified_crossover_power(law, 30, 18, 20, 20)


@pytest.mark.parametrize("stratified", [False, True])
def test_p1_boundary_translation_and_guard(stratified):
    from hegel_machine.track_b import power_sim as ps

    states = np.repeat(STATES[1:], [150, 150, 300])
    data = np.random.default_rng(12).normal([-.12, 0, .1], .02, size=(600, 3))
    law = {"paired_A": data, "states": states}
    settings = dict(stratified=stratified, replicates=2500, draws=120)
    n = 32 if stratified else 30
    widths = ps.forced_boundary_guard(law, n, np.random.default_rng(84),
                                       stratified=stratified, replicates=2000)
    check = ps.calibrate_forced_boundary_type_i(law, n, np.random.default_rng(17),
                                                 guard=widths, **settings)
    assert check["type_i_gate"] and check["max_type_i"] <= .055
    assert check["mean_A_low"] < 0 < check["mean_A_high"]
    for key, col in (("low_zero", 0), ("high_zero", -1)):
        centered = data.copy()
        centered[:, col] -= centered[:, col].mean()
        # Direct simulation with just this marginal translated to the boundary.
        translated = ps.forced_power_and_calibration(
            {**law, "paired_A": centered, "billed_seconds": np.ones(len(data))},
            n, np.random.default_rng(17), guard=widths, **settings)
        assert translated["power"] == check[key]
        assert translated["unguarded"]["power"] == check["unguarded"][key]
        assert 0 < check[key]["rate"] <= check["unguarded"][key]["rate"]
    # A wrong-signed companion endpoint prevents rejection of the conjunction.
    data[:, -1] = -.3
    assert ps.calibrate_forced_boundary_type_i(law, n, np.random.default_rng(11),
                                                stratified=stratified, replicates=50,
                                                draws=40)["low_zero"]["hits"] == 0


def test_p1_exact_tail_risk_is_distinct_from_mean_ni():
    from hegel_machine.track_b.power_sim import exact_tail_risk_safety

    differences = np.full(50, .10)
    differences[0] = np.nextafter(.1, 1.)
    result = exact_tail_risk_safety(differences)
    assert result["harm_events"] == result["max_passing_events"] == 1
    assert result["size"] == result["p_value"] == pytest.approx(.9 ** 50 + 5 * .9 ** 49)
    assert result["power_at_0.01"] == pytest.approx(.99 ** 50 + .5 * .99 ** 49)
    assert result["power_at_0.025"] == pytest.approx(.975 ** 50 + 1.25 * .975 ** 49)
    assert result["passed"] and result["ucb95"] < .10 < empirical_bernstein_ucb(differences)
    differences[1] = .2
    assert not exact_tail_risk_safety(differences)["passed"]
    assert exact_tail_risk_safety(np.zeros(40))["ucb95"] == pytest.approx(1 - .05 ** (1 / 40))
    assert exact_tail_risk_safety(np.ones(40))["ucb95"] == 1.
    for bad in ([], [np.nan], [[0., 1.]], [-1.01]):
        with pytest.raises(ValueError):
            exact_tail_risk_safety(bad)


def test_p1_stationary_prior_direction_and_matched_renewal(monkeypatch, compact_pilot):
    from hegel_machine.track_b import power_sim as ps

    streams = Streams.from_seed([20261218, 2])
    session_plans(streams, 50, transition_matrix(), (1, 1, 2, 10))
    slots = session_plans(streams, 10, np.eye(4), (1, 1, 2, 10))
    calls = []
    original = ps._episode

    def log(pilot, slot, session, arm, period, kernel, *args, **kwargs):
        np.testing.assert_array_equal(kernel, transition_matrix())
        assert len(set(slot.states)) == 1
        ep = original(pilot, slot, session, arm, period, kernel, *args, **kwargs)
        calls.append((arm, kwargs["gate_initial_step"], ep))
        return ep

    monkeypatch.setattr(ps, "_episode", log)
    result = ps.stationary_control_study(compact_pilot, slots, np.random.default_rng(41))
    a, b = result["H3a"], result["H3b"]
    assert a["mean"] == pytest.approx(.00337, abs=.0001)
    assert a["ucb95"] > a["margin"] == .02 and not a["passed"]
    assert a["arms"]["G"]["initial_probes"] == 3
    assert CACHE_MARGIN == .03 and b["matched_initial_information"]
    for i in range(0, len(calls), 5):
        assert calls[i][:2] == ("G", True)
        matched = calls[i + 2:i + 5]
        assert all(not gated and ep.history[0].diagnostic for _, gated, ep in matched)
        assert len({ep.history[0].diagnostic for _, _, ep in matched}) == 1
    for arm, row in b["arms"].items():
        assert row["initial_probes"] == 10
        assert (row["post_initial_probes"] > 0) == (arm == "G")
        actual = sum(sum(ep.diagnostic_seconds_by_request[1:]) for name, gated, ep in calls
                     if name == arm and not gated)
        assert row["post_initial_diagnostic_seconds"] == pytest.approx(actual)
    with pytest.raises(ValueError, match="stationary"):
        ps.stationary_control_study(compact_pilot, [replace(slots[0], states=("B", "A_plus")),
                                                     *slots[1:]], np.random.default_rng(14))


def test_p1_no_renewal_retains_bayesian_control(compact_pilot):
    model = compact_pilot.model
    g, ablation = [Controller(name, model, transition_matrix(), 17)
                   for name in ("G", "G_no_renewal")]
    preview = (Task(1), Task(10), Task(1))
    for policy in (g, ablation):
        assert policy.begin(preview)
        policy.commit((.96,))
        policy.observe((.5,))
    np.testing.assert_array_equal(g.belief, ablation.belief)
    assert g.begin(preview[1:]) and not ablation.begin(preview[1:])
    np.testing.assert_array_equal(g.belief, ablation.belief)
    assert ablation.commit(()) == (g._planned,) * 10
    before = ablation.belief.copy()
    ablation.observe((.1,) * 10)
    assert not np.array_equal(before, ablation.belief)


def test_p1_physical_curve_and_deterministic_selection(compact_pilot):
    from hegel_machine.track_b import power_sim as ps
    from hegel_machine.track_b.protocol import ALLOWED_BATCH_SIZES, BATCH_SIZES

    assert BATCH_SIZES == (1, 2, 4) and ALLOWED_BATCH_SIZES == (1, 2, 4, 6, 8, 10, 12, 16)
    m = compact_pilot.model
    curve = ps.dimensionless_crossover(m)
    assert curve["delta_probe_seconds"] == pytest.approx(20. * m.motion)
    c35, c45 = curve["by_angle"].values()
    assert c45["K_star"] - c35["K_star"] == pytest.approx(curve["delta_K_star"])
    for c in (c35, c45):
        for k in (1, 4, 12):
            assert c["Lambda"][str(k)] == pytest.approx(k / c["K_star"])
    assert c35["Lambda"]["4"] < 1 < c35["Lambda"]["12"]
    narrow = replace(compact_pilot, model=replace(m, d_max=55.01))
    assert ps.select_p1_design(narrow)["selected"] is None

    high = calibrate_pilot(20261218, run2_mk2_profile(.015, alpha_hw=.65, probe_angle_deg=35.))
    options = dict(planning_blocks=48, replicates=500, draws=100, exploratory_nominal_only=True)
    result = ps.select_p1_design(high, **options)
    assert result == ps.select_p1_design(high, **options)
    assert result["batch_sizes"] == [1, 4, 16] and result["total_deliveries"] == 20
    assert 7 < result["K_star"] < 8.1
    assert result["exploratory_only"] is True
    assert result["selected"] is None and result["qualified"] is False
    chosen = result["exploratory_candidate"]
    assert chosen and chosen["power_lcb95"] >= .80 and chosen["max_type_i"] <= .055
    assert chosen["p95_usd_with_reserve"] == min(
        row["p95_usd_with_reserve"] for row in result["candidates"] if row["passes_gates"])


def test_p1_standalone_pwm_is_exploratory_only():
    from hegel_machine.track_b import power_sim as ps

    pwm = calibrate_pilot(20261218, run2_mk2_profile(.0467, 4, probe_angle_deg=35.))
    result = ps.select_p1_design(pwm, planning_blocks=16, replicates=50, draws=40)
    assert result["scenarios"] == ["nominal"]
    assert result["exploratory_only"] is True
    assert result["qualified_for_p1"] is False and result["selected_design"] is None
    assert result["qualified"] is False and result["selected"] is None


@pytest.fixture(scope="module")
def p1_fast_report():
    proc = subprocess.run(
        [sys.executable, "-W", "error", str(HM / "scripts/track_b/run_p1_contract_study.py"),
         "--mode", "fast", "--workers", "5"],
        capture_output=True, text=True, check=True, timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert not proc.stderr
    return json.loads(proc.stdout)


def test_p1_selector_rejects_pwm_evidence_for_dc(compact_pilot, p1_fast_report):
    from hegel_machine.track_b import power_sim as ps

    regimes = p1_fast_report["regimes"]
    dc = {s: data["by_n"] for s, data in regimes["dc_1p5_m1"]["stresses"].items()}
    doubled = regimes["pwm_4p67_m4"]["stresses"]["doubled_noise_drift"]["by_n"]
    assert doubled["40"]["calibration_fingerprint"] != ps.calibration_fingerprint(compact_pilot)
    for evidence in ({"doubled_noise_drift": doubled}, {**dc, "doubled_noise_drift": doubled}):
        result = ps.select_p1_design(compact_pilot, evidence=evidence)
        assert result["evidence_calibration_mismatch"] is True
        assert result["qualified_for_p1"] is False and result["selected_design"] is None
        assert result["qualified"] is False and result["selected"] is None


def test_p1_rejects_imported_evidence_from_different_frame_noise(monkeypatch):
    from hegel_machine.track_b import power_sim as ps

    monkeypatch.syspath_prepend(str(HM / "scripts/track_b"))
    import run_p1_contract_study as study

    data = _p1_calibration("ir_3_branch_aware")
    data["L3"]["diagnostic_seconds"]["one_sided"] = 1.5
    high = pilot_from_calibration(data, 95)
    data["operating_contract"]["single_frame_cv"] = .015
    low = pilot_from_calibration(data, 95)
    assert high.model == low.model and high.model.probe_seconds == 1.5
    assert high.diagnostics["frames_per_observation"] == low.diagnostics["frames_per_observation"] == 4
    assert high.diagnostics["sigma_eff"] == .0467 / 2
    assert low.diagnostics["sigma_eff"] == .015 / 2
    assert ps.calibration_fingerprint(high) != ps.calibration_fingerprint(low)

    # Use the same four-stress planning draws for both imported calibrations.
    def evidence(pilot):
        seed, regime, design = 20261218, 1, study.DESIGNS["fast"]
        laws = {s: [study._population(pilot, seed, regime, s, i, design) for i in range(3)]
                for s in study.STRESSES}
        guards = study._guard_envelope(laws, seed, regime, design)
        return {s: study._compare(group, guards, seed, regime, s, design)["by_n"]
                for s, group in laws.items()}

    high_evidence = evidence(high)
    assert ps.select_p1_design(high, evidence=high_evidence)["N_cross"] == 40
    assert ps.select_p1_design(low, evidence=evidence(low))["N_cross"] == 32
    result = ps.select_p1_design(low, evidence=high_evidence)
    assert result["evidence_calibration_mismatch"] is True
    assert result["qualified_for_p1"] is False and result["selected_design"] is None


def test_p1_selector_requires_bound_evidence_under_all_four_stresses(compact_pilot, p1_fast_report):
    from hegel_machine.track_b import power_sim as ps

    # Give every stress passing statistical gates so any rejection below
    # depends on the calibration and stress contract alone.
    stresses = p1_fast_report["regimes"]["dc_1p5_m1"]["stresses"]
    evidence = {
        stress: {n: {**row, "power": {"lcb95": .99}, "power_gate": True,
                     "boundary_type_i": {"max_type_i": .01, "type_i_gate": True}}
                 for n, row in data["by_n"].items()}
        for stress, data in stresses.items()
    }
    result = ps.select_p1_design(compact_pilot, evidence=evidence)
    assert result["exploratory_only"] is False and result["qualified_for_p1"] is True
    assert result["selected_design"]["N_cross"] == 24
    nominal = evidence["nominal"]
    partial = ps.select_p1_design(compact_pilot, evidence={"nominal": nominal})
    assert partial["exploratory_only"] is True and partial["exploratory_candidate"]
    assert partial["qualified_for_p1"] is False and partial["selected_design"] is None
    cloned = ps.select_p1_design(compact_pilot, evidence=dict.fromkeys(stresses, nominal))
    assert cloned["qualified_for_p1"] is False and cloned["selected_design"] is None
    del nominal["24"]["calibration_fingerprint"]
    unbound = ps.select_p1_design(compact_pilot, evidence=evidence)
    assert unbound["evidence_calibration_mismatch"] is True
    assert unbound["qualified_for_p1"] is False and unbound["selected_design"] is None


def test_p1_fast_offline_cli(p1_fast_report):
    report = p1_fast_report
    assert report["mode"] == "fast" and report["candidate"] == "C3_k10_phi35"
    assert report["execution_mode"] == "independent_execution_power"
    assert report["credits_spent"] == report["live_calls"] == report["network_calls"] == 0
    assert report["audit"]["controller_no_clock_imports"]
    assert all(report["audit"]["transcript_invariant"].values())
    assert report["summary_md"].startswith("# Track B Stage P1")
    assert len(report["endpoint_hierarchy"]) == 4
    assert set(report["regimes"]) == {"dc_1p5_m1", "pwm_4p67_m4"}
    for case in report["regimes"].values():
        trial = case["illustrative_trial"]
        assert trial["stratum_counts"] == {"A_plus": 8, "A_minus": 8, "B": 16}
        raw = trial["unguarded"]["by_k"]
        assert trial["by_k"]["1"]["ucb95"] >= raw["1"]["ucb95"]
        assert trial["by_k"]["12"]["lcb95"] <= raw["12"]["lcb95"]
        assert set(case["stresses"]) == set(STRESSES) - {"misspecified_prior"}
        fingerprint = case["selection"]["calibration_fingerprint"]
        calibration = {key: value for key, value in case["model"].items()
                       if key not in ("threshold", "service_base_seconds")}
        profile = case["profile"]
        calibration.update(hardware_profile=profile,
                           effective_cv=profile["single_frame_cv"] / np.sqrt(profile["averaging_m"]),
                           boot_seconds=profile["boot_seconds"],
                           frames_per_observation=case["profile"]["averaging_m"],
                           qualified_reference="ir_3_fixed", evaluator_overhead_s=0., request_overhead_s=0.)
        payload = json.dumps(calibration, sort_keys=True, separators=(",", ":")).encode()
        assert fingerprint == sha256(payload).hexdigest()
        for stress, data in case["stresses"].items():
            assert len({tuple(p["seed"]) for p in data["populations"]}) == 3
            assert set(data["by_n"]) == {"30", "24", "32", "40"}
            for n, row in data["by_n"].items():
                assert row["stress"] == stress
                assert row["calibration_fingerprint"] == fingerprint
                assert row["unguarded"]["calibration_fingerprint"] == fingerprint
                assert row["stratified"] == (n != "30")
                assert row["planning_blocks"] == 2 * report["design"]["population_blocks"]
                assert row["power"]["hits"] <= row["unguarded"]["power"]["hits"]
                assert row["boundary_type_i"]["type_i_gate"] == (
                    row["boundary_type_i"]["max_type_i"] <= .055)
        assert case["core"]["tail_risk"]["n"] == case["core"]["sessions"] == 60
        assert case["core"]["mean_NI"]["margin"] == DELTA_NI
        assert case["core"]["stationary"]["H3a"]["margin"] == .02
        assert case["core"]["williams_cycle_rows"] == {"five_arm": 10, "lean": 6}
        for arm in ("five_arm", "lean"):
            costs = [r[arm]["p95_usd_with_reserve"] for r in case["billing"].values()]
            assert costs[0] < costs[1] < costs[2] and costs[3] > costs[0]
        for row in case["billing"].values():
            assert row["lean"]["p95_usd_with_reserve"] < row["five_arm"]["p95_usd_with_reserve"]
