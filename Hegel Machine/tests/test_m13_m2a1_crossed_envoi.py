"""Offline M2a-1 theorems, decision witnesses and metered integration."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import math

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import chi2

from hegel_machine.cognition.m13_calibration_graph import (
    BipartiteCalibrationGraph, CalibrationCellObservation, LaplacianExperimentPlanner,
    SensorModelFamily, expected_binary_regret, expected_multi_action_regret,
    posterior_predictive_regret_from_slope,
)
from hegel_machine.cognition.m13_contracts import EvidenceVerdict
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m13_observation_design import (
    AdaptiveChannelReader, ExperimentalOption, PassiveScreen, ProspectiveRisk, RiskAssessment,
    compute_continuation_option_value,
    evaluate_adaptive_channel_protocol, select_experimental_option,
)
from hegel_machine.cognition.m13_transport import M13DependencyBlanket
from m13_m2_environments import (
    AdditiveCrossedInstrument, MagnitudeQueueEnv, MagnitudeStorageEnv,
    NoisySharedGainInstrument, NonlinearDriftingInstrument,
    solve_exact_dp_magnitude_queue, solve_exact_dp_magnitude_storage,
)
from m13_pilot_arms import _protocol
from m13_pilot_environments import ExactValues, HORIZON, READ_COST, solve_exact_dp_storage
from test_m13_stage0_falsification import _legacy_trace, _receipt, _sources


def _obs(i, j, slope, tau2=.04, n=1, version=1, prefix="unit"):
    return CalibrationCellObservation(str(i), str(j), slope, tau2, n, version,
                                      tuple(f"{prefix}/{i}/{j}/{version}/{k}" for k in range(n)))


def _cycle(n=6, tau2=.04, perturbation=0.):
    return [_obs(i, j, .7 * i - .2 * j + (perturbation if (i, j) == (1, 2) else 0.), tau2, n)
            for i, j in product(range(1, 4), repeat=2) if i != j]


def test_3x3_six_cycle_gls_exact_theorem_and_n_gt_1_5m():
    tau2, m = .16, 4
    for n in (3, 5, 6, 7, 12, 48):
        records = _cycle(n, tau2, .05)
        a, b, c, d, e, f = (r.slope_estimate for r in records)
        first, second = a + e - f, b + c - d
        graph = BipartiteCalibrationGraph(records)
        p = graph.posterior("1", "1")
        assert p.identifiable and p.source == "gls_crossed"
        assert abs(p.mean - (first + second) / 2) < 1e-12
        assert abs(p.variance - 3 * tau2 / (2 * n)) < 1e-12
        advantage = tau2 / m - p.variance
        assert (advantage > 1e-12) == (n > 1.5 * m)
        if n == 1.5 * m:
            assert abs(advantage) < 1e-12
        if advantage > 1e-12:
            boundary = math.sqrt(tau2) * math.sqrt(1 / m - 3 / (2 * n))
            for direction in (-1, 1):
                for scale in (.99, 1, 1.01):
                    bias = direction * boundary * scale
                    mse = p.variance + bias**2
                    assert (mse < tau2 / m - 1e-12) == (abs(bias) < boundary)
                    if scale == 1:
                        assert abs(mse - tau2 / m) < 1e-12


def test_correlated_cell_covariance_and_unidentifiable_components():
    records = _cycle(perturbation=.05)
    common = np.arange(6) / 45
    sigma = np.diag(np.arange(1, 7) / 200) + np.outer(common, common)
    graph = BipartiteCalibrationGraph(records, covariance=sigma)
    x = graph.incidence_matrix
    assert np.array_equal(x, [np.eye(6)[int(r.instrument_id) - 1] -
                              np.eye(6)[int(r.family_id) + 2] for r in records])
    # Independent gauge-fixed normal equations omit the last parameter.
    design = x[:, :-1]
    w = np.linalg.inv(sigma)
    cov = np.linalg.inv(design.T @ w @ design)
    theta = cov @ design.T @ w @ [r.slope_estimate for r in records]
    c = np.array([1, 0, 0, -1, 0])
    p = graph.posterior("1", "1")
    assert abs(p.mean - c @ theta) < 1e-12 and abs(p.variance - c @ cov @ c) < 1e-12
    np.testing.assert_allclose(graph.laplacian, x.T @ w @ x, atol=1e-12)
    for invalid in (np.triu(sigma), np.eye(5), np.eye(6) - np.ones((6, 6))):
        with pytest.raises(ValueError):
            BipartiteCalibrationGraph(records, covariance=invalid)

    # A shared noise component leaves all differences exactly known.
    singular = BipartiteCalibrationGraph(_cycle(), covariance=np.full((6, 6), .04))
    p = singular.posterior("1", "1")
    assert abs(p.mean - .5) < 1e-12 and abs(p.variance - .04) < 1e-12
    # An independent repeat is informative about correlated error in the
    # other row. Revoking the first cell must remove that effect completely.
    blanket = M13DependencyBlanket()
    pair = [_obs(1, j, 0., 1.) for j in (1, 2)]
    correlated = BipartiteCalibrationGraph(pair, covariance=[[1, .9], [.9, 1]], blanket=blanket)
    reduction = LaplacianExperimentPlanner(correlated).variance_reduction(("1", "2"), ("1", "1"), 1)
    assert correlated.add_observation(_obs(1, 1, 2., 1., prefix="repeat"))
    p = correlated.posterior("1", "2")
    assert abs(p.mean - .9) < 1e-12 and abs(p.variance - (1 - reduction)) < 1e-12
    assert abs(reduction - .405) < 1e-12
    stale = correlated.prediction_node("1", "2")
    blanket.quarantine(pair[0].node, {})
    assert not blanket.is_eligible(stale, {stale: True})
    p = correlated.posterior("1", "2")
    assert abs(p.mean) < 1e-12 and abs(p.variance - 1) < 1e-12
    pooled = correlated.posterior("1", "new", model_family=SensorModelFamily.SHARED_GAIN)
    assert pooled.source == "direct_pool" and pooled.mean == 0 and pooled.variance == 1
    # Singular covariance alone does not make tree-edge estimates depend on
    # one another. The unused edge can be revoked independently.
    tree = BipartiteCalibrationGraph(pair, covariance=np.ones((2, 2)), blanket=M13DependencyBlanket())
    for r in pair:
        assert tree.posterior(*r.cell).identifiable
    one, two = (tree.prediction_node(*r.cell) for r in pair)
    tree.blanket.quarantine(pair[0].node, {})
    assert not tree.blanket.is_eligible(one, {one: True})
    assert tree.blanket.is_eligible(two, {two: True})
    graph = BipartiteCalibrationGraph([_obs(1, 1, 2), _obs(2, 2, 4)])
    assert not graph.posterior("2", "1").identifiable
    assert math.isinf(graph.variance("3", "2"))
    assert graph.add_observation(_obs(1, 2, 3))
    p = graph.posterior("2", "1")
    assert p.identifiable and abs(p.mean - 3) < 1e-12 and abs(p.variance - .12) < 1e-12


def test_cycle_consistency_detects_misspecification_and_falls_back():
    for error in (0., .6, 3.):
        graph = BipartiteCalibrationGraph(_cycle(perturbation=error))
        diag = graph.diagnose_cycles()
        expected = error**2 / (6 * .04 / 6)
        assert diag.dof == 1 and abs(diag.chi2_stat - expected) < 1e-12
        assert abs(diag.max_abs_z - math.sqrt(expected)) < 1e-12
        assert diag.p_value == pytest.approx(chi2.sf(expected, 1))
        assert diag.additivity_consistent == (error == 0)
        if error:
            assert graph.posterior("1", "1").negative_transfer_flagged
            local = graph.posterior("1", "2")
            assert local.source == "local_only" and local.mean == pytest.approx(.3 + error)
            shrunk = graph.partial_pool_cell("1", "2")
            assert shrunk.source == "partial_pool" and shrunk.negative_transfer_flagged
            assert .3 < shrunk.mean < local.mean and 0 < shrunk.variance <= local.variance
            if error == .6:
                assert graph.diagnose_cycles(alpha=.001).additivity_consistent

    # The observed cycle has zero power against an unseen-only perturbation.
    blanket = M13DependencyBlanket()
    graph = BipartiteCalibrationGraph(_cycle(), blanket=blanket)
    assert not graph.posterior("1", "1").negative_transfer_flagged
    old = graph.prediction_node("1", "1")
    assert graph.add_observation(_obs(3, 3, 1.5))
    assert graph.posterior("1", "1").identifiable
    revised = graph.prediction_node("1", "1")
    assert revised != old
    unaffected = graph.posterior("2", "2")
    good = graph.prediction_node("2", "2")
    assert graph.add_observation(_obs(1, 1, -2., n=10))
    check = graph.posterior("1", "1")
    assert check.source == "local_only" and check.negative_transfer_flagged
    assert check.mean == -2. and check.cycle_p_value < .01
    assert not blanket.is_eligible(old, {old: True}) and blanket.is_eligible(good, {good: True})
    assert not blanket.is_eligible(revised, {revised: True})
    clean = graph.posterior("2", "2")
    assert clean.mean == pytest.approx(unaffected.mean)
    assert clean.variance == pytest.approx(unaffected.variance)
    planner = LaplacianExperimentPlanner(graph)
    assert planner.variance_reduction(("1", "1"), ("1", "2"), .04) == 0
    assert planner.variance_reduction(("2", "2"), ("1", "1"), .04) == 0
    local_node = graph.prediction_node("1", "1")
    assert graph.add_observation(_obs(1, 1, -2., prefix="again"))
    assert graph.posterior("1", "1").variance == pytest.approx(.04 / 11)
    assert blanket.is_eligible(local_node, {local_node: True})


def test_laplacian_sherman_morrison_matches_exact_rank1_update():
    records = _cycle(n=9)
    graph = BipartiteCalibrationGraph(records)
    planner = LaplacianExperimentPlanner(graph)
    edges = list(product("123", repeat=2))
    old = graph.laplacian
    for edge in edges:
        b = graph.contrast(*edge)
        new = np.linalg.pinv(old + np.outer(b, b) / .037)
        for target in edges:
            c = graph.contrast(*target)
            exact = c @ (np.linalg.pinv(old) - new) @ c
            assert abs(planner.variance_reduction(target, edge, .037) - exact) < 1e-11
    assert planner.matrix_rebuilds == 1
    scan = BipartiteCalibrationGraph(records, incremental=False)
    for k, edge in enumerate(edges):
        extra = _obs(*edge, .7 * int(edge[0]) - .2 * int(edge[1]) + .01, .037, prefix=f"new{k}")
        for g in (graph, scan):
            assert g.add_observation(extra)
        np.testing.assert_allclose(graph.laplacian_pinv, scan.laplacian_pinv, atol=1e-12)
        np.testing.assert_allclose(graph.theta_hat, scan.theta_hat, atol=1e-12)
    assert planner.matrix_rebuilds == 1 < scan.matrix_rebuilds
    assert planner.verification_ops == len(records) + len(edges) < scan.verification_ops

    separate = BipartiteCalibrationGraph([_obs(1, 1, 2), _obs(2, 2, 4)])
    planner = LaplacianExperimentPlanner(separate, prior_variance=2)
    gain = planner.variance_reduction(("2", "1"), ("1", "2"), .08)
    assert abs(gain - (2 - .16)) < 1e-12
    assert planner.variance_reduction(("1", "1"), ("1", "2"), .08) == 0
    assert abs(planner.variance_reduction(("3", "3"), ("3", "3"), .1) - 1.9) < 1e-12
    chosen = planner.select({("1", "2"): (.08, .1)}, {("2", "1"): 1.},
                            lambda _, v: v, explore_budget=.1)
    assert chosen.edge == ("1", "2") and chosen.value == pytest.approx(gain - .1)
    assert not separate.posterior("2", "1").identifiable
    option = chosen.as_experimental_option(option_id="join")
    decision = select_experimental_option([option], future_reusable_need=True, explore_budget=.1)
    assert decision.chosen_option == "join" and decision.envoi == pytest.approx(chosen.value)


def test_endogenous_laplacian_acquisition_beats_myopic_and_random():
    # Each future episode needs an off-diagonal cell. A diagonal experiment
    # can pay for itself entirely through reductions in other cells' losses.
    cells = [(str(i), str(j)) for i, j in product(range(3), repeat=2)]
    weights = dict(zip((c for c in cells if c[0] != c[1]),
                       (.18, .175, .17, .16, .16, .155), strict=True))
    sigma = .12
    tau2 = 2 * sigma**2
    candidates = {(i, j): (tau2, .06 + .001 * (2 * int(i) + abs(int(j) - 1)))
                  for i, j in cells}
    observations, true_gains = [], {}
    for i, j in weights:
        gain, offset = 1.35 + .03 * int(i), .02 * int(j)
        sensor = AdditiveCrossedInstrument(gain, installation_offset=offset, sigma=sigma,
                                           seed=f"m2/{i}/{j}")
        sensor.start_episode(.5)
        slope = sensor.read_reference(1) - sensor.read_reference(0)
        observations.append(CalibrationCellObservation(i, j, slope, tau2, 1, 1, (f"{i}/{j}",)))
        true_gains[i, j] = gain + offset
    graph = BipartiteCalibrationGraph(observations)
    estimates = {cell: graph.posterior(*cell).mean for cell in weights}
    states = list(zip(MagnitudeStorageEnv.share_support, MagnitudeStorageEnv.initial_action_values()))

    def loss(cell, variance, gains=estimates):
        # Expected first-action regret over 300 episodes, scored against
        # revealed-start Bellman values in increasing decoded balance order.
        d = gains[cell]
        return 300 / len(states) * math.fsum(posterior_predictive_regret_from_slope(
            d, variance, signal=d * float(2 * share - 1), noise_variance=tau2,
            thresholds=(-.5, .5), utilities=q[::-1],
        ).regret for share, q in states)

    planner = LaplacianExperimentPlanner(graph)
    ranked = planner.rank(candidates, weights, loss, explore_budget=.1)
    winner = ranked[0].edge
    assert all(a.value >= b.value for a, b in zip(ranked, ranked[1:]))
    assert winner in candidates and winner not in weights and ranked[0].value > 0
    assert planner.select(candidates, weights, loss, explore_budget=.05).option == "abstain"

    # An independent dense update for each experiment also prices the strongest
    # local-only alternative and evaluates policies under the actual sensor law.
    basis = np.eye(6)
    rows = {(i, j): basis[int(i)] - basis[3 + int(j)] for i, j in cells}
    x = np.array([rows[c] for c in weights])
    old = {c: loss(c, graph.variance(*c)) for c in weights}
    myopic, regret, payoff = {}, {}, {}
    for edge, (_, cost) in candidates.items():
        b = rows[edge]
        cov = tau2 * np.linalg.pinv(x.T @ x + np.outer(b, b))
        variances = {c: rows[c] @ cov @ rows[c] for c in weights}
        changes = {c: weights[c] * (old[c] - loss(c, v)) for c, v in variances.items()}
        score = next(candidate.value for candidate in ranked if candidate.edge == edge)
        assert score == pytest.approx(sum(changes.values()) - cost, abs=1e-11, rel=0)
        myopic[edge] = changes.get(edge, 0) - cost
        regret[edge] = sum(weights[c] * loss(c, v, true_gains) for c, v in variances.items())
        payoff[edge] = -regret[edge] - cost  # Common oracle return cancels in G.
    local = max(myopic, key=myopic.get)
    assert local in weights and myopic[local] > 0
    # The arithmetic means integrate uniformly random purchases exactly.
    assert regret[winner] < min(regret[local], np.mean(list(regret.values())))
    assert payoff[winner] > max(payoff[local], np.mean(list(payoff.values())))


def test_posterior_predictive_regret_guards_near_zero_denominator():
    assert expected_binary_regret(-2, 4) == pytest.approx(2 * ndtr(-1))
    assert expected_binary_regret(1, 0) == 0
    assert expected_multi_action_regret([1, 2], [.5, 2]) == pytest.approx(ndtr(-2) + 2 * ndtr(-1))
    params = dict(signal=.35, noise_variance=.01, thresholds=(-.5, .5),
                  utilities=(-.6, -.3, .5), gain_floor=.2)
    results = [posterior_predictive_regret_from_slope(.45, v, **params)
               for v in (0, .005, .01, .02, .04, .08, .16, .32, .64)]
    assert all(0 <= r.regret <= 1.1 for r in results)
    assert all(a.regret < b.regret for a, b in zip(results, results[1:]))
    assert not results[0].high_uncertainty and results[-1].high_uncertainty
    assert results[-1].near_zero_mass == pytest.approx(ndtr(-.25 / .8) - ndtr(-.65 / .8))
    # Deterministic gain leaves only the Gaussian numerator to integrate.
    expected = .8 * ndtr((.5 * .45 - .35) / .1) + .3 * ndtr((-.5 * .45 - .35) / .1)
    assert results[0].regret == pytest.approx(expected)
    for mean in (0., 1e-15, -1e-15):
        guarded = posterior_predictive_regret_from_slope(mean, .01, **params)
        assert guarded.near_zero_mass > .95 and guarded.high_uncertainty
        assert math.isfinite(guarded.regret)
    signed = posterior_predictive_regret_from_slope(
        -.1, .04, signal=-1, thresholds=(0,), utilities=(0, 1), nodes=21,
    )
    assert signed.regret == pytest.approx(ndtr(-.5))  # Sign reversal at d > 0.


def test_dynamic_envoi_no_double_counting_and_delayed_amortization():
    passive = PassiveScreen(True, "linear", {}, 0., ())
    for p in (0., .4, 6 / 13, .47, .8, 1.):
        uses = [(p, .125 - .06)] * 2
        omega = compute_continuation_option_value(
            uses, current_cal_cost=.06, window_restricted_prob=1,
        )
        assert omega == pytest.approx(.13 * p, abs=1e-15)
        options = [
            ExperimentalOption("calibrate_and_measure", 33 / 640, omega, .12),
            ExperimentalOption("calibrate_only", 0, omega, .06),
        ]
        decision = select_experimental_option(
            options, explore_budget=.12, current_decision_need=False,
            future_reusable_need=True, passive=passive,
        )
        assert decision.chosen_option == ("abstain" if p <= 6 / 13 else "calibrate_only")
        both = decision.all_scores["calibrate_and_measure"]
        assert both == pytest.approx(-.0684375 + .13 * p, abs=1e-15)
        assert decision.all_scores["calibrate_only"] - both == pytest.approx(.0084375, abs=1e-15)
        assert decision.envoi == pytest.approx(max(0., -.06 + .13 * p), abs=1e-15)

    for size in (1, 2, 17):
        forecast = [(.37, .129)] * size
        for price in (.05, .06):
            # Waiting incurs the full price iff there is at least one arrival.
            value = compute_continuation_option_value(
                forecast, current_cal_cost=.06, future_cal_cost=price,
            )
            assert value == pytest.approx(price * (1 - .63**size))
            assert ExperimentalOption("calibrate_only", continuation_value=value, cost=.06).envoi <= 0
    repeated = [(1., .065)] * 3
    # One later calibration covers all remaining opportunities.
    assert compute_continuation_option_value(
        repeated, current_cal_cost=.06, future_cal_cost=.08,
    ) == pytest.approx(.08)
    assert compute_continuation_option_value(
        repeated, current_cal_cost=.06, window_restricted_prob=.5,
    ) == pytest.approx((.065 + .06) * (.5 + .25 + .125))
    assert compute_continuation_option_value(
        repeated, current_cal_cost=.06, can_calibrate_later=False,
    ) == pytest.approx(.195)
    assert compute_continuation_option_value(
        repeated, current_cal_cost=.06, spillover=.02,
    ) == pytest.approx(.08)

    safety = RiskAssessment(0., 0., 0., frozenset(), None)
    unsafe = ProspectiveRisk(safety, None, False)
    choices = [
        ExperimentalOption("measure", .5, cost=.2),
        ExperimentalOption("measure_adaptive", .6, cost=.2),
        ExperimentalOption("verify", 1., cost=.2, risk=unsafe),
        ExperimentalOption("resynthesize", 1., cost=.20000000000000004),
    ]
    limits = dict(explore_spent=.1, explore_budget=.3)
    assert select_experimental_option(choices, **limits).chosen_option == "abstain"
    limits["current_decision_need"] = True
    assert select_experimental_option(choices, **limits).chosen_option == "measure_adaptive"
    assert select_experimental_option(choices, risk=unsafe, **limits).chosen_option == "abstain"


def test_adaptive_1_vs_2_read_protocol_reproduces_1_125_threshold():
    voi = float(solve_exact_dp_storage().voi)
    support = (.25, .75)
    utilities = np.eye(2) * (2 * voi)
    for gain in (.8, 1.125, 1.272, 1.608, 1.706, 1.927, -1.608):
        reader = AdaptiveChannelReader(support, gain, utilities, read_cost=.03)
        value = evaluate_adaptive_channel_protocol(reader)
        assert value.early_stop_probability == pytest.approx(abs(gain) / 4, abs=1e-14)
        assert value.expected_cost == pytest.approx(.03 * (2 - abs(gain) / 4), abs=1e-14)
        assert value.current_value == pytest.approx(33 / 640, abs=1e-14)
        assert np.sign(value.net_value) == np.sign(abs(gain) - 1.125)
        for index, share in enumerate(support):
            # The two states overlap at zero offset and separate at the outer ends.
            for offset, count in ((0., 2), (.99 * np.sign(gain) * (2 * index - 1), 1)):
                raw = (offset + gain * share, offset + gain * (1 - share))
                result = reader.read(raw.__getitem__)
                assert result.read_count == count and result.action == index
                assert result.posterior[index] == 1.

    shifted = AdaptiveChannelReader((.2, .3), 2., utilities, offset_bounds=(4., 5.))
    assert evaluate_adaptive_channel_protocol(shifted).early_stop_probability == pytest.approx(.2)
    noisy = AdaptiveChannelReader(support, 1., utilities, sigma=.12)
    residual = 1.3 - np.array(support)
    likelihood = ndtr((residual + 1) / .12) - ndtr((residual - 1) / .12)
    np.testing.assert_allclose(noisy.posterior_after_first(1.3), likelihood / sum(likelihood))
    result = noisy.read((.5, .25).__getitem__)
    # Given the gain, the sum has identical distribution across states. Only
    # the difference, whose variance is twice the raw variance, informs the pair.
    likelihood = np.exp(-(.25 - np.array([-.5, .5]))**2 / (4 * .12**2))
    np.testing.assert_allclose(result.posterior, likelihood / sum(likelihood))
    assert result.read_count == 2 and result.z == .25
    assert 0 < evaluate_adaptive_channel_protocol(noisy).early_stop_probability < 1
    # Perfect information would still pay, but another noisy read cannot.
    very_noisy = AdaptiveChannelReader(support, 1., utilities, sigma=.5)
    first = very_noisy.read((.5,).__getitem__)
    assert first.read_count == 1 and first.remaining_voi < .03 < voi
    uncertain = AdaptiveChannelReader(support, 1., utilities, sigma=.12, gain_variance=.4)
    assert uncertain.remaining_voi(.5) < result.remaining_voi

    reader = AdaptiveChannelReader(support, 1., utilities)
    for raw, budget, fail in (((-.7,), .03, None), ((.25, .75), .06, None),
                              ((.25,), .03, ValueError), ((.25, .75), .06, RuntimeError)):
        engine = Hegel2DHybridEngine(vertical_enabled=True, explore_budget=budget)
        calls = []

        def acquire(index):
            calls.append(index)
            assert engine.credit.explore_spent == .03 * len(calls)
            if fail is RuntimeError and index:
                raise RuntimeError("Sensor failed")
            return raw[index]

        if fail:
            with pytest.raises(fail, match="budget|Sensor failed"):
                engine.run_metered_adaptive_read(reader, _receipt(1), acquire)
        else:
            result = engine.run_metered_adaptive_read(reader, _receipt(1), acquire)
            assert result.read_count == len(raw) and result.action == 0
        assert calls == list(range(len(raw))) and engine.credit.payoff().C == budget
        receipts = engine.trials.independent_trials
        assert len(receipts) == (1 if fail else len(raw))
        assert receipts[0].intervention_history == ('["read_channel",0]',)
        assert {r.experimental_unit_id for r in receipts} == {"trial1"}


def _split_continuation_returns(env):
    """Evaluate a feasible policy that always splits after the initial action."""
    def value(state, action, remaining):
        total = 0
        for shock in env.shocks:
            successor, reward = env.transition(state, action, shock)
            total += reward
            if remaining > 1:
                total += value(successor, 1, remaining - 1)
        return total / len(env.shocks)

    return np.array([[value(state, action, HORIZON) for action in range(3)]
                     for state in env.initial], dtype=float)


def _noisy_utility(env, returns, sigma, n):
    """Integrate the first decision over independent reference and channel noise.

    True gain is one. The mean of n endpoint contrasts has variance 2 sigma²/n.
    Conditional on that estimate the two decision tails have exact Gaussian CDFs.
    """
    nodes, weights = np.polynomial.hermite.hermgauss(41)
    gain = np.maximum(0.1, 1 + 2 * sigma / math.sqrt(n) * nodes)
    z = 2 * np.asarray(env.share_support, dtype=float)[:, None] - 1
    p0 = ndtr((z - 0.5 * gain) / (math.sqrt(2) * sigma))
    p2 = ndtr((-z - 0.5 * gain) / (math.sqrt(2) * sigma))
    probabilities = np.stack((p0, 1 - p0 - p2, p2), axis=1) @ weights / math.sqrt(math.pi)
    return np.sum(probabilities * returns) / len(z)


def test_three_sensor_families_and_magnitude_sensitive_dp():
    cases = (
        (NoisySharedGainInstrument, {}, SensorModelFamily.SHARED_GAIN, 0.5),
        (AdditiveCrossedInstrument, dict(installation_offset=-0.5, eta=0.1),
         SensorModelFamily.ADDITIVE_CROSSED, 0.4),
        (NonlinearDriftingInstrument, dict(eta=0.5), SensorModelFamily.NONLINEAR_DRIFTING, 0.6875),
    )
    for cls, params, family, response in cases:
        sensor = cls(2, seed="reference", **params)
        assert sensor.model_family is family
        sensor.start_episode(0.25)
        offset = sensor.read_reference(0)
        assert sensor.read_channel(0) - offset == pytest.approx(response)
        if family is SensorModelFamily.NONLINEAR_DRIFTING:
            sensor.apply_drift(-1)
            assert sensor.read_channel(0) - offset == pytest.approx(-response / 2)

        for env in (MagnitudeStorageEnv, MagnitudeQueueEnv):
            a, b = (cls(2, seed="paired", sigma=0.12, **params) for _ in range(2))
            left, right = env(a, seed="paired"), env(b, seed="paired")
            for _ in range(3):
                assert left.public_view() == right.public_view()
                assert a.window_open and a.read_count == 0
                first = a.read_channel(0)
                assert first == b.read_channel(0)
                assert first != a.read_channel(0)
                a.read_reference(1)
                assert a.cost == 3 * READ_COST and b.cost == READ_COST
                for action in (0, 1, 2):
                    assert left.step(action) == right.step(action)
                assert not a.window_open
                with pytest.raises(RuntimeError):
                    a.read_reference(0)
                assert left.reset() == right.reset()

    for env, values, exact in (
        (MagnitudeStorageEnv, solve_exact_dp_magnitude_storage(), ExactValues(F(173, 200), F(221, 200))),
        (MagnitudeQueueEnv, solve_exact_dp_magnitude_queue(), ExactValues(F(29, 50), F(161, 200))),
    ):
        assert values == exact and values.voi > 0
        assert tuple(map(float, env.share_support)) == (0.15, 0.35, 0.50, 0.65, 0.85)
        for row, best in zip(env.initial_action_values(), (2, 1, 1, 1, 0)):
            assert row[best] > max(q for a, q in enumerate(row) if a != best)
        returns = _split_continuation_returns(env)
        for sigma in (0.06, 0.12):
            coarse = _noisy_utility(env, returns, sigma, 1)
            refined = _noisy_utility(env, returns, sigma, 16)
            assert float(values.passive) < coarse < refined < float(values.revealed)


def test_hybrid_engine_m2a1_integration_and_v1_parity():
    engine = Hegel2DHybridEngine(vertical_enabled=True, explore_budget=.12)
    graph = engine.calibration_graph
    source, unrelated = _sources()
    first, other = (engine.registry.register(b) for b in (source, unrelated))
    instrument = source.decoder.instrument_id
    sensor = NonlinearDriftingInstrument(-2., eta=.1, seed="drift")
    sensor.start_episode(.25)
    lens = _protocol(instrument, source.decoder.decoder_id, "read_reference", (0, 1))
    options = [ExperimentalOption("calibrate_only", continuation_value=.13, cost=.06)]
    need = dict(future_reusable_need=True)

    def calibrate(version):
        choice = engine.plan_experiment(options, diagnostics=need)
        assert choice.chosen_option == "calibrate_only"
        request = _receipt(version, instrument_id=instrument, protocol_id=lens.lens_id,
                           calibration_version=version)
        y = engine.execute_protocol(lens, request, {"read_reference": sensor.read_reference})
        return CalibrationCellObservation(instrument, "s", y["y"] - y["x"], .01, 1, version,
                                          (request.experimental_unit_id,))

    row = calibrate(1)
    for verdict in (EvidenceVerdict.UNRESOLVED, EvidenceVerdict.REJECTED):
        assert not graph.add_observation(replace(row, verdict=verdict))
    assert not graph.observations and graph.add_observation(row)
    assert not graph.add_observation(replace(row, family_id="copy"))
    assert not graph.add_observation(replace(row, n_trials=2, measurement_unit_ids=("trial1", "fresh")))
    with pytest.raises(ValueError):
        replace(row, n_trials=2, measurement_unit_ids=("trial1", "trial1"))
    assert graph.add_observation(_obs(unrelated.decoder.instrument_id, "q", 3.))
    estimate = engine.bind_calibration(first, "s", model_family=sensor.model_family)
    stable = engine.bind_calibration(other, "q")
    assert estimate.source == "local_only" and estimate.mean == pytest.approx(-2.)
    assert engine.registry.is_eligible(first) and engine.registry.is_eligible(other)
    reader = AdaptiveChannelReader((.25, .75), -2., np.eye(2))
    with pytest.raises(ValueError, match="instrument"):
        engine.run_metered_adaptive_read(reader, _receipt(3), sensor.read_channel, binding_id=first)
    sensor.apply_drift(1.5)
    drifted = calibrate(2)
    assert drifted.slope_estimate == pytest.approx(1.5)
    assert graph.add_observation(drifted)
    assert not engine.registry.is_eligible(first) and engine.registry.is_eligible(other)
    with pytest.raises(ValueError, match="Ineligible"):
        engine.run_metered_adaptive_read(reader, _receipt(3, instrument_id=instrument),
                                         sensor.read_channel, binding_id=first)
    assert graph.posterior(instrument, "s").mean == pytest.approx(1.5)
    assert not graph.add_observation(replace(row, measurement_unit_ids=("old",)))
    engine.blanket.quarantine(graph.instrument_node(instrument, 2), {})
    assert not graph.posterior(instrument, "s").identifiable
    assert not graph.add_observation(replace(drifted, measurement_unit_ids=("alias",)))
    assert graph.posterior(unrelated.decoder.instrument_id, "q") == stable
    assert engine.plan_experiment(options, diagnostics=need).chosen_option == "abstain"
    assert engine.credit.explore_spent == .12 and len(engine.trials.receipts) == 4

    # An aborted edit must preserve the shared dependency graph and the work bill.
    before = graph.verification_ops
    assert not engine.apply_proposal_transaction(
        lambda h: h.calibration_graph.add_observation(_obs("pending", "q", 2)), lambda h: False,
    )
    assert engine.calibration_graph is graph and graph.blanket is engine.blanket
    assert graph.verification_ops > before and not graph.posterior("pending", "q").identifiable
    limited = BipartiteCalibrationGraph(verification_budget=1)
    assert limited.add_observation(row)
    with pytest.raises(RuntimeError, match="verification budget"):
        limited.add_observation(drifted)
    assert limited.verification_ops == 1 and limited.observations == (row,)

    disabled = Hegel2DHybridEngine(explore_budget=1)
    assert disabled.plan_experiment(options, diagnostics=need).chosen_option == "abstain"
    with pytest.raises(ValueError, match="disabled"):
        disabled.run_metered_adaptive_read(
            AdaptiveChannelReader((.25, .75), 1., np.eye(2)), _receipt(3),
            lambda _: pytest.fail("Disabled engine read a physical channel"),
        )
    assert not disabled.credit.events
    assert _legacy_trace("disabled") == _legacy_trace("legacy")
