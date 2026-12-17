"""Deterministic Phase 0 contracts, including a local PyBaMM smoke test when installed."""

import importlib.util
import json
import math
from itertools import combinations
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import ndtr, ndtri

from hegel_machine.hegel_dq import pybamm_preflight as preflight
from hegel_machine.hegel_dq.invariance_probe import (
    compute_cross_ratio_invariant,
    crossed_additivity_interaction,
    optical_malus_duhem_quine_check,
)
from hegel_machine.hegel_dq.measurement_network import (
    ComparisonEdge,
    DualPotentialResult,
    MeasurementNetwork,
    crossover_budget,
    local_schur_diagnostic,
    paired_power_sample_size,
    run_phase0_analytic_controls,
    zero_event_sample_size,
)


def test_potential_lp_vs_160_seeded_graphs_and_label_permutations():
    rng = Random(241217)
    permutations = Random(1729)  # Preserve the exact reference stream.
    max_diff = nonseparable = 0
    for _ in range(160):
        n = rng.randint(3, 7)
        pairs = [(i, j) for i, j in combinations(range(n), 2) if j == i + 1 or rng.random() < 0.4]
        b = np.array([rng.uniform(0.01, 0.5) for _ in pairs])
        edges = tuple(
            ComparisonEdge(str(k), i, j, b[k], rng.uniform(0.2, 2), rng.uniform(0.1, 3))
            for k, (i, j) in enumerate(pairs)
        )
        margin = rng.uniform(0.1, 1.4)
        net = MeasurementNetwork(n, edges)
        answer = net.solve_minimax_budget(0, n - 1, margin, 0.05)
        dual = answer.dual
        r = net.exhaustive_path_separation(0, n - 1, margin)
        max_diff = max(max_diff, abs(dual.r - r))
        assert_allclose(dual.theta[[0, -1]], [margin, 0], atol=1e-12)
        B = net.incidence_matrix()
        s = np.array([e.sigma * math.sqrt(e.cost) for e in edges])
        assert (np.abs(B @ dual.theta) <= b + dual.r * s + 1e-12).all()

        labels = permutations.sample(range(n), n)
        renamed = MeasurementNetwork(
            n,
            tuple(
                ComparisonEdge("renamed", labels[e.v], labels[e.u], e.bias_bound, e.sigma, e.cost)
                for e in permutations.sample(edges, len(edges))
            ),
        )
        other = renamed.solve_minimax_budget(labels[0], labels[-1], margin, 0.05)
        assert math.isclose(answer.budget, other.budget, rel_tol=0, abs_tol=1e-12)
        if r == 0:
            nonseparable += 1
            assert answer.budget == math.inf
            assert dual.error_lower_bound(1e12) == 0.5
            continue
        assert answer.budget == pytest.approx((ndtri(0.05) / r) ** 2, rel=1e-12)
        assert answer.counts @ [e.cost for e in edges] == pytest.approx(answer.budget)
        assert dual.error_lower_bound(answer.budget) == pytest.approx(0.05, abs=1e-12)
        assert net.minimum_resolvable_margin(0, n - 1, answer.budget, 0.05) == pytest.approx(margin)
        fixed = net.check_fixed_counts(answer.counts, 0, n - 1, margin, 0.05)
        assert fixed.feasible
        assert fixed.radius == pytest.approx(margin, abs=1e-11)
        assert_allclose(fixed.flow, answer.flow, atol=1e-11)
        assert_allclose(B.T @ fixed.flow, np.r_[1, np.zeros(n - 2), -1], atol=1e-11)
    assert max_diff < 1e-10
    assert nonseparable == 51


def test_large_graph_polynomial_bound_with_exponentially_many_paths():
    # 2**80 possible choices of comparison. One edge of each pair is dominated.
    net = MeasurementNetwork(
        81,
        tuple(
            ComparisonEdge(str(i), i + 1, i, 0.01, sigma, 4)
            for i in range(80)
            for sigma in (0.5, 1)
        ),
    )
    result = net.solve_minimax_budget(0, 80, 1.6, 0.05)
    assert result.dual.r == pytest.approx(0.01)
    assert result.dual.information_budget(1e4) == pytest.approx(1.0)
    assert result.dual.error_lower_bound(1e4) == pytest.approx(ndtr(-1))
    assert result.path == tuple(range(0, 160, 2))
    assert_allclose(result.counts[::2], result.budget / 320)
    with pytest.raises(ValueError, match="8 nodes"):
        net.exhaustive_path_separation(0, 80, 1.6)


@pytest.mark.parametrize("edges", [(), (ComparisonEdge("floor", 0, 1, 0.75, 1, 1),)])
def test_empty_and_bias_floor_at_margin_are_impossible(edges):
    net = MeasurementNetwork(2, edges)
    result = net.solve_minimax_budget(0, 1, 0.75, 0.05)
    assert result.budget == math.inf
    assert result.dual.r == net.exhaustive_path_separation(0, 1, 0.75) == 0
    assert result.dual.error_lower_bound(math.inf) == 0.5
    assert net.minimum_resolvable_margin(0, 1, 0, 0.05) == math.inf
    assert net.minimum_resolvable_margin(0, 1, math.inf, 0.05) == (0.75 if edges else math.inf)
    assert not net.solve_shared_decisions_general([(0, 1, 0.75)]).feasible


def test_fixed_counts_nonsmooth_optimum_and_unused_edges():
    net = MeasurementNetwork(
        2,
        (
            ComparisonEdge("forward", 0, 1, 0, 1, 1),
            ComparisonEdge("reverse", 1, 0, 0.3, 1, 1),
            ComparisonEdge("unpaid", 0, 1, 0, 0.01, 1),
        ),
    )
    assert_allclose(net.incidence_matrix(), [[1, -1], [-1, 1], [1, -1]])
    alpha = ndtr(-1)
    # Minimize .3*(1-x) + hypot(x,1-x). Both unit paths alone cost more.
    result = net.check_fixed_counts([1, 1, 0], 0, 1, 0.84, alpha)
    assert not result.feasible
    assert result.radius == pytest.approx(0.15 + math.sqrt(0.5 - 0.15**2), abs=1e-12)
    x, y, z = result.flow
    assert 0.5 < x < 1 and y < 0 and z == 0
    assert x - y == pytest.approx(1)
    assert net.check_fixed_counts([1, 1, 0], 0, 1, 0.85, alpha).feasible
    disconnected = net.check_fixed_counts([0, 0, 0], 0, 1, 100, alpha)
    assert disconnected.flow is None and disconnected.radius == math.inf
    assert not disconnected.feasible
    for invalid in ([1, -1, 1], [1, np.nan, 1], [1, 1]):
        with pytest.raises(ValueError):
            net.check_fixed_counts(invalid, 0, 1, 0.84, alpha)


@pytest.mark.parametrize("unit", [1e-15, 1, 1e8])
def test_unit_changes_preserve_decisions_and_costs(unit):
    net = MeasurementNetwork(
        2,
        (
            ComparisonEdge("reference", 0, 1, 0, unit, 1),
            ComparisonEdge("biased", 1, 0, 0.3 * unit, unit, 1),
        ),
    )
    design = net.solve_minimax_budget(0, 1, 2 * unit, 0.05)
    assert design.dual.r == pytest.approx(2)
    assert design.budget == pytest.approx((ndtri(0.05) / 2) ** 2)
    shared = net.solve_shared_decisions_general([(0, 1, 2 * unit)])
    assert shared.budget == pytest.approx(design.budget)
    fixed = net.check_fixed_counts([1, 1], 0, 1, 0.85 * unit, ndtr(-1))
    assert fixed.feasible and fixed.radius / unit == pytest.approx(0.8410137480542628)


def test_integer_solver_respects_near_boundary_and_high_precision_edges():
    net = MeasurementNetwork(2, (ComparisonEdge("test", 0, 1, 0, 1, 1),))
    m = -ndtri(0.05) / math.sqrt(4 + 1e-7)
    assert net.solve_shared_decisions_tree([(0, 1, m)], integer=True).budget == 5
    assert net.solve_shared_decisions_tree([(0, 1, 1e6)], integer=True).budget == 1
    small = net.solve_shared_decisions_tree([(0, 1, 1e6)])
    assert small.budget == pytest.approx((ndtri(0.05) / 1e6) ** 2, rel=1e-10, abs=0)


def test_shared_integer_tree_and_fractional_lower_bound():
    net = MeasurementNetwork(
        5,
        tuple(
            ComparisonEdge(str(v), u, v, 0.01, 0.55, 1) for u, v in [(0, 1), (1, 2), (2, 3), (2, 4)]
        ),
    )
    contrasts = [(0, 3, 0.75), (0, 4, 0.75)]
    separate = sum(
        net.solve_shared_decisions_tree([decision], [0.025], integer=True).budget
        for decision in contrasts
    )
    shared = net.solve_shared_decisions_tree(contrasts, integer=True)
    assert shared.alpha_alloc == (0.025, 0.025)
    assert separate == 42 and shared.budget == 27
    assert round(100 * (1 - shared.budget / separate), 1) == 35.7
    assert np.issubdtype(shared.counts.dtype, np.integer)
    for src, dst, m in contrasts:
        assert net.check_fixed_counts(shared.counts, src, dst, m, 0.025).feasible
        assert net.check_fixed_counts([7, 8, 6, 6], src, dst, m, 0.025).feasible
    # Symmetry reduces the fractional problem to two common and two private
    # counts, with optimal common/private ratio sqrt(2).
    fractional = net.solve_shared_decisions_tree(contrasts)
    exact = 2 * (1 + math.sqrt(2)) ** 2 * (0.55 * ndtri(0.025) / 0.72) ** 2
    assert fractional.budget == pytest.approx(exact, rel=2e-9)
    with pytest.raises(ValueError, match="family"):
        net.solve_shared_decisions_general(contrasts, [0.03, 0.03])


def test_shared_cyclic_design_and_general_node_contrast():
    net = MeasurementNetwork(
        3, tuple(ComparisonEdge(str(i), i, (i + 1) % 3, 0, 1, 1) for i in range(3))
    )
    B = net.incidence_matrix()
    contrasts = [(h, -ndtri(0.05 / 3), 0.05 / 3) for h in B]
    result = net.solve_shared_decisions_general(contrasts)
    assert_allclose(result.counts, 2 / 3, rtol=1e-8)
    assert_allclose(np.array(result.flows) @ B, B, atol=1e-12)
    assert net.solve_shared_decisions_general(contrasts, integer=True).budget == 3
    h = np.array([2, -1, -1])
    general = net.solve_shared_decisions_general([(h, -ndtri(0.05))])
    assert general.budget == pytest.approx(4, rel=2e-9)
    assert_allclose(general.flows[0] @ B, h, atol=1e-10)
    with pytest.raises(ValueError, match="tree"):
        net.solve_shared_decisions_tree(contrasts)


def test_p1_01_tiny_bias_slack_preserves_dual_and_shared_designs():
    d = 2**-46
    net = MeasurementNetwork(2, (ComparisonEdge("tight", 0, 1, 1 - d, d, 1),))
    result = net.solve_minimax_budget(0, 1, 1, 0.05)
    optimum = ndtri(0.05) ** 2
    assert result.dual.r == net.exhaustive_path_separation(0, 1, 1) == 1
    assert_allclose(result.dual.theta, [1, 0], atol=0, rtol=0)
    assert result.budget == pytest.approx(optimum, rel=1e-14)
    assert result.dual.error_lower_bound(optimum) == pytest.approx(0.05, abs=1e-15)
    for solve in (net.solve_shared_decisions_tree, net.solve_shared_decisions_general):
        for integer in (False, True):
            shared = solve([(0, 1, 1)], integer=integer)
            assert shared.feasible
            assert shared.budget == pytest.approx(3 if integer else optimum, rel=1e-12)
            assert net.check_fixed_counts(shared.counts, 0, 1, 1, 0.05).feasible


def test_p1_01_fractional_search_resolves_a_rounded_path_tie():
    d = 2**-46
    better = d * (1 - 2**-10)
    assert 1 - d + better == 1  # At r=1 a float length would stop the search.
    net = MeasurementNetwork(
        2,
        (
            ComparisonEdge("first", 0, 1, 1 - d, d, 1),
            ComparisonEdge("better", 1, 0, 1 - d, better, 1),
        ),
    )
    result = net.solve_minimax_budget(0, 1, 1, 0.05)
    assert result.path == (1,)
    assert result.dual.r == pytest.approx(d / better, rel=1e-15)
    assert net.check_fixed_counts(result.counts, 0, 1, 1, 0.05).feasible


def test_p1_02_radius_just_above_margin_is_infeasible():
    d = 2**-46
    edge = ComparisonEdge("tight", 0, 1, 1 - d, d, 1)
    fixed = MeasurementNetwork(2, (edge,)).check_fixed_counts([1], 0, 1, 1, 0.05)
    assert fixed.radius == edge.bias_bound - ndtri(0.05) * d > 1
    assert ndtr((edge.bias_bound - 1) / edge.sigma) == pytest.approx(0.158655254, abs=1e-9)
    assert not fixed.feasible


@pytest.mark.parametrize("integer", [False, True])
def test_p1_03_tiny_costs_select_cheaper_parallel_edge(integer):
    net = MeasurementNetwork(
        2, tuple(ComparisonEdge(str(i), 0, 1, 0, 1, c) for i, c in enumerate((2e-12, 1e-12)))
    )
    shared = net.solve_shared_decisions_general([(0, 1, 1)], integer=integer)
    expected = 3 if integer else ndtri(0.05) ** 2
    assert shared.feasible
    assert_allclose(shared.counts, [0, expected], rtol=1e-12, atol=0)
    assert shared.budget == pytest.approx(expected * 1e-12, rel=1e-12, abs=0)


@pytest.mark.parametrize("integer", [False, True])
def test_p1_04_global_balance_cannot_hide_component_imbalance(integer):
    net = MeasurementNetwork(
        4, (ComparisonEdge("left", 0, 1, 0, 1, 1), ComparisonEdge("right", 2, 3, 0, 1, 1))
    )
    d = 2**-46
    h = np.array([1, -1 + d, -0.5, 0.5 - d])
    assert math.fsum(h) == 0 and math.fsum(h[:2]) == d
    result = net.solve_shared_decisions_general([(h, 1)], integer=integer)
    assert not result.feasible and result.budget == math.inf and not result.flows

    # Both components may be used when each independently conserves flow.
    balanced = np.array([1, -1, -0.5, 0.5])
    valid = net.solve_shared_decisions_general([(balanced, -ndtri(0.05))], integer=integer)
    assert valid.feasible
    assert valid.budget == pytest.approx(3 if integer else 1.5**2, rel=2e-9)
    assert_allclose(valid.flows[0] @ net.incidence_matrix(), balanced, rtol=0, atol=1e-15)


@pytest.mark.parametrize("unit", [1.0, 1e-170])
def test_general_contrast_and_shared_master_handle_mixed_scales(unit):
    # Two independent measurements with very different signal-to-noise ratios.
    net = MeasurementNetwork(
        3,
        (
            ComparisonEdge("precise", 0, 1, 0, 1e-9 * unit, 1e-12),
            ComparisonEdge("noisy", 0, 2, 0, unit, 1e-12),
            ComparisonEdge("dominated", 0, 2, 0, unit, 2e-12),
        ),
    )
    h = np.array([2, -1, -1])
    general = net.solve_shared_decisions_general([(h, unit)])
    assert general.feasible
    assert_allclose(general.flows[0] @ net.incidence_matrix(), h, rtol=0, atol=1e-15)
    expected = ndtri(0.05) ** 2 * (1 + 1e-9) * np.array([1e-9, 1, 0])
    assert_allclose(general.counts, expected, rtol=1e-14, atol=0)

    decisions = [(0, 1, unit), (0, 2, unit)]
    shared = net.solve_shared_decisions_general(decisions)
    assert shared.feasible
    assert_allclose(shared.counts, ndtri(0.025) ** 2 * np.array([1e-18, 1, 0]), rtol=1e-13)
    for decision in decisions:
        assert net.check_fixed_counts(shared.counts, *decision, 0.025).feasible


def test_p2_02_parallel_edges_spanning_nine_noise_decades():
    sigmas = np.array([1e-9, 1, 1])
    net = MeasurementNetwork(
        2, tuple(ComparisonEdge(str(i), 0, 1, 0, s, 1) for i, s in enumerate(sigmas))
    )
    result = net.solve_minimax_budget(0, 1, 1, 0.05)
    exact = net.exhaustive_path_separation(0, 1, 1)
    assert result.dual.r == pytest.approx(exact, rel=1e-15)
    assert result.dual.r == pytest.approx(1e9, rel=1e-15)
    assert result.path == (0,)
    assert result.budget == pytest.approx((ndtri(0.05) * 1e-9) ** 2, rel=1e-14, abs=0)
    assert (np.abs(net.incidence_matrix() @ result.dual.theta) <= result.dual.r * sigmas).all()


@pytest.mark.parametrize("decisions", [1, 2])
def test_p2_03_integer_design_rounds_up_and_passes_strict_recheck(decisions):
    net = MeasurementNetwork(
        decisions + 1,
        tuple(ComparisonEdge(str(i), 0, i + 1, 0, 1, 1) for i in range(decisions)),
    )
    alpha = 0.05 / decisions
    margin = -ndtri(alpha) / math.sqrt(4.000000000001)
    contrasts = [(0, i + 1, margin) for i in range(decisions)]
    design = net.solve_shared_decisions_tree(contrasts, integer=True)
    assert design.feasible and np.all(design.counts == 5)
    for src, dst, m in contrasts:
        assert net.check_fixed_counts([4] * decisions, src, dst, m, alpha).radius > m
        fixed = net.check_fixed_counts(design.counts, src, dst, m, alpha)
        assert fixed.feasible and fixed.radius <= m


@pytest.mark.parametrize("parallel", [1, 2])
def test_p2_04_fixed_count_noise_does_not_underflow(parallel):
    unit = 1e-170
    net = MeasurementNetwork(
        2, tuple(ComparisonEdge(str(i), 0, 1, 0, unit, 1) for i in range(parallel))
    )
    fixed = net.check_fixed_counts([1] * parallel, 0, 1, unit, 0.05)
    expected = -ndtri(0.05) / math.sqrt(parallel)
    assert fixed.radius / unit == pytest.approx(expected, rel=1e-14, abs=0)
    assert fixed.radius > unit and not fixed.feasible


@pytest.mark.parametrize("r,budget,value", [(1e-163, 1e308, 1e-18), (1e163, 1e-308, 1e18)])
def test_p2_05_information_avoids_intermediate_underflow_and_overflow(r, budget, value):
    dual = DualPotentialResult(r, np.array([1.0, 0.0]))
    assert dual.information_budget(budget) == pytest.approx(value, rel=1e-13, abs=0)


@pytest.mark.parametrize("limit,alpha,expected", [(3 / 8, (5 / 8) ** 5, 6), (0.01, 0.05, 299)])
def test_p2_06_zero_event_bound_is_strict_and_minimal(limit, alpha, expected):
    n = zero_event_sample_size(limit, alpha)
    assert n == expected
    assert (1 - limit) ** n < alpha <= (1 - limit) ** (n - 1)


def test_five_controls_and_reference_arithmetic():
    results = run_phase0_analytic_controls()
    assert len(results) == 5
    switch = results["two_path_crossover"]
    assert round(switch["crossover_budget"], 6) == 11.163009
    assert switch["best_radius"] == switch["crossed_radius"] < 0.75 < switch["direct_radius"]
    assert switch["direct_integer_cost"] == 17
    assert switch["crossed_integer_cost"] == 15
    assert round(100 * switch["direct_error"], 2) == 6.07
    assert round(100 * switch["crossed_error"], 2) == 4.55
    assert crossover_budget(0.03, 1.65, 0.35, 1, 0.05) == switch["crossover_budget"]
    for b, s in [(0.35, 2), (0.01, 1), (0.4, 2)]:
        assert crossover_budget(0.35, 1, b, s, 0.05) is None
    impossible = results["impossible_common_gain"]
    assert impossible["rank"] == 0 and math.isinf(impossible["budget"])
    assert impossible["error_lower_bound"] == 0.5
    gauge = np.array(impossible["gauge_vectors"])[:, 0]
    assert_allclose(gauge * (2 / gauge[0]), [2, -3, 0], atol=1e-12)
    rescue = results["positive_reference_rescue"]
    assert rescue["rank"] == 1 and math.isfinite(rescue["budget"])
    assert 0 < rescue["integer_error"] <= 0.05
    passive = results["identifiable_passive"]
    assert passive["path"] == (0,) and passive["radius"] < switch["crossed_radius"]
    structural = results["model_inadequacy_only"]
    assert min(structural["affine_residual"], structural["one_mode_residual"]) > 0.1
    assert structural["verdict"] == "UNRESOLVED_STRUCTURAL_INADEQUACY"
    assert paired_power_sample_size() == 228
    assert zero_event_sample_size() == 299
    assert 1 - 0.05 ** (1 / 299) < 0.01 < 1 - 0.05 ** (1 / 298)


def test_schur_whitening_and_additive_resistance_gauge():
    G = np.column_stack((np.ones(4), [-2, -1, 0, 3]))
    N = np.ones((4, 1))
    cov = np.diag([1, 4, 9, 16]) + 0.2
    diag = local_schur_diagnostic(G, N, cov)
    W = np.linalg.inv(cov)
    S = G.T @ (W - W @ N @ np.linalg.inv(N.T @ W @ N) @ N.T @ W) @ G
    assert_allclose(diag.schur, S, atol=1e-12)
    assert_allclose(diag.eigenvalues, [0, S[1, 1]], atol=1e-12)
    assert diag.min_nonzero_singular_value == pytest.approx(math.sqrt(S[1, 1]))
    assert diag.rank_deficient and diag.rank == 1 and diag.physical_rank == 2
    assert not diag.physical_rank_deficient and not diag.nuisance_rank_deficient
    assert_allclose(diag.principal_angles, [0], atol=1e-12)
    assert_allclose(diag.schur @ diag.nullspace, 0, atol=1e-12)
    gauge = diag.gauge_vectors[:, 0]
    assert_allclose(gauge / gauge[0], [1, 0, -1], atol=1e-12)


def test_schur_rank_revelation_internal_and_wide_nullspaces():
    G = np.array([[1, 1, 0], [0, 0, 1.0]])
    N = np.array([[1, 2], [0, 0]])
    diag = local_schur_diagnostic(G, N)
    assert diag.physical_rank_deficient and diag.nuisance_rank_deficient
    assert diag.rank == 1 and diag.nullspace.shape == (3, 2)
    assert diag.gauge_vectors.shape == (5, 3)
    assert_allclose(np.column_stack((G, N)) @ diag.gauge_vectors, 0, atol=1e-12)
    assert_allclose(diag.eigenvalues, [0, 0, 1])
    weak = local_schur_diagnostic(np.array([[0], [1e-12]]), N)
    assert weak.rank == 1 and not weak.rank_deficient
    assert weak.min_nonzero_singular_value == pytest.approx(1e-12, abs=1e-20)
    assert_allclose(weak.principal_angles, [np.pi / 2])
    assert weak.gauge_vectors.shape == (3, 1)
    assert_allclose(weak.gauge_vectors[0], 0)
    assert local_schur_diagnostic(G, np.empty((2, 0))).rank == 2


def test_complex_invariance_and_affine_aging_erasure():
    rng = np.random.default_rng(312)
    z = rng.normal(size=(3, 40)) + 1j * rng.normal(size=(3, 40))
    a = rng.uniform(0.1, 10, 40) * np.exp(1j * rng.uniform(-np.pi, np.pi, 40))
    b = rng.normal(size=40) + 1j * rng.normal(size=40)
    true = compute_cross_ratio_invariant(*z)
    measured = compute_cross_ratio_invariant(*(a * z + b))
    aged = compute_cross_ratio_invariant(*(a * (1.25 * z + 0.2j) + b))
    assert true.valid and measured.valid and aged.valid
    assert_allclose(true.value, (z[0] - z[1]) / (z[2] - z[1]), atol=1e-13)
    assert_allclose(measured.value, true.value, rtol=1e-13, atol=1e-13)
    assert_allclose(aged.value, true.value, rtol=1e-13, atol=1e-13)
    real = compute_cross_ratio_invariant(4, 2, 10)
    assert real.valid and real.value == 0.25 and real.sigma is None


def test_ratio_complex_jacobian_against_seeded_monte_carlo():
    z = np.array([1 + 2j, 0.2 - 0.2j, 2 - 1j])
    sigma = np.array([1e-4, 2e-4, 3e-4])
    result = compute_cross_ratio_invariant(*z, *sigma)
    jac = np.array([1, result.value - 1, -result.value]) / (z[2] - z[1])
    assert result.sigma == pytest.approx(np.linalg.norm(jac * sigma), rel=1e-13)
    rng = np.random.default_rng(715)
    x, y = rng.normal(size=(2, 3, 50000))
    noisy = z[:, None] + (x + 1j * y) * sigma[:, None] / math.sqrt(2)
    observed = (noisy[0] - noisy[1]) / (noisy[2] - noisy[1])
    assert np.std(observed) == pytest.approx(result.sigma, rel=0.015)


def test_denominator_guard_is_simultaneous_and_strict():
    for result in (
        compute_cross_ratio_invariant(1, 2, 2 + 1e-12),
        compute_cross_ratio_invariant(1j, 0, 0),
        compute_cross_ratio_invariant([1, 1], [0, 0], [100, 25], sigma2=3, sigma3=4),
    ):
        assert not result.valid and result.reason == "DENOMINATOR_NEAR_ZERO"
        assert result.value is result.sigma is None
    assert compute_cross_ratio_invariant(1, 0, 25.01, sigma2=3, sigma3=4).valid
    with pytest.raises(ValueError):
        compute_cross_ratio_invariant(1, 2, 3, sigma2=-1)


@pytest.mark.parametrize(
    "mean,noise,verdict",
    [
        (0.02, 0.01, "EQUIVALENT_WITHIN_BAND"),
        (0.21, 0.01, "INTERACTION_DETECTED"),
        (0, 1, "INCONCLUSIVE"),
        (0.1, 0.01, "INCONCLUSIVE"),
        (0.15j, 0.01, "INTERACTION_DETECTED"),
    ],
)
def test_matched_additivity_three_way(mean, noise, verdict):
    base = np.arange(8, dtype=float)
    residual = np.tile([-noise, noise], 4)
    result = crossed_additivity_interaction(
        base + 3 + mean + residual, base, base + 2, base - 1, 0.1
    )
    assert result.interaction == pytest.approx(mean, abs=1e-14)
    assert result.standard_error == pytest.approx(noise / math.sqrt(7))
    assert result.verdict == verdict
    assert crossed_additivity_interaction(1, 0, 1, 0, 0.1).verdict == "INCONCLUSIVE"


@pytest.mark.parametrize("delta", [-0.77, -0.2, 0, 0.12, 0.78])
def test_malus_angle_recovered_but_gain_and_intensity_are_confounded(delta):
    angles = np.array([np.pi / 4, -np.pi / 4, 3 * np.pi / 4])
    for gain, intensity in [(0.1, 10), (2, 0.5), (3, 2.5)]:
        y = gain * intensity * np.cos(angles + delta) ** 2 + 0.3
        result = optical_malus_duhem_quine_check(angles, y, dark_offset=0.3)
        assert result.valid and not result.saturated
        assert result.delta == pytest.approx(delta, abs=1e-13)
        assert result.normalized_difference == pytest.approx(math.sin(2 * delta), abs=1e-13)
        assert result.gain_intensity == pytest.approx(gain * intensity)
        assert not result.gain_intensity_identifiable
        assert "lambda*g" in result.gauge_certificate and "I/lambda" in result.gauge_certificate


def test_malus_rejects_saturation_missing_angles_and_invalid_branch():
    angles = [-np.pi / 4, np.pi / 4]
    for readings, kwargs in (
        ([10, 2], {"saturation_level": 10}),
        ([5, 2], {"clipped": [True, False]}),
        ([0, 2], {}),
        (np.array([8, 255], dtype=np.uint8), {}),
    ):
        result = optical_malus_duhem_quine_check(angles, readings, **kwargs)
        assert result.saturated and not result.valid and result.delta is None
    assert not optical_malus_duhem_quine_check([0, 1], [1, 2]).valid
    assert not optical_malus_duhem_quine_check(angles, [1, 2], max_delta=0.1).valid


def test_preflight_cli_and_json_in_memory(monkeypatch):
    parser = preflight.build_parser()
    defaults = parser.parse_args(["--out", "profile.json"])
    assert defaults.parameter_set == "Chen2020"
    assert tuple(defaults.frequencies) == (0.1, 1, 10, 100)
    written = {}

    def capture(path, text, encoding):
        assert encoding == "utf-8"
        written[path] = json.loads(text)

    monkeypatch.setattr(Path, "write_text", capture)
    monkeypatch.setattr(preflight, "run_preflight", lambda **kwargs: kwargs)
    assert (
        preflight.main(
            [
                "--out",
                "profile.json",
                "--parameter-set",
                "OKane2022",
                "--frequencies",
                "0.1",
                "10",
                "--cycles",
                "2",
                "--amplitude",
                "0.02",
                "--single-thread",
            ]
        )
        == 0
    )
    assert written[Path("profile.json")] == {
        "parameter_set": "OKane2022",
        "frequencies": [0.1, 10],
        "cycles": 2,
        "amplitude": 0.02,
        "single_thread": True,
    }


def test_preflight_recovers_td_phase_and_relative_complex_error():
    frequency = 10
    t = np.linspace(0.07, 0.47, 257)
    phase = np.exp(2j * np.pi * frequency * t)
    current = 0.01 * phase.imag
    target = 0.03 - 0.02j
    voltage = 3.7 + 0.001 * t - 0.01 * (target * phase).imag
    assert preflight.sinusoidal_impedance(t, current, voltage, frequency) == pytest.approx(
        target, abs=1e-12
    )
    # Equal magnitudes can mask a large complex discrepancy.
    assert preflight.complex_relative_error([1, 1j], [1, 1]) == pytest.approx(math.sqrt(2))
    with pytest.raises(ValueError):
        preflight.complex_relative_error([1], [0])
    with pytest.raises(ValueError):
        preflight.sinusoidal_impedance(t, np.zeros_like(t), voltage, frequency)
    with pytest.raises(ValueError):
        preflight.run_preflight(frequencies=[0])


def test_preflight_eis_rejects_silent_reset_and_nonzero_current():
    state = SimpleNamespace(all_ys=[np.array([[0.32], [0.56], [1.1]])])
    current = type("Variable", (), {"name": "Current variable [A]"})
    model = SimpleNamespace(y_slices={current: [slice(1, 2)]})
    assigned = []
    model.set_initial_conditions_from = assigned.append
    y0 = np.array([0.32, 0, 0.56, 1.1])
    model.concatenated_initial_conditions = SimpleNamespace(evaluate=lambda t: y0)
    sim = SimpleNamespace(
        built_model=model, solve=lambda f: SimpleNamespace(impedance=[0.04 - 0.01j])
    )
    spectrum, _, mismatch = preflight._eis_sweep(sim, state, [1.0])
    assert assigned == [state] and mismatch == 0
    assert_allclose(spectrum, [0.04 - 0.01j])
    y0[-1] = 1.0
    with pytest.raises(RuntimeError, match="handoff"):
        preflight._eis_sweep(sim, state, [1.0])
    y0[1] = 0.01
    with pytest.raises(RuntimeError, match="current"):
        preflight._eis_sweep(sim, state, [1.0])


@pytest.mark.skipif(importlib.util.find_spec("pybamm") is None, reason="PyBaMM is optional")
def test_installed_pybamm_aged_state_smoke(monkeypatch):
    for name in preflight.THREAD_VARS:
        monkeypatch.setenv(name, "2")
    monkeypatch.setenv("PYBAMM_DISABLE_TELEMETRY", "true")
    report = preflight.run_preflight(frequencies=(1.0,), single_thread=True)
    json.dumps(report, allow_nan=False)
    assert report["parameter_set"] == "Chen2020"
    assert report["pybamm_version"] and report["disclaimer"]
    assert set(report["thread_env"].values()) == {"1"}
    assert report["peak_rss_mb"] > 0
    handoff = report["handoff"]
    assert handoff["aged"]["sei_thickness_m"] > handoff["fresh"]["sei_thickness_m"]
    assert max(handoff["max_abs_scaled_state_error"].values()) < 1e-9
    (sample,) = report["spectra"]
    assert sample["fresh_eis"] != sample["aged_eis"]
    eis, td = complex(*sample["aged_eis"]), complex(*sample["aged_td"])
    assert report["max_relative_complex_error"] == pytest.approx(abs(eis - td) / abs(td))
    assert report["max_relative_complex_error"] < 0.01
