"""Unit tests for the hardened Bi-Level Constructive-Admissibility mathematical core."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import OptimizeResult, linprog
from scipy.special import ndtr

from cad_rsi import solver_bilevel
from cad_rsi.baselines import run_arm
from cad_rsi.data_matrix import _apply_measurement_model, get_info_quality_specs
from cad_rsi.priors_and_experts import build_prior_contracts
from cad_rsi.worlds import get_world

from cad_rsi.solver_bilevel import (
    MetaScheduler,
    SequentialValidityTracker,
    diagnose_conflict,
    estimate_robust_noise_scale,
    select_constrained_point_hypothesis,
    select_joint_mi_experiment,
    solve_inner_variational,
    solve_inner_variational_detailed,
)
from cad_rsi.types import (
    ArmName,
    DataProvenance,
    DiagnosisCause,
    GateMode,
    ObservationPoint,
    PriorContract,
    PriorQuality,
    ProvenanceViolationError,
    ScopeRegion,
    ValidityState,
)


def _make_obs(
    n: int,
    scope_id: str = "omega_0",
    provenance: DataProvenance = DataProvenance.REAL_OBSERVATION,
) -> list[ObservationPoint]:
    return [
        ObservationPoint(
            x=(float(i), 0.1),
            y=0.0,
            scope_id=scope_id,
            provenance=provenance,
            source_tag="unit_test",
        )
        for i in range(n)
    ]


def _make_prior() -> PriorContract:
    return PriorContract(
        prior_id="prior_base",
        world_id="world_test",
        base_mech_id="base_linear",
        target_primitives=("linear",),
        claimed_scopes=("omega_0", "omega_1", "omega_2"),
        constraint_kind="formula_lock",
        tolerance=0.1,
        is_hard_axiom=False,
        formula_name="Linear Law",
        formula_text="y = a * x",
    )


# ---------------------------------------------------------------------------
# 1. Inner Variational Gibbs Solver Tests (P0-7)
# ---------------------------------------------------------------------------


def test_inner_variational_unconstrained_exact_gibbs() -> None:
    losses = np.array([0.2, 1.0, 2.5, 0.5])
    seed = np.array([0.1, 0.3, 0.2, 0.4])
    G = np.array([[0.0, 0.5, 1.0, 0.2]])
    active = np.array([False])
    eps = np.array([0.05])
    beta = 0.7

    q_star, lambdas, feasible = solve_inner_variational(losses, seed, G, active, eps, beta=beta)
    expected = seed * np.exp(-losses / beta)
    expected /= np.sum(expected)

    assert feasible is True
    assert np.allclose(lambdas, 0.0)
    assert np.allclose(q_star, expected, atol=1e-10)


def test_inner_variational_kkt_conditions_and_stiff_boundary() -> None:
    # Standard KKT test
    losses = np.array([0.1, 0.4, 1.2, 2.0, 0.8])
    seed = np.array([0.25, 0.20, 0.15, 0.20, 0.20])
    G = np.array([
        [1.5, 0.8, 0.05, 0.02, 0.4],
        [0.1, 0.2, 0.1, 0.05, 0.15],
    ])
    active = np.array([True, True])
    eps = np.array([0.25, 0.50])
    beta = 0.5

    det = solve_inner_variational_detailed(losses, seed, G, active, eps, beta=beta)
    q_star, lambdas = det["Q_star"], det["lambdas"]
    assert det["status"] == "feasible"
    assert det["feasible"] is True
    assert det["primal_max_violation"] <= 1e-6
    assert det["max_comp_slackness"] <= 1e-4
    assert lambdas[0] > 0.0 and lambdas[1] < 1e-6

    # Codex P0-7 stiff boundary counterexample: G=[[0, 1e-6]], eps=[1e-8], beta=1
    det_stiff = solve_inner_variational_detailed(
        losses=np.array([1.0, 0.0]),
        seed_probs=np.array([0.5, 0.5]),
        violation_matrix=np.array([[0.0, 1e-6]]),
        active_mask=np.array([True]),
        tolerances=np.array([1e-8]),
        beta=1.0,
    )
    assert det_stiff["status"] == "feasible"
    assert det_stiff["feasible"] is True
    assert det_stiff["primal_max_violation"] <= 1e-6
    assert det_stiff["max_comp_slackness"] <= 1e-4
    assert float((np.array([[0.0, 1e-6]]) @ det_stiff["Q_star"])[0]) <= 1e-8 + 1e-10


def test_stiff_dual_failure_runs_and_verifies_slsqp(monkeypatch) -> None:
    optimize = solver_bilevel.minimize
    calls = []

    def fail_dual(*args, method, **kwargs):
        calls.append(method)
        if method == "L-BFGS-B":
            return OptimizeResult(x=np.zeros(1), success=False)
        return optimize(*args, method=method, **kwargs)

    monkeypatch.setattr(solver_bilevel, "minimize", fail_dual)
    args = (np.array([1.0, 0.0]), np.ones(2) / 2, np.array([[0.0, 1e-6]]),
            np.array([True]), np.array([1e-8]))
    result = solve_inner_variational_detailed(*args)
    assert calls == ["L-BFGS-B", "SLSQP"]
    assert result["feasible"] and result["used_primal_fallback"]
    assert float((args[2] @ result["Q_star"])[0]) <= 1e-8 + 1e-9

    # This simplex vertex is feasible but has a feasible entropy descent direction.
    def nonstationary(*args, method, **kwargs):
        if method == "SLSQP":
            return OptimizeResult(x=np.array([1.0, 0.0]), success=True)
        return fail_dual(*args, method=method, **kwargs)

    monkeypatch.setattr(solver_bilevel, "minimize", nonstationary)
    result = solve_inner_variational_detailed(*args)
    assert result["used_primal_fallback"] and not result["feasible"]
    assert result["status"] == "numerical_failure"


def test_lp_numerical_failure_and_point_admissibility(monkeypatch) -> None:
    monkeypatch.setattr(solver_bilevel, "linprog", lambda *a, **kw: OptimizeResult(status=4))
    G = np.array([[1e-6, 0.0]])
    active, eps = np.array([True]), np.array([1e-8])
    result = solve_inner_variational_detailed(np.zeros(2), np.ones(2)/2, G, active, eps)
    assert result["status"] == "numerical_failure" and not result["feasible"]
    assert select_constrained_point_hypothesis(np.array([0.99, 0.01]), G, active, eps) == 1
    # If all violate, minimize maximum excess even when differences are tiny.
    assert select_constrained_point_hypothesis(
        np.array([0.99, 0.01]), np.array([[1e-6 + 1e-10, 1e-6]]), active, eps,
    ) == 1


def test_inner_variational_rejects_any_negative_or_nonfinite_inputs() -> None:
    losses = np.array([0.1, 0.2])
    seed = np.array([0.5, 0.5])
    # Even tiny negative -1e-15 must raise ValueError (ZERO silent clipping!)
    with pytest.raises(ValueError, match="non-negative"):
        solve_inner_variational(losses, seed, np.array([[-1e-15, 0.5]]), np.array([True]), np.array([0.1]))
    with pytest.raises(ValueError, match="finite"):
        solve_inner_variational(losses, seed, np.array([[np.nan, 0.5]]), np.array([True]), np.array([0.1]))
    with pytest.raises(ValueError, match="non-negative"):
        solve_inner_variational(losses, seed, np.array([[0.0, 0.5]]), np.array([True]), np.array([-1e-14]))
    with pytest.raises(ValueError, match="finite"):
        solve_inner_variational(losses, seed, np.array([[0.0, 0.5]]), np.array([True]), np.array([np.inf]))


def test_inner_variational_detects_infeasibility_and_enforces_constrained_point_selection() -> None:
    losses = np.array([0.1, 0.5, 1.0])
    seed = np.array([0.4, 0.3, 0.3])
    G = np.array([[0.5, 0.8, 0.4]])
    det = solve_inner_variational_detailed(losses, seed, G, np.array([True]), np.array([0.1]), beta=0.5)
    assert det["status"] == "infeasible"
    assert det["feasible"] is False
    assert det["lambdas"][0] > 10.0

    # Joint infeasibility
    det_joint = solve_inner_variational_detailed(
        np.array([0.2, 0.3]), np.array([0.5, 0.5]),
        np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([True, True]), np.array([0.2, 0.2]), beta=0.5,
    )
    assert det_joint["status"] == "infeasible"
    assert det_joint["feasible"] is False

    # Mixture argmax violates constraint, but select_constrained_point_hypothesis enforces admissibility!
    q_mix = np.array([0.6, 0.4])
    G_mix = np.array([[0.5, 0.05]])  # hyp 0 violates eps=0.35, mixture mean 0.32 <= 0.35!
    chosen = select_constrained_point_hypothesis(q_mix, G_mix, np.array([True]), np.array([0.35]))
    assert chosen == 1  # Must pick admissible hyp 1, not violating argmax hyp 0!


# ---------------------------------------------------------------------------
# 2. Sequential Validity Tracker (P0-8: Bounded E-Process + Strict Release)
# ---------------------------------------------------------------------------


def test_validity_tracker_blocks_theory_simulation_and_never_releases_unknown() -> None:
    tracker = SequentialValidityTracker(
        ["p1"], ["omega_0", "omega_1"], alpha_total=0.05, require_diagnosis_for_release=True
    )
    sim_obs = _make_obs(4, scope_id="omega_0", provenance=DataProvenance.THEORY_SIMULATION)
    with pytest.raises(ProvenanceViolationError):
        tracker.update_from_residuals("p1", "omega_0", sim_obs, np.ones(4) * 5.0, noise_scale=0.1)
    with pytest.raises(ProvenanceViolationError):
        tracker.update_composite_null_batch("p1", "omega_0", sim_obs, np.ones(4), 0.1)
    with pytest.raises(ValueError, match="scope"):
        tracker.update_composite_null_batch("p1", "omega_0", _make_obs(4, "omega_1"), np.ones(4), 0.1)

    # Shadow price never mutates state or score
    p0 = tracker.get_posterior("p1", "omega_0")
    tracker.record_shadow_price("p1", "omega_0", 1e4)
    assert tracker.get_state("p1", "omega_0") == ValidityState.UNKNOWN
    assert tracker.get_posterior("p1", "omega_0") == p0

    # Below threshold: even after 2 large residuals, state stays UNKNOWN and constraint MUST stay active!
    tracker.update_from_residuals("p1", "omega_0", _make_obs(2, "omega_0"), np.array([1.0, 1.0]), noise_scale=0.1)
    assert tracker.get_state("p1", "omega_0") == ValidityState.UNKNOWN
    assert tracker.has_crossed("p1", "omega_0") is False
    assert tracker.is_active("p1", "omega_0") is True  # NEVER deactivated while UNKNOWN!
    assert tracker.confirm_release("p1", "omega_0") is False

    # After 4 more large residuals, crosses threshold -> confirm_release succeeds -> INAPPLICABLE
    tracker.update_from_residuals("p1", "omega_0", _make_obs(4, "omega_0"), np.ones(4) * 1.0, noise_scale=0.1)
    assert tracker.has_crossed("p1", "omega_0") is True
    # Still active until Stage-2 diagnosis calls confirm_release!
    assert tracker.is_active("p1", "omega_0") is True
    assert tracker.confirm_release("p1", "omega_0") is True
    assert tracker.get_state("p1", "omega_0") == ValidityState.INAPPLICABLE
    assert tracker.is_active("p1", "omega_0") is False


def test_validity_tracker_heavy_tail_outlier_null_control_and_fast_h1() -> None:
    rng = np.random.default_rng(2026)
    alpha_total = 0.05
    n_trials = 200
    false_rejections = 0

    for _ in range(n_trials):
        tracker = SequentialValidityTracker(
            ["p1", "p2"], ["omega_0", "omega_1", "omega_2"],
            alpha_total=alpha_total,
            require_diagnosis_for_release=False,
        )
        any_false = False
        for pid in ("p1", "p2"):
            for sid in ("omega_0", "omega_1", "omega_2"):
                # Heavy-tailed null: N(0, 0.2^2) PLUS 10% extreme 10-sigma outliers (LH/LL stress!)
                res = rng.normal(0.0, 0.2, size=12)
                out_mask = rng.random(12) < 0.10
                res[out_mask] += rng.choice([-2.0, 2.0], size=int(np.sum(out_mask)))
                # Empirical MAD scale estimated from prior batch
                emp_scale = estimate_robust_noise_scale(rng.normal(0.0, 0.2, size=12))
                st = tracker.update_from_residuals(pid, sid, _make_obs(12, sid), res, noise_scale=emp_scale)
                if st == ValidityState.INAPPLICABLE:
                    any_false = True
        if any_false:
            false_rejections += 1

    # Family-wise error rate must stay strictly controlled even under 10% heavy outliers!
    assert false_rejections / n_trials <= alpha_total + 0.02

    # Under H_1 (persistent 5-sigma bias), detects rapidly in <= 5 out-of-sample observations
    tracker_h1 = SequentialValidityTracker(
        ["p1", "p2"], ["omega_0", "omega_1", "omega_2"],
        alpha_total=alpha_total,
        require_diagnosis_for_release=False,
    )
    st1 = tracker_h1.update_from_residuals(
        "p1", "omega_1", _make_obs(5, "omega_1"), rng.normal(1.2, 0.15, size=5), noise_scale=0.2
    )
    assert st1 == ValidityState.INAPPLICABLE


@pytest.mark.parametrize("condition", ["LH", "LL", "envelope"])
def test_outdated_world_a_conditional_e_factor_under_biased_contamination(condition) -> None:
    world = get_world("world_a_dynamics")
    gate, quality = GateMode.STANDARD, PriorQuality.OUTDATED
    prior = build_prior_contracts(world, quality, gate)[0]
    tile = world.scopes[0]
    mechs, params, valid = world.ground_truth_spec(quality, gate)
    assert tile.scope_id in valid and prior.tolerance == 0.20
    x = np.mean(tile.bounds, axis=1)
    true_y = world.eval_ground_truth(x.reshape(1, -1), [tile.scope_id], quality, gate)[0]
    frozen_y = world.eval_mechanism(mechs[tile.scope_id], params[tile.scope_id], x.reshape(1, -1))[0]
    obs = [ObservationPoint(tuple(x), true_y, tile.scope_id, DataProvenance.REAL_OBSERVATION)]
    specs = get_info_quality_specs()
    spec = (replace(specs["LL"], measurement_bias=0.30, outlier_rate=0.18)
            if condition == "envelope" else specs[condition])

    # Integrate the shipped Gaussian plus signed, uniform [2.5,4.5] outliers.
    # Every node starts from the same filtration with the MAD at its .05 floor.
    normal_nodes, normal_w = np.polynomial.hermite.hermgauss(64)
    uniform_nodes, uniform_w = np.polynomial.legendre.leggauss(8)
    contaminations = [(0.0, 1.0 - spec.outlier_rate)]
    for sign in (-1, 1):
        for node, weight in zip(uniform_nodes, uniform_w):
            shift = sign * (3.5 + node) * max(abs(true_y), 1.0)
            contaminations.append((shift, spec.outlier_rate * weight / 4.0))
    expected_factor = 0.0
    for node, weight in zip(normal_nodes, normal_w):
        clean = true_y - frozen_y + spec.measurement_bias + math.sqrt(2) * spec.noise_std * node
        for shift, prob in contaminations:
            tracker = SequentialValidityTracker([prior.prior_id], [tile.scope_id])
            tracker.update_from_residuals(
                prior.prior_id, tile.scope_id, obs, np.array([clean + shift]), 0.05, prior.tolerance,
            )
            factor = math.exp(tracker.get_log_e_reject(prior.prior_id, tile.scope_id))
            expected_factor += prob * weight * factor / math.sqrt(math.pi)
    assert expected_factor <= 1.0

    tracker = SequentialValidityTracker([prior.prior_id], [tile.scope_id])
    tracker.update_from_residuals(
        prior.prior_id, tile.scope_id, obs * 5, np.full(5, 1.2), 0.05, prior.tolerance,
    )
    assert tracker.has_crossed(prior.prior_id, tile.scope_id)


@pytest.mark.parametrize("condition", ["LH", "LL"])
def test_world_c_live_composite_batch_conditional_null_mean(condition, monkeypatch) -> None:
    world = get_world("world_c_growth")
    quality, gate = PriorQuality.OUTDATED, GateMode.STANDARD
    prior = build_prior_contracts(world, quality, gate)[0]
    spec = get_info_quality_specs()[condition]
    original = SequentialValidityTracker.update_composite_null_batch
    valid_batches = []
    seen = set()

    def observe(self, prior_id, scope_id, real_obs_batch, min_null_residuals,
                noise_scale, tolerance=0.0, alt_residuals=None, frozen_betting_params=None):
        assert all(p.scope_id == scope_id for p in real_obs_batch)
        assert not seen.intersection(map(id, real_obs_batch))
        seen.update(map(id, real_obs_batch))
        bp = (
            frozen_betting_params
            if frozen_betting_params is not None
            else self.batch_betting_parameters(prior_id, scope_id, noise_scale, tolerance)
        )
        before = self.get_log_e_reject(prior_id, scope_id)
        state = original(self, prior_id, scope_id, real_obs_batch, min_null_residuals,
                         noise_scale, tolerance, alt_residuals, frozen_betting_params=frozen_betting_params)
        if scope_id == "omega_0":
            valid_batches.append((real_obs_batch[:], np.array(min_null_residuals), bp,
                                  self.get_log_e_reject(prior_id, scope_id) - before))
        return state

    monkeypatch.setattr(SequentialValidityTracker, "update_composite_null_batch", observe)
    result = run_arm(world, ArmName.F_FULL_BIDIRECTIONAL, quality, gate, spec, seed=0, max_obs_budget=48, max_candidate_evals=100)
    assert world.fit_call_count == result.budget["used_evals"]
    assert valid_batches, "The live run must exercise the formerly miscalibrated valid scope."

    rng = np.random.default_rng(731)
    probe = get_world(world.world_id)
    for points, observed_residuals, bp, log_factor in valid_batches:
        X = np.array([pt.x for pt in points])
        y = np.array([pt.y for pt in points])
        truth = probe.eval_ground_truth(X, ["omega_0"] * len(points), quality, gate)
        center, start, width, null_mean, lam = bp
        ramp = (center, start, width)

        def score(residuals):
            return np.clip((abs(residuals - center) - start) / width, 0.0, 1.0)

        log_den = len(points) * math.log1p(null_mean * math.expm1(lam))
        assert log_factor == pytest.approx(lam * sum(score(observed_residuals)) - log_den)
        assert sum(score(observed_residuals)) <= sum(score(y - truth)) + 1e-12

        # Hold the actual live batch calibration and query locations fixed.
        # Draw fresh responses under the shipped noise, bias and contamination
        # law and refit the composite null separately for every replicate.
        factors = []
        for _ in range(512):
            y_new = np.array([_apply_measurement_model(t, spec, rng)[0] for t in truth])
            theta, _, _ = probe.fit_mechanism(prior.base_mech_id, X, y_new, null_ramp=ramp)
            minimum = sum(score(y_new - probe.eval_mechanism(prior.base_mech_id, theta, X)))
            assert minimum <= sum(score(y_new - truth)) + 1e-12
            factors.append(math.exp(lam * minimum - log_den))
        assert np.mean(factors) < 1.0

        # Independent deterministic bound: integrate the true-parameter
        # numerator against the clean Gaussian; an arbitrary outlier can
        # contribute at most exp(lambda). The batch infimum is no larger.
        def integrand(u):
            threshold = start + width * u
            bias = spec.measurement_bias - center
            tail = (ndtr((bias - threshold) / spec.noise_std)
                    + ndtr((-bias - threshold) / spec.noise_std))
            return lam * math.exp(lam * u) * tail

        integral, error = quad(integrand, 0.0, 1.0)
        clean_mgf = 1.0 + integral + error
        upper = (1 - spec.outlier_rate) * clean_mgf + spec.outlier_rate * math.exp(lam)
        assert upper ** len(points) * math.exp(-log_den) < 1.0


@pytest.mark.parametrize("condition", ["LH", "LL", "envelope"])
@pytest.mark.parametrize("batch_size", [3, 4])
def test_predictable_betting_composite_null_envelope_m3_and_m4(condition: str, batch_size: int) -> None:
    """Verify E[E_B(lambda_b) | F_{b-1}] < 1.0 via BOTH 512-rep MC and exact quad
    across LH, LL, and worst-case composite-null envelope for BOTH m=3 and m=4."""
    world = get_world("world_c_growth")
    quality, gate = PriorQuality.OUTDATED, GateMode.STANDARD
    prior = build_prior_contracts(world, quality, gate)[0]
    specs = get_info_quality_specs()
    spec = (
        replace(specs["LL"], measurement_bias=0.30, noise_std=0.30, outlier_rate=0.18)
        if condition == "envelope"
        else specs[condition]
    )
    tracker = SequentialValidityTracker([prior.prior_id], prior.claimed_scopes)
    # Seed F_{b-1} history with high past diagnostic scores so lambda_b moves up toward upper cap!
    tracker.record_pre_batch_diagnostic_score(prior.prior_id, "omega_0", 0.90)
    tracker.record_pre_batch_diagnostic_score(prior.prior_id, "omega_0", 0.85)

    bp = tracker.batch_betting_parameters(prior.prior_id, "omega_0", 0.12, prior.tolerance)
    center, start, width, null_mean, lam = bp
    ramp = (center, start, width)
    assert 1.4 <= lam <= 3.2

    tile = world.scopes[0]
    rng = np.random.default_rng(1000 + batch_size * 17 + len(condition))
    X = world.sample_points_in_scope(tile.scope_id, batch_size, rng)
    truth = world.eval_ground_truth(X, [tile.scope_id] * batch_size, quality, gate)
    log_den = batch_size * math.log1p(null_mean * math.expm1(lam))

    def score(residuals: np.ndarray) -> np.ndarray:
        return np.clip((np.abs(residuals - center) - start) / width, 0.0, 1.0)

    # 1. Exact deterministic quad bound
    def integrand(u: float) -> float:
        threshold = start + width * u
        bias = spec.measurement_bias - center
        tail = ndtr((bias - threshold) / spec.noise_std) + ndtr((-bias - threshold) / spec.noise_std)
        return lam * math.exp(lam * u) * tail

    integral, error = quad(integrand, 0.0, 1.0)
    clean_mgf = 1.0 + integral + error
    upper = (1.0 - spec.outlier_rate) * clean_mgf + spec.outlier_rate * math.exp(lam)
    assert upper ** batch_size * math.exp(-log_den) < 1.0

    # 2. 512-replicate Monte Carlo conditional expectation under refit composite null
    factors = []
    for _ in range(512):
        y_new = np.array([_apply_measurement_model(t, spec, rng)[0] for t in truth])
        theta, _, _ = world.fit_mechanism(prior.base_mech_id, X, y_new, null_ramp=ramp)
        minimum = float(score(y_new - world.eval_mechanism(prior.base_mech_id, theta, X)).sum())
        factors.append(math.exp(lam * minimum - log_den))
    assert float(np.mean(factors)) < 1.0

    # 3. Verify rapid rejection on strongly invalid scope omega_2 in <= 2 batches of size m
    X_inv = np.column_stack((np.full(batch_size, 1.44), np.arange(batch_size, dtype=float)))
    sig_inv = world.eval_mechanism("c_power_harvest", (4.0, 0.65, 3.0, 2.5), X_inv)
    for _ in range(2):
        y_inv = np.array([_apply_measurement_model(t, specs["LH"], rng)[0] for t in sig_inv])
        pts_inv = [
            ObservationPoint(tuple(row), float(yy), "omega_2", DataProvenance.REAL_OBSERVATION)
            for row, yy in zip(X_inv, y_inv)
        ]
        bp_inv = tracker.batch_betting_parameters(prior.prior_id, "omega_2", 0.12, prior.tolerance)
        theta_inv, _, _ = world.fit_mechanism(prior.base_mech_id, X_inv, y_inv, null_ramp=bp_inv[:3])
        res_inv = y_inv - world.eval_mechanism(prior.base_mech_id, theta_inv, X_inv)
        tracker.update_composite_null_batch(
            prior.prior_id, "omega_2", pts_inv, res_inv, 0.12, prior.tolerance, frozen_betting_params=bp_inv
        )
        if tracker.has_crossed(prior.prior_id, "omega_2"):
            break
    assert tracker.has_crossed(prior.prior_id, "omega_2")


def test_composite_batch_power_on_identifiable_growth_alternatives() -> None:
    world = get_world("world_c_growth")
    prior = build_prior_contracts(world, PriorQuality.OUTDATED, GateMode.STANDARD)[0]
    tracker = SequentialValidityTracker([prior.prior_id], prior.claimed_scopes)
    info = get_info_quality_specs()["LH"]
    rng = np.random.default_rng(1234)
    # Use stronger signals within the shipped invalid mechanism families.
    # The OUTDATED evaluator's tile label alone does not imply detectability.
    for scope, mech, params, x in [
        ("omega_1", "c_allee_logistic", (16.0, 1.2, 0.08), 0.27),
        ("omega_2", "c_power_harvest", (4.0, 0.65, 3.0, 2.5), 1.44),
    ]:
        X = np.column_stack((np.full(4, x), np.arange(4)))
        signal = world.eval_mechanism(mech, params, X)
        for _ in range(3):
            y = np.array([_apply_measurement_model(t, info, rng)[0] for t in signal])
            points = [ObservationPoint(tuple(row), yy, scope, DataProvenance.REAL_OBSERVATION)
                      for row, yy in zip(X, y)]
            ramp = tracker.batch_ramp_parameters(prior.prior_id, scope, 0.05, prior.tolerance)
            theta, _, _ = world.fit_mechanism(prior.base_mech_id, X, y, null_ramp=ramp)
            residual = y - world.eval_mechanism(prior.base_mech_id, theta, X)
            tracker.update_composite_null_batch(prior.prior_id, scope, points, residual,
                                                0.05, prior.tolerance)
            if tracker.has_crossed(prior.prior_id, scope):
                break
        assert tracker.has_crossed(prior.prior_id, scope)
        assert tracker.get_log_e_reject(prior.prior_id, scope) >= math.log(1 / tracker.alpha_kj)


@pytest.mark.parametrize("mech", ["b_ideal_gas", "b_wrong_linear_v"])
def test_composite_batch_infimum_matches_independent_linear_programs(mech) -> None:
    world = get_world("world_b_eos")
    X = np.column_stack((np.ones(5), np.arange(1.0, 6.0)))
    y = np.array([2.41, 3.57, 3.80, 5.67, 41.50])
    center, start, width = 0.17, 0.21, 0.90
    bounds = world.get_mechanism_spec(mech, GateMode.STANDARD).param_bounds
    design = np.column_stack([world.eval_mechanism(mech, p, X) for p in np.eye(len(bounds))])

    # Paying 1 for a saturated observation removes its uncapped hinge loss.
    # For each possible saturation set the remaining objective is an LP in
    # theta and the nonnegative hinge slacks. This does not use ramp vertices.
    n = len(y)
    inequalities = np.block([[design, -np.eye(n)], [-design, -np.eye(n)]])
    limits = np.r_[y - center + start, center - y + start]
    expected = float(n)
    for mask in range(1 << n):
        keep = np.array([not mask & (1 << i) for i in range(n)])
        objective = np.r_[np.zeros(len(bounds)), keep / width]
        lp = linprog(objective, A_ub=inequalities, b_ub=limits,
                     bounds=[*bounds, *([(0.0, None)] * n)])
        assert lp.success
        expected = min(expected, mask.bit_count() + lp.fun)

    def cost(theta):
        residual = y - center - world.eval_mechanism(mech, theta, X)
        return np.clip((abs(residual) - start) / width, 0, 1).sum()

    theta_fit, _, _ = world.fit_mechanism(mech, X, y - center)
    theta_ramp, _, _ = world.fit_mechanism(mech, X, y, null_ramp=(center, start, width))
    assert cost(theta_fit) > expected + 0.1
    assert cost(theta_ramp) == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Three-Stage Conflict Diagnosis Tests (P0-9)
# ---------------------------------------------------------------------------


def test_diagnose_conflict_conjunction_observable_checks_and_pair_specific_release() -> None:
    prior = _make_prior()
    obs_5 = _make_obs(5, scope_id="omega_1")
    alpha_kj = 0.01
    high_log_e = math.log(1.0 / alpha_kj) + 2.0

    # Stage-1 conjunction: high residual WITHOUT elevated shadow_price must NOT trigger Stage 1!
    d_no_lam = diagnose_conflict(
        prior, "omega_1", shadow_price=0.0, real_obs_in_scope=obs_5,
        residuals_in_scope=np.ones(5) * 2.0, noise_scale=0.2,
        scope_residuals_map={"omega_0": np.zeros(5), "omega_1": np.ones(5) * 2.0},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
    )
    assert d_no_lam["stage1_tension_alarm"] is False
    assert d_no_lam["stage3_authorize_aufhebung"] is False

    # Observable implementation error blocks Aufhebung
    d_impl = diagnose_conflict(
        prior, "omega_1", 5.0, obs_5, np.ones(5) * 2.0, 0.2,
        {"omega_0": np.zeros(5), "omega_1": np.ones(5) * 2.0},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
        implementation_check_ok=False,
    )
    assert d_impl["stage2_cause"] == DiagnosisCause.IMPLEMENTATION_ERROR.value
    assert d_impl["stage3_authorize_aufhebung"] is False

    # Observable role mapping error via mapping_perm_gain (NEVER prior.mapping_corrupted!)
    d_role = diagnose_conflict(
        prior, "omega_1", 5.0, obs_5, np.ones(5) * 2.0, 0.2,
        {"omega_0": np.zeros(5), "omega_1": np.ones(5) * 2.0},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
        mapping_perm_gain=0.65,
    )
    assert d_role["stage2_cause"] == DiagnosisCause.ROLE_MAPPING_ERROR.value
    assert d_role["stage3_authorize_aufhebung"] is False

    # Outlier contamination -> MEASUREMENT_BIAS
    outlier_res = np.array([0.05, -0.04, 0.06, -0.02, 5.0])
    d_bias = diagnose_conflict(
        prior, "omega_1", 3.0, obs_5, outlier_res, 0.2,
        {"omega_0": np.zeros(5), "omega_1": outlier_res},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
    )
    assert d_bias["stage2_cause"] == DiagnosisCause.MEASUREMENT_BIAS.value
    assert d_bias["stage3_authorize_aufhebung"] is False

    # Scope exceeded: authorizes ONLY tested tile omega_1, NEVER untested omega_2!
    d_scope = diagnose_conflict(
        prior, "omega_1", 5.0, obs_5, np.array([1.2, 2.0, 0.9, 2.5, 1.8]), 0.2,
        {
            "omega_0": np.array([0.05, -0.08, 0.04, 0.02]),
            "omega_1": np.array([1.2, 2.0, 0.9, 2.5, 1.8]),
            "omega_2": np.array([3.0, 4.0, 2.5]),  # High residual but NOT the tested tile!
        },
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
    )
    assert d_scope["stage2_cause"] == DiagnosisCause.SCOPE_EXCEEDED.value
    assert d_scope["stage3_authorize_aufhebung"] is True
    assert d_scope["omega_out"] == ["omega_1"]  # Strictly pair-specific!
    assert "omega_2" not in d_scope["omega_out"]
    assert "omega_0" in d_scope["omega_in"]


# ---------------------------------------------------------------------------
# 4. Error-Controlled MI Quadrature & Multi-Config Selection Tests (P0-10 & P1-2)
# ---------------------------------------------------------------------------


def test_select_joint_mi_extreme_scale_quadrature_and_safety() -> None:
    # Codex P1-2 stress case: 1 mechanism, equal z weights, stds 1 and 100 -> true MI ~ 0.641 nats!
    safe_s = ScopeRegion("omega_0", "w", "safe", ("x",), ((0.0, 1.0),), exp_cost=1.0, is_safe=True)
    res_stress = select_joint_mi_experiment(
        candidate_points=[(np.array([0.5]), safe_s)],
        predict_means_fn=lambda x, sid: np.array([0.0]),
        z_configs_by_scope={
            "omega_0": [
                (0.5, np.array([1.0]), 1.0),
                (0.5, np.array([1.0]), 100.0),
            ]
        },
        noise_std=1.0,
    )
    assert abs(res_stress["ig_total"] - 0.641) < 0.01
    assert abs(res_stress["ig_z"] - 0.641) < 0.01
    assert res_stress["ig_total"] >= res_stress["ig_z"] - 1e-9

    # Safety & eta0 all-off Q_explore floor check
    safe_cheap = ScopeRegion("omega_0", "w", "safe cheap", ("x",), ((0.0, 1.0),), exp_cost=1.0, is_safe=True)
    unsafe_huge = ScopeRegion("omega_2", "w", "unsafe", ("x",), ((2.0, 3.0),), exp_cost=0.1, is_safe=False)
    res_safe = select_joint_mi_experiment(
        candidate_points=[(np.array([0.5]), safe_cheap), (np.array([2.5]), unsafe_huge)],
        predict_means_fn=lambda x, sid: np.array([0.0, 100.0]) if sid == "omega_2" else np.array([0.5, 2.5]),
        q_constrained=np.array([0.9, 0.1]),
        q_unconstrained=np.array([0.1, 0.9]),
        scope_z_prob={"omega_0": 0.6},
        noise_std=0.2,
        alt_model_spread=0.1,
        q_explore=np.array([0.5, 0.5]),
        eta0_floor=0.1,
    )
    assert res_safe["scope_id"] == "omega_0"
    assert res_safe["ig_total"] >= max(res_safe["ig_M"], res_safe["ig_z"]) - 1e-9


def test_mi_invariant_under_rescaling_and_bounded_by_discrete_entropy() -> None:
    scope = ScopeRegion("s", "w", "", ("x",), ((0.0, 1.0),))
    values = []
    for scale in (1.0, 1e-12, 1e12):
        result = select_joint_mi_experiment(
            [(np.zeros(1), scope)], lambda x, sid: np.zeros(1),
            z_configs_by_scope={"s": [(0.5, np.ones(1), scale), (0.5, np.ones(1), scale * 1000)]},
        )
        assert 0.0 <= result["ig_total"] <= math.log(2.0)
        assert result["ig_z"] == pytest.approx(0.68457, abs=1e-4)
        assert result["ig_M"] == pytest.approx(0.0, abs=1e-8)
        values.append(result["ig_total"])
    assert max(values) - min(values) < 1e-10


@pytest.mark.parametrize("distance", [6.09e9, 1e10])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_mi_separated_modes_at_all_scales(distance, scale, monkeypatch) -> None:
    def unexpected_quadrature(*args, **kwargs):
        pytest.fail("Separated singleton components should use their closed-form entropies.")

    monkeypatch.setattr(solver_bilevel, "_eval_gmm_pdf_and_logpdf", unexpected_quadrature)
    scope = ScopeRegion("s", "w", "", ("x",), ((0.0, 1.0),))
    result = select_joint_mi_experiment(
        [(np.zeros(1), scope)], lambda x, sid: np.array([distance * scale, 0.0]),
        z_configs_by_scope={"s": [(1.0, np.array([0.5, 0.5]), scale)]},
    )
    assert result["ig_total"] == pytest.approx(math.log(2.0), abs=1e-6)
    assert result["ig_M"] == pytest.approx(math.log(2.0), abs=1e-6)


def test_entropy_locally_integrates_connected_clusters() -> None:
    entropy = solver_bilevel._gaussian_mixture_entropy_1d
    means = np.array([0.0, 50.0, 55.0])
    stds = np.array([1.0, 1.0, 10.0])
    # The broad third component connects both narrow components.
    weights = np.array([0.2, 0.3, 0.5])
    def density_entropy(x):
        scaled = (x - means) / stds
        density = weights @ (np.exp(-0.5 * scaled**2) / stds) / math.sqrt(2 * math.pi)
        return -density * math.log(density)

    within, _ = quad(density_entropy, -120, 215, points=means)
    masses = np.array([0.7, 0.3])
    actual = entropy(np.r_[masses[0] * weights, masses[1] * weights],
                     np.r_[means, means + 1e10], np.tile(stds, 2))
    assert actual == pytest.approx(within - masses @ np.log(masses), abs=1e-8)


def test_mi_quadrature_rejects_unverified_adaptive_error(monkeypatch) -> None:
    monkeypatch.setattr(solver_bilevel, "_GL_W", np.zeros_like(solver_bilevel._GL_W))
    monkeypatch.setattr(solver_bilevel, "quad", lambda *args, **kwargs: (1.0, 0.1))
    with pytest.raises(ArithmeticError, match="error bound"):
        solver_bilevel._gaussian_mixture_entropy_1d(np.ones(2), np.zeros(2), np.array([1.0, 1000.0]))


def test_diagnose_conflict_role_mapping_rms_guard() -> None:
    """Bug 2b: swapping features that reduces a 100-sigma wrong prior from RMS 95 to 60
    MUST NOT falsely block refutation as ROLE_MAPPING_ERROR!"""
    prior = _make_prior()
    obs_5 = _make_obs(5, scope_id="omega_1")
    alpha_kj = 0.01
    high_log_e = math.log(1.0 / alpha_kj) + 2.0

    # Large perm_gain (0.37) BUT permuted RMS is still huge (60.0 >> 2.2 * sigma_eff) -> NOT role mapping error!
    d_wrong_prior = diagnose_conflict(
        prior, "omega_1", 5.0, obs_5, np.array([95.0, 88.0, 102.0, 91.0, 99.0]), 0.2,
        {"omega_0": np.array([0.05, -0.05, 0.04]), "omega_1": np.array([95.0, 88.0, 102.0, 91.0, 99.0])},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
        mapping_perm_gain=0.37, mapping_perm_rms=60.0,
    )
    assert d_wrong_prior["stage2_cause"] == DiagnosisCause.SCOPE_EXCEEDED.value
    assert d_wrong_prior["stage3_authorize_aufhebung"] is True

    # True role mapping error: perm_gain >= 0.35 AND permuted predictor actually explains data (rms <= 2.2 * sigma_eff)!
    d_true_role = diagnose_conflict(
        prior, "omega_1", 5.0, obs_5, np.array([3.0, 2.5, 4.0, 3.2, 2.8]), 0.2,
        {"omega_0": np.array([0.05, -0.05, 0.04]), "omega_1": np.array([3.0, 2.5, 4.0, 3.2, 2.8])},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
        mapping_perm_gain=0.92, mapping_perm_rms=0.25,
    )
    assert d_true_role["stage2_cause"] == DiagnosisCause.ROLE_MAPPING_ERROR.value
    assert d_true_role["stage3_authorize_aufhebung"] is False


def test_meta_scheduler_all_four_actions() -> None:
    sched = MetaScheduler(delta=0.05, min_gain=1e-3)
    assert sched.decide(0, s_up=0.20, s_down=0.05, s_both=0.18) == "construct"
    assert sched.decide(1, s_up=0.04, s_down=0.25, s_both=0.22) == "exclude"
    assert sched.decide(2, s_up=0.15, s_down=0.14, s_both=0.30) == "bidirectional"
    assert sched.decide(3, s_up=0.10, s_down=0.11, s_both=0.12) == "abstain"
    assert len(sched.trace) == 4


def test_online_prequential_meta_scheduler_routing() -> None:
    sched = MetaScheduler(delta=0.05, min_gain=1e-4, lambda_cost=0.02)
    # Contested scope forces focused exclusion
    assert sched.decide_online(1, has_contested_scope=True, all_scopes_covered=True, can_construct=True) == "exclude"
    # When unconstrained consistently beats constrained prequentially -> data_fallback
    for _ in range(4):
        sched.record_prequential(ll_con=-3.0, ll_all_off=-0.5, ll_grammar=-1.0, ll_prev=-3.0, cost=1.0)
    assert sched.decide_online(2, has_contested_scope=False, all_scopes_covered=True, can_construct=False) == "data_fallback"

    # Codex P1-B regression: alternating frozen predictors must NOT produce hindsight S_both > 0
    # or trigger bidirectional when can_construct=False!
    sched_alt = MetaScheduler(delta=0.05, min_gain=1e-4, lambda_cost=0.02)
    for i in range(6):
        if i % 2 == 0:
            sched_alt.record_prequential(ll_con=-0.5, ll_all_off=-2.0, ll_grammar=-5.0, ll_prev=-1.0, cost=1.0)
        else:
            sched_alt.record_prequential(ll_con=-5.0, ll_all_off=-2.0, ll_grammar=-0.5, ll_prev=-1.0, cost=1.0)
    act_alt = sched_alt.decide_online(7, has_contested_scope=False, all_scopes_covered=True, can_construct=False)
    assert act_alt != "bidirectional"
    assert sched_alt.trace[-1]["S_both"] < 0.0

    # Codex P1-C regression: high-variance [-10, 12] in another scope must NOT pass cross-scope constant bias guard
    prior = _make_prior()
    obs5 = _make_obs(5, "omega_0")
    diag_bias = diagnose_conflict(
        prior, "omega_0", 0.5, obs5, np.ones(5), 0.2,
        {"omega_0": np.ones(5), "omega_1": np.array([-10.0, 12.0])},
        tracker_log_e_reject=6.0, alpha_kj=0.01,
    )
    assert diag_bias["stage2_cause"] != DiagnosisCause.MEASUREMENT_BIAS.value
    assert diag_bias["stage3_authorize_aufhebung"] is True


# ---------------------------------------------------------------------------
# 5. Shared Fair Bounded Huber Fitter Tests & Speed Benchmark (Phase 2.6)
# ---------------------------------------------------------------------------


def test_huber_fitter_outperforms_l2_under_outliers_and_preserves_clean_hh() -> None:
    """Huber dramatically beats L2 under 12% signed 2.5-4.5x outliers on linear & nonlinear worlds
    while retaining clean HH accuracy, box bounds, and small-sample stability."""
    rng = np.random.default_rng(2026)

    # 1. Linear mechanism (world_a_dynamics: a_cubic_duffing)
    world_a = get_world("world_a_dynamics")
    spec_a = world_a.get_mechanism_spec("a_cubic_duffing")
    true_a = (3.0, 0.8, 1.4)
    X_a_train = world_a.sample_points_in_scope("omega_2", 60, rng)
    y_a_clean = world_a.eval_mechanism("a_cubic_duffing", true_a, X_a_train)
    X_a_hold = world_a.sample_points_in_scope("omega_2", 120, rng)
    y_a_hold = world_a.eval_mechanism("a_cubic_duffing", true_a, X_a_hold)

    # Clean HH fit (small Gaussian noise 0.05)
    y_a_hh = y_a_clean + rng.normal(0.0, 0.05, size=len(y_a_clean))
    p_a_hh, _, _ = world_a.fit_mechanism("a_cubic_duffing", X_a_train, y_a_hh, fit_loss="huber")
    for val, (lo, hi) in zip(p_a_hh, spec_a.param_bounds):
        assert lo - 1e-7 <= val <= hi + 1e-7
    mse_a_hh = float(np.mean((y_a_hold - world_a.eval_mechanism("a_cubic_duffing", p_a_hh, X_a_hold)) ** 2))
    assert mse_a_hh < 0.01

    # Contaminated fit: 12% signed 2.5-4.5x outliers + mild inlier noise
    y_a_cont = y_a_clean + rng.normal(0.0, 0.15, size=len(y_a_clean))
    out_idx_a = rng.choice(len(y_a_cont), size=max(1, round(0.12 * len(y_a_cont))), replace=False)
    signs_a = rng.choice([-1.0, 1.0], size=len(out_idx_a))
    scales_a = rng.uniform(2.5, 4.5, size=len(out_idx_a)) * np.maximum(np.abs(y_a_clean[out_idx_a]), 1.0)
    y_a_cont[out_idx_a] += signs_a * scales_a

    p_a_l2, _, _ = world_a.fit_mechanism("a_cubic_duffing", X_a_train, y_a_cont, fit_loss="l2")
    p_a_hub, _, _ = world_a.fit_mechanism("a_cubic_duffing", X_a_train, y_a_cont, fit_loss="huber")
    mse_a_l2 = float(np.mean((y_a_hold - world_a.eval_mechanism("a_cubic_duffing", p_a_l2, X_a_hold)) ** 2))
    mse_a_hub = float(np.mean((y_a_hold - world_a.eval_mechanism("a_cubic_duffing", p_a_hub, X_a_hold)) ** 2))
    assert mse_a_hub < 0.15 * mse_a_l2, f"Linear Huber failed to crush L2: hub={mse_a_hub}, l2={mse_a_l2}"
    assert mse_a_hub < 0.25

    # Small-sample n < k safety for linear Huber
    p_a_sm, mse_a_sm, bic_a_sm = world_a.fit_mechanism("a_cubic_duffing", X_a_train[:2], y_a_cont[:2], fit_loss="huber")
    assert len(p_a_sm) == len(spec_a.param_names) and np.all(np.isfinite(p_a_sm))
    assert math.isfinite(mse_a_sm) and math.isfinite(bic_a_sm)

    # 2. Nonlinear mechanism (world_b_eos: b_vdw_full / Van der Waals)
    world_b = get_world("world_b_eos", fit_loss="huber")
    assert world_b.fit_loss == "huber"
    spec_b = world_b.get_mechanism_spec("b_vdw_full")
    true_b = (1.5, 0.35, 4.8)
    X_b_train = np.vstack([
        world_b.sample_points_in_scope("omega_1", 30, rng),
        world_b.sample_points_in_scope("omega_2", 30, rng),
    ])
    y_b_clean = world_b.eval_mechanism("b_vdw_full", true_b, X_b_train)
    X_b_hold = np.vstack([
        world_b.sample_points_in_scope("omega_1", 60, rng),
        world_b.sample_points_in_scope("omega_2", 60, rng),
    ])
    y_b_hold = world_b.eval_mechanism("b_vdw_full", true_b, X_b_hold)

    # Clean HH fit
    y_b_hh = y_b_clean + rng.normal(0.0, 0.05, size=len(y_b_clean))
    p_b_hh, _, _ = world_b.fit_mechanism("b_vdw_full", X_b_train, y_b_hh)
    for val, (lo, hi) in zip(p_b_hh, spec_b.param_bounds):
        assert lo - 1e-7 <= val <= hi + 1e-7
    mse_b_hh = float(np.mean((y_b_hold - world_b.eval_mechanism("b_vdw_full", p_b_hh, X_b_hold)) ** 2))
    assert mse_b_hh < 0.01

    # Contaminated fit: 12% signed 2.5-4.5x outliers
    y_b_cont = y_b_clean + rng.normal(0.0, 0.15, size=len(y_b_clean))
    out_idx_b = rng.choice(len(y_b_cont), size=max(1, round(0.12 * len(y_b_cont))), replace=False)
    signs_b = rng.choice([-1.0, 1.0], size=len(out_idx_b))
    scales_b = rng.uniform(2.5, 4.5, size=len(out_idx_b)) * np.maximum(np.abs(y_b_clean[out_idx_b]), 1.0)
    y_b_cont[out_idx_b] += signs_b * scales_b

    p_b_l2, _, _ = world_b.fit_mechanism("b_vdw_full", X_b_train, y_b_cont, fit_loss="l2")
    p_b_hub, _, _ = world_b.fit_mechanism("b_vdw_full", X_b_train, y_b_cont, fit_loss="huber")
    mse_b_l2 = float(np.mean((y_b_hold - world_b.eval_mechanism("b_vdw_full", p_b_l2, X_b_hold)) ** 2))
    mse_b_hub = float(np.mean((y_b_hold - world_b.eval_mechanism("b_vdw_full", p_b_hub, X_b_hold)) ** 2))
    assert mse_b_hub < 0.20 * mse_b_l2, f"Nonlinear Huber failed to crush L2: hub={mse_b_hub}, l2={mse_b_l2}"
    assert mse_b_hub < 0.25

    # Small-sample n < k safety for nonlinear Huber
    p_b_sm, mse_b_sm, bic_b_sm = world_b.fit_mechanism("b_vdw_full", X_b_train[:2], y_b_cont[:2], fit_loss="huber")
    assert len(p_b_sm) == len(spec_b.param_names) and np.all(np.isfinite(p_b_sm))
    assert math.isfinite(mse_b_sm) and math.isfinite(bic_b_sm)


def test_huber_null_ramp_bitwise_invariant_and_validation() -> None:
    """P0 GUARDRAIL #1: null_ramp is 100% bitwise identical under fit_loss='huber' vs 'l2'
    with identical fit_call_count; invalid fit_loss raises ValueError."""
    rng = np.random.default_rng(77)
    for wid, mech in [
        ("world_a_dynamics", "a_base_harmonic"),
        ("world_b_eos", "b_ideal_gas"),
        ("world_c_growth", "c_base_logistic"),
    ]:
        w_l2 = get_world(wid, fit_loss="l2")
        w_hub = get_world(wid, fit_loss="huber")
        X = w_l2.sample_points_in_scope("omega_1", 5, rng)
        y = rng.normal(0.0, 2.0, size=5)
        ramp = (0.15, 0.25, 0.80)

        w_l2.reset_fit_counter()
        w_hub.reset_fit_counter()
        res_l2 = w_l2.fit_mechanism(mech, X, y, null_ramp=ramp, fit_loss="l2")
        res_hub = w_hub.fit_mechanism(mech, X, y, null_ramp=ramp, fit_loss="huber")
        assert res_l2 == res_hub  # Bitwise identical tuple (params, mse, bic)
        assert w_l2.fit_call_count == w_hub.fit_call_count == 1

    with pytest.raises(ValueError, match="fit_loss"):
        get_world("world_a_dynamics", fit_loss="tukey")
    w = get_world("world_a_dynamics")
    X = w.sample_points_in_scope("omega_0", 4, rng)
    y = np.zeros(4)
    with pytest.raises(ValueError, match="fit_loss"):
        w.fit_mechanism("a_base_harmonic", X, y, fit_loss="l1")
    with pytest.raises(ValueError, match="fit_loss"):
        w.fit_mechanism("a_base_harmonic", X, y, null_ramp=(0.0, 0.2, 0.5), fit_loss="bad")


def test_huber_fit_speed_benchmark_100_linear_20_nonlinear() -> None:
    """Benchmark 100 linear + 20 nonlinear Huber fits to ensure sweep wall-clock feasibility."""
    import time

    rng = np.random.default_rng(999)
    world_a = get_world("world_a_dynamics", fit_loss="huber")
    world_b = get_world("world_b_eos", fit_loss="huber")
    X_a = world_a.sample_points_in_scope("omega_2", 24, rng)
    y_a = world_a.eval_mechanism("a_cubic_duffing", (3.0, 0.8, 1.4), X_a) + rng.normal(0.0, 0.2, size=24)
    y_a[:3] += 15.0
    X_b = world_b.sample_points_in_scope("omega_2", 24, rng)
    y_b = world_b.eval_mechanism("b_vdw_full", (1.5, 0.35, 4.8), X_b) + rng.normal(0.0, 0.2, size=24)
    y_b[:3] += 15.0

    world_a.reset_fit_counter()
    world_b.reset_fit_counter()
    t0 = time.perf_counter()
    for _ in range(100):
        world_a.fit_mechanism("a_cubic_duffing", X_a, y_a, fit_loss="huber")
    t1 = time.perf_counter()
    for _ in range(20):
        world_b.fit_mechanism("b_vdw_full", X_b, y_b, fit_loss="huber")
    t2 = time.perf_counter()

    assert world_a.fit_call_count == 100
    assert world_b.fit_call_count == 20
    assert (t2 - t0) < 5.0, f"Huber benchmark too slow: lin={t1-t0:.3f}s, nl={t2-t1:.3f}s"
