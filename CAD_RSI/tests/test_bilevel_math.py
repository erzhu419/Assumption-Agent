"""Unit tests for the Bi-Level Constructive-Admissibility mathematical core."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cad_rsi.solver_bilevel import (
    MetaScheduler,
    SequentialValidityTracker,
    diagnose_conflict,
    select_joint_mi_experiment,
    solve_inner_variational,
)
from cad_rsi.types import (
    DataProvenance,
    DiagnosisCause,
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


def _make_prior(mapping_corrupted: bool = False) -> PriorContract:
    return PriorContract(
        prior_id="prior_base",
        world_id="world_test",
        quality=PriorQuality.CORRECT_OUT_OF_SCOPE,
        base_mech_id="base_linear",
        target_primitives=("linear",),
        claimed_scopes=("omega_0", "omega_1", "omega_2"),
        true_valid_scopes=("omega_0",),
        constraint_kind="formula_lock",
        tolerance=0.1,
        is_hard_axiom=False,
        formula_name="Linear Law",
        formula_text="y = a * x",
        mapping_corrupted=mapping_corrupted,
    )


# ---------------------------------------------------------------------------
# 1. Inner Variational Gibbs Solver Tests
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


def test_inner_variational_kkt_conditions_and_slackness() -> None:
    losses = np.array([0.1, 0.4, 1.2, 2.0, 0.8])
    seed = np.array([0.25, 0.20, 0.15, 0.20, 0.20])
    # Constraint 0 binds (lowest loss hyp has high violation 1.5, others have low violation)
    # Constraint 1 is slack (all violations <= eps_1)
    G = np.array([
        [1.5, 0.8, 0.05, 0.02, 0.4],
        [0.1, 0.2, 0.1, 0.05, 0.15],
    ])
    active = np.array([True, True])
    eps = np.array([0.25, 0.50])
    beta = 0.5

    q_star, lambdas, feasible = solve_inner_variational(losses, seed, G, active, eps, beta=beta)

    assert feasible is True
    assert np.isclose(np.sum(q_star), 1.0, atol=1e-10)
    assert np.all(q_star >= 0.0)
    assert np.all(lambdas >= 0.0)

    # Primal feasibility
    expected_g = G @ q_star
    assert np.all(expected_g <= eps + 1e-6)

    # Complementary slackness: lambda_k * (E_Q[g_k] - eps_k) == 0
    assert lambdas[0] > 0.0
    assert abs(expected_g[0] - eps[0]) < 1e-5
    assert lambdas[1] < 1e-6

    # Primal-dual Gibbs identity
    reconstructed = seed * np.exp(-(losses + lambdas @ G) / beta)
    reconstructed /= np.sum(reconstructed)
    assert np.allclose(q_star, reconstructed, atol=1e-8)


def test_inner_variational_rejects_negative_violations() -> None:
    losses = np.array([0.1, 0.2])
    seed = np.array([0.5, 0.5])
    G_signed = np.array([[-0.5, 0.5]])  # Signed cancellation forbidden!
    with pytest.raises(ValueError, match="non-negative"):
        solve_inner_variational(losses, seed, G_signed, np.array([True]), np.array([0.1]))


def test_inner_variational_detects_infeasibility_and_saturates_lambda() -> None:
    losses = np.array([0.1, 0.5, 1.0])
    seed = np.array([0.4, 0.3, 0.3])
    # All hypotheses violate constraint 0 above eps=0.1
    G = np.array([[0.5, 0.8, 0.4]])
    q_star, lambdas, feasible = solve_inner_variational(
        losses, seed, G, np.array([True]), np.array([0.1]), beta=0.5
    )
    assert feasible is False
    assert lambdas[0] > 10.0  # Saturated / elevated shadow price acts as tension alarm
    assert np.isclose(np.sum(q_star), 1.0, atol=1e-10)
    # Concentrates on minimum-violation hypothesis (index 2 with g=0.4)
    assert int(np.argmax(q_star)) == 2


def test_inner_variational_detects_joint_infeasibility() -> None:
    # Individually each constraint is feasible (min=0 <= 0.1), but jointly impossible!
    losses = np.array([0.2, 0.3])
    seed = np.array([0.5, 0.5])
    G = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
    ])
    q_star, lambdas, feasible = solve_inner_variational(
        losses, seed, G, np.array([True, True]), np.array([0.2, 0.2]), beta=0.5
    )
    assert feasible is False
    assert np.all(lambdas > 1.0)
    assert np.isclose(np.sum(q_star), 1.0)


# ---------------------------------------------------------------------------
# 2. Sequential Validity Tracker (E-process / Provenance Law / Theorem 2)
# ---------------------------------------------------------------------------


def test_validity_tracker_blocks_theory_simulation_provenance() -> None:
    tracker = SequentialValidityTracker(["p1"], ["omega_0", "omega_1"], alpha_total=0.05)
    sim_obs = _make_obs(4, scope_id="omega_0", provenance=DataProvenance.THEORY_SIMULATION)
    with pytest.raises(ProvenanceViolationError):
        tracker.update_from_residuals("p1", "omega_0", sim_obs, np.ones(4) * 5.0, noise_std=0.1)

    ded_obs = _make_obs(2, scope_id="omega_0", provenance=DataProvenance.DEDUCTIVE_PREDICTION)
    with pytest.raises(ProvenanceViolationError):
        tracker.update_from_residuals("p1", "omega_0", ded_obs, np.ones(2) * 5.0, noise_std=0.1)

    # State must remain untouched (UNKNOWN)
    assert tracker.get_state("p1", "omega_0") == ValidityState.UNKNOWN


def test_validity_tracker_shadow_price_never_mutates_z() -> None:
    tracker = SequentialValidityTracker(["p1"], ["omega_0"], alpha_total=0.05)
    p0 = tracker.get_posterior("p1", "omega_0")
    tracker.record_shadow_price("p1", "omega_0", 1e4)
    assert tracker.get_state("p1", "omega_0") == ValidityState.UNKNOWN
    assert tracker.get_posterior("p1", "omega_0") == p0


def test_validity_tracker_multiplicity_type1_and_fast_detection() -> None:
    rng = np.random.default_rng(2026)
    alpha_total = 0.05
    n_trials = 200
    false_rejections = 0

    for _ in range(n_trials):
        tracker = SequentialValidityTracker(
            ["p1", "p2"], ["omega_0", "omega_1", "omega_2"], alpha_total=alpha_total
        )
        # Under H_0, residuals are N(0, 0.2^2) on all 6 (prior, scope) pairs
        any_false_rej = False
        for pid in ("p1", "p2"):
            for sid in ("omega_0", "omega_1", "omega_2"):
                obs = _make_obs(12, scope_id=sid)
                res = rng.normal(0.0, 0.2, size=12)
                st = tracker.update_from_residuals(pid, sid, obs, res, noise_std=0.2, tolerance=0.0)
                if st == ValidityState.INAPPLICABLE:
                    any_false_rej = True
        if any_false_rej:
            false_rejections += 1

    # Family-wise error rate must be controlled near/below alpha_total (allow tiny MC slack)
    assert false_rejections / n_trials <= alpha_total + 0.03

    # Under H_1 on omega_1 (bias = 1.0 with noise_std = 0.2 -> 5 sigma), detect rapidly!
    tracker_h1 = SequentialValidityTracker(
        ["p1", "p2"], ["omega_0", "omega_1", "omega_2"], alpha_total=alpha_total
    )
    # Valid omega_0 stays APPLICABLE
    st0 = tracker_h1.update_from_residuals(
        "p1", "omega_0", _make_obs(6, "omega_0"), rng.normal(0.0, 0.15, size=6), noise_std=0.2
    )
    assert st0 == ValidityState.APPLICABLE

    # Invalid omega_1 rejected in <= 6 observations
    st1 = tracker_h1.update_from_residuals(
        "p1", "omega_1", _make_obs(5, "omega_1"), rng.normal(1.0, 0.2, size=5), noise_std=0.2
    )
    assert st1 == ValidityState.INAPPLICABLE
    assert tracker_h1.get_posterior("p1", "omega_1") < 0.05


# ---------------------------------------------------------------------------
# 3. Three-Stage Conflict Diagnosis Tests
# ---------------------------------------------------------------------------


def test_diagnose_conflict_all_five_causes_and_aufhebung_gate() -> None:
    prior = _make_prior()
    obs_5 = _make_obs(5, scope_id="omega_1")
    alpha_kj = 0.01
    high_log_e = math.log(1.0 / alpha_kj) + 2.0

    # 1. Implementation error -> blocks Aufhebung
    d_impl = diagnose_conflict(
        prior, "omega_1", 5.0, obs_5, np.ones(5) * 2.0, 0.2,
        {"omega_0": np.zeros(5), "omega_1": np.ones(5) * 2.0},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
        implementation_check_ok=False,
    )
    assert d_impl["stage2_cause"] == DiagnosisCause.IMPLEMENTATION_ERROR.value
    assert d_impl["stage3_authorize_aufhebung"] is False

    # 2. Role mapping error -> blocks Aufhebung
    d_role = diagnose_conflict(
        _make_prior(mapping_corrupted=True), "omega_1", 5.0, obs_5, np.ones(5) * 2.0, 0.2,
        {"omega_0": np.zeros(5), "omega_1": np.ones(5) * 2.0},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
    )
    assert d_role["stage2_cause"] == DiagnosisCause.ROLE_MAPPING_ERROR.value
    assert d_role["stage3_authorize_aufhebung"] is False

    # 3. Measurement bias (single massive outlier in clean data) -> blocks Aufhebung
    outlier_res = np.array([0.05, -0.04, 0.06, -0.02, 5.0])
    d_bias = diagnose_conflict(
        prior, "omega_1", 3.0, obs_5, outlier_res, 0.2,
        {"omega_0": np.zeros(5), "omega_1": outlier_res},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
    )
    assert d_bias["stage2_cause"] == DiagnosisCause.MEASUREMENT_BIAS.value
    assert d_bias["stage3_authorize_aufhebung"] is False

    # 4. Insufficient evidence (e-process below threshold despite high lambda) -> blocks Aufhebung
    d_insuff = diagnose_conflict(
        prior, "omega_1", 100.0, obs_5, np.ones(5) * 1.5, 0.2,
        {"omega_0": np.zeros(5), "omega_1": np.ones(5) * 1.5},
        tracker_log_e_reject=1.0, alpha_kj=alpha_kj,
    )
    assert d_insuff["stage2_cause"] == DiagnosisCause.INSUFFICIENT_EVIDENCE.value
    assert d_insuff["stage3_authorize_aufhebung"] is False

    # 5. Scope exceeded (holds on omega_0, fails on omega_1) -> authorizes Aufhebung split!
    d_scope = diagnose_conflict(
        prior, "omega_1", 5.0, obs_5, np.array([1.2, 2.0, 0.9, 2.5, 1.8]), 0.2,
        {"omega_0": np.array([0.05, -0.08, 0.04, 0.02]), "omega_1": np.array([1.2, 2.0, 0.9, 2.5, 1.8])},
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
    )
    assert d_scope["stage2_cause"] == DiagnosisCause.SCOPE_EXCEEDED.value
    assert d_scope["stage3_authorize_aufhebung"] is True
    assert "omega_0" in d_scope["omega_in"]
    assert "omega_1" in d_scope["omega_out"]

    # 6. True refutation (fails everywhere) -> authorizes full negation
    d_refute = diagnose_conflict(
        prior, "omega_1", 5.0, obs_5, np.array([1.5, 2.5, 0.8, 3.0, 1.9]), 0.2,
        {
            "omega_0": np.array([2.0, -1.5, 1.8, 2.2]),
            "omega_1": np.array([1.5, 2.5, 0.8, 3.0, 1.9]),
            "omega_2": np.array([2.4, 1.1, 2.9, 1.7]),
        },
        tracker_log_e_reject=high_log_e, alpha_kj=alpha_kj,
    )
    assert d_refute["stage2_cause"] == DiagnosisCause.TRUE_REFUTATION.value
    assert d_refute["stage3_authorize_aufhebung"] is True


# ---------------------------------------------------------------------------
# 4. Joint MI Experiment Selection & MetaScheduler Tests
# ---------------------------------------------------------------------------


def test_select_joint_mi_respects_safety_and_decomposes_ig() -> None:
    safe_cheap = ScopeRegion("omega_0", "w", "safe cheap", ("x",), ((0.0, 1.0),), exp_cost=1.0, is_safe=True)
    safe_costly = ScopeRegion("omega_1", "w", "safe costly", ("x",), ((1.0, 2.0),), exp_cost=5.0, is_safe=True)
    unsafe_huge = ScopeRegion("omega_2", "w", "unsafe", ("x",), ((2.0, 3.0),), exp_cost=0.1, is_safe=False)

    candidates = [
        (np.array([0.5]), safe_cheap),
        (np.array([1.5]), safe_costly),
        (np.array([2.5]), unsafe_huge),
    ]

    # 2 hypotheses: constrained prefers hyp 0, unconstrained prefers hyp 1
    def predict_fn(x: np.ndarray, sid: str) -> np.ndarray:
        val = float(x[0])
        if sid == "omega_2":
            return np.array([0.0, 100.0])  # Huge disagreement but UNSAFE!
        return np.array([val, 3.0 * val])

    res = select_joint_mi_experiment(
        candidate_points=candidates,
        predict_means_fn=predict_fn,
        q_constrained=np.array([0.9, 0.1]),
        q_unconstrained=np.array([0.1, 0.9]),
        scope_z_prob={"omega_0": 0.5, "omega_1": 0.5, "omega_2": 0.5},
        noise_std=0.2,
        alt_model_spread=0.1,
    )

    assert res["scope_id"] != "omega_2"  # Never queries unsafe region!
    assert res["ig_total"] >= 0.0
    assert res["ig_M"] >= 0.0
    assert res["ig_z"] >= 0.0
    assert res["ig_total"] >= res["ig_M"] - 1e-9
    assert res["ig_total"] >= res["ig_z"] - 1e-9
    assert math.isclose(res["score"], res["ig_total"] / res["exp_cost"], rel_tol=1e-9)


def test_meta_scheduler_all_four_actions() -> None:
    sched = MetaScheduler(delta=0.05, min_gain=1e-3)
    assert sched.decide(0, s_up=0.20, s_down=0.05, s_both=0.18) == "construct"
    assert sched.decide(1, s_up=0.04, s_down=0.25, s_both=0.22) == "exclude"
    assert sched.decide(2, s_up=0.15, s_down=0.14, s_both=0.30) == "bidirectional"
    assert sched.decide(3, s_up=0.10, s_down=0.11, s_both=0.12) == "abstain"
    assert sched.decide(4, s_up=0.0, s_down=0.0, s_both=0.0) == "abstain"
    assert len(sched.trace) == 5
