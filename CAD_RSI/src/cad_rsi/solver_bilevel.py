"""Bi-Level Constructive-Admissibility Solver (CAD-RSI v1.1 Hardened Core).

Implements:
1. Inner level (`solve_inner_variational`, `solve_inner_variational_detailed`,
   `select_constrained_point_hypothesis`):
   - Strictly rejects any negative (< 0.0) or nonfinite violations/tolerances.
   - Exact LP joint feasibility check (HiGHS).
   - Row-scaled concave Lagrangian dual maximization via L-BFGS-B + analytic gradient.
   - Explicit KKT primal-feasibility & complementary-slackness verification with
     verified constrained primal SLSQP fallback on stiff boundaries, cleanly
     distinguishing `feasible`, `infeasible`, and `numerical_failure`.
   - Constraint-respecting point hypothesis selection from the Gibbs mixture.
2. Outer level (`SequentialValidityTracker`):
   - Point-null linear betting and composite-null exponential batch betting
     calibrated for bounded bias, Gaussian inliers and arbitrary contamination.
   - Purely empirical MAD noise calibration (`estimate_robust_noise_scale`),
     never requiring simulator oracle `noise_std`.
   - Fail-closed `assert_real_provenance` guard on every update; shadow prices
     never mutate validity state; `UNKNOWN` can NEVER be deactivated until
     BOTH its pair-specific e-process crosses `log(1 / alpha_{k,j})` AND Stage-2
     conflict diagnosis authorizes release (`confirm_release`).
3. 3-stage conflict diagnosis (`diagnose_conflict`):
   - Stage 1 requires exact charter conjunction (elevated shadow price AND
     empirical residual beyond noise floor).
   - Stage 2 uses strictly observable checks (`implementation_check_ok`,
     `mapping_perm_gain` from real feature permutations — ZERO reading of
     oracle `mapping_corrupted`).
   - Stage 3 authorizes release ONLY for the tested pair with its own crossing;
     never releases untested tiles.
4. Joint MI experiment selection (`select_joint_mi_experiment`):
   - Multi-scale composite Gauss-Legendre quadrature (with adaptive `quad`
     fallback) accurately resolving arbitrarily wide component-scale ratios
     (e.g. std 1 vs 100), verifying raw nonnegativity and chain-rule
     inequalities BEFORE floating-point roundoff clipping.
   - Supports multi-configuration `z` mixtures explicitly including the all-off
     configuration `z = 0` with probability floor `eta0 > 0` under `Q_explore`.
5. Interpretable v1 3-way `MetaScheduler` (`construct`, `exclude`, `bidirectional`, `abstain`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog, minimize
from scipy.special import ndtr, xlogy

from cad_rsi.types import (
    DiagnosisCause,
    ObservationPoint,
    PriorContract,
    ScopeRegion,
    ValidityState,
    assert_real_provenance,
)


# ---------------------------------------------------------------------------
# 1. Inner-Level Constrained Variational / Gibbs Optimization (P0-7)
# ---------------------------------------------------------------------------


def _gibbs_from_potentials(
    log_seed: np.ndarray,
    total_energy: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, float]:
    """Numerically stable Gibbs distribution and log partition function."""
    logits = log_seed - total_energy / beta
    max_logit = float(np.max(logits))
    shifted = logits - max_logit
    weights = np.exp(shifted)
    sum_w = float(np.sum(weights))
    if not np.isfinite(sum_w) or sum_w <= 0.0:
        q = np.zeros_like(logits)
        q[int(np.argmax(logits))] = 1.0
        return q, max_logit
    q = weights / sum_w
    log_z = max_logit + math.log(sum_w)
    return q, log_z


def _kkt_residuals(
    q: np.ndarray,
    lam: np.ndarray,
    G: np.ndarray,
    eps: np.ndarray,
) -> tuple[float, float]:
    """Return (max_primal_violation, max_complementary_slackness)."""
    if G.shape[0] == 0:
        return 0.0, 0.0
    slack = G @ q - eps
    primal_viol = max(0.0, float(np.max(slack)))
    comp_slack = float(np.max(np.abs(lam * slack)))
    return primal_viol, comp_slack


def _primal_slsqp_fallback(
    losses: np.ndarray,
    seed_probs: np.ndarray,
    G: np.ndarray,
    eps: np.ndarray,
    beta: float,
    feasible_start: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Optimize on the LP-feasible, row-scaled simplex and certify stationarity."""
    n_hyp = losses.size
    log_seed = np.log(seed_probs)
    zero_dual = np.zeros(G.shape[0])

    def primal_obj(q: np.ndarray) -> float:
        return float(losses @ q + beta * np.sum(xlogy(q, q) - q * log_seed))

    def primal_grad(q: np.ndarray) -> np.ndarray:
        q_safe = np.maximum(q, 1e-15)
        return losses + beta * (np.log(q_safe) - log_seed + 1.0)

    constraints = [
        {"type": "eq", "fun": lambda q: float(np.sum(q)) - 1.0, "jac": lambda q: np.ones(n_hyp)},
        {"type": "ineq", "fun": lambda q: eps - G @ q, "jac": lambda q: -G},
    ]
    res = minimize(
        primal_obj,
        feasible_start,
        method="SLSQP",
        jac=primal_grad,
        bounds=[(0.0, 1.0)] * n_hyp,
        constraints=constraints,
        options={"ftol": 1e-13, "maxiter": 400},
    )
    if not res.success:
        return feasible_start, zero_dual, False
    q = np.asarray(res.x)
    if (
        not np.all(np.isfinite(q)) or np.min(q) < 0.0
        or abs(np.sum(q) - 1.0) > 1e-9 or np.max(G @ q - eps) > 1e-6
    ):
        return feasible_start, zero_dual, False

    # A convex optimum has no feasible descent direction. Minimize its tangent
    # plane over the same polytope to verify this and recover its shadow prices.
    grad = primal_grad(q)
    cert = linprog(
        grad, A_ub=G, b_ub=eps, A_eq=np.ones((1, n_hyp)), b_eq=[1.0],
        bounds=(0.0, 1.0), method="highs",
    )
    if cert.status != 0:
        return q, zero_dual, False
    lam = -cert.ineqlin.marginals
    stationarity_gap = float(grad @ (q - cert.x))
    pv, cs = _kkt_residuals(q, lam, G, eps)
    return q, lam, bool(abs(stationarity_gap) <= 1e-6 and pv <= 1e-6 and cs <= 1e-4)


def solve_inner_variational_detailed(
    losses: np.ndarray,
    seed_probs: np.ndarray,
    violation_matrix: np.ndarray,
    active_mask: np.ndarray,
    tolerances: np.ndarray,
    beta: float = 1.0,
) -> dict[str, Any]:
    """Solve inner constrained variational Gibbs problem with full KKT diagnostics.

    Distinguishes `status` in `{"feasible", "infeasible", "numerical_failure"}`.
    Rejects ANY negative (< 0.0) or nonfinite violation/tolerance with `ValueError`.
    """
    losses = np.asarray(losses, dtype=np.float64)
    seed_probs = np.asarray(seed_probs, dtype=np.float64)
    violation_matrix = np.asarray(violation_matrix, dtype=np.float64)
    active_mask = np.asarray(active_mask, dtype=bool)
    tolerances = np.asarray(tolerances, dtype=np.float64)

    if losses.ndim != 1 or losses.size == 0:
        raise ValueError("losses must be a non-empty 1D array.")
    n_hyp = losses.size
    if seed_probs.shape != (n_hyp,):
        raise ValueError(f"seed_probs shape {seed_probs.shape} != ({n_hyp},).")
    if np.any(~np.isfinite(losses)) or np.any(~np.isfinite(seed_probs)):
        raise ValueError("losses and seed_probs must be finite.")
    if np.any(seed_probs <= 0.0):
        raise ValueError("seed_probs must be strictly positive everywhere (full exploration support).")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be strictly positive and finite.")

    seed_probs = seed_probs / float(np.sum(seed_probs))
    log_seed = np.log(seed_probs)

    if violation_matrix.ndim != 2 or violation_matrix.shape[1] != n_hyp:
        raise ValueError(
            f"violation_matrix shape {violation_matrix.shape} incompatible with N={n_hyp}."
        )
    n_con = violation_matrix.shape[0]
    if active_mask.shape != (n_con,) or tolerances.shape != (n_con,):
        raise ValueError("active_mask and tolerances must match violation_matrix.shape[0].")

    # STRICT P0-7: Reject ANY nonfinite or negative (< 0.0) violation or tolerance!
    if np.any(~np.isfinite(violation_matrix)):
        raise ValueError("violation_matrix must contain only finite values.")
    if np.any(violation_matrix < 0.0):
        min_val = float(np.min(violation_matrix))
        raise ValueError(
            f"violation_matrix must be strictly non-negative (no signed cancellation); got min={min_val:.6g}."
        )
    if np.any(~np.isfinite(tolerances)):
        raise ValueError("tolerances must contain only finite values.")
    if np.any(tolerances < 0.0):
        min_tol = float(np.min(tolerances))
        raise ValueError(f"tolerances must be non-negative; got min={min_tol:.6g}.")

    lambdas_full = np.zeros(n_con, dtype=np.float64)
    active_idx = np.flatnonzero(active_mask)

    if active_idx.size == 0:
        q_star, _ = _gibbs_from_potentials(log_seed, losses, beta)
        return {
            "Q_star": q_star,
            "lambdas": lambdas_full,
            "feasible": True,
            "status": "feasible",
            "primal_max_violation": 0.0,
            "max_comp_slackness": 0.0,
            "used_primal_fallback": False,
        }

    G = violation_matrix[active_idx]  # (m, N)
    eps = tolerances[active_idx]  # (m,)
    m = active_idx.size

    # Scale the LP, the dual and the primal in the same constraint units.
    row_scales = np.max(G, axis=1)
    row_scales[row_scales == 0.0] = 1.0
    G_scaled = G / row_scales[:, None]
    eps_scaled = eps / row_scales
    lp = linprog(
        np.zeros(n_hyp), A_ub=G_scaled, b_ub=eps_scaled,
        A_eq=np.ones((1, n_hyp)), b_eq=[1.0], bounds=(0.0, 1.0), method="highs",
    )
    q_unc, _ = _gibbs_from_potentials(log_seed, losses, beta)
    if lp.status not in (0, 2):
        pv, cs = _kkt_residuals(q_unc, np.zeros(m), G, eps)
        return {
            "Q_star": q_unc, "lambdas": lambdas_full, "feasible": False,
            "status": "numerical_failure", "primal_max_violation": pv,
            "max_comp_slackness": cs, "used_primal_fallback": False,
        }
    if lp.status == 0 and np.all(G @ q_unc <= eps) and np.all(G_scaled @ q_unc <= eps_scaled):
        pv, cs = _kkt_residuals(q_unc, np.zeros(m), G, eps)
        return {
            "Q_star": q_unc,
            "lambdas": lambdas_full,
            "feasible": True,
            "status": "feasible",
            "primal_max_violation": pv,
            "max_comp_slackness": cs,
            "used_primal_fallback": False,
        }

    def neg_dual_scaled(lam_s: np.ndarray) -> tuple[float, np.ndarray]:
        lam_s = np.maximum(lam_s, 0.0)
        energy = losses + lam_s @ G_scaled
        q, log_z = _gibbs_from_potentials(log_seed, energy, beta)
        neg_d = beta * log_z + float(np.dot(lam_s, eps_scaled))
        grad = eps_scaled - (G_scaled @ q)
        return neg_d, grad

    if lp.status == 2:
        # Infeasible: produce saturated diagnostic shadow prices and minimum-violation tilt
        res_inf = minimize(
            neg_dual_scaled,
            np.zeros(m, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, 1e4)] * m,
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 300},
        )
        lam_s_opt = np.maximum(res_inf.x, 0.0)
        lam_opt = lam_s_opt / row_scales
        q_star, _ = _gibbs_from_potentials(log_seed, losses + lam_opt @ G, beta)
        lambdas_full[active_idx] = lam_opt
        pv, cs = _kkt_residuals(q_star, lam_opt, G, eps)
        return {
            "Q_star": q_star,
            "lambdas": lambdas_full,
            "feasible": False,
            "status": "infeasible",
            "primal_max_violation": pv,
            "max_comp_slackness": cs,
            "used_primal_fallback": False,
        }

    # Feasible: solve row-scaled dual with high cap (1e8 in scaled coordinates)
    res = minimize(
        neg_dual_scaled,
        np.zeros(m, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1e8)] * m,
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 500},
    )
    kkt_ok = False
    if res.success and np.all(np.isfinite(res.x)):
        lam_opt = np.maximum(res.x, 0.0) / row_scales
        q_star, _ = _gibbs_from_potentials(log_seed, losses + lam_opt @ G, beta)
        pv, cs = _kkt_residuals(q_star, lam_opt, G, eps)
        kkt_ok = bool(
            np.all(np.isfinite(q_star)) and np.all(np.isfinite(lam_opt))
            and abs(np.sum(q_star) - 1.0) <= 1e-9 and pv <= 1e-6 and cs <= 1e-4
            and np.max(G_scaled @ q_star - eps_scaled) <= 1e-6
        )
    used_fallback = not kkt_ok
    if used_fallback:
        q_star, lam_s, verified = _primal_slsqp_fallback(
            losses, seed_probs, G_scaled, eps_scaled, beta, lp.x,
        )
        lam_opt = lam_s / row_scales
        pv, cs = _kkt_residuals(q_star, lam_opt, G, eps)
        kkt_ok = bool(verified and pv <= 1e-6 and cs <= 1e-4)

    lambdas_full[active_idx] = lam_opt
    return {
        "Q_star": q_star,
        "lambdas": lambdas_full,
        "feasible": kkt_ok,
        "status": "feasible" if kkt_ok else "numerical_failure",
        "primal_max_violation": pv,
        "max_comp_slackness": cs,
        "used_primal_fallback": used_fallback,
    }


def solve_inner_variational(
    losses: np.ndarray,
    seed_probs: np.ndarray,
    violation_matrix: np.ndarray,
    active_mask: np.ndarray,
    tolerances: np.ndarray,
    beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Solve inner constrained variational Gibbs problem; returns `(Q_star, lambdas, feasible)`."""
    out = solve_inner_variational_detailed(
        losses=losses,
        seed_probs=seed_probs,
        violation_matrix=violation_matrix,
        active_mask=active_mask,
        tolerances=tolerances,
        beta=beta,
    )
    return out["Q_star"], out["lambdas"], bool(out["feasible"])


def select_constrained_point_hypothesis(
    q_star: np.ndarray,
    violation_matrix: np.ndarray,
    active_mask: np.ndarray,
    tolerances: np.ndarray,
    tol_slack: float = 1e-9,
) -> int:
    """Select a point hypothesis from mixture `q_star` while strictly respecting active constraints.

    Because the inner problem constrains the *expectation* E_Q[g_k] <= eps_k, an
    unfiltered argmax(Q_star) could select a single violating hypothesis when mass
    is split across hypotheses. This helper picks the highest-weight individually
    admissible hypothesis whenever one exists; otherwise it picks the hypothesis
    minimizing worst-case excess violation (breaking ties by highest Q_star).
    """
    q = np.asarray(q_star, dtype=np.float64)
    G = np.asarray(violation_matrix, dtype=np.float64)
    active = np.asarray(active_mask, dtype=bool)
    eps = np.asarray(tolerances, dtype=np.float64)

    active_idx = np.flatnonzero(active)
    if active_idx.size == 0 or G.shape[0] == 0:
        return int(np.argmax(q))

    G_act = G[active_idx]  # (m, N)
    eps_act = eps[active_idx]  # (m,)
    excess = np.maximum(0.0, G_act - eps_act[:, None])
    max_excess_per_hyp = np.max(excess, axis=0)

    admissible = np.flatnonzero(max_excess_per_hyp <= min(tol_slack, 1e-9))
    if admissible.size > 0:
        best_local = int(np.argmax(q[admissible]))
        return int(admissible[best_local])

    # If no single hypothesis satisfies every active constraint simultaneously,
    # pick minimum worst-case excess violation (tie-broken by highest Q_star).
    min_exc = float(np.min(max_excess_per_hyp))
    near_min = np.flatnonzero(max_excess_per_hyp == min_exc)
    best_local = int(np.argmax(q[near_min]))
    return int(near_min[best_local])


# ---------------------------------------------------------------------------
# 2. Outer-Level Sequential Validity Tracker (P0-8: Leak-Free Bounded E-Process)
# ---------------------------------------------------------------------------


def estimate_robust_noise_scale(
    residuals: np.ndarray,
    floor: float = 0.05,
) -> float:
    """Purely empirical robust MAD noise scale estimate (NEVER uses oracle noise_std)."""
    arr = np.asarray(residuals, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float(floor)
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med)))
    if mad <= 1e-9:
        # Fallback to IQR / 1.349 or trimmed std if >50% residuals are identical
        q75, q25 = np.percentile(arr, [75, 25])
        iqr_s = float(q75 - q25) / 1.349
        mad = iqr_s if iqr_s > 1e-9 else float(np.std(arr))
    return max(float(floor), float(mad))


# Protocol-wide bounds apply even when the learner does not know the fidelity.
_NULL_BIAS_MAX = 0.30
_NULL_INLIER_SD_MAX = 0.30
_NULL_CONTAMINATION_MAX = 0.18
_BATCH_LAMBDA_MIN = 1.4
_BATCH_LAMBDA_MAX = 3.2
_BATCH_LAMBDA = 1.6  # Legacy fallback constant kept for external callers


def _integrated_normal_cdf(z: float) -> float:
    """Integral of the standard Gaussian CDF from negative infinity to z."""
    return z * float(ndtr(z)) + math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


@dataclass
class _PairValidityRecord:
    prior_id: str
    scope_id: str
    state: ValidityState = ValidityState.UNKNOWN
    evidence_score: float = 0.5  # Calibrated logistic summary of log_e_reject (not raw release gate)
    log_e_reject: float = 0.0
    n_obs: int = 0
    exceedance_sum: float = 0.0
    past_locations: list[float] = field(default_factory=list)
    past_alt_residuals: list[float] = field(default_factory=list)
    past_batch_scores: list[float] = field(default_factory=list)
    past_diag_scores: list[float] = field(default_factory=list)
    batch_observations: dict[int, ObservationPoint] = field(default_factory=dict)
    crossing_reached: bool = False
    last_shadow_price: float = 0.0  # Stage-1 diagnostic metadata ONLY; never mutates z!


class SequentialValidityTracker:
    """Multiplicity-controlled anytime-valid bounded betting e-process for z_{k,j}.

    Under the composite null, some parameter in the prior family predicts the
    noiseless response within tolerance. Measurement bias lies in [0, .30],
    inlier Gaussian SD is at most .30, and contamination probability at most
    .18. These common bounds apply before the fidelity condition is known.
    Centering uses only past real residuals. For a bounded ramp score X in
    [0, 1], E[X] is the integral of its tail probability from 0 to 1.
    The worst folded-normal inlier tail plus the full contamination probability
    bounds that integral conditionally for each query. Point-null updates bet
    on the residual of a specified predictor. For composite-null updates the
    minimized batch score is at most the score at the true parameter. The
    exponential bet on that score is bounded by the product of normalized
    pointwise bets, each with conditional mean at most one by convexity.

    Strict Release Discipline (P0-8 & P0-9):
      - `assert_real_provenance(real_obs)` runs fail-closed before every update.
      - Shadow prices NEVER mutate state or evidence score.
      - Constraints in `UNKNOWN` state are NEVER deactivated by posterior shortcut!
        Release happens ONLY when `state == ValidityState.INAPPLICABLE`, which
        requires BOTH pair-specific e-process crossing AND (when
        `require_diagnosis_for_release=True`) explicit Stage-2 authorization via
        `confirm_release(prior_id, scope_id)`.
    """

    def __init__(
        self,
        prior_ids: list[str] | tuple[str, ...],
        scope_ids: list[str] | tuple[str, ...],
        alpha_total: float = 0.05,
        prior_init_prob: float = 0.5,
        mu_0: float = 0.22,
        eta: float = 3.8,
        kappa_0: float = 1.25,
        kappa_1: float = 2.75,
        min_obs_reject: int = 3,
        min_obs_accept: int = 4,
        require_diagnosis_for_release: bool = True,
    ) -> None:
        if not (0.0 < alpha_total < 1.0):
            raise ValueError("alpha_total must be in (0, 1).")
        if not (0.0 < prior_init_prob < 1.0):
            raise ValueError("prior_init_prob must be in (0, 1).")
        if not (0.0 < mu_0 < 1.0):
            raise ValueError("mu_0 must be in (0, 1).")
        if not (0.0 < eta < 1.0 / mu_0):
            raise ValueError("eta must satisfy 0 < eta < 1 / mu_0 for strictly positive betting factor.")
        if kappa_1 <= kappa_0:
            raise ValueError("kappa_1 must exceed kappa_0.")

        self.prior_ids = tuple(prior_ids)
        self.scope_ids = tuple(scope_ids)
        self.alpha_total = float(alpha_total)
        self.n_tests = max(1, len(self.prior_ids) * len(self.scope_ids))
        self.alpha_kj = self.alpha_total / float(self.n_tests)
        self.log_reject_threshold = math.log(1.0 / self.alpha_kj)
        self.prior_init_prob = float(prior_init_prob)
        self.mu_0 = float(mu_0)
        self.eta = float(eta)
        self.kappa_0 = float(kappa_0)
        self.kappa_1 = float(kappa_1)
        self.min_obs_reject = int(min_obs_reject)
        self.min_obs_accept = int(min_obs_accept)
        self.require_diagnosis_for_release = bool(require_diagnosis_for_release)

        self._records: dict[tuple[str, str], _PairValidityRecord] = {}
        for pid in self.prior_ids:
            for sid in self.scope_ids:
                self._records[(pid, sid)] = _PairValidityRecord(
                    prior_id=pid,
                    scope_id=sid,
                    state=ValidityState.UNKNOWN,
                    evidence_score=self.prior_init_prob,
                )

    def _get_record(self, prior_id: str, scope_id: str) -> _PairValidityRecord:
        key = (prior_id, scope_id)
        if key not in self._records:
            raise KeyError(f"Unknown (prior_id, scope_id) pair: {key}")
        return self._records[key]

    def record_shadow_price(self, prior_id: str, scope_id: str, shadow_price: float) -> None:
        """Store Stage-1 shadow price metadata ONLY. Never alters state or evidence."""
        rec = self._get_record(prior_id, scope_id)
        rec.last_shadow_price = max(rec.last_shadow_price, float(shadow_price))

    def get_max_shadow_price(self, prior_id: str, scope_id: str) -> float:
        return self._get_record(prior_id, scope_id).last_shadow_price

    def _ramp_limits(self, center: float, noise_scale: float, tolerance: float) -> tuple[float, float]:
        if not np.isfinite([noise_scale, tolerance]).all() or noise_scale < 0 or tolerance < 0:
            raise ValueError("noise_scale and tolerance must be finite and nonnegative.")
        offset = tolerance + max(center, _NULL_BIAS_MAX - center)
        mad = float(np.clip(noise_scale, 0.05, 0.40))
        sd_ref = max(mad, _NULL_INLIER_SD_MAX)
        # Anchor start above the worst-case bias+tolerance offset by 0.75*sd_ref
        # so the Gaussian null tail stays tight (low mu_b) while moderate invalid signals exceed start!
        start = max(offset + 0.75 * sd_ref, tolerance + self.kappa_0 * sd_ref)
        width = (self.kappa_1 - self.kappa_0) * mad
        return start, width

    def _bounded_bet_null_mean(self, center: float, start: float, width: float, tolerance: float) -> float:
        """Upper bound the conditional mean of one bounded ramp under the composite null."""
        offset = tolerance + max(center, _NULL_BIAS_MAX - center)

        # For t >= |mean| a Gaussian two-sided tail increases with its SD,
        # and for fixed SD increases with |mean|. Integrate its worst tail
        # over t = start + u*width for 0 <= u <= 1 (layer-cake identity).
        def integrated_tail(mean: float) -> float:
            z = (mean - start) / _NULL_INLIER_SD_MAX
            span = width / _NULL_INLIER_SD_MAX
            return (_integrated_normal_cdf(z) - _integrated_normal_cdf(z - span)) / span

        clean_bound = integrated_tail(offset) + integrated_tail(-offset)
        bound = _NULL_CONTAMINATION_MAX + (1.0 - _NULL_CONTAMINATION_MAX) * clean_bound
        return max(1e-4, math.nextafter(bound, 1.0))

    def _bounded_bet(
        self, residual: float, center: float, noise_scale: float, tolerance: float,
    ) -> tuple[float, float]:
        """Return the bounded score and its point-null linear betting factor."""
        start, width = self._ramp_limits(center, noise_scale, tolerance)
        score = float(np.clip((abs(residual - center) - start) / width, 0.0, 1.0))
        null_mean = max(self.mu_0, self._bounded_bet_null_mean(center, start, width, tolerance))
        # Preserve the positive margin 1/eta - mu_0 as calibration increases.
        margin = 1.0 / self.eta - self.mu_0
        return score, (margin + score) / (margin + null_mean)

    def record_pre_batch_diagnostic_score(self, prior_id: str, scope_id: str, score: float) -> None:
        """Record a pre-query diagnostic ramp score observed strictly BEFORE batch b starts."""
        rec = self._get_record(prior_id, scope_id)
        if math.isfinite(score):
            rec.past_diag_scores.append(float(np.clip(score, 0.0, 1.0)))

    def predictable_batch_lambda(
        self, prior_id: str, scope_id: str, null_mean: float,
    ) -> float:
        """Compute strictly F_{b-1}-measurable Kelly-optimal convex-MGF betting parameter lambda_b."""
        rec = self._get_record(prior_id, scope_id)
        mu_b = float(np.clip(null_mean, 1e-4, 0.85))
        past_scores = rec.past_batch_scores + rec.past_diag_scores
        n_past = len(past_scores)
        sum_past = float(sum(past_scores))
        p_hat = (1.5 * 0.78 + sum_past) / (1.5 + float(n_past))
        p_hat = float(np.clip(p_hat, min(mu_b + 0.08, 0.94), 0.94))
        odds_ratio = (p_hat * (1.0 - mu_b)) / max(mu_b * (1.0 - p_hat), 1e-9)
        lam = math.log(max(odds_ratio, 1e-9))
        return float(np.clip(lam, _BATCH_LAMBDA_MIN, _BATCH_LAMBDA_MAX))

    def batch_ramp_parameters(
        self, prior_id: str, scope_id: str, noise_scale: float, tolerance: float = 0.0,
    ) -> tuple[float, float, float]:
        """Freeze predictable (center, start, width) for both the batch fit and its e-factor.

        Before any batch completes, use the minimax bias midpoint 0.5 * _NULL_BIAS_MAX
        (= 0.15), which halves the worst-case bias radius over [0, 0.30] using zero data!
        """
        rec = self._get_record(prior_id, scope_id)
        center = float(np.median(rec.past_locations)) if rec.past_locations else (0.5 * _NULL_BIAS_MAX)
        if len(rec.past_alt_residuals) >= 4:
            scale = estimate_robust_noise_scale(rec.past_alt_residuals)
        else:
            scale = min(float(noise_scale), 0.30)
        scale = float(np.clip(scale, 0.05, 0.40))
        return center, *self._ramp_limits(center, scale, tolerance)

    def batch_betting_parameters(
        self, prior_id: str, scope_id: str, noise_scale: float, tolerance: float = 0.0,
    ) -> tuple[float, float, float, float, float]:
        """Freeze predictable (center, start, width, null_mean, lambda_b) BEFORE batch b starts."""
        center, start, width = self.batch_ramp_parameters(prior_id, scope_id, noise_scale, tolerance)
        null_mean = self._bounded_bet_null_mean(center, start, width, tolerance)
        lam = self.predictable_batch_lambda(prior_id, scope_id, null_mean)
        return center, start, width, null_mean, lam

    def update_composite_null_batch(
        self,
        prior_id: str,
        scope_id: str,
        real_obs_batch: list[ObservationPoint] | tuple[ObservationPoint, ...],
        min_null_residuals: np.ndarray,
        noise_scale: float,
        tolerance: float = 0.0,
        alt_residuals: np.ndarray | None = None,
        frozen_betting_params: tuple[float, float, float, float, float] | None = None,
    ) -> ValidityState:
        """Accumulate one disjoint batch at its globally minimizing null parameter.

        The caller freezes (center, start, width, null_mean, lam) strictly BEFORE
        acquiring the first observation of batch b (F_{b-1}-measurable!) and
        supplies the uncentered residuals y - f(theta_min) at the joint ramp
        minimum. For s in [0,1] and any F_{b-1}-measurable lam > 0,
        exp(lam*s) <= 1 + s*expm1(lam). Thus under every fixed true parameter the
        product of pointwise normalized bets has conditional mean <= 1 given F_{b-1}.
        """
        assert_real_provenance(real_obs_batch)
        rec = self._get_record(prior_id, scope_id)
        residuals = np.asarray(min_null_residuals, dtype=float).ravel()
        n = len(real_obs_batch)
        if residuals.size != n or not np.isfinite(residuals).all():
            raise ValueError("Each batch observation needs one finite minimized null residual.")
        if any(pt.scope_id != scope_id for pt in real_obs_batch):
            raise ValueError("A validity batch must contain only observations from its tested scope.")
        points = {id(pt): pt for pt in real_obs_batch}
        if len(points) != n or any(key in rec.batch_observations for key in points):
            raise ValueError("Validity batches must contain fresh, disjoint observations.")
        alt = None if alt_residuals is None else np.asarray(alt_residuals, dtype=float).ravel()
        if alt is not None and alt.size != n:
            raise ValueError("Each alternative residual must correspond to one real observation.")
        if n == 0:
            return rec.state

        if frozen_betting_params is not None:
            center, start, width, null_mean, lam = frozen_betting_params
        else:
            center, start, width, null_mean, lam = self.batch_betting_parameters(
                prior_id, scope_id, noise_scale, tolerance
            )
        if not np.isfinite([center, start, width, null_mean, lam]).all() or width <= 0 or lam <= 0:
            raise ValueError("Frozen batch betting parameters must be finite with positive width and lambda.")

        total = float(np.clip((np.abs(residuals - center) - start) / width, 0.0, 1.0).sum())
        rec.log_e_reject += lam * total - n * math.log1p(null_mean * math.expm1(lam))
        rec.exceedance_sum += total
        rec.n_obs += n
        rec.batch_observations.update(points)
        rec.past_batch_scores.append(total / float(n))
        rec.past_locations.extend(np.clip(residuals, 0.0, _NULL_BIAS_MAX).tolist())
        if alt is not None:
            rec.past_alt_residuals.extend(alt[np.isfinite(alt)].tolist())
        if rec.n_obs >= self.min_obs_reject and rec.log_e_reject >= self.log_reject_threshold:
            rec.crossing_reached = True
        return self._update_state(rec)

    def update_from_residuals(
        self,
        prior_id: str,
        scope_id: str,
        real_obs: list[ObservationPoint] | tuple[ObservationPoint, ...],
        residuals_under_prior: np.ndarray,
        noise_scale: float,
        tolerance: float = 0.0,
        alt_residuals: np.ndarray | None = None,
    ) -> ValidityState:
        """Update bounded betting e-process from NEW out-of-sample real observations ONLY."""
        # MANDATORY FAIL-CLOSED PROVENANCE GUARD
        assert_real_provenance(real_obs)

        rec = self._get_record(prior_id, scope_id)
        res = np.asarray(residuals_under_prior, dtype=np.float64).ravel()
        if len(real_obs) != res.size:
            raise ValueError(
                f"Length mismatch: len(real_obs)={len(real_obs)} vs residuals={res.size}."
            )
        if res.size == 0:
            return rec.state

        if not np.isfinite(noise_scale) or not np.isfinite(tolerance) or noise_scale < 0 or tolerance < 0:
            raise ValueError("noise_scale and tolerance must be finite and nonnegative.")
        alt = None if alt_residuals is None else np.asarray(alt_residuals, dtype=float).ravel()
        if alt is not None and alt.size != res.size:
            raise ValueError("Each alternative residual must correspond to one real observation.")
        # Use the alternative's empirical scale only after observing its past
        # errors. The current response cannot calibrate its own bet.
        for i, residual in enumerate(res):
            if not np.isfinite(residual):
                continue  # A failed prediction supplies no statistical evidence.
            center = float(np.median(rec.past_locations)) if rec.past_locations else 0.0
            scale = noise_scale
            if len(rec.past_alt_residuals) >= 3:
                scale = max(scale, estimate_robust_noise_scale(rec.past_alt_residuals))
            score, factor = self._bounded_bet(float(residual), center, scale, tolerance)
            rec.log_e_reject += math.log(factor)
            rec.exceedance_sum += score
            rec.n_obs += 1
            rec.past_locations.append(float(np.clip(residual, 0.0, _NULL_BIAS_MAX)))
            if alt is not None and np.isfinite(alt[i]):
                rec.past_alt_residuals.append(float(alt[i]))
            if rec.n_obs >= self.min_obs_reject and rec.log_e_reject >= self.log_reject_threshold:
                rec.crossing_reached = True

        return self._update_state(rec)

    def _update_state(self, rec: _PairValidityRecord) -> ValidityState:
        # Calibrated logistic summary score (strictly diagnostic — NEVER used to bypass crossing!)
        init_logit = math.log(self.prior_init_prob / (1.0 - self.prior_init_prob))
        logit_val = float(np.clip(init_logit - rec.log_e_reject, -12.0, 12.0))
        rec.evidence_score = 1.0 / (1.0 + math.exp(-logit_val))

        if rec.crossing_reached:
            if not self.require_diagnosis_for_release:
                rec.state = ValidityState.INAPPLICABLE
        elif (
            rec.state != ValidityState.INAPPLICABLE
            and not rec.crossing_reached
            and rec.n_obs >= self.min_obs_accept
            and rec.log_e_reject <= -0.75
            and (rec.exceedance_sum / max(rec.n_obs, 1)) <= 0.12
        ):
            rec.state = ValidityState.APPLICABLE

        return rec.state

    def confirm_release(self, prior_id: str, scope_id: str) -> bool:
        """Authorize transition to INAPPLICABLE ONLY if pair's own e-process crossed threshold."""
        rec = self._get_record(prior_id, scope_id)
        if not rec.crossing_reached:
            return False
        rec.state = ValidityState.INAPPLICABLE
        return True

    def has_crossed(self, prior_id: str, scope_id: str) -> bool:
        return self._get_record(prior_id, scope_id).crossing_reached

    def get_state(self, prior_id: str, scope_id: str) -> ValidityState:
        return self._get_record(prior_id, scope_id).state

    def get_posterior(self, prior_id: str, scope_id: str) -> float:
        """Return calibrated logistic evidence score in (0, 1)."""
        return self._get_record(prior_id, scope_id).evidence_score

    def get_log_e_reject(self, prior_id: str, scope_id: str) -> float:
        return self._get_record(prior_id, scope_id).log_e_reject

    def get_n_obs(self, prior_id: str, scope_id: str) -> int:
        return self._get_record(prior_id, scope_id).n_obs

    def is_active(self, prior_id: str, scope_id: str) -> bool:
        """Strict P0-8: NEVER deactivate a constraint while ValidityState == UNKNOWN!"""
        return self._get_record(prior_id, scope_id).state != ValidityState.INAPPLICABLE

    def get_active_mask(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.array([self.is_active(pid, sid) for pid, sid in pairs], dtype=bool)

    def export_posteriors(self) -> dict[str, dict[str, float]]:
        return {
            pid: {sid: round(self._records[(pid, sid)].evidence_score, 6) for sid in self.scope_ids}
            for pid in self.prior_ids
        }

    def export_states(self) -> dict[str, dict[str, ValidityState]]:
        return {
            pid: {sid: self._records[(pid, sid)].state for sid in self.scope_ids}
            for pid in self.prior_ids
        }


# ---------------------------------------------------------------------------
# 3. Three-Stage Conflict Diagnosis & Aufhebung Authorization (P0-9)
# ---------------------------------------------------------------------------


def _huber_rms(residuals: np.ndarray, delta: float) -> float:
    abs_r = np.abs(residuals)
    clipped = np.minimum(abs_r, delta)
    return float(np.sqrt(np.mean(clipped**2))) if abs_r.size > 0 else 0.0


def diagnose_conflict(
    prior: PriorContract,
    scope_id: str,
    shadow_price: float,
    real_obs_in_scope: list[ObservationPoint] | tuple[ObservationPoint, ...],
    residuals_in_scope: np.ndarray,
    noise_scale: float,
    scope_residuals_map: dict[str, np.ndarray],
    tracker_log_e_reject: float,
    alpha_kj: float,
    implementation_check_ok: bool = True,
    mapping_perm_gain: float = 0.0,
    mapping_perm_rms: float | None = None,
    role_mapping_error_detected: bool | None = None,
    lambda_threshold: float = 1e-3,
    min_obs_for_refutation: int = 3,
) -> dict[str, Any]:
    """Run the 3-stage conflict resolution pipeline (P0-9 hardened).

    - Stage 1 enforces exact charter CONJUNCTION:
        `elevated_shadow_price AND empirical_residual_exceeds_noise_floor`.
    - Stage 2 relies ONLY on observable checks (`implementation_check_ok`,
      `mapping_perm_gain` from real feature permutation tests, outlier/bias
      diagnostics, empirical e-process threshold, cross-scope localization).
      NEVER reads `prior.mapping_corrupted`!
    - Stage 3 authorizes release ONLY for this tested `(prior_id, scope_id)` pair
      when its own e-process crossed `log(1 / alpha_kj)` (`omega_out = [scope_id]`),
      never releasing untested tiles!
    """
    assert_real_provenance(real_obs_in_scope)

    res = np.asarray(residuals_in_scope, dtype=np.float64).ravel()
    implementation_check_ok = bool(implementation_check_ok and np.all(np.isfinite(res)))
    res = res[np.isfinite(res)]
    sigma_eff = math.sqrt(max(float(noise_scale) ** 2, 1e-4) + float(prior.tolerance) ** 2)
    log_thresh = math.log(1.0 / max(float(alpha_kj), 1e-12))

    if res.size > 0:
        raw_rms = float(np.sqrt(np.mean(res**2)))
        huber_rms = _huber_rms(res, delta=2.5 * sigma_eff)
        median_abs = float(np.median(np.abs(res)))
        emp_ratio = raw_rms / sigma_eff
        huber_ratio = huber_rms / sigma_eff
        median_ratio = median_abs / sigma_eff
    else:
        raw_rms = huber_rms = median_abs = emp_ratio = huber_ratio = median_ratio = 0.0

    # --- Stage 1: Strict Conjunction Tension Alarm ---
    lambda_elevated = float(shadow_price) >= float(lambda_threshold)
    residual_elevated = emp_ratio > 1.40
    tension_alarm = bool(lambda_elevated and residual_elevated)

    if not tension_alarm and implementation_check_ok:
        return {
            "prior_id": prior.prior_id,
            "scope_id": scope_id,
            "stage1_tension_alarm": False,
            "shadow_price": round(float(shadow_price), 4),
            "empirical_ratio": round(emp_ratio, 4),
            "stage2_cause": DiagnosisCause.INSUFFICIENT_EVIDENCE.value if res.size < min_obs_for_refutation else "none",
            "stage3_authorize_aufhebung": False,
            "omega_in": [],
            "omega_out": [],
            "omega_untested": list(prior.claimed_scopes),
            "recommended_action": "retain",
        }

    # --- Stage 2: Observable 5-Cause Sequential Attribution ---
    cause: DiagnosisCause

    # 2a. Observable implementation check
    if not implementation_check_ok:
        cause = DiagnosisCause.IMPLEMENTATION_ERROR
    else:
        # 2b. Observable role-mapping check (ZERO reading of prior.mapping_corrupted!)
        # Bug 2b fix: a permutation gain >= 0.35 only indicates ROLE_MAPPING_ERROR when
        # the permuted predictor actually explains the data near the noise floor
        # (mapping_perm_rms <= 2.2 * sigma_eff), NOT when swapping features drops a
        # 100-sigma wrong prior from MSE 95 to 60!
        if role_mapping_error_detected is not None:
            role_err = bool(role_mapping_error_detected)
        elif mapping_perm_rms is not None:
            role_err = bool(float(mapping_perm_gain) >= 0.35 and float(mapping_perm_rms) <= 2.2 * sigma_eff)
        else:
            role_err = float(mapping_perm_gain) >= 0.35

        if role_err:
            cause = DiagnosisCause.ROLE_MAPPING_ERROR
        else:
            # 2c. Measurement bias / isolated outlier contamination check
            is_outlier_dominated = (
                res.size >= 4
                and emp_ratio > 1.8 * max(huber_ratio, 1e-6)
                and median_ratio < 1.35
            )
            res_mean = float(np.mean(res)) if res.size > 0 else 0.0
            res_std = float(np.std(res)) if res.size > 1 else 0.0
            # A genuine global additive measurement bias must be near-constant within the scope
            # AND consistent in sign & magnitude across >= 1 other tested scope (never a local
            # structural mismatch that already broke the composite-null bias envelope!).
            other_stats = [
                (float(np.mean(arr[np.isfinite(arr)])), float(np.std(arr[np.isfinite(arr)])))
                for sid, arr in scope_residuals_map.items()
                if sid != scope_id and np.sum(np.isfinite(arr)) >= 2
            ]
            consistent_global_offset = (
                bool(other_stats)
                and all(
                    abs(m - res_mean) <= 0.35 * abs(res_mean) and s <= 1.35 * sigma_eff
                    for m, s in other_stats
                )
            )
            is_additive_bias = (
                res.size >= 5
                and abs(res_mean) > 2.2 * sigma_eff
                and res_std < 0.35 * abs(res_mean)
                and res_std <= 1.35 * sigma_eff
                and (consistent_global_offset or abs(res_mean) <= _NULL_BIAS_MAX + 0.5 * sigma_eff)
            )

            if is_outlier_dominated or is_additive_bias:
                cause = DiagnosisCause.MEASUREMENT_BIAS
            elif res.size < min_obs_for_refutation or tracker_log_e_reject < log_thresh:
                # 2d. Insufficient anytime-valid statistical evidence
                cause = DiagnosisCause.INSUFFICIENT_EVIDENCE
            else:
                # 2e. Distinguish SCOPE_EXCEEDED vs TRUE_REFUTATION using tested scopes ONLY
                tested_valid_other = []
                for sid, s_res in scope_residuals_map.items():
                    if sid == scope_id:
                        continue
                    s_arr = np.asarray(s_res, dtype=np.float64).ravel()
                    if s_arr.size >= 2:
                        s_huber = _huber_rms(s_arr, delta=2.5 * sigma_eff) / sigma_eff
                        if s_huber <= 1.75:
                            tested_valid_other.append(sid)
                if tested_valid_other:
                    cause = DiagnosisCause.SCOPE_EXCEEDED
                else:
                    cause = DiagnosisCause.TRUE_REFUTATION

    # --- Stage 3: Pair-Specific Aufhebung Authorization (NEVER releases untested tiles!) ---
    authorize = (
        cause in (DiagnosisCause.SCOPE_EXCEEDED, DiagnosisCause.TRUE_REFUTATION)
        and tracker_log_e_reject >= log_thresh
        and res.size >= min_obs_for_refutation
    )

    omega_in: list[str] = []
    omega_out: list[str] = [scope_id] if authorize else []
    omega_untested: list[str] = []
    for sid in prior.claimed_scopes:
        if sid == scope_id:
            if not authorize:
                omega_untested.append(sid)
            continue
        s_arr = np.asarray(scope_residuals_map.get(sid, np.array([])), dtype=np.float64).ravel()
        if s_arr.size < 2:
            omega_untested.append(sid)
        else:
            s_huber = _huber_rms(s_arr, delta=2.5 * sigma_eff) / sigma_eff
            if s_huber <= 1.75:
                omega_in.append(sid)
            else:
                # Do NOT release other tiles via this tile's crossing! Keep untested/pending until own crossing.
                omega_untested.append(sid)

    action_map = {
        DiagnosisCause.IMPLEMENTATION_ERROR: "fix_implementation",
        DiagnosisCause.ROLE_MAPPING_ERROR: "remap_roles",
        DiagnosisCause.MEASUREMENT_BIAS: "robust_filter",
        DiagnosisCause.INSUFFICIENT_EVIDENCE: "active_probe",
        DiagnosisCause.SCOPE_EXCEEDED: "aufhebung_split",
        DiagnosisCause.TRUE_REFUTATION: "full_negation_and_replace",
    }

    return {
        "prior_id": prior.prior_id,
        "scope_id": scope_id,
        "stage1_tension_alarm": tension_alarm,
        "shadow_price": round(float(shadow_price), 4),
        "empirical_ratio": round(emp_ratio, 4),
        "huber_ratio": round(huber_ratio, 4),
        "log_e_reject": round(float(tracker_log_e_reject), 4),
        "log_threshold": round(log_thresh, 4),
        "stage2_cause": cause.value,
        "stage3_authorize_aufhebung": bool(authorize),
        "omega_in": omega_in,
        "omega_out": omega_out,
        "omega_untested": omega_untested,
        "recommended_action": action_map[cause],
    }


# ---------------------------------------------------------------------------
# 4. Error-Controlled Multi-Config Joint MI Selection (P0-10 & P1-2)
# ---------------------------------------------------------------------------


_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)  # 12-point Gauss-Legendre on [-1, 1]
_NORM_LOG_2PI = math.log(2.0 * math.pi)


def _eval_gmm_pdf_and_logpdf(
    y: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Gaussian mixture density p(y) and log p(y) stably."""
    # y shape (K,), component arrays shape (C,)
    diff = (y[:, None] - means[None, :]) / stds[None, :]
    log_c = (
        np.log(weights)[None, :]
        - 0.5 * _NORM_LOG_2PI
        - np.log(stds)[None, :]
        - 0.5 * (diff**2)
    )
    max_lc = np.max(log_c, axis=1, keepdims=True)
    log_p = max_lc[:, 0] + np.log(np.sum(np.exp(log_c - max_lc), axis=1))
    return np.exp(log_p), log_p


def _gaussian_mixture_entropy_1d(
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> float:
    """Error-controlled differential entropy H(Y) of a 1D Gaussian mixture (P1-2).

    Split components at gaps between their 16-SD intervals before choosing
    coordinates. The discarded Gaussian tails are below float64 precision
    in the entropy. Within a cluster, check quadrature by halving the panels
    and checking mass, with adaptive integration when refinement disagrees.
    """
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    sd = np.asarray(stds, dtype=np.float64)

    if w.ndim != 1 or mu.shape != w.shape or sd.shape != w.shape:
        raise ValueError("weights, means, and stds must be 1D arrays of identical shape.")
    if np.any(~np.isfinite(w)) or np.any(~np.isfinite(mu)) or np.any(~np.isfinite(sd)):
        raise ValueError("Mixture inputs must be finite.")
    if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("Mixture weights must be non-negative with positive sum.")
    if np.any(sd <= 0.0):
        raise ValueError("Mixture component stds must be strictly positive.")

    active = np.flatnonzero(w > 0.0)
    order = active[np.argsort(mu[active])]
    w = w[order] / float(np.sum(w[order]))
    mu = mu[order]
    sd = sd[order]
    if w.size == 1:
        return 0.5 * (1.0 + _NORM_LOG_2PI) + math.log(sd[0])

    right = np.maximum.accumulate(mu + 16.0 * sd)
    # A broad component farther to the right can bridge two narrower ones.
    left = np.minimum.accumulate((mu - 16.0 * sd)[::-1])[::-1]
    cuts = np.flatnonzero(left[1:] > right[:-1]) + 1
    if not cuts.size:
        return _gaussian_cluster_entropy(w, mu, sd)

    entropy = 0.0
    begin = 0
    for end in (*cuts, w.size):
        mass = float(np.sum(w[begin:end]))
        within = _gaussian_cluster_entropy(w[begin:end] / mass, mu[begin:end], sd[begin:end])
        entropy += mass * (within - math.log(mass))
        begin = end
    return entropy


def _gaussian_cluster_entropy(w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    """Entropy of a connected cluster with normalized weights, in its local units."""
    if w.size == 1 or (np.all(mu == mu[0]) and np.all(sd == sd[0])):
        return 0.5 * (1.0 + _NORM_LOG_2PI) + math.log(sd[0])

    # Subtract a common origin first to retain precision under translation.
    offsets = mu - mu[np.argmax(w)]
    centered = offsets - w @ offsets
    scale = float(np.linalg.norm(np.sqrt(w) * np.hypot(centered, sd)))
    mu = centered / scale
    sd = sd / scale
    log_scale = math.log(scale)
    offsets_sd = np.array([-10, -5, -3, -1.5, -0.5, 0, 0.5, 1.5, 3, 5, 10])
    edges = np.unique((mu[:, None] + sd[:, None] * offsets_sd).ravel())

    def composite(edges: np.ndarray) -> tuple[float, float]:
        half = 0.5 * np.diff(edges)
        mid = edges[:-1] + half
        nodes = (mid[:, None] + half[:, None] * _GL_X).ravel()
        weights = (half[:, None] * _GL_W).ravel()
        pdf, log_pdf = _eval_gmm_pdf_and_logpdf(nodes, w, mu, sd)
        return float(weights @ pdf), -float(weights @ (pdf * log_pdf))

    mass, entropy = composite(edges)
    if abs(mass - 1.0) <= 1e-8:
        refined_edges = np.sort(np.concatenate((edges, edges[:-1] + 0.5 * np.diff(edges))))
        mass_fine, entropy_fine = composite(refined_edges)
        if abs(mass_fine - 1.0) <= 1e-8 and abs(entropy_fine - entropy) <= 1e-8:
            return entropy_fine + log_scale

    def integrand(y: float) -> float:
        pdf, log_pdf = _eval_gmm_pdf_and_logpdf(np.array([y]), w, mu, sd)
        return -float(pdf[0] * log_pdf[0]) if pdf[0] > 0.0 else 0.0

    entropy, error = quad(
        integrand, edges[0], edges[-1], points=edges[1:-1],
        epsabs=1e-8, epsrel=0.0, limit=max(200, 2 * len(edges)),
    )
    if not math.isfinite(entropy) or not math.isfinite(error) or error > 1e-8:
        raise ArithmeticError(f"Mixture entropy quadrature failed its error bound ({error:g}).")
    return entropy + log_scale


def select_joint_mi_experiment(
    candidate_points: list[tuple[np.ndarray, ScopeRegion]],
    predict_means_fn: Callable[[np.ndarray, str], np.ndarray],
    q_constrained: np.ndarray | None = None,
    q_unconstrained: np.ndarray | None = None,
    scope_z_prob: dict[str, float] | None = None,
    noise_std: float = 0.2,
    alt_model_spread: float = 0.0,
    z_configs_by_scope: dict[str, list[tuple[float, np.ndarray, float]]] | None = None,
    q_explore: np.ndarray | None = None,
    eta0_floor: float = 0.0,
    objective_mode: str = "joint",
) -> dict[str, Any]:
    """Select next real experiment maximizing cost-normalized information gain.

    Supports:
    - Multi-configuration `z_configs_by_scope[scope_id]` = list of
      `(prob_z_cfg, Q_M_given_z_cfg, sigma_z_cfg)` (explicitly including the
      all-off configuration `z=0` with floor `eta0` under `Q_explore`!).
    - Backward-compatible binary `(q_constrained, q_unconstrained, scope_z_prob)`.
    - `objective_mode` in `{"joint", "M_only", "z_only"}` so `MetaScheduler`
      genuinely routes active acquisition!

    Strictly filters `scope.is_safe == True` and validates raw MI inequalities
    BEFORE floating-point roundoff clipping (P1-2).
    """
    safe_candidates = [(np.asarray(x, dtype=np.float64), sc) for x, sc in candidate_points if sc.is_safe]
    if not safe_candidates:
        raise ValueError("No independently certified safe candidate regions (scope.is_safe=True) available.")
    if not np.isfinite(noise_std) or noise_std <= 0.0:
        raise ValueError("noise_std must be strictly positive and finite.")
    if not np.isfinite(alt_model_spread) or alt_model_spread < 0.0:
        raise ValueError("alt_model_spread must be non-negative and finite.")

    sigma1 = float(noise_std)
    sigma0 = math.hypot(sigma1, alt_model_spread)

    def _get_configs(scope_id: str) -> list[tuple[float, np.ndarray, float]]:
        if z_configs_by_scope is not None and scope_id in z_configs_by_scope:
            raw_cfgs = z_configs_by_scope[scope_id]
        else:
            if q_constrained is None or q_unconstrained is None:
                raise ValueError("Must supply either z_configs_by_scope or (q_constrained, q_unconstrained).")
            q1 = np.asarray(q_constrained, dtype=np.float64)
            q0 = np.asarray(q_unconstrained, dtype=np.float64)
            p_z1 = float(np.clip((scope_z_prob or {}).get(scope_id, 0.5), 1e-4, 1.0 - 1e-4))
            p_z0 = 1.0 - p_z1
            if eta0_floor > 0.0 and q_explore is not None:
                # Explicitly preserve charter floor eta0 on all-off z=0 with exploration seed Q_explore
                qe = np.asarray(q_explore, dtype=np.float64)
                scale = max(0.0, 1.0 - float(eta0_floor))
                raw_cfgs = [
                    (scale * p_z1, q1, sigma1),
                    (scale * p_z0, q0, sigma0),
                    (float(eta0_floor), qe, sigma0),
                ]
            else:
                raw_cfgs = [(p_z1, q1, sigma1), (p_z0, q0, sigma0)]

        # Validate & normalize configuration probabilities and hypothesis weights
        normed: list[tuple[float, np.ndarray, float]] = []
        total_pz = 0.0
        for pz, qm, sig in raw_cfgs:
            if not np.isfinite(pz) or pz < 0.0:
                raise ValueError("z configuration probability must be finite and non-negative.")
            if not np.isfinite(sig) or sig <= 0.0:
                raise ValueError("z configuration std must be strictly positive and finite.")
            q_arr = np.asarray(qm, dtype=np.float64)
            if np.any(~np.isfinite(q_arr)) or np.any(q_arr < 0.0) or float(np.sum(q_arr)) <= 0.0:
                raise ValueError("Hypothesis distribution Q(M|z) must be finite, non-negative, positive sum.")
            if pz > 0.0:
                normed.append((float(pz), q_arr / float(np.sum(q_arr)), float(sig)))
                total_pz += float(pz)
        if total_pz <= 0.0:
            raise ValueError("Sum of z configuration probabilities must be positive.")
        return [(pz / total_pz, q_arr, sig) for pz, q_arr, sig in normed]

    best_result: dict[str, Any] | None = None
    best_score = -1.0

    for x_vec, scope in safe_candidates:
        cfgs = _get_configs(scope.scope_id)
        n_hyp = cfgs[0][1].size
        means = np.asarray(predict_means_fn(x_vec, scope.scope_id), dtype=np.float64).ravel()
        if means.size != n_hyp or np.any(~np.isfinite(means)):
            raise ValueError("predict_means_fn must return finite array matching hypothesis count.")

        # Build joint mixture over all (M, z_cfg) pairs
        joint_w_list = []
        joint_mu_list = []
        joint_sd_list = []
        h_y_given_mz = 0.0
        h_y_given_z = 0.0
        p_m_marginal = np.zeros(n_hyp, dtype=np.float64)

        for pz, qm, sig in cfgs:
            joint_w_list.append(pz * qm)
            joint_mu_list.append(means)
            joint_sd_list.append(np.full(n_hyp, sig, dtype=np.float64))
            h_y_given_mz += pz * (0.5 * (1.0 + _NORM_LOG_2PI) + math.log(sig))
            h_y_given_z += pz * _gaussian_mixture_entropy_1d(qm, means, np.full(n_hyp, sig, dtype=np.float64))
            p_m_marginal += pz * qm

        joint_w = np.concatenate(joint_w_list)
        joint_mu = np.concatenate(joint_mu_list)
        joint_sd = np.concatenate(joint_sd_list)

        h_y = _gaussian_mixture_entropy_1d(joint_w, joint_mu, joint_sd)

        # Compute H(Y | M) accurately across z configurations sharing each mechanism m
        all_same_sigma = all(sig == cfgs[0][2] for _, _, sig in cfgs)
        if all_same_sigma:
            h_y_given_m = h_y_given_mz
        else:
            h_y_given_m = 0.0
            sigs_arr = np.array([sig for _, _, sig in cfgs], dtype=np.float64)
            for idx_m in range(n_hyp):
                pm = float(p_m_marginal[idx_m])
                if pm == 0.0:
                    continue
                w_z_given_m = np.array([pz * qm[idx_m] for pz, qm, _ in cfgs], dtype=np.float64) / pm
                h_m = _gaussian_mixture_entropy_1d(
                    w_z_given_m,
                    np.full(len(cfgs), means[idx_m], dtype=np.float64),
                    sigs_arr,
                )
                h_y_given_m += pm * h_m

        # Raw MI identities verified BEFORE floating-point roundoff clipping (P1-2)!
        raw_ig_total = h_y - h_y_given_mz
        raw_ig_z = h_y - h_y_given_z
        raw_ig_m = h_y - h_y_given_m

        z_weights = np.array([pz for pz, _, _ in cfgs])
        h_mz, h_m, h_z = (
            -float(np.sum(xlogy(w, w))) for w in (joint_w, p_m_marginal, z_weights)
        )
        for label, information, discrete_entropy in (
            ("(M,z)", raw_ig_total, h_mz), ("M", raw_ig_m, h_m), ("z", raw_ig_z, h_z),
        ):
            if not -1e-6 <= information <= discrete_entropy + 1e-6:
                raise RuntimeError(
                    f"MI quadrature outside discrete entropy bound for {label}: "
                    f"MI={information:g}, H={discrete_entropy:g}."
                )
        if raw_ig_total < max(raw_ig_m, raw_ig_z) - 1e-6:
            raise RuntimeError(
                f"MI chain rule violated: raw_total={raw_ig_total:.6g} < "
                f"max(raw_M={raw_ig_m:.6g}, raw_z={raw_ig_z:.6g})"
            )

        ig_total = max(0.0, min(h_mz, raw_ig_total))
        ig_z = max(0.0, min(ig_total, h_z, raw_ig_z))
        ig_m = max(0.0, min(ig_total, h_m, raw_ig_m))
        ig_m_given_z = max(0.0, ig_total - ig_z)

        cost = max(float(scope.exp_cost), 1e-6)
        if objective_mode == "M_only":
            target_ig = ig_m
        elif objective_mode == "z_only":
            target_ig = ig_z if ig_z > 1e-9 else ig_total
        else:
            target_ig = ig_total
        score = target_ig / cost

        if score > best_score:
            best_score = score
            best_result = {
                "x": tuple(float(v) for v in x_vec),
                "scope_id": scope.scope_id,
                "exp_cost": cost,
                "score": float(score),
                "ig_total": float(ig_total),
                "ig_M": float(ig_m),
                "ig_z": float(ig_z),
                "ig_M_given_z": float(ig_m_given_z),
                "objective_mode": objective_mode,
            }

    assert best_result is not None
    return best_result


# ---------------------------------------------------------------------------
# 5. Scale-Invariant Online Prequential Meta-Scheduler pi_t (v2)
# ---------------------------------------------------------------------------


@dataclass
class MetaScheduler:
    """Scale-invariant online prequential MetaScheduler with v1 decide() compatibility."""

    delta: float = 0.02
    min_gain: float = 1e-4
    lambda_cost: float = 0.02
    trace: list[dict[str, Any]] = field(default_factory=list)
    _deltas_up: list[float] = field(default_factory=list)
    _deltas_down: list[float] = field(default_factory=list)
    _deltas_both: list[float] = field(default_factory=list)
    _deltas_fallback: list[float] = field(default_factory=list)
    _costs: list[float] = field(default_factory=list)

    def decide(
        self,
        step: int,
        s_up: float,
        s_down: float,
        s_both: float,
        note: str = "",
    ) -> str:
        s_up_f = float(s_up)
        s_down_f = float(s_down)
        s_both_f = float(s_both)
        max_single = max(s_up_f, s_down_f)

        if s_both_f > max_single + self.delta and s_both_f > self.min_gain:
            action = "bidirectional"
        elif s_up_f > s_down_f + self.delta and s_up_f > self.min_gain:
            action = "construct"
        elif s_down_f > s_up_f + self.delta and s_down_f > self.min_gain:
            action = "exclude"
        else:
            action = "abstain"

        self.trace.append(
            {
                "step": int(step),
                "S_up": round(s_up_f, 6),
                "S_down": round(s_down_f, 6),
                "S_both": round(s_both_f, 6),
                "action": action,
                "note": note,
            }
        )
        return action

    def record_prequential(
        self,
        ll_con: float,
        ll_all_off: float,
        ll_grammar: float,
        ll_prev: float,
        cost: float,
    ) -> None:
        """Record one strictly pre-query log predictive density comparison."""
        vals = (ll_con, ll_all_off, ll_grammar, ll_prev, cost)
        if not all(math.isfinite(v) for v in vals):
            return
        # Strictly pre-query 50/50 predictive mixture log-density for joint bidirectional score
        # (NEVER hindsight max(ll_con, ll_grammar) after observing y!)
        ll_hi, ll_lo = (ll_con, ll_grammar) if ll_con >= ll_grammar else (ll_grammar, ll_con)
        ll_mix_both = math.log(0.5) + ll_hi + math.log1p(math.exp(ll_lo - ll_hi))
        d_up = float(np.clip(ll_grammar - ll_prev, -10.0, 10.0))
        d_down = float(np.clip(ll_con - ll_all_off, -10.0, 10.0))
        d_both = float(np.clip(ll_mix_both - ll_prev, -10.0, 10.0))
        d_fb = float(np.clip(ll_all_off - ll_con, -10.0, 10.0))
        self._deltas_up.append(d_up)
        self._deltas_down.append(d_down)
        self._deltas_both.append(d_both)
        self._deltas_fallback.append(d_fb)
        self._costs.append(max(float(cost), 0.1))

    @staticmethod
    def _normalized_score(deltas: list[float], mean_cost: float, lam_cost: float) -> float:
        if not deltas:
            return 0.0
        arr = np.asarray(deltas, dtype=np.float64)
        mean_d = float(np.mean(arr))
        sd_d = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
        return mean_d / (sd_d + 0.05) - lam_cost * mean_cost

    def decide_online(
        self,
        step: int,
        has_contested_scope: bool,
        all_scopes_covered: bool,
        can_construct: bool,
        note: str = "",
    ) -> str:
        """Scale-invariant prequential decision rule with contested-scope & data_fallback routing."""
        mean_cost = float(np.mean(self._costs)) if self._costs else 1.0
        s_up = self._normalized_score(self._deltas_up, mean_cost, self.lambda_cost)
        s_down = self._normalized_score(self._deltas_down, mean_cost, self.lambda_cost)
        s_both = self._normalized_score(self._deltas_both, mean_cost, self.lambda_cost)
        s_fallback = self._normalized_score(self._deltas_fallback, mean_cost, 0.0)

        if has_contested_scope:
            action = "exclude"
        elif len(self._deltas_fallback) >= 3 and all_scopes_covered and s_fallback > self.delta:
            action = "data_fallback"
        elif can_construct and s_both > max(s_up, s_down) + self.delta and s_both > self.min_gain:
            action = "bidirectional"
        elif can_construct and s_up > s_down + self.delta and s_up > self.min_gain:
            action = "construct"
        elif s_down > s_up + self.delta and s_down > self.min_gain:
            action = "exclude"
        elif all_scopes_covered and s_fallback > 0.0 and len(self._deltas_fallback) >= 2:
            action = "data_fallback"
        else:
            action = "abstain"

        self.trace.append(
            {
                "step": int(step),
                "S_up": round(s_up, 6),
                "S_down": round(s_down, 6),
                "S_both": round(s_both, 6),
                "S_fallback": round(s_fallback, 6),
                "action": action,
                "note": note,
            }
        )
        return action
