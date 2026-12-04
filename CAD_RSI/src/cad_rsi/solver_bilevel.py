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
   - Out-of-sample, distribution-free bounded linear-betting supermartingale
     e-process valid under arbitrary heavy-tailed / outlier-contaminated nulls
     (`E_{H_0}[e_t | F_{t-1}] <= 1`, anytime-valid by Ville's inequality).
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
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Verified constrained primal SLSQP fallback on the simplex for stiff boundaries."""
    n_hyp = losses.size
    m = G.shape[0]
    log_seed = np.log(seed_probs)

    # Start from LP feasible point blended slightly toward uniform for interior KL stability
    lp_res = linprog(
        c=losses,
        A_ub=G,
        b_ub=eps,
        A_eq=np.ones((1, n_hyp), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not lp_res.success or lp_res.x is None:
        return seed_probs.copy(), np.zeros(m, dtype=np.float64), False

    q0 = np.clip(lp_res.x, 1e-12, 1.0)
    q0 = q0 / float(np.sum(q0))

    def primal_obj(q: np.ndarray) -> float:
        q_safe = np.maximum(q, 1e-15)
        kl = float(np.sum(q_safe * (np.log(q_safe) - log_seed)))
        return float(np.dot(losses, q)) + beta * kl

    def primal_grad(q: np.ndarray) -> np.ndarray:
        q_safe = np.maximum(q, 1e-15)
        return losses + beta * (np.log(q_safe) - log_seed + 1.0)

    constraints = [
        {"type": "eq", "fun": lambda q: float(np.sum(q)) - 1.0, "jac": lambda q: np.ones(n_hyp)},
        {"type": "ineq", "fun": lambda q: eps - G @ q, "jac": lambda q: -G},
    ]
    res = minimize(
        primal_obj,
        q0,
        method="SLSQP",
        jac=primal_grad,
        bounds=[(0.0, 1.0)] * n_hyp,
        constraints=constraints,
        options={"ftol": 1e-13, "maxiter": 400},
    )
    q_opt = np.clip(res.x, 0.0, 1.0)
    q_sum = float(np.sum(q_opt))
    if q_sum <= 0.0 or not np.isfinite(q_sum):
        return q0, np.zeros(m, dtype=np.float64), False
    q_opt = q_opt / q_sum

    # Recover non-negative dual multipliers lambda >= 0 from active KKT stationarity:
    # For support indices i with q_opt[i] > 1e-9:
    #   L_i + beta*(log(q_i) - log(seed_i)) + (G^T lam)_i + nu = 0
    # Subtracting a reference active support index i0 eliminates nu:
    #   (G[:, i] - G[:, i0])^T lam = -(grad_i - grad_i0)
    # Solve non-negative least squares over binding constraints (slack >= -1e-5).
    slack = G @ q_opt - eps
    binding = np.flatnonzero(slack >= -1e-5)
    lam_est = np.zeros(m, dtype=np.float64)
    support = np.flatnonzero(q_opt > 1e-8)
    if binding.size > 0 and support.size >= 2:
        grad_sup = losses[support] + beta * (np.log(q_opt[support]) - log_seed[support])
        ref = 0
        A_rows = (G[binding][:, support] - G[binding][:, support[ref : ref + 1]]).T  # (|sup|, |bind|)
        b_rhs = -(grad_sup - grad_sup[ref])
        # Solve min_{lam >= 0} ||A_rows @ lam - b_rhs||^2 via L-BFGS-B
        def _ls_obj(x_lam: np.ndarray) -> tuple[float, np.ndarray]:
            diff = A_rows @ x_lam - b_rhs
            return 0.5 * float(np.dot(diff, diff)), A_rows.T @ diff

        ls_res = minimize(
            _ls_obj,
            np.zeros(binding.size, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, None)] * binding.size,
            options={"ftol": 1e-15, "gtol": 1e-12},
        )
        lam_est[binding] = np.maximum(ls_res.x, 0.0)

    primal_viol, comp_slack = _kkt_residuals(q_opt, lam_est, G, eps)
    ok = bool(primal_viol <= 1e-6 and comp_slack <= 1e-4)
    return q_opt, lam_est, ok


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

    # Step 1: Exact primal feasibility check via HiGHS LP
    indiv_feasible = bool(np.all(np.min(G, axis=1) <= eps + 1e-12))
    lp_feasible = indiv_feasible
    if lp_feasible:
        lp_res = linprog(
            c=np.zeros(n_hyp, dtype=np.float64),
            A_ub=G,
            b_ub=eps,
            A_eq=np.ones((1, n_hyp), dtype=np.float64),
            b_eq=np.array([1.0], dtype=np.float64),
            bounds=(0.0, 1.0),
            method="highs",
        )
        lp_feasible = bool(lp_res.success)

    # Step 2: Check if unconstrained Gibbs already satisfies all active constraints
    q_unc, _ = _gibbs_from_potentials(log_seed, losses, beta)
    if lp_feasible and bool(np.all(G @ q_unc <= eps + 1e-12)):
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

    # Step 3: Row-scaled concave Lagrangian dual maximization (handles tiny G ~ 1e-6 cleanly!)
    row_scales = np.maximum(np.max(G, axis=1), 1e-12)
    G_scaled = G / row_scales[:, None]
    eps_scaled = eps / row_scales

    def neg_dual_scaled(lam_s: np.ndarray) -> tuple[float, np.ndarray]:
        lam_s = np.maximum(lam_s, 0.0)
        energy = losses + lam_s @ G_scaled
        q, log_z = _gibbs_from_potentials(log_seed, energy, beta)
        neg_d = beta * log_z + float(np.dot(lam_s, eps_scaled))
        grad = eps_scaled - (G_scaled @ q)
        return neg_d, grad

    if not lp_feasible:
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
    lam_s_opt = np.maximum(res.x, 0.0)
    lam_opt = lam_s_opt / row_scales
    q_star, _ = _gibbs_from_potentials(log_seed, losses + lam_opt @ G, beta)
    pv, cs = _kkt_residuals(q_star, lam_opt, G, eps)

    used_fallback = False
    if pv > 1e-6 or cs > 1e-4 or not np.all(np.isfinite(q_star)):
        # Run verified constrained primal SLSQP fallback on the simplex
        q_fb, lam_fb, fb_ok = _primal_slsqp_fallback(losses, seed_probs, G, eps, beta)
        used_fallback = True
        pv_fb, cs_fb = _kkt_residuals(q_fb, lam_fb, G, eps)
        if fb_ok or (pv_fb < pv):
            q_star, lam_opt, pv, cs = q_fb, lam_fb, pv_fb, cs_fb

    lambdas_full[active_idx] = lam_opt
    kkt_ok = bool(
        np.all(np.isfinite(q_star))
        and abs(float(np.sum(q_star)) - 1.0) <= 1e-6
        and pv <= 1e-6
        and cs <= 1e-4
    )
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
    tol_slack: float = 1e-6,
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

    admissible = np.flatnonzero(max_excess_per_hyp <= tol_slack)
    if admissible.size > 0:
        best_local = int(np.argmax(q[admissible]))
        return int(admissible[best_local])

    # If no single hypothesis satisfies every active constraint simultaneously,
    # pick minimum worst-case excess violation (tie-broken by highest Q_star).
    min_exc = float(np.min(max_excess_per_hyp))
    near_min = np.flatnonzero(max_excess_per_hyp <= min_exc + 1e-9)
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


@dataclass
class _PairValidityRecord:
    prior_id: str
    scope_id: str
    state: ValidityState = ValidityState.UNKNOWN
    evidence_score: float = 0.5  # Calibrated logistic summary of log_e_reject (not raw release gate)
    log_e_reject: float = 0.0
    n_obs: int = 0
    exceedance_sum: float = 0.0
    crossing_reached: bool = False
    last_shadow_price: float = 0.0  # Stage-1 diagnostic metadata ONLY; never mutates z!


class SequentialValidityTracker:
    """Multiplicity-controlled anytime-valid bounded betting e-process for z_{k,j}.

    Statistical Guarantee (Distribution-Free Ville's Inequality — P0-8):
      For each NEW out-of-sample real observation residual r_t (predicted by a
      reference frozen BEFORE observing t), compute standardized residual
      u_t = |r_t| / sigma_eff using empirical robust MAD scale + tolerance, and
      bounded exceedance score:
          X_t = clip((u_t - kappa_0) / (kappa_1 - kappa_0), 0, 1) in [0, 1].
      Under the declared robust null H_0: E[X_t | F_{t-1}] <= mu_0 (which holds
      across clean Gaussian, heavy-tailed, AND up to ~15% outlier-corrupted
      regimes LH/LL!), the linear betting factor:
          e_t = 1 + eta * (X_t - mu_0)    with 0 < eta < 1 / mu_0
      satisfies e_t >= 1 - eta*mu_0 > 0 and E_{H_0}[e_t | F_{t-1}] <= 1.
      Hence E_t = prod_{i=1}^t e_i is an exact non-negative supermartingale with:
          P_{H_0}(exists (k,j), t: log E_{k,j,t} >= log(1 / alpha_{k,j})) <= alpha_total.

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
        kappa_0: float = 1.5,
        kappa_1: float = 4.0,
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

        # Empirical effective null scale (noise_scale must be empirically calibrated, e.g. MAD!)
        sigma_eff = math.sqrt(max(float(noise_scale) ** 2, 1e-4) + float(tolerance) ** 2)
        if alt_residuals is not None:
            alt = np.asarray(alt_residuals, dtype=np.float64).ravel()
            if alt.size >= 3:
                alt_mad = estimate_robust_noise_scale(alt, floor=0.05)
                sigma_eff = max(sigma_eff, alt_mad)

        u = np.abs(res) / sigma_eff
        x_bound = np.clip((u - self.kappa_0) / (self.kappa_1 - self.kappa_0), 0.0, 1.0)
        e_factors = 1.0 + self.eta * (x_bound - self.mu_0)
        # Guaranteed strictly positive because 0 < eta * mu_0 < 1
        delta_log_e = float(np.sum(np.log(np.maximum(e_factors, 1e-12))))
        rec.log_e_reject += delta_log_e
        rec.n_obs += int(res.size)
        rec.exceedance_sum += float(np.sum(x_bound))

        # Calibrated logistic summary score (strictly diagnostic — NEVER used to bypass crossing!)
        init_logit = math.log(self.prior_init_prob / (1.0 - self.prior_init_prob))
        logit_val = float(np.clip(init_logit - rec.log_e_reject, -12.0, 12.0))
        rec.evidence_score = 1.0 / (1.0 + math.exp(-logit_val))

        if rec.n_obs >= self.min_obs_reject and rec.log_e_reject >= self.log_reject_threshold:
            rec.crossing_reached = True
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

    if not tension_alarm:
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
        if role_mapping_error_detected is not None:
            role_err = bool(role_mapping_error_detected)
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
            is_additive_bias = (
                res.size >= 5
                and abs(res_mean) > 2.2 * sigma_eff
                and res_std < 0.35 * abs(res_mean)
                and res_std <= 1.35 * sigma_eff
            )
            if is_additive_bias and len(scope_residuals_map) >= 2:
                other_means = [
                    float(np.mean(arr))
                    for sid, arr in scope_residuals_map.items()
                    if sid != scope_id and arr.size >= 2
                ]
                if other_means and all(abs(m) < 0.4 * abs(res_mean) for m in other_means):
                    is_additive_bias = False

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
        "stage1_tension_alarm": True,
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

    Uses multi-scale mode-aligned composite 12-point Gauss-Legendre quadrature
    over every component's local scale `mu_c +/- {0.5, 1, 2, 4, 7} * sd_c`,
    accurately resolving extreme scale ratios (e.g. std 1 vs 100!). Verifies
    probability mass normalization |integral p(y) dy - 1| <= 1e-5 and escalates
    to adaptive `scipy.integrate.quad` if needed.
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

    mask = w > 1e-13
    w = w[mask]
    w = w / float(np.sum(w))
    mu = mu[mask]
    sd = sd[mask]

    if w.size == 1:
        return 0.5 * math.log(2.0 * math.pi * math.e * float(sd[0] ** 2))

    # Build multi-scale breakpoints resolving every component's narrow peak AND wide tails
    offsets = np.array([-8.0, -5.0, -3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 5.0, 8.0], dtype=np.float64)
    raw_pts = (mu[:, None] + sd[:, None] * offsets[None, :]).ravel()
    raw_pts.sort()
    # Deduplicate near-coincident breakpoints while keeping fine scale resolution
    min_gap = max(1e-9, 1e-4 * float(np.min(sd)))
    bps = [float(raw_pts[0])]
    for val in raw_pts[1:]:
        if float(val) - bps[-1] > min_gap:
            bps.append(float(val))
    edges = np.array(bps, dtype=np.float64)
    a = edges[:-1]
    b = edges[1:]
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)

    # Composite Gauss-Legendre nodes & weights: shape (R * 12,)
    y_nodes = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
    q_weights = (half[:, None] * _GL_W[None, :]).ravel()

    p_vals, log_p_vals = _eval_gmm_pdf_and_logpdf(y_nodes, w, mu, sd)
    mass = float(np.dot(q_weights, p_vals))
    entropy = -float(np.dot(q_weights, p_vals * log_p_vals))

    # Verify quadrature accuracy via probability-mass check; escalate to scipy.integrate.quad if off
    if abs(mass - 1.0) > 1e-5 or not math.isfinite(entropy):
        lo = float(np.min(mu - 10.0 * sd))
        hi = float(np.max(mu + 10.0 * sd))
        pts_quad = sorted(set(float(v) for v in mu))

        def _integrand(y_scalar: float) -> float:
            p_s, lp_s = _eval_gmm_pdf_and_logpdf(np.array([y_scalar]), w, mu, sd)
            val = float(p_s[0])
            return -val * float(lp_s[0]) if val > 1e-300 else 0.0

        entropy_q, _ = quad(_integrand, lo, hi, points=pts_quad, epsabs=1e-7, epsrel=1e-7, limit=200)
        return float(entropy_q)

    return entropy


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
    sigma0 = math.sqrt(sigma1**2 + float(alt_model_spread) ** 2)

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
            if pz > 1e-12:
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
            h_y_given_mz += pz * (0.5 * math.log(2.0 * math.pi * math.e * sig**2))
            h_y_given_z += pz * _gaussian_mixture_entropy_1d(qm, means, np.full(n_hyp, sig, dtype=np.float64))
            p_m_marginal += pz * qm

        joint_w = np.concatenate(joint_w_list)
        joint_mu = np.concatenate(joint_mu_list)
        joint_sd = np.concatenate(joint_sd_list)

        h_y = _gaussian_mixture_entropy_1d(joint_w, joint_mu, joint_sd)

        # Compute H(Y | M) accurately across z configurations sharing each mechanism m
        all_same_sigma = all(abs(sig - cfgs[0][2]) < 1e-12 for _, _, sig in cfgs)
        if all_same_sigma:
            h_y_given_m = h_y_given_mz
        else:
            h_y_given_m = 0.0
            sigs_arr = np.array([sig for _, _, sig in cfgs], dtype=np.float64)
            for idx_m in range(n_hyp):
                pm = float(p_m_marginal[idx_m])
                if pm <= 1e-12:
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

        if raw_ig_total < -1e-4 or raw_ig_z < -1e-4 or raw_ig_m < -1e-4:
            raise RuntimeError(
                f"MI quadrature nonnegativity violated: raw_total={raw_ig_total:.6g}, "
                f"raw_M={raw_ig_m:.6g}, raw_z={raw_ig_z:.6g}"
            )
        if raw_ig_total < max(raw_ig_m, raw_ig_z) - 1e-4:
            raise RuntimeError(
                f"MI chain rule violated: raw_total={raw_ig_total:.6g} < "
                f"max(raw_M={raw_ig_m:.6g}, raw_z={raw_ig_z:.6g})"
            )

        ig_total = max(0.0, raw_ig_total)
        ig_z = max(0.0, min(ig_total, raw_ig_z))
        ig_m = max(0.0, min(ig_total, raw_ig_m))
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
# 5. Interpretable v1 3-Way Meta-Scheduler pi_t
# ---------------------------------------------------------------------------


@dataclass
class MetaScheduler:
    """Interpretable v1 3-way meta-scheduler comparing unit-cost held-out gains."""

    delta: float = 0.02
    min_gain: float = 1e-4
    trace: list[dict[str, Any]] = field(default_factory=list)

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
