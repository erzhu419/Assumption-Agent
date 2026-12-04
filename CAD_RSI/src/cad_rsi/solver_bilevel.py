"""Bi-Level Constructive-Admissibility Solver (CAD-RSI v1.0 Minimal Core).

Implements:
1. Inner level: Strictly convex constrained variational / Gibbs optimization over
   finite candidate hypotheses with non-negative violation functionals and exact
   concave Lagrangian dual maximization via L-BFGS-B + analytic gradient.
2. Outer level:
   - Multiplicity-controlled anytime-valid e-process / SPRT sequential validity
     tracker (strictly empirical provenance via `assert_real_provenance`, never
     mutated from shadow prices alone).
   - 3-stage conflict diagnosis pipeline (Stage 1 tension alarm -> Stage 2
     5-cause attribution -> Stage 3 Hegelian Aufhebung authorization).
   - Cost-normalized joint mutual information active experiment selection
     I((M, z); Y_x | D_t) / c_exp(x) strictly inside independently certified
     safe regions, logging ig_total, ig_M, and ig_z separately.
   - Interpretable v1 3-way MetaScheduler pi_t in {construct, exclude,
     bidirectional, abstain}.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.optimize import linprog, minimize

from cad_rsi.types import (
    DiagnosisCause,
    FittedHypothesis,
    ObservationPoint,
    PriorContract,
    ScopeRegion,
    ValidityState,
    assert_real_provenance,
)


# ---------------------------------------------------------------------------
# 1. Inner-Level Constrained Variational / Gibbs Optimization
# ---------------------------------------------------------------------------


def _gibbs_from_potentials(
    log_seed: np.ndarray,
    total_energy: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, float]:
    """Numerically stable Gibbs distribution and log partition function.

    Computes Q_i proportional to exp(log_seed_i - total_energy_i / beta)
    and returns (Q, log_Z) where log_Z = log sum_i exp(log_seed_i - total_energy_i / beta).
    """
    logits = log_seed - total_energy / beta
    max_logit = float(np.max(logits))
    shifted = logits - max_logit
    weights = np.exp(shifted)
    sum_w = float(np.sum(weights))
    if not np.isfinite(sum_w) or sum_w <= 0.0:
        # Fallback to argmax delta if extreme overflow/underflow occurs
        q = np.zeros_like(logits)
        q[int(np.argmax(logits))] = 1.0
        return q, max_logit
    q = weights / sum_w
    log_z = max_logit + math.log(sum_w)
    return q, log_z


def solve_inner_variational(
    losses: np.ndarray,
    seed_probs: np.ndarray,
    violation_matrix: np.ndarray,
    active_mask: np.ndarray,
    tolerances: np.ndarray,
    beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Solve inner constrained variational Gibbs problem.

    Minimizes:
        E_Q[L(h)] + beta * D_KL(Q || Q_seed)
    subject to:
        E_Q[g_k(h)] <= eps_k    for all k with active_mask[k] == True
        Q in Delta(H)

    Parameters
    ----------
    losses : np.ndarray, shape (N,)
        Empirical loss vector L_i across N candidate hypotheses.
    seed_probs : np.ndarray, shape (N,)
        Strictly positive constructive seed probabilities Q_seed_i > 0.
    violation_matrix : np.ndarray, shape (M, N)
        Non-negative constraint violation functionals g_{k,i} >= 0.
        Negative values raise ValueError (no signed cancellation!).
    active_mask : np.ndarray, shape (M,)
        Boolean mask selecting active constraints (z_k = 1).
    tolerances : np.ndarray, shape (M,)
        Non-negative tolerance thresholds eps_k >= 0.
    beta : float
        Strictly positive KL temperature (> 0).

    Returns
    -------
    Q_star : np.ndarray, shape (N,)
        Optimal Gibbs distribution (or minimum-violation saturated tilt if infeasible).
    lambdas : np.ndarray, shape (M,)
        Non-negative dual multipliers (shadow prices); 0.0 for inactive constraints.
    feasible : bool
        True iff the constrained polytope {Q in Delta_N : G_active @ Q <= eps_active}
        is feasible.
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
    if beta <= 0.0 or not np.isfinite(beta):
        raise ValueError("beta must be strictly positive and finite.")

    # Normalize seed probabilities
    seed_probs = seed_probs / float(np.sum(seed_probs))
    log_seed = np.log(seed_probs)

    if violation_matrix.ndim != 2 or violation_matrix.shape[1] != n_hyp:
        raise ValueError(
            f"violation_matrix shape {violation_matrix.shape} incompatible with N={n_hyp}."
        )
    n_con = violation_matrix.shape[0]
    if active_mask.shape != (n_con,) or tolerances.shape != (n_con,):
        raise ValueError("active_mask and tolerances must match violation_matrix.shape[0].")

    # Enforce strict non-negativity of violation functionals (no signed cancellation!)
    if np.any(violation_matrix < -1e-12):
        min_val = float(np.min(violation_matrix))
        raise ValueError(
            f"violation_matrix must be non-negative (no signed cancellation); got min={min_val:.6g}."
        )
    violation_matrix = np.maximum(violation_matrix, 0.0)

    if np.any(tolerances < -1e-12):
        raise ValueError("tolerances must be non-negative.")
    tolerances = np.maximum(tolerances, 0.0)

    lambdas_full = np.zeros(n_con, dtype=np.float64)
    active_idx = np.flatnonzero(active_mask)

    if active_idx.size == 0:
        q_star, _ = _gibbs_from_potentials(log_seed, losses, beta)
        return q_star, lambdas_full, True

    G = violation_matrix[active_idx]  # (m, N)
    eps = tolerances[active_idx]  # (m,)
    m = active_idx.size

    # Step 1: Check primal feasibility explicitly
    # Necessary condition: each individual constraint must have at least one point <= eps_k
    indiv_feasible = bool(np.all(np.min(G, axis=1) <= eps + 1e-10))
    feasible = indiv_feasible
    if feasible and m > 1:
        # Check joint simplex polytope feasibility via exact HiGHS LP
        lp_res = linprog(
            c=np.zeros(n_hyp, dtype=np.float64),
            A_ub=G,
            b_ub=eps + 1e-10,
            A_eq=np.ones((1, n_hyp), dtype=np.float64),
            b_eq=np.array([1.0], dtype=np.float64),
            bounds=(0.0, 1.0),
            method="highs",
        )
        feasible = bool(lp_res.success)

    # Step 2: Check if unconstrained Gibbs already satisfies all active constraints (lambda = 0)
    q_unc, _ = _gibbs_from_potentials(log_seed, losses, beta)
    if feasible and bool(np.all(G @ q_unc <= eps + 1e-10)):
        return q_unc, lambdas_full, True

    # Step 3: Maximize concave Lagrangian dual:
    #   D(lam) = -beta * log sum_i Q_seed_i exp(-(L_i + (lam^T G)_i)/beta) - lam^T eps
    # Minimize f(lam) = -D(lam) with exact analytic gradient:
    #   grad_f(lam) = eps - G @ Q(lam)
    def neg_dual_and_grad(lam: np.ndarray) -> tuple[float, np.ndarray]:
        lam = np.maximum(lam, 0.0)
        energy = losses + lam @ G
        q, log_z = _gibbs_from_potentials(log_seed, energy, beta)
        neg_d = beta * log_z + float(np.dot(lam, eps))
        grad = eps - (G @ q)
        return neg_d, grad

    upper_cap = 1e4
    lam0 = np.zeros(m, dtype=np.float64)
    res = minimize(
        neg_dual_and_grad,
        lam0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, upper_cap)] * m,
        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 300},
    )
    lam_opt = np.maximum(res.x, 0.0)
    q_star, _ = _gibbs_from_potentials(log_seed, losses + lam_opt @ G, beta)

    # If primal problem is feasible on a tight boundary and hit cap 1e4, refine with higher cap
    if feasible and bool(np.any(G @ q_star > eps + 1e-5)) and bool(np.any(lam_opt >= 0.99 * upper_cap)):
        res2 = minimize(
            neg_dual_and_grad,
            lam_opt,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, 1e6)] * m,
            options={"ftol": 1e-14, "gtol": 1e-11, "maxiter": 400},
        )
        lam_opt = np.maximum(res2.x, 0.0)
        q_star, _ = _gibbs_from_potentials(log_seed, losses + lam_opt @ G, beta)

    lambdas_full[active_idx] = lam_opt
    return q_star, lambdas_full, feasible


# ---------------------------------------------------------------------------
# 2. Outer-Level Sequential Validity Tracker (Anytime-Valid E-Process / SPRT)
# ---------------------------------------------------------------------------


@dataclass
class _PairValidityRecord:
    prior_id: str
    scope_id: str
    state: ValidityState = ValidityState.UNKNOWN
    posterior: float = 0.5
    log_e_reject: float = 0.0
    log_e_accept: float = 0.0
    n_obs: int = 0
    trimmed_z2_sum: float = 0.0
    last_shadow_price: float = 0.0  # Stored ONLY as diagnostic metadata; never mutates z!


class SequentialValidityTracker:
    """Multiplicity-controlled anytime-valid e-process / SPRT tracker for z_{k,j}.

    Maintains per-(prior_id, scope_id) ValidityState in {UNKNOWN, APPLICABLE, INAPPLICABLE}
    and Bayesian posterior P(z_{k,j}=1 | D_{1:t}).

    Statistical Guarantee (Theorem 2 / Ville's Inequality):
      For each real observation residual r_t under prior k on scope j, let
      z_t = |r_t| / sigma_eff and s_t = min(z_t^2, c_max).
      Under H_0 (prior valid: r_t ~ N(0, sigma_eff^2)), for 0 < tau < 0.5:
          E_{H_0}[exp(tau * s_t + 0.5 * log(1 - 2*tau))] <= 1.
      Therefore E_t = prod_{i=1}^t exp(tau * s_i + 0.5 * log(1 - 2*tau)) is a valid
      non-negative supermartingale (e-process) with:
          P_{H_0}(exists t >= 1: log E_t >= log(1 / alpha_{k,j})) <= alpha_{k,j},
      where alpha_{k,j} = alpha_total / (K * J), guaranteeing family-wise false
      rejection probability <= alpha_total across all K * J pairs!

    Provenance Law:
      Every empirical update calls `assert_real_provenance(real_obs)` BEFORE touching
      any state. Shadow prices `lambda` NEVER update `z`.
    """

    def __init__(
        self,
        prior_ids: list[str] | tuple[str, ...],
        scope_ids: list[str] | tuple[str, ...],
        alpha_total: float = 0.05,
        prior_init_prob: float = 0.5,
        tau: float = 0.25,
        c_max: float = 9.0,
        min_obs_reject: int = 3,
        min_obs_accept: int = 4,
    ) -> None:
        if not (0.0 < alpha_total < 1.0):
            raise ValueError("alpha_total must be in (0, 1).")
        if not (0.0 < tau < 0.5):
            raise ValueError("tau must be in (0, 0.5) for valid chi-square MGF bound.")
        if not (0.0 < prior_init_prob < 1.0):
            raise ValueError("prior_init_prob must be in (0, 1).")

        self.prior_ids = tuple(prior_ids)
        self.scope_ids = tuple(scope_ids)
        self.alpha_total = float(alpha_total)
        self.n_tests = max(1, len(self.prior_ids) * len(self.scope_ids))
        self.alpha_kj = self.alpha_total / float(self.n_tests)
        self.log_reject_threshold = math.log(1.0 / self.alpha_kj)
        self.prior_init_prob = float(prior_init_prob)
        self.tau = float(tau)
        self.c_max = float(c_max)
        self.mgf_log_norm = 0.5 * math.log(1.0 - 2.0 * self.tau)  # < 0
        self.min_obs_reject = int(min_obs_reject)
        self.min_obs_accept = int(min_obs_accept)

        self._records: dict[tuple[str, str], _PairValidityRecord] = {}
        for pid in self.prior_ids:
            for sid in self.scope_ids:
                self._records[(pid, sid)] = _PairValidityRecord(
                    prior_id=pid,
                    scope_id=sid,
                    state=ValidityState.UNKNOWN,
                    posterior=self.prior_init_prob,
                )

    def _get_record(self, prior_id: str, scope_id: str) -> _PairValidityRecord:
        key = (prior_id, scope_id)
        if key not in self._records:
            raise KeyError(f"Unknown (prior_id, scope_id) pair: {key}")
        return self._records[key]

    def record_shadow_price(self, prior_id: str, scope_id: str, shadow_price: float) -> None:
        """Store Stage-1 shadow price metadata ONLY. Never alters state or posterior."""
        rec = self._get_record(prior_id, scope_id)
        rec.last_shadow_price = float(shadow_price)

    def update_from_residuals(
        self,
        prior_id: str,
        scope_id: str,
        real_obs: list[ObservationPoint] | tuple[ObservationPoint, ...],
        residuals_under_prior: np.ndarray,
        noise_std: float,
        tolerance: float = 0.0,
        alt_residuals: np.ndarray | None = None,
    ) -> ValidityState:
        """Update e-process and Bayesian posterior from REAL observations only.

        Parameters
        ----------
        prior_id : str
        scope_id : str
        real_obs : sequence of ObservationPoint
            Must ALL have DataProvenance.REAL_OBSERVATION (enforced fail-closed).
        residuals_under_prior : np.ndarray, shape (n,)
            Signed or absolute residuals y_t - y_hat_prior(x_t) for the NEW real_obs.
        noise_std : float
            Estimated observation noise standard deviation.
        tolerance : float
            Prior's declared tolerance epsilon_k.
        alt_residuals : np.ndarray, optional
            Residuals of best unconstrained alternative on the same real_obs.
            Used to guard against rejecting a valid prior purely due to unmodeled
            high measurement noise when no alternative fits better.
        """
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

        # Effective null variance accounts for observation noise + prior tolerance
        sigma_eff = math.sqrt(max(float(noise_std) ** 2, 1e-4) + float(tolerance) ** 2)

        # If alternative residuals are provided and indicate higher noise floor than declared
        # (e.g. heavy-tailed/corrupted regime), conservatively inflate sigma_eff slightly
        if alt_residuals is not None:
            alt = np.asarray(alt_residuals, dtype=np.float64).ravel()
            if alt.size == res.size and alt.size >= 3:
                alt_mad = 1.4826 * float(np.median(np.abs(alt)))
                sigma_eff = max(sigma_eff, alt_mad)

        z2 = (res / sigma_eff) ** 2
        s = np.minimum(z2, self.c_max)

        # Supermartingale e-process log increment under H_0:
        #   E[exp(tau * s + 0.5 * log(1 - 2*tau))] <= 1
        # Note: for anytime validity without resetting below 0 on past evidence,
        # accumulate the exact log-product (and keep log_e_reject floored only if
        # using CUSUM? NO: Ville's inequality holds for the exact product E_t without
        # resetting, OR for a mixture/average of e-processes! To keep exact Ville's
        # inequality strictly valid, we accumulate the EXACT log-product without
        # upward flooring, while also maintaining a running average of e-values started
        # at each step — wait: an equally weighted mixture of shifted e-processes is ALSO
        # an exact e-process! Even simpler: exact product log_e_reject = sum delta_log_e.)
        delta_log_e = float(np.sum(self.tau * s + self.mgf_log_norm))
        rec.log_e_reject += delta_log_e

        # Reverse evidence for applicability (when s is consistently small, near <= 1.2)
        # Positive when mean s < 1.35
        delta_log_acc = float(np.sum(0.25 * (1.35 - np.minimum(z2, 4.0))))
        rec.log_e_accept += delta_log_acc

        rec.n_obs += int(res.size)
        rec.trimmed_z2_sum += float(np.sum(s))

        # Bayesian posterior update via log-odds (bounded for numerical stability)
        init_logit = math.log(self.prior_init_prob / (1.0 - self.prior_init_prob))
        # Negative log_e_reject pushes posterior toward 1; positive pushes toward 0
        logit_post = float(np.clip(init_logit - rec.log_e_reject, -12.0, 12.0))
        rec.posterior = 1.0 / (1.0 + math.exp(-logit_post))

        # State transitions
        mean_trimmed_z2 = rec.trimmed_z2_sum / max(rec.n_obs, 1)
        if rec.n_obs >= self.min_obs_reject and rec.log_e_reject >= self.log_reject_threshold:
            rec.state = ValidityState.INAPPLICABLE
        elif (
            rec.state != ValidityState.INAPPLICABLE
            and rec.n_obs >= self.min_obs_accept
            and rec.log_e_reject <= -0.35
            and mean_trimmed_z2 <= 1.85
        ):
            rec.state = ValidityState.APPLICABLE

        return rec.state

    def get_state(self, prior_id: str, scope_id: str) -> ValidityState:
        return self._get_record(prior_id, scope_id).state

    def get_posterior(self, prior_id: str, scope_id: str) -> float:
        return self._get_record(prior_id, scope_id).posterior

    def get_log_e_reject(self, prior_id: str, scope_id: str) -> float:
        return self._get_record(prior_id, scope_id).log_e_reject

    def get_n_obs(self, prior_id: str, scope_id: str) -> int:
        return self._get_record(prior_id, scope_id).n_obs

    def is_active(self, prior_id: str, scope_id: str, prob_threshold: float = 0.25) -> bool:
        """Whether constraint (prior_id, scope_id) should remain active in inner Gibbs."""
        rec = self._get_record(prior_id, scope_id)
        if rec.state == ValidityState.INAPPLICABLE:
            return False
        if rec.state == ValidityState.APPLICABLE:
            return True
        return rec.posterior >= prob_threshold

    def get_active_mask(
        self,
        pairs: list[tuple[str, str]],
        prob_threshold: float = 0.25,
    ) -> np.ndarray:
        return np.array(
            [self.is_active(pid, sid, prob_threshold=prob_threshold) for pid, sid in pairs],
            dtype=bool,
        )

    def export_posteriors(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for pid in self.prior_ids:
            out[pid] = {sid: round(self._records[(pid, sid)].posterior, 6) for sid in self.scope_ids}
        return out

    def export_states(self) -> dict[str, dict[str, ValidityState]]:
        out: dict[str, dict[str, ValidityState]] = {}
        for pid in self.prior_ids:
            out[pid] = {sid: self._records[(pid, sid)].state for sid in self.scope_ids}
        return out


# ---------------------------------------------------------------------------
# 3. Three-Stage Conflict Diagnosis & Aufhebung Authorization
# ---------------------------------------------------------------------------


def _huber_rms(residuals: np.ndarray, delta: float) -> float:
    """Robust Huber-clipped RMS residual."""
    abs_r = np.abs(residuals)
    clipped = np.minimum(abs_r, delta)
    return float(np.sqrt(np.mean(clipped ** 2))) if abs_r.size > 0 else 0.0


def diagnose_conflict(
    prior: PriorContract,
    scope_id: str,
    shadow_price: float,
    real_obs_in_scope: list[ObservationPoint] | tuple[ObservationPoint, ...],
    residuals_in_scope: np.ndarray,
    noise_std: float,
    scope_residuals_map: dict[str, np.ndarray],
    tracker_log_e_reject: float,
    alpha_kj: float,
    implementation_check_ok: bool = True,
    role_mapping_error_detected: bool | None = None,
    role_mapping_check_fn: Callable[[], bool] | None = None,
    lambda_threshold: float = 0.5,
    min_obs_for_refutation: int = 3,
) -> dict[str, Any]:
    """Run the 3-stage conflict resolution pipeline.

    Stage 1 (Tension Alarm):
        Persistent empirical residual beyond noise floor AND/OR elevated shadow
        price triggers investigation (NEVER immediate refutation from lambda alone!).
    Stage 2 (5-Cause Attribution):
        Sequentially tests:
          1. IMPLEMENTATION_ERROR
          2. ROLE_MAPPING_ERROR
          3. MEASUREMENT_BIAS (outlier spike or constant additive offset)
          4. INSUFFICIENT_EVIDENCE (not enough real observations or e-process < 1/alpha_kj)
          5. SCOPE_EXCEEDED (prior holds on >=1 other scope Omega_in, fails on Omega_out)
          6. TRUE_REFUTATION (prior fails globally across all observed scopes)
    Stage 3 (Aufhebung Authorization):
        Authorizes scope-splitting Aufhebung (Preservation on Omega_in, Negation on
        Omega_out, Elevation) ONLY when Stage 2 returns SCOPE_EXCEEDED or TRUE_REFUTATION
        AND the anytime-valid e-process exceeds log(1 / alpha_kj).
    """
    # Strict provenance check on real observations
    assert_real_provenance(real_obs_in_scope)

    res = np.asarray(residuals_in_scope, dtype=np.float64).ravel()
    sigma_eff = math.sqrt(max(float(noise_std) ** 2, 1e-4) + float(prior.tolerance) ** 2)
    log_thresh = math.log(1.0 / max(float(alpha_kj), 1e-12))

    if res.size > 0:
        raw_rms = float(np.sqrt(np.mean(res ** 2)))
        huber_rms = _huber_rms(res, delta=2.5 * sigma_eff)
        median_abs = float(np.median(np.abs(res)))
        emp_ratio = raw_rms / sigma_eff
        huber_ratio = huber_rms / sigma_eff
        median_ratio = median_abs / sigma_eff
    else:
        raw_rms = 0.0
        huber_rms = 0.0
        median_abs = 0.0
        emp_ratio = 0.0
        huber_ratio = 0.0
        median_ratio = 0.0

    # --- Stage 1: Tension Alarm ---
    # Shadow price alone NEVER refutes, but combined with elevated residual it triggers Stage 2.
    lambda_elevated = float(shadow_price) >= float(lambda_threshold)
    empirical_tension = (emp_ratio > 1.45) or (tracker_log_e_reject >= 0.5 * log_thresh)
    tension_alarm = bool((lambda_elevated and emp_ratio > 1.2) or empirical_tension)

    if not tension_alarm:
        return {
            "prior_id": prior.prior_id,
            "scope_id": scope_id,
            "stage1_tension_alarm": False,
            "shadow_price": round(float(shadow_price), 4),
            "empirical_ratio": round(emp_ratio, 4),
            "stage2_cause": DiagnosisCause.INSUFFICIENT_EVIDENCE.value if res.size < min_obs_for_refutation else "none",
            "stage3_authorize_aufhebung": False,
            "omega_in": list(prior.claimed_scopes),
            "omega_out": [],
            "recommended_action": "retain",
        }

    # --- Stage 2: 5-Cause Sequential Attribution ---
    cause: DiagnosisCause

    # 2a. Implementation error check
    if not implementation_check_ok:
        cause = DiagnosisCause.IMPLEMENTATION_ERROR
    else:
        # 2b. Variable / role mapping error check
        if role_mapping_error_detected is None:
            if role_mapping_check_fn is not None:
                role_err = bool(role_mapping_check_fn())
            else:
                role_err = bool(prior.mapping_corrupted)
        else:
            role_err = bool(role_mapping_error_detected)

        if role_err:
            cause = DiagnosisCause.ROLE_MAPPING_ERROR
        else:
            # 2c. Measurement bias / outlier contamination check
            # Case i: Isolated outliers inflate raw MSE while majority (median/Huber) stays clean
            is_outlier_dominated = (
                res.size >= 4
                and emp_ratio > 1.8 * max(huber_ratio, 1e-6)
                and median_ratio < 1.35
            )
            # Case ii: Constant additive measurement bias (low spread around a nonzero mean offset)
            res_mean = float(np.mean(res)) if res.size > 0 else 0.0
            res_std = float(np.std(res)) if res.size > 1 else 0.0
            is_additive_bias = (
                res.size >= 5
                and abs(res_mean) > 2.2 * sigma_eff
                and res_std < 0.35 * abs(res_mean)
                and res_std <= 1.35 * sigma_eff
            )
            # Check if bias is ALSO uniform across other scopes (measurement sensor offset)
            if is_additive_bias and len(scope_residuals_map) >= 2:
                other_means = [
                    float(np.mean(arr))
                    for sid, arr in scope_residuals_map.items()
                    if sid != scope_id and arr.size >= 2
                ]
                # If other scopes have near-zero residuals, it's a localized scope effect, not global bias
                if other_means and all(abs(m) < 0.4 * abs(res_mean) for m in other_means):
                    is_additive_bias = False

            if is_outlier_dominated or is_additive_bias:
                cause = DiagnosisCause.MEASUREMENT_BIAS
            elif res.size < min_obs_for_refutation or tracker_log_e_reject < log_thresh:
                # 2d. Insufficient statistical evidence under multiplicity-controlled e-process
                cause = DiagnosisCause.INSUFFICIENT_EVIDENCE
            else:
                # 2e. Distinguish SCOPE_EXCEEDED vs TRUE_REFUTATION across scopes
                omega_in_check: list[str] = []
                omega_out_check: list[str] = []
                for sid, s_res in scope_residuals_map.items():
                    s_arr = np.asarray(s_res, dtype=np.float64).ravel()
                    if s_arr.size == 0:
                        continue
                    s_huber = _huber_rms(s_arr, delta=2.5 * sigma_eff) / sigma_eff
                    if sid == scope_id or s_huber > 1.75:
                        omega_out_check.append(sid)
                    else:
                        omega_in_check.append(sid)

                if len(omega_in_check) >= 1:
                    cause = DiagnosisCause.SCOPE_EXCEEDED
                else:
                    cause = DiagnosisCause.TRUE_REFUTATION

    # --- Stage 3: Aufhebung Authorization ---
    omega_in: list[str] = []
    omega_out: list[str] = []
    for sid in prior.claimed_scopes:
        s_arr = np.asarray(scope_residuals_map.get(sid, np.array([])), dtype=np.float64).ravel()
        if sid == scope_id:
            if cause in (DiagnosisCause.SCOPE_EXCEEDED, DiagnosisCause.TRUE_REFUTATION):
                omega_out.append(sid)
            else:
                omega_in.append(sid)
        elif s_arr.size >= 2:
            s_huber = _huber_rms(s_arr, delta=2.5 * sigma_eff) / sigma_eff
            if s_huber > 1.75 and cause in (DiagnosisCause.SCOPE_EXCEEDED, DiagnosisCause.TRUE_REFUTATION):
                omega_out.append(sid)
            else:
                omega_in.append(sid)
        else:
            if cause == DiagnosisCause.TRUE_REFUTATION:
                omega_out.append(sid)
            else:
                omega_in.append(sid)

    authorize = (
        cause in (DiagnosisCause.SCOPE_EXCEEDED, DiagnosisCause.TRUE_REFUTATION)
        and tracker_log_e_reject >= log_thresh
        and res.size >= min_obs_for_refutation
    )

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
        "recommended_action": action_map[cause],
    }


# ---------------------------------------------------------------------------
# 4. Joint Mutual Information Active Experiment Selection
# ---------------------------------------------------------------------------


_GH_X, _GH_W = np.polynomial.hermite.hermgauss(9)
_GH_STD_NODES = _GH_X * math.sqrt(2.0)  # For standard normal Z ~ N(0, 1)
_GH_STD_WEIGHTS = _GH_W / math.sqrt(math.pi)  # Sums to 1.0


def _gaussian_mixture_entropy_1d(
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> float:
    """Accurate, deterministic differential entropy H(Y) of a 1D Gaussian mixture.

    Uses 9-point Gauss-Hermite quadrature over each mixture component:
        H(Y) = - sum_c w_c E_{Z~N(0,1)}[ log p(mu_c + std_c * Z) ]
    """
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    sd = np.maximum(np.asarray(stds, dtype=np.float64), 1e-6)

    mask = w > 1e-12
    if not np.any(mask):
        return 0.5 * math.log(2.0 * math.pi * math.e * 1e-12)
    w = w[mask]
    w = w / float(np.sum(w))
    mu = mu[mask]
    sd = sd[mask]

    if w.size == 1:
        return 0.5 * math.log(2.0 * math.pi * math.e * float(sd[0] ** 2))

    # Sample points y_{c, q} = mu_c + sd_c * node_q, shape (C, Q)
    y_pts = mu[:, None] + sd[:, None] * _GH_STD_NODES[None, :]  # (C, Q)
    # Evaluate log p(y_{c, q}) across all mixture components k:
    # diff shape (C, Q, C)
    diff = (y_pts[:, :, None] - mu[None, None, :]) / sd[None, None, :]
    log_comp = (
        np.log(w)[None, None, :]
        - 0.5 * math.log(2.0 * math.pi)
        - np.log(sd)[None, None, :]
        - 0.5 * (diff ** 2)
    )
    max_lc = np.max(log_comp, axis=2, keepdims=True)
    log_p = max_lc[:, :, 0] + np.log(np.sum(np.exp(log_comp - max_lc), axis=2))
    # Expected -log p(Y)
    entropy = -float(np.sum(w[:, None] * _GH_STD_WEIGHTS[None, :] * log_p))
    return entropy


def select_joint_mi_experiment(
    candidate_points: list[tuple[np.ndarray, ScopeRegion]],
    predict_means_fn: Callable[[np.ndarray, str], np.ndarray],
    q_constrained: np.ndarray,
    q_unconstrained: np.ndarray,
    scope_z_prob: dict[str, float],
    noise_std: float,
    alt_model_spread: float = 0.0,
) -> dict[str, Any]:
    """Select next real experiment maximizing cost-normalized joint MI:

        x* = argmax_{x in X_safe} I((M, z); Y_x | D_t) / c_exp(x)

    Strictly filters candidate points to `scope.is_safe == True`.
    Logs `ig_total = I((M, z); Y_x)`, `ig_M = I(M; Y_x)`, `ig_z = I(z; Y_x)`,
    and `ig_M_given_z = I(M; Y_x | z)` separately so there is ZERO double-counting.

    Parameters
    ----------
    candidate_points : list of (x_vec, ScopeRegion)
        Pool of candidate query points and their scope regions.
    predict_means_fn : callable(x_vec, scope_id) -> np.ndarray of shape (N,)
        Returns predictive means of the N candidate hypotheses at x_vec (theory
        simulation is permitted here strictly for planning, never empirical update!).
    q_constrained : np.ndarray, shape (N,)
        Posterior over hypotheses M given z=1 (prior valid on scope).
    q_unconstrained : np.ndarray, shape (N,)
        Posterior over hypotheses M given z=0 (prior invalid on scope).
    scope_z_prob : dict[str, float]
        Per-scope posterior probability P(z_j = 1 | D_t).
    noise_std : float
        Observation noise std sigma.
    alt_model_spread : float
        Optional additional epistemic predictive std under z=0 (default 0.0).

    Returns
    -------
    dict with keys:
        x, scope_id, exp_cost, score, ig_total, ig_M, ig_z, ig_M_given_z
    """
    safe_candidates = [(np.asarray(x, dtype=np.float64), sc) for x, sc in candidate_points if sc.is_safe]
    if not safe_candidates:
        raise ValueError("No independently certified safe candidate regions (scope.is_safe=True) available.")

    q1 = np.asarray(q_constrained, dtype=np.float64)
    q0 = np.asarray(q_unconstrained, dtype=np.float64)
    q1 = np.maximum(q1, 0.0)
    q0 = np.maximum(q0, 0.0)
    q1 = q1 / max(float(np.sum(q1)), 1e-12)
    q0 = q0 / max(float(np.sum(q0)), 1e-12)

    sigma1 = max(float(noise_std), 1e-3)
    sigma0 = math.sqrt(sigma1 ** 2 + max(float(alt_model_spread), 0.0) ** 2)
    h_y_given_m_z1 = 0.5 * math.log(2.0 * math.pi * math.e * sigma1 ** 2)
    h_y_given_m_z0 = 0.5 * math.log(2.0 * math.pi * math.e * sigma0 ** 2)

    best_result: dict[str, Any] | None = None
    best_score = -1.0

    for x_vec, scope in safe_candidates:
        means = np.asarray(predict_means_fn(x_vec, scope.scope_id), dtype=np.float64).ravel()
        if means.size != q1.size:
            raise ValueError("predict_means_fn output length must match hypothesis distribution length.")

        p_z1 = float(np.clip(scope_z_prob.get(scope.scope_id, 0.5), 1e-4, 1.0 - 1e-4))
        p_z0 = 1.0 - p_z1

        # Joint mixture over (M, z)
        joint_w = np.concatenate([p_z1 * q1, p_z0 * q0])
        joint_mu = np.concatenate([means, means])
        joint_sd = np.concatenate([
            np.full(means.size, sigma1, dtype=np.float64),
            np.full(means.size, sigma0, dtype=np.float64),
        ])

        h_y = _gaussian_mixture_entropy_1d(joint_w, joint_mu, joint_sd)
        h_y_given_mz = p_z1 * h_y_given_m_z1 + p_z0 * h_y_given_m_z0

        # Conditional entropies given z=1 and z=0
        h_y_given_z1 = _gaussian_mixture_entropy_1d(q1, means, np.full(means.size, sigma1))
        h_y_given_z0 = _gaussian_mixture_entropy_1d(q0, means, np.full(means.size, sigma0))
        h_y_given_z = p_z1 * h_y_given_z1 + p_z0 * h_y_given_z0

        # Marginal posterior over M and H(Y | M)
        p_m = p_z1 * q1 + p_z0 * q0
        if abs(sigma0 - sigma1) < 1e-12:
            h_y_given_m = h_y_given_mz
        else:
            # H(Y | M=m) = entropy of 2-component mixture over z given M=m
            h_y_given_m = 0.0
            for idx in range(means.size):
                if p_m[idx] <= 1e-12:
                    continue
                w_z_given_m = np.array([p_z1 * q1[idx], p_z0 * q0[idx]], dtype=np.float64) / p_m[idx]
                h_m = _gaussian_mixture_entropy_1d(
                    w_z_given_m,
                    np.array([means[idx], means[idx]], dtype=np.float64),
                    np.array([sigma1, sigma0], dtype=np.float64),
                )
                h_y_given_m += float(p_m[idx]) * h_m

        # Information decomposition (clamped at 0 for floating-point safety)
        ig_total = max(0.0, h_y - h_y_given_mz)
        ig_z = max(0.0, min(ig_total, h_y - h_y_given_z))
        ig_m = max(0.0, min(ig_total, h_y - h_y_given_m))
        ig_m_given_z = max(0.0, ig_total - ig_z)

        cost = max(float(scope.exp_cost), 1e-6)
        score = ig_total / cost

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
            }

    assert best_result is not None
    return best_result


# ---------------------------------------------------------------------------
# 5. Interpretable v1 3-Way Meta-Scheduler pi_t
# ---------------------------------------------------------------------------


@dataclass
class MetaScheduler:
    """Interpretable v1 3-way meta-scheduler comparing unit-cost marginal gains.

    Decision rule (Charter Section 2.3):
        - "bidirectional" if S_both > max(S_up, S_down) + delta and S_both > min_gain
        - "construct"     if S_up   > S_down + delta            and S_up   > min_gain
        - "exclude"       if S_down > S_up   + delta            and S_down > min_gain
        - "abstain"       otherwise (insufficient evidence / tie within delta)
    """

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
