"""Exact Schur-Complement / Profiled-Ridge Matrix Forensics (Round 2 Priority 1 / R1-P0-02).

Read-only mathematical and empirical forensics on the frozen internal `prog` (P2) and
external `SyGuS-Comp 2019 PBE_SLIA` (P4) offline design matrices for `NormalizedContinualPolicy`.

Exact Block-Ridge & Schur-Complement Identity
---------------------------------------------
In `NormalizedContinualPolicy`, concatenated features `Z = [X, P]` (base `X` in R^d, proof
vector `P` in R^p with `P_U == 0` identically on unrefuted rows `U`, and `y_R == 0` by C0
soundness on refuted rows `R`), positive sample weights `W = diag(w)`, prior `[0_d; alpha_0]`,
and total penalty `lam = norm_l2 * (sum(w_U) + sum(w_R))` solve:

    (Z^T W Z + lam I_{d+p}) [beta; alpha] = Z^T W y + lam [0_d; alpha_0].

Eliminating the nuisance proof-kind vector `alpha` from the lower block (`P_U = 0, y_R = 0`):

    (P_R^T W_R P_R + lam I_p) alpha = lam alpha_0 - P_R^T W_R X_R beta
    => alpha(beta) = M_alpha^{-1} (lam alpha_0 - P_R^T W_R X_R beta),
       where M_alpha = P_R^T W_R P_R + lam I_p > 0.

Substituting into the upper block yields the exact profiled-ridge equation:

    (H_U + Q_R) beta = X_U^T W_U y_U - X_R^T S_R P_R alpha_0,

where:
  - H_U = X_U^T W_U X_U + lam I_d > 0,
  - S_R = W_R - W_R P_R M_alpha^{-1} P_R^T W_R >= 0  (PSD within-proof-kind centering operator),
  - Q_R = X_R^T S_R X_R >= 0                         (PSD anisotropic shrinkage matrix),
  - Exact cross-term algebraic identity:
      lam * W_R P_R M_alpha^{-1}
        = W_R P_R (I_p - M_alpha^{-1} P_R^T W_R P_R)
        = (W_R - W_R P_R M_alpha^{-1} P_R^T W_R) P_R
        = S_R P_R,
    hence `lam * X_R^T W_R P_R M_alpha^{-1} alpha_0 == X_R^T S_R P_R alpha_0` identically!

This decomposes the joint solution into three exact, interpretable mechanisms relative to B01:
  1. Penalty-scaling shift : `beta_B01 (lam_U)` -> `beta_U_matched_lam (lam)`
  2. Anisotropic shrinkage : `beta_U_matched_lam` -> `beta_ZeroW0 = (H_U + Q_R)^{-1} H_U beta_U_matched_lam`
  3. Signed-prior shift    : `delta_alpha0 = -(H_U + Q_R)^{-1} X_R^T S_R P_R alpha_0`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse.linalg as spla

from .dir_a_continual_policy import (
    FamilyAdapter,
    NormalizedContinualPolicy,
    Step1LoggedTransition,
    _PROG_PROOF_KINDS,
    _proof_kind_vec,
    collect_step1_offline_archive,
    verify_step1_archive_contract,
)
from .dpdt_v2_native_prog_stage3 import (
    ALL_STAGE3_REGIMES,
    generate_stage3_native_prog_stream,
)
from .dpdt_v2_p1_p2_attribution import _step1_target_weight
from .external_sygus_slia_p4 import (
    P4_EXTERNAL_REGIMES,
    PreparedSLIATask,
    SLIA_BASE_FEAT_DIM,
    SLIA_PROOF_DIM,
    SLIA_PROOF_KINDS,
    collect_slia_offline_archive,
    prepare_sygus_slia_corpus,
    screen_slia_c0,
    slia_proof_vec,
    verify_slia_candidate,
)

DEFAULT_PROG_FORENSICS_SEEDS: Tuple[int, ...] = tuple(range(5000, 5008))
DEFAULT_SLIA_FORENSICS_SEEDS: Tuple[int, ...] = tuple(range(6000, 6008))


@dataclass(frozen=True)
class EvalUnrefutedPool:
    """Pre-online-update unrefuted candidate pool for evaluating offline-fitted rankers."""

    pool_id: str
    X_unref: np.ndarray                         # shape (m_unref, d)
    pass_mask: np.ndarray                       # shape (m_unref,), bool
    tie_keys: Tuple[Tuple[int, int], ...]       # (-ck0, -ck1) matching tie-break rule
    budget: int


@dataclass(frozen=True)
class OfflineDesignBundle:
    """Exact offline design matrices partitioned into unrefuted `U` and C0-refuted `R`."""

    domain: str
    seed: int
    regime: str
    norm_l2: float
    base_dim: int
    proof_dim: int
    proof_dim_names: Tuple[str, ...]
    X_U: np.ndarray
    P_U: np.ndarray
    y_U: np.ndarray
    w_U: np.ndarray
    pass_mask_U: np.ndarray
    X_R: np.ndarray
    P_R: np.ndarray
    y_R: np.ndarray
    w_R: np.ndarray
    proof_kinds_R: Tuple[str, ...]
    eval_pools: Tuple[EvalUnrefutedPool, ...] = ()


def _safe_cosine(u: np.ndarray, v: np.ndarray) -> Optional[float]:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu <= 1e-15 or nv <= 1e-15:
        return None
    return float(np.clip(float(u @ v) / (nu * nv), -1.0, 1.0))


def exact_min_eig_centering_operator(
    S_R: np.ndarray,
    P_R: np.ndarray,
    w_R: np.ndarray,
    lam: float,
    *,
    dense_cutoff: int = 400,
) -> float:
    """Compute the exact minimum eigenvalue of `S_R = W_R - W_R P_R M_alpha^{-1} P_R^T W_R`.

    - For `n_R <= dense_cutoff`: uses full symmetric `np.linalg.eigvalsh(S_R)`.
    - For uniform positive weights `w_R == c * 1` (the exact case for all Step-1/P2/P4 offline
      archives where every refuted row has `w_i == 1.0`): uses the exact orthogonal SVD spectral
      decomposition `S_R = c (I - U U^T) + U diag(c * lam / (c * sigma_j^2 + lam)) U^T`, which
      matches `np.linalg.eigvalsh(S_R)` to `< 1e-15` in O(n_R * p^2) time instead of O(n_R^3).
    - For large `n_R > dense_cutoff` with heterogeneous weights: uses Lanczos `eigsh(..., which='SA')`.
    """
    n_r = int(S_R.shape[0])
    if n_r == 0:
        return 0.0
    if n_r <= dense_cutoff:
        return float(np.linalg.eigvalsh(S_R)[0])

    w_min = float(np.min(w_R))
    w_max = float(np.max(w_R))
    if w_min > 0.0 and (w_max - w_min) <= 1e-14 * max(1.0, w_max):
        c = 0.5 * (w_min + w_max)
        svals = np.linalg.svd(P_R, compute_uv=False)
        eig_candidates = [float((c * lam) / (c * float(sv * sv) + lam)) for sv in svals]
        if n_r > int(P_R.shape[1]):
            eig_candidates.append(c)
        return float(min(eig_candidates))

    val = spla.eigsh(S_R, k=1, which="SA", return_eigenvectors=False)
    return float(val[0])


def _fit_reference_policy_from_rows(
    X_U: np.ndarray,
    y_U: np.ndarray,
    w_U: np.ndarray,
    X_R: np.ndarray,
    P_R: np.ndarray,
    w_R: np.ndarray,
    *,
    norm_l2: float,
    keep_refuted: bool,
    use_proof_vec: bool,
    alpha_0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fit exact `NormalizedContinualPolicy` using its native normal-equation & `refit()` path."""
    d = int(X_U.shape[1])
    p = int(P_R.shape[1])
    dim = d + (p if use_proof_vec else 0)
    prior_w0: Optional[np.ndarray] = None
    if use_proof_vec and alpha_0 is not None:
        prior_w0 = np.concatenate([np.zeros(d, dtype=np.float64), alpha_0.astype(np.float64)])

    pol = NormalizedContinualPolicy(feat_dim=dim, norm_l2=norm_l2, prior_w0=prior_w0)
    if X_U.shape[0] > 0:
        Z_U = np.hstack([X_U, np.zeros((X_U.shape[0], p), dtype=np.float64)]) if use_proof_vec else X_U
        pol.XtX_off += (Z_U.T * w_U) @ Z_U
        pol.Xty_off += Z_U.T @ (w_U * y_U)
        pol.sw_off += float(np.sum(w_U))
    if keep_refuted and X_R.shape[0] > 0:
        Z_R = np.hstack([X_R, P_R]) if use_proof_vec else X_R
        pol.XtX_off += (Z_R.T * w_R) @ Z_R
        # y_R == 0 identically on certified refutations
        pol.sw_off += float(np.sum(w_R))
    pol._dirty = True
    pol.refit()
    return pol.w.copy()


def _eval_top_b_hits(beta: np.ndarray, pools: Sequence[EvalUnrefutedPool]) -> int:
    """Count tasks solved within Top-B unrefuted candidates under exact tie-breaking."""
    hits = 0
    for ep in pools:
        m = int(ep.X_unref.shape[0])
        if m == 0:
            continue
        scores = ep.X_unref @ beta
        order = sorted(
            range(m),
            key=lambda i: (float(scores[i]), ep.tie_keys[i][0], ep.tie_keys[i][1]),
            reverse=True,
        )
        top_idx = order[: min(ep.budget, m)]
        if bool(np.any(ep.pass_mask[top_idx])):
            hits += 1
    return hits


def _build_eval_top_b_summary(
    betas_by_arm: Dict[str, np.ndarray],
    pools: Sequence[EvalUnrefutedPool],
) -> Optional[Dict[str, Any]]:
    """Build explicit Top-B pre-online diagnostic reporting BOTH full-task and nonempty-admitted denominators."""
    if not pools:
        return None
    n_total = len(pools)
    n_nonempty = sum(1 for ep in pools if int(ep.X_unref.shape[0]) > 0)
    hits_by_arm = {arm: _eval_top_b_hits(beta, pools) for arm, beta in betas_by_arm.items()}
    return {
        "n_total_tasks": int(n_total),
        "n_nonempty_admitted": int(n_nonempty),
        "n_empty_admitted": int(n_total - n_nonempty),
        "solved_counts": hits_by_arm,
        "solve_rate_all_tasks": {
            arm: (float(hits / n_total) if n_total > 0 else None)
            for arm, hits in hits_by_arm.items()
        },
        "solve_rate_nonempty_admitted": {
            arm: (float(hits / n_nonempty) if n_nonempty > 0 else None)
            for arm, hits in hits_by_arm.items()
        },
    }


def compute_schur_profiled_ridge(
    bundle: OfflineDesignBundle,
    alpha_0: np.ndarray,
    *,
    orig_theta_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact Schur-complement profiled ridge and verify all algebraic & PSD invariants."""
    X_U, P_U, y_U, w_U = bundle.X_U, bundle.P_U, bundle.y_U, bundle.w_U
    X_R, P_R, y_R, w_R = bundle.X_R, bundle.P_R, bundle.y_R, bundle.w_R
    d = int(bundle.base_dim)
    p = int(bundle.proof_dim)
    alpha_0 = np.asarray(alpha_0, dtype=np.float64)
    if alpha_0.shape != (p,):
        raise ValueError(f"Expected alpha_0 shape {(p,)}, got {alpha_0.shape}")

    # Verify structural block assumptions: P_U == 0 and y_R == 0
    p_u_max_abs = float(np.max(np.abs(P_U))) if P_U.size > 0 else 0.0
    y_r_max_abs = float(np.max(np.abs(y_R))) if y_R.size > 0 else 0.0
    if p_u_max_abs > 0.0:
        raise AssertionError(f"Expected P_U == 0 identically on unrefuted rows, got max|P_U|={p_u_max_abs}")
    if y_r_max_abs > 0.0:
        raise AssertionError(f"Expected y_R == 0 identically on C0-refuted rows, got max|y_R|={y_r_max_abs}")

    sw_U = float(np.sum(w_U))
    sw_R = float(np.sum(w_R))
    sw_tot = sw_U + sw_R
    if sw_tot <= 0.0:
        raise ValueError("Empty offline design matrix (sw_tot <= 0)")

    lam = float(bundle.norm_l2 * sw_tot)
    lam_U = float(bundle.norm_l2 * sw_U) if sw_U > 0.0 else float(bundle.norm_l2)

    # Original joint NormalizedContinualPolicy solution
    theta_orig = (
        orig_theta_override.copy()
        if orig_theta_override is not None
        else _fit_reference_policy_from_rows(
            X_U,
            y_U,
            w_U,
            X_R,
            P_R,
            w_R,
            norm_l2=bundle.norm_l2,
            keep_refuted=True,
            use_proof_vec=True,
            alpha_0=alpha_0,
        )
    )
    beta_orig = theta_orig[:d]
    alpha_orig = theta_orig[d:]

    # Exact Schur-complement blocks
    XtWX_U = (X_U.T * w_U) @ X_U if X_U.shape[0] > 0 else np.zeros((d, d), dtype=np.float64)
    rhs_U = X_U.T @ (w_U * y_U) if X_U.shape[0] > 0 else np.zeros(d, dtype=np.float64)
    H_U = XtWX_U + lam * np.eye(d, dtype=np.float64)
    beta_U_matched_lam = np.linalg.solve(H_U, rhs_U)

    M_alpha = (
        (P_R.T * w_R) @ P_R + lam * np.eye(p, dtype=np.float64)
        if P_R.shape[0] > 0
        else lam * np.eye(p, dtype=np.float64)
    )
    WP = w_R[:, None] * P_R
    S_R = np.diag(w_R) - WP @ np.linalg.solve(M_alpha, WP.T)
    Q_R = X_R.T @ S_R @ X_R

    # Verify factored Q_R == explicit X_R^T S_R X_R
    G_R = (X_R.T * w_R) @ X_R if X_R.shape[0] > 0 else np.zeros((d, d), dtype=np.float64)
    XtWP = X_R.T @ WP
    Q_R_factored = G_R - XtWP @ np.linalg.solve(M_alpha, XtWP.T)
    q_r_factored_err = float(np.max(np.abs(Q_R - Q_R_factored))) if d > 0 else 0.0

    # Verify BOTH algebraic forms of the signed-prior cross-term:
    #   Form S (centering operator): X_R^T S_R P_R alpha_0
    #   Form M (eliminated alpha)  : lam * X_R^T W_R P_R M_alpha^{-1} alpha_0
    S_R_P_R = S_R @ P_R
    lam_WP_Minv = lam * np.linalg.solve(M_alpha.T, WP.T).T
    matrix_identity_err = float(np.max(np.abs(lam_WP_Minv - S_R_P_R))) if P_R.size > 0 else 0.0

    cross_term_S = X_R.T @ (S_R_P_R @ alpha_0)
    cross_term_M = lam * (XtWP @ np.linalg.solve(M_alpha, alpha_0))
    cross_term_equiv_err = float(np.max(np.abs(cross_term_M - cross_term_S))) if d > 0 else 0.0
    cross_term_equiv_err_norm_sw = float(cross_term_equiv_err / max(1.0, sw_tot))
    cross_term_scale = float(np.max(np.abs(cross_term_M))) if d > 0 else 0.0
    cross_term_rel_err = (
        float(cross_term_equiv_err / cross_term_scale) if cross_term_scale > 1e-15 else cross_term_equiv_err
    )

    # Exact profiled-ridge solve & additive decomposition beta_profile = beta_ZeroW0 + delta_alpha0
    H_prof = H_U + Q_R
    beta_ZeroW0 = np.linalg.solve(H_prof, rhs_U)
    delta_alpha0 = -np.linalg.solve(H_prof, cross_term_S)
    beta_profile = np.linalg.solve(H_prof, rhs_U - cross_term_S)
    beta_profile_from_M = np.linalg.solve(H_prof, rhs_U - cross_term_M)
    alpha_profile = np.linalg.solve(M_alpha, lam * alpha_0 - WP.T @ (X_R @ beta_profile))

    max_err_beta = float(np.max(np.abs(beta_profile - beta_orig)))
    max_err_beta_form_M = float(np.max(np.abs(beta_profile_from_M - beta_orig)))
    max_err_alpha = float(np.max(np.abs(alpha_profile - alpha_orig)))
    decomp_additivity_err = float(np.max(np.abs((beta_ZeroW0 + delta_alpha0) - beta_profile)))

    # Symmetry & PSD verification on S_R and Q_R
    sym_err_S_R = float(np.max(np.abs(S_R - S_R.T))) if S_R.size > 0 else 0.0
    sym_err_Q_R = float(np.max(np.abs(Q_R - Q_R.T))) if Q_R.size > 0 else 0.0
    min_eig_S_R = exact_min_eig_centering_operator(S_R, P_R, w_R, lam)
    eigs_Q_R = np.linalg.eigvalsh(Q_R)
    min_eig_Q_R = float(eigs_Q_R[0]) if eigs_Q_R.size > 0 else 0.0

    return {
        "lam": lam,
        "lam_U": lam_U,
        "sw_U": sw_U,
        "sw_R": sw_R,
        "sw_tot": sw_tot,
        "H_U": H_U,
        "G_R": G_R,
        "M_alpha": M_alpha,
        "S_R": S_R,
        "Q_R": Q_R,
        "eigs_Q_R": eigs_Q_R,
        "beta_orig": beta_orig,
        "alpha_orig": alpha_orig,
        "beta_profile": beta_profile,
        "alpha_profile": alpha_profile,
        "beta_U_matched_lam": beta_U_matched_lam,
        "beta_ZeroW0": beta_ZeroW0,
        "delta_alpha0": delta_alpha0,
        "cross_term_S": cross_term_S,
        "cross_term_M": cross_term_M,
        "verification": {
            "p_u_max_abs": p_u_max_abs,
            "y_r_max_abs": y_r_max_abs,
            "max_abs_err_beta_profile_vs_orig": max_err_beta,
            "max_abs_err_beta_form_M_vs_orig": max_err_beta_form_M,
            "max_abs_err_alpha_profile_vs_orig": max_err_alpha,
            "max_abs_err_cross_term_M_vs_S": cross_term_equiv_err,
            "max_abs_err_cross_term_M_vs_S_sw_normalized": cross_term_equiv_err_norm_sw,
            "max_rel_err_cross_term_M_vs_S": cross_term_rel_err,
            "max_abs_err_matrix_lam_WP_Minv_vs_SR_PR": matrix_identity_err,
            "max_abs_err_QR_factored_vs_explicit": q_r_factored_err,
            "max_abs_err_additive_decomp": decomp_additivity_err,
            "sym_err_S_R": sym_err_S_R,
            "sym_err_Q_R": sym_err_Q_R,
            "min_eig_S_R": min_eig_S_R,
            "min_eig_Q_R": min_eig_Q_R,
            "is_psd_S_R": bool(min_eig_S_R >= -1e-10),
            "is_psd_Q_R": bool(min_eig_Q_R >= -1e-10),
        },
    }


def _row_inversion_telemetry(
    bundle: OfflineDesignBundle,
    beta_hat: np.ndarray,
    alpha_hat: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Compute per-row base-score inversion, pseudo-target `s_star`, and scalar derivative `dL_i/ds_i`."""
    X_U, pass_mask_U, X_R, P_R = bundle.X_U, bundle.pass_mask_U, bundle.X_R, bundle.P_R
    s_ref = X_R @ beta_hat if X_R.shape[0] > 0 else np.zeros(0, dtype=np.float64)
    s_u = X_U @ beta_hat if X_U.shape[0] > 0 else np.zeros(0, dtype=np.float64)

    n_pass = int(np.sum(pass_mask_U))
    n_unref_fail = int(np.sum(~pass_mask_U))
    mean_s_ref = float(np.mean(s_ref)) if s_ref.size > 0 else None
    mean_s_pass = float(np.mean(s_u[pass_mask_U])) if n_pass > 0 else None
    mean_s_unref_fail = float(np.mean(s_u[~pass_mask_U])) if n_unref_fail > 0 else None

    inverted_vs_pass: Optional[bool] = None
    ref_to_pass_ratio: Optional[float] = None
    if mean_s_ref is not None and mean_s_pass is not None:
        inverted_vs_pass = bool(mean_s_ref > mean_s_pass)
        if abs(mean_s_pass) > 1e-12:
            ref_to_pass_ratio = float(mean_s_ref / mean_s_pass)

    out: Dict[str, Any] = {
        "n_refuted": int(X_R.shape[0]),
        "n_pass": n_pass,
        "n_unref_fail": n_unref_fail,
        "mean_x_ref_beta": mean_s_ref,
        "mean_x_pass_beta": mean_s_pass,
        "mean_x_unref_fail_beta": mean_s_unref_fail,
        "inverted_ref_gt_pass": inverted_vs_pass,
        "ref_to_pass_base_score_ratio": ref_to_pass_ratio,
    }

    if alpha_hat is not None and P_R.shape[0] > 0:
        p_offset = P_R @ alpha_hat
        s_star = -p_offset
        # Scalar squared-loss derivative wrt s_i = x_i^T beta on y_i = 0: d/ds_i [0.5 * (s_i + p_i^T alpha)^2]
        dL_ds_converged = s_ref + p_offset
        dL_ds_at_s0 = p_offset
        out.update(
            {
                "mean_pseudo_target_s_star": float(np.mean(s_star)),
                "min_pseudo_target_s_star": float(np.min(s_star)),
                "max_pseudo_target_s_star": float(np.max(s_star)),
                "frac_s_star_gt_0": float(np.mean(s_star > 0.0)),
                "mean_dL_ds_at_s0": float(np.mean(dL_ds_at_s0)),
                "frac_dL_ds_at_s0_lt_0": float(np.mean(dL_ds_at_s0 < 0.0)),
                "mean_dL_ds_converged": float(np.mean(dL_ds_converged)),
                "frac_dL_ds_converged_lt_0": float(np.mean(dL_ds_converged < 0.0)),
            }
        )
    return out


def analyze_design_bundle(
    bundle: OfflineDesignBundle,
    *,
    orig_thetas: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run full Schur-complement verification, norm/cosine decomposition, spectrum & inversion audit."""
    d = int(bundle.base_dim)
    p = int(bundle.proof_dim)

    alpha0_zero = np.zeros(p, dtype=np.float64)
    alpha0_signed = np.zeros(p, dtype=np.float64)
    alpha0_signed[-1] = -2.0

    # Reference clean-only B01 (lam_U = norm_l2 * sum(w_U)) and untyped B11_Base
    beta_B01 = (
        orig_thetas["B01_NoCertNeg_WithC0"].copy()
        if orig_thetas and "B01_NoCertNeg_WithC0" in orig_thetas
        else _fit_reference_policy_from_rows(
            bundle.X_U,
            bundle.y_U,
            bundle.w_U,
            bundle.X_R,
            bundle.P_R,
            bundle.w_R,
            norm_l2=bundle.norm_l2,
            keep_refuted=False,
            use_proof_vec=False,
        )
    )
    beta_B11_Base = (
        orig_thetas["B11_CertNegBase_WithC0"].copy()
        if orig_thetas and "B11_CertNegBase_WithC0" in orig_thetas
        else _fit_reference_policy_from_rows(
            bundle.X_U,
            bundle.y_U,
            bundle.w_U,
            bundle.X_R,
            bundle.P_R,
            bundle.w_R,
            norm_l2=bundle.norm_l2,
            keep_refuted=True,
            use_proof_vec=False,
        )
    )

    schur_zero = compute_schur_profiled_ridge(
        bundle,
        alpha0_zero,
        orig_theta_override=(orig_thetas.get("B11_ProofZeroW0_WithC0") if orig_thetas else None),
    )
    schur_signed = compute_schur_profiled_ridge(
        bundle,
        alpha0_signed,
        orig_theta_override=(orig_thetas.get("S_SignedPrior_plus_C0") if orig_thetas else None),
    )

    beta_U_matched = schur_signed["beta_U_matched_lam"]
    beta_zero_w0 = schur_zero["beta_profile"]
    beta_signed = schur_signed["beta_profile"]
    delta_alpha0 = schur_signed["delta_alpha0"]
    delta_lam = beta_U_matched - beta_B01
    delta_QR = beta_zero_w0 - beta_U_matched

    # Exact counterfactual check: removing `delta_alpha0` from `S_SignedPrior_plus_C0` recovers `B11_ProofZeroW0`!
    counterfactual_recovered = beta_signed - delta_alpha0
    counterfactual_err_vs_zero_orig = float(np.max(np.abs(counterfactual_recovered - schur_zero["beta_orig"])))
    counterfactual_err_vs_zero_prof = float(np.max(np.abs(counterfactual_recovered - beta_zero_w0)))

    # Spectrum summary of Q_R vs H_U (and uncentered G_R)
    H_U = schur_signed["H_U"]
    G_R = schur_signed["G_R"]
    Q_R = schur_signed["Q_R"]
    eigs_Q_R = schur_signed["eigs_Q_R"]
    eigs_H_U = np.linalg.eigvalsh(H_U)

    tr_Q_R = float(np.trace(Q_R))
    tr_H_U = float(np.trace(H_U))
    tr_G_R = float(np.trace(G_R))
    frob_sq_Q_R = float(np.sum(Q_R * Q_R))
    frob_sq_H_U = float(np.sum(H_U * H_U))
    eff_rank_Q_R = float((tr_Q_R * tr_Q_R) / frob_sq_Q_R) if frob_sq_Q_R > 1e-30 else 0.0
    eff_rank_H_U = float((tr_H_U * tr_H_U) / frob_sq_H_U) if frob_sq_H_U > 1e-30 else 0.0

    norm_B01 = float(np.linalg.norm(beta_B01))
    norm_U_matched = float(np.linalg.norm(beta_U_matched))
    norm_B11_Base = float(np.linalg.norm(beta_B11_Base))
    norm_zero_w0 = float(np.linalg.norm(beta_zero_w0))
    norm_signed = float(np.linalg.norm(beta_signed))
    norm_delta_lam = float(np.linalg.norm(delta_lam))
    norm_delta_QR = float(np.linalg.norm(delta_QR))
    norm_delta_alpha0 = float(np.linalg.norm(delta_alpha0))

    # Per-proof-kind alpha & row count breakdown
    pk_counts: Dict[str, int] = {}
    for pk in bundle.proof_kinds_R:
        pk_counts[pk] = pk_counts.get(pk, 0) + 1
    alpha_zero_map = {
        name: float(schur_zero["alpha_orig"][idx]) for idx, name in enumerate(bundle.proof_dim_names)
    }
    alpha_signed_map = {
        name: float(schur_signed["alpha_orig"][idx]) for idx, name in enumerate(bundle.proof_dim_names)
    }

    # Optional pre-online-update Top-B pass coverage on unrefuted evaluation pools
    eval_top_b = _build_eval_top_b_summary(
        {
            "B01": beta_B01,
            "B01_MatchedLam": beta_U_matched,
            "B11_Base": beta_B11_Base,
            "B11_ProofZeroW0": beta_zero_w0,
            "S_SignedPrior_plus_C0": beta_signed,
        },
        bundle.eval_pools,
    )

    return {
        "domain": bundle.domain,
        "seed": int(bundle.seed),
        "regime": bundle.regime,
        "counts": {
            "d_base": d,
            "p_proof": p,
            "n_total": int(bundle.X_U.shape[0] + bundle.X_R.shape[0]),
            "n_unrefuted": int(bundle.X_U.shape[0]),
            "n_refuted": int(bundle.X_R.shape[0]),
            "n_pass": int(np.sum(bundle.pass_mask_U)),
            "n_unref_fail": int(np.sum(~bundle.pass_mask_U)),
            "sw_U": schur_signed["sw_U"],
            "sw_R": schur_signed["sw_R"],
            "lam_U": schur_signed["lam_U"],
            "lam_joint": schur_signed["lam"],
            "refuted_to_pass_count_ratio": (
                float(bundle.X_R.shape[0] / max(1, int(np.sum(bundle.pass_mask_U))))
                if int(np.sum(bundle.pass_mask_U)) > 0
                else None
            ),
        },
        "verification": {
            "B11_ProofZeroW0": schur_zero["verification"],
            "S_SignedPrior_plus_C0": schur_signed["verification"],
            "counterfactual_zero_delta_alpha0_err_vs_ZeroW0_orig": counterfactual_err_vs_zero_orig,
            "counterfactual_zero_delta_alpha0_err_vs_ZeroW0_profile": counterfactual_err_vs_zero_prof,
        },
        "norms_and_cosines": {
            "norm_beta_B01": norm_B01,
            "norm_beta_U_matched_lam": norm_U_matched,
            "norm_beta_B11_Base": norm_B11_Base,
            "norm_beta_ZeroW0": norm_zero_w0,
            "norm_beta_SignedPrior": norm_signed,
            "norm_delta_lam": norm_delta_lam,
            "norm_delta_QR": norm_delta_QR,
            "norm_delta_alpha0": norm_delta_alpha0,
            "ratio_delta_alpha0_to_beta_ZeroW0": (
                float(norm_delta_alpha0 / norm_zero_w0) if norm_zero_w0 > 1e-15 else None
            ),
            "ratio_delta_QR_to_beta_U_matched_lam": (
                float(norm_delta_QR / norm_U_matched) if norm_U_matched > 1e-15 else None
            ),
            "cos_B01_vs_U_matched_lam": _safe_cosine(beta_B01, beta_U_matched),
            "cos_U_matched_lam_vs_ZeroW0": _safe_cosine(beta_U_matched, beta_zero_w0),
            "cos_B01_vs_ZeroW0": _safe_cosine(beta_B01, beta_zero_w0),
            "cos_B01_vs_B11_Base": _safe_cosine(beta_B01, beta_B11_Base),
            "cos_B01_vs_SignedPrior": _safe_cosine(beta_B01, beta_signed),
            "cos_ZeroW0_vs_SignedPrior": _safe_cosine(beta_zero_w0, beta_signed),
            "cos_delta_alpha0_vs_beta_ZeroW0": _safe_cosine(delta_alpha0, beta_zero_w0),
            "cos_delta_alpha0_vs_beta_B01": _safe_cosine(delta_alpha0, beta_B01),
        },
        "spectrum_Q_R_vs_H_U": {
            "trace_Q_R": tr_Q_R,
            "trace_H_U": tr_H_U,
            "trace_G_R_uncentered": tr_G_R,
            "ratio_trace_Q_R_to_H_U": float(tr_Q_R / tr_H_U) if tr_H_U > 1e-15 else None,
            "within_proof_centering_trace_reduction": (
                float(1.0 - tr_Q_R / tr_G_R) if tr_G_R > 1e-15 else 0.0
            ),
            "effective_rank_Q_R": eff_rank_Q_R,
            "effective_rank_H_U": eff_rank_H_U,
            "top5_eigs_Q_R": [float(v) for v in eigs_Q_R[::-1][:5]],
            "top5_eigs_H_U": [float(v) for v in eigs_H_U[::-1][:5]],
            "min_eig_Q_R": float(eigs_Q_R[0]),
            "min_eig_S_R": schur_signed["verification"]["min_eig_S_R"],
        },
        "base_score_inversion": {
            "B01": _row_inversion_telemetry(bundle, beta_B01, None),
            "B01_MatchedLam": _row_inversion_telemetry(bundle, beta_U_matched, None),
            "B11_Base": _row_inversion_telemetry(bundle, beta_B11_Base, None),
            "B11_ProofZeroW0": _row_inversion_telemetry(bundle, beta_zero_w0, schur_zero["alpha_orig"]),
            "S_SignedPrior_plus_C0": _row_inversion_telemetry(bundle, beta_signed, schur_signed["alpha_orig"]),
        },
        "proof_kind_summary": {
            "refuted_counts_by_raw_kind": pk_counts,
            "alpha_hat_ZeroW0": alpha_zero_map,
            "alpha_hat_SignedPrior": alpha_signed_map,
        },
        "offline_eval_unrefuted_top_b": eval_top_b,
    }


# ---------------------------------------------------------------------------
# Frozen Benchmark Design Matrix Extractors (100% Read-Only!)
# ---------------------------------------------------------------------------

def extract_prog_p2_design_bundle(
    block_seed: int,
    regime: str,
    *,
    adapter: Optional[FamilyAdapter] = None,
    n_off: int = 6,
    n_on: int = 6,
    include_step0_eval: bool = True,
) -> Tuple[OfflineDesignBundle, Dict[str, np.ndarray]]:
    """Extract exact offline `(X_U, y_U, w_U, X_R, P_R, w_R)` + live policy `.w` on frozen P2 `prog`."""
    if adapter is None:
        adapter = FamilyAdapter("prog")
    off_worlds, on_worlds, budget = generate_stage3_native_prog_stream(
        block_seed, regime, n_off=n_off, n_on=n_on
    )
    logs: List[Step1LoggedTransition] = collect_step1_offline_archive(
        adapter,
        off_worlds,
        budget_per_step=36,
        corrupt_mode="none",
        seed=block_seed * 131 + ALL_STAGE3_REGIMES.index(regime),
    )
    verify_step1_archive_contract(adapter, logs)

    d = adapter.base_feat_dim
    p = adapter.proof_vec_dim
    x_u_list, p_u_list, y_u_list, w_u_list, pass_u_list = [], [], [], [], []
    x_r_list, p_r_list, y_r_list, w_r_list, pk_r_list = [], [], [], [], []

    # Simultaneously run row-by-row `.add(..., is_offline=True)` on genuine NormalizedContinualPolicy instances
    pol_b01 = NormalizedContinualPolicy(feat_dim=d, norm_l2=1e-2, prior_w0=None)
    pol_b11_base = NormalizedContinualPolicy(feat_dim=d, norm_l2=1e-2, prior_w0=None)
    pol_zero_w0 = NormalizedContinualPolicy(feat_dim=d + p, norm_l2=1e-2, prior_w0=None)
    w0_signed = np.zeros(d + p, dtype=np.float64)
    w0_signed[-1] = -2.0
    pol_signed = NormalizedContinualPolicy(feat_dim=d + p, norm_l2=1e-2, prior_w0=w0_signed)

    for tr in logs:
        bf = adapter.base_features(tr.ctx, tr.action)
        pv = _proof_kind_vec("prog", tr.verdict)
        zf = np.concatenate([bf, pv])
        y_val, w_val = _step1_target_weight(tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)

        pol_b11_base.add(bf, tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)
        pol_zero_w0.add(zf, tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)
        pol_signed.add(zf, tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)

        if tr.verdict.is_refuted:
            x_r_list.append(bf)
            p_r_list.append(pv)
            y_r_list.append(y_val)
            w_r_list.append(w_val)
            pk_r_list.append(str(tr.verdict.proof_kind))
        else:
            pol_b01.add(bf, tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)
            x_u_list.append(bf)
            p_u_list.append(pv)
            y_u_list.append(y_val)
            w_u_list.append(w_val)
            pass_u_list.append(bool(tr.gate_passed))

    pol_b01.refit()
    pol_b11_base.refit()
    pol_zero_w0.refit()
    pol_signed.refit()

    eval_pools: List[EvalUnrefutedPool] = []
    if include_step0_eval:
        screener = adapter.build_screener()
        for w in on_worlds:
            if not w.batches:
                eval_pools.append(
                    EvalUnrefutedPool(
                        pool_id=f"{w.world_id}|empty",
                        X_unref=np.zeros((0, d), dtype=np.float64),
                        pass_mask=np.zeros(0, dtype=bool),
                        tie_keys=(),
                        budget=budget,
                    )
                )
                continue
            st0 = adapter.new_state()
            b0 = w.batches[0]
            ctx0 = adapter.extract_ctx(st0, b0)
            elig0 = [a for a in adapter.all_actions if adapter.is_eligible(st0, b0, a)]
            if not elig0:
                eval_pools.append(
                    EvalUnrefutedPool(
                        pool_id=f"{w.world_id}|{b0.obs_id}",
                        X_unref=np.zeros((0, d), dtype=np.float64),
                        pass_mask=np.zeros(0, dtype=bool),
                        tie_keys=(),
                        budget=budget,
                    )
                )
                continue
            v0 = screener.screen_candidates(
                st0, b0, elig0, digest_fn=lambda a: a.digest, contract_version=b0.contract_version
            )
            unref0 = [c for c in elig0 if not v0[c].is_refuted]
            if not unref0:
                eval_pools.append(
                    EvalUnrefutedPool(
                        pool_id=f"{w.world_id}|{b0.obs_id}",
                        X_unref=np.zeros((0, d), dtype=np.float64),
                        pass_mask=np.zeros(0, dtype=bool),
                        tie_keys=(),
                        budget=budget,
                    )
                )
                continue
            f0 = np.asarray([adapter.base_features(ctx0, c) for c in unref0], dtype=np.float64)
            pm0 = np.asarray([bool(adapter.evaluate_gate(st0, b0, c).gate_passed) for c in unref0], dtype=bool)
            tk0 = tuple((-adapter.complexity_key(c)[0], -adapter.complexity_key(c)[1]) for c in unref0)
            eval_pools.append(
                EvalUnrefutedPool(
                    pool_id=f"{w.world_id}|{b0.obs_id}",
                    X_unref=f0,
                    pass_mask=pm0,
                    tie_keys=tk0,
                    budget=budget,
                )
            )

    bundle = OfflineDesignBundle(
        domain="prog",
        seed=int(block_seed),
        regime=regime,
        norm_l2=1e-2,
        base_dim=d,
        proof_dim=p,
        proof_dim_names=tuple(_PROG_PROOF_KINDS) + ("is_refuted",),
        X_U=np.asarray(x_u_list, dtype=np.float64).reshape(len(x_u_list), d),
        P_U=np.asarray(p_u_list, dtype=np.float64).reshape(len(p_u_list), p),
        y_U=np.asarray(y_u_list, dtype=np.float64),
        w_U=np.asarray(w_u_list, dtype=np.float64),
        pass_mask_U=np.asarray(pass_u_list, dtype=bool),
        X_R=np.asarray(x_r_list, dtype=np.float64).reshape(len(x_r_list), d),
        P_R=np.asarray(p_r_list, dtype=np.float64).reshape(len(p_r_list), p),
        y_R=np.asarray(y_r_list, dtype=np.float64),
        w_R=np.asarray(w_r_list, dtype=np.float64),
        proof_kinds_R=tuple(pk_r_list),
        eval_pools=tuple(eval_pools),
    )
    orig_thetas = {
        "B01_NoCertNeg_WithC0": pol_b01.w.copy(),
        "B11_CertNegBase_WithC0": pol_b11_base.w.copy(),
        "B11_ProofZeroW0_WithC0": pol_zero_w0.w.copy(),
        "S_SignedPrior_plus_C0": pol_signed.w.copy(),
    }
    return bundle, orig_thetas


def precompute_slia_task_eval_cache(
    corpus: Sequence[PreparedSLIATask],
) -> Dict[str, Tuple[Tuple[Optional[str], ...], np.ndarray]]:
    """Precompute `(proof_kinds, passed_mask)` once per canonical SLIA task for fast read-only forensics."""
    cache: Dict[str, Tuple[Tuple[Optional[str], ...], np.ndarray]] = {}
    for pt in corpus:
        pks = tuple(screen_slia_c0(ast, pt.tsum) for ast in pt.pool)
        passed = np.asarray(
            [
                False if pks[i] is not None else bool(verify_slia_candidate(pt.pool[i], pt.task.constraints)[0])
                for i in range(len(pt.pool))
            ],
            dtype=bool,
        )
        cache[pt.task.task_id] = (pks, passed)
    return cache


def extract_sygus_p4_design_bundle(
    split_seed: int,
    regime: str,
    corpus: Sequence[PreparedSLIATask],
    *,
    task_eval_cache: Optional[Dict[str, Tuple[Tuple[Optional[str], ...], np.ndarray]]] = None,
) -> Tuple[OfflineDesignBundle, Dict[str, np.ndarray]]:
    """Extract exact offline `(X_U, y_U, w_U, X_R, P_R, w_R)` + live policy `.w` on frozen P4 `SyGuS-SLIA`."""
    rng = np.random.default_rng(split_seed)
    n = len(corpus)
    perm = [int(i) for i in rng.permutation(n)]
    half = n // 2
    off_50 = [corpus[i] for i in perm[:half]]
    on_50 = [corpus[i] for i in perm[half:]]
    assert {t.task.family for t in off_50}.isdisjoint({t.task.family for t in on_50})

    ff_all = [t for t in corpus if t.task.track == "from_2018"]
    so_all = [t for t in corpus if t.task.track == "euphony"]
    ff_fams = {t.task.family for t in ff_all}
    so_disjoint = [t for t in so_all if t.task.family not in ff_fams]
    rng_e3 = np.random.default_rng(split_seed + 77777)
    off_e3 = [ff_all[int(i)] for i in rng_e3.permutation(len(ff_all))]
    on_e3 = [so_disjoint[int(i)] for i in rng_e3.permutation(len(so_disjoint))]

    if regime == "E1_FamilyDisjoint_B12":
        off_t, on_t, bud = off_50, on_50, 12
    elif regime == "E2_TightBudget_B6":
        off_t, on_t, bud = off_50, on_50, 6
    elif regime == "E3_CrossTrack_FlashFill_to_SO":
        off_t, on_t, bud = off_e3, on_e3, 12
    else:
        raise ValueError(f"Unknown P4 regime: {regime}")

    off_logs, _ = collect_slia_offline_archive(
        off_t,
        budget_per_task=48,
        seed=split_seed * 131 + P4_EXTERNAL_REGIMES.index(regime),
    )

    d = SLIA_BASE_FEAT_DIM
    p = SLIA_PROOF_DIM
    x_u_list, p_u_list, y_u_list, w_u_list, pass_u_list = [], [], [], [], []
    x_r_list, p_r_list, y_r_list, w_r_list, pk_r_list = [], [], [], [], []

    pol_b01 = NormalizedContinualPolicy(feat_dim=d, norm_l2=1e-2, prior_w0=None)
    pol_b11_base = NormalizedContinualPolicy(feat_dim=d, norm_l2=1e-2, prior_w0=None)
    pol_zero_w0 = NormalizedContinualPolicy(feat_dim=d + p, norm_l2=1e-2, prior_w0=None)
    w0_signed = np.zeros(d + p, dtype=np.float64)
    w0_signed[-1] = -2.0
    pol_signed = NormalizedContinualPolicy(feat_dim=d + p, norm_l2=1e-2, prior_w0=w0_signed)

    for tr in off_logs:
        bf = tr["base_feat"]
        pv = slia_proof_vec(tr["proof_kind"])
        zf = np.concatenate([bf, pv])
        y_val, w_val = _step1_target_weight(tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)

        pol_b11_base.add(bf, tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)
        pol_zero_w0.add(zf, tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)
        pol_signed.add(zf, tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)

        if tr["is_refuted"]:
            x_r_list.append(bf)
            p_r_list.append(pv)
            y_r_list.append(y_val)
            w_r_list.append(w_val)
            pk_r_list.append(str(tr["proof_kind"]))
        else:
            pol_b01.add(bf, tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)
            x_u_list.append(bf)
            p_u_list.append(pv)
            y_u_list.append(y_val)
            w_u_list.append(w_val)
            pass_u_list.append(bool(tr["passed"]))

    pol_b01.refit()
    pol_b11_base.refit()
    pol_zero_w0.refit()
    pol_signed.refit()

    eval_pools: List[EvalUnrefutedPool] = []
    if task_eval_cache is not None:
        for pt in on_t:
            pks, pm_all = task_eval_cache[pt.task.task_id]
            admitted = [i for i in range(len(pt.pool)) if pks[i] is None]
            if not admitted:
                eval_pools.append(
                    EvalUnrefutedPool(
                        pool_id=pt.task.task_id,
                        X_unref=np.zeros((0, d), dtype=np.float64),
                        pass_mask=np.zeros(0, dtype=bool),
                        tie_keys=(),
                        budget=bud,
                    )
                )
                continue
            eval_pools.append(
                EvalUnrefutedPool(
                    pool_id=pt.task.task_id,
                    X_unref=pt.base_feats[admitted],
                    pass_mask=pm_all[admitted],
                    tie_keys=tuple((-pt.complexity_keys[i][0], -pt.complexity_keys[i][1]) for i in admitted),
                    budget=bud,
                )
            )

    bundle = OfflineDesignBundle(
        domain="sygus_slia",
        seed=int(split_seed),
        regime=regime,
        norm_l2=1e-2,
        base_dim=d,
        proof_dim=p,
        proof_dim_names=tuple(SLIA_PROOF_KINDS) + ("is_refuted",),
        X_U=np.asarray(x_u_list, dtype=np.float64).reshape(len(x_u_list), d),
        P_U=np.asarray(p_u_list, dtype=np.float64).reshape(len(p_u_list), p),
        y_U=np.asarray(y_u_list, dtype=np.float64),
        w_U=np.asarray(w_u_list, dtype=np.float64),
        pass_mask_U=np.asarray(pass_u_list, dtype=bool),
        X_R=np.asarray(x_r_list, dtype=np.float64).reshape(len(x_r_list), d),
        P_R=np.asarray(p_r_list, dtype=np.float64).reshape(len(p_r_list), p),
        y_R=np.asarray(y_r_list, dtype=np.float64),
        w_R=np.asarray(w_r_list, dtype=np.float64),
        proof_kinds_R=tuple(pk_r_list),
        eval_pools=tuple(eval_pools),
    )
    orig_thetas = {
        "B01_NoCertNeg_WithC0": pol_b01.w.copy(),
        "B11_CertNegBase_WithC0": pol_b11_base.w.copy(),
        "B11_ProofZeroW0_WithC0": pol_zero_w0.w.copy(),
        "S_SignedPrior_plus_C0": pol_signed.w.copy(),
    }
    return bundle, orig_thetas


def _mean_defined(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    return float(np.mean(clean)) if clean else None


def _std_defined(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0


def check_record_verification_gate(rec: Dict[str, Any], *, tol: float = 1e-10) -> bool:
    """Strict per-matrix verification gate covering EVERY Schur, cross-term, QR, counterfactual & PSD check.

    Explicitly rejects NaN / Inf in every single residual and eigenvalue!
    """
    vz = rec["verification"]["B11_ProofZeroW0"]
    vs = rec["verification"]["S_SignedPrior_plus_C0"]
    for v in (vz, vs):
        p_u = float(v["p_u_max_abs"])
        y_r = float(v["y_r_max_abs"])
        if (not math.isfinite(p_u)) or (not math.isfinite(y_r)) or p_u != 0.0 or y_r != 0.0:
            return False
        errs = (
            float(v["max_abs_err_beta_profile_vs_orig"]),
            float(v["max_abs_err_beta_form_M_vs_orig"]),
            float(v["max_abs_err_alpha_profile_vs_orig"]),
            float(v["max_abs_err_cross_term_M_vs_S"]),
            float(v["max_abs_err_matrix_lam_WP_Minv_vs_SR_PR"]),
            float(v["max_abs_err_QR_factored_vs_explicit"]),
            float(v["max_abs_err_additive_decomp"]),
            float(v["sym_err_S_R"]),
            float(v["sym_err_Q_R"]),
        )
        if any((not math.isfinite(e)) or e > tol for e in errs):
            return False
        me_s = float(v["min_eig_S_R"])
        me_q = float(v["min_eig_Q_R"])
        if (
            (not bool(v["is_psd_S_R"]))
            or (not bool(v["is_psd_Q_R"]))
            or (not math.isfinite(me_s))
            or (not math.isfinite(me_q))
            or me_s < -tol
            or me_q < -tol
        ):
            return False
    cf_errs = (
        float(rec["verification"]["counterfactual_zero_delta_alpha0_err_vs_ZeroW0_orig"]),
        float(rec["verification"]["counterfactual_zero_delta_alpha0_err_vs_ZeroW0_profile"]),
    )
    if any((not math.isfinite(e)) or e > tol for e in cf_errs):
        return False
    return True


def _summarize_domain_records(records: Sequence[Dict[str, Any]], regimes: Sequence[str]) -> Dict[str, Any]:
    """Aggregate exact verification bounds and diagnostic means across all `(seed, regime)` matrices."""
    max_beta_err_zero = max(
        r["verification"]["B11_ProofZeroW0"]["max_abs_err_beta_profile_vs_orig"] for r in records
    )
    max_beta_form_m_err_zero = max(
        r["verification"]["B11_ProofZeroW0"]["max_abs_err_beta_form_M_vs_orig"] for r in records
    )
    max_alpha_err_zero = max(
        r["verification"]["B11_ProofZeroW0"]["max_abs_err_alpha_profile_vs_orig"] for r in records
    )
    max_beta_err_signed = max(
        r["verification"]["S_SignedPrior_plus_C0"]["max_abs_err_beta_profile_vs_orig"] for r in records
    )
    max_beta_form_m_err_signed = max(
        r["verification"]["S_SignedPrior_plus_C0"]["max_abs_err_beta_form_M_vs_orig"] for r in records
    )
    max_alpha_err_signed = max(
        r["verification"]["S_SignedPrior_plus_C0"]["max_abs_err_alpha_profile_vs_orig"] for r in records
    )
    max_cross_term_err = max(
        max(
            r["verification"]["B11_ProofZeroW0"]["max_abs_err_cross_term_M_vs_S"],
            r["verification"]["S_SignedPrior_plus_C0"]["max_abs_err_cross_term_M_vs_S"],
        )
        for r in records
    )
    max_matrix_id_err = max(
        max(
            r["verification"]["B11_ProofZeroW0"]["max_abs_err_matrix_lam_WP_Minv_vs_SR_PR"],
            r["verification"]["S_SignedPrior_plus_C0"]["max_abs_err_matrix_lam_WP_Minv_vs_SR_PR"],
        )
        for r in records
    )
    max_qr_factored_err = max(
        max(
            r["verification"]["B11_ProofZeroW0"]["max_abs_err_QR_factored_vs_explicit"],
            r["verification"]["S_SignedPrior_plus_C0"]["max_abs_err_QR_factored_vs_explicit"],
        )
        for r in records
    )
    max_additive_decomp_err = max(
        max(
            r["verification"]["B11_ProofZeroW0"]["max_abs_err_additive_decomp"],
            r["verification"]["S_SignedPrior_plus_C0"]["max_abs_err_additive_decomp"],
        )
        for r in records
    )
    max_sym_err = max(
        max(
            r["verification"]["B11_ProofZeroW0"]["sym_err_S_R"],
            r["verification"]["B11_ProofZeroW0"]["sym_err_Q_R"],
            r["verification"]["S_SignedPrior_plus_C0"]["sym_err_S_R"],
            r["verification"]["S_SignedPrior_plus_C0"]["sym_err_Q_R"],
        )
        for r in records
    )
    max_counterfactual_err = max(
        max(
            r["verification"]["counterfactual_zero_delta_alpha0_err_vs_ZeroW0_orig"],
            r["verification"]["counterfactual_zero_delta_alpha0_err_vs_ZeroW0_profile"],
        )
        for r in records
    )
    min_eig_S_R = min(
        min(
            r["verification"]["B11_ProofZeroW0"]["min_eig_S_R"],
            r["verification"]["S_SignedPrior_plus_C0"]["min_eig_S_R"],
        )
        for r in records
    )
    min_eig_Q_R = min(
        min(
            r["verification"]["B11_ProofZeroW0"]["min_eig_Q_R"],
            r["verification"]["S_SignedPrior_plus_C0"]["min_eig_Q_R"],
        )
        for r in records
    )

    max_all_identity_err = max(
        max_beta_err_zero,
        max_beta_form_m_err_zero,
        max_alpha_err_zero,
        max_beta_err_signed,
        max_beta_form_m_err_signed,
        max_alpha_err_signed,
        max_cross_term_err,
        max_matrix_id_err,
        max_qr_factored_err,
        max_additive_decomp_err,
        max_sym_err,
        max_counterfactual_err,
    )
    all_records_gate_ok = all(check_record_verification_gate(r, tol=1e-10) for r in records)
    all_schur_errors_ok = bool(math.isfinite(max_all_identity_err) and max_all_identity_err <= 1e-10 and all_records_gate_ok)
    all_psd_ok = bool(
        math.isfinite(min_eig_S_R) and math.isfinite(min_eig_Q_R)
        and min_eig_S_R >= -1e-10 and min_eig_Q_R >= -1e-10 and all_records_gate_ok
    )
    domain_all_passed = bool(all_schur_errors_ok and all_psd_ok)

    def _agg_subset(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        inv_zero = [r["base_score_inversion"]["B11_ProofZeroW0"] for r in sub]
        inv_signed = [r["base_score_inversion"]["S_SignedPrior_plus_C0"] for r in sub]
        inv_b01 = [r["base_score_inversion"]["B01"] for r in sub]
        nc = [r["norms_and_cosines"] for r in sub]
        sp = [r["spectrum_Q_R_vs_H_U"] for r in sub]
        ct = [r["counts"] for r in sub]
        eb = [r["offline_eval_unrefuted_top_b"] for r in sub if r["offline_eval_unrefuted_top_b"] is not None]

        inv_flags_zero = [x["inverted_ref_gt_pass"] for x in inv_zero if x["inverted_ref_gt_pass"] is not None]
        inv_flags_signed = [x["inverted_ref_gt_pass"] for x in inv_signed if x["inverted_ref_gt_pass"] is not None]
        arm_keys = ("B01", "B01_MatchedLam", "B11_Base", "B11_ProofZeroW0", "S_SignedPrior_plus_C0")

        return {
            "n_matrices": len(sub),
            "counts_mean": {
                "n_total": _mean_defined([x["n_total"] for x in ct]),
                "n_unrefuted": _mean_defined([x["n_unrefuted"] for x in ct]),
                "n_refuted": _mean_defined([x["n_refuted"] for x in ct]),
                "n_pass": _mean_defined([x["n_pass"] for x in ct]),
                "n_unref_fail": _mean_defined([x["n_unref_fail"] for x in ct]),
                "refuted_to_pass_count_ratio": _mean_defined([x["refuted_to_pass_count_ratio"] for x in ct]),
            },
            "norms_and_cosines_mean": {
                "norm_beta_B01": _mean_defined([x["norm_beta_B01"] for x in nc]),
                "norm_beta_U_matched_lam": _mean_defined([x["norm_beta_U_matched_lam"] for x in nc]),
                "norm_beta_B11_Base": _mean_defined([x["norm_beta_B11_Base"] for x in nc]),
                "norm_beta_ZeroW0": _mean_defined([x["norm_beta_ZeroW0"] for x in nc]),
                "norm_beta_SignedPrior": _mean_defined([x["norm_beta_SignedPrior"] for x in nc]),
                "norm_delta_lam": _mean_defined([x["norm_delta_lam"] for x in nc]),
                "norm_delta_QR": _mean_defined([x["norm_delta_QR"] for x in nc]),
                "norm_delta_alpha0": _mean_defined([x["norm_delta_alpha0"] for x in nc]),
                "ratio_delta_alpha0_to_beta_ZeroW0_mean": _mean_defined(
                    [x["ratio_delta_alpha0_to_beta_ZeroW0"] for x in nc]
                ),
                "ratio_delta_alpha0_to_beta_ZeroW0_std": _std_defined(
                    [x["ratio_delta_alpha0_to_beta_ZeroW0"] for x in nc]
                ),
                "ratio_delta_QR_to_beta_U_matched_lam_mean": _mean_defined(
                    [x["ratio_delta_QR_to_beta_U_matched_lam"] for x in nc]
                ),
                "cos_B01_vs_U_matched_lam": _mean_defined([x["cos_B01_vs_U_matched_lam"] for x in nc]),
                "cos_U_matched_lam_vs_ZeroW0": _mean_defined([x["cos_U_matched_lam_vs_ZeroW0"] for x in nc]),
                "cos_B01_vs_ZeroW0": _mean_defined([x["cos_B01_vs_ZeroW0"] for x in nc]),
                "cos_B01_vs_B11_Base": _mean_defined([x["cos_B01_vs_B11_Base"] for x in nc]),
                "cos_B01_vs_SignedPrior": _mean_defined([x["cos_B01_vs_SignedPrior"] for x in nc]),
                "cos_ZeroW0_vs_SignedPrior": _mean_defined([x["cos_ZeroW0_vs_SignedPrior"] for x in nc]),
                "cos_delta_alpha0_vs_beta_ZeroW0": _mean_defined(
                    [x["cos_delta_alpha0_vs_beta_ZeroW0"] for x in nc]
                ),
                "cos_delta_alpha0_vs_beta_B01": _mean_defined([x["cos_delta_alpha0_vs_beta_B01"] for x in nc]),
            },
            "spectrum_Q_R_vs_H_U_mean": {
                "trace_Q_R": _mean_defined([x["trace_Q_R"] for x in sp]),
                "trace_H_U": _mean_defined([x["trace_H_U"] for x in sp]),
                "trace_G_R_uncentered": _mean_defined([x["trace_G_R_uncentered"] for x in sp]),
                "ratio_trace_Q_R_to_H_U": _mean_defined([x["ratio_trace_Q_R_to_H_U"] for x in sp]),
                "within_proof_centering_trace_reduction": _mean_defined(
                    [x["within_proof_centering_trace_reduction"] for x in sp]
                ),
                "effective_rank_Q_R": _mean_defined([x["effective_rank_Q_R"] for x in sp]),
                "effective_rank_H_U": _mean_defined([x["effective_rank_H_U"] for x in sp]),
                "top5_eigs_Q_R_mean": [
                    float(np.mean([x["top5_eigs_Q_R"][k] for x in sp])) for k in range(len(sp[0]["top5_eigs_Q_R"]))
                ],
                "top5_eigs_H_U_mean": [
                    float(np.mean([x["top5_eigs_H_U"][k] for x in sp])) for k in range(len(sp[0]["top5_eigs_H_U"]))
                ],
            },
            "base_score_inversion_mean": {
                "B01": {
                    "mean_x_ref_beta": _mean_defined([x["mean_x_ref_beta"] for x in inv_b01]),
                    "mean_x_pass_beta": _mean_defined([x["mean_x_pass_beta"] for x in inv_b01]),
                    "mean_x_unref_fail_beta": _mean_defined([x["mean_x_unref_fail_beta"] for x in inv_b01]),
                },
                "B11_ProofZeroW0": {
                    "mean_x_ref_beta": _mean_defined([x["mean_x_ref_beta"] for x in inv_zero]),
                    "mean_x_pass_beta": _mean_defined([x["mean_x_pass_beta"] for x in inv_zero]),
                    "mean_x_unref_fail_beta": _mean_defined([x["mean_x_unref_fail_beta"] for x in inv_zero]),
                    "frac_matrices_inverted_ref_gt_pass": (
                        float(np.mean(inv_flags_zero)) if inv_flags_zero else None
                    ),
                    "mean_pseudo_target_s_star": _mean_defined([x["mean_pseudo_target_s_star"] for x in inv_zero]),
                    "frac_s_star_gt_0": _mean_defined([x["frac_s_star_gt_0"] for x in inv_zero]),
                    "mean_dL_ds_at_s0": _mean_defined([x["mean_dL_ds_at_s0"] for x in inv_zero]),
                    "mean_dL_ds_converged": _mean_defined([x["mean_dL_ds_converged"] for x in inv_zero]),
                },
                "S_SignedPrior_plus_C0": {
                    "mean_x_ref_beta": _mean_defined([x["mean_x_ref_beta"] for x in inv_signed]),
                    "mean_x_pass_beta": _mean_defined([x["mean_x_pass_beta"] for x in inv_signed]),
                    "mean_x_unref_fail_beta": _mean_defined([x["mean_x_unref_fail_beta"] for x in inv_signed]),
                    "frac_matrices_inverted_ref_gt_pass": (
                        float(np.mean(inv_flags_signed)) if inv_flags_signed else None
                    ),
                    "ref_to_pass_base_score_ratio_mean": _mean_defined(
                        [x["ref_to_pass_base_score_ratio"] for x in inv_signed]
                    ),
                    "mean_pseudo_target_s_star": _mean_defined([x["mean_pseudo_target_s_star"] for x in inv_signed]),
                    "frac_s_star_gt_0": _mean_defined([x["frac_s_star_gt_0"] for x in inv_signed]),
                    "mean_dL_ds_at_s0": _mean_defined([x["mean_dL_ds_at_s0"] for x in inv_signed]),
                    "frac_dL_ds_at_s0_lt_0": _mean_defined([x["frac_dL_ds_at_s0_lt_0"] for x in inv_signed]),
                    "mean_dL_ds_converged": _mean_defined([x["mean_dL_ds_converged"] for x in inv_signed]),
                    "frac_dL_ds_converged_lt_0": _mean_defined([x["frac_dL_ds_converged_lt_0"] for x in inv_signed]),
                },
            },
            "offline_eval_unrefuted_top_b_mean": (
                {
                    "n_total_tasks_mean": _mean_defined([e["n_total_tasks"] for e in eb]),
                    "n_nonempty_admitted_mean": _mean_defined([e["n_nonempty_admitted"] for e in eb]),
                    "n_empty_admitted_mean": _mean_defined([e["n_empty_admitted"] for e in eb]),
                    "solve_rate_all_tasks": {
                        k: _mean_defined([e["solve_rate_all_tasks"][k] for e in eb]) for k in arm_keys
                    },
                    "solve_rate_nonempty_admitted": {
                        k: _mean_defined([e["solve_rate_nonempty_admitted"][k] for e in eb]) for k in arm_keys
                    },
                }
                if eb
                else None
            ),
        }

    by_regime = {
        reg: _agg_subset([r for r in records if r["regime"] == reg])
        for reg in regimes
    }

    return {
        "n_total_matrices": len(records),
        "global_verification_bounds": {
            "max_abs_err_beta_ZeroW0": max_beta_err_zero,
            "max_abs_err_beta_form_M_ZeroW0": max_beta_form_m_err_zero,
            "max_abs_err_alpha_ZeroW0": max_alpha_err_zero,
            "max_abs_err_beta_SignedPrior": max_beta_err_signed,
            "max_abs_err_beta_form_M_SignedPrior": max_beta_form_m_err_signed,
            "max_abs_err_alpha_SignedPrior": max_alpha_err_signed,
            "max_abs_err_cross_term_M_vs_S": max_cross_term_err,
            "max_abs_err_matrix_lam_WP_Minv_vs_SR_PR": max_matrix_id_err,
            "max_abs_err_QR_factored_vs_explicit": max_qr_factored_err,
            "max_abs_err_additive_decomp": max_additive_decomp_err,
            "max_sym_err_S_R_and_Q_R": max_sym_err,
            "max_abs_err_counterfactual_zero_delta_alpha0": max_counterfactual_err,
            "max_all_identity_abs_err": max_all_identity_err,
            "min_eig_S_R": min_eig_S_R,
            "min_eig_Q_R": min_eig_Q_R,
            "all_schur_errors_le_1e_10": all_schur_errors_ok,
            "all_S_R_and_Q_R_psd": all_psd_ok,
            "all_passed": domain_all_passed,
            "verdict": "PASS" if domain_all_passed else "FAIL",
        },
        "overall_summary": _agg_subset(records),
        "by_regime": by_regime,
    }


def build_global_gates(prog_summary: Dict[str, Any], slia_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Build top-level automated PASS/FAIL gate covering ALL Schur, matrix, QR, and PSD invariants."""
    gv_p = prog_summary["global_verification_bounds"]
    gv_s = slia_summary["global_verification_bounds"]
    overall_max_schur_err = max(
        float(gv_p["max_all_identity_abs_err"]),
        float(gv_s["max_all_identity_abs_err"]),
    )
    overall_max_matrix_id_err = max(
        float(gv_p["max_abs_err_matrix_lam_WP_Minv_vs_SR_PR"]),
        float(gv_s["max_abs_err_matrix_lam_WP_Minv_vs_SR_PR"]),
    )
    overall_max_qr_factored_err = max(
        float(gv_p["max_abs_err_QR_factored_vs_explicit"]),
        float(gv_s["max_abs_err_QR_factored_vs_explicit"]),
    )
    overall_min_s = min(float(gv_p["min_eig_S_R"]), float(gv_s["min_eig_S_R"]))
    overall_min_q = min(float(gv_p["min_eig_Q_R"]), float(gv_s["min_eig_Q_R"]))
    all_finite_vals = all(
        math.isfinite(float(x))
        for x in (
            gv_p["max_all_identity_abs_err"],
            gv_s["max_all_identity_abs_err"],
            gv_p["max_abs_err_matrix_lam_WP_Minv_vs_SR_PR"],
            gv_s["max_abs_err_matrix_lam_WP_Minv_vs_SR_PR"],
            gv_p["max_abs_err_QR_factored_vs_explicit"],
            gv_s["max_abs_err_QR_factored_vs_explicit"],
            gv_p["min_eig_S_R"],
            gv_s["min_eig_S_R"],
            gv_p["min_eig_Q_R"],
            gv_s["min_eig_Q_R"],
        )
    )
    all_identities_ok = bool(
        all_finite_vals
        and gv_p["all_schur_errors_le_1e_10"]
        and gv_s["all_schur_errors_le_1e_10"]
        and overall_max_schur_err <= 1e-10
        and overall_max_matrix_id_err <= 1e-10
        and overall_max_qr_factored_err <= 1e-10
    )
    all_psd_ok = bool(
        all_finite_vals
        and gv_p["all_S_R_and_Q_R_psd"]
        and gv_s["all_S_R_and_Q_R_psd"]
        and overall_min_s >= -1e-10
        and overall_min_q >= -1e-10
    )
    all_passed = bool(all_identities_ok and all_psd_ok and gv_p["all_passed"] and gv_s["all_passed"])
    verdict = "PASS" if all_passed else "FAIL"
    return {
        "total_matrices_verified": int(prog_summary["n_total_matrices"] + slia_summary["n_total_matrices"]),
        "overall_max_schur_and_identity_abs_err": overall_max_schur_err,
        "overall_max_matrix_lam_WP_Minv_vs_SR_PR_abs_err": overall_max_matrix_id_err,
        "overall_max_QR_factored_vs_explicit_abs_err": overall_max_qr_factored_err,
        "overall_min_eig_S_R": overall_min_s,
        "overall_min_eig_Q_R": overall_min_q,
        "all_identities_le_1e_10": all_identities_ok,
        "all_S_R_and_Q_R_psd": all_psd_ok,
        "all_passed": all_passed,
        "verdict": verdict,
        "VERDICT": verdict,
    }


def run_full_schur_forensics_study(
    *,
    prog_seeds: Sequence[int] = DEFAULT_PROG_FORENSICS_SEEDS,
    prog_regimes: Sequence[str] = ALL_STAGE3_REGIMES,
    slia_seeds: Sequence[int] = DEFAULT_SLIA_FORENSICS_SEEDS,
    slia_regimes: Sequence[str] = P4_EXTERNAL_REGIMES,
    include_eval_top_b: bool = True,
) -> Dict[str, Any]:
    """Run complete read-only Schur-complement forensics across frozen internal `prog` and external `SyGuS-SLIA`."""
    t0 = time.perf_counter()

    # 1. Internal `prog` P2 forensics (default: 8 seeds 5000..5007 x 6 regimes T1..T6 = 48 matrices)
    t_prog0 = time.perf_counter()
    prog_adapter = FamilyAdapter("prog")
    prog_records: List[Dict[str, Any]] = []
    for seed in prog_seeds:
        for reg in prog_regimes:
            bundle, orig_thetas = extract_prog_p2_design_bundle(
                seed, reg, adapter=prog_adapter, include_step0_eval=include_eval_top_b
            )
            rec = analyze_design_bundle(bundle, orig_thetas=orig_thetas)
            assert check_record_verification_gate(rec, tol=1e-10)
            prog_records.append(rec)
    prog_elapsed_sec = time.perf_counter() - t_prog0

    # 2. External `SyGuS-SLIA` P4 forensics (default: 8 seeds 6000..6007 x 3 regimes E1..E3 = 24 matrices)
    t_slia0 = time.perf_counter()
    corpus = prepare_sygus_slia_corpus(max_cands=1000)
    eval_cache = precompute_slia_task_eval_cache(corpus) if include_eval_top_b else None
    slia_records: List[Dict[str, Any]] = []
    for seed in slia_seeds:
        for reg in slia_regimes:
            bundle, orig_thetas = extract_sygus_p4_design_bundle(
                seed, reg, corpus, task_eval_cache=eval_cache
            )
            rec = analyze_design_bundle(bundle, orig_thetas=orig_thetas)
            assert check_record_verification_gate(rec, tol=1e-10)
            slia_records.append(rec)
    slia_elapsed_sec = time.perf_counter() - t_slia0

    prog_summary = _summarize_domain_records(prog_records, prog_regimes)
    slia_summary = _summarize_domain_records(slia_records, slia_regimes)
    total_elapsed_sec = time.perf_counter() - t0
    global_gates = build_global_gates(prog_summary, slia_summary)

    return {
        "study_id": "R2_P1_SchurComplement_ProfiledRidge_Forensics",
        "closes_issue": "R1-P0-02",
        "read_only_frozen_sources": True,
        "elapsed_sec": {
            "total": round(total_elapsed_sec, 3),
            "internal_prog_p2": round(prog_elapsed_sec, 3),
            "external_sygus_slia_p4": round(slia_elapsed_sec, 3),
        },
        "global_gates": global_gates,
        "cross_domain_headline_comparison": {
            "internal_prog_p2": {
                "n_matrices": len(prog_records),
                "seeds": list(prog_seeds),
                "regimes": list(prog_regimes),
                "ratio_delta_alpha0_to_beta_ZeroW0_mean": (
                    prog_summary["overall_summary"]["norms_and_cosines_mean"]["ratio_delta_alpha0_to_beta_ZeroW0_mean"]
                ),
                "cos_delta_alpha0_vs_beta_ZeroW0_mean": (
                    prog_summary["overall_summary"]["norms_and_cosines_mean"]["cos_delta_alpha0_vs_beta_ZeroW0"]
                ),
                "cos_ZeroW0_vs_SignedPrior_mean": (
                    prog_summary["overall_summary"]["norms_and_cosines_mean"]["cos_ZeroW0_vs_SignedPrior"]
                ),
                "ratio_trace_Q_R_to_H_U_mean": (
                    prog_summary["overall_summary"]["spectrum_Q_R_vs_H_U_mean"]["ratio_trace_Q_R_to_H_U"]
                ),
                "effective_rank_Q_R_mean": (
                    prog_summary["overall_summary"]["spectrum_Q_R_vs_H_U_mean"]["effective_rank_Q_R"]
                ),
                "signed_prior_inverted_matrix_frac": (
                    prog_summary["overall_summary"]["base_score_inversion_mean"]["S_SignedPrior_plus_C0"][
                        "frac_matrices_inverted_ref_gt_pass"
                    ]
                ),
                "signed_prior_frac_s_star_gt_0": (
                    prog_summary["overall_summary"]["base_score_inversion_mean"]["S_SignedPrior_plus_C0"][
                        "frac_s_star_gt_0"
                    ]
                ),
            },
            "external_sygus_slia_p4": {
                "n_matrices": len(slia_records),
                "seeds": list(slia_seeds),
                "regimes": list(slia_regimes),
                "ratio_delta_alpha0_to_beta_ZeroW0_mean": (
                    slia_summary["overall_summary"]["norms_and_cosines_mean"]["ratio_delta_alpha0_to_beta_ZeroW0_mean"]
                ),
                "cos_delta_alpha0_vs_beta_ZeroW0_mean": (
                    slia_summary["overall_summary"]["norms_and_cosines_mean"]["cos_delta_alpha0_vs_beta_ZeroW0"]
                ),
                "cos_ZeroW0_vs_SignedPrior_mean": (
                    slia_summary["overall_summary"]["norms_and_cosines_mean"]["cos_ZeroW0_vs_SignedPrior"]
                ),
                "ratio_trace_Q_R_to_H_U_mean": (
                    slia_summary["overall_summary"]["spectrum_Q_R_vs_H_U_mean"]["ratio_trace_Q_R_to_H_U"]
                ),
                "effective_rank_Q_R_mean": (
                    slia_summary["overall_summary"]["spectrum_Q_R_vs_H_U_mean"]["effective_rank_Q_R"]
                ),
                "signed_prior_inverted_matrix_frac": (
                    slia_summary["overall_summary"]["base_score_inversion_mean"]["S_SignedPrior_plus_C0"][
                        "frac_matrices_inverted_ref_gt_pass"
                    ]
                ),
                "signed_prior_frac_s_star_gt_0": (
                    slia_summary["overall_summary"]["base_score_inversion_mean"]["S_SignedPrior_plus_C0"][
                        "frac_s_star_gt_0"
                    ]
                ),
            },
        },
        "internal_prog_p2": prog_summary,
        "external_sygus_slia_p4": slia_summary,
        "raw_records_prog_p2": prog_records,
        "raw_records_sygus_slia_p4": slia_records,
    }
