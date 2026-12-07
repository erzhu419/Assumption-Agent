"""Unit & Benchmark Verification Suite for Exact Schur-Complement / Profiled-Ridge Forensics (`R1-P0-02`)."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pytest

from hegel_machine.cognition.dir_a_continual_policy import FamilyAdapter
from hegel_machine.cognition.external_sygus_slia_p4 import prepare_sygus_slia_corpus
from hegel_machine.cognition.schur_profiled_ridge_forensics import (
    OfflineDesignBundle,
    analyze_design_bundle,
    compute_schur_profiled_ridge,
    exact_min_eig_centering_operator,
    extract_prog_p2_design_bundle,
    extract_sygus_p4_design_bundle,
)


def _make_synthetic_bundle(
    seed: int,
    *,
    n_u: int = 75,
    n_r: int = 180,
    d: int = 24,
    n_kinds: int = 6,
    heterogeneous_r_weights: bool = True,
) -> OfflineDesignBundle:
    rng = np.random.default_rng(seed)
    p = n_kinds + 1
    X_U = rng.normal(0.0, 1.0, size=(n_u, d))
    P_U = np.zeros((n_u, p), dtype=np.float64)
    pass_mask = rng.random(n_u) < 0.2
    y_U = np.where(pass_mask, rng.uniform(0.65, 1.0, size=n_u), 0.0)
    w_U = np.where(pass_mask, 3.0, 1.0) * (rng.uniform(0.5, 2.5, size=n_u) if heterogeneous_r_weights else 1.0)

    X_R = rng.normal(0.2, 1.1, size=(n_r, d))
    P_R = np.zeros((n_r, p), dtype=np.float64)
    kinds = rng.integers(0, n_kinds, size=n_r)
    for i, k in enumerate(kinds):
        P_R[i, int(k)] = 1.0
        P_R[i, -1] = 1.0
    y_R = np.zeros(n_r, dtype=np.float64)
    w_R = rng.uniform(0.4, 4.0, size=n_r) if heterogeneous_r_weights else np.ones(n_r, dtype=np.float64)

    return OfflineDesignBundle(
        domain="synthetic",
        seed=seed,
        regime="SYN_TEST",
        norm_l2=1e-2,
        base_dim=d,
        proof_dim=p,
        proof_dim_names=tuple(f"k{i}" for i in range(n_kinds)) + ("is_refuted",),
        X_U=X_U,
        P_U=P_U,
        y_U=y_U,
        w_U=w_U,
        pass_mask_U=pass_mask,
        X_R=X_R,
        P_R=P_R,
        y_R=y_R,
        w_R=w_R,
        proof_kinds_R=tuple(f"k{int(k)}" for k in kinds),
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_exact_schur_identities_and_cross_term_equivalence_synthetic(seed: int) -> None:
    """Prove both cross-term forms match to < 1e-12 and profiled solution matches joint solve to < 1e-12."""
    bundle = _make_synthetic_bundle(seed, heterogeneous_r_weights=(seed % 2 == 0))
    rng = np.random.default_rng(100 + seed)
    for alpha_0 in (
        np.zeros(bundle.proof_dim, dtype=np.float64),
        np.array([0.0] * (bundle.proof_dim - 1) + [-2.0], dtype=np.float64),
        rng.normal(0.0, 1.5, size=bundle.proof_dim),
    ):
        res = compute_schur_profiled_ridge(bundle, alpha_0)
        v = res["verification"]
        assert v["max_abs_err_beta_profile_vs_orig"] <= 1e-12
        assert v["max_abs_err_beta_form_M_vs_orig"] <= 1e-12
        assert v["max_abs_err_alpha_profile_vs_orig"] <= 1e-12
        assert v["max_abs_err_cross_term_M_vs_S"] <= 1e-12
        assert v["max_abs_err_matrix_lam_WP_Minv_vs_SR_PR"] <= 1e-12
        assert v["max_abs_err_QR_factored_vs_explicit"] <= 1e-12
        assert v["max_abs_err_additive_decomp"] <= 1e-12
        assert v["min_eig_S_R"] >= -1e-10
        assert v["min_eig_Q_R"] >= -1e-10


def test_within_proof_kind_centering_limit_as_lambda_vanishes() -> None:
    """As lam -> 0+ with mutually exclusive one-hot proof kinds, Q_R converges to exact within-group covariance."""
    rng = np.random.default_rng(42)
    n_r, d, K = 90, 10, 3
    X_R = rng.normal(0.0, 1.0, size=(n_r, d))
    kinds = rng.integers(0, K, size=n_r)
    P_R = np.zeros((n_r, K), dtype=np.float64)
    for i, k in enumerate(kinds):
        P_R[i, int(k)] = 1.0
    w_R = rng.uniform(0.5, 2.0, size=n_r)

    # Exact within-group weighted covariance sum_k sum_{i in R_k} w_i (x_i - x_bar_k)(x_i - x_bar_k)^T
    Q_within_exact = np.zeros((d, d), dtype=np.float64)
    for k in range(K):
        idx = np.where(kinds == k)[0]
        wk = w_R[idx]
        xk = X_R[idx]
        x_bar = (wk @ xk) / np.sum(wk)
        diff = xk - x_bar[None, :]
        Q_within_exact += (diff.T * wk) @ diff

    lam = 1e-9
    M_alpha = (P_R.T * w_R) @ P_R + lam * np.eye(K)
    WP = w_R[:, None] * P_R
    S_R = np.diag(w_R) - WP @ np.linalg.solve(M_alpha, WP.T)
    Q_R = X_R.T @ S_R @ X_R
    assert float(np.max(np.abs(Q_R - Q_within_exact))) <= 1e-7


def test_fast_svd_min_eig_matches_dense_eigvalsh_to_machine_precision() -> None:
    """Verify O(n_R * p^2) orthogonal SVD min-eigenvalue formula against O(n_R^3) dense eigvalsh."""
    rng = np.random.default_rng(7)
    n_r, p = 520, 12
    P_R = rng.integers(0, 2, size=(n_r, p)).astype(np.float64)
    for c in (1.0, 2.5):
        w_R = np.full(n_r, c, dtype=np.float64)
        lam = 18.5
        M_alpha = (P_R.T * w_R) @ P_R + lam * np.eye(p)
        WP = w_R[:, None] * P_R
        S_R = np.diag(w_R) - WP @ np.linalg.solve(M_alpha, WP.T)
        eig_dense = float(np.linalg.eigvalsh(S_R)[0])
        eig_fast = exact_min_eig_centering_operator(S_R, P_R, w_R, lam, dense_cutoff=100)
        assert abs(eig_dense - eig_fast) <= 1e-13

    # Also test heterogeneous weights > dense_cutoff branch (Lanczos eigsh)
    w_het = rng.uniform(0.5, 3.0, size=n_r)
    M_het = (P_R.T * w_het) @ P_R + 15.0 * np.eye(p)
    WP_het = w_het[:, None] * P_R
    S_het = np.diag(w_het) - WP_het @ np.linalg.solve(M_het, WP_het.T)
    eig_dense_het = float(np.linalg.eigvalsh(S_het)[0])
    eig_lanczos = exact_min_eig_centering_operator(S_het, P_R, w_het, 15.0, dense_cutoff=100)
    assert abs(eig_dense_het - eig_lanczos) <= 1e-10


def test_frozen_internal_prog_p2_schur_and_counterfactual() -> None:
    """Verify exact Schur identities (<= 1e-10) and counterfactual recovery on real frozen P2 `prog`."""
    adapter = FamilyAdapter("prog")
    for regime in ("T1_NativeRelated", "T4_NativeCompOOD"):
        bundle, orig_thetas = extract_prog_p2_design_bundle(
            5000, regime, adapter=adapter, include_step0_eval=True
        )
        rec = analyze_design_bundle(bundle, orig_thetas=orig_thetas)
        vz = rec["verification"]["B11_ProofZeroW0"]
        vs = rec["verification"]["S_SignedPrior_plus_C0"]
        assert vz["max_abs_err_beta_profile_vs_orig"] <= 1e-10
        assert vz["max_abs_err_alpha_profile_vs_orig"] <= 1e-10
        assert vs["max_abs_err_beta_profile_vs_orig"] <= 1e-10
        assert vs["max_abs_err_alpha_profile_vs_orig"] <= 1e-10
        assert vs["max_abs_err_cross_term_M_vs_S"] <= 1e-10
        assert vs["max_abs_err_cross_term_M_vs_S_sw_normalized"] <= 1e-12
        assert vs["max_rel_err_cross_term_M_vs_S"] <= 1e-12
        assert vs["min_eig_S_R"] >= -1e-10
        assert vs["min_eig_Q_R"] >= -1e-10
        assert rec["verification"]["counterfactual_zero_delta_alpha0_err_vs_ZeroW0_orig"] <= 1e-10


def test_frozen_external_sygus_slia_p4_split6000_schur_and_inversion() -> None:
    """Verify exact Schur identities and reproduce split-6000 base-score reversal on frozen P4 `SyGuS-SLIA`."""
    corpus = prepare_sygus_slia_corpus(max_cands=1000)
    bundle, orig_thetas = extract_sygus_p4_design_bundle(6000, "E1_FamilyDisjoint_B12", corpus)
    rec = analyze_design_bundle(bundle, orig_thetas=orig_thetas)

    # Confirm exact frozen Split 6000 counts reported in Round-1 audit
    assert rec["counts"]["n_total"] == 2160
    assert rec["counts"]["n_refuted"] == 1612
    assert rec["counts"]["n_pass"] == 10

    # Confirm exact Schur-complement and counterfactual errors <= 1e-10
    vz = rec["verification"]["B11_ProofZeroW0"]
    vs = rec["verification"]["S_SignedPrior_plus_C0"]
    assert vz["max_abs_err_beta_profile_vs_orig"] <= 1e-10
    assert vz["max_abs_err_alpha_profile_vs_orig"] <= 1e-10
    assert vs["max_abs_err_beta_profile_vs_orig"] <= 1e-10
    assert vs["max_abs_err_alpha_profile_vs_orig"] <= 1e-10
    assert vs["max_abs_err_cross_term_M_vs_S"] <= 1e-10
    assert vs["max_abs_err_cross_term_M_vs_S_sw_normalized"] <= 1e-12
    assert vs["max_rel_err_cross_term_M_vs_S"] <= 1e-12
    assert vs["min_eig_S_R"] >= -1e-10
    assert vs["min_eig_Q_R"] >= -1e-10
    assert rec["verification"]["counterfactual_zero_delta_alpha0_err_vs_ZeroW0_orig"] <= 1e-10

    # Confirm base-score inversion under SignedPrior (`w0[-1] = -2.0`) vs uninverted ZeroW0
    inv_z = rec["base_score_inversion"]["B11_ProofZeroW0"]
    inv_s = rec["base_score_inversion"]["S_SignedPrior_plus_C0"]
    assert inv_z["inverted_ref_gt_pass"] is False
    assert inv_s["inverted_ref_gt_pass"] is True
    assert inv_s["frac_s_star_gt_0"] == pytest.approx(1.0)
    assert abs(inv_s["mean_x_ref_beta"] - 0.3199) < 1e-3
    assert abs(inv_s["mean_x_pass_beta"] - 0.1752) < 1e-3
