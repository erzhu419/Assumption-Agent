"""Mathematical Invariants (`LIK-01..10`) and Controlled Synthetic Worlds (`MT-W1..W6`) for `tcal_c0_engine.py`."""

from __future__ import annotations

import numpy as np
import pytest

from hegel_machine.cognition.tcal_c0_engine import (
    TCAL_ARMS,
    _make_family_grouped_folds,
    _sigmoid,
    build_tcal_policy,
)


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def _fit_signed_mse_ref(
    X: np.ndarray,
    y_pass: np.ndarray,
    w: np.ndarray,
    is_refuted: np.ndarray,
    proof_kind_idx: np.ndarray,
    n_proof_kinds: int,
    *,
    w0_last: float = -2.0,
    norm_l2: float = 1e-2,
) -> np.ndarray:
    """Reproduce exact frozen `S_SignedPrior_plus_C0` linear ridge base weights for counterexample tests."""
    n, d = X.shape
    p_dim = n_proof_kinds + 1
    P = np.zeros((n, p_dim), dtype=np.float64)
    for i in range(n):
        if is_refuted[i]:
            P[i, -1] = 1.0
            if 0 <= proof_kind_idx[i] < n_proof_kinds:
                P[i, proof_kind_idx[i]] = 1.0
    Z = np.hstack([X, P])
    y_eff = np.where(is_refuted, 0.0, y_pass)
    w0 = np.zeros(d + p_dim, dtype=np.float64)
    w0[-1] = w0_last
    lam = norm_l2 * float(np.sum(w))
    A = (Z.T * w) @ Z + lam * np.eye(d + p_dim, dtype=np.float64)
    b = Z.T @ (w * y_eff) + lam * w0
    theta = np.linalg.solve(A, b)
    return theta[:d]


def _make_synthetic_dataset(
    seed: int,
    *,
    n_train: int = 800,
    n_test: int = 600,
    d: int = 40,
    n_proof_kinds: int = 8,
    mode: str = "shared_subspace",
    n_families: int = 12,
):
    """Controlled synthetic world generator for `MT-W1..W6`."""
    rng = np.random.default_rng(seed)
    X_all = rng.normal(0.0, 1.0, size=(n_train + n_test, d))
    # Prepend constant bias column 1.0 just like real `prog` / `SyGuS-SLIA` features!
    X_all[:, 0] = 1.0

    # Orthonormal latent subspace basis (excluding bias col 0)
    Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d - 1, 16)))
    U_sig = Q[:, :4]      # 4D true passability subspace
    U_orth = Q[:, 4:12]   # 8D orthogonal subspace

    if mode == "shared_subspace":
        # MT-W1: Pass head lives in 4D U_sig; typed proof kinds span U_sig cleanly; sparse unrefuted positives!
        w_true = np.zeros(d)
        w_true[1:] = U_sig @ np.array([1.8, -1.5, 1.3, -1.1])
        W_pk = np.zeros((d, n_proof_kinds))
        for k in range(n_proof_kinds):
            c = rng.normal(0.0, 1.0, size=4)
            c /= max(np.linalg.norm(c), 1e-8)
            W_pk[1:, k] = 2.6 * (U_sig @ c)
        ref_prob_target = 0.72
        pass_bias = -2.2
    elif mode == "orthogonal":
        # MT-W2: Proof kinds live strictly in orthogonal U_orth (zero shared information with U_sig)
        w_true = np.zeros(d)
        w_true[1:] = U_sig @ np.array([1.6, -1.4, 1.2, -1.0])
        W_pk = np.zeros((d, n_proof_kinds))
        for k in range(n_proof_kinds):
            c = rng.normal(0.0, 1.0, size=8)
            c /= max(np.linalg.norm(c), 1e-8)
            W_pk[1:, k] = 2.4 * (U_orth @ c)
        ref_prob_target = 0.70
        pass_bias = -1.2
    elif mode == "adversarial":
        # MT-W3: Sparse positives + mean-shifted refuted rows anti-aligned with w_true so Signed-MSE
        # inverts w_base (as in P4), while unrefuted rows remain cleanly separable along w_true!
        w_true = np.zeros(d)
        w_true[1:] = U_sig @ np.array([2.2, -1.8, 1.5, -1.1])
        W_pk = np.zeros((d, n_proof_kinds))
        for k in range(n_proof_kinds):
            W_pk[1:, k] = 2.0 * (U_orth[:, k % 8]) - 0.8 * (w_true[1:] / np.linalg.norm(w_true[1:]))
        ref_prob_target = 0.84
        pass_bias = -2.4
    elif mode == "ultra_sparse":
        # MT-W4: External SyGuS-like regime (90% refuted, ~0.8% overall pass rate, shared subspace)
        w_true = np.zeros(d)
        w_true[1:] = U_sig @ np.array([2.2, -1.8, 1.5, -1.2])
        W_pk = np.zeros((d, n_proof_kinds))
        for k in range(n_proof_kinds):
            c = rng.normal(0.0, 1.0, size=4)
            c /= max(np.linalg.norm(c), 1e-8)
            W_pk[1:, k] = 2.8 * (U_sig @ c)
        ref_prob_target = 0.88
        pass_bias = -3.0
    elif mode == "rare_pivot":
        # MT-W5: 1 rare critical proof kind (k=0) spans U_sig[0..2]; 7 frequent noise kinds span U_orth!
        w_true = np.zeros(d)
        w_true[1:] = U_sig @ np.array([2.4, -1.6, 0.0, 0.0])
        W_pk = np.zeros((d, n_proof_kinds))
        W_pk[1:, 0] = 3.2 * (U_sig @ np.array([0.8, -0.6, 0.0, 0.0]))
        for k in range(1, n_proof_kinds):
            W_pk[1:, k] = 2.2 * U_orth[:, (k - 1) % 8]
        ref_prob_target = 0.65
        pass_bias = -1.6
    else:
        raise ValueError(mode)

    # Generate typed static refutations
    logits_pk = X_all @ W_pk
    if mode == "rare_pivot":
        # Kind 0 is rare (~6% of rows) while 7 noise kinds together refute ~60% (leaving ~35% unrefuted!)
        pk_bias = np.array([-3.0] + [-2.2] * (n_proof_kinds - 1))
        probs_pk = _sigmoid(logits_pk + pk_bias[None, :])
        fired = rng.random(size=probs_pk.shape) < probs_pk
        is_ref = np.any(fired, axis=1)
        pk_idx = np.full(n_train + n_test, -1, dtype=np.int64)
        for i in range(n_train + n_test):
            if fired[i, 0]:
                pk_idx[i] = 0
            elif is_ref[i]:
                ks = np.flatnonzero(fired[i])
                pk_idx[i] = int(ks[np.argmax(logits_pk[i, ks])])
    else:
        max_l = np.max(logits_pk, axis=1)
        # Calibrate refutation cutoff STRICTLY on training features [:n_train] (zero train/test fixture coupling!)
        thresh = float(np.quantile(max_l[:n_train], 1.0 - ref_prob_target))
        is_ref = max_l >= thresh
        pk_idx = np.where(is_ref, np.argmax(logits_pk, axis=1), -1).astype(np.int64)
        if mode == "adversarial":
            # Add feature mean shift on refuted rows (matching SyGuS-SLIA adversarial shift against Signed-MSE!)
            X_all[is_ref, 1:] += -1.35 * (w_true[1:] / np.linalg.norm(w_true[1:]))

    # True pass outcome strictly zero when is_ref == True (sound C0!)
    p_pass = _sigmoid(X_all @ w_true + pass_bias)
    y_pass = np.where(is_ref, 0.0, (rng.random(n_train + n_test) < p_pass).astype(np.float64))
    # Ensure at least 6 unrefuted positives in train so CV & models are well-posed
    tr_u = np.flatnonzero(~is_ref[:n_train])
    if int(np.sum(y_pass[tr_u])) < 8 and tr_u.size >= 10:
        top_pos = tr_u[np.argsort(p_pass[tr_u])[-8:]]
        y_pass[top_pos] = 1.0

    w_tr = np.where(y_pass[:n_train] > 0.5, 3.0, 1.0)
    fam_tr = np.arange(n_train) % n_families
    return {
        "X_tr": X_all[:n_train],
        "y_tr": y_pass[:n_train],
        "w_tr": w_tr,
        "ref_tr": is_ref[:n_train],
        "pk_tr": pk_idx[:n_train],
        "fam_tr": fam_tr,
        "X_te": X_all[n_train:],
        "y_te": y_pass[n_train:],
        "ref_te": is_ref[n_train:],
        "pk_te": pk_idx[n_train:],
        "p_te": p_pass[n_train:],
        "n_proof_kinds": n_proof_kinds,
    }


# ===========================================================================
# Mathematical Invariants LIK-01 .. LIK-10
# ===========================================================================

def test_lik_01_exact_zero_grad_and_fisher_on_refuted_rows() -> None:
    ds = _make_synthetic_dataset(101, n_train=240, d=16, n_proof_kinds=4)
    ref_m = ds["ref_tr"]
    for arm in ("C1_CleanLogit_C0", "C3_BinaryAux_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0"):
        pol = build_tcal_policy(arm, ds["X_tr"].shape[1], ds["n_proof_kinds"], seed=7)
        diag = pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
        assert diag["grad_main_on_refuted_norm"] == 0.0
        assert diag["fisher_refuted_norm"] == 0.0
        g_ref, f_ref = pol.compute_main_grad_and_fisher_on_rows(
            ds["X_tr"][ref_m], ds["y_tr"][ref_m], ds["w_tr"][ref_m], np.ones(int(np.sum(ref_m)), dtype=bool)
        )
        assert float(np.max(np.abs(g_ref))) == 0.0
        assert float(np.max(np.abs(f_ref))) == 0.0


def test_lik_02_exact_decoupling_to_c1() -> None:
    ds = _make_synthetic_dataset(102, n_train=260, d=16, n_proof_kinds=4)
    c1 = build_tcal_policy("C1_CleanLogit_C0", ds["X_tr"].shape[1], 4, fixed_hparams={"lam_2": 0.1})
    c1.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])

    c4a_dec = build_tcal_policy("C4a_TCAL_Nuclear_C0", ds["X_tr"].shape[1], 4, fixed_hparams={"lam_star": 0.0, "lam_2": 0.1})
    c4a_dec.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
    assert float(np.max(np.abs(c4a_dec.w_pass - c1.w_pass))) < 1e-8
    assert abs(c4a_dec.b_pass - c1.b_pass) < 1e-8

    c4b_iso = build_tcal_policy(
        "C4b_PCST_Subspace_C0", ds["X_tr"].shape[1], 4, fixed_hparams={"rank_r": 4, "lam_par": 0.1, "lam_perp": 0.1}
    )
    c4b_iso.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
    assert float(np.max(np.abs(c4b_iso.w_pass - c1.w_pass))) < 1e-8
    assert abs(c4b_iso.b_pass - c1.b_pass) < 1e-8


def test_lik_03_r02_equals_r04_invariance_for_c1() -> None:
    ds = _make_synthetic_dataset(103, n_train=200, d=16, n_proof_kinds=4)
    u = ~ds["ref_tr"]
    X_u, y_u, w_u, fam_u = ds["X_tr"][u], ds["y_tr"][u], ds["w_tr"][u], ds["fam_tr"][u]
    n_u = int(np.sum(u))

    # Test BOTH fixed lam_2 AND default inner-CV (fixed_hparams=None) with family_ids!
    for fhp in ({"lam_2": 0.05}, None):
        c1_clean = build_tcal_policy("C1_CleanLogit_C0", 16, 4, fixed_hparams=fhp)
        c1_clean.fit_archive(X_u, y_u, w_u, np.zeros(n_u, dtype=bool), np.full(n_u, -1), family_ids=fam_u)

        for n_extra in (25, 5000):
            rng = np.random.default_rng(999 + n_extra)
            X_extra = rng.normal(50.0, 20.0, size=(n_extra, 16))
            X_extra[:, 0] = 1.0
            # Append refuted rows into EXISTING families (stressing tie-breaking!) AND a new refuted-only family!
            fam_extra = np.where(np.arange(n_extra) % 5 == 0, 9999, fam_u[np.arange(n_extra) % n_u])
            X_big = np.vstack([X_u, X_extra])
            y_big = np.concatenate([y_u, np.zeros(n_extra)])
            w_big = np.concatenate([w_u, np.full(n_extra, 10.0)])
            ref_big = np.concatenate([np.zeros(n_u, dtype=bool), np.ones(n_extra, dtype=bool)])
            pk_big = np.concatenate([np.full(n_u, -1), rng.integers(0, 4, size=n_extra)])
            fam_big = np.concatenate([fam_u, fam_extra])

            c1_big = build_tcal_policy("C1_CleanLogit_C0", 16, 4, fixed_hparams=fhp)
            c1_big.fit_archive(X_big, y_big, w_big, ref_big, pk_big, family_ids=fam_big)
            assert c1_big._selected_hparams == c1_clean._selected_hparams
            assert float(np.max(np.abs(c1_big.w_pass - c1_clean.w_pass))) < 1e-12
            assert abs(c1_big.b_pass - c1_clean.b_pass) < 1e-12


def test_lik_04_convex_optimality_kkt() -> None:
    ds = _make_synthetic_dataset(104, n_train=240, d=14, n_proof_kinds=4)
    for arm, hp in [
        ("C1_CleanLogit_C0", {"lam_2": 0.05}),
        ("C2_AdditiveLogit_C0", {"lam_2": 0.05}),
        ("C4b_PCST_Subspace_C0", {"rank_r": 3, "lam_par": 0.02, "lam_perp": 0.2}),
    ]:
        pol = build_tcal_policy(arm, 14, 4, fixed_hparams=hp)
        diag = pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"])
        assert diag["opt_grad_norm"] < 1e-6

    c4a = build_tcal_policy("C4a_TCAL_Nuclear_C0", 14, 4, fixed_hparams={"lam_star": 0.02, "lam_2": 0.05})
    diag_a = c4a.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"])
    assert diag_a["prox_grad_norm"] < 1e-4


def test_lik_05_monotonic_explaining_away_limit_c2() -> None:
    ds = _make_synthetic_dataset(105, n_train=240, d=14, n_proof_kinds=4)
    ref_m = ds["ref_tr"]
    norms = []
    # Decreasing lam_proof lets alpha_proof grow strongly negative -> exact fitted-logit refuted grad vanishes!
    for lam_p in (1.0, 1e-2, 1e-6):
        pol = build_tcal_policy("C2_AdditiveLogit_C0", 14, 4, fixed_hparams={"lam_2": 0.05, "lam_proof": lam_p})
        pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"])
        g_ref, _ = pol.compute_main_grad_and_fisher_on_rows(
            ds["X_tr"][ref_m],
            np.zeros(int(np.sum(ref_m))),
            ds["w_tr"][ref_m],
            np.ones(int(np.sum(ref_m)), dtype=bool),
            proof_kind_idx=ds["pk_tr"][ref_m],
        )
        norms.append(float(np.linalg.norm(g_ref)))
    assert norms[0] > norms[1] > norms[2]
    assert norms[2] < 5e-4


def test_lik_06_non_inversion_under_sparse_positives() -> None:
    ds = _make_synthetic_dataset(106, n_train=600, d=24, n_proof_kinds=6, mode="ultra_sparse")
    for arm in ("C1_CleanLogit_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0"):
        pol = build_tcal_policy(arm, 24, 6, seed=11)
        pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
        sc_pass = pol.score_base(ds["X_tr"][(~ds["ref_tr"]) & (ds["y_tr"] > 0.5)])
        sc_ref = pol.score_base(ds["X_tr"][ds["ref_tr"]])
        assert float(np.mean(sc_pass)) > float(np.mean(sc_ref))


def test_lik_07_stratified_shuffled_control_invariants() -> None:
    ds = _make_synthetic_dataset(107, n_train=300, d=18, n_proof_kinds=6)
    orig_hist = [int(np.sum(ds["pk_tr"][ds["ref_tr"]] == k)) for k in range(6)]
    for arm in ("C5a_ShuffledProof_Nuclear_C0", "C5b_ShuffledProof_Subspace_C0"):
        pol = build_tcal_policy(arm, 18, 6, seed=42)
        diag = pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
        assert diag["n_refuted"] == int(np.sum(ds["ref_tr"]))
        assert diag["n_unrefuted"] == int(np.sum(~ds["ref_tr"]))
        assert diag["pk_used_refuted_hist"] == orig_hist


def test_lik_08_bit_for_bit_determinism() -> None:
    ds = _make_synthetic_dataset(108, n_train=240, d=16, n_proof_kinds=5)
    for arm in TCAL_ARMS:
        p1 = build_tcal_policy(arm, 16, 5, seed=77)
        p2 = build_tcal_policy(arm, 16, 5, seed=77)
        p1.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
        p2.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
        assert float(np.max(np.abs(p1.w_pass - p2.w_pass))) == 0.0
        assert p1.b_pass == p2.b_pass


def test_lik_09_zero_label_leakage_on_refuted_rows() -> None:
    ds = _make_synthetic_dataset(109, n_train=240, d=16, n_proof_kinds=5)
    y_corrupt = ds["y_tr"].copy()
    y_corrupt[ds["ref_tr"]] = 1.0  # Poison refuted labels!
    for arm in (
        "C0_MSE_B01",
        "C1_CleanLogit_C0",
        "C3_BinaryAux_C0",
        "C4a_TCAL_Nuclear_C0",
        "C4b_PCST_Subspace_C0",
        "C5a_ShuffledProof_Nuclear_C0",
        "C5b_ShuffledProof_Subspace_C0",
    ):
        p1 = build_tcal_policy(arm, 16, 5, seed=3)
        p2 = build_tcal_policy(arm, 16, 5, seed=3)
        p1.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
        p2.fit_archive(ds["X_tr"], y_corrupt, ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
        assert float(np.max(np.abs(p1.w_pass - p2.w_pass))) == 0.0
        assert p1.b_pass == p2.b_pass


def test_lik_10_inner_family_cv_disjoint_and_noise_safe() -> None:
    ds = _make_synthetic_dataset(110, n_train=300, d=20, n_proof_kinds=6, mode="orthogonal", n_families=12)
    folds = _make_family_grouped_folds(ds["ref_tr"], ds["y_tr"], ds["fam_tr"], n_folds=3)
    assert len(folds) == 3
    for tr_m, va_m in folds:
        assert set(ds["fam_tr"][tr_m]).isdisjoint(set(ds["fam_tr"][va_m]))
    # Pure noise proof labels -> CV must not cause negative transfer vs C1
    rng = np.random.default_rng(110)
    noise_pk = np.where(ds["ref_tr"], rng.integers(0, 6, size=len(ds["ref_tr"])), -1)
    c1 = build_tcal_policy("C1_CleanLogit_C0", 20, 6, seed=1)
    c4b = build_tcal_policy("C4b_PCST_Subspace_C0", 20, 6, seed=1)
    c1.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], noise_pk, ds["fam_tr"])
    c4b.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], noise_pk, ds["fam_tr"])
    u_te = ~ds["ref_te"]
    assert _auroc(ds["y_te"][u_te], c4b.score_base(ds["X_te"][u_te])) >= _auroc(ds["y_te"][u_te], c1.score_base(ds["X_te"][u_te])) - 0.025


def test_lik_11_matched_fallback_grid_and_fold_local_cv() -> None:
    """With zero proof information, default inner-CV C4a/C4b MUST match default inner-CV C1 identically."""
    ds = _make_synthetic_dataset(111, n_train=240, d=16, n_proof_kinds=5, mode="orthogonal", n_families=12)
    u = ~ds["ref_tr"]
    X_u, y_u, w_u, fam_u = ds["X_tr"][u], ds["y_tr"][u], ds["w_tr"][u], ds["fam_tr"][u]
    n_u = int(np.sum(u))
    no_ref = np.zeros(n_u, dtype=bool)
    no_pk = np.full(n_u, -1, dtype=np.int64)

    c1 = build_tcal_policy("C1_CleanLogit_C0", 16, 5, seed=9)
    c4a = build_tcal_policy("C4a_TCAL_Nuclear_C0", 16, 5, seed=9)
    c4b = build_tcal_policy("C4b_PCST_Subspace_C0", 16, 5, seed=9)
    c1.fit_archive(X_u, y_u, w_u, no_ref, no_pk, family_ids=fam_u)
    c4a.fit_archive(X_u, y_u, w_u, no_ref, no_pk, family_ids=fam_u)
    c4b.fit_archive(X_u, y_u, w_u, no_ref, no_pk, family_ids=fam_u)
    assert float(np.max(np.abs(c4a.w_pass - c1.w_pass))) < 1e-8
    assert float(np.max(np.abs(c4b.w_pass - c1.w_pass))) < 1e-8
    assert abs(c4a.b_pass - c1.b_pass) < 1e-8
    assert abs(c4b.b_pass - c1.b_pass) < 1e-8

    # Also verify fold-local C5 zero validation leakage: changing proof labels ONLY inside a validation fold
    # produces identical training-fold auxiliary targets (never leaks held-out proof labels across folds!)
    ds2 = _make_synthetic_dataset(112, n_train=240, d=16, n_proof_kinds=6, mode="shared_subspace", n_families=12)
    folds = _make_family_grouped_folds(ds2["ref_tr"], ds2["y_tr"], ds2["fam_tr"], n_folds=3)
    tr_m0, va_m0 = folds[0]
    from hegel_machine.cognition.tcal_c0_engine import _build_aux_targets
    pk_mut = ds2["pk_tr"].copy()
    va_ref = np.flatnonzero(va_m0 & ds2["ref_tr"])
    pk_mut[va_ref[:2]] = 5  # mutate held-out validation fold proof labels only
    Z1, ids1, _ = _build_aux_targets(ds2["ref_tr"][tr_m0], ds2["pk_tr"][tr_m0], 6, binary_only=False, shuffle_seed=12345)
    Z2, ids2, _ = _build_aux_targets(ds2["ref_tr"][tr_m0], pk_mut[tr_m0], 6, binary_only=False, shuffle_seed=12345)
    assert ids1 == ids2
    assert np.array_equal(Z1, Z2)


# ===========================================================================
# Controlled Synthetic Worlds MT-W1 .. MT-W6
# ===========================================================================

def test_mt_w1_shared_low_rank_subspace_c4_beats_c1_c3_c5() -> None:
    aucs = {k: [] for k in ("C1_CleanLogit_C0", "C3_BinaryAux_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0",
                            "C5a_ShuffledProof_Nuclear_C0", "C5b_ShuffledProof_Subspace_C0")}
    for sd in (201, 202, 203, 204):
        ds = _make_synthetic_dataset(sd, n_train=600, n_test=600, d=48, n_proof_kinds=8, mode="shared_subspace")
        u_te = ~ds["ref_te"]
        for arm in aucs:
            pol = build_tcal_policy(arm, 48, 8, seed=sd)
            pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
            aucs[arm].append(_auroc(ds["y_te"][u_te], pol.score_base(ds["X_te"][u_te])))

    m = {k: float(np.mean(v)) for k, v in aucs.items()}
    assert m["C4a_TCAL_Nuclear_C0"] > m["C1_CleanLogit_C0"] + 0.03, m
    assert m["C4a_TCAL_Nuclear_C0"] > m["C3_BinaryAux_C0"] + 0.02, m
    assert m["C4a_TCAL_Nuclear_C0"] > m["C5a_ShuffledProof_Nuclear_C0"] + 0.02, m
    assert m["C4b_PCST_Subspace_C0"] > m["C1_CleanLogit_C0"] + 0.04, m
    assert m["C4b_PCST_Subspace_C0"] > m["C3_BinaryAux_C0"] + 0.03, m
    assert m["C4b_PCST_Subspace_C0"] > m["C5b_ShuffledProof_Subspace_C0"] + 0.03, m


def test_mt_w2_orthogonal_irrelevant_proof_no_negative_transfer() -> None:
    aucs = {k: [] for k in ("C1_CleanLogit_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0")}
    for sd in (301, 302, 303):
        ds = _make_synthetic_dataset(sd, n_train=500, n_test=500, d=36, n_proof_kinds=8, mode="orthogonal")
        u_te = ~ds["ref_te"]
        for arm in aucs:
            pol = build_tcal_policy(arm, 36, 8, seed=sd)
            pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
            aucs[arm].append(_auroc(ds["y_te"][u_te], pol.score_base(ds["X_te"][u_te])))
    m = {k: float(np.mean(v)) for k, v in aucs.items()}
    assert m["C4a_TCAL_Nuclear_C0"] >= m["C1_CleanLogit_C0"] - 0.02, m
    assert m["C4b_PCST_Subspace_C0"] >= m["C1_CleanLogit_C0"] - 0.02, m


def test_mt_w3_adversarial_inverted_proof_beats_signed_mse() -> None:
    aucs = {k: [] for k in ("SignedMSE", "C1_CleanLogit_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0")}
    for sd in (401, 402, 403):
        ds = _make_synthetic_dataset(sd, n_train=700, n_test=600, d=32, n_proof_kinds=6, mode="adversarial")
        u_te = ~ds["ref_te"]
        w_mse = _fit_signed_mse_ref(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], 6, w0_last=-2.0)
        aucs["SignedMSE"].append(_auroc(ds["y_te"][u_te], ds["X_te"][u_te] @ w_mse))
        for arm in ("C1_CleanLogit_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0"):
            pol = build_tcal_policy(arm, 32, 6, seed=sd)
            pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
            aucs[arm].append(_auroc(ds["y_te"][u_te], pol.score_base(ds["X_te"][u_te])))
    m = {k: float(np.mean(v)) for k, v in aucs.items()}
    assert m["C4a_TCAL_Nuclear_C0"] > m["SignedMSE"] + 0.10, m
    assert m["C4b_PCST_Subspace_C0"] > m["SignedMSE"] + 0.10, m
    assert m["C4a_TCAL_Nuclear_C0"] >= m["C1_CleanLogit_C0"] - 0.03, m


def test_mt_w4_ultra_sparse_sygus_regime() -> None:
    aucs = {k: [] for k in ("SignedMSE", "C1_CleanLogit_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0")}
    for sd in (501, 502, 503):
        ds = _make_synthetic_dataset(sd, n_train=900, n_test=800, d=40, n_proof_kinds=8, mode="ultra_sparse")
        u_te = ~ds["ref_te"]
        w_mse = _fit_signed_mse_ref(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], 8, w0_last=-2.0)
        aucs["SignedMSE"].append(_auroc(ds["y_te"][u_te], ds["X_te"][u_te] @ w_mse))
        for arm in ("C1_CleanLogit_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0"):
            pol = build_tcal_policy(arm, 40, 8, seed=sd)
            pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
            aucs[arm].append(_auroc(ds["y_te"][u_te], pol.score_base(ds["X_te"][u_te])))
    m = {k: float(np.mean(v)) for k, v in aucs.items()}
    assert m["C4a_TCAL_Nuclear_C0"] >= m["C1_CleanLogit_C0"] - 0.01, m
    assert m["C4b_PCST_Subspace_C0"] >= m["C1_CleanLogit_C0"] + 0.02, m
    assert m["C4b_PCST_Subspace_C0"] > m["SignedMSE"] + 0.08, m


def test_mt_w5_rare_critical_pivot_beats_binary_and_shuffled() -> None:
    aucs = {k: [] for k in ("C1_CleanLogit_C0", "C3_BinaryAux_C0", "C4b_PCST_Subspace_C0", "C5b_ShuffledProof_Subspace_C0")}
    for sd in (601, 602, 603, 604):
        ds = _make_synthetic_dataset(sd, n_train=700, n_test=600, d=48, n_proof_kinds=8, mode="rare_pivot")
        u_te = ~ds["ref_te"]
        for arm in aucs:
            pol = build_tcal_policy(arm, 48, 8, seed=sd)
            pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], ds["fam_tr"])
            aucs[arm].append(_auroc(ds["y_te"][u_te], pol.score_base(ds["X_te"][u_te])))
    m = {k: float(np.mean(v)) for k, v in aucs.items()}
    assert m["C4b_PCST_Subspace_C0"] > m["C1_CleanLogit_C0"] + 0.02, m
    assert m["C4b_PCST_Subspace_C0"] > m["C3_BinaryAux_C0"] + 0.02, m
    assert m["C4b_PCST_Subspace_C0"] > m["C5b_ShuffledProof_Subspace_C0"] + 0.02, m


def test_mt_w6_signed_mse_inversion_counterexample_eliminated() -> None:
    """Explicitly reproduce P4 signed-MSE base-score inversion and verify TCAL/PCST eliminate it."""
    rng = np.random.default_rng(707)
    n_ref, n_ufail, n_upass, d = 1600, 500, 10, 24
    # Refuted rows have shifted mean along shared feature directions -> w0=-2 pulls base score positive!
    X_ref = rng.normal(0.50, 0.7, size=(n_ref, d))
    X_uf = rng.normal(-0.20, 0.7, size=(n_ufail, d))
    X_up = rng.normal(-0.20, 0.7, size=(n_upass, d))
    X_up[:, 1:4] += 1.4
    for arr in (X_ref, X_uf, X_up):
        arr[:, 0] = 1.0

    X = np.vstack([X_ref, X_uf, X_up])
    y = np.concatenate([np.zeros(n_ref), np.zeros(n_ufail), np.ones(n_upass)])
    w = np.concatenate([np.ones(n_ref), np.ones(n_ufail), np.full(n_upass, 3.0)])
    ref = np.concatenate([np.ones(n_ref, dtype=bool), np.zeros(n_ufail + n_upass, dtype=bool)])
    pk = np.concatenate([rng.integers(0, 6, size=n_ref), np.full(n_ufail + n_upass, -1)])

    w_mse = _fit_signed_mse_ref(X, y, w, ref, pk, 6, w0_last=-2.0)
    # Signed MSE reproduces exact P4 inversion: refuted mean base score > passing mean base score!
    assert float(np.mean(X_ref @ w_mse)) > float(np.mean(X_up @ w_mse))

    for arm in ("C1_CleanLogit_C0", "C3b_UnTypedMatchedSubspace_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0"):
        pol = build_tcal_policy(arm, d, 6, seed=7)
        pol.fit_archive(X, y, w, ref, pk)
        assert float(np.mean(pol.score_base(X_up))) > float(np.mean(pol.score_base(X_ref)))


def test_r4_p1_01_c3b_untyped_matched_subspace_invariants_and_telemetry() -> None:
    """Verify R4-P1-01 & R4-P1-03: C3b has bit-exact 0.0 R=1 gradient/Fisher, ZERO proof-kind dependence,
    exact C1 fallback parity, complete read-only telemetry, and C4b > C3b on typed subspace worlds."""
    ds = _make_synthetic_dataset(101, mode="shared_subspace")
    d = ds["X_tr"].shape[1]
    n_pk = ds["n_proof_kinds"]

    pol_a = build_tcal_policy("C3b_UnTypedMatchedSubspace_C0", d, n_pk, seed=42)
    diag_a = pol_a.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], family_ids=ds["fam_tr"])

    # 1. Exact zero direct gradient & Fisher info on R=1
    assert diag_a["grad_main_on_refuted_norm"] == 0.0
    assert diag_a["fisher_refuted_norm"] == 0.0

    # 2. Strict invariance to arbitrary corruption/permutation of proof_kind_idx (ZERO proof-kind semantics!)
    pk_corrupt = np.where(ds["ref_tr"], (ds["pk_tr"] + 3) % n_pk, -1)
    pol_b = build_tcal_policy("C3b_UnTypedMatchedSubspace_C0", d, n_pk, seed=42)
    pol_b.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], pk_corrupt, family_ids=ds["fam_tr"])
    assert np.allclose(pol_a.w_pass, pol_b.w_pass, atol=1e-12, rtol=0.0)
    assert abs(pol_a.b_pass - pol_b.b_pass) < 1e-12

    # 3. Complete read-only telemetry fields on both C3b and C4b
    pol_c4b = build_tcal_policy("C4b_PCST_Subspace_C0", d, n_pk, seed=42)
    diag_c4b = pol_c4b.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], family_ids=ds["fam_tr"])
    req_keys = (
        "n_positive_rows",
        "n_positive_families",
        "n_positive_rows_by_inner_fold",
        "effective_design_rank",
        "aux_subspace_rank",
        "coupling_candidate_count",
        "cv_gain_vs_c1",
        "cv_standard_error",
        "coupling_active",
        "fallback_reason",
        "auxiliary_fit_converged",
        "alignment_pre_c1",
        "alignment_post",
        "fallback_exact_parity_max_abs_diff",
    )
    for dg in (diag_a, diag_c4b):
        for k in req_keys:
            assert k in dg, f"Missing telemetry key {k}"
        assert dg["effective_design_rank"] > 1.0
        assert dg["n_positive_rows"] == dg["n_pos_unrefuted"]
        assert dg["n_positive_families"] is not None and dg["n_positive_families"] >= 1
        assert 0.0 <= dg["alignment_pre_c1"] <= 1.0 + 1e-9
        assert 0.0 <= dg["alignment_post"] <= 1.0 + 1e-9

    # 4. Exact fallback parity when n_pos < 6 (Empirical Coupling Activation Gate)
    ds_sparse = _make_synthetic_dataset(202, n_train=200, mode="shared_subspace")
    pos_idx = np.flatnonzero((~ds_sparse["ref_tr"]) & (ds_sparse["y_tr"] > 0.5))
    y_sp = ds_sparse["y_tr"].copy()
    if pos_idx.size > 4:
        y_sp[pos_idx[4:]] = 0.0
    p_c1 = build_tcal_policy("C1_CleanLogit_C0", d, n_pk, seed=7)
    p_c1.fit_archive(ds_sparse["X_tr"], y_sp, ds_sparse["w_tr"], ds_sparse["ref_tr"], ds_sparse["pk_tr"], family_ids=ds_sparse["fam_tr"])
    for arm in ("C3b_UnTypedMatchedSubspace_C0", "C4b_PCST_Subspace_C0", "C4a_TCAL_Nuclear_C0"):
        p_arm = build_tcal_policy(arm, d, n_pk, seed=7)
        d_arm = p_arm.fit_archive(ds_sparse["X_tr"], y_sp, ds_sparse["w_tr"], ds_sparse["ref_tr"], ds_sparse["pk_tr"], family_ids=ds_sparse["fam_tr"])
        assert d_arm["coupling_active"] is False
        assert d_arm["fallback_reason"] == "n_pos_lt_6"
        assert d_arm["fallback_exact_parity_max_abs_diff"] is not None
        assert d_arm["fallback_exact_parity_max_abs_diff"] < 1e-12
        assert np.allclose(p_arm.w_pass, p_c1.w_pass, atol=1e-12)

    # 5. Typed proof-kind semantics beat untyped matched subspace on MT-W1 & MT-W5
    aucs_w1 = {"C3b": [], "C4b": []}
    for sd in (101, 102, 103, 104):
        d1 = _make_synthetic_dataset(sd, mode="shared_subspace")
        u_te = ~d1["ref_te"]
        for tag, arm in (("C3b", "C3b_UnTypedMatchedSubspace_C0"), ("C4b", "C4b_PCST_Subspace_C0")):
            pol = build_tcal_policy(arm, d1["X_tr"].shape[1], d1["n_proof_kinds"], seed=sd)
            pol.fit_archive(d1["X_tr"], d1["y_tr"], d1["w_tr"], d1["ref_tr"], d1["pk_tr"], d1["fam_tr"])
            aucs_w1[tag].append(_auroc(d1["y_te"][u_te], pol.score_base(d1["X_te"][u_te])))
    assert float(np.mean(aucs_w1["C4b"])) > float(np.mean(aucs_w1["C3b"])) + 0.03, aucs_w1


def test_bit_exact_regression_against_certified_e44e50064() -> None:
    """Verify ZERO mathematical drift in all 8 certified `e44e50064` arms after adding C3b & read-only telemetry."""
    ds = _make_synthetic_dataset(101, mode="shared_subspace")
    expected = {
        "C0_MSE_B01": (3.887881654419452, 0.5431879951725097, 0.0, 6.764968163755122),
        "C1_CleanLogit_C0": (25.277068665812855, 1.6454393392938693, -0.9534199906873745, -23.393989450362806),
        "C2_AdditiveLogit_C0": (32.02467716702884, 1.5783821480835087, -1.5765924688146011, -37.466679805878016),
        "C3_BinaryAux_C0": (25.277068665812855, 1.6454393392938693, -0.9534199906873745, -23.393989450362806),
        "C4a_TCAL_Nuclear_C0": (19.546407882180134, 1.5538288469731363, -0.8785705778909939, -21.98864779188936),
        "C4b_PCST_Subspace_C0": (28.681773624291132, 2.510617072011284, -1.2328399966626187, -32.179041994261254),
        "C5a_ShuffledProof_Nuclear_C0": (25.277068665812855, 1.6454393392938693, -0.9534199906873745, -23.393989450362806),
        "C5b_ShuffledProof_Subspace_C0": (25.277068665812855, 1.6454393392938693, -0.9534199906873745, -23.393989450362806),
    }
    for arm, (wsum_ref, wl2_ref, b_ref, te_ref) in expected.items():
        pol = build_tcal_policy(arm, ds["X_tr"].shape[1], ds["n_proof_kinds"], seed=42)
        pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], ds["pk_tr"], family_ids=ds["fam_tr"])
        wsum = float(np.sum(pol.w_pass * np.arange(1, len(pol.w_pass) + 1)))
        wl2 = float(np.linalg.norm(pol.w_pass))
        te_sum = float(np.sum(pol.score_base(ds["X_te"][:25])))
        assert abs(wsum - wsum_ref) < 1e-12, (arm, wsum, wsum_ref)
        assert abs(wl2 - wl2_ref) < 1e-12, (arm, wl2, wl2_ref)
        assert abs(pol.b_pass - b_ref) < 1e-12, (arm, pol.b_pass, b_ref)
        assert abs(te_sum - te_ref) < 1e-12, (arm, te_sum, te_ref)


def test_codex_r5_poison_proof_kind_intercept_only_and_paired_edge_cases() -> None:
    """Verify Codex Round-5 P1/P2 fixes:
    1) Untyped/clean arms NEVER read/convert proof_kind_idx (poison object test).
    2) Zero-column / intercept-only design does not raise IndexError in nuclear/subspace telemetry.
    3) Fallback parity checks BOTH weights AND intercept; telemetry_wall_ms is exported.
    4) Paired-seed helper fails closed on n<2, constant nonzero diff, length mismatch, and NaN.
    """
    import importlib.util
    from pathlib import Path

    class _PoisonProofKind:
        def __array__(self, *args, **kwargs):
            raise AssertionError("proof_kind_idx MUST NOT be converted or read by untyped/clean arms!")
        def __iter__(self):
            raise AssertionError("proof_kind_idx MUST NOT be iterated by untyped/clean arms!")
        def __getitem__(self, item):
            raise AssertionError("proof_kind_idx MUST NOT be indexed by untyped/clean arms!")
        def __len__(self):
            raise AssertionError("proof_kind_idx MUST NOT be inspected by untyped/clean arms!")

    ds = _make_synthetic_dataset(101, mode="shared_subspace")
    d = ds["X_tr"].shape[1]
    n_pk = ds["n_proof_kinds"]
    poison = _PoisonProofKind()
    for arm in ("C0_MSE_B01", "C1_CleanLogit_C0", "C3_BinaryAux_C0", "C3b_UnTypedMatchedSubspace_C0"):
        pol = build_tcal_policy(arm, d, n_pk, seed=42)
        diag = pol.fit_archive(ds["X_tr"], ds["y_tr"], ds["w_tr"], ds["ref_tr"], poison, family_ids=ds["fam_tr"])  # type: ignore[arg-type]
        assert diag["grad_main_on_refuted_norm"] == 0.0
        assert diag["fisher_refuted_norm"] == 0.0
        assert diag["telemetry_wall_ms"] >= 0.0

    # Zero-column (intercept-only) design with active auxiliary heads MUST NOT crash on s_aux[0]!
    n = 30
    X0 = np.zeros((n, 0), dtype=np.float64)
    ref0 = np.array([i < 15 for i in range(n)], dtype=bool)
    y0 = np.array([0.0 if i < 15 else (1.0 if i % 2 == 0 else 0.0) for i in range(n)], dtype=np.float64)
    w0 = np.ones(n, dtype=np.float64)
    pk0 = np.array([i % 3 if i < 15 else -1 for i in range(n)], dtype=np.int64)
    for arm in ("C3_BinaryAux_C0", "C3b_UnTypedMatchedSubspace_C0", "C4a_TCAL_Nuclear_C0", "C4b_PCST_Subspace_C0", "C5a_ShuffledProof_Nuclear_C0"):
        pol = build_tcal_policy(arm, 0, 3, seed=1)
        dg = pol.fit_archive(X0, y0, w0, ref0, (None if arm in ("C3_BinaryAux_C0", "C3b_UnTypedMatchedSubspace_C0") else pk0))
        assert dg["grad_main_on_refuted_norm"] == 0.0

    # Paired-seed edge cases in run_tcal_internal_prog_pilot._paired_seed_stats
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_tcal_internal_prog_pilot.py"
    spec = importlib.util.spec_from_file_location("run_tcal_internal_prog_pilot", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    s0 = mod._paired_seed_stats([], [])
    assert s0["inference_status"] == "insufficient_n_lt_2" and s0["mean_diff"] is None and s0["ci95_low"] is None
    s1 = mod._paired_seed_stats([0.9], [0.8])
    assert s1["inference_status"] == "insufficient_n_lt_2"
    assert s1["ci95_low"] is None and s1["p_one_sided_gt"] is None

    s_const = mod._paired_seed_stats([0.9, 0.9, 0.9], [0.8, 0.8, 0.8])
    assert s_const["inference_status"] == "degenerate_zero_variance_nonzero_diff"
    assert s_const["ci95_low"] is None and s_const["p_one_sided_gt"] is None and s_const["t_stat"] is None

    s_zero = mod._paired_seed_stats([0.8, 0.9], [0.8, 0.9])
    assert s_zero["inference_status"] == "zero_diff_zero_var"
    assert s_zero["ci95_low"] == 0.0 and s_zero["p_one_sided_gt"] == 1.0

    with pytest.raises(ValueError):
        mod._paired_seed_stats([0.8, 0.9], [0.8])
    with pytest.raises(ValueError):
        mod._paired_seed_stats([0.8, float("nan")], [0.8, 0.9])

    # Exercise internal duplicate block_seed aggregation guard directly with distinct CLI seeds & stubbed worker
    import sys as _sys
    orig_argv = list(_sys.argv)
    orig_worker = mod._run_seed_block_worker
    try:
        mod._run_seed_block_worker = lambda t: {
            "block": {"block_seed": 9999, "regimes": {}},
            "tot_off_conf": 0,
            "tot_on_conf": 0,
            "tot_ret": 0,
        }
        _sys.argv = ["run_tcal_internal_prog_pilot.py", "--seeds", "7001,7002", "--workers", "1"]
        with pytest.raises(ValueError, match="Duplicate block_seed"):
            mod.main()
    finally:
        mod._run_seed_block_worker = orig_worker
        _sys.argv = orig_argv
