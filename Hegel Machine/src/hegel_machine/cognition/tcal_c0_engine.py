"""Typed Conditional Auxiliary Learning (`TCAL_C0`) & Proof-Conditioned Structured Transport (`PCST_Subspace`).

Implements the Round-1 dual-model converged mechanism (`GPT-6 Pro max` + `GPT-6.2 极高`) that resolves:
  - `R1-P0-01`: Eliminates Signed-MSE positive-pseudo-target sign-flip (`w0[-1] = -2.0`) via Hard-Gated
    Conditional Likelihood (`grad_main == 0`, `I_ref == 0` identically on certified refutations `R=1`).
  - `R1-P1-01`: Extracts transferable supervision from certified refutations `D-_cert` ONLY through
    explicit, low-capacity structural sharing with typed static `C0` proof-obligation auxiliary heads,
    benchmarked against strict matched killer controls (`C0..C5b`).

Arms (`TCAL_ARMS`):
  - `C0_MSE_B01`                   : Clean unrefuted weighted linear ridge (`X[~is_refuted]`, `norm_l2=1e-2`).
  - `C1_CleanLogit_C0`             : Hard-gated conditional L2 logistic on `~is_refuted` ONLY (`I_ref == 0`).
  - `C2_AdditiveLogit_C0`          : Single-head L2 logistic `sigma(x^T w + p^T alpha + b)` across all rows.
  - `C3_BinaryAux_C0`              : Hard-gated conditional BCE + binary `is_refuted` aux head (nuclear norm).
  - `C3b_UnTypedMatchedSubspace_C0`: Architecture- & capacity-matched untyped subspace killer control for `C4b`
                                     (binary `is_refuted` head + orthogonalized untyped feature-covariance SVD basis;
                                     ZERO proof-kind semantics; identical rank/L2/ratio grid & Empirical Coupling Activation Gate).
  - `C4a_TCAL_Nuclear_C0`          : Strictly convex Nuclear-Norm MTL Conditional Logistic (typed proof kinds).
  - `C4b_PCST_Subspace_C0`         : Proof-Subspace Anisotropic Prior Conditional Logistic (typed proof kinds).
  - `C5a_ShuffledProof_Nuclear_C0` : Stratified shuffled proof-kind killer control for `C4a`.
  - `C5b_ShuffledProof_Subspace_C0`: Stratified shuffled proof-kind killer control for `C4b`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import time
import numpy as np
from scipy.optimize import minimize

TCAL_ARMS: Tuple[str, ...] = (
    "C0_MSE_B01",
    "C1_CleanLogit_C0",
    "C2_AdditiveLogit_C0",
    "C3_BinaryAux_C0",
    "C3b_UnTypedMatchedSubspace_C0",
    "C4a_TCAL_Nuclear_C0",
    "C4b_PCST_Subspace_C0",
    "C5a_ShuffledProof_Nuclear_C0",
    "C5b_ShuffledProof_Subspace_C0",
)

# Canonical matched L2 regularization grid shared IDENTICALLY across C1, C2, C3, C4a, C4b, C5a, C5b!
DEFAULT_L2_GRID: Tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 3.0)


# ---------------------------------------------------------------------------
# Numerically Stable Primitives & Convex Solvers
# ---------------------------------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _weighted_bce_loss(logits: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Stable weighted mean binary cross-entropy."""
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return 0.0
    # log(1 + exp(z)) - y * z = max(z, 0) + log1p(exp(-|z|)) - y * z
    loss_i = np.maximum(logits, 0.0) + np.log1p(np.exp(-np.abs(logits))) - y * logits
    return float(np.sum(w * loss_i) / w_sum)


def _solve_anisotropic_logit(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    reg_mat: np.ndarray,
    *,
    init_wb: Optional[np.ndarray] = None,
    max_iter: int = 80,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, float, float]:
    """Exact damped-Newton solver for weighted conditional logistic with PSD prior `0.5 * beta^T reg_mat beta`.

    Intercept `b` is strictly unpenalized. Returns `(beta, b, grad_norm)`.
    """
    n, d = X.shape
    if n == 0 or float(np.sum(w)) <= 0.0:
        return np.zeros(d, dtype=np.float64), 0.0, 0.0

    w_norm = w.astype(np.float64) / float(np.sum(w))
    X_aug = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    reg_aug = np.zeros((d + 1, d + 1), dtype=np.float64)
    reg_aug[:d, :d] = reg_mat
    # Tiny ridge on intercept ONLY if completely separable all-0 or all-1 to keep finite optimum
    y_mean = float(np.sum(w_norm * y))
    b_reg = 1e-6 if (y_mean <= 1e-9 or y_mean >= 1.0 - 1e-9) else 0.0
    reg_aug[d, d] = b_reg

    if init_wb is not None and init_wb.shape == (d + 1,):
        wb = init_wb.astype(np.float64).copy()
    else:
        wb = np.zeros(d + 1, dtype=np.float64)
        p0 = float(np.clip(y_mean, 1e-4, 1.0 - 1e-4))
        wb[d] = float(np.log(p0 / (1.0 - p0)))

    def _obj_grad(v: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        z = X_aug @ v
        p = _sigmoid(z)
        loss = float(np.sum(w_norm * (np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z))) - y * z)))
        loss += 0.5 * float(v @ (reg_aug @ v))
        grad = X_aug.T @ (w_norm * (p - y)) + reg_aug @ v
        return loss, grad, p

    loss, grad, p = _obj_grad(wb)
    gnorm = float(np.linalg.norm(grad))
    for _ in range(max_iter):
        if gnorm < tol:
            break
        sw = w_norm * p * (1.0 - p)
        H = (X_aug.T * sw) @ X_aug + reg_aug
        H[np.diag_indices(d + 1)] += 1e-10
        try:
            step = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, -grad, rcond=None)[0]
        dir_deriv = float(grad @ step)
        if dir_deriv >= 0.0:
            step = -grad
            dir_deriv = -float(grad @ grad)
        alpha = 1.0
        for _ls in range(25):
            cand = wb + alpha * step
            c_loss, c_grad, c_p = _obj_grad(cand)
            if c_loss <= loss + 1e-4 * alpha * dir_deriv + 1e-14:
                wb, loss, grad, p = cand, c_loss, c_grad, c_p
                break
            alpha *= 0.5
        else:
            break
        gnorm = float(np.linalg.norm(grad))

    # Fallback L-BFGS polish if damped Newton did not reach tol
    if gnorm >= 1e-7:
        def _fg(v: np.ndarray) -> Tuple[float, np.ndarray]:
            l_v, g_v, _ = _obj_grad(v)
            return l_v, g_v
        res = minimize(_fg, wb, jac=True, method="L-BFGS-B", options={"gtol": tol, "ftol": 1e-15, "maxiter": 200})
        wb = res.x
        _, grad, _ = _obj_grad(wb)
        gnorm = float(np.linalg.norm(grad))

    return wb[:d].copy(), float(wb[d]), gnorm


def _svt(W: np.ndarray, tau: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact singular value soft-thresholding proximal operator for `tau * ||W||_*`."""
    if tau <= 0.0:
        s = np.linalg.svd(W, compute_uv=False)
        return W.copy(), s
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    s_shrunk = np.maximum(s - tau, 0.0)
    return (U * s_shrunk) @ Vt, s_shrunk


def _solve_nuclear_mtl_fista(
    X_u: np.ndarray,
    y_u: np.ndarray,
    w_u: np.ndarray,
    X_all: np.ndarray,
    Z_aux: np.ndarray,
    *,
    lam_star: float,
    lam_2: float,
    lam_aux: float = 1.0,
    max_iter: int = 450,
    tol: float = 1e-6,
    init_W: Optional[np.ndarray] = None,
    init_b: Optional[np.ndarray] = None,
    precomputed_Hall_max: Optional[float] = None,
    precomputed_H0_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Strictly convex FISTA with O'Donoghue-Candes adaptive restart for Nuclear-Norm Conditional MTL.

    Objective:
      f(W, b) = (1/W_U) sum_{i in U} w_i BCE(y_i, X_u[i]@W[:,0] + b[0])
              + (lam_aux / N) sum_{i,m} BCE(Z_aux[i,m], X_all[i]@W[:,1+m] + b[1+m])
              + 0.5 * lam_2 * ||W||_F^2  +  lam_star * ||W||_*
    Note: Intercept vector `b` is NOT penalized by nuclear norm or L2!
    Each auxiliary task uses per-sample average BCE (NOT divided by M_aux) so auxiliary singular
    values stay O(1) comparable to the main task under shared nuclear-norm coupling.
    When `lam_star == 0.0`, column 0 decouples identically from columns 1..M and is solved via exact Newton!
    """
    n_u, d = X_u.shape
    n_all = X_all.shape[0]
    m_aux = Z_aux.shape[1] if Z_aux.ndim == 2 else 0
    k_tot = 1 + m_aux

    # Exact fast decoupled path when lam_star == 0.0 (guarantees LIK-02 < 1e-8 parity with C1!)
    if lam_star <= 0.0 or m_aux == 0:
        W = np.zeros((d, k_tot), dtype=np.float64)
        b = np.zeros(k_tot, dtype=np.float64)
        w0, b0, g0 = _solve_anisotropic_logit(X_u, y_u, w_u, lam_2 * np.eye(d, dtype=np.float64))
        W[:, 0] = w0
        b[0] = b0
        w_aux_unif = np.ones(n_all, dtype=np.float64)
        eff_lam2_aux = lam_2 / max(lam_aux, 1e-12)
        for m in range(m_aux):
            wm, bm, _ = _solve_anisotropic_logit(X_all, Z_aux[:, m], w_aux_unif, eff_lam2_aux * np.eye(d, dtype=np.float64))
            W[:, 1 + m] = wm
            b[1 + m] = bm
        s = np.linalg.svd(W, compute_uv=False)
        eff_rank = float((np.sum(s) ** 2) / max(float(np.sum(s ** 2)), 1e-15)) if s.size else 0.0
        return W, b, {"prox_grad_norm": float(g0), "iters": 0, "singular_values": s.tolist(), "effective_nuclear_rank": eff_rank}

    w_u_norm = w_u.astype(np.float64) / max(float(np.sum(w_u)), 1e-12)
    y_u_mean = float(np.sum(w_u_norm * y_u))
    b0_reg = 1e-6 if (y_u_mean <= 1e-9 or y_u_mean >= 1.0 - 1e-9) else 0.0

    # Compute exact smooth Lipschitz upper bound L (reusing precomputed spectral norms when provided!)
    if precomputed_H0_max is not None:
        H0_max = float(precomputed_H0_max)
    elif n_u > 0:
        X_u_aug = np.hstack([X_u, np.ones((n_u, 1), dtype=np.float64)])
        H0_max = float(np.linalg.eigvalsh((X_u_aug.T * w_u_norm) @ X_u_aug)[-1])
    else:
        H0_max = 0.0
    if precomputed_Hall_max is not None:
        Hall_max = float(precomputed_Hall_max)
    else:
        X_all_aug = np.hstack([X_all, np.ones((n_all, 1), dtype=np.float64)])
        Hall_max = float(np.linalg.eigvalsh((X_all_aug.T @ X_all_aug) / max(n_all, 1))[-1])
    L0 = 0.25 * H0_max + lam_2
    L_aux = 0.25 * lam_aux * Hall_max + lam_2
    L = max(L0, L_aux, 1e-4)
    step = 1.0 / L

    X_u = np.ascontiguousarray(X_u, dtype=np.float64)
    X_all = np.ascontiguousarray(X_all, dtype=np.float64)
    Z_aux = np.ascontiguousarray(Z_aux, dtype=np.float64)

    if init_W is not None and init_W.shape == (d, k_tot):
        W = init_W.astype(np.float64).copy()
    else:
        W = np.zeros((d, k_tot), dtype=np.float64)
    if init_b is not None and init_b.shape == (k_tot,):
        b = init_b.astype(np.float64).copy()
    else:
        b = np.zeros(k_tot, dtype=np.float64)
        p0 = float(np.clip(y_u_mean, 1e-4, 1.0 - 1e-4))
        b[0] = float(np.log(p0 / (1.0 - p0)))
        for m in range(m_aux):
            pm = float(np.clip(np.mean(Z_aux[:, m]), 1e-4, 1.0 - 1e-4))
            b[1 + m] = float(np.log(pm / (1.0 - pm)))

    Y_W = W.copy()
    Y_b = b.copy()
    t_fista = 1.0
    aux_scale = lam_aux / float(max(1, n_all))
    aux_means = np.mean(Z_aux, axis=0) if m_aux > 0 else np.zeros(0, dtype=np.float64)
    b_aux_reg = np.where((aux_means <= 1e-9) | (aux_means >= 1.0 - 1e-9), 1e-6, 0.0)

    def _smooth_grad(W_in: np.ndarray, b_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gW = lam_2 * W_in
        gb = np.zeros(k_tot, dtype=np.float64)
        # Main pass column (STRICTLY unrefuted rows X_u only!)
        if n_u > 0:
            z0 = X_u @ W_in[:, 0] + b_in[0]
            r0 = w_u_norm * (_sigmoid(z0) - y_u)
            gW[:, 0] += X_u.T @ r0
            gb[0] = float(np.sum(r0)) + b0_reg * b_in[0]
        # Auxiliary columns (ALL archive rows, NEVER reads y_u!)
        Z_logits = X_all @ W_in[:, 1:] + b_in[1:]
        R_aux = aux_scale * (_sigmoid(Z_logits) - Z_aux)
        gW[:, 1:] += X_all.T @ R_aux
        gb[1:] = np.sum(R_aux, axis=0) + b_aux_reg * b_in[1:]
        return gW, gb

    prox_gnorm = float("inf")
    s_last = np.zeros(min(d, k_tot), dtype=np.float64)
    it = 0
    for it in range(1, max_iter + 1):
        gW, gb = _smooth_grad(Y_W, Y_b)
        W_next, s_last = _svt(Y_W - step * gW, step * lam_star)
        b_next = Y_b - step * gb

        # Adaptive restart check (O'Donoghue & Candes 2015)
        diff_W = W_next - W
        diff_b = b_next - b
        if float(np.sum((Y_W - W_next) * diff_W) + np.sum((Y_b - b_next) * diff_b)) > 0.0:
            # Restart momentum from current iterate
            t_fista = 1.0
            Y_W = W_next.copy()
            Y_b = b_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
            mom = (t_fista - 1.0) / t_next
            Y_W = W_next + mom * diff_W
            Y_b = b_next + mom * diff_b
            t_fista = t_next

        W = W_next
        b = b_next

        if it % 5 == 0 or it == max_iter:
            gW_c, gb_c = _smooth_grad(W, b)
            W_p, s_last = _svt(W - step * gW_c, step * lam_star)
            b_p = b - step * gb_c
            prox_gnorm = float(np.sqrt(np.sum((W - W_p) ** 2) + np.sum((b - b_p) ** 2)) / step)
            if prox_gnorm < tol:
                break

    eff_rank = float((np.sum(s_last) ** 2) / max(float(np.sum(s_last ** 2)), 1e-15)) if s_last.size else 0.0
    return W, b, {
        "prox_grad_norm": float(prox_gnorm),
        "converged": bool(np.isfinite(prox_gnorm) and prox_gnorm < tol),
        "iters": int(it),
        "singular_values": [float(v) for v in s_last],
        "effective_nuclear_rank": float(eff_rank),
    }


def _make_family_grouped_folds(
    is_refuted: np.ndarray,
    y_pass: np.ndarray,
    family_ids: Optional[Sequence[Any]],
    *,
    n_folds: int = 3,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build strictly family-disjoint inner CV folds balanced ONLY by unrefuted counts.

    Crucial invariance (`R02 == R04` for default inner-CV `C1`):
    Unrefuted fold membership (`tr_m[~is_refuted], va_m[~is_refuted]`) depends STRICTLY on
    unrefuted rows (`~is_refuted`) and NEVER on the count, identity, or presence of refuted rows!
    """
    n = len(is_refuted)
    ref = np.asarray(is_refuted, dtype=bool)
    u_mask = ~ref
    if family_ids is None:
        folds_u: List[List[int]] = [[] for _ in range(n_folds)]
        unref_pos = np.flatnonzero(u_mask & (y_pass > 0.5))
        unref_neg = np.flatnonzero(u_mask & (y_pass <= 0.5))
        for arr in (unref_pos, unref_neg):
            for i, idx in enumerate(arr):
                folds_u[i % n_folds].append(int(idx))
        ref_idx = np.flatnonzero(ref)
        folds_r: List[List[int]] = [[] for _ in range(n_folds)]
        for i, idx in enumerate(ref_idx):
            folds_r[i % n_folds].append(int(idx))
        out = []
        for f in range(n_folds):
            val_mask = np.zeros(n, dtype=bool)
            if folds_u[f]:
                val_mask[folds_u[f]] = True
            if folds_r[f]:
                val_mask[folds_r[f]] = True
            if np.any(val_mask & u_mask) and np.any((~val_mask) & u_mask):
                out.append((~val_mask, val_mask))
        return out

    fam_to_all: Dict[Any, List[int]] = {}
    fam_to_unref: Dict[Any, List[int]] = {}
    for i, fid in enumerate(family_ids):
        fam_to_all.setdefault(fid, []).append(i)
        if u_mask[i]:
            fam_to_unref.setdefault(fid, []).append(i)

    # ONLY families with >= 1 unrefuted row enter fold balancing & tie-breaking!
    # Families with 0 unrefuted rows stay strictly in tr_m (aux training only), NEVER affecting C1 folds!
    fams_u = sorted(fam_to_unref.keys(), key=lambda f: str(f))
    if len(fams_u) < 2:
        return []
    k = min(n_folds, len(fams_u))
    # Sort strictly by (n_unrefuted_pos, n_unrefuted_total, str(family_id)) -> exact R02==R04 invariance!
    fam_pos = [
        (int(np.sum(y_pass[fam_to_unref[f]] > 0.5)), len(fam_to_unref[f]), f)
        for f in fams_u
    ]
    fam_pos.sort(key=lambda t: (-t[0], -t[1], str(t[2])))

    fold_fams: List[List[Any]] = [[] for _ in range(k)]
    for i, (_, _, f) in enumerate(fam_pos):
        block = i // k
        slot = (i % k) if (block % 2 == 0) else (k - 1 - (i % k))
        fold_fams[slot].append(f)

    out = []
    for f_idx in range(k):
        val_mask = np.zeros(n, dtype=bool)
        for f in fold_fams[f_idx]:
            val_mask[fam_to_all[f]] = True
        if np.any(val_mask & u_mask) and np.any((~val_mask) & u_mask):
            out.append((~val_mask, val_mask))
    return out


def _build_aux_targets(
    is_refuted: np.ndarray,
    proof_kind_idx: np.ndarray,
    n_proof_kinds: int,
    *,
    binary_only: bool,
    shuffle_seed: Optional[int] = None,
) -> Tuple[np.ndarray, List[int], np.ndarray]:
    """Construct auxiliary static `C0` proof-obligation targets `[is_refuted, K_0, ..., K_{M-1}]`.

    NEVER reads `y_pass`! When `shuffle_seed` is provided, deterministically permutes `proof_kind_idx`
    STRICTLY among `is_refuted == True` rows (preserving exact `sum(is_refuted)` and exact marginal histogram).
    """
    ref_bool = is_refuted.astype(bool)
    pk_used = proof_kind_idx.astype(np.int64).copy()
    if shuffle_seed is not None:
        ref_pos = np.flatnonzero(ref_bool)
        if ref_pos.size > 1:
            rng = np.random.default_rng(int(shuffle_seed))
            pk_used[ref_pos] = rng.permutation(pk_used[ref_pos])

    cols: List[np.ndarray] = []
    active_ids: List[int] = []
    # Binary refutation target (id = -1)
    r_col = ref_bool.astype(np.float64)
    if 0.0 < float(np.mean(r_col)) < 1.0:
        cols.append(r_col)
        active_ids.append(-1)

    if not binary_only:
        for k in range(n_proof_kinds):
            c = ((ref_bool) & (pk_used == k)).astype(np.float64)
            # Keep any proof kind with >= 2 positive occurrences (and not all-1)
            cnt = int(np.sum(c))
            if cnt >= 2 and cnt < len(c):
                cols.append(c)
                active_ids.append(k)

    if not cols:
        return np.zeros((len(ref_bool), 0), dtype=np.float64), [], pk_used
    return np.column_stack(cols), active_ids, pk_used


# ---------------------------------------------------------------------------
# Unified Policy Hierarchy (`C0..C5b`)
# ---------------------------------------------------------------------------

class BaseTCALPolicy:
    """Standard interface shared across internal `prog`, synthetic `MT-W1..W6`, and external `SyGuS-SLIA v2`."""

    def __init__(
        self,
        arm: str,
        feat_dim: int,
        n_proof_kinds: int,
        *,
        seed: int = 0,
        fixed_hparams: Optional[Dict[str, Any]] = None,
    ) -> None:
        if arm not in TCAL_ARMS:
            raise ValueError(f"Unknown TCAL arm: {arm}")
        self.arm = arm
        self.feat_dim = int(feat_dim)
        self.n_proof_kinds = int(n_proof_kinds)
        self.seed = int(seed)
        self.fixed_hparams = dict(fixed_hparams) if fixed_hparams is not None else {}

        # Active non-constant-1 feature mask (determined strictly from UNREFUTED rows -> LIK-03 invariance!)
        self._active_cols: np.ndarray = np.ones(self.feat_dim, dtype=bool)
        self.w_pass: np.ndarray = np.zeros(self.feat_dim, dtype=np.float64)
        self.b_pass: float = 0.0
        self.alpha_proof: np.ndarray = np.zeros(self.n_proof_kinds + 1, dtype=np.float64)

        # Cached state for clean online refits & diagnostics
        self._selected_hparams: Dict[str, Any] = {}
        self._last_diagnostics: Dict[str, Any] = {}
        self._X_u_buf: Optional[np.ndarray] = None
        self._y_u_buf: Optional[np.ndarray] = None
        self._w_u_buf: Optional[np.ndarray] = None
        self._X_all_buf: Optional[np.ndarray] = None
        self._Z_aux_buf: Optional[np.ndarray] = None
        self._P_all_buf: Optional[np.ndarray] = None
        self._y_all_buf: Optional[np.ndarray] = None
        self._w_all_buf: Optional[np.ndarray] = None
        self._subspace_U: Optional[np.ndarray] = None
        self._W_mtl: Optional[np.ndarray] = None
        self._b_mtl: Optional[np.ndarray] = None
        self._cached_Hall_max: Optional[float] = None

    def _detect_active_cols_unrefuted(self, X_u: np.ndarray) -> np.ndarray:
        """Detect constant-1 bias column strictly from unrefuted rows (preserves R02==R04 invariance!)."""
        if X_u.shape[0] == 0:
            return np.ones(self.feat_dim, dtype=bool)
        is_const_one = np.all(np.abs(X_u - 1.0) < 1e-12, axis=0)
        if np.all(is_const_one):
            return np.ones(self.feat_dim, dtype=bool)
        return ~is_const_one

    def _pack_full_w(self, w_act: np.ndarray) -> np.ndarray:
        full = np.zeros(self.feat_dim, dtype=np.float64)
        full[self._active_cols] = w_act
        return full

    def score_base(self, X_base: np.ndarray) -> np.ndarray:
        """Return 1D float64 ranking scores for UNREFUTED candidates using ONLY base features."""
        X_arr = np.asarray(X_base, dtype=np.float64)
        if X_arr.ndim == 1:
            return np.asarray([float(X_arr @ self.w_pass + self.b_pass)], dtype=np.float64)
        return X_arr @ self.w_pass + self.b_pass

    def compute_main_grad_and_fisher_on_rows(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        is_refuted: np.ndarray,
        proof_kind_idx: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact main-head conditional likelihood gradient and Fisher information matrix on given rows.

        Under hard-gated conditional likelihood `P(Y=1 | X, R) = (1-R) * sigma(x^T w_pass + b_pass)`:
        every row with `R=1` contributes EXACT ZERO to both gradient and Fisher information!
        For `C2_AdditiveLogit_C0`, evaluates the EXACT fitted logit `x^T w_pass + b_pass + p^T alpha_proof`.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        w_arr = np.asarray(w, dtype=np.float64)
        ref = np.asarray(is_refuted, dtype=bool)

        d_aug = self.feat_dim + 1
        if self.arm in (
            "C1_CleanLogit_C0",
            "C3_BinaryAux_C0",
            "C3b_UnTypedMatchedSubspace_C0",
            "C4a_TCAL_Nuclear_C0",
            "C4b_PCST_Subspace_C0",
            "C5a_ShuffledProof_Nuclear_C0",
            "C5b_ShuffledProof_Subspace_C0",
        ):
            mask = ~ref
            if not np.any(mask):
                return np.zeros(d_aug, dtype=np.float64), np.zeros((d_aug, d_aug), dtype=np.float64)
            Xm = X_arr[mask]
            ym = y_arr[mask]
            wm = w_arr[mask]
            w_sum = max(float(np.sum(wm)), 1e-12)
            X_aug = np.hstack([Xm, np.ones((Xm.shape[0], 1), dtype=np.float64)])
            p = _sigmoid(Xm @ self.w_pass + self.b_pass)
            grad = X_aug.T @ ((wm / w_sum) * (p - ym))
            fisher = (X_aug.T * ((wm / w_sum) * p * (1.0 - p))) @ X_aug
            return grad, fisher

        if self.arm == "C2_AdditiveLogit_C0":
            # Single-head additive logistic: exact fitted proof offset (generic is_refuted + kind-specific alpha[pk]!)
            X_aug = np.hstack([X_arr, np.ones((X_arr.shape[0], 1), dtype=np.float64)])
            p_off = np.where(ref, self.alpha_proof[-1], 0.0)
            if proof_kind_idx is not None:
                pk_arr = np.asarray(proof_kind_idx, dtype=np.int64)
                for i in range(X_arr.shape[0]):
                    if ref[i] and 0 <= pk_arr[i] < self.n_proof_kinds:
                        p_off[i] += self.alpha_proof[pk_arr[i]]
            p = _sigmoid(X_arr @ self.w_pass + self.b_pass + p_off)
            w_sum = max(float(np.sum(w_arr)), 1e-12)
            grad = X_aug.T @ ((w_arr / w_sum) * (p - y_arr))
            fisher = (X_aug.T * ((w_arr / w_sum) * p * (1.0 - p))) @ X_aug
            return grad, fisher

        # C0_MSE_B01: clean unrefuted ridge
        mask = ~ref
        if not np.any(mask):
            return np.zeros(d_aug, dtype=np.float64), np.zeros((d_aug, d_aug), dtype=np.float64)
        Xm = X_arr[mask]
        ym = y_arr[mask]
        wm = w_arr[mask]
        w_sum = max(float(np.sum(wm)), 1e-12)
        X_aug = np.hstack([Xm, np.ones((Xm.shape[0], 1), dtype=np.float64)])
        resid = (Xm @ self.w_pass + self.b_pass) - ym
        grad = X_aug.T @ ((wm / w_sum) * resid)
        fisher = (X_aug.T * (wm / w_sum)) @ X_aug
        return grad, fisher

    def _fit_c0_mse(self, X_u: np.ndarray, y_u: np.ndarray, w_u: np.ndarray) -> Dict[str, Any]:
        norm_l2 = float(self.fixed_hparams.get("norm_l2", 1e-2))
        sw = float(np.sum(w_u))
        if X_u.shape[0] == 0 or sw <= 0.0:
            self.w_pass = np.zeros(self.feat_dim, dtype=np.float64)
            self.b_pass = 0.0
            return {"selected_hparams": {"norm_l2": norm_l2}}
        lam = norm_l2 * sw
        A = (X_u.T * w_u) @ X_u + lam * np.eye(self.feat_dim, dtype=np.float64)
        b_vec = X_u.T @ (w_u * y_u)
        self.w_pass = np.linalg.solve(A, b_vec)
        self.b_pass = 0.0
        self._selected_hparams = {"norm_l2": norm_l2}
        return {"selected_hparams": dict(self._selected_hparams)}

    def _fit_c1_clean_logit(
        self,
        X_u: np.ndarray,
        y_u: np.ndarray,
        w_u: np.ndarray,
        is_refuted_full: np.ndarray,
        y_pass_full: np.ndarray,
        family_ids: Optional[Sequence[Any]],
    ) -> Dict[str, Any]:
        if "lam_2" in self.fixed_hparams:
            best_l2 = float(self.fixed_hparams["lam_2"])
        else:
            l2_grid = list(DEFAULT_L2_GRID)
            folds = _make_family_grouped_folds(is_refuted_full, y_pass_full, family_ids, n_folds=3)
            u_indices = np.flatnonzero(~is_refuted_full)
            best_l2 = 5e-2
            if folds and X_u.shape[0] >= 6:
                best_loss = float("inf")
                for l2 in l2_grid:
                    floss = []
                    for tr_m, va_m in folds:
                        tr_u = tr_m[u_indices]
                        va_u = va_m[u_indices]
                        if not np.any(tr_u) or not np.any(va_u):
                            continue
                        # Fold-local active-column detection strictly on training unrefuted rows!
                        f_act = self._detect_active_cols_unrefuted(X_u[tr_u])
                        Xtr = X_u[tr_u][:, f_act]
                        Xva = X_u[va_u][:, f_act]
                        wt, bt, _ = _solve_anisotropic_logit(
                            Xtr, y_u[tr_u], w_u[tr_u], l2 * np.eye(Xtr.shape[1], dtype=np.float64)
                        )
                        floss.append(_weighted_bce_loss(Xva @ wt + bt, y_u[va_u], w_u[va_u]))
                    if floss and float(np.mean(floss)) < best_loss:
                        best_loss = float(np.mean(floss))
                        best_l2 = l2

        self._active_cols = self._detect_active_cols_unrefuted(X_u)
        X_ua = X_u[:, self._active_cols]
        d_a = X_ua.shape[1]
        w_act, b_val, gnorm = _solve_anisotropic_logit(X_ua, y_u, w_u, best_l2 * np.eye(d_a, dtype=np.float64))
        self.w_pass = self._pack_full_w(w_act)
        self.b_pass = b_val
        self._selected_hparams = {"lam_2": best_l2}
        return {"selected_hparams": dict(self._selected_hparams), "opt_grad_norm": float(gnorm)}

    def _fit_c2_additive_logit(
        self,
        X: np.ndarray,
        y_pass: np.ndarray,
        sample_weight: np.ndarray,
        is_refuted: np.ndarray,
        proof_kind_idx: np.ndarray,
        family_ids: Optional[Sequence[Any]],
    ) -> Dict[str, Any]:
        X_u = X[~is_refuted]
        p_dim = self.n_proof_kinds + 1
        P = np.zeros((X.shape[0], p_dim), dtype=np.float64)
        for i in range(X.shape[0]):
            if is_refuted[i]:
                P[i, -1] = 1.0
                pk = int(proof_kind_idx[i])
                if 0 <= pk < self.n_proof_kinds:
                    P[i, pk] = 1.0
        # For C2, y on refuted rows is 0 (sound C0)
        y_eff = np.where(is_refuted, 0.0, y_pass)

        if "lam_2" in self.fixed_hparams:
            best_l2 = float(self.fixed_hparams["lam_2"])
        else:
            l2_grid = list(DEFAULT_L2_GRID)
            folds = _make_family_grouped_folds(is_refuted, y_pass, family_ids, n_folds=3)
            best_l2 = 5e-2
            if folds and X_u.shape[0] >= 6:
                best_loss = float("inf")
                for l2 in l2_grid:
                    floss = []
                    for tr_m, va_m in folds:
                        tr_u = tr_m & (~is_refuted)
                        va_u = va_m & (~is_refuted)
                        if not np.any(tr_u) or not np.any(va_u):
                            continue
                        f_act = self._detect_active_cols_unrefuted(X[tr_u])
                        d_f = int(np.sum(f_act))
                        Z_tr = np.hstack([X[tr_m][:, f_act], P[tr_m]])
                        wt, bt, _ = _solve_anisotropic_logit(
                            Z_tr, y_eff[tr_m], sample_weight[tr_m], l2 * np.eye(d_f + p_dim, dtype=np.float64)
                        )
                        floss.append(_weighted_bce_loss(X[va_u][:, f_act] @ wt[:d_f] + bt, y_pass[va_u], sample_weight[va_u]))
                    if floss and float(np.mean(floss)) < best_loss:
                        best_loss = float(np.mean(floss))
                        best_l2 = l2

        self._active_cols = self._detect_active_cols_unrefuted(X_u)
        X_a = X[:, self._active_cols]
        d_a = X_a.shape[1]
        Z = np.hstack([X_a, P])
        lam_proof = float(self.fixed_hparams.get("lam_proof", best_l2))
        reg = np.diag(np.concatenate([np.full(d_a, best_l2), np.full(p_dim, lam_proof)]))
        w_tot, b_val, gnorm = _solve_anisotropic_logit(Z, y_eff, sample_weight, reg)
        self.w_pass = self._pack_full_w(w_tot[:d_a])
        self.b_pass = b_val
        self.alpha_proof = w_tot[d_a:].copy()
        self._P_all_buf = P
        self._y_all_buf = y_eff
        self._w_all_buf = sample_weight.copy()
        self._selected_hparams = {"lam_2": best_l2, "lam_proof": lam_proof}
        return {"selected_hparams": dict(self._selected_hparams), "opt_grad_norm": float(gnorm)}

    def _fit_nuclear_mtl(
        self,
        X: np.ndarray,
        y_u: np.ndarray,
        w_u: np.ndarray,
        is_refuted: np.ndarray,
        proof_kind_idx: np.ndarray,
        family_ids: Optional[Sequence[Any]],
        *,
        binary_only: bool,
        shuffle_seed: Optional[int],
    ) -> Dict[str, Any]:
        X_u = X[~is_refuted]
        lam_aux = float(self.fixed_hparams.get("lam_aux", 1.0))

        # Construct a dummy y_full ONLY for fold balancing (refuted entries forced to 0; y_pass[refuted] NEVER read!)
        y_fold_helper = np.zeros(X.shape[0], dtype=np.float64)
        y_fold_helper[~is_refuted] = y_u

        if "lam_star" in self.fixed_hparams and "lam_2" in self.fixed_hparams:
            best_ls = float(self.fixed_hparams["lam_star"])
            best_l2 = float(self.fixed_hparams["lam_2"])
            iso_best_l2 = best_l2
            cv_unconverged_fits = 0
            cv_iso_best = float("nan")
            cv_sel_loss = float("nan")
            cv_iso_se = 0.0
            cv_candidates = 0
            fold_pos_counts: List[Dict[str, int]] = []
            fallback_reason = "active" if best_ls > 0.0 else "fixed_hparams"
        else:
            # 100% matched DEFAULT_L2_GRID with C1 & C4b, and strictly fold-local preprocessing + C5 shuffle!
            l2_grid = list(DEFAULT_L2_GRID)
            ls_grid = [0.0, 1e-2, 4e-2, 1.2e-1, 3e-1]
            folds = _make_family_grouped_folds(is_refuted, y_fold_helper, family_ids, n_folds=3)
            best_ls, best_l2 = 0.0, 5e-2
            iso_best_l2 = 5e-2
            cv_unconverged_fits = 0
            cv_iso_best = float("nan")
            cv_sel_loss = float("nan")
            cv_iso_se = 0.0
            cv_candidates = 0
            fold_pos_counts = []
            fallback_reason = "no_valid_folds"
            n_pos_u = int(np.sum(y_u > 0.5))
            if folds and X_u.shape[0] >= 6:
                fold_prep = []
                for f_idx, (tr_m, va_m) in enumerate(folds):
                    tr_u_loc = tr_m[~is_refuted]
                    va_u_loc = va_m[~is_refuted]
                    if not np.any(tr_u_loc) or not np.any(va_u_loc):
                        continue
                    # STRICTLY fold-local active column mask (zero validation leakage!)
                    f_act = self._detect_active_cols_unrefuted(X_u[tr_u_loc])
                    Xtr_u = np.ascontiguousarray(X_u[tr_u_loc][:, f_act], dtype=np.float64)
                    Xva_u = np.ascontiguousarray(X_u[va_u_loc][:, f_act], dtype=np.float64)
                    fold_prep.append((f_idx, tr_m, tr_u_loc, va_u_loc, f_act, Xtr_u, Xva_u))
                    fold_pos_counts.append({
                        "train_pos": int(np.sum(y_u[tr_u_loc] > 0.5)),
                        "val_pos": int(np.sum(y_u[va_u_loc] > 0.5)),
                    })

                best_loss = float("inf")
                iso_fold_losses: List[float] = []
                # Step 1: exact decoupled C1 baseline (lam_star == 0.0) across matched DEFAULT_L2_GRID
                for l2 in l2_grid:
                    floss = []
                    for _, _, tr_u_loc, va_u_loc, _, Xtr_u, Xva_u in fold_prep:
                        wt, bt, _ = _solve_anisotropic_logit(
                            Xtr_u, y_u[tr_u_loc], w_u[tr_u_loc], l2 * np.eye(Xtr_u.shape[1], dtype=np.float64)
                        )
                        floss.append(_weighted_bce_loss(Xva_u @ wt + bt, y_u[va_u_loc], w_u[va_u_loc]))
                    if floss and float(np.mean(floss)) < best_loss:
                        best_loss = float(np.mean(floss))
                        iso_fold_losses = floss
                        best_ls, best_l2 = 0.0, l2
                        iso_best_l2 = l2

                iso_best = best_loss
                iso_se = float(np.std(iso_fold_losses, ddof=1) / np.sqrt(len(iso_fold_losses))) if len(iso_fold_losses) > 1 else 0.0
                cv_iso_best = float(iso_best)
                cv_iso_se = float(iso_se)
                # Empirical Coupling Activation Gate (frozen thresholds: n_pos >= 6 and > 0.25 * SE)
                req_margin = max(1e-3, 0.25 * iso_se)
                if not fold_prep:
                    fallback_reason = "no_valid_folds"
                elif n_pos_u < 6:
                    fallback_reason = "n_pos_lt_6"
                else:
                    # STRICTLY fold-local aux head selection & C5 shuffle inside each tr_m!
                    fold_cache = []
                    for f_idx, tr_m, tr_u_loc, va_u_loc, f_act, Xtr_u, Xva_u in fold_prep:
                        f_shuf = None if shuffle_seed is None else (int(shuffle_seed) + 997 * (f_idx + 1))
                        Ztr_aux, _, _ = _build_aux_targets(
                            is_refuted[tr_m], proof_kind_idx[tr_m], self.n_proof_kinds,
                            binary_only=binary_only, shuffle_seed=f_shuf,
                        )
                        if Ztr_aux.shape[1] == 0:
                            continue
                        ytr_u = y_u[tr_u_loc]
                        wtr_u = w_u[tr_u_loc]
                        Xtr_all = np.ascontiguousarray(X[tr_m][:, f_act], dtype=np.float64)
                        wn = wtr_u / max(float(np.sum(wtr_u)), 1e-12)
                        Xu_a = np.hstack([Xtr_u, np.ones((Xtr_u.shape[0], 1), dtype=np.float64)])
                        Xa_a = np.hstack([Xtr_all, np.ones((Xtr_all.shape[0], 1), dtype=np.float64)])
                        h0_m = float(np.linalg.eigvalsh((Xu_a.T * wn) @ Xu_a)[-1])
                        ha_m = float(np.linalg.eigvalsh((Xa_a.T @ Xa_a) / max(Xtr_all.shape[0], 1))[-1])
                        fold_cache.append((Xtr_u, ytr_u, wtr_u, Xtr_all, Ztr_aux, Xva_u, va_u_loc, h0_m, ha_m))

                    # Only evaluate coupled nuclear fits if all folds had >= 1 active aux head
                    if len(fold_cache) != len(fold_prep):
                        fallback_reason = "empty_subspace_or_aux"
                    else:
                        ls_pos = [ls for ls in ls_grid if ls > 0.0]
                        any_converged_candidate = False
                        for l2 in l2_grid:
                            warm_state: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = [(None, None)] * len(fold_cache)
                            for ls in ls_pos:
                                cv_candidates += 1
                                floss = []
                                all_cv_conv = True
                                for f_i, (Xtr_u, ytr_u, wtr_u, Xtr_all, Ztr_aux, Xva_u, va_u_loc, h0_m, ha_m) in enumerate(fold_cache):
                                    W_cv, b_cv, cv_info = _solve_nuclear_mtl_fista(
                                        Xtr_u, ytr_u, wtr_u, Xtr_all, Ztr_aux,
                                        lam_star=ls, lam_2=l2, lam_aux=lam_aux, max_iter=350, tol=5e-4,
                                        init_W=warm_state[f_i][0], init_b=warm_state[f_i][1],
                                        precomputed_H0_max=h0_m, precomputed_Hall_max=ha_m,
                                    )
                                    warm_state[f_i] = (W_cv, b_cv)
                                    if not cv_info.get("converged", False):
                                        cv_unconverged_fits += 1
                                        all_cv_conv = False
                                    floss.append(_weighted_bce_loss(Xva_u @ W_cv[:, 0] + b_cv[0], y_u[va_u_loc], w_u[va_u_loc]))
                                # Reject unconverged nuclear fits in CV so unconverged runs never silently win!
                                if floss and all_cv_conv:
                                    any_converged_candidate = True
                                    ml = float(np.mean(floss))
                                    if ml < best_loss and ml < iso_best - req_margin:
                                        best_loss = ml
                                        best_ls, best_l2 = ls, l2
                        if best_ls > 0.0:
                            fallback_reason = "active"
                        elif not any_converged_candidate and cv_candidates > 0:
                            fallback_reason = "unconverged_cv_rejected"
                        else:
                            fallback_reason = "cv_below_0.25_se_margin"
                cv_sel_loss = float(best_loss) if np.isfinite(best_loss) else float("nan")

        # Final fit on full training archive (using selected hparams)
        self._active_cols = self._detect_active_cols_unrefuted(X_u)
        X_ua = X_u[:, self._active_cols]
        X_all_a = X[:, self._active_cols]
        Z_aux, active_aux_ids, pk_used = _build_aux_targets(
            is_refuted, proof_kind_idx, self.n_proof_kinds, binary_only=binary_only, shuffle_seed=shuffle_seed
        )
        X_all_aug_f = np.hstack([X_all_a, np.ones((X_all_a.shape[0], 1), dtype=np.float64)])
        self._cached_Hall_max = float(np.linalg.eigvalsh((X_all_aug_f.T @ X_all_aug_f) / max(X_all_a.shape[0], 1))[-1])
        W, b, opt_info = _solve_nuclear_mtl_fista(
            X_ua, y_u, w_u, X_all_a, Z_aux,
            lam_star=best_ls, lam_2=best_l2, lam_aux=lam_aux, max_iter=600, tol=1e-5,
            precomputed_Hall_max=self._cached_Hall_max,
        )
        self.w_pass = self._pack_full_w(W[:, 0])
        self.b_pass = float(b[0])
        self._W_mtl = W
        self._b_mtl = b
        self._Z_aux_buf = Z_aux
        self._selected_hparams = {"lam_star": best_ls, "lam_2": best_l2, "lam_aux": lam_aux}

        # Read-only pre/post subspace alignment & fallback parity telemetry (ZERO effect on fitted model!)
        t_tel0 = time.perf_counter()
        coupling_active = bool(best_ls > 0.0 and Z_aux.shape[1] > 0)
        if not coupling_active and fallback_reason == "active":
            fallback_reason = "empty_subspace_or_aux"
        sub_cos = 0.0
        align_post = 0.0
        align_pre_c1 = 0.0
        aux_sub_rank = 0
        fallback_parity_err: Optional[float] = None
        w_c1_ref, b_c1_ref, _ = _solve_anisotropic_logit(
            X_ua, y_u, w_u, iso_best_l2 * np.eye(X_ua.shape[1], dtype=np.float64)
        )
        if not coupling_active:
            w_diff = float(np.max(np.abs(W[:, 0] - w_c1_ref))) if W.shape[0] > 0 else 0.0
            b_diff = float(abs(float(b[0]) - float(b_c1_ref)))
            fallback_parity_err = float(max(w_diff, b_diff))
        if Z_aux.shape[1] > 0 and W.shape[0] > 0:
            U_aux, s_aux, _ = np.linalg.svd(W[:, 1:], full_matrices=False)
            keep = s_aux > 1e-8 * max(float(s_aux[0]), 1e-12) if s_aux.size > 0 else np.zeros(0, dtype=bool)
            if np.any(keep):
                Uk = U_aux[:, keep]
                aux_sub_rank = int(Uk.shape[1])
                nrm_post = float(np.linalg.norm(W[:, 0]))
                if nrm_post > 1e-12:
                    proj = Uk @ (Uk.T @ W[:, 0])
                    sub_cos = float(np.linalg.norm(proj) / nrm_post)
                    align_post = float(sub_cos * sub_cos)
                nrm_pre = float(np.linalg.norm(w_c1_ref))
                if nrm_pre > 1e-12:
                    proj_pre = Uk @ (Uk.T @ w_c1_ref)
                    c_pre = float(np.linalg.norm(proj_pre) / nrm_pre)
                    align_pre_c1 = float(c_pre * c_pre)
        pk_used_ref_hist = [int(np.sum(pk_used[is_refuted] == k)) for k in range(self.n_proof_kinds)]
        postfit_tel_ms = (time.perf_counter() - t_tel0) * 1e3

        return {
            "selected_hparams": dict(self._selected_hparams),
            "prox_grad_norm": float(opt_info["prox_grad_norm"]),
            "final_converged": bool(opt_info.get("converged", True)),
            "auxiliary_fit_converged": bool(opt_info.get("converged", True)),
            "cv_unconverged_fits": int(cv_unconverged_fits),
            "effective_nuclear_rank": float(opt_info["effective_nuclear_rank"]),
            "aux_subspace_rank": int(aux_sub_rank),
            "subspace_alignment_cos": float(sub_cos),
            "alignment_pre_c1": float(align_pre_c1),
            "alignment_post": float(align_post),
            "coupling_active": coupling_active,
            "fallback_reason": fallback_reason,
            "fallback_exact_parity_max_abs_diff": fallback_parity_err,
            "coupling_candidate_count": int(cv_candidates),
            "cv_iso_best_loss": float(cv_iso_best) if np.isfinite(cv_iso_best) else None,
            "cv_selected_loss": float(cv_sel_loss) if np.isfinite(cv_sel_loss) else None,
            "cv_gain_vs_c1": float(cv_iso_best - cv_sel_loss) if (np.isfinite(cv_iso_best) and np.isfinite(cv_sel_loss)) else None,
            "cv_standard_error": float(cv_iso_se),
            "n_positive_rows_by_inner_fold": fold_pos_counts,
            "n_active_aux_heads": int(Z_aux.shape[1]),
            "active_aux_ids": active_aux_ids,
            "pk_used_refuted_hist": pk_used_ref_hist,
            "_postfit_telemetry_ms": float(postfit_tel_ms),
        }

    def _fit_pcst_subspace(
        self,
        X: np.ndarray,
        y_u: np.ndarray,
        w_u: np.ndarray,
        is_refuted: np.ndarray,
        proof_kind_idx: np.ndarray,
        family_ids: Optional[Sequence[Any]],
        *,
        shuffle_seed: Optional[int],
        untyped_matched: bool = False,
    ) -> Dict[str, Any]:
        X_u = X[~is_refuted]
        max_possible_heads = self.n_proof_kinds + 1

        def _extract_subspace(
            X_tr_all: np.ndarray, Z_tr_aux: np.ndarray, l2_aux: float = 0.05
        ) -> Tuple[np.ndarray, bool]:
            d_loc = X_tr_all.shape[1]
            if X_tr_all.shape[0] == 0 or d_loc == 0:
                return np.zeros((d_loc, 0), dtype=np.float64), True
            if untyped_matched:
                # C3b: architecture- & capacity-matched untyped subspace control (ZERO proof-kind semantics!).
                # Col 0: unit binary refutation head from (X_tr_all, is_refuted); remaining cols up to
                # min(d_loc, max_possible_heads): top orthogonalized untyped feature-covariance SVD directions.
                cols: List[np.ndarray] = []
                aux_conv = True
                if Z_tr_aux.shape[1] > 0:
                    w_ones = np.ones(X_tr_all.shape[0], dtype=np.float64)
                    reg_a = l2_aux * np.eye(d_loc, dtype=np.float64)
                    col0 = Z_tr_aux[:, 0]
                    if 0.0 < float(np.mean(col0)) < 1.0:
                        wm, _, gn = _solve_anisotropic_logit(X_tr_all, col0, w_ones, reg_a)
                        aux_conv = bool(np.isfinite(gn) and gn < 1e-4)
                        nrm = float(np.linalg.norm(wm))
                        if nrm > 1e-10:
                            cols.append(wm / nrm)
                target_dim = min(d_loc, max_possible_heads)
                rem = target_dim - len(cols)
                if rem > 0 and X_tr_all.shape[0] > 1:
                    Xc = X_tr_all - np.mean(X_tr_all, axis=0, keepdims=True)
                    if cols:
                        u0 = cols[0]
                        Xc = Xc - np.outer(Xc @ u0, u0)
                    _, s_x, Vt_x = np.linalg.svd(Xc, full_matrices=False)
                    if s_x.size:
                        keep_x = s_x > 1e-7 * max(float(s_x[0]), 1e-12)
                        V_keep = Vt_x[keep_x][:rem]
                        for row_v in V_keep:
                            v = row_v.copy()
                            for q in cols:
                                v = v - float(q @ v) * q
                            vn = float(np.linalg.norm(v))
                            if vn > 1e-8:
                                cols.append(v / vn)
                if not cols:
                    return np.zeros((d_loc, 0), dtype=np.float64), aux_conv
                return np.column_stack(cols), aux_conv

            if Z_tr_aux.shape[1] == 0:
                return np.zeros((d_loc, 0), dtype=np.float64), True
            w_ones = np.ones(X_tr_all.shape[0], dtype=np.float64)
            W_heads = np.zeros((d_loc, Z_tr_aux.shape[1]), dtype=np.float64)
            reg_a = l2_aux * np.eye(d_loc, dtype=np.float64)
            aux_conv = True
            for m in range(Z_tr_aux.shape[1]):
                col = Z_tr_aux[:, m]
                if 0.0 < float(np.mean(col)) < 1.0:
                    wm, _, gn = _solve_anisotropic_logit(X_tr_all, col, w_ones, reg_a)
                    if not (np.isfinite(gn) and gn < 1e-4):
                        aux_conv = False
                    nrm = float(np.linalg.norm(wm))
                    if nrm > 1e-10:
                        W_heads[:, m] = wm / nrm
            U, s, _ = np.linalg.svd(W_heads, full_matrices=False)
            keep = s > 1e-7 * max(float(s[0]), 1e-12) if s.size else np.zeros(0, dtype=bool)
            return (U[:, keep] if np.any(keep) else np.zeros((d_loc, 0), dtype=np.float64)), aux_conv

        def _make_reg(U_sub: np.ndarray, d_loc: int, rank_r: int, lam_par: float, lam_perp: float) -> np.ndarray:
            if rank_r <= 0 or U_sub.shape[1] == 0 or abs(lam_par - lam_perp) < 1e-15:
                return lam_perp * np.eye(d_loc, dtype=np.float64)
            r_eff = min(rank_r, U_sub.shape[1])
            Ur = U_sub[:, :r_eff]
            P_par = Ur @ Ur.T
            return lam_perp * np.eye(d_loc, dtype=np.float64) + (lam_par - lam_perp) * P_par

        y_fold_helper = np.zeros(X.shape[0], dtype=np.float64)
        y_fold_helper[~is_refuted] = y_u

        if all(k in self.fixed_hparams for k in ("rank_r", "lam_par", "lam_perp")):
            best_r = int(self.fixed_hparams["rank_r"])
            best_lpar = float(self.fixed_hparams["lam_par"])
            best_lperp = float(self.fixed_hparams["lam_perp"])
            iso_best_l2 = best_lperp
            cv_iso_best = float("nan")
            cv_sel_loss = float("nan")
            cv_iso_se = 0.0
            cv_candidates = 0
            fold_pos_counts: List[Dict[str, int]] = []
            fallback_reason = "active" if (best_r > 0 and best_lpar < best_lperp - 1e-15) else "fixed_hparams"
        else:
            folds = _make_family_grouped_folds(is_refuted, y_fold_helper, family_ids, n_folds=3)
            # 100% matched DEFAULT_L2_GRID with C1 & C4a, strictly fold-local preprocessing + C5 shuffle!
            lperp_grid = list(DEFAULT_L2_GRID)
            ratio_grid = [1.0, 0.25, 0.05, 0.01]
            rank_grid = sorted({r for r in (2, 4, 8, max_possible_heads) if 1 <= r <= max(1, max_possible_heads)})

            best_r, best_lpar, best_lperp = 0, 5e-2, 5e-2
            iso_best_l2 = 5e-2
            cv_iso_best = float("nan")
            cv_sel_loss = float("nan")
            cv_iso_se = 0.0
            cv_candidates = 0
            fold_pos_counts = []
            fallback_reason = "no_valid_folds"
            n_pos_u = int(np.sum(y_u > 0.5))
            if folds and X_u.shape[0] >= 6:
                fold_prep = []
                for f_idx, (tr_m, va_m) in enumerate(folds):
                    tr_u_loc = tr_m[~is_refuted]
                    va_u_loc = va_m[~is_refuted]
                    if not np.any(tr_u_loc) or not np.any(va_u_loc):
                        continue
                    f_act = self._detect_active_cols_unrefuted(X_u[tr_u_loc])
                    Xtr_u = X_u[tr_u_loc][:, f_act]
                    Xva_u = X_u[va_u_loc][:, f_act]
                    fold_prep.append((f_idx, tr_m, tr_u_loc, va_u_loc, f_act, Xtr_u, Xva_u))
                    fold_pos_counts.append({
                        "train_pos": int(np.sum(y_u[tr_u_loc] > 0.5)),
                        "val_pos": int(np.sum(y_u[va_u_loc] > 0.5)),
                    })

                best_loss = float("inf")
                iso_fold_losses: List[float] = []
                # First evaluate isotropic C1 candidates across identical DEFAULT_L2_GRID
                for lp in lperp_grid:
                    floss = []
                    for _, _, tr_u_loc, va_u_loc, _, Xtr_u, Xva_u in fold_prep:
                        wt, bt, _ = _solve_anisotropic_logit(
                            Xtr_u, y_u[tr_u_loc], w_u[tr_u_loc], lp * np.eye(Xtr_u.shape[1], dtype=np.float64)
                        )
                        floss.append(_weighted_bce_loss(Xva_u @ wt + bt, y_u[va_u_loc], w_u[va_u_loc]))
                    if floss and float(np.mean(floss)) < best_loss:
                        best_loss = float(np.mean(floss))
                        iso_fold_losses = floss
                        best_r, best_lpar, best_lperp = 0, lp, lp
                        iso_best_l2 = lp

                iso_best = best_loss
                iso_se = float(np.std(iso_fold_losses, ddof=1) / np.sqrt(len(iso_fold_losses))) if len(iso_fold_losses) > 1 else 0.0
                cv_iso_best = float(iso_best)
                cv_iso_se = float(iso_se)
                # Empirical Coupling Activation Gate (frozen thresholds: n_pos >= 6 and > 0.25 * SE)
                req_margin = max(1e-3, 0.25 * iso_se)
                if not fold_prep:
                    fallback_reason = "no_valid_folds"
                elif n_pos_u < 6:
                    fallback_reason = "n_pos_lt_6"
                else:
                    # Strictly fold-local aux targets, C5 shuffle, and subspace extraction inside each tr_m!
                    fold_data = []
                    for f_idx, tr_m, tr_u_loc, va_u_loc, f_act, Xtr_u, Xva_u in fold_prep:
                        if untyped_matched:
                            # C3b NEVER reads proof_kind_idx!
                            Ztr_aux, _, _ = _build_aux_targets(
                                is_refuted[tr_m], np.full(int(np.sum(tr_m)), -1, dtype=np.int64),
                                self.n_proof_kinds, binary_only=True, shuffle_seed=None,
                            )
                        else:
                            f_shuf = None if shuffle_seed is None else (int(shuffle_seed) + 997 * (f_idx + 1))
                            Ztr_aux, _, _ = _build_aux_targets(
                                is_refuted[tr_m], proof_kind_idx[tr_m], self.n_proof_kinds,
                                binary_only=False, shuffle_seed=f_shuf,
                            )
                        U_f, _ = _extract_subspace(X[tr_m][:, f_act], Ztr_aux)
                        fold_data.append((tr_u_loc, va_u_loc, Xtr_u, Xva_u, U_f))

                    if not any(U_f.shape[1] > 0 for _, _, _, _, U_f in fold_data):
                        fallback_reason = "empty_subspace_or_aux"
                    else:
                        for r in rank_grid:
                            for lp in lperp_grid:
                                for rat in ratio_grid:
                                    if rat >= 1.0:
                                        continue
                                    cv_candidates += 1
                                    lpar = lp * rat
                                    floss = []
                                    for tr_u_loc, va_u_loc, Xtr_u, Xva_u, U_f in fold_data:
                                        reg_m = _make_reg(U_f, Xtr_u.shape[1], r, lpar, lp)
                                        wt, bt, _ = _solve_anisotropic_logit(
                                            Xtr_u, y_u[tr_u_loc], w_u[tr_u_loc], reg_m
                                        )
                                        floss.append(_weighted_bce_loss(Xva_u @ wt + bt, y_u[va_u_loc], w_u[va_u_loc]))
                                    if floss:
                                        ml = float(np.mean(floss))
                                        if ml < best_loss and ml < iso_best - req_margin:
                                            best_loss = ml
                                            best_r, best_lpar, best_lperp = r, lpar, lp
                        fallback_reason = "active" if (best_r > 0 and best_lpar < best_lperp - 1e-15) else "cv_below_0.25_se_margin"
                cv_sel_loss = float(best_loss) if np.isfinite(best_loss) else float("nan")

        # Final fit on full training archive
        self._active_cols = self._detect_active_cols_unrefuted(X_u)
        X_ua = X_u[:, self._active_cols]
        X_all_a = X[:, self._active_cols]
        d_a = X_ua.shape[1]
        if untyped_matched:
            # C3b NEVER reads proof_kind_idx!
            Z_aux, active_aux_ids, pk_used = _build_aux_targets(
                is_refuted, np.full(len(is_refuted), -1, dtype=np.int64),
                self.n_proof_kinds, binary_only=True, shuffle_seed=None,
            )
        else:
            Z_aux, active_aux_ids, pk_used = _build_aux_targets(
                is_refuted, proof_kind_idx, self.n_proof_kinds, binary_only=False, shuffle_seed=shuffle_seed
            )
        U_full, aux_fit_conv = _extract_subspace(X_all_a, Z_aux)
        reg_final = _make_reg(U_full, d_a, best_r, best_lpar, best_lperp)
        w_act, b_val, gnorm = _solve_anisotropic_logit(X_ua, y_u, w_u, reg_final)
        self.w_pass = self._pack_full_w(w_act)
        self.b_pass = b_val
        self._subspace_U = U_full
        self._selected_hparams = {"rank_r": int(best_r), "lam_par": float(best_lpar), "lam_perp": float(best_lperp)}

        # Read-only pre/post alignment & fallback parity telemetry (ZERO effect on fitted model!)
        t_tel0 = time.perf_counter()
        coupling_active = bool(best_r > 0 and U_full.shape[1] > 0 and best_lpar < best_lperp - 1e-15)
        if not coupling_active and fallback_reason == "active":
            fallback_reason = "empty_subspace_or_aux"
        w_c1_ref, b_c1_ref, _ = _solve_anisotropic_logit(X_ua, y_u, w_u, iso_best_l2 * np.eye(d_a, dtype=np.float64))
        if not coupling_active:
            w_diff = float(np.max(np.abs(w_act - w_c1_ref))) if d_a > 0 else 0.0
            b_diff = float(abs(float(b_val) - float(b_c1_ref)))
            fallback_parity_err: Optional[float] = float(max(w_diff, b_diff))
        else:
            fallback_parity_err = None
        sub_cos = 0.0
        align_post = 0.0
        align_pre_c1 = 0.0
        if U_full.shape[1] > 0 and d_a > 0:
            r_diag = min(max(best_r, 1), U_full.shape[1]) if best_r > 0 else U_full.shape[1]
            Ur = U_full[:, :r_diag]
            nrm_post = float(np.linalg.norm(w_act))
            if nrm_post > 1e-12:
                proj = Ur @ (Ur.T @ w_act)
                sub_cos = float(np.linalg.norm(proj) / nrm_post)
                align_post = float(sub_cos * sub_cos)
            nrm_pre = float(np.linalg.norm(w_c1_ref))
            if nrm_pre > 1e-12:
                proj_pre = Ur @ (Ur.T @ w_c1_ref)
                c_pre = float(np.linalg.norm(proj_pre) / nrm_pre)
                align_pre_c1 = float(c_pre * c_pre)
        pk_used_ref_hist = [int(np.sum(pk_used[is_refuted] == k)) for k in range(self.n_proof_kinds)]
        postfit_tel_ms = (time.perf_counter() - t_tel0) * 1e3

        return {
            "selected_hparams": dict(self._selected_hparams),
            "opt_grad_norm": float(gnorm),
            "auxiliary_fit_converged": bool(aux_fit_conv),
            "effective_nuclear_rank": float(min(best_r, U_full.shape[1]) if best_r > 0 else 0.0),
            "aux_subspace_rank": int(U_full.shape[1]),
            "subspace_alignment_cos": float(sub_cos),
            "alignment_pre_c1": float(align_pre_c1),
            "alignment_post": float(align_post),
            "coupling_active": coupling_active,
            "fallback_reason": fallback_reason,
            "fallback_exact_parity_max_abs_diff": fallback_parity_err,
            "coupling_candidate_count": int(cv_candidates),
            "cv_iso_best_loss": float(cv_iso_best) if np.isfinite(cv_iso_best) else None,
            "cv_selected_loss": float(cv_sel_loss) if np.isfinite(cv_sel_loss) else None,
            "cv_gain_vs_c1": float(cv_iso_best - cv_sel_loss) if (np.isfinite(cv_iso_best) and np.isfinite(cv_sel_loss)) else None,
            "cv_standard_error": float(cv_iso_se),
            "n_positive_rows_by_inner_fold": fold_pos_counts,
            "n_active_aux_heads": int(Z_aux.shape[1]),
            "active_aux_ids": active_aux_ids,
            "pk_used_refuted_hist": pk_used_ref_hist,
            "_postfit_telemetry_ms": float(postfit_tel_ms),
        }

    def fit_archive(
        self,
        X: np.ndarray,
        y_pass: np.ndarray,
        sample_weight: np.ndarray,
        is_refuted: np.ndarray,
        proof_kind_idx: Optional[np.ndarray] = None,
        family_ids: Optional[Sequence[Any]] = None,
        *,
        y_reg: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Fit offline archive and return full mathematical & structural diagnostics."""
        X_arr = np.asarray(X, dtype=np.float64)
        ref = np.asarray(is_refuted, dtype=bool)
        w_arr = np.asarray(sample_weight, dtype=np.float64)
        # Strict proof-kind no-access contract (P1-1): untyped/clean arms NEVER convert, read, or slice proof_kind_idx!
        uses_proof_kinds = self.arm in (
            "C2_AdditiveLogit_C0",
            "C4a_TCAL_Nuclear_C0",
            "C4b_PCST_Subspace_C0",
            "C5a_ShuffledProof_Nuclear_C0",
            "C5b_ShuffledProof_Subspace_C0",
        )
        if uses_proof_kinds:
            if proof_kind_idx is None:
                raise ValueError(f"Arm {self.arm} requires proof_kind_idx")
            pk_arr = np.asarray(proof_kind_idx, dtype=np.int64)
        else:
            pk_arr = np.full(X_arr.shape[0], -1, dtype=np.int64)

        # Strictly slice unrefuted rows BEFORE reading y_pass for hard-gated arms (guarantees LIK-09 == 0.0!)
        u_mask = ~ref
        X_u = X_arr[u_mask]
        y_u = np.asarray(y_pass, dtype=np.float64)[u_mask]
        w_u = w_arr[u_mask]
        y_reg_u = np.asarray(y_reg, dtype=np.float64)[u_mask] if y_reg is not None else y_u

        self._X_u_buf = X_u.copy()
        self._y_u_buf = (y_reg_u if self.arm == "C0_MSE_B01" else y_u).copy()
        self._w_u_buf = w_u.copy()
        self._X_all_buf = X_arr.copy()

        if self.arm == "C0_MSE_B01":
            info = self._fit_c0_mse(X_u, y_reg_u, w_u)
        elif self.arm == "C1_CleanLogit_C0":
            y_fold_helper = np.zeros(X_arr.shape[0], dtype=np.float64)
            y_fold_helper[u_mask] = y_u
            info = self._fit_c1_clean_logit(X_u, y_u, w_u, ref, y_fold_helper, family_ids)
        elif self.arm == "C2_AdditiveLogit_C0":
            info = self._fit_c2_additive_logit(X_arr, np.asarray(y_pass, dtype=np.float64), w_arr, ref, pk_arr, family_ids)
        elif self.arm == "C3_BinaryAux_C0":
            info = self._fit_nuclear_mtl(X_arr, y_u, w_u, ref, pk_arr, family_ids, binary_only=True, shuffle_seed=None)
        elif self.arm == "C3b_UnTypedMatchedSubspace_C0":
            info = self._fit_pcst_subspace(
                X_arr, y_u, w_u, ref, pk_arr, family_ids, shuffle_seed=None, untyped_matched=True
            )
        elif self.arm == "C4a_TCAL_Nuclear_C0":
            info = self._fit_nuclear_mtl(X_arr, y_u, w_u, ref, pk_arr, family_ids, binary_only=False, shuffle_seed=None)
        elif self.arm == "C4b_PCST_Subspace_C0":
            info = self._fit_pcst_subspace(X_arr, y_u, w_u, ref, pk_arr, family_ids, shuffle_seed=None, untyped_matched=False)
        elif self.arm == "C5a_ShuffledProof_Nuclear_C0":
            info = self._fit_nuclear_mtl(
                X_arr, y_u, w_u, ref, pk_arr, family_ids, binary_only=False, shuffle_seed=self.seed + 104729
            )
        elif self.arm == "C5b_ShuffledProof_Subspace_C0":
            info = self._fit_pcst_subspace(
                X_arr, y_u, w_u, ref, pk_arr, family_ids, shuffle_seed=self.seed + 104729, untyped_matched=False
            )
        else:
            raise ValueError(f"Unhandled arm: {self.arm}")

        # Read-only post-fit telemetry (timed separately so archive_fit_ms stays 100% fair vs frozen baselines!)
        t_tel_outer0 = time.perf_counter()
        inner_tel_ms = float(info.pop("_postfit_telemetry_ms", 0.0))
        eff_design_rank = 0.0
        if X_u.shape[0] > 0:
            X_ua_diag = X_u[:, self._active_cols]
            if X_ua_diag.shape[1] > 0:
                s_des = np.linalg.svd(X_ua_diag, compute_uv=False)
                if s_des.size and float(np.sum(s_des ** 2)) > 1e-15:
                    eff_design_rank = float((np.sum(s_des) ** 2) / float(np.sum(s_des ** 2)))
        n_pos_fams: Optional[int] = None
        if family_ids is not None:
            fam_u = [str(fid) for fid, keep in zip(family_ids, u_mask) if keep]
            n_pos_fams = int(len({fid for fid, yp in zip(fam_u, y_u) if yp > 0.5}))

        # Verify direct main-head gradient & Fisher info on refuted rows
        if np.any(ref):
            g_ref, f_ref = self.compute_main_grad_and_fisher_on_rows(
                X_arr[ref],
                np.zeros(int(np.sum(ref)), dtype=np.float64),
                w_arr[ref],
                np.ones(int(np.sum(ref)), dtype=bool),
                proof_kind_idx=(pk_arr[ref] if uses_proof_kinds else None),
            )
            g_ref_norm = float(np.linalg.norm(g_ref))
            f_ref_norm = float(np.linalg.norm(f_ref))
        else:
            g_ref_norm = 0.0
            f_ref_norm = 0.0
        n_pos_u_val = int(np.sum(y_u > 0.5))
        n_ref_val = int(np.sum(ref))
        telemetry_wall_ms = inner_tel_ms + (time.perf_counter() - t_tel_outer0) * 1e3

        diag = {
            "arm": self.arm,
            "selected_hparams": info.get("selected_hparams", {}),
            "effective_nuclear_rank": float(info.get("effective_nuclear_rank", 0.0)),
            "effective_design_rank": float(eff_design_rank),
            "subspace_alignment_cos": float(info.get("subspace_alignment_cos", 0.0)),
            "grad_main_on_refuted_norm": g_ref_norm,
            "fisher_refuted_norm": f_ref_norm,
            "telemetry_wall_ms": float(telemetry_wall_ms),
            "n_unrefuted": int(X_u.shape[0]),
            "n_pos_unrefuted": n_pos_u_val,
            "n_positive_rows": n_pos_u_val,
            "n_positive_families": n_pos_fams,
            "n_refuted": n_ref_val,
            **{k: v for k, v in info.items() if k not in ("selected_hparams", "effective_nuclear_rank", "subspace_alignment_cos")},
        }
        self._last_diagnostics = diag
        return diag

    def update_online_batch(
        self,
        X_obs: np.ndarray,
        y_obs: np.ndarray,
        w_obs: np.ndarray,
        is_refuted_obs: Optional[np.ndarray] = None,
        proof_kind_obs: Optional[np.ndarray] = None,
    ) -> None:
        """Incorporate online verified observations cleanly using frozen archive-selected hyperparameters."""
        X_o = np.asarray(X_obs, dtype=np.float64)
        if X_o.size == 0:
            return
        if X_o.ndim == 1:
            X_o = X_o[None, :]
        y_o = np.asarray(y_obs, dtype=np.float64).reshape(-1)
        w_o = np.asarray(w_obs, dtype=np.float64).reshape(-1)
        ref_o = np.zeros(X_o.shape[0], dtype=bool) if is_refuted_obs is None else np.asarray(is_refuted_obs, dtype=bool).reshape(-1)

        # Keep strictly unrefuted observations in main conditional buffer
        u_o = ~ref_o
        if np.any(u_o):
            self._X_u_buf = X_o[u_o].copy() if self._X_u_buf is None else np.vstack([self._X_u_buf, X_o[u_o]])
            self._y_u_buf = y_o[u_o].copy() if self._y_u_buf is None else np.concatenate([self._y_u_buf, y_o[u_o]])
            self._w_u_buf = w_o[u_o].copy() if self._w_u_buf is None else np.concatenate([self._w_u_buf, w_o[u_o]])

        if self._X_u_buf is None or self._X_u_buf.shape[0] == 0:
            return

        if self.arm == "C0_MSE_B01":
            self._fit_c0_mse(self._X_u_buf, self._y_u_buf, self._w_u_buf)
            return

        X_ua = self._X_u_buf[:, self._active_cols]
        d_a = X_ua.shape[1]

        if self.arm == "C1_CleanLogit_C0":
            l2 = float(self._selected_hparams.get("lam_2", 5e-2))
            w_act, b_val, _ = _solve_anisotropic_logit(
                X_ua, self._y_u_buf, self._w_u_buf, l2 * np.eye(d_a, dtype=np.float64),
                init_wb=np.append(self.w_pass[self._active_cols], self.b_pass),
            )
            self.w_pass = self._pack_full_w(w_act)
            self.b_pass = b_val
        elif self.arm == "C2_AdditiveLogit_C0":
            p_dim = self.n_proof_kinds + 1
            P_o = np.zeros((X_o.shape[0], p_dim), dtype=np.float64)
            if proof_kind_obs is not None:
                pk_o = np.asarray(proof_kind_obs, dtype=np.int64).reshape(-1)
                for i in range(X_o.shape[0]):
                    if ref_o[i]:
                        P_o[i, -1] = 1.0
                        if 0 <= pk_o[i] < self.n_proof_kinds:
                            P_o[i, pk_o[i]] = 1.0
            self._X_all_buf = X_o.copy() if self._X_all_buf is None else np.vstack([self._X_all_buf, X_o])
            self._P_all_buf = P_o.copy() if self._P_all_buf is None else np.vstack([self._P_all_buf, P_o])
            y_o_eff = np.where(ref_o, 0.0, y_o)
            self._y_all_buf = y_o_eff.copy() if self._y_all_buf is None else np.concatenate([self._y_all_buf, y_o_eff])
            self._w_all_buf = w_o.copy() if self._w_all_buf is None else np.concatenate([self._w_all_buf, w_o])
            Z_tot = np.hstack([self._X_all_buf[:, self._active_cols], self._P_all_buf])
            l2 = float(self._selected_hparams.get("lam_2", 5e-2))
            lp = float(self._selected_hparams.get("lam_proof", l2))
            reg = np.diag(np.concatenate([np.full(d_a, l2), np.full(p_dim, lp)]))
            init_v = np.concatenate([self.w_pass[self._active_cols], self.alpha_proof, [self.b_pass]])
            w_tot, b_val, _ = _solve_anisotropic_logit(Z_tot, self._y_all_buf, self._w_all_buf, reg, init_wb=init_v)
            self.w_pass = self._pack_full_w(w_tot[:d_a])
            self.alpha_proof = w_tot[d_a:].copy()
            self.b_pass = b_val
        elif self.arm in ("C3_BinaryAux_C0", "C4a_TCAL_Nuclear_C0", "C5a_ShuffledProof_Nuclear_C0"):
            ls = float(self._selected_hparams.get("lam_star", 0.0))
            l2 = float(self._selected_hparams.get("lam_2", 5e-2))
            laux = float(self._selected_hparams.get("lam_aux", 1.0))
            if ls <= 0.0 or self._Z_aux_buf is None or self._Z_aux_buf.shape[1] == 0 or self._X_all_buf is None:
                w_act, b_val, _ = _solve_anisotropic_logit(
                    X_ua, self._y_u_buf, self._w_u_buf, l2 * np.eye(d_a, dtype=np.float64),
                    init_wb=np.append(self.w_pass[self._active_cols], self.b_pass),
                )
                self.w_pass = self._pack_full_w(w_act)
                self.b_pass = b_val
            else:
                W, b, upd_info = _solve_nuclear_mtl_fista(
                    X_ua, self._y_u_buf, self._w_u_buf,
                    self._X_all_buf[:, self._active_cols], self._Z_aux_buf,
                    lam_star=ls, lam_2=l2, lam_aux=laux, max_iter=350, tol=5e-5,
                    init_W=self._W_mtl, init_b=self._b_mtl,
                    precomputed_Hall_max=self._cached_Hall_max,
                )
                self._W_mtl, self._b_mtl = W, b
                self.w_pass = self._pack_full_w(W[:, 0])
                self.b_pass = float(b[0])
                self._last_diagnostics["last_online_converged"] = bool(upd_info.get("converged", True))
                self._last_diagnostics["last_online_prox_grad_norm"] = float(upd_info.get("prox_grad_norm", 0.0))
        elif self.arm in ("C3b_UnTypedMatchedSubspace_C0", "C4b_PCST_Subspace_C0", "C5b_ShuffledProof_Subspace_C0"):
            r = int(self._selected_hparams.get("rank_r", 0))
            lpar = float(self._selected_hparams.get("lam_par", 5e-2))
            lperp = float(self._selected_hparams.get("lam_perp", 5e-2))
            if r <= 0 or self._subspace_U is None or self._subspace_U.shape[1] == 0 or abs(lpar - lperp) < 1e-15:
                reg_m = lperp * np.eye(d_a, dtype=np.float64)
            else:
                r_eff = min(r, self._subspace_U.shape[1])
                Ur = self._subspace_U[:, :r_eff]
                reg_m = lperp * np.eye(d_a, dtype=np.float64) + (lpar - lperp) * (Ur @ Ur.T)
            w_act, b_val, _ = _solve_anisotropic_logit(
                X_ua, self._y_u_buf, self._w_u_buf, reg_m,
                init_wb=np.append(self.w_pass[self._active_cols], self.b_pass),
            )
            self.w_pass = self._pack_full_w(w_act)
            self.b_pass = b_val


def build_tcal_policy(
    arm: str,
    feat_dim: int,
    n_proof_kinds: int,
    *,
    seed: int = 0,
    fixed_hparams: Optional[Dict[str, Any]] = None,
) -> BaseTCALPolicy:
    """Factory creating any matched arm in `TCAL_ARMS`."""
    return BaseTCALPolicy(arm=arm, feat_dim=feat_dim, n_proof_kinds=n_proof_kinds, seed=seed, fixed_hparams=fixed_hparams)
