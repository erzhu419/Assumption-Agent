"""Typed Conditional Auxiliary Learning (`TCAL_C0`) & Proof-Conditioned Structured Transport (`PCST_Subspace`).

Implements the Round-1 dual-model converged mechanism (`GPT-6 Pro max` + `GPT-6.2 极高`) that resolves:
  - `R1-P0-01`: Eliminates Signed-MSE positive-pseudo-target sign-flip (`w0[-1] = -2.0`) via Hard-Gated
    Conditional Likelihood (`grad_main == 0`, `I_ref == 0` identically on certified refutations `R=1`).
  - `R1-P1-01`: Extracts transferable supervision from certified refutations `D-_cert` ONLY through
    explicit, low-capacity structural sharing with typed static `C0` proof-obligation auxiliary heads,
    benchmarked against strict matched killer controls (`C0..C5b`).

Arms (`TCAL_ARMS`):
  - `C0_MSE_B01`                  : Clean unrefuted weighted linear ridge (`X[~is_refuted]`, `norm_l2=1e-2`).
  - `C1_CleanLogit_C0`            : Hard-gated conditional L2 logistic on `~is_refuted` ONLY (`I_ref == 0`).
  - `C2_AdditiveLogit_C0`         : Single-head L2 logistic `sigma(x^T w + p^T alpha + b)` across all rows.
  - `C3_BinaryAux_C0`             : Hard-gated conditional BCE + binary `is_refuted` aux head (nuclear norm).
  - `C4a_TCAL_Nuclear_C0`         : Strictly convex Nuclear-Norm MTL Conditional Logistic (typed proof kinds).
  - `C4b_PCST_Subspace_C0`        : Proof-Subspace Anisotropic Prior Conditional Logistic (typed proof kinds).
  - `C5a_ShuffledProof_Nuclear_C0`: Stratified shuffled proof-kind killer control for `C4a`.
  - `C5b_ShuffledProof_Subspace_C0`: Stratified shuffled proof-kind killer control for `C4b`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize

TCAL_ARMS: Tuple[str, ...] = (
    "C0_MSE_B01",
    "C1_CleanLogit_C0",
    "C2_AdditiveLogit_C0",
    "C3_BinaryAux_C0",
    "C4a_TCAL_Nuclear_C0",
    "C4b_PCST_Subspace_C0",
    "C5a_ShuffledProof_Nuclear_C0",
    "C5b_ShuffledProof_Subspace_C0",
)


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
        gb[1:] = np.sum(R_aux, axis=0)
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
    """Build strictly family-disjoint inner CV folds balanced by unrefuted positive count."""
    n = len(is_refuted)
    if family_ids is None:
        # Stratified K-fold fallback by (is_refuted, y_pass)
        folds: List[List[int]] = [[] for _ in range(n_folds)]
        unref_pos = np.flatnonzero((~is_refuted) & (y_pass > 0.5))
        unref_neg = np.flatnonzero((~is_refuted) & (y_pass <= 0.5))
        ref_idx = np.flatnonzero(is_refuted)
        for arr in (unref_pos, unref_neg, ref_idx):
            for i, idx in enumerate(arr):
                folds[i % n_folds].append(int(idx))
        out = []
        for f in range(n_folds):
            val_mask = np.zeros(n, dtype=bool)
            val_mask[folds[f]] = True
            if np.any(val_mask & (~is_refuted)) and np.any((~val_mask) & (~is_refuted)):
                out.append((~val_mask, val_mask))
        return out

    fam_to_indices: Dict[Any, List[int]] = {}
    for i, fid in enumerate(family_ids):
        fam_to_indices.setdefault(fid, []).append(i)
    fams = sorted(fam_to_indices.keys(), key=lambda f: str(f))
    if len(fams) < 2:
        return []
    k = min(n_folds, len(fams))
    # Sort families by number of unrefuted positives descending, deal snake-wise for balance
    fam_pos = [
        (int(np.sum((~is_refuted[fam_to_indices[f]]) & (y_pass[fam_to_indices[f]] > 0.5))), len(fam_to_indices[f]), f)
        for f in fams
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
            val_mask[fam_to_indices[f]] = True
        if np.any(val_mask & (~is_refuted)) and np.any((~val_mask) & (~is_refuted)):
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
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact main-head conditional likelihood gradient and Fisher information matrix on given rows.

        Under hard-gated conditional likelihood `P(Y=1 | X, R) = (1-R) * sigma(x^T w_pass + b_pass)`:
        every row with `R=1` contributes EXACT ZERO to both gradient and Fisher information!
        """
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        w_arr = np.asarray(w, dtype=np.float64)
        ref = np.asarray(is_refuted, dtype=bool)

        d_aug = self.feat_dim + 1
        if self.arm in ("C1_CleanLogit_C0", "C3_BinaryAux_C0", "C4a_TCAL_Nuclear_C0",
                        "C4b_PCST_Subspace_C0", "C5a_ShuffledProof_Nuclear_C0", "C5b_ShuffledProof_Subspace_C0"):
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
            # Single-head additive logistic: refuted rows still enter via finite p_i(1-p_i)
            X_aug = np.hstack([X_arr, np.ones((X_arr.shape[0], 1), dtype=np.float64)])
            # Evaluate at default proof offset alpha[-1] for refuted rows
            p_off = np.where(ref, self.alpha_proof[-1], 0.0)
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
        self._active_cols = self._detect_active_cols_unrefuted(X_u)
        X_ua = X_u[:, self._active_cols]
        d_a = X_ua.shape[1]

        if "lam_2" in self.fixed_hparams:
            best_l2 = float(self.fixed_hparams["lam_2"])
        else:
            l2_grid = [1e-3, 1e-2, 5e-2, 2e-1, 1.0]
            folds = _make_family_grouped_folds(is_refuted_full, y_pass_full, family_ids, n_folds=3)
            # Restrict fold masks strictly to unrefuted indices (C1 never looks at refuted rows!)
            u_indices = np.flatnonzero(~is_refuted_full)
            best_l2 = 5e-2
            if folds and X_ua.shape[0] >= 6:
                best_loss = float("inf")
                for l2 in l2_grid:
                    floss = []
                    for tr_m, va_m in folds:
                        tr_u = tr_m[u_indices]
                        va_u = va_m[u_indices]
                        if not np.any(tr_u) or not np.any(va_u):
                            continue
                        wt, bt, _ = _solve_anisotropic_logit(
                            X_ua[tr_u], y_u[tr_u], w_u[tr_u], l2 * np.eye(d_a, dtype=np.float64)
                        )
                        floss.append(_weighted_bce_loss(X_ua[va_u] @ wt + bt, y_u[va_u], w_u[va_u]))
                    if floss and float(np.mean(floss)) < best_loss:
                        best_loss = float(np.mean(floss))
                        best_l2 = l2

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
        self._active_cols = self._detect_active_cols_unrefuted(X_u)
        X_a = X[:, self._active_cols]
        d_a = X_a.shape[1]
        p_dim = self.n_proof_kinds + 1
        P = np.zeros((X.shape[0], p_dim), dtype=np.float64)
        for i in range(X.shape[0]):
            if is_refuted[i]:
                P[i, -1] = 1.0
                pk = int(proof_kind_idx[i])
                if 0 <= pk < self.n_proof_kinds:
                    P[i, pk] = 1.0
        Z = np.hstack([X_a, P])
        # For C2, y on refuted rows is 0 (sound C0)
        y_eff = np.where(is_refuted, 0.0, y_pass)

        if "lam_2" in self.fixed_hparams:
            best_l2 = float(self.fixed_hparams["lam_2"])
        else:
            l2_grid = [1e-3, 1e-2, 5e-2, 2e-1, 1.0]
            folds = _make_family_grouped_folds(is_refuted, y_pass, family_ids, n_folds=3)
            best_l2 = 5e-2
            if folds and X_u.shape[0] >= 6:
                best_loss = float("inf")
                for l2 in l2_grid:
                    floss = []
                    for tr_m, va_m in folds:
                        va_u = va_m & (~is_refuted)
                        if not np.any(tr_m) or not np.any(va_u):
                            continue
                        wt, bt, _ = _solve_anisotropic_logit(
                            Z[tr_m], y_eff[tr_m], sample_weight[tr_m], l2 * np.eye(d_a + p_dim, dtype=np.float64)
                        )
                        floss.append(_weighted_bce_loss(X_a[va_u] @ wt[:d_a] + bt, y_pass[va_u], sample_weight[va_u]))
                    if floss and float(np.mean(floss)) < best_loss:
                        best_loss = float(np.mean(floss))
                        best_l2 = l2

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
        self._active_cols = self._detect_active_cols_unrefuted(X_u)
        X_ua = X_u[:, self._active_cols]
        X_all_a = X[:, self._active_cols]
        Z_aux, active_aux_ids, pk_used = _build_aux_targets(
            is_refuted, proof_kind_idx, self.n_proof_kinds, binary_only=binary_only, shuffle_seed=shuffle_seed
        )
        lam_aux = float(self.fixed_hparams.get("lam_aux", 1.0))

        # Construct a dummy y_full ONLY for fold balancing (refuted entries forced to 0; y_pass[refuted] NEVER read!)
        y_fold_helper = np.zeros(X.shape[0], dtype=np.float64)
        y_fold_helper[~is_refuted] = y_u

        if "lam_star" in self.fixed_hparams and "lam_2" in self.fixed_hparams:
            best_ls = float(self.fixed_hparams["lam_star"])
            best_l2 = float(self.fixed_hparams["lam_2"])
        else:
            # ALWAYS include lam_star = 0.0 (exact C1_CleanLogit_C0 safe fallback with identical l2_grid!)
            l2_grid = [1e-3, 1e-2, 5e-2, 2e-1, 1.0]
            ls_grid = [0.0, 1e-2, 4e-2, 1.2e-1, 3e-1] if Z_aux.shape[1] > 0 else [0.0]
            folds = _make_family_grouped_folds(is_refuted, y_fold_helper, family_ids, n_folds=3)
            best_ls, best_l2 = 0.0, 5e-2
            n_pos_u = int(np.sum(y_u > 0.5))
            if folds and X_ua.shape[0] >= 6:
                best_loss = float("inf")
                iso_fold_losses: List[float] = []
                # First find best decoupled C1 baseline (lam_star == 0.0)
                for l2 in l2_grid:
                    floss = []
                    for tr_m, va_m in folds:
                        tr_u_loc = tr_m[~is_refuted]
                        va_u_loc = va_m[~is_refuted]
                        if not np.any(tr_u_loc) or not np.any(va_u_loc):
                            continue
                        wt, bt, _ = _solve_anisotropic_logit(
                            X_ua[tr_u_loc], y_u[tr_u_loc], w_u[tr_u_loc], l2 * np.eye(X_ua.shape[1], dtype=np.float64)
                        )
                        floss.append(_weighted_bce_loss(X_ua[va_u_loc] @ wt + bt, y_u[va_u_loc], w_u[va_u_loc]))
                    if floss and float(np.mean(floss)) < best_loss:
                        best_loss = float(np.mean(floss))
                        iso_fold_losses = floss
                        best_ls, best_l2 = 0.0, l2

                iso_best = best_loss
                # Principled identifiability gate: require >= 6 unrefuted positives (>= 2/fold) AND
                # improvement exceeding fold noise before turning on cross-task auxiliary coupling!
                iso_se = float(np.std(iso_fold_losses, ddof=1) / np.sqrt(len(iso_fold_losses))) if len(iso_fold_losses) > 1 else 0.0
                req_margin = max(1e-3, 0.25 * iso_se)
                if n_pos_u >= 6 and Z_aux.shape[1] > 0:
                    # Precompute fold spectral bounds ONCE and warm-start along lam_star path!
                    fold_cache = []
                    for tr_m, va_m in folds:
                        tr_u_loc = tr_m[~is_refuted]
                        va_u_loc = va_m[~is_refuted]
                        if not np.any(tr_u_loc) or not np.any(va_u_loc):
                            continue
                        Xtr_u = np.ascontiguousarray(X_ua[tr_u_loc], dtype=np.float64)
                        ytr_u = y_u[tr_u_loc]
                        wtr_u = w_u[tr_u_loc]
                        Xtr_all = np.ascontiguousarray(X_all_a[tr_m], dtype=np.float64)
                        Ztr_aux = np.ascontiguousarray(Z_aux[tr_m], dtype=np.float64)
                        wn = wtr_u / max(float(np.sum(wtr_u)), 1e-12)
                        Xu_a = np.hstack([Xtr_u, np.ones((Xtr_u.shape[0], 1), dtype=np.float64)])
                        Xa_a = np.hstack([Xtr_all, np.ones((Xtr_all.shape[0], 1), dtype=np.float64)])
                        h0_m = float(np.linalg.eigvalsh((Xu_a.T * wn) @ Xu_a)[-1])
                        ha_m = float(np.linalg.eigvalsh((Xa_a.T @ Xa_a) / max(Xtr_all.shape[0], 1))[-1])
                        fold_cache.append((Xtr_u, ytr_u, wtr_u, Xtr_all, Ztr_aux, va_u_loc, h0_m, ha_m))

                    ls_pos = [ls for ls in ls_grid if ls > 0.0]
                    for l2 in (1e-3, 1e-2, 5e-2):
                        warm_state: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = [(None, None)] * len(fold_cache)
                        for ls in ls_pos:
                            floss = []
                            for f_i, (Xtr_u, ytr_u, wtr_u, Xtr_all, Ztr_aux, va_u_loc, h0_m, ha_m) in enumerate(fold_cache):
                                W_cv, b_cv, _ = _solve_nuclear_mtl_fista(
                                    Xtr_u, ytr_u, wtr_u, Xtr_all, Ztr_aux,
                                    lam_star=ls, lam_2=l2, lam_aux=lam_aux, max_iter=180, tol=2e-4,
                                    init_W=warm_state[f_i][0], init_b=warm_state[f_i][1],
                                    precomputed_H0_max=h0_m, precomputed_Hall_max=ha_m,
                                )
                                warm_state[f_i] = (W_cv, b_cv)
                                floss.append(_weighted_bce_loss(X_ua[va_u_loc] @ W_cv[:, 0] + b_cv[0], y_u[va_u_loc], w_u[va_u_loc]))
                            if floss:
                                ml = float(np.mean(floss))
                                if ml < best_loss and ml < iso_best - req_margin:
                                    best_loss = ml
                                    best_ls, best_l2 = ls, l2

        X_all_aug_f = np.hstack([X_all_a, np.ones((X_all_a.shape[0], 1), dtype=np.float64)])
        self._cached_Hall_max = float(np.linalg.eigvalsh((X_all_aug_f.T @ X_all_aug_f) / max(X_all_a.shape[0], 1))[-1])
        W, b, opt_info = _solve_nuclear_mtl_fista(
            X_ua, y_u, w_u, X_all_a, Z_aux,
            lam_star=best_ls, lam_2=best_l2, lam_aux=lam_aux, max_iter=500, tol=1e-6,
            precomputed_Hall_max=self._cached_Hall_max,
        )
        self.w_pass = self._pack_full_w(W[:, 0])
        self.b_pass = float(b[0])
        self._W_mtl = W
        self._b_mtl = b
        self._Z_aux_buf = Z_aux
        self._selected_hparams = {"lam_star": best_ls, "lam_2": best_l2, "lam_aux": lam_aux}

        # Subspace alignment cosine between w_pass and auxiliary head span
        sub_cos = 0.0
        if Z_aux.shape[1] > 0 and float(np.linalg.norm(W[:, 0])) > 1e-12:
            U_aux, s_aux, _ = np.linalg.svd(W[:, 1:], full_matrices=False)
            keep = s_aux > 1e-8 * max(float(s_aux[0]), 1e-12)
            if np.any(keep):
                Uk = U_aux[:, keep]
                proj = Uk @ (Uk.T @ W[:, 0])
                sub_cos = float(np.linalg.norm(proj) / max(float(np.linalg.norm(W[:, 0])), 1e-12))

        return {
            "selected_hparams": dict(self._selected_hparams),
            "prox_grad_norm": float(opt_info["prox_grad_norm"]),
            "effective_nuclear_rank": float(opt_info["effective_nuclear_rank"]),
            "subspace_alignment_cos": float(sub_cos),
            "n_active_aux_heads": int(Z_aux.shape[1]),
            "active_aux_ids": active_aux_ids,
            "pk_used_refuted_hist": [int(np.sum(pk_used[is_refuted] == k)) for k in range(self.n_proof_kinds)],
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
    ) -> Dict[str, Any]:
        X_u = X[~is_refuted]
        self._active_cols = self._detect_active_cols_unrefuted(X_u)
        X_ua = X_u[:, self._active_cols]
        X_all_a = X[:, self._active_cols]
        d_a = X_ua.shape[1]
        Z_aux, active_aux_ids, pk_used = _build_aux_targets(
            is_refuted, proof_kind_idx, self.n_proof_kinds, binary_only=False, shuffle_seed=shuffle_seed
        )

        # Helper to fit proof-discriminative subspace strictly on given training rows
        def _extract_subspace(X_tr_all: np.ndarray, Z_tr_aux: np.ndarray, l2_aux: float = 0.05) -> np.ndarray:
            if Z_tr_aux.shape[1] == 0 or X_tr_all.shape[0] == 0:
                return np.zeros((d_a, 0), dtype=np.float64)
            w_ones = np.ones(X_tr_all.shape[0], dtype=np.float64)
            W_heads = np.zeros((d_a, Z_tr_aux.shape[1]), dtype=np.float64)
            reg_a = l2_aux * np.eye(d_a, dtype=np.float64)
            for m in range(Z_tr_aux.shape[1]):
                col = Z_tr_aux[:, m]
                if 0.0 < float(np.mean(col)) < 1.0:
                    wm, _, _ = _solve_anisotropic_logit(X_tr_all, col, w_ones, reg_a)
                    # Normalize each non-zero proof head so rare critical pivot kinds are not drowned by frequent kinds!
                    nrm = float(np.linalg.norm(wm))
                    if nrm > 1e-10:
                        W_heads[:, m] = wm / nrm
            U, s, _ = np.linalg.svd(W_heads, full_matrices=False)
            keep = s > 1e-7 * max(float(s[0]), 1e-12) if s.size else np.zeros(0, dtype=bool)
            return U[:, keep] if np.any(keep) else np.zeros((d_a, 0), dtype=np.float64)

        def _make_reg(U_sub: np.ndarray, rank_r: int, lam_par: float, lam_perp: float) -> np.ndarray:
            if rank_r <= 0 or U_sub.shape[1] == 0 or abs(lam_par - lam_perp) < 1e-15:
                return lam_perp * np.eye(d_a, dtype=np.float64)
            r_eff = min(rank_r, U_sub.shape[1])
            Ur = U_sub[:, :r_eff]
            P_par = Ur @ Ur.T
            return lam_perp * np.eye(d_a, dtype=np.float64) + (lam_par - lam_perp) * P_par

        y_fold_helper = np.zeros(X.shape[0], dtype=np.float64)
        y_fold_helper[~is_refuted] = y_u

        if all(k in self.fixed_hparams for k in ("rank_r", "lam_par", "lam_perp")):
            best_r = int(self.fixed_hparams["rank_r"])
            best_lpar = float(self.fixed_hparams["lam_par"])
            best_lperp = float(self.fixed_hparams["lam_perp"])
        else:
            folds = _make_family_grouped_folds(is_refuted, y_fold_helper, family_ids, n_folds=3)
            # Candidate grid ALWAYS includes isotropic C1 fallback with identical l2_grid!
            lperp_grid = [1e-3, 1e-2, 5e-2, 2e-1, 1.0, 3.0]
            ratio_grid = [1.0, 0.25, 0.05, 0.01]  # lam_par = ratio * lam_perp (1.0 == isotropic C1!)
            rank_grid = sorted({r for r in (2, 4, 8, Z_aux.shape[1]) if 1 <= r <= max(1, Z_aux.shape[1])})

            best_r, best_lpar, best_lperp = 0, 5e-2, 5e-2
            n_pos_u = int(np.sum(y_u > 0.5))
            if folds and X_ua.shape[0] >= 6:
                fold_u_slices = []
                for tr_m, va_m in folds:
                    tr_u_loc = tr_m[~is_refuted]
                    va_u_loc = va_m[~is_refuted]
                    if not np.any(tr_u_loc) or not np.any(va_u_loc):
                        continue
                    fold_u_slices.append((tr_m, tr_u_loc, va_u_loc))

                best_loss = float("inf")
                iso_fold_losses: List[float] = []
                # First evaluate isotropic C1 candidates
                for lp in lperp_grid:
                    floss = []
                    for _, tr_u_loc, va_u_loc in fold_u_slices:
                        wt, bt, _ = _solve_anisotropic_logit(
                            X_ua[tr_u_loc], y_u[tr_u_loc], w_u[tr_u_loc], lp * np.eye(d_a, dtype=np.float64)
                        )
                        floss.append(_weighted_bce_loss(X_ua[va_u_loc] @ wt + bt, y_u[va_u_loc], w_u[va_u_loc]))
                    if floss and float(np.mean(floss)) < best_loss:
                        best_loss = float(np.mean(floss))
                        iso_fold_losses = floss
                        best_r, best_lpar, best_lperp = 0, lp, lp

                # Principled identifiability gate: require >= 6 unrefuted positives AND improvement > fold noise!
                iso_best = best_loss
                iso_se = float(np.std(iso_fold_losses, ddof=1) / np.sqrt(len(iso_fold_losses))) if len(iso_fold_losses) > 1 else 0.0
                req_margin = max(1e-3, 0.25 * iso_se)
                if n_pos_u >= 6 and Z_aux.shape[1] > 0:
                    fold_data = [
                        (tr_u_loc, va_u_loc, _extract_subspace(X_all_a[tr_m], Z_aux[tr_m]))
                        for tr_m, tr_u_loc, va_u_loc in fold_u_slices
                    ]
                    for r in rank_grid:
                        for lp in lperp_grid:
                            for rat in ratio_grid:
                                if rat >= 1.0:
                                    continue
                                lpar = lp * rat
                                floss = []
                                for tr_u_loc, va_u_loc, U_f in fold_data:
                                    reg_m = _make_reg(U_f, r, lpar, lp)
                                    wt, bt, _ = _solve_anisotropic_logit(
                                        X_ua[tr_u_loc], y_u[tr_u_loc], w_u[tr_u_loc], reg_m
                                    )
                                    floss.append(_weighted_bce_loss(X_ua[va_u_loc] @ wt + bt, y_u[va_u_loc], w_u[va_u_loc]))
                                if floss:
                                    ml = float(np.mean(floss))
                                    if ml < best_loss and ml < iso_best - req_margin:
                                        best_loss = ml
                                        best_r, best_lpar, best_lperp = r, lpar, lp

        U_full = _extract_subspace(X_all_a, Z_aux)
        reg_final = _make_reg(U_full, best_r, best_lpar, best_lperp)
        w_act, b_val, gnorm = _solve_anisotropic_logit(X_ua, y_u, w_u, reg_final)
        self.w_pass = self._pack_full_w(w_act)
        self.b_pass = b_val
        self._subspace_U = U_full
        self._selected_hparams = {"rank_r": int(best_r), "lam_par": float(best_lpar), "lam_perp": float(best_lperp)}

        sub_cos = 0.0
        if U_full.shape[1] > 0 and float(np.linalg.norm(w_act)) > 1e-12:
            r_diag = min(max(best_r, 1), U_full.shape[1]) if best_r > 0 else U_full.shape[1]
            Ur = U_full[:, :r_diag]
            proj = Ur @ (Ur.T @ w_act)
            sub_cos = float(np.linalg.norm(proj) / max(float(np.linalg.norm(w_act)), 1e-12))

        return {
            "selected_hparams": dict(self._selected_hparams),
            "opt_grad_norm": float(gnorm),
            "effective_nuclear_rank": float(min(best_r, U_full.shape[1]) if best_r > 0 else 0.0),
            "subspace_alignment_cos": float(sub_cos),
            "n_active_aux_heads": int(Z_aux.shape[1]),
            "active_aux_ids": active_aux_ids,
            "pk_used_refuted_hist": [int(np.sum(pk_used[is_refuted] == k)) for k in range(self.n_proof_kinds)],
        }

    def fit_archive(
        self,
        X: np.ndarray,
        y_pass: np.ndarray,
        sample_weight: np.ndarray,
        is_refuted: np.ndarray,
        proof_kind_idx: np.ndarray,
        family_ids: Optional[Sequence[Any]] = None,
        *,
        y_reg: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Fit offline archive and return full mathematical & structural diagnostics."""
        X_arr = np.asarray(X, dtype=np.float64)
        ref = np.asarray(is_refuted, dtype=bool)
        w_arr = np.asarray(sample_weight, dtype=np.float64)
        pk_arr = np.asarray(proof_kind_idx, dtype=np.int64)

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
        elif self.arm == "C4a_TCAL_Nuclear_C0":
            info = self._fit_nuclear_mtl(X_arr, y_u, w_u, ref, pk_arr, family_ids, binary_only=False, shuffle_seed=None)
        elif self.arm == "C4b_PCST_Subspace_C0":
            info = self._fit_pcst_subspace(X_arr, y_u, w_u, ref, pk_arr, family_ids, shuffle_seed=None)
        elif self.arm == "C5a_ShuffledProof_Nuclear_C0":
            info = self._fit_nuclear_mtl(
                X_arr, y_u, w_u, ref, pk_arr, family_ids, binary_only=False, shuffle_seed=self.seed + 104729
            )
        elif self.arm == "C5b_ShuffledProof_Subspace_C0":
            info = self._fit_pcst_subspace(
                X_arr, y_u, w_u, ref, pk_arr, family_ids, shuffle_seed=self.seed + 104729
            )
        else:
            raise ValueError(f"Unhandled arm: {self.arm}")

        # Verify direct main-head gradient & Fisher info on refuted rows
        if np.any(ref):
            g_ref, f_ref = self.compute_main_grad_and_fisher_on_rows(
                X_arr[ref], np.zeros(int(np.sum(ref)), dtype=np.float64), w_arr[ref], np.ones(int(np.sum(ref)), dtype=bool)
            )
            g_ref_norm = float(np.linalg.norm(g_ref))
            f_ref_norm = float(np.linalg.norm(f_ref))
        else:
            g_ref_norm = 0.0
            f_ref_norm = 0.0

        diag = {
            "arm": self.arm,
            "selected_hparams": info.get("selected_hparams", {}),
            "effective_nuclear_rank": float(info.get("effective_nuclear_rank", 0.0)),
            "subspace_alignment_cos": float(info.get("subspace_alignment_cos", 0.0)),
            "grad_main_on_refuted_norm": g_ref_norm,
            "fisher_refuted_norm": f_ref_norm,
            "n_unrefuted": int(X_u.shape[0]),
            "n_pos_unrefuted": int(np.sum(y_u > 0.5)),
            "n_refuted": int(np.sum(ref)),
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
                W, b, _ = _solve_nuclear_mtl_fista(
                    X_ua, self._y_u_buf, self._w_u_buf,
                    self._X_all_buf[:, self._active_cols], self._Z_aux_buf,
                    lam_star=ls, lam_2=l2, lam_aux=laux, max_iter=150, tol=2e-5,
                    init_W=self._W_mtl, init_b=self._b_mtl,
                    precomputed_Hall_max=self._cached_Hall_max,
                )
                self._W_mtl, self._b_mtl = W, b
                self.w_pass = self._pack_full_w(W[:, 0])
                self.b_pass = float(b[0])
        elif self.arm in ("C4b_PCST_Subspace_C0", "C5b_ShuffledProof_Subspace_C0"):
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
