"""Stage-3 100% Native `prog` Scoped Transfer Qualification Engine (Zero Artificial Gates).

Strict compliance with `6.2 Extra High` Pre-Code Lock Checklist (D-01..D-07, §6-§10):
  - Native Benchmark Invariant: Y_Stage3(s, a) == Y_native_prog(s, a) identically for EVERY
    state, batch, candidate, and probe (ZERO extra semantic admissibility gates!).
  - 100% real `PROG_CATALOG` (96 integer pipelines x 4 ops = 384 actions), real
    `prog_evaluate_gate`, real `_check_prog_io`, real `build_prog_screener()` (C0 sound).
  - 6 100% Native Regimes (T1..T6):
      * T1_NativeRelated         : Aligned native `prog` offline -> online stream (B=8)
      * T2_NativeContractPerturb : Pure-stage2 g_thr=9 offline -> effectful-stage2 g_thr=11 online
      * T3_IndependentNative     : Disjoint random catalog halves (source vs target), non-inferiority test
      * T4_NativeCompOOD         : Exact Step-1 R4_UnseenCompOOD zero-overlap compositional split
      * T5_NativeTightBudget     : Native R1_Aligned under tight verification budget B=4
      * T6_NativeLiveDrift       : Exact Step-1 R2 live mid-stream threshold shift g_thr 9 -> 11
  - 10 Matched Equal-Information Arms:
      1. Full_NormReg                 : UNMODIFIED Step-1 hardened C0 + continual ridge
      2. S_SignedPrior                : UNMODIFIED Step-1 strongest soft prog control
      3. S_SignedPrior_plus_C0        : Explicitly labeled S_SignedPrior + hard C0 screen
      4. Flex_ScopedTransfer_BALD_C0  : Strong multi-task 5-MLP ensemble + BALD + C0 (D-04!)
      5. A00_Ind_BALD                 : Independent Bayesian Scoped + in-step rank-1 + BALD + C0
      6. A01_Ind_Brier                : Independent Bayesian Scoped + in-step rank-1 + Local Brier + C0
      7. A10_Trans_BALD               : Adaptive Hierarchical Transfer (gamma_s) + BALD + C0
      8. A11_Local_Trans_LocalBrier   : Adaptive Hierarchical Transfer (gamma_s) + Local Brier + C0
      9. A11_Trans_CrossBrier         : Adaptive Hierarchical Transfer (gamma_s) + Cross-Task Brier + C0
     10. A11c_Trans_CrossBrier_Chal   : A11 + separate scheduled Challenge ablation (A-05!)
  - Complete 6-component wall-clock & process-CPU accounting + paired block-level statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

from .certified_refutation_screen import RefutationVerdict
from .certified_task_families import (
    EFFECT_PURE,
    EFFECT_READ,
    PROG_BY_ID,
    PROG_CATALOG,
    CertifiedAction,
    CertifiedGateResult,
    ProgContractBatch,
    ProgProbe,
    ProgWorld,
    generate_prog_world,
)
from .dir_a_continual_policy import (
    ContinualMLPPolicy,
    FamilyAdapter,
    NormalizedContinualPolicy,
    Step1HegelAgent,
    Step1LoggedTransition,
    _proof_kind_vec,
    collect_step1_offline_archive,
    verify_step1_archive_contract,
)

ALL_STAGE3_REGIMES: Tuple[str, ...] = (
    "T1_NativeRelated",
    "T2_NativeContractPerturb",
    "T3_IndependentNative",
    "T4_NativeCompOOD",
    "T5_NativeTightBudget",
    "T6_NativeLiveDrift",
)

ALL_STAGE3_ARMS: Tuple[str, ...] = (
    "Full_NormReg",
    "S_SignedPrior",
    "S_SignedPrior_plus_C0",
    "Flex_ScopedTransfer_BALD_C0",
    "A00_Ind_BALD",
    "A01_Ind_Brier",
    "A10_Trans_BALD",
    "A11_Local_Trans_LocalBrier",
    "A11_Trans_CrossBrier",
    "A11c_Trans_CrossBrier_Chal",
)


# ---------------------------------------------------------------------------
# 100% Native `prog` Regime Generator (ZERO Artificial Admissibility Gates!)
# ---------------------------------------------------------------------------

def _generate_native_prog_subset_world(
    seed: int,
    *,
    regime_label: str,
    pool_tids: Sequence[str],
    g_thr: int,
    is_offline_source: bool,
    n_groups: int = 4,
) -> ProgWorld:
    """Native ProgWorld generator using ONLY standard ProgContractBatch & PROG_BY_ID semantics."""
    rng = np.random.default_rng(seed)
    pool = list(pool_tids)
    batches: List[ProgContractBatch] = []
    probes: List[ProgProbe] = []
    step = 0

    def _pick(exclude: Optional[str] = None) -> str:
        cands = [x for x in pool if x != exclude]
        return str(cands[int(rng.integers(0, len(cands)))])

    for g in range(n_groups):
        grp = f"G{g}"
        base_tid = _pick()
        hi_tid = _pick(exclude=base_tid)
        for _ in range(16):
            if any(PROG_BY_ID[hi_tid].eval_int(x) != PROG_BY_ID[base_tid].eval_int(x) for x in (-16, -g_thr, g_thr, 16)):
                break
            hi_tid = _pick(exclude=base_tid)
        d0 = f"{grp}_mod0"
        base_eff = PROG_BY_ID[base_tid].effects
        hi_eff = PROG_BY_ID[hi_tid].effects

        lo_domain = list(range(-(g_thr - 1), g_thr))
        lo_perm = [int(x) for x in rng.permutation(lo_domain)]
        lo_xs, lo_h_xs, lo_probe_xs = sorted(lo_perm[:5]), sorted(lo_perm[5:9]), sorted(lo_perm[9:13])

        c_io_a = tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_xs)
        h_io_a = tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_h_xs)
        allow_a = frozenset(base_eff | (EFFECT_READ if rng.random() < 0.35 else EFFECT_PURE))
        batches.append(
            ProgContractBatch(
                obs_id=f"s{step}_{d0}_lo", step_index=step, domain_id=d0, ancestor_group=grp,
                contract_io=c_io_a, holdout_io=h_io_a, allowed_effects=allow_a,
                guard_threshold=g_thr, is_scarce=False, is_high_field_shift=False,
                contract_version=f"prog_gthr{g_thr}",
            )
        )
        step += 1

        hi_domain = list(range(-22, -g_thr + 1)) + list(range(g_thr, 23))
        hi_perm = [int(x) for x in rng.permutation(hi_domain)]
        hi_xs, hi_h_xs, hi_probe_xs = sorted(hi_perm[:6]), sorted(hi_perm[6:11]), sorted(hi_perm[11:17])

        c_io_b = tuple(
            [(x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_xs[:2]]
            + [(x, PROG_BY_ID[hi_tid].eval_int(x)) for x in hi_xs]
        )
        h_io_b = tuple(
            [(x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_h_xs[:2]]
            + [(x, PROG_BY_ID[hi_tid].eval_int(x)) for x in hi_h_xs]
        )
        allow_b = frozenset(base_eff | hi_eff)
        batches.append(
            ProgContractBatch(
                obs_id=f"s{step}_{d0}_hi", step_index=step, domain_id=d0, ancestor_group=grp,
                contract_io=c_io_b, holdout_io=h_io_b, allowed_effects=allow_b,
                guard_threshold=g_thr, is_scarce=False, is_high_field_shift=True,
                contract_version=f"prog_gthr{g_thr}",
            )
        )
        step += 1

        probes.append(ProgProbe(f"p_{d0}_lim", d0, tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in lo_probe_xs), allow_a, True))
        probes.append(ProgProbe(f"p_{d0}_hi", d0, tuple((x, PROG_BY_ID[hi_tid].eval_int(x)) for x in hi_probe_xs), allow_b, False))

        d1 = f"{grp}_mod1_scarce"
        sc_domain = list(range(-12, 0)) + list(range(1, 13))
        sc_perm = [int(x) for x in rng.permutation(sc_domain)]
        sc_xs, sc_h_xs, sc_probe_xs = sorted(sc_perm[:2]), sorted(sc_perm[2:7]), sorted(sc_perm[7:13])
        batches.append(
            ProgContractBatch(
                obs_id=f"s{step}_{d1}", step_index=step, domain_id=d1, ancestor_group=grp,
                contract_io=tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in sc_xs),
                holdout_io=tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in sc_h_xs),
                allowed_effects=allow_a, guard_threshold=g_thr, is_scarce=True, is_high_field_shift=False,
                contract_version=f"prog_gthr{g_thr}",
            )
        )
        step += 1
        probes.append(ProgProbe(f"p_{d1}", d1, tuple((x, PROG_BY_ID[base_tid].eval_int(x)) for x in sc_probe_xs), allow_a, False))

    return ProgWorld(
        world_id=f"prog_{regime_label}_{'off' if is_offline_source else 'on'}_s{seed}",
        regime=regime_label,
        seed=seed,
        batches=batches,
        probes=probes,
    )


def generate_stage3_native_prog_stream(
    block_seed: int,
    regime: str,
    *,
    n_off: int = 6,
    n_on: int = 6,
) -> Tuple[List[ProgWorld], List[ProgWorld], int]:
    """Generate strictly disjoint native offline & online ProgWorld streams + step budget B."""
    reg_idx = ALL_STAGE3_REGIMES.index(regime)
    base_seed = block_seed * 10000 + reg_idx * 100
    budget = 4 if regime == "T5_NativeTightBudget" else 8

    all_tids = [p.template_id for p in PROG_CATALOG]
    if regime in ("T1_NativeRelated", "T5_NativeTightBudget"):
        off_worlds = [generate_prog_world(base_seed + i, regime="R1_Aligned", is_offline_source=True) for i in range(n_off)]
        on_worlds = [generate_prog_world(base_seed + 50 + i, regime="R1_Aligned", is_offline_source=False) for i in range(n_on)]
    elif regime == "T2_NativeContractPerturb":
        # Source: pure stage2, g_thr=9; Target: effectful stage2, g_thr=11 (100% native contract perturbation!)
        off_worlds = [generate_prog_world(base_seed + i, regime="R2_ShiftAndPremiseInv", is_offline_source=True, shift_phase=False) for i in range(n_off)]
        on_worlds = [generate_prog_world(base_seed + 50 + i, regime="R2_ShiftAndPremiseInv", is_offline_source=False, shift_phase=True) for i in range(n_on)]
    elif regime == "T3_IndependentNative":
        # Disjoint random halves of PROG_CATALOG for source vs target (independent native generation!)
        split_rng = np.random.default_rng(base_seed + 999)
        perm = [all_tids[int(i)] for i in split_rng.permutation(len(all_tids))]
        src_pool, tgt_pool = perm[:48], perm[48:]
        off_worlds = [
            _generate_native_prog_subset_world(base_seed + i, regime_label=regime, pool_tids=src_pool, g_thr=9, is_offline_source=True)
            for i in range(n_off)
        ]
        on_worlds = [
            _generate_native_prog_subset_world(base_seed + 50 + i, regime_label=regime, pool_tids=tgt_pool, g_thr=9, is_offline_source=False)
            for i in range(n_on)
        ]
    elif regime == "T4_NativeCompOOD":
        off_worlds = [generate_prog_world(base_seed + i, regime="R4_UnseenCompOOD", is_offline_source=True) for i in range(n_off)]
        on_worlds = [generate_prog_world(base_seed + 50 + i, regime="R4_UnseenCompOOD", is_offline_source=False) for i in range(n_on)]
    elif regime == "T6_NativeLiveDrift":
        off_worlds = [generate_prog_world(base_seed + i, regime="R2_ShiftAndPremiseInv", is_offline_source=True, shift_phase=False) for i in range(n_off)]
        on_worlds = [
            generate_prog_world(base_seed + 50 + i, regime="R2_ShiftAndPremiseInv", is_offline_source=False, shift_phase=(i >= n_on // 2))
            for i in range(n_on)
        ]
    else:
        raise ValueError(f"Unknown Stage-3 regime: {regime}")

    return off_worlds, on_worlds, budget


# ---------------------------------------------------------------------------
# Adaptive Hierarchical Scoped Bayesian Linear Policy (DPDT v2 Native `prog`)
# ---------------------------------------------------------------------------

class BayesianScopedProgPolicy:
    """Adaptive Hierarchical Bayesian Linear-Gaussian Policy with exact Rank-1 in-step updates.

    Strict Equal-Information Parity with `S_SignedPrior_plus_C0`:
      - Identical augmented feature space (`base_features + proof_kind_vec`), identical signed prior
        `w0`, identical Step-1 sample target/weighting (`w_pos=3x, w_on=5x`), and identical
        effective normalized L2 ridge (`prior_l2=1e-2`) + bidirectional negative supervision from
        certified `C0` offline refutations (while still hard-screening `C0` at online test time).
      - Exact O(p^2) weighted Sherman-Morrison Rank-1 updates after EVERY in-step verification
        (algebraically identical to full-matrix solve to < 1e-10 under frozen step ridge).
      - Empirical-Bayes adaptive sharing gate `gamma_s in [0, 1]` isolates T2/T4/T6 shifts
        without corrupting source `mu_z`.
      - Unit-consistent (`y`-scale) Gaussian BALD & RMS Batched Brier Covariance (A-02, B-08)
        under a SINGLE shared `kappa_acq = 0.35` across all arms (zero per-arm tuning!).
    """

    def __init__(
        self,
        feat_dim: int,
        *,
        enable_transfer: bool,
        acq_mode: Literal["bald", "local_brier", "cross_brier"],
        obs_var: float = 0.20,
        prior_l2: float = 1e-2,
        kappa_acq: float = 0.35,
        prior_w0: Optional[np.ndarray] = None,
        enable_challenge: bool = False,
        flat_recompute_mode: bool = False,
    ) -> None:
        self.d = int(feat_dim)
        self.enable_transfer = bool(enable_transfer)
        self.acq_mode = acq_mode
        self.obs_var = float(obs_var)
        self.prior_l2 = float(prior_l2)
        self.kappa_acq = float(kappa_acq)
        self.prior_w0 = prior_w0.astype(np.float64).copy() if prior_w0 is not None else np.zeros(self.d, dtype=np.float64)
        self.enable_challenge = bool(enable_challenge)
        self.flat_recompute_mode = bool(flat_recompute_mode)

        # Shared source mechanism sufficient statistics (Z)
        self.A_off = np.zeros((self.d, self.d), dtype=np.float64)
        self.b_off = np.zeros(self.d, dtype=np.float64)
        self.sw_off: float = 0.0
        self.mu_z = self.prior_w0.copy()
        self.has_source = False
        self.source_usage_feats: List[np.ndarray] = []

        # Online deduplicated scope evidence (G0-5!)
        self._seen_eids: Set[str] = set()
        self.X_on: List[np.ndarray] = []
        self.y_on: List[float] = []
        self.A_on = np.zeros((self.d, self.d), dtype=np.float64)
        self.b_on = np.zeros(self.d, dtype=np.float64)
        self.sw_on: float = 0.0

        # Current cached posterior (Sigma_s, mu_s, sharing gate gamma_s, step-frozen ridge)
        self.gamma_s: float = 1.0 if enable_transfer else 0.0
        self._step_gamma: float = self.gamma_s
        self._step_lam: float = self.prior_l2
        self.Sigma_s = np.eye(self.d, dtype=np.float64) / max(1e-9, self.prior_l2)
        self.mu_s = self.prior_w0.copy()
        self._dirty: bool = True
        self.full_solves: int = 0
        self.rank1_updates: int = 0
        self.step_counter: int = 0

    @staticmethod
    def _step1_target_and_weight(passed: bool, obj_j: float, verify_calls: int, *, is_offline: bool) -> Tuple[float, float]:
        base_w = 1.0 if is_offline else 5.0
        if passed:
            qual = math.exp(-2.5 * min(float(obj_j), 2.0)) / (1.0 + 0.12 * int(verify_calls))
            return 0.65 + 0.35 * qual, base_w * 3.0
        return 0.0, base_w * 1.0

    def fit_source_archive(
        self,
        X_src: np.ndarray,
        y_src: np.ndarray,
        w_src: np.ndarray,
        *,
        usage_mask: Optional[np.ndarray] = None,
    ) -> None:
        if not self.enable_transfer or len(y_src) == 0:
            self.has_source = False
            self.gamma_s = 0.0
            self._dirty = True
            return
        self.A_off = (X_src * w_src[:, None]).T @ X_src
        self.b_off = X_src.T @ (w_src * y_src)
        self.sw_off = float(np.sum(w_src))
        lam_z = self.prior_l2 * max(1.0, self.sw_off)
        prec_z = self.A_off + lam_z * np.eye(self.d, dtype=np.float64)
        rhs_z = self.b_off + lam_z * self.prior_w0
        self.mu_z = np.linalg.solve(prec_z, rhs_z)
        self.has_source = True
        self.gamma_s = 1.0

        # Deterministic subsample of UNREFUTED source contexts for cross-task Brier usage pool
        if usage_mask is not None and bool(np.any(usage_mask)):
            X_use = X_src[usage_mask]
        else:
            X_use = X_src
        step = max(1, len(X_use) // 32)
        self.source_usage_feats = [X_use[i].copy() for i in range(0, len(X_use), step)][:32]
        self._dirty = True
        self._refresh_posterior()

    def _compute_adaptive_sharing_gate(self) -> float:
        """Empirical-Bayes sharing gate gamma_s in [0, 1] from online predictive fit of mu_z vs null."""
        if not self.enable_transfer or not self.has_source:
            return 0.0
        n_on = len(self.y_on)
        if n_on < 4:
            return 1.0
        X = np.asarray(self.X_on, dtype=np.float64)
        y = np.asarray(self.y_on, dtype=np.float64)
        err_z = float(np.mean((y - np.clip(X @ self.mu_z, 0.0, 1.0)) ** 2))
        err_0 = float(np.mean(y * y))  # exact H0 (local zero prior w=0) prediction MSE!
        ll_diff = 0.5 * min(40.0, float(n_on)) * (err_0 - err_z) / max(0.05, self.obs_var)
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 1.2 + ll_diff)))))

    def _solve_current_step_posterior(self) -> None:
        """Exact full-matrix posterior solve under step-frozen (gamma_s, lam)."""
        total_prec = self._step_gamma * self.A_off + self.A_on + self._step_lam * np.eye(self.d, dtype=np.float64)
        total_rhs = self._step_gamma * self.b_off + self.b_on + self._step_lam * self.prior_w0
        self.Sigma_s = np.linalg.inv(total_prec)
        self.mu_s = self.Sigma_s @ total_rhs
        self.full_solves += 1

    def _refresh_posterior(self) -> None:
        self.gamma_s = self._compute_adaptive_sharing_gate()
        self._step_gamma = self.gamma_s
        sw_tot = self._step_gamma * self.sw_off + self.sw_on
        self._step_lam = self.prior_l2 * max(1.0, sw_tot)
        self._solve_current_step_posterior()
        self._dirty = False

    def observe_online(
        self,
        evidence_id: str,
        feat: np.ndarray,
        passed: bool,
        obj_j: float,
        *,
        verify_calls: int = 1,
        in_step: bool = False,
    ) -> bool:
        """Observe one deduplicated online verification outcome (G0-5) with exact weighted O(p^2) Rank-1 update!"""
        if evidence_id in self._seen_eids:
            return False
        self._seen_eids.add(evidence_id)
        y, w = self._step1_target_and_weight(passed, obj_j, verify_calls, is_offline=False)
        self.X_on.append(feat)
        self.y_on.append(y)
        self.A_on += w * np.outer(feat, feat)
        self.b_on += (w * y) * feat
        self.sw_on += w

        if in_step and (not self._dirty):
            if self.flat_recompute_mode:
                # Reference full-solve under identical step-frozen (gamma, lam) for G0-8 exactness audit!
                self._solve_current_step_posterior()
            else:
                # Exact O(p^2) weighted Sherman-Morrison Rank-1 posterior covariance & mean update!
                Sf = self.Sigma_s @ feat
                denom = (1.0 / w) + float(feat @ Sf)
                self.Sigma_s = self.Sigma_s - np.outer(Sf, Sf) / denom
                err = y - float(feat @ self.mu_s)
                self.mu_s = self.mu_s + (Sf / denom) * err
                self.rank1_updates += 1
        else:
            self._dirty = True
        return True

    def notify_drift_reset_gate(self) -> None:
        """On live contract drift (T6), force immediate re-evaluation of sharing gate gamma_s."""
        self._dirty = True

    def score_candidates_batch(
        self,
        feats: np.ndarray,  # shape (N_cand, d)
        *,
        force_challenge: bool = False,
    ) -> np.ndarray:
        """Score unrefuted candidates using calibrated posterior mean + unit-consistent BALD / RMS-Brier (A-02, B-08)."""
        if self._dirty:
            self._refresh_posterior()

        N = feats.shape[0]
        if N == 0:
            return np.zeros(0, dtype=np.float64)

        means = feats @ self.mu_s  # shape (N,)
        S_feats = feats @ self.Sigma_s  # shape (N, d)
        vars_a = np.maximum(0.0, np.sum(S_feats * feats, axis=1))  # diag(F Sigma F^T)

        if force_challenge and self.enable_challenge:
            return vars_a

        if self.acq_mode == "bald":
            # Strictly monotone y-unit transform of Gaussian BALD: sqrt(obs_var * log(1 + var_a / obs_var))
            acq = np.sqrt(self.obs_var * np.log1p(vars_a / self.obs_var))
            return means + self.kappa_acq * acq

        # Closed-form Batched RMS-Brier Covariance (y-unit dimensional homogeneity with `means`!):
        # RMS-Brier_U(a) = sqrt( mean_{u in U} Cov(f_u, f_a)^2 / (obs_var + var_a) )
        cov_loc = feats @ S_feats.T  # shape (N_use_loc, N_cand)
        brier_loc = np.sqrt(np.mean(cov_loc * cov_loc, axis=0) / (self.obs_var + vars_a))

        if self.acq_mode == "cross_brier" and self.source_usage_feats:
            U_src = np.asarray(self.source_usage_feats, dtype=np.float64)
            cov_src = U_src @ S_feats.T  # shape (N_src_use, N_cand)
            brier_src = np.sqrt(np.mean(cov_src * cov_src, axis=0) / (self.obs_var + vars_a))
            # Gate cross-scope usage weight by posterior sharing probability P(M_s = 1 | D) = gamma_s
            w_src = 0.5 * self._step_gamma
            acq = (1.0 - w_src) * brier_loc + w_src * brier_src
        else:
            acq = brier_loc

        return means + self.kappa_acq * acq


# ---------------------------------------------------------------------------
# Strong Multi-Task Flexible Baseline: Flex_ScopedTransfer_BALD_C0 (D-04!)
# ---------------------------------------------------------------------------

class FlexScopedTransferEnsemblePolicy:
    """5-member calibrated interaction MLP ensemble trained jointly on source + online evidence + BALD."""

    def __init__(self, feat_dim: int, *, n_members: int = 5, seed: int = 0, kappa_bald: float = 0.35) -> None:
        self.members = [
            ContinualMLPPolicy(feat_dim=feat_dim, hidden_dim=20, norm_l2=1e-2, seed=seed + 31 * m)
            for m in range(n_members)
        ]
        self.kappa_bald = float(kappa_bald)

    def add(self, feat: np.ndarray, passed: bool, obj_j: float, verify_calls: int, *, is_offline: bool) -> None:
        for m in self.members:
            m.add(feat, passed, obj_j, verify_calls, is_offline=is_offline)

    def refit(self) -> None:
        for m in self.members:
            m.refit()

    def score_batch(self, feats: np.ndarray) -> np.ndarray:
        self.refit()
        preds = np.stack([[m.score(feats[i]) for i in range(feats.shape[0])] for m in self.members], axis=0)
        mean_p = np.mean(preds, axis=0)
        std_p = np.std(preds, axis=0)
        return mean_p + self.kappa_bald * std_p


# ---------------------------------------------------------------------------
# Unified Stage-3 Agent Runner (100% Native `prog` Evaluator & Cost Ledger!)
# ---------------------------------------------------------------------------

class Stage3ProgAgent:
    """Runs any of the 10 Stage-3 arms on identical native ProgWorld streams with 100% C_total metering."""

    def __init__(self, adapter: FamilyAdapter, arm: str, *, seed: int = 0, flat_recompute_mode: bool = False) -> None:
        if arm not in ALL_STAGE3_ARMS:
            raise ValueError(f"Unknown Stage-3 arm: {arm}")
        self.adapter = adapter
        self.arm = arm
        self.seed = int(seed)
        self.flat_recompute_mode = bool(flat_recompute_mode)

        # Unmodified Step-1 legacy arms delegate directly to Step1HegelAgent!
        self._legacy_agent: Optional[Step1HegelAgent] = None
        if arm in ("Full_NormReg", "S_SignedPrior"):
            self._legacy_agent = Step1HegelAgent(adapter, arm, explore_seed=seed)
            self.screener = self._legacy_agent.screener
        else:
            self.screener = adapter.build_screener()

        self._s_signed_c0_policy: Optional[NormalizedContinualPolicy] = None
        self._flex_ens: Optional[FlexScopedTransferEnsemblePolicy] = None
        self._dpdt_pol: Optional[BayesianScopedProgPolicy] = None

        base_d = adapter.base_feat_dim
        pv_d = adapter.proof_vec_dim
        if arm == "S_SignedPrior_plus_C0":
            w0 = np.zeros(base_d + pv_d, dtype=np.float64)
            w0[-1] = -2.0
            self._s_signed_c0_policy = NormalizedContinualPolicy(feat_dim=base_d + pv_d, norm_l2=1e-2, prior_w0=w0)
        elif arm == "Flex_ScopedTransfer_BALD_C0":
            self._flex_ens = FlexScopedTransferEnsemblePolicy(feat_dim=base_d, n_members=5, seed=seed)
        elif arm in (
            "A00_Ind_BALD",
            "A01_Ind_Brier",
            "A10_Trans_BALD",
            "A11_Local_Trans_LocalBrier",
            "A11_Trans_CrossBrier",
            "A11c_Trans_CrossBrier_Chal",
        ):
            enable_transfer = arm.startswith("A1")
            acq_mode: Literal["bald", "local_brier", "cross_brier"] = (
                "bald" if "BALD" in arm else ("cross_brier" if "CrossBrier" in arm else "local_brier")
            )
            w0 = np.zeros(base_d + pv_d, dtype=np.float64)
            w0[-1] = -2.0  # exact equal-information signed prior parity with S_SignedPrior_plus_C0
            self._dpdt_pol = BayesianScopedProgPolicy(
                feat_dim=base_d + pv_d,
                enable_transfer=enable_transfer,
                acq_mode=acq_mode,
                prior_w0=w0,
                enable_challenge=(arm == "A11c_Trans_CrossBrier_Chal"),
                flat_recompute_mode=flat_recompute_mode,
            )

        # 6-component wall-clock cost ledger
        self.archive_ingest_ms: float = 0.0
        self.online_wall_ms: float = 0.0
        self.rank_train_ms: float = 0.0
        self.verif_ms: float = 0.0
        self.retention_audit_ms: float = 0.0
        self.soundness_conflicts: int = 0
        self._last_contract_ver: Optional[str] = None
        self._global_step_idx: int = 0

    def ingest_offline_logs(self, logs: List[Step1LoggedTransition], *, archive_screen_ms: float = 0.0) -> None:
        if self._legacy_agent is not None:
            self._legacy_agent.ingest_offline_logs(logs, archive_screen_ms=archive_screen_ms)
            self.archive_ingest_ms = self._legacy_agent.archive_ingest_ms
            return

        t0 = time.perf_counter()
        self.archive_ingest_ms += archive_screen_ms
        if self._s_signed_c0_policy is not None:
            for tr in logs:
                pv = _proof_kind_vec("prog", tr.verdict)
                feat = np.concatenate([self.adapter.base_features(tr.ctx, tr.action), pv])
                self._s_signed_c0_policy.add(feat, tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)
            self._s_signed_c0_policy.refit()
        elif self._flex_ens is not None:
            for tr in logs:
                if tr.verdict.is_refuted:
                    continue
                self._flex_ens.add(
                    self.adapter.base_features(tr.ctx, tr.action),
                    tr.gate_passed,
                    tr.objective_j,
                    tr.verify_calls,
                    is_offline=True,
                )
            self._flex_ens.refit()
        elif self._dpdt_pol is not None and self._dpdt_pol.enable_transfer:
            xs, ys, ws, umask = [], [], [], []
            for tr in logs:
                pv = _proof_kind_vec("prog", tr.verdict)
                xs.append(np.concatenate([self.adapter.base_features(tr.ctx, tr.action), pv]))
                y_val, w_val = BayesianScopedProgPolicy._step1_target_and_weight(
                    tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True
                )
                ys.append(y_val)
                ws.append(w_val)
                umask.append(not tr.verdict.is_refuted)
            if xs:
                self._dpdt_pol.fit_source_archive(
                    np.asarray(xs, dtype=np.float64),
                    np.asarray(ys, dtype=np.float64),
                    np.asarray(ws, dtype=np.float64),
                    usage_mask=np.asarray(umask, dtype=bool),
                )
        self.archive_ingest_ms += (time.perf_counter() - t0) * 1e3

    def run_world(self, world: ProgWorld, *, budget_per_step: int = 8) -> Dict[str, Any]:
        if self._legacy_agent is not None:
            res, _ = self._legacy_agent.run_world(world, budget_per_step=budget_per_step)
            self.online_wall_ms = self._legacy_agent.online_wall_ms
            self.rank_train_ms = self._legacy_agent.rank_train_ms
            self.verif_ms = self._legacy_agent.verif_ms
            self.retention_audit_ms = self._legacy_agent.retention_audit_ms
            self.soundness_conflicts = self._legacy_agent.soundness_conflicts
            return {
                "hp": res["heldout_pass_rate"],
                "lp": res["limiting_pass_rate"],
                "cand_evals": res["total_cand_evals"],
                "verif_calls": res["total_verif_calls"],
                "retention_violations": res["retention_violations"],
            }

        t_world0 = time.perf_counter()
        state = self.adapter.new_state()
        cand_evals = cand_verif = inc_verif = step_ret_viol = 0
        tot_elig = tot_def = tot_skip = 0

        for batch in world.batches:
            self._global_step_idx += 1
            if self._last_contract_ver is not None and batch.contract_version != self._last_contract_ver:
                if self._dpdt_pol is not None:
                    self._dpdt_pol.notify_drift_reset_gate()
            self._last_contract_ver = batch.contract_version

            tv0 = time.perf_counter()
            had_ex, reused = self.adapter.check_reuse_and_append(state, batch)
            self.verif_ms += (time.perf_counter() - tv0) * 1e3
            if had_ex:
                inc_verif += 1
            if reused:
                ta0 = time.perf_counter()
                step_ret_viol += self.adapter.audit_retention(state)
                self.retention_audit_ms += (time.perf_counter() - ta0) * 1e3
                continue

            ctx = self.adapter.extract_ctx(state, batch)
            elig = [a for a in self.adapter.all_actions if self.adapter.is_eligible(state, batch, a)]
            tot_elig += len(elig)
            if not elig:
                continue

            # C0 Proof-Preservation Firewall: hard screening via real build_prog_screener()
            batch_v = self.screener.screen_candidates(
                state, batch, elig, digest_fn=lambda a: a.digest, contract_version=batch.contract_version
            )
            unref = [c for c in elig if not batch_v[c].is_refuted]
            ref_count = len(elig) - len(unref)
            tot_def += ref_count
            tot_skip += ref_count
            if not unref:
                continue

            tr0 = time.perf_counter()
            base_mat = np.asarray([self.adapter.base_features(ctx, c) for c in unref], dtype=np.float64)
            ck_keys = [self.adapter.complexity_key(c) for c in unref]
            self.rank_train_ms += (time.perf_counter() - tr0) * 1e3

            best_res: Optional[CertifiedGateResult] = None
            obs: List[Tuple[int, CertifiedGateResult]] = []
            tried_idxs: Set[int] = set()

            if self._dpdt_pol is not None:
                # Augmented features matching S_SignedPrior_plus_C0 (base + proof_kind_vec)
                tr_aug = time.perf_counter()
                aug_mat = np.asarray(
                    [np.concatenate([base_mat[i], _proof_kind_vec("prog", batch_v[unref[i]])]) for i in range(len(unref))],
                    dtype=np.float64,
                )
                self.rank_train_ms += (time.perf_counter() - tr_aug) * 1e3

                # Live sequential in-step selection with exact weighted O(p^2) Rank-1 posterior updates!
                for trial_i in range(min(budget_per_step, len(unref))):
                    tr_i = time.perf_counter()
                    rem_idxs = [i for i in range(len(unref)) if i not in tried_idxs]
                    rem_mat = aug_mat[rem_idxs]
                    do_chal = (
                        self._dpdt_pol.enable_challenge
                        and trial_i == 0
                        and (self._global_step_idx % 5 == 0)
                    )
                    sc_rem = self._dpdt_pol.score_candidates_batch(rem_mat, force_challenge=do_chal)
                    # Deterministic tie-breaking by complexity_key
                    best_pos = max(
                        range(len(rem_idxs)),
                        key=lambda k: (float(sc_rem[k]), -ck_keys[rem_idxs[k]][0], -ck_keys[rem_idxs[k]][1]),
                    )
                    chosen_idx = rem_idxs[best_pos]
                    cand = unref[chosen_idx]
                    self.rank_train_ms += (time.perf_counter() - tr_i) * 1e3

                    tried_idxs.add(chosen_idx)
                    tv1 = time.perf_counter()
                    res = self.adapter.evaluate_gate(state, batch, cand)
                    self.verif_ms += (time.perf_counter() - tv1) * 1e3
                    cand_evals += 1
                    cand_verif += res.verify_calls
                    obs.append((chosen_idx, res))

                    # Live in-step Rank-1 update so next trial pivots immediately away from failed patterns!
                    tr_u = time.perf_counter()
                    eid = f"{world.world_id}|{batch.obs_id}|{cand.action_key}|{trial_i}"
                    self._dpdt_pol.observe_online(
                        eid,
                        aug_mat[chosen_idx],
                        res.gate_passed,
                        res.objective_j,
                        verify_calls=res.verify_calls,
                        in_step=True,
                    )
                    self.rank_train_ms += (time.perf_counter() - tr_u) * 1e3

                    if res.gate_passed:
                        if best_res is None or res.objective_j < best_res.objective_j:
                            best_res = res
                        if (trial_i + 1) >= 3 and self.adapter.early_stop_pass(best_res, batch):
                            break
                # End-of-step adaptive sharing gate & normalized ridge refresh
                tr_end = time.perf_counter()
                self._dpdt_pol._dirty = True
                self.rank_train_ms += (time.perf_counter() - tr_end) * 1e3
            else:
                # Static-schedule ranking for S_SignedPrior_plus_C0 and Flex_ScopedTransfer_BALD_C0
                tr_r = time.perf_counter()
                if self._s_signed_c0_policy is not None:
                    scores = np.asarray(
                        [
                            self._s_signed_c0_policy.score(
                                np.concatenate([base_mat[i], _proof_kind_vec("prog", batch_v[unref[i]])])
                            )
                            for i in range(len(unref))
                        ],
                        dtype=np.float64,
                    )
                else:
                    assert self._flex_ens is not None
                    scores = self._flex_ens.score_batch(base_mat)
                order = sorted(
                    range(len(unref)),
                    key=lambda i: (float(scores[i]), -ck_keys[i][0], -ck_keys[i][1]),
                    reverse=True,
                )
                self.rank_train_ms += (time.perf_counter() - tr_r) * 1e3

                for trial_i, chosen_idx in enumerate(order[:budget_per_step]):
                    cand = unref[chosen_idx]
                    tv1 = time.perf_counter()
                    res = self.adapter.evaluate_gate(state, batch, cand)
                    self.verif_ms += (time.perf_counter() - tv1) * 1e3
                    cand_evals += 1
                    cand_verif += res.verify_calls
                    obs.append((chosen_idx, res))
                    if res.gate_passed:
                        if best_res is None or res.objective_j < best_res.objective_j:
                            best_res = res
                        if (trial_i + 1) >= 3 and self.adapter.early_stop_pass(best_res, batch):
                            break

                tr_u = time.perf_counter()
                for chosen_idx, res in obs:
                    if self._s_signed_c0_policy is not None:
                        feat_aug = np.concatenate([base_mat[chosen_idx], _proof_kind_vec("prog", batch_v[unref[chosen_idx]])])
                        self._s_signed_c0_policy.add(feat_aug, res.gate_passed, res.objective_j, res.verify_calls, is_offline=False)
                    elif self._flex_ens is not None:
                        self._flex_ens.add(base_mat[chosen_idx], res.gate_passed, res.objective_j, res.verify_calls, is_offline=False)
                if self._s_signed_c0_policy is not None:
                    self._s_signed_c0_policy.refit()
                elif self._flex_ens is not None:
                    self._flex_ens.refit()
                self.rank_train_ms += (time.perf_counter() - tr_u) * 1e3

            if best_res is not None and best_res.proposed_state is not None:
                state = best_res.proposed_state
            ta1 = time.perf_counter()
            step_ret_viol += self.adapter.audit_retention(state)
            self.retention_audit_ms += (time.perf_counter() - ta1) * 1e3

        ta_end = time.perf_counter()
        final_ret_viol = self.adapter.audit_retention(state)
        self.retention_audit_ms += (time.perf_counter() - ta_end) * 1e3
        self.online_wall_ms += (time.perf_counter() - t_world0) * 1e3
        hp, lp = self.adapter.evaluate_probes(state, world)
        return {
            "hp": hp,
            "lp": lp,
            "cand_evals": cand_evals,
            "verif_calls": cand_verif + inc_verif,
            "retention_violations": step_ret_viol + final_ret_viol,
            "tot_elig": tot_elig,
            "tot_def": tot_def,
            "tot_skip": tot_skip,
        }


def run_stage3_single_block(
    block_seed: int,
    *,
    regimes: Sequence[str] = ALL_STAGE3_REGIMES,
    arms: Sequence[str] = ALL_STAGE3_ARMS,
    n_off: int = 6,
    n_on: int = 6,
) -> Dict[str, Any]:
    """Run one complete independent Stage-3 seed-block across all regimes and arms."""
    adapter = FamilyAdapter("prog")
    block_out: Dict[str, Any] = {
        "block_seed": block_seed,
        "regimes": {},
        "soundness_conflicts": 0,
        "retention_violations": 0,
    }

    for regime in regimes:
        off_worlds, on_worlds, budget = generate_stage3_native_prog_stream(
            block_seed, regime, n_off=n_off, n_on=n_on
        )
        # Verify strict offline/online world & batch digest disjointness!
        off_w_digs = {adapter.world_observation_digest(w) for w in off_worlds}
        on_w_digs = {adapter.world_observation_digest(w) for w in on_worlds}
        assert off_w_digs.isdisjoint(on_w_digs), f"World digest overlap in {regime} seed={block_seed}"

        off_stats: Dict[str, Any] = {}
        logs = collect_step1_offline_archive(
            adapter, off_worlds, budget_per_step=36, corrupt_mode="none", seed=block_seed * 131 + ALL_STAGE3_REGIMES.index(regime), stats_out=off_stats
        )
        verify_step1_archive_contract(adapter, logs)
        arch_screen_ms = float(off_stats.get("archive_screen_ms", 0.0))

        reg_arms: Dict[str, Any] = {}
        for arm in arms:
            ag = Stage3ProgAgent(adapter, arm, seed=block_seed * 97 + ALL_STAGE3_ARMS.index(arm))
            ag.ingest_offline_logs(logs, archive_screen_ms=arch_screen_ms)
            hps, lps, vcalls, ret_v = [], [], [], 0
            for w in on_worlds:
                wr = ag.run_world(w, budget_per_step=budget)
                hps.append(wr["hp"])
                lps.append(wr["lp"])
                vcalls.append(wr["verif_calls"])
                ret_v += wr["retention_violations"]

            total_wall_ms = ag.archive_ingest_ms + ag.online_wall_ms
            cert_check_ms = (ag.screener.costs.cert_cpu_us + ag.screener.costs.proof_check_cpu_us) / 1e3
            reg_arms[arm] = {
                "mean_hp": float(np.mean(hps)),
                "mean_lp": float(np.mean(lps)),
                "sum_verif_calls": int(sum(vcalls)),
                "total_wall_ms": float(total_wall_ms),
                "archive_ingest_ms": float(ag.archive_ingest_ms),
                "cert_check_ms": float(cert_check_ms),
                "rank_train_ms": float(ag.rank_train_ms),
                "verif_ms": float(ag.verif_ms),
                "retention_audit_ms": float(ag.retention_audit_ms),
                "soundness_conflicts": int(ag.soundness_conflicts),
                "retention_violations": int(ret_v),
                "cver_invalidations": int(ag.screener.costs.contract_version_invalidations),
                "final_gamma_s": (round(ag._dpdt_pol.gamma_s, 4) if ag._dpdt_pol is not None else None),
            }
            block_out["soundness_conflicts"] += int(ag.soundness_conflicts)
            block_out["retention_violations"] += int(ret_v)

        block_out["regimes"][regime] = reg_arms
    return block_out
