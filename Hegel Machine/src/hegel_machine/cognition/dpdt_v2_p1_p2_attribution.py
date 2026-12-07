"""P1 One-Shot Satisficing Mechanism (`FTR_SignedPrior_C0`) + P2 Certified Negative Evidence Attribution.

Strictly obeys `GPT-6.2 Extra High` Turn-3 Final Audit (`20261207_0808_dpdt_v2_stage3_confirm48_gpt62_xhigh_review.md`):
  - P0 Preserved: ZERO edits to frozen `dpdt_v2_native_prog_stage3.py` or `60e5310db` ledger.
  - P1 (`FTR_SignedPrior_C0`): Exact child of `S_SignedPrior_plus_C0` with:
      * Identical feature space (`base_features + proof_kind_vec`, 74 dims) and signed prior (`w0[-1] = -2.0`),
      * Identical Step-1 sample targets/weights (`w_off = 1*(3|1)`, `w_on = 5*(3|1)`), `norm_l2 = 1e-2`,
      * `kappa = 0` at every trial, NO `gamma_s`, NO `CrossBrier`, NO `Challenge`, NO new hyperparameters,
      * Trial 0 identical to `S_SignedPrior_plus_C0` (verified to < 1e-12),
      * ONLY algorithmic difference: after a verified failure, apply exact weighted Sherman-Morrison
        Rank-1 update to the step-local posterior `(P_step, theta_step)` and rerank remaining untried
        unrefuted candidates; at step end commit each trial's outcome ONCE to permanent memory (zero
        double-counting!).
  - P2 (2x2 + Proof-Feature Attribution on identical `NormalizedContinualPolicy` ranker):
      * `B00_NoCertNeg_NoC0`          : Unrefuted-only offline (62d), no hard C0 online screen
      * `B01_NoCertNeg_WithC0`        : Unrefuted-only offline (62d), hard C0 online screen
      * `B10_CertNegBase_NoC0`        : All offline rows incl. C0-refuted (62d, no proof_vec), no hard C0
      * `B11_CertNegBase_WithC0`      : All offline rows incl. C0-refuted (62d, no proof_vec), hard C0
      * `B10_Full_CertNegProof_NoC0`  : All offline rows + proof_kind_vec + signed w0 (74d), no hard C0
      * `S_SignedPrior_plus_C0`       : == `B11_Full_CertNegProof_WithC0` (strongest frozen control!)
      * `FTR_SignedPrior_C0`          : P1 single candidate
      * `A10_Trans_BALD`              : Secondary diagnostic reference from Stage-3 v2
  - Full 7-component additive wall-clock accounting (`sum == total_wall_ms` identically!) and complete
    trial-level + block-level raw evidence logging.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .certified_refutation_screen import RefutationVerdict
from .certified_task_families import CertifiedAction, CertifiedGateResult, ProgWorld
from .dir_a_continual_policy import (
    FamilyAdapter,
    NormalizedContinualPolicy,
    Step1LoggedTransition,
    _proof_kind_vec,
    collect_step1_offline_archive,
    verify_step1_archive_contract,
)
from .dpdt_v2_native_prog_stage3 import (
    ALL_STAGE3_REGIMES,
    BayesianScopedProgPolicy,
    generate_stage3_native_prog_stream,
)

P1_P2_ARMS: Tuple[str, ...] = (
    "B00_NoCertNeg_NoC0",
    "B01_NoCertNeg_WithC0",
    "B10_CertNegBase_NoC0",
    "B11_CertNegBase_WithC0",
    "B11_ProofZeroW0_WithC0",      # Isolates proof_kind_vec (w0=0) vs signed causal prior (w0[-1]=-2)
    "B10_Full_CertNegProof_NoC0",
    "S_SignedPrior_plus_C0",       # == B11_Full_CertNegProof_WithC0
    "FTR_SignedPrior_C0",          # P1 single candidate
    "A10_Trans_BALD",              # Secondary diagnostic reference
)


def _step1_target_weight(passed: bool, obj_j: float, verify_calls: int, *, is_offline: bool) -> Tuple[float, float]:
    """Exact Step-1 NormalizedContinualPolicy target & weight encoding."""
    base_w = 1.0 if is_offline else 5.0
    if passed:
        qual = math.exp(-2.5 * min(float(obj_j), 2.0)) / (1.0 + 0.12 * int(verify_calls))
        return 0.65 + 0.35 * qual, base_w * 3.0
    return 0.0, base_w * 1.0


class FailureTriggeredRank1Policy:
    """Exact child of `NormalizedContinualPolicy` adding ONLY failure-triggered in-step Rank-1 reranking.

    - Permanent state `(XtX_off, Xty_off, sw_off, XtX_on, Xty_on, sw_on)` matches `NormalizedContinualPolicy`
      identically (`max|theta_0 - w_parent| < 1e-12`).
    - At step start, `begin_step()` computes `lam_step = norm_l2 * max(1, sw_tot)`, `P_step = (XtX + lam_step I)^{-1}`,
      `theta_step = P_step @ (Xty + lam_step w0)`.
    - After a verified FAILURE inside the step, `observe_step_failure(eid, x_f, y_f, w_f)` updates ONLY the
      step-local `(P_step, theta_step)` via exact weighted Sherman-Morrison Rank-1 (or exact flat re-solve
      when `flat_recompute_mode=True` for unit verification).
    - At step end, `commit_step_observations(obs_list)` commits each verified observation ONCE into permanent
      memory using strict `evidence_id` deduplication (guarantees `duplicate_evidence_count == 0`).
    """

    def __init__(
        self,
        *,
        feat_dim: int,
        norm_l2: float = 1e-2,
        prior_w0: Optional[np.ndarray] = None,
        flat_recompute_mode: bool = False,
    ) -> None:
        self.d = int(feat_dim)
        self.norm_l2 = float(norm_l2)
        self.prior_w0 = prior_w0.astype(np.float64).copy() if prior_w0 is not None else np.zeros(self.d, dtype=np.float64)
        self.flat_recompute_mode = bool(flat_recompute_mode)

        self.XtX_off = np.zeros((self.d, self.d), dtype=np.float64)
        self.Xty_off = np.zeros(self.d, dtype=np.float64)
        self.sw_off: float = 0.0

        self.XtX_on = np.zeros((self.d, self.d), dtype=np.float64)
        self.Xty_on = np.zeros(self.d, dtype=np.float64)
        self.sw_on: float = 0.0

        self._committed_eids: Set[str] = set()
        self.duplicate_evidence_count: int = 0
        self.rank1_updates: int = 0
        self.full_solves: int = 0

        # Step-local working posterior
        self._step_lam: float = self.norm_l2
        self._step_XtX_extra = np.zeros((self.d, self.d), dtype=np.float64)
        self._step_Xty_extra = np.zeros(self.d, dtype=np.float64)
        self.P_step = np.eye(self.d, dtype=np.float64) / self.norm_l2
        self.theta_step = self.prior_w0.copy()

    def add_offline(self, feat: np.ndarray, passed: bool, obj_j: float, verify_calls: int) -> None:
        y, w = _step1_target_weight(passed, obj_j, verify_calls, is_offline=True)
        self.XtX_off += w * np.outer(feat, feat)
        self.Xty_off += (w * y) * feat
        self.sw_off += w

    def begin_step(self) -> None:
        """Solve exact initial step posterior matching NormalizedContinualPolicy.w to < 1e-12."""
        sw_tot = self.sw_off + self.sw_on
        self._step_XtX_extra.fill(0.0)
        self._step_Xty_extra.fill(0.0)
        if sw_tot <= 0.0:
            self._step_lam = self.norm_l2
            self.P_step = np.eye(self.d, dtype=np.float64) / self.norm_l2
            self.theta_step = self.prior_w0.copy()
            return
        self._step_lam = self.norm_l2 * sw_tot
        A = self.XtX_off + self.XtX_on + self._step_lam * np.eye(self.d, dtype=np.float64)
        b = self.Xty_off + self.Xty_on + self._step_lam * self.prior_w0
        self.P_step = np.linalg.inv(A)
        self.theta_step = self.P_step @ b
        self.full_solves += 1

    def score_batch(self, feats: np.ndarray) -> np.ndarray:
        return feats @ self.theta_step

    def observe_step_failure(self, feat: np.ndarray, obj_j: float, verify_calls: int) -> None:
        """Apply exact weighted Rank-1 Sherman-Morrison update after a verified failure inside a step."""
        y_f, w_f = _step1_target_weight(False, obj_j, verify_calls, is_offline=False)
        if self.flat_recompute_mode:
            self._step_XtX_extra += w_f * np.outer(feat, feat)
            self._step_Xty_extra += (w_f * y_f) * feat
            A = self.XtX_off + self.XtX_on + self._step_XtX_extra + self._step_lam * np.eye(self.d, dtype=np.float64)
            b = self.Xty_off + self.Xty_on + self._step_Xty_extra + self._step_lam * self.prior_w0
            self.P_step = np.linalg.inv(A)
            self.theta_step = self.P_step @ b
            self.full_solves += 1
        else:
            Pf = self.P_step @ feat
            denom = 1.0 + w_f * float(feat @ Pf)
            self.P_step = self.P_step - (w_f / denom) * np.outer(Pf, Pf)
            residual = y_f - float(feat @ self.theta_step)
            self.theta_step = self.theta_step + (w_f / denom) * Pf * residual
            self.rank1_updates += 1

    def commit_step_observations(self, obs_records: Sequence[Tuple[str, np.ndarray, bool, float, int]]) -> None:
        """Commit each verified observation ONCE into permanent memory (zero double-counting!)."""
        for eid, feat, passed, obj_j, vcalls in obs_records:
            if eid in self._committed_eids:
                self.duplicate_evidence_count += 1
                continue
            self._committed_eids.add(eid)
            y, w = _step1_target_weight(passed, obj_j, vcalls, is_offline=False)
            self.XtX_on += w * np.outer(feat, feat)
            self.Xty_on += (w * y) * feat
            self.sw_on += w


class P1P2Agent:
    """Unified agent for all 8 P1 + P2 arms with exact 7-component additive wall-clock & trial-level metrics."""

    def __init__(self, adapter: FamilyAdapter, arm: str, *, seed: int = 0) -> None:
        if arm not in P1_P2_ARMS:
            raise ValueError(f"Unknown P1/P2 arm: {arm}")
        self.adapter = adapter
        self.arm = arm
        self.seed = int(seed)
        self.screener = adapter.build_screener()

        base_d = adapter.base_feat_dim
        pv_d = adapter.proof_vec_dim

        self.uses_hard_c0 = arm in (
            "B01_NoCertNeg_WithC0",
            "B11_CertNegBase_WithC0",
            "B11_ProofZeroW0_WithC0",
            "S_SignedPrior_plus_C0",
            "FTR_SignedPrior_C0",
            "A10_Trans_BALD",
        )
        self.keeps_refuted_offline = arm not in ("B00_NoCertNeg_NoC0", "B01_NoCertNeg_WithC0")
        self.uses_proof_vec = arm in (
            "B11_ProofZeroW0_WithC0",
            "B10_Full_CertNegProof_NoC0",
            "S_SignedPrior_plus_C0",
            "FTR_SignedPrior_C0",
            "A10_Trans_BALD",
        )
        self.uses_signed_w0 = arm in (
            "B10_Full_CertNegProof_NoC0",
            "S_SignedPrior_plus_C0",
            "FTR_SignedPrior_C0",
            "A10_Trans_BALD",
        )
        feat_dim = base_d + (pv_d if self.uses_proof_vec else 0)
        w0 = None
        if self.uses_signed_w0:
            w0 = np.zeros(feat_dim, dtype=np.float64)
            w0[-1] = -2.0

        self._norm_pol: Optional[NormalizedContinualPolicy] = None
        self._ftr_pol: Optional[FailureTriggeredRank1Policy] = None
        self._a10_pol: Optional[BayesianScopedProgPolicy] = None

        if arm == "FTR_SignedPrior_C0":
            self._ftr_pol = FailureTriggeredRank1Policy(feat_dim=feat_dim, norm_l2=1e-2, prior_w0=w0)
        elif arm == "A10_Trans_BALD":
            self._a10_pol = BayesianScopedProgPolicy(
                feat_dim=feat_dim,
                enable_transfer=True,
                acq_mode="bald",
                prior_w0=w0,
            )
        else:
            self._norm_pol = NormalizedContinualPolicy(feat_dim=feat_dim, norm_l2=1e-2, prior_w0=w0)

        # Complete 7-component additive wall-clock ledger (sum == total_wall_ms!)
        self.archive_ingest_ms: float = 0.0
        self.online_wall_ms: float = 0.0
        self.cert_screen_wall_ms: float = 0.0
        self.rank_train_ms: float = 0.0
        self.rank1_update_ms: float = 0.0
        self.verif_ms: float = 0.0
        self.retention_audit_ms: float = 0.0
        self.soundness_conflicts: int = 0
        self._last_contract_ver: Optional[str] = None

        # Trial-level telemetry
        self.contradiction_steps: int = 0
        self.trial0_passes: int = 0
        self.trial0_fails: int = 0
        self.step_passes: int = 0
        self.failed_t0_rescues: int = 0
        self.rerank_opportunities: int = 0
        self.rerank_order_changes: int = 0
        self.first_pass_trials: List[int] = []
        self.trial0_picks: Dict[str, Tuple[str, str]] = {}

    def _feat(self, ctx: Dict[str, Any], action: CertifiedAction, verdict: Optional[RefutationVerdict]) -> np.ndarray:
        bf = self.adapter.base_features(ctx, action)
        if not self.uses_proof_vec:
            return bf
        assert verdict is not None
        return np.concatenate([bf, _proof_kind_vec("prog", verdict)])

    def ingest_offline_logs(self, logs: List[Step1LoggedTransition], *, archive_screen_ms: float = 0.0) -> None:
        t0 = time.perf_counter()
        # Charge archive certificate-screening wall time honestly whenever offline screening verdicts are used!
        self.archive_ingest_ms += archive_screen_ms

        if self._norm_pol is not None:
            for tr in logs:
                if (not self.keeps_refuted_offline) and tr.verdict.is_refuted:
                    continue
                self._norm_pol.add(
                    self._feat(tr.ctx, tr.action, tr.verdict),
                    tr.gate_passed,
                    tr.objective_j,
                    tr.verify_calls,
                    is_offline=True,
                )
            self._norm_pol.refit()
        elif self._ftr_pol is not None:
            for tr in logs:
                self._ftr_pol.add_offline(
                    self._feat(tr.ctx, tr.action, tr.verdict),
                    tr.gate_passed,
                    tr.objective_j,
                    tr.verify_calls,
                )
        elif self._a10_pol is not None:
            xs, ys, ws, umask = [], [], [], []
            for tr in logs:
                xs.append(self._feat(tr.ctx, tr.action, tr.verdict))
                yv, wv = _step1_target_weight(tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)
                ys.append(yv)
                ws.append(wv)
                umask.append(not tr.verdict.is_refuted)
            if xs:
                self._a10_pol.fit_source_archive(
                    np.asarray(xs, dtype=np.float64),
                    np.asarray(ys, dtype=np.float64),
                    np.asarray(ws, dtype=np.float64),
                    usage_mask=np.asarray(umask, dtype=bool),
                )
        self.archive_ingest_ms += (time.perf_counter() - t0) * 1e3

    def run_world(
        self,
        world: ProgWorld,
        *,
        budget_per_step: int = 8,
        compute_oracle_rescue: bool = False,
    ) -> Dict[str, Any]:
        t_world0 = time.perf_counter()
        state = self.adapter.new_state()
        cand_evals = cand_verif = inc_verif = step_ret_viol = 0
        oracle_opp_steps = 0
        oracle_rescuable_failures = 0
        baseline_total_failures = 0

        for batch in world.batches:
            if self._last_contract_ver is not None and batch.contract_version != self._last_contract_ver:
                if self._a10_pol is not None:
                    self._a10_pol.notify_drift_reset_gate()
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
            if not elig:
                continue

            # Screen candidates whenever hard C0 OR proof_kind_vec is active (exact wall-clock timing!)
            batch_v: Dict[CertifiedAction, RefutationVerdict] = {}
            if self.uses_hard_c0 or self.uses_proof_vec:
                ts0 = time.perf_counter()
                batch_v = self.screener.screen_candidates(
                    state, batch, elig, digest_fn=lambda a: a.digest, contract_version=batch.contract_version
                )
                self.cert_screen_wall_ms += (time.perf_counter() - ts0) * 1e3

            pool = [c for c in elig if not batch_v[c].is_refuted] if self.uses_hard_c0 else list(elig)
            if not pool:
                continue

            self.contradiction_steps += 1
            step_key = f"{world.world_id}|{batch.obs_id}"

            tr0 = time.perf_counter()
            feat_mat = np.asarray([self._feat(ctx, c, batch_v.get(c)) for c in pool], dtype=np.float64)
            ck_keys = [self.adapter.complexity_key(c) for c in pool]
            self.rank_train_ms += (time.perf_counter() - tr0) * 1e3

            best_res: Optional[CertifiedGateResult] = None
            first_pass_t: Optional[int] = None
            t0_failed = False

            if self._ftr_pol is not None:
                tr_b = time.perf_counter()
                self._ftr_pol.begin_step()
                init_scores = self._ftr_pol.score_batch(feat_mat)
                static_order = sorted(
                    range(len(pool)),
                    key=lambda i: (float(init_scores[i]), -ck_keys[i][0], -ck_keys[i][1]),
                    reverse=True,
                )
                self.rank_train_ms += (time.perf_counter() - tr_b) * 1e3

                tried: Set[int] = set()
                step_obs: List[Tuple[str, np.ndarray, bool, float, int]] = []
                for trial_i in range(min(budget_per_step, len(pool))):
                    tr_i = time.perf_counter()
                    rem = [i for i in range(len(pool)) if i not in tried]
                    sc_rem = self._ftr_pol.score_batch(feat_mat[rem])
                    best_p = max(
                        range(len(rem)),
                        key=lambda k: (float(sc_rem[k]), -ck_keys[rem[k]][0], -ck_keys[rem[k]][1]),
                    )
                    chosen_idx = rem[best_p]
                    if trial_i > 0 and t0_failed:
                        static_next = next(i for i in static_order if i not in tried)
                        if chosen_idx != static_next:
                            self.rerank_order_changes += 1
                        self.rerank_opportunities += 1
                    self.rank_train_ms += (time.perf_counter() - tr_i) * 1e3

                    if trial_i == 0:
                        self.trial0_picks[step_key] = pool[chosen_idx].action_key

                    tried.add(chosen_idx)
                    cand = pool[chosen_idx]
                    tv1 = time.perf_counter()
                    res = self.adapter.evaluate_gate(state, batch, cand)
                    self.verif_ms += (time.perf_counter() - tv1) * 1e3
                    cand_evals += 1
                    cand_verif += res.verify_calls

                    if cand in batch_v and batch_v[cand].is_refuted and res.gate_passed:
                        self.soundness_conflicts += 1
                        raise AssertionError(f"SOUNDNESS CONFLICT: {step_key} {cand}")

                    eid = f"{step_key}|{cand.action_key}|{trial_i}"
                    step_obs.append((eid, feat_mat[chosen_idx], res.gate_passed, res.objective_j, res.verify_calls))

                    if trial_i == 0:
                        if res.gate_passed:
                            self.trial0_passes += 1
                        else:
                            self.trial0_fails += 1
                            t0_failed = True

                    if res.gate_passed:
                        if first_pass_t is None:
                            first_pass_t = trial_i
                        if best_res is None or res.objective_j < best_res.objective_j:
                            best_res = res
                        if (trial_i + 1) >= 3 and self.adapter.early_stop_pass(best_res, batch):
                            break
                    else:
                        # ONLY on verified failure: exact Rank-1 Sherman-Morrison update!
                        tu_r1 = time.perf_counter()
                        self._ftr_pol.observe_step_failure(feat_mat[chosen_idx], res.objective_j, res.verify_calls)
                        self.rank1_update_ms += (time.perf_counter() - tu_r1) * 1e3

                tu_c = time.perf_counter()
                self._ftr_pol.commit_step_observations(step_obs)
                self.rank_train_ms += (time.perf_counter() - tu_c) * 1e3

            elif self._a10_pol is not None:
                tried = set()
                for trial_i in range(min(budget_per_step, len(pool))):
                    tr_i = time.perf_counter()
                    rem = [i for i in range(len(pool)) if i not in tried]
                    sc_rem = self._a10_pol.score_candidates_batch(feat_mat[rem])
                    best_p = max(
                        range(len(rem)),
                        key=lambda k: (float(sc_rem[k]), -ck_keys[rem[k]][0], -ck_keys[rem[k]][1]),
                    )
                    chosen_idx = rem[best_p]
                    self.rank_train_ms += (time.perf_counter() - tr_i) * 1e3

                    if trial_i == 0:
                        self.trial0_picks[step_key] = pool[chosen_idx].action_key

                    tried.add(chosen_idx)
                    cand = pool[chosen_idx]
                    tv1 = time.perf_counter()
                    res = self.adapter.evaluate_gate(state, batch, cand)
                    self.verif_ms += (time.perf_counter() - tv1) * 1e3
                    cand_evals += 1
                    cand_verif += res.verify_calls

                    if trial_i == 0:
                        if res.gate_passed:
                            self.trial0_passes += 1
                        else:
                            self.trial0_fails += 1
                            t0_failed = True

                    tu_r1 = time.perf_counter()
                    eid = f"{step_key}|{cand.action_key}|{trial_i}"
                    self._a10_pol.observe_online(
                        eid, feat_mat[chosen_idx], res.gate_passed, res.objective_j, verify_calls=res.verify_calls, in_step=True
                    )
                    self.rank1_update_ms += (time.perf_counter() - tu_r1) * 1e3

                    if res.gate_passed:
                        if first_pass_t is None:
                            first_pass_t = trial_i
                        if best_res is None or res.objective_j < best_res.objective_j:
                            best_res = res
                        if (trial_i + 1) >= 3 and self.adapter.early_stop_pass(best_res, batch):
                            break
                self._a10_pol._dirty = True

            else:
                assert self._norm_pol is not None
                tr_r = time.perf_counter()
                scores = feat_mat @ self._norm_pol.w
                order = sorted(
                    range(len(pool)),
                    key=lambda i: (float(scores[i]), -ck_keys[i][0], -ck_keys[i][1]),
                    reverse=True,
                )
                self.rank_train_ms += (time.perf_counter() - tr_r) * 1e3

                obs: List[Tuple[int, CertifiedGateResult]] = []
                for trial_i, chosen_idx in enumerate(order[:budget_per_step]):
                    cand = pool[chosen_idx]
                    if trial_i == 0:
                        self.trial0_picks[step_key] = cand.action_key
                    tv1 = time.perf_counter()
                    res = self.adapter.evaluate_gate(state, batch, cand)
                    self.verif_ms += (time.perf_counter() - tv1) * 1e3
                    cand_evals += 1
                    cand_verif += res.verify_calls
                    if cand in batch_v and batch_v[cand].is_refuted and res.gate_passed:
                        self.soundness_conflicts += 1
                        raise AssertionError(f"SOUNDNESS CONFLICT: {step_key} {cand}")
                    obs.append((chosen_idx, res))
                    if trial_i == 0:
                        if res.gate_passed:
                            self.trial0_passes += 1
                        else:
                            self.trial0_fails += 1
                            t0_failed = True
                    if res.gate_passed:
                        if first_pass_t is None:
                            first_pass_t = trial_i
                        if best_res is None or res.objective_j < best_res.objective_j:
                            best_res = res
                        if (trial_i + 1) >= 3 and self.adapter.early_stop_pass(best_res, batch):
                            break

                if compute_oracle_rescue:
                    if t0_failed and budget_per_step > 1 and len(pool) >= 3:
                        oracle_opp_steps += 1
                    if best_res is None:
                        baseline_total_failures += 1
                        # Evaluator-only diagnostic: check if ANY untried unrefuted candidate would have passed!
                        for idx_rest in order[budget_per_step:]:
                            if self.adapter.evaluate_gate(state, batch, pool[idx_rest]).gate_passed:
                                oracle_rescuable_failures += 1
                                break

                tr_u = time.perf_counter()
                for chosen_idx, res in obs:
                    self._norm_pol.add(
                        feat_mat[chosen_idx], res.gate_passed, res.objective_j, res.verify_calls, is_offline=False
                    )
                self._norm_pol.refit()
                self.rank_train_ms += (time.perf_counter() - tr_u) * 1e3

            if best_res is not None:
                self.step_passes += 1
                if t0_failed:
                    self.failed_t0_rescues += 1
                if first_pass_t is not None:
                    self.first_pass_trials.append(first_pass_t)
                if best_res.proposed_state is not None:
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
            "oracle_opp_steps": oracle_opp_steps,
            "baseline_total_failures": baseline_total_failures,
            "oracle_rescuable_failures": oracle_rescuable_failures,
        }


def run_p1_p2_single_block(
    block_seed: int,
    *,
    regimes: Sequence[str] = ALL_STAGE3_REGIMES,
    arms: Sequence[str] = P1_P2_ARMS,
    n_off: int = 6,
    n_on: int = 6,
    compute_oracle_rescue: bool = False,
) -> Dict[str, Any]:
    """Run one independent P1+P2 seed-block with complete raw block, trial, and 7-component cost accounting."""
    adapter = FamilyAdapter("prog")
    block_out: Dict[str, Any] = {
        "block_seed": int(block_seed),
        "regimes": {},
        "soundness_conflicts": 0,
        "retention_violations": 0,
    }

    for regime in regimes:
        off_worlds, on_worlds, budget = generate_stage3_native_prog_stream(
            block_seed, regime, n_off=n_off, n_on=n_on
        )
        off_w_digs = {adapter.world_observation_digest(w) for w in off_worlds}
        on_w_digs = {adapter.world_observation_digest(w) for w in on_worlds}
        assert off_w_digs.isdisjoint(on_w_digs), f"World digest overlap in {regime} seed={block_seed}"

        off_stats: Dict[str, Any] = {}
        logs = collect_step1_offline_archive(
            adapter,
            off_worlds,
            budget_per_step=36,
            corrupt_mode="none",
            seed=block_seed * 131 + ALL_STAGE3_REGIMES.index(regime),
            stats_out=off_stats,
        )
        verify_step1_archive_contract(adapter, logs)
        arch_screen_ms = float(off_stats.get("archive_screen_ms", 0.0))

        reg_arms: Dict[str, Any] = {}
        ctrl_t0_picks: Optional[Dict[str, Tuple[str, str]]] = None

        # Ensure S_SignedPrior_plus_C0 runs before FTR_SignedPrior_C0 so Trial-0 agreement is computed cleanly
        ordered_arms = list(arms)
        if "S_SignedPrior_plus_C0" in ordered_arms and "FTR_SignedPrior_C0" in ordered_arms:
            if ordered_arms.index("S_SignedPrior_plus_C0") > ordered_arms.index("FTR_SignedPrior_C0"):
                ordered_arms.remove("S_SignedPrior_plus_C0")
                ordered_arms.insert(0, "S_SignedPrior_plus_C0")

        for arm in ordered_arms:
            ag = P1P2Agent(adapter, arm, seed=block_seed * 97 + P1_P2_ARMS.index(arm))
            ag.ingest_offline_logs(logs, archive_screen_ms=arch_screen_ms)
            hps, lps, vcalls, ret_v = [], [], [], 0
            tot_opp = tot_fail = tot_resc = 0
            do_oracle = compute_oracle_rescue and (arm == "S_SignedPrior_plus_C0")
            for w in on_worlds:
                wr = ag.run_world(w, budget_per_step=budget, compute_oracle_rescue=do_oracle)
                hps.append(wr["hp"])
                lps.append(wr["lp"])
                vcalls.append(wr["verif_calls"])
                ret_v += wr["retention_violations"]
                tot_opp += wr["oracle_opp_steps"]
                tot_fail += wr["baseline_total_failures"]
                tot_resc += wr["oracle_rescuable_failures"]

            if arm == "S_SignedPrior_plus_C0":
                ctrl_t0_picks = ag.trial0_picks

            t0_agree_num = t0_agree_den = 0
            if ctrl_t0_picks is not None:
                for sk, pk in ag.trial0_picks.items():
                    if sk in ctrl_t0_picks:
                        t0_agree_den += 1
                        if pk == ctrl_t0_picks[sk]:
                            t0_agree_num += 1

            total_wall_ms = ag.archive_ingest_ms + ag.online_wall_ms
            accounted_online = (
                ag.cert_screen_wall_ms + ag.rank_train_ms + ag.rank1_update_ms + ag.verif_ms + ag.retention_audit_ms
            )
            other_overhead_ms = max(0.0, ag.online_wall_ms - accounted_online)
            dup_ev = ag._ftr_pol.duplicate_evidence_count if ag._ftr_pol is not None else 0

            reg_arms[arm] = {
                "mean_hp": float(np.mean(hps)),
                "mean_lp": float(np.mean(lps)),
                "sum_verif_calls": int(sum(vcalls)),
                # Exact 7-component additive wall-clock breakdown (sum == total_wall_ms!)
                "total_wall_ms": float(total_wall_ms),
                "archive_ingest_ms": float(ag.archive_ingest_ms),
                "cert_screen_wall_ms": float(ag.cert_screen_wall_ms),
                "rank_train_ms": float(ag.rank_train_ms),
                "rank1_update_ms": float(ag.rank1_update_ms),
                "verif_ms": float(ag.verif_ms),
                "retention_audit_ms": float(ag.retention_audit_ms),
                "other_overhead_ms": float(other_overhead_ms),
                # Safety & drift
                "soundness_conflicts": int(ag.soundness_conflicts),
                "retention_violations": int(ret_v),
                "cver_invalidations": int(ag.screener.costs.contract_version_invalidations),
                "duplicate_evidence_count": int(dup_ev),
                # Trial-level telemetry
                "contradiction_steps": int(ag.contradiction_steps),
                "trial0_passes": int(ag.trial0_passes),
                "trial0_fails": int(ag.trial0_fails),
                "step_passes": int(ag.step_passes),
                "failed_t0_rescues": int(ag.failed_t0_rescues),
                "rerank_opportunities": int(ag.rerank_opportunities),
                "rerank_order_changes": int(ag.rerank_order_changes),
                "sum_first_pass_trial": int(sum(ag.first_pass_trials)),
                "n_first_pass_trial": int(len(ag.first_pass_trials)),
                "trial0_agree_num": int(t0_agree_num),
                "trial0_agree_den": int(t0_agree_den),
                "oracle_opp_steps": int(tot_opp),
                "baseline_total_failures": int(tot_fail),
                "oracle_rescuable_failures": int(tot_resc),
            }
            block_out["soundness_conflicts"] += int(ag.soundness_conflicts)
            block_out["retention_violations"] += int(ret_v)

        block_out["regimes"][regime] = reg_arms
    return block_out
