"""Unified Continual Policy Engine & Two-Family Confirmation Harness for Certified Refutation Screening.

Implements ALL ChatGPT 6 Pro Conditional-Pass Contract (C0, C1, C2, C3 & Section 7.1-7.6) requirements:
  - Operates identically across TWO genuinely distinct, 100% actual-contract-sound task families:
      * `sci4d`: 4D real-valued symbolic scientific revision (exact M z = 0 projection + triangle inequality, ZERO RBF).
      * `prog` : 100% discrete integer typed/effect/interval program revision (96 valid pipelines x 4 ops = 384 actions/step).
  - 11 Surgical Arms (identical per-step candidate cap B=8, identical unified stopping rule, identical
    Reuse obligation retention & incumbent verification accounting, sum(sw)-normalized L2 regularization):
      1. B_EpsExplore         : Pure Continual M12.2 + Stall Exploration (Fallback B!).
      2. ScreeningOnly_NoPol  : Pure formal screening + default Occam complexity order (isolates Side 2!).
      3. S_LinearCert         : Same-info linear ridge with base + certificate features (NO hard screen).
      4. S_NonlinearCert      : Same-info nonlinear interaction ridge (base + certs + is_refuted * base).
      5. S_SignedPrior        : Same-info linear ridge with signed prior w0[is_refuted] = -2.0 (NO hard screen).
      6. GE_NoFilt_NormReg    : Hard online screening (greedy + exploration in U_t), NO offline filtering.
      7. P_Penalty_TraceEq    : Theorem-1 exact penalty enforcement q(s,a) - lam_t * c(a) + penalty-restricted
                                exploration (verifies C2 bit-exact 0-mismatch trace equivalence with GE_NoFilt!).
      8. Repair_NormReg       : CONCORD-style proof-based label repair (sets gate_passed=False on c=1 offline
                                rows and keeps them under normalized reg + hard online screening!).
      9. GE_NoOff             : Hard online screening + online continual policy, ZERO offline data.
     10. Full_NormReg         : Full Direction A (hard online screening + Arrow-1 offline deployment-support
                                filtering under normalized reg!).
     11. PF_PenaltyFilt       : Augmented-feature ranker + Theorem-1 penalty + Arrow-1 offline filtering.
  - 6 Sharpened Regimes (`6 Pro` Section 7.3):
      * R1_Aligned
      * R2_ShiftAndPremiseInv  (distribution shift + split/guard premise shift verifying dynamic cache invalidation!)
      * R3a_GlobalCorrupt35    (35% empirical-only context-consistent joint corruption across all offline rows)
      * R3b_UnrefutedCorrupt35 (35% corruption concentrated STRICTLY on the unrefuted set U_t!)
      * R4_UnseenCompOOD       (genuinely unseen AST/operator/contract compositions offline -> online!)
      * R5_FailureOnlyOffline  (0 offline passes; tests neutral initialization even if filtered archive is empty!)
  - Full 6-Component Total Wall-Clock Cost Accounting (`C_total`):
      `archive_prep_ms`, `cert_ms`, `proof_check_ms`, `rank_train_ms`, `verif_ms`, `total_cpu_ms`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .certified_refutation_screen import CHECKER_SEMANTIC_VERSION, CertifiedRefutationScreener, RefutationVerdict
from .certified_task_families import (
    CertifiedAction,
    CertifiedGateResult,
    PROG_ACTIONS,
    PROG_BY_ID,
    PROG_OPS,
    ProgContractBatch,
    ProgObligation,
    ProgTheoryState,
    ProgWorld,
    SCI4D_ACTIONS,
    SCI4D_BY_ID,
    SCI4D_OPS,
    SciContractBatch,
    SciObligation,
    SciTheoryState,
    SciWorld,
    _check_prog_io,
    _rmse,
    build_prog_screener,
    build_sci4d_screener,
    generate_prog_world,
    generate_sci4d_world,
    prog_base_features,
    prog_evaluate_gate,
    prog_extract_public_context,
    prog_is_eligible,
    sci4d_base_features,
    sci4d_evaluate_gate,
    sci4d_extract_public_context,
    sci4d_is_eligible,
)

ALL_CERT_REGIMES: Tuple[str, ...] = (
    "R1_Aligned",
    "R2_ShiftAndPremiseInv",
    "R3a_GlobalCorrupt35",
    "R3b_UnrefutedCorrupt35",
    "R4_UnseenCompOOD",
    "R5_FailureOnlyRows",
)

ALL_STEP1_ARMS: Tuple[str, ...] = (
    "B_EpsExplore",
    "ScreeningOnly_NoPol",
    "S_LinearCert",
    "S_NonlinearCert",
    "S_MLP_Cert",
    "S_SignedPrior",
    "GE_NoFilt_NormReg",
    "P_Penalty_TraceEq",
    "Repair_NormReg",
    "GE_NoOff",
    "Full_NormReg",
    "PF_PenaltyFilt",
)

# Canonical proof-kind buckets for soft-feature arms (so S_Linear/S_Nonlinear/S_SignedPrior get rich proof signals!)
_SCI4D_PROOF_KINDS: Tuple[str, ...] = (
    "proj_even_all", "proj_odd_all", "proj_even_x0", "proj_odd_x0",
    "proj_indep_x1", "proj_indep_x2", "proj_indep_x3", "proj_add_01",
    "ob_proj", "triangle_shared_obligation_conflict",
)
_PROG_PROOF_KINDS: Tuple[str, ...] = (
    "effect_violation", "interval_abstract_refutation", "sign_nonneg_violation",
    "global_min_violation", "global_max_violation", "parity_even_violation",
    "parity_odd_violation", "monotone_nondec_violation", "monotone_noninc_violation",
    "ob_abs", "deterministic_io_contradiction",
)


def _proof_kind_vec(family: str, verdict: RefutationVerdict) -> np.ndarray:
    kinds = _SCI4D_PROOF_KINDS if family == "sci4d" else _PROG_PROOF_KINDS
    pk = verdict.proof_kind
    out = [0.0] * (len(kinds) + 1)
    if verdict.is_refuted:
        out[-1] = 1.0  # is_refuted indicator
        for i, k in enumerate(kinds):
            if pk == k or (k == "ob_proj" and pk.startswith("ob_proj")) or (k == "ob_abs" and pk.startswith("ob_")):
                out[i] = 1.0
    return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Family Adapter (keeps engine 100% family-agnostic!)
# ---------------------------------------------------------------------------

class FamilyAdapter:
    def __init__(self, family: str) -> None:
        if family not in ("sci4d", "prog"):
            raise ValueError(f"Unknown family {family}")
        self.family = family
        self.all_actions = SCI4D_ACTIONS if family == "sci4d" else PROG_ACTIONS
        self.ops = SCI4D_OPS if family == "sci4d" else PROG_OPS
        self.proof_vec_dim = len(_SCI4D_PROOF_KINDS if family == "sci4d" else _PROG_PROOF_KINDS) + 1
        # Compute exact base_feat_dim once
        w0 = self.generate_world(1, regime="R1_Aligned", is_offline_source=True)
        st0 = self.new_state()
        ctx0 = self.extract_ctx(st0, w0.batches[0])
        self.base_feat_dim = len(self.base_features(ctx0, self.all_actions[0]))

    def new_state(self) -> Any:
        return SciTheoryState() if self.family == "sci4d" else ProgTheoryState()

    def build_screener(self) -> CertifiedRefutationScreener:
        return build_sci4d_screener() if self.family == "sci4d" else build_prog_screener()

    def generate_world(self, seed: int, *, regime: str, is_offline_source: bool, shift_phase: bool = False) -> Any:
        if self.family == "sci4d":
            return generate_sci4d_world(seed, regime=regime, is_offline_source=is_offline_source, shift_phase=shift_phase)
        return generate_prog_world(seed, regime=regime, is_offline_source=is_offline_source, shift_phase=shift_phase)

    def world_observation_digest(self, world: Any) -> str:
        """Content digest of all public contract observations in a world (for offline/online disjointness checks)."""
        h = hashlib.blake2b(digest_size=16)
        h.update(self.family.encode("utf-8"))
        for b in world.batches:
            if self.family == "sci4d":
                h.update(np.ascontiguousarray(b.X_contract, dtype=np.float64).tobytes())
                h.update(np.ascontiguousarray(b.y_contract, dtype=np.float64).tobytes())
            else:
                h.update(f"{b.domain_id}|{b.contract_io}|{sorted(b.allowed_effects)}|{b.guard_threshold}".encode("utf-8"))
        return h.hexdigest()

    def world_batch_digests(self, world: Any) -> List[str]:
        """Per-batch observation digests for study-wide observation-level offline/online disjointness checks."""
        out: List[str] = []
        for b in world.batches:
            h = hashlib.blake2b(digest_size=16)
            h.update(f"{self.family}|{b.domain_id}|".encode("utf-8"))
            if self.family == "sci4d":
                h.update(np.ascontiguousarray(b.X_contract, dtype=np.float64).tobytes())
                h.update(np.ascontiguousarray(b.y_contract, dtype=np.float64).tobytes())
                h.update(np.ascontiguousarray(b.X_holdout, dtype=np.float64).tobytes())
                h.update(np.ascontiguousarray(b.y_holdout, dtype=np.float64).tobytes())
                h.update(f"|{b.tol_rmse}|{b.split_threshold}".encode("utf-8"))
            else:
                h.update(f"{b.contract_io}|{b.holdout_io}|{sorted(b.allowed_effects)}|{b.guard_threshold}".encode("utf-8"))
            out.append(h.hexdigest())
        return out

    def check_reuse_and_append(self, state: Any, batch: Any) -> Tuple[bool, bool]:
        """Return (had_existing_incumbent, reuse_passed). If reuse passed, appends ValidatedObligation!"""
        ex = state.domains.get(batch.domain_id)
        if ex is None:
            return False, False
        if self.family == "sci4d":
            r_c = _rmse(batch.y_contract, ex.predict(batch.X_contract))
            r_h = _rmse(batch.y_holdout, ex.predict(batch.X_holdout))
            if np.isfinite(r_c) and np.isfinite(r_h) and r_c <= batch.tol_rmse and r_h <= batch.tol_rmse:
                state.obligations.append(
                    SciObligation(
                        batch.obs_id, batch.domain_id, batch.ancestor_group,
                        batch.X_contract.copy(), batch.y_contract.copy(),
                        batch.X_holdout.copy(), batch.y_holdout.copy(),
                        batch.tol_rmse, batch.pairs_global, not batch.is_high_field_shift,
                    )
                )
                state.version += 1
                return True, True
            return True, False
        else:
            ok_c = _check_prog_io(ex, batch.contract_io, batch.allowed_effects)
            ok_h = _check_prog_io(ex, batch.holdout_io, batch.allowed_effects)
            if ok_c and ok_h:
                state.obligations.append(
                    ProgObligation(
                        batch.obs_id, batch.domain_id, batch.ancestor_group,
                        batch.contract_io, batch.holdout_io, batch.allowed_effects,
                        not batch.is_high_field_shift,
                    )
                )
                state.version += 1
                return True, True
            return True, False

    def is_eligible(self, state: Any, batch: Any, action: CertifiedAction) -> bool:
        return sci4d_is_eligible(state, batch, action) if self.family == "sci4d" else prog_is_eligible(state, batch, action)

    def evaluate_gate(self, state: Any, batch: Any, action: CertifiedAction) -> CertifiedGateResult:
        return sci4d_evaluate_gate(state, batch, action) if self.family == "sci4d" else prog_evaluate_gate(state, batch, action)

    def extract_ctx(self, state: Any, batch: Any) -> Dict[str, Any]:
        return sci4d_extract_public_context(state, batch) if self.family == "sci4d" else prog_extract_public_context(state, batch)

    def base_features(self, ctx: Dict[str, Any], action: CertifiedAction) -> np.ndarray:
        return sci4d_base_features(ctx, action) if self.family == "sci4d" else prog_base_features(ctx, action)

    def complexity_key(self, action: CertifiedAction) -> Tuple[int, int, str]:
        op_rank = {op: i for i, op in enumerate(self.ops)}
        k = SCI4D_BY_ID[action.template_id].complexity_k if self.family == "sci4d" else PROG_BY_ID[action.template_id].complexity_k
        return (op_rank[action.operator], k, action.template_id)

    def affected_obs_count(self, ctx: Dict[str, Any], action: CertifiedAction) -> int:
        is_glob = action.operator in ("GlobalReplace", "GlobalRefactor")
        return int(ctx["grp_obs_count"]) if is_glob else int(ctx["dom_obs_count"])

    def audit_retention(self, state: Any) -> int:
        viol = 0
        for ob in state.obligations:
            dm = state.domains.get(ob.domain_id)
            if dm is None:
                viol += 1
                continue
            if self.family == "sci4d":
                r_c = _rmse(ob.y_contract, dm.predict(ob.X_contract))
                r_h = _rmse(ob.y_holdout, dm.predict(ob.X_holdout))
                if (not np.isfinite(r_c)) or (not np.isfinite(r_h)) or r_c > ob.tol_rmse + 1e-9 or r_h > ob.tol_rmse + 1e-9:
                    viol += 1
            else:
                if (not _check_prog_io(dm, ob.contract_io, ob.allowed_effects)) or (not _check_prog_io(dm, ob.holdout_io, ob.allowed_effects)):
                    viol += 1
        return viol

    def evaluate_probes(self, state: Any, world: Any) -> Tuple[float, float]:
        """Return (heldout_pass_rate, limiting_pass_rate) on unseen world.probes."""
        p_ok = l_ok = l_tot = 0
        for pr in world.probes:
            dm = state.domains.get(pr.domain_id)
            if dm is None:
                ok = False
            elif self.family == "sci4d":
                r = _rmse(pr.y_true, dm.predict(pr.X))
                ok = bool(np.isfinite(r) and r <= pr.tol_rmse)
            else:
                ok = _check_prog_io(dm, pr.io_cases, pr.allowed_effects)
            if ok:
                p_ok += 1
            if pr.is_limiting_case:
                l_tot += 1
                if ok:
                    l_ok += 1
        return p_ok / max(1, len(world.probes)), l_ok / max(1, l_tot)

    def early_stop_pass(self, res: CertifiedGateResult, batch: Any) -> bool:
        if self.family == "sci4d":
            return res.new_batch_error <= 0.70 * batch.tol_rmse
        return res.gate_passed and res.new_batch_error <= 0.0


# ---------------------------------------------------------------------------
# Offline Trajectory Archive + Exact Context-Consistent R3a/R3b Corruption
# ---------------------------------------------------------------------------

@dataclass
class Step1LoggedTransition:
    ctx: Dict[str, Any]
    action: CertifiedAction
    verdict: RefutationVerdict   # strictly pre-evaluation certified verdict on original offline state!
    gate_passed: bool
    fail_reason: str
    objective_j: float
    verify_calls: int


_LEGAL_FAIL_REASONS = frozenset({"contract_fail", "holdout_fail", "retention_gate_fail"})
_SCI4D_BASE_PROOFS = (
    "proj_even_all", "proj_odd_all", "proj_even_x0", "proj_odd_x0",
    "proj_indep_x1", "proj_indep_x2", "proj_indep_x3", "proj_add_01",
)
_SCI4D_VALID_PROOF_KINDS = frozenset(
    list(_SCI4D_BASE_PROOFS) + [f"ob_{k}" for k in _SCI4D_BASE_PROOFS] + ["triangle_shared_obligation_conflict"]
)
_PROG_BASE_PROOFS = (
    "effect_violation", "interval_abstract_refutation", "sign_nonneg_violation",
    "global_min_violation", "global_max_violation", "parity_even_violation",
    "parity_odd_violation", "monotone_nondec_violation", "monotone_noninc_violation",
)
_PROG_VALID_PROOF_KINDS = frozenset(
    list(_PROG_BASE_PROOFS) + [f"ob_{k}" for k in _PROG_BASE_PROOFS] + ["deterministic_io_contradiction"]
)


def _valid_archive_scope_key(family: str, scope_key: str, operator: str) -> bool:
    if not isinstance(scope_key, str) or not scope_key:
        return False
    parts = scope_key.split("|")
    if len(parts) != 2:
        return False
    p1, p2 = ("sci_tri", "sci_proj") if family == "sci4d" else ("prog_conf", "prog_abs")
    if not (parts[0].startswith(f"{p1}:") and parts[1].startswith(f"{p2}:")):
        return False
    s1 = parts[0][len(p1) + 1:]
    s2 = parts[1][len(p2) + 1:]
    return s1 == s2 and s1.endswith(f":{operator}") and len(s1) > len(operator) + 1


def verify_step1_archive_contract(adapter: FamilyAdapter, logs: List[Step1LoggedTransition]) -> None:
    """Strict P0 archive contract guard: exact types, verify_calls, finite objective, closed proof_kind/scope receipt, and fail_reason!"""
    valid_kinds = _SCI4D_VALID_PROOF_KINDS if adapter.family == "sci4d" else _PROG_VALID_PROOF_KINDS
    for tr in logs:
        if type(tr.gate_passed) is not bool:
            raise AssertionError(f"gate_passed must be exact bool, got {type(tr.gate_passed).__name__}: {tr.gate_passed!r}")
        if type(tr.verify_calls) is not int:
            raise AssertionError(f"verify_calls must be exact int, got {type(tr.verify_calls).__name__}: {tr.verify_calls!r}")
        if not isinstance(tr.verdict, RefutationVerdict) or tr.verdict.status not in ("REFUTED", "UNKNOWN"):
            raise AssertionError(f"Malformed RefutationVerdict in archive: {tr.verdict!r}")
        if tr.verdict.semantic_version != CHECKER_SEMANTIC_VERSION:
            raise AssertionError(f"Invalid verdict semantic_version: {tr.verdict.semantic_version!r}")
        if not _valid_archive_scope_key(adapter.family, tr.verdict.scope_key, tr.action.operator):
            raise AssertionError(f"Malformed verdict scope_key for {adapter.family}/{tr.action.operator}: {tr.verdict.scope_key!r}")
        if tr.verdict.is_refuted:
            if (
                tr.verdict.proof_kind not in valid_kinds
                or not isinstance(tr.verdict.witness, dict)
                or not tr.verdict.witness
                or not tr.verdict.witness.get("batch_digest")
                or not tr.verdict.witness.get("contract_version")
            ):
                raise AssertionError(f"Bogus REFUTED receipt in archive: {tr.verdict!r}")
        else:
            if tr.verdict.proof_kind != "none" or tr.verdict.witness != {}:
                raise AssertionError(f"Malformed UNKNOWN receipt in archive: {tr.verdict!r}")
        n_aff = adapter.affected_obs_count(tr.ctx, tr.action)
        max_v = 1 + n_aff
        if not isinstance(tr.objective_j, (int, float)) or isinstance(tr.objective_j, bool) or not math.isfinite(tr.objective_j):
            raise AssertionError(f"Non-finite or malformed objective_j in archive: {tr.objective_j!r}")
        if tr.gate_passed:
            if tr.fail_reason != "ok" or not (0.0 <= tr.objective_j < 90.0) or tr.verify_calls != max_v:
                raise AssertionError(f"Pass archive contract violation: {tr.fail_reason}, obj={tr.objective_j}, v={tr.verify_calls} != {max_v}")
        else:
            if tr.fail_reason not in _LEGAL_FAIL_REASONS or tr.objective_j != 99.0:
                raise AssertionError(f"Fail archive contract violation: {tr.fail_reason}, obj={tr.objective_j}")
            if tr.fail_reason in ("contract_fail", "holdout_fail") and tr.verify_calls != 1:
                raise AssertionError(f"Non-retention fail must have verify_calls==1, got {tr.verify_calls}")
            if tr.fail_reason == "retention_gate_fail":
                if n_aff < 1 or not (2 <= tr.verify_calls <= max_v):
                    raise AssertionError(f"Impossible retention_gate_fail verify_calls={tr.verify_calls} for n_aff={n_aff}")


def collect_step1_offline_archive(
    adapter: FamilyAdapter,
    offline_worlds: List[Any],
    *,
    budget_per_step: int = 36,
    corrupt_mode: str = "none",   # "none", "global35", "unrefuted35"
    seed: int = 0,
    stats_out: Optional[Dict[str, Any]] = None,
) -> List[Step1LoggedTransition]:
    """Collect offline trajectories with pre-eval sound verdicts, exact incumbent Reuse accounting,
    and 100% empirical-only context-consistent corruption (global OR concentrated strictly on U_t!)."""
    rng = np.random.default_rng(seed)
    screener = adapter.build_screener()
    logs: List[Step1LoggedTransition] = []
    off_inc_verif = 0
    off_cand_verif = 0
    t_prep0 = time.perf_counter()

    for w in offline_worlds:
        state = adapter.new_state()
        for batch in w.batches:
            had_ex, reused = adapter.check_reuse_and_append(state, batch)
            if had_ex:
                off_inc_verif += 1
            if reused:
                continue

            ctx = adapter.extract_ctx(state, batch)
            elig = [a for a in adapter.all_actions if adapter.is_eligible(state, batch, a)]
            if not elig:
                continue
            perm = rng.permutation(len(elig))
            selected = [elig[i] for i in perm[: min(budget_per_step, len(elig))]]

            verdicts_sel = screener.screen_candidates(
                state, batch, selected, digest_fn=lambda a: a.digest, contract_version=batch.contract_version
            )
            best_res: Optional[CertifiedGateResult] = None
            for cand in selected:
                verdict = verdicts_sel[cand]
                res = adapter.evaluate_gate(state, batch, cand)
                off_cand_verif += res.verify_calls
                # Soundness hard runtime invariant (C0!): REFUTED can NEVER pass actual gate!
                if verdict.is_refuted and res.gate_passed:
                    raise AssertionError(f"SOUNDNESS VIOLATION in offline archive! {w.world_id} {batch.obs_id} {cand} {verdict}")
                logs.append(
                    Step1LoggedTransition(
                        ctx=ctx, action=cand, verdict=verdict,
                        gate_passed=res.gate_passed, fail_reason=res.fail_reason,
                        objective_j=res.objective_j, verify_calls=res.verify_calls,
                    )
                )
                if res.gate_passed and (best_res is None or res.objective_j < best_res.objective_j):
                    best_res = res

            if best_res is not None and best_res.proposed_state is not None:
                state = best_res.proposed_state

    # 2nd pass: 100% empirical-only context-consistent corruption with exact provenance stats
    n_elig_flip = 0
    n_flipped = 0
    if corrupt_mode in ("global35", "unrefuted35") and logs:
        real_pass_objs = [tr.objective_j for tr in logs if tr.gate_passed]
        if not real_pass_objs:
            raise RuntimeError("R3 empirical-only resampling requires >= 1 real passing transition")
        real_ret_verifs = [tr.verify_calls for tr in logs if (not tr.gate_passed and tr.fail_reason == "retention_gate_fail")]
        real_nonret_reasons = [tr.fail_reason for tr in logs if (not tr.gate_passed and tr.fail_reason in ("contract_fail", "holdout_fail"))]
        n_fail_aff = sum(1 for tr in logs if (not tr.gate_passed and adapter.affected_obs_count(tr.ctx, tr.action) >= 1))
        real_ret_rate = len(real_ret_verifs) / max(1, n_fail_aff)
        new_logs: List[Step1LoggedTransition] = []
        for tr in logs:
            eligible_flip = True if corrupt_mode == "global35" else (not tr.verdict.is_refuted)
            if eligible_flip:
                n_elig_flip += 1
            if eligible_flip and rng.random() < 0.35:
                n_flipped += 1
                new_pass = not tr.gate_passed
                n_aff = adapter.affected_obs_count(tr.ctx, tr.action)
                max_v = 1 + n_aff
                if new_pass:
                    pj = real_pass_objs[int(rng.integers(0, len(real_pass_objs)))]
                    new_logs.append(Step1LoggedTransition(tr.ctx, tr.action, tr.verdict, True, "ok", pj, max_v))
                else:
                    legal_ret = [v for v in real_ret_verifs if 2 <= v <= max_v]
                    if n_aff >= 1 and legal_ret and rng.random() < real_ret_rate:
                        rv = legal_ret[int(rng.integers(0, len(legal_ret)))]
                        new_logs.append(Step1LoggedTransition(tr.ctx, tr.action, tr.verdict, False, "retention_gate_fail", 99.0, rv))
                    else:
                        if not real_nonret_reasons:
                            raise RuntimeError("R3 empirical-only resampling requires >= 1 real non-retention failure donor")
                        fr = real_nonret_reasons[int(rng.integers(0, len(real_nonret_reasons)))]
                        new_logs.append(Step1LoggedTransition(tr.ctx, tr.action, tr.verdict, False, fr, 99.0, 1))
            else:
                new_logs.append(tr)
        logs = new_logs

    verify_step1_archive_contract(adapter, logs)
    prep_ms = (time.perf_counter() - t_prep0) * 1e3
    if stats_out is not None:
        stats_out["offline_incumbent_verif_calls"] = off_inc_verif
        stats_out["offline_cand_verif_calls"] = off_cand_verif
        stats_out["offline_prep_cert_ms"] = screener.costs.cert_cpu_us / 1e3
        stats_out["offline_prep_check_ms"] = screener.costs.proof_check_cpu_us / 1e3
        stats_out["offline_source_collection_ms"] = prep_ms
        stats_out["n_total_rows"] = len(logs)
        stats_out["n_refuted_rows"] = sum(1 for tr in logs if tr.verdict.is_refuted)
        stats_out["n_unrefuted_rows"] = sum(1 for tr in logs if not tr.verdict.is_refuted)
        stats_out["n_pass_rows"] = sum(1 for tr in logs if tr.gate_passed)
        stats_out["corrupt_mode"] = corrupt_mode
        stats_out["n_eligible_flip"] = n_elig_flip
        stats_out["n_flipped"] = n_flipped
        stats_out["actual_flip_rate"] = round(n_flipped / max(1, n_elig_flip), 4) if n_elig_flip else 0.0
    return logs


# ---------------------------------------------------------------------------
# Sum-Normalized Incremental Ridge Policy (Bit-Exact, Fast, Zero Reg-Shift Artifact!)
# ---------------------------------------------------------------------------

class NormalizedContinualPolicy:
    def __init__(self, *, feat_dim: int, norm_l2: float = 1e-3, prior_w0: Optional[np.ndarray] = None) -> None:
        self.feat_dim = feat_dim
        self.norm_l2 = norm_l2
        self.prior_w0 = prior_w0.copy() if prior_w0 is not None else None
        self.w = prior_w0.copy() if prior_w0 is not None else np.zeros(feat_dim, dtype=np.float64)
        self.XtX_off = np.zeros((feat_dim, feat_dim), dtype=np.float64)
        self.Xty_off = np.zeros(feat_dim, dtype=np.float64)
        self.sw_off = 0.0
        self.XtX_on = np.zeros((feat_dim, feat_dim), dtype=np.float64)
        self.Xty_on = np.zeros(feat_dim, dtype=np.float64)
        self.sw_on = 0.0
        self._dirty = False

    def decay_offline(self, factor: float = 0.75) -> None:
        if self.sw_off > 0.0:
            self.XtX_off *= factor
            self.Xty_off *= factor
            self.sw_off *= factor
            self._dirty = True

    def add(self, feat: np.ndarray, passed: bool, objective_j: float, verify_calls: int, *, is_offline: bool) -> None:
        base_w = 1.0 if is_offline else 5.0
        if passed:
            qual = math.exp(-2.5 * min(objective_j, 2.0)) / (1.0 + 0.12 * verify_calls)
            y = 0.65 + 0.35 * qual
            w = base_w * 3.0
        else:
            y = 0.0
            w = base_w * 1.0
        if is_offline:
            self.XtX_off += w * np.outer(feat, feat)
            self.Xty_off += (w * y) * feat
            self.sw_off += w
        else:
            self.XtX_on += w * np.outer(feat, feat)
            self.Xty_on += (w * y) * feat
            self.sw_on += w
        self._dirty = True

    def refit(self) -> None:
        if not self._dirty:
            return
        sw_sum = self.sw_off + self.sw_on
        if sw_sum <= 0.0:
            # Neutral initialization (explicitly handles R5 empty-after-filter archive!)
            self.w = self.prior_w0.copy() if self.prior_w0 is not None else np.zeros(self.feat_dim, dtype=np.float64)
            self._dirty = False
            return
        A = ((self.XtX_off + self.XtX_on) / sw_sum) + self.norm_l2 * np.eye(self.feat_dim)
        b = (self.Xty_off + self.Xty_on) / sw_sum
        if self.prior_w0 is not None:
            b = b + self.norm_l2 * self.prior_w0
        self.w = np.linalg.solve(A, b)
        self._dirty = False

    def score(self, feat: np.ndarray) -> float:
        if self._dirty:
            self.refit()
        return float(feat @ self.w)


class ContinualMLPPolicy:
    """Genuine 2-layer nonlinear ReLU MLP soft-control ranker (`S_MLP_Cert`, pure numpy,
    identical sample weights, offline decay, and sum(sw)-normalized L2 weight decay)."""

    def __init__(self, *, feat_dim: int, hidden_dim: int = 24, norm_l2: float = 1e-2, seed: int = 0) -> None:
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.norm_l2 = norm_l2
        rng = np.random.default_rng(seed + 7771)
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / max(1, feat_dim)), size=(feat_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, math.sqrt(1.0 / hidden_dim), size=(hidden_dim,))
        self.b2 = 0.0
        self.X_off: List[np.ndarray] = []
        self.y_off: List[float] = []
        self.w_off: List[float] = []
        self.X_on: List[np.ndarray] = []
        self.y_on: List[float] = []
        self.w_on: List[float] = []
        self.off_scale: float = 1.0
        self._dirty: bool = False
        self._has_trained: bool = False
        self._rng = np.random.default_rng(seed + 9991)

    def decay_offline(self, factor: float = 0.75) -> None:
        if self.X_off:
            self.off_scale *= factor
            self._dirty = True

    def add(self, feat: np.ndarray, passed: bool, objective_j: float, verify_calls: int, *, is_offline: bool) -> None:
        base_w = 1.0 if is_offline else 5.0
        if passed:
            qual = math.exp(-2.5 * min(objective_j, 2.0)) / (1.0 + 0.12 * verify_calls)
            y = 0.65 + 0.35 * qual
            w = base_w * 3.0
        else:
            y = 0.0
            w = base_w * 1.0
        if is_offline:
            self.X_off.append(feat)
            self.y_off.append(y)
            self.w_off.append(w)
        else:
            self.X_on.append(feat)
            self.y_on.append(y)
            self.w_on.append(w)
        self._dirty = True

    def refit(self) -> None:
        if not self._dirty:
            return
        xs, ys, ws = [], [], []
        if self.X_off and self.off_scale > 1e-6:
            xs.append(np.asarray(self.X_off, dtype=np.float64))
            ys.append(np.asarray(self.y_off, dtype=np.float64))
            ws.append(np.asarray(self.w_off, dtype=np.float64) * self.off_scale)
        if self.X_on:
            xs.append(np.asarray(self.X_on, dtype=np.float64))
            ys.append(np.asarray(self.y_on, dtype=np.float64))
            ws.append(np.asarray(self.w_on, dtype=np.float64))
        if not xs:
            self._dirty = False
            return
        X = np.vstack(xs)
        y = np.concatenate(ys)
        w = np.concatenate(ws)
        w_norm = w / max(1e-12, float(np.sum(w)))

        # Full-batch Adam (fast for <= 3000 rows x 24 hidden units: ~40 steps on offline init, ~8 online!)
        n_steps = 45 if not self._has_trained else 10
        lr = 0.05 if not self._has_trained else 0.025
        mW1 = np.zeros_like(self.W1); vW1 = np.zeros_like(self.W1)
        mb1 = np.zeros_like(self.b1); vb1 = np.zeros_like(self.b1)
        mW2 = np.zeros_like(self.W2); vW2 = np.zeros_like(self.W2)
        mb2 = 0.0; vb2 = 0.0
        b1_c, b2_c, eps = 0.9, 0.999, 1e-8
        for t in range(1, n_steps + 1):
            z1 = X @ self.W1 + self.b1
            h = np.where(z1 > 0.0, z1, 0.1 * z1)  # LeakyReLU avoids dead-ReLU collapse in R5 failure-only archives
            pred = h @ self.W2 + self.b2
            err = 2.0 * w_norm * (pred - y)
            gW2 = h.T @ err + 2.0 * self.norm_l2 * self.W2
            gb2 = float(np.sum(err))
            dh = np.outer(err, self.W2) * np.where(z1 > 0.0, 1.0, 0.1)
            gW1 = X.T @ dh + 2.0 * self.norm_l2 * self.W1
            gb1 = np.sum(dh, axis=0)

            bc1 = 1.0 - b1_c ** t
            bc2 = 1.0 - b2_c ** t
            mW1 = b1_c * mW1 + (1.0 - b1_c) * gW1; vW1 = b2_c * vW1 + (1.0 - b2_c) * (gW1 * gW1)
            mb1 = b1_c * mb1 + (1.0 - b1_c) * gb1; vb1 = b2_c * vb1 + (1.0 - b2_c) * (gb1 * gb1)
            mW2 = b1_c * mW2 + (1.0 - b1_c) * gW2; vW2 = b2_c * vW2 + (1.0 - b2_c) * (gW2 * gW2)
            mb2 = b1_c * mb2 + (1.0 - b1_c) * gb2; vb2 = b2_c * vb2 + (1.0 - b2_c) * (gb2 * gb2)
            self.W1 -= lr * (mW1 / bc1) / (np.sqrt(vW1 / bc2) + eps)
            self.b1 -= lr * (mb1 / bc1) / (np.sqrt(vb1 / bc2) + eps)
            self.W2 -= lr * (mW2 / bc1) / (np.sqrt(vW2 / bc2) + eps)
            self.b2 -= lr * (mb2 / bc1) / (math.sqrt(vb2 / bc2) + eps)

        self._has_trained = True
        self._dirty = False

    def score(self, feat: np.ndarray) -> float:
        if self._dirty:
            self.refit()
        z1 = feat @ self.W1 + self.b1
        h = np.where(z1 > 0.0, z1, 0.1 * z1)
        return float(h @ self.W2 + self.b2)


# ---------------------------------------------------------------------------
# Unified Step-1 Continual Agent (All 12 Arms + Full 6-Component C_total!)
# ---------------------------------------------------------------------------

class Step1HegelAgent:
    def __init__(self, adapter: FamilyAdapter, arm: str, *, explore_seed: int = 0, norm_l2: float = 1e-2) -> None:
        if arm not in ALL_STEP1_ARMS:
            raise ValueError(f"Unknown arm {arm}")
        self.adapter = adapter
        self.arm = arm
        self.explore_rng = np.random.default_rng(explore_seed)
        self.screener = adapter.build_screener()
        self._consec_unresolved = 0

        self.uses_offline = arm not in ("ScreeningOnly_NoPol", "GE_NoOff")
        self.uses_policy = arm != "ScreeningOnly_NoPol"
        self.uses_screener = arm != "B_EpsExplore"
        self.uses_hard_screen = arm in ("ScreeningOnly_NoPol", "GE_NoFilt_NormReg", "Repair_NormReg", "GE_NoOff", "Full_NormReg")
        self.uses_penalty_screen = arm in ("P_Penalty_TraceEq", "PF_PenaltyFilt")
        self.filters_offline = arm in ("Full_NormReg", "PF_PenaltyFilt")
        self.repairs_offline = arm == "Repair_NormReg"
        self.uses_stall_explore = arm != "ScreeningOnly_NoPol"

        self.feat_mode = (
            "nonlin" if arm == "S_NonlinearCert"
            else ("aug" if arm in ("S_LinearCert", "S_MLP_Cert", "S_SignedPrior", "PF_PenaltyFilt") else "base")
        )
        base_d = adapter.base_feat_dim
        pv_d = adapter.proof_vec_dim
        feat_dim = (base_d + pv_d + base_d) if self.feat_mode == "nonlin" else ((base_d + pv_d) if self.feat_mode == "aug" else base_d)
        if arm == "S_MLP_Cert":
            self.policy: Any = ContinualMLPPolicy(feat_dim=feat_dim, hidden_dim=24, norm_l2=norm_l2, seed=explore_seed)
        else:
            prior_w0 = None
            if arm == "S_SignedPrior":
                prior_w0 = np.zeros(feat_dim, dtype=np.float64)
                prior_w0[-1] = -2.0  # signed negative prior on is_refuted indicator (soft, NOT hard mask!)
            self.policy = NormalizedContinualPolicy(feat_dim=feat_dim, norm_l2=norm_l2, prior_w0=prior_w0)

        # Complete wall-clock cost ledger (100% raw perf_counter() coverage — zero subtracted time!)
        self.archive_ingest_ms: float = 0.0
        self.online_wall_ms: float = 0.0
        self.rank_train_ms: float = 0.0
        self.verif_ms: float = 0.0
        self.retention_audit_ms: float = 0.0
        self.soundness_conflicts: int = 0

    def _feat(self, ctx: Dict[str, Any], action: CertifiedAction, verdict: Optional[RefutationVerdict]) -> np.ndarray:
        base = self.adapter.base_features(ctx, action)
        if self.feat_mode == "base":
            return base
        assert verdict is not None
        pv = _proof_kind_vec(self.adapter.family, verdict)
        if self.feat_mode == "aug":
            return np.concatenate([base, pv])
        return np.concatenate([base, pv, base * pv[-1]])

    def ingest_offline_logs(self, logs: List[Step1LoggedTransition], *, archive_screen_ms: float = 0.0) -> None:
        if not self.uses_offline or not self.uses_policy:
            return
        t0 = time.perf_counter()
        if self.uses_screener:
            # Charge archive certificate-screening + proof-checking wall time honestly to every certificate-using arm!
            self.archive_ingest_ms += archive_screen_ms
        for tr in logs:
            is_ref = tr.verdict.is_refuted
            if self.filters_offline and is_ref:
                continue
            passed = tr.gate_passed
            obj_j = tr.objective_j
            if self.repairs_offline and is_ref:
                passed = False
                obj_j = 99.0
            feat = self._feat(tr.ctx, tr.action, tr.verdict)
            self.policy.add(feat, passed, obj_j, tr.verify_calls, is_offline=True)
        self.policy.refit()
        self.archive_ingest_ms += (time.perf_counter() - t0) * 1e3

    def _rank_cands(self, ctx: Dict[str, Any], cands: List[CertifiedAction], verdicts: Dict[Tuple[str, str], RefutationVerdict]) -> List[CertifiedAction]:
        if not self.uses_policy:
            return sorted(cands, key=self.adapter.complexity_key)
        scored = []
        for c in cands:
            sc = self.policy.score(self._feat(ctx, c, verdicts.get(c.action_key)))
            ck = self.adapter.complexity_key(c)
            scored.append((sc, -ck[0], -ck[1], c))
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return [x[3] for x in scored]

    def run_world(
        self,
        world: Any,
        *,
        budget_per_step: int = 8,
        max_step_wallclock_ms: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], List[Tuple[str, str, Tuple[Tuple[str, str], ...], Optional[Tuple[str, str]], str]]]:
        t_world0 = time.perf_counter()
        state = self.adapter.new_state()
        contradictions = resolved = cand_evals = cand_verif = inc_verif = 0
        tot_elig = tot_def = tot_skip = step_ret_viol = 0
        # Structured C2 trace: (world_id, batch.obs_id, attempted_actions, accepted_action, stop_reason)
        trace: List[Tuple[str, str, Tuple[Tuple[str, str], ...], Optional[Tuple[str, str]], str]] = []

        for batch in world.batches:
            t_step0 = time.perf_counter()
            tv0 = time.perf_counter()
            had_ex, reused = self.adapter.check_reuse_and_append(state, batch)
            self.verif_ms += (time.perf_counter() - tv0) * 1e3
            if had_ex:
                inc_verif += 1
            if reused:
                ta_r0 = time.perf_counter()
                step_ret_viol += self.adapter.audit_retention(state)
                self.retention_audit_ms += (time.perf_counter() - ta_r0) * 1e3
                trace.append((world.world_id, batch.obs_id, (), None, "reused"))
                continue

            contradictions += 1
            ctx = self.adapter.extract_ctx(state, batch)
            elig = [a for a in self.adapter.all_actions if self.adapter.is_eligible(state, batch, a)]
            tot_elig += len(elig)
            if not elig:
                trace.append((world.world_id, batch.obs_id, (), None, "no_eligible"))
                continue

            verdicts: Dict[Tuple[str, str], RefutationVerdict] = {}
            ref_keys: set[Tuple[str, str]] = set()
            if self.uses_screener:
                batch_v = self.screener.screen_candidates(
                    state, batch, elig, digest_fn=lambda a: a.digest, contract_version=batch.contract_version
                )
                for c, v in batch_v.items():
                    verdicts[c.action_key] = v
                    if v.is_refuted:
                        ref_keys.add(c.action_key)

            tr0 = time.perf_counter()
            if self.uses_penalty_screen:
                tot_def += len(ref_keys)
                raw = [(self.policy.score(self._feat(ctx, c, verdicts[c.action_key])), c) for c in elig]
                qvals = [x[0] for x in raw]
                q_min = min(qvals)
                lam_t = (max(qvals) - q_min) + 1.0
                pen_thresh = q_min - 0.5  # Theorem-1 exact sound exclusion threshold: c(a)=1 => q-lam_t <= q_min-1.0 < pen_thresh
                pen = []
                for q, c in raw:
                    is_r = c.action_key in ref_keys
                    pscore = q - (lam_t if is_r else 0.0)
                    ck = self.adapter.complexity_key(c)
                    pen.append((pscore, -ck[0], -ck[1], c))
                pen.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
                admitted = [x[3] for x in pen if x[0] >= pen_thresh]
                if len(admitted) <= budget_per_step:
                    schedule = admitted
                elif self.uses_stall_explore and self._consec_unresolved >= 1:
                    p_n = budget_per_step - 2
                    tail = admitted[p_n:]
                    idx = self.explore_rng.choice(len(tail), size=min(2, len(tail)), replace=False)
                    schedule = admitted[:p_n] + [tail[int(i)] for i in idx]
                else:
                    schedule = admitted[:budget_per_step]
            elif self.uses_hard_screen:
                tot_def += len(ref_keys)
                unref = [c for c in elig if c.action_key not in ref_keys]
                ord_u = self._rank_cands(ctx, unref, verdicts)
                if len(ord_u) <= budget_per_step:
                    schedule = ord_u  # Sound C0 skip: NEVER burn verifier calls on provably-refuted R_t!
                elif self.uses_stall_explore and self._consec_unresolved >= 1:
                    p_n = budget_per_step - 2
                    tail = ord_u[p_n:]
                    idx = self.explore_rng.choice(len(tail), size=min(2, len(tail)), replace=False)
                    schedule = ord_u[:p_n] + [tail[int(i)] for i in idx]
                else:
                    schedule = ord_u[:budget_per_step]
            else:
                ordered = self._rank_cands(ctx, elig, verdicts)
                if self.uses_stall_explore and self._consec_unresolved >= 1 and len(ordered) > budget_per_step:
                    p_n = budget_per_step - 2
                    tail = ordered[p_n:]
                    idx = self.explore_rng.choice(len(tail), size=min(2, len(tail)), replace=False)
                    schedule = ordered[:p_n] + [tail[int(i)] for i in idx]
                else:
                    schedule = ordered[:budget_per_step]
            self.rank_train_ms += (time.perf_counter() - tr0) * 1e3

            evals_used = 0
            best_res: Optional[CertifiedGateResult] = None
            obs: List[CertifiedGateResult] = []
            step_attempted: List[Tuple[str, str]] = []
            stop_reason = "budget_exhausted"
            ref_evald = 0
            for cand in schedule[:budget_per_step]:
                if max_step_wallclock_ms is not None and evals_used >= 1:
                    if (time.perf_counter() - t_step0) * 1e3 >= max_step_wallclock_ms:
                        stop_reason = "wallclock_cap"
                        break
                tv1 = time.perf_counter()
                res = self.adapter.evaluate_gate(state, batch, cand)
                self.verif_ms += (time.perf_counter() - tv1) * 1e3
                step_attempted.append(cand.action_key)
                evals_used += 1
                cand_evals += 1
                cand_verif += res.verify_calls
                if cand.action_key in ref_keys:
                    ref_evald += 1
                    if res.gate_passed:
                        self.soundness_conflicts += 1
                        raise AssertionError(f"SOUNDNESS CONFLICT online! {world.world_id} {batch.obs_id} {cand} {verdicts[cand.action_key]}")
                obs.append(res)
                if res.gate_passed:
                    if best_res is None or res.objective_j < best_res.objective_j:
                        best_res = res
                    if evals_used >= 3 and self.adapter.early_stop_pass(best_res, batch):
                        stop_reason = "early_stop"
                        break

            if len(schedule) == 0:
                stop_reason = "empty_admitted"
            elif stop_reason == "budget_exhausted" and len(schedule) < budget_per_step:
                stop_reason = "admitted_exhausted"

            if self.uses_hard_screen or self.uses_penalty_screen:
                tot_skip += max(0, len(ref_keys) - ref_evald)

            if self.uses_policy:
                tu0 = time.perf_counter()
                for res in obs:
                    self.policy.add(
                        self._feat(ctx, res.action, verdicts.get(res.action.action_key)),
                        res.gate_passed, res.objective_j, res.verify_calls, is_offline=False,
                    )
                self.policy.refit()
                self.rank_train_ms += (time.perf_counter() - tu0) * 1e3

            if best_res is not None and best_res.proposed_state is not None:
                state = best_res.proposed_state
                resolved += 1
                self._consec_unresolved = 0
                accepted_key: Optional[Tuple[str, str]] = best_res.action.action_key
                # Per-step retention audit (honestly timed inside total_wall_ms — zero subtracted time!)
                ta0 = time.perf_counter()
                step_ret_viol += self.adapter.audit_retention(state)
                self.retention_audit_ms += (time.perf_counter() - ta0) * 1e3
            else:
                self._consec_unresolved += 1
                accepted_key = None

            trace.append((world.world_id, batch.obs_id, tuple(step_attempted), accepted_key, stop_reason))

        if self.uses_policy:
            tu1 = time.perf_counter()
            self.policy.decay_offline(0.75)
            self.rank_train_ms += (time.perf_counter() - tu1) * 1e3

        # Final terminal retention audit (honestly timed inside online_wall_ms!)
        ta_end = time.perf_counter()
        final_ret_viol = self.adapter.audit_retention(state)
        self.retention_audit_ms += (time.perf_counter() - ta_end) * 1e3

        self.online_wall_ms += (time.perf_counter() - t_world0) * 1e3

        ret_viol = final_ret_viol + step_ret_viol
        hp, lp = self.adapter.evaluate_probes(state, world)
        return {
            "world_id": world.world_id,
            "contradictions": contradictions,
            "resolved": resolved,
            "resolution_rate": resolved / max(1, contradictions),
            "heldout_pass_rate": hp,
            "limiting_pass_rate": lp,
            "retention_violations": ret_viol,
            "total_cand_evals": cand_evals,
            "cand_verif_calls": cand_verif,
            "incumbent_verif_calls": inc_verif,
            "total_verif_calls": cand_verif + inc_verif,
            "deferred_fraction": tot_def / max(1, tot_elig),
            "true_skip_fraction": tot_skip / max(1, tot_elig),
            "soundness_conflicts": self.soundness_conflicts,
            "cache_invalidations": self.screener.costs.invalidated_lookups,
            "contract_version_invalidations": self.screener.costs.contract_version_invalidations,
        }, trace

    def total_cost_breakdown_ms(self) -> Dict[str, float]:
        """Complete 100%-metered raw wall-clock breakdown (zero subtracted time; sum == total_wall_ms!)."""
        cert_ms = self.screener.costs.cert_cpu_us / 1e3
        chk_ms = self.screener.costs.proof_check_cpu_us / 1e3
        sub_online = cert_ms + chk_ms + self.rank_train_ms + self.verif_ms + self.retention_audit_ms
        other_step_ms = max(0.0, self.online_wall_ms - sub_online)
        tot = self.archive_ingest_ms + max(self.online_wall_ms, sub_online)
        return {
            "archive_ingest_ms": round(self.archive_ingest_ms, 3),
            "cert_ms": round(cert_ms, 3),
            "proof_check_ms": round(chk_ms, 3),
            "rank_train_ms": round(self.rank_train_ms, 3),
            "verif_ms": round(self.verif_ms, 3),
            "retention_audit_ms": round(self.retention_audit_ms, 3),
            "other_step_ms": round(other_step_ms, 3),
            "total_wall_ms": round(tot, 3),
        }
