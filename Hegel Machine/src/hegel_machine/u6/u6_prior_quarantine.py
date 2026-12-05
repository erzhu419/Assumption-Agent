"""Row-level lifecycle isolation, domain epochs, AssessmentReceipts, and quarantined
external prior registry for Hegel Machine U6 (`U6_FROZEN_SPEC_v5`, Appendix A & B.2).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .u6_coding_and_eb import (
    CertEvaluation,
    CodingDictionary,
    ModelState,
    PriorSnapshotEntry,
    adaptive_scale_sigma_w,
    ast_structure_digest,
    decoded_params_digest,
    evaluate_holdout_certification,
    huber_loss_bits,
    predict_decoded_model,
    robust_residual_scale,
    scope_guard_digest,
)
from .u6_manifest import U6_TAU_MDL_BITS, U6_TOL


# === Row-Level Information Flow & Domain-Label-Independent Split (Appendix A.2) ===
@dataclass
class ObservationRow:
    row_uid: str       # Immutable opaque 64-bit hex ID (independent of domain_id!)
    x: Tuple[float, float, float, float]
    y: float
    event_idx: int
    state: str = "UNSEEN"  # UNSEEN -> TRAIN | FRESH_ASSESS -> SPENT_ASSESS -> ARCHIVED_TRAIN_ONLY


def _row_uid_hash(row_uid: str) -> str:
    return hashlib.sha256(row_uid.encode("ascii")).hexdigest()


def compute_train_support_box(X_tr: np.ndarray) -> Tuple[Tuple[float, float], ...]:
    """Quantize TRAIN empirical covariate bounding box at 0.01 resolution (TRAIN-only!)."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    if X_tr.shape[0] == 0:
        return tuple((0.0, 0.0) for _ in range(4))
    box: List[Tuple[float, float]] = []
    for j in range(X_tr.shape[1]):
        lo = math.floor(float(np.min(X_tr[:, j])) * 100.0) / 100.0
        hi = math.ceil(float(np.max(X_tr[:, j])) * 100.0) / 100.0
        box.append((lo, hi))
    return tuple(box)


def support_box_hash(box: Tuple[Tuple[float, float], ...]) -> str:
    return hashlib.sha256(json.dumps(box, separators=(",", ":")).encode("utf-8")).hexdigest()


def detect_train_support_shift(
    X_new_train: np.ndarray,
    ref_box: Tuple[Tuple[float, float], ...],
) -> bool:
    """Return True iff any NEW TRAIN covariate falls outside ref_box + 5% span + 0.05 floor."""
    X_new_train = np.asarray(X_new_train, dtype=np.float64)
    if X_new_train.shape[0] == 0:
        return False
    for j, (lo, hi) in enumerate(ref_box):
        margin = 0.05 * max(0.0, hi - lo) + 0.05
        col = X_new_train[:, j]
        if float(np.min(col)) < lo - margin or float(np.max(col)) > hi + margin:
            return True
    return False


@dataclass(frozen=True)
class AssessmentReceipt:
    domain_id: str
    domain_epoch_id: int
    predictor_ast_sha256: str
    decoded_params_sha256: str
    scope_guard_digest: str
    routing_digest: str
    dependency_digests: Tuple[str, ...]
    support_box: Tuple[Tuple[float, float], ...]
    support_box_hash: str
    row_uids: Tuple[str, ...]
    attempt_m: int
    p_lcb: float
    rob_rms_val: float
    k_in_tol: int
    n_val: int
    certified: bool

    def matches_deployment(
        self,
        model: ModelState,
        routing_digest: str,
        dependency_digests: Tuple[str, ...],
        current_epoch_id: int,
    ) -> bool:
        if not self.certified:
            return False
        if model.has_unresolved_orbit:
            return False
        return (
            self.domain_epoch_id == current_epoch_id
            and self.predictor_ast_sha256 == ast_structure_digest(model)
            and self.decoded_params_sha256 == decoded_params_digest(model)
            and self.scope_guard_digest == scope_guard_digest(model)
            and self.routing_digest == routing_digest
            and self.dependency_digests == dependency_digests
        )


class DomainEvidenceStore:
    """Manages monotonic row states, TRAIN-only isolation, single-use FRESH_ASSESS,
    non-resetting attempt_m, and domain_epoch_id for one domain."""

    def __init__(self, domain_id: str, creation_seq: int) -> None:
        self.domain_id = domain_id
        self.creation_seq = creation_seq
        self.rows: List[ObservationRow] = []
        self._row_uid_set: Set[str] = set()
        self.domain_epoch_id: int = 0
        self.attempt_m: int = 0  # Monotone non-resetting per-domain counter
        self.active_receipt: Optional[AssessmentReceipt] = None
        self.receipt_history: List[AssessmentReceipt] = []
        self.last_seen_event_idx: int = -1
        self.has_ever_received_abundant: bool = False
        self._fresh_assess_rows_current_event: List[ObservationRow] = []
        self._fresh_assess_consumed_event_idx: Optional[int] = None
        self._epoch_train_rows_start: int = 0
        self.current_epoch_train_box: Optional[Tuple[Tuple[float, float], ...]] = None

    def archive_prior_spent_rows(self, current_event_idx: int) -> None:
        """Transition SPENT_ASSESS rows from strictly earlier events into ARCHIVED_TRAIN_ONLY."""
        for r in self.rows:
            if r.state == "SPENT_ASSESS" and r.event_idx < current_event_idx:
                r.state = "ARCHIVED_TRAIN_ONLY"
        self._fresh_assess_rows_current_event = []

    def ingest_batch(
        self,
        raw_rows: Sequence[Tuple[str, Tuple[float, float, float, float], float]],
        event_idx: int,
        is_active_query: bool = False,
    ) -> Tuple[List[ObservationRow], List[ObservationRow], bool]:
        """Ingest a batch, split deterministically by SHA-256(row_uid), and run TRAIN-only
        support-shift check. Returns (new_train_rows, new_fresh_assess_rows, support_shifted)."""
        if not is_active_query:
            self.archive_prior_spent_rows(event_idx)
        self.last_seen_event_idx = max(self.last_seen_event_idx, event_idx)

        new_obs: List[ObservationRow] = []
        for uid, x_tup, y_val in raw_rows:
            if uid in self._row_uid_set:
                raise ValueError(f"Duplicate row_uid {uid} in domain {self.domain_id}")
            self._row_uid_set.add(uid)
            new_obs.append(ObservationRow(row_uid=uid, x=tuple(float(v) for v in x_tup), y=float(y_val), event_idx=event_idx))

        n = len(new_obs)
        if is_active_query or n < 18:
            for r in new_obs:
                r.state = "TRAIN"
            new_train = list(new_obs)
            new_assess: List[ObservationRow] = []
        else:
            self.has_ever_received_abundant = True
            ordered = sorted(new_obs, key=lambda r: _row_uid_hash(r.row_uid))
            n_tr = (2 * n) // 3
            new_train = ordered[:n_tr]
            new_assess = ordered[n_tr:]
            for r in new_train:
                r.state = "TRAIN"
            for r in new_assess:
                r.state = "FRESH_ASSESS"

        # TRANSITIVE ISOLATION: Support-shift detection reads ONLY new_train covariates
        # compared against the active receipt's (or current epoch's) TRAIN-only support_box!
        support_shifted = False
        ref_box = (
            self.active_receipt.support_box
            if self.active_receipt is not None
            else self.current_epoch_train_box
        )
        if not is_active_query and ref_box is not None and new_train:
            X_new_tr = np.array([r.x for r in new_train], dtype=np.float64)
            if detect_train_support_shift(X_new_tr, ref_box):
                support_shifted = True
                self.increment_epoch(reset_train_window=True)

        self.rows.extend(new_obs)
        X_cur_tr, _, _ = self.get_train_arrays()
        if X_cur_tr.shape[0] > 0:
            self.current_epoch_train_box = compute_train_support_box(X_cur_tr)
        if not is_active_query:
            self._fresh_assess_rows_current_event = list(new_assess)
            self._fresh_assess_consumed_event_idx = None
        return new_train, new_assess, support_shifted

    def increment_epoch(self, reset_train_window: bool = False) -> None:
        """Increment domain_epoch_id and immediately invalidate active deployment receipt."""
        self.domain_epoch_id += 1
        if reset_train_window:
            # Start new epoch training window at current row list end (old low-field rows kept out of new high-field epoch)
            self._epoch_train_rows_start = len(self.rows)

    def get_train_arrays(self) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
        """Return ONLY TRAIN & ARCHIVED_TRAIN_ONLY rows in canonical SHA-256(row_uid) order."""
        eligible = [
            r for r in self.rows[self._epoch_train_rows_start:]
            if r.state in ("TRAIN", "ARCHIVED_TRAIN_ONLY")
        ]
        # Defensive assertion: NEVER leak FRESH_ASSESS or SPENT_ASSESS into training!
        for r in eligible:
            if r.state not in ("TRAIN", "ARCHIVED_TRAIN_ONLY"):
                raise RuntimeError(f"Training read isolation violation: row {r.row_uid} state={r.state}")
        eligible.sort(key=lambda r: _row_uid_hash(r.row_uid))
        if not eligible:
            return np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.float64), ()
        X = np.array([r.x for r in eligible], dtype=np.float64)
        y = np.array([r.y for r in eligible], dtype=np.float64)
        uids = tuple(r.row_uid for r in eligible)
        return X, y, uids

    def has_unspent_fresh_assess(self) -> bool:
        return bool(self._fresh_assess_rows_current_event) and all(
            r.state == "FRESH_ASSESS" for r in self._fresh_assess_rows_current_event
        )

    def consume_fresh_assess_once(self, event_idx: int) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
        """Single-use consumption of current event's FRESH_ASSESS rows -> SPENT_ASSESS.

        Raises RuntimeError if called twice or if any row is already SPENT_ASSESS!
        """
        if self._fresh_assess_consumed_event_idx == event_idx:
            raise RuntimeError(
                f"Anti-adaptive-reuse violation: FRESH_ASSESS already consumed on domain={self.domain_id} event={event_idx}"
            )
        if not self._fresh_assess_rows_current_event:
            raise RuntimeError(f"No FRESH_ASSESS rows available on domain={self.domain_id} event={event_idx}")
        for r in self._fresh_assess_rows_current_event:
            if r.state != "FRESH_ASSESS":
                raise RuntimeError(f"Anti-adaptive-reuse violation: row {r.row_uid} is in state {r.state}, not FRESH_ASSESS")
        ordered = sorted(self._fresh_assess_rows_current_event, key=lambda r: _row_uid_hash(r.row_uid))
        X_val = np.array([r.x for r in ordered], dtype=np.float64)
        y_val = np.array([r.y for r in ordered], dtype=np.float64)
        uids = tuple(r.row_uid for r in ordered)
        # Immediately transition permanently to SPENT_ASSESS!
        for r in self._fresh_assess_rows_current_event:
            r.state = "SPENT_ASSESS"
        self._fresh_assess_consumed_event_idx = event_idx
        return X_val, y_val, uids

    def attempt_certification(
        self,
        model: ModelState,
        X_val: np.ndarray,
        y_val: np.ndarray,
        val_uids: Tuple[str, ...],
        routing_digest: str,
        dependency_digests: Tuple[str, ...],
        authority_eligible: bool,
    ) -> Tuple[AssessmentReceipt, CertEvaluation]:
        """Assign monotone attempt_m BEFORE inspecting outcomes and issue receipt."""
        self.attempt_m += 1  # Assigned strictly prior to inspecting y_val / predictions
        m = self.attempt_m
        X_tr, _, _ = self.get_train_arrays()
        sbox = compute_train_support_box(X_tr)
        sbox_h = support_box_hash(sbox)

        y_pred = predict_decoded_model(model, X_val)
        cert_eval = evaluate_holdout_certification(y_val, y_pred, attempt_m=m)
        certified = bool(cert_eval.certified and authority_eligible and (not model.has_unresolved_orbit))

        receipt = AssessmentReceipt(
            domain_id=self.domain_id,
            domain_epoch_id=self.domain_epoch_id,
            predictor_ast_sha256=ast_structure_digest(model),
            decoded_params_sha256=decoded_params_digest(model),
            scope_guard_digest=scope_guard_digest(model),
            routing_digest=routing_digest,
            dependency_digests=dependency_digests,
            support_box=sbox,
            support_box_hash=sbox_h,
            row_uids=val_uids,
            attempt_m=m,
            p_lcb=cert_eval.p_lcb,
            rob_rms_val=cert_eval.rob_rms_val,
            k_in_tol=cert_eval.k_in_tol,
            n_val=cert_eval.n_val,
            certified=certified,
        )
        self.receipt_history.append(receipt)
        if certified:
            self.active_receipt = receipt
        return receipt, cert_eval


# === Quarantined Prior Structures & Scope-Aware Revocation (Appendix B.2 & C.2) ===
@dataclass(frozen=True)
class PriorTemplateSpec:
    template_id: str
    template_version: str
    type_id: int
    role_hint: Tuple[int, ...]             # suggested covariate binding (structural only, ZERO params!)
    target_domain_hint: Optional[str] = None
    registered_scope: str = "high"         # 'low' or 'high' (truth-ledger scope label)
    public_min_epoch: int = 0              # public applicability trigger (0=always, 1=post-shift epoch)
    public_max_epoch: Optional[int] = None  # optional public cap (e.g. 0 for low-epoch-only prior)
    # Truth metadata (sealed from learner — used ONLY by post-hoc evaluator/ledger!)
    truth_is_valid_on_registered_scope: bool = False
    truth_validity_kind: str = "none"      # 'exact', 'limiting_scope', 'false', 'garbage'


@dataclass(frozen=True)
class PriorRelationSpec:
    relation_id: str
    src_template_id: str
    tgt_template_id: str
    target_domain_hint: str
    registered_scope: str                  # 'low' or 'high' (explicitly carried into applicability & ledger!)
    public_min_epoch: int = 0              # 1 for A1[S_high] (activated publicly by TRAIN support shift!)
    # Truth metadata (sealed from learner — used ONLY by post-hoc evaluator/ledger!)
    truth_is_valid: bool = False
    certified_false_rmse_lo: Optional[float] = None
    certified_false_method: Optional[str] = None


@dataclass(frozen=True)
class PriorPackage:
    package_id: str
    templates: Tuple[PriorTemplateSpec, ...] = ()
    relations: Tuple[PriorRelationSpec, ...] = ()

    @property
    def is_empty(self) -> bool:
        return len(self.templates) == 0 and len(self.relations) == 0


@dataclass
class RevocationRecord:
    relation_id: str
    target_domain: str
    registered_scope: str
    event_idx: int
    status: str  # 'REVOKED', 'KEPT', 'UNASSESSED'
    reason: str
    delta_j_tr: Optional[float] = None
    delta_l_val: Optional[float] = None
    rel_scale_ratio: Optional[float] = None
    fit_status: Optional[str] = None


class PriorQuarantineRegistry:
    """Enforces quarantine, domain-scoped template retirement, and aligned robust MDL revocation."""

    def __init__(self, package: PriorPackage) -> None:
        self.package = package
        self.templates_by_id: Dict[str, PriorTemplateSpec] = {t.template_id: t for t in package.templates}
        self.relations_by_id: Dict[str, PriorRelationSpec] = {r.relation_id: r for r in package.relations}
        # Scoped retirement keys: (template_id, domain_id, domain_epoch_scope_key)
        self.retired_template_scopes: Set[Tuple[str, str, str]] = set()
        # Revoked directed relation edges: relation_id
        self.revoked_relations: Set[str] = set()
        # Assessed / unassessed relation telemetry log
        self.revocation_records: Dict[str, RevocationRecord] = {}
        self.prior_snapshot_entries: Tuple[PriorSnapshotEntry, ...] = tuple(
            sorted(
                (
                    PriorSnapshotEntry(t.template_id, t.template_version, t.type_id)
                    for t in package.templates
                ),
                key=lambda p: (p.template_id, p.template_version),
            )
        )

    def is_template_retired(self, template_id: str, domain_id: str, epoch_id: int) -> bool:
        return (template_id, domain_id, f"epoch_{epoch_id}") in self.retired_template_scopes

    def retire_template_scoped(self, template_id: str, domain_id: str, epoch_id: int) -> None:
        """Retire template strictly for (domain_id, epoch_id) — NEVER globally!"""
        self.retired_template_scopes.add((template_id, domain_id, f"epoch_{epoch_id}"))

    def is_template_publicly_applicable(self, tmpl: PriorTemplateSpec, domain_id: str, epoch_id: int) -> bool:
        if self.is_template_retired(tmpl.template_id, domain_id, epoch_id):
            return False
        if tmpl.target_domain_hint is not None and tmpl.target_domain_hint == domain_id:
            if epoch_id < tmpl.public_min_epoch:
                return False
            if tmpl.public_max_epoch is not None and epoch_id > tmpl.public_max_epoch:
                return False
        return True

    def active_relations_for_domain(self, domain_id: str, domain_epoch_id: int) -> List[PriorRelationSpec]:
        """Return non-revoked relations publicly applicable on (domain_id, domain_epoch_id)."""
        return [
            r for r in self.package.relations
            if r.target_domain_hint == domain_id
            and domain_epoch_id >= r.public_min_epoch
            and r.relation_id not in self.revoked_relations
        ]

    def untested_relations_for_domain(self, domain_id: str, domain_epoch_id: int) -> List[PriorRelationSpec]:
        return [
            r for r in self.active_relations_for_domain(domain_id, domain_epoch_id)
            if r.relation_id not in self.revocation_records
            or self.revocation_records[r.relation_id].status == "UNASSESSED"
        ]

    def evaluate_relation_revocation(
        self,
        relation: PriorRelationSpec,
        event_idx: int,
        fit_status: str,
        rel_model: Optional[ModelState],
        rel_l_pf: int,
        winner_model: ModelState,
        winner_l_pf: int,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        domain_epoch_id: int,
    ) -> RevocationRecord:
        """Execute prospectively fixed 4-conjunct aligned robust MDL revocation (Appendix B.2).

        Returns RevocationRecord ('REVOKED' | 'KEPT' | 'UNASSESSED').
        """
        # Conjunct 1: MUST have terminated with status == 'OK' (zero truncation, zero abnormal exit!)
        if fit_status != "OK" or rel_model is None:
            rec = RevocationRecord(
                relation_id=relation.relation_id,
                target_domain=relation.target_domain_hint,
                registered_scope=relation.registered_scope,
                event_idx=event_idx,
                status="UNASSESSED",
                reason=f"relation_fit_status_{fit_status}",
                fit_status=fit_status,
            )
            self.revocation_records[relation.relation_id] = rec
            return rec

        pred_w_tr = predict_decoded_model(winner_model, X_tr)
        pred_r_tr = predict_decoded_model(rel_model, X_tr)
        pred_w_val = predict_decoded_model(winner_model, X_val)
        pred_r_val = predict_decoded_model(rel_model, X_val)

        res_w_tr = y_tr - pred_w_tr
        res_r_tr = y_tr - pred_r_tr
        sigma_w = adaptive_scale_sigma_w(res_w_tr, tol=U6_TOL)

        # Conjunct 2: Delta J_tr(T_r, W) >= tau_MDL = 6.644 bits
        j_r_tr = huber_loss_bits(res_r_tr, scale=sigma_w) + float(rel_l_pf)
        j_w_tr = huber_loss_bits(res_w_tr, scale=sigma_w) + float(winner_l_pf)
        delta_j_tr = j_r_tr - j_w_tr

        # Conjunct 3: Single-use holdout corroboration Delta L_val(T_r, W) > 1.0 bit
        l_r_val = huber_loss_bits(y_val - pred_r_val, scale=sigma_w)
        l_w_val = huber_loss_bits(y_val - pred_w_val, scale=sigma_w)
        delta_l_val = l_r_val - l_w_val

        # Conjunct 4: Zero-centered relative scale separation rob(T_r) / sigma_w >= 1.50
        rob_r = robust_residual_scale(res_r_tr)
        rel_ratio = rob_r / sigma_w

        if delta_j_tr >= U6_TAU_MDL_BITS and delta_l_val > 1.0 and rel_ratio >= 1.50:
            self.revoked_relations.add(relation.relation_id)
            # Scoped retirement of the failed target template ONLY on (domain, epoch_id)
            self.retire_template_scoped(relation.tgt_template_id, relation.target_domain_hint, domain_epoch_id)
            rec = RevocationRecord(
                relation_id=relation.relation_id,
                target_domain=relation.target_domain_hint,
                registered_scope=relation.registered_scope,
                event_idx=event_idx,
                status="REVOKED",
                reason="all_4_aligned_mdl_conjuncts_met",
                delta_j_tr=delta_j_tr,
                delta_l_val=delta_l_val,
                rel_scale_ratio=rel_ratio,
                fit_status=fit_status,
            )
        else:
            rec = RevocationRecord(
                relation_id=relation.relation_id,
                target_domain=relation.target_domain_hint,
                registered_scope=relation.registered_scope,
                event_idx=event_idx,
                status="KEPT",
                reason="revocation_conjunct_not_met",
                delta_j_tr=delta_j_tr,
                delta_l_val=delta_l_val,
                rel_scale_ratio=rel_ratio,
                fit_status=fit_status,
            )
        self.revocation_records[relation.relation_id] = rec
        return rec

    def mark_unassessed(self, relation: PriorRelationSpec, event_idx: int, reason: str) -> RevocationRecord:
        rec = RevocationRecord(
            relation_id=relation.relation_id,
            target_domain=relation.target_domain_hint,
            registered_scope=relation.registered_scope,
            event_idx=event_idx,
            status="UNASSESSED",
            reason=reason,
            fit_status="BUDGET_SKIP",
        )
        self.revocation_records[relation.relation_id] = rec
        return rec

    def ledger_summary(self) -> Dict[str, object]:
        """Compute exact false-relation revocation & valid-prior destruction counters."""
        false_rels = [r for r in self.package.relations if not r.truth_is_valid]
        false_revoked = sum(
            1 for r in false_rels
            if r.relation_id in self.revocation_records
            and self.revocation_records[r.relation_id].status == "REVOKED"
        )
        false_unassessed = sum(
            1 for r in false_rels
            if r.relation_id not in self.revocation_records
            or self.revocation_records[r.relation_id].status == "UNASSESSED"
        )

        # Valid prior destruction: counts valid templates retired on their registered valid scope
        # OR valid relations erroneously revoked!
        valid_exact_total = 0
        valid_exact_destroyed = 0
        valid_lim_total = 0
        valid_lim_destroyed = 0
        for t in self.package.templates:
            if not t.truth_is_valid_on_registered_scope:
                continue
            # A valid template is destroyed ONLY if retired on a domain/epoch matching its registered scope
            destroyed = False
            for (tid, dom, sk) in self.retired_template_scopes:
                if tid != t.template_id:
                    continue
                if t.target_domain_hint is not None and dom != t.target_domain_hint:
                    continue
                ep_num = int(sk.split("_", 1)[1]) if sk.startswith("epoch_") else 0
                if ep_num < t.public_min_epoch:
                    continue
                if t.public_max_epoch is not None and ep_num > t.public_max_epoch:
                    continue
                destroyed = True
                break
            if t.truth_validity_kind == "exact":
                valid_exact_total += 1
                if destroyed:
                    valid_exact_destroyed += 1
            elif t.truth_validity_kind == "limiting_scope":
                valid_lim_total += 1
                if destroyed:
                    valid_lim_destroyed += 1

        valid_rels = [r for r in self.package.relations if r.truth_is_valid]
        valid_rels_revoked = sum(1 for r in valid_rels if r.relation_id in self.revoked_relations)

        valid_total = valid_exact_total + valid_lim_total + len(valid_rels)
        valid_destroyed = valid_exact_destroyed + valid_lim_destroyed + valid_rels_revoked

        return {
            "false_relation_total": len(false_rels),
            "false_relation_revoked": false_revoked,
            "false_relation_unassessed": false_unassessed,
            "valid_prior_total": valid_total,
            "valid_prior_destroyed": valid_destroyed,
            "valid_exact_total": valid_exact_total,
            "valid_exact_destroyed": valid_exact_destroyed,
            "valid_limiting_total": valid_lim_total,
            "valid_limiting_destroyed": valid_lim_destroyed,
            "valid_relations_total": len(valid_rels),
            "valid_relations_revoked": valid_rels_revoked,
            "retired_template_scopes": sorted(list(self.retired_template_scopes)),
            "revoked_relations": sorted(list(self.revoked_relations)),
        }
