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
    x: Optional[Tuple[float, float, float, float]]
    y: Optional[float]
    event_idx: int
    state: str = "UNSEEN"  # UNSEEN -> TRAIN | FRESH_ASSESS -> SPENT_ASSESS -> ARCHIVED_TRAIN_ONLY
    _raw_x: Optional[Tuple[object, ...]] = None
    _raw_y: Optional[object] = None

    def materialize(self) -> None:
        if self.x is None and self._raw_x is not None:
            self.x = tuple(float(v) for v in self._raw_x)  # type: ignore[assignment]
            self._raw_x = None
        if self.y is None and self._raw_y is not None:
            self.y = float(self._raw_y)  # type: ignore[arg-type]
            self._raw_y = None


def _row_uid_hash(row_uid: str) -> str:
    return hashlib.sha256(row_uid.encode("ascii")).hexdigest()


def _assess_data_sha256(X_val: np.ndarray, y_val: np.ndarray) -> str:
    digest = hashlib.sha256(X_val.tobytes(order="C"))
    digest.update(y_val.tobytes(order="C"))
    return digest.hexdigest()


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
    rel_pad: float = 0.05,
    abs_floor: float = 0.05,
) -> bool:
    """Return True iff any NEW TRAIN covariate falls outside ref_box + rel_pad*span + abs_floor."""
    X_new_train = np.asarray(X_new_train, dtype=np.float64)
    if X_new_train.shape[0] == 0:
        return False
    for j, (lo, hi) in enumerate(ref_box):
        margin = rel_pad * max(0.0, hi - lo) + abs_floor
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
        self._reserved_attempt_m: Optional[int] = None
        self._issued_attempt_ms: Set[int] = set()
        self._used_cert_uids: Set[str] = set()
        self._pending_assess_token: Optional[Tuple[Tuple[str, ...], str]] = None

    def archive_prior_spent_rows(self, current_event_idx: int) -> None:
        """Transition SPENT_ASSESS rows from strictly earlier events into ARCHIVED_TRAIN_ONLY."""
        for r in self.rows:
            if r.state == "SPENT_ASSESS" and r.event_idx < current_event_idx:
                r.materialize()
                r.state = "ARCHIVED_TRAIN_ONLY"
        self._fresh_assess_rows_current_event = []

    def ingest_batch(
        self,
        raw_rows: Sequence[Tuple[str, Tuple[object, ...], object]],
        event_idx: int,
        is_active_query: bool = False,
    ) -> Tuple[List[ObservationRow], List[ObservationRow], bool]:
        """Ingest a batch, split deterministically by SHA-256(row_uid) BEFORE reading any
        FRESH_ASSESS covariate or label values, and run TRAIN-only support-shift check."""
        self._pending_assess_token = None
        self._reserved_attempt_m = None
        if not is_active_query:
            self.archive_prior_spent_rows(event_idx)
        self.last_seen_event_idx = max(self.last_seen_event_idx, event_idx)

        # Validate unique row_uids WITHOUT touching covariate or label values!
        staged: List[Tuple[str, Tuple[object, ...], object]] = []
        for uid, x_tup, y_val in raw_rows:
            if uid in self._row_uid_set:
                raise ValueError(f"Duplicate row_uid {uid} in domain {self.domain_id}")
            self._row_uid_set.add(uid)
            staged.append((uid, x_tup, y_val))

        n = len(staged)
        new_obs: List[ObservationRow] = []
        if is_active_query or n < 18:
            for uid, x_tup, y_val in staged:
                row = ObservationRow(
                    row_uid=uid,
                    x=tuple(float(v) for v in x_tup),  # type: ignore[arg-type]
                    y=float(y_val),  # type: ignore[arg-type]
                    event_idx=event_idx,
                    state="TRAIN",
                )
                new_obs.append(row)
            new_train = list(new_obs)
            new_assess: List[ObservationRow] = []
        else:
            self.has_ever_received_abundant = True
            # Split strictly by SHA-256(row_uid) BEFORE touching FRESH_ASSESS values!
            ordered = sorted(staged, key=lambda item: _row_uid_hash(item[0]))
            n_tr = (2 * n) // 3
            new_train = []
            for uid, x_tup, y_val in ordered[:n_tr]:
                row = ObservationRow(
                    row_uid=uid,
                    x=tuple(float(v) for v in x_tup),  # type: ignore[arg-type]
                    y=float(y_val),  # type: ignore[arg-type]
                    event_idx=event_idx,
                    state="TRAIN",
                )
                new_train.append(row)
            new_assess = []
            for uid, x_tup, y_val in ordered[n_tr:]:
                # Keep FRESH_ASSESS raw values completely unread until single-use consumption!
                row = ObservationRow(
                    row_uid=uid,
                    x=None,
                    y=None,
                    event_idx=event_idx,
                    state="FRESH_ASSESS",
                    _raw_x=x_tup,
                    _raw_y=y_val,
                )
                new_assess.append(row)
            new_obs = new_train + new_assess

        # TRANSITIVE ISOLATION: Support-shift detection reads ONLY new_train covariates!
        # - If an active receipt exists: exact Appendix A.1 5% + 0.05 check against active_receipt.support_box.
        # - If no active receipt exists (e.g. prior epoch failed cert): detect major regime support jump
        #   (30% + 0.30) against current_epoch_train_box without spurious stationary-box flips.
        support_shifted = False
        if not is_active_query and new_train:
            X_new_tr = np.array([r.x for r in new_train], dtype=np.float64)
            if self.active_receipt is not None:
                if detect_train_support_shift(X_new_tr, self.active_receipt.support_box, rel_pad=0.05, abs_floor=0.05):
                    major_jump = detect_train_support_shift(
                        X_new_tr, self.active_receipt.support_box, rel_pad=0.30, abs_floor=0.30
                    )
                    support_shifted = True
                    self.increment_epoch(reset_train_window=major_jump)
            elif self.current_epoch_train_box is not None:
                if detect_train_support_shift(X_new_tr, self.current_epoch_train_box, rel_pad=0.30, abs_floor=0.30):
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
        self.active_receipt = None
        self._pending_assess_token = None
        self._reserved_attempt_m = None
        if reset_train_window:
            # Start new epoch training window at current row list end
            self._epoch_train_rows_start = len(self.rows)
            self.current_epoch_train_box = None

    def reserve_next_attempt_m(self) -> int:
        """Monotonically assign next attempt_m STRICTLY BEFORE inspecting ANY FRESH_ASSESS outcome."""
        if self._reserved_attempt_m is not None:
            raise RuntimeError(
                f"Attempt counter attempt_m={self._reserved_attempt_m} already reserved on domain={self.domain_id}"
            )
        self.attempt_m += 1
        self._reserved_attempt_m = self.attempt_m
        return self.attempt_m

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

    def current_train_uids_sha256(self) -> str:
        """Canonical SHA-256 of current TRAIN row_uids (for E2 cached residual provenance)."""
        _, _, uids = self.get_train_arrays()
        return hashlib.sha256("|".join(uids).encode("ascii")).hexdigest()

    def has_unspent_fresh_assess(self) -> bool:
        return bool(self._fresh_assess_rows_current_event) and all(
            r.state == "FRESH_ASSESS" for r in self._fresh_assess_rows_current_event
        )

    def consume_fresh_assess_once(self, event_idx: int) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
        """Single-use consumption of current event's FRESH_ASSESS rows -> SPENT_ASSESS.

        Materializes FRESH_ASSESS covariates/labels lazily here for the first and only time.
        Raises RuntimeError if called twice or if any row is already SPENT_ASSESS!
        """
        if self._fresh_assess_consumed_event_idx == event_idx:
            raise RuntimeError(
                f"Anti-adaptive-reuse violation: FRESH_ASSESS already consumed on domain={self.domain_id} event={event_idx}"
            )
        if not self._fresh_assess_rows_current_event:
            raise RuntimeError(f"No FRESH_ASSESS rows available on domain={self.domain_id} event={event_idx}")
        for r in self._fresh_assess_rows_current_event:
            if r.event_idx != event_idx:
                raise RuntimeError(f"FRESH_ASSESS row {r.row_uid} does not belong to event={event_idx}")
            if r.state != "FRESH_ASSESS":
                raise RuntimeError(f"Anti-adaptive-reuse violation: row {r.row_uid} is in state {r.state}, not FRESH_ASSESS")
        if self._reserved_attempt_m is None:
            self.reserve_next_attempt_m()
        ordered = sorted(self._fresh_assess_rows_current_event, key=lambda r: _row_uid_hash(r.row_uid))
        for r in ordered:
            r.materialize()
        X_val = np.array([r.x for r in ordered], dtype=np.float64)
        y_val = np.array([r.y for r in ordered], dtype=np.float64)
        uids = tuple(r.row_uid for r in ordered)
        # Immediately transition permanently to SPENT_ASSESS!
        for r in self._fresh_assess_rows_current_event:
            r.state = "SPENT_ASSESS"
        self._fresh_assess_consumed_event_idx = event_idx
        self._pending_assess_token = (uids, _assess_data_sha256(X_val, y_val))
        return X_val, y_val, uids

    def discard_pending_assess_without_cert(self) -> None:
        """Clear a consumed FRESH_ASSESS block when certification cannot run (e.g. aux_eval cap).
        Rows stay permanently SPENT_ASSESS and attempt_m remains monotonically consumed."""
        self._pending_assess_token = None
        self._reserved_attempt_m = None

    def attempt_certification(
        self,
        model: ModelState,
        X_val: np.ndarray,
        y_val: np.ndarray,
        val_uids: Tuple[str, ...],
        routing_digest: str,
        dependency_digests: Tuple[str, ...],
        authority_eligible: bool,
        increment_epoch_on_cert_commit: bool = False,
    ) -> Tuple[AssessmentReceipt, CertEvaluation]:
        """Enforce single-use issuance per FRESH_ASSESS UID block and pre-outcome attempt_m."""
        if self._pending_assess_token is None:
            raise RuntimeError(f"No consumed FRESH_ASSESS block pending on domain={self.domain_id}")
        expected_uids, expected_hash = self._pending_assess_token
        val_uids = tuple(val_uids)
        if val_uids != expected_uids or not self._used_cert_uids.isdisjoint(val_uids):
            raise RuntimeError(f"Invalid FRESH_ASSESS UIDs for pending block on domain={self.domain_id}")
        X_val = np.asarray(X_val, dtype=np.float64, order="C")
        y_val = np.asarray(y_val, dtype=np.float64, order="C")
        n = len(expected_uids)
        if X_val.shape != (n, 4) or y_val.shape != (n,) or _assess_data_sha256(X_val, y_val) != expected_hash:
            raise RuntimeError(f"Assessment data differs from consumed FRESH_ASSESS on domain={self.domain_id}")

        self._pending_assess_token = None
        self._used_cert_uids.update(val_uids)
        m = self._reserved_attempt_m
        if m is None or m in self._issued_attempt_ms:
            raise RuntimeError(f"No unissued attempt_m reserved on domain={self.domain_id}")
        self._reserved_attempt_m = None
        self._issued_attempt_ms.add(m)

        X_tr, _, _ = self.get_train_arrays()
        sbox = compute_train_support_box(X_tr)
        sbox_h = support_box_hash(sbox)

        y_pred = predict_decoded_model(model, X_val)
        cert_eval = evaluate_holdout_certification(y_val, y_pred, attempt_m=m)
        certified = bool(cert_eval.certified and authority_eligible and (not model.has_unresolved_orbit))
        if certified and increment_epoch_on_cert_commit:
            # Advance epoch strictly when a committed certification actually changes route/dependency
            self.domain_epoch_id += 1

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


# === Strictly Sanitized Public Prior Interface vs Sealed Post-Hoc Truth Specs ===
@dataclass(frozen=True)
class PublicPriorTemplateSpec:
    """Sanitized learner-facing prior template (ZERO truth, certificate, or regime fields)."""
    template_id: str
    template_version: str
    type_id: int
    role_hint: Tuple[int, ...]             # suggested covariate binding (structural only, ZERO params!)
    target_domain_hint: Optional[str] = None
    registered_scope: str = "high"         # 'low' or 'high'
    public_min_epoch: int = 0              # public applicability trigger (0=always, 1=post-shift epoch)
    public_max_epoch: Optional[int] = None  # optional public cap (e.g. 0 for low-epoch-only prior)
    release_event_idx: int = 0             # V6 §3.1 strict event-indexed release boundary

    def __post_init__(self) -> None:
        if "@" in self.template_id or "@" in self.template_version:
            raise ValueError(
                f"Character '@' reserved in template identity: ({self.template_id!r}, {self.template_version!r})"
            )


@dataclass(frozen=True)
class PublicPriorRelationSpec:
    """Sanitized learner-facing prior relation (ZERO truth, certificate, or regime fields)."""
    relation_id: str
    src_template_id: str
    tgt_template_id: str
    target_domain_hint: str
    registered_scope: str
    public_min_epoch: int = 0
    release_event_idx: int = 0             # V6 §3.1 strict event-indexed release boundary


@dataclass(frozen=True)
class PublicPriorPackage:
    """Sanitized learner-facing prior package (opaque package_id, ZERO private truth metadata)."""
    package_id: str = "empty"
    templates: Tuple[PublicPriorTemplateSpec, ...] = ()
    relations: Tuple[PublicPriorRelationSpec, ...] = ()

    @property
    def is_empty(self) -> bool:
        return len(self.templates) == 0 and len(self.relations) == 0


@dataclass(frozen=True)
class PriorTemplateSpec:
    """World-generator / post-hoc-ledger prior template (NEVER passed directly to learners!)."""
    template_id: str
    template_version: str
    type_id: int
    role_hint: Tuple[int, ...]
    target_domain_hint: Optional[str] = None
    registered_scope: str = "high"
    public_min_epoch: int = 0
    public_max_epoch: Optional[int] = None
    # Truth metadata (strictly sealed from learner; stripped by to_public())
    truth_is_valid_on_registered_scope: bool = False
    truth_validity_kind: str = "none"      # 'exact', 'limiting_scope', 'false', 'garbage'
    release_event_idx: int = 0

    def __post_init__(self) -> None:
        if "@" in self.template_id or "@" in self.template_version:
            raise ValueError(
                f"Character '@' reserved in template identity: ({self.template_id!r}, {self.template_version!r})"
            )

    def to_public(self) -> PublicPriorTemplateSpec:
        return PublicPriorTemplateSpec(
            template_id=self.template_id,
            template_version=self.template_version,
            type_id=self.type_id,
            role_hint=self.role_hint,
            target_domain_hint=self.target_domain_hint,
            registered_scope=self.registered_scope,
            public_min_epoch=self.public_min_epoch,
            public_max_epoch=self.public_max_epoch,
            release_event_idx=self.release_event_idx,
        )


@dataclass(frozen=True)
class PriorRelationSpec:
    """World-generator / post-hoc-ledger prior relation (NEVER passed directly to learners!)."""
    relation_id: str
    src_template_id: str
    tgt_template_id: str
    target_domain_hint: str
    registered_scope: str
    public_min_epoch: int = 0
    # Truth metadata (strictly sealed from learner; stripped by to_public())
    truth_is_valid: bool = False
    certified_false_rmse_lo: Optional[float] = None
    certified_false_method: Optional[str] = None
    release_event_idx: int = 0

    def to_public(self) -> PublicPriorRelationSpec:
        return PublicPriorRelationSpec(
            relation_id=self.relation_id,
            src_template_id=self.src_template_id,
            tgt_template_id=self.tgt_template_id,
            target_domain_hint=self.target_domain_hint,
            registered_scope=self.registered_scope,
            public_min_epoch=self.public_min_epoch,
            release_event_idx=self.release_event_idx,
        )


@dataclass(frozen=True)
class PriorPackage:
    """World-generator prior package; call to_public() or public_delta_for_event() at learner boundary."""
    package_id: str
    templates: Tuple[PriorTemplateSpec, ...] = ()
    relations: Tuple[PriorRelationSpec, ...] = ()

    @property
    def is_empty(self) -> bool:
        return len(self.templates) == 0 and len(self.relations) == 0

    def to_public(self) -> PublicPriorPackage:
        if self.is_empty:
            return PublicPriorPackage(package_id="empty", templates=(), relations=())
        return PublicPriorPackage(
            package_id="public_prior_pkg",
            templates=tuple(t.to_public() for t in self.templates),
            relations=tuple(r.to_public() for r in self.relations),
        )

    def public_delta_for_event(self, event_idx: int) -> PublicPriorPackage:
        """Return strictly the items released at exact event_idx (V6 §3.1)."""
        tmpls = tuple(t.to_public() for t in self.templates if t.release_event_idx == event_idx)
        rels = tuple(r.to_public() for r in self.relations if r.release_event_idx == event_idx)
        if not tmpls and not rels:
            return PublicPriorPackage(package_id="empty", templates=(), relations=())
        return PublicPriorPackage(package_id="public_prior_pkg", templates=tmpls, relations=rels)

    def public_prefix_for_event(self, event_idx: int) -> PublicPriorPackage:
        """Return strictly all items with release_event_idx <= event_idx (for G0 #15 checks)."""
        tmpls = tuple(t.to_public() for t in self.templates if t.release_event_idx <= event_idx)
        rels = tuple(r.to_public() for r in self.relations if r.release_event_idx <= event_idx)
        if not tmpls and not rels:
            return PublicPriorPackage(package_id="empty", templates=(), relations=())
        return PublicPriorPackage(package_id="public_prior_pkg", templates=tmpls, relations=rels)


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


def registered_scope_digest(registered_scope: str) -> str:
    """Canonical stable digest for a registered mathematical scope (V6 §2.1 E4 repair:
    renamed so u6_coding_and_eb.scope_guard_digest(model) is NEVER shadowed!)."""
    norm = str(registered_scope).strip()
    if not norm:
        raise ValueError("registered_scope must be non-empty")
    return hashlib.sha256(f"u6_registered_scope_v6|{norm}".encode("utf-8")).hexdigest()[:16]


class PriorQuarantineRegistry:
    """Enforces quarantine, event-indexed append-only releases, domain-scoped template
    retirement, strict domain-hint fit eligibility, and aligned robust MDL revocation.

    Accepts ONLY sanitized PublicPriorPackage (auto-strips PriorPackage if supplied in unit tests)
    so private truth/certificate/regime metadata NEVER exists inside any learner instance!
    """

    def __init__(self, package: PublicPriorPackage | PriorPackage) -> None:
        pub = package.to_public() if isinstance(package, PriorPackage) else package
        self.package: PublicPriorPackage = PublicPriorPackage("empty")
        self.templates_by_id: Dict[str, PublicPriorTemplateSpec] = {}
        self.templates_by_id_all: Dict[str, Tuple[PublicPriorTemplateSpec, ...]] = {}
        self.relations_by_id: Dict[str, PublicPriorRelationSpec] = {}
        # Scoped retirement keys: (template_id, domain_id, registered_scope_digest)
        self.retired_template_scopes: Set[Tuple[str, str, str]] = set()
        # Revoked directed relation edges: relation_id
        self.revoked_relations: Set[str] = set()
        # Assessed / unassessed relation telemetry log
        self.revocation_records: Dict[str, RevocationRecord] = {}
        self._max_ingested_release_idx: int = -1
        self.prior_snapshot_entries: Tuple[PriorSnapshotEntry, ...] = ()
        if not pub.is_empty:
            self._commit_package_atomic(pub, initial=True)

    def _commit_package_atomic(self, proposed_pkg: PublicPriorPackage, initial: bool = False) -> None:
        """Validate intra-batch uniqueness & prefix-monotone I_prior BEFORE publishing any state!"""
        seen_t: Set[Tuple[str, str]] = set()
        for t in proposed_pkg.templates:
            tk = (t.template_id, t.template_version)
            if tk in seen_t:
                raise ValueError(f"Duplicate prior template key {tk}")
            seen_t.add(tk)
        seen_r: Set[str] = set()
        for r in proposed_pkg.relations:
            if r.relation_id in seen_r:
                raise ValueError(f"Duplicate prior relation_id {r.relation_id!r}")
            seen_r.add(r.relation_id)

        new_entries = tuple(
            sorted(
                (
                    PriorSnapshotEntry(t.template_id, t.template_version, t.type_id, t.release_event_idx)
                    for t in proposed_pkg.templates
                ),
                key=lambda p: (p.release_event_idx, p.template_id, p.template_version),
            )
        )
        prev_entries = self.prior_snapshot_entries
        if not initial and prev_entries:
            if new_entries[: len(prev_entries)] != prev_entries:
                raise RuntimeError(
                    "Prefix-monotone I_prior invariant violated during release ingestion!"
                )
        new_t_by_id = {t.template_id: t for t in proposed_pkg.templates}
        by_id_all: Dict[str, List[PublicPriorTemplateSpec]] = {}
        for t in proposed_pkg.templates:
            by_id_all.setdefault(t.template_id, []).append(t)
        new_t_by_id_all = {tid: tuple(items) for tid, items in by_id_all.items()}
        new_r_by_id = {r.relation_id: r for r in proposed_pkg.relations}
        new_max_rel = self._max_ingested_release_idx
        if proposed_pkg.templates or proposed_pkg.relations:
            max_rel = max(
                [t.release_event_idx for t in proposed_pkg.templates]
                + [r.release_event_idx for r in proposed_pkg.relations]
            )
            new_max_rel = max(new_max_rel, max_rel)

        # Atomic publish ONLY after ALL validations pass!
        self.package = proposed_pkg
        self.templates_by_id = new_t_by_id
        self.templates_by_id_all = new_t_by_id_all
        self.relations_by_id = new_r_by_id
        self.prior_snapshot_entries = new_entries
        self._max_ingested_release_idx = new_max_rel

    def ingest_release(
        self,
        delta: PublicPriorPackage | PriorPackage,
        current_event_idx: int,
    ) -> None:
        """Strictly append newly released public templates/relations atomically without altering
        any existing revocation or retirement state (V6 §3.1). `current_event_idx` is REQUIRED
        so future releases (`release_event_idx > current_event_idx`) can NEVER bypass ingress!"""
        if not isinstance(current_event_idx, int) or isinstance(current_event_idx, bool) or current_event_idx < 0:
            raise ValueError(f"Non-negative integer current_event_idx is required; got {current_event_idx!r}")
        pub_delta = delta.to_public() if isinstance(delta, PriorPackage) else delta
        if pub_delta.is_empty:
            return
        existing_t_keys = {(t.template_id, t.template_version) for t in self.package.templates}
        existing_r_ids = {r.relation_id for r in self.package.relations}
        batch_t_keys: Set[Tuple[str, str]] = set()
        new_tmpls: List[PublicPriorTemplateSpec] = []
        for t in pub_delta.templates:
            tk = (t.template_id, t.template_version)
            if tk in existing_t_keys or tk in batch_t_keys:
                raise ValueError(f"Duplicate prior template release {tk}")
            if self._max_ingested_release_idx >= 0 and t.release_event_idx < self._max_ingested_release_idx:
                raise ValueError(
                    f"Non-monotone release_event_idx {t.release_event_idx} < {self._max_ingested_release_idx}"
                )
            if current_event_idx is not None and t.release_event_idx > current_event_idx:
                raise ValueError(
                    f"Future prior template release {tk} at release_event_idx={t.release_event_idx} > event={current_event_idx}"
                )
            batch_t_keys.add(tk)
            new_tmpls.append(t)
        batch_r_ids: Set[str] = set()
        new_rels: List[PublicPriorRelationSpec] = []
        for r in pub_delta.relations:
            if r.relation_id in existing_r_ids or r.relation_id in batch_r_ids:
                raise ValueError(f"Duplicate prior relation release {r.relation_id}")
            if self._max_ingested_release_idx >= 0 and r.release_event_idx < self._max_ingested_release_idx:
                raise ValueError(
                    f"Non-monotone relation release_event_idx {r.release_event_idx} < {self._max_ingested_release_idx}"
                )
            if current_event_idx is not None and r.release_event_idx > current_event_idx:
                raise ValueError(
                    f"Future prior relation release {r.relation_id} at release_event_idx={r.release_event_idx} > event={current_event_idx}"
                )
            batch_r_ids.add(r.relation_id)
            new_rels.append(r)
        pkg_id = "public_prior_pkg" if (self.package.templates or self.package.relations or new_tmpls or new_rels) else "empty"
        proposed = PublicPriorPackage(
            package_id=pkg_id,
            templates=self.package.templates + tuple(new_tmpls),
            relations=self.package.relations + tuple(new_rels),
        )
        self._commit_package_atomic(proposed, initial=False)

    def prior_snapshot_entries_for_event(self, current_event_idx: Optional[int] = None) -> Tuple[PriorSnapshotEntry, ...]:
        if current_event_idx is None:
            return self.prior_snapshot_entries
        return tuple(e for e in self.prior_snapshot_entries if e.release_event_idx <= current_event_idx)

    def is_template_retired(self, template_id: str, domain_id: str, registered_scope: str) -> bool:
        return (template_id, domain_id, registered_scope_digest(registered_scope)) in self.retired_template_scopes

    def retire_template_scoped(self, template_id: str, domain_id: str, registered_scope: str) -> None:
        """Retire template strictly for (template_id, domain_id, registered_scope_digest) — NEVER globally!"""
        self.retired_template_scopes.add((template_id, domain_id, registered_scope_digest(registered_scope)))

    def is_template_publicly_applicable(
        self,
        tmpl: PublicPriorTemplateSpec,
        domain_id: str,
        epoch_id: int,
        current_event_idx: Optional[int] = None,
    ) -> bool:
        """Strict Phase-2 fit eligibility (V6 §3.1): enforces release_event_idx <= t,
        scoped retirement, epoch window, AND strict target_domain_hint matching (when set)."""
        if current_event_idx is not None and tmpl.release_event_idx > current_event_idx:
            return False
        if self.is_template_retired(tmpl.template_id, domain_id, tmpl.registered_scope):
            return False
        if tmpl.target_domain_hint is not None and tmpl.target_domain_hint != domain_id:
            return False
        if epoch_id < tmpl.public_min_epoch:
            return False
        if tmpl.public_max_epoch is not None and epoch_id > tmpl.public_max_epoch:
            return False
        return True

    def active_domain_links(
        self,
        source_domain_id: str,
        current_event_idx: Optional[int] = None,
    ) -> Set[str]:
        """Per-relation retrieval-link eligibility (V6 §2.4 & §3.1): filters EACH relation
        individually by release_event_idx <= t, revocation, & target-template scoped retirement."""
        if self.package.is_empty:
            return set()
        by_tmpl: Dict[str, Set[str]] = {}
        active_rel_tmpls: Set[str] = set()
        for r in self.package.relations:
            if current_event_idx is not None and r.release_event_idx > current_event_idx:
                continue
            if r.relation_id in self.revoked_relations:
                continue
            if self.is_template_retired(r.tgt_template_id, r.target_domain_hint, r.registered_scope):
                continue
            # Require at least one already-released target template matching (tgt_template_id, registered_scope)
            # AND at least one already-released source template matching src_template_id!
            tgt_tmpls = self.matching_templates_for_relation(r)
            if not any(
                (current_event_idx is None or t.release_event_idx <= current_event_idx)
                and not self.is_template_retired(t.template_id, r.target_domain_hint, r.registered_scope)
                for t in tgt_tmpls
            ):
                continue
            src_tmpls = self.templates_by_id_all.get(r.src_template_id, ())
            if not any(
                (current_event_idx is None or t.release_event_idx <= current_event_idx)
                for t in src_tmpls
            ):
                continue
            by_tmpl.setdefault(r.tgt_template_id, set()).add(r.target_domain_hint)
            by_tmpl.setdefault(r.src_template_id, set()).add(r.target_domain_hint)
            active_rel_tmpls.add(r.tgt_template_id)
            active_rel_tmpls.add(r.src_template_id)
        for t in self.package.templates:
            if current_event_idx is not None and t.release_event_idx > current_event_idx:
                continue
            if t.target_domain_hint is None:
                continue
            if self.is_template_retired(t.template_id, t.target_domain_hint, t.registered_scope):
                continue
            if t.template_id in active_rel_tmpls:
                by_tmpl.setdefault(t.template_id, set()).add(t.target_domain_hint)
        linked: Set[str] = set()
        for doms in by_tmpl.values():
            if source_domain_id in doms and len(doms) >= 2:
                linked.update(d for d in doms if d != source_domain_id)
        return linked

    def matching_templates_for_relation(
        self, relation: PublicPriorRelationSpec | PriorRelationSpec
    ) -> Tuple[PublicPriorTemplateSpec, ...]:
        """Resolve all wire-addressable templates matching (tgt_template_id, registered_scope)
        independently of package template ordering."""
        candidates = self.templates_by_id_all.get(relation.tgt_template_id, ())
        return tuple(t for t in candidates if t.registered_scope == relation.registered_scope)

    def is_relation_publicly_applicable(
        self,
        relation: PublicPriorRelationSpec | PriorRelationSpec,
        domain_id: str,
        domain_epoch_id: int,
        target_template_version: Optional[str] = None,
        current_event_idx: Optional[int] = None,
    ) -> bool:
        if current_event_idx is not None and relation.release_event_idx > current_event_idx:
            return False
        targets = self.matching_templates_for_relation(relation)
        if target_template_version is not None:
            targets = tuple(t for t in targets if t.template_version == target_template_version)
        return (
            relation.target_domain_hint == domain_id
            and domain_epoch_id >= relation.public_min_epoch
            and relation.relation_id not in self.revoked_relations
            and not self.is_template_retired(relation.tgt_template_id, domain_id, relation.registered_scope)
            and any(
                self.is_template_publicly_applicable(t, domain_id, domain_epoch_id, current_event_idx=current_event_idx)
                for t in targets
            )
        )

    def active_relations_for_domain(
        self,
        domain_id: str,
        domain_epoch_id: int,
        current_event_idx: Optional[int] = None,
    ) -> List[PublicPriorRelationSpec]:
        return [
            r for r in self.package.relations
            if self.is_relation_publicly_applicable(r, domain_id, domain_epoch_id, current_event_idx=current_event_idx)
        ]

    def untested_relations_for_domain(
        self,
        domain_id: str,
        domain_epoch_id: int,
        current_event_idx: Optional[int] = None,
    ) -> List[PublicPriorRelationSpec]:
        return [
            r for r in self.active_relations_for_domain(domain_id, domain_epoch_id, current_event_idx=current_event_idx)
            if r.relation_id not in self.revocation_records
            or self.revocation_records[r.relation_id].status == "UNASSESSED"
        ]

    def evaluate_relation_revocation(
        self,
        relation: PublicPriorRelationSpec | PriorRelationSpec,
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
        target_template_version: Optional[str] = None,
    ) -> RevocationRecord:
        """Execute prospectively fixed 4-conjunct aligned robust MDL revocation (Appendix B.2)."""
        if not self.is_relation_publicly_applicable(
            relation, relation.target_domain_hint, domain_epoch_id,
            target_template_version=target_template_version, current_event_idx=event_idx,
        ):
            return self.mark_unassessed(relation, event_idx, "relation_scope_expired_at_epoch", fit_status)
        # Conjunct 1: MUST have terminated with status == 'OK' (zero truncation, zero abnormal exit!)
        if fit_status != "OK" or rel_model is None:
            return self.mark_unassessed(relation, event_idx, f"relation_fit_status_{fit_status}", fit_status)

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
            # Scoped retirement of the failed target template strictly on (template_id, domain_id, scope_guard_digest)
            self.retire_template_scoped(relation.tgt_template_id, relation.target_domain_hint, relation.registered_scope)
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

    def mark_unassessed(
        self, relation: PublicPriorRelationSpec | PriorRelationSpec, event_idx: int, reason: str,
        fit_status: str = "BUDGET_SKIP",
    ) -> RevocationRecord:
        rec = RevocationRecord(
            relation_id=relation.relation_id,
            target_domain=relation.target_domain_hint,
            registered_scope=relation.registered_scope,
            event_idx=event_idx,
            status="UNASSESSED",
            reason=reason,
            fit_status=fit_status,
        )
        if relation.relation_id not in self.revoked_relations:
            self.revocation_records[relation.relation_id] = rec
        return rec


def evaluate_prior_ledger(
    registry: PriorQuarantineRegistry,
    truth_package: Optional[PriorPackage],
) -> Dict[str, object]:
    """Post-hoc evaluator-side accounting of false-relation revocation & valid-prior destruction
    (computed strictly OUTSIDE learner engines against sealed truth_package)."""
    if truth_package is None or truth_package.is_empty or registry.package.is_empty:
        return {
            "false_relation_total": 0,
            "false_relation_revoked": 0,
            "false_relation_unassessed": 0,
            "valid_prior_total": 0,
            "valid_prior_destroyed": 0,
            "valid_exact_total": 0,
            "valid_exact_destroyed": 0,
            "valid_limiting_total": 0,
            "valid_limiting_destroyed": 0,
            "valid_relations_total": 0,
            "valid_relations_revoked": 0,
            "retired_template_scopes": sorted(list(registry.retired_template_scopes)),
            "revoked_relations": sorted(list(registry.revoked_relations)),
        }

    false_rels = [r for r in truth_package.relations if not r.truth_is_valid]
    false_revoked = sum(
        1 for r in false_rels
        if r.relation_id in registry.revocation_records
        and registry.revocation_records[r.relation_id].status == "REVOKED"
    )
    false_unassessed = sum(
        1 for r in false_rels
        if r.relation_id not in registry.revocation_records
        or registry.revocation_records[r.relation_id].status == "UNASSESSED"
    )

    valid_exact_total = 0
    valid_exact_destroyed = 0
    valid_lim_total = 0
    valid_lim_destroyed = 0
    for t in truth_package.templates:
        if not t.truth_is_valid_on_registered_scope:
            continue
        expected_sk = registered_scope_digest(t.registered_scope)
        destroyed = False
        for (tid, dom, sk) in registry.retired_template_scopes:
            if tid != t.template_id:
                continue
            if t.target_domain_hint is not None and dom != t.target_domain_hint:
                continue
            if sk != expected_sk:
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

    valid_rels = [r for r in truth_package.relations if r.truth_is_valid]
    valid_rels_revoked = sum(1 for r in valid_rels if r.relation_id in registry.revoked_relations)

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
        "retired_template_scopes": sorted(list(registry.retired_template_scopes)),
        "revoked_relations": sorted(list(registry.revoked_relations)),
    }
