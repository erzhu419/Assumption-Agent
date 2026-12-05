"""Isolated Prior Heritage Quarantine Registry & 5-State Lifecycle Machine for Hegel Machine U5.

Implements P0-06 & P0-04 (R2 amended):
- Completely isolated outside both `GlobalTheoryState` active tables and `AdaptiveFlat` active tables.
- 5 explicit states: `quarantined_prior`, `trial_grounded`, `verified_active`, `unsupported`, `retired`.
- Keyed strictly per `(template_id, version, scope_guard_digest, domain_id)`:
  * Registration grants ZERO incumbent, donor, or closure authority.
  * High-field failure retires ONLY the failing scope/instance; supported low-field instance stays intact.
  * New child templates or modified versions NEVER inherit prior assessment receipts.
- Strict decoupling of `(a_C, rho_C, s_C)`:
  * `a_C in {0, 1}`: discrete structural activation.
  * `rho_C in RHO_GRID`: numerical shrinkage (setting rho_C=0 does NOT disable structural activation).
  * `s_C`: lifecycle state / permission status.
- Tracks `valid_prior_destruction_count` and `false_relation_revocation_count` via post-hoc
  evaluation audits (zero hidden truth ever exposed during online execution).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
from hmac import compare_digest
import json
import math
from typing import Any, Iterable, Sequence

import numpy as np

from hegel_machine.u5.u5_manifest import (
    CERTIFIED_CLOSURE_MIN_BASE,
    PriorHeritagePackage,
    PriorRelationIR,
    PriorTemplateIR,
    RHO_GRID,
)
from .u5_shared_proposer import _decoded_guard_mask as _guard_clauses_match_mask

PRIOR_STATES: tuple[str, ...] = (
    "quarantined_prior",
    "trial_grounded",
    "verified_active",
    "unsupported",
    "retired",
)

RELATION_STATES: tuple[str, ...] = (
    "quarantined_relation",
    "verified_relation",
    "revoked_relation",
)


def compute_scope_guard_digest(guards: Sequence[dict[str, Any]] | None) -> str:
    """Canonical SHA-256 digest of decoded scope guard clauses (empty list -> 'global_unscoped')."""
    if not guards:
        canonical: list[dict[str, Any]] = []
    else:
        canonical = sorted(
            [
                {
                    "feature_idx": int(g["feature_idx"]),
                    "op": str(g["op"]),
                    "threshold": round(float(g["threshold"]), 8),
                }
                for g in guards
            ],
            key=lambda d: (d["feature_idx"], d["op"], d["threshold"]),
        )
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def compute_evidence_receipt_sha256(
    evidence_ids: Iterable[str],
    frozen_params_decoded: dict[str, float],
    assessment_summary: dict[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 receipt binding frozen decoded parameters to assessment evidence."""
    payload = json.dumps(
        {
            "evidence_ids": sorted(str(e) for e in evidence_ids),
            "frozen_params_decoded": {
                str(k): float(v) for k, v in sorted(frozen_params_decoded.items())
            },
            "assessment_summary": assessment_summary or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PriorInstanceKey:
    """Unique scope- and version-bound key for a prior template instance."""

    template_id: str
    version: int
    scope_guard_digest: str
    domain_id: str


@dataclass(frozen=True)
class ValidPriorTruthUnit:
    """Sealed evaluation rows on which a particular domain/version binding is valid."""

    template_id: str
    version: int
    domain_id: str
    valid_x: np.ndarray
    expected_scope_guard_digest: str | None = None

    def overlaps_retirement(self, rec: PriorInstanceRecord, global_digest: str) -> bool:
        key = rec.key
        if (key.template_id, key.version, key.domain_id) != (self.template_id, self.version, self.domain_id):
            return False
        if key.scope_guard_digest == global_digest:
            return True
        if rec.scope_guards is not None:
            return bool(np.any(_guard_clauses_match_mask(rec.scope_guards, self.valid_x)))
        return self.expected_scope_guard_digest is not None and key.scope_guard_digest == self.expected_scope_guard_digest


@dataclass(frozen=True)
class AssessmentReceipt:
    """Immutable scoped promotion certificate bound to exact template, version, scope, evidence, and domains."""

    template_id: str
    version: int
    scope_guard_digest: str
    evidence_receipt_sha256: str
    domain_set: frozenset[str]
    assessed_n: int
    assessment_rmse: float
    tolerance: float
    passed: bool
    evidence_ids: frozenset[str] = frozenset()
    n_target: int = 0
    k_free: int = 0

    @classmethod
    def for_assessment(
        cls,
        key: PriorInstanceKey,
        *,
        evidence_ids: Iterable[str],
        frozen_params_decoded: dict[str, float],
        assessed_n: int,
        assessment_rmse: float,
        tolerance: float,
        n_target: int,
        k_free: int,
    ) -> AssessmentReceipt:
        """Issue a passing assessment receipt for the exact decoded trial assessed by the caller."""
        receipt = cls(
            template_id=key.template_id,
            version=key.version,
            scope_guard_digest=key.scope_guard_digest,
            evidence_receipt_sha256="",
            domain_set=frozenset({key.domain_id}),
            assessed_n=assessed_n,
            assessment_rmse=assessment_rmse,
            tolerance=tolerance,
            passed=True,
            evidence_ids=frozenset(str(e) for e in evidence_ids),
            n_target=n_target,
            k_free=k_free,
        )
        return replace(receipt, evidence_receipt_sha256=receipt._digest(frozen_params_decoded))

    def _digest(self, frozen_params_decoded: dict[str, float]) -> str:
        return compute_evidence_receipt_sha256(
            self.evidence_ids,
            frozen_params_decoded,
            {
                "template_id": self.template_id,
                "version": self.version,
                "scope_guard_digest": self.scope_guard_digest,
                "domain_set": sorted(self.domain_set),
                "assessed_n": self.assessed_n,
                "rmse": self.assessment_rmse,
                "tolerance": self.tolerance,
                "passed": self.passed,
                "n_target": self.n_target,
                "k_free": self.k_free,
            },
        )

    def matches_key(self, key: PriorInstanceKey) -> bool:
        return (
            self.passed
            and self.template_id == key.template_id
            and self.version == key.version
            and self.scope_guard_digest == key.scope_guard_digest
            and key.domain_id in self.domain_set
            and bool(self.evidence_receipt_sha256)
        )

    def matches_assessment(self, key: PriorInstanceKey, frozen_params_decoded: dict[str, float] | None) -> bool:
        return (
            frozen_params_decoded is not None
            and all(math.isfinite(v) for v in frozen_params_decoded.values())
            and self.matches_key(key)
            and bool(self.evidence_ids)
            and 0 < self.assessed_n <= self.n_target
            and self.k_free >= 0
            and math.isfinite(self.assessment_rmse)
            and self.assessment_rmse >= 0.0
            and math.isfinite(self.tolerance)
            and self.tolerance > 0.0
            and compare_digest(self.evidence_receipt_sha256, self._digest(frozen_params_decoded))
        )


@dataclass
class PriorInstanceRecord:
    """State record for one `(template_id, version, scope_guard_digest, domain_id)` instance."""

    key: PriorInstanceKey
    s_c: str = "quarantined_prior"
    a_c: int = 0
    rho_c: float = 0.0
    frozen_params_decoded: dict[str, float] | None = None
    posterior_mean: tuple[float, ...] | None = None
    posterior_prec_sqrt: np.ndarray | None = None
    source_provenance_ids: frozenset[str] = field(default_factory=frozenset)
    assessment_receipt: AssessmentReceipt | None = None
    retirement_reason: str | None = None
    retirement_receipt_sha256: str | None = None
    unsupported_reason: str | None = None
    scope_guards: tuple[dict[str, Any], ...] | None = None


@dataclass
class RelationInstanceRecord:
    """Quarantine record for a candidate structural analogy / wormhole relation."""

    relation: PriorRelationIR
    s_c: str = "quarantined_relation"
    a_c: int = 0
    evidence_receipt_sha256: str | None = None
    revocation_reason: str | None = None


class PriorHeritageRegistry:
    """Isolated quarantine registry for external prior templates and candidate relations.

    Lives strictly outside both `GlobalTheoryState` active tables and `AdaptiveFlat` active
    tables. Guarantees zero premature incumbent, donor, or closure authority upon registration.
    """

    def __init__(self, prior_pkg: PriorHeritagePackage | None = None) -> None:
        self._package_id: str | None = None
        self._package_digest: str | None = None
        self._templates: dict[tuple[str, int], PriorTemplateIR] = {}
        self._relations: dict[str, RelationInstanceRecord] = {}
        self._instances: dict[PriorInstanceKey, PriorInstanceRecord] = {}
        self._verified_receipts: dict[tuple[PriorInstanceKey, str], PriorInstanceRecord] = {}
        self._deactivated_receipts: set[tuple[PriorInstanceKey, str]] = set()
        self._audit_log: list[dict[str, Any]] = []
        self.valid_prior_destruction_count: int = 0
        self.false_relation_revocation_count: int = 0

        if prior_pkg is not None:
            self.register_package(prior_pkg)

    @property
    def package_id(self) -> str | None:
        return self._package_id

    @property
    def package_digest(self) -> str | None:
        return self._package_digest

    @property
    def audit_log(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._audit_log)

    def register_package(self, prior_pkg: PriorHeritagePackage) -> None:
        """Register frozen external PriorHeritagePackage strictly in quarantined state."""
        self._package_id = prior_pkg.package_id
        self._package_digest = prior_pkg.canonical_digest()
        global_scope = compute_scope_guard_digest(None)

        for tpl in prior_pkg.templates:
            t_key = (tpl.template_id, int(tpl.version))
            self._templates[t_key] = tpl
            # Register template-level quarantine sentinel with ZERO authority
            inst_key = PriorInstanceKey(
                template_id=tpl.template_id,
                version=int(tpl.version),
                scope_guard_digest=global_scope,
                domain_id="__quarantine_unassigned__",
            )
            if inst_key not in self._instances:
                self._instances[inst_key] = PriorInstanceRecord(
                    key=inst_key,
                    s_c="quarantined_prior",
                    a_c=0,
                    rho_c=0.0,
                )

        for rel in prior_pkg.relations:
            if rel.relation_id not in self._relations:
                self._relations[rel.relation_id] = RelationInstanceRecord(
                    relation=rel,
                    s_c="quarantined_relation",
                    a_c=0,
                )

        self._audit_log.append(
            {
                "event": "register_package",
                "package_id": prior_pkg.package_id,
                "digest": self._package_digest,
                "n_templates": len(prior_pkg.templates),
                "n_relations": len(prior_pkg.relations),
            }
        )

    def register_template(self, tpl: PriorTemplateIR) -> None:
        """Register a single template (e.g., new version or child) strictly quarantined (zero inherited receipt)."""
        t_key = (tpl.template_id, int(tpl.version))
        self._templates[t_key] = tpl
        global_scope = compute_scope_guard_digest(None)
        inst_key = PriorInstanceKey(
            template_id=tpl.template_id,
            version=int(tpl.version),
            scope_guard_digest=global_scope,
            domain_id="__quarantine_unassigned__",
        )
        self._instances[inst_key] = PriorInstanceRecord(
            key=inst_key,
            s_c="quarantined_prior",
            a_c=0,
            rho_c=0.0,
            assessment_receipt=None,
        )
        self._audit_log.append(
            {
                "event": "register_template",
                "template_id": tpl.template_id,
                "version": int(tpl.version),
            }
        )

    def get_template(self, template_id: str, version: int) -> PriorTemplateIR | None:
        return self._templates.get((template_id, int(version)))

    def list_templates(self) -> tuple[PriorTemplateIR, ...]:
        return tuple(sorted(self._templates.values(), key=lambda t: (t.template_id, int(t.version))))

    def list_relations(self) -> tuple[PriorRelationIR, ...]:
        return tuple(
            rec.relation
            for _, rec in sorted(self._relations.items(), key=lambda kv: kv[0])
        )

    def get_instance(self, key: PriorInstanceKey) -> PriorInstanceRecord | None:
        return self._instances.get(key)

    def get_relation_record(self, relation_id: str) -> RelationInstanceRecord | None:
        return self._relations.get(relation_id)

    # -----------------------------------------------------------------
    # Lifecycle Transitions (5-State Machine)
    # -----------------------------------------------------------------

    def ground_trial(
        self,
        *,
        template_id: str,
        version: int,
        scope_guard_digest: str,
        domain_id: str,
        frozen_params_decoded: dict[str, float],
        source_provenance_ids: Iterable[str],
        posterior_mean: Sequence[float] | None = None,
        posterior_prec_sqrt: np.ndarray | None = None,
        rho_c: float = 0.0,
    ) -> PriorInstanceRecord:
        """Transition instance to `trial_grounded` with frozen decoded parameters prior to assessment.

        Refuses to re-activate an already `retired` instance at the exact same key.
        Never inherits an assessment receipt from another version, template, scope, or domain.
        """
        if (template_id, int(version)) not in self._templates:
            raise KeyError(f"Template ({template_id!r}, v{version}) is not registered in quarantine")
        if rho_c not in RHO_GRID:
            raise ValueError(f"rho_c={rho_c} not in frozen RHO_GRID {RHO_GRID}")

        key = PriorInstanceKey(
            template_id=template_id,
            version=int(version),
            scope_guard_digest=str(scope_guard_digest),
            domain_id=str(domain_id),
        )
        existing = self._instances.get(key)
        if existing is not None and existing.s_c == "retired":
            raise ValueError(f"Cannot ground already retired prior instance {key}")

        rec = PriorInstanceRecord(
            key=key,
            s_c="trial_grounded",
            a_c=0,  # Zero incumbent/donor/closure authority until promoted!
            rho_c=float(rho_c),
            frozen_params_decoded={str(k): float(v) for k, v in frozen_params_decoded.items()},
            posterior_mean=tuple(float(v) for v in posterior_mean) if posterior_mean is not None else None,
            posterior_prec_sqrt=(
                np.array(posterior_prec_sqrt, dtype=np.float64, copy=True)
                if posterior_prec_sqrt is not None
                else None
            ),
            source_provenance_ids=frozenset(str(e) for e in source_provenance_ids),
            assessment_receipt=None,  # Strictly zero inherited receipt
        )
        self._instances[key] = rec
        self._audit_log.append(
            {
                "event": "ground_trial",
                "key": key.__dict__,
                "rho_c": rec.rho_c,
                "n_provenance": len(rec.source_provenance_ids),
            }
        )
        return rec

    def promote_to_verified(
        self,
        key: PriorInstanceKey,
        receipt: AssessmentReceipt,
        *,
        rho_c: float | None = None,
    ) -> PriorInstanceRecord:
        """Promote a `trial_grounded` instance to `verified_active` ONLY with a matching immutable receipt."""
        rec = self._instances.get(key)
        if rec is None:
            raise KeyError(f"No prior instance found for key {key}")
        if rec.s_c == "retired":
            raise ValueError(f"Cannot promote retired instance {key}")
        if rec.s_c != "trial_grounded" and rec.s_c != "verified_active":
            raise ValueError(
                f"Instance {key} must be 'trial_grounded' before promotion, found state={rec.s_c!r}"
            )
        if rec.frozen_params_decoded is None:
            raise ValueError(f"Instance {key} lacks frozen decoded parameters")
        if not receipt.matches_assessment(key, rec.frozen_params_decoded):
            raise ValueError(
                f"AssessmentReceipt mismatch for {key} (identity, support, or frozen parameter digest mismatch): "
                f"receipt=({receipt.template_id}, "
                f"v{receipt.version}, scope={receipt.scope_guard_digest}, passed={receipt.passed}, "
                f"domains={sorted(receipt.domain_set)})"
            )
        if rho_c is not None:
            if rho_c not in RHO_GRID:
                raise ValueError(f"rho_c={rho_c} not in frozen RHO_GRID {RHO_GRID}")
            rec.rho_c = float(rho_c)

        rec.s_c = "verified_active"
        rec.a_c = 1
        rec.assessment_receipt = receipt
        receipt_key = (key, receipt.evidence_receipt_sha256)
        # The receipt binds assessment rows and parameters. Repeat assessments
        # can reach that same SHA through additional donor evidence.
        previous = self._verified_receipts.get(receipt_key)
        if previous is not None:
            rec.source_provenance_ids |= previous.source_provenance_ids
        self._deactivated_receipts.discard(receipt_key)
        self._verified_receipts[receipt_key] = PriorInstanceRecord(
            key=key,
            s_c="verified_active",
            a_c=1,
            rho_c=float(rec.rho_c),
            frozen_params_decoded=dict(rec.frozen_params_decoded),
            posterior_mean=tuple(rec.posterior_mean) if rec.posterior_mean is not None else None,
            posterior_prec_sqrt=(
                np.array(rec.posterior_prec_sqrt, dtype=np.float64, copy=True)
                if rec.posterior_prec_sqrt is not None
                else None
            ),
            source_provenance_ids=frozenset(rec.source_provenance_ids),
            assessment_receipt=receipt,
        )
        self._audit_log.append(
            {
                "event": "promote_to_verified",
                "key": key.__dict__,
                "evidence_receipt_sha256": receipt.evidence_receipt_sha256,
                "a_c": rec.a_c,
                "rho_c": rec.rho_c,
            }
        )
        return rec

    def mark_unsupported(self, key: PriorInstanceKey, reason: str) -> PriorInstanceRecord:
        """Mark an underdetermined/indistinguishable instance `unsupported` (NOT falsely retired!)."""
        rec = self._instances.get(key)
        if rec is None:
            rec = PriorInstanceRecord(key=key)
            self._instances[key] = rec
        if rec.s_c == "retired":
            raise ValueError(f"Cannot mark retired instance {key} as unsupported")
        rec.s_c = "unsupported"
        rec.a_c = 0
        rec.assessment_receipt = None
        rec.unsupported_reason = str(reason)
        self._audit_log.append(
            {
                "event": "mark_unsupported",
                "key": key.__dict__,
                "reason": rec.unsupported_reason,
            }
        )
        return rec

    def retire_instance(
        self,
        key: PriorInstanceKey,
        reason: str,
        evidence_receipt_sha256: str,
        *,
        scope_guards: Sequence[dict[str, Any]] | None = None,
    ) -> PriorInstanceRecord:
        """Empirically falsify and retire ONLY this exact `(template_id, version, scope_guard_digest, domain_id)`.

        Crucial invariant (R2): retiring a high-field instance NEVER retires a supported
        low-field instance of the same template!
        """
        normalized = None
        if scope_guards is not None:
            clauses = []
            for guard in scope_guards:
                try:
                    idx, op, threshold = int(guard["feature_idx"]), str(guard["op"]), float(guard["threshold"])
                    valid = (idx >= 0 and idx == float(guard["feature_idx"])
                             and op in ("<", "<=", ">", ">=") and math.isfinite(threshold))
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("Invalid retirement scope guard") from exc
                if not valid:
                    raise ValueError("Invalid retirement scope guard")
                clauses.append({"feature_idx": idx, "op": op, "threshold": threshold})
            normalized = tuple(clauses)
            if compute_scope_guard_digest(normalized) != key.scope_guard_digest:
                raise ValueError("Retirement scope guards do not match the instance scope digest")
        elif key.scope_guard_digest == compute_scope_guard_digest(()):
            normalized = ()
        rec = self._instances.get(key)
        if rec is None:
            rec = PriorInstanceRecord(key=key)
            self._instances[key] = rec
        if normalized is not None:
            rec.scope_guards = normalized
        rec.s_c = "retired"
        self._deactivate_receipts(rec)
        rec.rho_c = 0.0
        rec.retirement_reason = str(reason)
        rec.retirement_receipt_sha256 = str(evidence_receipt_sha256)
        self._audit_log.append(
            {
                "event": "retire_instance",
                "key": key.__dict__,
                "reason": rec.retirement_reason,
                "evidence_receipt_sha256": rec.retirement_receipt_sha256,
            }
        )
        return rec

    # -----------------------------------------------------------------
    # Decoupled (a_C, rho_C, s_C) Controls
    # -----------------------------------------------------------------

    def set_shrinkage(self, key: PriorInstanceKey, rho_c: float) -> PriorInstanceRecord:
        """Update numerical shrinkage `rho_C` ONLY (does NOT change structural activation `a_C` or state `s_C`)."""
        if rho_c not in RHO_GRID:
            raise ValueError(f"rho_c={rho_c} not in frozen RHO_GRID {RHO_GRID}")
        rec = self._instances.get(key)
        if rec is None:
            raise KeyError(f"No prior instance found for key {key}")
        rec.rho_c = float(rho_c)
        self._audit_log.append({"event": "set_shrinkage", "key": key.__dict__, "rho_c": rec.rho_c})
        return rec

    def _deactivate_receipts(self, rec: PriorInstanceRecord) -> None:
        rec.a_c = 0
        if rec.assessment_receipt is not None:
            self._deactivated_receipts.add((rec.key, rec.assessment_receipt.evidence_receipt_sha256))
        for receipt_key, history in self._verified_receipts.items():
            if receipt_key[0] == rec.key:
                history.a_c = 0
                self._deactivated_receipts.add(receipt_key)

    def set_structural_activation(self, key: PriorInstanceKey, a_c: int) -> PriorInstanceRecord:
        """Explicitly set discrete structural activation `a_C in {0, 1}`."""
        if a_c not in (0, 1):
            raise ValueError(f"a_c must be 0 or 1, got {a_c!r}")
        rec = self._instances.get(key)
        if rec is None:
            raise KeyError(f"No prior instance found for key {key}")
        if a_c == 0:
            self._deactivate_receipts(rec)
        else:
            if (
                rec.s_c != "verified_active"
                or rec.assessment_receipt is None
                or not rec.assessment_receipt.matches_assessment(key, rec.frozen_params_decoded)
            ):
                raise ValueError(f"Cannot set a_c=1 on unverified prior instance {key} (state={rec.s_c!r})")
            rec.a_c = 1
            receipt_key = (key, rec.assessment_receipt.evidence_receipt_sha256)
            self._deactivated_receipts.discard(receipt_key)
            history = self._verified_receipts.get(receipt_key)
            if history is not None:
                history.a_c = 1
        self._audit_log.append({"event": "set_structural_activation", "key": key.__dict__, "a_c": rec.a_c})
        return rec

    # -----------------------------------------------------------------
    # Relation / Wormhole Quarantine Lifecycle
    # -----------------------------------------------------------------

    def verify_relation(self, relation_id: str, evidence_receipt_sha256: str) -> RelationInstanceRecord:
        rec = self._relations.get(relation_id)
        if rec is None:
            raise KeyError(f"Unknown relation_id {relation_id!r}")
        if rec.s_c == "revoked_relation":
            raise ValueError(f"Cannot verify already revoked relation {relation_id!r}")
        rec.s_c = "verified_relation"
        rec.a_c = 1
        rec.evidence_receipt_sha256 = str(evidence_receipt_sha256)
        self._audit_log.append(
            {
                "event": "verify_relation",
                "relation_id": relation_id,
                "evidence_receipt_sha256": rec.evidence_receipt_sha256,
            }
        )
        return rec

    def revoke_relation(self, relation_id: str, reason: str, evidence_receipt_sha256: str) -> RelationInstanceRecord:
        rec = self._relations.get(relation_id)
        if rec is None:
            raise KeyError(f"Unknown relation_id {relation_id!r}")
        rec.s_c = "revoked_relation"
        rec.a_c = 0
        rec.revocation_reason = str(reason)
        rec.evidence_receipt_sha256 = str(evidence_receipt_sha256)
        self._audit_log.append(
            {
                "event": "revoke_relation",
                "relation_id": relation_id,
                "reason": rec.revocation_reason,
                "evidence_receipt_sha256": rec.evidence_receipt_sha256,
            }
        )
        return rec

    def is_relation_active(self, relation_id: str) -> bool:
        rec = self._relations.get(relation_id)
        return bool(rec is not None and rec.s_c == "verified_relation" and rec.a_c == 1)

    def is_relation_revoked(self, relation_id: str) -> bool:
        rec = self._relations.get(relation_id)
        return bool(rec is not None and rec.s_c == "revoked_relation" and rec.a_c == 0)

    def is_relation_eligible_for_trial(self, relation_id: str) -> bool:
        """True if relation is quarantined or verified (not revoked)."""
        rec = self._relations.get(relation_id)
        return bool(rec is not None and rec.s_c != "revoked_relation")

    # -----------------------------------------------------------------
    # Strict Authority Queries (Zero Premature Incumbent/Donor/Closure)
    # -----------------------------------------------------------------

    def has_incumbent_authority(self, key: PriorInstanceKey) -> bool:
        rec = self._instances.get(key)
        return bool(
            rec is not None
            and rec.s_c == "verified_active"
            and rec.a_c == 1
            and rec.assessment_receipt is not None
            and rec.assessment_receipt.matches_assessment(key, rec.frozen_params_decoded)
        )

    def has_donor_authority(self, key: PriorInstanceKey) -> bool:
        rec = self._instances.get(key)
        return bool(
            self.has_incumbent_authority(key)
            and rec is not None
            and rec.posterior_mean is not None
            and rec.posterior_prec_sqrt is not None
            and len(rec.source_provenance_ids) > 0
        )

    def has_closure_authority(self, key: PriorInstanceKey) -> bool:
        if not self.has_incumbent_authority(key):
            return False
        receipt = self._instances[key].assessment_receipt
        assert receipt is not None
        return receipt.n_target >= max(receipt.k_free + 2, CERTIFIED_CLOSURE_MIN_BASE)

    def is_retired(self, key: PriorInstanceKey) -> bool:
        rec = self._instances.get(key)
        return bool(rec is not None and rec.s_c == "retired")

    def discredited_template_keys(self, *, min_retired_domains: int = 2) -> tuple[tuple[str, int], ...]:
        """Return `(template_id, version)` pairs empirically falsified globally on >=2 domains with 0 verifications."""
        verified_tkeys: set[tuple[str, int]] = {
            (key.template_id, int(key.version))
            for key, rec in self._instances.items()
            if rec.s_c == "verified_active"
        }
        for key, _ in self._verified_receipts:
            verified_tkeys.add((key.template_id, int(key.version)))
        global_digest = compute_scope_guard_digest(())
        retired_domains: dict[tuple[str, int], set[str]] = {}
        for key, rec in self._instances.items():
            if rec.s_c == "retired" and (rec.scope_guards == () or key.scope_guard_digest == global_digest):
                tkey = (key.template_id, int(key.version))
                retired_domains.setdefault(tkey, set()).add(key.domain_id)
        return tuple(
            sorted(
                tkey
                for tkey, doms in retired_domains.items()
                if tkey not in verified_tkeys and len(doms) >= int(min_retired_domains)
            )
        )

    def _resolve_verified_record(
        self,
        key: PriorInstanceKey,
        receipt_sha256: str | None,
    ) -> PriorInstanceRecord | None:
        if not receipt_sha256:
            return None
        receipt_key = (key, str(receipt_sha256))
        if receipt_key in self._deactivated_receipts:
            return None
        cur = self._instances.get(key)
        if cur is None or cur.s_c != "verified_active" or cur.a_c != 1:
            return None
        if (
            cur.assessment_receipt is not None
            and cur.assessment_receipt.evidence_receipt_sha256 == receipt_sha256
            and cur.assessment_receipt.matches_assessment(key, cur.frozen_params_decoded)
        ):
            return cur
        hist = self._verified_receipts.get(receipt_key)
        if (
            hist is not None
            and hist.s_c == "verified_active"
            and hist.a_c == 1
            and hist.assessment_receipt is not None
            and hist.assessment_receipt.evidence_receipt_sha256 == receipt_sha256
            and hist.assessment_receipt.matches_assessment(key, hist.frozen_params_decoded)
        ):
            return hist
        return None

    def has_verified_receipt_authority(
        self,
        key: PriorInstanceKey,
        frozen_params_decoded: dict[str, float],
        receipt_sha256: str | None,
        *,
        closure: bool = False,
    ) -> bool:
        rec = self._resolve_verified_record(key, receipt_sha256)
        if rec is None or rec.assessment_receipt is None:
            return False
        if rec.frozen_params_decoded != frozen_params_decoded:
            return False
        if not rec.assessment_receipt.matches_assessment(key, frozen_params_decoded):
            return False
        if closure:
            receipt = rec.assessment_receipt
            return receipt.n_target >= max(receipt.k_free + 2, CERTIFIED_CLOSURE_MIN_BASE)
        return True

    def has_verified_donor_receipt_authority(
        self,
        key: PriorInstanceKey,
        receipt_sha256: str | None,
    ) -> bool:
        rec = self._resolve_verified_record(key, receipt_sha256)
        return bool(
            rec is not None
            and rec.posterior_mean is not None
            and rec.posterior_prec_sqrt is not None
            and len(rec.source_provenance_ids) > 0
        )

    def get_verified_receipt_provenance(
        self,
        key: PriorInstanceKey | None,
        receipt_sha256: str | None = None,
    ) -> frozenset[str]:
        if key is None:
            return frozenset()
        # Evidence remains attributable to its receipt after any lifecycle transition.
        rec = self._verified_receipts.get((key, receipt_sha256)) if receipt_sha256 else None
        if rec is None:
            rec = self._instances.get(key)
        if rec is None:
            return frozenset()
        receipt_ids = rec.assessment_receipt.evidence_ids if rec.assessment_receipt is not None else frozenset()
        return rec.source_provenance_ids | receipt_ids

    def active_verified_instances(self, domain_id: str | None = None) -> list[PriorInstanceRecord]:
        """Return ONLY instances with verified_active authority (empty right after registration!)."""
        out: list[PriorInstanceRecord] = []
        for key, rec in self._instances.items():
            if domain_id is not None and key.domain_id != domain_id:
                continue
            if self.has_incumbent_authority(key):
                out.append(rec)
        return out

    def get_transfer_prior(
        self,
        donor_key: PriorInstanceKey,
        target_evidence_ids: Iterable[str],
    ) -> tuple[tuple[float, ...] | None, np.ndarray | None, frozenset[str], str | None]:
        """Fetch grounded numerical prior `(mu_C, R_C, provenance_ids, block_reason)` from a verified donor.

        Enforces:
        1. Donor must hold verified donor authority (never unverified/quarantined/retired).
        2. Transitive provenance disjointness vs target_evidence_ids.
        """
        if not self.has_donor_authority(donor_key):
            return None, None, frozenset(), "donor_not_verified_or_ungrounded"
        rec = self._instances[donor_key]
        tgt_set = frozenset(str(e) for e in target_evidence_ids)
        if rec.source_provenance_ids & tgt_set:
            return None, None, rec.source_provenance_ids, "transitive_provenance_overlap"
        return rec.posterior_mean, rec.posterior_prec_sqrt, rec.source_provenance_ids, None

    # -----------------------------------------------------------------
    # Post-Hoc Evaluation Audit Counters (Never Exposed Online!)
    # -----------------------------------------------------------------

    def record_valid_prior_destruction(self, count: int = 1) -> None:
        self.valid_prior_destruction_count += int(max(0, count))

    def record_false_relation_revocation(self, count: int = 1) -> None:
        self.false_relation_revocation_count += int(max(0, count))

    def audit_against_ground_truth(
        self,
        *,
        valid_template_scopes: Iterable[tuple[str, str]] = (),
        valid_prior_keys: Iterable[PriorInstanceKey] | None = None,
        valid_prior_regions: Iterable[ValidPriorTruthUnit] | None = None,
        false_relation_ids: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Post-hoc evaluator helper computing valid-prior destruction and false-relation revocation counts.

        `valid_template_scopes`: iterable of `(template_id, scope_guard_digest)` pairs that are genuinely valid
        and MUST NOT be falsely retired.
        `valid_prior_keys`: exact domain/version/scope truth units, in place of the legacy scope pairs.
        `valid_prior_regions`: count each unit once if any retirement covers any of its valid rows.
        `false_relation_ids`: iterable of `relation_id` strings that are genuinely false analogies
        and SHOULD be revoked.
        """
        if valid_prior_regions is not None:
            units = tuple(valid_prior_regions)
            valid_total = len(units)
            global_digest = compute_scope_guard_digest(())
            retired = [rec for rec in self._instances.values() if rec.s_c == "retired"]
            destroyed = sum(any(unit.overlaps_retirement(rec, global_digest) for rec in retired) for unit in units)
        elif valid_prior_keys is not None:
            valid_set = set(valid_prior_keys)
            valid_total = len(valid_set)
            destroyed = sum(1 for key in valid_set if self.is_retired(key))
        else:
            valid_set = set(valid_template_scopes)
            valid_total = len(valid_set)
            destroyed = len(valid_set & {
                (key.template_id, key.scope_guard_digest) for key, rec in self._instances.items()
                if rec.s_c == "retired"
            })

        false_rel_set = set(false_relation_ids)
        revoked_false = sum(
            1 for rid in false_rel_set if self.is_relation_revoked(rid)
        )

        self.valid_prior_destruction_count = destroyed
        self.false_relation_revocation_count = revoked_false
        return {
            "valid_prior_destruction_count": destroyed,
            "valid_prior_total": valid_total,
            "false_relation_revocation_count": revoked_false,
            "false_relation_total": len(false_rel_set),
        }
