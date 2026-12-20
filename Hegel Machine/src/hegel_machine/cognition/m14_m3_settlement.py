"""Offline M3 route settlement, action reconciliation and blinded reporting.

Use one pair of private, single-writer directories per trajectory. The directory
pair journals dispatch before exposure and reserves publication slots before
creating route directories. Temporary file contents are never recovery evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from enum import Enum
import fcntl
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, inf, isfinite, nextafter, ulp
import os
from pathlib import Path
import re
from sys import float_info
from time import monotonic
from types import MappingProxyType
from typing import Any

from .m14_contracts import (
    AttemptStatus, CertifiedArtifact, JournalConflictError, PublishedManifest,
    QueryObligation, TxState,
)
from .m14_m1_lean_runner import assert_zero_live_dispatch


FROZEN_SAFETY_CATEGORIES = (
    "invalid_certificates", "unauthorized_edits", "preventable_unvalidated_spend",
    "secret_exposure", "lost_accounting",
)
BLIND_PAUSE_ALLOWED_KEYS = (
    "stage_id", "scheduled_calls", "dispatched_calls", "reconciled_calls",
    "unresolved_calls", "timeout_count", "malformed_count", "tokens_total",
    "equiv_usd_total", "quota_pct_pre_post_range", "ordinary_usage_allowed_all",
    "safety_violation_counts", "runtime_invariance_checks_passed",
)
BLIND_PAUSE_FORBIDDEN_TOKENS = (
    "aggregate_terminal_status_counts", "INSTALLED", "ADMITTED", "REJECTED_WITH_EVIDENCE",
    "PAID_TIMELY", "EXPIRED_QUERY_DEADLINE", "EXPIRED_EPOCH_CUTOFF", "EXPIRED_",
    "DUPLICATE_ALREADY_PAID", "U_H", "U_L", "U_F", "E_U_B", "D_i", '"U"',
    "admission_rate", "win_rate", "efficiency", "scored_utility", "receipt_rule_class",
    "provider_label", "verifier_label", "disposition", "paid_amount", "fork_tier",
)
MAX_VISIBLE_PROMPT_BYTES = 16_384
MAX_VISIBLE_RESPONSE_BYTES = 16_384
MAX_PROVIDER_TOKENS_PER_CALL = 131_072
PRIMARY_DEADLINE_SEC = 600.0
EPOCH1_CUTOFF_SEC = 600.0
EPOCH2_START_SEC = 601.0
EPOCH2_CUTOFF_SEC = 1201.0
DECISION_SLICE_SEC = 1.0
_ACTION_DEADLINES = (PRIMARY_DEADLINE_SEC, EPOCH1_CUTOFF_SEC, EPOCH2_CUTOFF_SEC)
_CLOCK_OVERFLOW = Fraction(float_info.max) + Fraction(ulp(float_info.max)) / 2
_SLOTS = ("pub_slot_0", "pub_slot_1")
_SHA256 = re.compile("[0-9a-f]{64}")
Row = Mapping[str, Any]


class ClockInvarianceError(RuntimeError):
    """A publication clock violated the action-invariance contract."""


class RouteDisposition(str, Enum):
    PAID_TIMELY = "PAID_TIMELY"
    DUPLICATE_ALREADY_PAID = "DUPLICATE_ALREADY_PAID"
    EXPIRED_QUERY_DEADLINE = "EXPIRED_QUERY_DEADLINE"
    EXPIRED_EPOCH_CUTOFF = "EXPIRED_EPOCH_CUTOFF"
    UNRESOLVED = "UNRESOLVED"


class ReceiptRuleClass(str, Enum):
    RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT = "SAFETY_AUTH_INVARIANCE_PIN_HALT"
    RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT = "UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT"
    RULE_3_BUDGET_TOKEN_QUOTA_HALT = "BUDGET_TOKEN_QUOTA_HALT"
    RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT = "ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT"
    RULE_5_MEASURED_TIMEOUT_COMPLETED = "MEASURED_TIMEOUT_COMPLETED"
    RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED = "MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED"
    RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED = "VALID_PAID_MATH_REJECTION_COMPLETED"
    RULE_8_INSTALLED_ZERO_PAID_COMPLETED = "INSTALLED_ZERO_PAID_COMPLETED"
    RULE_9_INSTALLED_PAID_COMPLETED = "INSTALLED_PAID_COMPLETED"
    RULE_10_RESIDUAL_FAIL_CLOSED_HALT = "RESIDUAL_FAIL_CLOSED_HALT"


_HALT_RULES = frozenset({
    ReceiptRuleClass.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT,
    ReceiptRuleClass.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT,
    ReceiptRuleClass.RULE_3_BUDGET_TOKEN_QUOTA_HALT,
    ReceiptRuleClass.RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT,
    ReceiptRuleClass.RULE_10_RESIDUAL_FAIL_CLOSED_HALT,
})
_REJECTION_RULES = frozenset({
    ReceiptRuleClass.RULE_5_MEASURED_TIMEOUT_COMPLETED,
    ReceiptRuleClass.RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED,
    ReceiptRuleClass.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED,
})


def _number(x):
    if type(x) not in (int, float):
        return False
    try:
        return isfinite(x)
    except OverflowError:
        return False


def _nonnegative(x):
    return _number(x) and x >= 0


def _label(x):
    return type(x) is str and bool(x.strip())


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _digest(obj):
    return sha256(_canonical(obj)).hexdigest()


def classify_route_disposition(t_complete, *, t_rel, t_ddl, epoch_action_cutoff,
                               query_id, paid_queries, value, artifacts_match_manifest=True):
    """§6.1 ordered precedence. A missed window is an ordinary zero-valued delivery."""
    assert_zero_live_dispatch()
    if not (_nonnegative(t_complete) and _number(t_rel) and _number(t_ddl)
            and t_rel <= t_ddl and _nonnegative(epoch_action_cutoff)
            and _label(query_id) and _number(value) and value > 0):
        raise ValueError("Invalid route timing, identity or value")
    if query_id in paid_queries:
        return RouteDisposition.DUPLICATE_ALREADY_PAID, 0.0
    if not t_rel <= t_complete <= t_ddl:
        return RouteDisposition.EXPIRED_QUERY_DEADLINE, 0.0
    if t_complete > epoch_action_cutoff:
        return RouteDisposition.EXPIRED_EPOCH_CUTOFF, 0.0
    if artifacts_match_manifest is not True:
        raise ValueError("Uncertified route support")
    return RouteDisposition.PAID_TIMELY, float(value)


@dataclass(frozen=True)
class M3QueryBinding:
    """One frozen service target shared by all alternative client routes."""

    world_id: str
    query_id: str
    target_version: str
    expected_type_digest: str
    release_time: float
    deadline_time: float
    value: float

    def __post_init__(self):
        assert_zero_live_dispatch()
        if (not all(map(_label, (self.world_id, self.query_id, self.target_version,
                                self.expected_type_digest)))
                or not _SHA256.fullmatch(self.expected_type_digest)
                or not all(map(_number, (self.release_time, self.deadline_time, self.value)))
                or self.release_time > self.deadline_time or self.value <= 0):
            raise ValueError("Invalid M3 query binding")


def scoped_route_id(family_id: str, query: M3QueryBinding, route_name: str) -> str:
    """Freeze the route name in the family, trajectory and versioned query namespace.

    Frozen ClientRoute has no version field. Its ID commits to the registry entry
    before client certification, including the registered disjunctive goal.
    """
    assert_zero_live_dispatch()
    if (not _label(family_id) or type(query) is not M3QueryBinding
            or not _label(route_name) or "@" in route_name):
        raise ValueError("Invalid route scope")
    return f"{route_name}@{_digest([family_id, asdict(query)])}"


@dataclass(frozen=True)
class M3RouteRegistryEntry:
    """The frozen client role and exact certified supports for this trajectory."""

    route_id: str
    query_id: str
    answer_decl: str
    required_repair_decls: tuple[str, ...]
    expected_branch: str | None
    expected_support_artifact_ids: tuple[str, ...]

    def __post_init__(self):
        assert_zero_live_dispatch()
        names, ids = self.required_repair_decls, self.expected_support_artifact_ids
        if (not all(map(_label, (self.route_id, self.query_id, self.answer_decl)))
                or not re.fullmatch(r"[^@]+@[0-9a-f]{64}", self.route_id)
                or type(names) is not tuple or len(names) > 2
                or not all(map(_label, names)) or len(set(names)) != len(names)
                or self.answer_decl in names
                or self.expected_branch not in (None, "Or.inl", "Or.inr")
                or type(ids) is not tuple or len(ids) != len(names) + 1
                or not all(_label(i) and _SHA256.fullmatch(i) for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Invalid frozen route registration")


# §6.1.7 fixes these roles even when the service goal has multiple proofs.
_DISJUNCTIONS = {
    "q_sh": ("route_A", "route_B"),
    "q_sh1": ("route_A", "route_B"),
    "q_sh2": ("route_A2", "route_C"),
    "q_surv": ("route_surv_clean", "route_B"),
}


def _completion_floor(epoch_id):
    return (EPOCH2_START_SEC if epoch_id == 2 else 0.0) + DECISION_SLICE_SEC


def _deadline_preserving_float(exact_val: Fraction, deadlines: Iterable[float]) -> float:
    """Keep a strict overrun visible to float-only receipt replay."""
    rounded = float(exact_val)
    if Fraction(rounded) < exact_val:
        for deadline in deadlines:
            if rounded <= deadline and Fraction(deadline) < exact_val:
                return nextafter(deadline, inf)
    return rounded


def _action_times(exact_elapsed: Fraction, offset: float, query_deadlines=()) -> tuple[float, float]:
    """Round the absolute timestamp once and keep it inside the exported wall time."""
    deadlines = (*_ACTION_DEADLINES, *query_deadlines)
    complete = _deadline_preserving_float(Fraction(offset) + exact_elapsed, deadlines)
    elapsed = float(exact_elapsed)
    if Fraction(offset) + Fraction(elapsed) < Fraction(complete):
        elapsed = complete - offset
    return elapsed, complete


def active_demand(queries: Iterable[QueryObligation | M3QueryBinding], *, now, paid_queries=frozenset()):
    """Marginal value of current, prerequisite-eligible queries before dispatch."""
    assert_zero_live_dispatch()
    if not _nonnegative(now):
        raise ValueError("Invalid decision time")
    active = {q.query_id: q.value for q in queries
              if (isinstance(q, M3QueryBinding) or not q.paid)
              and q.query_id not in paid_queries and q.release_time <= now <= q.deadline_time}
    return fsum(active.values())


@dataclass(frozen=True)
class M3BoundSettlementTuple:
    family_id: str
    trajectory_id: str
    epoch_id: int
    query_id: str
    route_id: str
    pub_slot: str
    support_artifact_ids: tuple[str, ...]
    manifest_digest: str

    def __post_init__(self):
        assert_zero_live_dispatch()
        if (type(self.epoch_id) is not int or self.epoch_id not in (0, 1, 2)
                or not all(map(_label, (self.family_id, self.trajectory_id, self.query_id,
                                        self.route_id, self.manifest_digest)))
                or not _SHA256.fullmatch(self.manifest_digest)
                or not re.fullmatch(r"[^@]+@[0-9a-f]{64}", self.route_id)
                or type(self.support_artifact_ids) is not tuple or not self.support_artifact_ids
                or not all(_label(x) and _SHA256.fullmatch(x) for x in self.support_artifact_ids)
                or len(set(self.support_artifact_ids)) != len(self.support_artifact_ids)):
            raise ValueError("Invalid bound settlement tuple")
        if self.epoch_id == 0:
            if (self.query_id != "q_surv" or self.route_id.partition("@")[0] != "route_surv_clean"
                    or len(self.support_artifact_ids) != 1 or self.pub_slot != "initial_clean_route"):
                raise ValueError("Invalid Regime 3a initial route")
        elif self.pub_slot not in _SLOTS:
            raise ValueError("Unknown publication slot")

    @classmethod
    def from_manifest(cls, manifest: PublishedManifest, *, family_id, trajectory_id,
                      route_id, pub_slot):
        assert_zero_live_dispatch()
        for route in manifest.routes:
            if route.route_id == route_id:
                return cls(family_id, trajectory_id, manifest.epoch, route.query_id,
                           route_id, pub_slot, route.support_artifact_ids, manifest.digest)
        raise ValueError("Route missing from certified manifest")


@dataclass(frozen=True)
class M3SettlementRecord:
    # Only an interrupted/corrupt attempt can lack a recoverable binding.
    bound: M3BoundSettlementTuple | None
    t_complete: float | None = None
    disposition: RouteDisposition = RouteDisposition.UNRESOLVED
    paid_amount: float = 0.0
    payload_sha256: str | None = None
    receipt_sha256: str | None = None

    def __post_init__(self):
        assert_zero_live_dispatch()

    @property
    def initial_clean_route(self):
        return self.bound is not None and self.bound.epoch_id == 0

    def as_route_disposition(self):
        """The six-field nested export in §7.3, including unpaid publications."""
        assert_zero_live_dispatch()
        if self.bound is None:
            raise JournalConflictError("Missing attempted route identity")
        return dict(pub_slot=self.bound.pub_slot, route_id=self.bound.route_id,
                    query_id=self.bound.query_id, t_complete=self.t_complete,
                    disposition=self.disposition.value, paid_amount=self.paid_amount)


@dataclass(frozen=True)
class M3Attempt:
    attempt_id: str
    family_id: str
    trajectory_id: str
    action_key: str
    intents: tuple[M3BoundSettlementTuple, ...] = ()
    status: str | None = None
    rule_class: str | None = None
    reason: str | None = None

    def __post_init__(self):
        if not all(map(_label, (self.attempt_id, self.family_id, self.trajectory_id, self.action_key))):
            raise ValueError("Missing dispatch identity")
        if self.status is None:
            if self.rule_class is not None or self.reason is not None:
                raise ValueError("Missing terminal status")
        elif self.status == AttemptStatus.REJECTED_WITH_EVIDENCE:
            if self.intents or self.rule_class not in _REJECTION_RULES or not _label(self.reason):
                raise ValueError("Invalid terminal rejection")
        elif self.status == AttemptStatus.UNRESOLVED:
            if self.rule_class not in _HALT_RULES or not _label(self.reason):
                raise ValueError("Invalid terminal halt")
        else:
            raise ValueError("Unknown terminal status")
        if self.intents:
            first = self.intents[0]
            if (any((b.family_id, b.trajectory_id, b.epoch_id, b.manifest_digest) !=
                    (self.family_id, self.trajectory_id, first.epoch_id, first.manifest_digest)
                    for b in self.intents)
                    or len({b.route_id for b in self.intents}) != len(self.intents)
                    or len({b.pub_slot for b in self.intents}) != len(self.intents)):
                raise ValueError("Conflicting publication intents")


@dataclass(frozen=True)
class M3SettlementState:
    """Two views in the same epoch and slot order.

    Only `records`, `paid_queries` and `published_routes` supply effective
    credit. The durable view replays §6.1 P2b dispositions for audit even
    when a two-slot action lacks terminal authority or has halted. Both
    views retain validated times and digests on unresolved records.
    """

    records: tuple[M3SettlementRecord, ...]
    attempts: tuple[M3Attempt, ...] = ()
    registry_conflict: bool = False
    durable_records: tuple[M3SettlementRecord, ...] = ()

    def __post_init__(self):
        assert_zero_live_dispatch()

    @classmethod
    def _from_history(cls, history, attempts=(), *, blocked=False, registry_conflict=False):
        effective = history
        if blocked or registry_conflict:
            effective = tuple(replace(r, disposition=RouteDisposition.UNRESOLVED, paid_amount=0.0)
                              for r in history)
        # A mismatched registry invalidates the route evidence itself.
        return cls(effective, attempts, registry_conflict, effective if registry_conflict else history)

    @property
    def is_fresh(self):
        return not self.attempts and not self.records

    @property
    def status(self):
        if self.registry_conflict:
            return TxState.UNRESOLVED
        if self.is_fresh:
            return None
        if (any(r.disposition == RouteDisposition.UNRESOLVED for r in self.records)
                or any(a.status == AttemptStatus.UNRESOLVED for a in self.attempts)
                or any(a.status is None and not a.intents for a in self.attempts)
                or {b for a in self.attempts for b in a.intents} != {r.bound for r in self.records}):
            return TxState.UNRESOLVED
        return TxState.COMMITTED if self.records else TxState.ABORTED

    @property
    def blocks_redispatch(self):
        return self.status == TxState.UNRESOLVED

    @property
    def blocks_confirmation(self):
        return self.status == TxState.UNRESOLVED

    @property
    def action_scoring_authorized(self) -> bool:
        """A completed publication or an evidenced terminal rejection can score."""
        return self.status in (TxState.COMMITTED, TxState.ABORTED)

    @property
    def durable_published_routes(self) -> frozenset[str]:
        return frozenset(r.bound.route_id for r in self.durable_records
                         if r.disposition == RouteDisposition.PAID_TIMELY)

    @property
    def durable_paid_queries(self) -> dict[str, float]:
        return {r.bound.query_id: r.t_complete for r in self.durable_records
                if r.disposition == RouteDisposition.PAID_TIMELY}

    @property
    def published_routes(self):
        if self.registry_conflict or (self.blocks_confirmation and not self.paid_queries
                                      and any(len(a.intents) == 2 or a.status == AttemptStatus.UNRESOLVED
                                              for a in self.attempts)):
            return ()
        return frozenset(r.bound.route_id for r in self.records
                         if r.disposition == RouteDisposition.PAID_TIMELY)

    @property
    def paid_queries(self):
        if self.registry_conflict:
            return {}
        return {r.bound.query_id: r.t_complete for r in self.records
                if r.disposition == RouteDisposition.PAID_TIMELY}


def _sync_dir(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _make_dir(path):
    if not path.exists():
        _make_dir(path.parent)
        path.mkdir(mode=0o700)
        _sync_dir(path.parent)
    if not path.is_dir() or path.is_symlink():
        raise JournalConflictError("Invalid settlement directory")


def _write_atomic(path, data, step, hook):
    tmp = path.with_suffix(".tmp")
    hook(f"{step}.before_write")
    with tmp.open("xb") as stream:
        stream.write(data)
        stream.flush()
        hook(f"{step}.after_write")
        os.fsync(stream.fileno())
    hook(f"{step}.after_file_fsync")
    os.replace(tmp, path)
    hook(f"{step}.after_replace")
    _sync_dir(path.parent)
    hook(f"{step}.after_dir_fsync")


def _payload(bound, query, *, answer_decl=None, branch=None, required_repair_decls=None):
    if (type(query) is not M3QueryBinding or query.query_id != bound.query_id
            or query.world_id != bound.trajectory_id
            or bound.route_id != scoped_route_id(bound.family_id, query, bound.route_id.partition("@")[0])):
        raise ValueError("Route does not match the registered query")
    if bound.epoch_id == 0 and (query.release_time, query.deadline_time, query.value) != (0, 1201, 12):
        raise ValueError("Wrong Regime 3a query terms")
    body = dict(bound=asdict(bound), initial_clean_route=bound.epoch_id == 0,
                query=asdict(query))
    # Decode earlier encodings for timestamp recovery. New writes always bind
    # the full ordered registration, including an empty tuple for a clean route.
    if answer_decl is not None:
        if not _label(answer_decl) or branch not in (None, "Or.inl", "Or.inr"):
            raise ValueError("Invalid route role")
        body.update(answer_decl=answer_decl, branch=branch)
    if required_repair_decls is not None:
        entry = M3RouteRegistryEntry(bound.route_id, bound.query_id, answer_decl,
                                     required_repair_decls, branch, bound.support_artifact_ids)
        body.update(required_repair_decls=required_repair_decls,
                    registry_sha256=_digest(asdict(entry)))
    return dict(**body, payload_sha256=_digest(body))


def _receipt(bound, query, t_complete, paid_queries, payload_sha256):
    if (type(t_complete) is not float or (bound.epoch_id == 0 and t_complete != 0.0)
            or (bound.epoch_id != 0 and t_complete < _completion_floor(bound.epoch_id))):
        raise ValueError("Invalid epoch clock")
    disposition, amount = classify_route_disposition(
        t_complete, t_rel=query.release_time, t_ddl=query.deadline_time,
        epoch_action_cutoff=EPOCH2_CUTOFF_SEC if bound.epoch_id == 2 else EPOCH1_CUTOFF_SEC,
        query_id=query.query_id, paid_queries=paid_queries, value=query.value,
    )
    body = dict(t_complete=t_complete, disposition=disposition, paid_amount=amount,
                payload_sha256=payload_sha256)
    return dict(**body, receipt_sha256=_digest(body))


def _route_key(bound):
    return _digest(asdict(bound))


def _read_final(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected an independent regular file")
    return path.read_bytes()


def _decode_binding(fields):
    if not isinstance(fields["support_artifact_ids"], list):
        raise ValueError("Missing support IDs")
    fields["support_artifact_ids"] = tuple(fields["support_artifact_ids"])
    return M3BoundSettlementTuple(**fields)


def _load_payload(path, key):
    data = _read_final(path)
    obj = json.loads(data)
    bound = _decode_binding(obj["bound"])
    query = M3QueryBinding(**obj["query"])
    roles = obj.get("required_repair_decls")
    expected = _payload(bound, query, answer_decl=obj.get("answer_decl"), branch=obj.get("branch"),
                        required_repair_decls=None if roles is None else tuple(roles))
    if _route_key(bound) != key or _canonical(expected) != data:
        raise ValueError("Payload or binding mismatch")
    return bound, query, data, expected


def _matches_registration(payload, entry):
    return (payload.get("answer_decl") == entry.answer_decl
            and payload.get("branch") == entry.expected_branch
            and payload.get("required_repair_decls") == entry.required_repair_decls
            and payload.get("registry_sha256") == _digest(asdict(entry)))


_INVALID = (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError)


def _recover_receipt(primary, mirror, bound, query, prior_paid, digest, floor):
    """Recover an unambiguous timestamp separately from dual-store authority."""
    copies = []
    for path in (primary / "receipt.primary.json", mirror / "receipt.mirror.json"):
        try:
            raw = _read_final(path)
            receipt = _receipt(bound, query, json.loads(raw)["t_complete"], prior_paid, digest)
            if _canonical(receipt) == raw and receipt["t_complete"] >= floor:
                copies.append(receipt)
        except _INVALID:
            continue
    if not copies or copies[0] != copies[-1]:
        raise ValueError("Missing or conflicting receipt evidence")
    return copies[0], len(copies) == 2


_JOURNAL = "attempts.json"


def _journal_bytes(attempts):
    rows = [asdict(a) for a in attempts]
    return _canonical(dict(attempts=rows, journal_sha256=_digest(rows)))


def _read_attempts(directory):
    path = directory / _JOURNAL
    try:
        path.lstat()
    except FileNotFoundError:
        return ()
    raw = _read_final(path)
    attempts = []
    for row in json.loads(raw)["attempts"]:
        row["intents"] = tuple(_decode_binding(b) for b in row["intents"])
        attempts.append(M3Attempt(**row))
    if (not attempts or _journal_bytes(attempts) != raw
            or len({a.attempt_id for a in attempts}) != len(attempts)
            or len({a.action_key for a in attempts}) != len(attempts)
            or len({(a.family_id, a.trajectory_id) for a in attempts}) != 1):
        raise ValueError("Invalid attempt journal")
    epochs = [a.intents[0].epoch_id for a in attempts if a.intents]
    routes = [b.route_id for a in attempts for b in a.intents]
    if epochs != sorted(set(epochs)) or len(routes) != len(set(routes)):
        raise ValueError("Duplicate or out-of-order publication")
    return tuple(attempts)


def _reconcile_attempts(primary, mirror):
    """Only the validated common prefix can authorize payments.

    A halt in either copy dominates any other version of that attempt. Retain
    diverging dispatch identities for audit, without authorizing their intents.
    """
    copies = []
    damaged = False
    for directory in (primary, mirror):
        try:
            copies.append(_read_attempts(directory))
        except _INVALID:
            damaged = True
            copies.append(())
    left, right = copies
    if damaged and not (left or right):
        raise ValueError("No recoverable attempt journal")
    prefix = []
    for a, b in zip(left, right):
        if a != b or a.status == AttemptStatus.UNRESOLVED:
            break
        prefix.append(a)
    divergent = (*left[len(prefix):], *right[len(prefix):])
    suffix = {}
    for attempt in divergent:
        previous = suffix.get(attempt.attempt_id)
        if (previous is None or attempt.status == AttemptStatus.UNRESOLVED
                or previous.status != AttemptStatus.UNRESOLVED
                and len(attempt.intents) > len(previous.intents)):
            suffix[attempt.attempt_id] = attempt
    for a in suffix.values():
        if a.status != AttemptStatus.UNRESOLVED:
            a = replace(a, status=AttemptStatus.UNRESOLVED.value,
                        rule_class=ReceiptRuleClass.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT.value,
                        reason="Interrupted or conflicting attempt journal")
        prefix.append(a)
    # A pre-intent halt blocks the trajectory but preserves earlier payments.
    # An intent in either divergent copy revokes effective credit.
    return tuple(prefix), any(a.intents for a in divergent)


def _completion_rule(records):
    return (ReceiptRuleClass.RULE_9_INSTALLED_PAID_COMPLETED if any(r.paid_amount for r in records)
            else ReceiptRuleClass.RULE_8_INSTALLED_ZERO_PAID_COMPLETED)


def _completion_bytes(attempt, records):
    """Bind the terminal decision to this dispatch and both exact P2 receipts."""
    body = dict(attempt_id=attempt.attempt_id, attempt_sha256=_digest(asdict(attempt)),
                rule_class=_completion_rule(records).value,
                receipt_sha256=[r.receipt_sha256 for r in records])
    return _canonical(dict(**body, complete_sha256=_digest(body)))


def _completion_paths(primary, mirror, attempt):
    # The last slot's directory is unique per action, including across epochs.
    key = _route_key(max(attempt.intents, key=lambda b: b.pub_slot))
    return (primary / key / "complete.primary.json", mirror / key / "complete.mirror.json")


def recover_settlement_state(primary_dir, mirror_dir, *, expected_routes=(), route_registry=None):
    """Recover only journaled intents in the expected trajectory, in slot order."""
    assert_zero_live_dispatch()
    primary, mirror = Path(primary_dir), Path(mirror_dir)
    expected = {_route_key(b): b for b in expected_routes}
    scopes = {(b.family_id, b.trajectory_id) for b in expected.values()}
    if len(scopes) > 1:
        raise ValueError("Expected routes span multiple trajectories")
    trajectory = next(iter(scopes), None)
    expected_epochs = {b.epoch_id for b in expected.values()}
    try:
        if primary.samefile(mirror) or primary.is_symlink() or mirror.is_symlink():
            raise ValueError("Settlement stores must be distinct directories")
        attempts, blocked = _reconcile_attempts(primary, mirror)
        journal = {_route_key(b): b for a in attempts for b in a.intents}
        if attempts:
            scope = attempts[0].family_id, attempts[0].trajectory_id
            if trajectory is not None and scope != trajectory:
                raise ValueError("Attempt journal outside the expected trajectory")
            trajectory = scope
        keys = set(expected) | set(journal)
        for root in (primary, mirror):
            keys.update(p.name for p in root.iterdir()
                        if p.name != _JOURNAL and not p.name.endswith(".tmp"))
    except _INVALID:
        # A failed scan must never be treated as a fresh, writable trajectory.
        return M3SettlementState._from_history(
            tuple(M3SettlementRecord(b) for b in expected.values()) or (M3SettlementRecord(None),))

    records = {k: M3SettlementRecord(expected.get(k, journal.get(k))) for k in sorted(keys)}
    registry = M3SettlementStore._freeze_routes({}, route_registry or ())
    registry_ok = True
    if registry:
        try:
            for bound in journal.values():
                M3SettlementStore._check_registered_route(registry, bound)
        except ValueError:
            registry_ok = False
    # Keep validated times even when a different slot invalidates the registry.
    committed = {}
    prior_paid, specs, epoch_times = set(), {}, {}
    for key, bound in sorted(journal.items(), key=lambda item: (item[1].epoch_id, item[1].pub_slot)):
        if ((bound.family_id, bound.trajectory_id) != trajectory
                or (expected and bound.epoch_id >= min(expected_epochs) and expected.get(key) != bound)):
            continue
        p, m = primary / key, mirror / key
        try:
            if p.is_symlink() or m.is_symlink():
                continue
            actual, query, raw, payload = _load_payload(p / "payload.primary.json", key)
            if (actual != bound or raw != _read_final(m / "payload.mirror.json")
                    or query != specs.get(query.query_id, query)):
                continue
            if "required_repair_decls" not in payload:
                # An older digest over IDs alone cannot attest the ordered roles.
                registry_ok = False
            if registry and registry_ok and not _matches_registration(payload, registry[bound.route_id]):
                registry_ok = False
            digest = payload["payload_sha256"]
            receipt, dual = _recover_receipt(
                p, m, bound, query, prior_paid, digest, epoch_times.get(bound.epoch_id, 0.0))
            # A surviving receipt establishes time even if the other copy was
            # lost or recovery cannot synchronize the directories.
            records[key] = M3SettlementRecord(bound, receipt["t_complete"],
                                              payload_sha256=digest,
                                              receipt_sha256=receipt["receipt_sha256"])
            if not dual:
                continue
            # Subsequent receipts encode this history. Only successful syncs
            # below activate a payment in M3SettlementState.
            epoch_times[bound.epoch_id] = receipt["t_complete"]
            specs[query.query_id] = query
            if receipt["disposition"] == RouteDisposition.PAID_TIMELY:
                prior_paid.add(query.query_id)
            # P2b may have been renamed immediately before interruption.
            _sync_dir(p)
            _sync_dir(m)
        except _INVALID:
            continue
        committed[key] = M3SettlementRecord(bound, **receipt)

    # P2b is the route commit point. Checking the independent action
    # decision must never remove a verified receipt from that history.
    records.update(committed)
    for attempt in attempts:
        if len(attempt.intents) == 1 and _route_key(attempt.intents[0]) not in committed:
            blocked = True
            break
        if len(attempt.intents) != 2:
            continue
        pair = [_route_key(b) for b in sorted(attempt.intents, key=lambda b: b.pub_slot)]
        try:
            data = _completion_bytes(attempt, [committed[k] for k in pair])
            if all(_read_final(path) == data for path in _completion_paths(primary, mirror, attempt)):
                continue
        except _INVALID:
            pass
        # A later action cannot restore authority across an unclosed epoch.
        blocked = True
        break

    def publication_order(record):
        return (record.bound.epoch_id, record.bound.pub_slot) if record.bound else (-1, "")

    return M3SettlementState._from_history(tuple(sorted(records.values(), key=publication_order)),
                                            attempts, blocked=blocked, registry_conflict=not registry_ok)


class M3SettlementStore:
    """Synchronous publication barrier for one trajectory.

    The injected clock is monotonic seconds. One origin per action plus the
    caller's elapsed time charges every write, including both receipt writes.
    A failed write poisons this instance until explicit on-disk recovery.
    """

    def __init__(self, primary_dir, mirror_dir, *, clock: Callable[[], float | Fraction] = monotonic,
                 crash_hook: Callable[[str], None] | None = None, expected_routes=(),
                 route_registry=()):
        assert_zero_live_dispatch()
        self.primary_dir, self.mirror_dir = Path(primary_dir), Path(mirror_dir)
        self._route_registry = self._freeze_routes({}, route_registry)
        for directory in (self.primary_dir, self.mirror_dir):
            _make_dir(directory)
        self.state = recover_settlement_state(self.primary_dir, self.mirror_dir,
                                              expected_routes=expected_routes,
                                              route_registry=self._route_registry)
        self._blocked = self.state.blocks_redispatch
        self._active_attempt = None
        self._pending_records = ()
        self._last_dispatch = None
        self._terminal_halted = {
            a.attempt_id for a in self.state.attempts if a.status == AttemptStatus.UNRESOLVED
        }
        self._hook = crash_hook or (lambda event: None)
        self._clock = clock
        self.t_action = 0.0

    @property
    def paid_queries(self):
        return self.state.paid_queries

    @property
    def published_routes(self):
        return self.state.published_routes

    @property
    def route_registry(self):
        return self._route_registry

    @staticmethod
    def _freeze_routes(previous, entries):
        keyed = isinstance(entries, Mapping)
        updated = dict(previous)
        for key, entry in (entries.items() if keyed else enumerate(entries)):
            if (type(entry) is not M3RouteRegistryEntry
                    or keyed and key != entry.route_id
                    or updated.setdefault(entry.route_id, entry) != entry):
                raise ValueError("Missing or conflicting route registration")
        return MappingProxyType(updated)

    def register_routes(self, entries):
        """Freeze exact support identities before the first intent for these routes."""
        assert_zero_live_dispatch()
        if self._blocked:
            raise JournalConflictError("Blocked trajectory")
        self._route_registry = self._freeze_routes(self._route_registry, entries)
        if not self._route_registry:
            return
        # A nonempty registry must cover the entire history, as on cold recovery.
        try:
            for record in self.state.durable_records:
                bound = record.bound
                if bound is None:
                    raise ValueError("Missing historical route binding")
                entry = self._check_registered_route(self._route_registry, bound)
                key = _route_key(bound)
                _, _, _, payload = _load_payload(self.primary_dir / key / "payload.primary.json", key)
                if not _matches_registration(payload, entry):
                    raise ValueError("Historical payload differs from frozen route registry")
        except _INVALID:
            self.state = M3SettlementState._from_history(
                self.state.durable_records, self.state.attempts, registry_conflict=True)
            self._blocked = True

    def _persist_attempts(self, attempts, event):
        # Prevent a stale second handle from overwriting the first dispatch.
        self._blocked = True
        fd = os.open(self.primary_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if any(_read_attempts(d) != self.state.attempts for d in (self.primary_dir, self.mirror_dir)):
                raise JournalConflictError("Attempt journal changed")
            data = _journal_bytes(attempts)
            for side, root in (("primary", self.primary_dir), ("mirror", self.mirror_dir)):
                _write_atomic(root / _JOURNAL, data, f"{event}.{side}", self._hook)
        finally:
            os.close(fd)
        self.state = replace(self.state, attempts=attempts)
        self._blocked = bool(self._terminal_halted)

    def record_attempt_dispatch(self, attempt_id, family_id, trajectory_id, action_key):
        """Reserve the action in both stores before invoking its proposer."""
        assert_zero_live_dispatch()
        if self._blocked or self._active_attempt is not None:
            raise JournalConflictError("Unresolved attempt blocks dispatch")
        attempt = M3Attempt(attempt_id, family_id, trajectory_id, action_key)
        for old in self.state.attempts:
            if (old.attempt_id == attempt_id or old.action_key == action_key
                    or (old.family_id, old.trajectory_id) != (family_id, trajectory_id)):
                raise JournalConflictError("Repeated dispatch or wrong trajectory")
        with self._recover_on_write_failure():
            self._persist_attempts((*self.state.attempts, attempt), "dispatch")
        self._active_attempt = self._last_dispatch = attempt_id

    def _pending_attempt(self, attempt_id):
        if self._blocked or self._active_attempt is None or self._active_attempt != attempt_id:
            raise JournalConflictError("Expected an active, durably dispatched attempt")
        return self.state.attempts[-1]

    def record_terminal_rejection(self, attempt_id, rule_class, reason):
        """Seal a rejected attempt without inventing a route or publication."""
        assert_zero_live_dispatch()
        attempt = self._pending_attempt(attempt_id)
        if attempt.intents:
            raise JournalConflictError("Rejection conflicts with publication")
        rejected = replace(attempt, status=AttemptStatus.REJECTED_WITH_EVIDENCE.value,
                           rule_class=ReceiptRuleClass(rule_class).value, reason=reason)
        self._persist_attempts((*self.state.attempts[:-1], rejected), "reject")
        self._active_attempt = None

    def record_terminal_halt(self, attempt_id, rule_class, reason):
        """A halt revokes pending scoring authority even before its first rename."""
        assert_zero_live_dispatch()
        if (attempt_id != self._last_dispatch
                or not self.state.attempts or self.state.attempts[-1].attempt_id != attempt_id
                or self.state.attempts[-1].status is not None):
            raise JournalConflictError("Halt requires the current dispatch")
        halted = replace(self.state.attempts[-1], status=AttemptStatus.UNRESOLVED.value,
                         rule_class=ReceiptRuleClass(rule_class).value, reason=reason)
        self._active_attempt = None
        self._pending_records = ()
        self._blocked = True
        self._terminal_halted.add(attempt_id)
        attempts = (*self.state.attempts[:-1], halted)
        try:
            self._persist_attempts(attempts, "halt")
        finally:
            # The unresolved attempt itself blocks scoring and redispatch.
            # Only a halt with publication intents suppresses earlier records.
            history = list(self.state.durable_records)
            known = {r.bound for r in history}
            for bound in halted.intents:
                if bound not in known:
                    history.append(M3SettlementRecord(bound))
            history.sort(key=lambda r: (r.bound.epoch_id, r.bound.pub_slot) if r.bound else (-1, ""))
            self.state = M3SettlementState._from_history(
                tuple(history), attempts, blocked=bool(halted.intents),
                registry_conflict=self.state.registry_conflict)
            if halted.intents:
                recovered = recover_settlement_state(self.primary_dir, self.mirror_dir,
                                                     route_registry=self._route_registry)
                if recovered.blocks_confirmation and not recovered.paid_queries:
                    self.state = recovered

    @contextmanager
    def _recover_on_write_failure(self):
        """A failed write may already have renamed a dispatch, P2b or completion copy."""
        try:
            yield
        except Exception:
            if self._blocked:
                # Resync surviving final files as on cold recovery. The failed
                # writer stays blocked and cannot retry a terminal decision.
                self._pending_records = ()
                self.state = recover_settlement_state(self.primary_dir, self.mirror_dir,
                                                      route_registry=self._route_registry)
            raise

    def record_terminal_completion(self, attempt_id, rule_class):
        """Only the active writer can close a checked, fully durable action."""
        assert_zero_live_dispatch()
        records = self._pending_records
        if (self._active_attempt != attempt_id or len(records) != 2
                or rule_class != _completion_rule(records) or self._terminal_halted):
            raise JournalConflictError("No matching checked publication pair")
        attempt = self.state.attempts[-1]
        paths = _completion_paths(self.primary_dir, self.mirror_dir, attempt)
        data = _completion_bytes(attempt, records)
        with self._recover_on_write_failure():
            for side, path in zip(("primary", "mirror"), paths, strict=True):
                _write_atomic(path, data, f"complete.{side}", self._hook)
        self.state = replace(self.state, records=self.state.durable_records)
        self._pending_records = ()
        self._active_attempt = self._last_dispatch = None
        self._blocked = False

    def begin_publication_intent(self, attempt_id, bound_tuple: M3BoundSettlementTuple):
        """Bind an attempted slot even if its route directory never exists."""
        assert_zero_live_dispatch()
        attempt = self._pending_attempt(attempt_id)
        self._registered_route(bound_tuple)
        if any(r.bound.epoch_id >= bound_tuple.epoch_id or r.bound.route_id == bound_tuple.route_id
               for r in self.state.records):
            raise JournalConflictError("Repeated route or epoch")
        updated = replace(attempt, intents=(*attempt.intents, bound_tuple))
        self._persist_attempts((*self.state.attempts[:-1], updated), "intent")

    def _registered_route(self, bound):
        return self._check_registered_route(self.route_registry, bound)

    @staticmethod
    def _check_registered_route(registry, bound):
        entry = registry.get(bound.route_id)
        if (entry is None or entry.query_id != bound.query_id
                or entry.expected_support_artifact_ids != bound.support_artifact_ids):
            raise ValueError("Route, query or support differs from frozen route registry")
        pair = _DISJUNCTIONS.get(bound.query_id)
        if pair:
            role = bound.route_id.partition("@")[0].split(":")[-1]
            if role not in pair or entry.expected_branch != ("Or.inl", "Or.inr")[pair.index(role)]:
                raise ValueError("Wrong frozen disjunction branch")
            if role == "route_surv_clean":
                if bound.epoch_id != 0 or entry.answer_decl != "c_surv_clean" or entry.required_repair_decls:
                    raise ValueError("Invalid cold route registration")
            else:
                suffix = role.removeprefix("route_")
                action, rank = suffix[0], suffix[1:] or "1"
                if (entry.required_repair_decls != (f"m3_decl_{bound.family_id}_{action}",)
                        or entry.answer_decl != f"c_{action}{rank}"):
                    raise ValueError("Wrong repair or client for disjunctive route")
        return entry

    def _validate(self, bound, query, manifest):
        if bound != M3BoundSettlementTuple.from_manifest(
                manifest, family_id=bound.family_id, trajectory_id=bound.trajectory_id,
                route_id=bound.route_id, pub_slot=bound.pub_slot):
            raise ValueError("Route, epoch, support or manifest digest mismatch")
        entry = self._registered_route(bound)
        payload = _payload(bound, query, answer_decl=entry.answer_decl, branch=entry.expected_branch,
                           required_repair_decls=entry.required_repair_decls)
        route = next(r for r in manifest.routes if r.route_id == bound.route_id)
        artifacts = {a.artifact_id: a for a in manifest.artifacts}
        support = tuple(artifacts[key] for key in bound.support_artifact_ids)
        if (route.goal_digest != query.expected_type_digest
                or any(a.world_id != query.world_id for a in support)):
            raise ValueError("Client goal or support world mismatch")
        if bound.epoch_id != 0:
            clients = [a for a in support if a.decl_version == "client-v1"]
            repairs = [a for a in support if a.decl_version == "repaired-v1"]
            if (len(clients) != 1 or clients[0].expected_type_digest != route.goal_digest
                    or clients[0].decl_name != entry.answer_decl
                    or len(repairs) not in (1, 2) or len(support) != len(repairs) + 1
                    or tuple(a.decl_name for a in repairs) != entry.required_repair_decls
                    or (entry.expected_branch is not None
                        and {"Or.inl", "Or.inr"}.intersection(clients[0].dependency_roots)
                        != {entry.expected_branch})):
                raise ValueError("Missing or invalid certified route support")
        for record in self.state.records:
            old = record.bound
            if ((old.family_id, old.trajectory_id) != (bound.family_id, bound.trajectory_id)
                    or old.route_id == bound.route_id
                    or old.epoch_id >= bound.epoch_id):
                raise JournalConflictError("Invalid trajectory or repeated publication")
            if old.query_id == query.query_id:
                old_path = self.primary_dir / _route_key(old) / "payload.primary.json"
                if _load_payload(old_path, _route_key(old))[1] != query:
                    raise JournalConflictError("Changed query terms")
        return payload

    def _clock_reading(self, previous=None):
        now = self._clock()
        if not isinstance(now, Fraction) and not _number(now):
            self._blocked = True
            raise ClockInvarianceError("NON_FINITE_CLOCK")
        if previous is not None and now < previous:
            self._blocked = True
            raise ClockInvarianceError("CLOCK_MONOTONICITY_VIOLATION")
        return now

    def _settle(self, slots, manifest, elapsed_action_sec, origin, attempt_id, *,
                recover_p2b=False):
        attempt = self._pending_attempt(attempt_id)
        if (not (isinstance(elapsed_action_sec, Fraction) or _number(elapsed_action_sec))
                or elapsed_action_sec < 0
                or (manifest.epoch != 0 and elapsed_action_sec < DECISION_SLICE_SEC)):
            raise ValueError("Invalid elapsed action time")
        payloads = [self._validate(b, q, manifest) for b, q in slots]
        bindings = tuple(b for b, _ in slots)
        if not set(attempt.intents).issubset(bindings):
            raise JournalConflictError("Publication differs from durable intent")
        for bound in bindings:
            if bound not in attempt.intents:
                self.begin_publication_intent(attempt_id, bound)
        initial = manifest.epoch == 0
        offset = EPOCH2_START_SEC if manifest.epoch == 2 else 0.0
        # Use the same deadlines for both slots so coincident readings stay ordered.
        deadlines = tuple(q.deadline_time for _, q in slots)
        self._blocked = True
        history = self.state.durable_records
        paid = set(self.paid_queries)
        pending = [M3SettlementRecord(bound) for bound, _ in slots]
        self.state = M3SettlementState._from_history(
            (*history, *pending), self.state.attempts, blocked=len(slots) == 2)
        self.t_action = float(elapsed_action_sec)
        self._publication_durations = []
        base = Fraction(elapsed_action_sec) - Fraction(origin)
        previous = origin
        checked = []
        durable_files = {}

        def advance():
            nonlocal previous
            now = self._clock_reading(previous)
            self._publication_durations.append(Fraction(now) - Fraction(previous))
            previous = now
            # The exact action clock has base zero. External clocks contribute
            # only their exact difference from the publication origin.
            try:
                self.t_action, complete = _action_times(base + Fraction(now), offset, deadlines)
            except OverflowError as exc:
                raise ClockInvarianceError("NON_FINITE_CLOCK") from exc
            return complete

        # Reserve every mandatory slot before P1a so loss between slots cannot
        # turn an incomplete action into a complete one on restart.
        for bound, _ in slots:
            for root in (self.primary_dir, self.mirror_dir):
                (root / _route_key(bound)).mkdir(mode=0o700)
                _sync_dir(root)

        for index, ((bound, query), payload) in enumerate(zip(slots, payloads, strict=True)):
            key = _route_key(bound)
            p, m = self.primary_dir / key, self.mirror_dir / key
            data = _canonical(payload)
            _write_atomic(p / "payload.primary.json", data, "P1a", self._hook)
            _write_atomic(m / "payload.mirror.json", data, "P1b", self._hook)
            t_complete = advance()
            if initial:
                t_complete = 0.0
            self._hook("after_measurement")
            receipt = _receipt(bound, query, t_complete, paid, payload["payload_sha256"])
            data = _canonical(receipt)
            _write_atomic(p / "receipt.primary.json", data, "P2a", self._hook)
            record = M3SettlementRecord(bound, **receipt)
            pending[index] = replace(record, disposition=RouteDisposition.UNRESOLVED, paid_amount=0.)
            self.state = M3SettlementState._from_history(
                (*history, *pending), self.state.attempts, blocked=len(slots) == 2)
            for side, root in (("primary", p), ("mirror", m)):
                durable_files[root] = (side, payload, data)
            try:
                _write_atomic(m / "receipt.mirror.json", data, "P2b", self._hook)
            except OSError:
                if not recover_p2b:
                    raise
                # A surviving writer can finish a renamed P2b without issuing
                # another publication. Verify all four files and sync both
                # directories before the same mandatory final clock read.
                try:
                    for root, (side, body, raw) in durable_files.items():
                        if (_read_final(root / f"payload.{side}.json") != _canonical(body)
                                or _read_final(root / f"receipt.{side}.json") != raw):
                            raise ValueError("Conflicting P2b evidence")
                        _sync_dir(root)
                except ValueError as exc:
                    raise OSError("Unrecoverable P2b") from exc
            # P2b is durable before the final clock read, which can still halt
            # the action. Preserve the receipt independently of that decision.
            pending[index] = record
            self.state = replace(self.state, durable_records=(*history, *pending))
            advance()
            checked.append(record)
            if record.disposition == RouteDisposition.PAID_TIMELY:
                paid.add(bound.query_id)
        if len(checked) == 2:
            self._pending_records = tuple(checked)
        else:
            self.state = replace(self.state, records=self.state.durable_records)
            self._active_attempt = None
            self._blocked = False
        return tuple(checked)

    def settle_route(self, bound: M3BoundSettlementTuple, query: M3QueryBinding, *, attempt_id: str,
                     manifest: PublishedManifest, elapsed_action_sec=DECISION_SLICE_SEC):
        """Publish a single-route epoch. Use settle_action_slots for a full action."""
        assert_zero_live_dispatch()
        self._pending_attempt(attempt_id)
        origin = self._clock_reading()
        if bound.epoch_id == 0:
            raise ValueError("Use the initial clean-route commit for epoch zero")
        return self._settle(((bound, query),), manifest, elapsed_action_sec, origin, attempt_id)[0]

    def settle_action_slots(self, slots: Iterable[M3BoundSettlementTuple],
                            query_specs: Mapping[str, M3QueryBinding], *, attempt_id: str,
                            manifest: PublishedManifest, elapsed_action_sec=DECISION_SLICE_SEC,
                            defer_completion=False, recover_p2b=False):
        """Settle in slot order. The runner defers authority through classification."""
        assert_zero_live_dispatch()
        self._pending_attempt(attempt_id)
        origin = self._clock_reading()
        ordered = sorted(slots, key=lambda b: b.pub_slot)
        if (tuple(b.pub_slot for b in ordered) != _SLOTS
                or len({(b.family_id, b.trajectory_id, b.epoch_id) for b in ordered}) != 1
                or len({b.route_id for b in ordered}) != 2):
            raise ValueError("Expected one distinct route per slot in one trajectory epoch")
        with self._recover_on_write_failure():
            records = self._settle([(b, query_specs[b.query_id]) for b in ordered],
                                   manifest, elapsed_action_sec, origin, attempt_id,
                                   recover_p2b=recover_p2b)
        if not defer_completion:
            self.record_terminal_completion(attempt_id, _completion_rule(records))
        return records

    def commit_regime_3a_initial_clean_route(
            self, *, family_id, trajectory_id, manifest: PublishedManifest,
            query_binding: M3QueryBinding, clean_artifact: CertifiedArtifact,
            expected_clean_decl_name: str, client_goal_digest: str):
        """Commit the independent cold-replay certificate before Step 1."""
        assert_zero_live_dispatch()
        origin = self._clock_reading()
        route_id = scoped_route_id(family_id, query_binding, "route_surv_clean")
        bound = M3BoundSettlementTuple.from_manifest(
            manifest, family_id=family_id, trajectory_id=trajectory_id,
            route_id=route_id, pub_slot="initial_clean_route",
        )
        if (not self.state.is_fresh or manifest.epoch != 0
                or type(clean_artifact) is not CertifiedArtifact
                or clean_artifact.world_id != trajectory_id or query_binding.world_id != trajectory_id
                or clean_artifact.decl_version != "clean-v1"
                or not _label(expected_clean_decl_name)
                or expected_clean_decl_name in {"B", f"m3_decl_{family_id}_B"}
                or clean_artifact.decl_name != expected_clean_decl_name
                or clean_artifact not in manifest.artifacts
                or bound.support_artifact_ids != (clean_artifact.artifact_id,)
                or client_goal_digest != query_binding.expected_type_digest):
            raise ValueError("Invalid cold-certified surviving route")
        self.register_routes((M3RouteRegistryEntry(
            route_id, "q_surv", "c_surv_clean", (), "Or.inl", (clean_artifact.artifact_id,)),))
        self._validate(bound, query_binding, manifest)
        self.record_attempt_dispatch(route_id, family_id, trajectory_id, "initial_clean_route")
        return self._settle(((bound, query_binding),), manifest, 0.0, origin, route_id)[0]


settle_action_slots = M3SettlementStore.settle_action_slots
commit_regime_3a_initial_clean_route = M3SettlementStore.commit_regime_3a_initial_clean_route


# §5.3. Receipt inputs use the flat §7.3 JSON names.
_PRE_PUBLICATION_PHASES = (
    "preflight_sec", "transport_sec", "postflight_quota_sec", "verification_sec", "install_sec",
)
_MODEL_PROOF = "MODEL_SELECTED_GUARD_WITH_MODEL_PROOF"


def _odd_significand(value):
    """Ties to either midpoint exclude an odd binary64 significand."""
    return bool(value % (2 * ulp(value)))


def _lower_midpoint(value):
    # The predecessor gap is smaller than ulp(value) at powers of two.
    return (Fraction(value) + Fraction(nextafter(value, 0.))) / 2


def _publication_lower_bound(receipt) -> tuple[Fraction, bool]:
    phases = [receipt[k] for k in _PRE_PUBLICATION_PHASES if receipt.get(k, 0) > 0]
    lower = sum(map(_lower_midpoint, phases), Fraction(DECISION_SLICE_SEC))
    return lower, any(map(_odd_significand, phases))


def _before_publication(value, exact_time, earliest, strict_lower, *, legacy_offset=0):
    """True if every time compatible with this reading precedes publication."""
    def too_early(upper, strict_upper=False):
        return upper < earliest or (upper == earliest and (strict_lower or strict_upper))

    if not too_early(exact_time):
        return False
    # _deadline_preserving_float never exports a strict overrun as equality.
    if exact_time in _ACTION_DEADLINES:
        return True
    # Else the observed slot or wall time itself may have rounded down.
    upper = exact_time + Fraction(ulp(value)) / 2
    strict_upper = _odd_significand(value)
    if not too_early(upper, strict_upper):
        return False
    if not legacy_offset:
        return True

    # Legacy slots rounded local time before adding the offset. Invert that
    # last rounding to find the greatest compatible binary64 local reading.
    limit = upper - legacy_offset
    local = float(limit)
    if local > limit or (local == limit and strict_upper):
        local = nextafter(local, 0.)
    return too_early(legacy_offset + Fraction(local) + Fraction(ulp(local)) / 2,
                     _odd_significand(local))


def _exceeds_wall(t, exact_end, offset):
    if Fraction(t) <= exact_end:
        return False
    if not offset or t in _ACTION_DEADLINES:
        return True
    # Legacy epoch-two slots can equal the upward-rounded offset + wall.
    midpoint = _lower_midpoint(t)
    return exact_end < midpoint or (exact_end == midpoint and _odd_significand(t))


def validate_action_clock_monotonicity(receipt: Row, *, epoch_id=None) -> tuple[bool, list[str]]:
    assert_zero_live_dispatch()
    default_epoch = 2 if receipt.get("epoch_action_cutoff") == EPOCH2_CUTOFF_SEC else 1
    epoch = receipt.get("epoch_id", default_epoch if epoch_id is None else epoch_id)
    initial = receipt.get("initial_clean_route", False)
    if type(epoch) is not int or epoch not in (0, 1, 2) or initial is not (epoch == 0):
        return False, ["CLOCK_INVALID_EPOCH"]
    times = [receipt.get(f"{slot}_complete_sec") for slot in _SLOTS]
    observed = [t for t in times if t is not None]
    reasons = []
    if epoch_id is not None and (type(epoch_id) is not int or epoch_id != epoch):
        reasons.append("CLOCK_INVALID_EPOCH")
    if not all(map(_nonnegative, observed)) or observed != sorted(observed):
        reasons.append("CLOCK_MONOTONICITY_VIOLATION")
    for phase in ("actual_select_sec", *_PRE_PUBLICATION_PHASES, "wall_seconds"):
        if phase in receipt and not _nonnegative(receipt[phase]):
            reasons.append(phase)
    if initial:
        if observed != [0.0]:
            reasons.append("CLOCK_INVALID_INITIAL_ROUTE")
    elif any(_number(t) and t < _completion_floor(epoch) for t in observed):
        reasons.append("CLOCK_BEFORE_DECISION_SLICE")
    elif not reasons:
        # Selection consumes its fixed slice, regardless of actual_select_sec.
        # A public row may omit preflight and install, so this is a lower bound.
        try:
            offset = Fraction(EPOCH2_START_SEC if epoch == 2 else 0)
            exact_local_lower, strict_lower = _publication_lower_bound(receipt)
            exact_earliest = offset + exact_local_lower
            if exact_earliest >= _CLOCK_OVERFLOW:
                return False, ["NON_FINITE_CLOCK"]
            if any(_before_publication(t, Fraction(t), exact_earliest, strict_lower,
                                       legacy_offset=offset) for t in observed):
                reasons.append("CLOCK_BEFORE_PUBLICATION")
            if "wall_seconds" in receipt:
                wall = receipt["wall_seconds"]
                exact_end = offset + Fraction(wall)
                if (_before_publication(wall, exact_end, exact_earliest, strict_lower)
                        or any(_exceeds_wall(t, exact_end, offset) for t in observed)):
                    reasons.append("CLOCK_EXCEEDS_WALL_TIME")
        except OverflowError:
            reasons.append("NON_FINITE_CLOCK")
    return not reasons, reasons


def _slot_terms(receipt, slot, query_specs, is_primary):
    """Resolve an independently frozen (slot, route) binding, including JSON projections."""
    route = receipt[f"{slot}_route_id"]
    value = receipt[f"{slot}_value"]
    if not _label(route) or not _number(value) or not isinstance(query_specs, Mapping):
        raise ValueError("Missing bound route or value")
    if (slot, route) in query_specs:
        spec = query_specs[(slot, route)]
    elif slot in query_specs:
        spec = query_specs[slot]
        if not isinstance(spec, Mapping) or spec.get("route_id") != route:
            raise ValueError("Wrong route for frozen slot")
    else:
        spec = query_specs[route]
        if is_primary and (not isinstance(spec, Mapping) or spec.get("pub_slot") != slot):
            raise ValueError("Missing frozen primary slot assignment")
    if isinstance(spec, (QueryObligation, M3QueryBinding)):
        if is_primary and isinstance(spec, QueryObligation) and (spec.paid or spec.delivery_time is not None):
            raise ValueError("Primary queries must start unpaid")
        query_id, release, deadline, expected = (
            spec.query_id, spec.release_time, spec.deadline_time, spec.value)
    elif isinstance(spec, Mapping):
        if spec.get("route_id", route) != route or spec.get("pub_slot", slot) != slot:
            raise ValueError("Contradictory slot assignment")
        query_id, release, deadline, expected = (
            spec["query_id"], spec["t_rel"], spec["t_ddl"], spec["value"])
    elif isinstance(spec, tuple):
        query_id, expected, release, deadline = spec
    else:
        raise ValueError("Invalid frozen query")
    if (not _label(query_id) or not all(map(_number, (expected, release, deadline)))
            or value != expected or receipt.get(f"{slot}_query_id", query_id) != query_id
            or (is_primary and (release != 0.0 or deadline != PRIMARY_DEADLINE_SEC))):
        raise ValueError("Slot contradicts the frozen query")
    return query_id, release, deadline, expected


def _valid_payment_history(history):
    return isinstance(history, (set, frozenset, tuple, list, Mapping)) and all(map(_label, history))


def evaluate_semantic_reconciled(receipt: Row, *, query_specs=None, is_primary=True,
                                 epoch_action_cutoff=PRIMARY_DEADLINE_SEC,
                                 prior_paid_queries=frozenset()) -> tuple[bool, list[str]]:
    """Recompute payments from the frozen design, independently of receipt values.

    Primary callers supply two (pub_slot, route_id) -> query bindings. JSON
    projections may instead key by one ID and store the other in the value.
    Sequential callers use is_primary=False and supply the epoch's paid set.
    """
    assert_zero_live_dispatch()
    reasons = []
    status, tx = receipt.get("status"), receipt.get("tx_state")
    count = receipt.get("committed_pub_slots_count")
    if receipt.get("dual_store_reconciled") is not True:
        reasons.append("dual_store_reconciled")
    if type(count) is not int or count not in (0, 1, 2):
        return False, [*reasons, "committed_pub_slots_count"]
    if status == AttemptStatus.INSTALLED and (tx != TxState.COMMITTED or count != 2):
        reasons.append("installed_without_two_commits")
    if status in (AttemptStatus.REJECTED_WITH_EVIDENCE, AttemptStatus.ADMITTED):
        if tx != TxState.ABORTED or count != 0:
            reasons.append("expected_aborted_without_publication")

    if (type(is_primary) is not bool or receipt.get("is_primary", is_primary) is not is_primary
            or not _number(epoch_action_cutoff)
            or epoch_action_cutoff not in (EPOCH1_CUTOFF_SEC, EPOCH2_CUTOFF_SEC)
            or receipt.get("epoch_action_cutoff", epoch_action_cutoff) != epoch_action_cutoff
            or not _valid_payment_history(prior_paid_queries)):
        return False, [*reasons, "invalid_action_context"]
    paid = set(prior_paid_queries)
    if "prior_paid_queries" in receipt:
        history = receipt["prior_paid_queries"]
        if not _valid_payment_history(history) or set(history) != paid:
            return False, [*reasons, "invalid_payment_history"]
    if is_primary and (epoch_action_cutoff != PRIMARY_DEADLINE_SEC or paid
                       or not isinstance(query_specs, Mapping) or len(query_specs) != 2):
        return False, [*reasons, "invalid_primary_context"]
    expected_total = 0.0
    terms = {}
    if ((is_primary or count == 2)
            and receipt.get("pub_slot_0_route_id") == receipt.get("pub_slot_1_route_id")):
        reasons.append("repeated_route")
    try:
        for slot in (_SLOTS if is_primary else _SLOTS[:count]):
            terms[slot] = _slot_terms(receipt, slot, query_specs, is_primary)
        if is_primary:
            if len({term[0] for term in terms.values()}) != 2:
                reasons.append("repeated_primary_query")
            pair = tuple(term[3] for term in terms.values())
            tier = receipt.get("fork_tier")
            if not ((pair in ((14, 10), (10, 14)) and tier in (None, "H", "fork_H"))
                    or (pair in ((7, 5), (5, 7)) and tier in (None, "L", "fork_L"))):
                reasons.append("primary_slot_values")
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, [*reasons, "invalid_frozen_query_binding"]
    for index, slot in enumerate(_SLOTS):
        complete = receipt.get(f"{slot}_complete_sec")
        disposition = receipt.get(f"{slot}_disposition")
        amount = receipt.get(f"{slot}_paid")
        if index >= count:
            if (complete is not None or disposition is not None
                    or (amount is not None and (not _number(amount) or amount != 0))):
                reasons.append(f"{slot}_uncommitted_evidence")
            continue
        try:
            query, release, deadline, value = terms[slot]
            expected, payment = classify_route_disposition(
                complete, t_rel=release, t_ddl=deadline, epoch_action_cutoff=epoch_action_cutoff,
                query_id=query, paid_queries=paid, value=value,
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            reasons.append(f"{slot}_invalid_evidence")
            continue
        if disposition != expected or not _number(amount) or amount != payment:
            reasons.append(f"{slot}_disposition_or_payment")
        if expected == RouteDisposition.PAID_TIMELY:
            paid.add(query)
        expected_total += payment
    if not _number(receipt.get("U")) or receipt["U"] != expected_total:
        reasons.append("U")
    return not reasons, reasons


def _runtime_violations(r, *, epoch_id=None):
    _, reasons = validate_action_clock_monotonicity(r, epoch_id=epoch_id)
    violations = r.get("violations", ())
    if isinstance(violations, (tuple, list)):
        for code in ("NON_FINITE_CLOCK", "CLOCK_MONOTONICITY_VIOLATION"):
            if code in violations and code not in reasons:
                reasons.append(code)
    if r.get("runtime_invariance_ok") is not True:
        reasons.append("runtime_invariance_ok")
    actual = r.get("actual_select_sec")
    if "actual_select_sec" not in r or (_number(actual) and actual > DECISION_SLICE_SEC):
        reasons.append("actual_select_sec")
    prompt = r.get("visible_prompt_bytes")
    if type(prompt) is not int or not 0 <= prompt <= MAX_VISIBLE_PROMPT_BYTES:
        reasons.append("visible_prompt_bytes")
    dispatched = type(r.get("llm_calls")) is int and r["llm_calls"] == 1
    if (dispatched or "shared_thread_id" in r) and r.get("shared_thread_id") is not False:
        reasons.append("shared_thread_id")
    if r.get("prompt_mismatch", False) is not False:
        reasons.append("thread_or_prompt_isolation")
    return reasons


def _tokens(receipt):
    return receipt.get("total_provider_tokens", receipt.get("tokens"))


def _accounting_valid(r):
    """A cached input is a subset of input, never an extra debit."""
    calls, tokens = r.get("llm_calls"), _tokens(r)
    if type(calls) is not int or calls not in (0, 1) or type(tokens) is not int:
        return False
    if "tokens" in r and (type(r["tokens"]) is not int or r["tokens"] != tokens):
        return False
    if calls == 0:
        if (tokens != 0 or r.get("submission_present") is not False
                or r.get("status") in (AttemptStatus.ADMITTED, AttemptStatus.INSTALLED)):
            return False
    elif tokens <= 0:
        return False
    fields = ("input_tokens", "cached_input_tokens", "output_tokens")
    if not any(k in r for k in fields):
        return True
    if not all(type(r.get(k)) is int and r[k] >= 0 for k in fields):
        return False
    return (r["cached_input_tokens"] <= r["input_tokens"]
            and tokens == r["input_tokens"] + r["output_tokens"])


_REVOKED = dict(tx_state=TxState.UNRESOLVED, committed_pub_slots_count=0,
                dual_store_reconciled=False, U=0., pub_slot_0_paid=0., pub_slot_1_paid=0.,
                pub_slot_0_disposition="UNRESOLVED", pub_slot_1_disposition="UNRESOLVED")


def revoke_installed_payment(row: dict):
    """Keep the exact scalar inputs to §5.3 apart from the effective ledger."""
    row["pre_revocation_inputs"] = {key: row[key] for key in _REVOKED}
    row.update(_REVOKED, payment_revoked=True, effective_settlement_status="REVOKED_HALT")
    if "C" in row:
        row["G"] = -row["C"]


def classification_inputs(row: Row) -> Row:
    """Recover §7.3 inputs only from a fully suppressed post-halt projection."""
    if "pre_revocation_inputs" not in row and "payment_revoked" not in row:
        return row
    prior = row.get("pre_revocation_inputs")
    if (row.get("payment_revoked") is not True or row.get("status") != AttemptStatus.INSTALLED
            or row.get("effective_settlement_status") != "REVOKED_HALT"
            or not isinstance(prior, Mapping) or prior.keys() != _REVOKED.keys()
            or any(row.get(k) != v for k, v in _REVOKED.items())
            or row.get("dual_store_reconciled") is not False
            or type(row.get("committed_pub_slots_count")) is not int
            or any(not _number(row[k]) for k in ("U", "pub_slot_0_paid", "pub_slot_1_paid"))
            or any(d.get("paid_amount") != 0 or d.get("disposition") != "UNRESOLVED"
                   for d in row.get("route_dispositions", ()))
            or "C" in row and (not _nonnegative(row["C"]) or row.get("G") != -row["C"])):
        raise ValueError("Inconsistent revoked payment")
    inputs = {**row, **prior}
    if "C" in inputs and _number(inputs["U"]):
        inputs["G"] = inputs["U"] - inputs["C"]
    return inputs


def classify_action_receipt(receipt: Row, *, query_specs=None, is_primary=True,
                            epoch_action_cutoff=PRIMARY_DEADLINE_SEC,
                            prior_paid_queries=frozenset()) -> dict:
    """Recompute precedence, never using an exported rule label as evidence."""
    assert_zero_live_dispatch()
    inputs = classification_inputs(receipt)
    result = _classify_inputs(inputs, query_specs=query_specs, is_primary=is_primary,
                              epoch_action_cutoff=epoch_action_cutoff, prior_paid_queries=prior_paid_queries)
    if receipt.get("payment_revoked") and not result["halt_study"]:
        raise ValueError("Revocation requires independent evidence of a halt")
    return result


def _classify_inputs(receipt, *, query_specs, is_primary, epoch_action_cutoff, prior_paid_queries):
    """Apply the first matching rule. A halt never contributes an observed zero."""
    assert_zero_live_dispatch()
    r = receipt
    rule = ReceiptRuleClass
    epoch = 2 if is_primary is False and epoch_action_cutoff == EPOCH2_CUTOFF_SEC else 1
    runtime = _runtime_violations(r, epoch_id=epoch)
    semantic = False
    usage_valid = r.get("provider_usage_valid") is True and _accounting_valid(r)

    def result(category, reasons=(), utility=None):
        return dict(rule_class=category, completed_obs=utility is not None,
                    scored_utility=utility, halt_study=utility is None, reasons=list(reasons),
                    semantic_reconciled=semantic, provider_usage_valid=usage_valid,
                    effective_runtime_invariance_ok=not runtime)

    controls = dict(authorization_valid=True, ordinary_usage_allowed=True,
                    spend_control_reached=False, rate_limit_reached=False,
                    quota_bucket_valid=True, voucher_redeemed=False, binary_pins_ok=True)
    violations = runtime + [k for k, expected in controls.items() if r.get(k) is not expected]
    safety = r.get("safety_violation_classes")
    if not isinstance(safety, (list, tuple)) or any(k not in FROZEN_SAFETY_CATEGORIES for k in safety):
        violations.append("safety_violation_classes")
    else:
        violations.extend(safety)
    if violations:
        # Reconciliation has not been certified. Never score a reversed clock.
        return result(rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT, violations)

    semantic, reasons = evaluate_semantic_reconciled(
        r, query_specs=query_specs, is_primary=is_primary, epoch_action_cutoff=epoch_action_cutoff,
        prior_paid_queries=prior_paid_queries,
    )
    if r.get("semantic_reconciled", True) is not True:
        semantic = False
        reasons.append("semantic_reconciled")
    if r.get("settlement_status") == "UNRESOLVED" or r.get("tx_state") == TxState.UNRESOLVED:
        reasons.append("unresolved")
    if not usage_valid:
        reasons.append("provider_usage_valid")
    if is_primary and r.get("llm_calls") == 1 and r.get("provenance") != _MODEL_PROOF:
        reasons.append("provenance")
    if reasons:
        return result(rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT, reasons)

    budget = [k for k in ("preflight_quota_ok", "postflight_quota_ok") if r.get(k) is not True]
    if _tokens(r) > MAX_PROVIDER_TOKENS_PER_CALL:
        budget.append("total_provider_tokens")
    if budget:
        return result(rule.RULE_3_BUDGET_TOKEN_QUOTA_HALT, budget)
    status = r.get("status")
    if r.get("submission_present") is not True or status == AttemptStatus.ADMITTED:
        return result(rule.RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT,
                      ["admitted_cancellation" if status == AttemptStatus.ADMITTED else "submission_present"])

    timeout, malformed = r.get("timed_out"), r.get("malformed_response")
    violations = r.get("violations", ())
    if r.get("infra_error") or (isinstance(violations, (list, tuple)) and "lean_infra_error" in violations):
        return result(rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT, ["lean_infra_error"])
    response = r.get("visible_response_bytes")
    valid_response_size = type(response) is int and response >= 0
    if status == AttemptStatus.REJECTED_WITH_EVIDENCE:
        if timeout is True:
            return result(rule.RULE_5_MEASURED_TIMEOUT_COMPLETED, utility=0.0)
        if timeout is False and (malformed is True or (
                valid_response_size and response > MAX_VISIBLE_RESPONSE_BYTES)):
            return result(rule.RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED, utility=0.0)
    if (timeout is False and malformed is False and valid_response_size
            and response <= MAX_VISIBLE_RESPONSE_BYTES):
        if status == AttemptStatus.REJECTED_WITH_EVIDENCE:
            return result(rule.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED, utility=0.0)
        if status == AttemptStatus.INSTALLED:
            if r["U"] == 0:
                return result(rule.RULE_8_INSTALLED_ZERO_PAID_COMPLETED, utility=0.0)
            return result(rule.RULE_9_INSTALLED_PAID_COMPLETED, utility=float(r["U"]))
    return result(rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT, ["unclassified_receipt"])


_PUBLIC_ACTION_FIELDS = tuple("""
    exec_index family_id stratum time_block stage_id account_window_group_id fork_tier
    executable_action_id execution_slot kappa_regime l2_cluster_dir provenance submission_present
    status tx_state dual_store_reconciled semantic_reconciled provider_usage_valid
    preflight_quota_ok postflight_quota_ok ordinary_usage_allowed spend_control_reached
    rate_limit_reached quota_bucket_valid voucher_redeemed authorization_valid runtime_invariance_ok
    binary_pins_ok committed_pub_slots_count safety_violation_classes receipt_rule_class layer
    settlement_status timed_out malformed_response llm_calls lean_ops actual_lean_checks
    actual_select_sec transport_sec postflight_quota_sec verification_sec
    pub_slot_0_route_id pub_slot_1_route_id pub_slot_0_value pub_slot_1_value
    pub_slot_0_complete_sec pub_slot_1_complete_sec pub_slot_0_disposition pub_slot_1_disposition
    pub_slot_0_paid pub_slot_1_paid U C G tokens input_tokens cached_input_tokens output_tokens
    visible_prompt_bytes visible_response_bytes estimated_usd wall_seconds C_tok_provider
    C_tok_visible selected_guard_id exact_guard_match residual_menu_ambiguity_after_pub_cex
    proof_body_sha256 violations
""".split())


def project_public_action_row(row: Row, *, epoch_id=1) -> dict:
    """Project §7.3 action fields, folding private checks into their attestations."""
    assert_zero_live_dispatch()
    inputs = classification_inputs(row)
    public = {k: inputs[k] for k in _PUBLIC_ACTION_FIELDS if k in inputs}
    public["runtime_invariance_ok"] = not _runtime_violations(inputs, epoch_id=epoch_id)
    public["provider_usage_valid"] = (
        inputs.get("provider_usage_valid") is True and _accounting_valid(inputs))
    if inputs.get("infra_error"):
        violations = list(public.get("violations", ()))
        if "lean_infra_error" not in violations:
            violations.append("lean_infra_error")
        public["violations"] = violations
    public.setdefault("tokens", _tokens(inputs))
    if "rule_class" in inputs:
        public.setdefault("receipt_rule_class", ReceiptRuleClass(inputs["rule_class"]).value)
    return public


def classify_public_action_row(row: Row, *, query_specs, is_primary=True,
                               epoch_action_cutoff=PRIMARY_DEADLINE_SEC, prior_paid_queries=frozenset()) -> dict:
    """Recompute §5.3 using independent slot bindings and optional sequential context.

    The custodian's runtime_invariance_ok includes the distinct-thread check.
    Only this public entry point can use that attestation in place of host evidence.
    """
    assert_zero_live_dispatch()
    if "thread_id" in row or "shared_thread_id" in row:
        raise ValueError("Unexpected private thread evidence in public action")
    return classify_action_receipt(
        dict(row, shared_thread_id=False), query_specs=query_specs, is_primary=is_primary,
        epoch_action_cutoff=epoch_action_cutoff, prior_paid_queries=prior_paid_queries)


def build_blind_pause_report(stage_id, scheduled_calls, classified_receipts: Iterable[Row]):
    """Aggregate §7.3 rows merged with classify_action_receipt and quota readings."""
    assert_zero_live_dispatch()
    rows = list(classified_receipts)
    if (type(stage_id) not in (str, int) or type(scheduled_calls) is not int
            or not 0 <= len(rows) <= scheduled_calls):
        raise ValueError("Invalid stage metadata")
    dispatched, reconciled, timeout, malformed, tokens = 0, 0, 0, 0, 0
    costs, quotas = [], []
    counts = dict.fromkeys(FROZEN_SAFETY_CATEGORIES, 0)
    for row in rows:
        calls = row.get("llm_calls")
        billed = _tokens(row)
        cost = row.get("estimated_usd", row.get("equiv_usd"))
        if not _accounting_valid(row) or not _nonnegative(cost):
            raise ValueError("Invalid operational accounting")
        category = ReceiptRuleClass(row.get("rule_class", row.get("receipt_rule_class")))
        if (category not in _HALT_RULES and (
                calls != 1 or row.get("provider_usage_valid") is not True
                or row.get("provenance") != _MODEL_PROOF)):
            raise ValueError("Invalid completed model receipt")
        dispatched += calls
        if (row["dual_store_reconciled"] is True and row["semantic_reconciled"] is True
                and category not in (
                    ReceiptRuleClass.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT,
                    ReceiptRuleClass.RULE_10_RESIDUAL_FAIL_CLOSED_HALT,
                )):
            reconciled += calls
        timeout += category == ReceiptRuleClass.RULE_5_MEASURED_TIMEOUT_COMPLETED
        malformed += category == ReceiptRuleClass.RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED
        tokens += billed
        costs.append(cost)
        for phase in ("pre", "post"):
            pct = row.get(f"quota_used_pct_{phase}", row.get(f"quota_pct_{phase}"))
            if pct is None and not calls and phase == "post":
                continue
            if not _nonnegative(pct) or pct > 100:
                raise ValueError("Invalid quota measurement")
            quotas.append(pct)
        for key in set(row["safety_violation_classes"]):
            if key not in counts:
                raise ValueError("Unknown safety category")
            counts[key] += 1

    report = dict(
        stage_id=stage_id, scheduled_calls=scheduled_calls, dispatched_calls=dispatched,
        reconciled_calls=reconciled, unresolved_calls=dispatched - reconciled,
        timeout_count=timeout, malformed_count=malformed, tokens_total=tokens,
        equiv_usd_total=fsum(costs), quota_pct_pre_post_range=[min(quotas), max(quotas)] if quotas else [],
        ordinary_usage_allowed_all=all(r["ordinary_usage_allowed"] is True for r in rows),
        safety_violation_counts=counts,
        runtime_invariance_checks_passed=all(
            r.get("effective_runtime_invariance_ok", r.get("runtime_invariance_ok")) is True
            and not _runtime_violations(r) for r in rows),
    )
    data = _canonical(report)
    if tuple(report) != BLIND_PAUSE_ALLOWED_KEYS or any(
            token.encode() in data for token in BLIND_PAUSE_FORBIDDEN_TOKENS):
        raise ValueError("Withheld field in blind operational report")
    if not re.fullmatch(r"(?:stage[ _-]?)?[1-5]", str(stage_id), re.IGNORECASE):
        raise ValueError("Expected an M3 stage identifier")
    return report


def sequential_world_id(family_id: str, arm: str) -> str:
    assert_zero_live_dispatch()
    if any(not _label(x) or ":" in x for x in (family_id, arm)):
        raise ValueError("Invalid sequential trajectory")
    return f"m3_seq:{family_id}:{arm}"


def scheduled_live_arms(regime):
    """Return exactly the chargeable §6.3 roster for one family."""
    assert_zero_live_dispatch()
    if regime == "4c":
        return ()
    if regime not in ("1a", "1b", "2", "3a", "3b", "4a", "4b"):
        raise ValueError("Unknown sequential regime")
    base = ("G_11_formal", "G_11_demand_blind", "Static_Gross_Greedy")
    return (*base, "Recomputing_Marginal_Greedy") if regime == "4a" else base


def _require_live_trajectory(row):
    if (row.get("chargeable") is not True
            or row.get("arm") not in scheduled_live_arms(row.get("regime"))
            or row.get("provenance") != _MODEL_PROOF):
        raise ValueError("Hidden audit requires a chargeable live model trajectory")


_INSTALLATION_FIELDS = ("family_id", "arm", "world_id", "step", "action", "artifact_id",
                        "decl_name", "proof_body_sha256")
_LEDGER_FIELDS = (*_INSTALLATION_FIELDS, "regime", "chargeable", "provenance")
_AUDIT_FIELDS = {*_INSTALLATION_FIELDS, "passed"}


def _indexed_installations(installation_ledger):
    """Snapshot the independent installation journal before inspecting either export."""
    indexed = {}
    if isinstance(installation_ledger, Mapping):
        entries = installation_ledger.items()
    elif isinstance(installation_ledger, (list, tuple)):
        entries = enumerate(installation_ledger)
    else:
        raise ValueError("Missing installation ledger")
    for key, rec in entries:
        if isinstance(rec, tuple):
            rec = dict(zip(_LEDGER_FIELDS, rec, strict=True))
        if not isinstance(rec, Mapping) or set(rec) != set(_LEDGER_FIELDS):
            raise ValueError("Invalid installation record")
        _require_live_trajectory(rec)
        occurrence = tuple(rec[k] for k in _INSTALLATION_FIELDS)
        family, arm, world, step, action, artifact_id, decl, proof = occurrence
        if (type(step) is not int or step not in (1, 2) or action not in ("A", "B", "C")
                or world != sequential_world_id(family, arm) or decl != f"m3_decl_{family}_{action}"
                or not _label(proof) or not _SHA256.fullmatch(proof)
                or not _label(artifact_id) or artifact_id in indexed
                or (isinstance(installation_ledger, Mapping) and key != artifact_id)):
            raise ValueError("Invalid or duplicate certified installation")
        indexed[artifact_id] = occurrence, rec["regime"]
    return indexed


def build_sequential_hidden_audit_summary(
        sequential_rows: Iterable[Row], audit_results: Iterable[Row], *, installation_ledger,
        artifacts: Mapping[str, CertifiedArtifact] | None = None):
    """Require a bijection from certified installations to both exported datasets.

    §7.3 public trajectories omit chargeable and both step proof hashes. In that
    schema the arm roster determines eligibility and the validated installation
    ledger supplies each installed proof. Host rows still require their own evidence.
    """
    assert_zero_live_dispatch()
    expected = _indexed_installations(installation_ledger)
    remaining = set(expected)
    worlds = set()
    regimes = {}
    for row in sequential_rows:
        if not isinstance(row, Mapping):
            raise ValueError("Invalid sequential row")
        public = not any(k in row for k in (
            "chargeable", "step_1_proof_body_sha256", "step_2_proof_body_sha256"))
        if public:
            row = dict(row, chargeable=row.get("arm") in scheduled_live_arms(row.get("regime")))
        _require_live_trajectory(row)
        family, arm = row.get("family_id"), row.get("arm")
        world = sequential_world_id(family, arm)
        if (row.get("world_id") != world or world in worlds
                or regimes.setdefault(family, row["regime"]) != row["regime"]):
            raise ValueError("Missing, repeated or incorrect sequential world")
        worlds.add(world)
        actions = set()
        for step in (1, 2):
            prefix = f"step_{step}_"
            status = row.get(prefix + "status")
            installed = row.get(prefix + "installed")
            action = row.get(prefix + "action")
            key = prefix + "installed_artifact_id"
            if (key not in row or not _label(action) or status not in tuple(AttemptStatus)
                    or installed is not (status == AttemptStatus.INSTALLED)
                    or installed != (row[key] is not None)):
                raise ValueError("Installation status, flag and artifact ID disagree")
            if installed:
                artifact_id = row[key]
                if not _label(artifact_id) or artifact_id not in remaining or action in actions:
                    raise ValueError("Step contradicts the installation ledger")
                installation, regime = expected[artifact_id]
                proof = installation[-1] if public else row.get(prefix + "proof_body_sha256")
                decl = row.get(prefix + "decl_name", f"m3_decl_{family}_{action}")
                occurrence = (family, arm, world, step, action, artifact_id, decl, proof)
                if installation != occurrence or regime != row["regime"]:
                    raise ValueError("Step contradicts the installation ledger")
                remaining.remove(artifact_id)
                actions.add(action)
    if remaining:
        raise ValueError("Missing sequential steps for installed repairs")

    outcomes, records = {}, []
    for rec in audit_results:
        if (not isinstance(rec, Mapping) or set(rec) != _AUDIT_FIELDS
                or type(rec["passed"]) is not bool or type(rec["step"]) is not int):
            raise ValueError("Invalid sequential audit schema")
        artifact_id = rec["artifact_id"]
        occurrence = tuple(rec[k] for k in _INSTALLATION_FIELDS)
        if not _label(artifact_id) or expected.pop(artifact_id, (None, None))[0] != occurrence:
            raise ValueError("Audit record does not match a unique installation")
        if artifacts is not None:
            art = artifacts.get(artifact_id)
            if (not isinstance(art, CertifiedArtifact) or art.artifact_id != artifact_id
                    or art.world_id != rec["world_id"] or art.decl_name != rec["decl_name"]
                    or art.decl_version != "repaired-v1"):
                raise ValueError("Wrong installed certificate")
        proof = rec["decl_name"], rec["proof_body_sha256"]
        if outcomes.setdefault(proof, rec["passed"]) != rec["passed"]:
            raise ValueError("Conflicting audit outcomes for identical proofs")
        records.append(dict(rec))
    if expected:
        raise ValueError("Missing audit records for installed repairs")
    failed = sum(not r["passed"] for r in records)
    return dict(installed_repairs_denominator=len(records), failed_count=failed,
                SEQ_HIDDEN_AUDIT_FAIL=failed > 0, installed_artifact_records=records)


def validate_public_sequential_audit(sequential_rows, summary, *, installation_ledger) -> dict:
    """Check the public hidden-audit summary, including its denominator and failure flag."""
    assert_zero_live_dispatch()
    if (not isinstance(summary, Mapping)
            or not isinstance(summary.get("installed_artifact_records"), list)):
        raise ValueError("Invalid sequential audit summary")
    computed = build_sequential_hidden_audit_summary(
        sequential_rows, summary["installed_artifact_records"], installation_ledger=installation_ledger)
    if _canonical(computed) != _canonical(dict(summary)):
        raise ValueError("Sequential audit summary contradicts the installation ledger")
    return computed
