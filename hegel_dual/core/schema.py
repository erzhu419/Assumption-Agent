"""Immutable boundary types and the semantic wire format."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .betting import BettingProcess, RegisteredTest, TestAllocationRegistry

EPISODE_BUDGET_CAP = 16


class EvidenceStatus(str, Enum):
    T_PLUS_CERT = "T_PLUS_CERT"
    T_MINUS_C0 = "T_MINUS_C0"
    S_MINUS_STAT = "S_MINUS_STAT"
    OBS_RAW = "OBS_RAW"
    UNKNOWN = "UNKNOWN"
    STALE = "STALE"


_TRANSIENT = frozenset({
    "timestamp", "timestamps", "timestamp_ns", "wall_clock", "wall_clock_ns", "wall_time",
    "wall_clock_timestamp", "wall_time_ns", "wall_jitter", "pid", "pids", "process_id",
    "host_path", "host_paths",
})


def rounded(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("nonfinite number")
    return round(value, 12) or 0.0


def exact(value: Fraction | int | float) -> Fraction:
    return Fraction(str(rounded(value))) if isinstance(value, float) else Fraction(value)


def semantic(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, float):
        return rounded(value)
    if is_dataclass(value):
        value = {f.name: getattr(value, f.name) for f in fields(value) if f.metadata.get("wire", True)}
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("semantic object keys must be strings")
        return {k: semantic(v) for k, v in value.items() if k not in _TRANSIENT}
    if isinstance(value, (tuple, list)):
        return [semantic(v) for v in value]
    return value


def canonical_json(value: object) -> str:
    return json.dumps(semantic(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def canonical_semantic_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ClaimRecord:
    claim_id: str
    context_id: str
    family_id: str | None = None
    param_id: str | None = None
    guard_id: str | None = None
    claim_version: str = "v1"

    @property
    def param_scope(self) -> tuple[str | None, str | None, str | None]:
        return self.family_id, self.param_id, self.guard_id

    def __post_init__(self) -> None:
        if self.param_id is not None and not self.family_id:
            raise ValueError("parameter requires family")


@dataclass(frozen=True)
class ContextRecord:
    context_id: str
    digest: str


@dataclass(frozen=True)
class StatisticalTestDescriptor:
    """Prospective contract. The stake rule here is a constant exact stake."""

    experiment_id: str
    test_index: int
    variant_id: str
    family_size: int
    claim_id: str
    claim_version: str
    param_scope: tuple[str | None, str | None, str | None]
    context_digest: str
    estimand: str
    bound: Fraction
    units: str
    null_p: Fraction
    stake_rule: Fraction
    block_universe: tuple[str, ...]
    reveal_order: tuple[str, ...]
    missingness_policy: str
    descriptor_digest: str = field(init=False)

    def __post_init__(self):
        for name in ("bound", "null_p", "stake_rule"):
            object.__setattr__(self, name, exact(getattr(self, name)))
        for name in ("param_scope", "block_universe", "reveal_order"):
            items = getattr(self, name)
            if not isinstance(items, (list, tuple)):
                raise ValueError("expected an ordered sequence")
            object.__setattr__(self, name, tuple(items))
        labels = (self.experiment_id, self.variant_id, self.claim_id, self.claim_version,
                  self.context_digest, self.estimand, self.units, *self.block_universe,
                  *self.reveal_order, *(k for k in self.param_scope if k is not None))
        if (any(type(s) is not str or not s.strip() for s in labels)
                or len(self.param_scope) != 3
                or any(type(i) is not int or i < 1 for i in (self.test_index, self.family_size))
                or not 0 < self.null_p <= 1 or not 0 <= self.stake_rule <= 1 / self.null_p
                or self.bound <= 0 or self.missingness_policy != "predeclared"
                or not self.block_universe or len(set(self.block_universe)) != len(self.block_universe)
                or sorted(self.reveal_order) != sorted(self.block_universe)):
            raise ValueError("invalid statistical contract")
        payload = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        object.__setattr__(self, "descriptor_digest", canonical_semantic_hash(payload))


Versions = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class VerifierReceipt:
    """Independent checker output. For transport, receipt_id identifies the map."""

    receipt_id: str
    claim_id: str
    context_digest: str
    status: EvidenceStatus
    verified: bool = False
    dependencies: Versions = ()
    family_id: str | None = None
    param_id: str | None = None
    scope_level: str = "CLAIM"
    witness_id: str | None = None
    translation_checked: bool = False
    entailment_checked: bool = False
    direction: str | None = None
    neg_rechecked: bool = False
    guard_id: str | None = None
    core_nonempty: bool = False
    core_covered: bool = False
    guard_admissible: bool = False
    strict_narrowing: bool = False
    excluded_witness: str | None = None
    # A schema certificate authorizes instantiation only for these targets.
    # An empty tuple binds an ordinary receipt to claim_id alone.
    map_targets: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    claim_id: str
    context_digest: str
    status: EvidenceStatus
    receipt: VerifierReceipt | None = None

    @property
    def version(self) -> str:
        return canonical_semantic_hash(self)


@dataclass(frozen=True)
class DependencyEdge:
    child_id: str
    parent_id: str
    version: str


@dataclass(frozen=True)
class BudgetRecord:
    spent: int = 0

    def __post_init__(self) -> None:
        if type(self.spent) is not int or not 0 <= self.spent <= EPISODE_BUDGET_CAP:
            raise ValueError("budget outside episode bounds")

    @property
    def remaining(self) -> int:
        return EPISODE_BUDGET_CAP - self.spent


@dataclass(frozen=True)
class ActionTuple:
    """For reuse, witness_id identifies the signed evidence and guard_id the map."""

    op: str
    claim_id: str | None = None
    witness_id: str | None = None
    guard_id: str | None = None
    probe_slot: str | None = None


@dataclass(frozen=True)
class CheckedLink:
    target_claim: str
    witness_id: str
    map_receipt: str
    cached: bool = False
    live: bool = True


@dataclass(frozen=True)
class MapProposal:
    target_claim: str
    witness_id: str
    map_id: str


@dataclass(frozen=True)
class VisibleFeatures:
    budget: int = EPISODE_BUDGET_CAP
    prior_offered: bool = False
    pending_prior: str | None = None
    claim_id: str | None = None
    resolved: bool = False
    checked_neg_link: CheckedLink | str | None = None
    checked_pos_link: CheckedLink | None = None
    unprobed_slot: str | None = None
    needs_revision: bool = False
    guard_id: str | None = None
    extension_id: str | None = None
    extension_used: bool = False
    risk_flag: bool = False
    fallback_better: bool = False
    untried: bool = True
    statistical_status: EvidenceStatus = EvidenceStatus.UNKNOWN
    raw_failures: tuple[str, ...] = ()
    unverified_neg_proposal: MapProposal | None = None

    def __post_init__(self) -> None:
        if isinstance(self.checked_neg_link, CheckedLink):
            if self.checked_neg_link.cached is not True or self.unverified_neg_proposal is not None:
                raise ValueError("a checked negative link requires a separate prior receipt")
        budget = rounded(self.budget) if isinstance(self.budget, float) else self.budget
        if int(budget) != budget or not 0 <= budget <= EPISODE_BUDGET_CAP:
            raise ValueError("expected whole work units")
        object.__setattr__(self, "budget", int(budget))


@dataclass(frozen=True)
class ObservationRecord:
    status: EvidenceStatus = EvidenceStatus.UNKNOWN
    receipt: VerifierReceipt | None = None
    outcome: str = "OK"
    probe_slot: str | None = None
    payload: str = ""
    bet: BettingProcess | None = None


@dataclass(frozen=True)
class TraceEvent:
    action: ActionTuple
    rng_token: str
    observation: ObservationRecord | None
    verdict: str
    charged: int
    spent: int
    evidence_id: str | None = None


@dataclass(frozen=True)
class CoreState:
    claims: tuple[ClaimRecord, ...] = ()
    contexts: tuple[ContextRecord, ...] = ()
    evidence: tuple[EvidenceRecord, ...] = ()
    dependencies: tuple[DependencyEdge, ...] = ()
    external_versions: Versions = ()
    revoked: tuple[str, ...] = ()
    cached_maps: tuple[VerifierReceipt, ...] = ()
    budget: BudgetRecord = BudgetRecord()
    prior_offered: bool = False
    probed_slots: tuple[str, ...] = ()
    extension_used: bool = False
    terminal: str | None = None
    audit: tuple[TraceEvent, ...] = ()
    registered_tests: tuple[RegisteredTest, ...] = ()
    experiment_id: str | None = None
    # The capability is local. Only the experiment ID and frozen admissions go on the wire.
    allocation: TestAllocationRegistry | None = field(default=None, repr=False, metadata={"wire": False})
    allocation_token: object | None = field(default=None, repr=False, metadata={"wire": False})

    def new_episode(self) -> CoreState:
        return CoreState(self.claims, self.contexts, external_versions=self.external_versions,
                         experiment_id=self.experiment_id, allocation=self.allocation,
                         allocation_token=self.allocation_token)

    @property
    def certified_maps(self) -> tuple[VerifierReceipt, ...]:
        """The map store, kept under its original wire name for replay."""
        return self.cached_maps

    def __post_init__(self) -> None:
        if self.allocation is not None:
            if self.allocation_token is None:
                object.__setattr__(self, "allocation_token", self.allocation.tape.token)
            if self.experiment_id is None:
                object.__setattr__(self, "experiment_id", self.allocation.experiment_id)
            if self.experiment_id != self.allocation.experiment_id:
                raise ValueError("foreign allocation authority")
        for keys in ([c.claim_id for c in self.claims], [c.context_id for c in self.contexts],
                     [entry.process.j for entry in self.registered_tests],
                     [e.evidence_id for e in self.evidence] + [k for k, _ in self.external_versions]):
            if len(set(keys)) != len(keys):
                raise ValueError("duplicate key")


@dataclass(frozen=True)
class Decision:
    features: VisibleFeatures
    action: ActionTuple


@dataclass(frozen=True)
class Episode:
    decisions: tuple[Decision, ...]
    reward: Fraction
    baseline: Fraction
    tag: str = ""

    def __post_init__(self) -> None:
        for field in ("reward", "baseline"):
            object.__setattr__(self, field, exact(getattr(self, field)))


@dataclass(frozen=True)
class UpdaterResult:
    scores: dict[str, Fraction]
    tie_break: tuple[str, ...]
    winner: str
    margin_deltas: dict[str, Fraction]
