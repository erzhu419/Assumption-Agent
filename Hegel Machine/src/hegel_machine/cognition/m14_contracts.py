"""Immutable, content-addressed M14 records. Only kernel replay issues K evidence."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from enum import Enum
from functools import lru_cache
from graphlib import CycleError
from hashlib import sha256
from heapq import heapify, heappop, heappush
from types import UnionType
from typing import Any, get_args, get_origin, get_type_hints


class SoundnessContradictionError(RuntimeError):
    """Incompatible certificates for the same target require quarantine."""


class LiveDispatchDisabledError(RuntimeError):
    """An attempt was made to leave offline mode."""


class JournalConflictError(RuntimeError):
    """The durable records disagree."""


class UnauthorizedReplayError(RuntimeError):
    """Replay ancestry could not be authenticated."""


class PrivateLeakageError(RuntimeError):
    """A private field crossed the public boundary."""


def canonical_topo_order(nodes, deps):
    """Order a workspace cut by the least ready name, ignoring imported edges."""
    nodes = set(nodes)
    children = {name: [] for name in nodes}
    degree = {}
    for child in nodes:
        parents = nodes.intersection(deps.get(child, ()))
        degree[child] = len(parents)
        for parent in parents:
            children[parent].append(child)
    ready = [name for name in nodes if not degree[name]]
    heapify(ready)
    order = []
    while ready:
        name = heappop(ready)
        order.append(name)
        for child in children[name]:
            degree[child] -= 1
            if not degree[child]:
                heappush(ready, child)
    if len(order) != len(nodes):
        raise CycleError("Cyclic predecessor cut")
    return tuple(order)


def assert_live_llm_allowed() -> None:
    if os.environ.get("M14_ALLOW_LIVE_LLM", "0") != "1":
        raise LiveDispatchDisabledError("M14 live dispatch is disabled")


class PremiseStatus(str, Enum):
    VACUOUS_CERT = "VACUOUS_CERT"
    INHABITED_CERT = "INHABITED_CERT"
    UNKNOWN = "UNKNOWN"


class DeclKind(str, Enum):
    THEOREM_PROP = "theorem_prop"
    DEF_PROP = "def_prop"
    DEF_DATA = "def_data"
    AXIOM = "axiom"
    INDUCTIVE = "inductive"
    STRUCTURE = "structure"
    OPAQUE = "opaque"
    CTOR = "ctor"
    RECURSOR = "recursor"
    QUOT = "quot"
    OTHER = "other"


class LevelScope(str, Enum):
    POLYMORPHIC = "polymorphic"
    SPECIALIZED_ZERO = "specialized_zero"
    MONOMORPHIC = "monomorphic"


class PromiseKind(str, Enum):
    K = "K"
    S = "S"
    B = "B"


class AttemptStatus(str, Enum):
    DECLINED_PRE_DISPATCH = "DECLINED_PRE_DISPATCH"
    DEFERRED_BUDGET = "DEFERRED_BUDGET"
    ATTEMPTED = "ATTEMPTED"
    REJECTED_WITH_EVIDENCE = "REJECTED_WITH_EVIDENCE"
    ADMITTED = "ADMITTED"
    INSTALLED = "INSTALLED"
    UNRESOLVED = "UNRESOLVED"


class TxState(str, Enum):
    COMMITTED = "COMMITTED"
    ABORTED = "ABORTED"
    UNRESOLVED = "UNRESOLVED"


class DomainContractMode(str, Enum):
    EXACT_RECOVERY = "EXACT_RECOVERY"
    ENVELOPE = "ENVELOPE"
    SAMPLED_ONLY = "SAMPLED_ONLY"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


@lru_cache(None)
def _annotations(cls):
    return get_type_hints(cls)


def _validate_field(name, value, kind):
    """Decode JSON arrays and enum names, then require exact scalar and record types."""
    origin = get_origin(kind)
    if origin is tuple and type(value) in (tuple, list):
        item_type, _ = get_args(kind)
        return tuple(_validate_field(name, item, item_type) for item in value)
    if isinstance(kind, type) and issubclass(kind, Enum) and type(value) is str:
        value = kind(value)
    allowed = get_args(kind) if origin is UnionType else (kind,)
    if type(value) not in allowed:
        raise TypeError(f"Expected {kind} for {name}")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"Non-finite {name}")
    return value


@dataclass(frozen=True)
class _Record:
    def __post_init__(self) -> None:
        for name, kind in _annotations(type(self)).items():
            object.__setattr__(self, name, _validate_field(name, getattr(self, name), kind))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def digest(self) -> str:
        return sha256(_canonical_bytes(self.to_dict())).hexdigest()


@dataclass(frozen=True)
class DependencyMetadata(_Record):
    decl_name: str
    decl_kind: DeclKind
    is_prop: bool
    level_params: tuple[str, ...]
    type_edges: tuple[str, ...]
    value_edges: tuple[str, ...]
    axioms: tuple[str, ...]
    has_sorry: bool
    is_unsafe: bool
    is_partial: bool
    is_simp: bool
    is_rfl_theorem: bool
    is_instance: bool
    instance_priority: int | None
    reducibility: str
    type_digest: str
    body_digest: str
    env_digest: str
    external_deps: tuple[str, ...]
    conservative_fallback_required: bool
    # Dead references are irrelevant to genuine use but still affect stored-term replay.
    raw_value_edges: tuple[str, ...] = ()
    # Headers supply these declarations directly. Other resolved source names
    # may be needed for elaboration even after erasure from the stored Expr.
    header_deps: tuple[str, ...] = ()
    source_edges: tuple[str, ...] = ()
    # Members of the raw closure reached only through another prelude declaration.
    indirect_deps: tuple[str, ...] = ()
    # A predecessor may rely on a header declaration absent from this term.
    header_decls: tuple[str, ...] = ()

    def can_reuse(self, previous: DependencyMetadata) -> bool:
        """Necessary local condition. The whole dependency closure must also match."""
        return not self.conservative_fallback_required and self == previous


@dataclass(frozen=True)
class CertifiedArtifact(_Record):
    world_id: str
    decl_name: str
    decl_version: str
    decl_kind: DeclKind
    expected_type_digest: str
    level_params: tuple[str, ...]
    level_scope: LevelScope
    dependency_roots: tuple[str, ...]
    trust_policy_id: str
    checked_term_digest: str
    body_digest: str
    env_digest: str
    transitive_axioms: tuple[str, ...]
    promise_kind: PromiseKind = PromiseKind.K

    @property
    def artifact_id(self) -> str:
        return self.digest


@dataclass(frozen=True)
class CandidateStatement(_Record):
    """An obligation only. The prefix and conclusion come from the frozen manifest."""

    candidate_id: str
    world_id: str
    decl_name: str
    decl_version: str
    header: str
    statement: str
    boundary_manifest_id: str
    premise_prefix_src: str
    conclusion_src: str


@dataclass(frozen=True)
class ClientRoute(_Record):
    route_id: str
    query_id: str
    goal_digest: str
    support_artifact_ids: tuple[str, ...]
    is_planned_only: bool = False
    active: bool = True


@dataclass(frozen=True)
class RefutationRecord(_Record):
    refutation_id: str
    world_id: str
    decl_name: str
    decl_version: str
    target_digest: str
    level_scope: LevelScope
    transitive_axioms: tuple[str, ...]
    witness_expr: str | None
    checked_term_digest: str


@dataclass(frozen=True)
class PublishedManifest(_Record):
    """The active cut at budget b. None denotes an unlimited drain."""

    epoch: int
    b: int | None
    artifacts: tuple[CertifiedArtifact, ...]
    routes: tuple[ClientRoute, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.epoch < 0 or (self.b is not None and self.b < 0):
            raise ValueError("Negative epoch or budget")
        if not all(isinstance(a, CertifiedArtifact) for a in self.artifacts):
            raise TypeError("Only certified artifacts can be published")
        ids = {a.artifact_id for a in self.artifacts}
        if len(ids) != len(self.artifacts):
            raise ValueError("Duplicate published artifact")
        seen = set()
        for route in self.routes:
            if not isinstance(route, ClientRoute) or not route.active or route.is_planned_only:
                raise ValueError("Only active certified routes can be published")
            if route.route_id in seen or not route.support_artifact_ids or not ids.issuperset(
                route.support_artifact_ids
            ):
                raise ValueError("Duplicate or unsupported route")
            seen.add(route.route_id)


@dataclass(frozen=True)
class QueryObligation(_Record):
    query_id: str
    target_decl: str
    release_time: int | float
    deadline_time: int | float
    value: int | float
    delivery_time: int | float | None = None
    paid: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.release_time > self.deadline_time or self.value <= 0:
            raise ValueError("Invalid query window or value")
        if self.delivery_time is not None:
            if not self.release_time <= self.delivery_time <= self.deadline_time:
                raise ValueError("Delivery outside query window")
        elif self.paid:
            raise ValueError("Undelivered query cannot be paid")


@dataclass(frozen=True)
class GuardVocabEntry(_Record):
    guard_id: str
    predicate: str
    argument_types: tuple[str, ...]
    allowed_arguments: tuple[str, ...]


@dataclass(frozen=True)
class SemanticDomainContract(_Record):
    contract_id: str
    mode: DomainContractMode
    domain_src: str | None = None
    required_src: str | None = None
    allowed_src: str | None = None
    guard_vocabulary: tuple[GuardVocabEntry, ...] = ()

    @property
    def is_installable(self) -> bool:
        """L4 eligibility only. Actual installation still requires checked evidence."""
        return self.mode in (DomainContractMode.EXACT_RECOVERY, DomainContractMode.ENVELOPE)


@dataclass(frozen=True)
class AdmissionRecord(_Record):
    attempt_id: str
    candidate_id: str
    status: AttemptStatus
    reserved_lean_ops: int
    reserved_llm_calls: int
    reserved_tokens: int
    reserved_wall_seconds: int | float
    realized_cost: int | float = 0.0
    evidence_digest: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if min(self.reserved_lean_ops, self.reserved_llm_calls, self.reserved_tokens,
               self.reserved_wall_seconds, self.realized_cost) < 0:
            raise ValueError("Negative reservation or realized cost")
