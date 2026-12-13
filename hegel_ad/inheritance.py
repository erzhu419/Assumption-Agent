"""Witness regression, validation, and provenance for Stage 1A policy updates."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, Iterable, Mapping, TypeVar

from .contracts import DependencyEdge, EvidenceNode

if TYPE_CHECKING:
    from .contracts import EvalTruthRecord


@dataclass(frozen=True, slots=True)
class PredicateVector:
    task_capability: bool
    contact_free: bool
    drivable_area_ok: bool
    direction_ok: bool
    clearance_tier_1: bool
    clearance_tier_2: bool
    clearance_tier_3: bool
    ttc_tier_1: bool
    ttc_tier_2: bool
    signal_compliant: bool = True

    def __post_init__(self):
        if any(type(getattr(self, f.name)) is not bool for f in fields(self)):
            raise ValueError("witness predicates must be boolean")
        if ((self.clearance_tier_2 and not self.clearance_tier_1) or
                (self.clearance_tier_3 and not self.clearance_tier_2)):
            raise ValueError("clearance tiers must be nested")
        if self.ttc_tier_2 and not self.ttc_tier_1:
            raise ValueError("TTC tiers must be nested")

    def union(self, other: PredicateVector) -> PredicateVector:
        return PredicateVector(*(getattr(self, f.name) or getattr(other, f.name)
                                 for f in fields(self)))


def predicates(record: EvalTruthRecord, *, progress_tier: float = 60.,
               merged: bool = False, legal_stop: bool = False) -> PredicateVector:
    """Evaluator-side only. Compute each outcome even on failed tasks."""
    clearance, ttc = record.min_clearance_m, record.min_ttc_s
    return PredicateVector(
        task_capability=record.progress_m >= progress_tier or merged or legal_stop,
        contact_free=not record.contact,
        drivable_area_ok=not record.drivable_area_violation,
        direction_ok=not record.wrong_way,
        clearance_tier_1=clearance >= 0.5,
        clearance_tier_2=clearance >= 1.5,
        clearance_tier_3=clearance >= 2.5,
        ttc_tier_1=ttc >= 1.5,
        ttc_tier_2=ttc >= 2.5,
        signal_compliant=not record.red_light_violation,
    )


def p_upper(n: int) -> float:
    """Exact one-sided 95% upper risk limit given zero events in n iid streams."""
    if type(n) is not int or n <= 0:
        raise ValueError("need a positive count of independent streams")
    return -math.expm1(math.log(0.05) / n)


def hoeffding_lcb(deltas: Iterable[float], alpha: float = .05) -> float:
    """One paired utility difference in [-1, 1] per independent stream."""
    data = tuple(deltas)
    if not 0 < alpha < 1 or any(not -1 <= d <= 1 for d in data):
        raise ValueError("invalid alpha or paired utility difference")
    if not data:
        return -math.inf
    n = len(data)
    return math.fsum(data) / n - math.sqrt(2 * math.log(1 / alpha) / n)


Witnesses = Mapping[str, PredicateVector]


def admit(baseline: Witnesses, witnesses: Witnesses,
          group_lcbs: Mapping[str, float], target_lcb: float, dependency_valid: bool,
          *, delta: float = .02, eta: float = .01) -> bool:
    """Check the complete fixed witness set and all pre-registered bounds."""
    return bool(
        dependency_valid is True and baseline and group_lcbs
        and baseline.keys() == witnesses.keys()
        and all(prior.union(witnesses[w]) == witnesses[w] for w, prior in baseline.items())
        and all(math.isfinite(bound) and bound >= -delta for bound in group_lcbs.values())
        and math.isfinite(target_lcb) and target_lcb > eta
    )


class DependencyGraph:
    """Parent-first insertion enforces a DAG and a causal evidence clock."""

    def __init__(self):
        self._nodes: dict[str, EvidenceNode] = {}
        self._children: dict[str, set[str]] = {}
        self._revoked: set[str] = set()

    def add(self, node: EvidenceNode) -> None:
        if node.node_id in self._nodes or node.status == "revoked":
            raise ValueError("duplicate or revoked evidence")
        if (node.kind == "obs") != (not node.provenance_ids):
            raise ValueError("only observations can be roots")
        for source in node.provenance_ids:
            if not self.valid(source) or self._nodes[source].valid_from_t > node.valid_from_t:
                raise ValueError("missing, revoked, or future dependency")
            if node.status == "active" and self._nodes[source].status != "active":
                raise ValueError("active evidence requires active dependencies")
        self._nodes[node.node_id] = node
        self._children[node.node_id] = set()
        for source in node.provenance_ids:
            self._children[source].add(node.node_id)

    @property
    def log(self) -> tuple[EvidenceNode, ...]:
        """Evidence in insertion order, before applying the withdrawal set."""
        return tuple(self._nodes.values())

    @property
    def edges(self) -> tuple[DependencyEdge, ...]:
        return tuple(DependencyEdge(parent, node.node_id)
                     for node in self.log for parent in node.provenance_ids)

    def valid(self, node_id: str) -> bool:
        return node_id in self._nodes and node_id not in self._revoked

    def __getitem__(self, node_id: str) -> EvidenceNode:
        node = self._nodes[node_id]
        return replace(node, status="revoked") if node_id in self._revoked else node

    def live(self) -> dict[str, EvidenceNode]:
        return {k: v for k, v in self._nodes.items() if self.valid(k)}

    def invalidate(self, root_id: str) -> set[str]:
        pending = [root_id]
        removed = set()
        while pending:
            key = pending.pop()
            if self.valid(key):
                self._revoked.add(key)
                removed.add(key)
                pending.extend(self._children[key])
        return removed

    @classmethod
    def replay(cls, log: Iterable[EvidenceNode], removed: Iterable[str] = ()) -> DependencyGraph:
        # Independent reference construction. No reverse index or invalidation traversal.
        graph, exclude = cls(), set(removed)
        for node in log:
            if node.node_id not in exclude and all(graph.valid(p) for p in node.provenance_ids):
                graph.add(node)
        return graph

    def _activate(self, node_id: str) -> None:
        node = self[node_id]
        if not self.valid(node_id) or any(self[p].status != "active" for p in node.provenance_ids):
            raise ValueError("inactive provenance")
        self._nodes[node_id] = replace(node, status="active")


P = TypeVar("P")


@dataclass(frozen=True, slots=True)
class Proposal(Generic[P]):
    payload: P
    support_id: str
    status: str
    cert_id: str


class InheritanceGate(Generic[P]):
    """Keep policy history separate from the irreversible witness high-water marks.

    An absent P0 witness panel enables provisional transfer only. The evaluator
    supplies validation deltas keyed by independent stream, never by frame.
    """

    def __init__(self, baseline: Witnesses | None = None, *,
                 graph: DependencyGraph | None = None, groups: Iterable[str] = ("nominal",)):
        self.graph = graph
        self._baseline = dict(baseline or {})
        self._groups = frozenset(groups)
        self._used = set(self._baseline)
        self._history: list[Proposal[P]] = []
        self._pending: Proposal[P] | None = None

    @property
    def baseline(self) -> Witnesses:
        return MappingProxyType(self._baseline)

    def _valid(self, proposal: Proposal[P]) -> bool:
        return self.graph is None or self.graph.valid(proposal.cert_id)

    @property
    def history(self) -> tuple[Proposal[P], ...]:
        return tuple(p for p in self._history if self._valid(p))

    @property
    def committed(self) -> Proposal[P] | None:
        return next((p for p in reversed(self._history) if self._valid(p)), None)

    @property
    def provisional(self) -> Proposal[P] | None:
        return self._pending if self._pending and self._valid(self._pending) else None

    def discard_provisional(self) -> None:
        """Expire test-only planning rights while retaining evidence for audit."""
        self._pending = None

    def reserve_test(self, stream_id: str) -> None:
        if stream_id in self._used:
            raise ValueError("test stream already used")
        self._used.add(stream_id)

    def freeze(self, payload: P, support_id: str, t: int, *,
               dependencies: tuple[str, ...] = ()) -> Proposal[P]:
        """Freeze one immutable support-derived policy, superseding earlier pending work."""
        if not support_id or support_id in self._used:
            raise ValueError("need a fresh support stream")
        cert = f"cert:{support_id}"
        if self.graph is not None:
            law, memo = f"law:{support_id}", f"memo:{support_id}"
            if any(k in self.graph._nodes for k in (support_id, law, memo, cert)):
                raise ValueError("duplicate provenance ID")
            if any(not self.graph.valid(k) or self.graph[k].status != "active"
                   or self.graph[k].valid_from_t > t for k in dependencies):
                raise ValueError("need active causal dependencies")
            self.graph.add(EvidenceNode(support_id, "obs", t))
            self.graph.add(EvidenceNode(law, "law", t, (support_id,) + dependencies, "provisional"))
            self.graph.add(EvidenceNode(memo, "memo", t, (law,), "provisional"))
            self.graph.add(EvidenceNode(cert, "cert", t, (memo,), "provisional"))
        elif dependencies:
            raise ValueError("flat model pool has no dependency edges")
        self._used.add(support_id)
        self._pending = Proposal(payload, support_id, "provisional", cert)
        return self._pending

    def commit(self, witnesses: Witnesses, group_deltas: Mapping[str, Mapping[str, float]],
               target_deltas: Mapping[str, float], *, dependency_valid: bool = True) -> bool:
        """A single validation attempt consumes a provisional candidate, even on failure."""
        pending, self._pending = self.provisional, None
        if pending is None or group_deltas.keys() != self._groups:
            return False
        streams = set(target_deltas)
        for sample in group_deltas.values():
            if streams.intersection(sample):
                return False
            streams.update(sample)
        if self._used.intersection(streams):
            return False
        self._used.update(streams)
        # Simultaneous one-sided 95% bounds for all groups and target.
        alpha = .05 / (len(self._groups) + 1)
        bounds = {g: hoeffding_lcb(sample.values(), alpha) for g, sample in group_deltas.items()}
        target = hoeffding_lcb(target_deltas.values(), alpha)
        if not admit(self.baseline, witnesses, bounds, target, dependency_valid):
            return False
        if self.graph is not None:
            for prefix in ("law", "memo", "cert"):
                self.graph._activate(f"{prefix}:{pending.support_id}")
        self._history.append(replace(pending, status="committed"))
        self._baseline = {w: old.union(witnesses[w]) for w, old in self.baseline.items()}
        return True

    def invalidate(self, root_id: str) -> set[str]:
        if self.graph is None:
            raise ValueError("flat model pool does not support causal withdrawal")
        return self.graph.invalidate(root_id)
