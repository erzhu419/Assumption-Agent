"""Witness regression, validation, and provenance for Stage 1A policy updates."""

from __future__ import annotations

import math
from collections import Counter
from copy import deepcopy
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
    if record.valid_trial is not True:
        raise ValueError("invalid or blocked trial cannot earn witness predicates")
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


_U_GRID = (0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92, 0.99)


def mixture_martingale_lcb(deltas: Iterable[float], alpha: float = .05) -> float:
    """Invert the fixed uniform mixture on independent paired stream deltas."""
    data = tuple(deltas)
    if not 0 < alpha < 1 or any(not -1 <= d <= 1 for d in data):
        raise ValueError("invalid alpha or paired utility difference")
    if not data:
        return -math.inf
    # Matched policies often have many exactly equal (especially zero) deltas.
    samples = sorted(Counter((d + 1.) / 2. for d in data).items())

    def log_wealth(m):
        logs = [math.fsum(n * math.log(1 - u + u * x / m) for x, n in samples)
                for u in _U_GRID]
        peak = max(logs)
        return peak + math.log(math.fsum(math.exp(v - peak) for v in logs) / len(logs))

    threshold = -math.log(alpha)  # log(1 / alpha) without overflow at tiny alpha
    lo, hi = 1e-12, 1.
    if log_wealth(lo) < threshold:
        return -1.
    if log_wealth(hi) >= threshold:
        return 1.
    # Keep the rejecting endpoint until no representable midpoint remains.
    while lo < (mid := (lo + hi) / 2) < hi:
        if log_wealth(mid) >= threshold:
            lo = mid
        else:
            hi = mid
    return 2. * lo - 1.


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
        if (node.kind in ("obs", "val")) != (not node.provenance_ids):
            raise ValueError("observations and validation samples must be the only roots")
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


@dataclass(frozen=True, slots=True)
class ValidationLedger:
    """Independent samples and the original test to repeat on withdrawal."""

    group_deltas: dict[str, dict[str, float]]
    target_deltas: dict[str, float]
    per_bound_alpha: float
    witnesses: dict[str, PredicateVector]
    dependency_valid: bool
    bound: str

    def admits(self, baseline: Witnesses) -> bool:
        lcb = mixture_martingale_lcb if self.bound == "mixture_martingale" else hoeffding_lcb
        bounds = {g: lcb(sample.values(), self.per_bound_alpha)
                  for g, sample in self.group_deltas.items()}
        target = lcb(self.target_deltas.values(), self.per_bound_alpha)
        # An empty sample gives -inf, rejected by admit's finiteness check.
        return admit(baseline, self.witnesses, bounds, target, self.dependency_valid)

    def surviving(self, graph: DependencyGraph) -> ValidationLedger:
        def keep(sample):
            return {v: d for v, d in sample.items() if graph.valid(v)}

        return replace(self, group_deltas={g: keep(s) for g, s in self.group_deltas.items()},
                       target_deltas=keep(self.target_deltas))


@dataclass(frozen=True, slots=True)
class _ValidationPlan:
    bound: str
    max_attempts: int | None

    def __post_init__(self):
        if type(self.bound) is not str or self.bound not in ("mixture_martingale", "hoeffding"):
            raise ValueError("unknown validation bound")
        if self.max_attempts is not None and (type(self.max_attempts) is not int
                                              or self.max_attempts <= 0):
            raise ValueError("max_attempts must be a positive integer or None")

    def attempt_alpha(self, index: int) -> float:
        if self.max_attempts is None:
            return math.ldexp(.05, -index)
        return .05 / self.max_attempts if index <= self.max_attempts else 0.


class InheritanceGate(Generic[P]):
    """Keep policy history separate from the irreversible witness high-water marks.

    An absent P0 witness panel enables provisional transfer only. The evaluator
    supplies validation deltas keyed by independent stream, never by frame.
    """

    def __init__(self, baseline: Witnesses | None = None, *,
                 graph: DependencyGraph | None = None, groups: Iterable[str] = ("nominal",),
                 bound: str = "mixture_martingale", max_attempts: int | None = None):
        self.graph = graph
        self._plan = _ValidationPlan(bound, max_attempts)
        self._commit_attempts = 0
        self._initial_baseline = dict(baseline or {})
        self._baseline = self._initial_baseline.copy()
        self._groups = frozenset(groups)
        self._used = set(self._baseline)
        self._history: list[Proposal[P]] = []
        self._pending: Proposal[P] | None = None
        self._commit_baselines: dict[str, Witnesses] = {}
        self._commit_witnesses: dict[str, Witnesses] = {}
        self._validation_ledgers: dict[str, ValidationLedger] = {}
        self._val_users: dict[str, set[str]] = {}

    @property
    def bound(self) -> str:
        return self._plan.bound

    @property
    def max_attempts(self) -> int | None:
        return self._plan.max_attempts

    @property
    def commit_attempts(self) -> int:
        return self._commit_attempts

    @property
    def validation_ledgers(self) -> Mapping[str, ValidationLedger]:
        """Detached audit snapshot. External changes cannot alter revalidation."""
        return MappingProxyType(deepcopy(self._validation_ledgers))

    @property
    def baseline(self) -> Witnesses:
        return MappingProxyType(self._baseline)

    @property
    def outstanding_obligations(self) -> dict[str, tuple[str, ...]]:
        current = self.committed
        panel = self._commit_witnesses[current.cert_id] if current else self._initial_baseline
        missing = {}
        for w, required in self._baseline.items():
            lost = tuple(f.name for f in fields(required)
                         if getattr(required, f.name) and not getattr(panel[w], f.name))
            if lost:
                missing[w] = lost
        return missing

    @property
    def policy_qualification(self) -> str:
        return "degraded_fallback" if self.outstanding_obligations else "qualified"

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

    def discard_derived(self) -> None:
        """Reset graphless policy state, preserving obligations and validation spending."""
        if self.graph is not None:
            raise ValueError("use causal withdrawal for a graph-backed policy")
        self._pending = None
        self._history.clear()
        self._commit_baselines.clear()
        self._commit_witnesses.clear()
        self._validation_ledgers.clear()

    def reserve_test(self, stream_id: str) -> None:
        if stream_id in self._used:
            raise ValueError("test stream already used")
        self._used.add(stream_id)

    def support_available(self, support_id: str) -> bool:
        """Generated rebuild names must also respect opaque stream and node IDs."""
        if type(support_id) is not str or not support_id or support_id in self._used:
            return False
        prefixes = ("", "law:", "memo:", "cert:")
        return self.graph is None or all(prefix + support_id not in self.graph._nodes
                                         for prefix in prefixes)

    def freeze(self, payload: P, support_id: str, t: int, *,
               dependencies: tuple[str, ...] = (),
               raw_obs_ids: tuple[str, ...] = ()) -> Proposal[P]:
        """Freeze a new support or rebuild from existing active observation roots."""
        if not self.support_available(support_id):
            raise ValueError("need a fresh support stream")
        cert = f"cert:{support_id}"
        if self.graph is not None:
            law, memo = f"law:{support_id}", f"memo:{support_id}"
            if any(not self.graph.valid(k) or self.graph[k].status != "active"
                   or self.graph[k].valid_from_t > t for k in raw_obs_ids + dependencies):
                raise ValueError("need active causal dependencies")
            if any(self.graph[k].kind != "obs" for k in raw_obs_ids):
                raise ValueError("rebuild requires raw observations")
            if not raw_obs_ids:
                self.graph.add(EvidenceNode(support_id, "obs", t))
                raw_obs_ids = (support_id,)
            self.graph.add(EvidenceNode(law, "law", t, raw_obs_ids + dependencies, "provisional"))
            self.graph.add(EvidenceNode(memo, "memo", t, (law,), "provisional"))
            self.graph.add(EvidenceNode(cert, "cert", t, (memo,), "provisional"))
        elif dependencies or raw_obs_ids:
            raise ValueError("flat model pool has no dependency edges")
        self._used.add(support_id)
        self._pending = Proposal(payload, support_id, "provisional", cert)
        return self._pending

    def commit(self, witnesses: Witnesses, group_deltas: Mapping[str, Mapping[str, float]],
               target_deltas: Mapping[str, float], *, dependency_valid: bool = True) -> bool:
        """A single validation attempt consumes a provisional candidate, even on failure."""
        self._commit_attempts += 1
        alpha = self._plan.attempt_alpha(self.commit_attempts) / (len(self._groups) + 1)
        pending, self._pending = self.provisional, None
        if not alpha or pending is None or group_deltas.keys() != self._groups:
            return False
        streams = set(target_deltas)
        for sample in group_deltas.values():
            if streams.intersection(sample):
                return False
            streams.update(sample)
        if (self._used.intersection(streams)
                or any(type(v) is not str or not v for v in streams)
                or (self.graph is not None and streams.intersection(self.graph._nodes))):
            return False
        self._used.update(streams)
        ledger = ValidationLedger({g: dict(s) for g, s in group_deltas.items()},
                                  dict(target_deltas), alpha, dict(witnesses),
                                  dependency_valid, self.bound)
        if not ledger.admits(self.baseline):
            return False
        cert = pending.cert_id
        if self.graph is not None:
            # Track samples separately from DAG parents because losing one
            # sample may still leave sufficient evidence to retain the policy.
            commit_t = self.graph[cert].valid_from_t
            for val_id in sorted(streams):
                self.graph.add(EvidenceNode(val_id, "val", commit_t))
                self._val_users.setdefault(val_id, set()).add(cert)
            for prefix in ("law", "memo", "cert"):
                self.graph._activate(f"{prefix}:{pending.support_id}")
        self._validation_ledgers[cert] = ledger
        self._commit_baselines[cert] = self._baseline.copy()
        self._commit_witnesses[cert] = ledger.witnesses
        self._history.append(replace(pending, status="committed"))
        self._baseline = {w: old.union(ledger.witnesses[w]) for w, old in self.baseline.items()}
        return True

    def invalidate(self, root_id: str) -> set[str]:
        if self.graph is None:
            raise ValueError("flat model pool does not support causal withdrawal")
        removed = self.graph.invalidate(root_id)
        # Include samples revoked directly on the graph since the last notice.
        # Consume each withdrawn sample once, even if its certificate survives.
        while withdrawn := self._val_users.keys() & self.graph._revoked:
            affected = set()
            for val_id in withdrawn:
                affected.update(self._val_users.pop(val_id))
            for cert in sorted(affected):
                if self.graph.valid(cert):
                    ledger = self._validation_ledgers[cert].surviving(self.graph)
                    self._validation_ledgers[cert] = ledger
                    if not ledger.admits(self._commit_baselines[cert]):
                        removed.update(self.graph.invalidate(cert))
        return removed
