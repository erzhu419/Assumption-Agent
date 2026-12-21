"""Host-maintained, version-pinned support and revision transactions."""

from __future__ import annotations

import hashlib
import secrets
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from .manifest import SplitCustodyError, _EpisodeSeal
from .schema_lift import SchemaError
from .types import (
    ActionVerb, CommitVector, EpisodeState, EpistemicNode, EvidenceKind, FrozenMap, LiftCandidate, NodeStatus,
    ObservationEntry, ProbeQuery, TariffTable, TaskDelivery, WireAction, exact, freeze, record_identity,
)


def compute_grounded_support(
    grounded_roots: set[str], proofs: dict[str, list[tuple[str, ...]]]
) -> set[str]:
    """Forward chain. A clause fires only after its last distinct premise."""
    waiting = defaultdict(list)
    remaining = {}
    queue = deque(grounded_roots)
    for node, clauses in proofs.items():
        for index, clause in enumerate(clauses):
            key = node, index
            required = set(clause)
            remaining[key] = len(required)
            if not required:
                queue.append(node)
            for premise in required:
                waiting[premise].append(key)
    active = set()
    while queue:
        node = queue.popleft()
        if node in active:
            continue
        active.add(node)
        for key in waiting[node]:
            remaining[key] -= 1
            if not remaining[key]:
                queue.append(key[0])
    return active


def compute_impact_region(
    seeds: set[str], old_edges: set[tuple[str, str]], new_edges: set[tuple[str, str]]
) -> set[str]:
    outgoing = defaultdict(set)
    for source, target in old_edges | new_edges:
        outgoing[source].add(target)
    reached = set(seeds)
    queue = deque(seeds)
    while queue:
        new = outgoing[queue.popleft()] - reached
        reached.update(new)
        queue.extend(new)
    return reached


class BudgetExceeded(ValueError):
    """An action would exceed the remaining logical budget."""


@dataclass(frozen=True)
class DomainVerifiers:
    """Host registry captured once at episode creation, outside the wire grammar."""

    domain: str
    obligations: tuple
    run_probe: Callable
    decode_witness: Callable
    contradicts: Callable
    verify_lift: Callable
    verify_delivery: Callable
    find_counterexample: Callable


class ObservationJournal:
    """The host owns writes. Public readers receive immutable snapshots."""

    def __init__(self, domain="", manifest_digest=None):
        self._domain = domain
        self._episode = _EpisodeSeal(manifest_digest)
        self._entries: list[ObservationEntry] = []
        self._counts = Counter()
        self._spent = Fraction(0)

    @property
    def episode_id(self) -> str:
        return self._episode.episode_id

    @property
    def entries(self) -> tuple[ObservationEntry, ...]:
        return tuple(self._entries)

    @property
    def cost_counts(self) -> Mapping[str, Fraction]:
        return FrozenMap(self._counts)

    @property
    def spent(self) -> Fraction:
        return self._spent

    total_spend = spent

    def _accounting(self, tariffs):
        counts = Counter()
        spend = Fraction()
        for index, entry in enumerate(self._entries):
            if entry.entry_id != index or entry.step != index:
                raise ValueError("Broken ledger sequence")
            if entry.kind == "seal" and entry.target_id != self.episode_id:
                raise SplitCustodyError("Terminal seal belongs to a different episode")
            if entry.kind == "cost":
                key, price = tariffs.resolve(entry.outcome, self._domain)
                if (key, price) != (entry.cost_key, entry.cost_amount):
                    raise ValueError("Inconsistent tariff receipt")
                counts[key] += 1
                spend += price
            elif entry.cost_key is not None:
                raise ValueError("Unexpected cost on a verdict")
        return counts, spend

    def reconstructed_tariff_spend(self, tariffs: TariffTable) -> Fraction:
        counts, spend = self._accounting(tariffs)
        if dict(counts) != dict(self._counts):
            raise ValueError("Inconsistent cost counters")
        return spend

    def _append(self, kind, target_id=None, outcome=None, *, verified=False,
                payload=None, cost_key=None, cost_amount=Fraction(0), node=None,
                evidence_kind=None, backend=None) -> ObservationEntry:
        index = len(self._entries)
        if node is not None and node.node_id != target_id:
            raise ValueError("Mismatched verification target")
        entry = ObservationEntry(index, index, kind, target_id, outcome, cost_key,
                                 cost_amount, verified, payload, node.version if node else None,
                                 node.artifact_digest if node else None, evidence_kind, backend)
        self._entries.append(entry)
        if cost_key is not None:
            self._counts[cost_key] += 1
            self._spent += entry.cost_amount
        return entry


def token_count(text: str, tokenizer=None) -> int:
    """Upper bound for byte-level BPE, including each digit, separator and space.

    Even a subword with no merges uses at most one token per UTF-8 byte.
    An optional loaded tokenizer also checks the exact serialized input.
    """
    budget = len(text.encode("utf-8"))
    if tokenizer is not None:
        budget = max(budget, len(tokenizer.encode(text, add_special_tokens=False)))
    return budget


@dataclass(frozen=True)
class FrontierPage:
    records: tuple[str, ...]
    summary: str

    def __str__(self):
        return "\n".join((*self.records, self.summary))

    @property
    def tokens(self):
        return token_count(str(self))


@dataclass(frozen=True)
class RevisionTransaction:
    transaction_id: int
    definitions: Mapping[str, EpistemicNode]
    bindings: Mapping[str, Mapping[str, int]]
    edges: frozenset[tuple[str, str]]


@dataclass(frozen=True)
class _JournalState:
    definitions: Mapping[str, EpistemicNode]
    bindings: Mapping[str, Mapping[str, int]]
    archive: Mapping[tuple[str, int], EpistemicNode]
    versions: Mapping[str, int]
    negative: Mapping[tuple[str, int], str]
    deliveries: Mapping[str, tuple[str, int, Any]]
    extra_edges: frozenset[tuple[str, str]]
    cost_counts: Mapping[str, int]
    spent: Fraction
    state: EpisodeState
    terminal_decisions: tuple | None
    pins_valid: bool


@dataclass(frozen=True)
class RebuildResult:
    verdicts: Mapping[str, NodeStatus]
    grounded: frozenset[str]
    supports: Mapping[str, tuple[tuple[str, ...], ...]]
    deployed: Mapping[str, Any]
    nodes: Mapping[str, EpistemicNode]
    history: _JournalState


def _premises(node: EpistemicNode):
    for clause in node.support_clauses:
        yield from clause
    if node.scope_guard_id:
        yield node.scope_guard_id


def _eligible(node: EpistemicNode) -> bool:
    # Bounded checks certify only the finite scope specified by the host.
    return (node.status in (NodeStatus.CERT, NodeStatus.LIMIT_CASE)
            and node.evidence_kind in (EvidenceKind.PROVED, EvidenceKind.BOUNDED_PASS))


_NEGATIVE_PRIORITY = {"suspension": 1, "revocation": 2, "refutation": 3}


def _record_negative(negative, key, kind):
    """Retain the strongest verified finding for each certificate version."""
    if key not in negative or _NEGATIVE_PRIORITY[kind] > _NEGATIVE_PRIORITY[negative[key]]:
        negative[key] = kind


class HegelKernel:
    """Trusted methods take private IDs. The wire executor takes public handles.

    Definitions and proof bindings are the graph of immutable certificates.
    A replacement never silently rewires a proof to a different version.
    Inspection edges are redundant with proof dependencies by design.
    """

    def __init__(self, nodes: Iterable[EpistemicNode] = (), tariffs: TariffTable = TariffTable(),
                 *, edges=(), budget: Fraction | None = None, domain: str = "",
                 registry: DomainVerifiers | None = None, manifest_digest=None, tokenizer=None):
        if registry and (registry.domain != domain or any(o.domain != domain for o in registry.obligations)):
            raise ValueError("Inconsistent verifier registry")
        self._registry = registry
        self._state = EpisodeState.ACTIVE
        self._checking_terminal = False
        self._checking_direct = False
        self._terminal_decisions = None
        self._tokenizer = tokenizer
        self._tariffs = tariffs
        self._domain = domain
        self._budget = None if budget is None else exact(budget)
        if self._budget is not None and self._budget < 0:
            raise ValueError("Negative budget")
        self._journal = ObservationJournal(domain, manifest_digest)
        self._episode = self._journal._episode
        self._definitions = {}
        self._versions = {}
        for node in nodes:
            if node.node_id in self._definitions:
                raise ValueError("Duplicate node")
            self._definitions[node.node_id] = node
            self._versions[node.node_id] = node.version
        self._archive = {(k, n.version): n for k, n in self._definitions.items()}
        self._bindings = {key: self._bind(node) for key, node in self._definitions.items()}
        self._extra = frozenset(edges)
        self._initial = tuple(self._definitions.values())
        self._initial_edges = self._extra
        self._transaction: RevisionTransaction | None = None
        self._nodes = {}
        self._active = set()
        self._supports = {}
        self._negative = {}
        self._deliveries = {}
        self._salt = secrets.token_bytes(32)
        self._aliases = {}
        self._visible = set()
        self._previous_edges = frozenset()
        self._refresh(set(self._definitions), set())
        self._visible.update(self._spine[:6])
        self._exposed = self._visible.copy()

    @property
    def episode_id(self) -> str:
        return self._episode.episode_id

    @property
    def journal(self) -> ObservationJournal:
        if type(self._journal) is not ObservationJournal or self._journal._episode is not self._episode:
            raise SplitCustodyError("Journal does not belong to this episode")
        return self._journal

    @property
    def tariffs(self):
        return self._tariffs

    @property
    def domain(self):
        return self._domain

    @property
    def state(self):
        return self._state

    @property
    def terminal_decisions(self):
        return self._terminal_decisions

    @property
    def proof_bindings(self):
        return MappingProxyType(self._bindings)

    def _require_active(self):
        if self._state is not EpisodeState.ACTIVE:
            raise RuntimeError("Episode is sealed")

    @property
    def nodes(self):
        return MappingProxyType(self._nodes)

    @property
    def archive(self):
        """Host-only original definitions. Only live grounded nodes can deploy."""
        return MappingProxyType(self._archive)

    @property
    def grounded(self):
        return frozenset(self._active)

    @property
    def active_supports(self):
        return MappingProxyType(self._supports)

    @property
    def deployed(self):
        return FrozenMap({k: v[2] for k, v in self._deliveries.items()})

    @property
    def remaining_budget(self):
        spent = self.journal.spent
        return None if self._budget is None else self._budget - spent

    def _bind(self, node):
        return FrozenMap({key: self._definitions[key].version if key in self._definitions else 0
                          for key in _premises(node)})

    @property
    def edges(self):
        result = set(self._extra)
        for key, node in self._definitions.items():
            result.update((p, key) for p in _premises(node))
            for tag in node.namespace_tags:
                result.update(((tag, key), (key, tag)))
        return frozenset(result)

    def _valid(self, key, required):
        pins = self._bindings[key]
        return all(p in self._definitions and self._definitions[p].version == pins[p] for p in required)

    def _refresh(self, seeds, old_edges):
        """Re-seed the affected subgraph from its trusted outside boundary."""
        current = self.edges
        if current != old_edges:
            self._previous_edges = frozenset(old_edges)
        self.last_impact = frozenset(compute_impact_region(seeds, self._previous_edges, current))
        affected = self.last_impact.intersection(self._definitions)
        self._active.difference_update(self.last_impact)
        roots = set(self._active)
        proofs = {}
        for key in affected:
            node = self._definitions[key]
            self._supports.pop(key, None)
            if (key, node.version) in self._negative or not _eligible(node):
                continue
            guard = (node.scope_guard_id,) if node.scope_guard_id else ()
            if not guard and not node.support_clauses:
                roots.add(key)
            else:
                proofs[key] = [c + guard for c in node.support_clauses or ((),)
                               if self._valid(key, c + guard)]
        self._active = compute_grounded_support(roots, proofs)
        for key in affected:
            node = self._definitions[key]
            status = node.status
            evidence = node.evidence_kind
            negative = self._negative.get((key, node.version))
            if negative == "refutation" or status == NodeStatus.REFUTED:
                status, evidence = NodeStatus.REFUTED, EvidenceKind.DISPROVED
            elif negative or (key not in self._active and status != NodeStatus.PROVISIONAL):
                status = NodeStatus.SUSPECT
            elif key in self._active:
                self._supports[key] = tuple(c for c in proofs.get(key, ()) if set(c) <= self._active)
            self._nodes[key] = replace(node, status=status, evidence_kind=evidence)
        for obligation, (key, version, _) in tuple(self._deliveries.items()):
            if key not in self._active or self._definitions[key].version != version:
                self.journal._append("withdraw", key, obligation, verified=True, payload=version,
                                     node=self._archive[key, version])
                del self._deliveries[obligation]
        self.rebuild_index()

    def set_edges(self, edges: Iterable[tuple[str, str]]):
        self._require_active()
        old = self.edges
        new = frozenset(edges)
        seeds = {source for source, _ in self._extra ^ new}
        self._extra = new
        self.journal._append("edges", payload=new)
        self._refresh(seeds, old)

    def _install(self, node: EpistemicNode):
        old = self.edges
        key = node.node_id
        if node.version <= self._versions.get(key, 0):
            raise ValueError("Version has already been used")
        self._versions[key] = node.version
        self._archive[key, node.version] = node
        self._definitions[key] = node
        self._bindings[key] = self._bind(node)
        self.journal._append("install", key, node.version, node=node,
                             payload=(node, self._bindings[key]))
        self._refresh({key}, old)

    def certify(self, node: EpistemicNode, verifier: Callable[[EpistemicNode], bool]) -> bool:
        """Trusted verifier for new roots, proofs, guards and replacement artifacts."""
        if node.version <= self._versions.get(node.node_id, 0):
            raise ValueError("Version has already been used")
        self.charge("verify", node.node_id)
        verdict = verifier(node) if _eligible(node) else False
        passed = verdict is True
        evidence = verdict if isinstance(verdict, EvidenceKind) else (
            node.evidence_kind if passed else EvidenceKind.UNKNOWN)
        self.journal._append("certification", node.node_id, passed, verified=passed,
                             node=node, evidence_kind=evidence, payload=node.version)
        if passed:
            self._install(node)
        return passed

    def assume(self, node_id: str, claim: str) -> EpistemicNode:
        self._require_active()
        if node_id in self._definitions:
            raise ValueError("An assumption needs a fresh ID")
        node = EpistemicNode(node_id, self._versions.get(node_id, 0) + 1, claim=claim,
                             status=NodeStatus.PROVISIONAL, evidence_kind=EvidenceKind.UNKNOWN)
        self._install(node)
        self.journal._append("assumption", node_id, claim)
        return node

    def charge(self, key: str, target_id: str | None = None):
        self._require_active()
        billed, amount = self.tariffs.resolve(key, self.domain)
        if self.remaining_budget is not None and amount > self.remaining_budget:
            raise BudgetExceeded(key)
        return self.journal._append("cost", target_id, key, cost_key=billed, cost_amount=amount)

    def probe(self, query: ProbeQuery, run: Callable[[ProbeQuery], Any] | None = None):
        self._require_active()
        callback = self._registry.run_probe if self._registry else run
        if callback is None:
            raise ValueError("No probe executor")
        return self._paid_probe(query, callback)

    def _paid_probe(self, query: ProbeQuery, run: Callable[[ProbeQuery], Any]):
        """Shared by real execution and trusted replay of frozen calibration signals."""
        self.charge("probe." + query.name, query.name)
        receipt = run(query)
        return self.journal._append("observation", query.name, receipt, payload=query.arguments).outcome

    @contextmanager
    def probe_case(self, node, witness, *, inputs=None):
        """Bind an authorized execution to its artifact, even if it fails at runtime."""
        self._require_active()
        self.journal._append("probe_case", node.node_id, verified=True, node=node,
                             payload=witness if inputs is None else inputs)
        try:
            yield
        except SchemaError:
            self.record_verified_contradiction(node, witness, backend="SchemaError")
            raise

    def _negate(self, node, kind, witness, backend=None):
        key, version = node.node_id, node.version
        evidence = EvidenceKind.DISPROVED if kind == "refutation" else EvidenceKind.UNKNOWN
        self.journal._append(kind, key, version, verified=True, payload=witness,
                             node=node, evidence_kind=evidence, backend=backend)
        _record_negative(self._negative, (key, version), kind)
        self._refresh({key}, self.edges)

    def record_verified_contradiction(self, node: EpistemicNode, witness, *, backend=None):
        """Mandatory host safety action. A paid check never needs additional funds."""
        if not self._checking_terminal:
            self._require_active()
        if self._archive[node.node_id, node.version].binding != node.binding:
            raise ValueError("Evidence does not match the evaluated artifact")
        self._negate(node, "refutation", witness, backend)

    def check_direct(self, node: EpistemicNode, check: Callable[[EpistemicNode], bool]) -> tuple[bool, Fraction]:
        """Preserve concrete domain evidence even when the callback returns only a boolean."""
        receipt = self.charge("verify", node.node_id)
        self._checking_direct = True
        try:
            failed = check(node)
        finally:
            self._checking_direct = False
        if type(failed) is not bool:
            raise TypeError("Expected a boolean contradiction check")
        if any(e.kind == "refutation" and e.verified and e.binding == node.binding
               for e in self.journal.entries[receipt.entry_id + 1:]):
            return True, receipt.cost_amount
        if failed:
            # A name-only predicate has not executed a concrete witness.
            witness = self._registry.find_counterexample(node) if self._registry else None
            if witness is None:
                raise ValueError("Direct failure requires a domain counterexample")
            self.record_verified_contradiction(node, witness)
        else:
            self.record_verdict(node, EvidenceKind.BOUNDED_PASS)
        return failed, receipt.cost_amount

    def record_verdict(self, node: EpistemicNode, kind: EvidenceKind, witness=None, *, backend=None):
        if not self._checking_terminal:
            self._require_active()
        if kind is EvidenceKind.DISPROVED:
            self.record_verified_contradiction(node, witness, backend=backend)
            return
        if self._archive[node.node_id, node.version].binding != node.binding:
            raise ValueError("Evidence does not match the evaluated artifact")
        self.journal._append("verification", node.node_id, kind, payload=witness,
                             verified=kind in (EvidenceKind.PROVED, EvidenceKind.BOUNDED_PASS),
                             node=node, evidence_kind=kind, backend=backend)

    def refute_many(self, witnesses: Mapping[str, Any],
                    verifier: Callable[[str, Any], bool | EvidenceKind]):
        """Apply each trusted result before accepting another potentially failing call."""
        verified = set()
        for key, witness in witnesses.items():
            if key not in self._definitions:
                raise KeyError(key)
            witness = freeze(witness)
            node = self._nodes[key]
            self.charge("verify", key)
            verdict = verifier(key, witness)
            kind = EvidenceKind.DISPROVED if verdict is True else (
                verdict if isinstance(verdict, EvidenceKind) else EvidenceKind.UNKNOWN)
            self.record_verdict(node, kind, witness)
            if kind is EvidenceKind.DISPROVED:
                verified.add(key)
        return frozenset(verified)

    def refute(self, target_id: str, witness: Any,
               verifier: Callable[[str, Any], bool | EvidenceKind]) -> bool:
        return bool(self.refute_many({target_id: witness}, verifier))

    def revoke(self, target_id: str, reason: str = ""):
        self._require_active()
        self._negate(self._nodes[target_id], "revocation", reason)

    def suspend(self, target_id: str, reason: Any = ""):
        """Quarantine a certificate pending verified repair of its premises."""
        self._require_active()
        self._negate(self._nodes[target_id], "suspension", reason)

    def invalidate_blanket(self, target_id: str, limit: int = 6):
        self._require_active()
        if not 0 <= limit <= 6:
            raise ValueError("Out of audit bounds")
        region = compute_impact_region({target_id}, self._previous_edges, self.edges)
        return tuple(sorted(region.intersection(self._nodes)))[:limit]

    def deploy(self, target_id: str, delivery: TaskDelivery,
               verifier: Callable[[EpistemicNode, TaskDelivery], bool]) -> bool:
        self._require_active()
        if self._registry:
            raise ValueError("Domain deliveries require a complete terminal vector")
        self.charge("verify", target_id)
        node = self._nodes[target_id]
        verdict = verifier(node, delivery) if target_id in self._active else False
        if verdict is not True:
            kind = verdict if isinstance(verdict, EvidenceKind) else EvidenceKind.UNKNOWN
            self.record_verdict(node, kind, delivery)
            return False
        self._deliver(node, delivery)
        return True

    def _deliver(self, node, delivery):
        target_id, version = node.node_id, node.version
        self._deliveries[delivery.obligation_id] = target_id, version, delivery.value
        self.journal._append("delivery", target_id, version, verified=True,
                             node=node, evidence_kind=EvidenceKind.BOUNDED_PASS,
                             payload=(delivery.obligation_id, delivery.value))

    def begin_transaction(self) -> RevisionTransaction:
        self._require_active()
        if self._transaction is not None:
            raise RuntimeError("Nested revision")
        marker = self.journal._append("begin")
        self._transaction = RevisionTransaction(
            marker.entry_id, FrozenMap(self._definitions), FrozenMap(self._bindings), self._extra
        )
        return self._transaction

    def commit_transaction(self):
        if self._transaction is None:
            raise RuntimeError("No open revision")
        try:
            if not self.full_rebuild_verify():
                raise RuntimeError("Rebuild disagrees with incremental state")
        except BaseException:
            self.rollback_transaction()
            raise
        self.journal._append("commit", outcome=self._transaction.transaction_id)
        self._transaction = None

    def rollback_transaction(self):
        tx = self._transaction
        if tx is None:
            raise RuntimeError("No open revision")
        self.journal._append("rollback", outcome=tx.transaction_id)
        self._transaction = None
        # Do not call the verifier that just failed. Restore journal facts
        # first, then withdraw any restored output invalidated inside the revision.
        rebuilt = self._replay()
        self._definitions = dict(rebuilt.definitions)
        self._bindings = dict(rebuilt.bindings)
        self._archive = dict(rebuilt.archive)
        self._versions = dict(rebuilt.versions)
        self._negative = dict(rebuilt.negative)
        self._extra = rebuilt.extra_edges
        self._deliveries = dict(rebuilt.deliveries)
        self.journal._counts = Counter(rebuilt.cost_counts)
        self.journal._spent = rebuilt.spent
        self._nodes.clear()
        self._supports.clear()
        self._active.clear()
        self._state = rebuilt.state
        self._terminal_decisions = rebuilt.terminal_decisions
        self._refresh(set(self._definitions), self.edges)

    def _replay(self) -> _JournalState:
        """Reconstruct authoritative records without consulting materialized caches."""
        graph = {n.node_id: n for n in self._initial}
        archive = {(k, n.version): n for k, n in graph.items()}
        versions = {k: n.version for k, n in graph.items()}
        extra = self._initial_edges
        counts, spent = self.journal._accounting(self.tariffs)

        def pin(node):
            return FrozenMap({p: graph[p].version if p in graph else 0 for p in _premises(node)})

        bindings = {k: pin(n) for k, n in graph.items()}
        negative, deliveries = {}, {}
        state, decisions = EpisodeState.ACTIVE, None
        pins_valid = True
        for entry in self.journal.entries:
            name, version = entry.target_id, entry.version
            key = name, version
            if entry.kind == "install":
                node, recorded = entry.payload
                if node.binding != entry.binding or version <= versions.get(name, 0):
                    raise ValueError("Invalid certificate history")
                graph[name] = archive[key] = node
                versions[name] = version
                bindings[name] = pin(node)
                # A corrupt tentative proof must fail commit, but the immutable
                # record must remain replayable after that transaction rolls back.
                pins_valid &= record_identity(bindings[name]) == record_identity(recorded)
            elif version is not None and entry.kind != "certification":
                if archive[key].binding != entry.binding:
                    raise ValueError("Evidence refers to a different artifact")
            if entry.kind in _NEGATIVE_PRIORITY and entry.verified:
                _record_negative(negative, key, entry.kind)
            elif entry.kind == "edges":
                extra = entry.payload
            elif entry.kind == "begin":
                saved = graph.copy(), bindings.copy(), extra, deliveries.copy(), pins_valid
            elif entry.kind == "rollback":
                graph, bindings, extra, deliveries, pins_valid = saved
            elif entry.kind == "delivery" and entry.verified:
                obligation, value = entry.payload
                deliveries[obligation] = (*key, value)
            elif entry.kind == "withdraw" and entry.verified:
                deliveries.pop(entry.outcome, None)
            elif entry.kind == "seal":
                state, decisions = entry.outcome, entry.payload

        return _JournalState(
            FrozenMap(graph), FrozenMap(bindings), FrozenMap(archive), FrozenMap(versions),
            FrozenMap(negative), FrozenMap(deliveries), extra, FrozenMap(counts), spent,
            state, decisions, pins_valid,
        )

    def full_rebuild(self) -> RebuildResult:
        """Scan the replayed graph independently of the incremental support queue."""
        history = self._replay()
        graph, bindings = history.definitions, history.bindings
        verdicts, supports, clauses = {}, {}, {}
        active = set()
        for name, node in graph.items():
            reason = history.negative.get((name, node.version))
            if reason == "refutation" or node.status == NodeStatus.REFUTED:
                verdicts[name] = NodeStatus.REFUTED
                continue
            if not reason and node.status == NodeStatus.PROVISIONAL:
                verdicts[name] = node.status
                continue
            verdicts[name] = NodeStatus.SUSPECT
            if reason or not _eligible(node):
                continue
            if not node.support_clauses and not node.scope_guard_id:
                active.add(name)
                supports[name] = ()
            else:
                clauses[name] = []
                for proof in node.support_clauses or ((),):
                    if node.scope_guard_id:
                        proof += (node.scope_guard_id,)
                    if all(p in graph and bindings[name][p] == graph[p].version for p in proof):
                        clauses[name].append(proof)
        while True:
            start = len(active)
            for name, alternatives in clauses.items():
                valid = tuple(c for c in alternatives if all(p in active for p in c))
                if valid:
                    active.add(name)
                    supports[name] = valid
            if len(active) == start:
                break
        for name in active:
            verdicts[name] = graph[name].status
        materialized = {
            k: replace(node, status=verdicts[k], evidence_kind=(
                EvidenceKind.DISPROVED if verdicts[k] is NodeStatus.REFUTED else node.evidence_kind))
            for k, node in graph.items()
        }
        deliveries = {k: row for k, row in history.deliveries.items()
                      if row[0] in active and graph[row[0]].version == row[1]}
        return RebuildResult(
            FrozenMap(verdicts), frozenset(active), FrozenMap(supports),
            FrozenMap({k: row[2] for k, row in deliveries.items()}), FrozenMap(materialized),
            replace(history, deliveries=FrozenMap(deliveries)),
        )

    def full_rebuild_verify(self) -> bool:
        result = self.full_rebuild()
        history = result.history
        # Ordinary Python equality conflates True, 1 and Fraction(1). A
        # certificate, proof version or answer changing type is a real fault.
        def matches(expected, actual):
            return expected == actual and record_identity(expected) == record_identity(actual)

        return (
            history.pins_valid and result.grounded == self.grounded and result.supports == self.active_supports
            and matches(result.nodes, self.nodes) and matches(history.definitions, self._definitions)
            and matches(history.bindings, self._bindings) and matches(history.archive, self._archive)
            and matches(history.versions, self._versions) and matches(history.negative, self._negative)
            and matches(history.deliveries, self._deliveries) and matches(result.deployed, self.deployed)
            and history.extra_edges == self._extra and matches(history.cost_counts, self.journal.cost_counts)
            and matches(history.spent, self.journal.total_spend)
            and history.state is self.state and matches(history.terminal_decisions, self.terminal_decisions)
        )

    def rebuild_index(self):
        """Keep ordering and aliases stable within one episode only."""
        children = defaultdict(list)
        for key in self._nodes:
            if key not in self._aliases:
                digest = hashlib.blake2s(key.encode(), key=self._salt, digest_size=5)
                self._aliases[key] = "h_" + digest.hexdigest()
        if len(set(self._aliases.values())) != len(self._aliases):
            raise RuntimeError("Ambiguous public handle")
        order = sorted(self._nodes, key=self._aliases.get)
        for key in order:
            parent = self._nodes[key].parent_id
            children[parent if parent in self._nodes else None].append(key)
        pending = deque(children[None])
        self._spine = []
        while pending:
            key = pending.popleft()
            self._spine.append(key)
            pending.extend(children[key])
        seen = set(self._spine)
        self._spine.extend(k for k in order if k not in seen)
        self._handles = {self._aliases[k]: k for k in self._spine}
        self._visible.intersection_update(self._nodes)

    def _record(self, key: str) -> str:
        node = self._nodes[key]
        parent = self._aliases[node.parent_id] if node.parent_id in self._nodes else "-"
        # Domain diagnostics are released through paid receipts only. A status
        # pattern or a count of suspects would identify the hidden shift.
        status = node.status.value if not self._registry else "node"
        return f"{self._aliases[key]} v{node.version} {status} p={parent}"

    def frontier(self) -> FrontierPage:
        """Render exactly the authorized page, even after a spine edit."""
        keys = [key for key in self._spine if key in self._visible]
        unseen = [key for key in self._spine if key not in self._exposed]
        next_key = self._aliases[unseen[0]] if unseen else "-"
        remaining = self.remaining_budget
        if remaining is None:
            budget = "unlimited"
        elif max(remaining.numerator.bit_length(), remaining.denominator.bit_length()) > 64:
            budget = "large"
        else:
            budget = str(remaining)
        page = FrontierPage(tuple(self._record(k) for k in keys),
                            f"frontier={len(keys)} next={next_key} budget={budget}")
        if (any(token_count(r, self._tokenizer) > 48 for r in page.records)
                or token_count(page.summary, self._tokenizer) > 96
                or token_count(str(page), self._tokenizer) > 384):
            raise ValueError("Serialized frontier exceeds the token limit")
        return page

    def lookup(self, target_id: str) -> str:
        if target_id not in self._visible:
            raise PermissionError("Off-frontier lookup requires route_tree")
        return self._record(target_id)

    def _reserve(self, tariff, keys):
        """Check the whole batch before charging its individual receipts."""
        amount = self.tariffs.price(tariff, self.domain) * len(keys)
        if self.remaining_budget is not None and amount > self.remaining_budget:
            raise BudgetExceeded(tariff)
        for key in keys:
            self.charge(tariff, key)

    def route_tree(self, target_id: str) -> FrontierPage:
        self._require_active()
        if target_id not in self._nodes:
            raise KeyError(target_id)
        if target_id not in self._visible:
            offset = self._spine.index(target_id)
            keys = self._spine[offset:offset + 6]
            self._reserve("tree_miss", [k for k in keys if k not in self._visible])
            self._visible = set(keys)
            self._exposed.update(keys)
        return self.frontier()

    def _check_terminal(self):
        self._require_active()
        if self._transaction is not None:
            raise RuntimeError("Finish the revision before sealing")

    def _seal(self, state, decisions=None):
        self.journal._append("seal", self.episode_id, outcome=state, payload=decisions)
        self._state = state
        self._terminal_decisions = decisions

    def seal_decisions(self, decisions: tuple[int, ...], expected_count: int):
        """Seal a finite decision task before its private payout is evaluated."""
        self._check_terminal()
        if (type(decisions) is not tuple or len(decisions) != expected_count or not decisions
                or any(type(bit) is not int or bit not in (0, 1) for bit in decisions)):
            raise ValueError("A complete binary decision vector is required")
        self._seal(EpisodeState.SEALED_COMMITTED, decisions)

    def _commit_vector(self, vector: CommitVector, verifier):
        self._check_terminal()
        registry = self._registry
        if registry:
            if {d.obligation_id for _, d in vector.entries} != {o.obligation_id for o in registry.obligations}:
                raise ValueError("A complete decision vector is required")
            verifier = registry.verify_delivery
        if verifier is None:
            raise ValueError("No delivery verifier")
        rows = []
        for handle, answer in vector.entries:
            key = self._handles[handle]
            if key not in self._exposed:
                raise PermissionError("Target has not been fetched")
            rows.append((self._nodes[key], answer))
        self._reserve("verify", [node.node_id for node, _ in rows])
        # Seal before private scoring. Even an exceptional verifier cannot
        # allow a retry or reveal a partial result while the actor can act.
        self._seal(EpisodeState.SEALED_COMMITTED, vector.entries)
        self._checking_terminal = True
        accepted = []
        try:
            for node, answer in rows:
                verdict = verifier(node, answer) if node.node_id in self._active else False
                if verdict is True:
                    accepted.append((node, answer))
                    kind = EvidenceKind.BOUNDED_PASS
                else:
                    kind = verdict if isinstance(verdict, EvidenceKind) else EvidenceKind.UNKNOWN
                self.record_verdict(node, kind, answer)
        finally:
            self._checking_terminal = False
        # A later check may have quarantined a previously accepted target.
        valid = [(node, answer) for node, answer in accepted if node.node_id in self._active]
        for node, answer in valid:
            self._deliver(node, answer)
        return len(valid) == len(rows)

    def execute(self, action: WireAction, *, run_probe=None, verify_refutation=None,
                verify_delivery=None, verify_lift=None):
        """Bound domain verifiers always take precedence over standalone test hooks."""
        self._require_active()
        verb, handle, payload = action.verb, action.target_id, action.payload
        registry = self._registry
        if self.domain in ("D1", "D2", "D3") and registry is None:
            raise ValueError("Missing domain verifier registry")
        if verb is ActionVerb.ABSTAIN:
            self._check_terminal()
            self.charge("abstain")
            self._seal(EpisodeState.SEALED_ABSTAINED)
            return None
        if verb is ActionVerb.COMMIT:
            vector = payload if isinstance(payload, CommitVector) else CommitVector(((handle, payload),))
            return self._commit_vector(vector, verify_delivery)
        if verb is ActionVerb.PROBE:
            return self.probe(payload, run_probe)
        if verb is ActionVerb.ASSUME:
            self.assume("assumption:" + handle, payload)
            return self._aliases["assumption:" + handle]
        key = self._handles[handle]
        if verb is ActionVerb.ROUTE_TREE:
            return self.route_tree(key)
        self.lookup(key)
        if verb is ActionVerb.INVALIDATE_BLANKET:
            return tuple(self._aliases[k] for k in self.invalidate_blanket(key) if k in self._visible)
        if verb is ActionVerb.REFUTE:
            if registry:
                witness = dict(payload)
                version = witness.pop("version", None)
                if (not witness or type(version) is not int or version != self._nodes[key].version
                        or self.domain != registry.domain):
                    raise ValueError("Missing witness or stale target")
                native = registry.decode_witness(key, witness)
                return self.refute(key, native, registry.contradicts)
            return self.refute(key, payload, verify_refutation or (lambda *_: False))
        if verb is ActionVerb.AUFHEBUNG_LIFT:
            return self.lift(key, payload, verify_lift)
        raise ValueError("Invalid action")

    def _renew_dependents(self, original):
        """Issue fresh proofs for the replayed domain DAG in premise order.

        Only certificates pinned to the changed chain can advance. A suspension
        permits a fresh proof, while revocations and refutations block renewal.
        """
        changed = {original.node_id: original.version}
        domain_nodes = {n.node_id for n in self._initial}
        pending = {name for name, node in self._definitions.items()
                   if name in domain_nodes and name not in changed and _eligible(node)
                   and self._negative.get((name, node.version)) in (None, "suspension")}
        while pending:
            ready = {name for name in pending if not (pending & self._bindings[name].keys())}
            if not ready:
                break
            pending -= ready
            for name in sorted(ready):
                pins = self._bindings[name]
                if not (pins.keys() & changed.keys()):
                    continue
                if any(p not in self._definitions or v != changed.get(p, self._definitions[p].version)
                       for p, v in pins.items()):
                    continue
                node = self._definitions[name]
                changed[name] = node.version
                renewed = replace(node, version=self._versions[name] + 1,
                                  evidence_kind=EvidenceKind.BOUNDED_PASS)
                self.journal._append("certification", name, True, verified=True,
                                     node=renewed, evidence_kind=renewed.evidence_kind,
                                     payload=original.binding)
                self._install(renewed)

    def lift(self, key: str, candidate: LiftCandidate, verifier: Callable | None = None) -> bool:
        """Require a live refutation and preserve all previously established cases."""
        self._require_active()
        if self.domain in ("D1", "D2", "D3") and not self._registry:
            raise ValueError("Missing domain verifier registry")
        original = self._nodes[key]
        if candidate.mode == "schema_lift":
            self.charge("schema_lift", key)
        proposed = replace(original, version=self._versions[key] + 1,
                           artifact=candidate.artifact, status=NodeStatus.CERT,
                           evidence_kind=EvidenceKind.BOUNDED_PASS,
                           schema_id=(f"schema-{self._versions[key]+1}" if candidate.mode == "schema_lift"
                                      else original.schema_id))

        def gate(_):
            history = [e for e in self.journal.entries if e.target_id == key and e.verified
                       and e.kind in ("refutation", "probe_case")]
            live = any(e.kind == "refutation" and e.binding == original.binding for e in history)
            if ((self._registry or candidate.mode == "schema_lift")
                    and (original.status is not NodeStatus.REFUTED or not live)):
                return False
            if self._registry:
                if any(self._archive[key, e.version].binding != e.binding for e in history):
                    return False
                # Replay the verified inputs on the proposal. Requiring a second
                # failure on the old artifact would discard transient failures
                # and evidence collected before an upstream unit change.
                witnesses = tuple(dict.fromkeys(e.payload for e in history if e.kind == "refutation"))
                probes = tuple(dict.fromkeys(e.payload for e in history if e.kind == "probe_case"))
                try:
                    accepted = self._registry.verify_lift(
                        original, candidate, witnesses, self._registry.obligations, probes,
                    )
                except (ValueError, TypeError, ArithmeticError):
                    return False
                if accepted is not True:
                    return False
            elif verifier is None:
                return False
            return verifier is None or verifier(original, candidate) is True

        if not self.certify(proposed, gate):
            return False
        if self._registry:
            self._renew_dependents(original)
        return True
