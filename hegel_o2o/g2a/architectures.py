"""Actor-owned memory. No world, simulator or private scoring state lives here."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction as F

from hegel_o2o.kernel import compute_grounded_support, compute_impact_region

from .types import Action, Dependency, Expr, PublicEpisode, Reply


class EvidenceLog:
    """Ordered paid evidence for a single episode, with explicit premise lookup."""

    def __init__(self):
        self.log: list[tuple[Action, object]] = []

    def begin(self, episode: PublicEpisode):
        self.log.clear()

    def record(self, action: Action, reply: Reply):
        if action.verb in ("inspect_dep", "observe", "write", "rebind"):
            self.log.append((action, reply.value))

    def lookup(self, key: str) -> Dependency | None:
        return next((v for a, v in reversed(self.log)
                     if a.verb == "inspect_dep" and a.node_id == key), None)


@dataclass(frozen=True)
class Record:
    kind: str
    key: str
    version: int
    episode: int
    tokens: tuple[str, ...]
    value: Dependency | F


class FlatBank(EvidenceLog):
    """One top-k retrieval per incoming demand batch, plus paid working evidence.

    Exact ID matches precede TF-IDF cosine matches. We use unsmoothed N/df IDF
    and squared similarity to keep rankings rational, even for tied records.
    No dependency walk or propagation is performed by the bank.
    """

    def __init__(self, top_k=4):
        super().__init__()
        self.top_k = top_k
        self.bank: dict[tuple[str, str], Record] = {}
        self.versions = Counter()
        self.recalled: tuple[Record, ...] = ()

    def invalidate(self, kind: str, key: str):
        self.bank.pop((kind, key), None)
        self.versions[kind, key] += 1
        self.recalled = tuple(r for r in self.recalled if (r.kind, r.key) != (kind, key))

    def retrieve(self, keys: tuple[str, ...]) -> tuple[Record, ...]:
        df = Counter(term for r in self.bank.values() for term in set(r.tokens))
        weights = {term: F(len(self.bank), count) ** 2 for term, count in df.items()}

        def rank(record):
            tf = Counter(record.tokens)
            dot = sum((tf[k] * weights.get(k, F()) for k in keys), F())
            norm = sum((n * n * weights[k] for k, n in tf.items()), F())
            return record.key in keys, dot * dot / norm, record.episode, record.version

        return tuple(sorted(self.bank.values(), key=rank, reverse=True)[:self.top_k])

    def begin(self, episode):
        super().begin(episode)
        self.t = episode.t
        self.probes = {p.probe_id: p.node_id for p in episode.probes}
        self.recalled = self.retrieve(tuple(o.node_id for o in episode.obligations))

    def lookup(self, key):
        return super().lookup(key) or next((r.value for r in self.recalled
                                            if r.key == key and isinstance(r.value, Dependency)), None)

    def record(self, action, reply):
        super().record(action, reply)
        key = action.node_id
        if action.verb == "inspect_dep":
            dep = reply.value
            context = tuple(p for c in dep.support_clauses for p in c) + dep.dependents
        elif action.verb == "observe":
            key, context = self.probes[action.probe_id], ()
        elif action.verb == "write" and reply.value:
            self.invalidate("observe", key)
            return
        else:
            return
        self.invalidate(action.verb, key)
        version = self.versions[action.verb, key]
        self.bank[action.verb, key] = Record(action.verb, key, version, self.t, (key, *context), reply.value)


class DependencyIndex(EvidenceLog):
    """Incremental DAG index shared by the tree and engineered cache.

    A changed premise invalidates a value only when every supporting clause
    fails. Keep independently grounded values, including redundant clients.
    """

    def __init__(self):
        super().__init__()
        self.ledger: dict[str, Dependency] = {}
        self.edges: set[tuple[str, str]] = set()
        self.values: dict[tuple[str, F], F] = {}
        self.quarantined: set[str] = set()
        self.grounded: set[str] = set()
        self.commissioning_obligation_ids: frozenset[str] | None = None
        self.demand_changed = False

    def begin(self, episode: PublicEpisode):
        super().begin(episode)
        current_ids = frozenset(o.node_id for o in episode.obligations)
        if episode.t == 0:
            self.commissioning_obligation_ids = current_ids
        # A reset index has no commissioning history and cannot infer fixed demand.
        self.demand_changed |= current_ids != self.commissioning_obligation_ids

    def lookup(self, key):
        return self.ledger.get(key)

    def record(self, action, reply):
        super().record(action, reply)
        if action.verb == "inspect_dep":
            node, dep = action.node_id, reply.value
            self.ledger[node] = dep
            self.edges.update((p, node) for c in dep.support_clauses for p in c)
            self.edges.update((node, child) for child in dep.dependents)
        elif action.verb == "evaluate":
            self.values[action.node_id, action.query] = reply.value
        elif action.verb == "rebind" and reply.value:
            self.values = {k: v for k, v in self.values.items() if k[0] != action.node_id}

    def quarantine(self, contradicted: set[str], sensors: set[str]) -> set[str]:
        affected = compute_impact_region(contradicted, self.edges, self.edges)
        premises = sensors | {k for k, dep in self.ledger.items() if not dep.support_clauses}
        proofs = {k: list(dep.support_clauses) for k, dep in self.ledger.items()
                  if k not in contradicted and dep.support_clauses}
        self.grounded = compute_grounded_support(premises - contradicted, proofs)
        self.quarantined = affected - self.grounded
        # A partial index cannot certify cached outputs beyond its explored
        # frontier. Recompute those too, even if no known edge reaches them.
        self.values = {k: v for k, v in self.values.items() if k[0] in self.grounded}
        return self.quarantined

    def alternatives(self, key):
        dep = self.lookup(key)
        if dep is None or len(dep.support_clauses) < 2:
            return ()
        return tuple(i for i, clause in enumerate(dep.support_clauses)
                     if self.grounded.issuperset(clause))


class BlanketIndex(DependencyIndex):
    """Invalidate the whole transitive closure, with no alternate proofs."""

    def quarantine(self, contradicted, sensors):
        self.quarantined = compute_impact_region(contradicted, self.edges, self.edges)
        self.values = {k: v for k, v in self.values.items() if k[0] not in self.quarantined}
        return self.quarantined

    def alternatives(self, key):
        return ()


class BlindClauseIndex(BlanketIndex):
    """Choose the second clause on contradiction without proving support."""

    def alternatives(self, key):
        dep = self.lookup(key)
        return (1,) if dep and len(dep.support_clauses) > 1 else ()


class ParentOverlapIndex(BlanketIndex):
    """Prefer monitor inputs shared with fewer inspected AND clients."""

    def alternatives(self, key):
        dep = self.lookup(key)
        if dep is None or len(dep.support_clauses) < 2:
            return ()
        overlaps = Counter(parent for client in self.ledger.values()
                           if len(client.support_clauses) == 1
                           for clause in client.support_clauses if len(clause) > 1
                           for parent in clause)
        counts = [sum(overlaps[p] for p in clause) for clause in dep.support_clauses]
        # The caller retains the current binding whenever it is among the ties.
        best = min(counts)
        return tuple(i for i, count in enumerate(counts) if count == best)


@dataclass
class LiftedScope:
    version: int
    program: Expr
    witnesses: dict[tuple[int, F], F] = field(default_factory=dict)
    exceptions: dict[tuple[int, F], F] = field(default_factory=dict)


class HegelTree(DependencyIndex):
    """Retain the parent law when a second context still supports it."""

    def __init__(self):
        super().__init__()
        self.scopes: dict[str, LiftedScope] = {}
        self.versions = Counter()

    def begin(self, episode):
        super().begin(episode)
        self.t = episode.t
        self.probes = {p.probe_id: p for p in episode.probes}
        self.samples = {}

    def record(self, action, reply):
        super().record(action, reply)
        if action.verb == "observe":
            p = self.probes[action.probe_id]
            self.samples.setdefault(p.node_id, {})[self.t, p.query] = reply.value
        if action.verb == "read":
            self.versions[action.node_id] = reply.value.last_accepted_version
        if action.verb == "write" and reply.value:
            key = action.node_id
            self.versions[key] += 1
            if action.mode == "schema_lift":
                self.scopes[key] = LiftedScope(self.versions[key], action.program_spec,
                                               dict(self.samples.get(key, {})))
            elif key in self.scopes:
                self.scopes[key].exceptions[self.t, action.scope] = action.program_spec

    def corroborates(self, key, query):
        """Is a paid measurement outside the contradiction still in scope?"""
        from .env import execute

        scope = self.scopes[key]
        value = self.samples[key][self.t, query]
        if execute(scope.program, query) != value:
            return False
        scope.witnesses[self.t, query] = value
        return True
