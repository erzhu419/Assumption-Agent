"""Active K publications over an independently retained external demand schedule."""

from collections import defaultdict
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

from . import m14_lean_kernel as kernel
from .m13_transport import M13DependencyBlanket
from .m14_contracts import (
    CandidateStatement, CertifiedArtifact, ClientRoute, DeclKind, DependencyMetadata,
    PublishedManifest, RefutationRecord, SoundnessContradictionError, canonical_topo_order,
)
from .m14_demand_store import DemandStore, route_keys
from .m14_index_adapter import IndexAdapter


@dataclass(frozen=True)
class StoredCheck:
    """Trusted source for inclusion as a predecessor, plus the exact K job."""

    source: str
    target: str
    stored: str
    version: str
    header: str = ""
    world_id: str = "default"
    cut: tuple[str, ...] = ()


def _forward(metadata, jobs):
    forward = {}
    for name, row in metadata.items():
        cut = jobs[name].cut if name in jobs else ()
        # Keep the extracted closure for audit. Recompute inherited edges from
        # current parents so an edit switching helpers also updates descendants.
        raw = set(row.raw_value_edges).union(row.external_deps).difference(row.indirect_deps)
        forward[name] = frozenset((*row.type_edges, *row.value_edges, *raw,
                                   *row.header_deps, *row.source_edges, *cut))
    return forward


def _reverse(forward):
    reverse = defaultdict(set)
    for child, parents in forward.items():
        for parent in parents:
            reverse[parent].add(child)
    return {k: frozenset(v) for k, v in reverse.items()}


def _closure(nodes, *graphs):
    todo, reached = list(nodes), set()
    while todo:
        node = todo.pop()
        if node not in reached:
            reached.add(node)
            for graph in graphs:
                todo.extend(graph.get(node, ()))
    return reached


def _topological_priorities(work, forward, reverse):
    """Rank prerequisite layers before descendants, then prioritize fan-out."""
    order = TopologicalSorter({n: forward[n] & work.keys() for n in work})
    try:
        order.prepare()
    except CycleError:
        # Only unblocked jobs get a positive priority and can enter replay.
        pass
    priorities = dict.fromkeys(work, 0)
    gains = {n: len(_closure([n], reverse)) for n in work}
    width = max(gains.values(), default=0) + 1
    layer = len(work)
    while order.is_active():
        ready = order.get_ready()
        for name in ready:
            priorities[name] = layer * width + gains[name]
        order.done(*ready)
        layer -= 1
    return priorities


class FormalBlanket:
    def __init__(self, demand: DemandStore):
        self.demand = demand
        self.index = IndexAdapter()
        self.eligibility = M13DependencyBlanket()
        self.epoch = 0
        self.metadata = MappingProxyType({})
        self.forward = self.reverse = MappingProxyType({})
        self._jobs = {}
        self._active = {}
        self._candidates = {}
        self._refutations = {}
        self._cuts = set()
        self._deleted = set()
        self._boundary_ids = {}
        self.planned_routes = tuple(
            ClientRoute(key, use.query_id, use.goal_digest, (), is_planned_only=True, active=False)
            for key, use in sorted(demand.uses.items()))
        self.audit = []

    @property
    def candidates(self):
        return tuple(self._candidates.values())

    @property
    def refutations(self):
        return tuple(self._refutations.values())

    def record(self, record):
        if isinstance(record, CandidateStatement):
            table, key = self._candidates, record.candidate_id
        elif isinstance(record, RefutationRecord):
            table, key = self._refutations, record.refutation_id
        else:
            raise TypeError("Only obligations and refutations enter the audit ledger")
        if table.setdefault(key, record) != record:
            raise ValueError("Conflicting immutable record")
        if isinstance(record, RefutationRecord):
            conflict = None
            for artifact in tuple(self._active.values()):
                try:
                    kernel.check_same_target_contradiction(artifact, record)
                except SoundnessContradictionError as error:
                    self.quarantine(artifact.decl_name)
                    conflict = error
            if conflict is not None:
                raise conflict

    def _route_graph(self):
        graph = M13DependencyBlanket()
        for name, parents in self.forward.items():
            for parent in parents:
                graph.add_dependency(parent, name)
        for use in self.demand.uses.values():
            goal = self.demand.answer_name(use)
            graph.add_obligation("route:" + use.route_id, (*use.dependencies, goal))
        for name in self._cuts | self._deleted:
            graph.quarantine(name, {})
        self.eligibility = graph
        self.demand.sync_epoch(self.epoch)
        self.demand.set_blocked(self._cuts | self._deleted | (self._jobs.keys() - self._active.keys()))

    def apply_edit(self, changes, jobs=None, *, external_changes=(), unsupported_effect=False):
        """Supply new metadata for edited declarations, and None for deletions.

        A missing job is structural information only. Cyclic or unsupported blocks
        require clean replacement evidence before any dependent can be served.
        """
        meta, work = dict(self.metadata), dict(self._jobs)
        jobs = jobs or {}
        changed = set(external_changes)
        boundary_ids = dict(self._boundary_ids)
        for name in changed:
            boundary_ids[name] = f"boundary:{name}@{self.epoch + 1}"
        if jobs.keys() - changes.keys():
            raise ValueError("An edited job requires fresh dependency extraction")
        for name, row in changes.items():
            if row is None:
                meta.pop(name, None)
                work.pop(name, None)
                changed.add(name)
                continue
            if not isinstance(row, DependencyMetadata) or name != row.decl_name:
                raise TypeError("Expected named declaration metadata")
            if not row.can_reuse(meta.get(name)) or work.get(name) != jobs.get(name):
                changed.add(name)
            meta[name] = row
            if name in jobs:
                if not isinstance(jobs[name], StoredCheck):
                    raise TypeError("Only stored kernel checks may be scheduled")
                work[name] = jobs[name]
            else:
                work.pop(name, None)
        forward = _forward(meta, work)
        reverse = _reverse(forward)
        fallback = unsupported_effect or any(
            row.conservative_fallback_required for row in (*meta.values(), *self.metadata.values()))
        impacted = _closure(changed, self.reverse, reverse)
        if fallback:
            impacted.update(set(self.metadata) | set(meta))
        priorities = _topological_priorities(work, forward, reverse)
        inputs = {name: {d: meta[d].digest if d in meta else boundary_ids.get(d, "boundary:" + d)
                         for d in (forward[name] | {name})} for name in work}
        self.index.refresh(inputs, impacted, priorities=priorities)
        for name in impacted:
            self._active.pop(name, None)
        for name in changes:
            if name not in meta:
                self._deleted.add(name)
            else:
                self._deleted.discard(name)
            if work.get(name) != self._jobs.get(name):
                self._cuts.discard(name)
        self._boundary_ids = boundary_ids
        self.metadata, self._jobs = MappingProxyType(meta), work
        self.forward, self.reverse = MappingProxyType(forward), MappingProxyType(reverse)
        self.epoch += 1
        self._route_graph()
        self.audit.append((self.epoch, "fallback" if fallback else "pending", tuple(sorted(impacted))))
        return frozenset(impacted)

    def quarantine(self, name):
        cuts = route_keys(name) if name in self.demand.uses else (name,)
        self._cuts.update(cuts)
        for node in cuts:
            self.eligibility.quarantine(node, {})
        for node in _closure([name], self.reverse):
            self._active.pop(node, None)
        self.demand.set_blocked(self._cuts | self._deleted | (self._jobs.keys() - self._active.keys()))
        self.audit.append((self.epoch, "quarantine", name))

    def _check(self, name):
        job, meta = self._jobs[name], self.metadata[name]
        closure = _closure(self.forward[name], self.forward)
        needs = closure & self.metadata.keys()
        if (not self.eligibility.is_eligible(name, {name: True})
                or not needs <= self._active.keys()
                or not set(job.cut) <= self._active.keys()
                or any(self._active[n].world_id != job.world_id for n in needs)
                or meta.is_partial or meta.has_sorry or meta.is_unsafe
                or meta.decl_kind not in (DeclKind.THEOREM_PROP, DeclKind.DEF_PROP, DeclKind.DEF_DATA)):
            return None
        try:
            # Traverse only source cuts when assembling a prelude. A parent
            # can itself rely on a header declaration absent from the child's
            # term. Re-emitting that declaration would duplicate it in Lean.
            source = {n: self.forward[n].difference(self.metadata[n].header_deps)
                      for n in needs | {name}}
            header_declared = set(meta.header_decls) | set(meta.header_deps)
            parents = (_closure(source[name], source) & needs) - header_declared
            order = canonical_topo_order(parents, source)
            prelude = "\n".join(self._jobs[n].source for n in order)
        except CycleError:
            return None
        result = kernel.replay_stored_term(job.header, prelude, job.target, job.stored,
                                           predecessors=order, decl_kind=meta.decl_kind)
        known = self.metadata.keys() | self._deleted
        if (not result["ok"] or result["body_digest"] != meta.body_digest
                or not kernel.workspace_identities_match(
                    result, {n: self._active[n] for n in order}, self._active, known, job.world_id)
                or len(result["level_params"]) != len(meta.level_params) or result["is_prop"] != meta.is_prop
                or not set(result["dependencies"]) <= closure):
            return None
        # Check the declaration supplied for use in downstream cuts against
        # the exact replayed term. A changed source alias cannot act as a
        # different, unchecked predecessor of another artifact.
        source_check = kernel.check_source_declaration(job.header, prelude, job.source, name, job.target)
        if (not source_check["ok"]
                or not kernel.workspace_identities_match(source_check, {}, self._active, known, job.world_id)
                or any(source_check[k] != result[k] for k in (
                    "target_digest", "checked_term_digest", "body_digest", "decl_kind"))):
            return None
        artifact = CertifiedArtifact(
            job.world_id, name, job.version, meta.decl_kind, result["target_digest"],
            result["level_params"], result["level_scope"], result["dependencies"],
            "m14-lean4.15-standard-axioms", result["checked_term_digest"], result["body_digest"],
            kernel._environment_digest(job.header, prelude), result["axioms"])
        for refutation in self.refutations:
            try:
                kernel.check_same_target_contradiction(artifact, refutation)
            except SoundnessContradictionError:
                self.quarantine(name)
                raise
        return artifact

    def drain(self, budget=None):
        if budget is not None and (type(budget) is not int or budget < 0):
            raise ValueError("Invalid verification budget")
        used = 0
        while (budget is None or used < budget) and (head := self.index.head):
            if head.priority == 0:
                # The remaining jobs are cyclic or blocked by a cycle. No
                # kernel dispatch is possible until the workspace changes.
                self.audit.append((self.epoch, "blocked", head.name))
                break
            checked = []

            def verify(name):
                checked.append(self._check(name))
                return checked[0] is not None

            if self.index.drain_one(head, verify):
                self._active[head.name] = checked[0]
            else:
                self.audit.append((self.epoch, "rejected", head.name))
            used += 1
        self.demand.set_blocked(self._cuts | self._deleted | (self._jobs.keys() - self._active.keys()))
        return used

    def publish(self, b=None):
        active = {n: a for n, a in sorted(self._active.items())
                  if self.eligibility.is_eligible(n, {n: True})}
        routes = []
        for key, use in sorted(self.demand.uses.items()):
            goal = self.demand.answer_name(use)
            names = {*use.dependencies, goal}
            if (not names <= active.keys() or not self.eligibility.is_eligible(
                    "route:" + key, {"route:" + key: True})):
                continue
            route = ClientRoute(key, use.query_id, use.goal_digest,
                                tuple(active[n].artifact_id for n in sorted(names)))
            if self.demand.matches(route, active.values()):
                routes.append(route)
        return PublishedManifest(self.epoch, b, tuple(active.values()), tuple(routes))
