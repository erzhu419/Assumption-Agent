"""Ex-ante client uses and realized external deliveries survive eligibility cuts."""

from dataclasses import dataclass, replace
from math import isfinite
from types import MappingProxyType

from .m14_contracts import (
    ClientRoute, JournalConflictError, PromiseKind, PublishedManifest, QueryObligation,
)


def route_keys(route_id):
    """Public route ID and its M13 obligation key."""
    return route_id, f"route:{route_id}"


@dataclass(frozen=True)
class ClientUse:
    route_id: str
    query_id: str
    goal_digest: str
    target_version: str
    dependencies: tuple[str, ...]
    followup_ops: int = 1
    latency: float = 0
    world_id: str = "default"
    # Separately named proof of the same target and version, frozen before use.
    answer_decl: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        if (not all((self.route_id, self.query_id, self.goal_digest, self.target_version, self.world_id))
                or type(self.followup_ops) is not int or self.followup_ops < 0
                or not isfinite(self.latency) or self.latency < 0):
            raise ValueError("Incomplete client use or invalid follow-up cost")


class DemandStore:
    """Use TransactionManager.demand_store for a durable committed schedule."""

    def __init__(self, queries=(), uses=(), *, current_epoch=0, manager=None, refresh=None):
        obligations, routes, targets = {}, {}, {}
        for q in queries:
            if not isinstance(q, QueryObligation) or not q.query_id or q.query_id in obligations:
                raise ValueError("Invalid or duplicate query")
            obligations[q.query_id] = q
        for use in uses:
            if use.query_id not in obligations or use.route_id in routes:
                raise ValueError("Unknown query or duplicate route")
            target = use.world_id, use.target_version, use.goal_digest
            if targets.setdefault(use.query_id, target) != target:
                raise ValueError("Alternative routes disagree on the frozen target")
            routes[use.route_id] = use
        self.schedule = MappingProxyType(obligations)
        self.uses = MappingProxyType(routes)
        self._paid = {k: q for k, q in obligations.items() if q.paid}
        self._blocked = frozenset()
        self.current_epoch = 0
        self.sync_epoch(current_epoch)
        self._manager = manager
        self._refresh = manager.refresh_demand if manager is not None else refresh
        if self._refresh is not None:
            self._refresh(self)

    def sync_epoch(self, epoch):
        if type(epoch) is not int or epoch < self.current_epoch:
            raise ValueError("Invalid or regressing publication epoch")
        self.current_epoch = epoch

    def restore(self, state):
        self.sync_epoch(state.epoch)
        for key, paid in state.deliveries.items():
            if key in self.schedule:
                expected = replace(self.schedule[key], paid=True, delivery_time=paid.delivery_time)
                if expected.digest != paid.digest:
                    raise JournalConflictError("Changed paid query")
                self._paid[key] = paid

    @property
    def deliveries(self):
        return MappingProxyType(self._paid)

    def set_blocked(self, declarations):
        """Record unmet work prerequisites, without deleting demand."""
        self._blocked = frozenset(declarations)

    def answer_name(self, use: ClientUse):
        return use.answer_decl or self.schedule[use.query_id].target_decl

    def matches(self, route: ClientRoute, artifacts) -> bool:
        use = self.uses.get(route.route_id)
        if (not use or use.query_id != route.query_id or use.goal_digest != route.goal_digest
                or route.is_planned_only or not route.active
                or self._blocked.intersection(route_keys(route.route_id))):
            return False
        artifacts = tuple(artifacts)
        support = {a.decl_name: a for a in artifacts if a.artifact_id in route.support_artifact_ids}
        goal = support.get(self.answer_name(use))
        if (goal is None or goal.decl_version != use.target_version
                or goal.expected_type_digest != use.goal_digest
                or not set(use.dependencies) <= support.keys()
                or len(support) != len(route.support_artifact_ids)):
            return False
        # A route can name just the caller. Follow every local dependency and
        # check imported leaves even when they have no artifact of their own.
        local = {a.decl_name: a for a in artifacts if a.world_id == use.world_id}
        pending, visited = list(support.values()), set()
        while pending:
            artifact = pending.pop()
            if artifact.artifact_id in visited:
                continue
            visited.add(artifact.artifact_id)
            if (artifact.world_id != use.world_id or artifact.promise_kind != PromiseKind.K
                    or self._blocked.intersection((artifact.artifact_id, artifact.decl_name,
                                                   *artifact.dependency_roots))):
                return False
            pending.extend(local[n] for n in artifact.dependency_roots if n in local)
        return True

    def deliver(self, query_id: str, delivery_time: float, published: PublishedManifest) -> float:
        if self._manager is not None:
            return self._manager.deliver(self, query_id, delivery_time, published)
        if self._refresh is not None:
            self._refresh(self)
            if query_id in self._paid:
                return 0
            raise JournalConflictError(
                "Read-only demand view cannot settle durable delivery; use TransactionManager.demand_store")
        return self._deliver(query_id, delivery_time, published)

    def _deliver(self, query_id, delivery_time, published, *, persist=None):
        q = self.schedule.get(query_id)
        if q is None or query_id in self._paid or published.epoch != self.current_epoch:
            return 0
        if not q.release_time <= delivery_time <= q.deadline_time:
            raise ValueError("Delivery outside query window")
        for route in published.routes:
            if route.query_id != query_id or not self.matches(route, published.artifacts):
                continue
            paid = replace(q, delivery_time=delivery_time, paid=True)
            if persist is not None:
                persist(paid, published.epoch, route.route_id, published.digest)
            self._paid[query_id] = paid
            return q.value
        return 0

    def marginal_unlock_value(self, decl_name, now, active_routes, remaining_budget):
        """Best jointly affordable subset after success, including scheduled future uses."""
        if not isfinite(now) or type(remaining_budget) is not int or remaining_budget < 0:
            raise ValueError("Invalid decision horizon")
        if self._refresh is not None:
            self._refresh(self)
        covered = {r.query_id for r in active_routes if r.active and not r.is_planned_only
                   and not self._blocked.intersection(route_keys(r.route_id))
                   and r.route_id in self.uses and self.uses[r.route_id].query_id == r.query_id
                   and self.uses[r.route_id].goal_digest == r.goal_digest}
        costs = {}
        for use in self.uses.values():
            key = use.query_id
            q = self.schedule[key]
            answer = self.answer_name(use)
            needs = {*use.dependencies, answer}
            if (key in self._paid or key in covered or decl_name not in needs
                    or (needs - {decl_name, answer}) & self._blocked
                    or max(now + use.latency, q.release_time) > q.deadline_time):
                continue
            costs[key] = min(costs.get(key, use.followup_ops), use.followup_ops)
        # Alternative proofs pay once. Never spend the same remaining op twice.
        values = {0: 0.0}
        for key, cost in costs.items():
            for used, value in tuple(values.items()):
                if used + cost <= remaining_budget:
                    values[used + cost] = max(values.get(used + cost, 0), value + self.schedule[key].value)
        return max(values.values())
