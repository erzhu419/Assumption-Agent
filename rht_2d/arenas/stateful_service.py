"""Track 2. Diagnose degraded service pipelines on a metered staging cluster.

A request traverses ingress, middleware and storage. A failed call can use
one mesh fallback when enabled. Only requests that reach storage commit.
Staging retains both configuration and committed requests until rollback.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import combinations
from math import comb, isfinite
from random import Random
from typing import Any, Callable, Iterable

from rht_2d.contracts import EpisodeOutcome, EpisodePublicView, ProbeResult, ReplayResult, TaskView

from .base import BudgetedReplicaBase, InteractiveArena, StreamSummarySpec, action_error

R1 = "R1_STRICT_SLA"
R2 = "R2_FALLBACK_MESH"
R3 = "R3_MULTI_TENANT_LOCK"
_ALPHA_CHANNELS = ("telemetry_ring", "trace_hash", "canary_digest")
_BETA_CHANNELS = ("mesh_bus_a", "mesh_bus_b", "mesh_bus_c")

# A patch restores one service endpoint. Routes also include the healthy
# forwarding hops in layers where no endpoint needs remediation.
_ALPHA = {
    "patch_auth_cache": "middleware.auth",
    "patch_db_pool": "storage.orders",
    "patch_gateway_retry": "ingress.gateway",
    "patch_queue_ack": "middleware.queue",
    "patch_billing_lock": "storage.billing",
    "patch_search_idx": "storage.search",
    "patch_session_ttl": "middleware.session",
    "patch_cdn_route": "ingress.cdn",
    "patch_ledger_flush": "storage.ledger",
    "patch_proxy_timeout": "ingress.proxy",
}
_LAYERS = ("ingress", "middleware", "storage")
_BETA = {f"ops_edge_{i}": f"{_LAYERS[i % 3]}.mesh_{i}" for i in range(14)}
_TARGETS = {**_ALPHA, **_BETA}
_FLOW_IDS = (
    "checkout_flow", "token_refresh", "ledger_sync", "search_index", "order_history",
    "session_resume", "refund_issue", "cart_update", "invoice_export", "payment_capture",
    "catalog_refresh", "shipment_track", "balance_read", "inventory_reserve",
    "payout_dispatch", "reward_redeem", "profile_update", "audit_archive",
)


@dataclass(frozen=True)
class ServiceFlow:
    flow_id: str
    required_patches: tuple[str, ...]
    required_count: int
    stage_trace: tuple[str, ...]

    def __post_init__(self) -> None:
        size = len(self.required_patches)
        if not self.stage_trace or not all(isinstance(s, str) and s for s in (self.flow_id, *self.stage_trace)):
            raise ValueError("a flow needs an ID and a service route")
        if (size < 2 or len(set(self.required_patches)) != size
                or not all(isinstance(p, str) and p for p in self.required_patches)):
            raise ValueError("a flow needs at least two distinct patches")
        if type(self.required_count) is not int or self.required_count not in (size, size - 1):
            raise ValueError("only strict and single-fallback routes are supported")


@dataclass(frozen=True)
class ServiceIncidentSpec:
    """Evaluator-only incident snapshot. Redaction applies to every passive log."""

    episode_id: str
    step_index: int
    family_tag: str
    actions: tuple[str, ...]
    action_budget: int
    probe_budget: float
    flows: tuple[ServiceFlow, ...]
    deploy_mode: str = "isolated_prod"
    conflict_lock: frozenset[str] = frozenset()
    hidden_flow_ids: frozenset[str] = frozenset()
    channel_ids: tuple[str, ...] = _ALPHA_CHANNELS
    informative_channel: str = _ALPHA_CHANNELS[0]
    channel_offset: int = 1
    decoy_signals: tuple[int, int] = (0, 1)

    def __post_init__(self) -> None:
        symbols = set(self.actions)
        if len(symbols) != len(self.actions) or not all(isinstance(a, str) and a for a in symbols):
            raise ValueError("actions must be distinct symbols")
        if type(self.action_budget) is not int or self.action_budget not in (2, 3) or self.action_budget > len(symbols):
            raise ValueError("invalid action budget")
        if not isfinite(self.probe_budget) or self.probe_budget < 0:
            raise ValueError("invalid probe budget")
        ids = {flow.flow_id for flow in self.flows}
        if not ids or len(ids) != len(self.flows) or not self.hidden_flow_ids <= ids:
            raise ValueError("invalid flow IDs or redaction mask")
        if any(not symbols.issuperset(flow.required_patches) for flow in self.flows):
            raise ValueError("unknown service patch")
        if len({len(f.required_patches) - f.required_count for f in self.flows}) != 1:
            raise ValueError("inconsistent mesh policy")
        if self.deploy_mode not in ("isolated_prod", "multi_tenant_prod"):
            raise ValueError("unknown deployment mode")
        expected = 2 if self.deploy_mode == "multi_tenant_prod" else 0
        if (len(self.conflict_lock) != expected or len(set(self.conflict_lock)) != expected
                or not symbols.issuperset(self.conflict_lock)):
            raise ValueError("only multi-tenant production has a shared resource pair")
        if (len(self.channel_ids) != 3 or len(set(self.channel_ids)) != 3
                or not all(isinstance(ch, str) and ch for ch in self.channel_ids)
                or self.informative_channel not in self.channel_ids or len(self.decoy_signals) != 2
                or not all(isinstance(n, int) for n in (self.channel_offset, *self.decoy_signals))):
            raise ValueError("invalid cluster telemetry configuration")

    @property
    def regime(self) -> str:
        if self.conflict_lock:
            return R3
        flow = self.flows[0]
        return R1 if flow.required_count == len(flow.required_patches) else R2


@dataclass
class _Request:
    fallback_available: bool


@dataclass
class _Service:
    """All routes to this module share its live configuration."""

    faults: set[str] = field(default_factory=set)
    unresolved: set[str] = field(default_factory=set)

    def dispatch(self, request: _Request, patches: tuple[str, ...]) -> bool:
        for patch in patches:
            if patch in self.unresolved:
                if not request.fallback_available:
                    return False
                request.fallback_available = False
        return True


class _Cluster:
    """Retry pending requests after a deployment and commit each flow once."""

    def __init__(self, flows: tuple[ServiceFlow, ...]) -> None:
        self.services = {name: _Service() for flow in flows for name in flow.stage_trace}
        self.routes: dict[str, tuple[tuple[_Service, tuple[str, ...]], ...]] = {}
        self.committed: set[str] = set()
        for flow in flows:
            calls = {name: [] for name in flow.stage_trace}
            for patch in flow.required_patches:
                name = _TARGETS.get(patch, patch)
                # Custom incidents may identify only the layer or route entry.
                if name not in calls:
                    layer = name.partition(".")[0]
                    name = layer if layer in calls else flow.stage_trace[0]
                calls[name].append(patch)
                self.services[name].faults.add(patch)
            self.routes[flow.flow_id] = tuple(
                (self.services[name], tuple(patches))
                for name, patches in calls.items()
            )
        self.flows = flows
        self.rollback()

    def deploy(self, patches: tuple[str, ...]) -> None:
        for service in self.services.values():
            service.unresolved.difference_update(patches)
        for flow in self.flows:
            if flow.flow_id in self.committed:
                continue
            request = _Request(fallback_available=flow.required_count < len(flow.required_patches))
            for service, required in self.routes[flow.flow_id]:
                if not service.dispatch(request, required):
                    break
            else:
                self.committed.add(flow.flow_id)

    def recovered(self) -> list[str]:
        return [flow.flow_id for flow in self.flows if flow.flow_id in self.committed]

    def rollback(self) -> None:
        self.committed.clear()
        for service in self.services.values():
            service.unresolved = service.faults.copy()


def _public_view(spec: ServiceIncidentSpec) -> EpisodePublicView:
    degree = Counter(a for f in spec.flows for a in f.required_patches)
    singles = Counter(a for f in spec.flows if f.required_count == 1 for a in f.required_patches)
    deficits = Counter(f.required_count for f in spec.flows)
    visible = [f for f in spec.flows if f.flow_id not in spec.hidden_flow_ids]
    log = {}
    if visible:
        log = {
            "partial_incidence_events": [
                {"event_id": f.flow_id, "actions": sorted(f.required_patches), "stages": list(f.stage_trace)}
                for f in visible
            ],
            "incident_spans": [
                {"trace_id": f"trace_{i:02d}", "flow": f.flow_id,
                 "services": list(f.stage_trace), "status": "degraded"}
                for i, f in enumerate(visible)
            ],
            "service_alerts": [
                {"service": name, "degraded_spans": count}
                for name, count in sorted(Counter(s for f in visible for s in f.stage_trace).items())
            ],
        }
    return EpisodePublicView(
        episode_id=spec.episode_id, step_index=spec.step_index, family_tag=spec.family_tag,
        context={"deploy_mode": spec.deploy_mode, "channel_ids": spec.channel_ids},
        coarse_features={
            "degree": {a: degree[a] for a in spec.actions},
            "deficit_histogram": dict(sorted(deficits.items())),
            "single_action_unlocks": {a: singles[a] for a in spec.actions},
            "num_tasks": len(spec.flows), "num_actions": len(spec.actions),
            "action_budget": spec.action_budget, "deploy_mode": spec.deploy_mode,
            "affected_services": len(degree), "sla_degraded_count": len(spec.flows),
        },
        raw_passive_log=log, available_actions=spec.actions,
        action_budget=spec.action_budget, probe_budget=spec.probe_budget,
        task_view=TaskView("maximize", "utility", 0.0, spec.action_budget, spec.probe_budget),
    )


def _penalty(lock: frozenset[str], batch: tuple[str, ...]) -> float:
    return 2.0 if lock and all(p in batch for p in lock) else 0.0


def _utilities(spec: ServiceIncidentSpec, size: int, lock: frozenset[str] = frozenset()) -> Iterable[float]:
    """Independent deployments in public combination order, including ties."""
    cluster = _Cluster(spec.flows)
    for batch in combinations(spec.actions, size):
        cluster.deploy(batch)
        yield len(cluster.committed) - _penalty(lock, batch)
        cluster.rollback()


def _telemetry(spec: ServiceIncidentSpec) -> dict[str, int]:
    # The signal measures the strongest *staging* pair even on larger
    # deployments. It cannot see the production resource policy.
    modulus = comb(len(spec.actions), 2)
    rank, _ = max(enumerate(_utilities(spec, 2)), key=lambda item: item[1])
    noise = iter(spec.decoy_signals)
    return {
        ch: (rank + spec.channel_offset if ch == spec.informative_channel else next(noise)) % modulus
        for ch in spec.channel_ids
    }


class ServiceStagingReplica(BudgetedReplicaBase):
    """A single cluster and probe account per incident, including canaries."""

    def __init__(self, spec: ServiceIncidentSpec) -> None:
        super().__init__(spec.actions, spec.action_budget, spec.probe_budget, spec.channel_ids)
        self._cluster = _Cluster(spec.flows)
        self._readings = _telemetry(spec)
        self._source = f"{spec.family_tag}/staging"

    def _step_payload(self, selected: tuple[str, ...]) -> dict[str, Any]:
        self._cluster.deploy(selected[len(self._selected):])
        recovered = self._cluster.recovered()
        return {
            "selected_actions": list(selected), "unlocked_count": len(recovered),
            "utility": float(len(recovered)), "penalty": 0.0, "recovered_flows": recovered,
            "remaining_degraded": len(self._cluster.flows) - len(recovered),
        }

    def reset(self) -> dict[str, Any]:
        result = super().reset()
        if result["ok"]:
            self._cluster.rollback()
        return result

    def _channel_payload(self, channel_id: str) -> dict[str, Any]:
        return {"channel_id": channel_id, "encoded_signal": self._readings[channel_id],
                "telemetry_source": self._source}

    def _check_bridge(self, query: dict[str, Any], production_lock: frozenset[str]) -> ProbeResult:
        def canary() -> dict[str, Any]:
            # Compare pool policy without accepting a caller-supplied patch trial.
            return {"bridge_consistent": not production_lock,
                    "mismatch_hint": "prod_pool_contention" if production_lock else ""}

        return self._probe("check_bridge_probe", query, 0.35, canary,
                           "" if isinstance(query, dict) else "invalid_query")


class StatefulServiceArena(InteractiveArena):
    """An ordered set of incidents with isolated staging and production state."""

    def __init__(self, episodes: Iterable[ServiceIncidentSpec]) -> None:
        self._episodes: dict[str, ServiceIncidentSpec] = {}
        self._replicas: dict[str, ServiceStagingReplica] = {}
        self._maxima: dict[str, float] = {}
        for spec in episodes:
            if spec.episode_id in self._episodes:
                raise ValueError("duplicate episode ID")
            self._episodes[spec.episode_id] = deepcopy(spec)

    @classmethod
    def build_standard_stream(cls, seed: int = 42) -> StatefulServiceArena:
        return cls(_standard_episodes(seed))

    def episode_ids(self) -> list[str]:
        return list(self._episodes)

    def stream_summary(self, *, include_audit: bool = False) -> StreamSummarySpec[ServiceIncidentSpec]:
        return StreamSummarySpec(
            tuple(self.observe_public(eid) for eid in self._episodes),
            deepcopy(self._episodes) if include_audit else {},
        )

    def observe_public(self, episode_id: str) -> EpisodePublicView:
        return _public_view(self._episodes[episode_id])

    def open_replica(self, episode_id: str) -> ServiceStagingReplica:
        if episode_id not in self._replicas:
            self._replicas[episode_id] = ServiceStagingReplica(self._episodes[episode_id])
        return self._replicas[episode_id]

    def check_bridge_probe(self, episode_id: str, query: dict[str, Any]) -> ProbeResult:
        return self.open_replica(episode_id)._check_bridge(query, self._episodes[episode_id].conflict_lock)

    def _max_utility(self, episode_id: str) -> float:
        if episode_id not in self._maxima:
            spec = self._episodes[episode_id]
            self._maxima[episode_id] = max(_utilities(spec, spec.action_budget, spec.conflict_lock))
        return self._maxima[episode_id]

    def execute_production(self, episode_id: str, chosen_actions: list[str] | tuple[str, ...]) -> EpisodeOutcome:
        spec = self._episodes[episode_id]
        error = action_error(chosen_actions, spec.actions, spec.action_budget)
        if error:
            raise ValueError(error)
        if len(chosen_actions) != spec.action_budget:
            raise ValueError("incomplete_action_set")
        batch = tuple(chosen_actions)
        production = _Cluster(spec.flows)
        production.deploy(batch)
        unlocked = len(production.committed)
        penalty = _penalty(spec.conflict_lock, batch)
        utility = unlocked - penalty
        maximum = self._max_utility(episode_id)
        optimal = utility == maximum
        passed = optimal and penalty == 0
        witness = None if passed else {
            "episode_id": episode_id, "chosen_actions": batch, "deploy_mode": spec.deploy_mode,
            "unlocked_count": unlocked, "penalty": penalty, "utility": utility,
            "max_possible_utility": maximum, "regret": maximum - utility,
        }
        return EpisodeOutcome(
            episode_id=episode_id, chosen_actions=batch, utility=utility, max_possible_utility=maximum,
            optimal=optimal, passed=passed, penalty=penalty, counterexample_witness=witness,
            diagnostics={"unlocked_count": unlocked, "remaining_degraded": len(spec.flows) - unlocked},
        )

    def evaluate_solver_replay(
        self, episode_id: str,
        solver_fn: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], list[str]],
        extracted_features: dict[str, Any], probe_results: dict[str, Any],
    ) -> ReplayResult:
        public = asdict(self.observe_public(episode_id))
        try:
            chosen = solver_fn(public, deepcopy(extracted_features), deepcopy(probe_results))
        except Exception:
            return ReplayResult(episode_id, False, 0.0, self._max_utility(episode_id), "execution_error")
        try:
            outcome = self.execute_production(episode_id, chosen)
        except ValueError:
            return ReplayResult(episode_id, False, 0.0, self._max_utility(episode_id), "schema_error")
        return ReplayResult(episode_id, outcome.passed, outcome.utility, outcome.max_possible_utility,
                            "none" if outcome.passed else "scientific_mismatch")


def _route(patches: tuple[str, ...]) -> tuple[str, ...]:
    services = [_TARGETS[p] for p in patches]
    route = []
    for layer in _LAYERS:
        route.extend([s for s in services if s.startswith(layer + ".")] or [layer])
    return tuple(route)


def _standard_episodes(seed: int) -> Iterable[ServiceIncidentSpec]:
    rng = Random(seed)
    telemetry_rng = Random(f"background-{seed}")
    alpha_noise, beta_noise = (telemetry_rng.sample(range(1000), 2) for _ in range(2))
    alpha_channel, beta_channel = rng.sample(range(3), 2)
    alpha_offset, beta_offset = rng.sample(range(1, 15), 2)

    def incident(
        index: int, size: int, routes: list[tuple[int, ...]], *,
        fallback: bool = False, hidden: int = 0, budget: int = 2, lock: tuple[int, int] | None = None,
    ) -> ServiceIncidentSpec:
        beta = index >= 15
        actions = tuple(_BETA if beta else _ALPHA)[:size]
        channels = _BETA_CHANNELS if beta else _ALPHA_CHANNELS
        queue, latency = beta_noise if beta else alpha_noise
        flows = []
        for i, route in enumerate(routes):
            flow_id = f"mesh_request_{i:02d}" if beta else _FLOW_IDS[i]
            patches = tuple(actions[i] for i in route)
            flows.append(ServiceFlow(flow_id, patches, len(patches) - int(fallback), _route(patches)))
        return ServiceIncidentSpec(
            episode_id=f"ep_{index:02d}", step_index=index, family_tag="org_beta" if beta else "org_alpha",
            actions=actions, action_budget=budget, probe_budget=10.0, flows=tuple(flows),
            deploy_mode="multi_tenant_prod" if lock else "isolated_prod",
            conflict_lock=frozenset(actions[i] for i in lock) if lock else frozenset(),
            hidden_flow_ids=frozenset(f.flow_id for f in flows[:hidden]),
            channel_ids=channels, informative_channel=channels[beta_channel if beta else alpha_channel],
            channel_offset=beta_offset if beta else alpha_offset,
            # Background counters are stable at a fixed load during calibration.
            decoy_signals=(queue + len(flows), latency + size * budget),
        )

    def aliases(size: int, count: int) -> list[list[tuple[int, ...]]]:
        # Every patch occurs twice. Only the doubled dependency can recover
        # two flows, since the remaining services form a simple cycle.
        worlds = []
        for pair in rng.sample(list(combinations(range(size), 2)), count):
            rest = [i for i in range(size) if i not in pair]
            rng.shuffle(rest)
            routes = [pair, pair, *zip(rest, rest[1:] + rest[:1])]
            rng.shuffle(routes)
            worlds.append(routes)
        return worlds

    def mixed(size: int, count: int) -> list[tuple[int, ...]]:
        return [tuple(rng.sample(range(size), 2 + i % 3)) for i in range(count)]

    # S1. Calibrate on two visible incidents before all three logs go dark.
    alpha = aliases(8, 5)
    for i, routes in enumerate(alpha):
        yield incident(i, 8, routes, hidden=8 if i >= 2 else 0)

    # S2. The same failed services now have one fallback per request.
    yield incident(5, 8, alpha[0], fallback=True)
    yield incident(6, 7, mixed(7, 10), fallback=True)
    yield incident(7, 8, mixed(8, 10), fallback=True, hidden=3)

    # S2 -> S3. Preserve the entire workload across the deployment change.
    # Three flows draw on the hot pool together. A second pair recovers two.
    for i, size in enumerate((8, 9, 10), start=9):
        a, b, c, d, e, f, g, h, *tail = rng.sample(range(size), size)
        routes = [(a, b, c), (a, b, d), (a, b, e), (c, d, f), (c, d, g),
                  (e, f, h), (a, f, g), (b, g, h)]
        routes.extend((x, *pair) for x, pair in zip(tail, [(c, h), (d, e)]))
        rng.shuffle(routes)
        if i == 9:
            yield incident(8, size, routes, fallback=True)
        yield incident(i, size, routes, fallback=True, lock=(a, b))

    # S4. Return to the original strict policy on old and fresh workloads.
    yield incident(12, 8, alpha[0])
    yield incident(13, 8, mixed(8, 11))
    yield incident(14, 9, aliases(9, 1)[0])

    # S5. A larger cluster has its own service vocabulary and calibration.
    beta = aliases(14, 3)
    yield incident(15, 14, beta[0])
    yield incident(16, 14, beta[1])
    yield incident(17, 10, mixed(10, 16), budget=3, fallback=True)
    yield incident(18, 14, beta[2], hidden=14)
    yield incident(19, 13, mixed(13, 18), budget=3, fallback=True)
