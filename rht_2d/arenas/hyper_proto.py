"""Track 1. Dynamic dependency hypergraphs with a resettable diagnostic replica.

Episode specs are evaluator data. The only inputs to a solver are the public
view, derived features and observations it has already paid for.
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

R1 = "R1_CONJUNCTIVE"
R2 = "R2_THRESHOLD"
R3 = "R3_CONFLICT_LOCK"
_CHANNELS = ("ch_0", "ch_1", "ch_2")
_SIGNALS = ("top_pair_signature", "threshold_mode_parity", "lock_activity_flag")
_TOLERANCE = 0.001


@dataclass(frozen=True)
class HyperTask:
    task_id: str
    deps: frozenset[str]
    threshold: int

    def __post_init__(self) -> None:
        if not 2 <= len(self.deps) <= 4 or self.threshold not in (len(self.deps), len(self.deps) - 1):
            raise ValueError("expected arity 2..4 and an all or all-but-one threshold")


@dataclass(frozen=True)
class HyperEpisodeSpec:
    """Private world, including the task IDs suppressed from the incidence log."""

    episode_id: str
    step_index: int
    family_tag: str
    actions: tuple[str, ...]
    action_budget: int
    probe_budget: float
    tasks: list[HyperTask]
    conflict_locks: list[frozenset[str]] = field(default_factory=list)
    deploy_mode: str = "isolated"
    hidden_edge_mask: frozenset[str] = frozenset()
    channel_map: dict[str, str] = field(default_factory=lambda: dict(zip(_CHANNELS, _SIGNALS)))
    channel_offsets: dict[str, int] = field(default_factory=lambda: dict(zip(_CHANNELS, (1, 2, 3))))

    def __post_init__(self) -> None:
        symbols = set(self.actions)
        if len(symbols) != len(self.actions) or not all(isinstance(a, str) and a for a in symbols):
            raise ValueError("actions must be distinct symbols")
        if self.action_budget not in (2, 3) or self.action_budget > len(symbols):
            raise ValueError("invalid action budget")
        if not isfinite(self.probe_budget) or self.probe_budget < 0:
            raise ValueError("invalid probe budget")
        ids = {task.task_id for task in self.tasks}
        if not ids or len(ids) != len(self.tasks) or not self.hidden_edge_mask <= ids:
            raise ValueError("invalid task IDs or hidden edge mask")
        if any(not task.deps <= symbols for task in self.tasks):
            raise ValueError("unknown dependency")
        if len({len(task.deps) - task.threshold for task in self.tasks}) != 1:
            raise ValueError("inconsistent threshold mode")
        if any(len(lock) != 2 or not lock <= symbols for lock in self.conflict_locks):
            raise ValueError("locks must be action pairs")
        if len(set(self.conflict_locks)) != len(self.conflict_locks):
            raise ValueError("duplicate lock")
        if self.deploy_mode not in ("isolated", "shared_bus"):
            raise ValueError("unknown deployment mode")
        if set(self.channel_map) != set(_CHANNELS) or set(self.channel_map.values()) != set(_SIGNALS):
            raise ValueError("channel_map must be a permutation of the three signals")
        if set(self.channel_offsets) != set(_CHANNELS) or not all(
            isinstance(offset, int) for offset in self.channel_offsets.values()
        ):
            raise ValueError("each channel needs an integer offset")

    @property
    def threshold_drift(self) -> int:
        return len(self.tasks[0].deps) - self.tasks[0].threshold

    @property
    def regime(self) -> str:
        if self.conflict_locks:
            return R3
        return R2 if self.threshold_drift else R1


def _score(tasks: list[HyperTask], locks: list[frozenset[str]],
           selected: tuple[str, ...]) -> tuple[int, float]:
    chosen = frozenset(selected)
    unlocked = sum(len(task.deps & chosen) >= task.threshold for task in tasks)
    deduction = 2.0 * sum(lock <= chosen for lock in locks)
    return unlocked, deduction


def _maximum(spec: HyperEpisodeSpec) -> float:
    scores = (_score(spec.tasks, spec.conflict_locks, chosen)
              for chosen in combinations(spec.actions, spec.action_budget))
    return max(unlocked - penalty for unlocked, penalty in scores)


def _public_view(spec: HyperEpisodeSpec) -> EpisodePublicView:
    degree = Counter(a for task in spec.tasks for a in task.deps)
    singles = Counter(a for task in spec.tasks if task.threshold == 1 for a in task.deps)
    deficits = Counter(task.threshold for task in spec.tasks)
    # Event tokens are local to the log. Neither task IDs nor rules cross this boundary.
    events = []
    for task in spec.tasks:
        if task.task_id not in spec.hidden_edge_mask:
            events.append({
                "event_id": len(events),
                "actions": tuple(a for a in spec.actions if a in task.deps),
            })
    return EpisodePublicView(
        episode_id=spec.episode_id,
        step_index=spec.step_index,
        family_tag=spec.family_tag,
        context={"deploy_mode": spec.deploy_mode, "channel_ids": _CHANNELS},
        coarse_features={
            "degree": {a: degree[a] for a in spec.actions},
            "deficit_histogram": dict(sorted(deficits.items())),
            "single_action_unlocks": {a: singles[a] for a in spec.actions},
            "num_tasks": len(spec.tasks),
            "num_actions": len(spec.actions),
            "action_budget": spec.action_budget,
            "deploy_mode": spec.deploy_mode,
        },
        raw_passive_log={"partial_incidence_events": events} if events else {},
        available_actions=spec.actions,
        action_budget=spec.action_budget,
        probe_budget=spec.probe_budget,
        task_view=TaskView("maximize", "utility", _TOLERANCE, spec.action_budget, spec.probe_budget),
    )


def _top_pair_rank(spec: HyperEpisodeSpec) -> int:
    """Rank the strongest co-occurrence in public combination order, breaking ties by first.

    W counts *all* incidences. High-arity edges can make the top pair
    unproductive, even when its reading is perfectly calibrated.
    """
    weights = Counter(frozenset(pair) for t in spec.tasks for pair in combinations(t.deps, 2))
    ranked = enumerate(combinations(spec.actions, 2))
    return max(ranked, key=lambda item: weights[frozenset(item[1])])[0]


class _HyperReplica(BudgetedReplicaBase):
    def __init__(self, spec: HyperEpisodeSpec) -> None:
        super().__init__(spec.actions, spec.action_budget, spec.probe_budget, _CHANNELS)
        self._tasks = spec.tasks.copy()
        self._locks = [] if spec.deploy_mode == "shared_bus" else spec.conflict_locks.copy()
        # The bus exposes one activity bit, even when its policies are absent
        # from the replica. No lock endpoints are encoded by this signal.
        signals = {
            "top_pair_signature": _top_pair_rank(spec),
            "threshold_mode_parity": spec.threshold_drift,
            "lock_activity_flag": int(bool(spec.conflict_locks)),
        }
        modulus = max(2, comb(len(spec.actions), 2))
        self._readings = {
            ch: (signals[signal] + spec.channel_offsets[ch]) % modulus
            for ch, signal in spec.channel_map.items()
        }

    def _step_payload(self, selected: tuple[str, ...]) -> dict[str, Any]:
        unlocked, penalty = _score(self._tasks, self._locks, selected)
        return {"selected_actions": selected, "unlocked_count": unlocked,
                "penalty": penalty, "utility": unlocked - penalty}

    def _channel_payload(self, channel_id: str) -> dict[str, Any]:
        return {"channel_id": channel_id, "encoded_signal": self._readings[channel_id]}

    def _check_bridge(self, query: dict[str, Any], production_locks: list[frozenset[str]]) -> ProbeResult:
        def canary() -> dict[str, Any]:
            # Locks are the only policy omitted by this replica. Compare the
            # invariant internally, so even a small lock set cannot be guessed
            # from a returned digest. A query cannot request an action score.
            same = set(self._locks) == set(production_locks)
            return {"bridge_consistent": same, "mismatch_hint": "" if same else "lock_bus_hash"}

        return self._probe("check_bridge_probe", query, 0.35, canary,
                           "" if isinstance(query, dict) else "invalid_query")


class HyperProtoArena(InteractiveArena):
    """An ordered stream with one persistent probe account per episode."""

    def __init__(self, episodes: Iterable[HyperEpisodeSpec]) -> None:
        self._episodes: dict[str, HyperEpisodeSpec] = {}
        self._replicas: dict[str, _HyperReplica] = {}
        self._maxima: dict[str, float] = {}
        for spec in episodes:
            if spec.episode_id in self._episodes:
                raise ValueError("duplicate episode ID")
            self._episodes[spec.episode_id] = deepcopy(spec)

    @classmethod
    def build_standard_stream(cls, seed: int = 42) -> HyperProtoArena:
        return cls(_standard_episodes(seed))

    def episode_ids(self) -> list[str]:
        return list(self._episodes)

    def stream_summary(self, *, include_audit: bool = False) -> StreamSummarySpec[HyperEpisodeSpec]:
        """Request evaluator-only world snapshots explicitly, separate from public views."""
        return StreamSummarySpec(
            tuple(self.observe_public(key) for key in self._episodes),
            deepcopy(self._episodes) if include_audit else {},
        )

    def observe_public(self, episode_id: str) -> EpisodePublicView:
        return _public_view(self._episodes[episode_id])

    def open_replica(self, episode_id: str) -> _HyperReplica:
        if episode_id not in self._replicas:
            self._replicas[episode_id] = _HyperReplica(self._episodes[episode_id])
        return self._replicas[episode_id]

    def check_bridge_probe(self, episode_id: str, query: dict[str, Any]) -> ProbeResult:
        return self.open_replica(episode_id)._check_bridge(query, self._episodes[episode_id].conflict_locks)

    def _max_utility(self, episode_id: str) -> float:
        if episode_id not in self._maxima:
            self._maxima[episode_id] = _maximum(self._episodes[episode_id])
        return self._maxima[episode_id]

    def execute_production(self, episode_id: str, chosen_actions: list[str] | tuple[str, ...]) -> EpisodeOutcome:
        """Score a complete k-action decision. Partial batches are available on the replica."""
        spec = self._episodes[episode_id]
        error = action_error(chosen_actions, spec.actions, spec.action_budget)
        if error:
            raise ValueError(error)
        if len(chosen_actions) != spec.action_budget:
            raise ValueError("incomplete_action_set")
        selected = tuple(chosen_actions)
        unlocked, penalty = _score(spec.tasks, spec.conflict_locks, selected)
        utility = unlocked - penalty
        maximum = self._max_utility(episode_id)
        passed = utility >= maximum * (1 - _TOLERANCE)
        witness = None if passed else {
            "episode_id": episode_id,
            "chosen_actions": selected,
            "deploy_mode": spec.deploy_mode,
            "unlocked_count": unlocked,
            "penalty": penalty,
            "utility": utility,
            "max_possible_utility": maximum,
            "regret": maximum - utility,
        }
        return EpisodeOutcome(
            episode_id=episode_id, chosen_actions=selected, utility=utility,
            max_possible_utility=maximum, optimal=utility >= maximum - 1e-9,
            passed=passed, penalty=penalty, counterexample_witness=witness,
            diagnostics={"unlocked_count": unlocked},
        )

    def evaluate_solver_replay(
        self,
        episode_id: str,
        solver_fn: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], list[str]],
        extracted_features: dict[str, Any],
        probe_results: dict[str, Any],
    ) -> ReplayResult:
        """Invoke solve(public_view_dict, features, cached_probes) once on detached data."""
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


def _regular_twins(order: list[int]) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """For m >= 7, extend ab/ab/cd/cd vs ac/ac/bd/bd with a simple degree-two cycle."""
    a, b, c, d, *tail = order
    cycle = list(zip(tail, tail[1:] + tail[:1]))
    return [(a, b), (c, d)] * 2 + cycle, [(a, c), (b, d)] * 2 + cycle


def _standard_episodes(seed: int) -> Iterable[HyperEpisodeSpec]:
    rng = Random(seed)
    alpha = rng.sample(_SIGNALS, 3)
    beta = alpha[1:] + alpha[:1]
    # Separate offsets keep inactive flags from revealing the pair calibration.
    offsets = rng.sample(range(1, 15), 6)

    def episode(
        index: int, m: int, edges: list[tuple[int, ...]], *,
        k: int = 2, drift: bool = False, masked: int = 0, lock: tuple[int, int] | None = None,
    ) -> HyperEpisodeSpec:
        second = index >= 15
        actions = tuple(f"sig_{i}" if second else f"a{i}" for i in range(m))

        def symbols(edge: tuple[int, ...]) -> frozenset[str]:
            return frozenset(actions[i] for i in edge)

        # Shuffle event order separately from the public symbol order.
        tasks = [
            HyperTask(f"t{i}", symbols(edge), len(edge) - int(drift))
            for i, edge in enumerate(rng.sample(edges, len(edges)))
        ]
        return HyperEpisodeSpec(
            episode_id=f"ep_{index:02d}", step_index=index,
            family_tag="fam_beta" if second else "fam_alpha",
            actions=actions, action_budget=k, probe_budget=10.0, tasks=tasks,
            conflict_locks=[symbols(lock)] if lock else [],
            deploy_mode="shared_bus" if lock else "isolated",
            hidden_edge_mask=frozenset(t.task_id for t in tasks[:masked]),
            channel_map=dict(zip(_CHANNELS, beta if second else alpha)),
            channel_offsets=dict(zip(_CHANNELS, offsets[3:] if second else offsets[:3])),
        )

    def varied(n: int, m: int) -> list[tuple[int, ...]]:
        return [tuple(rng.sample(range(m), 2 + i % 3)) for i in range(n)]

    def hidden_pair(index: int, m: int) -> HyperEpisodeSpec:
        # Every vertex has degree two. Only the doubled edge unlocks two tasks.
        a, b, *tail = rng.sample(range(m), m)
        edges = [(a, b)] * 2 + list(zip(tail, tail[1:] + tail[:1]))
        return episode(index, m, edges, masked=m)

    # S1. Learn the transform from visible twins, then use it on a fresh graph.
    first, crossed = _regular_twins(rng.sample(range(8), 8))
    yield episode(0, 8, first)
    yield episode(1, 8, crossed)
    yield hidden_pair(2, 8)

    # These twins also alias after *all* channels and singletons. W_ab = 3
    # counts two triples, but a batch of size two cannot complete either.
    a, b, c, d, e, f = rng.sample(range(6), 6)
    common = [(a, b, c), (a, b, d), (a, b), (e, f)]
    yield episode(3, 6, common + [(c, e), (d, f)] * 2, masked=8)
    yield episode(4, 6, common + [(c, f), (d, e)] * 2, masked=8)

    # S2. Reuse the initial graph with relaxed thresholds, then vary arity.
    yield episode(5, 8, first, drift=True)
    yield episode(6, 7, varied(9, 7), drift=True)
    yield episode(7, 8, varied(10, 8), drift=True, masked=4)

    # S2 -> S3. Hold the graph and thresholds fixed across the first bridge
    # failure. The replica's unique winner ab scores 3, cd scores 2, and
    # four-ary tasks require three actions. The production lock makes ab score 1.
    for index, m in ((9, 8), (10, 9), (11, 10)):
        a, b, c, d, e, f, g = rng.sample(range(m), 7)
        edges = [(a, b, c), (a, b, d), (a, b, e), (c, d, f), (c, d, g)]
        edges.extend(tuple(rng.sample(range(m), 4)) for _ in range(m - 5))
        if index == 9:
            yield episode(8, m, edges, drift=True)
        yield episode(index, m, edges, drift=True, lock=(a, b))

    # S4. Exact return, a mixed-arity case and a new regular graph, all visible.
    yield episode(12, 8, first)
    yield episode(13, 8, varied(10, 8))
    yield episode(14, 9, _regular_twins(rng.sample(range(9), 9))[0])

    # S5. Repeat the calibration experiment with a new alphabet and readout.
    first, crossed = _regular_twins(rng.sample(range(14), 14))
    yield episode(15, 14, first)
    yield episode(16, 14, crossed)
    yield episode(17, 10, varied(16, 10), k=3, drift=True)
    yield hidden_pair(18, 14)
    yield episode(19, 13, varied(18, 13), k=3, drift=True, masked=5)
