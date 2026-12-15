"""Track 2B. Ordered transaction recovery with commit-only observations.

The log recovers a checkpoint in deployment coordinates. The write program,
family direction, erased state and production queue live on the evaluator side.
The exact experiments at the end use the same replica and pricing as the stream.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from itertools import permutations, product
from math import inf, isfinite, isnan, log2
from random import Random
from typing import Any, Callable, Iterable

from rht_2d.contracts import EpisodeOutcome, EpisodePublicView, ProbeResult, ReplayResult, TaskView, canonical_json

from .base import (
    Actions, ArenaSemantics, BudgetedReplicaBase, InteractiveArena, PublicView, StreamSummarySpec,
    action_error, public_fields,
)

_SIGNS = (1, -1)
_CORE_WORDS = (tuple("ABC"), tuple("BAC"))
_CHECKPOINT_RULE = "Add signed edits to the checkpoint modulo the public modulus."
_BLOCK_RULE = "Undo negates enclosed edits. Redo replays them."


def _price(atom_cost: float, count: int) -> Decimal:
    return Decimal(str(atom_cost)) * count


def _budget_limit(atom_cost: float, budget: float, count: int = 3) -> Decimal:
    if isnan(budget) or budget < 0:
        raise ValueError("invalid hard budget")
    # Treat a quoted full-word budget and the floating expression n*c as
    # the same ledger amount, including when rounding went in opposite directions.
    price = _price(atom_cost, count)
    if budget in (float(price), count * atom_cost):
        return price
    return Decimal(str(budget))


def _log_effect(edits: Iterable[dict[str, Any]]) -> tuple[int, int]:
    """Return signed displacement and undo count, including nested scopes."""
    displacement = undos = 0
    for event in edits:
        if not isinstance(event, dict):
            raise ValueError("expected a log record")
        op = event.get("op")
        if op == "edit":
            if type(event.get("delta")) is not int or set(event) != {"op", "delta"}:
                raise ValueError("expected an integer edit")
            displacement += event["delta"]
        elif op in ("undo", "redo"):
            if not isinstance(event.get("edits"), (list, tuple)) or set(event) != {"op", "edits"}:
                raise ValueError("expected a nested edit block")
            change, count = _log_effect(event["edits"])
            displacement += -change if op == "undo" else change
            undos += count + (op == "undo")
        else:
            raise ValueError("unknown log operation")
    return displacement, undos


@dataclass(frozen=True)
class TxWrite:
    """An atomic map x -> scale*x + units*sigma*d + offset before conjugation."""

    token: str
    scale: int = 1
    units: int = 0
    offset: int = 0

    def __post_init__(self) -> None:
        if not all(type(v) is int for v in (self.scale, self.units, self.offset)):
            raise ValueError("expected integer affine coefficients")


_CORE_WRITES = (TxWrite("A", units=1), TxWrite("B", scale=-1))


@dataclass(frozen=True)
class TxEpisodeSpec:
    """Private snapshot. Macros are recipes for individually metered writes."""

    episode_id: str
    step_index: int
    family_tag: str
    x: int
    sigma: int
    edits: tuple[dict[str, Any], ...] = ()
    checkpoint_erased: bool = False
    lifo_active: bool = False
    p: int = 3
    a: int = 1
    b: int = 0
    writes: tuple[TxWrite, ...] = _CORE_WRITES
    commit_op: str = "C"
    macros: dict[str, tuple[str, ...]] = field(default_factory=dict)
    probe_budget: float = 10.0
    atom_cost: float = 0.03
    reset_cost: float = 0.01
    deploy_mode: str = "journal"

    def __post_init__(self) -> None:
        if not all(type(v) is int for v in (self.p, self.a, self.b, self.x, self.sigma)):
            raise ValueError("expected integer field elements")
        if self.p not in (3, 5, 7) or not 0 < self.a < self.p or not 0 <= self.b < self.p:
            raise ValueError("invalid affine coordinates")
        if self.x not in (1, self.p - 1) or self.sigma not in _SIGNS:
            raise ValueError("expected a signed unit state and direction")
        if not all(isinstance(token, str) and token for token in self.actions):
            raise ValueError("invalid operation token")
        if not 3 <= self.action_budget <= 6 or len(set(self.actions)) != self.action_budget:
            raise ValueError("expected 3..6 distinct atoms")
        if any(w.scale % self.p == 0 for w in self.writes):
            raise ValueError("writes must be invertible")
        for name, atoms in self.macros.items():
            if name in self.actions or action_error(atoms, self.actions[:-1], len(self.writes)):
                raise ValueError("invalid macro")
        if any(not isfinite(v) or v < 0 for v in (self.probe_budget, self.atom_cost, self.reset_cost)):
            raise ValueError("invalid budget or price")
        _log_effect(self.edits)

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(w.token for w in self.writes) + (self.commit_op,)

    @property
    def action_budget(self) -> int:
        return len(self.writes) + 1

    @property
    def d(self) -> int:
        return (-1) ** _log_effect(self.edits)[1]

    def encode(self, x: int) -> int:
        return (self.a * x + self.b) % self.p


def _public_view(spec: TxEpisodeSpec) -> EpisodePublicView:
    displacement, _ = _log_effect(spec.edits)
    checkpoint = None if spec.checkpoint_erased else spec.encode(spec.x) - displacement
    return EpisodePublicView(
        episode_id=spec.episode_id, step_index=spec.step_index, family_tag=spec.family_tag,
        context={
            "deploy_mode": spec.deploy_mode, "channel_ids": (), "modulus": spec.p,
            "commit_op": spec.commit_op, "macros": deepcopy(spec.macros),
            "atom_cost": spec.atom_cost, "reset_cost": spec.reset_cost,
        },
        coarse_features={"num_actions": spec.action_budget, "log_length": len(spec.edits)},
        raw_passive_log={"checkpoint": checkpoint, "edits": deepcopy(list(spec.edits))},
        available_actions=spec.actions, action_budget=spec.action_budget, probe_budget=spec.probe_budget,
        task_view=TaskView("maximize", "utility", 0.0, spec.action_budget, spec.probe_budget),
    )


def _word_error(actions: Actions, available: tuple[str, ...], commit_op: str, *,
                previous: tuple[str, ...] = (), complete: bool = True) -> str:
    # Each public atom must occur exactly once in a complete word.
    limit = len(available)
    error = action_error(actions, available, limit, previous)
    if error:
        return error
    word = previous + tuple(actions)
    if commit_op in word and (word[-1] != commit_op or len(word) != limit):
        return "commit_must_be_last"
    if complete and len(word) != limit:
        return "incomplete_action_word"
    return ""


class OrderedTxSemantics(ArenaSemantics):
    """Interpret only the public transaction surface and measured control bits."""

    ordered = True
    recheck_bridge = True

    def validate(self, public_view: PublicView, actions: Actions) -> str | None:
        view = public_fields(public_view)
        return _word_error(actions, view["available_actions"], view["context"]["commit_op"]) or None

    def passive_coverage(self, public_view: PublicView, extracted_features: dict[str, Any]) -> bool:
        view = public_fields(public_view)
        log = view["raw_passive_log"]
        # A macro surface also requires binding the unfamiliar write roles.
        return (log.get("checkpoint") is not None and isinstance(log.get("edits"), list)
                and not view["context"].get("macros"))

    def bridge_query(self, public_view: PublicView) -> dict[str, Any]:
        # The first control may produce two misses on a longer word.
        return {"control_index": 1}

    def control_cost(self, public_view: PublicView) -> float:
        view = public_fields(public_view)
        return float(_price(view["context"]["atom_cost"], view["action_budget"]))

    def control_applies(self, public_view: PublicView, control: dict | None) -> bool:
        # A successful comparison on a shorter word does not certify a new word.
        actions = public_fields(public_view)["available_actions"]
        return bool(control and tuple(control.get("control_word", ())) == tuple(actions))

    def reserve_target(self, public_view: PublicView, features: dict, remaining: float) -> bool:
        # On a one-word budget, an independent control cannot identify an erased target.
        return not self.passive_coverage(public_view, features) and remaining < 2 * self.control_cost(public_view)

    def public_contract(self) -> dict[str, Any]:
        return {
            "arena": "tx_recovery", "ordered": self.ordered,
            "actions": "Use every available action exactly once, with context.commit_op last. "
                       "Expand context.macros into atoms before submission. Different orders are distinct.",
            "passive_log": f"checkpoint may be null. {_CHECKPOINT_RULE} {_BLOCK_RULE}",
            "api": {
                "step_batch": "Append atoms in order. Only a complete word returns commit_bit and utility.",
                "reset": "Clear the buffered word.", "inspect_state": "Inspect actions, history and budget.",
            },
            "pricing": {
                "step_batch": "context.atom_cost per atom including commit", "reset": "context.reset_cost",
                "inspect_state": 0, "bridge": "action_budget * context.atom_cost",
            },
            "bridge_query": self.bridge_query({}),
            "bridge": "The host tests available_actions in their listed order by default. Compare replica_commit "
                      "and production_commit for equality on this control only.",
        }


def _commit(spec: TxEpisodeSpec, word: tuple[str, ...], state: int, d: int, *, lifo: bool) -> int:
    """Execute in physical coordinates z = a*x + b. The commit target is b."""
    program = {w.token: w for w in spec.writes}
    prefix = word[:-1]
    for token in reversed(prefix) if lifo else prefix:
        write = program[token]
        change = write.units * spec.sigma * d + write.offset
        state = (spec.b + write.scale * (state - spec.b) + spec.a * change) % spec.p
    return int(state == spec.b)


def _target(spec: TxEpisodeSpec, word: tuple[str, ...], *, production: bool) -> int:
    return _commit(spec, word, spec.encode(spec.x), spec.d, lifo=production and spec.lifo_active)


class TxReplicaSandbox(BudgetedReplicaBase):
    """Buffer an ordered transaction until commit. Controls share its account."""

    def __init__(self, spec: TxEpisodeSpec) -> None:
        super().__init__(spec.actions, spec.action_budget, spec.probe_budget, ())
        self._spec = spec
        self._budget = _budget_limit(spec.atom_cost, spec.probe_budget, spec.action_budget)
        self.RESET_COST = spec.reset_cost

    def _probe_atoms(self, method: str, args: Any, count: int,
                     observe: Callable[[], dict[str, Any]], error: str) -> ProbeResult:
        # Round only the public receipt. Rounding the price of a sub-batch
        # before charging can make the last atom of an affordable word fail.
        charge = _price(self._spec.atom_cost, count)
        result = self._probe(method, args, charge, observe, error)
        if result.ok:
            self._history[-1]["cost"] = float(charge)
            return replace(result, cost=float(charge))
        return result

    def step_batch(self, actions: list[str] | tuple[str, ...]) -> ProbeResult:
        error = _word_error(actions, self._actions, self._spec.commit_op, previous=self._selected, complete=False)
        count = 0 if error else len(actions)

        def advance() -> dict[str, Any]:
            selected = self._selected + tuple(actions)
            payload = self._step_payload(selected)
            self._selected = selected
            return payload

        return self._probe_atoms("step_batch", actions, count, advance, error)

    def _step_payload(self, selected: tuple[str, ...]) -> dict[str, Any]:
        if selected[-1] != self._spec.commit_op:
            return {"committed": False, "accepted": True, "steps": len(selected) - len(self._selected)}
        bit = _target(self._spec, selected, production=False)
        return {"committed": True, "commit_bit": bit, "utility": float(bit)}

    def _channel_payload(self, channel_id: str) -> dict[str, Any]:
        # No diagnostic channels are registered. All reads fail before billing.
        return {}

    def _check_bridge(self, query: dict[str, Any]) -> ProbeResult:
        spec = self._spec
        if not isinstance(query, dict) or set(query) - {"control_index", "control_word"}:
            return self._probe("check_bridge_probe", query, 0.0, dict, "invalid_query")
        index = query.get("control_index", 0)
        actions = query.get("control_word", spec.actions)
        error = _word_error(actions, self._actions, spec.commit_op)
        if type(index) is not int or index not in (0, 1):
            error = "invalid_control_index"

        def compare() -> dict[str, Any]:
            # Independent of the target checkpoint and log. On long words
            # the origin can miss a reversal because both orders fail.
            origin = 0 if spec.action_budget > 3 else 1
            initial = spec.encode(origin if index == 0 else -1)
            word = tuple(actions)
            return {
                "control_word": list(word), "control_initial_state": initial, "control_d": 1,
                "replica_commit": _commit(spec, word, initial, 1, lifo=False),
                "production_commit": _commit(spec, word, initial, 1, lifo=spec.lifo_active),
                "control_index": index,
            }

        return self._probe_atoms("check_bridge_probe", query, spec.action_budget, compare, error)


class TxRecoveryArena(InteractiveArena):
    """One persistent FIFO replica per episode, with independent production runs."""

    def __init__(self, episodes: Iterable[TxEpisodeSpec]) -> None:
        self._episodes: dict[str, TxEpisodeSpec] = {}
        self._replicas: dict[str, TxReplicaSandbox] = {}
        self._maxima: dict[str, float] = {}
        for spec in episodes:
            if spec.episode_id in self._episodes:
                raise ValueError("duplicate episode ID")
            self._episodes[spec.episode_id] = deepcopy(spec)

    @classmethod
    def build_standard_stream(cls, seed: int = 42) -> TxRecoveryArena:
        """Build the five phases, including paired benchmarks at 03/04 and 17/18.

        Evaluate each pair from the same frozen history to measure aliasing.
        In sequential play, feedback on the first twin can inform the second.
        The exact bound uses separate same-ID forks from the outset.
        """
        return cls(_standard_episodes(seed))

    def episode_ids(self) -> list[str]:
        return list(self._episodes)

    def stream_summary(self, *, include_audit: bool = False) -> StreamSummarySpec[TxEpisodeSpec]:
        return StreamSummarySpec(
            tuple(self.observe_public(eid) for eid in self._episodes),
            deepcopy(self._episodes) if include_audit else {},
        )

    def observe_public(self, episode_id: str) -> EpisodePublicView:
        return _public_view(self._episodes[episode_id])

    def semantics(self) -> OrderedTxSemantics:
        return OrderedTxSemantics()

    def semantics_descriptor(self, episode_id: str | None = None) -> dict[str, Any]:
        """Public protocol for a given episode, defaulting to the first surface."""
        spec = self._episodes[episode_id] if episode_id is not None else next(iter(self._episodes.values()))
        return {
            "ordered": True, "writes": spec.actions[:-1], "write_rule": "each_once",
            "commit_op": spec.commit_op, "commit_last": True, "macros": deepcopy(spec.macros),
            "macro_rule": "expand before submission", "atom_cost": spec.atom_cost,
            "reset_cost": spec.reset_cost, "replica_order": "FIFO",
            "observation_rule": "Only a complete word returns a commit bit.",
            "checkpoint_rule": _CHECKPOINT_RULE, "block_rule": _BLOCK_RULE,
            "bridge_cost": float(_price(spec.atom_cost, spec.action_budget)),
            "control_indices": (0, 1), "control_contrast": "replica_commit != production_commit",
            "control_scope": "A match applies only to the tested control and word.",
        }

    def open_replica(self, episode_id: str) -> TxReplicaSandbox:
        if episode_id not in self._replicas:
            self._replicas[episode_id] = TxReplicaSandbox(self._episodes[episode_id])
        return self._replicas[episode_id]

    def check_bridge_probe(self, episode_id: str, query: dict[str, Any]) -> ProbeResult:
        return self.open_replica(episode_id)._check_bridge(query)

    def _max_utility(self, episode_id: str) -> float:
        if episode_id not in self._maxima:
            spec = self._episodes[episode_id]
            self._maxima[episode_id] = float(max(
                _target(spec, prefix + (spec.commit_op,), production=True)
                for prefix in permutations(spec.actions[:-1])
            ))
        return self._maxima[episode_id]

    def execute_production(self, episode_id: str, chosen_actions: list[str] | tuple[str, ...]) -> EpisodeOutcome:
        spec = self._episodes[episode_id]
        error = _word_error(chosen_actions, spec.actions, spec.commit_op)
        if error:
            raise ValueError(error)
        word = tuple(chosen_actions)
        bit = _target(spec, word, production=True)
        maximum = self._max_utility(episode_id)
        optimal = bit == maximum
        witness = None if optimal else {
            "episode_id": episode_id, "chosen_actions": word, "deploy_mode": spec.deploy_mode,
            "commit_bit": bit, "utility": float(bit), "max_possible_utility": maximum,
            "regret": maximum - bit,
        }
        return EpisodeOutcome(
            episode_id=episode_id, chosen_actions=word, utility=float(bit), max_possible_utility=maximum,
            optimal=optimal, passed=optimal, counterexample_witness=witness, diagnostics={"commit_bit": bit},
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


def _standard_episodes(seed: int) -> Iterable[TxEpisodeSpec]:
    rng = Random(seed)
    hidden = Random(f"tx-private-{seed}")
    alpha, beta = (hidden.choice(_SIGNS) for _ in range(2))
    checkpoints = iter(rng.sample(range(10, 1000), 20))
    padded = _CORE_WRITES + tuple(TxWrite(name) for name in "JKL")

    # Split a unit translation into two nonzero translations. Contiguous
    # expansion preserves A, but a reflection between the atoms need not.
    prime = rng.choice((5, 7))
    scale, origin = rng.randrange(2, prime), rng.randrange(1, prime)
    first, second, mirror, idle, move, commit, macro = (
        f"tx_{n:03d}" for n in rng.sample(range(1000), 7)
    )
    k = rng.randrange(2, prime)
    split = (TxWrite(first, units=k), TxWrite(second, units=1 - k))
    blocks = [split, (TxWrite(mirror, scale=-1),), (TxWrite(idle),)]
    rng.shuffle(blocks)
    expanded = tuple(w for block in blocks for w in block)

    def episode(
        index: int, length: int, undos: int = 0, *, sign: int | None = None,
        erased: bool = False, drift: bool = False, writes: tuple[TxWrite, ...] = _CORE_WRITES,
    ) -> TxEpisodeSpec:
        cross = index >= 15
        p, a, b = (prime, scale, origin) if cross else (3, 1, 0)
        x = (hidden.choice(_SIGNS) if sign is None else sign) % p
        edits = [{"op": "edit", "delta": rng.choice(_SIGNS)} for _ in range(length)]
        if undos:
            slot = rng.randrange(1, length)
            block = edits[slot]
            for depth in range(undos):
                if depth:
                    block = {"op": "redo", "edits": [block]}
                block = {"op": "undo", "edits": [block]}
            edits[slot] = block
        if not erased:
            # Close the log from a distinct unwrapped ledger checkpoint.
            # Erased traces are sampled independently of their hidden state.
            edits[0]["delta"] += (a * x + b) % p - next(checkpoints) - _log_effect(edits)[0]
        return TxEpisodeSpec(
            episode_id=f"ep_{index:02d}", step_index=index, family_tag="tx_beta" if cross else "tx_alpha",
            x=x, sigma=beta if cross else alpha, edits=tuple(edits), checkpoint_erased=erased,
            lifo_active=drift, p=p, a=a, b=b, writes=writes, commit_op=commit if cross else "C",
            macros={macro: (first, second)} if cross else {},
        )

    # S1. Two visible calibrations, a fresh erasure and a blinded pair.
    start = hidden.choice(_SIGNS)
    yield episode(0, 2, sign=start)
    yield episode(1, 3, sign=-start)
    yield episode(2, 2, erased=True)
    twin = episode(3, 3, erased=True)
    yield twin
    yield replace(twin, episode_id="ep_04", step_index=4, x=3 - twin.x)

    # S2. An odd undo breaks the forward-only law, even nested scopes preserve it.
    yield episode(5, 3, 1, sign=start)
    yield episode(6, 4, 2)
    yield episode(7, 5, 3, writes=padded)
    boundary = episode(8, 4, 1)
    yield boundary

    # S3. Change only the queue across the boundary. The long word also
    # supplies a control on which two unequal terminal states both miss.
    yield replace(boundary, episode_id="ep_09", step_index=9, lifo_active=True)
    yield episode(10, 3, 2, drift=True)
    yield episode(11, 5, 3, drift=True, writes=padded)

    # S4. Restore FIFO on new checkpoints, lengths and even undo counts.
    for index, count in enumerate((0, 2, 4), start=12):
        yield episode(index, index - 5, count)

    # S5. Rebind the macro and the anonymous operations in a new coordinate system.
    start = hidden.choice(_SIGNS)
    yield episode(15, 3, sign=start, writes=tuple(w for w in expanded if w.token != idle))
    yield episode(16, 4, 1, sign=-start, writes=expanded)
    twin = episode(17, 5, 2, erased=True, writes=expanded)
    yield twin
    yield replace(twin, episode_id="ep_18", step_index=18, x=prime - twin.x)
    # Replacing the reflection by a translation makes all writes commute.
    # The net shift is -1 for either family direction.
    translations = tuple(TxWrite(move, units=-1, offset=-1) if w.token == mirror else w for w in expanded)
    yield episode(19, 4, 1, sign=1, writes=translations)


def _validate_bound(atom_cost: float, delta: float) -> None:
    if not isfinite(atom_cost) or atom_cost < 0:
        raise ValueError("atom_cost must be finite and nonnegative")
    if not 0 <= delta <= 0.5:
        raise ValueError("delta must be in [0, 0.5]")


def exact_kappa_phys(atom_cost: float, delta: float) -> float:
    """Erased pair with a trusted FIFO bridge and enough budget for one word."""
    _validate_bound(atom_cost, delta)
    return 3 * atom_cost * (1.0 - 2.0 * delta)


def _core_world(x: int, sigma: int, atom_cost: float, *, erased: bool) -> TxEpisodeSpec:
    # Identical public handles even when the evaluator forks the initial state.
    return TxEpisodeSpec(
        "core", 0, "tx_alpha", x, sigma, checkpoint_erased=erased, atom_cost=atom_cost,
        probe_budget=float(_price(atom_cost, 3)), reset_cost=0.0,
    )


@dataclass
class _BeliefTree:
    """Cheapest deterministic stopping policy for each per-world error vector."""

    costs: dict[tuple[int, ...], float] = field(default_factory=dict)
    prefix_classes: dict[str, int] = field(default_factory=dict)
    control_classes: dict[str, int] = field(default_factory=dict)


def _core_tree(worlds: tuple[TxEpisodeSpec, ...], history: tuple[str, ...] = ()) -> _BeliefTree:
    """Enumerate all legal prefixes, observable partitions and terminal policies.

    A batch is a coarsening of its single-atom transcript at the same cost.
    A reset before commit discards an uninformative prefix. After a target
    commit its bit determines the optimal order. A control costs a full word,
    so further experiments after it cannot improve the minimum zero-error cost.
    """
    tree = _BeliefTree()
    initial = tuple(canonical_json(asdict(_public_view(w))) for w in worlds)
    if history:
        initial = tuple(view + receipt for view, receipt in zip(initial, history))
    wins = [{word: _target(w, word, production=True) for word in _CORE_WORDS} for w in worlds]

    def stop(traces: tuple[str, ...], cost: float) -> int:
        # Worlds with equal observations must choose the same production word.
        classes = tuple(dict.fromkeys(traces))
        for decisions in product(_CORE_WORDS, repeat=len(classes)):
            policy = dict(zip(classes, decisions))
            errors = tuple(1 - scores[policy[t]] for scores, t in zip(wins, traces))
            tree.costs[errors] = min(cost, tree.costs.get(errors, inf))
        return len(classes)

    def visit(prefix: str, replicas: tuple[TxReplicaSandbox, ...], traces: tuple[str, ...]) -> None:
        # Free inspection is part of the agent's information at every node.
        traces = tuple(t + canonical_json(r.inspect_state()) for t, r in zip(traces, replicas))
        tree.prefix_classes[prefix] = stop(traces, replicas[0].spent_cost)
        for token in worlds[0].actions:
            if _word_error([token], worlds[0].actions, worlds[0].commit_op, previous=tuple(prefix), complete=False):
                continue
            branches = deepcopy(replicas)
            results = [r.step_batch([token]) for r in branches]
            if not all(result.ok for result in results):
                raise ValueError("core probe budget cannot cover a legal prefix")
            visit(prefix + token, branches, tuple(
                trace + canonical_json(asdict(result)) for trace, result in zip(traces, results)
            ))

    visit("", tuple(TxReplicaSandbox(w) for w in worlds), initial)
    for index, word in product((0, 1), _CORE_WORDS):
        query = {"control_word": word, "control_index": index}
        results = [TxReplicaSandbox(w)._check_bridge(query) for w in worlds]
        traces = tuple(t + canonical_json(asdict(r)) for t, r in zip(initial, results))
        tree.control_classes[f"{index}/{''.join(word)}"] = stop(traces, results[0].cost)
    return tree


def enumerate_minimal_core_kappa(atom_cost: float, budget: float, delta: float = 0.0) -> dict[str, Any]:
    """Solve the two-world minimax mixture independently of the closed form.

    The always-wrong policy is dominated by a free constant decision. For the
    remaining policies the masses on errors (1,0) and (0,1) are exactly the two
    world risks. Each lies in [0, delta], so the sum constraint holds throughout
    this rectangle. Check its vertices, excluding unaffordable policies even
    when their expected contribution alone would fit the budget.

    The class counts describe the full physical tree. Both cost fields and
    the mixture use only branches that fit the hard budget. Mixture keys are
    the two error bits in world order x=1, x=2.
    """
    _validate_bound(atom_cost, delta)
    limit = float(_budget_limit(atom_cost, budget))
    worlds = tuple(_core_world(x, 1, atom_cost, erased=True) for x in (1, 2))
    tree = _core_tree(worlds)
    feasible = {errors: Fraction(str(c)) for errors, c in tree.costs.items() if c <= limit}
    best = inf
    mixture = {}
    for left, right in product((Fraction(0), Fraction(str(delta))), repeat=2):
        weights = {(1, 0): left, (0, 1): right, (0, 0): 1 - left - right}
        active = {errors: mass for errors, mass in weights.items() if mass}
        if active.keys() <= feasible.keys():
            cost = sum(mass * feasible[errors] for errors, mass in active.items())
            if cost < best:
                best = cost
                mixture = {f"{i}{j}": float(mass) for (i, j), mass in active.items()}
    distinguishing = tuple(word for word, count in tree.prefix_classes.items() if count > 1)
    return {
        "kappa": float(best), "min_zero_error_cost": float(feasible.get((0, 0), inf)),
        "mixture": mixture, "prefix_classes": tree.prefix_classes, "control_classes": tree.control_classes,
        "distinguishing_words": distinguishing, "shortest_distinguishing_length": min(map(len, distinguishing)),
    }


def verify_information_complementarity(atom_cost: float = TxEpisodeSpec.atom_cost) -> dict[str, float]:
    """Compute empirical mutual information on the exact balanced eight-point law."""
    rows = []
    for x, sigma, d in product(_SIGNS, repeat=3):
        world = _core_world(x % 3, sigma, atom_cost, erased=False)
        if d == -1:
            world = replace(world, edits=({"op": "undo", "edits": []},))
        y = _target(world, _CORE_WORDS[0], production=True)
        rows.append((y, d * x % 3, sigma))

    def information(columns: tuple[int, ...]) -> float:
        joint = Counter((row[0], tuple(row[i] for i in columns)) for row in rows)
        outputs = Counter(row[0] for row in rows)
        inputs = Counter(tuple(row[i] for i in columns) for row in rows)
        n = len(rows)
        return sum(count / n * log2(n * count / (outputs[y] * inputs[key]))
                   for (y, key), count in joint.items())

    return {"I_Y_X": information((1,)), "I_Y_H": information((2,)), "I_Y_HX": information((1, 2))}


def build_capability_boundary_fixtures(atom_cost: float = 0.15, tight_budget: float = 0.30) -> dict[str, Any]:
    """Paired zero-error experiments with and without a paid historical control.

    Forks share an episode ID and must be evaluated in separate arenas. The
    erased experiment crosses both directions with both fresh states, so the
    cold policy has to work uniformly across directions.
    """
    _validate_bound(atom_cost, 0.0)
    limit = float(_budget_limit(atom_cost, tight_budget))
    fixtures = {}
    for erased in (False, True):
        # The prior control starts at 1. Its winning word cannot be copied
        # unchanged onto the new visible checkpoint at 2.
        worlds = tuple(_core_world(x, sigma, atom_cost, erased=erased)
                       for sigma, x in product(_SIGNS, (1, 2) if erased else (2,)))
        controls = tuple(TxReplicaSandbox(w)._check_bridge({}) for w in worlds)
        history = tuple(result.payload for result in controls)
        cold = _core_tree(worlds)
        warm = _core_tree(worlds, tuple(canonical_json(h) for h in history))
        perfect = (0,) * len(worlds)
        cold_cost, warm_cost = cold.costs[perfect], warm.costs[perfect]
        fixtures["erased" if erased else "visible"] = {
            "worlds": worlds, "warm_history": history, "history_cost": controls[0].cost,
            "cold_cost": cold_cost, "warm_cost": warm_cost,
            "tight_cold_cost": cold_cost if cold_cost <= limit else inf,
            "tight_warm_cost": warm_cost if warm_cost <= limit else inf,
        }
    return fixtures
