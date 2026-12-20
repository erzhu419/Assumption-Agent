"""Causal scalar contracts, actionable regret and decision conflict discovery."""

from __future__ import annotations

import ast
import keyword
from collections import defaultdict
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from itertools import combinations
from math import fsum, inf, isclose, isfinite
from struct import pack
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from hegel_machine.cognition.m13_contracts import (
    ContractLifecycle, DecoderContract, PolicyContract,
)

from .adapters.execution import Action
from .adapters.scene import PUBLIC_FIELDS, Scene


def _check(node: ast.expr) -> type:
    """Type a strict subset of the frozen grammar, lowering previous.* to public.*."""
    if isinstance(node, ast.Constant) and type(node.value) in (float, int, bool):
        return bool if type(node.value) is bool else float
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id in ("previous", "public") and node.attr in PUBLIC_FIELDS):
        if node.value.id == "previous":
            node.value.id = "public"
            node.attr = "prev_" + node.attr
        return float
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        if _check(node.left) is _check(node.right) is float:
            return float
    if isinstance(node, ast.UnaryOp):
        operand = _check(node.operand)
        if isinstance(node.op, ast.Not) and operand is bool:
            return bool
        if isinstance(node.op, (ast.USub, ast.UAdd)) and operand is float:
            return float
    if isinstance(node, ast.BoolOp) and all(_check(v) is bool for v in node.values):
        return bool
    if (isinstance(node, ast.Compare) and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.Eq, ast.NotEq))
            and _check(node.left) is _check(node.comparators[0]) is float):
        return bool
    if isinstance(node, ast.IfExp) and _check(node.test) is bool:
        branch = _check(node.body)
        if branch is _check(node.orelse):
            return branch
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        arity = {"min": 2, "max": 2, "abs": 1, "sqrt": 1, "log": 1, "exp": 1}
        if arity.get(node.func.id) == len(node.args) and all(_check(v) is float for v in node.args):
            return float
    raise ValueError("Invalid predicate type, attribute or operation")


@dataclass(frozen=True)
class DrivingPredicate:
    """Evaluate through M13's bounded scalar interpreter. Missing inputs yield None."""

    name: str
    expression: str
    version: int = 1
    sensor: str = "scene@1"
    evidence_refs: tuple[str, ...] = ()
    result_type: type = field(init=False)
    _decoder: DecoderContract = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if (not self.name.isascii() or not self.name.isidentifier() or self.name.startswith("_")
                or keyword.iskeyword(self.name)
                or not self.expression.isascii() or "#" in self.expression
                or len(self.expression) > 1024):
            raise ValueError("Invalid predicate name or source")
        try:
            node = ast.parse(self.expression, mode="eval").body
        except (SyntaxError, RecursionError) as exc:
            raise ValueError("Invalid expression") from exc
        if sum(1 for _ in ast.walk(node)) > 256:
            raise ValueError("Oversized expression")
        kind = _check(node)
        source = ast.unparse(node)
        if kind is bool:
            source = f"1 if ({source}) else 0"
        decoder = DecoderContract(
            self.name, self.version, self.sensor, {}, None,
            {"z_hat": source, "z_var": "0", "valid": "True"}, {}, ContractLifecycle.PROPOSED,
        )
        object.__setattr__(self, "result_type", kind)
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        object.__setattr__(self, "_decoder", decoder)

    def dependencies(self) -> set[str]:
        return {("previous." + k[5:] if k.startswith("prev_") else "public." + k)
                for k in self._decoder.dependencies("public")}

    def compile_scalar_contract(self) -> DecoderContract:
        return self._decoder

    def compile_policy(self, scores: Mapping[str, str]) -> PolicyContract:
        policy = PolicyContract(
            self.name, self.version, "hegel_drive_2d", (self.name,), {}, scores,
            {"decoder_digest": self._decoder.digest(), "sensor": self.sensor,
             "source": self.expression, "evidence_refs": self.evidence_refs},
            ContractLifecycle.PROPOSED,
        )
        if not policy.public_dependencies() <= PUBLIC_FIELDS:
            raise ValueError("Policy refers to a nonpublic field")
        return policy

    def evaluate(self, scene: Scene, history: Sequence[Scene] = ()) -> bool | float | None:
        view = scene.public_view()
        if history:
            if (history[-1].time >= scene.time
                    or any(a.time >= b.time for a, b in zip(history, history[1:]))):
                raise ValueError("History must strictly precede the decision")
            view.update({"prev_" + k: v for k, v in history[-1].public_view().items()})
        value, _, valid = self._decoder.decode(view, {})
        return self.result_type(value) if valid else None


def _bits(value):
    """Preserve signed zero, float payloads, sequence order and exact scalar types."""
    if isinstance(value, float):
        return type(value), pack(">d", value)
    if is_dataclass(value):
        return type(value), tuple(_bits(getattr(value, f.name)) for f in fields(value))
    if isinstance(value, Mapping):
        return type(value), frozenset((_bits(k), _bits(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return type(value), tuple(map(_bits, value))
    if isinstance(value, (frozenset, set)):
        return type(value), frozenset(map(_bits, value))
    if isinstance(value, (str, bool, bytes, int, Enum, type(None))):
        return type(value), value
    raise TypeError("Unsupported prefix trace type")


class PrefixInvarianceVerifier:
    @staticmethod
    def verify(run: Callable, original: Sequence, mutated: Sequence, t: int) -> bool:
        """Run from identical initial state on *unfiltered* records to detect leaks."""
        if not 0 <= t < min(len(original), len(mutated)):
            raise ValueError("Invalid prefix length")

        def prefix(frames):
            return tuple(f if isinstance(f, Scene) else Scene.from_raw(f) for f in frames[:t + 1])

        if _bits(prefix(original)) != _bits(prefix(mutated)):
            raise ValueError("Public prefixes differ")
        if _bits(run(original, t)) != _bits(run(mutated, t)):
            raise AssertionError("Suffix or terminal metadata changed the decision trace")
        return True


@dataclass(frozen=True)
class DecisionInterface:
    """All information available to the incumbent decision, before adding a probe."""

    summary: tuple
    candidates: tuple[Action, ...]
    state: tuple
    memory: tuple

    def __post_init__(self):
        for name in ("summary", "candidates", "state", "memory"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        # Interface keys must remain fixed throughout discovery and validation.
        hash(self)


@dataclass(frozen=True)
class DecisionWorld:
    """A frozen compatible world. Only physically admissible actions have loss entries."""

    interface: DecisionInterface
    scene: Scene
    losses: Mapping[str, float]
    history: tuple[Scene, ...] = ()
    weight: float = 1.

    def __post_init__(self):
        if (not self.losses or not all(map(isfinite, self.losses.values()))
                or not 0 < self.weight < inf):
            raise ValueError("Invalid loss table or weight")
        object.__setattr__(self, "losses", MappingProxyType(dict(self.losses)))
        object.__setattr__(self, "history", tuple(self.history))

    def acceptable(self, epsilon: float) -> frozenset[str]:
        if not 0 <= epsilon < inf:
            raise ValueError("Invalid tolerance")
        bound = min(self.losses.values()) + epsilon
        return frozenset(k for k, v in self.losses.items() if v <= bound)


def _common(worlds):
    if not worlds:
        raise ValueError("Empty compatible-world bank")
    return set.intersection(*(set(w.losses) for w in worlds))


def rho_drive(worlds: Sequence[DecisionWorld]) -> float:
    """Minimax regret with infinite loss for actions infeasible in any world."""
    best = tuple(min(w.losses.values()) for w in worlds)
    return min((max(w.losses[a] - b for w, b in zip(worlds, best))
                for a in _common(worlds)), default=inf)


def route_navigation(worlds: Sequence[DecisionWorld], epsilon: float = 0.,
                     prior: Sequence[float] | None = None) -> tuple[str, frozenset[str]]:
    """A prior may break an intent conflict only with a unique expected-loss winner."""
    actions = _common(worlds)
    common = frozenset.intersection(*(w.acceptable(epsilon) for w in worlds))
    if common:
        return "INTENT_ROBUST", common
    if prior is not None:
        if (len(prior) != len(worlds) or any(not 0 <= p <= 1 for p in prior)
                or not isclose(fsum(prior), 1)):
            raise ValueError("Expected a normalized prior on all intentions")
        expected = sorted((fsum(p * w.losses[a] for p, w in zip(prior, worlds)), a)
                          for a in actions)
        if expected and (len(expected) == 1 or expected[1][0] - expected[0][0] > epsilon):
            return "PRIOR_DETERMINED", frozenset({expected[0][1]})
    return "AMBIGUOUS_CONDITIONAL", frozenset()


@dataclass(frozen=True)
class Probe:
    predicate: DrivingPredicate
    probe_cost: float
    online_cost: float

    def __post_init__(self):
        if not (0 <= self.probe_cost < inf and 0 <= self.online_cost < inf):
            raise ValueError("Invalid predicate cost")


def _groups(worlds: Sequence[DecisionWorld], predicates: Sequence[DrivingPredicate] = ()):
    groups = defaultdict(list)
    for world in worlds:
        values = tuple(p.evaluate(world.scene, world.history) for p in predicates)
        groups[world.interface, values].append(world)
    return groups.values()


class ConflictGraphDiscoverer:
    """Cost-aware greedy weighted edge coverage, audited against a fixed loss bank."""

    def __init__(self, worlds: Sequence[DecisionWorld], validation_bank: Sequence[DecisionWorld],
                 *, epsilon: float = 0.):
        self.worlds = tuple(worlds)
        self._bank = tuple(validation_bank)
        if not self.worlds or not self._bank:
            raise ValueError("Discovery and validation both require worlds")
        sets = tuple(w.acceptable(epsilon) for w in self.worlds)
        cells = defaultdict(list)
        for i, world in enumerate(self.worlds):
            cells[world.interface].append(i)
        self.edges = MappingProxyType({
            (i, j): self.worlds[i].weight * self.worlds[j].weight
            for indices in cells.values() for i, j in combinations(indices, 2)
            if sets[i].isdisjoint(sets[j])
        })

    def separated(self, predicate: DrivingPredicate) -> frozenset[tuple[int, int]]:
        values = tuple(predicate.evaluate(w.scene, w.history) for w in self.worlds)
        return frozenset((i, j) for i, j in self.edges if values[i] != values[j])

    def coverage(self, predicates: Sequence[DrivingPredicate]) -> float:
        edges = set().union(*(self.separated(p) for p in predicates))
        return fsum(self.edges[e] for e in edges)

    def information_gain(self, predicate: DrivingPredicate,
                         selected: Sequence[DrivingPredicate] = ()) -> float:
        """Compare true worst-cell regret before and after refinement on the same bank."""
        before = max(map(rho_drive, _groups(self._bank, selected)))
        after = max(map(rho_drive, _groups(self._bank, (*selected, predicate))))
        if before == after:  # Includes two unresolved infinite regrets.
            return 0.
        return before - after

    def cell_information_gain(self, predicate: DrivingPredicate,
                              selected: Sequence[DrivingPredicate] = ()) -> float:
        """Maximum per-cell regret reduction on the frozen validation bank.

        Rejects purely descriptive predicates (zero regret reduction on every cell)
        while preserving multi-mechanism predicates that resolve non-dominant cells.
        """
        best = 0.
        for cell in _groups(self._bank, selected):
            before = rho_drive(cell)
            after = max(map(rho_drive, _groups(cell, (predicate,))))
            if before == after:
                continue
            drop = inf if before == inf and isfinite(after) else before - after
            if drop > best:
                best = drop
        return best

    def discover(self, probes: Sequence[Probe], *, budget: float,
                 online_weight: float = 1.) -> tuple[DrivingPredicate, ...]:
        if not (0 <= budget < inf and 0 <= online_weight < inf):
            raise ValueError("Invalid discovery budget or conversion rate")
        remaining = [(p.predicate, self.separated(p.predicate),
                      p.probe_cost + online_weight * p.online_cost) for p in probes]
        selected = []
        covered = set()
        while remaining:
            best = None
            ratio = 0.
            for predicate, edges, cost in remaining:
                gain = self.cell_information_gain(predicate, selected)
                marginal = fsum(self.edges[e] for e in edges - covered)
                if cost <= budget and gain > 0 and marginal / (cost + 1e-12) > ratio:
                    best = predicate, edges, cost
                    ratio = marginal / (cost + 1e-12)
            if best is None:
                break
            predicate, edges, cost = best
            selected.append(predicate)
            covered.update(edges)
            budget -= cost
            remaining.remove(best)
        return tuple(selected)
