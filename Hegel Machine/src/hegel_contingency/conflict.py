"""Offline conflict discovery within a single frozen physical group.

The caller supplies predecision observables and freezes the bins and predicate
definitions before discovery. Hidden outcomes belong only in the loss table.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from math import fsum, inf, isfinite
from numbers import Real
from types import MappingProxyType


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True, slots=True)
class _GroupKey:
    bins: tuple[tuple[str, tuple[float, ...], int], ...]
    twin_id: str | None


@dataclass(frozen=True, slots=True)
class FrozenGrouping:
    """Fixed, left-inclusive bins. Keys bind both cut points and bin indices."""
    bin_edges: Mapping[str, Sequence[float]]

    def __post_init__(self):
        if not self.bin_edges or not all(map(_name, self.bin_edges)):
            raise ValueError("named physical dimensions required")
        edges = {}
        for name in sorted(self.bin_edges):
            cuts = tuple(self.bin_edges[name])
            if (not cuts or not all(map(_finite, cuts))
                    or any(a >= b for a, b in zip(cuts, cuts[1:]))):
                raise ValueError("expected strictly increasing finite cuts")
            edges[name] = cuts
        object.__setattr__(self, "bin_edges", MappingProxyType(edges))

    def group_key(self, features: Mapping[str, float], *, twin_id: str | None = None) -> _GroupKey:
        """Give exact-history twins a shared ID to keep their panel separate."""
        if twin_id is not None and not _name(twin_id):
            raise ValueError("invalid twin ID")
        bins = []
        for name, cuts in self.bin_edges.items():
            value = features.get(name)
            if not _finite(value):
                raise ValueError(f"missing or invalid physical feature {name}")
            bins.append((name, cuts, bisect_right(cuts, value)))
        return _GroupKey(tuple(bins), twin_id)


@dataclass(frozen=True, slots=True)
class ConflictWorld:
    """A common-prefix continuation experiment for one world.

    Legacy rows use acceptable_policies for intersection and all recorded
    losses for regret. Omitted policies are physically infeasible there.
    With explicit states, FEASIBLE determines the regret set. Selection also
    requires acceptance. Missing states in a declared bank are UNTESTED.
    A recorded failure may have a finite loss for comparison with the incumbent.
    """
    world_id: str
    root_id: str
    group_key: Hashable
    losses_by_policy: Mapping[str, float]
    acceptable_policies: frozenset[str]
    predicates: Mapping[str, bool]
    policy_states: Mapping[str, str] | None = None

    def __post_init__(self):
        if (not _name(self.world_id) or not _name(self.root_id) or self.group_key is None
                or isinstance(self.group_key, str) and not _name(self.group_key)):
            raise ValueError("world, root and frozen group required")
        hash(self.group_key)
        losses = dict(self.losses_by_policy)
        acceptable = frozenset(self.acceptable_policies)
        predicates = dict(self.predicates)
        if ((not losses and self.policy_states is None)
                or any(not _name(p) or not _finite(v) for p, v in losses.items())
                or isinstance(self.acceptable_policies, str)
                or not acceptable <= losses.keys()):
            raise ValueError("finite losses required for all acceptable policies")
        if any(not _name(p) or type(v) is not bool for p, v in predicates.items()):
            raise ValueError("named Boolean observables required")
        if self.policy_states is not None:
            if not isinstance(self.policy_states, Mapping):
                raise ValueError("expected a policy state mapping")
            states = dict(self.policy_states)
            if any(not _name(p) or s not in ("FEASIBLE", "INFEASIBLE", "UNTESTED")
                   for p, s in states.items()):
                raise ValueError("invalid continuation policy or state")
            if any(s == "FEASIBLE" and p not in losses for p, s in states.items()):
                raise ValueError("finite losses required for all FEASIBLE policies")
            object.__setattr__(self, "policy_states", MappingProxyType(states))
        object.__setattr__(self, "losses_by_policy", MappingProxyType(losses))
        object.__setattr__(self, "acceptable_policies", acceptable)
        object.__setattr__(self, "predicates", MappingProxyType(predicates))

    @property
    def feasible_policies(self) -> frozenset[str]:
        if self.policy_states is None:
            return frozenset(self.losses_by_policy)
        return frozenset(p for p, s in self.policy_states.items() if s == "FEASIBLE")


def _policy_panel(worlds, policy_universe):
    """Freeze the same arm set for conflict, regret and subsequent split scoring."""
    if policy_universe is not None:
        if (not isinstance(policy_universe, (set, frozenset)) or not policy_universe
                or not all(map(_name, policy_universe))):
            raise ValueError("expected a nonempty set of named continuation policies")
        policy_universe = frozenset(policy_universe)
    for w in worlds:
        # A continuation bank explicitly accounts for unrun arms. Its loss
        # table contains only measured feasible actions and may be empty.
        states = getattr(w, "status_by_policy", None)
        if states is None:
            if policy_universe is None:
                yield w
                continue
            states = getattr(w, "policy_states", None)
        losses, acceptable = w.losses_by_policy, w.acceptable_policies
        if states is None:
            # A legacy loss table vouches only for measured arms.
            states = dict.fromkeys(losses, "FEASIBLE")
        bank = policy_universe if policy_universe is not None else frozenset(states)
        # A narrower request must never erase an explicit unknown.
        bank = bank.union(p for p, s in states.items() if s == "UNTESTED")
        yield ConflictWorld(w.world_id, w.root_id, w.group_key,
                            {p: losses[p] for p in bank if p in losses},
                            frozenset(acceptable) & bank, w.predicates,
                            {p: states.get(p, "UNTESTED") for p in bank})


def _group(worlds):
    rows = tuple(sorted(worlds, key=lambda w: w.world_id))
    if not rows or len({w.world_id for w in rows}) != len(rows):
        raise ValueError("expected nonempty group of unique worlds")
    key = rows[0].group_key
    if any(w.group_key != key for w in rows):
        raise ValueError("mixed physical groups")
    if isinstance(key, _GroupKey) and key.twin_id is not None:
        if any(w.predicates != rows[0].predicates for w in rows):
            raise ValueError("an observable split separated identical histories")
    return rows


def _states(world):
    return getattr(world, "policy_states", None)


def _feasible(world):
    return world.feasible_policies if hasattr(world, "feasible_policies") else world.acceptable_policies


def _untested(rows):
    explicit = [s for w in rows if (s := _states(w)) is not None]
    if not explicit:
        return frozenset()
    bank = set().union(*explicit, *(w.losses_by_policy for w in rows))
    if not bank:
        raise ValueError("expected a nonempty continuation policy bank")
    # Once a panel declares evidence states, a legacy row can only vouch
    # for the policies it actually recorded.
    return frozenset(p for p in bank if any(
        p not in w.losses_by_policy if _states(w) is None
        else _states(w).get(p, "UNTESTED") == "UNTESTED" for w in rows))


def _regret(rows):
    candidates = [w.losses_by_policy if _states(w) is None else _feasible(w)
                  for w in rows]
    common = set(candidates[0]).intersection(*candidates[1:])
    if not common:
        return inf
    best = [min(w.losses_by_policy[p] for p in ps) for w, ps in zip(rows, candidates)]
    return min(max(w.losses_by_policy[p] - b for w, b in zip(rows, best))
               for p in common)


def compute_minimax_regret(worlds: Sequence[ConflictWorld]) -> float:
    """Regret on known feasible actions, infinite if none is verified shared."""
    return _regret(_group(worlds))


@dataclass(frozen=True, slots=True)
class JointConflict:
    pairwise_edges: tuple[tuple[str, str], ...]
    joint_intersection: frozenset[str]
    minimax_regret: float
    joint_conflict: bool
    higher_order_only: bool
    witness_world_ids: tuple[str, ...]
    untested_policies: frozenset[str] = frozenset()
    conflict_status: str = "RESOLVED"

    @property
    def unresolved_policies(self) -> frozenset[str]:
        return self.untested_policies


def detect_joint_conflict(worlds: Sequence[ConflictWorld], epsilon: float = 0., *,
                          policy_universe: frozenset[str] | None = None) -> JointConflict:
    """Require complete evidence to witness empty intersection or excess regret.

    In an incomplete bank, intersection and regret describe verified options
    only. Even infinite observed regret cannot establish a conflict there.
    """
    if not _finite(epsilon) or epsilon < 0:
        raise ValueError("expected nonnegative finite tolerance")
    rows = _group(_policy_panel(worlds, policy_universe))
    untested = _untested(rows)
    acceptable = {w.world_id: _feasible(w) & w.acceptable_policies for w in rows}
    common = frozenset.intersection(*acceptable.values())
    regret = _regret(rows)
    if untested:
        return JointConflict((), common, regret, False, False, (),
                             untested, "INCOMPLETE_EVIDENCE")
    edges = tuple((a, b) for a, b in combinations(acceptable, 2)
                  if acceptable[a].isdisjoint(acceptable[b]))
    conflict = not common or regret > epsilon
    return JointConflict(edges, common, regret, conflict,
                         len(rows) >= 3 and not edges and not common,
                         tuple(acceptable) if conflict else (),
                         conflict_status="CONFLICT" if conflict else "RESOLVED")


@dataclass(frozen=True, slots=True)
class PredicateSplit:
    predicate: str
    gain: float
    confirmation_gain: float | None = None

    @property
    def confirmed(self) -> bool | None:
        if self.confirmation_gain is None:
            return None
        return self.gain > 0 and self.confirmation_gain > 0


def _gains(rows, names, weights):
    if weights is None:
        weights = {w.world_id: 1. for w in rows}
    if (set(weights) != {w.world_id for w in rows}
            or any(not _finite(v) or v <= 0 for v in weights.values())):
        raise ValueError("one positive finite weight per world required")
    total = fsum(weights.values())
    incomplete = bool(_untested(rows))
    before = _regret(rows)
    for name in names:
        if any(name not in w.predicates for w in rows):
            raise ValueError(f"incomplete observable {name}")
        if incomplete:
            # An untried shared action may eliminate all apparent split gain.
            yield PredicateSplit(name, 0.)
            continue
        branches = []
        for b in (False, True):
            branch = [w for w in rows if w.predicates[name] == b]
            if branch:
                mass = fsum(weights[w.world_id] for w in branch) / total
                branches.append((mass, _regret(branch)))
        if before == inf:
            # An unresolved infinite regret offers no demonstrated improvement.
            gain = 0. if any(after == inf for _, after in branches) else inf
        else:
            # Subtract first so unchanged branches contribute exactly zero.
            gain = fsum(mass * (before - after) for mass, after in branches)
        yield PredicateSplit(name, gain)


def rank_predicate_splits(
    worlds: Sequence[ConflictWorld],
    weights: Mapping[str, float] | None = None,
    *,
    confirmation: Sequence[ConflictWorld] | None = None,
    confirmation_weights: Mapping[str, float] | None = None,
    top_k: int = 1,
) -> tuple[PredicateSplit, ...]:
    """Rank by discovery gain, then measure only the frozen top k on fresh roots.

    Weights are relative masses keyed by world ID, uniform if omitted.
    Confirmation can establish positive gain but never changes the ranking.
    """
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("expected positive top_k")
    rows = _group(worlds)
    names = set().union(*(w.predicates for w in rows))
    ranked = sorted(_gains(rows, names, weights), key=lambda s: (-s.gain, s.predicate))
    if confirmation is None:
        if confirmation_weights is not None:
            raise ValueError("confirmation weights require confirmation worlds")
    else:
        held = _group(confirmation)
        if (held[0].group_key != rows[0].group_key
                or {w.root_id for w in rows}.intersection(w.root_id for w in held)
                or {w.world_id for w in rows}.intersection(w.world_id for w in held)):
            raise ValueError("confirmation requires the same group and disjoint worlds and roots")
        selected = (s.predicate for s in ranked[:top_k])
        for i, check in enumerate(_gains(held, selected, confirmation_weights)):
            ranked[i] = replace(ranked[i], confirmation_gain=check.gain)
    return tuple(ranked)
