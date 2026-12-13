"""Small exact experiment design over public program scopes and anonymous controls.

A world is (program guard, permutation). The same permutation applies to every
measurement. Priors rank experiments but never remove a compatible explanation.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

from .scope_challenge import positive_scopes

RULES = positive_scopes()
WIRES = tuple(permutations(range(3)))
WORLDS = tuple((rule, wire) for rule in RULES for wire in WIRES)
INITIAL = tuple(range(len(WORLDS)))
ACTIONS = tuple(range(1, 11))  # 1..7 physical settings, 8..10 lamp ports
NEUTRAL = (1,) * len(RULES)


def logical(mask, wire):
    return sum(1 << field for i, field in enumerate(wire) if mask & (1 << i))


def forecast(world, action):
    rule, wire = WORLDS[world]
    return wire[action - 8] if action >= 8 else (rule >> logical(action, wire)) & 1


TABLE = {a: tuple(forecast(w, a) for w in INITIAL) for a in ACTIONS}


def compatible(state, action, value):
    column = TABLE[action]
    return tuple(w for w in state if column[w] == value)


def scopes(state):
    return frozenset(WORLDS[w][0] for w in state)


def settings(state, action):
    return {logical(action, WORLDS[w][1]) for w in state}


@dataclass(frozen=True)
class Choice:
    identified_mass: int
    weighted_cost: int
    action: int | None


class Planner:
    """Finite Bellman recursion. The caller reserves the last read for confirmation."""
    def __init__(self, mode="joint", weights=NEUTRAL, available=tuple(range(8)), lamps=True, *, question=None):
        if mode not in ("bound", "joint", "ideal"):
            raise ValueError("invalid protocol")
        if len(weights) != len(RULES) or any(type(w) is not int or w < 1 for w in weights):
            raise ValueError("positive integer mass required for every scope")
        if question is not None and len(question) != len(WORLDS):
            raise ValueError("one prediction required per world")
        self.question = tuple(r for r,_ in WORLDS) if question is None else tuple(question)
        self.mode = mode
        self.available = frozenset(available)
        self.lamps = lamps
        self.weights = tuple(weights[RULES.index(rule)] for rule, _ in WORLDS)
        self.initial = INITIAL[::6] if mode == "ideal" else INITIAL
        self.choose = lru_cache(maxsize=None)(self._choose)

    def _choose(self, state, left):
        if not state or left < 0:
            raise ValueError("invalid posterior or budget")
        mass = sum(self.weights[w] for w in state)
        if all(self.question[w] == self.question[state[0]] for w in state):
            return Choice(mass, 0, None)
        best = Choice(0, 0, None)
        if not left:
            return best
        for action in ACTIONS:
            column = TABLE[action]
            outcomes = sorted({column[w] for w in state})
            if len(outcomes) < 2:
                continue
            if action >= 8:
                if not self.lamps:
                    continue
            else:
                masks = settings(state, action)
                if not masks <= self.available or (self.mode == "bound" and len(masks) != 1):
                    continue
            children = [self.choose(compatible(state, action, y), left-1) for y in outcomes]
            gain = sum(c.identified_mass for c in children)
            # One post-freeze check is mandatory in every solved leaf.
            cost = mass + sum(c.weighted_cost for c in children)
            if (gain, -cost) > (best.identified_mass, -best.weighted_cost):
                best = Choice(gain, cost, action)
        return best


@lru_cache(maxsize=16)
def planner(mode="joint", weights=NEUTRAL, available=tuple(range(8)), lamps=True):
    return Planner(mode, weights, available, lamps)


def certify(plan, left=5):
    """Audit each leaf by intersecting observations from scratch."""
    counts = {str(rule): 0 for rule in RULES}
    budget, score, cost = left, 0, 0
    for truth in plan.initial:
        state = plan.initial
        transcript = []
        while len(transcript) < budget:
            action = plan.choose(state, budget - len(transcript)).action
            if action is None:
                break
            if action < 8:
                assert settings(state, action) <= plan.available
                assert plan.mode != "bound" or len(settings(state, action)) == 1
            value = forecast(truth, action)
            transcript.append((action, value))
            state = compatible(state, action, value)
        retained = tuple(w for w in plan.initial if all(forecast(w, a) == v for a, v in transcript))
        assert state == retained and truth in state
        if len(scopes(state)) == 1:
            counts[str(WORLDS[truth][0])] += 1
            score += plan.weights[truth]
        cost += len(transcript) * plan.weights[truth]
    initial = plan.choose(plan.initial, budget)
    assert (score, cost) == (initial.identified_mass, initial.weighted_cost)
    return dict(mode=plan.mode, first=initial.action, worlds=len(plan.initial), identified=sum(counts.values()),
                by_rule=counts, weighted_probes=cost, states=plan.choose.cache_info().currsize)


def posterior_weights(sources, completed_only=False):
    """One unit per study, shared over compatible rules and their relabelings.

    This is a single fractional count under a uniform base measure. It makes
    no missing-at-random assumption about the studies that failed to finish.
    """
    from fractions import Fraction
    from math import lcm
    counts = dict.fromkeys(RULES, Fraction(1))
    for source in sources:
        if completed_only and source["status"] != "admitted":
            continue
        rules = source["surviving"]
        if not rules or not set(rules) <= set(RULES):
            raise ValueError("no valid supporting scope")
        for rule in rules:
            for wire in WIRES:
                renamed = sum(((rule >> logical(m, wire)) & 1) << m for m in range(8))
                counts[renamed] += Fraction(1, len(rules) * len(WIRES))
    scale = lcm(*(v.denominator for v in counts.values()))
    return tuple(int(v * scale) for v in counts.values())
