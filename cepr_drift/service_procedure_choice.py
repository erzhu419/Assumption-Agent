"""Learn a bounded program for choosing a complete experiment from paired receipts.

The learner sees only pre-intervention state bits and counts of certified drafts.
A source is removable independently of its successors. Policies are snapshots.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
from typing import NamedTuple


class Return(NamedTuple):
    state: str
    certificates: tuple[int, ...]
    multiplicity: int = 1


@dataclass(frozen=True)
class Decision:
    action: str
    field: int | None = None
    no: "Decision | None" = None
    yes: "Decision | None" = None

    def choose(self, bits):
        node = self
        while node.field is not None:
            node = node.yes if bits[node.field] == '1' else node.no
        return node.action


def _validate(bits, width):
    if not isinstance(bits, str) or len(bits) != width or set(bits) - set("01"):
        raise ValueError("incomplete observable state")


@dataclass(frozen=True)
class Policy:
    sources: tuple[str, ...]
    width: int
    tree: Decision
    total: int

    def select(self, bits):
        _validate(bits, self.width)
        return self.tree.choose(bits)


class ResearchReturns:
    def __init__(self, actions, width, horizon=5):
        self.actions = tuple(actions)
        if not self.actions or len(set(self.actions)) != len(self.actions):
            raise ValueError("missing or duplicate actions")
        if type(width) is not int or width <= 0 or type(horizon) is not int or horizon <= 0:
            raise ValueError("invalid observation shape")
        self.width, self.horizon = width, horizon
        self._sources = {}

    def add(self, source, pairs):
        if not isinstance(source, str) or not source or source in self._sources:
            raise ValueError("missing or duplicate source")
        totals = {}
        for state, values, n in pairs:
            _validate(state, self.width)
            if (type(n) is not int or n <= 0 or len(values) != len(self.actions)
                    or any(type(x) is not int or not 0 <= x <= self.horizon for x in values)):
                raise ValueError("incomplete or invalid paired return")
            v = totals.setdefault(state, [0] * len(values))
            for j, count in enumerate(values):
                v[j] += count * n
        if not totals:
            raise ValueError("no paired returns")
        self._sources[source] = totals

    def withdraw(self, source):
        del self._sources[source]

    def fit(self, depth=2):
        if type(depth) is not int or not 0 <= depth <= self.width:
            raise ValueError("invalid depth")
        keep = tuple(self._sources)
        states = sorted(set(chain.from_iterable(self._sources.values())))
        rewards = {s: tuple(sum(t[s][j] for t in self._sources.values() if s in t)
                            for j in range(len(self.actions))) for s in states}

        @lru_cache(None)
        def best(subset, remaining):
            scores = [sum(rewards[s][j] for s in subset) for j in range(len(self.actions))]
            value = max(scores)
            fallback = self.actions[scores.index(value)]
            result = value, 0, Decision(fallback)
            if remaining and len(subset) > 1:
                for field in range(self.width):
                    left, right = (tuple(s for s in subset if s[field] == bit) for bit in '01')
                    if not left or not right:
                        continue
                    x, m, no = best(left, remaining - 1)
                    y, n, yes = best(right, remaining - 1)
                    if (x + y, -(m+n+1)) > (result[0], -result[1]):
                        result = x + y, m+n+1, Decision(fallback, field, no, yes)
            return result

        value, _, tree = best(tuple(states), depth)
        best.cache_clear()
        return Policy(keep, self.width, tree, value)
