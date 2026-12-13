"""Matched active and nonadaptive designs over finite, public predictions."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import log2

from .identification import Choice
from .inquiry import QuestionSession, Unresolved
from .service_research import INITIAL, SIGNALS, observe, schedule, support
from .suites.service_preview import Dispatch
from .types import canonical_sha256


@dataclass(frozen=True)
class Method:
    name: str
    rules: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if (self.name not in ("static", "staged", "greedy", "joint") or
                not self.rules or len(set(self.rules)) != len(self.rules) or
                any(len(r) != len(INITIAL) or any(v not in range(5) for v in r)
                    for r in self.rules)):
            raise ValueError("invalid method")

    @property
    def digest(self):
        return canonical_sha256([self.name, self.rules])


def mask(s):
    return sum(1 << c for c in s)


def split(state, i):
    return tuple(tuple(c for c in state if SIGNALS[i][c] == v) for v in (0,1))


def entropy(votes):
    n = sum(votes.values())
    return sum(v*log2(n/v) for v in sorted(votes.values()))


class Design:
    """Exact adaptive design. All rules and cells have equal positive mass.

    Maximize full identification, then correct plurality mass, then minimize
    reads. No access to the sampling split or its frequencies.
    """
    def __init__(self, method):
        self.method = method
        self.choose = lru_cache(None)(self._solve)
        self.count = lru_cache(None)(self._count)
        self.static = self.panel(5) if method.name == "static" else None

    def _count(self, state):
        return Counter(r[c] for r in self.method.rules for c in state)

    def outcomes(self, state):
        return sorted(self.count(state))

    def fallback(self, state):
        return max(range(5), key=lambda x: self.count(state)[x])

    def _solve(self, state, left):
        votes = self.count(state)
        best = Choice(len(state) if len(votes) == 1 else 0, 0, None)
        forced = max(votes.values())
        if len(votes) == 1 or not left:
            return best, forced
        for i in range(len(SIGNALS)):
            groups = split(state, i)
            if not all(groups):
                continue
            children = [self.choose(g, left-1) for g in groups]
            gain = sum(p.identified_mass for p, _ in children)
            correct = sum(n for _, n in children)
            cost = len(state) + sum(p.weighted_cost for p, _ in children)
            if (gain, correct, -cost) > (best.identified_mass, forced, -best.weighted_cost):
                best, forced = Choice(gain, cost, i), correct
        return best, forced

    def panel(self, size):
        best = None
        for chosen in combinations(range(len(SIGNALS)), size):
            groups = defaultdict(list)
            for c in INITIAL:
                groups[tuple(SIGNALS[i][c] for i in chosen)].append(c)
            identified = sum(len(g) for g in groups.values() if len(self.count(tuple(g))) == 1)
            correct = sum(max(self.count(tuple(g)).values()) for g in groups.values())
            if best is None or (identified,correct) > best[:2]:
                best = (identified,correct,chosen)
        return best

    def action(self, state, left, tape):
        if not left or len(self.count(state)) == 1:
            return None
        if self.static:
            # Prechosen set, early stopping allowed.
            return self.static[2][len(tape)]
        if self.method.name == "joint":
            return self.choose(state, left)[0].action
        options = [(i, split(state,i)) for i in range(len(SIGNALS))]
        options = [(i,g) for i,g in options if all(g)]
        if not options:
            return None
        if self.method.name == "staged":
            # First identify L. Then bisect the remaining distinct forecasts.
            lhs = [(i,g) for i,g in options if i<4]
            if lhs:
                return min(lhs, key=lambda x: max(map(len,x[1])))[0]
            return min(options, key=lambda x: (
                sum(len(self.count(g)) for g in x[1]),
                max(len(self.count(g)) for g in x[1]), max(map(len,x[1]))))[0]
        return min(options, key=lambda x:
                   round(sum(entropy(self.count(g)) for g in x[1]),12))[0]


@lru_cache(maxsize=32)
def design(method):
    return Design(method)


class ServiceInquiry(QuestionSession):
    """An answer to a probe updates the live parent state before the next choice."""
    def __init__(self, desk, method, flat=False):
        super().__init__(canonical_sha256([desk.bank, desk.prior, method.digest]), flat=flat)
        self.desk, self.plan = desk, design(method)
        self._ask("service", "Which executable covers each regular slot?")

    def run(self):
        tape, trace, previous = [], [], None
        state = INITIAL
        while self.desk.remaining:
            a = self.plan.action(state, self.desk.remaining, tape)
            if a is None:
                break
            leaf, posterior = f"trial{len(tape)}", f"posterior{len(tape)}"
            self._ask(posterior, "Which duration worlds remain possible?",
                      depends_on=[previous] if previous else [])
            self._require("service", [posterior])
            self._ask(leaf, "Does this trial accept the revised program?",
                      required_measurements=("action",))
            self._require(posterior, ([previous] if previous else [])+[leaf])
            children = split(state,a)
            forecasts = [self.plan.outcomes(sub) for sub in children]
            event = dict(action=a, before=mask(state), branches=list(map(mask,children)),
                         possible=forecasts)
            trace.append(event)
            y = observe(self.desk,a)
            self._observe(leaf, {"action":a}, y)
            self._answer(leaf,y,"leaf",event)
            value = self._read(leaf)
            tape.append((a,value))
            code = mask(children[value])
            if not code:
                raise Unresolved("trial_outside_model")
            self._answer(posterior,code,"mid",dict(observed=value))
            bits = self._read(posterior)
            state = tuple(c for c in INITIAL if bits & (1<<c))
            previous = posterior
        if state != support(tape):
            raise Unresolved("posterior_mismatch")
        duration = self.plan.fallback(state)
        possible = self.plan.outcomes(state)
        self._answer("service", duration, "root", dict(feasible=possible))
        draft = Dispatch(self.desk.bank, schedule(self._read("service")))
        return draft, tuple(tape), dict(trace=trace, feasible=possible, identified=len(possible)==1,
                                       work=sum(x['before'].bit_count() for x in trace))

    def invalidate(self, key):
        if self.flat or key not in self.forest.nodes:
            raise ValueError("expected a versioned premise")
        self.forest = self.forest.without_node_version(key, 1)
        return self._read("service")
