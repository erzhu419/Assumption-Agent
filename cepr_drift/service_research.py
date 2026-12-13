"""Offline trial-to-service research. The researcher sees only a metered desk.

A test is binary. The finite model assumes a single prefix of validity for
each queue and exactly one acceptable executable per slot. Relations between
queues are learned from partial, post-commitment feedback.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

from .suites.service_preview import Dispatch, SLOTS, TRIALS
from .types import canonical_sha256

CELLS = tuple(product(range(5), repeat=2))
INITIAL = tuple(range(len(CELLS)))
SIGNALS = tuple(tuple(int(t <= cell[int(lane == 'right')]) for cell in CELLS)
                for lane, t in TRIALS)


def expressions():
    """Uniform over distinct functions, never over the number of syntax aliases."""
    groups = defaultdict(list)

    def add(name, op):
        groups[tuple(op(l, r) for l, r in CELLS)].append(name)

    for n in range(5):
        add(str(n), lambda l, r: n)
    for name, op in [('first', lambda l, r: l), ('second', lambda l, r: r),
                     ('meet', min), ('join', max), ('distance', lambda l, r: abs(l-r)),
                     ('clipped_sum', lambda l, r: min(4, l+r))]:
        add(name, op)
    for a, b in product(range(1, 3), repeat=2):
        for offset in (0, a+b-1):
            add(f'({a}L+{b}R+{offset})//{a+b}', lambda l, r: (a*l+b*r+offset)//(a+b))
    return {k: tuple(names) for k, names in sorted(groups.items())}


LANGUAGE = expressions()


def support(tape):
    actions = [a for a, _ in tape]
    if (len(actions) > 5 or len(set(actions)) != len(actions) or
            any(type(a) is not int or a not in range(len(TRIALS))
                or type(y) is not int or y not in (0, 1) for a, y in tape)):
        raise ValueError("malformed public transcript")
    return tuple(c for c in INITIAL if all(SIGNALS[a][c] == y for a, y in tape))


def schedule(duration):
    return tuple(int(t <= duration) for t in SLOTS)


@dataclass(frozen=True)
class Return:
    tape: tuple[tuple[int, int], ...]
    assignment: tuple[int, ...]
    slot: int
    passed: bool

    def surviving(self, rules):
        if (type(self.slot) is not int or self.slot not in SLOTS or type(self.passed) is not bool
                or len(self.assignment) != 4 or any(type(v) is not int or v not in (0, 1)
                                                     for v in self.assignment)):
            raise ValueError("invalid commitment or acknowledgment")
        cases = support(self.tape)
        if not cases:
            raise ValueError("trial falsifies the prefix assumption")
        actual = self.assignment[self.slot-1] ^ int(not self.passed)
        return tuple(r for r in rules if any((r[c] >= self.slot) == actual for c in cases))


def induce(returns, rules=tuple(LANGUAGE)):
    if not returns:
        raise ValueError("no source returns")
    surviving = tuple(rules)
    rejected = {}
    for i, row in enumerate(returns):
        keep = row.surviving(surviving)
        for r in surviving:
            if r not in keep:
                rejected[LANGUAGE[r][0]] = i
        surviving = keep
    # An empty intersection is a research failure, not a license to reset.
    return dict(rules=surviving, names=[LANGUAGE[r] for r in surviving],
                first_refutation=rejected, source=canonical_sha256(
                    [vars(row) for row in returns]))


def observe(desk, a):
    return int(desk.trial(TRIALS[a], desk.bank[1]))


def calibrate(desk):
    """Identify the trial windows as far as possible, then commit by plurality."""
    state, tape = INITIAL, []
    while desk.remaining and len(state) > 1:
        a = min(range(len(TRIALS)), key=lambda i: abs(
            2 * sum(SIGNALS[i][c] for c in state) - len(state)))
        y = observe(desk, a)
        tape.append((a, y))
        state = support(tape)
        if not state:
            raise ValueError("inconsistent trial")
    votes = Counter(r[c] for r in LANGUAGE for c in state)
    duration = max(range(5), key=lambda d: votes[d])
    return Dispatch(desk.bank, schedule(duration)), tuple(tape)
