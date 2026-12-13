"""Optional two-stage review for archived evidence with missing receipts.

One record for fitting is (prefix, local, external, verdict). Both possible
reviews must come from a source-only training schedule. Application has only
a callback for the chosen review. The learner never receives case identifiers.
"""
from dataclasses import dataclass
from itertools import product

SIGNS = (None, -1, 0, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
ROUTES = ('local', 'external')
RULES = ('parent', 'strict', 'vote')


def _pair(raw):
    w = tuple(raw)
    if len(w) != 2 or any(x is not None and (type(x) is not int or x not in SIGNS)
                         for x in w):
        raise ValueError('need exactly two signed or missing receipts')
    return w


def _answers(prefix, reply):
    signs = prefix + reply
    prior = -1 if sum(x or 0 for x in prefix) < 0 else 1
    strict = -1 if 1 not in signs and -1 in prefix and -1 in reply else 1
    vote = -1 if sum(x or 0 for x in signs) < 0 else 1
    return prior, strict, vote


@dataclass(frozen=True)
class ReturnRule:
    wins: int
    size: int
    before: int
    after: tuple = ()

    def choose(self, pair):
        return self.after[PAIRS.index(pair)] if self.after else self.before


def _learn_return(prefix, samples, split):
    if split:
        groups = {pair: [] for pair in PAIRS}
        for pair, verdict in samples:
            groups[pair].append((pair, verdict))
        leaves = [_learn_return(prefix, group, False) for group in groups.values()]
        return ReturnRule(sum(x.wins for x in leaves), len(samples), 0,
                          tuple(x.before for x in leaves))
    scores = [0, 0, 0]
    for reply, verdict in samples:
        for i, answer in enumerate(_answers(prefix, reply)):
            scores[i] += answer == verdict
    return ReturnRule(max(scores), len(samples), scores.index(max(scores)))


@dataclass(frozen=True)
class Decision:
    route: str
    rule: str
    parent: int
    answer: int


@dataclass(frozen=True)
class Challenge:
    branches: tuple
    wins: int

    def execute(self, first, ask, *, block=False):
        prefix = _pair(first)
        route, child = self.branches[PAIRS.index(prefix)]
        reply = _pair(ask(route))
        labels = _answers(prefix, reply)
        k = 0 if block else child.choose(reply)
        return Decision(route, RULES[k], labels[0], labels[k])


def fit_challenges(records, *, response):
    """Fit local, external, shared direction and prefix-dependent alternatives."""
    groups = {p: ([], []) for p in PAIRS}
    for first, local, external, y in records:
        if type(y) is not int or y not in (-1, 0, 1):
            raise ValueError('a recorded verdict is required')
        group = groups[_pair(first)]
        group[0].append((_pair(local), y))
        group[1].append((_pair(external), y))
    pairs = [tuple(_learn_return(p, row, response) for row in group)
             for p, group in groups.items()]
    total = [sum(pair[j].wins for pair in pairs) for j in range(2)]
    shared = int(total[1] > total[0])

    def compile_rule(indices):
        branches = tuple((ROUTES[j], pair[j]) for j, pair in zip(indices, pairs))
        return Challenge(branches, sum(child.wins for _, child in branches))

    fixed = {route: compile_rule([j] * len(pairs)) for j, route in enumerate(ROUTES)}
    active = compile_rule([int(b.wins > a.wins) if a.size else shared for a, b in pairs])
    return dict(**fixed, shared=fixed[ROUTES[shared]], active=active)
