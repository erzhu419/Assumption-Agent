"""Predict which experiment procedure will identify the next anonymous scope.

A public transcript induces a set of possible comparisons. A tied completion
is uninformative. A weak comparison may guide acquisition but is never a
certificate that the alternative would have succeeded.
"""
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

from .identification import INITIAL, NEUTRAL, compatible, forecast, planner, scopes
from .types import canonical_sha256


@lru_cache(maxsize=16)
def profile(method):
    if method.policy != "joint":
        raise ValueError("expected a joint planner")
    tree = planner("joint", method.scope_weights or NEUTRAL)
    paths = []
    for world in INITIAL:
        live = INITIAL
        tape = []
        for left in range(5, 0, -1):
            action = tree.choose(live, left).action
            if action is None:
                break
            outcome = forecast(world, action)
            tape.append((action, outcome))
            live = compatible(live, action, outcome)
        paths.append((tuple(tape), len(scopes(live)) == 1))
    return tuple(paths)


@dataclass(frozen=True)
class Return:
    choice: int
    identified: bool
    compatible_count: int
    advantages: tuple[int, ...]  # completion of alternative 1 minus incumbent 0
    proof: str

    @property
    def support(self):
        signs = set(self.advantages) - {0}
        return int(1 in signs) if len(signs) == 1 else None


def credit(methods, choice, tape):
    """Require an exact completed path. No scores or truth labels as inputs."""
    if choice not in (0, 1) or not tape or len(tape) > 5:
        raise ValueError("bad procedure or length")
    plans = [profile(m) for m in methods]
    live = INITIAL
    for action, value in tape:
        if type(action) is not int or not 1 <= action <= 10 or type(value) is not int:
            raise ValueError("malformed observation")
        live = compatible(live, action, value)
    if not live or any(plans[choice][i][0] != tape for i in live):
        raise ValueError("inconsistent, truncated or off-policy transcript")
    differences = {int(plans[1][i][1])-int(plans[0][i][1]) for i in live}
    return Return(choice, len(scopes(live)) == 1, len(live), tuple(sorted(differences)),
                  canonical_sha256([[m.digest for m in methods], choice, tape]))


def read_tape(trace, bank, method):
    cap, lights, masks = trace["instrument"]
    if (tuple(trace["bank"]) != tuple(bank) or trace["method"] != method.digest
            or (cap, lights, tuple(masks)) != (6, True, tuple(range(8)))):
        raise ValueError("different source bank, policy or instrument")
    outputs = trace["body_predictions"]
    if len(set(outputs)) != 2 or len(outputs) != 2:
        raise ValueError("indistinguishable programs")
    tape = []
    for e in trace["physical"]:
        a = e["action"]
        v = outputs.index(canonical_sha256(e["invoice"])) if a < 8 else e["observed"]
        if v != e["value"]:
            raise ValueError("public measurement mismatch")
        tape.append((a, v))
    return tuple(tape)


def estimate(signals):
    """Exact mixture of stationary and first-order binary predictors.

    Give each model equal prior mass. Each context has Jeffreys half counts.
    Signals describe relative opportunity, not hidden grades or domain labels.
    """
    evidence = [Fraction(1), Fraction(1)]
    counts = [[1, 1] for _ in range(4)]
    last = 2
    for s in signals:
        for k, context in enumerate((0, 1+last)):
            row = counts[context]
            evidence[k] *= Fraction(row[s], sum(row))
            row[s] += 2
        last = s
    p = [Fraction(counts[i][1], sum(counts[i])) for i in (0, 1+last)]
    w = evidence[1]/sum(evidence)
    return (1-w)*p[0]+w*p[1], w


@dataclass
class Selector:
    methods: tuple
    bank: tuple
    mode: str = "mixture"
    history: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.methods) != 2 or self.methods[0] == self.methods[1]:
            raise ValueError("a frozen pair is required")
        if self.mode not in ("mixture", "tested", "tested_strict", "strict", "last", "switch", "incumbent", "alternate"):
            raise ValueError("unknown selector")

    def predict(self):
        votes = [v.support for v in self.history.values() if v.support is not None and
                 (self.mode not in ("strict", "tested_strict") or 0 not in v.advantages)]
        p, w = estimate(votes)
        choice = int(p > Fraction(1, 2))
        if self.mode == "last":
            choice = votes[-1] if votes else 0
        if self.mode == "switch":
            choice = sum(not v.identified for v in self.history.values()) % 2
        if self.mode in ("incumbent", "alternate"):
            choice = int(self.mode == "alternate")
        return dict(choice=choice, method=self.methods[choice].digest,
                    signals=len(votes), p_alternative=float(p), transition_weight=float(w))

    def observe(self, ref, trace):
        if ref in self.history:
            raise ValueError("duplicate study")
        choice = self.predict()["choice"]
        tape = read_tape(trace, self.bank, self.methods[choice])
        result = credit(self.methods, choice, tape)
        if self.mode.startswith("tested") and not result.identified and len(tape) < 5:
            if "skipped_method_test" in trace:
                state = INITIAL
                for a,v in tape:
                    state = compatible(state,a,v)
                if ("method_question" in trace or trace["steps"] != len(tape)
                        or informative(self.methods,state,5-len(tape),self.mode == "tested_strict")):
                    raise ValueError("unsupported early stop")
            else:
                result = revise(self.methods, choice, trace, tape)
        elif "method_question" in trace:
            raise ValueError("unexpected child evidence")
        self.history[ref] = result
        return result


@lru_cache(maxsize=8)
def contrast(methods):
    """Distinguish the two possible procedural outcomes, not all domain rules."""
    from .identification import Planner
    a, b = (profile(m) for m in methods)
    return Planner(question=tuple(int(y)-int(x) for (_, x), (_, y) in zip(a,b,strict=True)))


def contrast_return(methods, choice, prefix, extra):
    """Reconstruct from raw receipts, requiring the same measurements and budget."""
    prior = credit(methods, choice, prefix)
    if prior.identified:
        raise ValueError("no child experiment on an identified parent")
    plan = contrast(methods)
    state = INITIAL
    for a,v in prefix:
        state = compatible(state,a,v)
    left = 5-len(prefix)
    for a,v in extra:
        if left <= 0 or plan.choose(state,left).action != a:
            raise ValueError("unexpected method experiment")
        state = compatible(state,a,v)
        if not state:
            raise ValueError("no consistent joint explanation")
        left -= 1
    if plan.choose(state,left).action is not None:
        raise ValueError("unfinished method experiment")
    answers = tuple(sorted({plan.question[i] for i in state}))
    return Return(choice, False, len(state), answers, canonical_sha256([prior.proof,extra]))


def revise(methods, choice, trace, prefix):
    extra = trace["method_question"]
    if tuple(extra["pair"]) != tuple(m.digest for m in methods):
        raise ValueError("method question belongs to a different pair")
    more = read_tape(dict(trace, physical=extra["physical"]), trace["bank"], methods[choice])
    got = contrast_return(methods, choice, prefix, more)
    if (list(got.advantages) != extra["answers"]
            or trace["steps"] != len(prefix)+len(more)):
        raise ValueError("unsupported method conclusion")
    return got


@lru_cache(maxsize=512)
def informative(methods, state, left, strict):
    """Could the experiment change the credit signal actually consumed?

    No scene labels. A positive result licenses a test, never a proposition.
    """
    plan = contrast(methods)
    def vote(s):
        values = {plan.question[i] for i in s}
        if strict and 0 in values:
            return None
        signs = values - {0}
        return int(1 in signs) if len(signs)==1 else None

    def changes(s, n, prior):
        a = plan.choose(s,n).action
        if a is None:
            return vote(s) != prior
        for value in range(3 if a>=8 else 2):
            child = compatible(s,a,value)
            if child and changes(child, n-1, prior):
                return True
        return False
    return changes(state, left, vote(state))
