"""Exact whole-dispatch risks on the original elementary trial interface."""
from dataclasses import dataclass
from fractions import Fraction

from .service_research import Return, schedule, support


@dataclass(frozen=True)
class Risk:
    pre: Fraction
    post: Fraction | None  # Failed confirmations are never eligible.

    @property
    def release_pre(self):
        return self.post is not None and self.pre == 0

    @property
    def release_post(self):
        return self.post == 0


def score(pair, row: Return) -> Risk:
    """Use the same uniform cell x law prior for every acquisition policy.

    A deterministic adaptive tape restricts cells by the recorded trial bits.
    Keep multiplicities, including when two distinct laws agree on a cell.
    Conditioning on a pass can only veto or admit the original assignment.
    """
    if (len(pair) != 2 or any(len(m.rules) != 1 for m in pair)
            or pair[0].rules == pair[1].rules):
        raise ValueError("expected two distinct frozen laws")
    rules = tuple(m.rules[0] for m in pair)
    # This also validates the assignment, binary receipt, slot and trial cap.
    if not row.surviving(rules):
        raise ValueError("confirmation outside both laws")
    cases = support(row.tape)
    forecasts = [schedule(rule[c]) for c in cases for rule in rules]
    correct = forecasts.count(tuple(row.assignment))
    pre = Fraction(len(forecasts) - correct, len(forecasts))
    if not row.passed:
        return Risk(pre, None)
    k = row.slot - 1
    matching = sum(f[k] == row.assignment[k] for f in forecasts)
    # Every whole-dispatch match also matches the checked slot.
    return Risk(pre, Fraction(matching - correct, matching))
