"""Optional two-source refinement of an accepted one-split research policy.

A proposal is scored out of its source.  A terminal replacement must also
improve on the actual incumbent in its branch, separately in both sources.
The scores stored in a source are totals, never per-row rates.
"""
from dataclasses import dataclass
from fractions import Fraction

from .service_procedure_choice import Decision, Policy
from .service_source_review import CertificateBank, review


@dataclass(frozen=True)
class Challenge:
    field: int
    gains: tuple[int, int]
    counts: tuple[int, int]
    eligible: bool

    def rank(self):
        first, second = self.gains
        n0, n1 = self.counts
        worst = min(Fraction(first, n1), Fraction(second, n0))
        return worst, first + second, -self.field


@dataclass(frozen=True)
class BranchReturn:
    incumbent: int
    challenges: tuple
    selected: int | None
    findings: tuple
    result: Decision


def _sum(rows, width):
    return tuple(sum(row[2][a] for row in rows) for a in range(width))


def _proposal(values, default):
    peak = max(values)
    return default if values[default] == peak else values.index(peak)


def _accepted(views, parent, width):
    # Review all alternatives against the retained action in this region.
    checks = tuple(review(j, parent, views, reopen=False) for j in range(width))
    allowed = [c.proposal for c in checks if c.selected == c.proposal]
    chosen = max(allowed, key=lambda j: sum(v[j] for _, v in views if v is not None))
    return chosen, checks


def _branch(tables, root, side, parent, width, forced):
    region = [[row for row in table if int(row[0][root]) == side] for table in tables]
    counts = tuple(sum(x[1] for x in rows) for rows in region)
    stay = Decision(parent)
    if not all(counts) or forced == -1:
        return BranchReturn(parent, (), None, (), stay)
    totals = [_sum(rows, width) for rows in region]
    bases = [v.index(max(v)) for v in totals]
    fields = [forced] if forced is not None else range(len(region[0][0][0]))
    trials, children = [], {}
    for field in fields:
        if field == root:
            continue
        by_side = []
        gains = [0, 0]
        for bit in '01':
            groups = [[r for r in rows if r[0][field] == bit] for rows in region]
            if not any(groups):
                break
            scores = [_sum(rows, width) for rows in groups]
            by_side.append([v if rows else None for rows, v in zip(groups, scores)])
            for i in range(2):
                choice = _proposal(scores[i], bases[i])
                other = scores[1-i]
                gains[i] += other[choice] - other[bases[i]]
        if len(by_side) != 2:
            continue
        children[field] = by_side
        trials.append(Challenge(field, tuple(gains), counts, min(gains) >= 0 and max(gains) > 0))
    eligible = [trial for trial in trials if trial.eligible or forced is not None]
    if not eligible:
        return BranchReturn(parent, tuple(trials), None, (), stay)
    winner = max(eligible, key=Challenge.rank)
    results = [_accepted(tuple(enumerate(scores)), parent, width)
               for scores in children[winner.field]]
    (lo, _), (hi, _) = results
    tree = stay if lo == hi == parent else Decision(parent, winner.field, Decision(lo), Decision(hi))
    return BranchReturn(parent, tuple(trials), winner.field,
                        tuple(checks for _, checks in results), tree)


def refine(sources, actions, width, root, incumbents, *, fields=None, blocked=False):
    """Return (policy, two child reports) using only source totals.

    Actions are indexed from 0. Each source consists of (bits, count, totals)
    records. With one source remaining the stale split is discarded. The
    optional fields pin the proposed split for a matched ablation (-1 stops).
    Blocking a return preserves the work but withholds both child actions.
    """
    if not 1 <= len(sources) <= 2:
        raise ValueError("need one or two distinct source names")
    if type(actions) is not int or actions < 2:
        raise ValueError("need at least two indexed actions")
    bank = CertificateBank(range(actions), width)
    tables = []
    for name in sorted(sources):
        rows = [(s, n, tuple(v)) for s, n, v in sources[name]]
        bank.add_totals(name, rows)
        tables.append(rows)
    if len(tables) < 2:
        return bank.fit(0), ()
    if type(root) is not int or not 0 <= root < width or len(incumbents) != 2:
        raise ValueError("invalid parent split")
    if any(type(x) is not int or not 0 <= x < actions for x in incumbents):
        raise ValueError("invalid incumbent")
    if fields is not None and (len(fields) != 2 or any(
            type(x) is not int or x == root or not -1 <= x < width for x in fields)):
        raise ValueError("invalid pinned split")
    reports = tuple(_branch(tables, root, side, parent, actions,
                            None if fields is None else fields[side])
                    for side, parent in enumerate(incumbents))
    tree = Decision(bank.fit(0).tree.action, root,
                    *(Decision(r.incumbent) if blocked else r.result for r in reports))
    total = sum(scores[tree.choose(s)] for s, scores in bank.pooled().items())
    return Policy(tuple(sorted(sources)), width, tree, total), reports
