"""Reconsider a proposed method using source-specific, predecision returns.

A confirmed hit is counted only if its prior study gives an unambiguous
certificate. Missing overlap never becomes negative support. The source table
contains sums rather than reconstructed or imputed episode-level outcomes.
"""
from dataclasses import dataclass
from .service_procedure_choice import ResearchReturns, _validate


class CertificateBank(ResearchReturns):
    def add_totals(self, name, records):
        """Accept real marginal sums while preserving the original tree solver."""
        if not isinstance(name, str) or not name or name in self._sources:
            raise ValueError("missing or duplicate source")
        block = {}
        for state, n, totals in records:
            _validate(state, self.width)
            if (state in block or type(n) is not int or n <= 0
                    or len(totals) != len(self.actions)
                    or any(type(v) is not int or not 0 <= v <= n*self.horizon for v in totals)):
                raise ValueError("invalid state total")
            block[state] = tuple(totals)
        if not block:
            raise ValueError("empty source")
        self._sources[name] = block

    def paired(self, state):
        _validate(state, self.width)
        return tuple((name, tuple(rows[state]) if state in rows else None)
                     for name, rows in self._sources.items())

    def pooled(self):
        return {s: tuple(sum(v[i] for _, v in self.paired(s) if v is not None)
                         for i in range(len(self.actions)))
                for s in sorted({s for table in self._sources.values() for s in table})}


@dataclass(frozen=True)
class Finding:
    proposal: int
    contrasts: tuple
    reason: str
    selected: int
    children: tuple = ()


def review(proposal, reference, views, reopen=True):
    """Resolve a replacement claim, reopening once on actual adverse evidence.

    Entries of views are keyed by source identity. Compute independent child
    results for competing claims only on rejection, before the parent commits.
    """
    views = tuple(views)
    sources = [key for key,_ in views]
    if len(set(sources)) != len(sources):
        raise ValueError("repeated source")
    observed = [v for _,v in views if v is not None]
    if any(type(j) is not int or j < 0 for j in (proposal, reference)):
        raise ValueError("invalid method")
    if observed:
        width = len(observed[0])
        if (max(proposal, reference) >= width or any(len(row) != width for row in observed)
                or any(type(x) is not int or x < 0 for row in observed for x in row)):
            raise ValueError("invalid evidence")
    if proposal == reference:
        return Finding(proposal, (), "retained", reference)
    contrasts = tuple((name, None if row is None else row[proposal]-row[reference])
                      for name,row in views)
    if len(observed) < 2 or len(observed) != len(views):
        return Finding(proposal, contrasts, "uncovered", reference)
    margins = tuple(x for _,x in contrasts)
    if min(margins) >= 0:
        if max(margins) > 0:
            return Finding(proposal, contrasts, "supported", proposal)
        return Finding(proposal, contrasts, "tied", reference)
    reason = "conflict" if max(margins) > 0 else "negative"
    children = []
    if reopen:
        rivals = (a for a in range(width) if a not in (proposal,reference))
        for a in sorted(rivals, key=lambda i: (-sum(v[i] for v in observed),i)):
            child = review(a, reference, views, reopen=False)
            children.append(child)
            if child.selected == a:
                return Finding(proposal, contrasts, reason, a, tuple(children))
    return Finding(proposal, contrasts, reason, reference, tuple(children))
