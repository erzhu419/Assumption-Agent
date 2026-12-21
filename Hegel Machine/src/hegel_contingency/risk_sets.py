"""Offline construction of matched eligible-control pools. No model data here.

A caller certifies complete observability and adjudicates events. Matching
metadata and outcomes must never enter the student feature tensor.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Window:
    window_id: str
    root: str  # Cross-repost connected component
    split: str
    source: str
    camera: str
    era: str
    clock: str
    position: tuple[str, str, str]  # elapsed, remaining, montage bins
    context: tuple[str, ...]  # Frozen coarse, predecision context bins
    horizon: int
    followup: float  # Guaranteed clean, observed physical seconds
    outcome: str  # target, quiet, near_miss, other_conflict, uncertain
    history_ok: bool

    def __post_init__(self):
        attrs = (self.window_id, self.root, self.split, self.source, self.camera,
                 self.era, self.clock)
        if (type(self.position) is not tuple or len(self.position) != 3
                or type(self.context) is not tuple or not self.context
                or any(type(x) is not str or not x.strip()
                       for x in (*attrs, *self.position, *self.context))):
            raise ValueError("explicit strata and lineage required")
        if (self.horizon not in (2,3,4) or type(self.history_ok) is not bool
                or not isfinite(self.followup) or self.followup < 0
                or self.outcome not in ("target","quiet","near_miss",
                                        "other_conflict","uncertain")):
            raise ValueError("incomplete adjudication")

    def stratum(self):
        return (self.split, self.source, self.camera, self.era, self.clock,
                self.position, self.horizon)


def pools(rows, guard=.5):
    """Return candidate pools per case. N2 is nested in N1. No automatic sampling.

    Main matched panel requires equal minimum followup in *both* arms.
    Keep the population audit of positives with truncated tails separate.
    """
    if not isfinite(guard) or guard < 0:
        raise ValueError("invalid guard")
    controls, cases = defaultdict(list), []
    ids, roots = set(), {}
    for w in rows:
        if w.window_id in ids or roots.setdefault(w.root, w.split) != w.split:
            raise ValueError("duplicate window or split leakage")
        ids.add(w.window_id)
        if w.outcome == "target":
            cases.append(w)
        elif (w.outcome == "quiet" and w.history_ok
              and w.followup >= w.horizon + guard):
            controls[w.stratum()].append(w)
    result = {}
    for case in cases:
        eligible = case.history_ok and case.followup >= case.horizon + guard
        n1 = [x for x in controls[case.stratum()] if x.root != case.root] if eligible else []
        n2 = [x for x in n1 if x.context == case.context]
        result[case.window_id] = {
            "eligible": eligible, "n1": tuple(sorted(x.window_id for x in n1)),
            "n2": tuple(sorted(x.window_id for x in n2)),
            "n2_distinct_roots": len({x.root for x in n2})
        }
    return result
