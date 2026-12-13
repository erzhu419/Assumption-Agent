"""Replay saved elementary trial tapes. No new reads or threshold selection."""
import gzip
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

from cepr_drift.service_design import design, split
from cepr_drift.service_release import score
from cepr_drift.service_research import CELLS, INITIAL, Return, schedule
from cepr_drift.suites.service_preview import Dispatch, SLOTS, TARIFF
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.service_benchmark import load_method, signature
from scripts.cepr_drift.service_lab import PAIR
from scripts.cepr_drift.service_replication import candidates
from scripts.cepr_drift.service_selection import admit
from scripts.cepr_drift.service_study import TEST, write


def _public(record):
    x = record["public"]
    return Return(tuple(map(tuple, x["tape"])), tuple(x["assignment"]), x["slot"], x["passed"])


def score_record(pair, record):
    """A record needs only the public return, frozen digest and read count."""
    row = _public(record)
    if type(record["reads"]) is not int or not record["reads"] == len(row.tape) + 1 <= 6:
        raise ValueError("invalid read count")
    if not any(Dispatch(bank, row.assignment).digest == record["digest"]
               for bank in (PAIR, PAIR[::-1])):
        raise ValueError("unbound dispatch digest")
    return score(pair, row)


def _audit(method, pair, base, shift):
    """Evaluator only. Check the paired panel and reproduce the frozen policy."""
    plan = design(method)
    keys = product(TEST, ((0, 1), (1, 0)), (False, True), SLOTS)
    for (cell, order, reverse, slot), a, b in zip(keys, base, shift, strict=True):
        if signature(a) != signature(b):
            raise ValueError("unpaired tape or dispatch")
        x = _public(a)
        state = INITIAL
        for i, (action, y) in enumerate(x.tape):
            if plan.action(state, 5-i, x.tape[:i]) != action:
                raise ValueError("unexpected frozen action")
            state = split(state, action)[y]
        if (CELLS.index(cell) not in state or plan.action(state, 5-len(x.tape), x.tape) is not None
                or x.assignment != schedule(plan.fallback(state))):
            raise ValueError("tape support, stopping or frozen assignment mismatch")
        feasible = plan.outcomes(state)
        for r, law in zip((a, b), pair, strict=True):
            row = _public(r)
            duration = law.rules[0][CELLS.index(cell)]
            scenario = dict(durations=cell, regular=duration, check_slot=slot,
                            prior=order, reverse=reverse, sham=None)
            if canonical_sha256(scenario) != canonical_sha256(r["scenario"]):
                raise ValueError("unexpected scenario or panel order")
            draft = Dispatch(PAIR[::-1] if reverse else PAIR, row.assignment)
            if (draft.digest != r["digest"] or row.slot != slot or
                    r["price"] != r["reads"] * TARIFF.proxy_v2_cost):
                raise ValueError("invalid bank, check slot or read price")
            expected = [u == v for u, v in zip(row.assignment, schedule(duration), strict=True)]
            if (any(type(t) is not bool for t in r["targets"]) or list(r["targets"]) != expected
                    or r["targets"][slot-1] is not row.passed):
                raise ValueError("inconsistent targets or confirmation")
            if (r["notes"]["feasible"] != feasible
                    or r["notes"]["identified"] is not (len(feasible) == 1)
                    or r["released"] is not admit(row.passed, r["notes"])):
                raise ValueError("inconsistent original release")


def thresholds(risks):
    """All exact breakpoints on the saved tapes. Use one grid across regimes."""
    return {k: sorted({Fraction(0)} | {v for p in risks if (v := getattr(p, k)) is not None})
            for k in ("pre", "post")}


def summarize(rows, risks, levels):
    n = len(rows)
    correct = [all(r["targets"]) for r in rows]

    def measure(decisions):
        accepted = [ok for ok, keep in zip(correct, decisions, strict=True) if keep]
        released = len(accepted)
        errors = released - sum(accepted)
        return dict(released=released, withheld=n-released, errors=errors,
                    coverage=released/n, conditional_error=errors/released if released else None)

    def curve(k):
        values = [getattr(p, k) for p in risks]
        return [dict(threshold=str(t), at_threshold=values.count(t),
                     **measure(p.post is not None and v <= t
                               for p, v in zip(risks, values, strict=True)))
                for t in levels[k]]

    checks = measure(p.post is not None for p in risks)
    return dict(n=n, exact=sum(correct), reads=sum(r["reads"] for r in rows),
                identified=sum(r["notes"]["identified"] for r in rows),
                pre_unanimous=sum(p.pre == 0 for p in risks),
                passed=checks["released"], pass_only=checks,
                original=measure(r["released"] for r in rows),
                pre_zero=measure(p.release_pre for p in risks),
                post_zero=measure(p.release_post for p in risks),
                pre_curve=curve("pre"), post_curve=curve("post"))


def aggregate(pair, directory):
    """Report every original acquisition policy on the two saved regimes."""
    policies = {}
    for branch, method in candidates(*pair).items():
        rows, risks = {}, {}
        for regime in ("base", "shift"):
            with gzip.open(directory / f"{branch}_{regime}.jsonl.gz", "rt") as f:
                rows[regime] = list(map(json.loads, f))
            risks[regime] = [score_record(pair, r) for r in rows[regime]]
        rows["pooled"] = rows["base"] + rows["shift"]
        risks["pooled"] = risks["base"] + risks["shift"]
        levels = thresholds(risks["pooled"])
        # Only now consult the scenario, original release or evaluation labels.
        _audit(method, pair, rows["base"], rows["shift"])
        policies[branch] = {k: summarize(rows[k], risks[k], levels) for k in rows}
    return dict(policies=policies, new_reads=0, selected_threshold=None,
                prior=dict(cells=len(CELLS), laws=[m.digest for m in pair], uniform=True),
                test_cells=len(TEST), bank=PAIR,
                metric="Any incorrect slot in the frozen dispatch. All releases require a pass.",
                original="Archived decision under each acquisition policy's own law set.",
                pre_zero="Unanimity over both laws before the check, followed by a pass.",
                post_zero="New veto rule requiring unanimity after conditioning on a pass.",
                curves="Inclusive model risk thresholds on saved tapes. No dispatch is revised.")


def replay(pick, shift, repl, out):
    pair = tuple(load_method(d / "method.json") for d in (pick, shift))
    revision = json.loads((shift / "method.json").read_text())
    if (revision["parent"] != pair[0].digest or
            tuple(map(tuple, revision["retained"])) != pair[0].rules):
        raise ValueError("revision does not retain the selected method")
    write(out / "risk.json", aggregate(pair, repl))


if __name__ == "__main__":
    import sys
    replay(*map(Path, sys.argv[1:]))
