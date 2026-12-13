"""Offline evaluator. All experimental labels live on this side of the port."""
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter

from cepr_drift.accounting import EpisodeAccountant
from cepr_drift.service_research import CELLS, LANGUAGE, Return, calibrate, induce
from cepr_drift.suites.service_preview import SLOTS, Scenario, TARIFF
from scripts.cepr_drift.service_lab import Lab, PAIR

FORMATION = ((0,0), (4,4), (0,4), (4,0), (1,2), (2,1), (2,3), (3,2))
SELECTION = ((0,2), (2,0), (2,4), (4,2))
TEST = tuple(c for c in CELLS if c not in FORMATION + SELECTION)


def worlds(cells, law):
    for cell, order, flip, t in product(cells, ((0,1), (1,0)), (False,True), SLOTS):
        yield Scenario(cell, law(*cell), t, order, flip)


def original(l, r):
    return (l+r)//2


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=1, allow_nan=False)


def execute(lab, i, world, name, policy):
    desk = world.open(PAIR, lab.accept)
    account = EpisodeAccountant(name, "offline", "desk", i)
    try:
        dispatch, tape, notes = policy(desk)
        receipt = desk.confirm(dispatch)
    finally:
        bill = account.finalize()
    assert bill.llm_calls == 0 and bill.total_cost == desk.used * TARIFF.proxy_v2_cost
    assert desk.used == len(tape)+1 <= 6
    return Return(tape, dispatch.choices, *receipt), bill.total_cost, notes, desk, dispatch


def material(lab):
    logical, used = lab.calls, len(lab.memo)
    errors = lab.audit()
    return dict(logical=logical, physical_before_audit=used, physical_total=len(lab.memo),
                audit=lab.calls-logical, mismatches=errors)


def form(port, out):
    start = perf_counter()
    lab = Lab(port, "formation")
    returns, cost = [], 0
    for i, world in enumerate(worlds(FORMATION, original)):
        row, price, *_ = execute(lab, i, world, 'calibrate', lambda d: (*calibrate(d), {}))
        returns.append(row)
        cost += price
    write(out/"public.json", [asdict(r) for r in returns])
    freeze = induce(returns)
    checks = material(lab)
    report = dict(len_language=len(LANGUAGE), formation=len(returns), cost=cost,
                  passed=sum(r.passed for r in returns), physical=checks, seconds=perf_counter()-start)
    write(out/"formation.json", report)
    if checks["mismatches"]:
        raise RuntimeError("two-program abstraction violated")
    write(out/"relation.json", freeze)
    print(report, freeze['names'])


if __name__ == "__main__":
    import sys
    form(*map(Path, sys.argv[1:]))
