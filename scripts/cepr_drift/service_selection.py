"""Select with completed public research, not a deployment score."""
import json
from pathlib import Path
from time import perf_counter

from cepr_drift.inquiry import select_method, process_score
from cepr_drift.service_design import Method, ServiceInquiry, design
from cepr_drift.service_research import INITIAL
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.service_study import SELECTION, execute, material, original, worlds, write
from scripts.cepr_drift.service_lab import Lab


def read_rules(file):
    return tuple(map(tuple,json.loads(file.read_text())["rules"]))


def admit(passed, notes):
    return bool(passed and notes["identified"])


def select(port, source, out):
    lab = Lab(port,"selection")
    rules = read_rules(source/"relation.json")
    start = perf_counter()
    trials, cost, seconds = [], 0, {}
    for name in ("static","staged","greedy","joint"):
        begin = perf_counter()
        method = Method(name, rules)
        rows = []
        for i,w in enumerate(worlds(SELECTION,original)):
            row, units, notes, desk, draft = execute(
                lab,i,w,name,lambda d: ServiceInquiry(d,method).run())
            cost += units
            rows.append(dict(scope="trial-composition", method=method.digest, pair=str(i),
                             bank=desk.bank, instrument=[6,"two-queues",desk.prior],
                             steps=desk.used, work=notes["work"], dispatch=draft.digest,
                             public=vars(row), feasible=notes["feasible"],
                             status="admitted" if admit(row.passed,notes) else "withheld"))
        seconds[name] = perf_counter()-begin
        write(out/f"{name}.json", rows)
        trials.append((method,rows))
    selected, comparisons = select_method(trials)
    write(out/"paired.json",comparisons)
    checks = material(lab)
    if checks["mismatches"]:
        raise RuntimeError(checks)
    p = design(Method("joint",rules))
    cert = dict(static=p.panel(5), adaptive=[vars(p.choose(INITIAL,j)[0]) for j in range(6)])
    report = dict(chosen=selected.name, method=selected.digest, rules=rules, cost=cost,
                  physical=checks, scores={m.name:process_score(rs) for m,rs in trials},
                  certificate=cert, by_method_seconds=seconds, seconds=perf_counter()-start,
                  source=canonical_sha256(json.loads((source/"relation.json").read_text())))
    write(out/"method.json",report)
    print(report["scores"], selected.name, cert, cost, checks)


if __name__ == "__main__":
    import sys
    select(*map(Path, sys.argv[1:]))
