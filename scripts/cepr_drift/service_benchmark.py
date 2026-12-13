"""Frozen comparative tests for the separate, local service instrument."""
import gzip
import json
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter

from cepr_drift.inquiry import Unresolved
from cepr_drift.service_design import Method, ServiceInquiry, design
from cepr_drift.service_research import (
    CELLS, LANGUAGE, Return, calibrate, schedule, support)
from cepr_drift.suites.service_preview import Dispatch, TARIFF
from scripts.cepr_drift.service_lab import Lab
from scripts.cepr_drift.service_selection import admit, read_rules
from scripts.cepr_drift.service_study import TEST, worlds, execute, original, material, write


def load_method(path):
    data = json.loads(path.read_text())
    method = Method(data['chosen'], read_rules(path))
    if method.digest != data['method']:
        raise ValueError("method digest mismatch")
    return method


def read_public(file):
    return [Return(tuple(map(tuple,x["tape"])),tuple(x["assignment"]),x["slot"],x["passed"])
            for x in json.loads(file.read_text())]


def nearest(training):
    """Vote per slot from the closest public interval witnesses, no law."""
    cases = [(support(x.tape),x.slot,x.assignment[x.slot-1]^int(not x.passed)) for x in training]
    def copy(desk):
        _, tape = calibrate(desk)
        state = support(tape)
        def proximity(cases):
            return min(abs(CELLS[c][0]-CELLS[q][0])+abs(CELLS[c][1]-CELLS[q][1])
                       for c in cases for q in state)
        answer = []
        for t in range(1,5):
            candidates = [(proximity(c),y) for c,k,y in cases if k==t]
            d = min(candidates)[0]
            votes = [y for e,y in candidates if e==d]
            answer.append(int(2*sum(votes) > len(votes)))
        return Dispatch(desk.bank,tuple(answer)), tape, dict(identified=False)
    return copy


def vote(name):
    def decision(desk):
        if name == "first":
            choice = desk.prior[0]
        elif name == "recent":
            choice = desk.prior[-1]
        elif name == "majority":
            choice = int(sum(desk.prior)+1 >= 2)
        else:
            raise ValueError(name)
        return Dispatch(desk.bank,(choice,)*4), (), dict(identified=False)
    return decision


def researcher(method, *, flat=False, withdraw=False):
    def decision(desk):
        inquiry = ServiceInquiry(desk,method,flat=flat)
        draft,tape,notes = inquiry.run()
        if withdraw and tape:
            # Invalidate the derivation on a clone after freeze of its prediction.
            # Separately ask whether that prediction still follows from the raw data.
            try:
                inquiry.invalidate("trial0")
            except Unresolved:
                notes["proof_blocked"] = True
            else:
                notes["proof_blocked"] = False
            plan = design(method)
            deletions = []
            for j in range(len(tape)):
                retained = support(tape[:j]+tape[j+1:])
                deletions.append(dict(action=tape[j][0], feasible=plan.outcomes(retained),
                                      forced=schedule(plan.fallback(retained))))
            notes["drop"] = deletions
        return draft,tape,notes
    return decision


def run(lab, out, name, scenarios, policy):
    records, start = [], perf_counter()
    with gzip.open(out/(name+".jsonl.gz"),"xt",encoding="utf-8") as f:
        for i, w in enumerate(scenarios):
            row, price, notes, desk, draft = execute(lab,i,w,name,policy)
            verdict = w.evaluate(desk,draft,lab.accept)
            record = dict(scenario=asdict(w), public=asdict(row), digest=draft.digest,
                          notes=notes, targets=verdict, reads=desk.used, price=price,
                          released=admit(row.passed,notes))
            f.write(json.dumps(record,separators=(",",":"))+"\n")
            records.append(record)
    total = len(records)
    stats = dict(n=total, exact=sum(all(r["targets"]) for r in records),
                 slots=sum(sum(r["targets"]) for r in records),
                 identified=sum(r["notes"]["identified"] for r in records),
                 checks=sum(r["public"]["passed"] for r in records),
                 false_checks=sum(r["public"]["passed"] and not all(r["targets"]) for r in records),
                 released=sum(r["released"] for r in records),
                 wrong_release=sum(r["released"] and not all(r["targets"]) for r in records),
                 reads=sum(r["reads"] for r in records), price=sum(r["price"] for r in records),
                 seconds=perf_counter()-start)
    assert stats["price"] == stats["reads"]*TARIFF.proxy_v2_cost
    write(out/(name+".json"),stats)
    print(name, list(stats.values())[:-1], round(stats["seconds"],3), flush=True)
    return records, stats


def signature(r):
    return r["public"]["tape"], r["digest"]


def matched(rows, other):
    return sum(signature(a)==signature(b) and a["targets"]==b["targets"]
               for a,b in zip(rows,other,strict=True))


def withdrawal(rows):
    drop = [(r,j) for r in rows for j in r["notes"].get("drop",[])]
    return dict(blocked=sum(r["notes"].get("proof_blocked",False) for r in rows),
                trials=len(drop),
                still_provable=sum(len(j["feasible"])==1 for _,j in drop),
                forced_changed=sum(j["forced"]!=r["public"]["assignment"] for r,j in drop),
                first_redundant=sum(len(r["notes"]["drop"][0]["feasible"])==1
                                    for r in rows if r["notes"].get("drop")))


def finalize(lab, out, stats, notes):
    physical = material(lab)
    expected = sum(s["reads"] + 4*s["n"] for s in stats.values())
    assert expected == physical["logical"]
    report = dict(arms=stats, physical=physical, **notes)
    write(out/"results.json",report)
    if physical["mismatches"]:
        raise RuntimeError(physical)


def test_successor(port, source, choice, out):
    m = load_method(choice/"method.json")
    lab = Lab(port,"successor")
    s = list(worlds(TEST,original))
    stats, notes = {}, {}
    selected, stats["selected"] = run(lab,out,"selected",s,researcher(m,withdraw=True))
    notes["withdrawal"] = withdrawal(selected)
    arms = dict(flat=researcher(m,flat=True))
    for name in ("static","greedy","joint","staged"):
        if name != m.name:
            arms[name] = researcher(Method(name,m.rules))
    arms.update(untrained=researcher(Method("joint",tuple(LANGUAGE))),
                plurality=lambda d: (*calibrate(d),dict(identified=False)),
                nearest=nearest(read_public(source/"public.json")))
    for name in ("first","recent","majority"):
        arms[name] = vote(name)
    notes["identical"] = {}
    for name,policy in arms.items():
        rows,stats[name] = run(lab,out,name,s,policy)
        notes["identical"][name] = matched(selected,rows)
    assert notes["identical"]["flat"] == len(s)
    # Within each order, check slot and bank orientation, cross independent queues.
    sham = (replace(w,sham=other) for w,other in product(s,TEST))
    crossed,stats["sham"] = run(lab,out,"sham",sham,researcher(m))
    assert Counter(signature(r) for r in crossed)==Counter(
        signature(r) for r in selected for _ in TEST)
    assert stats["sham"]["reads"] == len(TEST)*stats["selected"]["reads"]
    opposite = (replace(w,regular=end) for w,end in product(s,(0,4)))
    rows,stats["opposite"] = run(lab,out,"opposite",opposite,researcher(m))
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert signature(a) == signature(b)
        assert all(i!=j for i,j in zip(a['targets'],b['targets']))
    assert stats["opposite"]["exact"] <= len(s)
    finalize(lab,out,stats,notes)
    print(notes)


if __name__=="__main__":
    import sys
    test_successor(*map(Path,sys.argv[1:]))
