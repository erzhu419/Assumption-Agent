"""Evaluate both retained versions, without telling a policy the active one."""
from pathlib import Path

from cepr_drift.service_design import Method
from scripts.cepr_drift.service_benchmark import (
    finalize, load_method, matched, researcher, run, signature)
from scripts.cepr_drift.service_lab import Lab
from scripts.cepr_drift.service_study import TEST, original, worlds


def candidates(old, new):
    if old.name != new.name:
        raise ValueError("incomparable acquisition methods")
    return dict(retained=old, revised=new, uncertain=Method(
        old.name, tuple(dict.fromkeys(old.rules+new.rules))))


def compare(a,b):
    if len(a)!=len(b) or not a:
        raise ValueError("unpaired worlds")
    conflicts = 0
    for x,y in zip(a,b,strict=True):
        if (signature(x)!=signature(y) or any(x["scenario"][k]!=y["scenario"][k]
                for k in ("durations","check_slot","prior","reverse","sham"))):
            raise ValueError("regime changed public inputs or choice")
        conflicts += x["scenario"]["regular"]!=y["scenario"]["regular"]
    exact = sum(all(row["targets"]) for row in a+b)
    if exact > 2*len(a)-conflicts:
        raise ValueError("indistinguishability bound violated")
    return dict(n=2*len(a),exact=exact,upper_bound=2*len(a)-conflicts,conflicts=conflicts)


def replicate(port, selection, revision, out):
    lab = Lab(port,"replication")
    methods = candidates(*(load_method(d/"method.json") for d in (selection,revision)))
    reports, full, notes = {}, {}, {}
    for branch, m in methods.items():
        series = []
        for label, law in (("base", original), ("shift",max)):
            name = branch+"_"+label
            rows, reports[name] = run(lab,out,name,worlds(TEST,law),researcher(m))
            other, reports[name+"_flat"] = run(lab,out,name+"_flat",
                                               worlds(TEST,law),researcher(m,flat=True))
            assert matched(rows,other)==len(rows)
            assert all(x['notes']==y['notes'] and x['public']==y['public']
                       for x,y in zip(rows,other,strict=True))
            series.append(rows)
        full[branch] = series[0]
        notes[branch] = compare(*series)
    notes["different_tapes"] = sum(x['public']['tape']!=y['public']['tape']
                                    for x,y in zip(full["retained"],full["revised"],strict=True))
    notes["different_dispatch"] = sum(x['digest']!=y['digest']
                                     for x,y in zip(full["retained"],full["revised"],strict=True))
    finalize(lab,out,reports,notes)
    print(notes)


if __name__=="__main__":
    import sys
    replicate(*map(Path,sys.argv[1:]))
