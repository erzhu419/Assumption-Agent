"""Opposite-signed public residuals. No data generation or provider calls."""
from pathlib import Path
from time import perf_counter, process_time
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from cepr_drift.arrival import motion_evidence
from cepr_drift.return_evidence import (ReturnQuestion, comparison, consensus, freeze_condition,
                                       method_forecasts, screen_methods)
from cepr_drift.runner import _new_agent, _online
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.arrival_forks import blocks
from scripts.cepr_drift.planning_diagnostic import Drafts
from scripts.cepr_drift.replay_saved_blocks import read_track


def freeze(dest, name, data):
    with (dest/name).open("x") as f:
        json.dump(data,f,sort_keys=True,indent=2)
    return canonical_sha256(data)


def partition(root, block):
    # Use the archive seed only to hold out all correlated programs together.
    return read_track(root/block/"2B_interactive_plan_drift.jsonl")[0]["seed"]


def forecast(rows, bank, groups, record):
    rules=method_forecasts(record)
    group=groups[record["key"][0]]
    other=[r for r in rows if groups[r["key"][0]]!=group]
    ablated=screen_methods(other)["compatible"]
    return dict(record,rules=rules,predicted=consensus(rules,bank["rules"]),
                ablated_bank=ablated, ablated=consensus(rules,ablated))


def decisions(root,ref,diagnosis):
    expected={(r["block"],r["arm"],r["step"]):(k,r["actual"]["components_sha256"])
              for r in json.loads(diagnosis.read_text())["rows"]
              for k,c in r["candidates"].items()
              if any(case.get("loaded",{}).get("delta",0)>0 for case in c["cases"])}
    assert len(expected)==5
    for labels,jobs in blocks(root,ref):
        agent=_new_agent(labels["arm_name"])
        history=[]
        for k,(key,batch,_,items,_) in enumerate(jobs):
            if not any(p[:2]==key[:2] for p in expected):
                break
            archive=Drafts(items)
            view=batch.public_view
            deployed=_online(agent,view,archive)
            if key in expected:
                raw=archive.drafts[0][0]
                revised=deployed.components
                before,after=expected.pop(key)
                assert canonical_sha256(raw)==before and canonical_sha256(revised)==after
                assert revised in [d[1] for d in archive.drafts]
                origin=comparison(view,raw,revised)
                assert origin["winner"]=="revised"
                q=ReturnQuestion(view,raw,revised)
                record=q.freeze(history, motion_evidence(view,raw) is not None)
                yield dict(record,key=key,origin=origin,fixed_requests=archive.changed),q,[
                    b.public_view for _,b,*_ in jobs[k+1:]]
            history.append(view)
    assert not expected


def exposures(rows):
    return {d for r in rows for d in ([r["batch"]]+[p["batch"] for p in r["prior"]]+
                                      ([r["actual"]["batch"]] if r["actual"] else []))}


def run(root,ref,diagnosis,prior,dest):
    start,cpu=perf_counter(),process_time()
    source=json.loads(prior.read_text())
    bank=freeze_condition(source)
    freeze(dest,"method.json",bank)
    rows=source["rows"]
    groups={b:partition(root,b) for b in {r["key"][0] for r in rows}}
    jobs=[(forecast(rows,bank,groups,r),q,later) for r,q,later in decisions(root,ref,diagnosis)]
    digest=freeze(dest,"forecasts.json",[r for r,_,_ in jobs])
    table=[dict(r,actual=q.check(r,later)) for r,q,later in jobs]
    assert canonical_sha256([r for r,_,_ in jobs])==digest
    count=sum(1+int(bool(p["actual"]))+len(p["prior"]) for p in table)
    return dict(rows=table, forecasts=digest,method=bank, shared=sorted(exposures(rows)&exposures(table)),
                summary=screen_methods(table),comparison_calls=2*count,
                wall=perf_counter()-start, cpu=process_time()-cpu)


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
