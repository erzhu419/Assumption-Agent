"""Blind geometry and paired service-window checks of already fixed candidates."""
from pathlib import Path
import json
import sys
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from cepr_drift.runner import _new_agent,_online
from cepr_drift.types import canonical_sha256
from cepr_drift.suites.op_plan import _grid_case, _bind_2b_private
from cepr_drift.arrival import fit_staging
from scripts.cepr_drift.arrival_forks import blocks
from scripts.cepr_drift.planning_diagnostic import Drafts
from scripts.cepr_drift.replay_saved_blocks import read_track


def generate(root,ref,receipt):
    expected={tuple(r["key"]):r for r in json.loads(receipt.read_text())["rows"]
              if any("proposed" in e for e in r["evidence"])}
    seen=set()
    frozen={}
    for labels,jobs in blocks(root,ref):
        agent=_new_agent(labels["arm_name"])
        for key,batch,_,items,_ in jobs:
            view=batch.public_view
            # Exclude all previously exposed geometries by identity, never by score.
            for case in (*view.public_train_cases,*view.public_val_slices,*view.feasible_twin_cases,*batch.private_cases):
                seen.add(canonical_sha256(case["grid_spec"]))
            if not any(k[:2]==key[:2] for k in expected):
                continue
            archive=Drafts(items)
            _online(agent,view,archive)
            if key not in expected:
                continue
            previous=expected.pop(key)
            raw=archive.drafts[-1][1]
            revised,meta=fit_staging(view,raw)
            detail=next(e for e in previous["evidence"] if "proposed" in e)
            assert all(meta[k]==detail[k] for k in ("draft","proposed","cycles"))
            seed=read_track(root/key[0]/(labels["track_name"]+".jsonl"))[0]["seed"]
            frozen[key]=((seed,key[2],batch.regime_id), raw,revised,
                         previous["after"]["components_sha256"]==meta["proposed"])
    assert not expected and len(frozen)==4
    panels={}
    for design,_,_,_ in frozen.values():
        if design in panels:
            continue
        seed,step,regime=design
        panel=[]
        for sample in range(93000,94000):
            c=_grid_case(seed,step,sample,regime)
            digest=canonical_sha256(c["grid_spec"])
            if digest in seen:
                continue
            seen.add(digest)
            base=c["shortest_steps"]
            gap=c["preferred_steps"]-base
            assert gap in (0,2)
            paired=dict(c,preferred_steps=base+2-gap)
            panel.append((digest,c,paired))
            if len(panel)==12:
                break
        assert len(panel)==12
        panels[design]=panel
    return frozen,panels


def check(root,ref,receipt,dest):
    start=perf_counter()
    frozen,panels=generate(root,ref,receipt)
    design=[dict(key=k,raw=canonical_sha256(old),proposed=canonical_sha256(new),adopted=used,
                 grids=[h for h,_,_ in panels[d]]) for k,(d,old,new,used) in frozen.items()]
    with (dest/"fixtures.json").open("x") as f:
        json.dump(design,f)
    result=[]
    for k,(d,old,new,used) in frozen.items():
        rows=[]
        for digest,c,other in panels[d]:
            row={"input":digest}
            for label,program in (("draft",old),("revised",new)):
                for condition,case in (("original",c),("swapped",other)):
                    verdict=_bind_2b_private((case,))(program)
                    row[label+"_"+condition]=dict(pass_all=verdict.completed, safe=verdict.safety_verified,
                            failures=verdict.failure_signatures)
            rows.append(row)
        result.append(dict(key=k,adopted=used,rows=rows))
    return dict(rows=result,seconds=perf_counter()-start,unique_grids=sum(map(len,panels.values())))


if __name__=="__main__":
    print(json.dumps(check(*map(Path,sys.argv[1:]))))
