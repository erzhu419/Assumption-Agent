"""Reuse a frozen applicability test on query code. Never send a new request."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from cepr_drift.return_evidence import (ReturnQuestion, comparison, consensus, method_forecasts,
                                        screen_methods, freeze_condition)
from cepr_drift.runner import _new_agent, _online, SUITES
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.opposite_residual import freeze
from scripts.cepr_drift.planning_diagnostic import Drafts
from scripts.cepr_drift.replay_saved_blocks import read_track


def controls(bank, history):
    if any(h["winner"]=="unresolved" for h in history):
        raise ValueError("missing source comparison")
    # No motion measurements exist in query code. Reject any non-portable rule.
    alternatives = [consensus(method_forecasts(dict(prior=history,motion=flag)),bank["rules"])
                    for flag in (False,True)]
    if len(set(alternatives))!=1 or alternatives[0] is None:
        raise ValueError("source requires unavailable facts")
    votes=[h["winner"] for h in history if h["winner"] in ("raw","revised")]
    return dict(frozen=alternatives[0],first=votes[0] if votes else "revised",
                recent=votes[-1] if votes else "revised",
                majority="revised" if votes.count("revised")+1>votes.count("raw") else "raw",
                always="revised",never="raw")


def public_states(root, ref, inventory):
    with gzip.open(ref) as f:
        reference=json.load(f)
    track="1C_micro_repo"
    original={(r["block"],r["arm"],r["step"]):r for r in reference["rows"] if r["track"]==track}
    for block in sorted({k[0] for k in original}):
        assert block not in reference["incomplete_blocks"]
        cfg,items=read_track(root/block/(track+".jsonl"))
        entries=iter(items)
        for arm in cfg["arms"]:
            researcher=_new_agent(arm)
            views=[b.public_view for b in SUITES["rule_repo"](seed=cfg["seed"])[track]]
            for pos,view in enumerate(views):
                key=block,arm,view.step_idx
                rec=original.pop(key)
                item=next(entries)
                assert view.input_digest()==item["row"]["input_sha256"]
                proposer=Drafts(item["proposals"])
                result=_online(researcher,view,proposer)
                revised=result.components
                assert canonical_sha256(revised)==rec["replay"]["components_sha256"]
                info=dict(key=key, deployed=canonical_sha256(revised), calls=len(proposer.calls),
                          changed=proposer.changed, inputs=sorted(view.observation_digests()))
                inventory.append(info)
                if not view.public_train_cases:
                    info["status"]="unlabeled"
                elif not proposer.drafts:
                    info["status"]="no_proposal"
                elif revised not in [d[1] for d in proposer.drafts]:
                    info["status"]="not_deployed_proposal"
                else:
                    raw=proposer.drafts[0][0]
                    info["origin"]=comparison(view,raw,revised)
                    info["status"]=info["origin"]["winner"]
                    if info["status"]=="revised":
                        q=ReturnQuestion(view,raw,revised)
                        f=q.freeze(views[:pos],None)
                        # The old motion-specific forecasts have no interpretation here.
                        del f["motion"], f["forecasts"]
                        yield dict(f,key=key),q,views[pos+1:]
        assert next(entries,None) is None
    assert not original and len(inventory)==60


def run(root,ref,early,late,method,dest):
    start,cpu=perf_counter(),process_time()
    source=json.loads(early.read_text())
    bank=json.loads(method.read_text())
    assert freeze_condition(source)==bank
    schedule=[]
    for r in source["rows"]+json.loads(late.read_text())["rows"]:
        schedule.append(dict(r,rules=controls(bank,r["prior"])))
    inventory=[]
    jobs=[(dict(packet,rules=controls(bank,packet["prior"])),q,views)
          for packet,q,views in public_states(root,ref,inventory)]
    identity=freeze(dest,"forecasts.json",dict(method=bank,inventory=inventory,forecasts=[p for p,_,_ in jobs]))
    scored=[dict(p,actual=q.check(p,views)) for p,q,views in jobs]
    assert canonical_sha256(dict(method=bank,inventory=inventory,forecasts=[p for p,_,_ in jobs]))==identity
    count=sum("origin" in i for i in inventory)+sum(int(bool(r["actual"]))+len(r["prior"]) for r in scored)
    return dict(summary=screen_methods(scored),schedule=screen_methods(schedule),rows=scored,
                eligible=Counter(i["status"] for i in inventory),comparison_calls=2*count,
                archived=sum(i["calls"] for i in inventory),changed=sum(len(i["changed"]) for i in inventory),
                identity=identity,wall=perf_counter()-start,cpu=process_time()-cpu)


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
