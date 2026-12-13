"""Independent enumeration of public supports, checks and paired attribution."""
import gzip
import json
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

from cepr_drift.service_research import CELLS, schedule
from cepr_drift.suites.service_preview import Dispatch, TARIFF
from cepr_drift.suites.service_shift import MENU
from scripts.cepr_drift.service_benchmark import load_method
from scripts.cepr_drift.service_lab import PAIR
from scripts.cepr_drift.service_study import TEST, write


def rows(file):
    with gzip.open(file,"rt") as f:
        return list(map(json.loads,f))


def blind_bound(functions):
    gaps = [abs(a-b) for c in TEST for a,b in [tuple(r[CELLS.index(c)] for r in functions)]]
    # Per pair there are 4 histories/directions and 4 possible check positions.
    return dict(cells=len(gaps), disagreements=sum(x>0 for x in gaps), gaps=gaps,
                forced=sum(32 if not x else 16 for x in gaps),
                pre=sum(32 for x in gaps if not x),
                post=sum(32 if not x else 4*x for x in gaps))


def ballot(worlds):
    return sum(2**i for i in worlds)


class Census:
    def __init__(self, rules):
        self.hypotheses = tuple(product(range(2),CELLS))
        self.rules = rules
        self.predict = [r[CELLS.index(c)] for r in rules for c in CELLS]

    def response(self,i,action):
        k,cell=self.hypotheses[i]
        lane=int(action[0]=="right")
        if len(action)==2:
            return cell[lane]>=action[1]
        changed=list(cell)
        changed[lane]+=action[1]
        return self.rules[k][CELLS.index(tuple(changed))]>=action[2]

    @lru_cache(None)
    def replay(self,tape):
        survivors=set(range(len(self.hypotheses)))
        masks=[]
        permissions=set()
        assert len(tape)<=5 and len({a for a,y in tape})==len(tape)
        for a,y in tape:
            action=MENU[a]
            yes={i for i in survivors if self.response(i,action)}
            no=survivors-yes
            masks.append((action,ballot(survivors),[ballot(no),ballot(yes)]))
            if len(action)==3:
                assert action[:2] in permissions and yes and no
                forbidden = [{i for i in survivors if self.hypotheses[i][0]}]
                forbidden += [{i for i in survivors if self.predict[i]>=t} for t in range(1,5)]
                assert all(u!=yes and u!=no for u in forbidden)
                if y==-1:
                    continue
            else:
                permissions.add((action[0],-1 if y else 1))
            assert y in (0,1)
            survivors=yes if y else no
            assert survivors
        return survivors,masks

    def audit(self,r,method):
        x,s=r["public"],r["scenario"]
        tape=tuple(map(tuple,x["tape"]))
        survivors,masks=self.replay(tape)
        for event,(a,prior,outcomes) in zip(r["notes"]["trace"],masks,strict=True):
            assert (tuple(event["action"]),event["prior"],event["forecasts"])==(a,prior,outcomes)
        assert ballot(survivors)==r["notes"]["remaining"]
        assert self.hypotheses.index((s["trial_process"],tuple(s["durations"]))) in survivors
        assert all(y!=-1 or method=="masked" for _,y in tape)
        # Score the commitment from possible outcomes, not the actual regime.
        counts=Counter(self.predict[i] for i in survivors)
        chosen=min(counts,key=lambda k:(-counts[k],k))
        bank=PAIR[::-1] if s["reverse"] else PAIR
        draft=Dispatch(bank,schedule(chosen))
        assert r["digest"]==draft.digest and tuple(x["assignment"])==draft.choices
        assert r["reads"]==len(tape)+1<=6 and r["price"]==r["reads"]*TARIFF.proxy_v2_cost
        assert x["slot"]==s["check_slot"]
        slot=x["slot"]-1
        assert sorted(counts)==r["notes"]["feasible"]
        joint=set(counts)
        # Allow both laws on the same recovered pair even if the side process
        # does not transport. No effect on the already committed assignment.
        independent={rule[i%len(CELLS)] for rule in self.rules for i in survivors}
        def permitted(dates):
            agree={d for d in dates if schedule(d)[slot]==draft.choices[slot]}
            return x["passed"] and agree=={chosen}
        post,robust=permitted(joint),permitted(independent)
        pre=len(counts)==1 and x["passed"]
        assert pre==r["released"]
        truth=tuple(a==b for a,b in zip(draft.choices,schedule(s["regular"])))
        assert truth==tuple(r["targets"]) and truth[slot]==x["passed"]
        assert not robust or all(truth)
        return Counter(n=1,reads=r["reads"],exact=int(all(truth)),price=r["price"],
                       edits=sum(i>=8 for i,_ in tape),pre=int(pre),post=int(post),
                       wrong_post=int(post and not all(truth)), robust=int(robust),
                       wrong_robust=int(robust and not all(truth)))


def main(pick,shift,run,out):
    functions=tuple(load_method(d/"method.json").rules[0] for d in (pick,shift))
    census=Census(functions)
    bounds=blind_bound(functions)
    old=json.loads((run/"old/risk.json").read_text())
    old2=old['policies']['uncertain']['pooled']
    assert (bounds["forced"],bounds["pre"],bounds["post"])==(
        old2["exact"],old2["pre_zero"]["released"],old2["post_zero"]["released"])
    old_run=json.loads((run/"old/results.json").read_text())
    new_run=json.loads((run/"new/results.json").read_text())
    risk=json.loads((run/"new/risk.json").read_text())
    summary={}
    for name,stats in new_run["arms"].items():
        total=Counter()
        for row in rows(run/"new"/(name+".jsonl.gz")):
            total.update(census.audit(row,name))
        for k in ("n","reads","exact","price"):
            assert stats[k]==total[k]
        if name!="sham":
            assert risk[name]["pooled"]["post_zero"]["released"]==total["post"]
            assert total["wrong_post"]==0
        summary[name]=dict(total)
    costs={k:sum(x[k] for m in (new_run,old_run) for x in m["arms"].values())
           for k in ("n","reads","price")}
    costs["scorer_jobs"]=4*costs["n"]
    costs["physical_executions"]=sum(m["physical"]["physical_total"] for m in (new_run,old_run))
    costs["audit_checks"]=sum(m["physical"]["audit"] for m in (new_run,old_run))
    assert costs["reads"]+costs["scorer_jobs"]==sum(
        m["physical"]["logical"] for m in (new_run,old_run))
    report=dict(arms=summary,old_bound=bounds,costs=costs)
    write(out/"impact.json",report)
    print(json.dumps(report,indent=1))


if __name__=="__main__":
    import sys
    main(*map(Path,sys.argv[1:]))
