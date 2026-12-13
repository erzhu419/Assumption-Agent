"""Two separate offline branches on identical committed tasks and physical jobs."""
import json
from dataclasses import asdict
from fractions import Fraction
from itertools import product
from pathlib import Path

from cepr_drift.service_intervention import ShiftInquiry, ShiftPlan
from cepr_drift.service_release import Risk
from cepr_drift.service_research import CELLS, schedule
from cepr_drift.suites.service_shift import SHIFTS, ShiftScenario
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.arrival_forks import blocks
from scripts.cepr_drift.service_benchmark import (
    finalize, load_method, matched, researcher, run, signature)
from scripts.cepr_drift.service_lab import Lab, PAIR, ROLES, panel
from scripts.cepr_drift.service_release import aggregate, summarize, thresholds
from scripts.cepr_drift.service_replication import candidates
from scripts.cepr_drift.service_study import TEST, original, worlds, write


def prepare(port, fixtures, live, ref, out):
    """Reject duplicate grids only. No execution or filtering by outcomes."""
    past = json.loads((port/"partition.json").read_text())
    seen = {g for row in json.loads(fixtures.read_text()) for g in row["grids"]}
    for _, jobs in blocks(live,ref):
        for _, batch, *_ in jobs:
            view = batch.public_view
            cases = (*view.public_train_cases,*view.public_val_slices,
                     *view.feasible_twin_cases,*batch.private_cases)
            seen.update(canonical_sha256(c["grid_spec"]) for c in cases)
    assert len(seen)==past["excluded"]
    for group in past["layouts"].values():
        seen.update(item["grid"] for item in group)
    assert len(seen)==past["excluded"]+112
    before = len(seen)
    data = list(panel(seen,220000).values())+list(panel(seen,230000).values())
    assert len(data)==32 and len(seen)==before+32
    write(out/"jobs.json",dict(bank=PAIR,excluded=before,
          jobs=[dict(role=key,grid=h,case=c)
                for key,(h,c) in zip(ROLES+SHIFTS,data,strict=True)]))


class ParallelLab(Lab):
    def __init__(self, port, jobs, active):
        # Reuse the verified executable loader and the physical verifier.
        super().__init__(port,"development")
        inputs=json.loads((jobs/"jobs.json").read_text())
        assert tuple(inputs["bank"])==PAIR
        self.cases.clear()
        for key,row in zip(ROLES+SHIFTS,inputs["jobs"],strict=True):
            assert tuple(row["role"])==key and canonical_sha256(row["case"]["grid_spec"])==row["grid"]
            if active or key in ROLES:
                self.cases[key]=row["case"]
        assert len({canonical_sha256(c["grid_spec"]) for c in self.cases.values()})==len(self.cases)

    def audit(self):
        return [(role,i,w) for role in self.cases for i,p in enumerate(PAIR) for w in (0,1)
                if self.accept(role,p,w)!=(i==w)]


def frozen(pick, shift):
    pair = tuple(load_method(folder/"method.json") for folder in (pick,shift))
    assert all(len(m.rules)==1 for m in pair)
    return pair


def old_port(port,pick,shift,jobs,out):
    pair = frozen(pick,shift)
    lab = ParallelLab(port,jobs,False)
    stats = {}
    for label,m in candidates(*pair).items():
        for regime,law in (("base",original),("shift",max)):
            name = label+"_"+regime
            _,stats[name] = run(lab,out,name,worlds(TEST,law),researcher(m))
    finalize(lab,out,stats,{})
    result = aggregate(pair,out)
    if canonical_sha256(result)!=canonical_sha256(json.loads((jobs/"risk.json").read_text())):
        raise RuntimeError("archive and paired rerun disagree")
    write(out/"risk.json",result)


def shifted(trial=None):
    for k,law in enumerate((original,max)):
        for w in worlds(TEST,law):
            yield ShiftScenario(**asdict(w), trial_process=k if trial is None else trial)


def active_risk(plan, row):
    """Re-derive feasible schedules strictly from the public record."""
    x = row["public"]
    state, safe = plan.initial,0
    for i,val in x["tape"]:
        branches = dict(plan.options(state,safe,5))[i]
        if val == -1:
            if i<8:
                raise ValueError("ordinary observation missing")
            continue
        if val not in (0,1):
            raise ValueError("invalid outcome")
        state,safe=branches[val]
    if state!=row["notes"]["remaining"]:
        raise ValueError("posterior mismatch")
    votes=plan.votes(state)
    chosen=tuple(x["assignment"])
    matches=sum(n for d,n in votes.items() if schedule(d)==chosen)
    pre=1-Fraction(matches,sum(votes.values()))
    if not x["passed"]:
        return Risk(pre,None)
    t=x["slot"]-1
    # A contradiction here would establish model misspecification.
    agreeing=sum(n for d,n in votes.items() if schedule(d)[t]==chosen[t])
    if not agreeing:
        raise ValueError("passed check outside the model")
    return Risk(pre,1-Fraction(matches,agreeing))


def selective(plan,rows):
    risks = [active_risk(plan,row) for row in rows]
    levels = thresholds(risks)
    n=len(rows)//2
    return {name:summarize(rows[sl],risks[sl],levels)
            for name,sl in (("base",slice(n)),("shift",slice(n,None)),("pooled",slice(None)))}


def new_port(port,pick,shift,jobs,out):
    pair = frozen(pick,shift)
    plan = ShiftPlan(tuple(m.rules[0] for m in pair))
    lab = ParallelLab(port,jobs,True)
    stats, answers, summaries = {}, {}, {}
    policies = dict(joint={},flat=dict(flat=True),greedy=dict(greedy=True),
                    delayed=dict(greedy="delayed"),once=dict(edits=1),
                    elementary=dict(edits=0),masked=dict(erase=True))
    for name,kw in policies.items():
        rows,stats[name]=run(lab,out,name,shifted(),lambda d:ShiftInquiry(d,plan,**kw).run())
        answers[name]=rows
        summaries[name]=selective(plan,rows)
        stats[name]["edits"]=sum(i>=8 for r in rows for i,_ in r["public"]["tape"])
    n=len(answers["joint"])
    assert n==416 and matched(answers["joint"],answers["flat"])==n
    for name in ("masked","elementary"):
        rows=answers[name]
        assert all(signature(a)==signature(b) for a,b in zip(rows[:n//2],rows[n//2:],strict=True))
    # A sham shares the queue windows. It severs only the link to the active law.
    sham,stats["sham"]=run(lab,out,"sham",(w for k in (0,1) for w in shifted(k)),
                           lambda d:ShiftInquiry(d,plan).run())
    for k in (0,1):
        for i in range(n//2):
            a,b=sham[k*n+i],sham[k*n+i+n//2]
            c=answers["joint"][k*(n//2)+i]
            assert signature(a)==signature(b)==signature(c)
            assert a["reads"]==b["reads"]==c["reads"]
    assert stats["sham"]["reads"]==2*stats["joint"]["reads"]
    assert stats["sham"]["exact"]<=512
    write(out/"risk.json",summaries)
    finalize(lab,out,stats,dict(agreement=matched(answers["joint"],answers["flat"])))


if __name__=="__main__":
    import sys
    tasks={"prepare":prepare,"old":old_port,"new":new_port}
    tasks[sys.argv[1]](*map(Path,sys.argv[2:]))
