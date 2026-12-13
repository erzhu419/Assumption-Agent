"""Integrate only over previously committed paired trials, never refit a dispatch."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path

from cepr_drift.service_intervention import ShiftPlan
from cepr_drift.service_transport import ALL, SAME, MAPS, predict
from scripts.cepr_drift.service_impact import rows
from scripts.cepr_drift.service_parallel import frozen
from scripts.cepr_drift.service_study import TEST,write

LINKS = ("same","opposite","always_base","always_shift","change","iid")
RELEASE = ("trust","unlinked","infer")


def load(run,plan):
    data={}
    for row in rows(run/"new/sham.jsonl.gz"):
        x,s=row["public"],row["scenario"]
        tape=tuple(map(tuple,x["tape"]))
        before=predict(plan,tape,x["assignment"])
        # Only the evaluator pairs the two interventions with the two target laws.
        idx=TEST.index(tuple(s["durations"]))
        left,right=TEST[idx]
        k=s["trial_process"]
        key=(idx,k,x["slot"])
        entry=(before,x["passed"],all(row["targets"]))
        if left==right:
            target=None
        else:
            target=int(s["regular"]==max(left,right))
        for t in ((0,1) if target is None else (target,)):
            assert data.setdefault((*key,t),entry)==entry
    assert len(data)==13*2*4*2
    for i,k in product(range(13),range(2)):
        assert len({data[i,k,s,t][0] for s,t in product(range(1,5),range(2))})==1
    return data


def sampled_aliases(run):
    events=defaultdict(list)
    for row in rows(run/"new/joint.jsonl.gz"):
        x,s=row["public"],row["scenario"]
        tape=tuple(map(tuple,x["tape"]))
        for i,(a,v) in enumerate(tape):
            if a>=8:
                events[tape[:i],a].append((v,s["trial_process"],s["regular"]))
    counts=Counter()
    for block in events.values():
        same_law=len({v^k for v,k,d in block})==1
        same_slot=any(len({v^int(d>=t) for v,k,d in block})==1 for t in range(1,5))
        counts["prefixes"]+=1
        counts["queries"]+=len(block)
        counts["matching_prefixes"]+=int(same_slot or same_law)
        counts["matching_queries"]+=len(block)*int(same_slot or same_law)
    return counts


def targets(link,k,i):
    if link=="iid":
        return (0,1)
    if link=="change":
        return (k^int(i>=6),)
    return (dict(same=k,opposite=1-k,always_base=0,always_shift=1)[link],)


def integrate(table,link,policy,phase,step,start,n=13):
    mass=Counter({SAME if policy=="trust" else ALL:1})
    totals=Counter()
    radix=8 if link=="iid" else 4
    for i in range(n):
        k=phase^(i%2)
        idx=(start+step*i)%13
        next_mass=Counter()
        for prior,count in mass.items():
            for slot,t in product(range(1,5),targets(link,k,i)):
                forecast,passed,correct=table[idx,k,slot,t]
                accept,future=forecast.check(prior,slot,passed)
                if link in LINKS[:4] and policy=="infer":
                    assert future and (not accept or correct)
                w=count*radix**(n-1-i)
                totals["released"]+=w*accept
                totals["wrong"]+=w*(accept and not correct)
                totals["correct"]+=w*correct
                next_mass[future if policy=="infer" else prior]+=count
        assert sum(next_mass.values())==radix**(i+1)
        mass=next_mass
    totals["paths"]=radix**n
    totals["decisions"]=n*radix**n
    totals["refuted"]=mass[0]
    totals["unique"]=sum(c for m,c in mass.items() if m.bit_count()==1)
    return totals


def report(pick,shift,run,out):
    rules=tuple(m.rules[0] for m in frozen(pick,shift))
    data=load(run,ShiftPlan(rules))
    result={}
    for link in LINKS:
        policies={}
        for mode in RELEASE:
            totals=Counter()
            for args in product((0,1),(-1,1),range(13)):
                totals.update(integrate(data,link,mode,*args))
            n=totals["decisions"]
            policies[mode]=dict(coverage=totals["released"]/n,
                error_on_release=totals["wrong"]/totals["released"] if totals["released"] else None,
                wrong_share=totals["wrong"]/n,refuted_share=totals["refuted"]/totals["paths"],
                unique_share=totals["unique"]/totals["paths"],counts=dict(totals))
        assert len({v["counts"]["correct"] for v in policies.values()})==1
        result[link]=policies
        print(link,[(k,round(s["coverage"],4),round(s["error_on_release"],4))
                    for k,s in policies.items()],round(policies["infer"]["refuted_share"],4))
    aliases=sampled_aliases(run)
    print(aliases)
    write(out/"transport.json",dict(families=MAPS,analysis=result,aliases=aliases,additional_reads=0))


if __name__=="__main__":
    import sys
    report(*map(Path,sys.argv[1:]))
