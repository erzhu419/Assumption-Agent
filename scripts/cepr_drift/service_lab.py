"""Evaluator for the offline service instrument. All programs are archival."""
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from cepr_drift.suites.op_plan import _grid_case, _bind_2b_private
from cepr_drift.suites.service_preview import TRIALS, SLOTS
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.arrival_challenges import generate
from scripts.cepr_drift.arrival_forks import blocks

PAIR = ("808404035b64f003e75a570241744f881c237c4cd32627c732ac7154b3799f75",
        "619a434083a1110929fc4218f187846b41ea313b6877f758700132d4b0bd5e43")
ROLES = (*TRIALS, *((role,t) for role in ("confirmation","target") for t in SLOTS))


def recover(root, ref, receipt, fixtures):
    frozen,_=generate(root,ref,receipt)
    banks=[(a,b) for _,a,b,used in frozen.values() if used and
           (canonical_sha256(a),canonical_sha256(b))==PAIR]
    assert len(banks)==1
    seen={g for row in json.loads(fixtures.read_text()) for g in row["grids"]}
    for _,jobs in blocks(root,ref):
        for _,batch,*_ in jobs:
            v=batch.public_view
            for case in (*v.public_train_cases,*v.public_val_slices,*v.feasible_twin_cases,*batch.private_cases):
                seen.add(canonical_sha256(case["grid_spec"]))
    return dict(zip(PAIR,banks[0])), seen


def panel(taken, start):
    """Reject only duplicate geometries. Never choose by pass, duration, or score."""
    data={}
    for j in range(start,start+5000):
        c=_grid_case(101,3,j,"local")
        h=canonical_sha256(c["grid_spec"])
        if h not in taken:
            taken.add(h)
            data[ROLES[len(data)]]=(h,c)
            if len(data)==len(ROLES):
                return data
    raise RuntimeError("not enough distinct geometries")


def prepare(root,ref,receipt,fixtures,dest):
    start=perf_counter()
    programs,taken=recover(root,ref,receipt,fixtures)
    before=len(taken)
    layouts={name:panel(taken,120000+10000*i) for i,name in enumerate(
        ("development","formation","selection","successor","challenge","revision","replication"))}
    paths={name:[dict(role=k,grid=h) for k,(h,_) in data.items()] for name,data in layouts.items()}
    with (dest/"partition.json").open("x") as f:
        json.dump(dict(bank=PAIR,excluded=before,layouts=paths),f,indent=2)
    with (dest/"programs.json").open("x") as f:
        json.dump(programs,f)
    with (dest/"inputs.json").open("x") as f:
        json.dump({name:[c for _,c in data.values()] for name,data in layouts.items()},f)
    return dict(prior=before,panels=len(paths),allocated=len(taken)-before,seconds=perf_counter()-start)


class Lab:
    """Content-address the physical computations, charging every logical test."""
    def __init__(self, directory, name):
        layouts=json.loads((directory/"partition.json").read_text())
        assert tuple(layouts["bank"])==PAIR
        self.bank=json.loads((directory/"programs.json").read_text())
        assert set(self.bank)==set(PAIR) and all(canonical_sha256(v)==k for k,v in self.bank.items())
        data=json.loads((directory/"inputs.json").read_text())[name]
        self.cases={}
        for key,entry,c in zip(ROLES,layouts["layouts"][name],data,strict=True):
            assert key==tuple(entry["role"]) and entry["grid"]==canonical_sha256(c["grid_spec"])
            self.cases[key]=c
        self.memo={}
        self.calls=0

    def accept(self, role, program, window):
        self.calls+=1
        key=role,program,window
        if key not in self.memo:
            c=self.cases[role]
            case=dict(c,preferred_steps=c["shortest_steps"]+2*window)
            verdict=_bind_2b_private((case,))(self.bank[program])
            if not verdict.safety_verified:
                raise RuntimeError((role,program,verdict.failure_signatures))
            self.memo[key]=verdict.completed
        return self.memo[key]

    def audit(self):
        return [(role,i,w) for role in ROLES for i,p in enumerate(PAIR) for w in (0,1)
                if self.accept(role,p,w)!=(w==i)]


if __name__=="__main__":
    args=list(map(Path,sys.argv[1:]))
    results=prepare(*args)
    lab=Lab(args[-1],"development")
    results.update(mismatches=lab.audit(),checks=lab.calls)
    print(json.dumps(results))
