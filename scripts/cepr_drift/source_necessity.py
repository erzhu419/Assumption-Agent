"""Interventions on the two empirical priors, holding the method family fixed."""
import gzip
import json
import sys
from pathlib import Path
from time import process_time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.identification import RULES, INITIAL, posterior_weights
from cepr_drift.inquiry import Method
from cepr_drift.procedure_credit import profile, credit
from scripts.cepr_drift.freeze_acquisition import public_sources
from scripts.cepr_drift.replay_credit import frozen_pair


def dual(rule):
    if rule == 0:
        return 0
    return sum((1-((rule >> (7-m))&1))<<m for m in range(8))


def orientations():
    if any(dual(r) not in RULES or dual(dual(r))!=r for r in RULES):
        raise ValueError("invalid dual")
    return tuple(Method(policy="joint", scope_weights=tuple(1+f(r).bit_count() for r in RULES))
                 for f in (dual, int))


def compare(reference, model):
    base = profile(reference)
    new = profile(model)
    return dict(method=model.digest,
                first=new[0][0][0][0], solved=sum(x[1] for x in new),
                readings=sum(len(tape)+solved for tape,solved in new),
                paths_changed=sum(a!=b for (a,_),(b,_) in zip(base,new,strict=True)),
                coverage_changed=sum(x[1]!=y[1] for x,y in zip(base,new,strict=True)))


def examine(legacy, frozen, streams):
    start = process_time()
    sources = public_sources(legacy)
    assert [r["reconstructed_from"] for r in sources] == frozen["source_refs"]
    ref = frozen_pair(frozen)
    result = {}
    for i,name in enumerate(("all", "admitted")):
        def fit(material):
            return Method(policy="joint",scope_weights=posterior_weights(material, bool(i)))
        current = fit(sources)
        assert current.digest == ref[i].digest
        result[name] = dict(base=compare(current,current), uniform=compare(current,fit([])),
                            orientation=compare(current,orientations()[i]),
                            delete=[dict(ref=r["reconstructed_from"], status=r["status"],
                                         **compare(current,fit(sources[:j]+sources[j+1:])))
                                    for j,r in enumerate(sources)])
    # Matching success masks alone cannot establish matching credit. Different
    # actions might leave different comparison intervals on withheld branches.
    masks = lambda m: tuple(solved for _,solved in profile(m))
    controls = (Method(policy="joint"), orientations()[1])
    equivalent = all(masks(a)==masks(b) for a,b in zip(ref,controls,strict=True))
    changes = sum(credit(ref,c,profile(ref[c])[w][0]).support !=
                  credit(controls,c,profile(controls[c])[w][0]).support
                  for w in INITIAL for c in (0,1))
    result["vote_differences"] = changes
    equivalent = equivalent and not changes
    if equivalent:
        with gzip.open(streams/"records.jsonl.gz") as log:
            chosen = {(s,i):d["mixture"]["method"] for s,i,d in
                      map(json.loads,(streams/"choices.jsonl").read_text().splitlines())}
            passed = 0
            for row in map(json.loads,log):
                key = row["stream"], row["step"]
                t = row["trace"]
                if row["arm"]=="flat" or chosen.get(key)!=t["method"]:
                    continue
                chosen.pop(key)
                assert (t["status"]=="admitted") == row["row"]["private_completed_pass"]
                passed += t["status"]=="admitted"
            assert not chosen
        result["implied_successes_if_model_holds"] = passed
    result["uniform_and_dense_equivalent"] = equivalent
    result["cpu_seconds"] = process_time()-start
    return result


if __name__=="__main__":
    print(json.dumps(examine(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()),Path(sys.argv[3]))))
