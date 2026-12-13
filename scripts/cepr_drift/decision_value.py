"""Distribution-free vote equivalence and exact two-episode model expectations."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.identification import INITIAL, RULES, WORLDS, compatible, forecast
from cepr_drift.scope_challenge import terms
from cepr_drift.procedure_credit import contrast, contrast_return, credit, estimate, profile
from scripts.cepr_drift.replay_credit import frozen_pair


def counterfactuals(pair):
    plan = contrast(pair)
    for c, method in enumerate(pair):
        for w, (tape, found) in enumerate(profile(method)):
            before = after = credit(pair,c,tape)
            extra = []
            if not found:
                live = INITIAL
                for a,v in tape:
                    live = compatible(live,a,v)
                for n in range(5-len(tape),0,-1):
                    a = plan.choose(live,n).action
                    if a is None:
                        break
                    v = forecast(w,a)
                    extra.append((a,v))
                    live = compatible(live,a,v)
                after = contrast_return(pair,c,tape,tuple(extra))
            arity = len({f for group in terms(WORLDS[w][0],(1,2,4)) for f in group}) if found else None
            votes = dict(weak=before.support, tested=after.support,
                         strict=before.support if 0 not in before.advantages else None,
                         tested_strict=after.support if 0 not in after.advantages else None,
                         coarse=(c if arity>1 else None) if found else 1-c,
                         admission=c if found else 1-c, fixed=None)
            yield c,w,dict(identified=found, cost=len(tape)+found, extra=len(extra), votes=votes)


def two_step(pair):
    data = {(c,w):r for c,w,r in counterfactuals(pair)}
    changes = {tag:sum(row["votes"][tag]!=row["votes"]["weak"] for row in data.values())
               for tag in data[0,0]["votes"]}
    # Conditional on the first rule, the next has a new wiring. Compare unchanged
    # rule, independent rule, and a different rule uniformly without replacement.
    out = {}
    for mode in changes:
        result = {case:Counter() for case in ("repeat","different","independent")}
        for w in INITIAL:
            initial = data[0,w]
            vote = initial["votes"][mode]
            choice = int(estimate([] if vote is None else [vote])[0] > .5)
            for nxt in INITIAL:
                follow = data[choice,nxt]
                alt = data[0,nxt]
                delta = int(follow["identified"])-int(alt["identified"])
                cost = initial["extra"] if mode.startswith("tested") else 0
                values = dict(n=1,first=initial["identified"],second=follow["identified"],
                              switch=choice, gains=delta>0, losses=delta<0,
                              extra=cost, reads=initial["cost"]+cost+follow["cost"])
                result["independent"].update(values)
                k = "repeat" if WORLDS[w][0]==WORLDS[nxt][0] else "different"
                result[k].update(values)
        out[mode] = result
    return dict(vote_changes=changes,pairs=out)


if __name__=="__main__":
    print(json.dumps(two_step(frozen_pair(json.loads(Path(sys.argv[1]).read_text())))))
