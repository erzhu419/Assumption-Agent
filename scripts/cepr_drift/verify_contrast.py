"""Audit procedural questions over all compatible worlds without querying a simulator."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.identification import INITIAL, forecast, compatible, scopes
from cepr_drift.procedure_credit import profile, credit, contrast, contrast_return
from scripts.cepr_drift.replay_credit import frozen_pair


def check(pair):
    counts = Counter()
    plan = contrast(pair)
    for i,m in enumerate(pair):
        for w,(tape,found) in enumerate(profile(m)):
            prior = credit(pair,i,tape)
            if found:
                counts[i,"identified"] += 1
                continue
            state = INITIAL
            for a,v in tape:
                state = compatible(state,a,v)
            more = []
            for left in range(5-len(tape),0,-1):
                a = plan.choose(state,left).action
                if a is None:
                    break
                v = forecast(w,a)
                more.append((a,v))
                state = compatible(state,a,v)
            got = contrast_return(pair,i,tape,tuple(more))
            # Recompute independently from raw actions, never trust a retained world id.
            worlds = [j for j in INITIAL if all(forecast(j,a)==v for a,v in (*tape,*more))]
            assert w in worlds and len(scopes(worlds))>1 and not got.identified
            assert len(tape)+len(more) <= 5
            assert set(got.advantages) == {int(profile(pair[1])[j][1])-int(profile(pair[0])[j][1])
                                         for j in worlds}
            assert set(got.advantages) <= set(prior.advantages)
            counts[i,"extra"] += len(more)
            counts[i,"resolved" if len(got.advantages)==1 else "open"] += 1
    return {f"{k}_{t}":v for (k,t),v in counts.items()}


if __name__ == "__main__":
    print(json.dumps(check(frozen_pair(json.loads(Path(sys.argv[1]).read_text())))))
