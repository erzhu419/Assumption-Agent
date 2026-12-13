"""Find observable order contrasts without fitting, calling a provider or scoring new data."""
from itertools import permutations, product
from pathlib import Path
from time import perf_counter
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.cepr_drift.query_transfer import controls
from cepr_drift.return_evidence import freeze_condition

SIDES=("raw","revised")


def responses(bank, history):
    return controls(bank,[dict(winner=v) for v in history])


def archive(bank, rows):
    groups={}
    for r in rows:
        future=r.get("actual")
        if not future or future["winner"] not in SIDES:
            continue
        key=(r["batch"],future["batch"])
        order=tuple(a["winner"] for a in r["prior"] if a["winner"] in SIDES)
        summary=dict(prior=order,actual=future["winner"],forecasts=responses(bank,order),
                     reversed_prior=responses(bank,order[::-1]),
                     possible=[dict(order=p,**responses(bank,p)) for p in sorted(set(permutations(order)))])
        if groups.setdefault(key,summary)!=summary:
            raise ValueError("different outcomes or conditions in same input group")
    return [dict(pair=k,**v) for k,v in groups.items()]


def contrasts(bank, limit=6):
    found={}
    for length in range(limit+1):
        for order in product(SIDES,repeat=length):
            predictions=responses(bank,order)
            assert predictions["majority"]==predictions["frozen"]
            for name,side in predictions.items():
                if side!=predictions["frozen"]:
                    found.setdefault(name,dict(prior=order, predictions=predictions,
                        possible_next={u:[k for k,v in predictions.items() if v==u] for u in SIDES}))
    return found


def run(early,late,query,method):
    start=perf_counter()
    source,other,shift,bank=[json.loads(p.read_text()) for p in (early,late,query,method)]
    assert bank==freeze_condition(source)==other["method"]
    panels=dict(warehouse=archive(bank,source["rows"]+other["rows"]),query=archive(bank,shift["rows"]))
    all_groups=[g for panel in panels.values() for g in panel]
    counts={mode:{k:sum(g[mode][k]==g["actual"] for g in all_groups)
                  for k in all_groups[0][mode]} for mode in ("forecasts","reversed_prior")}
    earliest=contrasts(bank)
    return dict(panels=panels,counts=counts,first_differences=earliest,
                observed_conflicts=[g["pair"] for g in all_groups if g["forecasts"]["first"]!=g["forecasts"]["frozen"]],
                seconds=perf_counter()-start)


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
