"""Recompute pilot decision statistics. Requires Python 3, NumPy and SciPy.
This program only reads the neighboring public_rows.json file.
"""
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from decimal import Decimal
import numpy as np
from scipy.stats import t

def require(condition):
    if not condition:
        raise ValueError("Inconsistent public projection")

rows=json.loads(Path(__file__).with_name("public_rows.json").read_text(encoding="utf-8"))["rows"]
g,b,e="G_11_formal","G_11_demand_blind","NoLLM_Enum"
arms=[g,b,"F_01","H_10","F_00",e]
families=sorted({r["family_id"] for r in rows})
cells={(r["arm"],r["family_id"]):r for r in rows}
require(len(families)==8 and len(cells)==len(rows)==48 and
        set(cells)==set(itertools.product(arms,families)))
live=[r for r in rows if r["llm_calls"]==1]
repairs=[r for r in live if r["arm"] in (g,b,"F_01")]
installed=lambda r:r["status"]=="INSTALLED"
for r in rows:
    require(r["llm_calls"]==int(r["arm"]!=e))
    require((r["layer"]=="ADMITTED")==installed(r))
    require(r["settlement_status"]==(None if r["arm"]==e else
           ("SETTLED_COMMITTED" if installed(r) else "SETTLED_REJECTED")))
    require(r["tokens"]==r["input_tokens"]+r["output_tokens"])
    require(r["U"]==((24 if r["selected"]=="fork_"+r["orientation"] else 12)
                     if installed(r) else 0) and r["expired_count"]==0)
    require(math.isclose(r["G"],r["U"]-r["C"]))
    visible=r["visible_prompt_bytes"]+r["visible_response_bytes"]
    for name,cost in [("C",r["llm_calls"]),("C_tok_provider",r["tokens"]*.0001),
                      ("C_tok_visible",visible*.0001)]:
        require(math.isclose(r[name],cost+.05*r["lean_ops"]))
    require(Decimal(str(r["estimated_usd"]))*1000000==
            10*r["input_tokens"]-9*r["cached_input_tokens"]+60*r["output_tokens"])
totals={}
for a in arms:
    group=[cells[a,f] for f in families]
    totals[a]={k:round(math.fsum(r[k] for r in group),7) for k in
               ("U","C","G","lean_ops","tokens","estimated_usd","wall_seconds","C_tok_provider","C_tok_visible")}
    totals[a]["installed"]=sum(map(installed,group))
ds=[cells[g,f]["U"]-cells[b,f]["U"] for f in families]
n=len(ds)
extreme=sum(abs(sum(x*y for x,y in zip(ds,s)))>=abs(sum(ds))
            for s in itertools.product((-1,1),repeat=n))
mean=float(np.mean(ds))
half=t.ppf(.975,n-1)*np.std(ds,ddof=1)/math.sqrt(n)
boot=np.random.default_rng(20261218).choice(ds,(10000,n)).mean(axis=1)
failed={r["family_id"] for r in rows if any(r["violations"].values())}
require(len(failed)==0)
def stratify(rs):
    return {"calls":len(rs),"installed":sum(map(installed,rs)),
            "targets":len({(r["family_id"],r["selected"]) for r in rs}),
            "installed_targets":len({(r["family_id"],r["selected"]) for r in rs if installed(r)})}
def status(rs):
    counts=Counter(r["status"] for r in rs)
    return {k:counts[k] for k in ("DECLINED_PRE_DISPATCH","DEFERRED_BUDGET","ATTEMPTED",
            "REJECTED_WITH_EVIDENCE","ADMITTED","INSTALLED","UNRESOLVED")}
out=dict(arm_totals=totals,live_terminal_status=status(live),
         enum_terminal_status=status([r for r in rows if not r["llm_calls"]]),
         settlements=dict(Counter(r["settlement_status"] for r in live)),
         live_layers=dict(Counter(r["layer"] for r in live)),
         repair_attempts=stratify(repairs),by_fork_type={k:stratify([r for r in repairs if r["fork_type"]==k])
            for k in ("direct","equality_lifted")},
         exact_guards=sum(r["exact_guard"]==r["selected_guard"] for r in repairs),
         unique_installed_proof_strings=len({r["proof_body_sha256"] for r in repairs if installed(r)}),
         paired_delta_U=dict(zip(families,ds)),mean_delta_U=mean,total_delta_U=sum(ds),
         extreme_flips=extreme,p_sign_flip=extreme/2**n,paired_95_t=[mean-half,mean+half],
         bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
         interactions={k:round(totals[g][k]-totals["H_10"][k]-totals["F_01"][k]+totals["F_00"][k],7)
                       for k in ("U","G","C")},
         failed_families=len(failed),one_sided_95_upper=1-.05**(1/n),
         totals={k:round(math.fsum(r[k] for r in rows),7) for k in
                 ("tokens","estimated_usd","wall_seconds","lean_ops","llm_calls","visible_prompt_bytes",
                  "visible_response_bytes","input_tokens","cached_input_tokens","output_tokens")})
print(json.dumps(out, indent=2, sort_keys=True))
