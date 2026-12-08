#!/usr/bin/env python3
"""5-second forensic analysis of:
1. Actual Lean 4.35.0 failure error messages across all 5 modules (why NegativeConstraintCarver saw carv=0!)
2. Actual recurring winning proof patterns across all 5 modules (why ProofSubtreeMacroTree had macW=0 on 4/5!)
"""
from __future__ import annotations
import json, re, sys
from collections import Counter
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
sys.path.insert(0, str(WT))

from cai_pivot_forest.lean_env import check_tactic, get_initial_state, parse_file_preamble_and_theorems

# 1. Inspect actual Lean 4.35.0 error strings on typical failing tactics
extra = ("import Init.Grind", "import Init.Omega")
err_samples = [
    ("Init/Data/List/Pairwise.lean", "Pairwise.of_map", ["rfl", "simp_all", "omega", "grind", "constructor", "induction l", "rw [List.pairwise_cons]"]),
    ("Init/Data/List/Perm.lean", "Perm.congr_left", ["rfl", "simp_all", "omega", "grind", "induction h", "cases l₃"]),
    ("Init/Data/List/Sort/Lemmas.lean", "length_merge", ["rfl", "simp_all", "omega", "grind", "constructor", "induction l", "cases s"]),
]
print("=== 1. ACTUAL LEAN 4.35.0 ERROR SIGNATURES ===")
for rel, tname, tacs in err_samples:
    meta, rows = parse_file_preamble_and_theorems(rel, max_cands=30)
    r = [x for x in rows if x["name"] == tname][0]
    for tac in tacs:
        ok, dt, out, to = check_tactic(meta, extra, r, tac)
        first_err = next((ln.strip() for ln in out.splitlines() if "error" in ln or "unsolved" in ln or "failed" in ln or "TIMEOUT" in ln), "NONE")
        next_ln = ""
        lines = out.splitlines()
        for idx, ln in enumerate(lines):
            if "error" in ln and idx + 1 < len(lines):
                next_ln = lines[idx + 1].strip()
                break
        print(f"  {tname:18s} | {tac:26s} -> ok={str(ok):5s} to={str(to):5s} | {first_err[:75]} // {next_ln[:60]}")

# 2. Inspect ALL M6_only wins and recurring patterns in step_b_ablation_report.json
print("\n=== 2. RECURRING WIN PATTERNS IN STEP B REPORT ===")
rep = json.loads((WT / "cai_pivot_forest/step_b_ablation_report.json").read_text())
for mod in ("List_Sublist", "List_Perm", "List_Pairwise", "List_Sort", "Array_Lemmas"):
    print(f"\n--- {mod} (M6={rep[mod]['arms']['M6_TreeRSI']['rate']*100:.1f}%, calls={rep[mod]['arms']['M6_TreeRSI']['calls_per_thm']:.2f}, macW={rep[mod]['arms']['M6_TreeRSI']['macro_wins']}) ---")
    for base in ("B0", "M1", "M4_StepA"):
        wins = rep[mod]["diffs"][f"M6_vs_{base}"]["m6_only_wins"]
        if wins:
            print(f"  vs {base} ({len(wins)} wins):")
            for nm, w in wins[:6]:
                print(f"    {nm:30s} :: {w.splitlines()[0][:90]}")
