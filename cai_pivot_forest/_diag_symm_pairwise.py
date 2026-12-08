#!/usr/bin/env python3
"""3-second forensic check: WHY did Perm.symm and Pairwise.and_mem miss in Step A?"""
from __future__ import annotations
import sys
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
sys.path.insert(0, str(WT))

from cai_pivot_forest.cai_engine import (
    ForwardHypothesisForest,
    VariationalSoftQTracker,
    build_multibranch_script,
    find_local_rel_path_tactic,
)
from cai_pivot_forest.lean_env import (
    check_tactic,
    discover_inductive_constructors,
    get_initial_state,
    parse_file_preamble_and_theorems,
    parse_lean_goals,
)

# 1. Check Perm.symm!
meta, rows = parse_file_preamble_and_theorems("Init/Data/List/Perm.lean", max_cands=30)
extra = ("import Init.Grind", "import Init.Omega")
ctors = discover_inductive_constructors(meta, extra, ("List.Perm",))
print("PERM CTORS:", [(c["name"], c["is_nullary"], c["is_trans"]) for c in ctors["Perm"]])
r_symm = [r for r in rows if r["name"] == "Perm.symm"][0]
ok, dt, out, _ = check_tactic(meta, extra, r_symm, "induction h")
goals = parse_lean_goals(out)["goals"]
print(f"Perm.symm after `induction h`: {len(goals)} branches")
for idx, g in enumerate(goals):
    gt = find_local_rel_path_tactic(g, ctors, {}, {}, {})
    print(f"  branch {idx} ({g['case']}): goal={g['goal']} | hyps={g['hyps'][-3:]} | graph={gt}")
mb = build_multibranch_script("induction h", goals, ctors, None, None, True, True, False, False)
ok_mb, _, out_mb, _ = check_tactic(meta, extra, r_symm, mb)
print("Perm.symm mb ok:", ok_mb)
if not ok_mb:
    print("Perm.symm mb ERR:\n" + out_mb[:600])

# 2. Check Pairwise.and_mem!
meta2, rows2 = parse_file_preamble_and_theorems("Init/Data/List/Pairwise.lean", max_cands=30)
ctors2 = discover_inductive_constructors(meta2, extra, ("List.Pairwise",))
r_iff = [r for r in rows2 if r["name"] == "Pairwise.iff_of_mem"][0]
r_am = [r for r in rows2 if r["name"] == "Pairwise.and_mem"][0]
st_iff, _ = get_initial_state(meta2, extra, r_iff)
st_am, _ = get_initial_state(meta2, extra, r_am)
print("\nPairwise.iff_of_mem state:", st_iff["primary_head"], "| goal:", st_iff["goal"])
print("Pairwise.and_mem    state:", st_am["primary_head"], "| goal:", st_am["goal"])
forest2 = ForwardHypothesisForest(strict_collapse=False)
forest2.add_verified_theorem(r_iff, st_iff, "sorry")
from cai_pivot_forest.cai_engine import intersect_forward_backward_pivots
q2 = VariationalSoftQTracker("variational")
inter2 = intersect_forward_backward_pivots(st_am, forest2, q2, use_hard_carve=True)
print("Pairwise.and_mem inter:", inter2)
