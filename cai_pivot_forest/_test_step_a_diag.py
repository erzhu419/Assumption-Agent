#!/usr/bin/env python3
"""3-second syntax & behavior check for Step A: Forward Fact Saturation (`have`) & Relational Docking."""
from __future__ import annotations
import sys
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
sys.path.insert(0, str(WT))

from cai_pivot_forest.lean_env import (
    discover_inductive_constructors,
    get_initial_state,
    parse_file_preamble_and_theorems,
    check_tactic,
)

meta, rows = parse_file_preamble_and_theorems("Init/Data/List/Perm.lean", max_cands=30)
extra = ("import Init.Grind", "import Init.Omega")
ctors = discover_inductive_constructors(meta, extra, ("List.Perm",))
print("CTORS:", ctors)

# Check trace_state of Perm.symm, Perm.congr_left, Perm.eqv, Perm.eq_nil
wanted = {"Perm.symm", "Perm.congr_left", "Perm.eqv", "Perm.eq_nil", "Perm.length_eq"}
for r in rows:
    if r["name"] in wanted:
        st, _ = get_initial_state(meta, extra, r)
        print(f"\n--- {r['name']} ---")
        print("  hyps:", st["hyps"])
        print("  goal:", st["goal"])
        print("  primary_head:", st["primary_head"], "bin_rel:", st["bin_rel"])
