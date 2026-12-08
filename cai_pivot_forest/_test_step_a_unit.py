#!/usr/bin/env python3
"""3-second unit verification of Step A: `is_trans`, `try have _f0 :=`, `Perm.congr_left`, `Perm.eq_nil`, `Perm.eqv`."""
from __future__ import annotations
import sys
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
sys.path.insert(0, str(WT))

from cai_pivot_forest.cai_engine import (
    ForwardHypothesisForest,
    VariationalSoftQTracker,
    solve_theorem_arm,
)
from cai_pivot_forest.lean_env import (
    discover_inductive_constructors,
    get_initial_state,
    parse_file_preamble_and_theorems,
    check_tactic,
)

meta, rows = parse_file_preamble_and_theorems("Init/Data/List/Perm.lean", max_cands=30)
extra = ("import Init.Grind", "import Init.Omega")
ctors = discover_inductive_constructors(meta, extra, ("List.Perm",))
print("CTORS_FIXED:", [(c["name"], c["is_nullary"], c["is_trans"]) for c in ctors.get("Perm", [])])

# Verify `try have _f0 := ...` works cleanly in Lean 4.35 even if type doesn't match!
row_eq_nil = [r for r in rows if r["name"] == "Perm.eq_nil"][0]
row_len = [r for r in rows if r["name"] == "Perm.length_eq"][0]
row_symm = [r for r in rows if r["name"] == "Perm.symm"][0]
ax_len = row_len["sig"].replace("theorem ", "axiom ", 1)
ax_symm = row_symm["sig"].replace("theorem ", "axiom ", 1)
ok1, dt1, out1, _ = check_tactic(meta, extra, row_eq_nil, "try have _f0 := _b1_Perm_length_eq p; try have _f1 := _b1_Perm_symm p; simp_all", [ax_len, ax_symm])
print("Perm.eq_nil with forward saturation -> ok:", ok1, f"{dt1:.0f}ms")
if not ok1:
    print("OUT:", out1[:300])

# Verify Lean 4 `first | (have _f := ...; simp_all) | ...` isolates type mismatches cleanly!
ok2, dt2, out2, _ = check_tactic(
    meta, extra, row_eq_nil,
    "first | (have _f := _b1_Perm_length_eq l; simp_all) | (have _f := _b1_Perm_length_eq p; simp_all)",
    [ax_len],
)
print("Perm.eq_nil with isolated `first | (have ...)` -> ok:", ok2, f"{dt2:.0f}ms")
if not ok2:
    print("OUT2:", out2[:300])
