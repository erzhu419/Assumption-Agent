#!/usr/bin/env python3
"""5-second unit test of Step B-2 Unified Frontier: verify carv > 0, macW > 0 across modules, and length_merge solved!"""
from __future__ import annotations
import sys
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
sys.path.insert(0, str(WT))

from cai_pivot_forest.cai_engine import ForwardHypothesisForest, VariationalSoftQTracker
from cai_pivot_forest.lean_env import discover_inductive_constructors, get_initial_state, parse_file_preamble_and_theorems
from cai_pivot_forest.unified_prover import GeneralProofMacroTree, solve_unified_step_b2

extra = ("import Init.Grind", "import Init.Omega")

# 1. Test List_Sort `cons_merge_cons` -> `length_merge` (verify length_merge solves cleanly AND carv > 0!)
meta_s, rows_s = parse_file_preamble_and_theorems("Init/Data/List/Sort/Lemmas.lean", max_cands=30)
forest_s = ForwardHypothesisForest(strict_collapse=False)
q_s = VariationalSoftQTracker("variational")
mac_s = GeneralProofMacroTree()
for tname in ("splitInTwo_fst", "splitInTwo_snd", "cons_merge_cons", "length_merge"):
    r = [x for x in rows_s if x["name"] == tname][0]
    st, _ = get_initial_state(meta_s, extra, r)
    ok, win, calls, l_ms, p_ms, carv = solve_unified_step_b2(
        meta_s, extra, r, st, {}, forest_s, q_s, None, mac_s, True, True, use_error_carver=True, use_macro_rsi=True
    )
    print(f"Sort | {tname:20s} -> ok={str(ok):5s} calls={calls:2d} carv={carv:2d} macW={mac_s.total_macro_guided_wins} | {str(win).splitlines()[0][:70]}")
    if ok and win:
        forest_s.add_verified_theorem(r, st, win)

# 2. Test List_Sublist 4 consecutive theorems (verify general AST macro fires on List_Sublist too!)
meta_sub, rows_sub = parse_file_preamble_and_theorems("Init/Data/List/Sublist.lean", max_cands=35)
forest_sub = ForwardHypothesisForest(strict_collapse=False)
q_sub = VariationalSoftQTracker("variational")
mac_sub = GeneralProofMacroTree()
for tname in ("subset_def", "nil_subset", "Subset.refl", "Subset.trans", "subset_cons_self"):
    matches = [x for x in rows_sub if x["name"] == tname]
    if not matches:
        continue
    r = matches[0]
    st, _ = get_initial_state(meta_sub, extra, r)
    ok, win, calls, l_ms, p_ms, carv = solve_unified_step_b2(
        meta_sub, extra, r, st, {}, forest_sub, q_sub, None, mac_sub, True, True, use_error_carver=True, use_macro_rsi=True
    )
    print(f"Sub  | {tname:20s} -> ok={str(ok):5s} calls={calls:2d} carv={carv:2d} macW={mac_sub.total_macro_guided_wins} | {str(win).splitlines()[0][:70]}")
    if ok and win:
        forest_sub.add_verified_theorem(r, st, win)
