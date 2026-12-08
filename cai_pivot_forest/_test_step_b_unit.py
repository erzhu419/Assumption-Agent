#!/usr/bin/env python3
"""5-second unit test for Step B: UpstreamPremiseIndex (0% leak), HO imp docking, Depth-3 AND-OR, Macro RSI."""
from __future__ import annotations
import sys, time
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
sys.path.insert(0, str(WT))

from cai_pivot_forest.cai_engine import ForwardHypothesisForest, VariationalSoftQTracker
from cai_pivot_forest.lean_env import (
    discover_inductive_constructors,
    get_initial_state,
    parse_file_preamble_and_theorems,
    verified_sig_as_cached_decl,
)
from cai_pivot_forest.step_b_modules import ProofSubtreeMacroTree, solve_step_b_arm
from cai_pivot_forest.upstream_index import UpstreamPremiseIndex

extra = ("import Init.Grind", "import Init.Omega")

# 1. Test UpstreamPremiseIndex on Array_Lemmas (verify 0% Array.Lemmas leak!)
t0 = time.perf_counter()
meta_a, rows_a = parse_file_preamble_and_theorems("Init/Data/Array/Lemmas.lean", max_cands=30)
up_a = UpstreamPremiseIndex("Init/Data/Array/Lemmas.lean", meta_a["imports"], max_depth=4, max_files=60)
print(f"Array UpstreamIndex built in {(time.perf_counter()-t0)*1e3:.0f}ms: {len(up_a.entries)} theorems from {len(up_a.indexed_modules)} upstream files")
leaked_arr = [e["name"] for e in up_a.entries if any(r["name"] == e["short"] and e["ns"] == "Array" for r in rows_a)]
print("Array target leak check:", leaked_arr)

for tname in ("ne_empty_of_size_pos", "size_pos_of_mem", "exists_mem_of_size_pos", "size_eq_one_iff"):
    r = [x for x in rows_a if x["name"] == tname][0]
    st, _ = get_initial_state(meta_a, extra, r)
    ups = [u["name"] for u in up_a.retrieve(st, k=5, prefer_ns="List")]
    print(f"  {tname:28s} -> top upstream: {ups}")

# Solve 4 Array_Lemmas theorems sequentially to verify Macro RSI lifts & fires on theorem #2..#4!
forest_a = ForwardHypothesisForest(strict_collapse=False)
q_a = VariationalSoftQTracker("variational")
macro_a = ProofSubtreeMacroTree()
for tname in ("ne_empty_of_size_pos", "ne_empty_of_size_eq_add_one", "size_pos_of_mem", "exists_mem_of_size_pos"):
    r = [x for x in rows_a if x["name"] == tname][0]
    st, _ = get_initial_state(meta_a, extra, r)
    ok, win, calls, l_ms, p_ms, carved = solve_step_b_arm(
        "M6", meta_a, extra, r, st, {}, forest_a, q_a, up_a, macro_a, True, True, use_macro_rsi=True
    )
    print(f"  SOLVE {tname:28s} -> ok={ok} calls={calls} carved={carved} macro_wins={macro_a.total_macro_wins} | win={str(win)[:90]}")
    if ok and win:
        forest_a.add_verified_theorem(r, st, win)

# 2. Test List_Pairwise HO imp docking on Pairwise.of_map & Pairwise.map (using non-sorry tactic tags!)
meta_p, rows_p = parse_file_preamble_and_theorems("Init/Data/List/Pairwise.lean", max_cands=30)
ctors_p = discover_inductive_constructors(meta_p, extra, ("List.Pairwise",))
forest_p = ForwardHypothesisForest(strict_collapse=False)
q_p = VariationalSoftQTracker("variational")
macro_p = ProofSubtreeMacroTree()
for dep in ("Pairwise.imp", "pairwise_map"):
    rd = [x for x in rows_p if x["name"] == dep][0]
    std, _ = get_initial_state(meta_p, extra, rd)
    forest_p.add_verified_theorem(rd, std, "rfl")
for tname in ("Pairwise.of_map", "Pairwise.map"):
    r = [x for x in rows_p if x["name"] == tname][0]
    st, _ = get_initial_state(meta_p, extra, r)
    ok, win, calls, l_ms, p_ms, carved = solve_step_b_arm(
        "M6", meta_p, extra, r, st, ctors_p, forest_p, q_p, None, macro_p, True, True, use_macro_rsi=True
    )
    print(f"  SOLVE {tname:28s} -> ok={ok} calls={calls} | win={str(win)[:90]}")

# 3. Test List_Sort Depth-3 AND-OR on length_merge
meta_s, rows_s = parse_file_preamble_and_theorems("Init/Data/List/Sort/Lemmas.lean", max_cands=30)
forest_s = ForwardHypothesisForest(strict_collapse=False)
q_s = VariationalSoftQTracker("variational")
macro_s = ProofSubtreeMacroTree()
r_cm = [x for x in rows_s if x["name"] == "cons_merge_cons"][0]
st_cm, _ = get_initial_state(meta_s, extra, r_cm)
forest_s.add_verified_theorem(r_cm, st_cm, "simp [merge]")
r_lm = [x for x in rows_s if x["name"] == "length_merge"][0]
st_lm, _ = get_initial_state(meta_s, extra, r_lm)
ok, win, calls, l_ms, p_ms, carved = solve_step_b_arm(
    "M6", meta_s, extra, r_lm, st_lm, {}, forest_s, q_s, None, macro_s, True, True, use_macro_rsi=True
)
print(f"  SOLVE {'length_merge':28s} -> ok={ok} calls={calls} | win={str(win)[:90]}")
