#!/usr/bin/env python3
"""3-second pure-Python forensic anatomy of why M3 stalled at 49% on the 4 non-Sublist hard modules."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
sys.path.insert(0, str(WT))

from cai_pivot_forest.lean_env import parse_file_preamble_and_theorems

# Read B0 clean verify (has exact causal ceiling & unsolved details) and Gate B-1 report
b1 = json.loads((WT / "cai_pivot_forest/gate_b1_ablation_report.json").read_text())
scan = json.loads((WT / "b0_killscreen/b0_arena_b_leakfree_scan.json").read_text())

modules = [
    ("List_Perm", "Init/Data/List/Perm.lean"),
    ("List_Pairwise", "Init/Data/List/Pairwise.lean"),
    ("List_Sort", "Init/Data/List/Sort/Lemmas.lean"),
    ("Array_Lemmas", "Init/Data/Array/Lemmas.lean"),
]

for label, rel in modules:
    _, rows = parse_file_preamble_and_theorems(rel, max_cands=70)
    print(f"\n================ {label} (M3={b1[label]['arms']['M3']['rate']*100:.1f}%) ================")
    # Print the first 25 extracted theorems' names, gold proof length, and key tactics/primitives used
    for idx, r in enumerate(rows[:32]):
        g = r["gold"].replace("\n", " | ")
        gl = len([x for x in r["gold"].splitlines() if x.strip()])
        # Quick feature tags of what the gold proof actually DOES
        tags = []
        if "have " in g: tags.append("AUX_LEMMA(have)")
        if "induction " in g and "generalizing" in g: tags.append("GEN_IND")
        elif "induction " in g: tags.append("IND")
        if "cases " in g or "match " in g or "rintro" in g: tags.append("CASE_SPLIT")
        if "refine" in g or "⟨" in g: tags.append("CONSTRUCTOR_PAIR")
        if "rw [" in g or "←" in g: tags.append("DIR_RW")
        if "ext" in g: tags.append("EXT")
        if "simpa" in g or "using" in g: tags.append("SIMPA_USING")
        if "trans" in g or "symm" in g: tags.append("REL_CHAIN")
        if ".1" in g or ".2" in g or ".mp" in g or ".mpr" in g: tags.append("IFF_PROJ")
        if ".imp" in g or "fun " in g: tags.append("HO_LAMBDA")
        print(f"  [{idx:02d}] {r['name']:36s} (L={gl:2d}) {','.join(tags):32s} :: {g[:115]}")
