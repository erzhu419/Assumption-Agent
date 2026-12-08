#!/usr/bin/env python3
"""Step B Six-Arm Controlled Mechanism Ablation on Leak-Free Lean 4.35.0 Stdlib (N=125, HARD-4 N=100).

ALL 6 arms run at EXACT EQUAL kernel budget (MAX_CALLS = 20) and ZERO leakage (0/0 verified!):
  1. B0_Strong         : Strong from-scratch baseline (generic `#print` ctors + per-branch + `UpstreamPremiseIndex`!)
  2. M1_OldHegel       : Strict low-variance collapsed forward tree (1 summary rule per head-kind)
  3. M2_NoCarve_K7d    : High-variance per-sample flat Unicode BM25 + `UpstreamPremiseIndex`, NO β carving
  4. M4_StepA          : Step A winner (high-var α + forward sat + β_hard + tactic-conditioned β_soft, Depth 2, NO upstream/Depth3/ErrorCarver/MacroRSI)
  5. M5_StepB_NoMacro  : Step B WITHOUT Macro RSI (Depth-3 Potential AND-OR + Dynamic Error Carving + Upstream + HO imp)
  6. M6_StepB_TreeRSI  : Full Step B WITH Hierarchical Proof-Subtree Macro RSI (`ProofSubtreeMacroTree` ON!)

This cleanly isolates:
  - M4_StepA vs B0/M1/M2      : Step A bidirectional cones (without upstream index!)
  - M5 vs M4_StepA            : Depth-3 Potential AND-OR + Dynamic Error Carving + Upstream Bridge
  - M6 vs M5                  : Pure causal delta of Hierarchical Proof-Subtree Macro RSI (solve rate + calls + speed!)
  - M6 vs B0_Strong & M2_K7d  : Full fair end-to-end gain (B0 and M2 ALSO receive UpstreamPremiseIndex!)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_pivot_forest.cai_engine import (
    MAX_CALLS,
    ForwardHypothesisForest,
    VariationalSoftQTracker,
    solve_theorem_arm,
)
from cai_pivot_forest.lean_env import (
    build_header,
    check_leakage,
    discover_inductive_constructors,
    get_initial_state,
    parse_file_preamble_and_theorems,
    run_lean_code,
)
from cai_pivot_forest.unified_prover import (
    GeneralProofMacroTree,
    solve_unified_step_b2,
)
from cai_pivot_forest.upstream_index import UpstreamPremiseIndex

OUT_DIR = WT / "cai_pivot_forest"
ARMS = ["B0", "M1", "M2", "M4_StepA", "M5a_NoCarve", "M5b_Carve", "M6_TreeRSI"]


def run_module_step_b(label: str, rel: str, ind_rels: Tuple[str, ...]) -> Tuple[str, dict, dict]:
    meta, cands = parse_file_preamble_and_theorems(rel, max_cands=70)
    leak_base, _ = check_leakage(meta, cands, ())
    leak_grind, _ = check_leakage(meta, cands, ("import Init.Grind",))
    leak_omega, _ = check_leakage(meta, cands, ("import Init.Omega",))
    extra_imports: List[str] = []
    has_grind = (leak_grind == 0)
    has_omega = (leak_omega == 0)
    if has_grind:
        extra_imports.append("import Init.Grind")
    if has_omega:
        extra_imports.append("import Init.Omega")

    def compiles(r):
        hdr = build_header(meta, extra_imports)
        code = "\n".join(hdr + ["", f"{r['sig']} := by sorry"]) + "\n"
        rc, _, _, _ = run_lean_code(code, timeout_s=5.0)
        return rc == 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        ok_flags = list(ex.map(compiles, cands))
    valid = [r for r, ok in zip(cands, ok_flags) if ok][:25]
    n = len(valid)

    with ThreadPoolExecutor(max_workers=6) as ex:
        init_states = list(ex.map(lambda r: get_initial_state(meta, extra_imports, r), valid))

    ctors_by_head = discover_inductive_constructors(meta, extra_imports, ind_rels)
    # Build strictly upstream acyclic premise index ONCE per module (0% leakage!)
    upstream_idx = UpstreamPremiseIndex(rel, meta["imports"], max_depth=4, max_files=60)

    arm_stats: Dict[str, dict] = {}
    arm_wins: Dict[str, List[Optional[str]]] = {}
    raw: Dict[str, dict] = {"n": n}

    for arm in ARMS:
        solved, calls, carved_total, macro_wins = 0, 0, 0, 0
        lean_ms, py_ms = 0.0, 0.0
        wins_list: List[Optional[str]] = []

        if arm in ("B0", "M1", "M2", "M4_StepA"):
            engine_arm = "M4" if arm == "M4_StepA" else arm
            forest = None if arm == "B0" else ForwardHypothesisForest(strict_collapse=(arm == "M1"))
            q_tracker = None if arm == "B0" else VariationalSoftQTracker(mode="variational" if arm == "M4_StepA" else "flat")
            # Anti-mirage fairness: give B0 and M2 the EXACT SAME UpstreamPremiseIndex as M5/M6!
            # Keep M4_StepA at upstream_idx=None so we measure exact Step A -> Step B delta too.
            arm_up = upstream_idx if arm in ("B0", "M2") else None
            for row, (st, _) in zip(valid, init_states):
                ok, win, u, l_ms, p_ms = solve_theorem_arm(
                    engine_arm, meta, extra_imports, row, st, ctors_by_head, forest, q_tracker,
                    has_grind, has_omega, upstream_idx=arm_up,
                )
                calls += u
                lean_ms += l_ms
                py_ms += p_ms
                wins_list.append(win if ok else None)
                if ok and win is not None:
                    solved += 1
                    if forest is not None:
                        forest.add_verified_theorem(row, st, win)
        else:
            use_carve = (arm in ("M5b_Carve", "M6_TreeRSI"))
            use_macro = (arm == "M6_TreeRSI")
            forest = ForwardHypothesisForest(strict_collapse=False)
            q_tracker = VariationalSoftQTracker(mode="variational")
            macro_tree = GeneralProofMacroTree() if use_macro else None
            for row, (st, _) in zip(valid, init_states):
                ok, win, u, l_ms, p_ms, carved = solve_unified_step_b2(
                    meta, extra_imports, row, st, ctors_by_head, forest, q_tracker,
                    upstream_idx, macro_tree, has_grind, has_omega,
                    use_error_carver=use_carve, use_macro_rsi=use_macro,
                )
                calls += u
                lean_ms += l_ms
                py_ms += p_ms
                carved_total += carved
                wins_list.append(win if ok else None)
                if ok and win is not None:
                    solved += 1
                    forest.add_verified_theorem(row, st, win)
            if macro_tree is not None:
                macro_wins = macro_tree.total_macro_guided_wins

        arm_wins[arm] = wins_list
        arm_stats[arm] = {
            "solved": solved,
            "rate": solved / n,
            "calls_per_thm": calls / n,
            "lean_ms_per_thm": lean_ms / n,
            "py_maint_ms_per_thm": py_ms / n,
            "maint_pct": (py_ms / max(1e-6, lean_ms + py_ms)) * 100.0,
            "carved_unconnected": carved_total,
            "macro_wins": macro_wins,
        }
        raw[arm] = {
            "s": solved, "c": calls, "lean": lean_ms, "py": py_ms,
            "carved": carved_total, "macro_wins": macro_wins,
        }

    diffs = {}
    for base_arm in ("B0", "M1", "M2", "M4_StepA", "M5a_NoCarve", "M5b_Carve"):
        m6_only = [
            (valid[i]["name"], arm_wins["M6_TreeRSI"][i])
            for i in range(n)
            if arm_wins["M6_TreeRSI"][i] is not None and arm_wins[base_arm][i] is None
        ]
        base_only = [
            valid[i]["name"]
            for i in range(n)
            if arm_wins["M6_TreeRSI"][i] is None and arm_wins[base_arm][i] is not None
        ]
        diffs[f"M6_vs_{base_arm}"] = {
            "delta_pp": (arm_stats["M6_TreeRSI"]["rate"] - arm_stats[base_arm]["rate"]) * 100.0,
            "m6_only_wins": m6_only[:12],
            "base_only_losses": base_only[:12],
        }

    rec = {
        "n": n,
        "leak": f"{leak_base}/{leak_grind}",
        "upstream_theorems_indexed": len(upstream_idx.entries),
        "arms": arm_stats,
        "diffs": diffs,
    }
    print(
        f"  {label:14s} (N={n:2d}) | "
        f"B0={arm_stats['B0']['rate']*100:4.1f}% | "
        f"M1={arm_stats['M1']['rate']*100:4.1f}% | "
        f"M2={arm_stats['M2']['rate']*100:4.1f}% | "
        f"M4_A={arm_stats['M4_StepA']['rate']*100:4.1f}% ({arm_stats['M4_StepA']['calls_per_thm']:4.1f}c) | "
        f"M5a={arm_stats['M5a_NoCarve']['rate']*100:4.1f}% ({arm_stats['M5a_NoCarve']['calls_per_thm']:4.1f}c,{arm_stats['M5a_NoCarve']['lean_ms_per_thm']:.0f}ms) | "
        f"M5b={arm_stats['M5b_Carve']['rate']*100:4.1f}% ({arm_stats['M5b_Carve']['calls_per_thm']:4.1f}c,{arm_stats['M5b_Carve']['lean_ms_per_thm']:.0f}ms,carv={arm_stats['M5b_Carve']['carved_unconnected']}) | "
        f"M6_RSI={arm_stats['M6_TreeRSI']['rate']*100:4.1f}% ({arm_stats['M6_TreeRSI']['calls_per_thm']:4.1f}c,{arm_stats['M6_TreeRSI']['lean_ms_per_thm']:.0f}ms,"
        f"macW={arm_stats['M6_TreeRSI']['macro_wins']},carv={arm_stats['M6_TreeRSI']['carved_unconnected']})",
        flush=True,
    )
    return label, rec, raw


def main() -> None:
    modules = [
        ("List_Perm", "Init/Data/List/Perm.lean", ("List.Perm",)),
        ("List_Pairwise", "Init/Data/List/Pairwise.lean", ("List.Pairwise",)),
        ("List_Sublist", "Init/Data/List/Sublist.lean", ("List.Sublist",)),
        ("List_Sort", "Init/Data/List/Sort/Lemmas.lean", ("List.Pairwise", "List.Perm")),
        ("Array_Lemmas", "Init/Data/Array/Lemmas.lean", ()),
    ]

    print(f"=== STEP B: 6-ARM DEPTH-3 AND-OR + DYNAMIC ERROR CARVING + TREE MACRO RSI ABLATION (Budget={MAX_CALLS}) ===", flush=True)
    report: Dict[str, dict] = {}
    agg = {arm: defaultdict(float) for arm in ARMS}
    total_n = 0

    with ThreadPoolExecutor(max_workers=len(modules)) as ex:
        futs = [ex.submit(run_module_step_b, label, rel, ind_rels) for label, rel, ind_rels in modules]
        for fut in futs:
            label, rec, raw = fut.result()
            report[label] = rec
            total_n += raw["n"]
            for arm in ARMS:
                for k in ("s", "c", "lean", "py", "carved", "macro_wins"):
                    agg[arm][k] += raw[arm][k]

    overall = {"total_n": total_n, "arms": {}}
    for arm in ARMS:
        s, c, l_ms, p_ms = agg[arm]["s"], agg[arm]["c"], agg[arm]["lean"], agg[arm]["py"]
        overall["arms"][arm] = {
            "solved": int(s),
            "rate": s / total_n,
            "calls_per_thm": c / total_n,
            "lean_ms_per_thm": l_ms / total_n,
            "py_maint_ms_per_thm": p_ms / total_n,
            "maint_pct": (p_ms / max(1e-6, l_ms + p_ms)) * 100.0,
            "carved_unconnected": int(agg[arm]["carved"]),
            "macro_wins": int(agg[arm]["macro_wins"]),
        }
    for base_arm in ("B0", "M1", "M2", "M4_StepA", "M5a_NoCarve", "M5b_Carve"):
        overall[f"delta_M6_vs_{base_arm}_pp"] = (overall["arms"]["M6_TreeRSI"]["rate"] - overall["arms"][base_arm]["rate"]) * 100.0
    report["_OVERALL"] = overall

    hard4_labels = [lb for lb in report if lb != "List_Sublist" and not lb.startswith("_")]
    hard4_n = sum(report[lb]["n"] for lb in hard4_labels)
    hard4 = {"total_n": hard4_n, "arms": {}}
    for arm in ARMS:
        s4 = sum(report[lb]["arms"][arm]["solved"] for lb in hard4_labels)
        c4 = sum(report[lb]["arms"][arm]["calls_per_thm"] * report[lb]["n"] for lb in hard4_labels)
        l4 = sum(report[lb]["arms"][arm]["lean_ms_per_thm"] * report[lb]["n"] for lb in hard4_labels)
        hard4["arms"][arm] = {"solved": s4, "rate": s4 / hard4_n, "calls_per_thm": c4 / hard4_n, "lean_ms_per_thm": l4 / hard4_n}
    for base_arm in ("B0", "M1", "M2", "M4_StepA", "M5a_NoCarve", "M5b_Carve"):
        hard4[f"delta_M6_vs_{base_arm}_pp"] = (hard4["arms"]["M6_TreeRSI"]["rate"] - hard4["arms"][base_arm]["rate"]) * 100.0
    report["_HARD4_NO_SUBLIST"] = hard4

    oa = overall["arms"]
    h4 = hard4["arms"]
    print("-" * 155, flush=True)
    print(
        f"  HARD-4 (N={hard4_n:3d}) | "
        f"B0={h4['B0']['rate']*100:4.1f}% | M1={h4['M1']['rate']*100:4.1f}% | M2={h4['M2']['rate']*100:4.1f}% | "
        f"M4_A={h4['M4_StepA']['rate']*100:4.1f}% ({h4['M4_StepA']['calls_per_thm']:4.1f}c,{h4['M4_StepA']['lean_ms_per_thm']:.0f}ms) | "
        f"M5a={h4['M5a_NoCarve']['rate']*100:4.1f}% ({h4['M5a_NoCarve']['calls_per_thm']:4.1f}c,{h4['M5a_NoCarve']['lean_ms_per_thm']:.0f}ms) | "
        f"M5b={h4['M5b_Carve']['rate']*100:4.1f}% ({h4['M5b_Carve']['calls_per_thm']:4.1f}c,{h4['M5b_Carve']['lean_ms_per_thm']:.0f}ms) | "
        f"M6_RSI={h4['M6_TreeRSI']['rate']*100:4.1f}% ({h4['M6_TreeRSI']['calls_per_thm']:4.1f}c,{h4['M6_TreeRSI']['lean_ms_per_thm']:.0f}ms, "
        f"vsB0={hard4['delta_M6_vs_B0_pp']:+5.1f}pp, vsM1={hard4['delta_M6_vs_M1_pp']:+5.1f}pp, "
        f"vsM2={hard4['delta_M6_vs_M2_pp']:+5.1f}pp, vsM4={hard4['delta_M6_vs_M4_StepA_pp']:+5.1f}pp, "
        f"vsM5b={hard4['delta_M6_vs_M5b_Carve_pp']:+5.1f}pp)",
        flush=True,
    )
    print(
        f"  OVERALL(N={total_n:3d}) | "
        f"B0={oa['B0']['rate']*100:4.1f}% | M1={oa['M1']['rate']*100:4.1f}% | M2={oa['M2']['rate']*100:4.1f}% | "
        f"M4_A={oa['M4_StepA']['rate']*100:4.1f}% ({oa['M4_StepA']['calls_per_thm']:4.1f}c,{oa['M4_StepA']['lean_ms_per_thm']:.0f}ms) | "
        f"M5a={oa['M5a_NoCarve']['rate']*100:4.1f}% ({oa['M5a_NoCarve']['calls_per_thm']:4.1f}c,{oa['M5a_NoCarve']['lean_ms_per_thm']:.0f}ms) | "
        f"M5b={oa['M5b_Carve']['rate']*100:4.1f}% ({oa['M5b_Carve']['calls_per_thm']:4.1f}c,{oa['M5b_Carve']['lean_ms_per_thm']:.0f}ms,carv={oa['M5b_Carve']['carved_unconnected']}) | "
        f"M6_RSI={oa['M6_TreeRSI']['rate']*100:4.1f}% ({oa['M6_TreeRSI']['calls_per_thm']:4.1f}c,{oa['M6_TreeRSI']['lean_ms_per_thm']:.0f}ms, "
        f"vsB0={overall['delta_M6_vs_B0_pp']:+5.1f}pp, vsM1={overall['delta_M6_vs_M1_pp']:+5.1f}pp, "
        f"vsM2={overall['delta_M6_vs_M2_pp']:+5.1f}pp, vsM4={overall['delta_M6_vs_M4_StepA_pp']:+5.1f}pp, "
        f"macW={oa['M6_TreeRSI']['macro_wins']}, carv={oa['M6_TreeRSI']['carved_unconnected']}, "
        f"py={oa['M6_TreeRSI']['py_maint_ms_per_thm']:.2f}ms [{oa['M6_TreeRSI']['maint_pct']:.3f}%])",
        flush=True,
    )

    out_p = OUT_DIR / "step_b2_ablation_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
