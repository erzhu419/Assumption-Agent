#!/usr/bin/env python3
"""Gate B-1 Five-Arm Mechanism Kill-Test on Leak-Free Lean 4.35.0 Stdlib (N=125 across 5 modules).

Compares ALL 5 arms at EXACT EQUAL kernel budget (MAX_CALLS = 20), IDENTICAL `#print` constructor
reflection, IDENTICAL per-branch residual decomposition, and IDENTICAL Stage-0 action-prior anchoring:
  1. B0_Strong_FromScratch     : Upgraded from-scratch prover (no continual memory)
  2. M1_StrictForward_OldHegel : Low-variance collapsed forward tree (1 strict summary per head-kind)
  3. M2_HighVar_NoCarve_K7d    : High-variance per-sample memory, flat Unicode BM25, NO β_hard / β_soft
  4. M3_HighVar_OptimisticBeta : High-variance α + β_hard + Optimistic Max Backup (Levine Sec 2.3 Eq. 7)
  5. M4_CAI_Bidirectional      : High-variance MaxEnt α + β_hard + Variational Soft-Bellman β_soft (Levine Sec 3.2 Eq. 15/19)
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

OUT_DIR = WT / "cai_pivot_forest"
ARMS = ["B0", "M1", "M2", "M3", "M4"]


def run_module_ablation(label: str, rel: str, ind_rels: Tuple[str, ...]) -> Tuple[str, dict, dict]:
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

    # Generic Lean `#print` inductive constructor discovery (shared equally across ALL 5 arms!)
    ctors_by_head = discover_inductive_constructors(meta, extra_imports, ind_rels)

    arm_stats: Dict[str, dict] = {}
    arm_wins: Dict[str, List[Optional[str]]] = {}
    raw: Dict[str, dict] = {"n": n}

    for arm in ARMS:
        if arm == "B0":
            forest = None
            q_tracker = None
        elif arm == "M1":
            forest = ForwardHypothesisForest(strict_collapse=True)
            q_tracker = VariationalSoftQTracker(mode="flat")
        elif arm == "M2":
            forest = ForwardHypothesisForest(strict_collapse=False)
            q_tracker = VariationalSoftQTracker(mode="flat")
        elif arm == "M3":
            forest = ForwardHypothesisForest(strict_collapse=False)
            q_tracker = VariationalSoftQTracker(mode="optimistic")
        else:  # M4
            forest = ForwardHypothesisForest(strict_collapse=False)
            q_tracker = VariationalSoftQTracker(mode="variational")

        solved, calls = 0, 0
        lean_ms, py_ms = 0.0, 0.0
        wins_list: List[Optional[str]] = []

        for row, (st, _) in zip(valid, init_states):
            ok, win, u, l_ms, p_ms = solve_theorem_arm(
                arm, meta, extra_imports, row, st, ctors_by_head, forest, q_tracker, has_grind, has_omega
            )
            calls += u
            lean_ms += l_ms
            py_ms += p_ms
            wins_list.append(win if ok else None)
            if ok and win is not None:
                solved += 1
                if forest is not None:
                    forest.add_verified_theorem(row, st, win)

        pruned_count = 0
        if q_tracker is not None and arm == "M4" and forest is not None:
            pruned_count = q_tracker.count_suppressed_grind([e["name"] for e in forest.entries])

        arm_wins[arm] = wins_list
        arm_stats[arm] = {
            "solved": solved,
            "rate": solved / n,
            "calls_per_thm": calls / n,
            "lean_ms_per_thm": lean_ms / n,
            "py_maint_ms_per_thm": py_ms / n,
            "maint_pct": (py_ms / max(1e-6, lean_ms + py_ms)) * 100.0,
            "pruned_pivots": pruned_count,
        }
        raw[arm] = {"s": solved, "c": calls, "lean": lean_ms, "py": py_ms, "pruned": pruned_count}

    # Forensic win/loss diffs of M4 vs M1, M2, M3, B0
    diffs = {}
    for base_arm in ("B0", "M1", "M2", "M3"):
        m4_only = [
            (valid[i]["name"], arm_wins["M4"][i])
            for i in range(n)
            if arm_wins["M4"][i] is not None and arm_wins[base_arm][i] is None
        ]
        base_only = [
            valid[i]["name"]
            for i in range(n)
            if arm_wins["M4"][i] is None and arm_wins[base_arm][i] is not None
        ]
        diffs[f"M4_vs_{base_arm}"] = {
            "delta_pp": (arm_stats["M4"]["rate"] - arm_stats[base_arm]["rate"]) * 100.0,
            "m4_only_wins": m4_only[:12],
            "base_only_losses": base_only[:12],
        }

    rec = {
        "n": n,
        "leak": f"{leak_base}/{leak_grind}",
        "discovered_ctors": {k: [c["name"] for c in v] for k, v in ctors_by_head.items()},
        "arms": arm_stats,
        "diffs": diffs,
    }
    print(
        f"  {label:14s} (N={n:2d}) | "
        f"B0={arm_stats['B0']['rate']*100:4.1f}% ({arm_stats['B0']['calls_per_thm']:4.1f}c) | "
        f"M1_OldHegel={arm_stats['M1']['rate']*100:4.1f}% ({arm_stats['M1']['calls_per_thm']:4.1f}c) | "
        f"M2_NoCarve={arm_stats['M2']['rate']*100:4.1f}% ({arm_stats['M2']['calls_per_thm']:4.1f}c) | "
        f"M3_OptBeta={arm_stats['M3']['rate']*100:4.1f}% ({arm_stats['M3']['calls_per_thm']:4.1f}c) | "
        f"M4_CAI={arm_stats['M4']['rate']*100:4.1f}% ({arm_stats['M4']['calls_per_thm']:4.1f}c, "
        f"vsM1={diffs['M4_vs_M1']['delta_pp']:+5.1f}pp, vsM2={diffs['M4_vs_M2']['delta_pp']:+5.1f}pp, "
        f"pruned={arm_stats['M4']['pruned_pivots']}, py={arm_stats['M4']['py_maint_ms_per_thm']:.2f}ms)",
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

    print(f"=== GATE B-1: 5-ARM CONTROL-AS-INFERENCE MECHANISM ABLATION (Lean 4.35.0, Budget={MAX_CALLS}) ===", flush=True)
    report: Dict[str, dict] = {}
    agg = {arm: defaultdict(float) for arm in ARMS}
    total_n = 0

    with ThreadPoolExecutor(max_workers=len(modules)) as ex:
        futs = [ex.submit(run_module_ablation, label, rel, ind_rels) for label, rel, ind_rels in modules]
        for fut in futs:
            label, rec, raw = fut.result()
            report[label] = rec
            total_n += raw["n"]
            for arm in ARMS:
                for k in ("s", "c", "lean", "py", "pruned"):
                    agg[arm][k] += raw[arm][k]

    overall = {"total_n": total_n, "arms": {}}
    for arm in ARMS:
        s = agg[arm]["s"]
        c = agg[arm]["c"]
        l_ms = agg[arm]["lean"]
        p_ms = agg[arm]["py"]
        overall["arms"][arm] = {
            "solved": int(s),
            "rate": s / total_n,
            "calls_per_thm": c / total_n,
            "lean_ms_per_thm": l_ms / total_n,
            "py_maint_ms_per_thm": p_ms / total_n,
            "maint_pct": (p_ms / max(1e-6, l_ms + p_ms)) * 100.0,
            "pruned_pivots": int(agg[arm]["pruned"]),
        }
    for base_arm in ("B0", "M1", "M2", "M3"):
        overall[f"delta_M4_vs_{base_arm}_pp"] = (overall["arms"]["M4"]["rate"] - overall["arms"][base_arm]["rate"]) * 100.0
    report["_OVERALL"] = overall

    # Also compute exact Non-Sublist 4-Hard-Module Subtotal (N=100) so we NEVER hide behind List_Sublist!
    hard4_labels = [lb for lb in report if lb != "List_Sublist" and not lb.startswith("_")]
    hard4_n = sum(report[lb]["n"] for lb in hard4_labels)
    hard4 = {"total_n": hard4_n, "arms": {}}
    for arm in ARMS:
        s4 = sum(report[lb]["arms"][arm]["solved"] for lb in hard4_labels)
        c4 = sum(report[lb]["arms"][arm]["calls_per_thm"] * report[lb]["n"] for lb in hard4_labels)
        l4 = sum(report[lb]["arms"][arm]["lean_ms_per_thm"] * report[lb]["n"] for lb in hard4_labels)
        hard4["arms"][arm] = {"solved": s4, "rate": s4 / hard4_n, "calls_per_thm": c4 / hard4_n, "lean_ms_per_thm": l4 / hard4_n}
    for base_arm in ("B0", "M1", "M2", "M3"):
        hard4[f"delta_M4_vs_{base_arm}_pp"] = (hard4["arms"]["M4"]["rate"] - hard4["arms"][base_arm]["rate"]) * 100.0
    report["_HARD4_NO_SUBLIST"] = hard4

    oa = overall["arms"]
    h4 = hard4["arms"]
    print("-" * 140, flush=True)
    print(
        f"  HARD-4 (N={hard4_n:3d}) | "
        f"B0={h4['B0']['rate']*100:4.1f}% ({h4['B0']['calls_per_thm']:4.1f}c) | "
        f"M1_OldHegel={h4['M1']['rate']*100:4.1f}% ({h4['M1']['calls_per_thm']:4.1f}c) | "
        f"M2_NoCarve={h4['M2']['rate']*100:4.1f}% ({h4['M2']['calls_per_thm']:4.1f}c) | "
        f"M3_OptBeta={h4['M3']['rate']*100:4.1f}% ({h4['M3']['calls_per_thm']:4.1f}c) | "
        f"M4_CAI={h4['M4']['rate']*100:4.1f}% ({h4['M4']['calls_per_thm']:4.1f}c, "
        f"vsB0={hard4['delta_M4_vs_B0_pp']:+5.1f}pp, vsM1={hard4['delta_M4_vs_M1_pp']:+5.1f}pp, "
        f"vsM2={hard4['delta_M4_vs_M2_pp']:+5.1f}pp, vsM3={hard4['delta_M4_vs_M3_pp']:+5.1f}pp)",
        flush=True,
    )
    print(
        f"  OVERALL(N={total_n:3d}) | "
        f"B0={oa['B0']['rate']*100:4.1f}% ({oa['B0']['calls_per_thm']:4.1f}c) | "
        f"M1_OldHegel={oa['M1']['rate']*100:4.1f}% ({oa['M1']['calls_per_thm']:4.1f}c) | "
        f"M2_NoCarve={oa['M2']['rate']*100:4.1f}% ({oa['M2']['calls_per_thm']:4.1f}c) | "
        f"M3_OptBeta={oa['M3']['rate']*100:4.1f}% ({oa['M3']['calls_per_thm']:4.1f}c) | "
        f"M4_CAI={oa['M4']['rate']*100:4.1f}% ({oa['M4']['calls_per_thm']:4.1f}c, "
        f"vsB0={overall['delta_M4_vs_B0_pp']:+5.1f}pp, vsM1={overall['delta_M4_vs_M1_pp']:+5.1f}pp, "
        f"vsM2={overall['delta_M4_vs_M2_pp']:+5.1f}pp, vsM3={overall['delta_M4_vs_M3_pp']:+5.1f}pp, "
        f"py={oa['M4']['py_maint_ms_per_thm']:.2f}ms [{oa['M4']['maint_pct']:.3f}%])",
        flush=True,
    )

    out_p = OUT_DIR / "step_a_ablation_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
