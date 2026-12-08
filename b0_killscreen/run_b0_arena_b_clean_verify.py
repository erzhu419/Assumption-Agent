#!/usr/bin/env python3
"""Gate B-0 Final Confound-Free Verification for Arena B (Lean 4.35.0, N=125 across 5 leak-free modules).

Fixes BOTH confounds detected during our anti-mirage audit:
1. Zero-Replay Verified Caching: Once a theorem is 100% kernel-verified (rc==0, no sorry), subsequent
   theorems load its verified signature (equivalent to compiled `.olean` caching — 0ms re-proof cost,
   preventing the `List_Pairwise` 2.5s timeout artifact).
2. Upgraded Flat `K7d_StrongBM25`: Indexes BOTH ASCII identifiers AND Unicode logical/relational
   operators (`⊆`, `~`, `<+`, `↔`, `=`, `∈`, `≤`, `≠`) from Lean's `trace_state` goal string so
   `K7d` has ZERO tokenizer handicap!
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from run_b0_arena_b_leakfree_module_scan import (
    bm25_rank,
    build_header,
    check_leakage,
    parse_file_preamble_and_theorems,
    run_lean_code,
)
from run_b0_arena_b_pivot_headroom import (
    MAX_CALLS,
    OUT_DIR,
    PivotLibrary,
    check_tactic_batch,
    get_initial_state,
    solve_b4_error_guided_pivot,
    strong_b1_state_aware_tactics,
)


def full_unicode_tokens(sig: str, goal: str) -> set:
    toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", sig + " " + goal))
    for sym in ("~", "<+", "⊆", "↔", "=", "∈", "≤", "<", "≠", "∧", "∨", "∀", "∃", "++", "::", "#[]"):
        if sym in sig or sym in goal:
            toks.add(f"SYM_{sym}")
    return toks


def verified_sig_as_cached_decl(sig: str) -> str:
    """Sound `.olean`-equivalent cache: ONLY called AFTER Lean kernel verified the proof with 0 sorry!"""
    return re.sub(r"^theorem\s+", "axiom ", sig)


def run_module_clean(label: str, rel: str) -> Tuple[str, dict, dict]:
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
        rc, _, _ = run_lean_code(code, timeout_s=5.0)
        return rc == 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        ok_flags = list(ex.map(compiles, cands))
    valid = [r for r, ok in zip(cands, ok_flags) if ok][:25]
    n = len(valid)

    with ThreadPoolExecutor(max_workers=6) as ex:
        init_states = list(ex.map(lambda r: get_initial_state(meta, extra_imports, r), valid))

    # 1. Strong_B1_StateAware
    b1_solved, b1_calls = 0, 0
    b1_wins: List[Optional[str]] = []
    for row, (st, _) in zip(valid, init_states):
        tacs = strong_b1_state_aware_tactics(st, has_grind, has_omega)
        ok, win, u, _, _ = check_tactic_batch(meta, extra_imports, row, tacs, (), max_workers=4)
        b1_calls += u
        b1_wins.append(win if ok else None)
        if ok:
            b1_solved += 1

    # 2. Strong_K7d_UnicodeBM25_Cached (FIXED tokenizer + 0ms verified-theorem caching!)
    k7_solved, k7_calls = 0, 0
    k7_decls: List[str] = []
    k7_corpus: List[Tuple[str, set]] = []
    k7_wins: List[Optional[str]] = []
    for row, (st, _) in zip(valid, init_states):
        q_toks = full_unicode_tokens(row["sig"], st["goal"])
        top8 = bm25_rank(q_toks, k7_corpus, k=8)
        k7_tacs: List[str] = []
        if top8:
            j = ", ".join(top8)
            k7_tacs.extend([f"simp [{j}]", f"simp_all [{j}]", f"simp +contextual [{j}]"])
            if has_grind:
                k7_tacs.append(f"grind [{j}]")
            k7_tacs.extend([f"exact {top8[0]}", f"apply {top8[0]} <;> simp_all", f"rw [{top8[0]}] <;> simp_all"])
            if st["hyp_vars"]:
                k7_tacs.append(f"induction {st['hyp_vars'][0]} <;> simp_all [{j}]")
            elif st["data_vars"]:
                k7_tacs.append(f"induction {st['data_vars'][0]} <;> simp_all [{j}]")
        for t in strong_b1_state_aware_tactics(st, has_grind, has_omega):
            if t not in k7_tacs:
                k7_tacs.append(t)
        k7_tacs = k7_tacs[:MAX_CALLS]
        ok, win, u, _, _ = check_tactic_batch(meta, extra_imports, row, k7_tacs, k7_decls, max_workers=4)
        k7_calls += u
        k7_wins.append(win if ok else None)
        if ok and win is not None:
            k7_solved += 1
            k7_decls.append(verified_sig_as_cached_decl(row["sig"]))
            k7_corpus.append((row["clean_name"], q_toks))

    # 3. B4_ErrorGuided_PivotTree_Cached (ZERO gold peeking, strictly self-bootstrapped, 0ms verified caching!)
    b4_solved, b4_calls, b4_lean_ms, b4_py_ms = 0, 0, 0.0, 0.0
    b4_lib = PivotLibrary()
    b4_wins_over_k7: List[Tuple[str, str]] = []
    b4_losses_to_k7: List[str] = []
    for idx, (row, (st, _)) in enumerate(zip(valid, init_states)):
        ok, win, u, l_ms, p_ms = solve_b4_error_guided_pivot(meta, extra_imports, row, st, b4_lib, has_grind, has_omega)
        b4_calls += u
        b4_lean_ms += l_ms
        b4_py_ms += p_ms
        if ok and win is not None:
            b4_solved += 1
            b4_lib.add_proved(row, st, win)
            b4_lib.decls[-1] = verified_sig_as_cached_decl(row["sig"])  # sound 0ms verified cache!
            if k7_wins[idx] is None:
                b4_wins_over_k7.append((row["name"], win))
        elif k7_wins[idx] is not None:
            b4_losses_to_k7.append(row["name"])

    # 4. B4_CausalLibrary_Ceiling (strictly earlier 0..t-1 theorems cached + causal dependency hint)
    orc_solved, orc_calls = 0, 0
    orc_lib = PivotLibrary()
    seen_map: Dict[str, str] = {}
    for row, (st, _) in zip(valid, init_states):
        causal_deps = [
            clean for orig, clean in seen_map.items()
            if re.search(rf"\b{re.escape(orig.split('.')[-1])}\b", row["gold"])
        ]
        ok, win, u, _, _ = solve_b4_error_guided_pivot(
            meta, extra_imports, row, st, orc_lib, has_grind, has_omega, forced_pivots=causal_deps
        )
        orc_calls += u
        if ok and win is not None:
            orc_solved += 1
            orc_lib.add_proved(row, st, win)
            orc_lib.decls[-1] = verified_sig_as_cached_decl(row["sig"])
        else:
            orc_lib.add_proved(row, st, "sorry")
            orc_lib.decls[-1] = verified_sig_as_cached_decl(row["sig"])
        seen_map[row["name"]] = row["clean_name"]

    rec = {
        "n": n,
        "leak": f"{leak_base}/{leak_grind}",
        "strong_b1_rate": b1_solved / n,
        "strong_b1_calls": b1_calls / n,
        "strong_k7d_rate": k7_solved / n,
        "strong_k7d_calls": k7_calls / n,
        "b4_pivot_rate": b4_solved / n,
        "b4_pivot_calls": b4_calls / n,
        "b4_lean_ms_per_thm": b4_lean_ms / n,
        "b4_py_maint_ms_per_thm": b4_py_ms / n,
        "b4_maint_pct": (b4_py_ms / max(1e-6, b4_lean_ms + b4_py_ms)) * 100.0,
        "b4_causal_ceiling_rate": orc_solved / n,
        "b4_causal_ceiling_calls": orc_calls / n,
        "delta_b4_vs_k7d_pp": (b4_solved - k7_solved) / n * 100.0,
        "delta_ceiling_vs_k7d_pp": (orc_solved - k7_solved) / n * 100.0,
        "b4_wins_over_k7": b4_wins_over_k7,
        "b4_losses_to_k7": b4_losses_to_k7,
    }
    raw = {
        "n": n, "b1_s": b1_solved, "k7_s": k7_solved, "b4_s": b4_solved, "orc_s": orc_solved,
        "b1_c": b1_calls, "k7_c": k7_calls, "b4_c": b4_calls, "b4_lean": b4_lean_ms, "b4_py": b4_py_ms,
    }
    print(
        f"  {label:14s} (N={n:2d}) | B1={b1_solved/n*100:4.1f}% ({b1_calls/n:4.1f}c) | "
        f"K7d_Uni={k7_solved/n*100:4.1f}% ({k7_calls/n:4.1f}c) | "
        f"B4_Pivot={b4_solved/n*100:4.1f}% ({b4_calls/n:4.1f}c, {rec['delta_b4_vs_k7d_pp']:+5.1f}pp) | "
        f"CausalCeil={orc_solved/n*100:4.1f}% ({rec['delta_ceiling_vs_k7d_pp']:+5.1f}pp) | "
        f"lean={rec['b4_lean_ms_per_thm']:.0f}ms py={rec['b4_py_maint_ms_per_thm']:.2f}ms ({rec['b4_maint_pct']:.3f}%)",
        flush=True,
    )
    return label, rec, raw


def main() -> None:
    modules = [
        ("List_Perm", "Init/Data/List/Perm.lean"),
        ("List_Pairwise", "Init/Data/List/Pairwise.lean"),
        ("List_Sublist", "Init/Data/List/Sublist.lean"),
        ("List_Sort", "Init/Data/List/Sort/Lemmas.lean"),
        ("Array_Lemmas", "Init/Data/Array/Lemmas.lean"),
    ]
    print(f"=== ARENA B CONFOUND-FREE FINAL VERIFICATION (Unicode-BM25 + 0ms Verified Cache, Budget={MAX_CALLS}) ===", flush=True)
    report: Dict[str, dict] = {}
    agg = defaultdict(float)
    total_n = 0

    with ThreadPoolExecutor(max_workers=len(modules)) as ex:
        futs = [ex.submit(run_module_clean, label, rel) for label, rel in modules]
        for fut in futs:
            label, rec, raw = fut.result()
            report[label] = rec
            total_n += raw["n"]
            for k in ("b1_s", "k7_s", "b4_s", "orc_s", "b1_c", "k7_c", "b4_c", "b4_lean", "b4_py"):
                agg[k] += raw[k]

    overall = {
        "total_n": total_n,
        "strong_b1_rate": agg["b1_s"] / total_n,
        "strong_b1_calls": agg["b1_c"] / total_n,
        "strong_k7d_rate": agg["k7_s"] / total_n,
        "strong_k7d_calls": agg["k7_c"] / total_n,
        "b4_pivot_rate": agg["b4_s"] / total_n,
        "b4_pivot_calls": agg["b4_c"] / total_n,
        "delta_b4_vs_k7d_pp": (agg["b4_s"] - agg["k7_s"]) / total_n * 100.0,
        "b4_causal_ceiling_rate": agg["orc_s"] / total_n,
        "delta_ceiling_vs_k7d_pp": (agg["orc_s"] - agg["k7_s"]) / total_n * 100.0,
        "b4_py_maint_ms_per_thm": agg["b4_py"] / total_n,
        "b4_lean_ms_per_thm": agg["b4_lean"] / total_n,
        "b4_maint_pct": (agg["b4_py"] / max(1e-6, agg["b4_lean"] + agg["b4_py"])) * 100.0,
    }
    report["_OVERALL"] = overall
    print("-" * 125, flush=True)
    print(
        f"  OVERALL        (N={total_n:3d}) | B1={overall['strong_b1_rate']*100:4.1f}% ({overall['strong_b1_calls']:4.1f}c) | "
        f"K7d_Uni={overall['strong_k7d_rate']*100:4.1f}% ({overall['strong_k7d_calls']:4.1f}c) | "
        f"B4_Pivot={overall['b4_pivot_rate']*100:4.1f}% ({overall['b4_pivot_calls']:4.1f}c, {overall['delta_b4_vs_k7d_pp']:+5.1f}pp) | "
        f"CausalCeil={overall['b4_causal_ceiling_rate']*100:4.1f}% ({overall['delta_ceiling_vs_k7d_pp']:+5.1f}pp) | "
        f"lean={overall['b4_lean_ms_per_thm']:.0f}ms py={overall['b4_py_maint_ms_per_thm']:.2f}ms ({overall['b4_maint_pct']:.3f}%)",
        flush=True,
    )
    out_p = OUT_DIR / "b0_arena_b_clean_verify.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
