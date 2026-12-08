#!/usr/bin/env python3
"""Stage 2A Decisive Control Runner (`A9`) on Dev Modules (`N = 125`, 100% Replay-Certified, Three-Ledger!).

Features:
  - ZERO `axiom` caching; every arm runs standalone clean-environment `certify_full_arm_replay` (`G0` check!).
  - Exact Three-Ledger reporting:
      1. `capped_time_ms` / `wall_clock_ms` (PRIMARY: true monotonic wall-clock; failures assigned `wall_cap_ms`)
      2. `launched_calls` (counted at submission incl. parallel tails)
      3. `atoms_submitted` / `atoms_on_winning_path`
  - Supports BOTH `persistent` (`lean --server` pool) and `subprocess` backends (`--backend`).
  - Saves COMPLETE attempt histories, every winning proof, replay receipts, and synthesized macro provenance!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_v2.lean_backend import (
    LeanVerifierBackend,
    build_header,
    certify_full_arm_replay,
    get_initial_state,
    parse_file_preamble_and_theorems,
    reflect_types_and_relations,
    select_safe_extra_imports,
)
from cai_v2.prover_engine import PRESET_ARMS, UnifiedProverSession
from cai_v2.upstream_dag import UpstreamDAGIndex

DEV_MODULES: List[Tuple[str, str]] = [
    ("List_Sublist", "Init/Data/List/Sublist.lean"),
    ("Array_Lemmas", "Init/Data/Array/Lemmas.lean"),
    ("List_Perm", "Init/Data/List/Perm.lean"),
    ("List_Sort", "Init/Data/List/Sort/Lemmas.lean"),
    ("List_Pairwise", "Init/Data/List/Pairwise.lean"),
]

DEFAULT_ARMS = [
    "B0_Plus",
    "M2_Plus",
    "Flat_Strong",
    "Flat_Macro",
    "Full_NoBlanket",
    "Full_NoWormhole",
    "Full_NoMacro",
    "Full_HegelV2",
]


def run_module_a9(
    label: str,
    rel_path: str,
    arms: Sequence[str],
    backend_mode: str = "persistent",
    n_workers: int = 4,
    max_n: int = 25,
    wall_cap_s: float = 5.0,
    max_launched_calls: int = 20,
    max_atoms: Optional[int] = None,
    shadow_audit: bool = False,
) -> Tuple[str, dict]:
    t_mod0 = time.perf_counter()
    meta, cands = parse_file_preamble_and_theorems(rel_path, max_cands=70)
    extra_imports, aud = select_safe_extra_imports(meta, cands)
    if not aud.get("header_ok") or aud.get("leak_hits", 1) > 0:
        raise RuntimeError(f"FAIL-CLOSED leakage/header error on {label}: {aud}")

    valid = aud["eligible_rows"][:max_n]
    n = len(valid)
    has_grind = any("Init.Grind" in imp for imp in extra_imports)
    has_omega = any("Init.Omega" in imp for imp in extra_imports)

    # Generic `#print` reflection across ALL types/relations seen in initial states (ZERO manual `ind_rels`!)
    with ThreadPoolExecutor(max_workers=6) as ex:
        raw_states = [st for st, _ in ex.map(lambda r: get_initial_state(meta, extra_imports, r), valid)]
    type_info = reflect_types_and_relations(meta, extra_imports, raw_states)
    # Re-parse initial states with reflected `type_info` so Prop-valued relations classify accurately!
    with ThreadPoolExecutor(max_workers=6) as ex:
        init_states = [st for st, _ in ex.map(lambda r: get_initial_state(meta, extra_imports, r, type_info=type_info), valid)]

    # Build 100% domain-neutral strictly acyclic upstream index ONCE per module (shared symmetrically!)
    upstream_idx = UpstreamDAGIndex(rel_path, meta["imports"], max_depth=4, max_files=80)
    prefix_hdr = "\n".join(build_header(meta, extra_imports)) + "\n"

    arm_reports: Dict[str, dict] = {}
    arm_solved_sets: Dict[str, Dict[str, str]] = {}

    with LeanVerifierBackend(mode=backend_mode, n_workers=n_workers) as backend:
        backend.warmup_prefix(prefix_hdr)
        for arm_nm in arms:
            cfg = PRESET_ARMS[arm_nm]
            if shadow_audit and arm_nm == "Full_HegelV2":
                cfg = replace(cfg, shadow_audit_blanket=True)
            session = UnifiedProverSession(
                cfg=cfg, meta=meta, extra_imports=extra_imports,
                type_info=type_info, upstream_idx=upstream_idx,
                has_grind=has_grind, has_omega=has_omega,
            )
            ledgers = []
            accepted_pairs: List[Tuple[dict, str]] = []
            for row, st in zip(valid, init_states):
                lg = session.solve_theorem(
                    row, st, backend,
                    wall_cap_s=wall_cap_s,
                    max_launched_calls=max_launched_calls,
                    max_atoms=max_atoms,
                    per_req_cap_s=min(2.5, wall_cap_s),
                )
                ledgers.append(lg)
                if lg.solved and lg.win_tactic is not None:
                    accepted_pairs.append((row, lg.win_tactic))

            # MANDATORY G0: Standalone Clean-Environment End-to-End Replay Certifier (FAIL-CLOSED!)
            replay = certify_full_arm_replay(meta, extra_imports, accepted_pairs, timeout_s=60.0)
            if not replay.get("ok"):
                raise RuntimeError(
                    f"FAIL-CLOSED G0 REPLAY CERTIFIER FAILED for {label}/{arm_nm}: {replay}"
                )
            solved = sum(1 for lg in ledgers if lg.solved)
            mean_wall = sum(lg.elapsed_s() * 1e3 for lg in ledgers) / max(1, n)
            mean_capped = sum(lg.capped_time_ms() for lg in ledgers) / max(1, n)
            mean_calls = sum(lg.launched_calls for lg in ledgers) / max(1, n)
            mean_atoms = sum(lg.atoms_submitted for lg in ledgers) / max(1, n)
            mean_py = sum(lg.py_overhead_ms for lg in ledgers) / max(1, n)
            mean_cert = sum(lg.cert_work_ms for lg in ledgers) / max(1, n)

            mac_summary = {}
            if session.macros is not None:
                mac_summary = {
                    "macros_extracted": len(session.macros.macros),
                    "distinct_macro_win_theorems": len(session.macros.distinct_macro_win_theorems),
                    "direct_macro_win_theorems": len(session.macros.direct_macro_win_theorems),
                    "synthesized_body_reuses": session.macros.synthesized_body_reuses,
                    "rewired_aufhebung_wins": session.macros.rewired_aufhebung_wins,
                    "macros_retired": session.macros.retired_count,
                    "sample_macros": [
                        {
                            "id": m.macro_id, "template": m.ast_template[:160],
                            "sources": m.source_theorems[:4], "reuses_ok": m.reuses_ok,
                            "guard": m.guard_preds, "parent": m.parent_id,
                        }
                        for m in list(session.macros.macros.values())[:8]
                    ],
                }
            wh_summary = {}
            if session.wormholes is not None:
                wh_summary = {
                    "wormhole_wins": session.wormholes.total_wormhole_wins,
                    "near_miss_refinements": session.wormholes.total_near_miss_refinements,
                    "learned_wormholes": {
                        f"{k[0]}->{k[1]}": {"wins": v.verified_wins, "hyp_bridges": v.hyp_bridges}
                        for k, v in session.wormholes.wormholes.items()
                    },
                }

            arm_solved_sets[arm_nm] = {r["name"]: tac for r, tac in accepted_pairs}
            arm_reports[arm_nm] = {
                "solved": solved,
                "n": n,
                "rate": solved / max(1, n),
                "mean_wall_ms": round(mean_wall, 2),
                "mean_capped_ms": round(mean_capped, 2),
                "mean_launched_calls": round(mean_calls, 2),
                "mean_atoms_submitted": round(mean_atoms, 2),
                "mean_py_ms": round(mean_py, 2),
                "mean_cert_ms": round(mean_cert, 2),
                "certified_pruned": session.total_certified_pruned,
                "shadow_false_deletions": session.total_shadow_false_deletions,
                "soft_demoted": session.total_soft_demoted,
                "local_splits": session.scheduler.local_splits_created,
                "replay_certified": replay,
                "macros": mac_summary,
                "wormholes": wh_summary,
                "per_theorem": [lg.to_summary_dict(include_attempts=True) for lg in ledgers],
            }

    # Paired win/loss diffs of Full_HegelV2 vs Flat_Strong (and B0_Plus, M2_Plus)
    diffs: Dict[str, dict] = {}
    if "Full_HegelV2" in arm_solved_sets:
        full_s = arm_solved_sets["Full_HegelV2"]
        for base in ("B0_Plus", "M2_Plus", "Flat_Strong", "Flat_Macro", "Full_NoBlanket", "Full_NoWormhole", "Full_NoMacro"):
            if base not in arm_solved_sets:
                continue
            bs = arm_solved_sets[base]
            wins = [k for k in full_s if k not in bs]
            losses = [k for k in bs if k not in full_s]
            diffs[f"Full_vs_{base}"] = {
                "delta_pp": round((len(full_s) - len(bs)) * 100.0 / max(1, n), 2),
                "wins": wins, "losses": losses,
            }

    mod_rec = {
        "module": rel_path,
        "n": n,
        "backend": backend_mode,
        "extra_imports": extra_imports,
        "leak_audit": f"{aud['leak_hits']}/{aud['leak_checked']}",
        "upstream_indexed": len(upstream_idx.entries),
        "reflected_types": sorted(type_info.keys()),
        "wall_total_s": round(time.perf_counter() - t_mod0, 2),
        "arms": arm_reports,
        "diffs": diffs,
    }

    parts = [f"  {label:14s} (N={n:2d}, leak={mod_rec['leak_audit']})"]
    for a in arms:
        ar = arm_reports[a]
        rep_tag = "OK" if ar["replay_certified"]["ok"] else "FAIL!"
        parts.append(f"{a}={ar['rate']*100:4.1f}%({ar['mean_launched_calls']:4.1f}c,{ar['mean_capped_ms']:.0f}ms,{rep_tag})")
    print(" | ".join(parts), flush=True)
    return label, mod_rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test on Array_Lemmas + List_Perm (N=10, 3 arms)")
    ap.add_argument("--backend", choices=("persistent", "subprocess"), default="persistent")
    ap.add_argument("--wall-cap-s", type=float, default=5.0)
    ap.add_argument("--max-calls", type=int, default=20)
    ap.add_argument("--max-atoms", type=int, default=None, help="Optional hard cap on submitted tactic atoms")
    ap.add_argument("--n-workers", type=int, default=4)
    ap.add_argument("--max-n", type=int, default=25)
    ap.add_argument("--shadow-audit", action="store_true")
    ap.add_argument("--arms", type=str, default="", help="Comma-separated arm subset (default: all 8)")
    ap.add_argument("--module", type=str, default="", help="Optional single module `Label=RelPath`")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.module:
        lb, rel = args.module.split("=", 1)
        mods = [(lb.strip(), rel.strip())]
        arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else DEFAULT_ARMS
        max_n = args.max_n
    elif args.smoke:
        mods = [("Array_Lemmas", "Init/Data/Array/Lemmas.lean"), ("List_Perm", "Init/Data/List/Perm.lean")]
        arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else ["B0_Plus", "Flat_Strong", "Full_HegelV2"]
        max_n = min(args.max_n, 10)
    else:
        mods = DEV_MODULES
        arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else DEFAULT_ARMS
        max_n = args.max_n

    print(
        f"=== STAGE 2A DECISIVE CONTROL (backend={args.backend}, wall_cap={args.wall_cap_s}s, "
        f"max_calls={args.max_calls}, workers={args.n_workers}, N_per_mod={max_n}) ===",
        flush=True,
    )

    report: Dict[str, dict] = {}
    # Run 2 modules concurrently (8 persistent Lean servers max -> safe RAM headroom!)
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(
                run_module_a9, lb, rel, arms, args.backend, args.n_workers,
                max_n, args.wall_cap_s, args.max_calls, args.max_atoms, args.shadow_audit,
            )
            for lb, rel in mods
        ]
        for fut in futs:
            lb, rec = fut.result()
            report[lb] = rec

    # Aggregate OVERALL & HARD-4
    def _agg(labels: List[str]) -> dict:
        tot_n = sum(report[lb]["n"] for lb in labels)
        out_arms: Dict[str, dict] = {}
        for a in arms:
            s = sum(report[lb]["arms"][a]["solved"] for lb in labels)
            cw = sum(report[lb]["arms"][a]["mean_capped_ms"] * report[lb]["n"] for lb in labels)
            wl = sum(report[lb]["arms"][a]["mean_wall_ms"] * report[lb]["n"] for lb in labels)
            cl = sum(report[lb]["arms"][a]["mean_launched_calls"] * report[lb]["n"] for lb in labels)
            at = sum(report[lb]["arms"][a]["mean_atoms_submitted"] * report[lb]["n"] for lb in labels)
            pr = sum(report[lb]["arms"][a]["certified_pruned"] for lb in labels)
            sh = sum(report[lb]["arms"][a]["shadow_false_deletions"] for lb in labels)
            sp = sum(report[lb]["arms"][a]["local_splits"] for lb in labels)
            mw = sum(report[lb]["arms"][a]["macros"].get("distinct_macro_win_theorems", 0) for lb in labels)
            rw = sum(report[lb]["arms"][a]["macros"].get("rewired_aufhebung_wins", 0) for lb in labels)
            wh = sum(report[lb]["arms"][a]["wormholes"].get("wormhole_wins", 0) for lb in labels)
            nm = sum(report[lb]["arms"][a]["wormholes"].get("near_miss_refinements", 0) for lb in labels)
            all_rep_ok = all(report[lb]["arms"][a]["replay_certified"]["ok"] for lb in labels)
            out_arms[a] = {
                "solved": s, "n": tot_n, "rate": round(s / max(1, tot_n), 4),
                "mean_capped_ms": round(cw / max(1, tot_n), 2),
                "mean_wall_ms": round(wl / max(1, tot_n), 2),
                "mean_launched_calls": round(cl / max(1, tot_n), 2),
                "mean_atoms_submitted": round(at / max(1, tot_n), 2),
                "certified_pruned": pr, "shadow_false_deletions": sh,
                "local_splits": sp, "distinct_macro_win_theorems": mw,
                "rewired_aufhebung_wins": rw, "wormhole_wins": wh, "near_miss_refinements": nm,
                "all_replay_certified": all_rep_ok,
            }
        return {"total_n": tot_n, "arms": out_arms}

    all_labels = [lb for lb, _ in mods]
    report["_OVERALL"] = _agg(all_labels)
    hard4_labels = [lb for lb in all_labels if lb != "List_Sublist"]
    if hard4_labels:
        report["_HARD4"] = _agg(hard4_labels)

    print("-" * 130, flush=True)
    for tag in ("_OVERALL", "_HARD4"):
        if tag not in report:
            continue
        ag = report[tag]
        print(f"  {tag:10s} (N={ag['total_n']:3d}):", flush=True)
        for a in arms:
            st = ag["arms"][a]
            print(
                f"    {a:16s} | solve={st['rate']*100:5.1f}% ({st['solved']:3d}/{st['n']:3d}) | "
                f"capped={st['mean_capped_ms']:6.0f}ms | calls={st['mean_launched_calls']:5.2f} | "
                f"atoms={st['mean_atoms_submitted']:5.1f} | pruned={st['certified_pruned']:3d} (false={st['shadow_false_deletions']}) | "
                f"wh={st['wormhole_wins']:2d}(nm={st['near_miss_refinements']:2d}) | "
                f"mac={st['distinct_macro_win_theorems']:2d}(rw={st['rewired_aufhebung_wins']:2d}) | "
                f"splits={st['local_splits']:2d} | replay={'ALL_OK' if st['all_replay_certified'] else 'FAIL!'}",
                flush=True,
            )

    out_path = Path(args.out) if args.out else (WT / "cai_v2" / ("smoke_a9_report.json" if args.smoke else f"dev_a9_{args.backend}_report.json"))
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
