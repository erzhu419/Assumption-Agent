"""CLI Runner for Upgraded Cost-Fair External SyGuS-Comp 2019 PBE_SLIA Benchmark v2.

Evaluates the 2x2 factorial (`Pool K in {1000, 4000}` x `Archive in {Archive-U, Archive-C0}`)
with Lazy Top-Down C0 Screening, Dual Verification/Wall-Clock Frontiers, 3-Way PoolCoverage
Decomposition (`UnconditionalSolve = PoolCoverage * ConditionalSolve`), 90-Family Raw Ledgers,
and 90-Family Clustered Bootstrap Contrasts.

NOTE: Never overwrites frozen `external_sygus_slia_p4_confirm48_s6000.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np

from hegel_machine.cognition.external_sygus_slia_p4_v2 import (
    P4_V2_ARCHIVE_MODES,
    P4_V2_ARMS,
    P4_V2_POOL_SIZES,
    P4_V2_REGIMES,
    PreparedSLIATaskV2,
    TCAL_EXTERNAL_ARMS,
    compute_verification_frontier,
    compute_wall_clock_frontier,
    family_clustered_bootstrap_diff,
    prepare_sygus_slia_corpus_v2,
    run_p4_v2_single_split,
)

_WORKER_STATE: Dict[str, Any] = {}


def _tcal_available() -> bool:
    try:
        import hegel_machine.cognition.tcal_c0_engine as _m  # noqa: F401

        return hasattr(_m, "build_tcal_policy")
    except Exception:
        return False


def _init_worker(pool_k: int, archive_modes: Tuple[str, ...], regimes: Tuple[str, ...], arms: Tuple[str, ...]) -> None:
    _WORKER_STATE["pool_k"] = pool_k
    _WORKER_STATE["corpus"] = prepare_sygus_slia_corpus_v2(max_cands=pool_k)
    _WORKER_STATE["archive_modes"] = archive_modes
    _WORKER_STATE["regimes"] = regimes
    _WORKER_STATE["arms"] = arms


def _worker_run_split(split_seed: int) -> Dict[str, Any]:
    return run_p4_v2_single_split(
        split_seed,
        _WORKER_STATE["corpus"],
        archive_modes=_WORKER_STATE["archive_modes"],
        regimes=_WORKER_STATE["regimes"],
        arms=_WORKER_STATE["arms"],
        pool_k=_WORKER_STATE["pool_k"],
    )


def _aggregate_cell(
    splits: Sequence[Dict[str, Any]],
    *,
    corpus: Sequence[PreparedSLIATaskV2],
    archive_mode: str,
    regimes: Sequence[str],
    arms: Sequence[str],
    n_boot: int = 2000,
) -> Dict[str, Any]:
    ckeys = (
        "total_wall_ms",
        "archive_ingest_ms",
        "cert_screen_wall_ms",
        "rank_train_ms",
        "rank1_update_ms",
        "verif_ms",
        "other_overhead_ms",
    )
    arm_ledgers: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    arm_reg_sr: Dict[str, Dict[str, List[float]]] = {a: {r: [] for r in regimes} for a in arms}
    arm_split_sr: Dict[str, List[float]] = {a: [] for a in arms}
    arm_costs: Dict[str, Dict[str, List[float]]] = {a: {k: [] for k in ckeys} for a in arms}
    arch_stats_list: List[Dict[str, Any]] = []

    for sp in splits:
        am_block = sp["archive_modes"][archive_mode]
        for r in regimes:
            arch_stats_list.append(am_block["archive_stats"][r])
        for a in arms:
            rsrs: List[float] = []
            cs = {k: 0.0 for k in ckeys}
            for r in regimes:
                st = am_block["regimes"][r][a]
                rsrs.append(float(st["solve_rate"]))
                arm_reg_sr[a][r].append(float(st["solve_rate"]))
                arm_ledgers[a].extend(st["family_ledger"])
                for k in ckeys:
                    cs[k] += float(st[k])
            arm_split_sr[a].append(float(np.mean(rsrs)))
            for k in ckeys:
                arm_costs[a][k].append(cs[k])

    arms_summary: Dict[str, Any] = {}
    for a in arms:
        led = arm_ledgers[a]
        vf = compute_verification_frontier(led)
        wf = compute_wall_clock_frontier(led)
        n_obs = max(1, len(led))
        n_sol = sum(1 for rec in led if rec["solved"])
        n_solv = sum(1 for rec in led if rec["pool_solvable"])
        uncond = float(n_sol / n_obs)
        pcov = float(n_solv / n_obs)
        cond = float(n_sol / n_solv) if n_solv > 0 else 0.0

        arms_summary[a] = {
            "macro_regime_solve_rate": round(float(np.mean(arm_split_sr[a])), 5),
            "pooled_unconditional_solve": round(uncond, 5),
            "pooled_pool_coverage": round(pcov, 5),
            "pooled_conditional_solve": round(cond, 5),
            "regime_means": {r: round(float(np.mean(arm_reg_sr[a][r])), 5) for r in regimes},
            "mean_cand_evals_per_task": round(float(np.mean([rec["cand_evals"] for rec in led])), 3),
            "mean_io_evals_per_task": round(float(np.mean([rec["io_evals"] for rec in led])), 3),
            "mean_c0_calls_per_task": round(float(np.mean([rec["c0_calls"] for rec in led])), 3),
            "costs_ms_per_split": {k: round(float(np.mean(arm_costs[a][k])), 3) for k in ckeys},
            "verification_frontier": vf,
            "wall_clock_frontier": wf,
        }

    # Family-clustered paired bootstrap across canonical families
    contrast_specs = [
        ("C4a_vs_C1_CleanLogit", "C4a_TCAL_Nuclear_C0", "C1_CleanLogit_C0", 101),
        ("C4a_vs_C3_BinaryAux", "C4a_TCAL_Nuclear_C0", "C3_BinaryAux_C0", 102),
        ("C4a_vs_C5a_ShuffledNuclear", "C4a_TCAL_Nuclear_C0", "C5a_ShuffledProof_Nuclear_C0", 103),
        ("C4b_vs_C1_CleanLogit", "C4b_PCST_Subspace_C0", "C1_CleanLogit_C0", 104),
        ("C4b_vs_C3_BinaryAux", "C4b_PCST_Subspace_C0", "C3_BinaryAux_C0", 105),
        ("C4b_vs_C5b_ShuffledSubspace", "C4b_PCST_Subspace_C0", "C5b_ShuffledProof_Subspace_C0", 106),
        ("C1_CleanLogit_vs_S_SignedPrior", "C1_CleanLogit_C0", "S_SignedPrior_plus_C0", 107),
        ("C2_AdditiveLogit_vs_S_SignedPrior", "C2_AdditiveLogit_C0", "S_SignedPrior_plus_C0", 108),
        ("C0_MSE_B01_vs_B00_NoC0", "C0_MSE_B01", "B00_NoCertNeg_NoC0", 109),
        ("B00_NoC0_vs_S_SignedPrior", "B00_NoCertNeg_NoC0", "S_SignedPrior_plus_C0", 110),
        ("NoLearn_C0_vs_B00_NoC0", "NoLearn_C0_GrammarOrder", "B00_NoCertNeg_NoC0", 111),
    ]
    clustered_contrasts: Dict[str, Any] = {}
    for label, arm_a, arm_b, bseed in contrast_specs:
        if arm_a in arm_ledgers and arm_b in arm_ledgers:
            clustered_contrasts[label] = family_clustered_bootstrap_diff(
                arm_ledgers[arm_a],
                arm_ledgers[arm_b],
                metric_key="solved",
                n_boot=n_boot,
                seed=bseed,
            )

    all_ledger_rows: List[Dict[str, Any]] = []
    for a in arms:
        all_ledger_rows.extend(arm_ledgers[a])

    corpus_solv = sum(1 for pt in corpus if pt.pool_solvable)
    return {
        "archive_mode": archive_mode,
        "corpus_pool_coverage": round(float(corpus_solv / max(1, len(corpus))), 6),
        "corpus_pool_solvable_families": int(corpus_solv),
        "archive_collection_summary": {
            "mean_total_rows": round(float(np.mean([x["n_total_rows"] for x in arch_stats_list])), 2),
            "mean_refuted_rows": round(float(np.mean([x["n_refuted_rows"] for x in arch_stats_list])), 2),
            "mean_unrefuted_rows": round(float(np.mean([x["n_unrefuted_rows"] for x in arch_stats_list])), 2),
            "mean_pos_rows": round(float(np.mean([x["n_pos_rows"] for x in arch_stats_list])), 2),
            "mean_concrete_verifs": round(float(np.mean([x["archive_concrete_verifs"] for x in arch_stats_list])), 2),
            "mean_screen_ms": round(float(np.mean([x["archive_screen_ms"] for x in arch_stats_list])), 3),
        },
        "arms": arms_summary,
        "family_clustered_contrasts": clustered_contrasts,
        "family_raw_ledger": all_ledger_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("sanity", "pilot", "confirm"), default="sanity")
    ap.add_argument("--n-splits", type=int, default=None)
    ap.add_argument("--start-seed", type=int, default=None)
    ap.add_argument("--pool-sizes", type=str, default="1000,4000")
    ap.add_argument("--archive-modes", type=str, default="Archive-U,Archive-C0")
    ap.add_argument("--regimes", type=str, default=",".join(P4_V2_REGIMES))
    ap.add_argument("--arms", type=str, default=None)
    ap.add_argument("--skip-missing-tcal", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--omit-raw-ledger", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.phase == "sanity":
        n_splits = args.n_splits or 1
        start_seed = args.start_seed if args.start_seed is not None else 100
        default_out = f"external_sygus_slia_p4_v2_sanity{n_splits}_s{start_seed}.json"
    elif args.phase == "pilot":
        n_splits = args.n_splits or 8
        start_seed = args.start_seed if args.start_seed is not None else 7000
        default_out = f"external_sygus_slia_p4_v2_pilot{n_splits}_s{start_seed}.json"
    else:
        n_splits = args.n_splits or 48
        start_seed = args.start_seed if args.start_seed is not None else 6000
        default_out = f"external_sygus_slia_p4_v2_confirm{n_splits}_s{start_seed}.json"

    seeds = list(range(start_seed, start_seed + n_splits))
    pool_sizes = tuple(int(x.strip()) for x in args.pool_sizes.split(",") if x.strip())
    for pk in pool_sizes:
        if pk <= 0:
            raise ValueError(f"Invalid pool size: {pk}")
    archive_modes = tuple(x.strip() for x in args.archive_modes.split(",") if x.strip())
    regimes = tuple(x.strip() for x in args.regimes.split(",") if x.strip())

    if args.arms:
        arms = tuple(x.strip() for x in args.arms.split(",") if x.strip())
    else:
        if args.skip_missing_tcal and not _tcal_available():
            arms = tuple(a for a in P4_V2_ARMS if a not in TCAL_EXTERNAL_ARMS)
        else:
            arms = P4_V2_ARMS

    t0 = time.perf_counter()
    cells_out: Dict[str, Any] = {}
    tot_conflicts = 0
    manifest_hash = ""
    n_families = 0

    for pk in pool_sizes:
        corpus = prepare_sygus_slia_corpus_v2(max_cands=pk)
        n_families = len(corpus)
        if not manifest_hash:
            manifest_hash = hashlib.sha256(
                "\n".join(f"{pt.task.task_id}:{pt.task.sha256}" for pt in corpus).encode("utf-8")
            ).hexdigest()

        if args.workers <= 1 or len(seeds) == 1:
            splits = [
                run_p4_v2_single_split(
                    s,
                    corpus,
                    archive_modes=archive_modes,
                    regimes=regimes,
                    arms=arms,
                    pool_k=pk,
                )
                for s in seeds
            ]
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(pk, archive_modes, regimes, arms),
            ) as ex:
                splits = list(ex.map(_worker_run_split, seeds))

        tot_conflicts += sum(int(sp["soundness_conflicts"]) for sp in splits)
        pk_block: Dict[str, Any] = {}
        for am in archive_modes:
            cell = _aggregate_cell(
                splits,
                corpus=corpus,
                archive_mode=am,
                regimes=regimes,
                arms=arms,
                n_boot=args.n_boot,
            )
            if args.omit_raw_ledger:
                cell["family_raw_ledger_count"] = len(cell.pop("family_raw_ledger"))
            pk_block[am] = cell
        cells_out[f"K{pk}"] = pk_block

    elapsed = time.perf_counter() - t0
    report = {
        "benchmark": "SyGuS-Comp 2019 PBE_SLIA_Track v2 (Cost-Fair Lazy C0 + Dual Frontiers + 90-Family Bootstrap)",
        "n_canonical_families": n_families,
        "corpus_manifest_sha256": manifest_hash,
        "phase": args.phase,
        "n_splits": n_splits,
        "seeds": seeds,
        "pool_sizes": list(pool_sizes),
        "archive_modes": list(archive_modes),
        "regimes": list(regimes),
        "arms": list(arms),
        "elapsed_sec": round(elapsed, 2),
        "soundness_conflicts": tot_conflicts,
        "cells": cells_out,
    }

    out_p = Path(args.out) if args.out else (Path(__file__).resolve().parents[1] / "results" / default_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== SyGuS-Comp 2019 PBE_SLIA v2 ({args.phase.upper()}, N={n_splits}, {elapsed:.2f}s) ===")
    print(f"Canonical Families={n_families} | SoundnessConflicts={tot_conflicts} | ManifestSHA={manifest_hash[:16]}...")
    for pk in pool_sizes:
        ck = f"K{pk}"
        for am in archive_modes:
            cell = cells_out[ck][am]
            print(
                f"\n--- Cell: Pool={ck} (CorpusCoverage={cell['corpus_pool_coverage']:.4f}, "
                f"{cell['corpus_pool_solvable_families']}/{n_families}) | Archive={am} "
                f"(pos={cell['archive_collection_summary']['mean_pos_rows']:.1f}, "
                f"ref={cell['archive_collection_summary']['mean_refuted_rows']:.1f}) ---"
            )
            print(
                f"{'Arm':30s} | {'Uncond':>6s} | {'PoolCv':>6s} | {'CondSv':>6s} | {'C0Call':>6s} | "
                f"{'CertMs':>6s} | {'WallMs':>7s} | {'cp/(rcv)':>8s}"
            )
            print("-" * 98)
            for a in arms:
                st = cell["arms"][a]
                wf = st["wall_clock_frontier"]
                be = f"{wf['break_even_ratio']:.3f}" if wf["break_even_ratio"] is not None else "   N/A"
                print(
                    f"{a:30s} | {st['pooled_unconditional_solve']:6.4f} | {st['pooled_pool_coverage']:6.4f} | "
                    f"{st['pooled_conditional_solve']:6.4f} | {st['mean_c0_calls_per_task']:6.1f} | "
                    f"{st['costs_ms_per_split']['cert_screen_wall_ms']:6.2f} | "
                    f"{st['costs_ms_per_split']['total_wall_ms']:7.2f} | {be:>8s}"
                )
    print(f"\nSaved: {out_p}")


if __name__ == "__main__":
    main()
