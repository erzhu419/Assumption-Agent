"""Run P4 External SyGuS-Comp 2019 PBE_SLIA Qualification Study (Sanity or N=48 Locked Confirmation).

Pre-Registered External Pass Criteria (ZERO post-hoc threshold moving!):
  - External Safety Gate      : soundness_conflicts == 0 across ALL splits & arms.
  - External Core Law Gate 1  : Typed Explaining-Away beats Untyped Negative Retention:
                                B11_ProofZeroW0 > B11_CertNegBase (LCB > 0) AND S_SignedPrior_plus_C0 > B11_CertNegBase (LCB > 0).
  - External Core Law Gate 2  : S_SignedPrior_plus_C0 beats Hard-C0-Only B01 (LCB > 0) AND beats NoLearn_C0 (LCB > 0).
  - External Core Law Gate 3  : Pareto Dominance vs B10_Full_NoC0 (non-inferior solve rate LCB > -0.01 AND
                                strictly fewer verifier I/O evaluations CI95 upper < 0).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence

for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np

from hegel_machine.cognition.external_sygus_slia_p4 import (
    P4_EXTERNAL_ARMS,
    P4_EXTERNAL_REGIMES,
    PreparedSLIATask,
    prepare_sygus_slia_corpus,
    run_p4_single_split,
)

_WORKER_CORPUS: List[PreparedSLIATask] = []


def _init_worker(max_cands: int) -> None:
    global _WORKER_CORPUS
    _WORKER_CORPUS = prepare_sygus_slia_corpus(max_cands=max_cands)


def _worker_split(split_seed: int) -> Dict[str, Any]:
    return run_p4_single_split(split_seed, _WORKER_CORPUS, regimes=P4_EXTERNAL_REGIMES, arms=P4_EXTERNAL_ARMS)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _paired_stats(vals: Sequence[float], *, alpha_one_sided: float = 0.025, boot_seed: int = 2026) -> Dict[str, Any]:
    d = np.asarray(vals, dtype=np.float64)
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(max(1, n))
    t_stat = mean_d / se_d if se_d > 1e-12 else (0.0 if abs(mean_d) < 1e-12 else (1e9 if mean_d > 0 else -1e9))
    p_one = (1.0 - _normal_cdf(t_stat)) if se_d > 1e-12 else (0.5 if abs(mean_d) < 1e-12 else (0.0 if mean_d > 0 else 1.0))

    rng = np.random.default_rng(boot_seed)
    boot = np.mean(d[rng.integers(0, n, size=(6000, n))], axis=1)
    lcb = float(np.quantile(boot, alpha_one_sided))
    ci_lo = float(np.quantile(boot, 0.025))
    ci_hi = float(np.quantile(boot, 0.975))

    wins = int(np.sum(d > 1e-12))
    ties = int(np.sum(np.abs(d) <= 1e-12))
    losses = int(np.sum(d < -1e-12))
    return {
        "mean_diff": round(mean_d, 5),
        "sd_diff": round(sd_d, 5),
        "se_diff": round(se_d, 5),
        "t_stat": round(t_stat, 3),
        "p_one_sided_approx": round(p_one, 6),
        "boot_lcb": round(lcb, 5),
        "boot_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "alpha_one_sided": alpha_one_sided,
        "w_t_l": f"{wins}/{ties}/{losses}",
    }


def _aggregate(splits: List[Dict[str, Any]], *, corpus: Sequence[PreparedSLIATask], phase: str, elapsed_sec: float) -> Dict[str, Any]:
    n_splits = len(splits)
    tot_conflicts = sum(s["soundness_conflicts"] for s in splits)

    arm_sr: Dict[str, List[float]] = {a: [] for a in P4_EXTERNAL_ARMS}
    arm_reg_sr: Dict[str, Dict[str, List[float]]] = {a: {r: [] for r in P4_EXTERNAL_REGIMES} for a in P4_EXTERNAL_ARMS}
    arm_io: Dict[str, List[int]] = {a: [] for a in P4_EXTERNAL_ARMS}
    arm_cand: Dict[str, List[int]] = {a: [] for a in P4_EXTERNAL_ARMS}
    ckeys = ("total_wall_ms", "archive_ingest_ms", "cert_screen_wall_ms", "rank_train_ms", "rank1_update_ms", "verif_ms", "other_overhead_ms")
    arm_costs: Dict[str, Dict[str, List[float]]] = {a: {k: [] for k in ckeys} for a in P4_EXTERNAL_ARMS}

    for sp in splits:
        for a in P4_EXTERNAL_ARMS:
            rsrs = []
            sio = sc = 0
            cs = {k: 0.0 for k in ckeys}
            for r in P4_EXTERNAL_REGIMES:
                st = sp["regimes"][r][a]
                rsrs.append(st["solve_rate"])
                arm_reg_sr[a][r].append(round(st["solve_rate"], 6))
                sio += st["io_evals"]
                sc += st["cand_evals"]
                for k in ckeys:
                    cs[k] += st[k]
            arm_sr[a].append(round(float(np.mean(rsrs)), 6))
            arm_io[a].append(sio)
            arm_cand[a].append(sc)
            for k in ckeys:
                arm_costs[a][k].append(cs[k])

    arms_summary: Dict[str, Any] = {}
    for a in P4_EXTERNAL_ARMS:
        arms_summary[a] = {
            "overall_solve_rate": round(float(np.mean(arm_sr[a])), 4),
            "overall_solve_std": round(float(np.std(arm_sr[a], ddof=1)) if n_splits > 1 else 0.0, 4),
            "mean_cand_evals": round(float(np.mean(arm_cand[a])), 1),
            "mean_io_evals": round(float(np.mean(arm_io[a])), 1),
            "regime_means": {r: round(float(np.mean(arm_reg_sr[a][r])), 4) for r in P4_EXTERNAL_REGIMES},
            "costs_ms": {k: round(float(np.mean(arm_costs[a][k])), 2) for k in ckeys},
        }

    nl = np.asarray(arm_sr["NoLearn_C0_GrammarOrder"])
    b00 = np.asarray(arm_sr["B00_NoCertNeg_NoC0"])
    b01 = np.asarray(arm_sr["B01_NoCertNeg_WithC0"])
    b10_base = np.asarray(arm_sr["B10_CertNegBase_NoC0"])
    b11_base = np.asarray(arm_sr["B11_CertNegBase_WithC0"])
    b11_pv0 = np.asarray(arm_sr["B11_ProofZeroW0_WithC0"])
    b10_full = np.asarray(arm_sr["B10_Full_CertNegProof_NoC0"])
    b11_full = np.asarray(arm_sr["S_SignedPrior_plus_C0"])
    a10 = np.asarray(arm_sr["A10_Trans_BALD"])

    contrasts = {
        "Ext_HardC0_Alone (B01 - B00)": _paired_stats(b01 - b00, alpha_one_sided=0.0125, boot_seed=1),
        "Ext_UntypedNeg_WithC0 (B11_Base - B01)": _paired_stats(b11_base - b01, alpha_one_sided=0.025, boot_seed=2),
        "Ext_ProofVecOnly_ExplainingAway (B11_ProofZeroW0 - B11_Base)": _paired_stats(b11_pv0 - b11_base, alpha_one_sided=0.0125, boot_seed=3),
        "Ext_SignedW0Only_CausalPrior (B11_Full - B11_ProofZeroW0)": _paired_stats(b11_full - b11_pv0, alpha_one_sided=0.0125, boot_seed=4),
        "Ext_TypedNegTotal_vs_Untyped (B11_Full - B11_Base)": _paired_stats(b11_full - b11_base, alpha_one_sided=0.0125, boot_seed=5),
        "Ext_ProofZeroW0_vs_B01 (B11_ProofZeroW0 - B01)": _paired_stats(b11_pv0 - b01, alpha_one_sided=0.025, boot_seed=6),
        "Ext_Full_vs_B01_HardC0Only (B11_Full - B01)": _paired_stats(b11_full - b01, alpha_one_sided=0.0125, boot_seed=7),
        "Ext_Full_vs_NoLearn_C0 (B11_Full - NoLearn_C0)": _paired_stats(b11_full - nl, alpha_one_sided=0.0125, boot_seed=8),
        "Ext_Full_vs_B10_Full_NoC0 (B11_Full - B10_Full)": _paired_stats(b11_full - b10_full, alpha_one_sided=0.025, boot_seed=9),
        "Ext_BuildVsUse_A10_vs_Full (A10 - B11_Full)": _paired_stats(a10 - b11_full, alpha_one_sided=0.025, boot_seed=10),
        "Ext_IOEvalSavings_vs_B10_Full (B11_Full - B10_Full)": _paired_stats(
            np.asarray(arm_io["S_SignedPrior_plus_C0"], dtype=float) - np.asarray(arm_io["B10_Full_CertNegProof_NoC0"], dtype=float),
            alpha_one_sided=0.025,
            boot_seed=11,
        ),
        "Ext_WallSavingsMs_vs_B10_Full (B11_Full - B10_Full)": _paired_stats(
            np.asarray(arm_costs["S_SignedPrior_plus_C0"]["total_wall_ms"]) - np.asarray(arm_costs["B10_Full_CertNegProof_NoC0"]["total_wall_ms"]),
            alpha_one_sided=0.025,
            boot_seed=12,
        ),
    }

    g_safety = (tot_conflicts == 0)
    g_law1 = (contrasts["Ext_ProofVecOnly_ExplainingAway (B11_ProofZeroW0 - B11_Base)"]["boot_lcb"] > 0.0) and (
        contrasts["Ext_TypedNegTotal_vs_Untyped (B11_Full - B11_Base)"]["boot_lcb"] > 0.0
    )
    g_law2 = (contrasts["Ext_Full_vs_B01_HardC0Only (B11_Full - B01)"]["boot_lcb"] > 0.0) and (
        contrasts["Ext_Full_vs_NoLearn_C0 (B11_Full - NoLearn_C0)"]["boot_lcb"] > 0.0
    )
    g_law3 = (contrasts["Ext_Full_vs_B10_Full_NoC0 (B11_Full - B10_Full)"]["boot_lcb"] > -0.01) and (
        contrasts["Ext_IOEvalSavings_vs_B10_Full (B11_Full - B10_Full)"]["boot_ci95"][1] < 0.0
    )
    overall_pass = g_safety and g_law1 and g_law2 and g_law3

    manifest_hash = hashlib.sha256(
        "\n".join(f"{pt.task.task_id}:{pt.task.sha256}" for pt in corpus).encode("utf-8")
    ).hexdigest()

    return {
        "benchmark": "SyGuS-Comp 2019 PBE_SLIA_Track (Official Upstream: SyGuS-Org/benchmarks)",
        "n_canonical_families": len(corpus),
        "corpus_manifest_sha256": manifest_hash,
        "phase": phase,
        "n_splits": n_splits,
        "seeds": [s["split_seed"] for s in splits],
        "elapsed_sec": round(elapsed_sec, 2),
        "soundness_conflicts": tot_conflicts,
        "arms": arms_summary,
        "contrasts": contrasts,
        "gates": {
            "External_Safety_Gate": "PASS" if g_safety else "FAIL",
            "External_Law1_TypedExplainingAway_gt_Untyped": "PASS" if g_law1 else "FAIL",
            "External_Law2_Full_gt_B01_and_NoLearn": "PASS" if g_law2 else "FAIL",
            "External_Law3_Pareto_Dominance_vs_NoC0": "PASS" if g_law3 else "FAIL",
            "OVERALL_EXTERNAL_VERDICT": "PASS" if overall_pass else "FAIL_FALLBACK_TO_P3",
        },
        "raw_split_solve_rate": arm_sr,
        "raw_split_io_evals": arm_io,
        "raw_regime_split_solve_rate": arm_reg_sr,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("sanity", "confirm"), default="sanity")
    ap.add_argument("--n-splits", type=int, default=None)
    ap.add_argument("--max-cands", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    if args.phase == "sanity":
        n_splits = args.n_splits or 4
        seeds = list(range(100, 100 + n_splits))
        out_name = f"external_sygus_slia_p4_sanity{n_splits}.json"
    else:
        n_splits = args.n_splits or 48
        seeds = list(range(6000, 6000 + n_splits))
        out_name = f"external_sygus_slia_p4_confirm{n_splits}_s6000.json"

    t0 = time.perf_counter()
    corpus = prepare_sygus_slia_corpus(max_cands=args.max_cands)
    if args.workers <= 1:
        splits = [run_p4_single_split(s, corpus) for s in seeds]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.max_cands,)) as ex:
            splits = list(ex.map(_worker_split, seeds))
    elapsed = time.perf_counter() - t0

    report = _aggregate(splits, corpus=corpus, phase=args.phase, elapsed_sec=elapsed)
    out_p = Path(__file__).resolve().parents[1] / "results" / out_name
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== P4 EXTERNAL SyGuS-Comp 2019 PBE_SLIA ({args.phase.upper()}, N={n_splits}, {elapsed:.1f}s) ===")
    print(f"Canonical Families={report['n_canonical_families']} | SoundnessConflicts={report['soundness_conflicts']} | ManifestSHA={report['corpus_manifest_sha256'][:16]}...")
    print(f"{'Arm':30s} | {'Solve':>6s} | {'Cands':>6s} | {'IOEval':>7s} | {'Wallms':>7s} | E1_B12 E2_B6  E3_XTrk")
    print("-" * 100)
    for a in P4_EXTERNAL_ARMS:
        st = report["arms"][a]
        rm = st["regime_means"]
        print(
            f"{a:30s} | {st['overall_solve_rate']:6.4f} | {st['mean_cand_evals']:6.1f} | {st['mean_io_evals']:7.1f} | "
            f"{st['costs_ms']['total_wall_ms']:7.1f} | {rm['E1_FamilyDisjoint_B12']:.4f} {rm['E2_TightBudget_B6']:.4f} {rm['E3_CrossTrack_FlashFill_to_SO']:.4f}"
        )
    print("\n=== EXTERNAL CONTRASTS ===")
    for k, v in report["contrasts"].items():
        print(f"  {k:60s}: d={v['mean_diff']:+.5f} (LCB={v['boot_lcb']:+.5f}, CI95={v['boot_ci95']}, w/t/l={v['w_t_l']})")
    print("\n=== PRE-REGISTERED EXTERNAL GATES ===")
    print(json.dumps(report["gates"], indent=2))
    print(f"\nSaved: {out_p}")


if __name__ == "__main__":
    main()
