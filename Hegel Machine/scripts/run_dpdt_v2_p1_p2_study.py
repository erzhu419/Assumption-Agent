"""Run P1 (`FTR_SignedPrior_C0`) + P2 (Certified Negative Evidence 2x2 Attribution) Study.

Supports:
  - `--phase preflight` : Pilot `seeds 100..107` opportunity-space & oracle-rescue check BEFORE confirmation.
  - `--phase confirm`   : Strictly disjoint Locked Confirmation `seeds 5000..5047` (N=48 blocks), archiving
                          FULL per-block raw score vectors, full 7-component additive wall-clock ledger,
                          trial-level telemetry, paired bootstrap LCBs, Wilcoxon signed-rank checks, and
                          exact P2 2x2 interaction contrasts!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple

for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np

from hegel_machine.cognition.dpdt_v2_native_prog_stage3 import ALL_STAGE3_REGIMES
from hegel_machine.cognition.dpdt_v2_p1_p2_attribution import (
    P1_P2_ARMS,
    run_p1_p2_single_block,
)


def _worker_block(args: Tuple[int, int, int, bool]) -> Dict[str, Any]:
    seed, n_off, n_on, oracle = args
    return run_p1_p2_single_block(
        seed,
        regimes=ALL_STAGE3_REGIMES,
        arms=P1_P2_ARMS,
        n_off=n_off,
        n_on=n_on,
        compute_oracle_rescue=oracle,
    )


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _paired_stats(
    vals: Sequence[float],
    *,
    alpha_one_sided: float = 0.05,
    boot_seed: int = 2026,
) -> Dict[str, Any]:
    """Paired mean, SD, SE, t-stat, two-sided 95% CI, one-sided bootstrap LCB, W/T/L, and Wilcoxon z."""
    d = np.asarray(vals, dtype=np.float64)
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(max(1, n))
    t_stat = mean_d / se_d if se_d > 1e-12 else (0.0 if abs(mean_d) < 1e-12 else (1e9 if mean_d > 0 else -1e9))
    p_one = (1.0 - _normal_cdf(t_stat)) if se_d > 1e-12 else (0.5 if abs(mean_d) < 1e-12 else (0.0 if mean_d > 0 else 1.0))

    # Two-sided 95% bootstrap CI + one-sided LCB
    rng = np.random.default_rng(boot_seed)
    boot = np.mean(d[rng.integers(0, n, size=(6000, n))], axis=1)
    lcb = float(np.quantile(boot, alpha_one_sided))
    ci_lo = float(np.quantile(boot, 0.025))
    ci_hi = float(np.quantile(boot, 0.975))

    # Wilcoxon signed-rank normal approximation (non-zero differences)
    nz = d[np.abs(d) > 1e-12]
    m = len(nz)
    if m > 0:
        order = np.argsort(np.abs(nz))
        ranks = np.empty(m, dtype=np.float64)
        # Average ranks for ties
        abs_sorted = np.abs(nz[order])
        i = 0
        while i < m:
            j = i
            while j + 1 < m and abs(abs_sorted[j + 1] - abs_sorted[i]) <= 1e-12:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        w_plus = float(np.sum(ranks[nz > 0]))
        mu_w = m * (m + 1) / 4.0
        sd_w = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
        wilc_z = (w_plus - mu_w) / max(1e-12, sd_w)
        wilc_p_one = 1.0 - _normal_cdf(wilc_z)
    else:
        wilc_z, wilc_p_one = 0.0, 0.5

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
        "wilcoxon_z": round(wilc_z, 3),
        "wilcoxon_p_one": round(wilc_p_one, 6),
        "alpha_one_sided": alpha_one_sided,
        "w_t_l": f"{wins}/{ties}/{losses}",
    }


def _aggregate(blocks: List[Dict[str, Any]], *, phase: str, elapsed_sec: float) -> Dict[str, Any]:
    n_blocks = len(blocks)
    tot_conflicts = sum(b["soundness_conflicts"] for b in blocks)
    tot_ret_viol = sum(b["retention_violations"] for b in blocks)
    t6_inval = sum(b["regimes"]["T6_NativeLiveDrift"]["FTR_SignedPrior_C0"]["cver_invalidations"] for b in blocks)
    tot_dup_ev = sum(
        b["regimes"][r][a]["duplicate_evidence_count"]
        for b in blocks
        for r in ALL_STAGE3_REGIMES
        for a in P1_P2_ARMS
    )

    arm_block_hp: Dict[str, List[float]] = {a: [] for a in P1_P2_ARMS}
    arm_reg_block_hp: Dict[str, Dict[str, List[float]]] = {a: {r: [] for r in ALL_STAGE3_REGIMES} for a in P1_P2_ARMS}
    arm_block_verif: Dict[str, List[int]] = {a: [] for a in P1_P2_ARMS}

    cost_keys = (
        "total_wall_ms",
        "archive_ingest_ms",
        "cert_screen_wall_ms",
        "rank_train_ms",
        "rank1_update_ms",
        "verif_ms",
        "retention_audit_ms",
        "other_overhead_ms",
    )
    arm_costs: Dict[str, Dict[str, List[float]]] = {a: {k: [] for k in cost_keys} for a in P1_P2_ARMS}

    # Aggregate trial-level telemetry per arm
    telem_keys = (
        "contradiction_steps",
        "trial0_passes",
        "trial0_fails",
        "step_passes",
        "failed_t0_rescues",
        "rerank_opportunities",
        "rerank_order_changes",
        "sum_first_pass_trial",
        "n_first_pass_trial",
        "trial0_agree_num",
        "trial0_agree_den",
        "oracle_opp_steps",
        "baseline_total_failures",
        "oracle_rescuable_failures",
    )
    arm_telem: Dict[str, Dict[str, int]] = {a: {k: 0 for k in telem_keys} for a in P1_P2_ARMS}

    for b in blocks:
        for a in P1_P2_ARMS:
            rhps = []
            sv = 0
            csums = {k: 0.0 for k in cost_keys}
            for r in ALL_STAGE3_REGIMES:
                st = b["regimes"][r][a]
                rhps.append(st["mean_hp"])
                arm_reg_block_hp[a][r].append(round(st["mean_hp"], 6))
                sv += st["sum_verif_calls"]
                for k in cost_keys:
                    csums[k] += st[k]
                for tk in telem_keys:
                    arm_telem[a][tk] += st[tk]
            arm_block_hp[a].append(round(float(np.mean(rhps)), 6))
            arm_block_verif[a].append(sv)
            for k in cost_keys:
                arm_costs[a][k].append(csums[k])

    arms_summary: Dict[str, Any] = {}
    for a in P1_P2_ARMS:
        t = arm_telem[a]
        csteps = max(1, t["contradiction_steps"])
        t0f = max(1, t["trial0_fails"])
        ropp = max(1, t["rerank_opportunities"])
        nfp = max(1, t["n_first_pass_trial"])
        t0den = max(1, t["trial0_agree_den"])
        entry: Dict[str, Any] = {
            "overall_hp_mean": round(float(np.mean(arm_block_hp[a])), 4),
            "overall_hp_std": round(float(np.std(arm_block_hp[a], ddof=1)) if n_blocks > 1 else 0.0, 4),
            "mean_verif_calls": round(float(np.mean(arm_block_verif[a])), 1),
            "regime_means": {r: round(float(np.mean(arm_reg_block_hp[a][r])), 4) for r in ALL_STAGE3_REGIMES},
            "costs_ms": {k: round(float(np.mean(arm_costs[a][k])), 2) for k in cost_keys},
            "trial_telemetry": {
                "contradiction_steps": t["contradiction_steps"],
                "trial0_pass_rate": round(t["trial0_passes"] / csteps, 4),
                "trial0_fail_rate": round(t["trial0_fails"] / csteps, 4),
                "step_pass_rate": round(t["step_passes"] / csteps, 4),
                "failed_t0_rescue_rate": round(t["failed_t0_rescues"] / t0f, 4),
                "mean_first_pass_trial": round(t["sum_first_pass_trial"] / nfp, 4),
                "trial0_agreement_vs_S_SignedPrior_plus_C0": round(t["trial0_agree_num"] / t0den, 4),
                "rerank_order_change_rate": round(t["rerank_order_changes"] / ropp, 4) if t["rerank_opportunities"] > 0 else None,
            },
        }
        if a == "S_SignedPrior_plus_C0" and t["oracle_opp_steps"] > 0:
            entry["opportunity_space"] = {
                "trial0_fail_with_budget_and_choices_rate": round(t["oracle_opp_steps"] / csteps, 4),
                "baseline_step_failure_rate": round(t["baseline_total_failures"] / csteps, 4),
                "oracle_rescuable_failure_rate_of_all_steps": round(t["oracle_rescuable_failures"] / csteps, 4),
                "oracle_rescuable_fraction_of_failures": round(
                    t["oracle_rescuable_failures"] / max(1, t["baseline_total_failures"]), 4
                ),
            }
        arms_summary[a] = entry

    def _diff(a: str, b: str) -> np.ndarray:
        return np.asarray(arm_block_hp[a]) - np.asarray(arm_block_hp[b])

    def _reg_diff(a: str, b: str, r: str) -> np.ndarray:
        return np.asarray(arm_reg_block_hp[a][r]) - np.asarray(arm_reg_block_hp[b][r])

    # P1 One-Shot Satisficing Contrasts + per-regime decomposition
    p1_contrasts: Dict[str, Any] = {
        "P1_FTR_vs_S_SignedPrior_plus_C0_overall": _paired_stats(
            _diff("FTR_SignedPrior_C0", "S_SignedPrior_plus_C0"), alpha_one_sided=0.025, boot_seed=101
        ),
        "P1_FTR_vs_A10_Trans_BALD_overall": _paired_stats(
            _diff("FTR_SignedPrior_C0", "A10_Trans_BALD"), alpha_one_sided=0.025, boot_seed=102
        ),
        "P1_A10_vs_S_SignedPrior_plus_C0_overall": _paired_stats(
            _diff("A10_Trans_BALD", "S_SignedPrior_plus_C0"), alpha_one_sided=0.025, boot_seed=103
        ),
        "P1_FTR_vs_S_SignedPrior_plus_C0_verif_diff": _paired_stats(
            np.asarray(arm_block_verif["FTR_SignedPrior_C0"], dtype=float)
            - np.asarray(arm_block_verif["S_SignedPrior_plus_C0"], dtype=float),
            alpha_one_sided=0.05,
            boot_seed=104,
        ),
    }
    for idx_r, r in enumerate(ALL_STAGE3_REGIMES):
        p1_contrasts[f"P1_FTR_vs_Ctrl_{r}"] = _paired_stats(
            _reg_diff("FTR_SignedPrior_C0", "S_SignedPrior_plus_C0", r), alpha_one_sided=0.05, boot_seed=110 + idx_r
        )

    # P2 Certified Negative Evidence 2x2 & Component Attribution Contrasts
    b00 = np.asarray(arm_block_hp["B00_NoCertNeg_NoC0"])
    b01 = np.asarray(arm_block_hp["B01_NoCertNeg_WithC0"])
    b10_base = np.asarray(arm_block_hp["B10_CertNegBase_NoC0"])
    b11_base = np.asarray(arm_block_hp["B11_CertNegBase_WithC0"])
    b11_pv0 = np.asarray(arm_block_hp["B11_ProofZeroW0_WithC0"])
    b10_full = np.asarray(arm_block_hp["B10_Full_CertNegProof_NoC0"])
    b11_full = np.asarray(arm_block_hp["S_SignedPrior_plus_C0"])

    p2_contrasts: Dict[str, Any] = {
        # Full 2x2 (Certified Neg Supervision + proof_vec/w0  x  Hard C0 Online Screen)
        "P2_Full_Main_CertNeg_NoC0 (B10_Full - B00)": _paired_stats(b10_full - b00, alpha_one_sided=0.0125, boot_seed=201),
        "P2_Full_Main_CertNeg_WithC0 (B11_Full - B01)": _paired_stats(b11_full - b01, alpha_one_sided=0.0125, boot_seed=202),
        "P2_Full_Main_HardC0_NoCertNeg (B01 - B00)": _paired_stats(b01 - b00, alpha_one_sided=0.0125, boot_seed=203),
        "P2_Full_Main_HardC0_WithCertNeg (B11_Full - B10_Full)": _paired_stats(b11_full - b10_full, alpha_one_sided=0.0125, boot_seed=204),
        "P2_Full_Interaction (B11_Full - B10_Full - B01 + B00)": _paired_stats(b11_full - b10_full - b01 + b00, alpha_one_sided=0.025, boot_seed=205),
        "P2_Full_Joint_Gain (B11_Full - B00)": _paired_stats(b11_full - b00, alpha_one_sided=0.0125, boot_seed=206),
        # Decomposed Base-62d 2x2 (Pure untyped negative label retention WITHOUT proof_kind_vec!)
        "P2_Base_UntypedNeg_NoC0 (B10_Base - B00)": _paired_stats(b10_base - b00, alpha_one_sided=0.025, boot_seed=211),
        "P2_Base_UntypedNeg_WithC0 (B11_Base - B01)": _paired_stats(b11_base - b01, alpha_one_sided=0.025, boot_seed=212),
        "P2_Base_Interaction (B11_Base - B10_Base - B01 + B00)": _paired_stats(b11_base - b10_base - b01 + b00, alpha_one_sided=0.025, boot_seed=213),
        # Exact 3-step mechanistic waterfall WITH Hard C0 (B01 -> B11_Base -> B11_ProofZeroW0 -> B11_Full):
        "P2_Waterfall_ProofVec_Only_WithC0 (B11_ProofZeroW0 - B11_Base)": _paired_stats(b11_pv0 - b11_base, alpha_one_sided=0.025, boot_seed=221),
        "P2_Waterfall_SignedW0_Only_WithC0 (B11_Full - B11_ProofZeroW0)": _paired_stats(b11_full - b11_pv0, alpha_one_sided=0.025, boot_seed=222),
        "P2_Waterfall_ProofZeroW0_vs_B01 (B11_ProofZeroW0 - B01)": _paired_stats(b11_pv0 - b01, alpha_one_sided=0.025, boot_seed=223),
        "P2_ProofVecPlusW0_Total_WithC0 (B11_Full - B11_Base)": _paired_stats(b11_full - b11_base, alpha_one_sided=0.025, boot_seed=224),
        "P2_ProofVecPlusW0_Total_NoC0 (B10_Full - B10_Base)": _paired_stats(b10_full - b10_base, alpha_one_sided=0.025, boot_seed=225),
        # Verifier call savings from Hard C0
        "P2_VerifSavings_WithCertNeg (B11_Full - B10_Full)": _paired_stats(
            np.asarray(arm_block_verif["S_SignedPrior_plus_C0"], dtype=float)
            - np.asarray(arm_block_verif["B10_Full_CertNegProof_NoC0"], dtype=float),
            alpha_one_sided=0.05,
            boot_seed=231,
        ),
    }

    p1_c = p1_contrasts["P1_FTR_vs_S_SignedPrior_plus_C0_overall"]
    p1_sci_pass = (p1_c["mean_diff"] >= 0.02) and (p1_c["boot_lcb"] > 0.0) and (tot_conflicts == 0) and (tot_ret_viol == 0)
    p1_eng_pos = (p1_c["boot_lcb"] > 0.0) and (tot_conflicts == 0) and (tot_ret_viol == 0)
    p1_verdict = (
        "SCIENTIFIC_PASS_2PP"
        if p1_sci_pass
        else ("ENGINEERING_POSITIVE_LT_2PP" if p1_eng_pos else ("NULL_OR_TIE" if p1_c["boot_ci95"][1] >= 0.0 else "DEGRADATION_CLOSE_ROUTE"))
    )

    return {
        "phase": phase,
        "n_blocks": n_blocks,
        "seeds": [b["block_seed"] for b in blocks],
        "elapsed_sec": round(elapsed_sec, 2),
        "safety": {
            "soundness_conflicts": tot_conflicts,
            "retention_violations": tot_ret_viol,
            "t6_live_contract_invalidations": t6_inval,
            "duplicate_evidence_count": tot_dup_ev,
        },
        "arms": arms_summary,
        "p1_contrasts": p1_contrasts,
        "p1_verdict": p1_verdict,
        "p2_contrasts": p2_contrasts,
        # COMPLETE raw per-block evidence archive (requested by 6.2 Extra High §1.1!)
        "raw_block_hp": arm_block_hp,
        "raw_block_verif": arm_block_verif,
        "raw_regime_block_hp": arm_reg_block_hp,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("preflight", "confirm"), default="preflight")
    ap.add_argument("--n-blocks", type=int, default=None)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    if args.phase == "preflight":
        n_blocks = args.n_blocks or 8
        seeds = list(range(100, 100 + n_blocks))
        oracle = True
        out_name = f"dpdt_v2_p1_p2_preflight{n_blocks}.json"
    else:
        n_blocks = args.n_blocks or 48
        seeds = list(range(5000, 5000 + n_blocks))
        oracle = False
        out_name = f"dpdt_v2_p1_p2_confirm{n_blocks}_s5000.json"

    t0 = time.perf_counter()
    tasks = [(s, 6, 6, oracle) for s in seeds]
    if args.workers <= 1:
        blocks = [_worker_block(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            blocks = list(ex.map(_worker_block, tasks))
    elapsed = time.perf_counter() - t0

    report = _aggregate(blocks, phase=args.phase, elapsed_sec=elapsed)
    out_p = Path(__file__).resolve().parents[1] / "results" / out_name
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"=== P1+P2 STUDY ({args.phase.upper()}, N={n_blocks}, {elapsed:.1f}s) ===")
    s = report["safety"]
    print(f"Conflicts={s['soundness_conflicts']} | RetViol={s['retention_violations']} | T6_Inval={s['t6_live_contract_invalidations']} | DupEv={s['duplicate_evidence_count']}")
    print(f"{'Arm':30s} | {'HP':>6s} | {'Verif':>6s} | {'Wall':>6s} | {'T0Pass':>6s} | {'Rescue':>6s} | T1     T2     T3     T4     T5     T6")
    print("-" * 124)
    for a in P1_P2_ARMS:
        st = report["arms"][a]
        rm = st["regime_means"]
        tl = st["trial_telemetry"]
        print(
            f"{a:30s} | {st['overall_hp_mean']:6.4f} | {st['mean_verif_calls']:6.1f} | {st['costs_ms']['total_wall_ms']:6.1f} | "
            f"{tl['trial0_pass_rate']:6.3f} | {tl['failed_t0_rescue_rate']:6.3f} | "
            f"{rm['T1_NativeRelated']:.4f} {rm['T2_NativeContractPerturb']:.4f} {rm['T3_IndependentNative']:.4f} "
            f"{rm['T4_NativeCompOOD']:.4f} {rm['T5_NativeTightBudget']:.4f} {rm['T6_NativeLiveDrift']:.4f}"
        )
    if "opportunity_space" in report["arms"]["S_SignedPrior_plus_C0"]:
        print("\n=== PREFLIGHT OPPORTUNITY SPACE (S_SignedPrior_plus_C0) ===")
        print(json.dumps(report["arms"]["S_SignedPrior_plus_C0"]["opportunity_space"], indent=2))
    print(f"\n=== P1 VERDICT: {report['p1_verdict']} ===")
    for k, v in report["p1_contrasts"].items():
        print(f"  {k:44s}: d={v['mean_diff']:+.5f} (sd={v['sd_diff']:.5f}, LCB={v['boot_lcb']:+.5f}, CI95={v['boot_ci95']}, w/t/l={v['w_t_l']}, wilc_p={v['wilcoxon_p_one']:.4f})")
    print("\n=== P2 CERTIFIED NEGATIVE EVIDENCE ATTRIBUTION ===")
    for k, v in report["p2_contrasts"].items():
        print(f"  {k:54s}: d={v['mean_diff']:+.5f} (sd={v['sd_diff']:.5f}, LCB={v['boot_lcb']:+.5f}, CI95={v['boot_ci95']}, w/t/l={v['w_t_l']})")
    print(f"\nSaved: {out_p}")


if __name__ == "__main__":
    main()
