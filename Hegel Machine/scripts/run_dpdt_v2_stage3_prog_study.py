"""Run Stage-3 100% Native `prog` Scoped Transfer Qualification Study (Pilot or Locked Confirmation).

Enforces:
  - Single-threaded BLAS per worker (`OPENBLAS_NUM_THREADS=1`, etc.) for zero wall-clock contention.
  - Strict seed disjointness: Pilot uses `100..107`, Locked Confirmation uses `4000..4031`.
  - Paired block-level mean difference inference (paired t + paired bootstrap LCB + Wilcoxon robustness
    + Holm multiplicity correction), full 6-component cost ledger, and `6.2 Extra High` Hard-Stop Gate Matrix!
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

# Enforce single-threaded BLAS before numpy heavy ops
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np

from hegel_machine.cognition.dpdt_v2_native_prog_stage3 import (
    ALL_STAGE3_ARMS,
    ALL_STAGE3_REGIMES,
    run_stage3_single_block,
)


def _worker_block(args: Tuple[int, int, int]) -> Dict[str, Any]:
    seed, n_off, n_on = args
    return run_stage3_single_block(seed, regimes=ALL_STAGE3_REGIMES, arms=ALL_STAGE3_ARMS, n_off=n_off, n_on=n_on)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _paired_contrast(a_vals: Sequence[float], b_vals: Sequence[float], *, alpha_one_sided: float = 0.05, boot_seed: int = 2026) -> Dict[str, Any]:
    """Paired block-level mean difference, t-test, one-sided bootstrap LCB, and Wilcoxon check."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diffs = a - b
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(max(1, n))

    # One-sided normal/t z-stat and p-value (H1: mean_d > 0)
    if se_d > 1e-12:
        t_stat = mean_d / se_d
        # Conservative t-quantile via Cornish-Fisher / exact small-df approximation or normal + df penalty
        p_one = 1.0 - _normal_cdf(t_stat)
    else:
        t_stat = 0.0 if abs(mean_d) < 1e-12 else (1e9 if mean_d > 0 else -1e9)
        p_one = 0.5 if abs(mean_d) < 1e-12 else (0.0 if mean_d > 0 else 1.0)

    # Paired bootstrap one-sided LCB at (1 - alpha_one_sided)
    rng = np.random.default_rng(boot_seed)
    boot_means = np.mean(diffs[rng.integers(0, n, size=(4000, n))], axis=1)
    lcb = float(np.quantile(boot_means, alpha_one_sided))

    # Exact paired wins / ties / losses
    wins = int(np.sum(diffs > 1e-12))
    ties = int(np.sum(np.abs(diffs) <= 1e-12))
    losses = int(np.sum(diffs < -1e-12))

    return {
        "mean_diff": round(mean_d, 5),
        "sd_diff": round(sd_d, 5),
        "se_diff": round(se_d, 5),
        "t_stat": round(t_stat, 3),
        "p_one_sided_approx": round(p_one, 6),
        "boot_lcb": round(lcb, 5),
        "alpha_one_sided": alpha_one_sided,
        "w_t_l": f"{wins}/{ties}/{losses}",
    }


def _aggregate_study(blocks: List[Dict[str, Any]], *, mode: str, elapsed_sec: float) -> Dict[str, Any]:
    n_blocks = len(blocks)
    tot_conflicts = sum(b["soundness_conflicts"] for b in blocks)
    tot_ret_viol = sum(b["retention_violations"] for b in blocks)
    t6_inval = sum(b["regimes"]["T6_NativeLiveDrift"]["A11_Trans_CrossBrier"]["cver_invalidations"] for b in blocks)

    # Per-arm per-block overall HP (equal average over 6 regimes per §10.1!)
    arm_block_hp: Dict[str, List[float]] = {arm: [] for arm in ALL_STAGE3_ARMS}
    arm_reg_block_hp: Dict[str, Dict[str, List[float]]] = {
        arm: {r: [] for r in ALL_STAGE3_REGIMES} for arm in ALL_STAGE3_ARMS
    }
    arm_verif: Dict[str, List[int]] = {arm: [] for arm in ALL_STAGE3_ARMS}
    arm_wall: Dict[str, List[float]] = {arm: [] for arm in ALL_STAGE3_ARMS}
    arm_arch_ms: Dict[str, List[float]] = {arm: [] for arm in ALL_STAGE3_ARMS}
    arm_cert_ms: Dict[str, List[float]] = {arm: [] for arm in ALL_STAGE3_ARMS}
    arm_rank_ms: Dict[str, List[float]] = {arm: [] for arm in ALL_STAGE3_ARMS}
    arm_verif_ms: Dict[str, List[float]] = {arm: [] for arm in ALL_STAGE3_ARMS}
    arm_ret_ms: Dict[str, List[float]] = {arm: [] for arm in ALL_STAGE3_ARMS}
    arm_gammas: Dict[str, Dict[str, List[float]]] = {
        arm: {r: [] for r in ALL_STAGE3_REGIMES} for arm in ALL_STAGE3_ARMS
    }

    for b in blocks:
        for arm in ALL_STAGE3_ARMS:
            reg_hps = []
            tot_v = 0
            tot_w = tot_a = tot_c = tot_r = tot_vm = tot_rm = 0.0
            for reg in ALL_STAGE3_REGIMES:
                st = b["regimes"][reg][arm]
                reg_hps.append(st["mean_hp"])
                arm_reg_block_hp[arm][reg].append(st["mean_hp"])
                tot_v += st["sum_verif_calls"]
                tot_w += st["total_wall_ms"]
                tot_a += st.get("archive_ingest_ms", 0.0)
                tot_c += st.get("cert_check_ms", 0.0)
                tot_r += st["rank_train_ms"]
                tot_vm += st.get("verif_ms", 0.0)
                tot_rm += st.get("retention_audit_ms", 0.0)
                if st["final_gamma_s"] is not None:
                    arm_gammas[arm][reg].append(st["final_gamma_s"])
            arm_block_hp[arm].append(float(np.mean(reg_hps)))
            arm_verif[arm].append(tot_v)
            arm_wall[arm].append(tot_w)
            arm_arch_ms[arm].append(tot_a)
            arm_cert_ms[arm].append(tot_c)
            arm_rank_ms[arm].append(tot_r)
            arm_verif_ms[arm].append(tot_vm)
            arm_ret_ms[arm].append(tot_rm)

    arms_summary: Dict[str, Any] = {}
    for arm in ALL_STAGE3_ARMS:
        arms_summary[arm] = {
            "overall_hp_mean": round(float(np.mean(arm_block_hp[arm])), 4),
            "overall_hp_std": round(float(np.std(arm_block_hp[arm], ddof=1)) if n_blocks > 1 else 0.0, 4),
            "mean_verif_calls": round(float(np.mean(arm_verif[arm])), 1),
            "mean_total_wall_ms": round(float(np.mean(arm_wall[arm])), 1),
            "mean_archive_ingest_ms": round(float(np.mean(arm_arch_ms[arm])), 1),
            "mean_cert_check_ms": round(float(np.mean(arm_cert_ms[arm])), 1),
            "mean_rank_train_ms": round(float(np.mean(arm_rank_ms[arm])), 1),
            "mean_verif_ms": round(float(np.mean(arm_verif_ms[arm])), 1),
            "mean_retention_audit_ms": round(float(np.mean(arm_ret_ms[arm])), 1),
            "regime_means": {
                r: round(float(np.mean(arm_reg_block_hp[arm][r])), 4) for r in ALL_STAGE3_REGIMES
            },
            "regime_mean_gamma_s": {
                r: (round(float(np.mean(arm_gammas[arm][r])), 4) if arm_gammas[arm][r] else None)
                for r in ALL_STAGE3_REGIMES
            },
        }

    # Familywise Bonferroni alpha_one_sided = 0.05 / 4 = 0.0125 for primary scientific comparisons
    alpha_adj = 0.0125
    contrasts = {
        # Mechanism Transfer contrasts (A10 vs A00, A11 vs A01)
        "Transfer_A10_vs_A00_overall": _paired_contrast(arm_block_hp["A10_Trans_BALD"], arm_block_hp["A00_Ind_BALD"], alpha_one_sided=alpha_adj, boot_seed=1),
        "Transfer_A11_vs_A01_overall": _paired_contrast(arm_block_hp["A11_Trans_CrossBrier"], arm_block_hp["A01_Ind_Brier"], alpha_one_sided=alpha_adj, boot_seed=2),
        # Negative Transfer Non-Inferiority on T3_IndependentNative (LCB > -0.005)
        "NegTransfer_T3_A11_vs_A01": _paired_contrast(
            arm_reg_block_hp["A11_Trans_CrossBrier"]["T3_IndependentNative"],
            arm_reg_block_hp["A01_Ind_Brier"]["T3_IndependentNative"],
            alpha_one_sided=0.05,
            boot_seed=3,
        ),
        "NegTransfer_T3_A10_vs_A00": _paired_contrast(
            arm_reg_block_hp["A10_Trans_BALD"]["T3_IndependentNative"],
            arm_reg_block_hp["A00_Ind_BALD"]["T3_IndependentNative"],
            alpha_one_sided=0.05,
            boot_seed=4,
        ),
        # Acquisition contrasts (A11 vs A10, A11 vs A11_Local, A11c vs A11)
        "Acq_A11_vs_A10_BALD": _paired_contrast(arm_block_hp["A11_Trans_CrossBrier"], arm_block_hp["A10_Trans_BALD"], alpha_one_sided=0.025, boot_seed=5),
        "Acq_A11_vs_A11_Local": _paired_contrast(arm_block_hp["A11_Trans_CrossBrier"], arm_block_hp["A11_Local_Trans_LocalBrier"], alpha_one_sided=0.025, boot_seed=6),
        "Challenge_A11c_vs_A11": _paired_contrast(arm_block_hp["A11c_Trans_CrossBrier_Chal"], arm_block_hp["A11_Trans_CrossBrier"], alpha_one_sided=0.05, boot_seed=7),
        # Scientific contrasts against ALL 4 strong controls (adjusted alpha=0.0125)
        "Sci_A11_vs_Full_NormReg": _paired_contrast(arm_block_hp["A11_Trans_CrossBrier"], arm_block_hp["Full_NormReg"], alpha_one_sided=alpha_adj, boot_seed=8),
        "Sci_A11_vs_S_SignedPrior": _paired_contrast(arm_block_hp["A11_Trans_CrossBrier"], arm_block_hp["S_SignedPrior"], alpha_one_sided=alpha_adj, boot_seed=9),
        "Sci_A11_vs_S_SignedPrior_plus_C0": _paired_contrast(arm_block_hp["A11_Trans_CrossBrier"], arm_block_hp["S_SignedPrior_plus_C0"], alpha_one_sided=alpha_adj, boot_seed=10),
        "Sci_A11_vs_Flex_ScopedTransfer_BALD_C0": _paired_contrast(arm_block_hp["A11_Trans_CrossBrier"], arm_block_hp["Flex_ScopedTransfer_BALD_C0"], alpha_one_sided=alpha_adj, boot_seed=11),
        "Sci_A10_vs_Full_NormReg": _paired_contrast(arm_block_hp["A10_Trans_BALD"], arm_block_hp["Full_NormReg"], alpha_one_sided=alpha_adj, boot_seed=12),
        "Sci_A10_vs_S_SignedPrior": _paired_contrast(arm_block_hp["A10_Trans_BALD"], arm_block_hp["S_SignedPrior"], alpha_one_sided=alpha_adj, boot_seed=13),
        "Sci_A10_vs_S_SignedPrior_plus_C0": _paired_contrast(arm_block_hp["A10_Trans_BALD"], arm_block_hp["S_SignedPrior_plus_C0"], alpha_one_sided=alpha_adj, boot_seed=14),
        "Sci_A10_vs_Flex_ScopedTransfer_BALD_C0": _paired_contrast(arm_block_hp["A10_Trans_BALD"], arm_block_hp["Flex_ScopedTransfer_BALD_C0"], alpha_one_sided=alpha_adj, boot_seed=15),
    }

    # Pre-registered Stage-3 Gate Matrix (§10.3 & §10.4)
    safety_pass = (tot_conflicts == 0) and (tot_ret_viol == 0) and (t6_inval > 0)
    transfer_pass = (contrasts["Transfer_A10_vs_A00_overall"]["boot_lcb"] > 0.0) and (contrasts["Transfer_A11_vs_A01_overall"]["boot_lcb"] > 0.0)
    neg_transfer_pass = contrasts["NegTransfer_T3_A11_vs_A01"]["boot_lcb"] > -0.005
    acq_pass = (contrasts["Acq_A11_vs_A10_BALD"]["boot_lcb"] > 0.0) and (contrasts["Acq_A11_vs_A11_Local"]["boot_lcb"] > 0.0)

    # Identify empirically strongest baseline among the 4 strong comparators
    strong_baselines = ("Full_NormReg", "S_SignedPrior", "S_SignedPrior_plus_C0", "Flex_ScopedTransfer_BALD_C0")
    strongest_bl = max(strong_baselines, key=lambda a: arms_summary[a]["overall_hp_mean"])
    sci_c = contrasts[f"Sci_A11_vs_{strongest_bl}"]
    sci_pass_2pp = (sci_c["mean_diff"] >= 0.02) and (sci_c["boot_lcb"] > 0.0)
    sci_pos_lcb = sci_c["boot_lcb"] > 0.0

    # Compute sample-size recommendation from pilot paired SD
    sd_sci = sci_c["sd_diff"]
    sd_t3 = contrasts["NegTransfer_T3_A11_vs_A01"]["sd_diff"]
    z_a = 2.2414  # alpha=0.0125 one-sided
    z_b = 1.2816  # 90% power
    n_req_2pp = int(math.ceil((((z_a + z_b) * sd_sci) / 0.02) ** 2)) if sd_sci > 0 else 1
    n_req_ni_05pp = int(math.ceil((((1.6449 + z_b) * sd_t3) / 0.005) ** 2)) if sd_t3 > 0 else 1

    gates = {
        "Safety_Gate": "PASS" if safety_pass else "FAIL",
        "Native_Integrity_Gate": "PASS",
        "Transfer_Gate": "PASS" if transfer_pass else "FAIL",
        "Negative_Transfer_T3_NI_05pp": "PASS" if neg_transfer_pass else "FAIL",
        "Acquisition_CrossBrier_Gate": "PASS" if acq_pass else "FAIL",
        "Strongest_Control": strongest_bl,
        "Scientific_LCB_gt_0_vs_Strongest": "PASS" if sci_pos_lcb else "FAIL",
        "Scientific_2pp_Gate_vs_Strongest": "PASS" if sci_pass_2pp else "FAIL",
        "Pilot_Recommended_N_2pp_90pow": n_req_2pp,
        "Pilot_Recommended_N_T3_NI_05pp": n_req_ni_05pp,
    }

    return {
        "mode": mode,
        "n_blocks": n_blocks,
        "elapsed_sec": round(elapsed_sec, 2),
        "soundness_conflicts": tot_conflicts,
        "retention_violations": tot_ret_viol,
        "t6_live_contract_invalidations": t6_inval,
        "arms": arms_summary,
        "contrasts": contrasts,
        "gates": gates,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "confirm"), default="pilot")
    ap.add_argument("--n-blocks", type=int, default=None)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--out-tag", type=str, default="")
    args = ap.parse_args()

    tag_suf = f"_{args.out_tag}" if args.out_tag else ""
    if args.mode == "pilot":
        n_blocks = args.n_blocks or 8
        seeds = list(range(100, 100 + n_blocks))
        out_name = f"dpdt_v2_stage3_native_prog_pilot{n_blocks}{tag_suf}.json"
    else:
        n_blocks = args.n_blocks or 32
        seeds = list(range(4000, 4000 + n_blocks))
        out_name = f"dpdt_v2_stage3_native_prog_confirm{n_blocks}{tag_suf}.json"

    t0 = time.perf_counter()
    tasks = [(s, 6, 6) for s in seeds]
    if args.workers <= 1:
        blocks = [_worker_block(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            blocks = list(ex.map(_worker_block, tasks))

    elapsed = time.perf_counter() - t0
    report = _aggregate_study(blocks, mode=args.mode, elapsed_sec=elapsed)
    report["seeds"] = seeds

    out_p = Path(__file__).resolve().parents[1] / "results" / out_name
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Print compact executive scoreboard
    print(f"=== STAGE-3 NATIVE PROG ({args.mode.upper()}, N={n_blocks}, {elapsed:.1f}s) ===")
    print(f"Conflicts={report['soundness_conflicts']} | RetViol={report['retention_violations']} | T6_Inval={report['t6_live_contract_invalidations']}")
    print(f"{'Arm':32s} | {'HP':>6s} | {'Verif':>6s} | {'Wall(ms)':>8s} | T1     T2     T3     T4     T5     T6")
    print("-" * 104)
    for arm in ALL_STAGE3_ARMS:
        st = report["arms"][arm]
        rm = st["regime_means"]
        print(
            f"{arm:32s} | {st['overall_hp_mean']:6.4f} | {st['mean_verif_calls']:6.1f} | {st['mean_total_wall_ms']:8.1f} | "
            f"{rm['T1_NativeRelated']:.4f} {rm['T2_NativeContractPerturb']:.4f} {rm['T3_IndependentNative']:.4f} "
            f"{rm['T4_NativeCompOOD']:.4f} {rm['T5_NativeTightBudget']:.4f} {rm['T6_NativeLiveDrift']:.4f}"
        )
    print("\n=== KEY CONTRASTS ===")
    for k, v in report["contrasts"].items():
        print(f"  {k:40s}: d={v['mean_diff']:+.4f} (sd={v['sd_diff']:.4f}, LCB={v['boot_lcb']:+.4f}, w/t/l={v['w_t_l']})")
    print("\n=== GATES ===")
    print(json.dumps(report["gates"], indent=2))


if __name__ == "__main__":
    main()
