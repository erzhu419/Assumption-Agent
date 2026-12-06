"""Two-Family Locked Confirmation Study Runner for Direction A Certified Screening (6 Pro Section 7.1-7.6).

Runs BOTH genuinely distinct, 100% actual-contract-sound task families (`sci4d` & `prog`) across:
  - 6 Sharpened Regimes: R1_Aligned, R2_ShiftAndPremiseInv, R3a_GlobalCorrupt35,
                         R3b_UnrefutedCorrupt35, R4_UnseenCompOOD, R5_FailureOnlyOffline
  - 11 Surgical Arms (including B_EpsExplore, S_LinearCert, S_NonlinearCert, S_SignedPrior,
                      GE_NoFilt_NormReg, P_Penalty_TraceEq [C2 bit-exact check], Repair_NormReg,
                      GE_NoOff, Full_NormReg, PF_PenaltyFilt, ScreeningOnly_NoPol)
  - Cluster/block-paired inference across root-seed blocks (paired mean difference + simultaneous
    Holm/Bonferroni 95% confidence interval + exact two-sided sign test)
  - Full 6-component total wall-clock cost accounting (`C_total`) + optional equal-wall-clock check
  - Explicit `6 Pro` Section 7.6 Exit Gate Scorecard (`PASS` / `FAIL` on every gate!)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from hegel_machine.cognition.checkpoint_storage import write_json_checkpoint  # noqa: E402
from hegel_machine.cognition.dir_a_continual_policy import (  # noqa: E402
    ALL_CERT_REGIMES,
    ALL_STEP1_ARMS,
    FamilyAdapter,
    Step1HegelAgent,
    collect_step1_offline_archive,
)
from hegel_machine.cognition.experiment_runtime import ExecutionTiming, run_process_trials  # noqa: E402

RESERVED_PRIOR_SEEDS = frozenset(list(range(0, 4)) + list(range(1000, 1016)) + list(range(2000, 2008)))
PRIMARY_ARM = "Full_NormReg"
# Pre-registered fixed soft control selected strictly on disjoint dev split (seeds 0..3 -> results/dir_a_step1_dev_freeze_s0_3.json)!
PREREG_SOFT_CONTROL = "S_SignedPrior"
DEV_FREEZE_ARTIFACT = "results/dir_a_step1_dev_freeze_s0_3.json"
ALL_SOFT_CONTROLS = ("S_LinearCert", "S_NonlinearCert", "S_MLP_Cert", "S_SignedPrior")


def _sign_test_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2.0)


def _holm_adjust(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda x: x[1])
    m = len(items)
    out: Dict[str, float] = {}
    rmax = 0.0
    for idx, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, p * (m - idx)))
        out[k] = rmax
    return out


def _paired_ci(diffs: np.ndarray, *, n_family_tests: int = 8) -> Tuple[float, float, float, float]:
    """Return (mean, se, raw_95_lcb, bonferroni_simultaneous_95_lcb) via deterministic bootstrap (10,000 draws)."""
    n = len(diffs)
    mean = float(np.mean(diffs))
    if n <= 1:
        return mean, 0.0, mean, mean
    se = float(np.std(diffs, ddof=1) / math.sqrt(n))
    rng = np.random.default_rng(1234567)
    idx = rng.integers(0, n, size=(10000, n))
    boot_means = diffs[idx].mean(axis=1)
    raw_lcb = float(np.quantile(boot_means, 0.025))
    sim_alpha = 0.05 / max(1, n_family_tests)
    sim_lcb = float(np.quantile(boot_means, sim_alpha / 2.0))
    return mean, se, raw_lcb, sim_lcb


def _run_root_seed_block(args: Tuple[str, int, int, int, int, float]) -> Dict[str, Any]:
    """Run ALL 6 regimes for one independent root-seed block (explicit root-seed cluster unit!)."""
    family, root_seed, n_off, n_on, budget, max_step_ms = args
    adapter = FamilyAdapter(family)
    # Strictly disjoint 100M-strided role namespaces (zero possible collision across families, roles, regimes, or seeds!)
    fam_base = 1_000_000_000 if family == "sci4d" else 2_000_000_000

    regime_records: Dict[str, Any] = {}
    c2_mismatches = 0
    total_soundness_conflicts = 0
    total_retention_violations = 0
    off_world_seeds: List[int] = []
    on_world_seeds: List[int] = []
    off_obs_digests: List[str] = []
    on_obs_digests: List[str] = []
    off_batch_digests: List[str] = []
    on_batch_digests: List[str] = []

    for ridx, reg in enumerate(ALL_CERT_REGIMES):
        off_base = fam_base + 100_000_000 + ridx * 10_000_000 + root_seed * 100
        on_base = fam_base + 200_000_000 + ridx * 10_000_000 + root_seed * 100
        log_seed = fam_base + 300_000_000 + ridx * 10_000_000 + root_seed * 100
        exp_seed = fam_base + 400_000_000 + ridx * 10_000_000 + root_seed * 100

        off_w = [adapter.generate_world(off_base + i, regime=reg, is_offline_source=True, shift_phase=False) for i in range(n_off)]
        on_w = [
            adapter.generate_world(
                on_base + i, regime=reg, is_offline_source=False,
                shift_phase=(reg == "R2_ShiftAndPremiseInv" and i >= (n_on // 2)),
            )
            for i in range(n_on)
        ]
        off_world_seeds.extend(off_base + i for i in range(n_off))
        on_world_seeds.extend(on_base + i for i in range(n_on))
        off_obs_digests.extend(adapter.world_observation_digest(w) for w in off_w)
        on_obs_digests.extend(adapter.world_observation_digest(w) for w in on_w)
        for w in off_w:
            off_batch_digests.extend(adapter.world_batch_digests(w))
        for w in on_w:
            on_batch_digests.extend(adapter.world_batch_digests(w))

        cmode = "global35" if reg == "R3a_GlobalCorrupt35" else ("unrefuted35" if reg == "R3b_UnrefutedCorrupt35" else "none")
        off_stats: Dict[str, Any] = {}
        logs = collect_step1_offline_archive(
            adapter, off_w, budget_per_step=36, corrupt_mode=cmode, seed=log_seed, stats_out=off_stats
        )
        if reg == "R5_FailureOnlyRows":
            logs = [tr for tr in logs if not tr.gate_passed]
        # Record delivered archive counts explicitly (so R5 reports 0 delivered passes alongside pre-filter source stats!)
        off_stats["delivered_n_rows"] = len(logs)
        off_stats["delivered_n_pass_rows"] = sum(1 for tr in logs if tr.gate_passed)
        off_stats["delivered_n_refuted_rows"] = sum(1 for tr in logs if tr.verdict.is_refuted)
        off_stats["delivered_n_unrefuted_rows"] = sum(1 for tr in logs if not tr.verdict.is_refuted)

        archive_screen_ms = float(off_stats["offline_prep_cert_ms"] + off_stats["offline_prep_check_ms"])
        arms_out: Dict[str, Any] = {}
        traces: Dict[str, List[Any]] = {}

        for arm in ALL_STEP1_ARMS:
            ag = Step1HegelAgent(adapter, arm, explore_seed=exp_seed)
            ag.ingest_offline_logs(logs, archive_screen_ms=archive_screen_ms)
            pw = []
            tr_all: List[Any] = []
            for w in on_w:
                res, tr = ag.run_world(
                    w,
                    budget_per_step=budget,
                    max_step_wallclock_ms=(max_step_ms if max_step_ms > 0 else None),
                )
                pw.append(res)
                tr_all.extend(tr)
            traces[arm] = tr_all
            ret_v = int(sum(x["retention_violations"] for x in pw))
            snd_c = int(sum(x["soundness_conflicts"] for x in pw))
            total_retention_violations += ret_v
            total_soundness_conflicts += snd_c
            arms_out[arm] = {
                "heldout_pass_rate": float(np.mean([x["heldout_pass_rate"] for x in pw])),
                "resolution_rate": float(np.mean([x["resolution_rate"] for x in pw])),
                "limiting_pass_rate": float(np.mean([x["limiting_pass_rate"] for x in pw])),
                "retention_violations": ret_v,
                "soundness_conflicts": snd_c,
                "total_verif_calls": int(sum(x["total_verif_calls"] for x in pw)),
                "deferred_fraction": float(np.mean([x["deferred_fraction"] for x in pw])),
                "true_skip_fraction": float(np.mean([x["true_skip_fraction"] for x in pw])),
                "cache_invalidations": int(pw[-1]["cache_invalidations"]),
                "contract_version_invalidations": int(pw[-1]["contract_version_invalidations"]),
                "costs_ms": ag.total_cost_breakdown_ms(),
            }

        if traces["GE_NoFilt_NormReg"] != traces["P_Penalty_TraceEq"]:
            c2_mismatches += 1
        if traces["Full_NormReg"] != traces["PF_PenaltyFilt"]:
            c2_mismatches += 1
        regime_records[reg] = {"offline_stats": off_stats, "arms": arms_out}

    # Block-level equal-weighted mean across all 6 regimes (true independent cluster unit!)
    block_means: Dict[str, Dict[str, float]] = {}
    for arm in ALL_STEP1_ARMS:
        block_means[arm] = {
            "heldout_pass_rate": float(np.mean([regime_records[r]["arms"][arm]["heldout_pass_rate"] for r in ALL_CERT_REGIMES])),
            "resolution_rate": float(np.mean([regime_records[r]["arms"][arm]["resolution_rate"] for r in ALL_CERT_REGIMES])),
            "total_verif_calls": float(np.mean([regime_records[r]["arms"][arm]["total_verif_calls"] for r in ALL_CERT_REGIMES])),
            "total_wall_ms": float(np.mean([regime_records[r]["arms"][arm]["costs_ms"]["total_wall_ms"] for r in ALL_CERT_REGIMES])),
            "cert_plus_check_ms": float(np.mean([
                regime_records[r]["arms"][arm]["costs_ms"]["cert_ms"] + regime_records[r]["arms"][arm]["costs_ms"]["proof_check_ms"]
                for r in ALL_CERT_REGIMES
            ])),
            "verif_ms": float(np.mean([regime_records[r]["arms"][arm]["costs_ms"]["verif_ms"] for r in ALL_CERT_REGIMES])),
        }

    return {
        "family": family,
        "root_seed": root_seed,
        "c2_mismatches": c2_mismatches,
        "total_soundness_conflicts": total_soundness_conflicts,
        "total_retention_violations": total_retention_violations,
        "off_world_seeds": off_world_seeds,
        "on_world_seeds": on_world_seeds,
        "off_obs_digests": off_obs_digests,
        "on_obs_digests": on_obs_digests,
        "off_batch_digests": off_batch_digests,
        "on_batch_digests": on_batch_digests,
        "regimes": regime_records,
        "block_means": block_means,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("sci4d", "prog", "both"), default="both")
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--seed-offset", type=int, default=3000)
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--n-off-worlds", type=int, default=6)
    parser.add_argument("--n-on-worlds", type=int, default=6)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--max-step-ms", type=float, default=0.0, help="Optional equal wall-clock cap per step (ms)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", default="dir_a_step1_two_family.json")
    args = parser.parse_args()

    seed_list = list(range(args.seed_offset, args.seed_offset + args.seeds))
    overlap = sorted(set(seed_list) & RESERVED_PRIOR_SEEDS)
    if args.confirmation:
        if overlap or args.seed_offset != 3000 or args.seeds != 32:
            raise ValueError(f"--confirmation lock failed: requires exact seeds 3000..3031 (n=32, overlap={overlap})")
        if args.family != "both" or args.budget != 8 or args.n_off_worlds != 6 or args.n_on_worlds != 6 or args.max_step_ms != 0.0:
            raise ValueError("--confirmation lock failed: requires family=both, B=8, off=6, on=6, max_step_ms=0.0")

    families = ("sci4d", "prog") if args.family == "both" else (args.family,)
    timing = ExecutionTiming(("run_blocks", "aggregate", "checkpoint"))
    t0 = time.perf_counter()
    print(
        f"[Step-1 Two-Family Certified Screening] families={families} root_blocks={args.seeds} "
        f"(seeds {seed_list[0]}..{seed_list[-1]}, confirmation={args.confirmation}, overlap={len(overlap)}) "
        f"B={args.budget} max_step_ms={args.max_step_ms} workers={args.workers}",
        flush=True,
    )

    tasks = [
        (fam, s, args.n_off_worlds, args.n_on_worlds, args.budget, args.max_step_ms)
        for fam in families
        for s in seed_list
    ]
    with timing.phase("run_blocks"):
        raw_blocks = run_process_trials(_run_root_seed_block, tasks, args.workers)

    with timing.phase("aggregate"):
        # Study-wide source/target world-seed, world-digest, AND per-batch observation-digest disjointness audit (P0 #4!)
        all_off_seeds = [s for b in raw_blocks for s in b["off_world_seeds"]]
        all_on_seeds = [s for b in raw_blocks for s in b["on_world_seeds"]]
        all_off_digests = [d for b in raw_blocks for d in b["off_obs_digests"]]
        all_on_digests = [d for b in raw_blocks for d in b["on_obs_digests"]]
        all_off_batches = [d for b in raw_blocks for d in b["off_batch_digests"]]
        all_on_batches = [d for b in raw_blocks for d in b["on_batch_digests"]]
        seed_overlap_count = len(set(all_off_seeds) & set(all_on_seeds))
        obs_digest_overlap_count = len(set(all_off_digests) & set(all_on_digests))
        batch_digest_overlap_count = len(set(all_off_batches) & set(all_on_batches))
        if seed_overlap_count != 0 or obs_digest_overlap_count != 0 or batch_digest_overlap_count != 0:
            raise AssertionError(
                f"Offline/Online overlap detected! seed_overlap={seed_overlap_count}, "
                f"world_digest_overlap={obs_digest_overlap_count}, batch_digest_overlap={batch_digest_overlap_count}"
            )

        summary: Dict[str, Any] = {
            "config": {
                "families": list(families),
                "n_root_blocks": args.seeds,
                "seed_offset": args.seed_offset,
                "seed_list": seed_list,
                "confirmation_mode": bool(args.confirmation),
                "prior_seed_disjoint_verified": len(overlap) == 0,
                "offline_online_seed_overlap": seed_overlap_count,
                "offline_online_world_digest_overlap": obs_digest_overlap_count,
                "offline_online_batch_digest_overlap": batch_digest_overlap_count,
                "prereg_fixed_soft_control": PREREG_SOFT_CONTROL,
                "dev_freeze_artifact": DEV_FREEZE_ARTIFACT,
                "n_off_worlds": args.n_off_worlds,
                "n_on_worlds": args.n_on_worlds,
                "budget_per_step": args.budget,
                "max_step_wallclock_ms": args.max_step_ms,
                "regimes": list(ALL_CERT_REGIMES),
                "arms": list(ALL_STEP1_ARMS),
            },
            "families": {},
            "preregistered_8_contrasts": {},
            "exit_gate_scorecard": {},
        }

        prereg_raw_p: Dict[str, float] = {}
        prereg_tmp: Dict[str, Any] = {}
        n_joint_regimes = len(families) * len(ALL_CERT_REGIMES)

        for fam in families:
            blocks = sorted([b for b in raw_blocks if b["family"] == fam], key=lambda x: x["root_seed"])
            c2_mis = int(sum(b["c2_mismatches"] for b in blocks))
            snd_c = int(sum(b["total_soundness_conflicts"] for b in blocks))
            ret_v = int(sum(b["total_retention_violations"] for b in blocks))
            r2_inval = int(sum(b["regimes"]["R2_ShiftAndPremiseInv"]["arms"][PRIMARY_ARM]["cache_invalidations"] for b in blocks))
            r2_cver_inval = int(sum(b["regimes"]["R2_ShiftAndPremiseInv"]["arms"][PRIMARY_ARM]["contract_version_invalidations"] for b in blocks))

            print(f"\n==================== FAMILY: {fam.upper()} (n={len(blocks)} root-seed blocks) ====================", flush=True)
            print(
                f"  SoundnessConflicts={snd_c} | RetentionViolations={ret_v} | "
                f"C2_TraceMismatches={c2_mis}/{2*len(blocks)*len(ALL_CERT_REGIMES)} | "
                f"R2_ThresholdShiftInvalidations={r2_cver_inval} (TotalInval={r2_inval})",
                flush=True,
            )

            fam_arm_table: Dict[str, Any] = {}
            print(
                f"  {'Arm':20s} | " + " ".join(f"{r[:6]:>6s}" for r in ALL_CERT_REGIMES)
                + " | MeanHP  Verif  Wall_ms Cert_ms",
                flush=True,
            )
            for arm in ALL_STEP1_ARMS:
                reg_means = {
                    r: float(np.mean([b["regimes"][r]["arms"][arm]["heldout_pass_rate"] for b in blocks]))
                    for r in ALL_CERT_REGIMES
                }
                bm_hp = np.array([b["block_means"][arm]["heldout_pass_rate"] for b in blocks])
                bm_vc = np.array([b["block_means"][arm]["total_verif_calls"] for b in blocks])
                bm_ms = np.array([b["block_means"][arm]["total_wall_ms"] for b in blocks])
                bm_cm = np.array([b["block_means"][arm]["cert_plus_check_ms"] for b in blocks])
                bm_skip = np.array([
                    float(np.mean([b["regimes"][r]["arms"][arm]["true_skip_fraction"] for r in ALL_CERT_REGIMES]))
                    for b in blocks
                ])
                fam_arm_table[arm] = {
                    "regime_means": reg_means,
                    "block_mean_hp": float(bm_hp.mean()),
                    "block_std_hp": float(bm_hp.std(ddof=1)) if len(blocks) > 1 else 0.0,
                    "mean_verif_calls": float(bm_vc.mean()),
                    "mean_total_wall_ms": float(bm_ms.mean()),
                    "mean_cert_check_ms": float(bm_cm.mean()),
                    "mean_verif_ms": float(np.mean([b["block_means"][arm]["verif_ms"] for b in blocks])),
                    "mean_true_skip_fraction": float(bm_skip.mean()),
                    "per_block_hp": [float(x) for x in bm_hp],
                }
                print(
                    f"  {arm:20s} | " + " ".join(f"{reg_means[r]:6.3f}" for r in ALL_CERT_REGIMES)
                    + f" | {bm_hp.mean():6.4f} {bm_vc.mean():6.1f} {bm_ms.mean():7.1f} {bm_cm.mean():7.1f}",
                    flush=True,
                )

            empirical_strongest_soft = max(ALL_SOFT_CONTROLS, key=lambda a: fam_arm_table[a]["block_mean_hp"])
            contrasts_to_report = [
                ("B_EpsExplore", True),
                (PREREG_SOFT_CONTROL, True),
                ("GE_NoFilt_NormReg", True),
                ("Repair_NormReg", True),
                ("S_LinearCert", False),
                ("S_NonlinearCert", False),
                ("S_MLP_Cert", False),
                ("ScreeningOnly_NoPol", False),
                ("GE_NoOff", False),
                ("PF_PenaltyFilt", False),
            ]
            seen_c = set()
            fam_contrasts: Dict[str, Any] = {}
            print(
                f"  -- Block-Paired Contrasts (Full_NormReg minus comparator, n={len(blocks)} blocks, "
                f"prereg_soft={PREREG_SOFT_CONTROL}, empirical_max_soft={empirical_strongest_soft}) --",
                flush=True,
            )
            for comp, is_prereg in contrasts_to_report:
                if comp in seen_c:
                    continue
                seen_c.add(comp)
                diffs = np.array([b["block_means"][PRIMARY_ARM]["heldout_pass_rate"] - b["block_means"][comp]["heldout_pass_rate"] for b in blocks])
                w = int(np.sum(diffs > 1e-9))
                l = int(np.sum(diffs < -1e-9))
                t = int(len(diffs) - w - l)
                p_raw = _sign_test_p(w, l)
                mean_d, se_d, raw_lcb, sim_lcb = _paired_ci(diffs, n_family_tests=8)
                d_ms = float(np.mean([b["block_means"][PRIMARY_ARM]["total_wall_ms"] - b["block_means"][comp]["total_wall_ms"] for b in blocks]))
                d_vc = float(np.mean([b["block_means"][PRIMARY_ARM]["total_verif_calls"] - b["block_means"][comp]["total_verif_calls"] for b in blocks]))
                entry = {
                    "preregistered": is_prereg,
                    "delta_mean_hp": mean_d,
                    "se": se_d,
                    "ci95_raw_lcb": raw_lcb,
                    "ci95_sim8_lcb": sim_lcb,
                    "wtl": [w, t, l],
                    "sign_p_raw": p_raw,
                    "delta_verif_calls": d_vc,
                    "delta_total_wall_ms": d_ms,
                }
                fam_contrasts[comp] = entry
                if is_prereg:
                    key = f"{fam}::vs_{comp}"
                    prereg_raw_p[key] = p_raw
                    prereg_tmp[key] = entry
                tag = "[PREREG]" if is_prereg else "        "
                print(
                    f"  {tag} vs {comp:19s}: dHP={mean_d:+.4f} (sim8_LCB={sim_lcb:+.4f}, W/T/L={w:2d}/{t:2d}/{l:2d}, p={p_raw:.5f}) "
                    f"| dVerif={d_vc:+6.1f} | dWall_ms={d_ms:+7.1f}",
                    flush=True,
                )

            min_reg_lcb = 1.0
            reg_vs_b: Dict[str, Any] = {}
            for reg in ALL_CERT_REGIMES:
                rd = np.array([b["regimes"][reg]["arms"][PRIMARY_ARM]["heldout_pass_rate"] - b["regimes"][reg]["arms"]["B_EpsExplore"]["heldout_pass_rate"] for b in blocks])
                rm, _, _, r_slcb = _paired_ci(rd, n_family_tests=n_joint_regimes)
                reg_vs_b[reg] = {"delta_mean_hp": rm, f"sim{n_joint_regimes}_lcb": r_slcb}
                min_reg_lcb = min(min_reg_lcb, r_slcb)

            drop_keys = ("off_world_seeds", "on_world_seeds", "off_obs_digests", "on_obs_digests", "off_batch_digests", "on_batch_digests")
            clean_blocks = [{k: v for k, v in b.items() if k not in drop_keys} for b in blocks]
            summary["families"][fam] = {
                "soundness_conflicts": snd_c,
                "retention_violations": ret_v,
                "c2_trace_mismatches": c2_mis,
                "r2_live_cache_invalidations": r2_inval,
                "r2_threshold_shift_invalidations": r2_cver_inval,
                "prereg_soft_control": PREREG_SOFT_CONTROL,
                "empirical_strongest_soft_control": empirical_strongest_soft,
                "arms": fam_arm_table,
                "contrasts_vs_Full": fam_contrasts,
                "regime_vs_B_guard": reg_vs_b,
                "min_regime_vs_B_sim_lcb": min_reg_lcb,
                "blocks": clean_blocks,
            }

        holm8 = _holm_adjust(prereg_raw_p)
        print("\n==================== PRE-REGISTERED 8-CONTRAST HOLM FAMILY ====================", flush=True)
        for k, st in prereg_tmp.items():
            st["sign_p_holm8"] = holm8[k]
            summary["preregistered_8_contrasts"][k] = st
            w, t, l = st["wtl"]
            print(
                f"  {k:34s}: dHP={st['delta_mean_hp']:+.4f} sim8_LCB={st['ci95_sim8_lcb']:+.4f} "
                f"(W/T/L={w:2d}/{t:2d}/{l:2d}, p={st['sign_p_raw']:.5f}, holm8={st['sign_p_holm8']:.5f})",
                flush=True,
            )

        all_snd = sum(summary["families"][f]["soundness_conflicts"] for f in families)
        all_ret = sum(summary["families"][f]["retention_violations"] for f in families)
        all_c2 = sum(summary["families"][f]["c2_trace_mismatches"] for f in families)

        def _gate_ok(comp: str, min_delta: float) -> bool:
            for f in families:
                c = summary["families"][f]["contrasts_vs_Full"][comp]
                w, _, l = c["wtl"]
                if not (c["delta_mean_hp"] >= min_delta and c["ci95_sim8_lcb"] > 0.0 and w > l and c.get("sign_p_holm8", 1.0) < 0.05):
                    return False
            return True

        gate_b = _gate_ok("B_EpsExplore", 0.02)
        gate_soft_prereg = _gate_ok(PREREG_SOFT_CONTROL, 0.02)
        gate_beats_all_4_soft = all(
            summary["families"][f]["contrasts_vs_Full"][sc]["delta_mean_hp"] >= 0.02
            and summary["families"][f]["contrasts_vs_Full"][sc]["ci95_sim8_lcb"] > 0.0
            and summary["families"][f]["contrasts_vs_Full"][sc]["wtl"][0] > summary["families"][f]["contrasts_vs_Full"][sc]["wtl"][2]
            for f in families for sc in ALL_SOFT_CONTROLS
        )
        gate_arrow1 = _gate_ok("GE_NoFilt_NormReg", 0.01)
        gate_repair = _gate_ok("Repair_NormReg", 0.01)
        gate_no_reg = all(summary["families"][f]["min_regime_vs_B_sim_lcb"] > -0.02 for f in families)
        gate_cost_vs_soft = all(
            summary["families"][f]["contrasts_vs_Full"][sc]["delta_total_wall_ms"] < 0.0
            for f in families for sc in ALL_SOFT_CONTROLS
        )
        break_even_verif_ms = {}
        for f in families:
            a_f = summary["families"][f]["arms"][PRIMARY_ARM]
            a_b = summary["families"][f]["arms"]["B_EpsExplore"]
            nonverif_diff = (a_f["mean_total_wall_ms"] - a_f["mean_verif_ms"]) - (a_b["mean_total_wall_ms"] - a_b["mean_verif_ms"])
            verif_saved = a_b["mean_verif_calls"] - a_f["mean_verif_calls"]
            break_even_verif_ms[f] = round(nonverif_diff / verif_saved, 3) if verif_saved > 0 else float("inf")
        scorecard = {
            "G1_soundness_and_retention_zero": (all_snd == 0 and all_ret == 0),
            "G2_c2_structured_trace_equivalence": (all_c2 == 0),
            "G3_beats_B_by_002_both_families": gate_b,
            "G4_beats_prereg_soft_by_002_both_families": gate_soft_prereg,
            "G4b_beats_all_4_soft_controls_both_families": gate_beats_all_4_soft,
            "G5_arrow1_beats_GE_by_001_both_families": gate_arrow1,
            "G6_beats_CONCORD_Repair_by_001_both_families": gate_repair,
            "G7_no_regime_degradation_gt_002_joint12": gate_no_reg,
            "G8_strictly_lower_total_wall_ms_than_all_soft": gate_cost_vs_soft,
            "break_even_verif_ms_vs_B": break_even_verif_ms,
            "ALL_GATES_PASSED": (
                all_snd == 0 and all_ret == 0 and all_c2 == 0
                and gate_b and gate_soft_prereg and gate_beats_all_4_soft
                and gate_arrow1 and gate_repair and gate_no_reg and gate_cost_vs_soft
            ),
        }
        summary["exit_gate_scorecard"] = scorecard
        summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        print("\n==================== 6 PRO SECTION 7.6 EXIT GATE SCORECARD ====================", flush=True)
        for gk, gv in scorecard.items():
            if isinstance(gv, bool):
                print(f"  {gk:48s}: {'PASS' if gv else 'FAIL'}", flush=True)
            else:
                print(f"  {gk:48s}: {gv}", flush=True)

    # Take timing snapshot AFTER aggregate phase has exited so phase_seconds['aggregate'] is accurately populated!
    summary["execution_timing"] = timing.result()
    with timing.phase("checkpoint"):
        write_json_checkpoint(Path(args.out), summary, indent=2)
    print(f"\nDONE in {summary['elapsed_sec']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
