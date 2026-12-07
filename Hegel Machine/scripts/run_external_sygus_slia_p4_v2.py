"""CLI Runner for Upgraded Cost-Fair External SyGuS-Comp 2019 PBE_SLIA Benchmark v2.

Evaluates the 2x2 factorial (`Pool K in {1000, 4000}` x `Capped Archive in {Archive-U, Archive-C0}`)
with Lazy Top-Down C0 Screening, Strict Grammar-Admissible Coverage & Optional Strict-Only Trajectories,
Complete Cold (incl. Feature Prep & Archive Materialization) vs Post-Feature & Amortized Cost Ledgers,
Skipped-Candidate Crossover `c_p / (r * c_v_skipped)`, Conditional Trace Frontiers, 90-Family Raw Ledgers,
and Dual-Estimand (`equal_regime_macro` & `pooled_row_weighted`) Family-Clustered Bootstrap Contrasts.

Hard-guarded (`validate_v2_output_path`) to NEVER overwrite any frozen baseline ledger.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np
from scipy import stats as scipy_stats

from hegel_machine.cognition.external_sygus_slia_p4_v2 import (
    CONDITIONAL_TRACE_FRONTIER_SEMANTICS,
    P4_V2_ARCHIVE_MODES,
    P4_V2_ARMS,
    P4_V2_REGIMES,
    PreparedSLIATaskV2,
    TCAL_EXTERNAL_ARMS,
    compute_conditional_trace_verification_frontier,
    compute_conditional_trace_wall_frontier,
    family_clustered_bootstrap_diff,
    prepare_sygus_slia_corpus_v2,
    run_p4_v2_single_split,
)

_WORKER_STATE: Dict[str, Any] = {}

FROZEN_LEDGER_NAMES = frozenset({
    "dir_a_step1_conf32.json",
    "dir_a_step1_dev_freeze_s0_3.json",
    "dpdt_v2_gate05_killscreen.json",
    "dpdt_v2_highd_g09_report.json",
    "dpdt_v2_p1_p2_confirm48_s5000.json",
    "dpdt_v2_p1_p2_preflight8.json",
    "dpdt_v2_stage3_native_prog_confirm48_v2.json",
    "dpdt_v2_stage3_native_prog_pilot8.json",
    "dpdt_v2_stage3_native_prog_pilot8_v2.json",
    "external_sygus_slia_p4_confirm48_s6000.json",
    "external_sygus_slia_p4_sanity4.json",
    "forensics_schur_p2_p4.json",
})


def validate_v2_output_path(out_path: Path) -> Path:
    """Refuse overwriting any frozen baseline ledger (including explicit `--out` targets, P2-A)."""
    resolved = out_path.resolve()
    name = resolved.name
    if name in FROZEN_LEDGER_NAMES:
        raise ValueError(f"Refusing to overwrite protected frozen ledger: {resolved}")
    if name.startswith("external_sygus_slia_p4_") and not name.startswith("external_sygus_slia_p4_v2_"):
        raise ValueError(f"Refusing to write v2 output over non-v2 frozen P4 path: {resolved}")
    results_dir = (Path(__file__).resolve().parents[1] / "results").resolve()
    if resolved.parent == results_dir and not name.startswith("external_sygus_slia_p4_v2_"):
        raise ValueError(f"Outputs inside canonical results/ must start with 'external_sygus_slia_p4_v2_': {resolved}")
    return out_path


def _tcal_available() -> bool:
    try:
        import hegel_machine.cognition.tcal_c0_engine as _m  # noqa: F401

        return hasattr(_m, "build_tcal_policy")
    except Exception:
        return False


def _init_worker(
    pool_k: int,
    archive_modes: Tuple[str, ...],
    regimes: Tuple[str, ...],
    arms: Tuple[str, ...],
    strict_grammar_only: bool,
) -> None:
    _WORKER_STATE["pool_k"] = pool_k
    _WORKER_STATE["corpus"] = prepare_sygus_slia_corpus_v2(max_cands=pool_k)
    _WORKER_STATE["archive_modes"] = archive_modes
    _WORKER_STATE["regimes"] = regimes
    _WORKER_STATE["arms"] = arms
    _WORKER_STATE["strict_grammar_only"] = bool(strict_grammar_only)


def _worker_run_split(split_seed: int) -> Dict[str, Any]:
    return run_p4_v2_single_split(
        split_seed,
        _WORKER_STATE["corpus"],
        archive_modes=_WORKER_STATE["archive_modes"],
        regimes=_WORKER_STATE["regimes"],
        arms=_WORKER_STATE["arms"],
        pool_k=_WORKER_STATE["pool_k"],
        strict_grammar_only=_WORKER_STATE["strict_grammar_only"],
    )


def _seed_paired_diff(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, Any]:
    a_arr = np.asarray(vals_a, dtype=np.float64)
    b_arr = np.asarray(vals_b, dtype=np.float64)
    if a_arr.ndim != 1 or b_arr.ndim != 1 or a_arr.shape != b_arr.shape:
        raise ValueError(f"Paired split arrays must be 1D and equal length; got {a_arr.shape} vs {b_arr.shape}")
    if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
        raise ValueError("Paired split arrays must contain only finite values")
    diffs = a_arr - b_arr
    n = int(diffs.size)
    if n < 2:
        return {
            "estimand": "seed_paired_equal_regime_macro_on_frozen_90_family_corpus",
            "n_splits": n,
            "mean_diff": (float(np.mean(diffs)) if n > 0 else None),
            "paired_sd": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "t_stat": None,
            "p_one_sided_gt": None,
            "p_two_sided": None,
            "inference_status": "insufficient_n_lt_2",
            "wins": int(np.sum(diffs > 1e-12)) if n > 0 else 0,
            "ties": int(np.sum(np.abs(diffs) <= 1e-12)) if n > 0 else 0,
            "losses": int(np.sum(diffs < -1e-12)) if n > 0 else 0,
        }
    mean_d = float(np.mean(diffs))
    wins = int(np.sum(diffs > 1e-12))
    ties = int(np.sum(np.abs(diffs) <= 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(n)
    if se_d > 1e-12:
        t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
        ci_lo: Optional[float] = float(mean_d - t_crit * se_d)
        ci_hi: Optional[float] = float(mean_d + t_crit * se_d)
        t_stat: Optional[float] = float(mean_d / se_d)
        p_one: Optional[float] = float(scipy_stats.t.sf(t_stat, df=n - 1))
        p_two: Optional[float] = float(2.0 * min(p_one, 1.0 - p_one))
        inf_status = "ok"
    elif abs(mean_d) <= 1e-15:
        ci_lo = 0.0
        ci_hi = 0.0
        t_stat = 0.0
        p_one = 1.0
        p_two = 1.0
        inf_status = "zero_diff_zero_var"
    else:
        ci_lo = None
        ci_hi = None
        t_stat = None
        p_one = None
        p_two = None
        inf_status = "degenerate_zero_variance_nonzero_diff"
    return {
        "estimand": "seed_paired_equal_regime_macro_on_frozen_90_family_corpus",
        "n_splits": n,
        "mean_diff": mean_d,
        "paired_sd": sd_d,
        "se": se_d,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "t_stat": t_stat,
        "p_one_sided_gt": p_one,
        "p_two_sided": p_two,
        "inference_status": inf_status,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def _aggregate_cell(
    splits: Sequence[Dict[str, Any]],
    *,
    corpus: Sequence[PreparedSLIATaskV2],
    archive_mode: str,
    regimes: Sequence[str],
    arms: Sequence[str],
    strict_grammar_only: bool = False,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    ckeys = (
        "cold_total_wall_ms",
        "post_feature_subtotal_ms",
        "amortized_online_wall_ms",
        "total_wall_ms",
        "archive_ingest_ms",
        "cert_screen_wall_ms",
        "rank_train_ms",
        "rank1_update_ms",
        "verif_ms",
        "other_overhead_ms",
    )
    cold_subkeys = (
        "feature_prep_ms",
        "cold_compile_ms",
        "archive_screen_ms",
        "archive_verif_ms",
        "archive_collection_overhead_ms",
        "archive_fit_ms",
        "online_cert_ms",
        "online_rank_ms",
        "online_verif_ms",
        "online_other_ms",
    )
    arm_ledgers: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    arm_reg_sr: Dict[str, Dict[str, List[float]]] = {a: {r: [] for r in regimes} for a in arms}
    arm_reg_raw_adm_sr: Dict[str, Dict[str, List[float]]] = {a: {r: [] for r in regimes} for a in arms}
    arm_split_sr: Dict[str, List[float]] = {a: [] for a in arms}
    arm_split_raw_adm_sr: Dict[str, List[float]] = {a: [] for a in arms}
    arm_costs: Dict[str, Dict[str, List[float]]] = {a: {k: [] for k in ckeys} for a in arms}
    arm_cold_parts: Dict[str, Dict[str, List[float]]] = {a: {k: [] for k in cold_subkeys} for a in arms}
    arm_fit_telemetry: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    arch_stats_list: List[Dict[str, Any]] = []

    seen_split_seeds = [int(sp["split_seed"]) for sp in splits]
    if len(set(seen_split_seeds)) != len(seen_split_seeds):
        raise ValueError(f"Duplicate split_seed records in _aggregate_cell: {seen_split_seeds}")

    for sp in splits:
        am_block = sp["archive_modes"][archive_mode]
        for r in regimes:
            arch_stats_list.append(am_block["archive_stats"][r])
        for a in arms:
            rsrs: List[float] = []
            adm_srs: List[float] = []
            cs = {k: 0.0 for k in ckeys}
            cparts = {k: 0.0 for k in cold_subkeys}
            for r in regimes:
                st = am_block["regimes"][r][a]
                rsrs.append(float(st["solve_rate"]))
                adm_srs.append(float(st["first_raw_return_grammar_admissible_rate"]))
                arm_reg_sr[a][r].append(float(st["solve_rate"]))
                arm_reg_raw_adm_sr[a][r].append(float(st["first_raw_return_grammar_admissible_rate"]))
                arm_ledgers[a].extend(st["family_ledger"])
                td = st.get("tcal_diagnostics") or {}
                if td:
                    arm_fit_telemetry[a].append({
                        "split_seed": int(sp["split_seed"]),
                        "regime": str(r),
                        "n_positive_rows": td.get("n_positive_rows", td.get("n_pos_unrefuted")),
                        "n_positive_families": td.get("n_positive_families"),
                        "n_positive_rows_by_inner_fold": td.get("n_positive_rows_by_inner_fold"),
                        "effective_design_rank": round(float(td["effective_design_rank"]), 4) if td.get("effective_design_rank") is not None else None,
                        "aux_subspace_rank": td.get("aux_subspace_rank"),
                        "coupling_candidate_count": td.get("coupling_candidate_count"),
                        "selected_hparams": td.get("selected_hparams"),
                        "cv_gain_vs_c1": round(float(td["cv_gain_vs_c1"]), 6) if td.get("cv_gain_vs_c1") is not None else None,
                        "cv_standard_error": round(float(td["cv_standard_error"]), 6) if td.get("cv_standard_error") is not None else None,
                        "coupling_active": td.get("coupling_active"),
                        "fallback_reason": td.get("fallback_reason"),
                        "auxiliary_fit_converged": td.get("auxiliary_fit_converged"),
                        "alignment_pre_c1": round(float(td["alignment_pre_c1"]), 6) if td.get("alignment_pre_c1") is not None else None,
                        "alignment_post": round(float(td["alignment_post"]), 6) if td.get("alignment_post") is not None else None,
                        "grad_main_on_refuted_norm": float(td["grad_main_on_refuted_norm"]) if td.get("grad_main_on_refuted_norm") is not None else None,
                        "fisher_refuted_norm": float(td["fisher_refuted_norm"]) if td.get("fisher_refuted_norm") is not None else None,
                        "telemetry_wall_ms": round(float(td["telemetry_wall_ms"]), 4) if td.get("telemetry_wall_ms") is not None else None,
                        "fallback_exact_parity_max_abs_diff": (
                            float(td["fallback_exact_parity_max_abs_diff"])
                            if td.get("fallback_exact_parity_max_abs_diff") is not None
                            else None
                        ),
                    })
                for k in ckeys:
                    cs[k] += float(st[k])
                for k in cold_subkeys:
                    cparts[k] += float(st["cold_cost_breakdown_ms"][k])
            arm_split_sr[a].append(float(np.mean(rsrs)))
            arm_split_raw_adm_sr[a].append(float(np.mean(adm_srs)))
            for k in ckeys:
                arm_costs[a][k].append(cs[k])
            for k in cold_subkeys:
                arm_cold_parts[a][k].append(cparts[k])

    arms_summary: Dict[str, Any] = {}
    for a in arms:
        led = arm_ledgers[a]
        vf = compute_conditional_trace_verification_frontier(led)
        wf = compute_conditional_trace_wall_frontier(led)
        n_obs = max(1, len(led))
        n_sol = sum(1 for rec in led if rec["solved"])
        n_raw_adm = sum(1 for rec in led if rec["first_raw_return_grammar_admissible"])
        n_solv = sum(1 for rec in led if rec["pool_solvable"])
        n_strict_solv = sum(1 for rec in led if rec["grammar_admissible_pool_solvable"])

        eff_solv = n_strict_solv if strict_grammar_only else n_solv
        uncond = float(n_sol / n_obs)
        pcov = float(eff_solv / n_obs)
        cond = float(n_sol / eff_solv) if eff_solv > 0 else 0.0
        raw_adm_rate = float(n_raw_adm / n_obs)
        s_pcov = float(n_strict_solv / n_obs)

        macro_sr = round(float(np.mean(arm_split_sr[a])), 5)
        macro_raw_adm_sr = round(float(np.mean(arm_split_raw_adm_sr[a])), 5)
        strict_macro_sr: Optional[float] = macro_sr if strict_grammar_only else None
        strict_pooled_sr: Optional[float] = round(uncond, 5) if strict_grammar_only else None
        strict_cond_sr: Optional[float] = (
            round(float(n_sol / n_strict_solv) if n_strict_solv > 0 else 0.0, 5) if strict_grammar_only else None
        )

        ft_list = arm_fit_telemetry[a]
        ft_summary: Optional[Dict[str, Any]] = None
        if ft_list:
            act_entries = [x for x in ft_list if x.get("coupling_active") is not None]
            fb_counts: Dict[str, int] = {}
            for x in act_entries:
                fr = str(x.get("fallback_reason", "unknown"))
                fb_counts[fr] = fb_counts.get(fr, 0) + 1
            par_vals = [float(x["fallback_exact_parity_max_abs_diff"]) for x in act_entries if x.get("fallback_exact_parity_max_abs_diff") is not None]
            pos_rows = [float(x["n_positive_rows"]) for x in ft_list if x.get("n_positive_rows") is not None]
            pos_fams = [float(x["n_positive_families"]) for x in ft_list if x.get("n_positive_families") is not None]
            des_ranks = [float(x["effective_design_rank"]) for x in ft_list if x.get("effective_design_rank") is not None]
            apre_vals = [float(x["alignment_pre_c1"]) for x in act_entries if x.get("alignment_pre_c1") is not None]
            apost_vals = [float(x["alignment_post"]) for x in act_entries if x.get("alignment_post") is not None]
            gref_vals = [float(x["grad_main_on_refuted_norm"]) for x in ft_list if x.get("grad_main_on_refuted_norm") is not None]
            fref_vals = [float(x["fisher_refuted_norm"]) for x in ft_list if x.get("fisher_refuted_norm") is not None]
            tel_vals = [float(x["telemetry_wall_ms"]) for x in ft_list if x.get("telemetry_wall_ms") is not None]
            ft_summary = {
                "n_fits": len(ft_list),
                "n_active": sum(1 for x in act_entries if x.get("coupling_active")),
                "activation_rate": round(float(sum(1 for x in act_entries if x.get("coupling_active")) / len(act_entries)), 5) if act_entries else None,
                "fallback_reason_counts": fb_counts if act_entries else None,
                "max_fallback_exact_parity_diff": float(max(par_vals)) if par_vals else None,
                "max_grad_main_on_refuted_norm": float(max(gref_vals)) if gref_vals else None,
                "max_fisher_refuted_norm": float(max(fref_vals)) if fref_vals else None,
                "mean_telemetry_wall_ms": round(float(np.mean(tel_vals)), 4) if tel_vals else None,
                "mean_n_positive_rows": round(float(np.mean(pos_rows)), 3) if pos_rows else None,
                "mean_n_positive_families": round(float(np.mean(pos_fams)), 3) if pos_fams else None,
                "mean_effective_design_rank": round(float(np.mean(des_ranks)), 3) if des_ranks else None,
                "mean_alignment_pre_c1": round(float(np.mean(apre_vals)), 5) if apre_vals else None,
                "mean_alignment_post": round(float(np.mean(apost_vals)), 5) if apost_vals else None,
            }

        arms_summary[a] = {
            "strict_grammar_only": bool(strict_grammar_only),
            "macro_regime_solve_rate": macro_sr,
            "split_macro_solve_rates": [round(float(v), 6) for v in arm_split_sr[a]],
            "first_raw_return_grammar_admissible_macro_rate": macro_raw_adm_sr,
            "strict_grammar_macro_regime_solve_rate": strict_macro_sr,
            "pooled_unconditional_solve": round(uncond, 5),
            "pooled_pool_coverage": round(pcov, 5),
            "pooled_raw_pool_coverage": round(float(n_solv / n_obs), 5),
            "pooled_conditional_solve": round(cond, 5),
            "first_raw_return_grammar_admissible_pooled_rate": round(raw_adm_rate, 5),
            "strict_grammar_pooled_pool_coverage": round(s_pcov, 5),
            "strict_grammar_pooled_unconditional_solve": strict_pooled_sr,
            "strict_grammar_pooled_conditional_solve": strict_cond_sr,
            "regime_means": {r: round(float(np.mean(arm_reg_sr[a][r])), 5) for r in regimes},
            "first_raw_return_grammar_admissible_regime_means": {
                r: round(float(np.mean(arm_reg_raw_adm_sr[a][r])), 5) for r in regimes
            },
            "mean_cand_evals_per_task": round(float(np.mean([rec["cand_evals"] for rec in led])), 3),
            "mean_io_evals_per_task": round(float(np.mean([rec["io_evals"] for rec in led])), 3),
            "mean_c0_calls_per_task": round(float(np.mean([rec["c0_calls"] for rec in led])), 3),
            "costs_ms_per_split": {k: round(float(np.mean(arm_costs[a][k])), 3) for k in ckeys},
            "cold_cost_breakdown_ms_per_split": {k: round(float(np.mean(arm_cold_parts[a][k])), 3) for k in cold_subkeys},
            "conditional_trace_verification_frontier": vf,
            "conditional_trace_wall_frontier": wf,
            "per_fit_telemetry_summary": ft_summary,
            "per_fit_telemetry": ft_list if ft_list else None,
        }

    contrast_specs = [
        ("C4a_vs_C1_CleanLogit", "C4a_TCAL_Nuclear_C0", "C1_CleanLogit_C0", 101),
        ("C4a_vs_C3_BinaryAux", "C4a_TCAL_Nuclear_C0", "C3_BinaryAux_C0", 102),
        ("C4a_vs_C5a_ShuffledNuclear", "C4a_TCAL_Nuclear_C0", "C5a_ShuffledProof_Nuclear_C0", 103),
        ("C4b_vs_C1_CleanLogit", "C4b_PCST_Subspace_C0", "C1_CleanLogit_C0", 104),
        ("C4b_vs_C3_BinaryAux", "C4b_PCST_Subspace_C0", "C3_BinaryAux_C0", 105),
        ("C4b_vs_C3b_UnTypedSubspace", "C4b_PCST_Subspace_C0", "C3b_UnTypedMatchedSubspace_C0", 112),
        ("C4b_vs_C5b_ShuffledSubspace", "C4b_PCST_Subspace_C0", "C5b_ShuffledProof_Subspace_C0", 106),
        ("C4b_vs_B11_ProofZeroW0", "C4b_PCST_Subspace_C0", "B11_ProofZeroW0", 113),
        ("C1_CleanLogit_vs_S_SignedPrior", "C1_CleanLogit_C0", "S_SignedPrior_plus_C0", 107),
        ("C1_CleanLogit_vs_C0_MSE_B01", "C1_CleanLogit_C0", "C0_MSE_B01", 114),
        ("C1_CleanLogit_vs_B11_ProofZeroW0", "C1_CleanLogit_C0", "B11_ProofZeroW0", 115),
        ("C2_AdditiveLogit_vs_S_SignedPrior", "C2_AdditiveLogit_C0", "S_SignedPrior_plus_C0", 108),
        ("C0_MSE_B01_vs_B00_NoC0", "C0_MSE_B01", "B00_NoCertNeg_NoC0", 109),
        ("B00_NoC0_vs_S_SignedPrior", "B00_NoCertNeg_NoC0", "S_SignedPrior_plus_C0", 110),
        ("NoLearn_C0_vs_B00_NoC0", "NoLearn_C0_GrammarOrder", "B00_NoCertNeg_NoC0", 111),
    ]
    macro_contrasts: Dict[str, Any] = {}
    pooled_contrasts: Dict[str, Any] = {}
    adm_macro_contrasts: Dict[str, Any] = {}
    adm_pooled_contrasts: Dict[str, Any] = {}
    seed_paired_contrasts: Dict[str, Any] = {}
    adm_metric_key = "strict_grammar_solved" if strict_grammar_only else "first_raw_return_grammar_admissible"

    for label, arm_a, arm_b, bseed in contrast_specs:
        if arm_a in arm_ledgers and arm_b in arm_ledgers:
            seed_paired_contrasts[label] = _seed_paired_diff(arm_split_sr[arm_a], arm_split_sr[arm_b])
            macro_contrasts[label] = family_clustered_bootstrap_diff(
                arm_ledgers[arm_a],
                arm_ledgers[arm_b],
                metric_key="solved",
                n_boot=n_boot,
                seed=bseed,
                estimand="equal_regime_macro",
            )
            pooled_contrasts[label] = family_clustered_bootstrap_diff(
                arm_ledgers[arm_a],
                arm_ledgers[arm_b],
                metric_key="solved",
                n_boot=n_boot,
                seed=bseed,
                estimand="pooled_row_weighted",
            )
            adm_macro_contrasts[label] = family_clustered_bootstrap_diff(
                arm_ledgers[arm_a],
                arm_ledgers[arm_b],
                metric_key=adm_metric_key,
                n_boot=n_boot,
                seed=bseed + 1000,
                estimand="equal_regime_macro",
            )
            adm_pooled_contrasts[label] = family_clustered_bootstrap_diff(
                arm_ledgers[arm_a],
                arm_ledgers[arm_b],
                metric_key=adm_metric_key,
                n_boot=n_boot,
                seed=bseed + 1000,
                estimand="pooled_row_weighted",
            )

    all_ledger_rows: List[Dict[str, Any]] = []
    for a in arms:
        all_ledger_rows.extend(arm_ledgers[a])

    raw_corpus_solv = sum(1 for pt in corpus if pt.pool_solvable)
    strict_corpus_solv = sum(1 for pt in corpus if pt.grammar_admissible_pool_solvable)
    n_c = max(1, len(corpus))
    sem = arch_stats_list[0]["collection_semantics"] if arch_stats_list else archive_mode

    return {
        "archive_mode": archive_mode,
        "strict_grammar_only": bool(strict_grammar_only),
        "archive_collection_semantics": sem,
        "frontier_semantics": CONDITIONAL_TRACE_FRONTIER_SEMANTICS,
        "raw_pool_coverage": round(float(raw_corpus_solv / n_c), 6),
        "raw_pool_solvable_families": int(raw_corpus_solv),
        "strict_grammar_pool_coverage": round(float(strict_corpus_solv / n_c), 6),
        "strict_grammar_pool_solvable_families": int(strict_corpus_solv),
        "archive_collection_summary": {
            "collection_semantics": sem,
            "mean_total_rows": round(float(np.mean([x["n_total_rows"] for x in arch_stats_list])), 2),
            "mean_refuted_rows": round(float(np.mean([x["n_refuted_rows"] for x in arch_stats_list])), 2),
            "mean_unrefuted_rows": round(float(np.mean([x["n_unrefuted_rows"] for x in arch_stats_list])), 2),
            "mean_pos_rows": round(float(np.mean([x["n_pos_rows"] for x in arch_stats_list])), 2),
            "mean_concrete_verif_calls": round(float(np.mean([x["archive_concrete_verifs"] for x in arch_stats_list])), 2),
            "mean_concrete_verif_calls_per_family": round(
                float(np.mean([x["mean_concrete_verif_calls_per_family"] for x in arch_stats_list])), 3
            ),
            "mean_feature_prep_ms": round(float(np.mean([x["archive_feature_prep_ms"] for x in arch_stats_list])), 3),
            "mean_pool_compile_ms": round(float(np.mean([x["archive_pool_compile_ms"] for x in arch_stats_list])), 3),
            "mean_screen_ms": round(float(np.mean([x["archive_screen_ms"] for x in arch_stats_list])), 3),
            "mean_verif_ms": round(float(np.mean([x["archive_verif_ms"] for x in arch_stats_list])), 3),
            "mean_collection_overhead_ms": round(
                float(np.mean([x["archive_collection_overhead_ms"] for x in arch_stats_list])), 3
            ),
        },
        "arms": arms_summary,
        "seed_paired_contrasts_equal_regime_macro": seed_paired_contrasts,
        "family_clustered_contrasts_equal_regime_macro": macro_contrasts,
        "family_clustered_contrasts_pooled_row_weighted": pooled_contrasts,
        "grammar_admissible_contrasts_equal_regime_macro": adm_macro_contrasts,
        "grammar_admissible_contrasts_pooled_row_weighted": adm_pooled_contrasts,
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
    ap.add_argument("--strict-grammar-only", action="store_true")
    ap.add_argument("--skip-missing-tcal", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--omit-raw-ledger", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    mode_tag = "_strict" if args.strict_grammar_only else ""
    if args.phase == "sanity":
        n_splits = args.n_splits or 1
        start_seed = args.start_seed if args.start_seed is not None else 100
        default_out = f"external_sygus_slia_p4_v2_sanity{n_splits}_s{start_seed}{mode_tag}.json"
    elif args.phase == "pilot":
        n_splits = args.n_splits or 8
        start_seed = args.start_seed if args.start_seed is not None else 7000
        default_out = f"external_sygus_slia_p4_v2_pilot{n_splits}_s{start_seed}{mode_tag}.json"
    else:
        n_splits = args.n_splits or 48
        start_seed = args.start_seed if args.start_seed is not None else 6000
        default_out = f"external_sygus_slia_p4_v2_confirm{n_splits}_s{start_seed}{mode_tag}.json"

    raw_out_p = Path(args.out) if args.out else (Path(__file__).resolve().parents[1] / "results" / default_out)
    out_p = validate_v2_output_path(raw_out_p)

    seeds = list(range(start_seed, start_seed + n_splits))
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate split seeds are not allowed: {seeds}")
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
                    strict_grammar_only=args.strict_grammar_only,
                )
                for s in seeds
            ]
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(pk, archive_modes, regimes, arms, args.strict_grammar_only),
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
                strict_grammar_only=args.strict_grammar_only,
                n_boot=args.n_boot,
            )
            if args.omit_raw_ledger:
                cell["family_raw_ledger_count"] = len(cell.pop("family_raw_ledger"))
            pk_block[am] = cell
        cells_out[f"K{pk}"] = pk_block

    elapsed = time.perf_counter() - t0
    report = {
        "benchmark": "SyGuS-Comp 2019 PBE_SLIA_Track v2 (Strict-Grammar Coverage + Complete Cold/Amortized Cost + Conditional Trace Frontiers)",
        "n_canonical_families": n_families,
        "corpus_manifest_sha256": manifest_hash,
        "phase": args.phase,
        "strict_grammar_only": bool(args.strict_grammar_only),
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

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"=== SyGuS-Comp 2019 PBE_SLIA v2 ({args.phase.upper()}, strict={args.strict_grammar_only}, N={n_splits}, {elapsed:.2f}s) ==="
    )
    print(f"Canonical Families={n_families} | SoundnessConflicts={tot_conflicts} | ManifestSHA={manifest_hash[:16]}...")
    for pk in pool_sizes:
        ck = f"K{pk}"
        for am in archive_modes:
            cell = cells_out[ck][am]
            acs = cell["archive_collection_summary"]
            print(
                f"\n--- Cell: Pool={ck} (StrictGrammarCov={cell['strict_grammar_pool_coverage']:.4f} "
                f"[{cell['strict_grammar_pool_solvable_families']}/{n_families}], RawCov={cell['raw_pool_coverage']:.4f} "
                f"[{cell['raw_pool_solvable_families']}/{n_families}]) | Archive={am} "
                f"(verifs/fam={acs['mean_concrete_verif_calls_per_family']:.1f}, pos={acs['mean_pos_rows']:.1f}, "
                f"ref={acs['mean_refuted_rows']:.1f}) ---"
            )
            print(
                f"{'Arm':30s} | {'Macro':>6s} | {'RawAdm':>6s} | {'OnlMs':>7s} | "
                f"{'PostFt':>7s} | {'ColdMs':>8s} | {'cp/(rcv_sk)':>11s}"
            )
            print("-" * 106)
            for a in arms:
                st = cell["arms"][a]
                wf = st["conditional_trace_wall_frontier"]
                be = f"{wf['break_even_ratio']:.3f}" if wf["break_even_ratio"] is not None else "   N/A"
                print(
                    f"{a:30s} | {st['macro_regime_solve_rate']:6.4f} | "
                    f"{st['first_raw_return_grammar_admissible_macro_rate']:6.4f} | "
                    f"{st['costs_ms_per_split']['amortized_online_wall_ms']:7.2f} | "
                    f"{st['costs_ms_per_split']['post_feature_subtotal_ms']:7.2f} | "
                    f"{st['costs_ms_per_split']['cold_total_wall_ms']:8.2f} | {be:>11s}"
                )
    print(f"\nSaved: {out_p}")


if __name__ == "__main__":
    main()
