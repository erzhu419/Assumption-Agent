#!/usr/bin/env python3
"""Zero-Token 5-Arm Dialectical Theory Evolution, Out-of-Template & Blanket Scaling Ablation Runner.

Executes:
  1. All 5 ablation arms (`FlatArchive`, `GrowingTree`, `FixedGraph`, `WormholeDAG`, `FullHegel`)
     on the Canonical 9-Step Dialectical Curriculum World (`seed=42`), scoring both end-of-episode
     and exact `active_after_step` probe snapshots.
  2. All 5 ablation arms on the `N=12` Randomized In-Basis Blind Multi-World Suite (`base_seed=2026`,
     continuous non-1.0 saturation rates, `noise_std_hint=None`), with paired bootstrap 95% CIs,
     exact two-sided binomial sign tests, and exact permutation Wilcoxon signed-rank tests.
  3. All 5 ablation arms on the `N=4` Out-of-Template (`OOT`) Transcendental Stress Suite
     (`base_seed=3026`: damped oscillators & saturating exponential drift outside M11.2's built-in
     algebraic basis), establishing the honest unresolved-contradiction baseline for M11.3 Live LLM.
  4. Coupled Dynamic Revision Blanket (`use_blanket=True`) vs Brute-Force Full Re-Verification
     (`use_blanket=False`) parity and scaling benchmark across `n_domains in [2, 3, 4, 8, 12]`,
     reporting committed-step checks, total candidate-evaluation checks, shared-ancestor coupled
     invalidation counts, and wall-clock ms / speedup.

Writes deterministic artifacts to:
  `docs/evidence/m11_0_to_m11_2_zero_token_20261129/`
    - `m11_zero_token_ablation_summary.json`
    - `m11_zero_token_ablation_report.md`
    - `SHA256SUMS.txt`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hegel_machine.cognition.m11_benchmark_worlds import (  # noqa: E402
    HiddenWorldEpisode,
    assert_world_zero_leakage,
    build_blanket_scaling_world,
    build_blind_multiworld_suite,
    build_canonical_dialectical_world,
    build_out_of_template_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import M11_ABLATION_ARMS, M11StepReport  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402


# ============================================================================
# Exact Nonparametric Paired Statistical Helpers
# ============================================================================


def exact_sign_test_two_sided(deltas: list[float], eps: float = 1e-12) -> dict[str, Any]:
    """Exact two-sided binomial sign test over non-zero paired differences."""
    n_pos = sum(1 for d in deltas if d > eps)
    n_neg = sum(1 for d in deltas if d < -eps)
    n_ties = len(deltas) - n_pos - n_neg
    n_eff = n_pos + n_neg
    if n_eff == 0:
        p_val = 1.0
    else:
        k = min(n_pos, n_neg)
        tail = sum(math.comb(n_eff, j) for j in range(k + 1)) / float(1 << n_eff)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(deltas),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_ties": n_ties,
        "p_value_two_sided": round(float(p_val), 8),
    }


def _average_ranks(abs_vals: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Compute 1-based average ranks with tie handling."""
    n = len(abs_vals)
    order = np.argsort(abs_vals, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_vals[order[j + 1]] - abs_vals[order[i]]) <= tol:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def exact_wilcoxon_signed_rank(deltas: list[float], eps: float = 1e-12) -> dict[str, Any]:
    """Exact two-sided Wilcoxon signed-rank test (exact sign-permutation distribution for m <= 20)."""
    nz = np.asarray([float(d) for d in deltas if abs(d) > eps], dtype=float)
    m = len(nz)
    if m == 0:
        return {
            "n_nonzero": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "p_value_two_sided": 1.0,
        }
    ranks = _average_ranks(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    mean_w = 0.5 * float(np.sum(ranks))

    if m <= 20:
        bit_matrix = ((np.arange(1 << m, dtype=np.uint32)[:, None] >> np.arange(m, dtype=np.uint32)) & 1).astype(float)
        all_w_plus = bit_matrix @ ranks
        obs_dev = abs(w_plus - mean_w)
        p_val = float(np.mean(np.abs(all_w_plus - mean_w) >= (obs_dev - 1e-12)))
    else:
        var_w = float(np.sum(ranks ** 2)) / 4.0
        z = (abs(w_plus - mean_w) - 0.5) / max(math.sqrt(var_w), 1e-12)
        p_val = float(math.erfc(z / math.sqrt(2.0)))

    return {
        "n_nonzero": m,
        "w_plus": round(w_plus, 6),
        "w_minus": round(w_minus, 6),
        "p_value_two_sided": round(min(1.0, max(0.0, p_val)), 8),
    }


def paired_bootstrap_mean_ci(
    deltas: list[float],
    n_resamples: int = 10000,
    seed: int = 99099,
) -> dict[str, Any]:
    """Unrounded paired bootstrap 95% confidence interval for mean difference."""
    arr = np.asarray(deltas, dtype=float)
    if len(arr) == 0:
        return {"mean_delta": 0.0, "median_delta": 0.0, "std_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_delta": round(float(np.mean(arr)), 6),
        "median_delta": round(float(np.median(arr)), 6),
        "std_delta": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
        "ci95_low": round(float(ci_low), 6),
        "ci95_high": round(float(ci_high), 6),
    }


def paired_comparison_summary(
    full_vals: list[float],
    baseline_vals: list[float],
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Full paired statistical comparison (`FullHegel - Baseline`)."""
    deltas = [float(a - b) for a, b in zip(full_vals, baseline_vals)]
    oriented = deltas if higher_is_better else [-d for d in deltas]
    return {
        "direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "raw_deltas_full_minus_baseline": [round(d, 6) for d in deltas],
        "bootstrap": paired_bootstrap_mean_ci(deltas),
        "sign_test": exact_sign_test_two_sided(oriented),
        "wilcoxon_signed_rank": exact_wilcoxon_signed_rank(oriented),
    }


# ============================================================================
# Episode Execution & Suite Aggregation
# ============================================================================


def run_single_arm_on_world(
    arm: str,
    world: HiddenWorldEpisode,
    use_blanket: bool = True,
    capture_activation_snapshots: bool = True,
) -> tuple[GlobalTheoryState, list[M11StepReport], dict[str, Any]]:
    """Run one ablation arm cleanly over an entire `HiddenWorldEpisode` with zero leakage."""
    assert_world_zero_leakage(world)
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(
        arm=arm,
        use_blanket=use_blanket,
        active_query_oracle=world.active_query_oracle,
    )

    # Instrument candidate-level obligation verification telemetry without mutating engine internals
    orig_eval_candidate = engine.evaluate_candidate
    cand_reverified_checks = 0
    cand_reused_certs = 0
    cand_proposals_evaluated = 0

    def _metered_eval_candidate(th: GlobalTheoryState, ob: Any, prop: Any) -> Any:
        nonlocal cand_reverified_checks, cand_reused_certs, cand_proposals_evaluated
        evaluated = orig_eval_candidate(th, ob, prop)
        cand_proposals_evaluated += 1
        if evaluated.blanket is not None:
            cand_reverified_checks += len(evaluated.blanket.obligations_to_reverify)
            cand_reused_certs += len(evaluated.blanket.obligations_certificate_reused)
        return evaluated

    engine.evaluate_candidate = _metered_eval_candidate  # type: ignore[method-assign]

    needed_snapshot_steps = (
        {int(p.active_after_step) for p in world.heldout_probes}
        if capture_activation_snapshots
        else set()
    )
    step_theories: dict[int, Any] = {}

    step_reports: list[M11StepReport] = []
    t0 = time.perf_counter()
    for obs in world.observations:
        rep = engine.hegel_step(theory, obs)
        step_reports.append(rep)
        if obs.step_index in needed_snapshot_steps:
            step_theories[obs.step_index] = theory.clone()
    wall_total_ms = (time.perf_counter() - t0) * 1000.0

    eval_metrics = evaluate_theory_on_world(
        theory,
        world,
        step_reports,
        step_theories=(step_theories if capture_activation_snapshots else None),
    )
    eval_metrics["episode_wall_clock_ms"] = round(float(wall_total_ms), 4)
    eval_metrics["revision_cost"]["candidate_proposals_evaluated"] = cand_proposals_evaluated
    eval_metrics["revision_cost"]["candidate_eval_reverified_obligations"] = cand_reverified_checks
    eval_metrics["revision_cost"]["candidate_eval_certificate_reuses"] = cand_reused_certs
    eval_metrics["revision_cost"]["queries_changed_winner"] = int(
        sum(1 for r in step_reports if getattr(r, "query_changed_winner", False))
    )
    eval_metrics["step_trace"] = [
        {
            "step_index": r.step_index,
            "evidence_id": r.evidence_id,
            "domain": r.domain,
            "initial_rmse": round(r.initial_rmse, 6) if math.isfinite(r.initial_rmse) else None,
            "final_rmse": round(r.final_rmse, 6) if math.isfinite(r.final_rmse) else None,
            "chosen_action": r.chosen_action,
            "blanket_reverified_count": r.blanket_reverified_count,
            "blanket_reused_cert_count": r.blanket_reused_cert_count,
            "active_node_count": r.active_node_count,
            "heuristic_mdl_bits": round(r.total_mdl_bits, 6),
            "contradiction_resolved": r.contradiction_resolved,
            "active_queries_issued": r.active_queries_issued,
            "query_changed_winner": bool(getattr(r, "query_changed_winner", False)),
        }
        for r in step_reports
    ]
    return theory, step_reports, eval_metrics


def aggregate_suite_arm_metrics(per_world_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all 6 Section 10 metrics across `N` worlds for one arm."""
    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 6) if vals else 0.0

    def _std(vals: list[float]) -> float:
        return round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0

    ret = [float(m["historical_explanation_retention"]) for m in per_world_metrics]
    all_hist = [float(m["all_historical_obligations_explained_rate"]) for m in per_world_metrics]
    contra = [float(m["contradiction_resolution_rate"]) for m in per_world_metrics]
    nov_pass = [float(m["novel_prediction_accuracy"]["pass_rate"]) for m in per_world_metrics]
    nov_rmse = [float(m["novel_prediction_accuracy"]["mean_rmse_capped_50"]) for m in per_world_metrics]
    nov_act_pass = [
        float(m["novel_prediction_accuracy"].get("at_active_after_step", {}).get("pass_rate", m["novel_prediction_accuracy"]["pass_rate"]))
        for m in per_world_metrics
    ]
    trans_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["transition_ood"]["pass_rate"]) for m in per_world_metrics]
    int_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["interventional_ood"]["pass_rate"]) for m in per_world_metrics]
    xfer_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["cross_domain_transfer"]["pass_rate"]) for m in per_world_metrics]
    lim_pass = [float(m["limiting_case_recovery"]["pass_rate"]) for m in per_world_metrics]
    lim_cert = [float(m["limiting_case_recovery"]["certificate_coverage"]) for m in per_world_metrics]
    act_nodes = [float(m["theory_compression"]["final_active_nodes"]) for m in per_world_metrics]
    mdl_bits = [float(m["theory_compression"]["heuristic_mdl_bits"]) for m in per_world_metrics]
    comp_ratio = [float(m["theory_compression"]["compression_ratio"]) for m in per_world_metrics]
    reverified = [float(m["revision_cost"]["total_reverified_obligations"]) for m in per_world_metrics]
    reused = [float(m["revision_cost"]["total_certificate_reuses"]) for m in per_world_metrics]
    cand_rev = [float(m["revision_cost"]["candidate_eval_reverified_obligations"]) for m in per_world_metrics]
    queries_used = [float(m["revision_cost"]["total_active_queries"]) for m in per_world_metrics]
    queries_flipped = [float(m["revision_cost"]["queries_changed_winner"]) for m in per_world_metrics]

    pooled_actions: dict[str, int] = {}
    for m in per_world_metrics:
        for act, cnt in m["action_counts"].items():
            pooled_actions[act] = pooled_actions.get(act, 0) + int(cnt)

    return {
        "n_worlds": len(per_world_metrics),
        "historical_explanation_retention_mean": _mean(ret),
        "historical_explanation_retention_std": _std(ret),
        "all_historical_obligations_explained_mean": _mean(all_hist),
        "contradiction_resolution_rate_mean": _mean(contra),
        "contradiction_resolution_rate_std": _std(contra),
        "novel_prediction_pass_rate_mean": _mean(nov_pass),
        "novel_prediction_pass_rate_std": _std(nov_pass),
        "novel_prediction_at_activation_pass_rate_mean": _mean(nov_act_pass),
        "novel_prediction_rmse_capped_50_mean": _mean(nov_rmse),
        "novel_prediction_rmse_mean": _mean(nov_rmse),
        "transition_ood_pass_rate_mean": _mean(trans_pass),
        "interventional_ood_pass_rate_mean": _mean(int_pass),
        "cross_domain_transfer_pass_rate_mean": _mean(xfer_pass),
        "limiting_case_pass_rate_mean": _mean(lim_pass),
        "limiting_case_cert_coverage_mean": _mean(lim_cert),
        "final_active_nodes_mean": _mean(act_nodes),
        "heuristic_mdl_bits_mean": _mean(mdl_bits),
        "final_total_mdl_bits_mean": _mean(mdl_bits),
        "compression_ratio_mean": _mean(comp_ratio),
        "committed_reverified_obligations_mean": _mean(reverified),
        "committed_certificate_reuses_mean": _mean(reused),
        "candidate_eval_reverified_obligations_mean": _mean(cand_rev),
        "total_active_queries_sum": int(round(sum(queries_used))),
        "queries_changed_winner_sum": int(round(sum(queries_flipped))),
        "pooled_action_counts": dict(sorted(pooled_actions.items())),
    }


def run_blanket_scaling_benchmark(
    domain_counts: tuple[int, ...] = (2, 3, 4, 8, 12),
    obligations_per_domain: int = 6,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Compare `use_blanket=True` vs `use_blanket=False` across `n_domains in [2, 3, 4, 8, 12]`."""
    rows: list[dict[str, Any]] = []
    for n_dom in domain_counts:
        world = build_blanket_scaling_world(
            n_domains=n_dom,
            obligations_per_domain=obligations_per_domain,
            seed=seed + n_dom,
        )
        t_blanket, rep_blanket, m_blanket = run_single_arm_on_world(
            "FullHegel", world, use_blanket=True, capture_activation_snapshots=False
        )
        t_full, rep_full, m_full = run_single_arm_on_world(
            "FullHegel", world, use_blanket=False, capture_activation_snapshots=False
        )

        actions_b = [r.chosen_action for r in rep_blanket]
        actions_f = [r.chosen_action for r in rep_full]
        action_agreement = sum(1 for a, b in zip(actions_b, actions_f) if a == b) / max(len(actions_b), 1)

        # Max absolute prediction discrepancy across held-out probes AND all historical observations
        max_probe_pred_diff = 0.0
        for probe in world.heldout_probes:
            yb, _, _ = t_blanket.predict_rows(
                probe.domain, probe.feature_names, list(probe.x_rows),
                is_interventional=probe.is_interventional, intervened_var=probe.intervened_var,
            )
            yf, _, _ = t_full.predict_rows(
                probe.domain, probe.feature_names, list(probe.x_rows),
                is_interventional=probe.is_interventional, intervened_var=probe.intervened_var,
            )
            if len(yb) > 0:
                max_probe_pred_diff = max(max_probe_pred_diff, float(np.max(np.abs(yb - yf))))

        max_hist_pred_diff = 0.0
        for obs in world.observations:
            hb, _, _ = t_blanket.predict_rows(
                obs.domain, obs.feature_names, list(obs.x_rows),
                is_interventional=obs.is_interventional, intervened_var=obs.intervened_var,
            )
            hf, _, _ = t_full.predict_rows(
                obs.domain, obs.feature_names, list(obs.x_rows),
                is_interventional=obs.is_interventional, intervened_var=obs.intervened_var,
            )
            if len(hb) > 0:
                max_hist_pred_diff = max(max_hist_pred_diff, float(np.max(np.abs(hb - hf))))

        #Committed-step obligation telemetry
        comm_rev_b = int(m_blanket["revision_cost"]["total_reverified_obligations"])
        comm_rev_f = int(m_full["revision_cost"]["total_reverified_obligations"])
        comm_reused_b = int(m_blanket["revision_cost"]["total_certificate_reuses"])
        comm_savings_pct = 100.0 * (1.0 - (comm_rev_b / max(comm_rev_f, 1)))
        comm_ratio = float(comm_rev_f / max(comm_rev_b, 1))

        # Candidate-evaluation obligation telemetry (all proposals evaluated across episode)
        cand_rev_b = int(m_blanket["revision_cost"]["candidate_eval_reverified_obligations"])
        cand_rev_f = int(m_full["revision_cost"]["candidate_eval_reverified_obligations"])
        cand_reused_b = int(m_blanket["revision_cost"]["candidate_eval_certificate_reuses"])
        cand_savings_pct = 100.0 * (1.0 - (cand_rev_b / max(cand_rev_f, 1)))
        cand_ratio = float(cand_rev_f / max(cand_rev_b, 1))

        # Shared-ancestor Phase 3 challenge audit (must re-verify BOTH scale_dom_00 and scale_dom_01!)
        shared_step_idx = int(world.oracle_audit_metadata["shared_ancestor_challenge_step"])
        shared_rep = rep_blanket[shared_step_idx]
        shared_reverified = int(shared_rep.blanket_reverified_count)
        shared_reused = int(shared_rep.blanket_reused_cert_count)

        wall_b = float(m_blanket["episode_wall_clock_ms"])
        wall_f = float(m_full["episode_wall_clock_ms"])
        wall_speedup = float(wall_f / max(wall_b, 1e-6))

        rows.append(
            {
                "n_domains": n_dom,
                "obligations_per_domain": obligations_per_domain,
                "total_steps": len(world.observations),
                "action_sequence_parity_rate": round(float(action_agreement), 6),
                "retention_parity_exact": bool(
                    abs(m_blanket["historical_explanation_retention"] - m_full["historical_explanation_retention"]) < 1e-12
                ),
                "novel_pass_rate_parity_exact": bool(
                    abs(m_blanket["novel_prediction_pass_rate"] - m_full["novel_prediction_pass_rate"]) < 1e-12
                ),
                "max_heldout_prediction_abs_diff": round(float(max_probe_pred_diff), 10),
                "max_historical_prediction_abs_diff": round(float(max_hist_pred_diff), 10),
                "shared_ancestor_step_action": shared_rep.chosen_action,
                "shared_ancestor_step_reverified": shared_reverified,
                "shared_ancestor_step_cert_reuses": shared_reused,
                "committed_blanket_reverified": comm_rev_b,
                "committed_full_reverified": comm_rev_f,
                "committed_certificate_reuses": comm_reused_b,
                "committed_savings_pct": round(float(comm_savings_pct), 2),
                "committed_check_reduction_ratio": round(float(comm_ratio), 4),
                "candidate_eval_blanket_reverified": cand_rev_b,
                "candidate_eval_full_reverified": cand_rev_f,
                "candidate_eval_certificate_reuses": cand_reused_b,
                "candidate_eval_savings_pct": round(float(cand_savings_pct), 2),
                "candidate_eval_check_reduction_ratio": round(float(cand_ratio), 4),
                "blanket_wall_ms": round(wall_b, 3),
                "full_wall_ms": round(wall_f, 3),
                "wall_clock_speedup_ratio": round(wall_speedup, 4),
                # Backward-compatible aliases
                "blanket_reverified_obligations": comm_rev_b,
                "full_reverified_obligations": comm_rev_f,
                "blanket_certificate_reuses": comm_reused_b,
                "reverification_savings_pct": round(float(comm_savings_pct), 2),
                "reverification_speedup_ratio": round(float(comm_ratio), 4),
            }
        )
    return rows


# ============================================================================
# Markdown Report & SHA256 Generation
# ============================================================================


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render audit-grade Markdown report with explicit metric definitions and OOT stress split."""
    lines: list[str] = []
    lines.append("# Hegel Machine M11.0–M11.2 Zero-Token 5-Arm, Out-of-Template & Blanket Scaling Report")
    lines.append("")
    lines.append(f"- **Canonical World Seed**: `{summary['config']['canonical_seed']}` (`9` curriculum steps, `9` held-out probes, `noise_std_hint=None`)")
    lines.append(f"- **In-Basis Blind Multi-World Suite**: `N = {summary['config']['n_blind_worlds']}` randomized hidden worlds (`base_seed = {summary['config']['blind_base_seed']}`, `12–18` steps/world, continuous saturation rates in `[0.35, 3.50]`, `noise_std_hint=None`)")
    lines.append(f"- **Out-of-Template (`OOT`) Stress Suite**: `N = {summary['config']['n_oot_worlds']}` transcendental hidden worlds (`base_seed = {summary['config']['oot_base_seed']}`, damped oscillators & saturating exponential drift outside M11.2's built-in algebraic basis)")
    lines.append("- **Metric Definitions**: OOD Mean RMSE values are explicitly **capped at `50.0`** per probe (`mean_rmse_capped_50`); Structural Complexity is measured in **heuristic symbolic MDL bits** (`node_overhead + token_ops + guard_clauses`); Limiting Cert Coverage is **per-probe domain-and-predictor-bound** `REDUCES_TO_UNDER_SCOPE` coverage.")
    lines.append("- **Paid LLM Calls**: `0`")
    lines.append("")

    # Table 1: Canonical 9-Step World
    lines.append("## 1. Canonical 9-Step Dialectical Curriculum World (5-Arm Package Comparison)")
    lines.append("")
    lines.append("| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass (End / At-Activation) | OOD Mean RMSE (capped at 50.0) | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass (Cert Cov.) | Active Nodes | Structural Complexity (heuristic MDL bits) | Compression Ratio |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_ABLATION_ARMS:
        m = summary["canonical_world"]["arms"][arm]
        by_k = m["novel_prediction_accuracy"]["by_kind"]
        at_act = m["novel_prediction_accuracy"].get("at_active_after_step", {}).get("pass_rate", m["novel_prediction_pass_rate"])
        lim = m["limiting_case_recovery"]
        tc = m["theory_compression"]
        lines.append(
            f"| `{arm}` | {m['historical_explanation_retention']:.3f} | "
            f"{m['all_historical_obligations_explained_rate']:.3f} | "
            f"{m['contradiction_resolution_rate']:.3f} | "
            f"{m['novel_prediction_pass_rate']:.3f} / {at_act:.3f} | "
            f"{m['novel_prediction_mean_rmse_capped_50']:.3f} | "
            f"{by_k['transition_ood']['pass_rate']:.3f} | "
            f"{by_k['interventional_ood']['pass_rate']:.3f} | "
            f"{by_k['cross_domain_transfer']['pass_rate']:.3f} | "
            f"{lim['pass_rate']:.3f} ({lim['certificate_coverage']:.2f}) | "
            f"{tc['final_active_nodes']} | {tc['heuristic_mdl_bits']:.2f} | {tc['compression_ratio']:.4f} |"
        )
    lines.append("")

    # Table 2: In-Basis Blind Multi-World Suite
    lines.append(f"## 2. Randomized In-Basis Blind Multi-World Suite (`N = {summary['config']['n_blind_worlds']}` Worlds, Mean Across Worlds)")
    lines.append("")
    lines.append("| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass (End / At-Act) | OOD Mean RMSE (capped at 50.0) | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass (Cert Cov.) | Active Nodes | Structural Complexity (heuristic MDL bits) | Compression Ratio |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_ABLATION_ARMS:
        ag = summary["blind_multiworld_suite"]["arm_aggregates"][arm]
        lines.append(
            f"| `{arm}` | {ag['historical_explanation_retention_mean']:.3f} | "
            f"{ag['all_historical_obligations_explained_mean']:.3f} | "
            f"{ag['contradiction_resolution_rate_mean']:.3f} | "
            f"{ag['novel_prediction_pass_rate_mean']:.3f} / {ag['novel_prediction_at_activation_pass_rate_mean']:.3f} | "
            f"{ag['novel_prediction_rmse_capped_50_mean']:.3f} | "
            f"{ag['transition_ood_pass_rate_mean']:.3f} | "
            f"{ag['interventional_ood_pass_rate_mean']:.3f} | "
            f"{ag['cross_domain_transfer_pass_rate_mean']:.3f} | "
            f"{ag['limiting_case_pass_rate_mean']:.3f} ({ag['limiting_case_cert_coverage_mean']:.2f}) | "
            f"{ag['final_active_nodes_mean']:.2f} | {ag['heuristic_mdl_bits_mean']:.2f} | {ag['compression_ratio_mean']:.4f} |"
        )
    lines.append("")

    # Table 3: Paired Statistical Tests on In-Basis Blind Suite
    lines.append("## 3. Paired Nonparametric Statistical Tests on In-Basis Blind Suite (`FullHegel - Baseline`)")
    lines.append("")
    lines.append("| Comparison | Metric | Mean Delta | 95% Bootstrap CI | Wins / Losses / Ties | Exact Sign-Test p | Exact Wilcoxon p |")
    lines.append("| --- | --- | ---: | --- | --- | ---: | ---: |")
    for comp_key, comp_label in (
        ("FullHegel_vs_WormholeDAG", "`FullHegel vs WormholeDAG`"),
        ("FullHegel_vs_GrowingTree", "`FullHegel vs GrowingTree`"),
    ):
        comp_block = summary["blind_multiworld_suite"]["paired_comparisons"][comp_key]
        for metric_key, metric_title in (
            ("novel_prediction_pass_rate", "Novel OOD Pass Rate"),
            ("novel_prediction_mean_rmse_capped_50", "OOD Mean RMSE (capped at 50.0, lower better)"),
            ("transition_ood_pass_rate", "Transition OOD Pass Rate"),
            ("interventional_ood_pass_rate", "Interventional OOD Pass Rate"),
            ("cross_domain_transfer_pass_rate", "Cross-Domain Transfer Pass Rate"),
            ("limiting_case_pass_rate", "Limiting-Case Pass Rate"),
            ("heuristic_mdl_bits", "Structural Complexity (heuristic MDL bits, lower better)"),
            ("compression_ratio", "Theory Compression Ratio"),
        ):
            st = comp_block[metric_key]
            b = st["bootstrap"]
            sg = st["sign_test"]
            wx = st["wilcoxon_signed_rank"]
            lines.append(
                f"| {comp_label} | {metric_title} | {b['mean_delta']:+.4f} | "
                f"`[{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}]` | "
                f"`{sg['n_positive']}W / {sg['n_negative']}L / {sg['n_ties']}T` | "
                f"{sg['p_value_two_sided']:.6f} | {wx['p_value_two_sided']:.6f} |"
            )
    lines.append("")

    # Table 4: Out-of-Template (OOT) Stress Split
    lines.append(f"## 4. Out-of-Template (`OOT`) Transcendental Stress Suite (`N = {summary['config']['n_oot_worlds']}` Worlds — Honest Pre-LLM Baseline)")
    lines.append("")
    lines.append("| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass | OOD Mean RMSE (capped at 50.0) | Limiting Pass (Cert Cov.) | Active Nodes | Structural Complexity (heuristic MDL bits) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_ABLATION_ARMS:
        ag = summary["out_of_template_suite"]["arm_aggregates"][arm]
        lines.append(
            f"| `{arm}` | {ag['historical_explanation_retention_mean']:.3f} | "
            f"{ag['all_historical_obligations_explained_mean']:.3f} | "
            f"{ag['contradiction_resolution_rate_mean']:.3f} | "
            f"{ag['novel_prediction_pass_rate_mean']:.3f} | "
            f"{ag['novel_prediction_rmse_capped_50_mean']:.3f} | "
            f"{ag['limiting_case_pass_rate_mean']:.3f} ({ag['limiting_case_cert_coverage_mean']:.2f}) | "
            f"{ag['final_active_nodes_mean']:.2f} | {ag['heuristic_mdl_bits_mean']:.2f} |"
        )
    lines.append("")

    # Table 5: Blanket vs Full Re-Verification Parity & Scaling
    lines.append("## 5. Coupled Dynamic Revision Blanket vs Full Re-Verification Parity & Scaling")
    lines.append("")
    lines.append("| Domains (`n`) | Steps | Action Parity | Max Probe / Hist Diff | Shared-Step Re-Ver / Reused | Committed Checks (Blanket / Full / Savings) | Candidate-Eval Checks (Blanket / Full / Savings) | Wall Time ms (Blanket / Full / Speedup) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["blanket_scaling_suite"]:
        lines.append(
            f"| {row['n_domains']} | {row['total_steps']} | "
            f"{row['action_sequence_parity_rate'] * 100.0:.1f}% | "
            f"`{row['max_heldout_prediction_abs_diff']:.1e}` / `{row['max_historical_prediction_abs_diff']:.1e}` | "
            f"{row['shared_ancestor_step_reverified']} / {row['shared_ancestor_step_cert_reuses']} (`{row['shared_ancestor_step_action']}`) | "
            f"{row['committed_blanket_reverified']} / {row['committed_full_reverified']} ({row['committed_savings_pct']:.1f}%, {row['committed_check_reduction_ratio']:.2f}x) | "
            f"{row['candidate_eval_blanket_reverified']} / {row['candidate_eval_full_reverified']} ({row['candidate_eval_savings_pct']:.1f}%, {row['candidate_eval_check_reduction_ratio']:.2f}x) | "
            f"{row['blanket_wall_ms']:.1f} / {row['full_wall_ms']:.1f} ({row['wall_clock_speedup_ratio']:.2f}x) |"
        )
    lines.append("")
    return "\n".join(lines)


def write_sha256sums(evidence_dir: Path, filenames: list[str]) -> Path:
    lines: list[str] = []
    for fname in sorted(filenames):
        fpath = evidence_dir / fname
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        lines.append(f"{digest}  {fname}")
    sha_path = evidence_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Hegel Machine M11.0-M11.2 zero-token 5-arm, OOT & blanket ablation.")
    parser.add_argument("--canonical-seed", type=int, default=42)
    parser.add_argument("--n-worlds", type=int, default=12)
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--n-oot-worlds", type=int, default=4)
    parser.add_argument("--oot-base-seed", type=int, default=3026)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "docs" / "evidence" / "m11_0_to_m11_2_zero_token_20261129",
    )
    args = parser.parse_args()

    # 1. Canonical 9-Step Curriculum World across all 5 arms
    canonical_world = build_canonical_dialectical_world(seed=args.canonical_seed)
    canonical_results: dict[str, Any] = {}
    for arm in M11_ABLATION_ARMS:
        _, _, m_arm = run_single_arm_on_world(arm, canonical_world, use_blanket=True)
        canonical_results[arm] = m_arm

    # 2. N=12 In-Basis Blind Multi-World Suite across all 5 arms
    blind_worlds = build_blind_multiworld_suite(n_worlds=args.n_worlds, base_seed=args.base_seed)
    blind_per_arm_worlds: dict[str, list[dict[str, Any]]] = {arm: [] for arm in M11_ABLATION_ARMS}
    for world in blind_worlds:
        for arm in M11_ABLATION_ARMS:
            _, _, m_w = run_single_arm_on_world(arm, world, use_blanket=True)
            blind_per_arm_worlds[arm].append(m_w)

    blind_aggregates = {
        arm: aggregate_suite_arm_metrics(blind_per_arm_worlds[arm])
        for arm in M11_ABLATION_ARMS
    }

    def _extract_vec(arm: str, getter) -> list[float]:
        return [float(getter(m)) for m in blind_per_arm_worlds[arm]]

    metric_specs = (
        ("historical_explanation_retention", lambda m: m["historical_explanation_retention"], True),
        ("all_historical_obligations_explained_rate", lambda m: m["all_historical_obligations_explained_rate"], True),
        ("contradiction_resolution_rate", lambda m: m["contradiction_resolution_rate"], True),
        ("novel_prediction_pass_rate", lambda m: m["novel_prediction_pass_rate"], True),
        ("novel_prediction_mean_rmse_capped_50", lambda m: m["novel_prediction_mean_rmse_capped_50"], False),
        ("novel_prediction_mean_rmse", lambda m: m["novel_prediction_mean_rmse_capped_50"], False),
        ("transition_ood_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["transition_ood"]["pass_rate"], True),
        ("interventional_ood_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["interventional_ood"]["pass_rate"], True),
        ("cross_domain_transfer_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["cross_domain_transfer"]["pass_rate"], True),
        ("limiting_case_pass_rate", lambda m: m["limiting_case_pass_rate"], True),
        ("final_active_nodes", lambda m: m["theory_compression"]["final_active_nodes"], False),
        ("heuristic_mdl_bits", lambda m: m["theory_compression"]["heuristic_mdl_bits"], False),
        ("final_total_mdl_bits", lambda m: m["theory_compression"]["heuristic_mdl_bits"], False),
        ("compression_ratio", lambda m: m["theory_compression"]["compression_ratio"], True),
    )

    paired_comparisons: dict[str, dict[str, Any]] = {}
    for baseline_arm in ("WormholeDAG", "GrowingTree", "FlatArchive", "FixedGraph"):
        comp_name = f"FullHegel_vs_{baseline_arm}"
        paired_comparisons[comp_name] = {}
        for m_key, getter, higher_better in metric_specs:
            paired_comparisons[comp_name][m_key] = paired_comparison_summary(
                full_vals=_extract_vec("FullHegel", getter),
                baseline_vals=_extract_vec(baseline_arm, getter),
                higher_is_better=higher_better,
            )

    # 3. N=4 Out-of-Template (OOT) Transcendental Stress Suite across all 5 arms
    oot_worlds = build_out_of_template_suite(n_worlds=args.n_oot_worlds, base_seed=args.oot_base_seed)
    oot_per_arm_worlds: dict[str, list[dict[str, Any]]] = {arm: [] for arm in M11_ABLATION_ARMS}
    for oot_w in oot_worlds:
        for arm in M11_ABLATION_ARMS:
            _, _, m_oot = run_single_arm_on_world(arm, oot_w, use_blanket=True)
            oot_per_arm_worlds[arm].append(m_oot)

    oot_aggregates = {
        arm: aggregate_suite_arm_metrics(oot_per_arm_worlds[arm])
        for arm in M11_ABLATION_ARMS
    }

    # 4. Coupled Blanket vs Full Re-Verification Parity & Scaling Suite (`n in [2, 3, 4, 8, 12]`)
    scaling_rows = run_blanket_scaling_benchmark(
        domain_counts=(2, 3, 4, 8, 12),
        obligations_per_domain=6,
        seed=7,
    )

    summary_payload: dict[str, Any] = {
        "schema_version": "m11_zero_token_ablation_v2",
        "config": {
            "canonical_seed": args.canonical_seed,
            "n_blind_worlds": args.n_worlds,
            "blind_base_seed": args.base_seed,
            "n_oot_worlds": args.n_oot_worlds,
            "oot_base_seed": args.oot_base_seed,
            "arms": list(M11_ABLATION_ARMS),
            "scaling_domains": [2, 3, 4, 8, 12],
            "ood_rmse_cap": 50.0,
            "complexity_unit": "heuristic_symbolic_mdl_bits",
            "noise_std_hint_exposed": False,
            "paid_llm_calls": 0,
        },
        "canonical_world": {
            "world_id": canonical_world.world_id,
            "n_steps": len(canonical_world.observations),
            "n_probes": len(canonical_world.heldout_probes),
            "arms": canonical_results,
        },
        "blind_multiworld_suite": {
            "n_worlds": len(blind_worlds),
            "world_ids": [w.world_id for w in blind_worlds],
            "arm_aggregates": blind_aggregates,
            "paired_comparisons": paired_comparisons,
            "per_arm_per_world": blind_per_arm_worlds,
        },
        "out_of_template_suite": {
            "n_worlds": len(oot_worlds),
            "world_ids": [w.world_id for w in oot_worlds],
            "arm_aggregates": oot_aggregates,
            "per_arm_per_world": oot_per_arm_worlds,
        },
        "blanket_scaling_suite": scaling_rows,
    }

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "m11_zero_token_ablation_summary.json"
    md_path = out_dir / "m11_zero_token_ablation_report.md"

    json_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(summary_payload), encoding="utf-8")
    sha_path = write_sha256sums(
        out_dir,
        ["m11_zero_token_ablation_summary.json", "m11_zero_token_ablation_report.md"],
    )

    print(f"[M11 Ablation] Summary JSON : {json_path}")
    print(f"[M11 Ablation] Report MD    : {md_path}")
    print(f"[M11 Ablation] SHA256SUMS   : {sha_path}")
    print(
        "[M11 Canonical] FullHegel Novel Pass="
        f"{canonical_results['FullHegel']['novel_prediction_pass_rate']:.3f} vs "
        f"WormholeDAG={canonical_results['WormholeDAG']['novel_prediction_pass_rate']:.3f} vs "
        f"GrowingTree={canonical_results['GrowingTree']['novel_prediction_pass_rate']:.3f}"
    )
    print(
        "[M11 Blind N=12] FullHegel Novel Pass="
        f"{blind_aggregates['FullHegel']['novel_prediction_pass_rate_mean']:.3f} vs "
        f"WormholeDAG={blind_aggregates['WormholeDAG']['novel_prediction_pass_rate_mean']:.3f} vs "
        f"GrowingTree={blind_aggregates['GrowingTree']['novel_prediction_pass_rate_mean']:.3f}"
    )
    print(
        "[M11 OOT N=4] FullHegel Retention="
        f"{oot_aggregates['FullHegel']['historical_explanation_retention_mean']:.3f}, "
        f"All-Obs Explained={oot_aggregates['FullHegel']['all_historical_obligations_explained_mean']:.3f}, "
        f"Novel Pass={oot_aggregates['FullHegel']['novel_prediction_pass_rate_mean']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
