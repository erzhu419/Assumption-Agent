#!/usr/bin/env python3
"""Zero-Token 5-Arm Dialectical Theory Evolution & Blanket Scaling Ablation Runner (M11.0-M11.2).

Executes:
  1. All 5 ablation arms (`FlatArchive`, `GrowingTree`, `FixedGraph`, `WormholeDAG`, `FullHegel`)
     on the Canonical 9-Step Dialectical Curriculum World (`seed=42`).
  2. All 5 ablation arms on the `N=12` Randomized Blind Multi-World Suite (`base_seed=2026`),
     computing paired per-world deltas, exact two-sided sign test, exact Wilcoxon signed-rank test,
     and 10,000-resample paired bootstrap 95% CIs for `FullHegel vs WormholeDAG` and
     `FullHegel vs GrowingTree` (plus `FlatArchive` and `FixedGraph`).
  3. Dynamic Revision Blanket (`use_blanket=True`) vs Brute-Force Full Re-Verification
     (`use_blanket=False`) parity and scaling benchmark across `n_domains in [2, 4, 8, 12]`.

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

# Ensure `src/` is importable when invoked directly via `python3 scripts/run_m11_zero_token_ablation.py`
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
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import M11_ABLATION_ARMS, M11StepReport  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402


# ============================================================================
# Exact Nonparametric Paired Statistical Helpers (Zero External Fragility)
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
        # Tie-corrected normal approximation fallback for large m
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
        return {"mean_delta": 0.0, "std_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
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
) -> tuple[GlobalTheoryState, list[M11StepReport], dict[str, Any]]:
    """Run one ablation arm cleanly over an entire `HiddenWorldEpisode` with zero leakage."""
    assert_world_zero_leakage(world)
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(
        arm=arm,
        use_blanket=use_blanket,
        active_query_oracle=world.active_query_oracle,
    )
    step_reports: list[M11StepReport] = []
    t0 = time.perf_counter()
    for obs in world.observations:
        rep = engine.hegel_step(theory, obs)
        step_reports.append(rep)
    wall_total_ms = (time.perf_counter() - t0) * 1000.0

    eval_metrics = evaluate_theory_on_world(theory, world, step_reports)
    eval_metrics["episode_wall_clock_ms"] = round(float(wall_total_ms), 4)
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
            "total_mdl_bits": round(r.total_mdl_bits, 6),
            "contradiction_resolved": r.contradiction_resolved,
        }
        for r in step_reports
    ]
    return theory, step_reports, eval_metrics


def aggregate_blind_arm_metrics(per_world_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all 6 Section 10 metrics across the `N` blind worlds for one arm."""
    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 6) if vals else 0.0

    def _std(vals: list[float]) -> float:
        return round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0

    ret = [float(m["historical_explanation_retention"]) for m in per_world_metrics]
    all_hist = [float(m["all_historical_obligations_explained_rate"]) for m in per_world_metrics]
    contra = [float(m["contradiction_resolution_rate"]) for m in per_world_metrics]
    nov_pass = [float(m["novel_prediction_accuracy"]["pass_rate"]) for m in per_world_metrics]
    nov_rmse = [float(m["novel_prediction_accuracy"]["mean_rmse"]) for m in per_world_metrics]
    trans_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["transition_ood"]["pass_rate"]) for m in per_world_metrics]
    int_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["interventional_ood"]["pass_rate"]) for m in per_world_metrics]
    xfer_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["cross_domain_transfer"]["pass_rate"]) for m in per_world_metrics]
    lim_pass = [float(m["limiting_case_recovery"]["pass_rate"]) for m in per_world_metrics]
    lim_cert = [float(m["limiting_case_recovery"]["certificate_coverage"]) for m in per_world_metrics]
    act_nodes = [float(m["theory_compression"]["final_active_nodes"]) for m in per_world_metrics]
    mdl_bits = [float(m["theory_compression"]["final_total_mdl_bits"]) for m in per_world_metrics]
    comp_ratio = [float(m["theory_compression"]["compression_ratio"]) for m in per_world_metrics]
    reverified = [float(m["revision_cost"]["total_reverified_obligations"]) for m in per_world_metrics]
    reused = [float(m["revision_cost"]["total_certificate_reuses"]) for m in per_world_metrics]
    speedup = [float(m["revision_cost"]["blanket_speedup_ratio"]) for m in per_world_metrics]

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
        "novel_prediction_rmse_mean": _mean(nov_rmse),
        "transition_ood_pass_rate_mean": _mean(trans_pass),
        "interventional_ood_pass_rate_mean": _mean(int_pass),
        "cross_domain_transfer_pass_rate_mean": _mean(xfer_pass),
        "limiting_case_pass_rate_mean": _mean(lim_pass),
        "limiting_case_cert_coverage_mean": _mean(lim_cert),
        "final_active_nodes_mean": _mean(act_nodes),
        "final_total_mdl_bits_mean": _mean(mdl_bits),
        "compression_ratio_mean": _mean(comp_ratio),
        "total_reverified_obligations_mean": _mean(reverified),
        "total_certificate_reuses_mean": _mean(reused),
        "blanket_speedup_ratio_mean": _mean(speedup),
        "pooled_action_counts": dict(sorted(pooled_actions.items())),
    }


def run_blanket_scaling_benchmark(
    domain_counts: tuple[int, ...] = (2, 4, 8, 12),
    obligations_per_domain: int = 6,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Compare `use_blanket=True` vs `use_blanket=False` across increasing multi-domain ledger sizes."""
    rows: list[dict[str, Any]] = []
    for n_dom in domain_counts:
        world = build_blanket_scaling_world(
            n_domains=n_dom,
            obligations_per_domain=obligations_per_domain,
            seed=seed + n_dom,
        )
        t_blanket, rep_blanket, m_blanket = run_single_arm_on_world("FullHegel", world, use_blanket=True)
        t_full, rep_full, m_full = run_single_arm_on_world("FullHegel", world, use_blanket=False)

        actions_b = [r.chosen_action for r in rep_blanket]
        actions_f = [r.chosen_action for r in rep_full]
        action_agreement = sum(1 for a, b in zip(actions_b, actions_f) if a == b) / max(len(actions_b), 1)

        # Max absolute prediction discrepancy across all held-out probes
        max_probe_pred_diff = 0.0
        for probe in world.heldout_probes:
            yb = t_blanket.predict_rows(
                probe.domain, probe.feature_names, list(probe.x_rows),
                is_interventional=probe.is_interventional, intervened_var=probe.intervened_var,
            )
            yf = t_full.predict_rows(
                probe.domain, probe.feature_names, list(probe.x_rows),
                is_interventional=probe.is_interventional, intervened_var=probe.intervened_var,
            )
            arr_b = np.asarray(yb[0] if isinstance(yb, tuple) else yb, dtype=float)
            arr_f = np.asarray(yf[0] if isinstance(yf, tuple) else yf, dtype=float)
            if arr_b.shape == arr_f.shape and len(arr_b) > 0:
                max_probe_pred_diff = max(max_probe_pred_diff, float(np.max(np.abs(arr_b - arr_f))))

        rev_b = int(m_blanket["revision_cost"]["total_reverified_obligations"])
        rev_f = int(m_full["revision_cost"]["total_reverified_obligations"])
        reused_b = int(m_blanket["revision_cost"]["total_certificate_reuses"])
        savings_pct = 100.0 * (1.0 - (rev_b / max(rev_f, 1)))
        empirical_speedup = float(rev_f / max(rev_b, 1))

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
                "blanket_reverified_obligations": rev_b,
                "full_reverified_obligations": rev_f,
                "blanket_certificate_reuses": reused_b,
                "reverification_savings_pct": round(float(savings_pct), 2),
                "reverification_speedup_ratio": round(float(empirical_speedup), 4),
                "blanket_wall_ms": m_blanket["revision_cost"]["wall_clock_ms"],
                "full_wall_ms": m_full["revision_cost"]["wall_clock_ms"],
                "historical_retention_blanket": m_blanket["historical_explanation_retention"],
                "historical_retention_full": m_full["historical_explanation_retention"],
                "novel_pass_rate_blanket": m_blanket["novel_prediction_pass_rate"],
                "novel_pass_rate_full": m_full["novel_prediction_pass_rate"],
            }
        )
    return rows


# ============================================================================
# Markdown Report & SHA256 Generation
# ============================================================================


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render concise, audit-grade Markdown summary of the M11.0-M11.2 zero-token ablation."""
    lines: list[str] = []
    lines.append("# Hegel Machine M11.0–M11.2 Zero-Token 5-Arm Ablation & Blanket Scaling Report")
    lines.append("")
    lines.append(f"- **Canonical World Seed**: `{summary['config']['canonical_seed']}` (`9` curriculum steps, `9` held-out probes)")
    lines.append(f"- **Blind Multi-World Suite**: `N = {summary['config']['n_blind_worlds']}` randomized hidden worlds (`base_seed = {summary['config']['blind_base_seed']}`, `12–18` steps/world, zero leakage)")
    lines.append("- **Paid LLM Calls**: `0` (100% deterministic symbolic/algebraic/causal engine verification)")
    lines.append("")

    # Table 1: Canonical 9-Step World
    lines.append("## 1. Canonical 9-Step Dialectical Curriculum World (5-Arm Comparison)")
    lines.append("")
    lines.append("| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass | Transition OOD | Interventional OOD | Cross-Domain | Limiting-Case Pass | Active Nodes | MDL Bits | Compression Ratio |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_ABLATION_ARMS:
        m = summary["canonical_world"]["arms"][arm]
        by_k = m["novel_prediction_accuracy"]["by_kind"]
        tc = m["theory_compression"]
        lines.append(
            f"| `{arm}` | {m['historical_explanation_retention']:.3f} | "
            f"{m['all_historical_obligations_explained_rate']:.3f} | "
            f"{m['contradiction_resolution_rate']:.3f} | "
            f"{m['novel_prediction_pass_rate']:.3f} (RMSE {m['novel_prediction_mean_rmse']:.3f}) | "
            f"{by_k['transition_ood']['pass_rate']:.3f} | "
            f"{by_k['interventional_ood']['pass_rate']:.3f} | "
            f"{by_k['cross_domain_transfer']['pass_rate']:.3f} | "
            f"{m['limiting_case_pass_rate']:.3f} | "
            f"{tc['final_active_nodes']} | {tc['final_total_mdl_bits']:.2f} | {tc['compression_ratio']:.4f} |"
        )
    lines.append("")

    # Table 2: Blind Multi-World Suite
    lines.append(f"## 2. Randomized Blind Multi-World Suite (`N = {summary['config']['n_blind_worlds']}` Worlds, Mean Across Worlds)")
    lines.append("")
    lines.append("| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass | Active Nodes | MDL Bits | Compression Ratio |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_ABLATION_ARMS:
        ag = summary["blind_multiworld_suite"]["arm_aggregates"][arm]
        lines.append(
            f"| `{arm}` | {ag['historical_explanation_retention_mean']:.3f} | "
            f"{ag['all_historical_obligations_explained_mean']:.3f} | "
            f"{ag['contradiction_resolution_rate_mean']:.3f} | "
            f"{ag['novel_prediction_pass_rate_mean']:.3f} (RMSE {ag['novel_prediction_rmse_mean']:.3f}) | "
            f"{ag['transition_ood_pass_rate_mean']:.3f} | "
            f"{ag['interventional_ood_pass_rate_mean']:.3f} | "
            f"{ag['cross_domain_transfer_pass_rate_mean']:.3f} | "
            f"{ag['limiting_case_pass_rate_mean']:.3f} | "
            f"{ag['final_active_nodes_mean']:.2f} | {ag['final_total_mdl_bits_mean']:.2f} | {ag['compression_ratio_mean']:.4f} |"
        )
    lines.append("")

    # Table 3: Paired Nonparametric Tests
    lines.append("## 3. Paired Statistical Tests on Blind Suite (`FullHegel - Baseline`)")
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
            ("novel_prediction_mean_rmse", "Novel OOD Mean RMSE (lower better)"),
            ("transition_ood_pass_rate", "Transition OOD Pass Rate"),
            ("interventional_ood_pass_rate", "Interventional OOD Pass Rate"),
            ("cross_domain_transfer_pass_rate", "Cross-Domain Transfer Pass Rate"),
            ("limiting_case_pass_rate", "Limiting-Case Pass Rate"),
            ("final_total_mdl_bits", "Final MDL Bits (lower better)"),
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

    # Table 4: Blanket vs Full Re-Verification Parity & Scaling
    lines.append("## 4. Dynamic Revision Blanket vs Full Re-Verification Parity & Scaling")
    lines.append("")
    lines.append("| Domains (`n`) | Total Steps | Action Parity | Retention Parity | Max Probe Diff | Blanket Re-Verified | Full Re-Verified | Cert Reuses | Savings (%) | Speedup Ratio |")
    lines.append("| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["blanket_scaling_suite"]:
        lines.append(
            f"| {row['n_domains']} | {row['total_steps']} | "
            f"{row['action_sequence_parity_rate'] * 100.0:.1f}% | "
            f"`{row['retention_parity_exact']}` | "
            f"{row['max_heldout_prediction_abs_diff']:.2e} | "
            f"{row['blanket_reverified_obligations']} | "
            f"{row['full_reverified_obligations']} | "
            f"{row['blanket_certificate_reuses']} | "
            f"{row['reverification_savings_pct']:.2f}% | "
            f"{row['reverification_speedup_ratio']:.2f}x |"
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
    parser = argparse.ArgumentParser(description="Run Hegel Machine M11.0-M11.2 zero-token 5-arm & blanket ablation.")
    parser.add_argument("--canonical-seed", type=int, default=42)
    parser.add_argument("--n-worlds", type=int, default=12)
    parser.add_argument("--base-seed", type=int, default=2026)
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

    # 2. N=12 Blind Multi-World Suite across all 5 arms
    blind_worlds = build_blind_multiworld_suite(n_worlds=args.n_worlds, base_seed=args.base_seed)
    blind_per_arm_worlds: dict[str, list[dict[str, Any]]] = {arm: [] for arm in M11_ABLATION_ARMS}
    for world in blind_worlds:
        for arm in M11_ABLATION_ARMS:
            _, _, m_w = run_single_arm_on_world(arm, world, use_blanket=True)
            blind_per_arm_worlds[arm].append(m_w)

    blind_aggregates = {
        arm: aggregate_blind_arm_metrics(blind_per_arm_worlds[arm])
        for arm in M11_ABLATION_ARMS
    }

    # Extract paired per-world vectors for nonparametric comparisons
    def _extract_vec(arm: str, getter) -> list[float]:
        return [float(getter(m)) for m in blind_per_arm_worlds[arm]]

    metric_specs = (
        ("historical_explanation_retention", lambda m: m["historical_explanation_retention"], True),
        ("all_historical_obligations_explained_rate", lambda m: m["all_historical_obligations_explained_rate"], True),
        ("contradiction_resolution_rate", lambda m: m["contradiction_resolution_rate"], True),
        ("novel_prediction_pass_rate", lambda m: m["novel_prediction_pass_rate"], True),
        ("novel_prediction_mean_rmse", lambda m: m["novel_prediction_mean_rmse"], False),
        ("transition_ood_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["transition_ood"]["pass_rate"], True),
        ("interventional_ood_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["interventional_ood"]["pass_rate"], True),
        ("cross_domain_transfer_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["cross_domain_transfer"]["pass_rate"], True),
        ("limiting_case_pass_rate", lambda m: m["limiting_case_pass_rate"], True),
        ("final_active_nodes", lambda m: m["theory_compression"]["final_active_nodes"], False),
        ("final_total_mdl_bits", lambda m: m["theory_compression"]["final_total_mdl_bits"], False),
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

    # 3. Blanket vs Full Re-Verification Parity & Scaling Suite
    scaling_rows = run_blanket_scaling_benchmark(
        domain_counts=(2, 4, 8, 12),
        obligations_per_domain=6,
        seed=7,
    )

    summary_payload: dict[str, Any] = {
        "schema_version": "m11_zero_token_ablation_v1",
        "config": {
            "canonical_seed": args.canonical_seed,
            "n_blind_worlds": args.n_worlds,
            "blind_base_seed": args.base_seed,
            "arms": list(M11_ABLATION_ARMS),
            "scaling_domains": [2, 4, 8, 12],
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
