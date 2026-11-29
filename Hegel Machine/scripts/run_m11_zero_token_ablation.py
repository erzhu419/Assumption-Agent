#!/usr/bin/env python3
"""Zero-Token 6-Arm Dialectical Theory Evolution, S1-S5 Mechanism, OOT & Blanket Scaling Runner.

Executes (strictly `Regime I: Controlled Development Evidence`, `0` paid LLM calls):
  1. All 6 ablation arms (`FlatArchive`, `GrowingTree`, `FixedGraph`, `WormholeDAG`, `FullHegel`,
     `EqualExprLocal`) on the Canonical 9-Step Dialectical Curriculum World (`seed=42`), with
     strict fail-closed `active_after_step` snapshot auditing (`N05`) and truncated-normal SCM
     do-calculus consistency (`N04`).
  2. All 6 ablation arms on the `N=12` Randomized In-Basis Blind Multi-World Suite (`base_seed=2026`),
     with paired bootstrap 95% CIs, exact two-sided binomial sign tests, and exact Wilcoxon signed-rank
     tests (`FullHegel` vs `EqualExprLocal`, `WormholeDAG`, `GrowingTree`, `FlatArchive`, `FixedGraph`).
  3. All 6 ablation arms on the `S1-S5` Topological Mechanism, Delayed Retroactive Resolution,
     4th-Instance Shared-Ancestor Propagation, and False-Commonality Negative Control Suite
     (`base_seed=4026`), PLUS `S3` Donor-Deletion & Donor-Corruption causal attribution controls.
  4. All 6 ablation arms on the `N=4` Out-of-Template (`OOT`) Transcendental Stress Suite (`base_seed=3026`).
  5. Coupled Dynamic Revision Blanket (`use_blanket=True`) vs Brute-Force Full Re-Verification
     (`use_blanket=False`) parity and scaling benchmark across `n_domains in [2, 3, 4, 8, 12]`,
     reporting real `VerificationReceiptStore` event counts (`explain_obligation`, `cert_reuse`,
     `candidate_eval`), exact per-candidate blanket parity (`verify_per_candidate_blanket_parity`),
     and wall-clock speedup.

Writes deterministic artifacts to:
  `docs/evidence/m11_2_1_integrity_ablation_20261129/`
    - `m11_2_1_integrity_ablation_summary.json`
    - `m11_2_1_integrity_ablation_report.md`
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
    REGIME_I_CONTROLLED_DEV,
    HiddenWorldEpisode,
    assert_world_zero_leakage,
    build_blanket_scaling_world,
    build_blind_multiworld_suite,
    build_canonical_dialectical_world,
    build_out_of_template_suite,
    build_s3_donor_control_episodes,
    build_topological_s1_to_s5_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import M11_ABLATION_ARMS, M11StepReport  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_revision_blanket import verify_per_candidate_blanket_parity  # noqa: E402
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
    extra_snapshot_steps: set[int] | None = None,
) -> tuple[GlobalTheoryState, list[M11StepReport], dict[str, Any], dict[int, GlobalTheoryState]]:
    """Run one ablation arm cleanly over an entire `HiddenWorldEpisode` with zero leakage."""
    assert_world_zero_leakage(world)
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(
        arm=arm,
        use_blanket=use_blanket,
        active_query_oracle=world.active_query_oracle,
    )

    needed_snapshot_steps: set[int] = set(extra_snapshot_steps or set())
    if capture_activation_snapshots:
        needed_snapshot_steps |= {int(p.active_after_step) for p in world.heldout_probes}
    step_theories: dict[int, GlobalTheoryState] = {}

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
        require_activation_snapshots=capture_activation_snapshots,
    )
    if capture_activation_snapshots and not eval_metrics.get("evaluation_complete", False):
        raise RuntimeError(
            f"Fail-closed activation snapshot violation on {world.world_id} ({arm}): "
            f"missing {eval_metrics.get('missing_activation_snapshot_probes')}"
        )

    rc = eval_metrics["revision_cost"]
    receipt_counts = rc.get("verification_receipt_counts", {})
    rc["receipt_explain_obligation"] = int(receipt_counts.get("explain_obligation", 0))
    rc["receipt_cert_reuse"] = int(receipt_counts.get("cert_reuse", 0))
    rc["receipt_candidate_eval"] = int(receipt_counts.get("candidate_eval", 0))
    rc["receipt_limiting_reduction"] = int(receipt_counts.get("limiting_reduction", 0))
    rc["receipt_rejected_candidate_work"] = int(receipt_counts.get("rejected_candidate_work", 0))
    rc["queries_changed_winner"] = int(
        sum(1 for r in step_reports if getattr(r, "query_changed_winner", False))
    )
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
            "heuristic_mdl_bits": round(r.total_mdl_bits, 6),
            "contradiction_resolved": r.contradiction_resolved,
            "retroactively_resolved_ids": list(getattr(r, "retroactively_resolved_ids", []) or []),
            "active_queries_issued": r.active_queries_issued,
            "query_changed_winner": bool(getattr(r, "query_changed_winner", False)),
        }
        for r in step_reports
    ]
    return theory, step_reports, eval_metrics, step_theories


def aggregate_suite_arm_metrics(per_world_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Section 10 + RetroactiveResolution + Receipt metrics across `N` worlds (fail-closed on `N05`)."""
    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 6) if vals else 0.0

    def _std(vals: list[float]) -> float:
        return round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0

    for m in per_world_metrics:
        if not m.get("evaluation_complete", True):
            raise ValueError(f"Refusing to aggregate incomplete world evaluation: {m.get('world_id')}")
        if "at_active_after_step" not in m["novel_prediction_accuracy"]:
            raise ValueError(
                f"Missing at_active_after_step summary in {m.get('world_id')}; refusing to backfill with final-step!"
            )

    ret = [float(m["historical_explanation_retention"]) for m in per_world_metrics]
    all_hist = [float(m["all_historical_obligations_explained_rate"]) for m in per_world_metrics]
    contra = [float(m["contradiction_resolution_rate"]) for m in per_world_metrics]
    retro = [float(m["retroactive_resolution_rate"]) for m in per_world_metrics]
    uyield = [float(m["unification_yield"]) for m in per_world_metrics]
    nov_pass = [float(m["novel_prediction_accuracy"]["pass_rate"]) for m in per_world_metrics]
    nov_rmse = [float(m["novel_prediction_accuracy"]["mean_rmse_capped_50"]) for m in per_world_metrics]
    nov_act_pass = [
        float(m["novel_prediction_accuracy"]["at_active_after_step"]["pass_rate"])
        for m in per_world_metrics
    ]
    trans_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["transition_ood"]["pass_rate"]) for m in per_world_metrics]
    int_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["interventional_ood"]["pass_rate"]) for m in per_world_metrics]
    xfer_pass = [float(m["novel_prediction_accuracy"]["by_kind"]["cross_domain_transfer"]["pass_rate"]) for m in per_world_metrics]
    lim_pass = [float(m["limiting_case_recovery"]["pass_rate"]) for m in per_world_metrics]
    lim_cert = [float(m["limiting_case_recovery"]["certificate_coverage"]) for m in per_world_metrics]
    act_nodes = [float(m["theory_compression"]["final_active_nodes"]) for m in per_world_metrics]
    shared_nodes = [float(m["theory_compression"]["active_global_shared_nodes"]) for m in per_world_metrics]
    mdl_bits = [float(m["theory_compression"]["heuristic_mdl_bits"]) for m in per_world_metrics]
    comp_ratio = [float(m["theory_compression"]["compression_ratio"]) for m in per_world_metrics]
    reverified = [float(m["revision_cost"]["total_reverified_obligations"]) for m in per_world_metrics]
    reused = [float(m["revision_cost"]["total_certificate_reuses"]) for m in per_world_metrics]
    rec_expl = [float(m["revision_cost"]["receipt_explain_obligation"]) for m in per_world_metrics]
    rec_reuse = [float(m["revision_cost"]["receipt_cert_reuse"]) for m in per_world_metrics]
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
        "retroactive_resolution_rate_mean": _mean(retro),
        "unification_yield_mean": _mean(uyield),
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
        "active_global_shared_nodes_mean": _mean(shared_nodes),
        "heuristic_mdl_bits_mean": _mean(mdl_bits),
        "final_total_mdl_bits_mean": _mean(mdl_bits),
        "compression_ratio_mean": _mean(comp_ratio),
        "committed_reverified_obligations_mean": _mean(reverified),
        "committed_certificate_reuses_mean": _mean(reused),
        "receipt_explain_obligation_mean": _mean(rec_expl),
        "receipt_cert_reuse_mean": _mean(rec_reuse),
        "total_active_queries_sum": int(round(sum(queries_used))),
        "queries_changed_winner_sum": int(round(sum(queries_flipped))),
        "pooled_action_counts": dict(sorted(pooled_actions.items())),
    }


def run_s1_to_s5_and_controls(base_seed: int = 4026) -> dict[str, Any]:
    """Run all 6 arms on `S1-S5` plus `S3` donor controls and `S4` 4th-instance propagation audit."""
    s_worlds = build_topological_s1_to_s5_suite(base_seed=base_seed)
    per_world_results: dict[str, dict[str, Any]] = {}
    s4_inst4_propagation_audit: dict[str, dict[str, Any]] = {}

    for w in s_worlds:
        is_s4 = w.world_id.startswith("S4_")
        extra_snaps = {5, 7} if is_s4 else None
        per_world_results[w.world_id] = {
            "description": w.description,
            "diagnostic_code": w.oracle_audit_metadata.get("diagnostic_code", ""),
            "arms": {},
        }
        inst4_probe = None
        if is_s4:
            target_pid = w.oracle_audit_metadata["fourth_dependent_instance_probe_id"]
            inst4_probe = [p for p in w.heldout_probes if p.probe_id == target_pid][0]

        for arm in M11_ABLATION_ARMS:
            _, _, m_arm, snaps = run_single_arm_on_world(
                arm, w, use_blanket=True, capture_activation_snapshots=True, extra_snapshot_steps=extra_snaps
            )
            per_world_results[w.world_id]["arms"][arm] = m_arm

            if is_s4 and inst4_probe is not None:
                y_true = np.asarray(inst4_probe.y_values, dtype=float)
                th_pre = snaps[5]
                th_post = snaps[7]
                pr_pre = th_pre.predict_rows_detailed(
                    inst4_probe.domain, inst4_probe.feature_names, list(inst4_probe.x_rows)
                )
                pr_post = th_post.predict_rows_detailed(
                    inst4_probe.domain, inst4_probe.feature_names, list(inst4_probe.x_rows)
                )
                rmse_pre = (
                    float(np.sqrt(np.mean((pr_pre.values - y_true) ** 2)))
                    if pr_pre.valid_mask and all(pr_pre.valid_mask)
                    else 50.0
                )
                rmse_post = (
                    float(np.sqrt(np.mean((pr_post.values - y_true) ** 2)))
                    if pr_post.valid_mask and all(pr_post.valid_mask)
                    else 50.0
                )
                s4_inst4_propagation_audit[arm] = {
                    "step5_pre_counterexample_rmse": round(min(rmse_pre, 50.0), 6),
                    "step7_post_counterexample_rmse": round(min(rmse_post, 50.0), 6),
                    "rmse_reduction_delta": round(min(rmse_pre, 50.0) - min(rmse_post, 50.0), 6),
                    "passed_after_step7": bool(rmse_post <= inst4_probe.tolerance),
                    "step7_action": m_arm["step_trace"][7]["chosen_action"],
                }

    # S3 donor-deletion and donor-corruption controls
    s3_controls_raw = build_s3_donor_control_episodes(base_seed=base_seed)
    s3_controls_eval: dict[str, dict[str, Any]] = {}
    for ctrl_name, ctrl_ep in s3_controls_raw.items():
        s3_controls_eval[ctrl_name] = {}
        for arm in M11_ABLATION_ARMS:
            _, _, m_ctrl, _ = run_single_arm_on_world(arm, ctrl_ep, use_blanket=True, capture_activation_snapshots=True)
            s3_controls_eval[ctrl_name][arm] = {
                "novel_prediction_pass_rate": m_ctrl["novel_prediction_pass_rate"],
                "novel_prediction_mean_rmse_capped_50": m_ctrl["novel_prediction_mean_rmse_capped_50"],
                "unify_actions": int(m_ctrl["action_counts"].get("Unify", 0)),
                "active_global_shared_nodes": m_ctrl["theory_compression"]["active_global_shared_nodes"],
            }

    return {
        "worlds": per_world_results,
        "s3_donor_controls": s3_controls_eval,
        "s4_fourth_instance_propagation_audit": s4_inst4_propagation_audit,
    }


def run_blanket_scaling_benchmark(
    domain_counts: tuple[int, ...] = (2, 3, 4, 8, 12),
    obligations_per_domain: int = 6,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Compare `use_blanket=True` vs `use_blanket=False` with real `VerificationReceiptStore` counts & per-candidate parity."""
    rows: list[dict[str, Any]] = []
    for n_dom in domain_counts:
        world = build_blanket_scaling_world(
            n_domains=n_dom,
            obligations_per_domain=obligations_per_domain,
            seed=seed + n_dom,
        )
        # 1. Clean unadulterated episode runs (`use_blanket=True` vs `use_blanket=False`)
        t_blanket, rep_blanket, m_blanket, _ = run_single_arm_on_world(
            "FullHegel", world, use_blanket=True, capture_activation_snapshots=False
        )
        t_full, rep_full, m_full, _ = run_single_arm_on_world(
            "FullHegel", world, use_blanket=False, capture_activation_snapshots=False
        )

        # 2. Separate replay for exact per-candidate blanket parity (`verify_per_candidate_blanket_parity`)
        t_parity = GlobalTheoryState()
        eng_parity = DialecticalRevisionEngine(
            arm="FullHegel", use_blanket=True, active_query_oracle=world.active_query_oracle
        )
        total_cands_checked = 0
        matched_cands_checked = 0
        all_steps_cand_equiv = True
        for obs in world.observations:
            if len(t_parity.obligations) > 0:
                p_res = verify_per_candidate_blanket_parity(eng_parity, t_parity, obs)
                total_cands_checked += int(p_res["candidate_count"])
                matched_cands_checked += int(p_res["matched_candidate_count"])
                if not p_res["equivalent"]:
                    all_steps_cand_equiv = False
            eng_parity.hegel_step(t_parity, obs)

        actions_b = [r.chosen_action for r in rep_blanket]
        actions_f = [r.chosen_action for r in rep_full]
        action_agreement = sum(1 for a, b in zip(actions_b, actions_f) if a == b) / max(len(actions_b), 1)

        max_probe_pred_diff = 0.0
        for probe in world.heldout_probes:
            pb = t_blanket.predict_rows_detailed(
                probe.domain, probe.feature_names, list(probe.x_rows),
                is_interventional=probe.is_interventional, intervened_var=probe.intervened_var,
            )
            pf = t_full.predict_rows_detailed(
                probe.domain, probe.feature_names, list(probe.x_rows),
                is_interventional=probe.is_interventional, intervened_var=probe.intervened_var,
            )
            if len(pb.values) > 0:
                max_probe_pred_diff = max(max_probe_pred_diff, float(np.max(np.abs(pb.values - pf.values))))

        max_hist_pred_diff = 0.0
        for obs in world.observations:
            hb = t_blanket.predict_rows_detailed(
                obs.domain, obs.feature_names, list(obs.x_rows),
                is_interventional=obs.is_interventional, intervened_var=obs.intervened_var,
                allow_extrapolation=False,
            )
            hf = t_full.predict_rows_detailed(
                obs.domain, obs.feature_names, list(obs.x_rows),
                is_interventional=obs.is_interventional, intervened_var=obs.intervened_var,
                allow_extrapolation=False,
            )
            if len(hb.values) > 0:
                max_hist_pred_diff = max(max_hist_pred_diff, float(np.max(np.abs(hb.values - hf.values))))

        # Real VerificationReceiptStore telemetry
        rec_b = t_blanket.verification_receipts.counts()
        rec_f = t_full.verification_receipts.counts()
        expl_b = int(rec_b.get("explain_obligation", 0))
        expl_f = int(rec_f.get("explain_obligation", 0))
        reuse_b = int(rec_b.get("cert_reuse", 0))
        cand_eval_b = int(rec_b.get("candidate_eval", 0))
        cand_eval_f = int(rec_f.get("candidate_eval", 0))
        receipt_savings_pct = 100.0 * (1.0 - (expl_b / max(expl_f, 1)))
        receipt_reduction_ratio = float(expl_f / max(expl_b, 1))

        # Committed-step obligation telemetry
        comm_rev_b = int(m_blanket["revision_cost"]["total_reverified_obligations"])
        comm_rev_f = int(m_full["revision_cost"]["total_reverified_obligations"])
        comm_reused_b = int(m_blanket["revision_cost"]["total_certificate_reuses"])
        comm_savings_pct = 100.0 * (1.0 - (comm_rev_b / max(comm_rev_f, 1)))
        comm_ratio = float(comm_rev_f / max(comm_rev_b, 1))

        shared_step_idx = int(world.oracle_audit_metadata["shared_ancestor_challenge_step"])
        shared_rep = rep_blanket[shared_step_idx]

        wall_b = float(m_blanket["episode_wall_clock_ms"])
        wall_f = float(m_full["episode_wall_clock_ms"])
        wall_speedup = float(wall_f / max(wall_b, 1e-6))

        rows.append(
            {
                "n_domains": n_dom,
                "obligations_per_domain": obligations_per_domain,
                "total_steps": len(world.observations),
                "action_sequence_parity_rate": round(float(action_agreement), 6),
                "per_candidate_parity_all_equivalent": bool(all_steps_cand_equiv),
                "per_candidate_matched_count": matched_cands_checked,
                "per_candidate_total_count": total_cands_checked,
                "per_candidate_match_rate": round(
                    float(matched_cands_checked / max(total_cands_checked, 1)), 6
                ),
                "retention_parity_exact": bool(
                    abs(m_blanket["historical_explanation_retention"] - m_full["historical_explanation_retention"]) < 1e-12
                ),
                "novel_pass_rate_parity_exact": bool(
                    abs(m_blanket["novel_prediction_pass_rate"] - m_full["novel_prediction_pass_rate"]) < 1e-12
                ),
                "max_heldout_prediction_abs_diff": round(float(max_probe_pred_diff), 10),
                "max_historical_prediction_abs_diff": round(float(max_hist_pred_diff), 10),
                "shared_ancestor_step_action": shared_rep.chosen_action,
                "shared_ancestor_step_reverified": int(shared_rep.blanket_reverified_count),
                "shared_ancestor_step_cert_reuses": int(shared_rep.blanket_reused_cert_count),
                "receipt_blanket_explain_obligation": expl_b,
                "receipt_full_explain_obligation": expl_f,
                "receipt_blanket_cert_reuse": reuse_b,
                "receipt_conservation_exact": bool(expl_b + reuse_b == expl_f),
                "receipt_candidate_eval_blanket": cand_eval_b,
                "receipt_candidate_eval_full": cand_eval_f,
                "receipt_explain_savings_pct": round(float(receipt_savings_pct), 2),
                "receipt_explain_reduction_ratio": round(float(receipt_reduction_ratio), 4),
                "committed_blanket_reverified": comm_rev_b,
                "committed_full_reverified": comm_rev_f,
                "committed_certificate_reuses": comm_reused_b,
                "committed_savings_pct": round(float(comm_savings_pct), 2),
                "committed_check_reduction_ratio": round(float(comm_ratio), 4),
                "blanket_wall_ms": round(wall_b, 3),
                "full_wall_ms": round(wall_f, 3),
                "wall_clock_speedup_ratio": round(wall_speedup, 4),
            }
        )
    return rows


# ============================================================================
# Markdown Report & SHA256 Generation
# ============================================================================


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render audit-grade Round 2 Markdown report covering 6 arms, S1-S5, controls, OOT, and Receipt scaling."""
    lines: list[str] = []
    lines.append("# Hegel Machine M11.2.1–M11.2.2 Integrity, 6-Arm Ablation, S1–S5 Attribution & Blanket Receipt Report")
    lines.append("")
    lines.append(f"- **Evidence Regime**: `{summary['config']['evidence_regime']}` (`0` paid LLM calls)")
    lines.append(f"- **6 Ablation Arms**: `{', '.join(summary['config']['arms'])}`")
    lines.append(f"- **Canonical World**: `seed = {summary['config']['canonical_seed']}` (`9` steps, `9` probes, exact truncated-normal SCM posterior `N04`, fail-closed activation snapshots `N05`)")
    lines.append(f"- **In-Basis Blind Suite**: `N = {summary['config']['n_blind_worlds']}` worlds (`base_seed = {summary['config']['blind_base_seed']}`, `noise_std_hint=None`, continuous saturation rates in `[0.35, 3.50]`)")
    lines.append(f"- **Topological Attribution Suite (`S1–S5`)**: `base_seed = {summary['config']['s1_s5_base_seed']}` (`S3` `n_train=5` 5D sparse conservation + donor deletion/corruption controls; `S4` delayed retroactive recovery + 4th-instance shared-ancestor propagation from Instance 3 counterexample; `S5` false-commonality negative control)")
    lines.append(f"- **Out-of-Template (`OOT`) Stress Suite**: `N = {summary['config']['n_oot_worlds']}` transcendental worlds (`base_seed = {summary['config']['oot_base_seed']}`)")
    lines.append("")

    # Section 1: Canonical 9-Step World
    lines.append("## 1. Canonical 9-Step Dialectical Curriculum World (6-Arm Comparison)")
    lines.append("")
    lines.append("| Arm | Hist. Retention | Contradiction Res. | Novel OOD Pass (End / At-Act) | OOD Mean RMSE (cap 50) | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass (Live Cert Cov.) | Active Nodes | AST MDL Bits |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_ABLATION_ARMS:
        m = summary["canonical_world"]["arms"][arm]
        by_k = m["novel_prediction_accuracy"]["by_kind"]
        at_act = m["novel_prediction_accuracy"]["at_active_after_step"]["pass_rate"]
        lim = m["limiting_case_recovery"]
        tc = m["theory_compression"]
        lines.append(
            f"| `{arm}` | {m['historical_explanation_retention']:.3f} | "
            f"{m['contradiction_resolution_rate']:.3f} | "
            f"{m['novel_prediction_pass_rate']:.3f} / {at_act:.3f} | "
            f"{m['novel_prediction_mean_rmse_capped_50']:.3f} | "
            f"{by_k['transition_ood']['pass_rate']:.3f} | "
            f"{by_k['interventional_ood']['pass_rate']:.3f} | "
            f"{by_k['cross_domain_transfer']['pass_rate']:.3f} | "
            f"{lim['pass_rate']:.3f} ({lim['certificate_coverage']:.2f}) | "
            f"{tc['final_active_nodes']} | {tc['heuristic_mdl_bits']:.2f} |"
        )
    lines.append("")

    # Section 2: S1-S5 Topological Mechanism & Attribution Suite
    lines.append("## 2. Topological Mechanism, Retroactive Recovery & Negative Control Suite (`S1–S5`)")
    lines.append("")
    lines.append("| World | Arm | Hist. Ret. | Contra. Res. | Retroactive Res. | Novel OOD Pass | OOD Mean RMSE | Limiting Pass (Cert Cov.) | Active Nodes (Shared `*`) | AST MDL Bits |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for wid, wblock in summary["topological_s1_to_s5_suite"]["worlds"].items():
        for arm in M11_ABLATION_ARMS:
            m = wblock["arms"][arm]
            lim = m["limiting_case_recovery"]
            tc = m["theory_compression"]
            lines.append(
                f"| `{wid}` | `{arm}` | {m['historical_explanation_retention']:.3f} | "
                f"{m['contradiction_resolution_rate']:.3f} | "
                f"{m['retroactive_resolution_rate']:.3f} | "
                f"{m['novel_prediction_pass_rate']:.3f} | "
                f"{m['novel_prediction_mean_rmse_capped_50']:.3f} | "
                f"{lim['pass_rate']:.3f} ({lim['certificate_coverage']:.2f}) | "
                f"{tc['final_active_nodes']} ({tc['active_global_shared_nodes']}) | {tc['heuristic_mdl_bits']:.2f} |"
            )
    lines.append("")

    # S3 Donor Controls & S4 4th-Instance Propagation Subtables
    lines.append("### 2b. `S3` Causal Donor-Deletion & Donor-Corruption Controls")
    lines.append("")
    lines.append("| Arm | Full `S3` Transfer Pass (RMSE) | Donor-Deleted Pass (RMSE) | Donor-Corrupted Pass (RMSE, `Unify` Count) |")
    lines.append("| --- | ---: | ---: | ---: |")
    s3_full_arms = summary["topological_s1_to_s5_suite"]["worlds"]["S3_sparse_cross_domain_transfer"]["arms"]
    s3_del = summary["topological_s1_to_s5_suite"]["s3_donor_controls"]["donor_deleted"]
    s3_cor = summary["topological_s1_to_s5_suite"]["s3_donor_controls"]["donor_corrupted"]
    for arm in M11_ABLATION_ARMS:
        mf = s3_full_arms[arm]
        md = s3_del[arm]
        mc = s3_cor[arm]
        lines.append(
            f"| `{arm}` | {mf['novel_prediction_pass_rate']:.3f} ({mf['novel_prediction_mean_rmse_capped_50']:.3f}) | "
            f"{md['novel_prediction_pass_rate']:.3f} ({md['novel_prediction_mean_rmse_capped_50']:.3f}) | "
            f"{mc['novel_prediction_pass_rate']:.3f} ({mc['novel_prediction_mean_rmse_capped_50']:.3f}, `Unify={mc['unify_actions']}`) |"
        )
    lines.append("")

    lines.append("### 2c. `S4` 4th Dependent Instance (`s4_inst_4`) Propagation from Instance 3 Counterexample (Step 7)")
    lines.append("")
    lines.append("| Arm | Step 5 Pre-Counterexample RMSE | Step 7 Action on `s4_inst_3` | Step 7 Post-Counterexample RMSE on Unseen `s4_inst_4` | Passed (`<= 0.160`) |")
    lines.append("| --- | ---: | --- | ---: | :---: |")
    for arm in M11_ABLATION_ARMS:
        p4 = summary["topological_s1_to_s5_suite"]["s4_fourth_instance_propagation_audit"][arm]
        lines.append(
            f"| `{arm}` | {p4['step5_pre_counterexample_rmse']:.4f} | `{p4['step7_action']}` | "
            f"{p4['step7_post_counterexample_rmse']:.4f} | `{'PASS' if p4['passed_after_step7'] else 'FAIL'}` |"
        )
    lines.append("")

    # Section 3: In-Basis Blind Multi-World Suite
    lines.append(f"## 3. Randomized In-Basis Blind Multi-World Suite (`N = {summary['config']['n_blind_worlds']}` Worlds — Regime I)")
    lines.append("")
    lines.append("| Arm | Hist. Retention | Contradiction Res. | Novel OOD Pass (End / At-Act) | OOD Mean RMSE (cap 50) | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass (Cert Cov.) | Active Nodes (Shared `*`) | AST MDL Bits |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_ABLATION_ARMS:
        ag = summary["blind_multiworld_suite"]["arm_aggregates"][arm]
        lines.append(
            f"| `{arm}` | {ag['historical_explanation_retention_mean']:.3f} | "
            f"{ag['contradiction_resolution_rate_mean']:.3f} | "
            f"{ag['novel_prediction_pass_rate_mean']:.3f} / {ag['novel_prediction_at_activation_pass_rate_mean']:.3f} | "
            f"{ag['novel_prediction_rmse_capped_50_mean']:.3f} | "
            f"{ag['transition_ood_pass_rate_mean']:.3f} | "
            f"{ag['interventional_ood_pass_rate_mean']:.3f} | "
            f"{ag['cross_domain_transfer_pass_rate_mean']:.3f} | "
            f"{ag['limiting_case_pass_rate_mean']:.3f} ({ag['limiting_case_cert_coverage_mean']:.2f}) | "
            f"{ag['final_active_nodes_mean']:.2f} ({ag['active_global_shared_nodes_mean']:.2f}) | {ag['heuristic_mdl_bits_mean']:.2f} |"
        )
    lines.append("")

    # Section 4: Paired Statistical Comparisons
    lines.append("## 4. Paired Nonparametric Statistical Tests on In-Basis Blind Suite (`FullHegel - Baseline`)")
    lines.append("")
    lines.append("| Comparison | Metric | Mean Delta | 95% Bootstrap CI | Wins / Losses / Ties | Exact Sign-Test p | Exact Wilcoxon p |")
    lines.append("| --- | --- | ---: | --- | --- | ---: | ---: |")
    for comp_key, comp_label in (
        ("FullHegel_vs_EqualExprLocal", "`FullHegel vs EqualExprLocal`"),
        ("FullHegel_vs_WormholeDAG", "`FullHegel vs WormholeDAG`"),
        ("FullHegel_vs_GrowingTree", "`FullHegel vs GrowingTree`"),
    ):
        comp_block = summary["blind_multiworld_suite"]["paired_comparisons"][comp_key]
        for metric_key, metric_title in (
            ("novel_prediction_pass_rate", "Novel OOD Pass Rate"),
            ("novel_prediction_mean_rmse_capped_50", "OOD Mean RMSE (capped at 50, lower better)"),
            ("interventional_ood_pass_rate", "Interventional OOD Pass Rate"),
            ("cross_domain_transfer_pass_rate", "Cross-Domain Transfer Pass Rate"),
            ("limiting_case_cert_coverage", "Limiting-Case Live Cert Coverage"),
            ("heuristic_mdl_bits", "AST MDL Bits (lower better)"),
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

    # Section 5: Out-of-Template (OOT) Stress Suite
    lines.append(f"## 5. Out-of-Template (`OOT`) Transcendental Stress Suite (`N = {summary['config']['n_oot_worlds']}` Worlds — Pre-LLM Baseline)")
    lines.append("")
    lines.append("| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass | OOD Mean RMSE (cap 50) | Limiting Pass | Active Nodes | AST MDL Bits |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_ABLATION_ARMS:
        ag = summary["out_of_template_suite"]["arm_aggregates"][arm]
        lines.append(
            f"| `{arm}` | {ag['historical_explanation_retention_mean']:.3f} | "
            f"{ag['all_historical_obligations_explained_mean']:.3f} | "
            f"{ag['contradiction_resolution_rate_mean']:.3f} | "
            f"{ag['novel_prediction_pass_rate_mean']:.3f} | "
            f"{ag['novel_prediction_rmse_capped_50_mean']:.3f} | "
            f"{ag['limiting_case_pass_rate_mean']:.3f} | "
            f"{ag['final_active_nodes_mean']:.2f} | {ag['heuristic_mdl_bits_mean']:.2f} |"
        )
    lines.append("")

    # Section 6: Blanket vs Full Re-Verification Receipt Scaling & Per-Candidate Parity
    lines.append("## 6. Coupled Dynamic Revision Blanket vs Full Re-Verification (`VerificationReceiptStore` & Per-Candidate Parity)")
    lines.append("")
    lines.append("| Domains (`n`) | Steps | Per-Candidate Parity | Action Parity | Max Probe / Hist Diff | Receipt `explain_obligation` (Blanket / Full / `cert_reuse` / Savings) | Wall Time ms (Blanket / Full / Speedup) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["blanket_scaling_suite"]:
        lines.append(
            f"| {row['n_domains']} | {row['total_steps']} | "
            f"`{row['per_candidate_matched_count']}/{row['per_candidate_total_count']}` ({row['per_candidate_match_rate'] * 100.0:.1f}%) | "
            f"{row['action_sequence_parity_rate'] * 100.0:.1f}% | "
            f"`{row['max_heldout_prediction_abs_diff']:.1e}` / `{row['max_historical_prediction_abs_diff']:.1e}` | "
            f"{row['receipt_blanket_explain_obligation']} / {row['receipt_full_explain_obligation']} (`reuse={row['receipt_blanket_cert_reuse']}`, {row['receipt_explain_savings_pct']:.1f}%, {row['receipt_explain_reduction_ratio']:.2f}x) | "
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
    parser = argparse.ArgumentParser(description="Run Hegel Machine M11.2.1-M11.2.2 6-arm, S1-S5, OOT & blanket receipt ablation.")
    parser.add_argument("--canonical-seed", type=int, default=42)
    parser.add_argument("--n-worlds", type=int, default=12)
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--s1-s5-base-seed", type=int, default=4026)
    parser.add_argument("--n-oot-worlds", type=int, default=4)
    parser.add_argument("--oot-base-seed", type=int, default=3026)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "docs" / "evidence" / "m11_2_1_integrity_ablation_20261129",
    )
    args = parser.parse_args()

    # 1. Canonical 9-Step Curriculum World across all 6 arms
    canonical_world = build_canonical_dialectical_world(seed=args.canonical_seed)
    canonical_results: dict[str, Any] = {}
    for arm in M11_ABLATION_ARMS:
        _, _, m_arm, _ = run_single_arm_on_world(arm, canonical_world, use_blanket=True)
        canonical_results[arm] = m_arm

    # 2. S1-S5 Topological Mechanism, Retroactive Recovery & Negative Control Suite + S3/S4 Controls
    s1_s5_bundle = run_s1_to_s5_and_controls(base_seed=args.s1_s5_base_seed)

    # 3. N=12 In-Basis Blind Multi-World Suite across all 6 arms
    blind_worlds = build_blind_multiworld_suite(n_worlds=args.n_worlds, base_seed=args.base_seed)
    blind_per_arm_worlds: dict[str, list[dict[str, Any]]] = {arm: [] for arm in M11_ABLATION_ARMS}
    for world in blind_worlds:
        for arm in M11_ABLATION_ARMS:
            _, _, m_w, _ = run_single_arm_on_world(arm, world, use_blanket=True)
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
        ("transition_ood_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["transition_ood"]["pass_rate"], True),
        ("interventional_ood_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["interventional_ood"]["pass_rate"], True),
        ("cross_domain_transfer_pass_rate", lambda m: m["novel_prediction_accuracy"]["by_kind"]["cross_domain_transfer"]["pass_rate"], True),
        ("limiting_case_pass_rate", lambda m: m["limiting_case_pass_rate"], True),
        ("limiting_case_cert_coverage", lambda m: m["limiting_case_recovery"]["certificate_coverage"], True),
        ("final_active_nodes", lambda m: m["theory_compression"]["final_active_nodes"], False),
        ("heuristic_mdl_bits", lambda m: m["theory_compression"]["heuristic_mdl_bits"], False),
        ("compression_ratio", lambda m: m["theory_compression"]["compression_ratio"], True),
    )

    paired_comparisons: dict[str, dict[str, Any]] = {}
    for baseline_arm in ("EqualExprLocal", "WormholeDAG", "GrowingTree", "FlatArchive", "FixedGraph"):
        comp_name = f"FullHegel_vs_{baseline_arm}"
        paired_comparisons[comp_name] = {}
        for m_key, getter, higher_better in metric_specs:
            paired_comparisons[comp_name][m_key] = paired_comparison_summary(
                full_vals=_extract_vec("FullHegel", getter),
                baseline_vals=_extract_vec(baseline_arm, getter),
                higher_is_better=higher_better,
            )

    # 4. N=4 Out-of-Template (OOT) Transcendental Stress Suite across all 6 arms
    oot_worlds = build_out_of_template_suite(n_worlds=args.n_oot_worlds, base_seed=args.oot_base_seed)
    oot_per_arm_worlds: dict[str, list[dict[str, Any]]] = {arm: [] for arm in M11_ABLATION_ARMS}
    for oot_w in oot_worlds:
        for arm in M11_ABLATION_ARMS:
            _, _, m_oot, _ = run_single_arm_on_world(arm, oot_w, use_blanket=True)
            oot_per_arm_worlds[arm].append(m_oot)

    oot_aggregates = {
        arm: aggregate_suite_arm_metrics(oot_per_arm_worlds[arm])
        for arm in M11_ABLATION_ARMS
    }

    # 5. Coupled Blanket vs Full Re-Verification Receipt Scaling & Per-Candidate Parity Suite
    scaling_rows = run_blanket_scaling_benchmark(
        domain_counts=(2, 3, 4, 8, 12),
        obligations_per_domain=6,
        seed=7,
    )

    summary_payload: dict[str, Any] = {
        "schema_version": "m11_2_1_integrity_ablation_v1",
        "config": {
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "canonical_seed": args.canonical_seed,
            "n_blind_worlds": args.n_worlds,
            "blind_base_seed": args.base_seed,
            "s1_s5_base_seed": args.s1_s5_base_seed,
            "n_oot_worlds": args.n_oot_worlds,
            "oot_base_seed": args.oot_base_seed,
            "arms": list(M11_ABLATION_ARMS),
            "scaling_domains": [2, 3, 4, 8, 12],
            "ood_rmse_cap": 50.0,
            "complexity_unit": "ast_symbolic_mdl_bits",
            "noise_std_hint_exposed": False,
            "fail_closed_activation_snapshots": True,
            "paid_llm_calls": 0,
        },
        "canonical_world": {
            "world_id": canonical_world.world_id,
            "n_steps": len(canonical_world.observations),
            "n_probes": len(canonical_world.heldout_probes),
            "arms": canonical_results,
        },
        "topological_s1_to_s5_suite": s1_s5_bundle,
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
    json_name = "m11_2_1_integrity_ablation_summary.json"
    md_name = "m11_2_1_integrity_ablation_report.md"
    json_path = out_dir / json_name
    md_path = out_dir / md_name

    json_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(summary_payload), encoding="utf-8")
    sha_path = write_sha256sums(out_dir, [json_name, md_name])

    print(f"[M11.2.2 Ablation] Summary JSON : {json_path}")
    print(f"[M11.2.2 Ablation] Report MD    : {md_path}")
    print(f"[M11.2.2 Ablation] SHA256SUMS   : {sha_path}")
    print(
        "[Canonical 6-Arm] FullHegel="
        f"{canonical_results['FullHegel']['novel_prediction_pass_rate']:.3f} vs "
        f"EqualExprLocal={canonical_results['EqualExprLocal']['novel_prediction_pass_rate']:.3f} vs "
        f"WormholeDAG={canonical_results['WormholeDAG']['novel_prediction_pass_rate']:.3f} vs "
        f"GrowingTree={canonical_results['GrowingTree']['novel_prediction_pass_rate']:.3f}"
    )
    print(
        "[Blind N=12] FullHegel="
        f"{blind_aggregates['FullHegel']['novel_prediction_pass_rate_mean']:.3f} vs "
        f"EqualExprLocal={blind_aggregates['EqualExprLocal']['novel_prediction_pass_rate_mean']:.3f} vs "
        f"WormholeDAG={blind_aggregates['WormholeDAG']['novel_prediction_pass_rate_mean']:.3f} vs "
        f"GrowingTree={blind_aggregates['GrowingTree']['novel_prediction_pass_rate_mean']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
