#!/usr/bin/env python3
"""M12.2 (Round 3 Hardened) — Learned Dialectical Revision Policy Disjoint Evaluation Runner.

Closes Round 3 Audit Gates (`R3-04`, `R3-07c`, `R3-08c`, `P1-07`, `P1-08`, `P2-03`):
  1. **Strict Multi-Split Disjointness (`P2-03`)**:
     - Training worlds: `N_train = 12` blind worlds (`base_seed = 7026`) + `5` `S1–S5` topological worlds
       (`base_seed = 7526`), retagged under `m12_train_*`.
     - Dev worlds (`--split dev`): `N_dev = 12` blind worlds (`base_seed = 9026`) + coupled scaling streams
       (`seeds = 9826, 9926`), retagged under `m12_dev_*`.
     - Frozen Confirmation Suite (`--split confirmation_n24`): `N = 24` (`2 x 2 = 4 strata x 6 worlds` at
       `base_seed = 20261224`) covering `same_family_medium`, `same_family_deep_coupled` (`8` real domains),
       `structural_and_mechanism_holdout_medium`, and `structural_and_mechanism_holdout_deep_coupled` (`8` real
       domains, `0` fake unexecuted nodes).
     - Asserts `0` overlapping `world_id`s AND `0` overlapping `observation_digest()`s across splits!
  2. **Fair Shared-Budget 4-Arm Protocol (`P1-08`, `P2-03`)**:
     - `Exhaustive_FullHegel` (evaluates all operator families)
     - `Random_Order_Budgeted` (**PRIMARY COMPARATOR**: `5` frozen seeds `(40401..40405)` averaged **inside**
       each world `i` so paired sample size remains strictly `N` worlds; `guided_family_budget=2`, identical
       fail-safe fallback, and `max_candidate_evals_per_step=24`)
     - `Static_TrainOnly_Prior` (`guided_family_budget=2`, fixed global order learned strictly on `7026/7526`)
     - `M12_LearnedPolicy_Guided` (`guided_family_budget=2`, contextual cost-aware policy trained on `7026/7526`)
  3. **Primary Endpoint & Non-Inferiority Gate (`R3-08c`)**:
     - Primary cost-reduction endpoint:
       `Delta_12 = mean_i((V_i_Random - V_i_Learned) / max(1, V_i_Random))` (`V_i = explain_obligation_calls`)
     - Quality non-inferiority gate:
       one-sided 95% paired bootstrap lower bound on `(Q_Learned - Q_Random) >= -0.05` and `0` retention violations.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
    build_topological_s1_to_s5_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import M11StepReport  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402
from hegel_machine.cognition.m12_revision_policy import (  # noqa: E402
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    build_m12_confirmation_n24_suite,
    collect_policy_training_dataset,
    compute_file_bytes_sha256,
    evaluate_logged_support_transition_consistency,
    retag_world_split_id,
)


POLICY_ARMS: tuple[str, ...] = (
    "Exhaustive_FullHegel",
    "Random_Order_Budgeted",
    "Static_TrainOnly_Prior",
    "M12_LearnedPolicy_Guided",
)

FROZEN_RANDOM_SEEDS: tuple[int, ...] = (40401, 40402, 40403, 40404, 40405)
GUIDED_FAMILY_BUDGET: int = 2
MAX_CANDIDATE_EVALS_PER_STEP: int = 24
QUALITY_NONINFERIORITY_MARGIN: float = 0.05
AMORTIZATION_HORIZONS: tuple[int, ...] = (12, 24, 50, 100, 250, 500)


# ============================================================================
# Exact Paired Nonparametric Statistical Helpers
# ============================================================================


def exact_sign_test_two_sided(deltas: list[float], eps: float = 1e-12) -> dict[str, Any]:
    n_pos = sum(1 for d in deltas if d > eps)
    n_neg = sum(1 for d in deltas if d < -eps)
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
        "n_ties": len(deltas) - n_eff,
        "p_value_two_sided": round(float(p_val), 8),
    }


def _average_ranks(abs_vals: np.ndarray, tol: float = 1e-12) -> np.ndarray:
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
    nz = np.asarray([float(d) for d in deltas if abs(d) > eps], dtype=float)
    m = len(nz)
    if m == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "p_value_two_sided": 1.0}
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
        # Exact dynamic-programming distribution for `m <= 24` when ranks are half-integers (`2 * rank` is int!)
        twice_ranks = np.rint(2.0 * ranks).astype(int)
        if np.allclose(2.0 * ranks, twice_ranks, atol=1e-9) and m <= 30:
            max_sum = int(np.sum(twice_ranks))
            dp = np.zeros(max_sum + 1, dtype=np.float64)
            dp[0] = 1.0
            for tr in twice_ranks:
                dp[tr:] += dp[:-tr]
            possible_w = np.arange(max_sum + 1, dtype=np.float64) / 2.0
            obs_dev = abs(w_plus - mean_w)
            tail_mass = float(np.sum(dp[np.abs(possible_w - mean_w) >= (obs_dev - 1e-12)]))
            p_val = tail_mass / float(1 << m)
        else:
            var_w = float(np.sum(ranks**2)) / 4.0
            z = (abs(w_plus - mean_w) - 0.5) / max(math.sqrt(var_w), 1e-12)
            p_val = float(math.erfc(z / math.sqrt(2.0)))
    return {
        "n_nonzero": m,
        "w_plus": round(w_plus, 6),
        "w_minus": round(w_minus, 6),
        "p_value_two_sided": round(min(1.0, max(0.0, p_val)), 8),
    }


def paired_bootstrap_ci(deltas: list[float], seed: int = 202612, n_boot: int = 10000) -> dict[str, float]:
    arr = np.asarray(deltas, dtype=float)
    if arr.size == 0:
        return {
            "mean_delta": 0.0,
            "median_delta": 0.0,
            "std_delta": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "ci95_one_sided_low": 0.0,
            "ci95_one_sided_high": 0.0,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo2, lo5, hi95, hi97 = np.percentile(means, [2.5, 5.0, 95.0, 97.5])
    return {
        "mean_delta": round(float(np.mean(arr)), 6),
        "median_delta": round(float(np.median(arr)), 6),
        "std_delta": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
        "ci95_low": round(float(lo2), 6),
        "ci95_high": round(float(hi97), 6),
        "ci95_one_sided_low": round(float(lo5), 6),
        "ci95_one_sided_high": round(float(hi95), 6),
    }


def compare_paired(
    learned_vals: list[float],
    baseline_vals: list[float],
    *,
    higher_is_better: bool,
) -> dict[str, Any]:
    raw_deltas = [float(a - b) for a, b in zip(learned_vals, baseline_vals)]
    oriented = raw_deltas if higher_is_better else [-d for d in raw_deltas]
    return {
        "direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "bootstrap_learned_minus_baseline": paired_bootstrap_ci(raw_deltas),
        "sign_test_favoring_learned": exact_sign_test_two_sided(oriented),
        "wilcoxon_favoring_learned": exact_wilcoxon_signed_rank(oriented),
    }


def compute_delta_12_endpoint(
    learned_rows: list[dict[str, Any]],
    comparator_rows: list[dict[str, Any]],
    *,
    comparator_name: str,
) -> dict[str, Any]:
    """Compute pre-registered primary endpoint `Delta_12` and quality non-inferiority gate (`R3-08c`)."""
    rel_savings = [
        float(b["explain_obligation_calls"] - a["explain_obligation_calls"])
        / max(1.0, float(b["explain_obligation_calls"]))
        for a, b in zip(learned_rows, comparator_rows)
    ]
    qual_deltas = [
        float(a["novel_ood_pass_rate"] - b["novel_ood_pass_rate"])
        for a, b in zip(learned_rows, comparator_rows)
    ]
    ret_violations = sum(1 for a in learned_rows if float(a["historical_retention"]) < 1.0 - 1e-9)

    boot_rel = paired_bootstrap_ci(rel_savings)
    boot_qual = paired_bootstrap_ci(qual_deltas)
    noninf_passed = bool(
        boot_qual["ci95_one_sided_low"] >= -QUALITY_NONINFERIORITY_MARGIN - 1e-12
        and ret_violations == 0
    )

    # Per-stratum breakdown when `stratum` is populated
    strata = sorted({str(r.get("stratum", "default")) for r in learned_rows})
    by_stratum: dict[str, Any] = {}
    if len(strata) > 1 or strata != ["default"]:
        for st in strata:
            sub_rel = [
                rel_savings[idx]
                for idx, r in enumerate(learned_rows)
                if str(r.get("stratum", "default")) == st
            ]
            sub_q = [
                qual_deltas[idx]
                for idx, r in enumerate(learned_rows)
                if str(r.get("stratum", "default")) == st
            ]
            by_stratum[st] = {
                "n_worlds": len(sub_rel),
                "delta_12_mean": round(float(np.mean(sub_rel)), 6),
                "novel_ood_pass_delta_mean": round(float(np.mean(sub_q)), 6),
            }

    return {
        "comparator": comparator_name,
        "n_paired_worlds": len(learned_rows),
        "delta_12_per_world": [round(v, 6) for v in rel_savings],
        "delta_12_bootstrap": boot_rel,
        "delta_12_sign_test": exact_sign_test_two_sided(rel_savings),
        "delta_12_wilcoxon": exact_wilcoxon_signed_rank(rel_savings),
        "quality_noninferiority": {
            "margin": -QUALITY_NONINFERIORITY_MARGIN,
            "novel_ood_pass_delta_bootstrap": boot_qual,
            "one_sided_95ci_lower_bound": boot_qual["ci95_one_sided_low"],
            "learned_retention_violation_worlds": ret_violations,
            "passed": noninf_passed,
        },
        "by_stratum": by_stratum,
    }


# ============================================================================
# Arm Execution & World-Internal 5-Seed Random Averaging (`P1-08`)
# ============================================================================


def _run_single_instance(
    arm_name: str,
    world: HiddenWorldEpisode,
    learned_policy: LearnedRevisionPolicy,
    *,
    random_seed: int = 40401,
) -> dict[str, Any]:
    assert_world_zero_leakage(world)
    theory = GlobalTheoryState()
    base_engine = DialecticalRevisionEngine(
        arm="FullHegel",
        use_blanket=True,
        active_query_oracle=world.active_query_oracle,
    )

    guided_runner: PolicyGuidedRevisionEngine | None = None
    if arm_name == "Exhaustive_FullHegel":
        runner: Any = base_engine
    elif arm_name == "Random_Order_Budgeted":
        guided_runner = PolicyGuidedRevisionEngine(
            base_engine,
            mode="random",
            guided_family_budget=GUIDED_FAMILY_BUDGET,
            max_candidate_evals_per_step=MAX_CANDIDATE_EVALS_PER_STEP,
            random_seed=random_seed,
        )
        runner = guided_runner
    elif arm_name == "Static_TrainOnly_Prior":
        guided_runner = PolicyGuidedRevisionEngine(
            base_engine,
            mode="static_train_prior",
            learned_policy=learned_policy,
            guided_family_budget=GUIDED_FAMILY_BUDGET,
            max_candidate_evals_per_step=MAX_CANDIDATE_EVALS_PER_STEP,
        )
        runner = guided_runner
    elif arm_name == "M12_LearnedPolicy_Guided":
        guided_runner = PolicyGuidedRevisionEngine(
            base_engine,
            mode="learned",
            learned_policy=learned_policy,
            guided_family_budget=GUIDED_FAMILY_BUDGET,
            max_candidate_evals_per_step=MAX_CANDIDATE_EVALS_PER_STEP,
        )
        runner = guided_runner
    else:
        raise ValueError(f"Unknown policy arm {arm_name!r}")

    step_reports: list[M11StepReport] = []
    step_theories: dict[int, GlobalTheoryState] = {}

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    for obs in world.observations:
        rep = runner.hegel_step(theory, obs)
        step_reports.append(rep)
        step_theories[obs.step_index] = theory.clone()
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    total_cpu_ms = (time.process_time() - t_cpu0) * 1000.0

    eval_out = evaluate_theory_on_world(
        theory,
        world,
        step_reports,
        step_theories=step_theories,
        require_activation_snapshots=True,
    )
    receipt_counts = theory.verification_receipts.counts()
    policy_cpu_ms = float(guided_runner.policy_cpu_ms_total) if guided_runner is not None else 0.0
    fit_eval_cpu_ms = (
        float(guided_runner.fit_eval_cpu_ms_total) if guided_runner is not None else max(0.0, total_cpu_ms)
    )
    fallback_steps = (
        sum(1 for entry in guided_runner.telemetry_log if entry.get("fallback_triggered"))
        if guided_runner is not None
        else 0
    )

    observed_domains = {ob.domain for ob in world.observations}
    unexecuted_domain_nodes = [
        nd.node_id
        for nd in theory.nodes.values()
        if nd.epistemic_status == "active" and nd.domain != "*" and nd.domain not in observed_domains
    ]

    return {
        "world_id": world.world_id,
        "stratum": str(world.oracle_audit_metadata.get("stratum", "dev_default")),
        "arm": arm_name,
        "wall_clock_ms": round(float(wall_ms), 4),
        "total_cpu_ms": round(float(total_cpu_ms), 4),
        "policy_cpu_ms": round(float(policy_cpu_ms), 4),
        "fit_eval_cpu_ms": round(float(fit_eval_cpu_ms), 4),
        "candidate_eval_calls": float(receipt_counts.get("candidate_eval", 0)),
        "explain_obligation_calls": float(receipt_counts.get("explain_obligation", 0)),
        "rejected_candidate_work_calls": float(receipt_counts.get("rejected_candidate_work", 0)),
        "cert_reuse_calls": float(receipt_counts.get("cert_reuse", 0)),
        "fallback_steps": float(fallback_steps),
        "historical_retention": float(eval_out["historical_explanation_retention"]),
        "contradiction_resolution_rate": float(eval_out["contradiction_resolution_rate"]),
        "novel_ood_pass_rate": float(eval_out["novel_prediction_pass_rate"]),
        "novel_ood_mean_rmse": float(eval_out["novel_prediction_mean_rmse"]),
        "limiting_case_pass_rate": float(eval_out["limiting_case_pass_rate"]),
        "final_active_nodes": float(eval_out["theory_compression"]["final_active_nodes"]),
        "final_total_mdl_bits": float(eval_out["theory_compression"]["final_total_mdl_bits"]),
        "evaluation_complete": bool(eval_out.get("evaluation_complete", True)),
        "unexecuted_active_domain_nodes": len(unexecuted_domain_nodes),
    }


def run_policy_arm_on_world(
    arm_name: str,
    world: HiddenWorldEpisode,
    learned_policy: LearnedRevisionPolicy,
) -> dict[str, Any]:
    """Execute an arm on `world`; averages `Random_Order_Budgeted` over 5 frozen seeds INSIDE `world` (`P1-08`)."""
    if arm_name != "Random_Order_Budgeted":
        return _run_single_instance(arm_name, world, learned_policy)

    seed_runs = [
        _run_single_instance(arm_name, world, learned_policy, random_seed=s)
        for s in FROZEN_RANDOM_SEEDS
    ]
    numeric_keys = (
        "wall_clock_ms",
        "total_cpu_ms",
        "policy_cpu_ms",
        "fit_eval_cpu_ms",
        "candidate_eval_calls",
        "explain_obligation_calls",
        "rejected_candidate_work_calls",
        "cert_reuse_calls",
        "fallback_steps",
        "historical_retention",
        "contradiction_resolution_rate",
        "novel_ood_pass_rate",
        "novel_ood_mean_rmse",
        "limiting_case_pass_rate",
        "final_active_nodes",
        "final_total_mdl_bits",
    )
    agg: dict[str, Any] = {
        "world_id": world.world_id,
        "stratum": str(world.oracle_audit_metadata.get("stratum", "dev_default")),
        "arm": arm_name,
        "n_frozen_random_seeds": len(FROZEN_RANDOM_SEEDS),
        "frozen_random_seeds": list(FROZEN_RANDOM_SEEDS),
    }
    for k in numeric_keys:
        agg[k] = round(float(np.mean([float(r[k]) for r in seed_runs])), 6)
    agg["explain_obligation_calls_seed_std"] = round(
        float(np.std([float(r["explain_obligation_calls"]) for r in seed_runs], ddof=1)),
        6,
    )
    agg["evaluation_complete"] = all(bool(r["evaluation_complete"]) for r in seed_runs)
    agg["unexecuted_active_domain_nodes"] = max(int(r["unexecuted_active_domain_nodes"]) for r in seed_runs)
    agg["random_5seed_runs"] = [
        {
            "seed": s,
            "explain_obligation_calls": int(r["explain_obligation_calls"]),
            "candidate_eval_calls": int(r["candidate_eval_calls"]),
            "rejected_candidate_work_calls": int(r["rejected_candidate_work_calls"]),
            "novel_ood_pass_rate": round(float(r["novel_ood_pass_rate"]), 6),
            "historical_retention": round(float(r["historical_retention"]), 6),
            "wall_clock_ms": round(float(r["wall_clock_ms"]), 4),
        }
        for s, r in zip(FROZEN_RANDOM_SEEDS, seed_runs)
    ]
    return agg


def summarize_suite_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _m(key: str) -> float:
        return round(float(np.mean([float(r[key]) for r in rows])), 6)

    return {
        "n_worlds": len(rows),
        "candidate_eval_calls_mean": _m("candidate_eval_calls"),
        "explain_obligation_calls_mean": _m("explain_obligation_calls"),
        "rejected_candidate_work_calls_mean": _m("rejected_candidate_work_calls"),
        "cert_reuse_calls_mean": _m("cert_reuse_calls"),
        "fallback_steps_mean": _m("fallback_steps"),
        "policy_cpu_ms_mean": _m("policy_cpu_ms"),
        "fit_eval_cpu_ms_mean": _m("fit_eval_cpu_ms"),
        "wall_clock_ms_mean": _m("wall_clock_ms"),
        "historical_retention_mean": _m("historical_retention"),
        "contradiction_resolution_rate_mean": _m("contradiction_resolution_rate"),
        "novel_ood_pass_rate_mean": _m("novel_ood_pass_rate"),
        "novel_ood_mean_rmse_mean": _m("novel_ood_mean_rmse"),
        "limiting_case_pass_rate_mean": _m("limiting_case_pass_rate"),
        "final_active_nodes_mean": _m("final_active_nodes"),
        "final_total_mdl_bits_mean": _m("final_total_mdl_bits"),
        "max_unexecuted_active_domain_nodes": max(int(r["unexecuted_active_domain_nodes"]) for r in rows),
    }


def compute_amortized_cost_table(
    primary_summary: dict[str, dict[str, Any]],
    *,
    train_explain_calls_total: int,
    train_wall_ms_total: float,
    n_eval_worlds: int,
) -> dict[str, Any]:
    """Compute `C_amortized(n) = C_online + C_train / n` across horizons (`P1-08`)."""
    horizons = sorted({n_eval_worlds, *AMORTIZATION_HORIZONS})
    lp_online_v = float(primary_summary["M12_LearnedPolicy_Guided"]["explain_obligation_calls_mean"])
    rn_online_v = float(primary_summary["Random_Order_Budgeted"]["explain_obligation_calls_mean"])
    ex_online_v = float(primary_summary["Exhaustive_FullHegel"]["explain_obligation_calls_mean"])

    lp_online_ms = float(primary_summary["M12_LearnedPolicy_Guided"]["wall_clock_ms_mean"])
    ex_online_ms = float(primary_summary["Exhaustive_FullHegel"]["wall_clock_ms_mean"])

    rows_by_n: dict[str, Any] = {}
    for n in horizons:
        rows_by_n[str(n)] = {
            "n_worlds_horizon": n,
            "learned_amortized_explain_calls_per_world": round(lp_online_v + train_explain_calls_total / float(n), 4),
            "random_online_explain_calls_per_world": round(rn_online_v, 4),
            "exhaustive_online_explain_calls_per_world": round(ex_online_v, 4),
            "learned_amortized_wall_ms_per_world": round(lp_online_ms + train_wall_ms_total / float(n), 4),
            "exhaustive_online_wall_ms_per_world": round(ex_online_ms, 4),
        }

    saved_v_vs_ex = ex_online_v - lp_online_v
    saved_v_vs_rn = rn_online_v - lp_online_v
    breakeven_vs_ex = (
        round(float(train_explain_calls_total) / saved_v_vs_ex, 2) if saved_v_vs_ex > 1e-9 else None
    )
    breakeven_vs_rn = (
        round(float(train_explain_calls_total) / saved_v_vs_rn, 2) if saved_v_vs_rn > 1e-9 else None
    )

    return {
        "formula": "C_amortized(n) = C_online_mean + C_train_total / n",
        "training_explain_obligation_calls_total": int(train_explain_calls_total),
        "training_wall_clock_ms_total": round(float(train_wall_ms_total), 2),
        "breakeven_worlds_vs_exhaustive_explain_calls": breakeven_vs_ex,
        "breakeven_worlds_vs_random_explain_calls": breakeven_vs_rn,
        "by_horizon": rows_by_n,
    }


def run_two_world_n24_builder_dry_run_check(
    train_worlds: list[HiddenWorldEpisode],
    dev_worlds: list[HiddenWorldEpisode],
) -> dict[str, Any]:
    """Audit `N=24` suite metadata/disjointness and verify 2 sample worlds with `Exhaustive_FullHegel` ONLY!

    IMPORTANT (`#36` Confirmation Holdout Discipline):
      - `LearnedRevisionPolicy` is NEVER invoked on any `N=24` confirmation world during `--split dev`!
      - Runs `Exhaustive_FullHegel` on 2 sample worlds (`idx=6` deep same-family & `idx=18` deep holdout)
        solely to prove `0` fake unexecuted nodes and valid M11 zero-token solvability.
    """
    n24_worlds = build_m12_confirmation_n24_suite(base_seed=20261224)
    for w in n24_worlds:
        assert_world_zero_leakage(w)

    train_ids = {w.world_id for w in train_worlds}
    dev_ids = {w.world_id for w in dev_worlds}
    n24_ids = {w.world_id for w in n24_worlds}
    assert len(n24_ids) == 24

    train_digs = {ob.observation_digest() for w in train_worlds for ob in w.observations}
    dev_digs = {ob.observation_digest() for w in dev_worlds for ob in w.observations}
    n24_digs = {ob.observation_digest() for w in n24_worlds for ob in w.observations}

    strata_counts = dict(Counter(str(w.oracle_audit_metadata.get("stratum")) for w in n24_worlds))

    # Execute ONLY `Exhaustive_FullHegel` on 2 sample deep 8-domain worlds (`idx=6` and `idx=18`)
    sample_checks: list[dict[str, Any]] = []
    for sample_idx in (6, 18):
        sw = n24_worlds[sample_idx]
        th = GlobalTheoryState()
        eng = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True, active_query_oracle=sw.active_query_oracle)
        reps: list[M11StepReport] = []
        st_snaps: dict[int, GlobalTheoryState] = {}
        for ob in sw.observations:
            reps.append(eng.hegel_step(th, ob))
            st_snaps[ob.step_index] = th.clone()
        ev = evaluate_theory_on_world(th, sw, reps, step_theories=st_snaps, require_activation_snapshots=True)
        obs_doms = {ob.domain for ob in sw.observations}
        fake_nodes = [
            nd.node_id
            for nd in th.nodes.values()
            if nd.epistemic_status == "active" and nd.domain != "*" and nd.domain not in obs_doms
        ]
        sample_checks.append(
            {
                "world_id": sw.world_id,
                "stratum": sw.oracle_audit_metadata.get("stratum"),
                "n_observations": len(sw.observations),
                "n_observed_domains": len(obs_doms),
                "fake_unexecuted_active_nodes": len(fake_nodes),
                "exhaustive_historical_retention": float(ev["historical_explanation_retention"]),
                "exhaustive_novel_ood_pass_rate": float(ev["novel_prediction_pass_rate"]),
                "evaluation_complete": bool(ev["evaluation_complete"]),
            }
        )

    overlap_ids = len((train_ids | dev_ids) & n24_ids)
    overlap_digs = len((train_digs | dev_digs) & n24_digs)
    assert overlap_ids == 0, f"Confirmation N=24 world_id overlap detected: {overlap_ids}"
    assert overlap_digs == 0, f"Confirmation N=24 observation_digest overlap detected: {overlap_digs}"
    assert all(c["fake_unexecuted_active_nodes"] == 0 for c in sample_checks)
    assert all(c["exhaustive_historical_retention"] == 1.0 for c in sample_checks)

    return {
        "confirmation_suite_world_count": len(n24_worlds),
        "strata_counts": strata_counts,
        "overlapping_world_ids_with_train_or_dev": overlap_ids,
        "overlapping_observation_digests_with_train_or_dev": overlap_digs,
        "learned_policy_evaluated_on_confirmation_worlds": False,
        "two_world_exhaustive_structural_smoke_checks": sample_checks,
    }


def _render_markdown_report(payload: dict[str, Any]) -> str:
    split = payload["evaluation_split"]
    agg = payload["primary_suite_summary"]
    d12_rn = payload["primary_endpoint_delta_12"]["vs_Random_Order_Budgeted_5seed"]
    d12_st = payload["primary_endpoint_delta_12"]["vs_Static_TrainOnly_Prior"]
    d12_ex = payload["primary_endpoint_delta_12"]["vs_Exhaustive_FullHegel"]
    lsc = payload["logged_support_and_transition_consistency"]
    amort = payload["amortized_cost_accounting"]

    lines = [
        f"# Hegel Machine M12.2 (Round 3 Hardened) — Revision Policy Report (`split={split}`)",
        "",
        f"- **Evaluation Split**: `{split}` (`N = {agg['M12_LearnedPolicy_Guided']['n_worlds']}` primary held-out worlds)",
        f"- **Training Provenance**: `blind(base_seed=7026, N=12)` + `S1..S5(base_seed=7526, N=5)` "
        f"(`{payload['training_summary']['total_decision_snapshots']}` snapshots, "
        f"`{payload['training_summary']['recorded_replay_transitions']}` unique replay transitions, "
        f"`{payload['training_summary']['replay_key_conflicts']}` key conflicts)",
        f"- **Train/Test Disjointness**: `world_id` overlap = `{payload['disjointness_audit']['overlapping_world_ids']}`, "
        f"`observation_digest` overlap = `{payload['disjointness_audit']['overlapping_observation_digests']}`",
        f"- **Canonical Weights SHA-256**: `{payload['training_summary']['canonical_weights_sha256']}`",
        f"- **Weights JSON File Bytes SHA-256**: `{payload['training_summary']['weights_file_bytes_sha256']}`",
        f"- **Shared Guided Search Budget**: `guided_family_budget = {GUIDED_FAMILY_BUDGET}` (with identical fail-safe fallback & `max_candidate_evals_per_step = {MAX_CANDIDATE_EVALS_PER_STEP}`)",
        "",
        f"## 1. Primary Held-Out Suite Summary (`split = {split}`)",
        "",
        "| Arm | `explain_obligation` (`V`) | `candidate_eval` | `rejected_work` | Policy CPU (`ms`) | Fit/Eval CPU (`ms`) | Wall (`ms`) | Retention | Novel OOD Pass | MDL Bits |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in POLICY_ARMS:
        s = agg[arm]
        lines.append(
            f"| `{arm}` | `{s['explain_obligation_calls_mean']:.2f}` | `{s['candidate_eval_calls_mean']:.2f}` | "
            f"`{s['rejected_candidate_work_calls_mean']:.2f}` | `{s['policy_cpu_ms_mean']:.3f}` | "
            f"`{s['fit_eval_cpu_ms_mean']:.2f}` | `{s['wall_clock_ms_mean']:.2f}` | "
            f"`{s['historical_retention_mean']:.3f}` | `{s['novel_ood_pass_rate_mean']:.3f}` | "
            f"`{s['final_total_mdl_bits_mean']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Primary Pre-Registered Endpoint (`Delta_12`) & Non-Inferiority Gate",
            "",
            f"- **Primary Comparator (`Learned vs Random_Order_Budgeted`, 5-seed world-internal mean)**: "
            f"`Delta_12 = {d12_rn['delta_12_bootstrap']['mean_delta']:+.4f}` "
            f"(95% bootstrap CI `[{d12_rn['delta_12_bootstrap']['ci95_low']:+.4f}, {d12_rn['delta_12_bootstrap']['ci95_high']:+.4f}]`, "
            f"sign test `{d12_rn['delta_12_sign_test']['n_positive']}W/{d12_rn['delta_12_sign_test']['n_negative']}L/{d12_rn['delta_12_sign_test']['n_ties']}T` "
            f"`p = {d12_rn['delta_12_sign_test']['p_value_two_sided']}`, "
            f"Wilcoxon `p = {d12_rn['delta_12_wilcoxon']['p_value_two_sided']}`).",
            f"- **Quality Non-Inferiority Gate (`Q_Learned - Q_Random >= -0.05`)**: "
            f"mean delta `{d12_rn['quality_noninferiority']['novel_ood_pass_delta_bootstrap']['mean_delta']:+.4f}`, "
            f"one-sided 95% CI lower bound `{d12_rn['quality_noninferiority']['one_sided_95ci_lower_bound']:+.4f}`, "
            f"retention violations `{d12_rn['quality_noninferiority']['learned_retention_violation_worlds']}` "
            f"-> **`passed = {d12_rn['quality_noninferiority']['passed']}`**.",
            f"- **Secondary Comparator (`Learned vs Static_TrainOnly_Prior`)**: "
            f"`Delta_12 = {d12_st['delta_12_bootstrap']['mean_delta']:+.4f}` "
            f"(95% CI `[{d12_st['delta_12_bootstrap']['ci95_low']:+.4f}, {d12_st['delta_12_bootstrap']['ci95_high']:+.4f}]`, "
            f"Wilcoxon `p = {d12_st['delta_12_wilcoxon']['p_value_two_sided']}`).",
            f"- **Exhaustive Reference (`Learned vs Exhaustive_FullHegel`)**: "
            f"`Delta_12 = {d12_ex['delta_12_bootstrap']['mean_delta']:+.4f}` "
            f"(95% CI `[{d12_ex['delta_12_bootstrap']['ci95_low']:+.4f}, {d12_ex['delta_12_bootstrap']['ci95_high']:+.4f}]`, "
            f"Wilcoxon `p = {d12_ex['delta_12_wilcoxon']['p_value_two_sided']}`).",
            "",
            "## 3. Amortized Offline Training Cost (`C_amortized(n) = C_online + C_train / n`)",
            "",
            f"- **Offline Training Cost (`C_train`)**: `{amort['training_explain_obligation_calls_total']}` `explain_obligation` calls "
            f"(`{amort['training_wall_clock_ms_total']:.1f} ms` wall-clock); break-even horizon vs `Exhaustive_FullHegel` = "
            f"`{amort['breakeven_worlds_vs_exhaustive_explain_calls']}` worlds.",
            "",
            "| Horizon `n` Worlds | Learned Amortized `V` | Random Online `V` | Exhaustive Online `V` | Learned Amortized Wall (`ms`) | Exhaustive Online Wall (`ms`) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for n_key, row in amort["by_horizon"].items():
        lines.append(
            f"| `{n_key}` | `{row['learned_amortized_explain_calls_per_world']:.2f}` | "
            f"`{row['random_online_explain_calls_per_world']:.2f}` | "
            f"`{row['exhaustive_online_explain_calls_per_world']:.2f}` | "
            f"`{row['learned_amortized_wall_ms_per_world']:.2f}` | "
            f"`{row['exhaustive_online_wall_ms_per_world']:.2f}` |"
        )

    tr_c = lsc["on_recorded_train_trees"]
    un_c = lsc["on_unseen_test_worlds_unrecorded"]
    lines.extend(
        [
            "",
            "## 4. Non-Peeking Logged-Support & Transition Consistency Check (`P1-07`)",
            "",
            f"- **On Recorded Training Branching Trees**: `{tr_c['exact_cache_hits']}` verified exact transitions "
            f"(coverage `{tr_c['logged_step_coverage_rate']:.3f}`), `{tr_c['sha256_mismatches_on_hits']}` SHA mismatches, "
            f"`{tr_c['decision_state_mismatches_on_hits']}` decision-state mismatches, "
            f"`drift_status = {tr_c['drift_status']}` (`zero_drift_verified = {tr_c['zero_drift_verified']}`).",
            f"- **On Unseen Held-Out Test Worlds**: `{un_c['exact_cache_hits']}` exact hits, "
            f"`{un_c['unknown_unrecorded_branches']}` `unknown_unrecorded` truncations, "
            f"`drift_status = {un_c['drift_status']}` (`zero_drift_verified = {un_c['zero_drift_verified']}`).",
        ]
    )

    if payload.get("n24_builder_dry_run_audit") is not None:
        dry = payload["n24_builder_dry_run_audit"]
        lines.extend(
            [
                "",
                "## 5. Frozen `N = 24` Confirmation Builder Dry-Run Audit (`0` Policy Exposure)",
                "",
                f"- **Confirmation Worlds Built**: `{dry['confirmation_suite_world_count']}` (`strata = {dry['strata_counts']}`)",
                f"- **Overlap With Train/Dev**: `world_id = {dry['overlapping_world_ids_with_train_or_dev']}`, "
                f"`observation_digest = {dry['overlapping_observation_digests_with_train_or_dev']}`",
                f"- **Learned Policy Evaluated on Confirmation Worlds**: `{dry['learned_policy_evaluated_on_confirmation_worlds']}`",
            ]
        )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M12.2 Round 3 Hardened Revision Policy Evaluation Runner")
    parser.add_argument(
        "--split",
        choices=("dev", "confirmation_n24"),
        default="dev",
        help="Target evaluation split (`dev` for Round 3 development; `confirmation_n24` ONLY after freeze!).",
    )
    parser.add_argument(
        "--dry-run-n24-check",
        action="store_true",
        help="During `--split dev`, verify N=24 disjointness & 2-world Exhaustive_FullHegel solvability without running LearnedRevisionPolicy on N=24.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.output_dir is not None:
        out_dir = args.output_dir.resolve()
    elif args.split == "dev":
        out_dir = _REPO_ROOT / "docs" / "evidence" / "m12_2_round3_dev_20261130"
    else:
        out_dir = _REPO_ROOT / "docs" / "evidence" / "m12_2_frozen_confirmation_n24_20261130"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build strictly disjoint Train vs Target Split suites (`P2-03`: unique `world_id` + unique `observation_digest`)
    train_raw = [
        *build_blind_multiworld_suite(n_worlds=12, base_seed=7026),
        *build_topological_s1_to_s5_suite(base_seed=7526),
    ]
    train_worlds = [retag_world_split_id(w, "m12_train") for w in train_raw]

    dev_blind = [retag_world_split_id(w, "m12_dev") for w in build_blind_multiworld_suite(n_worlds=12, base_seed=9026)]
    dev_scaling_n4 = [
        retag_world_split_id(build_blanket_scaling_world(n_domains=4, obligations_per_domain=5, seed=9826), "m12_dev")
    ]
    dev_scaling_n8 = [
        retag_world_split_id(build_blanket_scaling_world(n_domains=8, obligations_per_domain=5, seed=9926), "m12_dev")
    ]
    all_dev_worlds = [*dev_blind, *dev_scaling_n4, *dev_scaling_n8]

    if args.split == "dev":
        primary_test_worlds = dev_blind
        all_active_test_worlds = all_dev_worlds
    else:
        primary_test_worlds = build_m12_confirmation_n24_suite(base_seed=20261224)
        all_active_test_worlds = primary_test_worlds

    train_ids = {w.world_id for w in train_worlds}
    test_ids = {w.world_id for w in all_active_test_worlds}
    overlap_world_ids = len(train_ids & test_ids)
    assert overlap_world_ids == 0, f"Train/test world_id overlap detected: {overlap_world_ids}"

    train_obs_digests = {obs.observation_digest() for w in train_worlds for obs in w.observations}
    test_obs_digests = {obs.observation_digest() for w in all_active_test_worlds for obs in w.observations}
    overlap_digests = len(train_obs_digests & test_obs_digests)
    assert overlap_digests == 0, f"Train/test observation digest overlap detected: {overlap_digests}"

    # 2. Collect M12.0–M12.1 branching trajectories on `train_worlds` ONLY & fit `LearnedRevisionPolicy`
    t_train0 = time.perf_counter()
    snapshots, traj_steps, replay_kernel = collect_policy_training_dataset(
        train_worlds=train_worlds,
        max_snapshots_per_world=24,
    )
    policy = LearnedRevisionPolicy.fit(snapshots, training_seed_tag="train_7026_7526_r3")
    train_ms = (time.perf_counter() - t_train0) * 1000.0
    assert replay_kernel.conflict_count == 0, f"Replay key conflicts detected: {replay_kernel.conflict_count}"

    train_explain_calls_total = sum(
        int(st.historical_cost.get("explain_obligation_calls", 0)) for st in traj_steps
    )

    policy_path = out_dir / "m12_learned_policy_weights.json"
    policy.save_json(policy_path)
    weights_file_bytes_sha256 = compute_file_bytes_sha256(policy_path)

    # Save reproducible training snapshot & replay provenance manifest (`R3-07c`)
    snapshots_manifest_path = out_dir / "m12_training_snapshots_manifest.json"
    snapshots_manifest = {
        "schema_version": "m12_training_snapshots_manifest_v1_r3",
        "train_world_ids": [w.world_id for w in train_worlds],
        "snapshot_count": len(snapshots),
        "recorded_trajectory_steps": len(traj_steps),
        "unique_replay_transitions": replay_kernel.recorded_transition_count(),
        "idempotent_duplicate_steps": replay_kernel.idempotent_duplicate_count,
        "replay_key_conflicts": replay_kernel.conflict_count,
        "training_explain_obligation_calls_total": train_explain_calls_total,
        "canonical_weights_sha256": policy.weights_sha256,
        "weights_file_bytes_sha256": weights_file_bytes_sha256,
        "snapshots": [
            {
                "incoming_evidence_id": s.incoming_evidence_id,
                "pre_theory_sha256": s.pre_theory_sha256,
                "pre_decision_state_digest": s.pre_decision_state_digest,
                "evidence_prefix_digest": s.evidence_prefix_digest,
                "family_outcomes": s.family_outcomes,
            }
            for s in snapshots
        ],
    }
    snapshots_manifest_path.write_text(
        json.dumps(snapshots_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 3. Non-peeking Logged-Support & Transition Consistency Check (`P1-07`)
    lsc_train = evaluate_logged_support_transition_consistency(policy, train_worlds[:6], replay_kernel)
    lsc_unseen = evaluate_logged_support_transition_consistency(policy, primary_test_worlds[:4], replay_kernel)

    # 4. Evaluate all 4 arms on Primary Held-Out Split
    primary_per_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in POLICY_ARMS}
    for w in primary_test_worlds:
        for arm in POLICY_ARMS:
            primary_per_arm[arm].append(run_policy_arm_on_world(arm, w, policy))

    secondary_suites: dict[str, Any] = {}
    if args.split == "dev":
        for label, suite_worlds in (("heldout_scaling_n4", dev_scaling_n4), ("heldout_scaling_n8", dev_scaling_n8)):
            per_arm_s = {arm: [run_policy_arm_on_world(arm, sw, policy) for sw in suite_worlds] for arm in POLICY_ARMS}
            secondary_suites[label] = {arm: summarize_suite_arm(per_arm_s[arm]) for arm in POLICY_ARMS}

    n24_dry_audit = (
        run_two_world_n24_builder_dry_run_check(train_worlds, all_dev_worlds)
        if (args.split == "dev" and args.dry_run_n24_check)
        else None
    )

    def _pair_block(base_arm: str) -> dict[str, Any]:
        lp_rows = primary_per_arm["M12_LearnedPolicy_Guided"]
        bs_rows = primary_per_arm[base_arm]
        return {
            "candidate_eval_calls": compare_paired(
                [r["candidate_eval_calls"] for r in lp_rows],
                [r["candidate_eval_calls"] for r in bs_rows],
                higher_is_better=False,
            ),
            "explain_obligation_calls": compare_paired(
                [r["explain_obligation_calls"] for r in lp_rows],
                [r["explain_obligation_calls"] for r in bs_rows],
                higher_is_better=False,
            ),
            "rejected_candidate_work_calls": compare_paired(
                [r["rejected_candidate_work_calls"] for r in lp_rows],
                [r["rejected_candidate_work_calls"] for r in bs_rows],
                higher_is_better=False,
            ),
            "wall_clock_ms": compare_paired(
                [r["wall_clock_ms"] for r in lp_rows],
                [r["wall_clock_ms"] for r in bs_rows],
                higher_is_better=False,
            ),
            "novel_ood_pass_rate": compare_paired(
                [r["novel_ood_pass_rate"] for r in lp_rows],
                [r["novel_ood_pass_rate"] for r in bs_rows],
                higher_is_better=True,
            ),
            "final_total_mdl_bits": compare_paired(
                [r["final_total_mdl_bits"] for r in lp_rows],
                [r["final_total_mdl_bits"] for r in bs_rows],
                higher_is_better=False,
            ),
        }

    primary_summary = {arm: summarize_suite_arm(primary_per_arm[arm]) for arm in POLICY_ARMS}
    amortized_cost = compute_amortized_cost_table(
        primary_summary,
        train_explain_calls_total=train_explain_calls_total,
        train_wall_ms_total=train_ms,
        n_eval_worlds=len(primary_test_worlds),
    )

    #Per-stratum arm summary when evaluating `confirmation_n24`
    per_stratum_summary: dict[str, Any] = {}
    strata_present = sorted({str(w.oracle_audit_metadata.get("stratum", "dev_default")) for w in primary_test_worlds})
    if len(strata_present) > 1:
        for st in strata_present:
            per_stratum_summary[st] = {
                arm: summarize_suite_arm([r for r in primary_per_arm[arm] if r["stratum"] == st])
                for arm in POLICY_ARMS
            }

    summary = {
        "milestone": "M12.2_Learned_Dialectical_Revision_Policy_Round3",
        "evaluation_split": args.split,
        "preregistered_protocol": {
            "primary_comparator": "Random_Order_Budgeted (5 frozen seeds averaged inside each world)",
            "frozen_random_seeds": list(FROZEN_RANDOM_SEEDS),
            "guided_family_budget": GUIDED_FAMILY_BUDGET,
            "max_candidate_evals_per_step": MAX_CANDIDATE_EVALS_PER_STEP,
            "primary_endpoint_formula": "Delta_12 = mean_i((V_i_Random - V_i_Learned) / max(1, V_i_Random))",
            "quality_noninferiority_margin": -QUALITY_NONINFERIORITY_MARGIN,
            "confirmation_n24_base_seed": 20261224,
        },
        "disjointness_audit": {
            "train_world_count": len(train_worlds),
            "test_world_count": len(all_active_test_worlds),
            "overlapping_world_ids": overlap_world_ids,
            "train_unique_observation_digests": len(train_obs_digests),
            "test_unique_observation_digests": len(test_obs_digests),
            "overlapping_observation_digests": overlap_digests,
        },
        "training_summary": {
            "total_decision_snapshots": len(snapshots),
            "recorded_trajectory_steps": len(traj_steps),
            "recorded_replay_transitions": replay_kernel.recorded_transition_count(),
            "idempotent_duplicate_steps": replay_kernel.idempotent_duplicate_count,
            "replay_key_conflicts": replay_kernel.conflict_count,
            "training_explain_obligation_calls_total": train_explain_calls_total,
            "training_wall_clock_ms": round(train_ms, 2),
            "canonical_weights_sha256": policy.weights_sha256,
            "weights_file_bytes_sha256": weights_file_bytes_sha256,
            "train_only_static_order": list(policy.train_only_static_order),
            "empirical_pass_prior": policy.empirical_pass_prior,
            "empirical_utility_over_cost_prior": policy.empirical_utility_over_cost_prior,
        },
        "logged_support_and_transition_consistency": {
            "on_recorded_train_trees": lsc_train,
            "on_unseen_test_worlds_unrecorded": lsc_unseen,
        },
        "primary_suite_summary": primary_summary,
        "primary_suite_by_stratum": per_stratum_summary,
        "primary_endpoint_delta_12": {
            "vs_Random_Order_Budgeted_5seed": compute_delta_12_endpoint(
                primary_per_arm["M12_LearnedPolicy_Guided"],
                primary_per_arm["Random_Order_Budgeted"],
                comparator_name="Random_Order_Budgeted",
            ),
            "vs_Static_TrainOnly_Prior": compute_delta_12_endpoint(
                primary_per_arm["M12_LearnedPolicy_Guided"],
                primary_per_arm["Static_TrainOnly_Prior"],
                comparator_name="Static_TrainOnly_Prior",
            ),
            "vs_Exhaustive_FullHegel": compute_delta_12_endpoint(
                primary_per_arm["M12_LearnedPolicy_Guided"],
                primary_per_arm["Exhaustive_FullHegel"],
                comparator_name="Exhaustive_FullHegel",
            ),
        },
        "paired_metric_comparisons": {
            "M12_LearnedPolicy_vs_Random_Order_Budgeted": _pair_block("Random_Order_Budgeted"),
            "M12_LearnedPolicy_vs_Static_TrainOnly_Prior": _pair_block("Static_TrainOnly_Prior"),
            "M12_LearnedPolicy_vs_Exhaustive_FullHegel": _pair_block("Exhaustive_FullHegel"),
        },
        "amortized_cost_accounting": amortized_cost,
        "secondary_suites_summary": secondary_suites,
        "n24_builder_dry_run_audit": n24_dry_audit,
        "primary_suite_per_world": primary_per_arm,
    }

    summary_path = out_dir / "m12_revision_policy_eval_summary.json"
    report_path = out_dir / "m12_revision_policy_eval_report.md"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(_render_markdown_report(summary), encoding="utf-8")

    sha_lines: list[str] = []
    for fpath in sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt"):
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        sha_lines.append(f"{digest}  {fpath.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "evaluation_split": args.split,
                "canonical_weights_sha256": policy.weights_sha256,
                "weights_file_bytes_sha256": weights_file_bytes_sha256,
                "replay_key_conflicts": replay_kernel.conflict_count,
                "overlapping_world_ids": overlap_world_ids,
                "overlapping_observation_digests": overlap_digests,
                "delta_12_vs_random_5seed": summary["primary_endpoint_delta_12"]["vs_Random_Order_Budgeted_5seed"][
                    "delta_12_bootstrap"
                ],
                "quality_noninferiority": summary["primary_endpoint_delta_12"]["vs_Random_Order_Budgeted_5seed"][
                    "quality_noninferiority"
                ],
                "primary_suite_summary": primary_summary,
                "n24_builder_dry_run_audit": n24_dry_audit,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
