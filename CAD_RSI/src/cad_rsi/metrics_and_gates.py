"""Four Guarantee Accounts & Four Hard Kill-Gate Evaluators (CAD-RSI v1.0).

Implements:
- `predict_hypothesis`: piecewise scope-aware prediction for FittedHypothesis.
- `evaluate_run_metrics`: computes all 4 separate guarantee accounts
  (Retention, Discovery, Certification, Recovery) and diagnostic/dialectical
  metrics without collapsing them into a single blended score.
- `holm_bonferroni`: step-down multiplicity correction.
- `paired_bootstrap_ci`: deterministic paired bootstrap 95% CI & two-sided
  paired sign-flip / bootstrap p-value.
- `evaluate_kill_gates`: evaluates KG1..KG4 + GLOBAL_INTEGRITY_GATE honestly,
  returning explicit "GO", "REGIME_CONDITIONAL", or "KILL" verdicts.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from cad_rsi.types import (
    AccountMetrics,
    ArmName,
    FittedHypothesis,
    GateMode,
    PriorContract,
    PriorQuality,
    RunResult,
    ValidityState,
)


def predict_hypothesis(
    world: Any,
    hyp: FittedHypothesis,
    X: np.ndarray,
    scope_ids: list[str] | tuple[str, ...],
) -> np.ndarray:
    """Evaluate a (possibly scope-partitioned) FittedHypothesis on (X, scope_ids)."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = X_arr.shape[0]
    preds = np.empty(n, dtype=np.float64)
    if n == 0:
        return preds

    scope_arr = list(scope_ids)
    unique_scopes = sorted(set(scope_arr))
    for sid in unique_scopes:
        idx = [i for i, s in enumerate(scope_arr) if s == sid]
        mech_id = hyp.scope_mechanisms.get(sid, hyp.mech_id)
        params = hyp.scope_params.get(sid, hyp.params)
        preds[idx] = world.eval_mechanism(mech_id, params, X_arr[idx])
    return preds


def _safe_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    diff = y_true - y_pred
    val = float(np.mean(diff ** 2))
    return val if math.isfinite(val) else 1e9


def evaluate_run_metrics(
    world: Any,
    hyp: FittedHypothesis,
    candidate_pool: list[FittedHypothesis],
    z_posteriors: dict[str, dict[str, float]],
    tracker_states: dict[str, dict[str, ValidityState]],
    priors: list[PriorContract],
    prior_quality: PriorQuality,
    gate_mode: GateMode,
    budget: dict[str, Any],
    ig_totals: dict[str, float],
    counterfactual_adapted_flag: bool,
    provenance_violations: int = 0,
    is_certified: bool = True,
    discovery_nmse_threshold: float = 0.05,
    heldout_n_per_scope: int = 80,
) -> AccountMetrics:
    """Compute all 4 separate guarantee accounts and diagnostic metrics."""
    X_hold, scope_ids_hold = world.heldout_grid(n_per_scope=heldout_n_per_scope, seed=12345)
    y_true = np.asarray(
        world.eval_ground_truth(X_hold, scope_ids_hold, prior_quality, gate_mode),
        dtype=np.float64,
    )
    _, _, true_valid_scopes_base = world.ground_truth_spec(prior_quality, gate_mode)
    true_valid_set = set(true_valid_scopes_base)

    y_pred = predict_hypothesis(world, hyp, X_hold, scope_ids_hold)
    mse_all = _safe_mse(y_true, y_pred)
    y_var_all = max(float(np.var(y_true)), 1e-6)
    nmse_all = mse_all / y_var_all

    # Split held-out MSE into Omega_in (originally valid scopes) vs Omega_out
    in_idx = [i for i, sid in enumerate(scope_ids_hold) if sid in true_valid_set]
    out_idx = [i for i, sid in enumerate(scope_ids_hold) if sid not in true_valid_set]

    if in_idx:
        mse_in = _safe_mse(y_true[in_idx], y_pred[in_idx])
        y_var_in = max(float(np.var(y_true[in_idx])), 1e-6)
        hist_preservation = max(0.0, min(1.0, 1.0 - mse_in / y_var_in))
    else:
        mse_in = float("nan")
        hist_preservation = float("nan")

    if out_idx:
        mse_out = _safe_mse(y_true[out_idx], y_pred[out_idx])
    else:
        mse_out = float("nan")

    # 1. Discovery Account
    discovery_validated = 1.0 if nmse_all <= discovery_nmse_threshold else 0.0
    total_exp_cost = max(float(budget.get("total_exp_cost", 1.0)), 1.0)
    discovery_per_unit_cost = discovery_validated / total_exp_cost

    # 2. Retention Account: did the final retained candidate pool keep an epsilon-good theory?
    retained_good = discovery_validated >= 0.5
    if not retained_good:
        for cand in candidate_pool:
            cand_pred = predict_hypothesis(world, cand, X_hold, scope_ids_hold)
            cand_nmse = _safe_mse(y_true, cand_pred) / y_var_all
            if cand_nmse <= discovery_nmse_threshold:
                retained_good = True
                break
    retention_good_theory = 1.0 if retained_good else 0.0

    # 3. Certification Account: false accept rate (certified output fails ground truth)
    certification_false_accept_rate = (
        1.0 if (is_certified and discovery_validated < 0.5) else 0.0
    )

    # 4. Recovery Account: validated discovery specifically under bad/outdated/out-of-scope priors
    bad_prior_qualities = {
        PriorQuality.WRONG_PLAUSIBLE,
        PriorQuality.OUTDATED,
        PriorQuality.CORRECT_OUT_OF_SCOPE,
    }
    if prior_quality in bad_prior_qualities:
        recovery_under_bad_prior = discovery_validated
    else:
        recovery_under_bad_prior = float("nan")

    # 5. Scoped Prior Rejection Recall, Adoption Precision, Scope ID Accuracy
    n_true_invalid = 0
    n_true_invalid_rejected = 0
    n_retained = 0
    n_retained_true_valid = 0
    n_total_pairs = 0
    n_correct_pairs = 0
    n_true_valid_total = 0

    for prior in priors:
        pid = prior.prior_id
        valid_scopes_p = set(prior.true_valid_scopes)
        for sid in prior.claimed_scopes:
            n_total_pairs += 1
            is_true_valid = sid in valid_scopes_p
            if is_true_valid:
                n_true_valid_total += 1
            else:
                n_true_invalid += 1

            st = tracker_states.get(pid, {}).get(sid, ValidityState.UNKNOWN)
            post = float(z_posteriors.get(pid, {}).get(sid, 0.5))
            if st == ValidityState.INAPPLICABLE:
                arm_retained = False
            elif st == ValidityState.APPLICABLE:
                arm_retained = True
            else:
                arm_retained = post >= 0.5

            if not is_true_valid and not arm_retained:
                n_true_invalid_rejected += 1
            if arm_retained:
                n_retained += 1
                if is_true_valid:
                    n_retained_true_valid += 1
            if arm_retained == is_true_valid:
                n_correct_pairs += 1

    if n_true_invalid > 0:
        prior_rejection_recall = n_true_invalid_rejected / float(n_true_invalid)
    else:
        prior_rejection_recall = float("nan")

    if n_retained > 0:
        prior_adoption_precision = n_retained_true_valid / float(n_retained)
    else:
        prior_adoption_precision = 1.0 if n_true_valid_total == 0 else 0.0

    scope_id_accuracy = (
        n_correct_pairs / float(n_total_pairs) if n_total_pairs > 0 else float("nan")
    )

    # 6. Counterfactual adaptation metric (Gate B only)
    if gate_mode == GateMode.GATE_B_COUNTERFACTUAL_HISTORY:
        counterfactual_adapted = (
            1.0 if (counterfactual_adapted_flag and discovery_validated >= 0.5) else 0.0
        )
    else:
        counterfactual_adapted = float("nan")

    return AccountMetrics(
        retention_good_theory=float(retention_good_theory),
        discovery_validated=float(discovery_validated),
        discovery_per_unit_cost=float(discovery_per_unit_cost),
        certification_false_accept_rate=float(certification_false_accept_rate),
        recovery_under_bad_prior=float(recovery_under_bad_prior),
        prior_rejection_recall=float(prior_rejection_recall),
        prior_adoption_precision=float(prior_adoption_precision),
        scope_id_accuracy=float(scope_id_accuracy),
        historical_preservation=float(hist_preservation),
        active_info_gain_total=float(ig_totals.get("ig_total", 0.0)),
        active_info_gain_M=float(ig_totals.get("ig_M", 0.0)),
        active_info_gain_z=float(ig_totals.get("ig_z", 0.0)),
        heldout_mse_all=float(mse_all),
        heldout_mse_in_scope=float(mse_in),
        heldout_mse_out_scope=float(mse_out),
        counterfactual_adapted=float(counterfactual_adapted),
        provenance_violations=int(provenance_violations),
    )


# ---------------------------------------------------------------------------
# Statistical Helpers: Paired Bootstrap CI & Holm-Bonferroni Correction
# ---------------------------------------------------------------------------


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: (1.0 if math.isnan(kv[1]) else kv[1]))
    adjusted = [float("nan")] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        if math.isnan(p_val):
            adjusted[orig_idx] = float("nan")
            continue
        adj = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def paired_bootstrap_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired mean difference (A - B), relative gain, 95% bootstrap CI,
    and two-sided paired sign-flip permutation p-value.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n = int(a.size)

    if n == 0:
        return {
            "n_pairs": 0,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "mean_diff": float("nan"),
            "rel_gain": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": 1.0,
        }

    diffs = a - b
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diffs))
    rel_gain = mean_diff / max(abs(mean_b), 1e-9) if abs(mean_b) > 1e-12 else (
        float("inf") if mean_diff > 0 else (float("-inf") if mean_diff < 0 else 0.0)
    )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    # Paired sign-flip randomization test (exact finite-sample validity, two-sided)
    if np.allclose(diffs, 0.0):
        p_val = 1.0
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_bootstrap, n))
        perm_means = np.mean(signs * diffs[None, :], axis=1)
        p_val = float((1 + np.sum(np.abs(perm_means) >= abs(mean_diff) - 1e-12)) / (n_bootstrap + 1))

    return {
        "n_pairs": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff": round(mean_diff, 6),
        "rel_gain": round(rel_gain, 6) if math.isfinite(rel_gain) else None,
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "p_value": round(p_val, 6),
    }


def _finite_mean(values: list[float]) -> float:
    arr = np.array([v for v in values if math.isfinite(v)], dtype=np.float64)
    return float(np.mean(arr)) if arr.size > 0 else float("nan")


def _cell_key(r: RunResult) -> tuple[Any, ...]:
    return (r.seed, r.world_id, r.gate_mode.value, r.prior_quality.value, r.info_condition)


# ---------------------------------------------------------------------------
# Kill-Gate Evaluator (KG1..KG4 + Global Integrity Gate)
# ---------------------------------------------------------------------------


def evaluate_kill_gates(
    results: list[RunResult],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate all 4 hard quantitative Kill Gates + Global Integrity Gate.

    Returns explicit verdicts ("GO", "REGIME_CONDITIONAL", or "KILL") alongside
    paired bootstrap 95% CIs, Holm-Bonferroni adjusted p-values, arm summary
    table, and phase-regime breakdown.
    """
    if not results:
        return {
            "overall_verdict": "KILL",
            "reason": "No RunResult records provided.",
            "gates": {},
            "arm_summary": {},
            "regime_breakdown": {},
        }

    # Index results by cell and arm
    by_cell: dict[tuple[Any, ...], dict[ArmName, RunResult]] = defaultdict(dict)
    by_arm: dict[ArmName, list[RunResult]] = defaultdict(list)
    for r in results:
        by_cell[_cell_key(r)][r.arm] = r
        by_arm[r.arm].append(r)

    # ------------------------------------------------------------------
    # 0. GLOBAL INTEGRITY GATE
    # ------------------------------------------------------------------
    integrity_errors: list[str] = []
    total_prov_violations = sum(int(r.metrics.provenance_violations) for r in results)
    if total_prov_violations > 0:
        integrity_errors.append(f"Non-zero provenance_violations={total_prov_violations}")

    for r in results:
        b = r.budget
        if b["used_obs"] > b["max_obs_budget"]:
            integrity_errors.append(f"Obs budget exceeded on {r.arm.value} seed={r.seed}")
        if b["used_evals"] > b["max_candidate_evals"]:
            integrity_errors.append(f"Eval budget exceeded on {r.arm.value} seed={r.seed}")
        if b["used_verifications"] > b["max_verification_calls"]:
            integrity_errors.append(f"Verification budget exceeded on {r.arm.value} seed={r.seed}")
        if r.arm in (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY):
            if b.get("b0_reserved_obs", 0) <= 0:
                integrity_errors.append(f"B0 isolation disabled on {r.arm.value} seed={r.seed}")
            if b.get("b0_used_obs", 0) > b.get("b0_reserved_obs", 0):
                integrity_errors.append(f"B0 obs exceeded reserved cap on {r.arm.value}")
            if b.get("b0_used_evals", 0) > b.get("b0_reserved_evals", 0):
                integrity_errors.append(f"B0 evals exceeded reserved cap on {r.arm.value}")

    # Check identical total budget caps across arms within every cell
    for key, arm_map in by_cell.items():
        caps = {
            (
                rr.budget["max_obs_budget"],
                rr.budget["max_candidate_evals"],
                rr.budget["max_verification_calls"],
            )
            for rr in arm_map.values()
        }
        if len(caps) > 1:
            integrity_errors.append(f"Unequal budget caps in cell {key}: {caps}")

    integrity_passed = len(integrity_errors) == 0
    global_integrity_gate = {
        "status": "PASS" if integrity_passed else "FAIL",
        "total_runs": len(results),
        "total_provenance_violations": total_prov_violations,
        "errors": integrity_errors[:20],
    }

    # ------------------------------------------------------------------
    # Arm Summary Table (4 Separate Guarantee Accounts!)
    # ------------------------------------------------------------------
    arm_summary: dict[str, dict[str, Any]] = {}
    for arm in ArmName:
        recs = by_arm.get(arm, [])
        if not recs:
            continue
        arm_summary[arm.value] = {
            "n_runs": len(recs),
            "retention_good_theory": round(_finite_mean([r.metrics.retention_good_theory for r in recs]), 4),
            "discovery_validated": round(_finite_mean([r.metrics.discovery_validated for r in recs]), 4),
            "discovery_per_unit_cost": round(_finite_mean([r.metrics.discovery_per_unit_cost for r in recs]), 5),
            "certification_false_accept_rate": round(
                _finite_mean([r.metrics.certification_false_accept_rate for r in recs]), 4
            ),
            "recovery_under_bad_prior": round(_finite_mean([r.metrics.recovery_under_bad_prior for r in recs]), 4),
            "prior_rejection_recall": round(_finite_mean([r.metrics.prior_rejection_recall for r in recs]), 4),
            "prior_adoption_precision": round(_finite_mean([r.metrics.prior_adoption_precision for r in recs]), 4),
            "scope_id_accuracy": round(_finite_mean([r.metrics.scope_id_accuracy for r in recs]), 4),
            "historical_preservation": round(_finite_mean([r.metrics.historical_preservation for r in recs]), 4),
            "counterfactual_adapted": round(_finite_mean([r.metrics.counterfactual_adapted for r in recs]), 4),
            "heldout_mse_all": round(_finite_mean([r.metrics.heldout_mse_all for r in recs]), 5),
            "avg_used_obs": round(_finite_mean([float(r.budget["used_obs"]) for r in recs]), 2),
            "avg_used_evals": round(_finite_mean([float(r.budget["used_evals"]) for r in recs]), 2),
        }

    # ------------------------------------------------------------------
    # 1. KG1: Bidirectional F vs Best Single-Sided Baseline max(A..E)
    # ------------------------------------------------------------------
    single_arms = (
        ArmName.A_PURE_DATA,
        ArmName.B_FORMULA_RAG,
        ArmName.C_STATIC_CONSTRAINTS,
        ArmName.D_EXPERT_GRAMMAR,
        ArmName.E_EXPERT_TRAJECTORY,
    )
    # Identify globally best single-sided baseline on discovery_per_unit_cost
    best_single_arm = None
    best_single_score = -1.0
    for sa in single_arms:
        if sa in by_arm:
            sc = _finite_mean([r.metrics.discovery_per_unit_cost for r in by_arm[sa]])
            if math.isfinite(sc) and sc > best_single_score:
                best_single_score = sc
                best_single_arm = sa

    f_cost_vals, bs_cost_vals = [], []
    f_disc_vals, bs_disc_vals = [], []
    if best_single_arm is not None:
        for arm_map in by_cell.values():
            if ArmName.F_FULL_BIDIRECTIONAL in arm_map and best_single_arm in arm_map:
                f_cost_vals.append(arm_map[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_per_unit_cost)
                bs_cost_vals.append(arm_map[best_single_arm].metrics.discovery_per_unit_cost)
                f_disc_vals.append(arm_map[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_validated)
                bs_disc_vals.append(arm_map[best_single_arm].metrics.discovery_validated)

    kg1_global_cost = paired_bootstrap_stats(
        np.array(f_cost_vals), np.array(bs_cost_vals), n_bootstrap=n_bootstrap, seed=seed + 1
    )
    kg1_global_disc = paired_bootstrap_stats(
        np.array(f_disc_vals), np.array(bs_disc_vals), n_bootstrap=n_bootstrap, seed=seed + 2
    )

    # Regime breakdown by (info_condition, prior_quality)
    regime_cells: dict[str, list[dict[ArmName, RunResult]]] = defaultdict(list)
    for (_, _, _, pq, cond), arm_map in by_cell.items():
        regime_cells[f"{cond}|{pq}"].append(arm_map)

    regime_breakdown: dict[str, Any] = {}
    winning_regimes: list[str] = []
    for reg_name, maps in sorted(regime_cells.items()):
        # Best single-sided arm specifically in this regime
        reg_best_arm = None
        reg_best_val = -1.0
        for sa in single_arms:
            vals = [m[sa].metrics.discovery_per_unit_cost for m in maps if sa in m]
            if vals:
                mv = float(np.mean(vals))
                if mv > reg_best_val:
                    reg_best_val = mv
                    reg_best_arm = sa
        if reg_best_arm is None:
            continue
        fa = [
            m[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_per_unit_cost
            for m in maps
            if ArmName.F_FULL_BIDIRECTIONAL in m and reg_best_arm in m
        ]
        ba = [
            m[reg_best_arm].metrics.discovery_per_unit_cost
            for m in maps
            if ArmName.F_FULL_BIDIRECTIONAL in m and reg_best_arm in m
        ]
        st = paired_bootstrap_stats(np.array(fa), np.array(ba), n_bootstrap=n_bootstrap, seed=seed + 10)
        rel_g = st["rel_gain"] if st["rel_gain"] is not None else 0.0
        is_win = (
            st["n_pairs"] > 0
            and math.isfinite(st["ci_low"])
            and st["ci_low"] > 0.0
            and rel_g >= 0.10
        )
        if is_win:
            winning_regimes.append(reg_name)
        regime_breakdown[reg_name] = {
            "best_single_arm": reg_best_arm.value,
            "stats_cost_adjusted": st,
            "meets_10pct_ci_gt_0": is_win,
        }

    global_rel_gain = kg1_global_cost["rel_gain"] if kg1_global_cost["rel_gain"] is not None else 0.0
    kg1_global_pass = (
        kg1_global_cost["n_pairs"] > 0
        and math.isfinite(kg1_global_cost["ci_low"])
        and kg1_global_cost["ci_low"] > 0.0
        and global_rel_gain >= 0.10
    )
    if kg1_global_pass:
        kg1_status = "GO"
    elif len(winning_regimes) >= 1:
        kg1_status = "REGIME_CONDITIONAL"
    else:
        kg1_status = "KILL"

    # ------------------------------------------------------------------
    # 2. KG2: Bad-Prior Rejection & Recovery (F vs C_STATIC_CONSTRAINTS)
    # ------------------------------------------------------------------
    bad_pqs = {
        PriorQuality.WRONG_PLAUSIBLE.value,
        PriorQuality.OUTDATED.value,
        PriorQuality.CORRECT_OUT_OF_SCOPE.value,
    }
    f_rej, c_rej = [], []
    f_rec, c_rec = [], []
    f_ret_bad = []
    for (_, _, _, pq, _), arm_map in by_cell.items():
        if pq not in bad_pqs:
            continue
        if ArmName.F_FULL_BIDIRECTIONAL in arm_map and ArmName.C_STATIC_CONSTRAINTS in arm_map:
            rf = arm_map[ArmName.F_FULL_BIDIRECTIONAL]
            rc = arm_map[ArmName.C_STATIC_CONSTRAINTS]
            f_rej.append(rf.metrics.prior_rejection_recall)
            c_rej.append(rc.metrics.prior_rejection_recall)
            f_rec.append(rf.metrics.recovery_under_bad_prior)
            c_rec.append(rc.metrics.recovery_under_bad_prior)
            f_ret_bad.append(rf.metrics.retention_good_theory)

    kg2_rej_stats = paired_bootstrap_stats(
        np.array(f_rej), np.array(c_rej), n_bootstrap=n_bootstrap, seed=seed + 20
    )
    kg2_rec_stats = paired_bootstrap_stats(
        np.array(f_rec), np.array(c_rec), n_bootstrap=n_bootstrap, seed=seed + 21
    )
    f_mean_ret_bad = _finite_mean(f_ret_bad)
    kg2_pass = (
        kg2_rej_stats["n_pairs"] > 0
        and math.isfinite(kg2_rej_stats["ci_low"])
        and kg2_rej_stats["ci_low"] > 0.0
        and math.isfinite(kg2_rec_stats["mean_diff"])
        and kg2_rec_stats["mean_diff"] > 0.0
        and math.isfinite(f_mean_ret_bad)
        and f_mean_ret_bad >= 0.5
    )
    kg2_status = "GO" if kg2_pass else "KILL"

    # ------------------------------------------------------------------
    # 3. KG3: Anti-Memorization Grammar on Gate A & Gate C (D vs B and D vs A)
    # ------------------------------------------------------------------
    d_vs_b_a_d, d_vs_b_a_b = [], []
    d_vs_a_ac_d, d_vs_a_ac_a = [], []
    for (_, _, gm, _, _), arm_map in by_cell.items():
        if gm == GateMode.GATE_A_FORMULA_STRIPPED.value:
            if ArmName.D_EXPERT_GRAMMAR in arm_map and ArmName.B_FORMULA_RAG in arm_map:
                d_vs_b_a_d.append(arm_map[ArmName.D_EXPERT_GRAMMAR].metrics.discovery_per_unit_cost)
                d_vs_b_a_b.append(arm_map[ArmName.B_FORMULA_RAG].metrics.discovery_per_unit_cost)
        if gm in (GateMode.GATE_A_FORMULA_STRIPPED.value, GateMode.GATE_C_UNSEEN_COMPOSITION.value):
            if ArmName.D_EXPERT_GRAMMAR in arm_map and ArmName.A_PURE_DATA in arm_map:
                d_vs_a_ac_d.append(arm_map[ArmName.D_EXPERT_GRAMMAR].metrics.discovery_per_unit_cost)
                d_vs_a_ac_a.append(arm_map[ArmName.A_PURE_DATA].metrics.discovery_per_unit_cost)

    kg3_d_vs_b = paired_bootstrap_stats(
        np.array(d_vs_b_a_d), np.array(d_vs_b_a_b), n_bootstrap=n_bootstrap, seed=seed + 30
    )
    kg3_d_vs_a = paired_bootstrap_stats(
        np.array(d_vs_a_ac_d), np.array(d_vs_a_ac_a), n_bootstrap=n_bootstrap, seed=seed + 31
    )
    kg3_pass = (
        kg3_d_vs_b["n_pairs"] > 0
        and math.isfinite(kg3_d_vs_b["mean_diff"])
        and kg3_d_vs_b["mean_diff"] > 0.0
        and kg3_d_vs_a["n_pairs"] > 0
        and math.isfinite(kg3_d_vs_a["mean_diff"])
        and kg3_d_vs_a["mean_diff"] >= 0.0
    )
    kg3_status = "GO" if kg3_pass else ("REGIME_CONDITIONAL" if (kg3_d_vs_b["n_pairs"] > 0 and kg3_d_vs_b["mean_diff"] > 0) else "KILL")

    # ------------------------------------------------------------------
    # 4. KG4: Counterfactual Trajectory Adaptation on Gate B
    #         (F vs E on counterfactual_adapted, F vs F_MINUS_TRAJECTORY)
    # ------------------------------------------------------------------
    f_cf_e_f, f_cf_e_e = [], []
    f_cf_fm_f, f_cf_fm_fm = [], []
    f_prec_b, fm_prec_b = [], []
    for (_, _, gm, _, _), arm_map in by_cell.items():
        if gm != GateMode.GATE_B_COUNTERFACTUAL_HISTORY.value:
            continue
        if ArmName.F_FULL_BIDIRECTIONAL in arm_map and ArmName.E_EXPERT_TRAJECTORY in arm_map:
            f_cf_e_f.append(arm_map[ArmName.F_FULL_BIDIRECTIONAL].metrics.counterfactual_adapted)
            f_cf_e_e.append(arm_map[ArmName.E_EXPERT_TRAJECTORY].metrics.counterfactual_adapted)
        if ArmName.F_FULL_BIDIRECTIONAL in arm_map and ArmName.F_MINUS_TRAJECTORY in arm_map:
            rf = arm_map[ArmName.F_FULL_BIDIRECTIONAL]
            rfm = arm_map[ArmName.F_MINUS_TRAJECTORY]
            f_cf_fm_f.append(rf.metrics.discovery_per_unit_cost)
            f_cf_fm_fm.append(rfm.metrics.discovery_per_unit_cost)
            f_prec_b.append(rf.metrics.prior_adoption_precision)
            fm_prec_b.append(rfm.metrics.prior_adoption_precision)

    kg4_f_vs_e = paired_bootstrap_stats(
        np.array(f_cf_e_f), np.array(f_cf_e_e), n_bootstrap=n_bootstrap, seed=seed + 40
    )
    kg4_f_vs_fm = paired_bootstrap_stats(
        np.array(f_cf_fm_f), np.array(f_cf_fm_fm), n_bootstrap=n_bootstrap, seed=seed + 41
    )
    kg4_prec_diff = paired_bootstrap_stats(
        np.array(f_prec_b), np.array(fm_prec_b), n_bootstrap=n_bootstrap, seed=seed + 42
    )

    kg4_beats_e = (
        kg4_f_vs_e["n_pairs"] > 0
        and math.isfinite(kg4_f_vs_e["mean_diff"])
        and kg4_f_vs_e["mean_diff"] > 0.0
    )
    kg4_beats_fm = (
        kg4_f_vs_fm["n_pairs"] > 0
        and math.isfinite(kg4_f_vs_fm["mean_diff"])
        and kg4_f_vs_fm["mean_diff"] >= 0.0
        and (not math.isfinite(kg4_prec_diff["mean_diff"]) or kg4_prec_diff["mean_diff"] >= -0.05)
    )
    if kg4_beats_e and kg4_beats_fm:
        kg4_status = "GO"
    elif kg4_beats_e:
        kg4_status = "REGIME_CONDITIONAL"
    else:
        kg4_status = "KILL"

    # ------------------------------------------------------------------
    # Apply Holm-Bonferroni correction across the 4 primary Kill-Gate tests
    # ------------------------------------------------------------------
    raw_ps = [
        float(kg1_global_cost["p_value"]),
        float(kg2_rej_stats["p_value"]),
        float(kg3_d_vs_b["p_value"]),
        float(kg4_f_vs_e["p_value"]),
    ]
    holm_ps = holm_bonferroni(raw_ps)

    gates = {
        "GLOBAL_INTEGRITY_GATE": global_integrity_gate,
        "KG1_bidirectional_vs_best_single": {
            "status": kg1_status,
            "best_single_arm": best_single_arm.value if best_single_arm else None,
            "cost_adjusted_stats": kg1_global_cost,
            "discovery_stats": kg1_global_disc,
            "p_raw": raw_ps[0],
            "p_holm": round(holm_ps[0], 6),
            "winning_regimes": winning_regimes,
        },
        "KG2_bad_prior_rejection_and_recovery": {
            "status": kg2_status,
            "rejection_recall_F_vs_C": kg2_rej_stats,
            "recovery_F_vs_C": kg2_rec_stats,
            "F_retention_under_bad_prior": round(f_mean_ret_bad, 4) if math.isfinite(f_mean_ret_bad) else None,
            "p_raw": raw_ps[1],
            "p_holm": round(holm_ps[1], 6),
        },
        "KG3_anti_memorization_grammar_gate_ac": {
            "status": kg3_status,
            "D_vs_B_gate_a": kg3_d_vs_b,
            "D_vs_A_gate_ac": kg3_d_vs_a,
            "p_raw": raw_ps[2],
            "p_holm": round(holm_ps[2], 6),
        },
        "KG4_counterfactual_trajectory_gate_b": {
            "status": kg4_status,
            "F_vs_E_counterfactual_adapted": kg4_f_vs_e,
            "F_vs_F_minus_traj_cost_adjusted": kg4_f_vs_fm,
            "F_vs_F_minus_traj_precision": kg4_prec_diff,
            "p_raw": raw_ps[3],
            "p_holm": round(holm_ps[3], 6),
        },
    }

    # Overall honest Go / Regime-Conditional / Kill synthesis
    if not integrity_passed:
        overall_verdict = "KILL"
    elif kg1_status == "GO" and kg2_status == "GO" and kg3_status != "KILL" and kg4_status != "KILL":
        overall_verdict = "GO"
    elif kg2_status == "GO" and (kg1_status in ("GO", "REGIME_CONDITIONAL") or kg3_status == "GO"):
        overall_verdict = "REGIME_CONDITIONAL"
    else:
        overall_verdict = "KILL"

    return {
        "overall_verdict": overall_verdict,
        "gates": gates,
        "arm_summary": arm_summary,
        "regime_breakdown": regime_breakdown,
    }
