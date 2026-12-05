"""Four Guarantee Accounts & Strict Charter Kill-Gate Evaluators (CAD-RSI v1.1).

Hardened against all Codex Tier-1 audit findings:
- [P0-4] Reads ground-truth prior validity strictly from evaluator-only
  `build_prior_ground_truth` (NEVER from learner-facing `PriorContract`).
- [P0-5] Unified evaluator-side Gate B `counterfactual_adapted` scoring on
  changed counterfactual tiles only (NO arm-authored adaptation flags!),
  comparing final scoped hypothesis against frozen textbook comparator
  `world.get_textbook_revision_mech(...)` on held-out ground truth.
- [P0-6] Evaluates Gate C primitive-set F1 recovery & target-tile held-out MSE
  on unseen 3-primitive target tiles.
- [P0-8] Keeps `ValidityState.UNKNOWN` strictly separate from `INAPPLICABLE`
  and `APPLICABLE` in `prior_rejection_recall`, `prior_adoption_precision`,
  and `scope_id_accuracy`.
- [P0-11 & P1-1] Validates unique complete cells (raises ValueError on
  duplicates), includes `q_id_level` explicitly in pairing keys, uses exact
  2^n sign-flip enumeration for n <= 12 (Monte Carlo for n > 12), applies
  Holm-Bonferroni BEFORE gate status classification, and issues Overall `GO`
  ONLY when Global Integrity `PASS` AND all 4 Kill Gates == `GO` (emitting
  `INCOMPLETE_SMOKE` whenever required regimes/priors/gates are absent).
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any

import numpy as np

from cad_rsi.priors_and_experts import build_prior_ground_truth
from cad_rsi.types import (
    AccountMetrics,
    ArmName,
    FittedHypothesis,
    GateMode,
    PriorContract,
    PriorGroundTruth,
    PriorQuality,
    RunResult,
    ValidityState,
)
from cad_rsi.worlds import Microworld, get_world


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
    for sid in sorted(set(scope_arr)):
        idx = [i for i, s in enumerate(scope_arr) if s == sid]
        mech_id = hyp.scope_mechanisms.get(sid, hyp.mech_id)
        params = hyp.scope_params.get(sid, hyp.params)
        preds[idx] = world.eval_mechanism(mech_id, params, X_arr[idx])
    return preds


def _safe_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    diff = y_true - y_pred
    val = float(np.mean(diff**2))
    return val if math.isfinite(val) else 1e9


def _primitive_f1(pred_prims: set[str], true_prims: set[str]) -> float:
    if not pred_prims and not true_prims:
        return 1.0
    if not pred_prims or not true_prims:
        return 0.0
    inter = len(pred_prims.intersection(true_prims))
    if inter == 0:
        return 0.0
    prec = inter / float(len(pred_prims))
    rec = inter / float(len(true_prims))
    return 2.0 * prec * rec / (prec + rec)


def _fit_textbook_comparator(
    evaluator: Microworld,
    tb_mech_id: str,
    scope_id: str,
    prior_quality: PriorQuality,
    rng: np.random.Generator,
) -> tuple[float, ...]:
    """Fit the textbook mechanism on a separate deterministic counterfactual sample."""
    X_train = evaluator.sample_points_in_scope(scope_id, 80, rng)
    y_train = evaluator.eval_ground_truth(
        X_train, [scope_id] * len(X_train), prior_quality, GateMode.GATE_B_COUNTERFACTUAL_HISTORY
    )
    params, _, _ = evaluator.fit_mechanism(tb_mech_id, X_train, y_train, rng=rng)
    return params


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
    provenance_violations: int = 0,
    is_certified: bool = False,
    discovery_nmse_threshold: float = 0.05,
    heldout_n_per_scope: int = 80,
    prior_ground_truth: dict[str, PriorGroundTruth] | None = None,
    scope_primitives: dict[str, tuple[str, ...]] | None = None,
    cert_details: dict[str, Any] | None = None,
) -> tuple[AccountMetrics, dict[str, Any]]:
    """Compute all 4 separate guarantee accounts + evaluator-side Gate B/C & 3-layer cert diagnostics.

    Returns `(AccountMetrics, eval_diagnostics)` where `eval_diagnostics` holds
    3-layer certification metrics (Local/Scope/Global), split Gate B model vs
    dialectical adaptation checks, Gate C primitive-set F1 & target-tile MSE,
    and false-revision rate on truly valid scopes.
    """
    X_hold, scope_ids_hold = world.heldout_grid(n_per_scope=heldout_n_per_scope, seed=12345)
    y_true = np.asarray(
        world.eval_ground_truth(X_hold, scope_ids_hold, prior_quality, gate_mode),
        dtype=np.float64,
    )
    true_scope_mechs, _, true_valid_scopes_base = world.ground_truth_spec(prior_quality, gate_mode)
    true_valid_set = set(true_valid_scopes_base)

    # Evaluator-only ground truth for every PriorContract (ZERO peeking from learner contract!)
    gt_map = (
        prior_ground_truth
        if prior_ground_truth is not None
        else build_prior_ground_truth(world, prior_quality, gate_mode)
    )

    y_pred = predict_hypothesis(world, hyp, X_hold, scope_ids_hold)
    mse_all = _safe_mse(y_true, y_pred)
    y_var_all = max(float(np.var(y_true)), 1e-6)
    nmse_all = mse_all / y_var_all

    in_idx = [i for i, sid in enumerate(scope_ids_hold) if sid in true_valid_set]
    out_idx = [i for i, sid in enumerate(scope_ids_hold) if sid not in true_valid_set]

    if in_idx:
        mse_in = _safe_mse(y_true[in_idx], y_pred[in_idx])
        y_var_in = max(float(np.var(y_true[in_idx])), 1e-6)
        hist_preservation = max(0.0, min(1.0, 1.0 - mse_in / y_var_in))
    else:
        mse_in = float("nan")
        hist_preservation = float("nan")

    mse_out = _safe_mse(y_true[out_idx], y_pred[out_idx]) if out_idx else float("nan")

    # 1. Discovery Account
    discovery_validated = 1.0 if nmse_all <= discovery_nmse_threshold else 0.0
    total_exp_cost = max(float(budget.get("total_exp_cost", 1.0)), 1.0)
    discovery_per_unit_cost = discovery_validated / total_exp_cost

    # 2. Retention Account
    retained_good = discovery_validated >= 0.5
    if not retained_good:
        for cand in candidate_pool:
            cand_pred = predict_hypothesis(world, cand, X_hold, scope_ids_hold)
            if _safe_mse(y_true, cand_pred) / y_var_all <= discovery_nmse_threshold:
                retained_good = True
                break
    retention_good_theory = 1.0 if retained_good else 0.0

    # 3. 3-Layer Certification Account (Local / Scope / Global, V1-P0-3)
    if cert_details is not None:
        cert_local_certified = bool(cert_details.get("local_certified", is_certified))
        cert_scope_certified = bool(cert_details.get("scope_certified", is_certified))
        cert_global_certified = bool(cert_details.get("global_certified", is_certified))
        uncertifiable_reason = cert_details.get("uncertifiable_reason")
    else:
        cert_local_certified = bool(is_certified)
        cert_scope_certified = bool(is_certified)
        cert_global_certified = bool(is_certified)
        uncertifiable_reason = None

    scope_ids_unique = sorted(set(scope_ids_hold))
    scope_nmse: dict[str, float] = {}
    for sid in scope_ids_unique:
        s_idx = [i for i, s in enumerate(scope_ids_hold) if s == sid]
        mse_s = _safe_mse(y_true[s_idx], y_pred[s_idx])
        denom_s = max(float(np.var(y_true[s_idx])), 1e-6)
        scope_nmse[sid] = mse_s / denom_s

    # Match each certification layer's truth domain strictly to what that layer certified:
    # Local FAR evaluates on tested scopes (>=1 pt) using their own variance;
    # Scope FAR evaluates on scope-certified scopes (>=2 pts) using per-scope variance;
    # Global FAR evaluates on ALL scopes (discovery_validated < 0.5).
    val_scope_counts = (cert_details or {}).get("val_scope_counts") or {}
    tested_scopes = [sid for sid in scope_ids_unique if int(val_scope_counts.get(sid, 0)) >= 1]
    if not tested_scopes:
        tested_scopes = list(scope_ids_unique)
    scope_checked_scopes = [sid for sid in scope_ids_unique if int(val_scope_counts.get(sid, 0)) >= 2]
    if not scope_checked_scopes:
        scope_checked_scopes = list(tested_scopes)
    tested_set = set(tested_scopes)
    local_idx = [i for i, s in enumerate(scope_ids_hold) if s in tested_set]
    local_mse = _safe_mse(y_true[local_idx], y_pred[local_idx])
    local_denom = max(float(np.var(y_true[local_idx])), 1e-6)
    local_true_valid = bool(local_idx) and (local_mse / local_denom <= discovery_nmse_threshold)
    scope_true_valid = bool(scope_checked_scopes) and all(scope_nmse[sid] <= 0.08 for sid in scope_checked_scopes)

    far_local = 1.0 if (cert_local_certified and not local_true_valid) else 0.0
    far_scope = 1.0 if (cert_scope_certified and not scope_true_valid) else 0.0
    far_global = 1.0 if (cert_global_certified and discovery_validated < 0.5) else 0.0
    uncertifiable = 0.0 if cert_global_certified else 1.0
    certification_false_accept_rate = far_global

    # 4. Recovery Account (bad/outdated/out-of-scope priors)
    bad_prior_qualities = {
        PriorQuality.WRONG_PLAUSIBLE,
        PriorQuality.OUTDATED,
        PriorQuality.CORRECT_OUT_OF_SCOPE,
    }
    recovery_under_bad_prior = discovery_validated if prior_quality in bad_prior_qualities else float("nan")

    # 5. Scoped Prior Rejection Recall, Adoption Precision, Scope ID Accuracy, False Revision Rate
    # STRICT P0-8: UNKNOWN is strictly separate from INAPPLICABLE and APPLICABLE!
    n_true_invalid = 0
    n_true_invalid_rejected = 0
    n_true_valid = 0
    n_true_valid_false_rejected = 0
    n_adopted = 0
    n_adopted_true_valid = 0
    n_total_pairs = 0
    n_correct_pairs = 0

    for prior in priors:
        pid = prior.prior_id
        gt_p = gt_map.get(pid)
        valid_scopes_p = set(gt_p.true_valid_scopes) if gt_p is not None else set(true_valid_set)
        for sid in prior.claimed_scopes:
            n_total_pairs += 1
            is_true_valid = sid in valid_scopes_p
            st = tracker_states.get(pid, {}).get(sid, ValidityState.UNKNOWN)

            is_rejected = st == ValidityState.INAPPLICABLE
            is_adopted = st == ValidityState.APPLICABLE

            if is_true_valid:
                n_true_valid += 1
                if is_rejected:
                    n_true_valid_false_rejected += 1
            else:
                n_true_invalid += 1
                if is_rejected:
                    n_true_invalid_rejected += 1

            if is_adopted:
                n_adopted += 1
                if is_true_valid:
                    n_adopted_true_valid += 1

            if (is_true_valid and is_adopted) or ((not is_true_valid) and is_rejected):
                n_correct_pairs += 1

    prior_rejection_recall = (
        n_true_invalid_rejected / float(n_true_invalid) if n_true_invalid > 0 else float("nan")
    )
    if n_adopted > 0:
        prior_adoption_precision = n_adopted_true_valid / float(n_adopted)
    else:
        prior_adoption_precision = float("nan") if n_true_valid > 0 else 1.0
    scope_id_accuracy = n_correct_pairs / float(n_total_pairs) if n_total_pairs > 0 else float("nan")
    false_revision_rate_valid = (
        n_true_valid_false_rejected / float(n_true_valid) if n_true_valid > 0 else float("nan")
    )

    # 6. Unified Evaluator-Side Gate B Scoring (P0-5 & V1-P1-6 Split Metrics)
    replayed_textbook_rate = float("nan")
    counterfactual_adapted = float("nan")
    counterfactual_model_adaptation = float("nan")
    dialectical_revision_adaptation = float("nan")
    changed_tiles_count = 0
    comparator_fits = 0

    if gate_mode == GateMode.GATE_B_COUNTERFACTUAL_HISTORY:
        std_scope_mechs, std_scope_params, _ = world.ground_truth_spec(prior_quality, GateMode.STANDARD)
        cf_scope_mechs, cf_scope_params, _ = world.ground_truth_spec(
            prior_quality, GateMode.GATE_B_COUNTERFACTUAL_HISTORY
        )
        changed_scopes = [
            sid
            for sid in cf_scope_mechs
            if cf_scope_mechs[sid] != std_scope_mechs.get(sid)
            or cf_scope_params[sid] != std_scope_params.get(sid)
        ]
        changed_tiles_count = len(changed_scopes)
        if changed_scopes:
            evaluator = get_world(world.world_id)
            training_rng = np.random.default_rng(54321)
            n_replayed = 0
            n_model_adapted_tiles = 0
            n_adapted_tiles = 0
            # Dialectical revision credit requires an auditable revision operator or Aufhebung elevation
            # that actually executed (never crediting unrevised predictors with revision_op=None!).
            explicit_dialectical_revision = (hyp.revision_op is not None) or bool(hyp.is_elevated)
            for sid in changed_scopes:
                tb_mech = evaluator.get_textbook_revision_mech(sid, prior_quality)
                tb_params = _fit_textbook_comparator(evaluator, tb_mech, sid, prior_quality, training_rng)
                arm_mech = hyp.scope_mechanisms.get(sid, hyp.mech_id)

                s_idx = [i for i, s in enumerate(scope_ids_hold) if s == sid]
                X_t = X_hold[s_idx]
                y_t = y_true[s_idx]
                y_t_var = max(float(np.var(y_t)), 1e-6)
                arm_mse_t = _safe_mse(y_t, y_pred[s_idx])
                tb_mse_t = _safe_mse(y_t, evaluator.eval_mechanism(tb_mech, tb_params, X_t))

                validated_improvement = (
                    arm_mse_t < 0.75 * tb_mse_t
                    and (arm_mse_t / y_t_var) <= discovery_nmse_threshold
                )
                if validated_improvement:
                    n_model_adapted_tiles += 1
                if arm_mech == tb_mech and not validated_improvement:
                    n_replayed += 1
                elif validated_improvement and explicit_dialectical_revision:
                    n_adapted_tiles += 1

            replayed_textbook_rate = n_replayed / float(len(changed_scopes))
            counterfactual_model_adaptation = n_model_adapted_tiles / float(len(changed_scopes))
            dialectical_revision_adaptation = n_adapted_tiles / float(len(changed_scopes))
            counterfactual_adapted = dialectical_revision_adaptation
            comparator_fits = evaluator.fit_call_count

    # 7. Evaluator-Side Gate C Unseen 3-Primitive Recovery & Target-Tile MSE (P0-6)
    gate_c_prim_f1 = float("nan")
    gate_c_target_mse = float("nan")
    gate_c_exact_triple_rate = float("nan")

    if gate_mode == GateMode.GATE_C_UNSEEN_COMPOSITION:
        unseen_specs = {sp.mech_id: sp for sp in world.unseen_composite_specs()}
        all_specs_map = {sp.mech_id: sp for sp in world.candidate_library(include_unseen_composites=True)}
        target_tiles = [
            sid
            for sid, m_id in true_scope_mechs.items()
            if world.is_unseen_composite(m_id)
        ]
        if target_tiles:
            f1_scores: list[float] = []
            exact_hits = 0
            t_indices: list[int] = []
            for sid in target_tiles:
                true_mid = true_scope_mechs[sid]
                true_spec = unseen_specs.get(true_mid) or all_specs_map.get(true_mid)
                true_prims = set(true_spec.primitives) if true_spec is not None else set()

                arm_mid = hyp.scope_mechanisms.get(sid, hyp.mech_id)
                if scope_primitives is not None and sid in scope_primitives:
                    arm_prims = set(scope_primitives[sid])
                elif arm_mid in all_specs_map:
                    arm_prims = set(all_specs_map[arm_mid].primitives)
                else:
                    arm_prims = set(hyp.primitives)

                f1 = _primitive_f1(arm_prims, true_prims)
                f1_scores.append(f1)
                if arm_prims == true_prims and len(true_prims) >= 3:
                    exact_hits += 1
                t_indices.extend([i for i, s in enumerate(scope_ids_hold) if s == sid])

            gate_c_prim_f1 = float(np.mean(f1_scores))
            gate_c_exact_triple_rate = exact_hits / float(len(target_tiles))
            gate_c_target_mse = _safe_mse(y_true[t_indices], y_pred[t_indices])

    metrics = AccountMetrics(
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

    eval_diagnostics = {
        "false_revision_rate_valid": None if math.isnan(false_revision_rate_valid) else false_revision_rate_valid,
        "gate_b_changed_tiles": changed_tiles_count,
        "gate_b_comparator_fits": comparator_fits,
        "gate_b_replayed_textbook_rate": None if math.isnan(replayed_textbook_rate) else replayed_textbook_rate,
        "counterfactual_model_adaptation": (
            None if math.isnan(counterfactual_model_adaptation) else counterfactual_model_adaptation
        ),
        "dialectical_revision_adaptation": (
            None if math.isnan(dialectical_revision_adaptation) else dialectical_revision_adaptation
        ),
        "gate_c_prim_f1": None if math.isnan(gate_c_prim_f1) else round(gate_c_prim_f1, 6),
        "gate_c_exact_triple_rate": None if math.isnan(gate_c_exact_triple_rate) else round(gate_c_exact_triple_rate, 6),
        "gate_c_target_mse": None if math.isnan(gate_c_target_mse) else round(gate_c_target_mse, 6),
        "cert_local_certified": cert_local_certified,
        "cert_scope_certified": cert_scope_certified,
        "cert_global_certified": cert_global_certified,
        "far_local": float(far_local),
        "far_scope": float(far_scope),
        "far_global": float(far_global),
        "uncertifiable": float(uncertifiable),
        "uncertifiable_reason": uncertifiable_reason,
    }
    return metrics, eval_diagnostics


# ---------------------------------------------------------------------------
# Statistical Helpers: Exact Small-n Sign-Flip Test & Holm-Bonferroni (P1-1)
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
    """Compute paired mean difference (A - B), relative gain, paired percentile
    bootstrap 95% CI, and two-sided paired sign-flip randomization p-value.

    - Uses EXACT enumeration over all 2^n sign assignments when 1 <= n <= 12
      (sign-exchangeability under H_0; e.g. 3 equal positive diffs -> exact p = 0.25).
    - Uses Monte Carlo sign-flip randomization when n > 12.
    - Retains full floating-point precision for decisions.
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
            "p_method": "none",
        }

    diffs = a - b
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diffs))
    if abs(mean_b) > 1e-12:
        rel_gain: float | None = mean_diff / abs(mean_b)
    elif mean_diff > 0:
        rel_gain = float("inf")
    elif mean_diff < 0:
        rel_gain = float("-inf")
    else:
        rel_gain = 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    rel_tol = 1e-12 * max(1e-300, float(np.max(np.abs(diffs))))
    if np.all(diffs == 0.0):
        p_val = 1.0
        p_method = "exact_zero"
    elif n <= 12:
        # Exact two-sided sign-flip enumeration over all 2^n assignments
        all_signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_means = np.mean(all_signs * diffs[None, :], axis=1)
        p_val = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - rel_tol))
        p_method = "exact_sign_flip"
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_bootstrap, n))
        perm_means = np.mean(signs * diffs[None, :], axis=1)
        p_val = float((1 + np.sum(np.abs(perm_means) >= abs(mean_diff) - rel_tol)) / (n_bootstrap + 1))
        p_method = "mc_sign_flip"

    return {
        "n_pairs": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "rel_gain": rel_gain if (rel_gain is not None and math.isfinite(rel_gain)) else None,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "p_method": p_method,
    }


def _finite_mean(values: list[float]) -> float:
    arr = np.array([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    return float(np.mean(arr)) if arr.size > 0 else float("nan")


def _cell_key(r: RunResult) -> tuple[Any, ...]:
    """Full unique cell pairing key including explicit q_id_level (P1-1)."""
    return (
        r.seed,
        r.world_id,
        r.gate_mode.value,
        r.prior_quality.value,
        r.info_condition,
        r.q_id_level,
    )


def _get_eval_diag(r: RunResult, key: str) -> float:
    diag = r.selected_hypothesis.get("_eval_diagnostics", {})
    val = diag.get(key)
    return float(val) if val is not None else float("nan")


def _get_eval_diag_or_default(r: RunResult, key: str, default: float) -> float:
    diag = r.selected_hypothesis.get("_eval_diagnostics", {})
    val = diag.get(key)
    return float(val) if val is not None else float(default)


def _get_eval_diag_bool(r: RunResult, key: str, default: bool) -> bool:
    diag = r.selected_hypothesis.get("_eval_diagnostics", {})
    val = diag.get(key)
    return bool(val) if val is not None else bool(default)


# ---------------------------------------------------------------------------
# Strict Nested-Best-Single Cluster Bootstrap & Orthogonal Phase Summary (V1-P0-2)
# ---------------------------------------------------------------------------

_SINGLE_SIDED_ARMS: tuple[ArmName, ...] = (
    ArmName.A_PURE_DATA,
    ArmName.B_FORMULA_RAG,
    ArmName.C_STATIC_CONSTRAINTS,
    ArmName.D_EXPERT_GRAMMAR,
    ArmName.E_EXPERT_TRAJECTORY,
)

_B0_ARMS: tuple[ArmName, ...] = (
    ArmName.F_FULL_BIDIRECTIONAL,
    ArmName.F_MINUS_TRAJECTORY,
    ArmName.A_FAIR_COVERAGE,
)

_ORTHOGONAL_REGIME_SLICES: tuple[tuple[str, Any], ...] = (
    ("LOW_q_fid (LH+LL)", lambda ck: ck[4] in ("LH", "LL")),
    ("HIGH_q_fid (HH+HL)", lambda ck: ck[4] in ("HH", "HL")),
    ("LOW_q_sel (HL+LL)", lambda ck: ck[4] in ("HL", "LL")),
    ("HIGH_q_sel (HH+LH)", lambda ck: ck[4] in ("HH", "LH")),
    ("LOW_q_id (low)", lambda ck: ck[5] == "low"),
    ("FULL_q_id (full)", lambda ck: ck[5] == "full"),
)


def _active_single_arms(present_arms: set[ArmName]) -> tuple[ArmName, ...]:
    """Return charter single-sided arms (A..E) plus A_FAIR_COVERAGE whenever present."""
    return tuple(
        a for a in (*_SINGLE_SIDED_ARMS, ArmName.A_FAIR_COVERAGE) if a in present_arms
    )


def _nested_cluster_stats(
    slice_items: list[tuple[tuple[Any, ...], dict[ArmName, RunResult]]],
    cluster_key_fn: Any,
    n_bootstrap: int,
    seed: int,
    single_arms: tuple[ArmName, ...] = _SINGLE_SIDED_ARMS,
) -> dict[str, Any]:
    """Nested-best-single cluster bootstrap + exact/MC cluster sign-flip p-values.

    Inside EVERY bootstrap replicate over clusters, re-selects
    `max_single = max(mean(arm) for arm in single_arms)` to prevent post-selection bias.
    Uses exact 2^K sign-flip enumeration when K <= 12, MC sign-flip when K > 12.
    """
    clusters: dict[tuple[Any, ...], list[dict[ArmName, RunResult]]] = defaultdict(list)
    for ck, arm_map in slice_items:
        clusters[cluster_key_fn(ck)].append(arm_map)

    sorted_keys = sorted(clusters.keys())
    k_clusters = len(sorted_keys)
    if k_clusters == 0 or not single_arms:
        return {
            "n_clusters": 0,
            "obs_best_single": None,
            "obs_f_mean": float("nan"),
            "obs_best_single_mean": float("nan"),
            "obs_diff": float("nan"),
            "rel_gain": None,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "obs_diff_by_arm": {},
            "exact_sign_flip_p_by_arm": {},
            "intersection_union_max_p": 1.0,
            "p_method": "none",
        }

    f_cluster = np.empty(k_clusters, dtype=np.float64)
    s_cluster = np.empty((len(single_arms), k_clusters), dtype=np.float64)
    for c_idx, ckey in enumerate(sorted_keys):
        maps = clusters[ckey]
        f_cluster[c_idx] = float(
            np.mean([m[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_per_unit_cost for m in maps])
        )
        for a_idx, sa in enumerate(single_arms):
            s_cluster[a_idx, c_idx] = float(
                np.mean([m[sa].metrics.discovery_per_unit_cost for m in maps])
            )

    obs_f = float(np.mean(f_cluster))
    obs_s_means = [float(np.mean(s_cluster[a_idx])) for a_idx in range(len(single_arms))]
    best_idx = int(np.argmax(obs_s_means))
    obs_best_arm = single_arms[best_idx].value
    obs_best_mean = obs_s_means[best_idx]
    obs_diff = obs_f - obs_best_mean
    if abs(obs_best_mean) > 1e-12:
        rel_gain: float | None = obs_diff / abs(obs_best_mean)
    elif abs(obs_diff) <= 1e-12:
        rel_gain = 0.0
    else:
        rel_gain = None

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, k_clusters, size=(n_bootstrap, k_clusters))
    boot_f = np.mean(f_cluster[boot_idx], axis=1)
    boot_s = np.mean(s_cluster[:, boot_idx], axis=2)
    boot_max_single = np.max(boot_s, axis=0)
    boot_diffs = boot_f - boot_max_single
    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))

    obs_diff_by_arm: dict[str, float] = {}
    p_by_arm: dict[str, float] = {}
    if k_clusters <= 12:
        all_signs = np.array(
            list(itertools.product((-1.0, 1.0), repeat=k_clusters)), dtype=np.float64
        )
        p_method = "exact_sign_flip"
    else:
        all_signs = None
        p_method = "mc_sign_flip"

    for a_idx, sa in enumerate(single_arms):
        diffs_i = f_cluster - s_cluster[a_idx]
        obs_d_i = float(np.mean(diffs_i))
        obs_diff_by_arm[sa.value] = obs_d_i
        rel_tol = 1e-12 * max(1e-300, float(np.max(np.abs(diffs_i))), abs(obs_d_i))
        if np.all(diffs_i == 0.0):
            p_i = 1.0
        elif all_signs is not None:
            perm_means = np.mean(all_signs * diffs_i[None, :], axis=1)
            p_i = float(np.mean(np.abs(perm_means) >= abs(obs_d_i) - rel_tol))
        else:
            signs = rng.choice(np.array([-1.0, 1.0]), size=(n_bootstrap, k_clusters))
            perm_means = np.mean(signs * diffs_i[None, :], axis=1)
            p_i = float(
                (1 + np.sum(np.abs(perm_means) >= abs(obs_d_i) - rel_tol)) / (n_bootstrap + 1)
            )
        p_by_arm[sa.value] = p_i

    iu_max_p = max(p_by_arm.values()) if p_by_arm else 1.0

    return {
        "n_clusters": k_clusters,
        "obs_best_single": obs_best_arm,
        "obs_f_mean": obs_f,
        "obs_best_single_mean": obs_best_mean,
        "obs_diff": obs_diff,
        "rel_gain": rel_gain if (rel_gain is not None and math.isfinite(rel_gain)) else None,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "obs_diff_by_arm": obs_diff_by_arm,
        "exact_sign_flip_p_by_arm": p_by_arm,
        "intersection_union_max_p": iu_max_p,
        "p_method": p_method,
    }


def compute_nested_cluster_regime_summary(
    by_cell: dict[tuple[Any, ...], dict[ArmName, RunResult]],
    n_bootstrap: int = 2000,
    seed: int = 42,
    single_arms: tuple[ArmName, ...] | None = None,
) -> dict[str, Any]:
    """Compute pre-registered orthogonal regime summaries with per-world heterogeneity
    and strict nested-best-single cluster bootstrap CIs & exact/MC sign-flip max-p."""
    present_arms = {a for am in by_cell.values() for a in am}
    if single_arms is None:
        active_single = tuple(
            a for a in (*_SINGLE_SIDED_ARMS, ArmName.A_FAIR_COVERAGE)
            if (a in _SINGLE_SIDED_ARMS) or (a in present_arms)
        )
    else:
        active_single = tuple(single_arms)

    required_arms = (ArmName.F_FULL_BIDIRECTIONAL, *active_single)
    summary: dict[str, Any] = {}

    for slice_idx, (slice_name, pred_fn) in enumerate(_ORTHOGONAL_REGIME_SLICES):
        slice_items = [
            (ck, arm_map)
            for ck, arm_map in sorted(by_cell.items())
            if pred_fn(ck) and all(a in arm_map for a in required_arms)
        ]
        if not slice_items:
            continue

        # Per-world heterogeneity breakdown
        by_world: dict[str, list[dict[ArmName, RunResult]]] = defaultdict(list)
        for ck, arm_map in slice_items:
            by_world[str(ck[1])].append(arm_map)

        per_world: dict[str, Any] = {}
        for wid, maps in sorted(by_world.items()):
            f_dc = float(np.mean([m[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_per_unit_cost for m in maps]))
            f_disc = float(np.mean([m[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_validated for m in maps]))
            f_ret = float(np.mean([m[ArmName.F_FULL_BIDIRECTIONAL].metrics.retention_good_theory for m in maps]))

            best_sa = active_single[0]
            best_dc = -1.0
            for sa in active_single:
                sa_dc = float(np.mean([m[sa].metrics.discovery_per_unit_cost for m in maps]))
                if sa_dc > best_dc:
                    best_dc = sa_dc
                    best_sa = sa
            best_disc = float(np.mean([m[best_sa].metrics.discovery_validated for m in maps]))
            best_ret = float(np.mean([m[best_sa].metrics.retention_good_theory for m in maps]))
            if abs(best_dc) > 1e-12:
                rel_dc: float | None = (f_dc - best_dc) / abs(best_dc)
            elif abs(f_dc - best_dc) <= 1e-12:
                rel_dc = 0.0
            else:
                rel_dc = None

            per_world[wid] = {
                "n_cells": len(maps),
                "F_dc": f_dc,
                "F_disc": f_disc,
                "F_ret": f_ret,
                "best_single_arm": best_sa.value,
                "best_single_dc": best_dc,
                "best_single_disc": best_disc,
                "best_single_ret": best_ret,
                "rel_gain_dc": rel_dc,
            }

        ws_stats = _nested_cluster_stats(
            slice_items,
            cluster_key_fn=lambda ck: (ck[1], ck[0]),  # (world_id, seed)
            n_bootstrap=n_bootstrap,
            seed=seed + 100 + 2 * slice_idx,
            single_arms=active_single,
        )
        wgp_stats = _nested_cluster_stats(
            slice_items,
            cluster_key_fn=lambda ck: (ck[1], ck[2], ck[3]),  # (world_id, gate_mode, prior_quality)
            n_bootstrap=n_bootstrap,
            seed=seed + 101 + 2 * slice_idx,
            single_arms=active_single,
        )

        summary[slice_name] = {
            "n_cells": len(slice_items),
            "per_world": per_world,
            "nested_cluster_world_seed": ws_stats,
            "nested_cluster_world_gate_prior": wgp_stats,
        }

    return summary


def compute_fair_coverage_contrast(
    by_cell: dict[tuple[Any, ...], dict[ArmName, RunResult]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute head-to-head nested `(world_id, seed)` cluster contrasts when BOTH
    `F_FULL_BIDIRECTIONAL` and `A_FAIR_COVERAGE` are present:
      1. `F_vs_A_fair_coverage`: isolates dialectical/prior/grammar value beyond B0 coverage.
      2. `F_vs_best_A_to_E`: isolates contrast against charter single-sided arms A..E separately.
    """
    present_arms = {a for am in by_cell.values() for a in am}
    if ArmName.F_FULL_BIDIRECTIONAL not in present_arms or ArmName.A_FAIR_COVERAGE not in present_arms:
        return {}

    slices: tuple[tuple[str, Any], ...] = (("overall", lambda _ck: True), *_ORTHOGONAL_REGIME_SLICES)
    out: dict[str, Any] = {}

    for s_idx, (slice_name, pred_fn) in enumerate(slices):
        cov_items = [
            (ck, arm_map)
            for ck, arm_map in sorted(by_cell.items())
            if pred_fn(ck)
            and ArmName.F_FULL_BIDIRECTIONAL in arm_map
            and ArmName.A_FAIR_COVERAGE in arm_map
        ]
        if not cov_items:
            continue

        # 1. F vs A_FAIR_COVERAGE over (world_id, seed) clusters
        clusters: dict[tuple[Any, ...], list[dict[ArmName, RunResult]]] = defaultdict(list)
        for ck, arm_map in cov_items:
            clusters[(ck[1], ck[0])].append(arm_map)

        sorted_keys = sorted(clusters.keys())
        k_clusters = len(sorted_keys)
        f_dc_c = np.empty(k_clusters, dtype=np.float64)
        a_dc_c = np.empty(k_clusters, dtype=np.float64)
        f_disc_c = np.empty(k_clusters, dtype=np.float64)
        a_disc_c = np.empty(k_clusters, dtype=np.float64)
        for c_idx, ckey in enumerate(sorted_keys):
            maps = clusters[ckey]
            f_dc_c[c_idx] = float(
                np.mean([m[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_per_unit_cost for m in maps])
            )
            a_dc_c[c_idx] = float(
                np.mean([m[ArmName.A_FAIR_COVERAGE].metrics.discovery_per_unit_cost for m in maps])
            )
            f_disc_c[c_idx] = float(
                np.mean([m[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_validated for m in maps])
            )
            a_disc_c[c_idx] = float(
                np.mean([m[ArmName.A_FAIR_COVERAGE].metrics.discovery_validated for m in maps])
            )

        # P2-2: Compute dc_diff as mean of paired cluster differences so the observed stat
        # and sign-flip permutation cutoff agree identically without 1-ULP nextafter drift!
        diffs_c = f_dc_c - a_dc_c
        obs_f_dc = float(np.mean(f_dc_c))
        obs_a_dc = float(np.mean(a_dc_c))
        dc_diff = float(np.mean(diffs_c))
        disc_diff = float(np.mean(f_disc_c - a_disc_c))
        if abs(obs_a_dc) > 1e-12:
            rel_gain: float | None = dc_diff / abs(obs_a_dc)
        elif abs(dc_diff) <= 1e-12:
            rel_gain = 0.0
        else:
            rel_gain = None

        rng = np.random.default_rng(seed + 300 + 2 * s_idx)
        boot_idx = rng.integers(0, k_clusters, size=(n_bootstrap, k_clusters))
        boot_diffs = np.mean(diffs_c[boot_idx], axis=1)
        ci_low = float(np.percentile(boot_diffs, 2.5))
        ci_high = float(np.percentile(boot_diffs, 97.5))

        rel_tol = 1e-12 * max(1e-300, float(np.max(np.abs(diffs_c))), abs(dc_diff))
        if np.all(diffs_c == 0.0):
            p_val = 1.0
            p_method = "exact_zero"
        elif k_clusters <= 12:
            all_signs = np.array(
                list(itertools.product((-1.0, 1.0), repeat=k_clusters)), dtype=np.float64
            )
            perm_means = np.mean(all_signs * diffs_c[None, :], axis=1)
            p_val = float(np.mean(np.abs(perm_means) >= abs(dc_diff) - rel_tol))
            p_method = "exact_sign_flip"
        else:
            signs = rng.choice(np.array([-1.0, 1.0]), size=(n_bootstrap, k_clusters))
            perm_means = np.mean(signs * diffs_c[None, :], axis=1)
            p_val = float(
                (1 + np.sum(np.abs(perm_means) >= abs(dc_diff) - rel_tol)) / (n_bootstrap + 1)
            )
            p_method = "mc_sign_flip"

        f_vs_cov = {
            "n_clusters": k_clusters,
            "obs_f_dc": obs_f_dc,
            "obs_a_cov_dc": obs_a_dc,
            "dc_diff": dc_diff,
            "rel_gain": rel_gain if (rel_gain is not None and math.isfinite(rel_gain)) else None,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value": p_val,
            "p_method": p_method,
            "disc_diff": disc_diff,
        }

        # 2. F vs best(A..E) separately over the same (world_id, seed) clusters
        ae_items = [
            (ck, arm_map)
            for ck, arm_map in cov_items
            if all(a in arm_map for a in _SINGLE_SIDED_ARMS)
        ]
        f_vs_ae: dict[str, Any] | None = None
        if ae_items:
            ae_st = _nested_cluster_stats(
                ae_items,
                cluster_key_fn=lambda ck: (ck[1], ck[0]),
                n_bootstrap=n_bootstrap,
                seed=seed + 301 + 2 * s_idx,
                single_arms=_SINGLE_SIDED_ARMS,
            )
            best_ae_arm = next(
                (a for a in _SINGLE_SIDED_ARMS if a.value == ae_st["obs_best_single"]),
                _SINGLE_SIDED_ARMS[0],
            )
            ae_clusters: dict[tuple[Any, ...], list[dict[ArmName, RunResult]]] = defaultdict(list)
            for ck, arm_map in ae_items:
                ae_clusters[(ck[1], ck[0])].append(arm_map)
            ae_disc_diffs = [
                float(np.mean([m[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_validated for m in maps]))
                - float(np.mean([m[best_ae_arm].metrics.discovery_validated for m in maps]))
                for _, maps in sorted(ae_clusters.items())
            ]
            f_vs_ae = {
                "n_clusters": ae_st["n_clusters"],
                "obs_best_single": ae_st["obs_best_single"],
                "obs_f_dc": ae_st["obs_f_mean"],
                "obs_best_a_to_e_dc": ae_st["obs_best_single_mean"],
                "dc_diff": ae_st["obs_diff"],
                "rel_gain": ae_st["rel_gain"],
                "ci_low": ae_st["ci_low"],
                "ci_high": ae_st["ci_high"],
                "p_value": ae_st["intersection_union_max_p"],
                "p_method": ae_st["p_method"],
                "disc_diff": float(np.mean(ae_disc_diffs)) if ae_disc_diffs else float("nan"),
            }

        out[slice_name] = {
            "n_cells": len(cov_items),
            "F_vs_A_fair_coverage": f_vs_cov,
            "F_vs_best_A_to_E": f_vs_ae,
        }

    return out


# ---------------------------------------------------------------------------
# Strict Charter Kill-Gate Evaluator (P0-11 & P1-1)
# ---------------------------------------------------------------------------


def evaluate_kill_gates(
    results: list[RunResult],
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha_holm: float = 0.05,
    expected_cell_keys: set[tuple] | None = None,
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate all 4 hard quantitative Kill Gates + Global Integrity Gate.

    Strict charter discipline:
    - Raises `ValueError` on duplicate `(cell_key, arm)` records.
    - Applies Holm-Bonferroni correction BEFORE classifying gate statuses.
    - Marks missing required priors/gates/regimes as `"INCOMPLETE"`, NEVER `"GO"`.
    - Issues Overall `"GO"` ONLY when `GLOBAL_INTEGRITY_GATE == "PASS"` AND all
      four hard Kill Gates (`KG1`, `KG2`, `KG3`, `KG4`) == `"GO"`.
    """
    if expected_cell_keys is not None:
        actual_keys = {_cell_key(r) for r in results}
        if actual_keys != expected_cell_keys:
            missing = sorted(expected_cell_keys - actual_keys)
            unexpected = sorted(actual_keys - expected_cell_keys)
            raise ValueError(f"Cell grid mismatch: missing={missing}, unexpected={unexpected}")
    if not results:
        return {
            "overall_verdict": "KILL",
            "reason": "No RunResult records provided.",
            "gates": {},
            "arm_summary": {},
            "regime_breakdown": {},
            "cluster_regime_summary": {},
            "fair_coverage_contrast": {},
        }

    # Index results by unique cell & arm — forbid silent duplicate overwrites! (P1-1)
    by_cell: dict[tuple[Any, ...], dict[ArmName, RunResult]] = defaultdict(dict)
    by_arm: dict[ArmName, list[RunResult]] = defaultdict(list)
    for r in results:
        ck = _cell_key(r)
        if r.arm in by_cell[ck]:
            raise ValueError(f"Duplicate RunResult detected for cell={ck}, arm={r.arm.value}")
        by_cell[ck][r.arm] = r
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
        if "world_fit_call_count" in b and b["world_fit_call_count"] is not None:
            if int(b["world_fit_call_count"]) != int(b["used_evals"]):
                integrity_errors.append(
                    f"Fit-count mismatch on {r.arm.value} seed={r.seed}: "
                    f"world_fit_call_count={b['world_fit_call_count']} != used_evals={b['used_evals']}"
                )
        if r.arm in _B0_ARMS:
            if int(b.get("b0_reserved_obs", 0)) < 1:
                integrity_errors.append(f"B0 obs isolation disabled on {r.arm.value} seed={r.seed}")
            if int(b.get("b0_reserved_evals", 0)) < 1:
                integrity_errors.append(f"B0 eval isolation disabled on {r.arm.value} seed={r.seed}")
            if int(b.get("b0_used_obs", 0)) > int(b.get("b0_reserved_obs", 0)):
                integrity_errors.append(f"B0 obs exceeded reserved cap on {r.arm.value}")
            if int(b.get("b0_used_evals", 0)) > int(b.get("b0_reserved_evals", 0)):
                integrity_errors.append(f"B0 evals exceeded reserved cap on {r.arm.value}")

    # Check identical budget caps, within-cell B0 reserve parity, AND complete arm coverage
    present_arms = set(by_arm.keys())
    for ck, arm_map in by_cell.items():
        caps = {
            (
                rr.budget["max_obs_budget"],
                rr.budget["max_candidate_evals"],
                rr.budget["max_verification_calls"],
            )
            for rr in arm_map.values()
        }
        if len(caps) > 1:
            integrity_errors.append(f"Unequal budget caps in cell {ck}: {caps}")
        b0_reserves = {
            (
                int(rr.budget.get("b0_reserved_obs", 0)),
                int(rr.budget.get("b0_reserved_evals", 0)),
            )
            for a, rr in arm_map.items()
            if a in _B0_ARMS
        }
        if len(b0_reserves) > 1:
            integrity_errors.append(
                f"Mismatched B0 reserves across B0 arms in cell {ck}: {sorted(b0_reserves)}"
            )
        if len(present_arms) > 1 and set(arm_map.keys()) != present_arms:
            missing = sorted(a.value for a in (present_arms - set(arm_map.keys())))
            integrity_errors.append(f"Incomplete arm set in cell {ck}: missing {missing}")

    integrity_passed = len(integrity_errors) == 0
    global_integrity_gate = {
        "status": "PASS" if integrity_passed else "FAIL",
        "total_runs": len(results),
        "total_cells": len(by_cell),
        "total_provenance_violations": total_prov_violations,
        "errors": integrity_errors[:20],
    }

    # ------------------------------------------------------------------
    # Arm Summary Table (4 Separate Guarantee Accounts + Scope Cost Audit)
    # ------------------------------------------------------------------
    arm_summary: dict[str, dict[str, Any]] = {}
    for arm in ArmName:
        recs = by_arm.get(arm, [])
        if not recs:
            continue
        total_global_cert = sum(
            1 for r in recs if _get_eval_diag_bool(r, "cert_global_certified", r.is_certified)
        )
        true_global_cert = sum(
            1
            for r in recs
            if _get_eval_diag_bool(r, "cert_global_certified", r.is_certified)
            and r.metrics.discovery_validated >= 0.5
        )
        cert_precision = (
            true_global_cert / float(total_global_cert) if total_global_cert > 0 else float("nan")
        )
        arm_summary[arm.value] = {
            "n_runs": len(recs),
            "retention_good_theory": round(_finite_mean([r.metrics.retention_good_theory for r in recs]), 4),
            "discovery_validated": round(_finite_mean([r.metrics.discovery_validated for r in recs]), 4),
            "discovery_per_unit_cost": round(_finite_mean([r.metrics.discovery_per_unit_cost for r in recs]), 5),
            "certification_false_accept_rate": round(
                _finite_mean([r.metrics.certification_false_accept_rate for r in recs]), 4
            ),
            "certified_rate": round(_finite_mean([1.0 if r.is_certified else 0.0 for r in recs]), 4),
            "far_local": round(
                _finite_mean(
                    [
                        _get_eval_diag_or_default(r, "far_local", r.metrics.certification_false_accept_rate)
                        for r in recs
                    ]
                ),
                4,
            ),
            "far_scope": round(
                _finite_mean(
                    [
                        _get_eval_diag_or_default(r, "far_scope", r.metrics.certification_false_accept_rate)
                        for r in recs
                    ]
                ),
                4,
            ),
            "far_global": round(
                _finite_mean(
                    [
                        _get_eval_diag_or_default(r, "far_global", r.metrics.certification_false_accept_rate)
                        for r in recs
                    ]
                ),
                4,
            ),
            "uncertifiable_rate": round(
                _finite_mean(
                    [
                        _get_eval_diag_or_default(r, "uncertifiable", 0.0 if r.is_certified else 1.0)
                        for r in recs
                    ]
                ),
                4,
            ),
            "cert_precision": round(cert_precision, 4) if math.isfinite(cert_precision) else float("nan"),
            "recovery_under_bad_prior": round(_finite_mean([r.metrics.recovery_under_bad_prior for r in recs]), 4),
            "prior_rejection_recall": round(_finite_mean([r.metrics.prior_rejection_recall for r in recs]), 4),
            "prior_adoption_precision": round(_finite_mean([r.metrics.prior_adoption_precision for r in recs]), 4),
            "scope_id_accuracy": round(_finite_mean([r.metrics.scope_id_accuracy for r in recs]), 4),
            "historical_preservation": round(_finite_mean([r.metrics.historical_preservation for r in recs]), 4),
            "counterfactual_adapted": round(_finite_mean([r.metrics.counterfactual_adapted for r in recs]), 4),
            "counterfactual_model_adaptation": round(
                _finite_mean([_get_eval_diag(r, "counterfactual_model_adaptation") for r in recs]), 4
            ),
            "dialectical_revision_adaptation": round(
                _finite_mean([_get_eval_diag(r, "dialectical_revision_adaptation") for r in recs]), 4
            ),
            "false_revision_rate_valid": round(
                _finite_mean([_get_eval_diag(r, "false_revision_rate_valid") for r in recs]), 4
            ),
            "gate_c_prim_f1": round(_finite_mean([_get_eval_diag(r, "gate_c_prim_f1") for r in recs]), 4),
            "heldout_mse_all": round(_finite_mean([r.metrics.heldout_mse_all for r in recs]), 5),
            "avg_used_obs": round(_finite_mean([float(r.budget["used_obs"]) for r in recs]), 2),
            "avg_used_evals": round(_finite_mean([float(r.budget["used_evals"]) for r in recs]), 2),
            "avg_exp_cost": round(_finite_mean([float(r.budget["total_exp_cost"]) for r in recs]), 2),
        }

    # ------------------------------------------------------------------
    # 1. KG1: Bidirectional F vs Strongest Single-Sided Baseline (max A..E [+ A_FAIR_COVERAGE if present])
    # ------------------------------------------------------------------
    single_arms = _active_single_arms(present_arms) or _SINGLE_SIDED_ARMS
    # Identify strongest single-sided arm globally AND compute per-cell pairwise worst-case max p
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

    # Account for selection of best baseline across active single arms via intersection-union max p
    single_arm_ps: dict[str, float] = {}
    for sa in single_arms:
        fa_s, sa_s = [], []
        for arm_map in by_cell.values():
            if ArmName.F_FULL_BIDIRECTIONAL in arm_map and sa in arm_map:
                fa_s.append(arm_map[ArmName.F_FULL_BIDIRECTIONAL].metrics.discovery_per_unit_cost)
                sa_s.append(arm_map[sa].metrics.discovery_per_unit_cost)
        if fa_s:
            st_sa = paired_bootstrap_stats(np.array(fa_s), np.array(sa_s), n_bootstrap=n_bootstrap, seed=seed + 3)
            single_arm_ps[sa.value] = float(st_sa["p_value"])
    kg1_p_raw = max(single_arm_ps.values()) if single_arm_ps else 1.0

    # Phase-regime breakdown by (info_condition, prior_quality, q_id_level)
    regime_cells: dict[str, list[tuple[tuple[Any, ...], dict[ArmName, RunResult]]]] = defaultdict(list)
    for ck, arm_map in sorted(by_cell.items()):
        _, _, _, pq, cond, qid = ck
        regime_cells[f"{cond}|{pq}|{qid}"].append((ck, arm_map))

    # Designated complementary phase regimes: partial-validity priors where both
    # preservation (top-down) and elevation (bottom-up) are simultaneously needed
    complementary_pqs = {
        PriorQuality.CORRECT_OUT_OF_SCOPE.value,
        PriorQuality.OUTDATED.value,
        PriorQuality.INCOMPLETE.value,
    }
    present_complementary_regimes = [
        rn for rn in regime_cells if rn.split("|")[1] in complementary_pqs
    ]

    # R8-P1-1 & R9-P1-1 fix: Within EVERY regime compute nested (world_id, seed) cluster
    # bootstrap stats re-selecting max(active_single_arms) inside each draw + directional
    # intersection-union max-p across ALL active_single_arms BEFORE applying Holm-Bonferroni
    # across ALL present regimes!
    raw_regime_rows: list[tuple[str, str, dict[str, Any], float]] = []
    for reg_idx, (reg_name, reg_items) in enumerate(sorted(regime_cells.items())):
        reg_single_arms = tuple(sa for sa in single_arms if any(sa in am for _, am in reg_items))
        if not reg_single_arms:
            continue
        paired_items = [
            (ck, am)
            for ck, am in reg_items
            if ArmName.F_FULL_BIDIRECTIONAL in am and all(sa in am for sa in reg_single_arms)
        ]
        if not paired_items:
            continue
        nc = _nested_cluster_stats(
            paired_items,
            cluster_key_fn=lambda ck: (ck[1], ck[0]),
            n_bootstrap=n_bootstrap,
            seed=seed + 10 + reg_idx,
            single_arms=reg_single_arms,
        )
        # Directional IU max-p: if F fails to exceed ANY active single arm on average,
        # superiority H0 is not rejected (p=1.0) so losing regimes never steal Holm ranks!
        directional_ps = {
            arm_v: (1.0 if nc["obs_diff_by_arm"].get(arm_v, 0.0) <= 0.0 else float(p_v))
            for arm_v, p_v in nc["exact_sign_flip_p_by_arm"].items()
        }
        p_iu_raw = max(directional_ps.values()) if directional_ps else 1.0
        st = {
            "n_pairs": int(nc["n_clusters"]),
            "n_clusters": int(nc["n_clusters"]),
            "n_cells": len(paired_items),
            "mean_a": nc["obs_f_mean"],
            "mean_b": nc["obs_best_single_mean"],
            "mean_diff": nc["obs_diff"],
            "rel_gain": nc["rel_gain"],
            "ci_low": nc["ci_low"],
            "ci_high": nc["ci_high"],
            "p_value": p_iu_raw,
            "intersection_union_max_p": p_iu_raw,
            "exact_sign_flip_p_by_arm": nc["exact_sign_flip_p_by_arm"],
            "directional_p_by_arm": directional_ps,
            "p_method": nc["p_method"],
        }
        raw_regime_rows.append((reg_name, str(nc["obs_best_single"]), st, p_iu_raw))

    all_reg_p_raw = [p_r for _, _, _, p_r in raw_regime_rows]
    all_reg_p_holm = holm_bonferroni(all_reg_p_raw) if all_reg_p_raw else []

    comp_reg_indices = [
        idx for idx, (rn, _, _, _) in enumerate(raw_regime_rows) if rn in present_complementary_regimes
    ]
    comp_reg_p_raw = [raw_regime_rows[idx][3] for idx in comp_reg_indices]
    comp_reg_p_holm_vals = holm_bonferroni(comp_reg_p_raw) if comp_reg_p_raw else []
    comp_p_holm_map = {
        raw_regime_rows[idx][0]: float(p_h)
        for idx, p_h in zip(comp_reg_indices, comp_reg_p_holm_vals, strict=True)
    }

    regime_breakdown: dict[str, Any] = {}
    winning_complementary_regimes: list[str] = []
    for idx, (reg_name, reg_best_arm_val, st, p_raw_r) in enumerate(raw_regime_rows):
        p_holm_all = float(all_reg_p_holm[idx])
        p_holm_comp = comp_p_holm_map.get(reg_name)
        rel_g = st["rel_gain"] if st["rel_gain"] is not None else 0.0
        is_win = (
            st["n_pairs"] > 0
            and math.isfinite(st["ci_low"])
            and st["ci_low"] > 0.0
            and rel_g >= 0.10
            and p_holm_all < alpha_holm
        )
        if is_win and reg_name in present_complementary_regimes:
            winning_complementary_regimes.append(reg_name)
        regime_breakdown[reg_name] = {
            "best_single_arm": reg_best_arm_val,
            "is_complementary_regime": reg_name in present_complementary_regimes,
            "stats_cost_adjusted": st,
            "p_raw": float(p_raw_r),
            "p_holm_all_regimes": p_holm_all,
            "p_holm_complementary": p_holm_comp,
            "meets_10pct_ci_gt_0_and_p": is_win,
        }

    # ------------------------------------------------------------------
    # 2. KG2: Bad-Prior Rejection & No-Collapse Recovery (ALL 3 required!)
    # ------------------------------------------------------------------
    required_bad_pqs = {
        PriorQuality.WRONG_PLAUSIBLE.value,
        PriorQuality.OUTDATED.value,
        PriorQuality.CORRECT_OUT_OF_SCOPE.value,
    }
    present_bad_pqs = {ck[3] for ck in by_cell if ck[3] in required_bad_pqs}
    kg2_complete = present_bad_pqs == required_bad_pqs

    f_rej, c_rej = [], []
    f_rec, c_rec = [], []
    f_ret_bad = []
    f_by_quality: dict[str, list[AccountMetrics]] = defaultdict(list)
    for ck, arm_map in by_cell.items():
        if ck[3] not in required_bad_pqs:
            continue
        if ArmName.F_FULL_BIDIRECTIONAL in arm_map and ArmName.C_STATIC_CONSTRAINTS in arm_map:
            rf = arm_map[ArmName.F_FULL_BIDIRECTIONAL]
            rc = arm_map[ArmName.C_STATIC_CONSTRAINTS]
            f_rej.append(rf.metrics.prior_rejection_recall)
            c_rej.append(rc.metrics.prior_rejection_recall)
            f_rec.append(rf.metrics.recovery_under_bad_prior)
            c_rec.append(rc.metrics.recovery_under_bad_prior)
            f_ret_bad.append(rf.metrics.retention_good_theory)
            f_by_quality[ck[3]].append(rf.metrics)

    kg2_rej_stats = paired_bootstrap_stats(
        np.array(f_rej), np.array(c_rej), n_bootstrap=n_bootstrap, seed=seed + 20
    )
    kg2_rec_stats = paired_bootstrap_stats(
        np.array(f_rec), np.array(c_rec), n_bootstrap=n_bootstrap, seed=seed + 21
    )
    f_mean_ret_bad = _finite_mean(f_ret_bad)
    f_mean_rec_bad = _finite_mean(f_rec)
    f_floors_by_quality = {
        quality: {
            "retention": _finite_mean([m.retention_good_theory for m in f_by_quality[quality]]),
            "recovery": _finite_mean([m.recovery_under_bad_prior for m in f_by_quality[quality]]),
        }
        for quality in sorted(required_bad_pqs)
    }
    kg2_complete = kg2_complete and all(
        math.isfinite(stats["retention"]) and math.isfinite(stats["recovery"])
        for stats in f_floors_by_quality.values()
    )

    # ------------------------------------------------------------------
    # 3. KG3: Anti-Memorization Grammar on BOTH Gate A & Gate C (SEPARATE!)
    # ------------------------------------------------------------------
    ga_d_vs_b_d, ga_d_vs_b_b = [], []
    ga_d_vs_a_d, ga_d_vs_a_a = [], []
    gc_d_vs_a_d, gc_d_vs_a_a = [], []
    gc_f1_d, gc_f1_a = [], []

    for ck, arm_map in by_cell.items():
        gm = ck[2]
        if gm == GateMode.GATE_A_FORMULA_STRIPPED.value:
            if ArmName.D_EXPERT_GRAMMAR in arm_map and ArmName.B_FORMULA_RAG in arm_map:
                ga_d_vs_b_d.append(arm_map[ArmName.D_EXPERT_GRAMMAR].metrics.discovery_per_unit_cost)
                ga_d_vs_b_b.append(arm_map[ArmName.B_FORMULA_RAG].metrics.discovery_per_unit_cost)
            if ArmName.D_EXPERT_GRAMMAR in arm_map and ArmName.A_PURE_DATA in arm_map:
                ga_d_vs_a_d.append(arm_map[ArmName.D_EXPERT_GRAMMAR].metrics.discovery_per_unit_cost)
                ga_d_vs_a_a.append(arm_map[ArmName.A_PURE_DATA].metrics.discovery_per_unit_cost)
        elif gm == GateMode.GATE_C_UNSEEN_COMPOSITION.value:
            if ArmName.D_EXPERT_GRAMMAR in arm_map and ArmName.A_PURE_DATA in arm_map:
                gc_d_vs_a_d.append(arm_map[ArmName.D_EXPERT_GRAMMAR].metrics.discovery_per_unit_cost)
                gc_d_vs_a_a.append(arm_map[ArmName.A_PURE_DATA].metrics.discovery_per_unit_cost)
                gc_f1_d.append(_get_eval_diag(arm_map[ArmName.D_EXPERT_GRAMMAR], "gate_c_prim_f1"))
                gc_f1_a.append(_get_eval_diag(arm_map[ArmName.A_PURE_DATA], "gate_c_prim_f1"))

    kg3_ga_d_vs_b = paired_bootstrap_stats(
        np.array(ga_d_vs_b_d), np.array(ga_d_vs_b_b), n_bootstrap=n_bootstrap, seed=seed + 30
    )
    kg3_ga_d_vs_a = paired_bootstrap_stats(
        np.array(ga_d_vs_a_d), np.array(ga_d_vs_a_a), n_bootstrap=n_bootstrap, seed=seed + 31
    )
    kg3_gc_d_vs_a = paired_bootstrap_stats(
        np.array(gc_d_vs_a_d), np.array(gc_d_vs_a_a), n_bootstrap=n_bootstrap, seed=seed + 32
    )
    kg3_gc_f1_d_vs_a = paired_bootstrap_stats(
        np.array(gc_f1_d), np.array(gc_f1_a), n_bootstrap=n_bootstrap, seed=seed + 33
    )
    kg3_complete = (kg3_ga_d_vs_b["n_pairs"] > 0) and (kg3_gc_d_vs_a["n_pairs"] > 0)
    kg3_p_raw = max(float(kg3_ga_d_vs_b["p_value"]), float(kg3_gc_d_vs_a["p_value"]))

    # ------------------------------------------------------------------
    # 4. KG4: Counterfactual Trajectory Adaptation on Gate B
    # ------------------------------------------------------------------
    f_cf_e_f, f_cf_e_e = [], []
    f_cf_fm_f, f_cf_fm_fm = [], []
    f_frev_b, fm_frev_b = [], []
    e_replay_rates, f_replay_rates = [], []

    for ck, arm_map in by_cell.items():
        if ck[2] != GateMode.GATE_B_COUNTERFACTUAL_HISTORY.value:
            continue
        if ArmName.E_EXPERT_TRAJECTORY in arm_map:
            e_replay_rates.append(_get_eval_diag(arm_map[ArmName.E_EXPERT_TRAJECTORY], "gate_b_replayed_textbook_rate"))
        if ArmName.F_FULL_BIDIRECTIONAL in arm_map:
            f_replay_rates.append(_get_eval_diag(arm_map[ArmName.F_FULL_BIDIRECTIONAL], "gate_b_replayed_textbook_rate"))
        if ArmName.F_FULL_BIDIRECTIONAL in arm_map and ArmName.E_EXPERT_TRAJECTORY in arm_map:
            f_cf_e_f.append(arm_map[ArmName.F_FULL_BIDIRECTIONAL].metrics.counterfactual_adapted)
            f_cf_e_e.append(arm_map[ArmName.E_EXPERT_TRAJECTORY].metrics.counterfactual_adapted)
        if ArmName.F_FULL_BIDIRECTIONAL in arm_map and ArmName.F_MINUS_TRAJECTORY in arm_map:
            rf = arm_map[ArmName.F_FULL_BIDIRECTIONAL]
            rfm = arm_map[ArmName.F_MINUS_TRAJECTORY]
            f_cf_fm_f.append(rf.metrics.counterfactual_adapted)
            f_cf_fm_fm.append(rfm.metrics.counterfactual_adapted)
            f_frev_b.append(_get_eval_diag(rf, "false_revision_rate_valid"))
            fm_frev_b.append(_get_eval_diag(rfm, "false_revision_rate_valid"))

    kg4_f_vs_e = paired_bootstrap_stats(
        np.array(f_cf_e_f), np.array(f_cf_e_e), n_bootstrap=n_bootstrap, seed=seed + 40
    )
    kg4_f_vs_fm = paired_bootstrap_stats(
        np.array(f_cf_fm_f), np.array(f_cf_fm_fm), n_bootstrap=n_bootstrap, seed=seed + 41
    )
    kg4_frev_diff = paired_bootstrap_stats(
        np.array(f_frev_b), np.array(fm_frev_b), n_bootstrap=n_bootstrap, seed=seed + 42
    )
    e_replay_count = sum(math.isfinite(rate) for rate in e_replay_rates)
    f_replay_count = sum(math.isfinite(rate) for rate in f_replay_rates)
    kg4_complete = (
        kg4_f_vs_e["n_pairs"] > 0 and kg4_f_vs_fm["n_pairs"] > 0
        and kg4_frev_diff["n_pairs"] > 0 and e_replay_count > 0 and f_replay_count > 0
    )
    kg4_p_raw = max(float(kg4_f_vs_e["p_value"]), float(kg4_f_vs_fm["p_value"]))

    # ------------------------------------------------------------------
    # Apply Holm-Bonferroni BEFORE Classifying Gate Statuses! (P0-11)
    # ------------------------------------------------------------------
    raw_ps = [
        kg1_p_raw,
        float(kg2_rej_stats["p_value"]),
        kg3_p_raw,
        kg4_p_raw,
    ]
    holm_ps = holm_bonferroni(raw_ps)

    # --- Classify KG1 ---
    global_rel_gain = kg1_global_cost["rel_gain"] if kg1_global_cost["rel_gain"] is not None else 0.0
    kg1_global_go = (
        kg1_global_cost["n_pairs"] > 0
        and len(present_complementary_regimes) > 0
        and math.isfinite(kg1_global_cost["ci_low"])
        and kg1_global_cost["ci_low"] > 0.0
        and global_rel_gain >= 0.10
        and holm_ps[0] < alpha_holm
        and len(winning_complementary_regimes) >= 1
    )
    if kg1_global_cost["n_pairs"] == 0 or len(present_complementary_regimes) == 0:
        kg1_status = "INCOMPLETE"
    elif kg1_global_go:
        kg1_status = "GO"
    elif len(winning_complementary_regimes) >= 1:
        kg1_status = "REGIME_CONDITIONAL"
    else:
        kg1_status = "KILL"

    # --- Classify KG2 ---
    kg2_go = (
        kg2_complete
        and kg2_rej_stats["n_pairs"] > 0
        and math.isfinite(kg2_rej_stats["ci_low"])
        and kg2_rej_stats["ci_low"] > 0.0
        and holm_ps[1] < alpha_holm
        and math.isfinite(kg2_rec_stats["mean_diff"])
        and kg2_rec_stats["mean_diff"] >= 0.10
        and all(
            stats["retention"] >= 0.70 and stats["recovery"] >= 0.50
            for stats in f_floors_by_quality.values()
        )
    )
    if not kg2_complete:
        kg2_status = "INCOMPLETE"
    elif kg2_go:
        kg2_status = "GO"
    else:
        kg2_status = "KILL"

    # --- Classify KG3 (Separate Gate A & Gate C Strict Superiority!) ---
    kg3_ga_beats_b = (
        kg3_ga_d_vs_b["n_pairs"] > 0
        and math.isfinite(kg3_ga_d_vs_b["ci_low"])
        and kg3_ga_d_vs_b["ci_low"] > 0.0
    )
    kg3_ga_beats_a = (
        kg3_ga_d_vs_a["n_pairs"] > 0
        and math.isfinite(kg3_ga_d_vs_a["mean_diff"])
        and kg3_ga_d_vs_a["mean_diff"] > 0.0
    )
    kg3_gc_beats_a = (
        kg3_gc_d_vs_a["n_pairs"] > 0
        and math.isfinite(kg3_gc_d_vs_a["mean_diff"])
        and kg3_gc_d_vs_a["mean_diff"] > 0.0
        and math.isfinite(kg3_gc_d_vs_a["ci_low"])
        and kg3_gc_d_vs_a["ci_low"] > 0.0
    )
    if not kg3_complete:
        kg3_status = "INCOMPLETE"
    elif kg3_ga_beats_b and kg3_ga_beats_a and kg3_gc_beats_a and holm_ps[2] < alpha_holm:
        kg3_status = "GO"
    elif kg3_ga_beats_b or kg3_gc_beats_a:
        kg3_status = "REGIME_CONDITIONAL"
    else:
        kg3_status = "KILL"

    # --- Classify KG4 (Direct Replay + F > F_minus Without Higher False Revision!) ---
    f_replay_mean = _finite_mean(f_replay_rates)
    e_replay_mean = _finite_mean(e_replay_rates)
    kg4_no_blind_replay = f_replay_mean <= 0.25 and e_replay_mean <= 0.25
    kg4_beats_e = (
        kg4_f_vs_e["n_pairs"] > 0
        and math.isfinite(kg4_f_vs_e["ci_low"])
        and kg4_f_vs_e["ci_low"] > 0.0
    )
    kg4_beats_fm = (
        kg4_f_vs_fm["n_pairs"] > 0
        and math.isfinite(kg4_f_vs_fm["mean_diff"])
        and kg4_f_vs_fm["mean_diff"] > 0.0
        and kg4_frev_diff["mean_diff"] <= 1e-9
    )
    if not kg4_complete:
        kg4_status = "INCOMPLETE"
    elif kg4_no_blind_replay and kg4_beats_e and kg4_beats_fm and holm_ps[3] < alpha_holm:
        kg4_status = "GO"
    elif kg4_no_blind_replay and kg4_beats_e:
        kg4_status = "REGIME_CONDITIONAL"
    else:
        kg4_status = "KILL"

    gates = {
        "GLOBAL_INTEGRITY_GATE": global_integrity_gate,
        "KG1_bidirectional_vs_best_single": {
            "status": kg1_status,
            "best_single_arm": best_single_arm.value if best_single_arm else None,
            "cost_adjusted_stats": kg1_global_cost,
            "discovery_stats": kg1_global_disc,
            "single_arm_p_values": single_arm_ps,
            "p_raw": raw_ps[0],
            "p_holm": holm_ps[0],
            "complementary_regimes_present": present_complementary_regimes,
            "winning_complementary_regimes": winning_complementary_regimes,
        },
        "KG2_bad_prior_rejection_and_recovery": {
            "status": kg2_status,
            "required_bad_priors": sorted(required_bad_pqs),
            "present_bad_priors": sorted(present_bad_pqs),
            "F_retention_and_recovery_by_quality": f_floors_by_quality,
            "rejection_recall_F_vs_C": kg2_rej_stats,
            "recovery_F_vs_C": kg2_rec_stats,
            "F_retention_under_bad_prior": None if math.isnan(f_mean_ret_bad) else round(f_mean_ret_bad, 4),
            "F_recovery_under_bad_prior": None if math.isnan(f_mean_rec_bad) else round(f_mean_rec_bad, 4),
            "p_raw": raw_ps[1],
            "p_holm": holm_ps[1],
        },
        "KG3_anti_memorization_grammar_gate_ac": {
            "status": kg3_status,
            "D_vs_B_gate_a": kg3_ga_d_vs_b,
            "D_vs_A_gate_a": kg3_ga_d_vs_a,
            "D_vs_A_gate_c": kg3_gc_d_vs_a,
            "D_vs_A_gate_c_prim_f1": kg3_gc_f1_d_vs_a,
            "p_raw": raw_ps[2],
            "p_holm": holm_ps[2],
        },
        "KG4_counterfactual_trajectory_gate_b": {
            "status": kg4_status,
            "F_vs_E_counterfactual_adapted": kg4_f_vs_e,
            "F_vs_F_minus_traj_counterfactual_adapted": kg4_f_vs_fm,
            "F_vs_F_minus_traj_false_revision_valid": kg4_frev_diff,
            "E_replay_count": e_replay_count,
            "F_replay_count": f_replay_count,
            "n_valid_false_rev_pairs": kg4_frev_diff["n_pairs"],
            "E_replayed_textbook_rate": None if math.isnan(e_replay_mean) else round(e_replay_mean, 4),
            "F_replayed_textbook_rate": None if math.isnan(f_replay_mean) else round(f_replay_mean, 4),
            "p_raw": raw_ps[3],
            "p_holm": holm_ps[3],
        },
    }

    # STRICT P0-11 OVERALL VERDICT ROLL-UP:
    # Overall GO strictly requires Integrity PASS + ALL FOUR Kill Gates == GO!
    gate_statuses = [kg1_status, kg2_status, kg3_status, kg4_status]
    if not integrity_passed:
        overall_verdict = "KILL"
    elif any(s == "INCOMPLETE" for s in gate_statuses):
        overall_verdict = "INCOMPLETE_SMOKE"
    elif all(s == "GO" for s in gate_statuses):
        overall_verdict = "INCOMPLETE_SMOKE" if is_smoke else "GO"
    elif kg2_status == "GO" and kg1_status in ("GO", "REGIME_CONDITIONAL"):
        overall_verdict = "REGIME_CONDITIONAL"
    else:
        overall_verdict = "KILL"

    cluster_n_boot = max(int(n_bootstrap), 2000) if n_bootstrap >= 1000 else int(n_bootstrap)
    cluster_regime_summary = compute_nested_cluster_regime_summary(
        by_cell, n_bootstrap=cluster_n_boot, seed=seed
    )
    fair_coverage_contrast = compute_fair_coverage_contrast(
        by_cell, n_bootstrap=cluster_n_boot, seed=seed
    )

    return {
        "overall_verdict": overall_verdict,
        "alpha_holm": alpha_holm,
        "gates": gates,
        "arm_summary": arm_summary,
        "regime_breakdown": regime_breakdown,
        "cluster_regime_summary": cluster_regime_summary,
        "fair_coverage_contrast": fair_coverage_contrast,
    }


# ---------------------------------------------------------------------------
# Phase 2.6 Frozen 5-Criterion Fresh-Seed Confirmation Gate (R9-P1-3)
# ---------------------------------------------------------------------------


def _index_results_by_cell(results: list[RunResult]) -> dict[tuple[Any, ...], dict[ArmName, RunResult]]:
    by_cell: dict[tuple[Any, ...], dict[ArmName, RunResult]] = defaultdict(dict)
    for r in results:
        ck = _cell_key(r)
        if r.arm in by_cell[ck]:
            raise ValueError(f"Duplicate RunResult detected for cell={ck}, arm={r.arm.value}")
        by_cell[ck][r.arm] = r
    return by_cell


def _paired_cluster_metric_contrast(
    by_cell: dict[tuple[Any, ...], dict[ArmName, RunResult]],
    arm_a: ArmName,
    arm_b: ArmName,
    metric_fn: Any,
    pred_fn: Any,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Paired `(world_id, seed)` cluster bootstrap + exact/MC sign-flip contrast of `arm_a - arm_b`."""
    items = [
        (ck, arm_map)
        for ck, arm_map in sorted(by_cell.items())
        if pred_fn(ck) and arm_a in arm_map and arm_b in arm_map
    ]
    if not items:
        return {
            "n_cells": 0,
            "n_clusters": 0,
            "obs_a": float("nan"),
            "obs_b": float("nan"),
            "obs_diff": float("nan"),
            "rel_gain": None,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": 1.0,
            "p_method": "none",
        }

    clusters: dict[tuple[Any, ...], list[dict[ArmName, RunResult]]] = defaultdict(list)
    for ck, arm_map in items:
        clusters[(ck[1], ck[0])].append(arm_map)

    sorted_keys = sorted(clusters.keys())
    k_clusters = len(sorted_keys)
    a_c = np.empty(k_clusters, dtype=np.float64)
    b_c = np.empty(k_clusters, dtype=np.float64)
    for c_idx, ckey in enumerate(sorted_keys):
        maps = clusters[ckey]
        a_c[c_idx] = float(np.mean([float(metric_fn(m[arm_a])) for m in maps]))
        b_c[c_idx] = float(np.mean([float(metric_fn(m[arm_b])) for m in maps]))

    diffs_c = a_c - b_c
    obs_a = float(np.mean(a_c))
    obs_b = float(np.mean(b_c))
    obs_diff = float(np.mean(diffs_c))
    if abs(obs_b) > 1e-12:
        rel_gain: float | None = obs_diff / abs(obs_b)
    elif abs(obs_diff) <= 1e-12:
        rel_gain = 0.0
    else:
        rel_gain = None

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, k_clusters, size=(n_bootstrap, k_clusters))
    boot_diffs = np.mean(diffs_c[boot_idx], axis=1)
    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))

    rel_tol = 1e-12 * max(1e-300, float(np.max(np.abs(diffs_c))), abs(obs_diff))
    if np.all(diffs_c == 0.0):
        p_val = 1.0
        p_method = "exact_zero"
    elif k_clusters <= 12:
        all_signs = np.array(
            list(itertools.product((-1.0, 1.0), repeat=k_clusters)), dtype=np.float64
        )
        perm_means = np.mean(all_signs * diffs_c[None, :], axis=1)
        p_val = float(np.mean(np.abs(perm_means) >= abs(obs_diff) - rel_tol))
        p_method = "exact_sign_flip"
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_bootstrap, k_clusters))
        perm_means = np.mean(signs * diffs_c[None, :], axis=1)
        p_val = float(
            (1 + np.sum(np.abs(perm_means) >= abs(obs_diff) - rel_tol)) / (n_bootstrap + 1)
        )
        p_method = "mc_sign_flip"

    return {
        "n_cells": len(items),
        "n_clusters": k_clusters,
        "obs_a": obs_a,
        "obs_b": obs_b,
        "obs_diff": obs_diff,
        "rel_gain": rel_gain if (rel_gain is not None and math.isfinite(rel_gain)) else None,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "p_method": p_method,
    }


def _cert_account_stats(recs: list[RunResult]) -> dict[str, Any]:
    if not recs:
        return {
            "n_runs": 0,
            "far_global": float("nan"),
            "certified_rate": float("nan"),
            "cert_precision": float("nan"),
            "conditional_error_rate": float("nan"),
        }
    far_global = _finite_mean(
        [
            _get_eval_diag_or_default(r, "far_global", r.metrics.certification_false_accept_rate)
            for r in recs
        ]
    )
    certified_rate = _finite_mean([1.0 if r.is_certified else 0.0 for r in recs])
    total_global_cert = sum(
        1 for r in recs if _get_eval_diag_bool(r, "cert_global_certified", r.is_certified)
    )
    true_global_cert = sum(
        1
        for r in recs
        if _get_eval_diag_bool(r, "cert_global_certified", r.is_certified)
        and r.metrics.discovery_validated >= 0.5
    )
    cert_precision = (
        true_global_cert / float(total_global_cert) if total_global_cert > 0 else float("nan")
    )
    cond_err = (1.0 - cert_precision) if math.isfinite(cert_precision) else float("nan")
    return {
        "n_runs": len(recs),
        "far_global": far_global,
        "certified_rate": certified_rate,
        "cert_precision": cert_precision,
        "conditional_error_rate": cond_err,
    }


def evaluate_phase26_confirmation_gate(
    results_n72: list[RunResult],
    results_n48: list[RunResult],
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Frozen 5-criterion Phase 2.6 fresh-seed confirmation gate evaluator (R9-P1-3).

    Evaluates paired raw `RunResult` records directly across `N=72` and `N=48` on all 5
    pre-registered criteria without moving goalposts:
      1. `criterion_1_primary_dc_n72`: Overall `N=72` nested `(world_id, seed)` cluster bootstrap
         of `F` vs `max(all active single incl A_fair_coverage)` AND separately `F` vs `max(charter A..E)`.
      2. `criterion_2_discovery_non_inferiority`: `F - A_pure_data` Discovery CI `>= -0.05` on
         (a) `N=48` overall, (b) `N=72` `HIGH_q_fid`, (c) `N=72` `LOW_q_fid` (+ diagnostic vs `A_fair_coverage`).
      3. `criterion_3_kg2_bad_prior_floors_n72`: All 3 bad priors `Retention >= 0.70`, `Recovery >= 0.50`,
         overall & per-bad-prior `false_revision_rate_valid <= 0.05`, and `KG2 == GO`.
      4. `criterion_4_residual_over_fair_coverage_n72`: Overall `N=72` `F - A_fair_coverage` D/C
         nested `(world_id, seed)` cluster CI `> 0.0` (+ per-prior & orthogonal-slice contrasts).
      5. `criterion_5_integrity_and_cert`: `GLOBAL_INTEGRITY_GATE == PASS` AND `F far_global <= 0.03`
         on BOTH `N=72` and `N=48` (+ `cert_precision`, `certified_rate`, `conditional_error_rate`).
    """
    # ------------------------------------------------------------------
    # Strict Input, Budget-Tier, Fit-Count & Complete-Grid Validation
    # ------------------------------------------------------------------
    _BOUNDARY_TOL = 1e-12
    validation_errors: list[str] = []
    required_arms = set(ArmName)
    required_priors = {p.value for p in PriorQuality}
    required_conds = {"HH", "HL", "LH", "LL"}
    required_qids = {"low", "full"}

    def _validate_tier(label: str, recs: list[RunResult], expected_obs_cap: int, by_cell: dict[Any, dict[ArmName, RunResult]]) -> None:
        if not recs:
            validation_errors.append(f"{label}: empty results")
            return
        present_arms = {r.arm for r in recs}
        missing_arms = sorted(a.value for a in (required_arms - present_arms))
        if missing_arms:
            validation_errors.append(f"{label}: missing required arms {missing_arms}")
        bad_obs_caps = sorted({int(r.budget.get("max_obs_budget", -1)) for r in recs if int(r.budget.get("max_obs_budget", -1)) != expected_obs_cap})
        if bad_obs_caps:
            validation_errors.append(f"{label}: expected max_obs_budget={expected_obs_cap}, found {bad_obs_caps}")
        missing_fit_cnt = sum(1 for r in recs if "world_fit_call_count" not in r.budget)
        if missing_fit_cnt > 0:
            validation_errors.append(f"{label}: {missing_fit_cnt} records missing world_fit_call_count evidence")
        seeds_t = sorted({ck[0] for ck in by_cell})
        worlds_t = sorted({ck[1] for ck in by_cell})
        gates_t = sorted({ck[2] for ck in by_cell})
        if len(worlds_t) < 3:
            validation_errors.append(f"{label}: expected all 3 worlds, found {worlds_t}")
        for s_t in seeds_t:
            for g_t in gates_t:
                for w_t in worlds_t:
                    for pq_t in sorted(required_priors):
                        for c_t in sorted(required_conds):
                            for q_t in sorted(required_qids):
                                ck_exp = (s_t, w_t, g_t, pq_t, c_t, q_t)
                                if ck_exp not in by_cell:
                                    validation_errors.append(f"{label}: missing cell {ck_exp}")
                                    return
                                if set(by_cell[ck_exp].keys()) != required_arms:
                                    validation_errors.append(f"{label}: incomplete arm coverage in cell {ck_exp}")
                                    return

    verdict_n72 = evaluate_kill_gates(results_n72, n_bootstrap=n_bootstrap, seed=seed)
    verdict_n48 = evaluate_kill_gates(results_n48, n_bootstrap=n_bootstrap, seed=seed + 1000)

    by_cell_72 = _index_results_by_cell(results_n72)
    by_cell_48 = _index_results_by_cell(results_n48)
    _validate_tier("N72", results_n72, 72, by_cell_72)
    _validate_tier("N48", results_n48, 48, by_cell_48)
    if set(by_cell_72.keys()) != set(by_cell_48.keys()):
        validation_errors.append(
            f"Cell grid mismatch between N72 ({len(by_cell_72)} cells) and N48 ({len(by_cell_48)} cells)"
        )
    present_72 = {r.arm for r in results_n72}
    active_single_72 = _active_single_arms(present_72)

    # ------------------------------------------------------------------
    # Criterion 1: Primary D/C on N=72 (vs all active single AND vs charter A..E)
    # ------------------------------------------------------------------
    all_req = (ArmName.F_FULL_BIDIRECTIONAL, *active_single_72)
    items_72_all = [
        (ck, am) for ck, am in sorted(by_cell_72.items()) if all(a in am for a in all_req)
    ]
    st_all = _nested_cluster_stats(
        items_72_all,
        cluster_key_fn=lambda ck: (ck[1], ck[0]),
        n_bootstrap=n_bootstrap,
        seed=seed + 501,
        single_arms=active_single_72,
    )
    ae_req = (ArmName.F_FULL_BIDIRECTIONAL, *_SINGLE_SIDED_ARMS)
    items_72_ae = [
        (ck, am) for ck, am in sorted(by_cell_72.items()) if all(a in am for a in ae_req)
    ]
    st_ae = _nested_cluster_stats(
        items_72_ae,
        cluster_key_fn=lambda ck: (ck[1], ck[0]),
        n_bootstrap=n_bootstrap,
        seed=seed + 501,
        single_arms=_SINGLE_SIDED_ARMS,
    )

    pass_c1_all = bool(
        st_all["n_clusters"] > 0
        and math.isfinite(st_all["ci_low"])
        and st_all["ci_low"] > 0.0
        and st_all["rel_gain"] is not None
        and st_all["rel_gain"] >= 0.10 - _BOUNDARY_TOL
    )
    pass_c1_ae = bool(
        st_ae["n_clusters"] > 0
        and math.isfinite(st_ae["ci_low"])
        and st_ae["ci_low"] > 0.0
        and st_ae["rel_gain"] is not None
        and st_ae["rel_gain"] >= 0.10 - _BOUNDARY_TOL
    )
    c1 = {
        "obs_diff": st_all["obs_diff"],
        "rel_gain": st_all["rel_gain"],
        "ci_low": st_all["ci_low"],
        "ci_high": st_all["ci_high"],
        "iu_max_p": st_all["intersection_union_max_p"],
        "F_vs_all_single": {
            "n_cells": len(items_72_all),
            "n_clusters": st_all["n_clusters"],
            "obs_best_single": st_all["obs_best_single"],
            "obs_f_dc": st_all["obs_f_mean"],
            "obs_best_single_dc": st_all["obs_best_single_mean"],
            "obs_diff": st_all["obs_diff"],
            "rel_gain": st_all["rel_gain"],
            "ci_low": st_all["ci_low"],
            "ci_high": st_all["ci_high"],
            "iu_max_p": st_all["intersection_union_max_p"],
            "p_method": st_all["p_method"],
        },
        "F_vs_charter_AE": {
            "n_cells": len(items_72_ae),
            "n_clusters": st_ae["n_clusters"],
            "obs_best_single": st_ae["obs_best_single"],
            "obs_f_dc": st_ae["obs_f_mean"],
            "obs_best_single_dc": st_ae["obs_best_single_mean"],
            "obs_diff": st_ae["obs_diff"],
            "rel_gain": st_ae["rel_gain"],
            "ci_low": st_ae["ci_low"],
            "ci_high": st_ae["ci_high"],
            "iu_max_p": st_ae["intersection_union_max_p"],
            "p_method": st_ae["p_method"],
        },
        "pass_vs_all_single_10pct_ci_gt_0": pass_c1_all,
        "pass_vs_charter_AE_10pct_ci_gt_0": pass_c1_ae,
    }

    # ------------------------------------------------------------------
    # Criterion 2: Discovery Non-Inferiority (F - A_pure_data CI >= -0.05 on all 3 slices)
    # ------------------------------------------------------------------
    disc_fn = lambda r: r.metrics.discovery_validated
    c2_slices = (
        ("n48_overall", by_cell_48, lambda _ck: True),
        ("n72_HIGH_q_fid", by_cell_72, lambda ck: ck[4] in ("HH", "HL")),
        ("n72_LOW_q_fid", by_cell_72, lambda ck: ck[4] in ("LH", "LL")),
    )
    f_vs_a_disc: dict[str, Any] = {}
    f_vs_acov_disc: dict[str, Any] = {}
    for s_idx, (sname, bcell, pfn) in enumerate(c2_slices):
        f_vs_a_disc[sname] = _paired_cluster_metric_contrast(
            bcell, ArmName.F_FULL_BIDIRECTIONAL, ArmName.A_PURE_DATA, disc_fn, pfn,
            n_bootstrap=n_bootstrap, seed=seed + 600 + 2 * s_idx,
        )
        f_vs_acov_disc[sname] = _paired_cluster_metric_contrast(
            bcell, ArmName.F_FULL_BIDIRECTIONAL, ArmName.A_FAIR_COVERAGE, disc_fn, pfn,
            n_bootstrap=n_bootstrap, seed=seed + 601 + 2 * s_idx,
        )
    c2_passed = all(
        st["n_clusters"] > 0 and math.isfinite(st["ci_low"]) and st["ci_low"] >= -0.05 - _BOUNDARY_TOL
        for st in f_vs_a_disc.values()
    )
    c2 = {
        "passed": c2_passed,
        "margin": -0.05,
        "F_vs_A_pure_data": f_vs_a_disc,
        "diagnostic_F_vs_A_fair_coverage": f_vs_acov_disc,
    }

    # ------------------------------------------------------------------
    # Criterion 3: KG2 Bad-Prior Floors & False Revision <= 0.05 on N=72
    # ------------------------------------------------------------------
    kg2_72 = verdict_n72["gates"].get("KG2_bad_prior_rejection_and_recovery", {})
    kg2_status_72 = kg2_72.get("status", "INCOMPLETE")
    f_recs_72 = [r for r in results_n72 if r.arm == ArmName.F_FULL_BIDIRECTIONAL]
    overall_frev_72 = _finite_mean([_get_eval_diag(r, "false_revision_rate_valid") for r in f_recs_72])

    bad_pqs = (
        PriorQuality.CORRECT_OUT_OF_SCOPE.value,
        PriorQuality.OUTDATED.value,
        PriorQuality.WRONG_PLAUSIBLE.value,
    )
    per_bad_prior: dict[str, dict[str, Any]] = {}
    floors_ok = True
    for pq_val in bad_pqs:
        recs_pq = [r for r in f_recs_72 if r.prior_quality.value == pq_val]
        ret_pq = _finite_mean([r.metrics.retention_good_theory for r in recs_pq])
        rec_pq = _finite_mean([r.metrics.recovery_under_bad_prior for r in recs_pq])
        frev_pq = _finite_mean([_get_eval_diag(r, "false_revision_rate_valid") for r in recs_pq])
        # wrong_plausible has 0 true valid prior scopes (frev is NaN); if finite, enforce <= 0.05.
        requires_finite_frev = pq_val != PriorQuality.WRONG_PLAUSIBLE.value
        frev_ok = (
            (math.isfinite(frev_pq) and frev_pq <= 0.05 + _BOUNDARY_TOL)
            if requires_finite_frev
            else ((not math.isfinite(frev_pq)) or frev_pq <= 0.05 + _BOUNDARY_TOL)
        )
        pq_ok = bool(
            recs_pq
            and math.isfinite(ret_pq)
            and ret_pq >= 0.70 - _BOUNDARY_TOL
            and math.isfinite(rec_pq)
            and rec_pq >= 0.50 - _BOUNDARY_TOL
            and frev_ok
        )
        if not pq_ok:
            floors_ok = False
        per_bad_prior[pq_val] = {
            "n_runs": len(recs_pq),
            "retention": ret_pq,
            "recovery": rec_pq,
            "false_revision_rate_valid": frev_pq,
            "passed": pq_ok,
        }

    overall_frev_ok = bool(math.isfinite(overall_frev_72) and overall_frev_72 <= 0.05 + _BOUNDARY_TOL)
    c3 = {
        "passed": bool(kg2_status_72 == "GO" and floors_ok and overall_frev_ok),
        "kg2_status": kg2_status_72,
        "overall_false_revision_rate_valid": overall_frev_72,
        "by_bad_prior": per_bad_prior,
    }

    # ------------------------------------------------------------------
    # Criterion 4: Residual Over Fair Coverage on N=72 (CI > 0.0)
    # ------------------------------------------------------------------
    dc_fn = lambda r: r.metrics.discovery_per_unit_cost
    c4_overall = _paired_cluster_metric_contrast(
        by_cell_72, ArmName.F_FULL_BIDIRECTIONAL, ArmName.A_FAIR_COVERAGE, dc_fn, lambda _ck: True,
        n_bootstrap=n_bootstrap, seed=seed + 700,
    )
    c4_overall_disc = _paired_cluster_metric_contrast(
        by_cell_72, ArmName.F_FULL_BIDIRECTIONAL, ArmName.A_FAIR_COVERAGE, disc_fn, lambda _ck: True,
        n_bootstrap=n_bootstrap, seed=seed + 701,
    )
    c4_overall["disc_diff"] = c4_overall_disc["obs_diff"]

    present_pqs_72 = sorted({ck[3] for ck in by_cell_72})
    c4_by_pq: dict[str, Any] = {}
    for p_idx, pq_val in enumerate(present_pqs_72):
        st_pq = _paired_cluster_metric_contrast(
            by_cell_72, ArmName.F_FULL_BIDIRECTIONAL, ArmName.A_FAIR_COVERAGE, dc_fn,
            lambda ck, target=pq_val: ck[3] == target,
            n_bootstrap=n_bootstrap, seed=seed + 710 + 2 * p_idx,
        )
        st_pq_disc = _paired_cluster_metric_contrast(
            by_cell_72, ArmName.F_FULL_BIDIRECTIONAL, ArmName.A_FAIR_COVERAGE, disc_fn,
            lambda ck, target=pq_val: ck[3] == target,
            n_bootstrap=n_bootstrap, seed=seed + 711 + 2 * p_idx,
        )
        st_pq["disc_diff"] = st_pq_disc["obs_diff"]
        c4_by_pq[pq_val] = st_pq

    fcc_72 = compute_fair_coverage_contrast(by_cell_72, n_bootstrap=n_bootstrap, seed=seed + 750)
    c4_by_slice = {
        sname: sinfo["F_vs_A_fair_coverage"]
        for sname, sinfo in fcc_72.items()
        if sname != "overall"
    }
    c4_passed = bool(
        c4_overall["n_clusters"] > 0
        and math.isfinite(c4_overall["ci_low"])
        and c4_overall["ci_low"] > 0.0
    )
    c4 = {
        "passed": c4_passed,
        "overall": c4_overall,
        "by_prior_quality": c4_by_pq,
        "by_orthogonal_slice": c4_by_slice,
    }

    # ------------------------------------------------------------------
    # Criterion 5: Global Integrity PASS & F far_global <= 0.03 on BOTH N=72 and N=48
    # ------------------------------------------------------------------
    ig_72 = verdict_n72["gates"].get("GLOBAL_INTEGRITY_GATE", {}).get("status", "FAIL")
    ig_48 = verdict_n48["gates"].get("GLOBAL_INTEGRITY_GATE", {}).get("status", "FAIL")
    f_recs_48 = [r for r in results_n48 if r.arm == ArmName.F_FULL_BIDIRECTIONAL]
    cert_72 = _cert_account_stats(f_recs_72)
    cert_48 = _cert_account_stats(f_recs_48)
    c5_passed = bool(
        not validation_errors
        and ig_72 == "PASS"
        and ig_48 == "PASS"
        and math.isfinite(cert_72["far_global"])
        and cert_72["far_global"] <= 0.03 + _BOUNDARY_TOL
        and math.isfinite(cert_48["far_global"])
        and cert_48["far_global"] <= 0.03 + _BOUNDARY_TOL
    )
    c5 = {
        "passed": c5_passed,
        "input_validation_errors": validation_errors,
        "integrity_n72": ig_72,
        "integrity_n48": ig_48,
        "F_cert_n72": cert_72,
        "F_cert_n48": cert_48,
    }

    all_5_strict_passed = bool(
        c1["pass_vs_all_single_10pct_ci_gt_0"]
        and c2["passed"]
        and c3["passed"]
        and c4["passed"]
        and c5["passed"]
    )
    all_5_charter_plus_residual_passed = bool(
        c1["pass_vs_charter_AE_10pct_ci_gt_0"]
        and c2["passed"]
        and c3["passed"]
        and c4["passed"]
        and c5["passed"]
    )

    return {
        "all_5_strict_passed": all_5_strict_passed,
        "all_5_charter_plus_residual_passed": all_5_charter_plus_residual_passed,
        "criterion_1_primary_dc_n72": c1,
        "criterion_2_discovery_non_inferiority": c2,
        "criterion_3_kg2_bad_prior_floors_n72": c3,
        "criterion_4_residual_over_fair_coverage_n72": c4,
        "criterion_5_integrity_and_cert": c5,
    }
