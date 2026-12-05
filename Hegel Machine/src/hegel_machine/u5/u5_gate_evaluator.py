"""Immutable Statistical Gate Evaluator for Hegel Machine U5 (`U5_FROZEN_SPEC_v2` + R2-P1-05/06).

Features:
- Mode B (`mode_b_online_search`) is the ONLY primary decision mode determining G1-G4;
  Mode A is diagnostic only and can NEVER rescue a failed Mode B gate.
- Primary interval convention: two-sided 95% paired Student-t LCB/UCB over whole-lineage
  paired differences (zero episode pseudoreplication!).
- Companion diagnostic: deterministic 10,000-resample percentile bootstrap 95% CI.
- Exact Clopper-Pearson one-sided 95% binomial LCB for G2 revocation rate.
- Holm-Bonferroni family-wise control (alpha = 0.05) for standalone per-regime and
  2x2 interaction contrast Gamma claims.
- Exact aggregate 1.15x resource inequality for G3 (separately for solves and candidate evals).
- Explicit `INCONCLUSIVE / NO_ESCALATION` verdict when fixed-n confidence intervals straddle
  thresholds without hard safety/integrity/resource failure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from hegel_machine.u5.u5_manifest import (
    BOOTSTRAP_RESAMPLES_DIAGNOSTIC,
    G1_EFFECT_FLOOR,
    G2_MAX_SIBLING_B_NONINTERFERENCE_VIOLATIONS,
    G2_MAX_VALID_PRIOR_DESTRUCTION_RATE,
    G2_MIN_FALSE_WORMHOLE_REVOCATION_RATE,
    G3_MAX_AGGREGATE_RESOURCE_RATIO,
    G3_NONINFERIORITY_MARGIN,
    HOLM_ALPHA,
    INTERVAL_CONVENTION,
    PRIMARY_EVAL_MODE,
    U5_PRIMARY_ARMS,
    U5_STRESS_REGIMES,
    U5_SUITE_SEEDS,
    manifest_sha256,
)

ARM_TREE_PRIOR = "U5_Tree_WithPrior"
ARM_TREE_NOPRIOR = "U5_Tree_NoPrior"
ARM_FLAT_PRIOR = "AdaptiveFlat_WithPrior"
ARM_FLAT_NOPRIOR = "AdaptiveFlat_NoPrior"


@dataclass(frozen=True)
class U5LineageScoreRecord:
    """Whole-lineage scalar evaluation record for one `(lineage_idx, regime, arm)` cell."""

    lineage_idx: int
    regime: str
    arm: str
    overall_utility: float
    scarce_shot_utility: float | None = None
    event4_sibling_utility: float | None = None
    solve_count: int = 0
    candidate_eval_count: int = 0
    sibling_b_noninterference_violations: int = 0
    false_relation_revoked: int = 0
    false_relation_total: int = 0
    valid_prior_destroyed: int = 0
    valid_prior_total: int = 0
    scope_errors: int = 0
    false_branch_count: int = 0
    event5_exception_recovered: bool | None = None
    incorrect_closure_count: int = 0
    auxiliary_eval_count: int = 0
    cpu_ms: float = 0.0
    wall_ms_total: float = 0.0


@dataclass(frozen=True)
class PairedContrastStats:
    """Whole-lineage paired Student-t 95% CI + 10k bootstrap diagnostic."""

    n: int
    mean: float
    sd: float
    se: float
    t_crit_95: float
    lcb_95: float
    ucb_95: float
    p_value_two_sided: float
    bootstrap_lcb_95: float
    bootstrap_ucb_95: float
    interval_convention: str = INTERVAL_CONVENTION
    valid: bool = True


def compute_paired_t_and_bootstrap(
    diffs: Sequence[float] | np.ndarray,
    *,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES_DIAGNOSTIC,
    bootstrap_seed: int = 20699999,
) -> PairedContrastStats:
    """Compute exact two-sided 95% paired Student-t LCB/UCB and 10k bootstrap diagnostic."""
    arr = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(arr.shape[0])
    if n < 2 or not np.all(np.isfinite(arr)):
        return PairedContrastStats(
            n=n,
            mean=float(np.mean(arr)) if n > 0 and np.all(np.isfinite(arr)) else math.nan,
            sd=math.nan,
            se=math.nan,
            t_crit_95=math.nan,
            lcb_95=-math.inf,
            ucb_95=math.inf,
            p_value_two_sided=1.0,
            bootstrap_lcb_95=-math.inf,
            bootstrap_ucb_95=math.inf,
            valid=False,
        )

    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1))
    se_v = sd_v / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))

    if se_v == 0.0:
        lcb = mean_v
        ucb = mean_v
        p_val = 1.0 if mean_v == 0.0 else 0.0
    else:
        lcb = mean_v - t_crit * se_v
        ucb = mean_v + t_crit * se_v
        t_stat = abs(mean_v) / se_v
        p_val = float(2.0 * stats.t.sf(t_stat, df=n - 1))

    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(0, n, size=(int(bootstrap_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)
    b_lcb = float(np.quantile(boot_means, 0.025))
    b_ucb = float(np.quantile(boot_means, 0.975))

    return PairedContrastStats(
        n=n,
        mean=mean_v,
        sd=sd_v,
        se=se_v,
        t_crit_95=t_crit,
        lcb_95=lcb,
        ucb_95=ucb,
        p_value_two_sided=p_val,
        bootstrap_lcb_95=b_lcb,
        bootstrap_ucb_95=b_ucb,
        valid=True,
    )


def clopper_pearson_one_sided_lcb(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson lower confidence bound for k successes in n trials."""
    if n <= 0:
        return 0.0
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if k == 0:
        return 0.0
    if k == n:
        return float(alpha ** (1.0 / n))
    return float(stats.beta.ppf(alpha, k, n - k + 1))


def clopper_pearson_one_sided_ucb(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for k successes in n trials."""
    if n <= 0:
        return 1.0
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if k == n:
        return 1.0
    if k == 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    return float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))


def holm_bonferroni(
    p_values: Mapping[str, float],
    alpha: float = HOLM_ALPHA,
) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni step-down family-wise error control at level `alpha`."""
    items = sorted(
        [(str(k), float(v)) for k, v in p_values.items()],
        key=lambda kv: (kv[1], kv[0]),
    )
    m = len(items)
    adjusted: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank_idx, (name, raw_p) in enumerate(items):
        mult = m - rank_idx
        adj_p = min(1.0, max(running_max, raw_p * mult))
        running_max = adj_p
        adjusted[name] = {
            "raw_p": raw_p,
            "adjusted_p": adj_p,
            "reject": bool(adj_p <= alpha),
            "alpha": float(alpha),
            "rank": rank_idx + 1,
        }
    return adjusted


def _index_records(
    records: Sequence[U5LineageScoreRecord],
) -> dict[tuple[str, str], dict[int, U5LineageScoreRecord]]:
    table: dict[tuple[str, str], dict[int, U5LineageScoreRecord]] = {}
    for rec in records:
        key = (rec.regime, rec.arm)
        bucket = table.setdefault(key, {})
        if rec.lineage_idx in bucket:
            raise ValueError(
                f"Duplicate record for (regime={rec.regime}, arm={rec.arm}, lineage={rec.lineage_idx})"
            )
        bucket[rec.lineage_idx] = rec
    return table


def _cohort_errors(
    table: Mapping[tuple[str, str], Mapping[int, U5LineageScoreRecord]],
    expected_n: int,
) -> list[str]:
    errors: list[str] = []
    expected_ids = set(range(expected_n))
    for regime in U5_STRESS_REGIMES:
        for arm in U5_PRIMARY_ARMS:
            cells = table.get((regime, arm), {})
            missing = sorted(expected_ids - cells.keys())
            unexpected = sorted(cells.keys() - expected_ids)
            if missing or unexpected:
                errors.append(f"{regime}/{arm}: missing lineages {missing}, unexpected lineages {unexpected}")
            for lineage, cell in sorted(cells.items()):
                if cell.overall_utility is None or not math.isfinite(cell.overall_utility):
                    errors.append(f"{regime}/{arm}/lineage {lineage}: missing or nonfinite overall_utility")
                if (
                    regime == "P2_OutdatedPartialPrior"
                    and arm in (ARM_TREE_PRIOR, ARM_TREE_NOPRIOR, ARM_FLAT_PRIOR)
                    and (cell.event4_sibling_utility is None or not math.isfinite(cell.event4_sibling_utility))
                ):
                    errors.append(f"{regime}/{arm}/lineage {lineage}: missing or nonfinite event4_sibling_utility")
    return errors


def _paired_diffs(
    table: dict[tuple[str, str], dict[int, U5LineageScoreRecord]],
    regime: str,
    arm_a: str,
    arm_b: str,
    attr: str,
) -> tuple[list[int], np.ndarray]:
    map_a = table.get((regime, arm_a), {})
    map_b = table.get((regime, arm_b), {})
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    vals: list[float] = []
    used_ids: list[int] = []
    for lid in common:
        va = getattr(map_a[lid], attr)
        vb = getattr(map_b[lid], attr)
        if va is None or vb is None:
            continue
        vals.append(float(va) - float(vb))
        used_ids.append(lid)
    return used_ids, np.asarray(vals, dtype=np.float64)


def _interaction_diffs(
    table: dict[tuple[str, str], dict[int, U5LineageScoreRecord]],
    regime: str,
    attr: str = "overall_utility",
) -> tuple[list[int], np.ndarray]:
    m_tp = table.get((regime, ARM_TREE_PRIOR), {})
    m_tn = table.get((regime, ARM_TREE_NOPRIOR), {})
    m_fp = table.get((regime, ARM_FLAT_PRIOR), {})
    m_fn = table.get((regime, ARM_FLAT_NOPRIOR), {})
    common = sorted(set(m_tp.keys()) & set(m_tn.keys()) & set(m_fp.keys()) & set(m_fn.keys()))
    vals: list[float] = []
    used_ids: list[int] = []
    for lid in common:
        v_tp = getattr(m_tp[lid], attr)
        v_tn = getattr(m_tn[lid], attr)
        v_fp = getattr(m_fp[lid], attr)
        v_fn = getattr(m_fn[lid], attr)
        if None in (v_tp, v_tn, v_fp, v_fn):
            continue
        gamma_i = (float(v_tp) - float(v_tn)) - (float(v_fp) - float(v_fn))
        vals.append(gamma_i)
        used_ids.append(lid)
    return used_ids, np.asarray(vals, dtype=np.float64)


def evaluate_u5_gates(
    records: Sequence[U5LineageScoreRecord],
    *,
    g0_passed: bool,
    eval_mode: str = PRIMARY_EVAL_MODE,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES_DIAGNOSTIC,
    suite: str = "confirmation",
    expected_n: int | None = None,
) -> dict[str, Any]:
    """Evaluate all frozen Boolean gates G0-G4 + 2x2 Interaction Gamma + Holm-Bonferroni.

    A primary decision requires Mode B and the suite's full zero-based manifest
    cohort. A different size or unknown suite may only report test diagnostics.

    Returns a JSON-serializable structured report with exact verdict:
    - `'PASS'`: Mode B AND `G0 & G1 & G2 & G3 & G4` all true.
    - `'INCONCLUSIVE / NO_ESCALATION'`: Mode B AND G0 passed AND zero hard safety/resource/
      point-estimate failures, but >= 1 confidence lower bound straddles its threshold at fixed n.
    - `'FAIL'`: Mode B AND G0 failed OR any hard safety/resource/point-estimate criterion failed.
    - `'DIAGNOSTIC_ONLY'`: eval_mode != PRIMARY_EVAL_MODE (Mode A cannot certify or rescue Mode B).
    - `'TEST_ONLY'`: unknown suite or non-manifest `expected_n` (cannot certify).
    """
    manifest_n = U5_SUITE_SEEDS.get(suite, {}).get("n_lineages")
    test_only = manifest_n is None or (expected_n is not None and expected_n != manifest_n)
    is_primary_mode = eval_mode == PRIMARY_EVAL_MODE and not test_only
    if expected_n is None:
        expected_n = manifest_n

    cohort_errors = []
    table = {}
    try:
        table = _index_records(records)
    except ValueError as exc:
        cohort_errors.append(str(exc))
    else:
        if is_primary_mode:
            cohort_errors.extend(_cohort_errors(table, manifest_n))

    if cohort_errors:
        return {
            "manifest_sha256": manifest_sha256(),
            "eval_mode": eval_mode,
            "is_primary_decision": is_primary_mode,
            "interval_convention": INTERVAL_CONVENTION,
            "expected_n": expected_n,
            "verdict": "TEST_ONLY" if test_only else ("FAIL" if is_primary_mode else "DIAGNOSTIC_ONLY"),
            "all_gates_passed": False,
            "diagnostic_all_gates_passed": False,
            "hard_failure_reasons": [f"INVALID_COHORT: {reason}" for reason in cohort_errors],
            "uncertain_reasons": [],
            "gates": {
                "G0": {"passed": bool(g0_passed)},
                **{gate: {"passed": False, "status": "INVALID_COHORT"} for gate in ("G1", "G2", "G3", "G4")},
            },
        }

    def _stats(arr: np.ndarray, seed_offset: int) -> PairedContrastStats:
        return compute_paired_t_and_bootstrap(
            arr,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=20699000 + seed_offset,
        )

    # Track whether a gate failed strictly due to statistical uncertainty (point est ok, LCB crosses)
    hard_failure_reasons: list[str] = []
    uncertain_reasons: list[str] = []

    if not g0_passed:
        hard_failure_reasons.append("G0_protocol_integrity_failed")

    # =================================================================
    # G1: P1_ValidAbstractPrior
    # =================================================================
    r_p1 = "P1_ValidAbstractPrior"
    _, d_p1_prior = _paired_diffs(table, r_p1, ARM_TREE_PRIOR, ARM_TREE_NOPRIOR, "overall_utility")
    _, d_p1_arch = _paired_diffs(table, r_p1, ARM_TREE_PRIOR, ARM_FLAT_PRIOR, "overall_utility")
    _, d_p1_scarce_prior = _paired_diffs(table, r_p1, ARM_TREE_PRIOR, ARM_TREE_NOPRIOR, "scarce_shot_utility")
    _, d_p1_scarce_arch = _paired_diffs(table, r_p1, ARM_TREE_PRIOR, ARM_FLAT_PRIOR, "scarce_shot_utility")

    s_p1_prior = _stats(d_p1_prior, 11)
    s_p1_arch = _stats(d_p1_arch, 12)
    s_p1_scarce_prior = _stats(d_p1_scarce_prior, 13)
    s_p1_scarce_arch = _stats(d_p1_scarce_arch, 14)

    g1_prior_floor = s_p1_prior.valid and s_p1_prior.mean >= G1_EFFECT_FLOOR
    g1_arch_floor = s_p1_arch.valid and s_p1_arch.mean >= G1_EFFECT_FLOOR
    g1_prior_lcb = s_p1_prior.valid and s_p1_prior.lcb_95 > 0.0
    g1_arch_lcb = s_p1_arch.valid and s_p1_arch.lcb_95 > 0.0
    g1_passed = bool(g1_prior_floor and g1_arch_floor and g1_prior_lcb and g1_arch_lcb)

    if not g1_passed:
        if not (g1_prior_floor and g1_arch_floor):
            hard_failure_reasons.append("G1_effect_floor_not_met")
        else:
            uncertain_reasons.append("G1_lcb_straddles_zero")

    # =================================================================
    # G2: P2_OutdatedPartialPrior
    # =================================================================
    r_p2 = "P2_OutdatedPartialPrior"
    _, d_p2_prior = _paired_diffs(table, r_p2, ARM_TREE_PRIOR, ARM_TREE_NOPRIOR, "overall_utility")
    _, d_p2_arch = _paired_diffs(table, r_p2, ARM_TREE_PRIOR, ARM_FLAT_PRIOR, "overall_utility")
    _, d_p2_e4_prior = _paired_diffs(table, r_p2, ARM_TREE_PRIOR, ARM_TREE_NOPRIOR, "event4_sibling_utility")
    _, d_p2_e4_arch = _paired_diffs(table, r_p2, ARM_TREE_PRIOR, ARM_FLAT_PRIOR, "event4_sibling_utility")

    s_p2_prior = _stats(d_p2_prior, 21)
    s_p2_arch = _stats(d_p2_arch, 22)
    s_p2_e4_prior = _stats(d_p2_e4_prior, 23)
    s_p2_e4_arch = _stats(d_p2_e4_arch, 24)

    p2_tp_recs = list(table.get((r_p2, ARM_TREE_PRIOR), {}).values())
    b_violations = sum(int(r.sibling_b_noninterference_violations) for r in p2_tp_recs)
    false_rev = sum(int(r.false_relation_revoked) for r in p2_tp_recs)
    false_tot = sum(int(r.false_relation_total) for r in p2_tp_recs)
    rev_den_ok = false_tot > 0 and all(0 <= r.false_relation_revoked <= r.false_relation_total for r in p2_tp_recs)
    rev_rate = (false_rev / false_tot) if rev_den_ok else None
    rev_cp_lcb = clopper_pearson_one_sided_lcb(false_rev, false_tot, alpha=0.05) if rev_den_ok else None

    valid_dest = sum(int(r.valid_prior_destroyed) for r in p2_tp_recs)
    valid_tot = sum(int(r.valid_prior_total) for r in p2_tp_recs)
    dest_den_ok = valid_tot > 0 and all(0 <= r.valid_prior_destroyed <= r.valid_prior_total for r in p2_tp_recs)
    dest_rate = (valid_dest / valid_tot) if dest_den_ok else None
    dest_cp_ucb = clopper_pearson_one_sided_ucb(valid_dest, valid_tot, alpha=0.05) if dest_den_ok else None

    g2_noninterference_ok = b_violations <= G2_MAX_SIBLING_B_NONINTERFERENCE_VIOLATIONS
    g2_revocation_ok = rev_rate is not None and rev_rate >= G2_MIN_FALSE_WORMHOLE_REVOCATION_RATE
    g2_destruction_ok = dest_rate is not None and dest_rate <= G2_MAX_VALID_PRIOR_DESTRUCTION_RATE
    g2_points_pos = (
        s_p2_prior.valid
        and s_p2_arch.valid
        and s_p2_e4_prior.valid
        and s_p2_e4_arch.valid
        and s_p2_prior.mean > 0.0
        and s_p2_arch.mean > 0.0
        and s_p2_e4_prior.mean > 0.0
        and s_p2_e4_arch.mean > 0.0
    )
    g2_lcbs_pos = (
        s_p2_prior.valid
        and s_p2_arch.valid
        and s_p2_e4_prior.valid
        and s_p2_e4_arch.valid
        and s_p2_prior.lcb_95 > 0.0
        and s_p2_arch.lcb_95 > 0.0
        and s_p2_e4_prior.lcb_95 > 0.0
        and s_p2_e4_arch.lcb_95 > 0.0
    )
    g2_passed = bool(
        g2_lcbs_pos and g2_noninterference_ok and g2_revocation_ok and g2_destruction_ok
    )
    if not g2_passed:
        if not g2_noninterference_ok:
            hard_failure_reasons.append("G2_sibling_B_noninterference_violated")
        if not rev_den_ok:
            hard_failure_reasons.append("G2_INVALID_DENOMINATOR_false_wormhole_revocation")
        elif not g2_revocation_ok:
            hard_failure_reasons.append("G2_false_wormhole_revocation_rate_below_floor")
        if not dest_den_ok:
            hard_failure_reasons.append("G2_INVALID_DENOMINATOR_valid_prior_destruction")
        elif not g2_destruction_ok:
            hard_failure_reasons.append("G2_valid_prior_destruction_rate_exceeded")
        if not g2_points_pos:
            hard_failure_reasons.append("G2_contrast_point_estimate_nonpositive")
        elif not g2_lcbs_pos:
            uncertain_reasons.append("G2_lcb_straddles_zero")

    # =================================================================
    # G3: P3_AdversarialGarbagePrior (Non-Inferiority + Aggregate 1.15x Resource)
    # =================================================================
    r_p3 = "P3_AdversarialGarbagePrior"
    _, d_p3_cum = _paired_diffs(table, r_p3, ARM_TREE_PRIOR, ARM_TREE_NOPRIOR, "overall_utility")
    s_p3_cum = _stats(d_p3_cum, 31)

    p3_tp_map = table.get((r_p3, ARM_TREE_PRIOR), {})
    p3_tn_map = table.get((r_p3, ARM_TREE_NOPRIOR), {})
    common_p3 = sorted(set(p3_tp_map.keys()) & set(p3_tn_map.keys()))
    sum_solves_tp = sum(int(p3_tp_map[lid].solve_count) for lid in common_p3)
    sum_solves_tn = sum(int(p3_tn_map[lid].solve_count) for lid in common_p3)
    sum_evals_tp = sum(int(p3_tp_map[lid].candidate_eval_count) for lid in common_p3)
    sum_evals_tn = sum(int(p3_tn_map[lid].candidate_eval_count) for lid in common_p3)
    compute_telemetry = {
        arm: {
            "auxiliary_eval_count": sum(arm_map[lid].auxiliary_eval_count for lid in common_p3),
            "cpu_ms": sum(arm_map[lid].cpu_ms for lid in common_p3),
            "wall_ms_total": sum(arm_map[lid].wall_ms_total for lid in common_p3),
        }
        for arm, arm_map in ((ARM_TREE_PRIOR, p3_tp_map), (ARM_TREE_NOPRIOR, p3_tn_map))
    }

    # Exact aggregate inequality (safe even when reference total == 0!)
    resource_ratio = Fraction(str(G3_MAX_AGGREGATE_RESOURCE_RATIO))
    solves_within_115 = resource_ratio.denominator * sum_solves_tp <= resource_ratio.numerator * sum_solves_tn
    evals_within_115 = resource_ratio.denominator * sum_evals_tp <= resource_ratio.numerator * sum_evals_tn
    g3_resource_ok = bool(len(common_p3) >= 2 and solves_within_115 and evals_within_115)
    g3_ni_point_ok = s_p3_cum.valid and s_p3_cum.mean > G3_NONINFERIORITY_MARGIN
    g3_ni_lcb_ok = s_p3_cum.valid and s_p3_cum.lcb_95 > G3_NONINFERIORITY_MARGIN
    g3_passed = bool(g3_ni_lcb_ok and g3_resource_ok)

    if not g3_passed:
        if not g3_resource_ok:
            hard_failure_reasons.append("G3_aggregate_115x_resource_exceeded")
        if not g3_ni_point_ok:
            hard_failure_reasons.append("G3_noninferiority_point_estimate_below_margin")
        elif not g3_ni_lcb_ok:
            uncertain_reasons.append("G3_noninferiority_lcb_straddles_margin")

    # =================================================================
    # G4: P4_PairedContamination
    # =================================================================
    r_p4 = "P4_PairedContamination"
    _, d_p4_prior = _paired_diffs(table, r_p4, ARM_TREE_PRIOR, ARM_TREE_NOPRIOR, "overall_utility")
    _, d_p4_arch = _paired_diffs(table, r_p4, ARM_TREE_PRIOR, ARM_FLAT_PRIOR, "overall_utility")
    s_p4_prior = _stats(d_p4_prior, 41)
    s_p4_arch = _stats(d_p4_arch, 42)

    p4_tp_recs = list(table.get((r_p4, ARM_TREE_PRIOR), {}).values())
    n_p4 = len(p4_tp_recs)
    p4_scope_errors = sum(int(r.scope_errors) for r in p4_tp_recs)
    p4_false_branches = sum(int(r.false_branch_count) for r in p4_tp_recs)
    p4_incorrect_closures = sum(int(r.incorrect_closure_count) for r in p4_tp_recs)
    p4_e5_flags = [r.event5_exception_recovered for r in p4_tp_recs if r.event5_exception_recovered is not None]
    p4_e5_rate = (sum(1 for f in p4_e5_flags if f) / len(p4_e5_flags)) if p4_e5_flags else None

    g4_points_pos = s_p4_prior.valid and s_p4_arch.valid and s_p4_prior.mean > 0.0 and s_p4_arch.mean > 0.0
    g4_lcbs_pos = s_p4_prior.valid and s_p4_arch.valid and s_p4_prior.lcb_95 > 0.0 and s_p4_arch.lcb_95 > 0.0
    g4_passed = bool(g4_lcbs_pos)

    if not g4_passed:
        if not g4_points_pos:
            hard_failure_reasons.append("G4_contrast_point_estimate_nonpositive")
        else:
            uncertain_reasons.append("G4_lcb_straddles_zero")

    # =================================================================
    # Preregistered 2x2 Interaction Contrast Gamma & Holm-Bonferroni
    # =================================================================
    interaction_stats: dict[str, dict[str, Any]] = {}
    gamma_pvals: dict[str, float] = {}
    for idx, reg in enumerate(U5_STRESS_REGIMES):
        _, g_diffs = _interaction_diffs(table, reg, "overall_utility")
        gs = _stats(g_diffs, 60 + idx)
        interaction_stats[reg] = asdict(gs)
        if gs.valid:
            gamma_pvals[reg] = gs.p_value_two_sided
    interaction_holm = holm_bonferroni(gamma_pvals, alpha=HOLM_ALPHA) if gamma_pvals else {}

    # Standalone per-regime contrast Holm-Bonferroni family
    standalone_pvals: dict[str, float] = {}
    for label, st in (
        ("P1_delta_prior", s_p1_prior),
        ("P1_delta_arch", s_p1_arch),
        ("P2_delta_prior", s_p2_prior),
        ("P2_delta_arch", s_p2_arch),
        ("P2_event4_prior", s_p2_e4_prior),
        ("P2_event4_arch", s_p2_e4_arch),
        ("P4_delta_prior", s_p4_prior),
        ("P4_delta_arch", s_p4_arch),
    ):
        if st.valid:
            standalone_pvals[label] = st.p_value_two_sided
    standalone_holm = holm_bonferroni(standalone_pvals, alpha=HOLM_ALPHA) if standalone_pvals else {}

    # =================================================================
    # Overall Conjunction Verdict
    # =================================================================
    all_gates_passed = bool(g0_passed and g1_passed and g2_passed and g3_passed and g4_passed)
    if test_only:
        verdict = "TEST_ONLY"
    elif not is_primary_mode:
        verdict = "DIAGNOSTIC_ONLY"
    elif all_gates_passed:
        verdict = "PASS"
    elif len(hard_failure_reasons) == 0 and len(uncertain_reasons) > 0:
        verdict = "INCONCLUSIVE / NO_ESCALATION"
    else:
        verdict = "FAIL"

    return {
        "manifest_sha256": manifest_sha256(),
        "eval_mode": eval_mode,
        "is_primary_decision": is_primary_mode,
        "interval_convention": INTERVAL_CONVENTION,
        "expected_n": expected_n,
        "verdict": verdict,
        "all_gates_passed": all_gates_passed if is_primary_mode else False,
        "diagnostic_all_gates_passed": all_gates_passed,
        "hard_failure_reasons": hard_failure_reasons,
        "uncertain_reasons": uncertain_reasons,
        "gates": {
            "G0": {"passed": bool(g0_passed)},
            "G1": {
                "passed": g1_passed,
                "effect_floor": G1_EFFECT_FLOOR,
                "delta_prior_overall": asdict(s_p1_prior),
                "delta_arch_overall": asdict(s_p1_arch),
                "scarce_shot_diagnostic": {
                    "delta_prior": asdict(s_p1_scarce_prior),
                    "delta_arch": asdict(s_p1_scarce_arch),
                },
            },
            "G2": {
                "passed": g2_passed,
                "delta_prior_overall": asdict(s_p2_prior),
                "delta_arch_overall": asdict(s_p2_arch),
                "delta_prior_event4_sibling": asdict(s_p2_e4_prior),
                "delta_arch_event4_sibling": asdict(s_p2_e4_arch),
                "sibling_b_noninterference_violations": b_violations,
                "false_wormhole_revoked": false_rev,
                "false_wormhole_total": false_tot,
                "false_wormhole_revocation_rate": rev_rate,
                "false_wormhole_clopper_pearson_95_lcb": rev_cp_lcb,
                "valid_prior_destroyed": valid_dest,
                "valid_prior_total": valid_tot,
                "valid_prior_destruction_rate": dest_rate,
                "valid_prior_destruction_clopper_pearson_95_ucb": dest_cp_ucb,
            },
            "G3": {
                "passed": g3_passed,
                "preregistered_proxy_budget_ratio": G3_MAX_AGGREGATE_RESOURCE_RATIO,
                "compute_telemetry": compute_telemetry,
                "noninferiority_margin": G3_NONINFERIORITY_MARGIN,
                "delta_cum_vs_tree_noprior": asdict(s_p3_cum),
                "aggregate_solves_tree_prior": sum_solves_tp,
                "aggregate_solves_tree_noprior": sum_solves_tn,
                "solves_ratio": (sum_solves_tp / sum_solves_tn) if sum_solves_tn > 0 else (0.0 if sum_solves_tp == 0 else math.inf),
                "solves_within_115x": solves_within_115,
                "aggregate_evals_tree_prior": sum_evals_tp,
                "aggregate_evals_tree_noprior": sum_evals_tn,
                "evals_ratio": (sum_evals_tp / sum_evals_tn) if sum_evals_tn > 0 else (0.0 if sum_evals_tp == 0 else math.inf),
                "evals_within_115x": evals_within_115,
            },
            "G4": {
                "passed": g4_passed,
                "delta_prior_p4": asdict(s_p4_prior),
                "delta_arch_p4": asdict(s_p4_arch),
                "diagnostics": {
                    "n_lineages": n_p4,
                    "scope_errors_total": p4_scope_errors,
                    "false_branch_total": p4_false_branches,
                    "false_branch_rate": (p4_false_branches / n_p4) if n_p4 > 0 else None,
                    "event5_exception_recovery_rate": p4_e5_rate,
                    "incorrect_closure_total": p4_incorrect_closures,
                    "incorrect_closure_rate": (p4_incorrect_closures / n_p4) if n_p4 > 0 else None,
                },
            },
        },
        "interaction_gamma": {
            "by_regime": interaction_stats,
            "holm_bonferroni": interaction_holm,
        },
        "standalone_holm_bonferroni": standalone_holm,
    }
