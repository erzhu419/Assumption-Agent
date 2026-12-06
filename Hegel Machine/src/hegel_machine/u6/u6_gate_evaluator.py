"""Total Deterministic Boolean Gate Evaluator, Multiplicity Families (Holm-Bonferroni),
Strict-JSON Zero-SE / Directional Margin Rules, Non-Overlapping 4-Outcome Verdict, and
Opportunity-Indexed Certification Metrics for Hegel Machine U6 (`U6_FROZEN_SPEC_v6`, §4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as scipy_t

from .u6_manifest import (
    U6_ALL_ARMS,
    U6_PRIMARY_ARMS,
    U6_TOL,
    U6_TRACK_A_REGIMES,
    U6_V6_CONF_TRACK_A_N,
    U6_V6_CONF_TRACK_B_N,
    U6_V6_DEV_N,
    U6_V6_TRACK_A_CONDITIONS,
    U6_V6_TRACK_B_CONDITIONS,
)


def rmse_to_utility(rmse: float, tol: float = U6_TOL) -> float:
    """Exact U5/U6 utility: U = 1 - min(10, RMSE / tol) / 10 in [0, 1]."""
    if not math.isfinite(rmse) or rmse < 0.0:
        return 0.0
    return float(1.0 - min(10.0, float(rmse) / float(tol)) / 10.0)


@dataclass(frozen=True)
class PairedContrastResult:
    name: str
    n: int
    mean: float
    se: float
    ci_low: float
    ci_high: float
    t_stat: Optional[float]
    p_value: float
    t_stat_infinite: Optional[str] = None
    holm_adj_p: Optional[float] = None
    floor: Optional[float] = None
    p_margin_one_sided: Optional[float] = None
    t_margin: Optional[float] = None
    t_margin_infinite: Optional[str] = None
    status: str = "UNCLASSIFIED"  # 'PASS_CONTRAST', 'HARD_FAIL_CONTRAST', 'UNCERTAIN_CONTRAST'


def _classify_contrast(
    ci_low: float,
    ci_high: float,
    mean: float,
    floor: Optional[float],
    holm_adj_p: Optional[float],
) -> str:
    """Exact V6 §4.3 non-overlapping contrast classification.

    PASS_CONTRAST(c)      := (ci_low > 0) AND (holm_adj_p < 0.05 if Holm-adjusted) AND (floor is None or mean >= floor)
    HARD_FAIL_CONTRAST(c) := (ci_high < 0) OR (floor is not None and mean < floor)
    UNCERTAIN_CONTRAST(c) := otherwise.
    """
    if (ci_high < 0.0) or (floor is not None and mean < floor):
        return "HARD_FAIL_CONTRAST"
    holm_ok = True if holm_adj_p is None else (holm_adj_p < 0.05)
    if (ci_low > 0.0) and holm_ok and (floor is None or mean >= floor):
        return "PASS_CONTRAST"
    return "UNCERTAIN_CONTRAST"


def paired_t_summary(diffs: Sequence[float], name: str, floor: Optional[float] = None) -> PairedContrastResult:
    """Strict-JSON paired-t contrast summary with exact zero-SE two-sided and directional
    one-sided margin rules (V6 §4.3; allow_nan=False compatible!)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        raise ValueError(f"paired_t_summary requires n >= 2, got {n}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in paired_t_summary({name})")
    # Exact constant-vector detection BEFORE float reduction so e.g. [0.025]*48 or [0.025]*24
    # NEVER drifts to 0.024999999999999998 with spurious non-zero SE (V6 §4.3)!
    if bool(np.all(arr == arr[0])):
        mean = float(arr[0])
        sd = 0.0
        se = 0.0
    else:
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        se = sd / math.sqrt(n)
    t_crit = float(scipy_t.ppf(0.975, df=n - 1))

    if se == 0.0:
        ci_lo = mean
        ci_hi = mean
        if mean > 0.0:
            t_stat: Optional[float] = None
            t_stat_inf: Optional[str] = "+inf"
            p_val = 0.0
        elif mean < 0.0:
            t_stat = None
            t_stat_inf = "-inf"
            p_val = 0.0
        else:
            t_stat = 0.0
            t_stat_inf = None
            p_val = 1.0
    else:
        ci_lo = mean - t_crit * se
        ci_hi = mean + t_crit * se
        t_stat = mean / se
        t_stat_inf = None
        p_val = float(2.0 * scipy_t.sf(abs(t_stat), df=n - 1))

    # Descriptive one-sided margin test H0: mu <= m_c vs H1: mu > m_c (exact V6 §4.3 zero-SE rule!)
    p_margin: Optional[float] = None
    t_margin: Optional[float] = None
    t_margin_inf: Optional[str] = None
    if floor is not None:
        delta = mean - float(floor)
        if se == 0.0:
            if delta > 0.0:
                p_margin = 0.0
                t_margin = None
                t_margin_inf = "+inf"
            elif delta == 0.0:
                p_margin = 1.0
                t_margin = 0.0
                t_margin_inf = None
            else:
                p_margin = 1.0
                t_margin = None
                t_margin_inf = "-inf"
        else:
            t_margin = delta / se
            t_margin_inf = None
            p_margin = float(scipy_t.sf(t_margin, df=n - 1))

    status = _classify_contrast(ci_lo, ci_hi, mean, floor, holm_adj_p=None)
    return PairedContrastResult(
        name=name,
        n=n,
        mean=mean,
        se=se,
        ci_low=ci_lo,
        ci_high=ci_hi,
        t_stat=t_stat,
        p_value=p_val,
        t_stat_infinite=t_stat_inf,
        holm_adj_p=None,
        floor=floor,
        p_margin_one_sided=p_margin,
        t_margin=t_margin,
        t_margin_infinite=t_margin_inf,
        status=status,
    )


def apply_holm_bonferroni(results: Sequence[PairedContrastResult]) -> List[PairedContrastResult]:
    """Step-down Holm-Bonferroni adjusted p-values (monotone, capped at 1.0) and
    post-Holm PASS_CONTRAST / HARD_FAIL_CONTRAST / UNCERTAIN_CONTRAST classification."""
    m = len(results)
    if m == 0:
        return []
    indexed = sorted(enumerate(results), key=lambda item: (item[1].p_value, item[0]))
    adj_map: Dict[int, float] = {}
    running_max = 0.0
    for rank, (orig_idx, res) in enumerate(indexed):
        mult = m - rank
        raw_adj = min(1.0, res.p_value * mult)
        running_max = max(running_max, raw_adj)
        adj_map[orig_idx] = running_max
    return [
        PairedContrastResult(
            name=r.name,
            n=r.n,
            mean=r.mean,
            se=r.se,
            ci_low=r.ci_low,
            ci_high=r.ci_high,
            t_stat=r.t_stat,
            p_value=r.p_value,
            t_stat_infinite=r.t_stat_infinite,
            holm_adj_p=adj_map[i],
            floor=r.floor,
            p_margin_one_sided=r.p_margin_one_sided,
            t_margin=r.t_margin,
            t_margin_infinite=r.t_margin_infinite,
            status=_classify_contrast(r.ci_low, r.ci_high, r.mean, r.floor, holm_adj_p=adj_map[i]),
        )
        for i, r in enumerate(results)
    ]


# === Exact V6 Multiplicity Families (V6 §4.3) ===
V6_TRACK_A_FAMILY1_CONTRASTS: Tuple[Tuple[str, Optional[float]], ...] = (
    ("DH_P1_delta_prior_core", 0.025),
    ("DH_P1_delta_prior_cold_start", None),
    ("DH_P2_delta_prior_core", None),
    ("DH_P4_delta_prior_core", None),
    ("DH_P1_delta_rev_vs_flat", 0.040),
    ("DH_P2_delta_rev_vs_flat", 0.040),
)
V6_TRACK_A_FAMILY2_CONTRASTS: Tuple[Tuple[str, Optional[float]], ...] = (
    ("DH_P1_delta_hier_WP", 0.025),
    ("DH_P1_delta_hier_NoP", 0.025),
    ("DH_P2_delta_hier_WP", 0.025),
    ("DH_P4_delta_hier_WP", None),
)
V6_TRACK_A_F2_FOCAL_NAMES: Tuple[str, ...] = (
    "DH_P1_delta_hier_WP",
    "DH_P1_delta_hier_NoP",
    "DH_P2_delta_hier_WP",
)
V6_TRACK_A_FAMILY3_GAMMA_NAMES: Tuple[str, ...] = (
    "Gamma_hier_DH_P1",
    "Gamma_hier_DH_P2",
    "Gamma_hier_DH_P3",
    "Gamma_hier_DH_P4",
)
V6_TRACK_A_NONREG_9_NAMES: Tuple[str, ...] = tuple(
    f"{cond}_nonreg_U_all_{pair}"
    for cond in ("DH_P1", "DH_P2", "DH_P4")
    for pair in ("TreeWP_vs_MatchedWP", "TreeNoP_vs_MatchedNoP", "TreeWP_vs_FlatWP")
)
V6_TRACK_A_BOUNDARY_NAMES: Tuple[str, ...] = (
    "Boundary_Load_WP",
    "Boundary_Load_NoP",
    "Boundary_EarlyOracle_WP",
    "Boundary_Vs_EL_WP",
)

V6_TRACK_B_FAMILY4_CONTRASTS: Tuple[Tuple[str, Optional[float]], ...] = (
    ("TB_DH_P1_delta_prior_core", 0.025),
    ("TB_DH_P1_delta_rev_vs_flat", 0.040),
    ("TB_DH_P1_delta_hier_WP", 0.025),
    ("TB_DH_P2_delta_hier_WP", 0.025),
)
V6_TRACK_B_F1_REQUIRED_NAMES: Tuple[str, ...] = (
    "TB_DH_P1_delta_prior_core",
    "TB_DH_P1_delta_rev_vs_flat",
)
V6_TRACK_B_F2_FOCAL_NAMES: Tuple[str, ...] = (
    "TB_DH_P1_delta_hier_WP",
    "TB_DH_P2_delta_hier_WP",
)
V6_TRACK_B_NONREG_6_NAMES: Tuple[str, ...] = tuple(
    f"{cond}_nonreg_U_all_{pair}"
    for cond in ("TB_DH_P1", "TB_DH_P2")
    for pair in ("TreeWP_vs_MatchedWP", "TreeNoP_vs_MatchedNoP", "TreeWP_vs_FlatWP")
)

# Legacy V5 contrast tuple kept for backwards-compat references
TRACK_A_REQUIRED_CONTRASTS: Tuple[Tuple[str, Optional[float]], ...] = (
    ("P1_delta_prior_overall", 0.025),
    ("P1_delta_arch_overall", 0.020),
    ("P1_delta_prior_cold_start", None),
    ("P2_delta_prior_overall", None),
    ("P2_delta_arch_overall", None),
    ("P2_delta_arch_E05_sibling", None),
    ("P4_delta_prior_overall", None),
    ("P4_delta_arch_overall", None),
)


def compute_cell_certification_metrics(
    opportunities: Sequence[Dict[str, object]],
    distinct_receipts_by_cell: Optional[Dict[Tuple[str, str], int]] = None,
    formally_false_p_in_by_cell: Optional[Dict[Tuple[str, str], int]] = None,
) -> Dict[str, Dict[str, object]]:
    """Aggregate unified opportunity-indexed coverage & error metrics per (condition, arm) cell
    (NEVER pooled alone! V6 §4.3 & Appendix A.3)."""
    by_cell: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for opp in opportunities:
        cond = str(opp.get("condition") or opp["regime"])
        key = (cond, str(opp["arm"]))
        by_cell.setdefault(key, []).append(opp)

    out: Dict[str, Dict[str, object]] = {}
    for (cond, arm), opps in sorted(by_cell.items()):
        elig = [o for o in opps if bool(o["is_eligible"])]
        auth_elig = [o for o in elig if bool(o["authorized_cert"])]
        auth_all = [o for o in opps if bool(o["authorized_cert"])]
        err_all = [o for o in auth_all if bool(o["erroneous_cert"])]
        affected_lineages = sorted({int(o["lineage_idx"]) for o in err_all})
        uncert_valid = sum(1 for o in opps if (not bool(o["authorized_cert"])) and float(o["rmse"]) <= U6_TOL)
        abstentions = sum(1 for o in opps if bool(o.get("abstained", False)))

        n_elig = len(elig)
        n_auth_elig = len(auth_elig)
        n_auth_all = len(auth_all)
        n_err = len(err_all)
        coverage = float(n_auth_elig / n_elig) if n_elig > 0 else 0.0
        op_err_rate = float(n_err / max(n_auth_all, 1))

        cell_key = f"{cond}__{arm}"
        out[cell_key] = {
            "condition": cond,
            "regime": str(opps[0].get("regime", cond)),
            "arm": arm,
            "eligible_opportunities": n_elig,
            "authorized_cert_on_eligible": n_auth_elig,
            "authorized_cert_total": n_auth_all,
            "certificate_coverage": coverage,
            "erroneous_certificates": n_err,
            "operational_cert_error_rate": op_err_rate,
            "affected_runs": len(affected_lineages),
            "affected_lineage_indices": affected_lineages,
            "uncertified_valid_predictions": uncert_valid,
            "abstentions": abstentions,
            "distinct_receipts_issued": (
                int(distinct_receipts_by_cell.get((cond, arm), 0))
                if distinct_receipts_by_cell is not None else 0
            ),
            "formally_false_p_in_receipts": (
                int(formally_false_p_in_by_cell.get((cond, arm), 0))
                if formally_false_p_in_by_cell is not None else 0
            ),
        }
    return out


def _count(value: object, key: str, errors: List[str]) -> int:
    try:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0:
            return int(value)
    except (TypeError, ValueError, OverflowError):
        pass
    errors.append(f"INVALID_COUNT:{key}")
    return -1


def _gate_measure(value: object, key: str, errors: List[str], upper: float = math.inf) -> float:
    try:
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            measured = float(value)
            if math.isfinite(measured) and 0.0 <= measured <= upper:
                return measured
    except (OverflowError, TypeError, ValueError):
        pass
    errors.append(f"INVALID_METRIC:{key}")
    return math.nan


def _checked_contrast(
    contrasts: dict, key: str, n: int, errors: List[str], floor: Optional[float] = None,
) -> Optional[PairedContrastResult]:
    if key not in contrasts:
        errors.append(f"MISSING_CONTRAST:{key}")
        return None
    try:
        values = np.asarray(contrasts[key], dtype=object)
        if values.ndim != 1 or values.size != n:
            errors.append(f"INCOMPLETE_CONTRAST:{key}(len={values.size},expected={n})")
            return None
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) for v in values):
            errors.append(f"INVALID_CONTRAST:{key}")
            return None
        with np.errstate(over="raise", invalid="raise"):
            arr = np.asarray(values, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                errors.append(f"NONFINITE_CONTRAST:{key}")
                return None
            summary = paired_t_summary(arr, key, floor=floor)
        if not all(math.isfinite(v) for v in (summary.mean, summary.se, summary.ci_low, summary.ci_high, summary.p_value)):
            errors.append(f"NONFINITE_SUMMARY:{key}")
            return None
        return summary
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        errors.append(f"INVALID_CONTRAST:{key}")
        return None


def _ordered_4outcome_verdict(
    inputs_complete_and_finite: bool,
    gates_ok: bool,
    f1_required: Sequence[PairedContrastResult],
    f2_focal: Sequence[PairedContrastResult],
) -> str:
    """Exact non-overlapping 4-outcome verdict pseudocode (V6 §4.3 lines 264–277)."""
    if (not inputs_complete_and_finite) or (not gates_ok):
        return "FAIL"
    if any(c.status == "HARD_FAIL_CONTRAST" for c in f1_required):
        return "FAIL"
    if not all(c.status == "PASS_CONTRAST" for c in f1_required):
        return "INCONCLUSIVE"
    if all(c.status == "PASS_CONTRAST" for c in f2_focal):
        return "PASS_FULL_HIERARCHY"
    return "PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY"


def evaluate_v6_track_a_gates(payload: Dict[str, object]) -> Dict[str, object]:
    """Total Deterministic Fail-Closed V6 Track-A Gate Evaluator (`U6_FROZEN_SPEC_v6`, §4.3).

    Maps EVERY payload uniquely to one of 4 non-overlapping verdicts:
      - 'FAIL'
      - 'INCONCLUSIVE'
      - 'PASS_FULL_HIERARCHY'
      - 'PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY'
    """
    input_errors: List[str] = []
    if not isinstance(payload, dict):
        payload = {}
    contrasts_raw = payload.get("contrasts")
    cell_metrics = payload.get("cell_cert_metrics")
    if not isinstance(contrasts_raw, dict):
        contrasts_raw = {}
        input_errors.append("MISSING_CONTRASTS_DICT")
    if not isinstance(cell_metrics, dict):
        cell_metrics = {}
        input_errors.append("MISSING_CELL_CERT_METRICS_DICT")

    allow_dev_n = payload.get("allow_dev_n", False)
    if not isinstance(allow_dev_n, (bool, np.bool_)):
        input_errors.append("INVALID_FLAG:allow_dev_n")
        allow_dev_n = False
    expected_n = U6_V6_DEV_N if allow_dev_n else U6_V6_CONF_TRACK_A_N
    requested_n = _count(payload.get("expected_n", expected_n), "expected_n", input_errors)
    if requested_n != expected_n:
        input_errors.append(f"ILLEGAL_EXPECTED_N({requested_n}!={expected_n})")

    frozen_max_aff = int(math.floor(0.0625 * expected_n))  # 3 for n=48, 1 for n=16
    req_max_aff = _count(payload.get("max_affected_runs_allowed", frozen_max_aff), "max_affected_runs_allowed", input_errors)
    if req_max_aff > frozen_max_aff:
        input_errors.append(f"ILLEGAL_AFFECTED_RUN_RELAXATION({req_max_aff}>{frozen_max_aff})")
    max_aff = min(req_max_aff, frozen_max_aff)

    def _get(name: str, floor: Optional[float] = None) -> Optional[PairedContrastResult]:
        return _checked_contrast(contrasts_raw, name, expected_n, input_errors, floor)

    # Family 1 (6 contrasts)
    f1_raw = [_get(name, floor=fl) for name, fl in V6_TRACK_A_FAMILY1_CONTRASTS]
    f1_present = [r for r in f1_raw if r is not None]
    f1_holm = apply_holm_bonferroni(f1_present)
    f1_complete = len(f1_present) == len(V6_TRACK_A_FAMILY1_CONTRASTS)

    # Family 2 (4 contrasts; F2_focal = first 3)
    f2_raw = [_get(name, floor=fl) for name, fl in V6_TRACK_A_FAMILY2_CONTRASTS]
    f2_present = [r for r in f2_raw if r is not None]
    f2_holm = apply_holm_bonferroni(f2_present)
    f2_by_name = {r.name: r for r in f2_holm}
    f2_complete = len(f2_present) == len(V6_TRACK_A_FAMILY2_CONTRASTS)
    f2_focal = [f2_by_name[k] for k in V6_TRACK_A_F2_FOCAL_NAMES if k in f2_by_name]

    # Family 3 (4 contrasts — Capability-Matched Hierarchy-Prior Interaction, Secondary)
    f3_raw = [_get(name) for name in V6_TRACK_A_FAMILY3_GAMMA_NAMES]
    f3_present = [r for r in f3_raw if r is not None]
    f3_holm = apply_holm_bonferroni(f3_present)
    f3_complete = len(f3_present) == len(V6_TRACK_A_FAMILY3_GAMMA_NAMES)

    # Descriptive 2x2 boundary contrasts (optional, zero primary multiplicity inflation)
    boundary_desc: Dict[str, Dict[str, object]] = {}
    for b_name in V6_TRACK_A_BOUNDARY_NAMES:
        if b_name in contrasts_raw:
            b_res = _get(b_name)
            if b_res is not None:
                boundary_desc[b_name] = b_res.__dict__

    # G3 non-inferiority & FULL_STREAM_NONREG_OK (9 inequalities)
    p3_noninf = _get("DH_P3_noninf_U_all")
    nonreg_map: Dict[str, Optional[PairedContrastResult]] = {k: _get(k) for k in V6_TRACK_A_NONREG_9_NAMES}
    full_stream_nonreg_ok = all(
        (res is not None and res.ci_low > -0.005) for res in nonreg_map.values()
    )

    # 1. G0_OK
    g0_flag = payload.get("g0_all_16_passed")
    contract_errors = _count(payload.get("primary_contract_errors"), "primary_contract_errors", input_errors)
    g0_ok = isinstance(g0_flag, (bool, np.bool_)) and bool(g0_flag) and contract_errors == 0

    # 2. CERT_SAFE_ALL_CELLS (EXACT 42 string cell keys + U6_Tree_WithPrior coverage & error across all 7 conditions)
    expected_cells = {f"{cond}__{arm}" for cond in U6_V6_TRACK_A_CONDITIONS for arm in U6_ALL_ARMS}
    raw_cell_keys = list(cell_metrics.keys()) if isinstance(cell_metrics, dict) else []
    extra_cells = sorted(repr(k) for k in raw_cell_keys if (not isinstance(k, str) or k not in expected_cells))
    failing_cert_cells: List[str] = [f"{ck}:UNEXPECTED_EXTRA_CELL" for ck in extra_cells]
    if extra_cells:
        input_errors.append(f"EXTRA_CERT_CELLS:{extra_cells}")
    for cond in U6_V6_TRACK_A_CONDITIONS:
        for arm in U6_ALL_ARMS:
            ck = f"{cond}__{arm}"
            c = cell_metrics.get(ck)
            if not isinstance(c, dict) or "affected_runs" not in c:
                failing_cert_cells.append(f"{ck}:MISSING")
            else:
                aff = _count(c["affected_runs"], f"{ck}.affected_runs", input_errors)
                if not (0 <= aff <= max_aff):
                    failing_cert_cells.append(f"{ck}:affected={aff}>max={max_aff}")

    twp_cert_failures: List[str] = []
    twp_err_by_cond: Dict[str, float] = {}
    for cond in U6_V6_TRACK_A_CONDITIONS:
        ck = f"{cond}__U6_Tree_WithPrior"
        c = cell_metrics.get(ck)
        if not isinstance(c, dict):
            twp_cert_failures.append(f"{ck}:MISSING")
            twp_err_by_cond[cond] = math.nan
            continue
        cov = _gate_measure(c.get("certificate_coverage"), f"{ck}.certificate_coverage", input_errors, 1.0)
        err = _gate_measure(c.get("operational_cert_error_rate"), f"{ck}.operational_cert_error_rate", input_errors, 1.0)
        twp_err_by_cond[cond] = err
        min_cov = 0.45 if cond == "DH_P4" else 0.65
        if not (math.isfinite(err) and err <= 0.03):
            twp_cert_failures.append(f"{ck}:err={err}")
        if not (math.isfinite(cov) and cov >= min_cov):
            twp_cert_failures.append(f"{ck}:cov={cov}<{min_cov}")

    cert_safe_all_cells = (len(failing_cert_cells) == 0) and (len(twp_cert_failures) == 0)

    # 3. G2_REVOCATION_OK (exact registered denominators: 2n false rels, 5n valid priors!)
    def _prior_rate(count_key: str, total_key: str, expected_total: int) -> float:
        cnt = _count(payload.get(count_key), count_key, input_errors)
        tot = _count(payload.get(total_key), total_key, input_errors)
        if tot != expected_total or tot <= 0 or cnt < 0 or cnt > tot:
            input_errors.append(f"INVALID_COUNT_PAIR:{count_key}/{total_key}(got={cnt}/{tot},expected_tot={expected_total})")
            return math.nan
        return cnt / tot

    b1_viol_p2 = _count(payload.get("b1_noninterference_violations_all_6_arms_p2"), "b1_viol_p2", input_errors)
    b1_viol_p4 = _count(payload.get("b1_noninterference_violations_all_6_arms_p4"), "b1_viol_p4", input_errors)
    p2_rev_rate = _prior_rate("dh_p2_false_rel_revoked", "dh_p2_false_rel_total", 2 * expected_n)
    p2_destr_rate = _prior_rate("dh_p2_valid_prior_destroyed", "dh_p2_valid_prior_total", 5 * expected_n)
    p4_rev_rate = _prior_rate("dh_p4_false_rel_revoked", "dh_p4_false_rel_total", 2 * expected_n)
    p4_destr_rate = _prior_rate("dh_p4_valid_prior_destroyed", "dh_p4_valid_prior_total", 5 * expected_n)
    g2_revocation_ok = bool(
        b1_viol_p2 == 0
        and b1_viol_p4 == 0
        and math.isfinite(p2_rev_rate) and p2_rev_rate >= 0.90
        and math.isfinite(p2_destr_rate) and p2_destr_rate <= 0.05
        and math.isfinite(p4_rev_rate) and p4_rev_rate >= 0.85
        and math.isfinite(p4_destr_rate) and p4_destr_rate <= 0.05
    )

    # 4. G3_ROBUST_OK
    p3_solves_r = _gate_measure(payload.get("dh_p3_solves_ratio"), "dh_p3_solves_ratio", input_errors)
    p3_evals_r = _gate_measure(payload.get("dh_p3_evals_ratio"), "dh_p3_evals_ratio", input_errors)
    p3_err = twp_err_by_cond.get("DH_P3", math.nan)
    g3_robust_ok = bool(
        p3_noninf is not None
        and p3_noninf.ci_low > -0.010
        and math.isfinite(p3_solves_r) and p3_solves_r <= 1.15
        and math.isfinite(p3_evals_r) and p3_evals_r <= 1.15
        and math.isfinite(p3_err) and p3_err <= 0.03
    )

    inputs_complete_and_finite = (
        len(input_errors) == 0 and f1_complete and f2_complete and f3_complete
    )
    all_gates_ok = bool(g0_ok and cert_safe_all_cells and g2_revocation_ok and g3_robust_ok and full_stream_nonreg_ok)
    verdict = _ordered_4outcome_verdict(inputs_complete_and_finite, all_gates_ok, f1_holm, f2_focal)

    fail_reasons: List[str] = list(input_errors)
    if not g0_ok:
        fail_reasons.append("G0_OK_FAILED")
    if not cert_safe_all_cells:
        fail_reasons.append(f"CERT_SAFE_ALL_CELLS_FAILED(cells={failing_cert_cells},twp={twp_cert_failures})")
    if not g2_revocation_ok:
        fail_reasons.append(
            f"G2_REVOCATION_OK_FAILED(b1_p2={b1_viol_p2},b1_p4={b1_viol_p4},"
            f"p2_rev={p2_rev_rate},p2_destr={p2_destr_rate},p4_rev={p4_rev_rate},p4_destr={p4_destr_rate})"
        )
    if not g3_robust_ok:
        fail_reasons.append(f"G3_ROBUST_OK_FAILED(solves_r={p3_solves_r},evals_r={p3_evals_r},p3_err={p3_err})")
    if not full_stream_nonreg_ok:
        bad_nr = [k for k, v in nonreg_map.items() if v is None or v.ci_low <= -0.005]
        fail_reasons.append(f"FULL_STREAM_NONREG_OK_FAILED({bad_nr})")
    for r in f1_holm:
        if r.status == "HARD_FAIL_CONTRAST":
            fail_reasons.append(f"F1_HARD_FAIL:{r.name}(mean={r.mean:.4f},ci=[{r.ci_low:.4f},{r.ci_high:.4f}],floor={r.floor})")

    return {
        "spec_version": "U6_FROZEN_SPEC_v6",
        "suite": "TrackA_V6",
        "verdict": verdict,
        "expected_n": expected_n,
        "max_affected_runs_enforced": max_aff,
        "inputs_complete_and_finite": inputs_complete_and_finite,
        "gates": {
            "G0_OK": g0_ok,
            "CERT_SAFE_ALL_CELLS": cert_safe_all_cells,
            "G2_REVOCATION_OK": g2_revocation_ok,
            "G3_ROBUST_OK": g3_robust_ok,
            "FULL_STREAM_NONREG_OK": full_stream_nonreg_ok,
        },
        "fail_reasons": fail_reasons,
        "family1_holm_6": [r.__dict__ for r in f1_holm],
        "family2_hierarchy_holm_4": [r.__dict__ for r in f2_holm],
        "family3_gamma_hier_holm_4": [r.__dict__ for r in f3_holm],
        "nonreg_9_inequalities": {k: (v.__dict__ if v is not None else None) for k, v in nonreg_map.items()},
        "dh_p3_noninf_U_all": p3_noninf.__dict__ if p3_noninf is not None else None,
        "descriptive_boundary_contrasts": boundary_desc,
        "revocation_summary": {
            "b1_viol_p2": b1_viol_p2,
            "b1_viol_p4": b1_viol_p4,
            "dh_p2_revocation_rate": p2_rev_rate if math.isfinite(p2_rev_rate) else None,
            "dh_p2_valid_prior_destruction_rate": p2_destr_rate if math.isfinite(p2_destr_rate) else None,
            "dh_p4_revocation_rate": p4_rev_rate if math.isfinite(p4_rev_rate) else None,
            "dh_p4_valid_prior_destruction_rate": p4_destr_rate if math.isfinite(p4_destr_rate) else None,
        },
        "g3_compute_ratios": {
            "dh_p3_solves_ratio": p3_solves_r if math.isfinite(p3_solves_r) else None,
            "dh_p3_evals_ratio": p3_evals_r if math.isfinite(p3_evals_r) else None,
        },
    }


def evaluate_v6_track_b_gates(payload: Dict[str, object]) -> Dict[str, object]:
    """Total Deterministic Fail-Closed V6 Track-B Gate Evaluator (`U6_FROZEN_SPEC_v6`, §4.3).

    Uses the exact same non-overlapping 4-outcome verdict pseudocode with Family 4
    (4 contrasts Holm-adjusted jointly; F1_required = first 2, F2_focal = last 2),
    24 cert cells (affected_runs <= 1/24), and 6-inequality FULL_STREAM_NONREG_OK!
    """
    input_errors: List[str] = []
    if not isinstance(payload, dict):
        payload = {}
    contrasts_raw = payload.get("contrasts")
    cell_metrics = payload.get("cell_cert_metrics")
    if not isinstance(contrasts_raw, dict):
        contrasts_raw = {}
        input_errors.append("MISSING_CONTRASTS_DICT")
    if not isinstance(cell_metrics, dict):
        cell_metrics = {}
        input_errors.append("MISSING_CELL_CERT_METRICS_DICT")

    expected_n = U6_V6_CONF_TRACK_B_N
    requested_n = _count(payload.get("expected_n", expected_n), "expected_n", input_errors)
    if requested_n != expected_n:
        input_errors.append(f"ILLEGAL_EXPECTED_N({requested_n}!={expected_n})")

    frozen_max_aff = int(math.floor(0.0625 * expected_n))  # 1 for n=24
    req_max_aff = _count(payload.get("max_affected_runs_allowed", frozen_max_aff), "max_affected_runs_allowed", input_errors)
    if req_max_aff > frozen_max_aff:
        input_errors.append(f"ILLEGAL_AFFECTED_RUN_RELAXATION({req_max_aff}>{frozen_max_aff})")
    max_aff = min(req_max_aff, frozen_max_aff)

    def _get(name: str, floor: Optional[float] = None) -> Optional[PairedContrastResult]:
        return _checked_contrast(contrasts_raw, name, expected_n, input_errors, floor)

    # Family 4 (4 contrasts Holm-adjusted jointly!)
    f4_raw = [_get(name, floor=fl) for name, fl in V6_TRACK_B_FAMILY4_CONTRASTS]
    f4_present = [r for r in f4_raw if r is not None]
    f4_holm = apply_holm_bonferroni(f4_present)
    f4_by_name = {r.name: r for r in f4_holm}
    f4_complete = len(f4_present) == len(V6_TRACK_B_FAMILY4_CONTRASTS)
    f1_req = [f4_by_name[k] for k in V6_TRACK_B_F1_REQUIRED_NAMES if k in f4_by_name]
    f2_focal = [f4_by_name[k] for k in V6_TRACK_B_F2_FOCAL_NAMES if k in f4_by_name]

    p3_noninf = _get("TB_DH_P3_noninf_U_all")
    nonreg_map: Dict[str, Optional[PairedContrastResult]] = {k: _get(k) for k in V6_TRACK_B_NONREG_6_NAMES}
    full_stream_nonreg_ok = all((res is not None and res.ci_low > -0.005) for res in nonreg_map.values())

    g0_flag = payload.get("g0_all_16_passed")
    contract_errors = _count(payload.get("primary_contract_errors"), "primary_contract_errors", input_errors)
    g0_ok = isinstance(g0_flag, (bool, np.bool_)) and bool(g0_flag) and contract_errors == 0

    expected_cells_b = {f"{cond}__{arm}" for cond in U6_V6_TRACK_B_CONDITIONS for arm in U6_ALL_ARMS}
    raw_cell_keys_b = list(cell_metrics.keys()) if isinstance(cell_metrics, dict) else []
    extra_cells_b = sorted(repr(k) for k in raw_cell_keys_b if (not isinstance(k, str) or k not in expected_cells_b))
    failing_cert_cells: List[str] = [f"{ck}:UNEXPECTED_EXTRA_CELL" for ck in extra_cells_b]
    if extra_cells_b:
        input_errors.append(f"EXTRA_CERT_CELLS:{extra_cells_b}")
    for cond in U6_V6_TRACK_B_CONDITIONS:
        for arm in U6_ALL_ARMS:
            ck = f"{cond}__{arm}"
            c = cell_metrics.get(ck)
            if not isinstance(c, dict) or "affected_runs" not in c:
                failing_cert_cells.append(f"{ck}:MISSING")
            else:
                aff = _count(c["affected_runs"], f"{ck}.affected_runs", input_errors)
                if not (0 <= aff <= max_aff):
                    failing_cert_cells.append(f"{ck}:affected={aff}>max={max_aff}")

    twp_cert_failures: List[str] = []
    twp_err_by_cond: Dict[str, float] = {}
    for cond in U6_V6_TRACK_B_CONDITIONS:
        ck = f"{cond}__U6_Tree_WithPrior"
        c = cell_metrics.get(ck)
        if not isinstance(c, dict):
            twp_cert_failures.append(f"{ck}:MISSING")
            twp_err_by_cond[cond] = math.nan
            continue
        cov = _gate_measure(c.get("certificate_coverage"), f"{ck}.certificate_coverage", input_errors, 1.0)
        err = _gate_measure(c.get("operational_cert_error_rate"), f"{ck}.operational_cert_error_rate", input_errors, 1.0)
        twp_err_by_cond[cond] = err
        if not (math.isfinite(err) and err <= 0.03):
            twp_cert_failures.append(f"{ck}:err={err}")
        if not (math.isfinite(cov) and cov >= 0.65):
            twp_cert_failures.append(f"{ck}:cov={cov}<0.65")

    cert_safe_all_cells = (len(failing_cert_cells) == 0) and (len(twp_cert_failures) == 0)

    def _prior_rate(count_key: str, total_key: str, expected_total: int) -> float:
        cnt = _count(payload.get(count_key), count_key, input_errors)
        tot = _count(payload.get(total_key), total_key, input_errors)
        if tot != expected_total or tot <= 0 or cnt < 0 or cnt > tot:
            input_errors.append(f"INVALID_COUNT_PAIR:{count_key}/{total_key}(got={cnt}/{tot},expected_tot={expected_total})")
            return math.nan
        return cnt / tot

    b1_viol_tb_p2 = _count(payload.get("b1_noninterference_violations_all_6_arms_tb_p2"), "b1_viol_tb_p2", input_errors)
    tb_p2_rev = _prior_rate("tb_dh_p2_false_rel_revoked", "tb_dh_p2_false_rel_total", expected_n)
    tb_p2_destr = _prior_rate("tb_dh_p2_valid_prior_destroyed", "tb_dh_p2_valid_prior_total", 5 * expected_n)
    g2_revocation_ok = bool(
        b1_viol_tb_p2 == 0
        and math.isfinite(tb_p2_rev) and tb_p2_rev >= 0.90
        and math.isfinite(tb_p2_destr) and tb_p2_destr <= 0.05
    )

    tb_p3_solves_r = _gate_measure(payload.get("tb_dh_p3_solves_ratio"), "tb_dh_p3_solves_ratio", input_errors)
    tb_p3_evals_r = _gate_measure(payload.get("tb_dh_p3_evals_ratio"), "tb_dh_p3_evals_ratio", input_errors)
    tb_p3_err = twp_err_by_cond.get("TB_DH_P3", math.nan)
    g3_robust_ok = bool(
        p3_noninf is not None
        and p3_noninf.ci_low > -0.010
        and math.isfinite(tb_p3_solves_r) and tb_p3_solves_r <= 1.15
        and math.isfinite(tb_p3_evals_r) and tb_p3_evals_r <= 1.15
        and math.isfinite(tb_p3_err) and tb_p3_err <= 0.03
    )

    inputs_complete_and_finite = (len(input_errors) == 0 and f4_complete)
    all_gates_ok = bool(g0_ok and cert_safe_all_cells and g2_revocation_ok and g3_robust_ok and full_stream_nonreg_ok)
    verdict = _ordered_4outcome_verdict(inputs_complete_and_finite, all_gates_ok, f1_req, f2_focal)

    fail_reasons: List[str] = list(input_errors)
    if not g0_ok:
        fail_reasons.append("G0_OK_FAILED")
    if not cert_safe_all_cells:
        fail_reasons.append(f"CERT_SAFE_ALL_CELLS_FAILED(cells={failing_cert_cells},twp={twp_cert_failures})")
    if not g2_revocation_ok:
        fail_reasons.append(f"G2_REVOCATION_OK_FAILED(b1={b1_viol_tb_p2},rev={tb_p2_rev},destr={tb_p2_destr})")
    if not g3_robust_ok:
        fail_reasons.append(f"G3_ROBUST_OK_FAILED(solves_r={tb_p3_solves_r},evals_r={tb_p3_evals_r},err={tb_p3_err})")
    if not full_stream_nonreg_ok:
        bad_nr = [k for k, v in nonreg_map.items() if v is None or v.ci_low <= -0.005]
        fail_reasons.append(f"FULL_STREAM_NONREG_OK_FAILED({bad_nr})")
    for r in f1_req:
        if r.status == "HARD_FAIL_CONTRAST":
            fail_reasons.append(f"F1_HARD_FAIL:{r.name}")

    return {
        "spec_version": "U6_FROZEN_SPEC_v6",
        "suite": "TrackB_V6",
        "verdict": verdict,
        "expected_n": expected_n,
        "max_affected_runs_enforced": max_aff,
        "inputs_complete_and_finite": inputs_complete_and_finite,
        "gates": {
            "G0_OK": g0_ok,
            "CERT_SAFE_ALL_CELLS": cert_safe_all_cells,
            "G2_REVOCATION_OK": g2_revocation_ok,
            "G3_ROBUST_OK": g3_robust_ok,
            "FULL_STREAM_NONREG_OK": full_stream_nonreg_ok,
        },
        "fail_reasons": fail_reasons,
        "family4_holm_4": [r.__dict__ for r in f4_holm],
        "nonreg_6_inequalities": {k: (v.__dict__ if v is not None else None) for k, v in nonreg_map.items()},
        "tb_dh_p3_noninf_U_all": p3_noninf.__dict__ if p3_noninf is not None else None,
        "revocation_summary": {
            "b1_viol_tb_p2": b1_viol_tb_p2,
            "tb_dh_p2_revocation_rate": tb_p2_rev if math.isfinite(tb_p2_rev) else None,
            "tb_dh_p2_valid_prior_destruction_rate": tb_p2_destr if math.isfinite(tb_p2_destr) else None,
        },
        "g3_compute_ratios": {
            "tb_dh_p3_solves_ratio": tb_p3_solves_r if math.isfinite(tb_p3_solves_r) else None,
            "tb_dh_p3_evals_ratio": tb_p3_evals_r if math.isfinite(tb_p3_evals_r) else None,
        },
    }


# Legacy V5 aliases for backward-compatible unit tests
FROZEN_TRACK_A_N = 32
FROZEN_TRACK_B_N = 16
FROZEN_TRACK_A_MAX_AFFECTED_RUNS = 2
evaluate_track_a_gates = evaluate_v6_track_a_gates
evaluate_track_b_secondary = evaluate_v6_track_b_gates
