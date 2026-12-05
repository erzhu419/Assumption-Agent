"""Total Deterministic Boolean Gate Evaluator, Multiplicity Families (Holm + IUT),
and Opportunity-Indexed Certification Metrics for Hegel Machine U6
(`U6_FROZEN_SPEC_v5`, Appendix A.3, B.7, C.3, D.1–D.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as scipy_t

from .u6_manifest import U6_ALL_ARMS, U6_PRIMARY_ARMS, U6_TOL, U6_TRACK_A_REGIMES, U6_TRACK_B_REGIMES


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
    t_stat: float
    p_value: float
    holm_adj_p: Optional[float] = None
    floor: Optional[float] = None
    status: str = "UNCLASSIFIED"  # 'PASS_CONTRAST', 'HARD_FAIL_CONTRAST', 'UNCERTAIN_CONTRAST'


def paired_t_summary(diffs: Sequence[float], name: str, floor: Optional[float] = None) -> PairedContrastResult:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        raise ValueError(f"paired_t_summary requires n >= 2, got {n}")
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(scipy_t.ppf(0.975, df=n - 1))
    if se == 0.0:
        ci_lo = mean
        ci_hi = mean
        if mean > 0.0:
            t_stat = math.inf
            p_val = 0.0
        elif mean < 0.0:
            t_stat = -math.inf
            p_val = 0.0
        else:
            t_stat = 0.0
            p_val = 1.0
    else:
        ci_lo = mean - t_crit * se
        ci_hi = mean + t_crit * se
        t_stat = mean / se
        p_val = float(2.0 * scipy_t.sf(abs(t_stat), df=n - 1))

    # Exact total 3-way partition (Appendix D.2):
    # HARD_FAIL_CONTRAST: (U_c < 0) OR (floor is not None and mean < floor)
    # PASS_CONTRAST:      (L_c > 0) AND (floor is None or mean >= floor)
    # UNCERTAIN_CONTRAST: (L_c <= 0 <= U_c) AND (floor is None or mean >= floor)
    if (ci_hi < 0.0) or (floor is not None and mean < floor):
        status = "HARD_FAIL_CONTRAST"
    elif (ci_lo > 0.0) and (floor is None or mean >= floor):
        status = "PASS_CONTRAST"
    else:
        status = "UNCERTAIN_CONTRAST"

    return PairedContrastResult(
        name=name,
        n=n,
        mean=mean,
        se=se,
        ci_low=ci_lo,
        ci_high=ci_hi,
        t_stat=t_stat,
        p_value=p_val,
        holm_adj_p=None,
        floor=floor,
        status=status,
    )


def apply_holm_bonferroni(results: Sequence[PairedContrastResult]) -> List[PairedContrastResult]:
    """Step-down Holm-Bonferroni adjusted p-values (monotone, capped at 1.0)."""
    m = len(results)
    if m == 0:
        return []
    indexed = sorted(enumerate(results), key=lambda item: item[1].p_value)
    adj_map: Dict[int, float] = {}
    running_max = 0.0
    for rank, (orig_idx, res) in enumerate(indexed):
        mult = m - rank
        raw_adj = min(1.0, res.p_value * mult)
        running_max = max(running_max, raw_adj)
        adj_map[orig_idx] = running_max
    return [
        PairedContrastResult(
            name=r.name, n=r.n, mean=r.mean, se=r.se, ci_low=r.ci_low, ci_high=r.ci_high,
            t_stat=r.t_stat, p_value=r.p_value, holm_adj_p=adj_map[i],
            floor=r.floor, status=r.status,
        )
        for i, r in enumerate(results)
    ]


# Required Track-A Family-1 positive contrasts (Appendix D.2)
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
    """Aggregate unified opportunity-indexed coverage & error metrics per (regime, arm) cell
    (NEVER pooled alone! Appendix A.3)."""
    by_cell: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for opp in opportunities:
        key = (str(opp["regime"]), str(opp["arm"]))
        by_cell.setdefault(key, []).append(opp)

    out: Dict[str, Dict[str, object]] = {}
    for (regime, arm), opps in sorted(by_cell.items()):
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

        cell_key = f"{regime}__{arm}"
        out[cell_key] = {
            "regime": regime,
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
                int(distinct_receipts_by_cell.get((regime, arm), 0))
                if distinct_receipts_by_cell is not None else 0
            ),
            "formally_false_p_in_receipts": (
                int(formally_false_p_in_by_cell.get((regime, arm), 0))
                if formally_false_p_in_by_cell is not None else 0
            ),
        }
    return out


FROZEN_TRACK_A_N = 32
FROZEN_TRACK_B_N = 16
FROZEN_TRACK_A_MAX_AFFECTED_RUNS = 2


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
        # Preserve element types until validation; JSON lists can mix bools with numbers.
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


def evaluate_track_a_gates(payload: Dict[str, object]) -> Dict[str, object]:
    """Total Deterministic Fail-Closed Boolean Gate Evaluator for Track A (`U6_FROZEN_SPEC_v5`,
    Appendix D.2).

    Maps EVERY input payload uniquely to one of:
      'PASS', 'FAIL', or 'INCONCLUSIVE / NO_ESCALATION'.

    Fail-closed completeness invariants:
    - Requires ALL 8 Family-1 contrasts, BOTH non-contrast inferential diffs, ALL 4 Family-2
      Gamma regimes, ALL 3 Family-3 H_claim contrasts, and ALL 16 primary (regime, arm) cert cells.
    - Enforces exactly 32 confirmation lineages or exactly 16 in explicit dev diagnostics.
    - Hard-locks `max_affected_runs_allowed <= 2` (any attempt to relax > 2 fails closed!).
    - Missing required keys or cells ALWAYS return `verdict = 'FAIL'` (never KeyError!).
    """
    hard_fail_reasons: List[str] = []
    if not isinstance(payload, dict):
        payload = {}
    contrasts_raw = payload.get("contrasts")
    cell_metrics = payload.get("cell_cert_metrics")
    if not isinstance(contrasts_raw, dict):
        contrasts_raw = {}
        hard_fail_reasons.append("MISSING_CONTRASTS_DICT")
    if not isinstance(cell_metrics, dict):
        cell_metrics = {}
        hard_fail_reasons.append("MISSING_CELL_CERT_METRICS_DICT")

    # Enforce frozen affected-run ceiling <= 2 (NEVER allow relaxing above 2!)
    req_max_aff = _count(
        payload.get("max_affected_runs_allowed", FROZEN_TRACK_A_MAX_AFFECTED_RUNS),
        "max_affected_runs_allowed", hard_fail_reasons,
    )
    if req_max_aff > FROZEN_TRACK_A_MAX_AFFECTED_RUNS:
        hard_fail_reasons.append(
            f"ILLEGAL_AFFECTED_RUN_RELAXATION(requested={req_max_aff}>frozen={FROZEN_TRACK_A_MAX_AFFECTED_RUNS})"
        )
    max_aff = min(req_max_aff, FROZEN_TRACK_A_MAX_AFFECTED_RUNS)

    allow_dev_n = payload.get("allow_dev_n", False)
    if not isinstance(allow_dev_n, (bool, np.bool_)):
        hard_fail_reasons.append("INVALID_FLAG:allow_dev_n")
        allow_dev_n = False
    expected_n = 16 if allow_dev_n else FROZEN_TRACK_A_N
    requested_n = _count(payload.get("expected_n", expected_n), "expected_n", hard_fail_reasons)
    if requested_n != expected_n:
        hard_fail_reasons.append(f"ILLEGAL_EXPECTED_N({requested_n}!={expected_n})")

    def _safe_paired(name: str, floor: Optional[float] = None) -> Optional[PairedContrastResult]:
        return _checked_contrast(contrasts_raw, name, expected_n, hard_fail_reasons, floor)

    # Family 1: ALL 8 required contrasts (Holm + IUT joint PASS predicates)
    f1_raw_opt = [_safe_paired(name, floor=fl) for name, fl in TRACK_A_REQUIRED_CONTRASTS]
    f1_present = [r for r in f1_raw_opt if r is not None]
    f1_holm = apply_holm_bonferroni(f1_present)
    f1_by_name = {r.name: r for r in f1_holm}
    f1_complete = len(f1_present) == len(TRACK_A_REQUIRED_CONTRASTS)

    # Additional required inferential non-contrast gates
    scarce_arch = _safe_paired("P1_delta_arch_scarce_all")
    p3_noninf = _safe_paired("P3_delta_cum_vs_tree_noprior")

    # Family 2: ALL 4 regimes required in Gamma Holm family
    f2_raw_opt = [_safe_paired(f"Gamma_{reg}") for reg in U6_TRACK_A_REGIMES]
    f2_present = [r for r in f2_raw_opt if r is not None]
    f2_holm = apply_holm_bonferroni(f2_present)

    # Family 3: Secondary 5th-arm hierarchy attribution (ALL 3 H_claim contrasts required)
    hier_results: Dict[str, PairedContrastResult] = {}
    for hk in ("Hier_P1", "Hier_P2", "Hier_P2_E05"):
        res_h = _safe_paired(hk)
        if res_h is not None:
            hier_results[hk] = res_h
    if "Hier_P4" in contrasts_raw:
        res_hp4 = _safe_paired("Hier_P4")
        if res_hp4 is not None:
            hier_results["Hier_P4"] = res_hp4
    h_claim = bool(
        all(
            hk in hier_results and hier_results[hk].ci_low > 0.0
            for hk in ("Hier_P1", "Hier_P2", "Hier_P2_E05")
        )
    )

    # Fail-closed helper to read Tree_WP cert metrics per regime (NEVER KeyError!)
    def _twp_cell(reg: str) -> Tuple[float, float]:
        ck = f"{reg}__U6_Tree_WithPrior"
        c = cell_metrics.get(ck)
        if not isinstance(c, dict):
            hard_fail_reasons.append(f"MISSING_REQUIRED_CELL:{ck}")
            return math.nan, math.nan
        return (
            _gate_measure(c.get("certificate_coverage"), f"{ck}.certificate_coverage", hard_fail_reasons, 1.0),
            _gate_measure(c.get("operational_cert_error_rate"), f"{ck}.operational_cert_error_rate", hard_fail_reasons, 1.0),
        )

    def _prior_rate(count_key: str, total_key: str) -> float:
        count = _count(payload.get(count_key), count_key, hard_fail_reasons)
        total = _count(payload.get(total_key), total_key, hard_fail_reasons)
        if total <= 0 or count < 0 or count > total:
            hard_fail_reasons.append(f"INVALID_COUNT_PAIR:{count_key}/{total_key}")
            return math.nan
        return count / total

    # Non-contrast hard gates
    g0_flag = payload.get("g0_all_14_passed")
    contract_errors = _count(payload.get("primary_contract_errors"), "primary_contract_errors", hard_fail_reasons)
    g0_ok = isinstance(g0_flag, (bool, np.bool_)) and bool(g0_flag) and contract_errors == 0

    p1_cov, p1_err = _twp_cell("P1")
    g1_noncontrast_ok = bool(
        scarce_arch is not None and scarce_arch.ci_low > -0.015 and p1_cov >= 0.65 and p1_err <= 0.03
    )

    p2_rev_rate = _prior_rate("p2_false_rel_revoked", "p2_false_rel_total")
    p2_destr_rate = _prior_rate("p2_valid_prior_destroyed", "p2_valid_prior_total")
    p2_cov, p2_err = _twp_cell("P2")
    g2_noncontrast_ok = bool(
        _count(payload.get("p2_sibling_b_violations"), "p2_sibling_b_violations", hard_fail_reasons) == 0
        and p2_rev_rate >= 0.90
        and p2_destr_rate <= 0.05
        and p2_cov >= 0.65
        and p2_err <= 0.03
    )

    # G3 explicitly includes P3 Tree_WP operational_cert_error_rate <= 0.03 (U6-R2-P1-08)
    _, p3_err = _twp_cell("P3")
    p3_solves_r = _gate_measure(payload.get("p3_solves_ratio"), "p3_solves_ratio", hard_fail_reasons)
    p3_evals_r = _gate_measure(payload.get("p3_evals_ratio"), "p3_evals_ratio", hard_fail_reasons)
    g3_ok = bool(
        p3_noninf is not None
        and p3_noninf.ci_low > -0.01
        and p3_solves_r <= 1.15
        and p3_evals_r <= 1.15
        and p3_err <= 0.03
    )

    p4_rev_rate = _prior_rate("p4_false_rel_revoked", "p4_false_rel_total")
    p4_destr_rate = _prior_rate("p4_valid_prior_destroyed", "p4_valid_prior_total")
    p4_cov, p4_err = _twp_cell("P4")
    g4_noncontrast_ok = bool(
        p4_rev_rate >= 0.85
        and p4_destr_rate <= 0.05
        and p4_cov >= 0.45
        and p4_err <= 0.03
    )

    # Top-level CERT_SAFE_ALL_CELLS across ALL 16 primary (regime, arm) cells
    failing_cert_cells: List[str] = []
    for reg in U6_TRACK_A_REGIMES:
        for arm in U6_PRIMARY_ARMS:
            ck = f"{reg}__{arm}"
            if ck not in cell_metrics or not isinstance(cell_metrics[ck], dict) or "affected_runs" not in cell_metrics[ck]:
                failing_cert_cells.append(f"{ck}:MISSING")
            else:
                affected = _count(cell_metrics[ck]["affected_runs"], f"{ck}.affected_runs", hard_fail_reasons)
                if not 0 <= affected <= max_aff:
                    failing_cert_cells.append(f"{ck}:affected={affected} outside [0,{max_aff}]")
    cert_safe_all_cells = len(failing_cert_cells) == 0

    if not g0_ok:
        hard_fail_reasons.append("G0_FAILED")
    if not g1_noncontrast_ok:
        sc_lcb = scarce_arch.ci_low if scarce_arch is not None else float("nan")
        hard_fail_reasons.append(f"G1_NONCONTRAST_FAILED(scarce_lcb={sc_lcb:.4f},cov={p1_cov:.3f},err={p1_err:.4f})")
    if not g2_noncontrast_ok:
        hard_fail_reasons.append(
            f"G2_NONCONTRAST_FAILED(b_viol={payload.get('p2_sibling_b_violations')},rev={p2_rev_rate:.3f},destr={p2_destr_rate:.3f},cov={p2_cov:.3f},err={p2_err:.4f})"
        )
    if not g3_ok:
        p3_lcb = p3_noninf.ci_low if p3_noninf is not None else float("nan")
        hard_fail_reasons.append(
            f"G3_FAILED(lcb={p3_lcb:.4f},solves_r={p3_solves_r:.3f},evals_r={p3_evals_r:.3f},p3_err={p3_err:.4f})"
        )
    if not g4_noncontrast_ok:
        hard_fail_reasons.append(
            f"G4_NONCONTRAST_FAILED(rev={p4_rev_rate:.3f},destr={p4_destr_rate:.3f},cov={p4_cov:.3f},err={p4_err:.4f})"
        )
    if not cert_safe_all_cells:
        hard_fail_reasons.append(f"CERT_SAFE_ALL_CELLS_FAILED({','.join(failing_cert_cells)})")

    for r in f1_holm:
        if r.status == "HARD_FAIL_CONTRAST":
            hard_fail_reasons.append(f"HARD_FAIL_CONTRAST:{r.name}(mean={r.mean:.4f},ci=[{r.ci_low:.4f},{r.ci_high:.4f}],floor={r.floor})")

    uncertain_contrasts = [r.name for r in f1_holm if r.status == "UNCERTAIN_CONTRAST"]

    # Total Exhaustive Fail-Closed Verdict Function (Appendix D.2)
    if hard_fail_reasons or not f1_complete:
        verdict = "FAIL"
    elif all(r.status == "PASS_CONTRAST" for r in f1_holm):
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE / NO_ESCALATION"

    # Per-gate breakdown
    g1_pass = g1_noncontrast_ok and all(
        k in f1_by_name and f1_by_name[k].status == "PASS_CONTRAST"
        for k in ("P1_delta_prior_overall", "P1_delta_arch_overall", "P1_delta_prior_cold_start")
    )
    g2_pass = g2_noncontrast_ok and all(
        k in f1_by_name and f1_by_name[k].status == "PASS_CONTRAST"
        for k in ("P2_delta_prior_overall", "P2_delta_arch_overall", "P2_delta_arch_E05_sibling")
    )
    g4_pass = g4_noncontrast_ok and all(
        k in f1_by_name and f1_by_name[k].status == "PASS_CONTRAST"
        for k in ("P4_delta_prior_overall", "P4_delta_arch_overall")
    )

    return {
        "verdict": verdict,
        "verdict_basis": "IUT_joint_conjunction (standalone endpoint significance requires Family-1 Holm adj_p < 0.05)",
        "expected_n": expected_n,
        "max_affected_runs_enforced": max_aff,
        "gates": {
            "G0": g0_ok,
            "G1": g1_pass,
            "G2": g2_pass,
            "G3": g3_ok,
            "G4": g4_pass,
            "CERT_SAFE_ALL_CELLS": cert_safe_all_cells,
        },
        "hard_fail_reasons": hard_fail_reasons,
        "uncertain_contrasts": uncertain_contrasts,
        "family1_holm_8": [r.__dict__ for r in f1_holm],
        "family1_standalone_holm_significant": [
            r.name for r in f1_holm if (r.holm_adj_p is not None and r.holm_adj_p < 0.05 and r.mean > 0.0)
        ],
        "family2_gamma_holm_4": [r.__dict__ for r in f2_holm],
        "family3_hierarchy_claim": {
            "H_claim": h_claim,
            "claim_rule": "H_claim = [LCB_95(Hier_P1) > 0] AND [LCB_95(Hier_P2) > 0] AND [LCB_95(Hier_P2_E05) > 0]; P4 reported separately",
            "endpoints": {k: v.__dict__ for k, v in hier_results.items()},
        },
        "non_contrast_diagnostics": {
            "P1_delta_arch_scarce_all": scarce_arch.__dict__ if scarce_arch is not None else None,
            "P3_delta_cum_vs_tree_noprior": p3_noninf.__dict__ if p3_noninf is not None else None,
            "p2_revocation_rate": p2_rev_rate if math.isfinite(p2_rev_rate) else None,
            "p2_valid_prior_destruction_rate": p2_destr_rate if math.isfinite(p2_destr_rate) else None,
            "p4_revocation_rate": p4_rev_rate if math.isfinite(p4_rev_rate) else None,
            "p4_valid_prior_destruction_rate": p4_destr_rate if math.isfinite(p4_destr_rate) else None,
            "failing_cert_cells": failing_cert_cells,
        },
    }


def evaluate_track_b_secondary(payload: Dict[str, object]) -> Dict[str, object]:
    """Secondary Generalization Evaluator for Track B (`u6real_physics_suite`, Appendix C.3)."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        payload = {}
    contrasts_raw = payload.get("contrasts")
    if not isinstance(contrasts_raw, dict):
        contrasts_raw = {}
        errors.append("MISSING_CONTRASTS_DICT")
    requested_n = _count(payload.get("expected_n", FROZEN_TRACK_B_N), "expected_n", errors)
    if requested_n != FROZEN_TRACK_B_N:
        errors.append(f"ILLEGAL_EXPECTED_N({requested_n}!={FROZEN_TRACK_B_N})")

    def _get(k: str) -> Optional[PairedContrastResult]:
        return _checked_contrast(contrasts_raw, k, FROZEN_TRACK_B_N, errors)

    f_raw = [r for r in (_get(k) for k in ("TrackB_P1_delta_prior", "TrackB_P1_delta_arch", "TrackB_P2_sib_arch")) if r is not None]
    f_holm = apply_holm_bonferroni(f_raw)
    p3_noninf = _get("TrackB_P3_noninf")
    hier_desc = {}
    for k in ("TrackB_Hier_P1", "TrackB_Hier_P2", "TrackB_Hier_P2_TB05"):
        if k in contrasts_raw:
            r = _get(k)
            if r is not None:
                hier_desc[k] = r.__dict__
    valid = not errors
    noninf_pass = valid and p3_noninf is not None and p3_noninf.ci_low > -0.01
    positive = [
        r.name for r in f_holm if r.holm_adj_p is not None and r.holm_adj_p < 0.05 and r.mean > 0.0
    ] if valid else []
    if not valid or not noninf_pass or any(r.status == "HARD_FAIL_CONTRAST" for r in f_holm):
        verdict = "FAIL"
    elif len(positive) == len(f_holm):
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE / NO_ESCALATION"
    return {
        "suite": "TrackB_u6real_physics_suite",
        "valid": valid,
        "verdict": verdict,
        "errors": errors,
        "holm_3_family": [r.__dict__ for r in f_holm],
        "holm_significant_positive": positive,
        "TrackB_P3_noninf": p3_noninf.__dict__ if p3_noninf is not None else None,
        "TrackB_P3_noninf_pass": noninf_pass,
        "descriptive_matched_revision": hier_desc,
    }
