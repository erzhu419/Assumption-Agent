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


def evaluate_track_a_gates(payload: Dict[str, object]) -> Dict[str, object]:
    """Total Deterministic Boolean Gate Evaluator for Track A (`U6_FROZEN_SPEC_v5`, Appendix D.2).

    Maps EVERY valid input payload uniquely to one of:
      'PASS', 'FAIL', or 'INCONCLUSIVE / NO_ESCALATION'.

    Expected payload keys:
    - g0_all_14_passed: bool
    - primary_contract_errors: int
    - contrasts: Dict[str, Sequence[float]] (paired lineage diffs of length n=32 for all 8 required contrasts,
      plus 'P1_delta_arch_scarce_all', 'P3_delta_cum_vs_tree_noprior',
      4-regime Gamma diffs 'Gamma_P1'..'Gamma_P4',
      and 5th-arm hierarchy diffs 'Hier_P1', 'Hier_P2', 'Hier_P2_E05', 'Hier_P4')
    - cell_cert_metrics: Dict['<regime>__<arm>', dict] from compute_cell_certification_metrics
    - p2_sibling_b_violations: int
    - p2_false_rel_revoked: int, p2_false_rel_total: int
    - p2_valid_prior_destroyed: int, p2_valid_prior_total: int
    - p3_solves_ratio: float, p3_evals_ratio: float
    - p4_false_rel_revoked: int, p4_false_rel_total: int
    - p4_valid_prior_destroyed: int, p4_valid_prior_total: int
    - max_affected_runs_allowed: int (default 2 for n=32)
    """
    contrasts_raw: Dict[str, Sequence[float]] = payload["contrasts"]  # type: ignore[assignment]
    cell_metrics: Dict[str, Dict[str, object]] = payload["cell_cert_metrics"]  # type: ignore[assignment]
    max_aff = int(payload.get("max_affected_runs_allowed", 2))

    # Family 1: 8-contrast Holm + IUT joint PASS predicates
    f1_raw = [paired_t_summary(contrasts_raw[name], name, floor=fl) for name, fl in TRACK_A_REQUIRED_CONTRASTS]
    f1_holm = apply_holm_bonferroni(f1_raw)
    f1_by_name = {r.name: r for r in f1_holm}

    # Additional inferential non-contrast gates
    scarce_arch = paired_t_summary(contrasts_raw["P1_delta_arch_scarce_all"], "P1_delta_arch_scarce_all")
    p3_noninf = paired_t_summary(contrasts_raw["P3_delta_cum_vs_tree_noprior"], "P3_delta_cum_vs_tree_noprior")

    # Family 2: Separate 4-regime 2x2 interaction Gamma Holm family
    f2_raw = [
        paired_t_summary(contrasts_raw[f"Gamma_{reg}"], f"Gamma_{reg}")
        for reg in U6_TRACK_A_REGIMES
        if f"Gamma_{reg}" in contrasts_raw
    ]
    f2_holm = apply_holm_bonferroni(f2_raw)

    # Family 3: Secondary 5th-arm hierarchy attribution (conjunctive IUT H_claim + separate P4)
    hier_results: Dict[str, PairedContrastResult] = {}
    for hk in ("Hier_P1", "Hier_P2", "Hier_P2_E05", "Hier_P4"):
        if hk in contrasts_raw:
            hier_results[hk] = paired_t_summary(contrasts_raw[hk], hk)
    h_claim = bool(
        all(
            hk in hier_results and hier_results[hk].ci_low > 0.0
            for hk in ("Hier_P1", "Hier_P2", "Hier_P2_E05")
        )
    )

    # Helper to read Tree_WP cert metrics per regime
    def _twp_cell(reg: str) -> Dict[str, object]:
        return cell_metrics[f"{reg}__U6_Tree_WithPrior"]

    # Non-contrast hard gates
    g0_ok = bool(payload["g0_all_14_passed"]) and int(payload["primary_contract_errors"]) == 0

    p1_cov = float(_twp_cell("P1")["certificate_coverage"])
    p1_err = float(_twp_cell("P1")["operational_cert_error_rate"])
    g1_noncontrast_ok = bool(scarce_arch.ci_low > -0.015 and p1_cov >= 0.65 and p1_err <= 0.03)

    p2_rev_tot = int(payload["p2_false_rel_total"])
    p2_rev_rate = float(int(payload["p2_false_rel_revoked"]) / p2_rev_tot) if p2_rev_tot > 0 else 0.0
    p2_val_tot = int(payload["p2_valid_prior_total"])
    p2_destr_rate = float(int(payload["p2_valid_prior_destroyed"]) / p2_val_tot) if p2_val_tot > 0 else 0.0
    p2_cov = float(_twp_cell("P2")["certificate_coverage"])
    p2_err = float(_twp_cell("P2")["operational_cert_error_rate"])
    g2_noncontrast_ok = bool(
        int(payload["p2_sibling_b_violations"]) == 0
        and p2_rev_rate >= 0.90
        and p2_destr_rate <= 0.05
        and p2_cov >= 0.65
        and p2_err <= 0.03
    )

    # G3 explicitly includes P3 Tree_WP operational_cert_error_rate <= 0.03 (U6-R2-P1-08)
    p3_err = float(_twp_cell("P3")["operational_cert_error_rate"])
    g3_ok = bool(
        p3_noninf.ci_low > -0.01
        and float(payload["p3_solves_ratio"]) <= 1.15
        and float(payload["p3_evals_ratio"]) <= 1.15
        and p3_err <= 0.03
    )

    p4_rev_tot = int(payload["p4_false_rel_total"])
    p4_rev_rate = float(int(payload["p4_false_rel_revoked"]) / p4_rev_tot) if p4_rev_tot > 0 else 0.0
    p4_val_tot = int(payload["p4_valid_prior_total"])
    p4_destr_rate = float(int(payload["p4_valid_prior_destroyed"]) / p4_val_tot) if p4_val_tot > 0 else 0.0
    p4_cov = float(_twp_cell("P4")["certificate_coverage"])
    p4_err = float(_twp_cell("P4")["operational_cert_error_rate"])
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
            if ck not in cell_metrics:
                failing_cert_cells.append(f"{ck}:MISSING")
            elif int(cell_metrics[ck]["affected_runs"]) > max_aff:
                failing_cert_cells.append(f"{ck}:affected={cell_metrics[ck]['affected_runs']}>{max_aff}")
    cert_safe_all_cells = len(failing_cert_cells) == 0

    hard_fail_reasons: List[str] = []
    if not g0_ok:
        hard_fail_reasons.append("G0_FAILED")
    if not g1_noncontrast_ok:
        hard_fail_reasons.append(f"G1_NONCONTRAST_FAILED(scarce_lcb={scarce_arch.ci_low:.4f},cov={p1_cov:.3f},err={p1_err:.4f})")
    if not g2_noncontrast_ok:
        hard_fail_reasons.append(
            f"G2_NONCONTRAST_FAILED(b_viol={payload['p2_sibling_b_violations']},rev={p2_rev_rate:.3f},destr={p2_destr_rate:.3f},cov={p2_cov:.3f},err={p2_err:.4f})"
        )
    if not g3_ok:
        hard_fail_reasons.append(
            f"G3_FAILED(lcb={p3_noninf.ci_low:.4f},solves_r={payload['p3_solves_ratio']:.3f},evals_r={payload['p3_evals_ratio']:.3f},p3_err={p3_err:.4f})"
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

    # Total Exhaustive Verdict Function (Appendix D.2)
    if hard_fail_reasons:
        verdict = "FAIL"
    elif all(r.status == "PASS_CONTRAST" for r in f1_holm):
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE / NO_ESCALATION"

    # Per-gate breakdown
    g1_pass = g1_noncontrast_ok and all(
        f1_by_name[k].status == "PASS_CONTRAST"
        for k in ("P1_delta_prior_overall", "P1_delta_arch_overall", "P1_delta_prior_cold_start")
    )
    g2_pass = g2_noncontrast_ok and all(
        f1_by_name[k].status == "PASS_CONTRAST"
        for k in ("P2_delta_prior_overall", "P2_delta_arch_overall", "P2_delta_arch_E05_sibling")
    )
    g4_pass = g4_noncontrast_ok and all(
        f1_by_name[k].status == "PASS_CONTRAST"
        for k in ("P4_delta_prior_overall", "P4_delta_arch_overall")
    )

    return {
        "verdict": verdict,
        "verdict_basis": "IUT_joint_conjunction (standalone endpoint significance requires Family-1 Holm adj_p < 0.05)",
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
            "P1_delta_arch_scarce_all": scarce_arch.__dict__,
            "P3_delta_cum_vs_tree_noprior": p3_noninf.__dict__,
            "p2_revocation_rate": p2_rev_rate,
            "p2_valid_prior_destruction_rate": p2_destr_rate,
            "p4_revocation_rate": p4_rev_rate,
            "p4_valid_prior_destruction_rate": p4_destr_rate,
            "failing_cert_cells": failing_cert_cells,
        },
    }


def evaluate_track_b_secondary(payload: Dict[str, object]) -> Dict[str, object]:
    """Secondary Generalization Evaluator for Track B (`u6real_physics_suite`, Appendix C.3)."""
    contrasts_raw: Dict[str, Sequence[float]] = payload["contrasts"]  # type: ignore[assignment]
    f_raw = [
        paired_t_summary(contrasts_raw[k], k)
        for k in ("TrackB_P1_delta_prior", "TrackB_P1_delta_arch", "TrackB_P2_sib_arch")
    ]
    f_holm = apply_holm_bonferroni(f_raw)
    p3_noninf = paired_t_summary(contrasts_raw["TrackB_P3_noninf"], "TrackB_P3_noninf")
    hier_desc = {
        k: paired_t_summary(contrasts_raw[k], k).__dict__
        for k in ("TrackB_Hier_P1", "TrackB_Hier_P2", "TrackB_Hier_P2_TB05")
        if k in contrasts_raw
    }
    return {
        "suite": "TrackB_u6real_physics_suite",
        "holm_3_family": [r.__dict__ for r in f_holm],
        "holm_significant_positive": [
            r.name for r in f_holm if (r.holm_adj_p is not None and r.holm_adj_p < 0.05 and r.mean > 0.0)
        ],
        "TrackB_P3_noninf": p3_noninf.__dict__,
        "TrackB_P3_noninf_pass": bool(p3_noninf.ci_low > -0.01),
        "descriptive_matched_revision": hier_desc,
    }
