"""Generate Exact Schur-Complement / Profiled-Ridge Forensics Ledger (`R1-P0-02`).

Extracts read-only offline design matrices across:
  - Frozen internal `prog` P2 (`seeds 5000..5007`, all 6 regimes `T1..T6` = 48 matrices),
  - Frozen external `SyGuS-SLIA` P4 (`seeds 6000..6007`, all 3 regimes `E1..E3` = 24 matrices),
verifies exact Schur-complement identities to `<= 1e-10`, PSD of `S_R` and `Q_R`, and writes:
  `workflow/03_diagnosis/batch_002_schur_forensics_tcal_c0_sygus_v2/forensics_schur_p2_p4.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hegel_machine.cognition.schur_profiled_ridge_forensics import (  # noqa: E402
    DEFAULT_PROG_FORENSICS_SEEDS,
    DEFAULT_SLIA_FORENSICS_SEEDS,
    run_full_schur_forensics_study,
)


def main() -> None:
    hegel_root = Path(__file__).resolve().parents[1]
    worktree_root = hegel_root.parent
    default_out = (
        worktree_root
        / "workflow"
        / "03_diagnosis"
        / "batch_002_schur_forensics_tcal_c0_sygus_v2"
        / "forensics_schur_p2_p4.json"
    )
    default_results_mirror = hegel_root / "results" / "forensics_schur_p2_p4.json"

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=default_out)
    ap.add_argument("--results-out", type=Path, default=None)
    ap.add_argument("--no-results-mirror", action="store_true")
    ap.add_argument("--n-prog-seeds", type=int, default=len(DEFAULT_PROG_FORENSICS_SEEDS))
    ap.add_argument("--n-slia-seeds", type=int, default=len(DEFAULT_SLIA_FORENSICS_SEEDS))
    ap.add_argument("--skip-eval-top-b", action="store_true")
    args = ap.parse_args()

    prog_seeds = list(range(5000, 5000 + int(args.n_prog_seeds)))
    slia_seeds = list(range(6000, 6000 + int(args.n_slia_seeds)))

    report = run_full_schur_forensics_study(
        prog_seeds=prog_seeds,
        slia_seeds=slia_seeds,
        include_eval_top_b=not args.skip_eval_top_b,
    )

    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    # Only mirror to canonical results path when writing to canonical default --out (or explicit --results-out)
    mirror_target = args.results_out
    if mirror_target is None and (not args.no_results_mirror) and args.out.resolve() == default_out.resolve():
        mirror_target = default_results_mirror
    if mirror_target is not None and (not args.no_results_mirror) and mirror_target.resolve() != args.out.resolve():
        mirror_target.parent.mkdir(parents=True, exist_ok=True)
        mirror_target.write_text(payload, encoding="utf-8")

    gg = report["global_gates"]
    el = report["elapsed_sec"]
    print(
        f"=== R2-P1 SCHUR-COMPLEMENT PROFILED-RIDGE FORENSICS "
        f"(Matrices={gg['total_matrices_verified']}, Elapsed={el['total']:.2f}s, "
        f"all_passed={gg['all_passed']}, Verdict={gg['VERDICT']}) ==="
    )
    print(
        f"Max Identity Err = {gg['overall_max_schur_and_identity_abs_err']:.3e} "
        f"| Max MatrixID Err = {gg['overall_max_matrix_lam_WP_Minv_vs_SR_PR_abs_err']:.3e} "
        f"| Max QR-Factored Err = {gg['overall_max_QR_factored_vs_explicit_abs_err']:.3e} "
        f"| min_eig(S_R) = {gg['overall_min_eig_S_R']:.3e} "
        f"| min_eig(Q_R) = {gg['overall_min_eig_Q_R']:.3e}"
    )

    for label, key in (("INTERNAL prog (P2)", "internal_prog_p2"), ("EXTERNAL SyGuS-SLIA (P4)", "external_sygus_slia_p4")):
        dom = report[key]["overall_summary"]
        nc = dom["norms_and_cosines_mean"]
        sp = dom["spectrum_Q_R_vs_H_U_mean"]
        inv_z = dom["base_score_inversion_mean"]["B11_ProofZeroW0"]
        inv_s = dom["base_score_inversion_mean"]["S_SignedPrior_plus_C0"]
        ct = dom["counts_mean"]
        print(f"\n--- {label} ({dom['n_matrices']} matrices) ---")
        print(
            f"  Counts (mean) : total={ct['n_total']:.1f}, unref={ct['n_unrefuted']:.1f}, "
            f"ref={ct['n_refuted']:.1f}, pass={ct['n_pass']:.2f} (ref/pass={ct['refuted_to_pass_count_ratio']:.1f}x)"
        )
        print(
            f"  Norms  (mean) : ||B01||={nc['norm_beta_B01']:.4f}, ||U_match||={nc['norm_beta_U_matched_lam']:.4f}, "
            f"||ZeroW0||={nc['norm_beta_ZeroW0']:.4f}, ||delta_alpha0||={nc['norm_delta_alpha0']:.4f}"
        )
        print(
            f"  Shift vs Zero : ||delta_alpha0||/||ZeroW0|| = {nc['ratio_delta_alpha0_to_beta_ZeroW0_mean']:.4f} "
            f"(sd={nc['ratio_delta_alpha0_to_beta_ZeroW0_std']:.4f}) | "
            f"cos(delta_alpha0, ZeroW0) = {nc['cos_delta_alpha0_vs_beta_ZeroW0']:+.4f} | "
            f"cos(ZeroW0, Signed) = {nc['cos_ZeroW0_vs_SignedPrior']:+.4f}"
        )
        print(
            f"  Spectrum Q_R  : tr(Q_R)={sp['trace_Q_R']:.2f}, tr(H_U)={sp['trace_H_U']:.2f}, "
            f"tr(Q_R)/tr(H_U)={sp['ratio_trace_Q_R_to_H_U']:.4f}, eff_rank(Q_R)={sp['effective_rank_Q_R']:.2f}, "
            f"top5={[round(v, 2) for v in sp['top5_eigs_Q_R_mean']]}"
        )
        print(
            f"  ZeroW0 Scores : ref={inv_z['mean_x_ref_beta']:+.4f}, pass={inv_z['mean_x_pass_beta']:+.4f}, "
            f"unref_fail={inv_z['mean_x_unref_fail_beta']:+.4f}, inverted_frac={inv_z['frac_matrices_inverted_ref_gt_pass']:.3f}, "
            f"s*={inv_z['mean_pseudo_target_s_star']:+.4f} (frac>0: {inv_z['frac_s_star_gt_0']:.3f})"
        )
        print(
            f"  Signed Scores : ref={inv_s['mean_x_ref_beta']:+.4f}, pass={inv_s['mean_x_pass_beta']:+.4f}, "
            f"unref_fail={inv_s['mean_x_unref_fail_beta']:+.4f}, inverted_frac={inv_s['frac_matrices_inverted_ref_gt_pass']:.3f}, "
            f"s*={inv_s['mean_pseudo_target_s_star']:+.4f} (frac>0: {inv_s['frac_s_star_gt_0']:.3f})"
        )
        if dom["offline_eval_unrefuted_top_b_mean"] is not None:
            eb = dom["offline_eval_unrefuted_top_b_mean"]
            sr_all = eb["solve_rate_all_tasks"]
            sr_adm = eb["solve_rate_nonempty_admitted"]
            print(
                f"  Eval Top-B (all N={eb['n_total_tasks_mean']:.1f})      : "
                f"B01={sr_all['B01']:.4f}, B01_MatchLam={sr_all['B01_MatchedLam']:.4f}, "
                f"B11_Base={sr_all['B11_Base']:.4f}, ZeroW0={sr_all['B11_ProofZeroW0']:.4f}, "
                f"Signed={sr_all['S_SignedPrior_plus_C0']:.4f}"
            )
            print(
                f"  Eval Top-B (admitted={eb['n_nonempty_admitted_mean']:.1f}) : "
                f"B01={sr_adm['B01']:.4f}, B01_MatchLam={sr_adm['B01_MatchedLam']:.4f}, "
                f"B11_Base={sr_adm['B11_Base']:.4f}, ZeroW0={sr_adm['B11_ProofZeroW0']:.4f}, "
                f"Signed={sr_adm['S_SignedPrior_plus_C0']:.4f}"
            )

    print(f"\nSaved JSON ledger: {args.out}")
    if not args.no_results_mirror and args.results_out != args.out:
        print(f"Mirrored JSON ledger: {args.results_out}")


if __name__ == "__main__":
    main()
