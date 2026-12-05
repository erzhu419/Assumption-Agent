"""Reproducible Experiment Matrix Runner & Artifact Serializer (CAD-RSI v1.1 Hardened).

Saves 5 auditable artifacts into `output_dir`:
1. `results.jsonl`          - Every single `RunResult` record (including q_id_level, is_certified, scope_query_counts).
2. `summary_by_cell.csv`    - Aggregated cell metrics across seeds (keyed with q_id_level!).
3. `kill_gate_verdict.json` - Paired bootstrap CIs, exact/MC sign-flip & Holm p-values, KG1..KG4 verdicts.
4. `kill_gate_report.md`    - Human-readable Markdown report with explicit `[SMOKE CHECK]` banner & decisive KG3/KG4 contrasts.
5. `manifest_sha256.json`   - SHA256 hashes of all generated artifacts + run metadata.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import itertools
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from cad_rsi.baselines import run_arm
from cad_rsi.data_matrix import get_info_quality_specs
from cad_rsi.metrics_and_gates import evaluate_kill_gates
from cad_rsi.types import ArmName, GateMode, PriorQuality, RunResult
from cad_rsi.worlds import get_world, list_worlds


def _sanitize_for_json(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return _sanitize_for_json(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "value") and isinstance(getattr(obj, "value"), str):
        return obj.value
    return obj


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_mean(vals: list[float]) -> float | None:
    clean = [v for v in vals if isinstance(v, (int, float)) and math.isfinite(v)]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _format_md_val(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if not math.isfinite(v):
            return "—"
        return f"{v:.{digits}f}"
    return str(v)


def _fmt_stat(st: dict[str, Any]) -> str:
    return (
        f"{_format_md_val(st.get('mean_diff'))} "
        f"[{_format_md_val(st.get('ci_low'))}, {_format_md_val(st.get('ci_high'))}] "
        f"(n={st.get('n_pairs', 0)}, p={_format_md_val(st.get('p_value'))})"
    )


def _build_markdown_report(
    verdict: dict[str, Any],
    run_meta: dict[str, Any],
    is_smoke: bool = False,
) -> str:
    lines: list[str] = []
    if is_smoke or verdict.get("overall_verdict") == "INCOMPLETE_SMOKE":
        lines.append("# [SMOKE CHECK — NOT FULL KILL-GATE MATRIX] CAD-RSI Report")
        lines.append("")
        lines.append(
            "> **WARNING**: This artifact is a bounded smoke check covering a subset of "
            f"seeds={run_meta['seeds']}, priors={run_meta['priors']}, "
            f"conditions={run_meta['info_conditions']}, q_id={run_meta['q_id_levels']}. "
            "It CANNOT issue a full Kill-Gate `GO` decision."
        )
    else:
        lines.append("# CAD-RSI Minimal Kill-Gate Experimental Report")

    lines.append("")
    lines.append(f"- **Overall Verdict**: `{verdict.get('overall_verdict', 'UNKNOWN')}`")
    lines.append(f"- **Generated (UTC)**: `{run_meta['timestamp_utc']}`")
    lines.append(f"- **Total Runs**: `{run_meta['n_results']}`")
    lines.append(f"- **Elapsed Seconds**: `{run_meta['elapsed_sec']:.2f}s`")
    lines.append(
        f"- **Budget Caps (Equal Across All Arms)**: "
        f"`obs={run_meta['max_obs_budget']}`, "
        f"`evals={run_meta['max_candidate_evals']}`, "
        f"`verifications={run_meta['max_verification_calls']}`, "
        f"`b0_share={run_meta['b0_share']}`, "
        f"`fit_loss={run_meta.get('fit_loss', 'l2')}`, "
        f"`b0_refit_top_k={run_meta.get('b0_refit_top_k', 1)}`"
    )
    lines.append("")

    # 1. Global Integrity Gate
    ig = verdict.get("gates", {}).get("GLOBAL_INTEGRITY_GATE", {})
    lines.append("## 1. Global Integrity Gate")
    lines.append(f"- **Status**: `{ig.get('status', 'FAIL')}`")
    lines.append(f"- **Total Provenance Violations**: `{ig.get('total_provenance_violations', -1)}`")
    if ig.get("errors"):
        lines.append("- **Errors**:")
        for err in ig["errors"]:
            lines.append(f"  - {err}")
    lines.append("")

    # 2. Four Hard Kill Gates + Full Decisive KG3 & KG4 Contrasts (P2)
    gates = verdict.get("gates", {})
    lines.append("## 2. Four Hard Kill-Gate Verdicts (Holm-Bonferroni Adjusted Before Classification)")
    lines.append("")
    lines.append("| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |")
    lines.append("| :--- | :--- | :--- | :---: | :---: |")

    kg1 = gates.get("KG1_bidirectional_vs_best_single", {})
    kg2 = gates.get("KG2_bad_prior_rejection_and_recovery", {})
    kg3 = gates.get("KG3_anti_memorization_grammar_gate_ac", {})
    kg4 = gates.get("KG4_counterfactual_trajectory_gate_b", {})

    rows_g = [
        ("KG1_bidirectional_vs_best_single", kg1, kg1.get("cost_adjusted_stats", {})),
        ("KG2_bad_prior_rejection_and_recovery", kg2, kg2.get("rejection_recall_F_vs_C", {})),
        ("KG3_anti_memorization_grammar_gate_ac", kg3, kg3.get("D_vs_B_gate_a", {})),
        ("KG4_counterfactual_trajectory_gate_b", kg4, kg4.get("F_vs_E_counterfactual_adapted", {})),
    ]
    for g_name, g_obj, st in rows_g:
        lines.append(
            f"| `{g_name}` | **{g_obj.get('status', 'N/A')}** | {_fmt_stat(st)} | "
            f"{_format_md_val(g_obj.get('p_raw'))} | {_format_md_val(g_obj.get('p_holm'))} |"
        )
    lines.append("")

    # Decisive Sub-Contrasts for KG2, KG3, KG4 (P2)
    lines.append("### Decisive Sub-Contrasts (KG2 / KG3 / KG4)")
    lines.append(
        f"- **KG2 Coverage**: present={kg2.get('present_bad_priors', [])} / required={kg2.get('required_bad_priors', [])}; "
        f"Recovery F vs C: {_fmt_stat(kg2.get('recovery_F_vs_C', {}))}; "
        f"F Retention={_format_md_val(kg2.get('F_retention_under_bad_prior'))}, "
        f"F Recovery={_format_md_val(kg2.get('F_recovery_under_bad_prior'))}"
    )
    lines.append(
        f"- **KG3 Gate A (`D vs B`)**: {_fmt_stat(kg3.get('D_vs_B_gate_a', {}))} | "
        f"**Gate A (`D vs A`)**: {_fmt_stat(kg3.get('D_vs_A_gate_a', {}))}"
    )
    lines.append(
        f"- **KG3 Gate C (`D vs A` Disc/Cost)**: {_fmt_stat(kg3.get('D_vs_A_gate_c', {}))} | "
        f"**Gate C (`D vs A` Prim F1)**: {_fmt_stat(kg3.get('D_vs_A_gate_c_prim_f1', {}))}"
    )
    lines.append(
        f"- **KG4 Gate B (`F vs E` CF Adapt)**: {_fmt_stat(kg4.get('F_vs_E_counterfactual_adapted', {}))} | "
        f"**`F vs F_minus` CF Adapt**: {_fmt_stat(kg4.get('F_vs_F_minus_traj_counterfactual_adapted', {}))}"
    )
    lines.append(
        f"- **KG4 Gate B Replay & False Revision**: "
        f"E_replay={_format_md_val(kg4.get('E_replayed_textbook_rate'))}, "
        f"F_replay={_format_md_val(kg4.get('F_replayed_textbook_rate'))}, "
        f"FalseRev(F - F_minus)={_fmt_stat(kg4.get('F_vs_F_minus_traj_false_revision_valid', {}))}"
    )
    lines.append("")

    # 3. All-Arm Summary Table
    lines.append("## 3. All-Arm Summary Across Four Separate Guarantee Accounts")
    lines.append("")
    lines.append(
        "| Arm | Runs | Retention | Discovery | Disc/Cost | Cert Rate | Cert FAR | Recovery | "
        "Rej Recall | Adopt Prec | FalseRev | Hist Pres | CF Adapt | GateC F1 | Avg Obs | Avg Evals | Avg Cost |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for arm_name, row in verdict.get("arm_summary", {}).items():
        lines.append(
            f"| `{arm_name}` | {row['n_runs']} | "
            f"{_format_md_val(row['retention_good_theory'], 3)} | "
            f"{_format_md_val(row['discovery_validated'], 3)} | "
            f"{_format_md_val(row['discovery_per_unit_cost'], 4)} | "
            f"{_format_md_val(row['certified_rate'], 3)} | "
            f"{_format_md_val(row['certification_false_accept_rate'], 3)} | "
            f"{_format_md_val(row['recovery_under_bad_prior'], 3)} | "
            f"{_format_md_val(row['prior_rejection_recall'], 3)} | "
            f"{_format_md_val(row['prior_adoption_precision'], 3)} | "
            f"{_format_md_val(row['false_revision_rate_valid'], 3)} | "
            f"{_format_md_val(row['historical_preservation'], 3)} | "
            f"{_format_md_val(row['counterfactual_adapted'], 3)} | "
            f"{_format_md_val(row['gate_c_prim_f1'], 3)} | "
            f"{_format_md_val(row['avg_used_obs'], 1)} | "
            f"{_format_md_val(row['avg_used_evals'], 1)} | "
            f"{_format_md_val(row['avg_exp_cost'], 1)} |"
        )
    lines.append("")

    # 3b. Three-Layer Certification & Split Gate B Summary (V1-P0-3 & V1-P1-6)
    arm_sum = verdict.get("arm_summary", {})
    if arm_sum:
        lines.append("## 3b. Three-Layer Certification & Split Gate B Summary")
        lines.append("")
        lines.append(
            "| Arm | FAR_local | FAR_scope | FAR_global | Uncertifiable | Cert Prec | "
            "CF Model Adapt | CF Dialectical Adapt |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm_name, row in arm_sum.items():
            lines.append(
                f"| `{arm_name}` | "
                f"{_format_md_val(row.get('far_local'), 3)} | "
                f"{_format_md_val(row.get('far_scope'), 3)} | "
                f"{_format_md_val(row.get('far_global'), 3)} | "
                f"{_format_md_val(row.get('uncertifiable_rate'), 3)} | "
                f"{_format_md_val(row.get('cert_precision'), 3)} | "
                f"{_format_md_val(row.get('counterfactual_model_adaptation'), 3)} | "
                f"{_format_md_val(row.get('dialectical_revision_adaptation'), 3)} |"
            )
        lines.append("")

    # 4. Phase-Regime Breakdown
    reg = verdict.get("regime_breakdown", {})
    if reg:
        lines.append("## 4. Phase-Regime Breakdown (F vs Best Single-Sided Arm per Regime)")
        lines.append("")
        lines.append(
            "| Regime (`info\\|prior\\|q_id`) | Compl? | Best Single | Mean Diff | Rel Gain | 95% CI | Raw p | Holm p (All) | Win? |"
        )
        lines.append("| :--- | :---: | :--- | ---: | ---: | :--- | :---: | :---: | :---: |")
        for reg_name, info in reg.items():
            st = info["stats_cost_adjusted"]
            rg = st.get("rel_gain")
            rg_str = f"{rg * 100:.1f}%" if isinstance(rg, (int, float)) else "—"
            ci_str = f"[{_format_md_val(st.get('ci_low'), 4)}, {_format_md_val(st.get('ci_high'), 4)}]"
            p_raw_r = info.get("p_raw", st.get("p_value"))
            p_holm_all = info.get("p_holm_all_regimes")
            win_str = "YES" if info["meets_10pct_ci_gt_0_and_p"] else "no"
            c_str = "yes" if info["is_complementary_regime"] else "no"
            reg_escaped = reg_name.replace("|", "\\|")
            lines.append(
                f"| `{reg_escaped}` | {c_str} | `{info['best_single_arm']}` | "
                f"{_format_md_val(st.get('mean_diff'), 5)} | {rg_str} | {ci_str} | "
                f"{_format_md_val(p_raw_r, 4)} | {_format_md_val(p_holm_all, 4)} | {win_str} |"
            )
        lines.append("")

    # 4b. Pre-Registered Orthogonal Phase Summary (Per-World + Nested-Best-Single Cluster Bootstrap)
    crs = verdict.get("cluster_regime_summary", {})
    if crs:
        lines.append(
            "## 4b. Pre-Registered Orthogonal Phase Summary (Per-World + Nested-Best-Single Cluster Bootstrap)"
        )
        lines.append("")
        lines.append(
            "| Slice | Cells | (W,S) Clusters | Best Single | Obs Diff | Rel Gain | "
            "Nested 95% CI (W,S) | IU Max-p (W,S) | Nested 95% CI (W,G,P) |"
        )
        lines.append("| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :---: | :--- |")
        for slice_name, sinfo in crs.items():
            ws = sinfo.get("nested_cluster_world_seed", {})
            wgp = sinfo.get("nested_cluster_world_gate_prior", {})
            rg = ws.get("rel_gain")
            rg_str = f"{rg * 100:+.1f}%" if isinstance(rg, (int, float)) and math.isfinite(rg) else "—"
            ws_ci = f"[{_format_md_val(ws.get('ci_low'), 5)}, {_format_md_val(ws.get('ci_high'), 5)}]"
            wgp_ci = f"[{_format_md_val(wgp.get('ci_low'), 5)}, {_format_md_val(wgp.get('ci_high'), 5)}]"
            lines.append(
                f"| `{slice_name}` | {sinfo.get('n_cells', 0)} | {ws.get('n_clusters', 0)} | "
                f"`{ws.get('obs_best_single') or '—'}` | "
                f"{_format_md_val(ws.get('obs_diff'), 5)} | {rg_str} | "
                f"{ws_ci} | {_format_md_val(ws.get('intersection_union_max_p'), 4)} | {wgp_ci} |"
            )
        lines.append("")

        # Per-world heterogeneity breakdown (highlight LOW_q_fid vs HIGH_q_fid and any present slices)
        priority_slices = [s for s in ("LOW_q_fid (LH+LL)", "HIGH_q_fid (HH+HL)") if s in crs]
        if not priority_slices:
            priority_slices = list(crs.keys())
        lines.append("### Per-World Heterogeneity (`LOW_q_fid` vs `HIGH_q_fid`)")
        lines.append("")
        lines.append(
            "| Slice | World | Cells | F D/C (Disc, Ret) | Best Single | Best D/C (Disc, Ret) | Rel Gain |"
        )
        lines.append("| :--- | :--- | ---: | :--- | :--- | :--- | ---: |")
        for slice_name in priority_slices:
            pw = crs[slice_name].get("per_world", {})
            for wid, winfo in sorted(pw.items()):
                rgw = winfo.get("rel_gain_dc")
                rgw_str = f"{rgw * 100:+.1f}%" if isinstance(rgw, (int, float)) and math.isfinite(rgw) else "—"
                f_str = (
                    f"{_format_md_val(winfo.get('F_dc'), 5)} "
                    f"({_format_md_val(winfo.get('F_disc'), 3)}, {_format_md_val(winfo.get('F_ret'), 3)})"
                )
                b_str = (
                    f"{_format_md_val(winfo.get('best_single_dc'), 5)} "
                    f"({_format_md_val(winfo.get('best_single_disc'), 3)}, {_format_md_val(winfo.get('best_single_ret'), 3)})"
                )
                lines.append(
                    f"| `{slice_name}` | `{wid}` | {winfo.get('n_cells', 0)} | {f_str} | "
                    f"`{winfo.get('best_single_arm', '—')}` | {b_str} | {rgw_str} |"
                )
        lines.append("")

    # 4c. Fair Coverage Contrast (F vs A_fair_coverage vs Best(A..E))
    fcc = verdict.get("fair_coverage_contrast", {})
    if fcc:
        lines.append("## 4c. Fair Coverage Contrast (`F vs A_fair_coverage` & `F vs best(A..E)`)")
        lines.append("")
        lines.append(
            "| Slice | Cells | (W,S) | F vs A_cov D/C Diff (Rel) | F vs A_cov 95% CI | F vs A_cov p | "
            "F vs A_cov Disc Diff | F vs Best(A..E) D/C Diff (Rel) | F vs Best(A..E) 95% CI | F vs Best(A..E) p |"
        )
        lines.append("| :--- | ---: | ---: | :--- | :--- | :---: | ---: | :--- | :--- | :---: |")
        for slice_name, sinfo in fcc.items():
            fc = sinfo.get("F_vs_A_fair_coverage", {})
            fae = sinfo.get("F_vs_best_A_to_E") or {}
            rg_c = fc.get("rel_gain")
            rg_c_str = f"{rg_c * 100:+.1f}%" if isinstance(rg_c, (int, float)) and math.isfinite(rg_c) else "—"
            fc_ci = f"[{_format_md_val(fc.get('ci_low'), 5)}, {_format_md_val(fc.get('ci_high'), 5)}]"
            if fae:
                rg_ae = fae.get("rel_gain")
                rg_ae_str = f"{rg_ae * 100:+.1f}%" if isinstance(rg_ae, (int, float)) and math.isfinite(rg_ae) else "—"
                ae_diff_str = f"{_format_md_val(fae.get('dc_diff'), 5)} ({rg_ae_str})"
                ae_ci = f"[{_format_md_val(fae.get('ci_low'), 5)}, {_format_md_val(fae.get('ci_high'), 5)}]"
                ae_p = _format_md_val(fae.get("p_value"), 4)
            else:
                ae_diff_str, ae_ci, ae_p = "—", "—", "—"
            lines.append(
                f"| `{slice_name}` | {sinfo.get('n_cells', 0)} | {fc.get('n_clusters', 0)} | "
                f"{_format_md_val(fc.get('dc_diff'), 5)} ({rg_c_str}) | {fc_ci} | "
                f"{_format_md_val(fc.get('p_value'), 4)} | {_format_md_val(fc.get('disc_diff'), 4)} | "
                f"{ae_diff_str} | {ae_ci} | {ae_p} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def run_experiment_matrix(
    output_dir: str | Path,
    worlds: Sequence[str] | None = None,
    arms: Sequence[ArmName] | None = None,
    gates: Sequence[GateMode] | None = None,
    priors: Sequence[PriorQuality] | None = None,
    info_conditions: Sequence[str] = ("HH", "HL", "LH", "LL"),
    q_id_levels: Sequence[str] = ("full",),
    seeds: Sequence[int] = (0, 1, 2),
    max_obs_budget: int = 36,
    max_candidate_evals: int = 80,
    max_verification_calls: int = 12,
    b0_share: float = 0.25,
    n_bootstrap: int = 1000,
    is_smoke: bool = False,
    fit_loss: str = "l2",
    b0_refit_top_k: int = 1,
) -> dict[str, Any]:
    """Run specified experiment grid and write all 5 auditable artifacts."""
    if fit_loss not in ("l2", "huber"):
        raise ValueError(f"Unsupported fit_loss={fit_loss!r}; expected 'l2' or 'huber'.")
    if int(b0_refit_top_k) < 1:
        raise ValueError(f"b0_refit_top_k must be >= 1, got {b0_refit_top_k!r}.")
    b0_refit_top_k = int(b0_refit_top_k)

    t0 = time.perf_counter()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    requested_worlds = list_worlds() if worlds is None else worlds
    run_worlds = [get_world(wid, fit_loss=fit_loss) for wid in requested_worlds]
    world_ids = tuple(world.world_id for world in run_worlds)
    arm_list = tuple(arms) if arms is not None else tuple(ArmName)
    gate_list = tuple(gates) if gates is not None else tuple(GateMode)
    prior_list = tuple(priors) if priors is not None else tuple(PriorQuality)
    cond_list = tuple(info_conditions)
    qid_list = tuple(q_id_levels)
    seed_list = tuple(int(s) for s in seeds)

    results: list[RunResult] = []
    for world in run_worlds:
        for q_id_level in qid_list:
            specs_map = get_info_quality_specs(q_id_level=q_id_level)
            for cond in cond_list:
                info_spec = specs_map[cond]
                for gate_mode in gate_list:
                    for prior_quality in prior_list:
                        for seed in seed_list:
                            for arm in arm_list:
                                world.reset_fit_counter()
                                res = run_arm(
                                    world=world,
                                    arm=arm,
                                    prior_quality=prior_quality,
                                    gate_mode=gate_mode,
                                    info_spec=info_spec,
                                    seed=seed,
                                    max_obs_budget=max_obs_budget,
                                    max_candidate_evals=max_candidate_evals,
                                    max_verification_calls=max_verification_calls,
                                    b0_share=b0_share,
                                    q_id_level=q_id_level,
                                    fit_loss=fit_loss,
                                    b0_refit_top_k=b0_refit_top_k,
                                )
                                fit_calls = int(world.fit_call_count)
                                if fit_calls != int(res.budget["used_evals"]):
                                    raise RuntimeError(
                                        f"Fit-count mismatch on {world.world_id}/{arm.value}/seed={seed}: "
                                        f"world.fit_call_count={fit_calls} != used_evals={res.budget['used_evals']}"
                                    )
                                res.budget["world_fit_call_count"] = fit_calls
                                results.append(res)

    elapsed = time.perf_counter() - t0
    expected_cells = set(itertools.product(
        seed_list, world_ids, (g.value for g in gate_list), (p.value for p in prior_list),
        cond_list, qid_list,
    ))
    verdict = evaluate_kill_gates(
        results, n_bootstrap=n_bootstrap, seed=42, expected_cell_keys=expected_cells, is_smoke=is_smoke,
    )

    # 1. results.jsonl
    results_path = out_path / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(_sanitize_for_json(r), sort_keys=True) + "\n")

    # 2. summary_by_cell.csv (explicitly keyed with q_id_level!)
    grouped: dict[tuple[str, str, str, str, str, str], list[RunResult]] = defaultdict(list)
    for r in results:
        grouped[(r.world_id, r.gate_mode.value, r.prior_quality.value, r.info_condition, r.q_id_level, r.arm.value)].append(r)

    csv_path = out_path / "summary_by_cell.csv"
    fieldnames = [
        "world_id",
        "gate_mode",
        "prior_quality",
        "info_condition",
        "q_id_level",
        "arm",
        "n_seeds",
        "retention_good_theory",
        "discovery_validated",
        "discovery_per_unit_cost",
        "certified_rate",
        "certification_false_accept_rate",
        "recovery_under_bad_prior",
        "prior_rejection_recall",
        "prior_adoption_precision",
        "scope_id_accuracy",
        "historical_preservation",
        "counterfactual_adapted",
        "heldout_mse_all",
        "used_obs",
        "used_evals",
        "used_verifications",
        "total_exp_cost",
        "provenance_violations",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (wid, gm, pq, cond, qid, arm_v), recs in sorted(grouped.items()):
            row = {
                "world_id": wid,
                "gate_mode": gm,
                "prior_quality": pq,
                "info_condition": cond,
                "q_id_level": qid,
                "arm": arm_v,
                "n_seeds": len(recs),
                "retention_good_theory": _finite_mean([r.metrics.retention_good_theory for r in recs]),
                "discovery_validated": _finite_mean([r.metrics.discovery_validated for r in recs]),
                "discovery_per_unit_cost": _finite_mean([r.metrics.discovery_per_unit_cost for r in recs]),
                "certified_rate": _finite_mean([1.0 if r.is_certified else 0.0 for r in recs]),
                "certification_false_accept_rate": _finite_mean([r.metrics.certification_false_accept_rate for r in recs]),
                "recovery_under_bad_prior": _finite_mean([r.metrics.recovery_under_bad_prior for r in recs]),
                "prior_rejection_recall": _finite_mean([r.metrics.prior_rejection_recall for r in recs]),
                "prior_adoption_precision": _finite_mean([r.metrics.prior_adoption_precision for r in recs]),
                "scope_id_accuracy": _finite_mean([r.metrics.scope_id_accuracy for r in recs]),
                "historical_preservation": _finite_mean([r.metrics.historical_preservation for r in recs]),
                "counterfactual_adapted": _finite_mean([r.metrics.counterfactual_adapted for r in recs]),
                "heldout_mse_all": _finite_mean([r.metrics.heldout_mse_all for r in recs]),
                "used_obs": _finite_mean([float(r.budget["used_obs"]) for r in recs]),
                "used_evals": _finite_mean([float(r.budget["used_evals"]) for r in recs]),
                "used_verifications": _finite_mean([float(r.budget["used_verifications"]) for r in recs]),
                "total_exp_cost": _finite_mean([float(r.budget["total_exp_cost"]) for r in recs]),
                "provenance_violations": sum(int(r.metrics.provenance_violations) for r in recs),
            }
            writer.writerow(row)

    # 3. kill_gate_verdict.json
    verdict_path = out_path / "kill_gate_verdict.json"
    with verdict_path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(verdict), f, indent=2, sort_keys=True)

    # 4. kill_gate_report.md
    run_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "is_smoke": bool(is_smoke),
        "n_results": len(results),
        "elapsed_sec": round(elapsed, 4),
        "worlds": list(world_ids),
        "arms": [a.value for a in arm_list],
        "gates": [g.value for g in gate_list],
        "priors": [p.value for p in prior_list],
        "info_conditions": list(cond_list),
        "q_id_levels": list(qid_list),
        "seeds": list(seed_list),
        "max_obs_budget": max_obs_budget,
        "max_candidate_evals": max_candidate_evals,
        "max_verification_calls": max_verification_calls,
        "b0_share": b0_share,
        "fit_loss": fit_loss,
        "b0_refit_top_k": b0_refit_top_k,
    }
    report_path = out_path / "kill_gate_report.md"
    report_path.write_text(_build_markdown_report(verdict, run_meta, is_smoke=is_smoke), encoding="utf-8")

    # 5. manifest_sha256.json
    artifact_files = [results_path, csv_path, verdict_path, report_path]
    manifest = {
        "run_metadata": run_meta,
        "files_sha256": {p.name: _sha256_file(p) for p in artifact_files},
    }
    manifest_path = out_path / "manifest_sha256.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    return {
        "output_dir": str(out_path),
        "n_results": len(results),
        "elapsed_sec": elapsed,
        "verdict": verdict,
        "manifest": manifest,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CAD-RSI Paper 2 Kill-Gate Matrix Runner")
    parser.add_argument("--output-dir", type=str, default="outputs/kill_gate_run")
    parser.add_argument("--worlds", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--info-conditions", nargs="+", default=["HH", "HL", "LH", "LL"])
    parser.add_argument("--q-id-levels", nargs="+", default=["full"])
    parser.add_argument("--max-obs-budget", type=int, default=36)
    parser.add_argument("--max-candidate-evals", type=int, default=80)
    parser.add_argument("--max-verification-calls", type=int, default=12)
    parser.add_argument("--b0-share", type=float, default=0.25)
    parser.add_argument("--fit-loss", type=str, choices=["l2", "huber"], default="l2")
    parser.add_argument("--b0-refit-top-k", type=int, default=1)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    out = run_experiment_matrix(
        output_dir=args.output_dir,
        worlds=args.worlds,
        info_conditions=args.info_conditions,
        q_id_levels=args.q_id_levels,
        seeds=args.seeds,
        max_obs_budget=args.max_obs_budget,
        max_candidate_evals=args.max_candidate_evals,
        max_verification_calls=args.max_verification_calls,
        b0_share=args.b0_share,
        n_bootstrap=args.n_bootstrap,
        is_smoke=args.smoke,
        fit_loss=args.fit_loss,
        b0_refit_top_k=args.b0_refit_top_k,
    )
    print(
        f"[CAD-RSI] Completed {out['n_results']} runs in {out['elapsed_sec']:.2f}s | "
        f"Overall Verdict: {out['verdict']['overall_verdict']} | "
        f"Integrity: {out['verdict']['gates']['GLOBAL_INTEGRITY_GATE']['status']}"
    )


if __name__ == "__main__":
    main()
