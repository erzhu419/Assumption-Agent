"""Reproducible Experiment Matrix Runner & Artifact Serializer for CAD-RSI Kill-Gate.

Saves 5 auditable artifacts into `output_dir`:
1. `results.jsonl`          - Every single `RunResult` record (NaN -> null).
2. `summary_by_cell.csv`    - Aggregated cell metrics across seeds.
3. `kill_gate_verdict.json` - Paired bootstrap CIs, Holm p-values, KG1..KG4 verdicts.
4. `kill_gate_report.md`    - Human-readable Markdown report & integrity audit.
5. `manifest_sha256.json`   - SHA256 hashes of all generated artifacts + run metadata.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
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
    """Recursively convert Enums, dataclasses, and non-finite floats for strict JSON."""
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


def _build_markdown_report(
    verdict: dict[str, Any],
    run_meta: dict[str, Any],
) -> str:
    lines: list[str] = []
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
        f"`b0_share={run_meta['b0_share']}`"
    )
    lines.append("")

    # Global Integrity Gate
    ig = verdict.get("gates", {}).get("GLOBAL_INTEGRITY_GATE", {})
    lines.append("## 1. Global Integrity Gate")
    lines.append(f"- **Status**: `{ig.get('status', 'FAIL')}`")
    lines.append(f"- **Total Provenance Violations**: `{ig.get('total_provenance_violations', -1)}`")
    if ig.get("errors"):
        lines.append("- **Errors**:")
        for err in ig["errors"]:
            lines.append(f"  - {err}")
    lines.append("")

    # Hard Kill Gates Table
    lines.append("## 2. Four Hard Kill-Gate Verdicts (Holm-Bonferroni Adjusted)")
    lines.append("")
    lines.append("| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |")
    lines.append("| :--- | :--- | :--- | :---: | :---: |")

    gates = verdict.get("gates", {})
    gate_specs = [
        ("KG1_bidirectional_vs_best_single", "cost_adjusted_stats"),
        ("KG2_bad_prior_rejection_and_recovery", "rejection_recall_F_vs_C"),
        ("KG3_anti_memorization_grammar_gate_ac", "D_vs_B_gate_a"),
        ("KG4_counterfactual_trajectory_gate_b", "F_vs_E_counterfactual_adapted"),
    ]
    for g_key, stat_key in gate_specs:
        g = gates.get(g_key, {})
        st = g.get(stat_key, {})
        diff_str = (
            f"{_format_md_val(st.get('mean_diff'))} "
            f"[{_format_md_val(st.get('ci_low'))}, {_format_md_val(st.get('ci_high'))}] "
            f"(n={st.get('n_pairs', 0)})"
        )
        lines.append(
            f"| `{g_key}` | **{g.get('status', 'N/A')}** | {diff_str} | "
            f"{_format_md_val(g.get('p_raw'))} | {_format_md_val(g.get('p_holm'))} |"
        )
    lines.append("")

    # Arm Summary Table (4 Separate Guarantee Accounts)
    lines.append("## 3. Seven-Arm Summary Across Four Separate Guarantee Accounts")
    lines.append("")
    lines.append(
        "| Arm | Runs | Retention | Discovery | Disc/Cost | Cert FAR | Recovery (Bad Prior) | "
        "Rej Recall | Adopt Prec | Hist Pres | CF Adapt | Avg Obs | Avg Evals |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for arm_name, row in verdict.get("arm_summary", {}).items():
        lines.append(
            f"| `{arm_name}` | {row['n_runs']} | "
            f"{_format_md_val(row['retention_good_theory'], 3)} | "
            f"{_format_md_val(row['discovery_validated'], 3)} | "
            f"{_format_md_val(row['discovery_per_unit_cost'], 4)} | "
            f"{_format_md_val(row['certification_false_accept_rate'], 3)} | "
            f"{_format_md_val(row['recovery_under_bad_prior'], 3)} | "
            f"{_format_md_val(row['prior_rejection_recall'], 3)} | "
            f"{_format_md_val(row['prior_adoption_precision'], 3)} | "
            f"{_format_md_val(row['historical_preservation'], 3)} | "
            f"{_format_md_val(row['counterfactual_adapted'], 3)} | "
            f"{_format_md_val(row['avg_used_obs'], 1)} | "
            f"{_format_md_val(row['avg_used_evals'], 1)} |"
        )
    lines.append("")

    # Regime Breakdown
    reg = verdict.get("regime_breakdown", {})
    if reg:
        lines.append("## 4. Phase-Regime Breakdown (F vs Best Single-Sided Arm per Regime)")
        lines.append("")
        lines.append("| Regime (`info|prior`) | Best Single | Mean Diff | Rel Gain | 95% CI | >=+10% & CI>0 |")
        lines.append("| :--- | :--- | ---: | ---: | :--- | :---: |")
        for reg_name, info in reg.items():
            st = info["stats_cost_adjusted"]
            rg = st.get("rel_gain")
            rg_str = f"{rg * 100:.1f}%" if isinstance(rg, (int, float)) else "—"
            ci_str = f"[{_format_md_val(st.get('ci_low'), 4)}, {_format_md_val(st.get('ci_high'), 4)}]"
            win_str = "YES" if info["meets_10pct_ci_gt_0"] else "no"
            lines.append(
                f"| `{reg_name}` | `{info['best_single_arm']}` | "
                f"{_format_md_val(st.get('mean_diff'), 5)} | {rg_str} | {ci_str} | {win_str} |"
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
) -> dict[str, Any]:
    """Run specified experiment grid and write all 5 auditable artifacts."""
    t0 = time.perf_counter()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    world_ids = tuple(worlds) if worlds is not None else list_worlds()
    arm_list = tuple(arms) if arms is not None else tuple(ArmName)
    gate_list = tuple(gates) if gates is not None else tuple(GateMode)
    prior_list = tuple(priors) if priors is not None else tuple(PriorQuality)
    cond_list = tuple(info_conditions)
    qid_list = tuple(q_id_levels)
    seed_list = tuple(int(s) for s in seeds)

    results: list[RunResult] = []
    for world_id in world_ids:
        world = get_world(world_id)
        for q_id_level in qid_list:
            specs_map = get_info_quality_specs(q_id_level=q_id_level)
            for cond in cond_list:
                info_spec = specs_map[cond]
                # Tag condition with q_id_level if sweeping multiple q_id levels
                cond_label = cond if len(qid_list) == 1 else f"{cond}_qid_{q_id_level}"
                for gate_mode in gate_list:
                    for prior_quality in prior_list:
                        for seed in seed_list:
                            for arm in arm_list:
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
                                )
                                if cond_label != res.info_condition:
                                    res = dataclasses.replace(res, info_condition=cond_label)
                                results.append(res)

    elapsed = time.perf_counter() - t0
    verdict = evaluate_kill_gates(results, n_bootstrap=n_bootstrap, seed=42)

    # 1. results.jsonl
    results_path = out_path / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(_sanitize_for_json(r), sort_keys=True) + "\n")

    # 2. summary_by_cell.csv
    grouped: dict[tuple[str, str, str, str, str], list[RunResult]] = defaultdict(list)
    for r in results:
        grouped[(r.world_id, r.gate_mode.value, r.prior_quality.value, r.info_condition, r.arm.value)].append(r)

    csv_path = out_path / "summary_by_cell.csv"
    fieldnames = [
        "world_id",
        "gate_mode",
        "prior_quality",
        "info_condition",
        "arm",
        "n_seeds",
        "retention_good_theory",
        "discovery_validated",
        "discovery_per_unit_cost",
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
        "provenance_violations",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (wid, gm, pq, cond, arm_v), recs in sorted(grouped.items()):
            row = {
                "world_id": wid,
                "gate_mode": gm,
                "prior_quality": pq,
                "info_condition": cond,
                "arm": arm_v,
                "n_seeds": len(recs),
                "retention_good_theory": _finite_mean([r.metrics.retention_good_theory for r in recs]),
                "discovery_validated": _finite_mean([r.metrics.discovery_validated for r in recs]),
                "discovery_per_unit_cost": _finite_mean([r.metrics.discovery_per_unit_cost for r in recs]),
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
    }
    report_path = out_path / "kill_gate_report.md"
    report_path.write_text(_build_markdown_report(verdict, run_meta), encoding="utf-8")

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
    parser.add_argument("--n-bootstrap", type=int, default=1000)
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
    )
    print(
        f"[CAD-RSI] Completed {out['n_results']} runs in {out['elapsed_sec']:.2f}s | "
        f"Overall Verdict: {out['verdict']['overall_verdict']} | "
        f"Integrity: {out['verdict']['gates']['GLOBAL_INTEGRITY_GATE']['status']}"
    )


if __name__ == "__main__":
    main()
