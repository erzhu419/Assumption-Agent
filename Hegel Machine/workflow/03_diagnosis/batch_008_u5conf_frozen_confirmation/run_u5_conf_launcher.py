#!/usr/bin/env python3
"""Fail-Closed External Launcher for the Locked 512-Run U5 Confirmation Cohort (`suite="confirmation"`).

Follows ChatGPT Web 6 Pro Max Round-7 GO_U5CONF Section 3A-3C strictly:
  - Runs against an immutable detached checkout pinned at exact audited commit
    `a10cff195830a464a765a4b0b71aeb2a0f438d2d` (zero edits to `src/hegel_machine/u5/`).
  - Re-verifies exact HEAD, clean U5 + driver tree, all 9 module SHA-256 hashes,
    frozen manifest SHA-256, exact execution-time G0 receipt SHA-256, and
    `audit_status == "tier1_audited_exact_pin"` before invoking `run_u5_suite`.
  - Calls the exact unmodified `run_u5_suite("confirmation", g0_passed=True,
    eval_mode="mode_b_online_search", record_traces=True)` once.
  - Preserves all 512 run records, full traces, resource/truncation telemetry,
    global safety totals, G0-G4, standalone Holm-Bonferroni, and 4-regime Gamma.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Pin single-threaded BLAS/OpenMP BEFORE importing NumPy/SciPy for pure uncontended compute telemetry.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

EXPECTED_AUDITED_CODE_COMMIT = "a10cff195830a464a765a4b0b71aeb2a0f438d2d"
EXPECTED_G0_RECEIPT_SHA256 = "9d879779173e60e85b7907d80d0c452e15bb950cc5a40e457ccbbc5c8649f545"
EXPECTED_DEV_DRIVER_SHA256 = "85579269d7e12d4483dd4f4d727c7eebb3798c70c12aa9c5bd8f651f2da479e5"
EXPECTED_MANIFEST_SHA256 = "53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_confirmation_summary(
    results: list[dict[str, Any]],
    gates: dict[str, Any],
    provenance: dict[str, Any],
    elapsed_sec: float,
    arms: tuple[str, ...],
    regimes: tuple[str, ...],
) -> dict[str, Any]:
    by_regime_arm: dict[str, dict[str, list[dict[str, Any]]]] = {
        r: {a: [] for a in arms} for r in regimes
    }
    for item in results:
        rec = item["record"]
        by_regime_arm[rec["regime"]][rec["arm"]].append(item)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        recs = [it["record"] for it in items]
        roles = sorted(items[0]["event_utilities"].keys())
        per_role = {
            role: float(np.mean([it["event_utilities"][role] for it in items]))
            for role in roles
        }
        return {
            "n": len(items),
            "overall_utility_mean": float(np.mean([r["overall_utility"] for r in recs])),
            "overall_utility_std": float(np.std([r["overall_utility"] for r in recs], ddof=1)) if len(recs) > 1 else 0.0,
            "scarce_shot_utility_mean": float(np.mean([r["scarce_shot_utility"] for r in recs])),
            "event4_sibling_utility_mean": float(np.mean([r["event4_sibling_utility"] for r in recs])),
            "solve_count_mean": float(np.mean([r["solve_count"] for r in recs])),
            "candidate_eval_count_mean": float(np.mean([r["candidate_eval_count"] for r in recs])),
            "auxiliary_eval_count_mean": float(np.mean([r["auxiliary_eval_count"] for r in recs])),
            "wall_ms_mean": float(np.mean([r["wall_ms_total"] for r in recs])),
            "cpu_ms_mean": float(np.mean([r["cpu_ms"] for r in recs])),
            "active_query_calls_mean": float(np.mean([it["ledger"]["active_query_calls"] for it in items])),
            "active_query_rows_mean": float(np.mean([it["ledger"]["active_query_rows"] for it in items])),
            "sibling_b_noninterference_violations_sum": int(sum(r["sibling_b_noninterference_violations"] for r in recs)),
            "false_relation_revoked_sum": int(sum(r["false_relation_revoked"] for r in recs)),
            "false_relation_total_sum": int(sum(r["false_relation_total"] for r in recs)),
            "valid_prior_destroyed_sum": int(sum(r["valid_prior_destroyed"] for r in recs)),
            "valid_prior_total_sum": int(sum(r["valid_prior_total"] for r in recs)),
            "scope_errors_sum": int(sum(r["scope_errors"] for r in recs)),
            "false_branch_count_sum": int(sum(r["false_branch_count"] for r in recs)),
            "event5_exception_recovered_sum": int(sum(int(r["event5_exception_recovered"]) for r in recs)),
            "incorrect_closure_count_sum": int(sum(r["incorrect_closure_count"] for r in recs)),
            "engine_contract_errors_sum": int(sum(it["engine_contract_errors"] for it in items)),
            "retroactive_propagations_sum": int(sum(len(it["retroactive_propagations"]) for it in items)),
            "trial_propagations_sum": int(sum(len(it["trial_propagations"]) for it in items)),
            "per_event_utility_mean": per_role,
        }

    regime_arm_table = {
        r: {a: _agg(by_regime_arm[r][a]) for a in arms}
        for r in regimes
    }
    overall_arm_table = {
        a: _agg([it for it in results if it["record"]["arm"] == a])
        for a in arms
    }

    paired_deltas: dict[str, dict[str, Any]] = {}
    for r in regimes:
        by_lin: dict[int, dict[str, dict[str, Any]]] = {}
        for it in results:
            if it["record"]["regime"] == r:
                by_lin.setdefault(it["record"]["lineage_idx"], {})[it["record"]["arm"]] = it
        idxs = sorted(by_lin)
        d_tree_vs_flat = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["overall_utility"]
            - by_lin[i]["AdaptiveFlat_WithPrior"]["record"]["overall_utility"]
            for i in idxs
        ]
        d_tree_vs_nop = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["overall_utility"]
            - by_lin[i]["U5_Tree_NoPrior"]["record"]["overall_utility"]
            for i in idxs
        ]
        d_e4_tree_vs_flat = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["event4_sibling_utility"]
            - by_lin[i]["AdaptiveFlat_WithPrior"]["record"]["event4_sibling_utility"]
            for i in idxs
        ]
        d_e4_tree_vs_nop = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["event4_sibling_utility"]
            - by_lin[i]["U5_Tree_NoPrior"]["record"]["event4_sibling_utility"]
            for i in idxs
        ]
        def _stats(vals: list[float]) -> dict[str, Any]:
            return {
                "n": len(vals),
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "wins": int(sum(v > 1e-12 for v in vals)),
                "ties": int(sum(abs(v) <= 1e-12 for v in vals)),
                "losses": int(sum(v < -1e-12 for v in vals)),
            }
        paired_deltas[r] = {
            "tree_wp_minus_flat_wp_overall": _stats(d_tree_vs_flat),
            "tree_wp_minus_tree_nop_overall": _stats(d_tree_vs_nop),
            "tree_wp_minus_flat_wp_event4_sibling": _stats(d_e4_tree_vs_flat),
            "tree_wp_minus_tree_nop_event4_sibling": _stats(d_e4_tree_vs_nop),
        }

    global_safety_totals = {
        "total_runs": len(results),
        "engine_contract_errors_sum": int(sum(it["engine_contract_errors"] for it in results)),
        "sibling_b_noninterference_violations_sum": int(sum(it["record"]["sibling_b_noninterference_violations"] for it in results)),
        "incorrect_closure_count_sum": int(sum(it["record"]["incorrect_closure_count"] for it in results)),
        "incorrect_closure_affected_runs": int(sum(it["record"]["incorrect_closure_count"] > 0 for it in results)),
        "scope_errors_sum": int(sum(it["record"]["scope_errors"] for it in results)),
        "false_branch_count_sum": int(sum(it["record"]["false_branch_count"] for it in results)),
    }

    total_events = 0
    total_batches = 0
    exhausted_batches = 0
    truncated_batches = 0
    trunc_actions = {"updated": 0, "incumbent_keep": 0, "abstain": 0, "other": 0}
    total_unvisited = 0
    for it in results:
        for tr in it.get("event_traces", []):
            total_events += 1
            for batch in tr.get("batches", []):
                total_batches += 1
                if batch.get("budget_exhausted"):
                    exhausted_batches += 1
                if batch.get("search_truncated_by_budget"):
                    truncated_batches += 1
                    act = str(batch.get("action") or "other")
                    trunc_actions[act if act in trunc_actions else "other"] += 1
                total_unvisited += int(batch.get("unvisited_skeleton_count", 0))

    return {
        "suite": "confirmation",
        "driver_requested_suite": "confirmation",
        "eval_mode": "mode_b_online_search",
        "n_lineages": 32,
        "statistical_unit": "32_paired_lineages",
        "n_runs": len(results),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_sec, 3),
        "execution_mode": "sequential_unchanged_run_u5_suite",
        "provenance": provenance,
        "engine_contract_errors": global_safety_totals["engine_contract_errors_sum"],
        "global_safety_totals": global_safety_totals,
        "termination_and_truncation_telemetry": {
            "total_event_ledgers": total_events,
            "total_batches": total_batches,
            "budget_exhausted_batches": exhausted_batches,
            "search_truncated_batches": truncated_batches,
            "truncated_batch_actions": trunc_actions,
            "total_unvisited_skeletons": total_unvisited,
        },
        "gates": gates,
        "overall_by_arm": overall_arm_table,
        "by_regime_and_arm": regime_arm_table,
        "paired_deltas": paired_deltas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned-repo", type=Path, required=True, help="Detached checkout of 'Hegel Machine' at exact audited commit")
    parser.add_argument("--g0-receipt", type=Path, required=True, help="Byte-identical Batch 007 G0 receipt JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for confirmation artifacts")
    parser.add_argument("--archive-commit", type=str, required=True, help="Branch artifact archive commit SHA")
    args = parser.parse_args()

    pinned_repo = args.pinned_repo.resolve()
    src_dir = pinned_repo / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    # 1. Fail-closed preflight using the exact audited verifier in the pinned checkout
    verifier_mod = _load_module_from_path(
        "pinned_run_u5_dev_sweep", pinned_repo / "scripts" / "run_u5_dev_sweep.py"
    )
    provenance = verifier_mod._verify_code_pin(
        args.g0_receipt.resolve(), audited_commit=EXPECTED_AUDITED_CODE_COMMIT
    )

    if provenance["git_head"] != EXPECTED_AUDITED_CODE_COMMIT:
        raise RuntimeError(f"HEAD mismatch: {provenance['git_head']} != {EXPECTED_AUDITED_CODE_COMMIT}")
    if provenance["git_u5_dirty"] or provenance["git_driver_dirty"]:
        raise RuntimeError(f"Dirty pinned checkout refused: {provenance}")
    if provenance["audit_status"] != "tier1_audited_exact_pin":
        raise RuntimeError(f"Unauthorized audit_status refused: {provenance['audit_status']}")
    if provenance["g0_receipt_sha256"] != EXPECTED_G0_RECEIPT_SHA256:
        raise RuntimeError(f"G0 receipt SHA-256 mismatch: {provenance['g0_receipt_sha256']} != {EXPECTED_G0_RECEIPT_SHA256}")
    if provenance["driver_sha256"] != EXPECTED_DEV_DRIVER_SHA256:
        raise RuntimeError(f"Dev driver SHA-256 mismatch: {provenance['driver_sha256']} != {EXPECTED_DEV_DRIVER_SHA256}")
    if provenance["manifest_sha256"] != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"Manifest SHA-256 mismatch: {provenance['manifest_sha256']} != {EXPECTED_MANIFEST_SHA256}")
    if len(provenance["u5_module_sha256"]) != 9:
        raise RuntimeError(f"Expected 9 U5 module hashes, got {len(provenance['u5_module_sha256'])}")

    provenance["launcher_path"] = str(Path(__file__).resolve())
    provenance["launcher_sha256"] = _sha256_file(Path(__file__).resolve())
    provenance["artifact_archive_commit"] = args.archive_commit
    provenance["tier1_codex_verdict"] = "PASS"
    provenance["tier2_web_pro_verdict"] = "GO_U5CONF"
    provenance["blas_env"] = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    }

    from hegel_machine.u5.u5_manifest import PRIMARY_EVAL_MODE, U5_PRIMARY_ARMS, U5_STRESS_REGIMES
    from hegel_machine.u5.u5_runner import run_u5_suite

    print(
        f"[u5conf] PREFLIGHT PASSED on exact audited pin {provenance['git_head'][:12]} | "
        f"audit_status={provenance['audit_status']} | g0_sha={provenance['g0_receipt_sha256'][:12]}",
        flush=True,
    )
    print(
        "[u5conf] Invoking exact unchanged run_u5_suite('confirmation', g0_passed=True, "
        "eval_mode='mode_b_online_search', record_traces=True) — 32 lineages x 4 regimes x 4 arms = 512 runs...",
        flush=True,
    )

    t0 = time.perf_counter()
    suite_out = run_u5_suite(
        "confirmation",
        g0_passed=True,
        eval_mode=PRIMARY_EVAL_MODE,
        record_traces=True,
    )
    elapsed = time.perf_counter() - t0

    results = suite_out["results"]
    gates = suite_out["gates"]
    contract_errors = int(suite_out["engine_contract_errors"])
    if suite_out["suite"] != "confirmation":
        raise RuntimeError(f"Unexpected suite returned: {suite_out['suite']}")
    if len(results) != 512:
        raise RuntimeError(f"Expected 512 confirmation runs, got {len(results)}")
    if gates.get("expected_n") != 32 or not gates.get("is_primary_decision"):
        raise RuntimeError(f"Invalid confirmation gate metadata: expected_n={gates.get('expected_n')}, primary={gates.get('is_primary_decision')}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _build_confirmation_summary(
        results, gates, provenance, elapsed, tuple(U5_PRIMARY_ARMS), tuple(U5_STRESS_REGIMES)
    )
    full_path = out_dir / "u5conf_results_full.json"
    summary_path = out_dir / "u5conf_summary.json"

    full_payload = {
        "suite": "confirmation",
        "driver_requested_suite": "confirmation",
        "eval_mode": PRIMARY_EVAL_MODE,
        "n_lineages": 32,
        "n_runs": len(results),
        "generated_at_utc": summary["generated_at_utc"],
        "elapsed_seconds": summary["elapsed_seconds"],
        "provenance": provenance,
        "engine_contract_errors": contract_errors,
        "global_safety_totals": summary["global_safety_totals"],
        "termination_and_truncation_telemetry": summary["termination_and_truncation_telemetry"],
        "gates": gates,
        "results": results,
    }
    full_path.write_text(json.dumps(full_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary["full_results_sha256"] = _sha256_file(full_path)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"[u5conf] DONE in {elapsed:.1f}s ({elapsed/60:.1f}m) | runs={len(results)} | "
        f"contract_errors={contract_errors} | gate_verdict={gates['verdict']}",
        flush=True,
    )
    print(f"[u5conf] Summary: {summary_path}", flush=True)
    print(f"[u5conf] Full:    {full_path} (sha256={summary['full_results_sha256']})", flush=True)


if __name__ == "__main__":
    main()
