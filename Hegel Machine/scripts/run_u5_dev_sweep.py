#!/usr/bin/env python3
"""Execute the 16-Lineage `u5dev` Diagnostic Sweep (256 Primary Runs) Against a Matching G0 Receipt.

Verifies that all 9 `hegel_machine.u5` module SHA-256 hashes and `manifest_sha256` match the
supplied execution-time G0 receipt before running `suite="dev"`.
This driver only instantiates `suite="dev"` worlds (never `suite="confirmation"`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

# Pin BLAS/OpenMP single-threaded BEFORE importing NumPy/SciPy so forked worker pools never thrash threads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import scipy

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hegel_machine.u5.u5_benchmark_worlds import build_u5_lineage_world
from hegel_machine.u5.u5_gate_evaluator import U5LineageScoreRecord, evaluate_u5_gates
from hegel_machine.u5.u5_manifest import (
    PRIMARY_EVAL_MODE,
    U5_PRIMARY_ARMS,
    U5_STRESS_REGIMES,
    U5_SUITE_SEEDS,
    manifest_sha256,
)
from hegel_machine.u5.u5_runner import run_single_lineage_arm

PINNED_G0_RECEIPT = (
    REPO_ROOT
    / "workflow"
    / "03_diagnosis"
    / "batch_005_u5_abstention_output_closure"
    / "g0_receipts.json"
)
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "workflow"
    / "03_diagnosis"
    / "batch_006_u5dev_16lineage_diagnostic"
)


EXPECTED_U5_MODULES: tuple[str, ...] = (
    "u5_manifest.py",
    "u5_coding_and_eb.py",
    "u5_prior_quarantine.py",
    "u5_shared_proposer.py",
    "u5_benchmark_worlds.py",
    "u5_adaptive_flat.py",
    "u5_tree_engine.py",
    "u5_gate_evaluator.py",
    "u5_runner.py",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_code_pin(receipt_path: Path, audited_commit: str | None = None) -> dict[str, Any]:
    resolved_receipt = receipt_path.resolve()
    receipt = json.loads(resolved_receipt.read_text(encoding="utf-8"))
    if not receipt.get("g0_overall_passed"):
        raise RuntimeError(f"G0 receipt {resolved_receipt} is not passed!")
    cur_manifest = manifest_sha256()
    if cur_manifest != receipt["manifest_sha256"]:
        raise RuntimeError(
            f"Manifest SHA-256 mismatch: current={cur_manifest} vs receipt={receipt['manifest_sha256']}"
        )
    u5_dir = SRC_DIR / "hegel_machine" / "u5"
    disk_mods = {p.name for p in u5_dir.glob("*.py") if p.name != "__init__.py"}
    expected_mods = set(EXPECTED_U5_MODULES)
    if disk_mods != expected_mods:
        raise RuntimeError(
            f"Unexpected U5 module set on disk: disk={sorted(disk_mods)} vs expected={sorted(expected_mods)}"
        )
    receipt_mods = receipt.get("u5_module_sha256")
    if not isinstance(receipt_mods, dict) or set(receipt_mods.keys()) != expected_mods:
        raise RuntimeError(
            "G0 receipt u5_module_sha256 must contain exact hashes for all 9 U5 modules; "
            f"got keys={sorted(receipt_mods.keys()) if isinstance(receipt_mods, dict) else type(receipt_mods).__name__}"
        )
    actual_hashes: dict[str, str] = {}
    for mod_name in EXPECTED_U5_MODULES:
        expected_sha = receipt_mods[mod_name]
        actual_sha = _sha256_file(u5_dir / mod_name)
        actual_hashes[mod_name] = actual_sha
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"U5 module {mod_name} drifted: current={actual_sha} vs receipt={expected_sha}"
            )
    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
    ).strip()
    dirty_u5 = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src/hegel_machine/u5"],
            cwd=str(REPO_ROOT),
            text=True,
        ).strip()
    )
    dirty_driver = bool(
        subprocess.check_output(
            [
                "git", "status", "--porcelain", "--",
                "scripts/run_u5_dev_sweep.py", "scripts/run_u5_g0_receipts.py",
            ],
            cwd=str(REPO_ROOT),
            text=True,
        ).strip()
    )
    rel_receipt = (
        str(resolved_receipt.relative_to(REPO_ROOT))
        if resolved_receipt.is_relative_to(REPO_ROOT)
        else str(resolved_receipt)
    )
    return {
        "git_head": git_head,
        "git_u5_dirty": dirty_u5,
        "git_driver_dirty": dirty_driver,
        "driver_sha256": _sha256_file(Path(__file__).resolve()),
        "audited_code_commit": audited_commit,
        "audit_status": (
            "tier1_audited_exact_pin"
            if audited_commit == git_head and not dirty_u5 and not dirty_driver
            else "pending_exact_pin_tier1_audit"
        ),
        "manifest_sha256": cur_manifest,
        "g0_receipt_path": rel_receipt,
        "g0_receipt_sha256": _sha256_file(resolved_receipt),
        "g0_receipt_generated_at_utc": receipt.get("generated_at_utc"),
        "u5_module_sha256": actual_hashes,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
    }


def _worker_run(task: tuple[int, str, str, str]) -> tuple[int, str, str, dict[str, Any]]:
    lineage_idx, regime, arm, eval_mode = task
    world = build_u5_lineage_world(suite="dev", lineage_idx=lineage_idx, regime=regime)
    res = run_single_lineage_arm(world, arm, eval_mode=eval_mode, record_traces=True)
    return lineage_idx, regime, arm, {**res, "record": asdict(res["record"])}


def _build_diagnostic_summary(
    results: list[dict[str, Any]],
    gates: dict[str, Any],
    provenance: dict[str, Any],
    elapsed_sec: float,
    workers: int,
) -> dict[str, Any]:
    by_regime_arm: dict[str, dict[str, list[dict[str, Any]]]] = {
        r: {a: [] for a in U5_PRIMARY_ARMS} for r in U5_STRESS_REGIMES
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
        r: {a: _agg(by_regime_arm[r][a]) for a in U5_PRIMARY_ARMS}
        for r in U5_STRESS_REGIMES
    }
    overall_arm_table = {
        a: _agg([it for it in results if it["record"]["arm"] == a])
        for a in U5_PRIMARY_ARMS
    }

    # Paired deltas across lineages per regime
    paired_deltas: dict[str, dict[str, Any]] = {}
    for r in U5_STRESS_REGIMES:
        by_lin: dict[int, dict[str, dict[str, Any]]] = {}
        for it in results:
            if it["record"]["regime"] == r:
                by_lin.setdefault(it["record"]["lineage_idx"], {})[it["record"]["arm"]] = it
        d_tree_vs_flat = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["overall_utility"]
            - by_lin[i]["AdaptiveFlat_WithPrior"]["record"]["overall_utility"]
            for i in sorted(by_lin)
        ]
        d_tree_vs_nop = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["overall_utility"]
            - by_lin[i]["U5_Tree_NoPrior"]["record"]["overall_utility"]
            for i in sorted(by_lin)
        ]
        d_e4_tree_vs_flat = [
            by_lin[i]["U5_Tree_WithPrior"]["record"]["event4_sibling_utility"]
            - by_lin[i]["AdaptiveFlat_WithPrior"]["record"]["event4_sibling_utility"]
            for i in sorted(by_lin)
        ]
        paired_deltas[r] = {
            "tree_wp_minus_flat_wp_overall": {
                "mean": float(np.mean(d_tree_vs_flat)),
                "min": float(np.min(d_tree_vs_flat)),
                "max": float(np.max(d_tree_vs_flat)),
                "wins": int(sum(v > 1e-12 for v in d_tree_vs_flat)),
                "ties": int(sum(abs(v) <= 1e-12 for v in d_tree_vs_flat)),
                "losses": int(sum(v < -1e-12 for v in d_tree_vs_flat)),
            },
            "tree_wp_minus_tree_nop_overall": {
                "mean": float(np.mean(d_tree_vs_nop)),
                "min": float(np.min(d_tree_vs_nop)),
                "max": float(np.max(d_tree_vs_nop)),
                "wins": int(sum(v > 1e-12 for v in d_tree_vs_nop)),
                "ties": int(sum(abs(v) <= 1e-12 for v in d_tree_vs_nop)),
                "losses": int(sum(v < -1e-12 for v in d_tree_vs_nop)),
            },
            "tree_wp_minus_flat_wp_event4_sibling": {
                "mean": float(np.mean(d_e4_tree_vs_flat)),
                "min": float(np.min(d_e4_tree_vs_flat)),
                "max": float(np.max(d_e4_tree_vs_flat)),
                "wins": int(sum(v > 1e-12 for v in d_e4_tree_vs_flat)),
                "ties": int(sum(abs(v) <= 1e-12 for v in d_e4_tree_vs_flat)),
                "losses": int(sum(v < -1e-12 for v in d_e4_tree_vs_flat)),
            },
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

    return {
        "suite": "dev",
        "driver_requested_suite": "dev",
        "eval_mode": PRIMARY_EVAL_MODE,
        "n_lineages": U5_SUITE_SEEDS["dev"]["n_lineages"],
        "n_runs": len(results),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_sec, 3),
        "workers": workers,
        "provenance": provenance,
        "engine_contract_errors": global_safety_totals["engine_contract_errors_sum"],
        "global_safety_totals": global_safety_totals,
        "gates": gates,
        "overall_by_arm": overall_arm_table,
        "by_regime_and_arm": regime_arm_table,
        "paired_deltas": paired_deltas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes (default: 12)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--g0-receipt", type=Path, default=PINNED_G0_RECEIPT, help="Execution-time G0 receipt JSON")
    parser.add_argument("--audited-commit", type=str, default=None, help="Optional exact Tier-1 audited commit SHA")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    provenance = _verify_code_pin(args.g0_receipt, audited_commit=args.audited_commit)
    n_lineages = U5_SUITE_SEEDS["dev"]["n_lineages"]
    assert n_lineages == 16, f"Expected locked dev n_lineages=16, got {n_lineages}"

    tasks: list[tuple[int, str, str, str]] = [
        (lineage_idx, regime, arm, PRIMARY_EVAL_MODE)
        for lineage_idx in range(n_lineages)
        for regime in U5_STRESS_REGIMES
        for arm in U5_PRIMARY_ARMS
    ]
    assert len(tasks) == 256, f"Expected 256 primary u5dev runs, got {len(tasks)}"
    print(
        f"[u5dev] Starting {len(tasks)} primary runs (16 lineages x 4 regimes x 4 arms) "
        f"with workers={args.workers} on git={provenance['git_head'][:12]} "
        f"(python={provenance['python_version']}, numpy={provenance['numpy_version']}, scipy={provenance['scipy_version']})",
        flush=True,
    )

    t0 = time.perf_counter()
    completed: dict[tuple[int, str, str], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_worker_run, task) for task in tasks]
        done_count = 0
        for fut in as_completed(futs):
            lin_idx, regime, arm, item = fut.result()
            completed[(lin_idx, regime, arm)] = item
            done_count += 1
            if done_count % 32 == 0 or done_count == len(tasks):
                dt = time.perf_counter() - t0
                print(f"[u5dev] Progress: {done_count}/{len(tasks)} runs completed ({dt:.1f}s)", flush=True)

    # Canonical deterministic order matching `run_u5_suite("dev", ...)`
    ordered_results = [completed[(lin, reg, arm)] for lin, reg, arm, _ in tasks]
    score_records = [U5LineageScoreRecord(**it["record"]) for it in ordered_results]
    contract_errors = int(sum(it["engine_contract_errors"] for it in ordered_results))
    gates = evaluate_u5_gates(
        score_records,
        suite="dev",
        expected_n=None,
        g0_passed=(contract_errors == 0),
        eval_mode=PRIMARY_EVAL_MODE,
    )
    elapsed = time.perf_counter() - t0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = _build_diagnostic_summary(ordered_results, gates, provenance, elapsed, args.workers)
    summary_path = args.out_dir / "u5dev_summary.json"
    full_path = args.out_dir / "u5dev_results_full.json"

    full_payload = {
        "suite": "dev",
        "driver_requested_suite": "dev",
        "eval_mode": PRIMARY_EVAL_MODE,
        "generated_at_utc": summary["generated_at_utc"],
        "elapsed_seconds": summary["elapsed_seconds"],
        "provenance": provenance,
        "engine_contract_errors": contract_errors,
        "global_safety_totals": summary["global_safety_totals"],
        "gates": gates,
        "results": ordered_results,
    }
    full_path.write_text(json.dumps(full_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary["full_results_sha256"] = _sha256_file(full_path)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"[u5dev] DONE in {elapsed:.1f}s | contract_errors={contract_errors} | gate_verdict={gates['verdict']}", flush=True)
    print(f"[u5dev] Summary: {summary_path}", flush=True)
    print(f"[u5dev] Full:    {full_path}", flush=True)


if __name__ == "__main__":
    main()
