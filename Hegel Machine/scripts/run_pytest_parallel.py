#!/usr/bin/env python3
"""Zero-dependency LPT (Longest-Processing-Time) parallel pytest launcher for Hegel Machine.

Splits heavy test modules down to individual pytest node-ids and dispatches all units in
longest-first order across `--workers` (default 8) parallel subprocesses with BLAS thread
capping (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import os
from pathlib import Path
import re
import subprocess
import sys
import time


HEAVY_TEST_FILES: set[str] = {
    "tests/test_u3_runner_and_bridge.py",
    "tests/test_m11_4b_live_bridge.py",
    "tests/test_u1_cost_normalized_policy_and_benchmarks.py",
}

LPT_PRIORITY_HINTS: dict[str, int] = {
    "test_p1_07_and_p1_08_mock_cli_live_counterfactuals_and_manifest_budgets": 300,
    "test_u321b_p1_07_and_p1_05_diagnostics_budget_withdrawal_interventions_and_status": 280,
    "test_r3_07b_and_r3_08b_n32_confirmation_mock_suite_and_raw_artifact_persistence": 260,
    "test_zero_token_smoke_counterfactuals_and_g5c": 230,
    "test_p1_03_explore_manifest_binding_and_restorable_checkpoint_swap_rejection": 200,
    "test_g4_dev_pilot_monotonic_steps_and_mock_cli_completion": 195,
    "test_arm_write_permission_isolation_and_p0_01_non_rollback_evidence": 165,
    "test_p1_05_decision_time_features_promotion_pi_discrimination_and_funnel": 125,
    "test_mock_32cli_conservation_and_fail_closed_resume": 100,
    "test_u321b_p0_04_crash_recovery_normalizer_result_cache_and_unknown_usage": 95,
    "test_u1_5_g6_decision_view_30d_parity_quasi_poisson_cost_and_real_rollout_cv": 90,
    "test_u2_4_runner_and_bridge.py": 60,
    "test_m11_3b_frozen_confirmation.py": 55,
    "test_m12_revision_policy.py": 50,
}


def _lpt_weight(unit: str) -> int:
    for key, weight in LPT_PRIORITY_HINTS.items():
        if key in unit:
            return weight
    return 15


def _default_targets(root: Path) -> list[str]:
    patterns = (
        "tests/test_m11_*.py",
        "tests/test_m12_*.py",
        "tests/test_u1_*.py",
        "tests/test_u2_*.py",
        "tests/test_u3_*.py",
    )
    out: list[str] = []
    for pat in patterns:
        out.extend(sorted(str(Path(p).relative_to(root)) for p in glob.glob(str(root / pat))))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LPT parallel pytest runner (zero external dependencies).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel pytest worker count (default: 8).")
    parser.add_argument("--python", default=sys.executable, help="Python executable (default: current interpreter).")
    parser.add_argument("--no-werror", action="store_true", help="Disable -W error (default: enabled).")
    parser.add_argument("targets", nargs="*", help="Test files or node-ids (default: m11/m12/u1/u2/u3 suite).")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    targets = list(args.targets) if args.targets else _default_targets(root)
    if not targets:
        print("No test targets found.", file=sys.stderr)
        return 2

    env = dict(os.environ)
    env["PYTHONPATH"] = "src" if not env.get("PYTHONPATH") else f"src:{env['PYTHONPATH']}"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    units: list[str] = []
    for target in targets:
        norm = target.replace("\\", "/")
        if norm in HEAVY_TEST_FILES and "::" not in norm:
            proc = subprocess.run(
                [args.python, "-m", "pytest", "-o", "addopts=", "--collect-only", "-q", "-p", "no:cacheprovider", norm],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            nodes = [ln.strip() for ln in proc.stdout.splitlines() if "::" in ln and not ln.strip().startswith("=")]
            if not nodes:
                raise RuntimeError(f"Failed to collect test nodes from {norm}: {proc.stdout[:300]}")
            units.extend(nodes)
        else:
            units.append(norm)

    units.sort(key=lambda u: (-_lpt_weight(u), u))
    workers = max(1, min(int(args.workers), len(units)))
    print(f"Dispatching {len(units)} test units across {workers} parallel workers (LPT order)...", flush=True)

    base_cmd = [args.python, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider"]
    if not args.no_werror:
        base_cmd.extend(["-W", "error"])

    def _run_unit(unit: str) -> tuple[str, int, float, int, int, str]:
        ts = time.perf_counter()
        proc = subprocess.run([*base_cmd, unit], cwd=root, env=env, capture_output=True, text=True)
        dt = time.perf_counter() - ts
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        m_pass = re.search(r"(\d+)\s+passed", proc.stdout)
        m_skip = re.search(r"(\d+)\s+skipped", proc.stdout)
        passed = int(m_pass.group(1)) if m_pass else 0
        skipped = int(m_skip.group(1)) if m_skip else 0
        return (unit, proc.returncode, dt, passed, skipped, combined)

    t0 = time.perf_counter()
    results: list[tuple[str, int, float, int, int, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_unit, u) for u in units]
        for fut in as_completed(futs):
            results.append(fut.result())

    wall = time.perf_counter() - t0
    results.sort(key=lambda item: -item[2])
    fails = [r for r in results if r[1] != 0]
    total_cpu = sum(r[2] for r in results)
    total_passed = sum(r[3] for r in results)
    total_skipped = sum(r[4] for r in results)
    print(
        f"\n=== {workers}-WAY LPT PARALLEL PYTEST ===\n"
        f"Wall: {wall:.1f}s | Sum: {total_cpu:.1f}s | Parallel speedup: {total_cpu / max(wall, 0.1):.2f}x | "
        f"Units: {len(results)} | Passed: {total_passed} | Skipped: {total_skipped} | Failures: {len(fails)}",
        flush=True,
    )
    for unit, rc, dt, passed, skipped, _ in results[:10]:
        tag = "PASS" if rc == 0 else f"FAIL({rc})"
        print(f"  {dt:6.1f}s  ({passed:2d}p/{skipped}s) [{tag}]  {unit}", flush=True)

    if fails:
        print("\n=== FAILURE DETAILS ===", file=sys.stderr)
        for unit, rc, _, _, _, combined in fails:
            print(f"--- FAIL({rc}) {unit} ---\n{combined[-2000:]}\n", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
