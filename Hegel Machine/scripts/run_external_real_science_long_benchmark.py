#!/usr/bin/env python3
"""Run Long-Horizon Multi-Family External Real Scientific Continual Benchmark (L1-L3, T=48-56).

Reuses the exact unmodified evaluation, fairness, zero-active-query, OS-sandboxed (`bwrap`),
and Scope-1 v2 token-conservation machinery of `run_external_real_science_benchmark.py`,
with proportional per-lineage call budgets (`--max-calls-per-lineage 72` by default) so NO arm
is artificially call-starved on 48-56 episode streams.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from external_real_science_long_worlds import (  # noqa: E402
    LONG_REAL_SCIENCE_SANDBOX_CANARIES,
    LONG_REAL_SCIENCE_SUITES,
    build_long_real_science_suite,
)
from hegel_machine.cognition.checkpoint_storage import write_json_checkpoint  # noqa: E402
import run_external_real_science_benchmark as rbench  # noqa: E402
import run_u4_empowered_dialectical_benchmark as u4r  # noqa: E402
import u4_transport  # noqa: E402

DEFAULT_LONG_MAX_CALLS: int = 72


def _long_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    # Use >=5-char path-safe canaries for sandbox path auditing (payloads already audited against all short tokens).
    rbench.REAL_SCIENCE_CANARY_STRINGS = LONG_REAL_SCIENCE_SANDBOX_CANARIES
    return rbench._real_worker(task)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Long-Horizon External Real Scientific Benchmark (L1-L3, T=48-56).")
    ap.add_argument("--suites", default=",".join(LONG_REAL_SCIENCE_SUITES), help="Comma-separated suites from l1_noaa_4gas,l2_cmapss_fleet,l3_multiphysics_56ep")
    ap.add_argument("--variants", default="0,1", help="Comma-separated variant indices (e.g. 0,1)")
    ap.add_argument("--arms", default=",".join(rbench.REAL_BENCH_ARMS), help="Comma-separated arms")
    ap.add_argument("--transport", choices=("zero_token", "mock", "live"), default="mock")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--accounts", default="erzhu419-gmail,zl701465")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-workers-per-account", type=int, default=2)
    ap.add_argument("--max-calls-per-lineage", type=int, default=DEFAULT_LONG_MAX_CALLS)
    ap.add_argument("--timeout-seconds", type=float, default=u4r.DEFAULT_TIMEOUT_SECONDS)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-nonce", default="real_rlong_v1")
    ap.add_argument("--context-policy", default=rbench.DEFAULT_CONTEXT_POLICY_VERSION)
    ap.add_argument("--context-token-budget", type=int, default=rbench.DEFAULT_CONTEXT_TOKEN_BUDGET)
    ap.add_argument("--wire-format", default=rbench.DEFAULT_WIRE_FORMAT_VERSION)
    ap.add_argument("--adoption-policy", default=rbench.DEFAULT_ADOPTION_POLICY_VERSION)
    ap.add_argument("--max-adoption-targets", type=int, default=rbench.DEFAULT_MAX_ADOPTION_TARGETS)
    ap.add_argument("--no-bwrap", action="store_true")
    args = ap.parse_args(argv)

    suites = tuple(s.strip() for s in args.suites.split(",") if s.strip())
    variants = tuple(int(v.strip()) for v in args.variants.split(",") if v.strip())
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    accounts = u4r.parse_u4_codex_accounts(args.accounts) if args.transport == "live" else (None,)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_long_real_science_suite(suites=suites, variants=variants)
    cfg = {
        "out_dir": str(out_dir),
        "transport": args.transport,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "timeout_seconds": float(args.timeout_seconds),
        "max_calls_per_lineage": int(args.max_calls_per_lineage),
        "max_retries": 1,
        "use_bwrap_isolation": not bool(args.no_bwrap),
        "run_nonce": args.run_nonce,
        "context_policy_version": str(args.context_policy),
        "proposal_context_token_budget": int(args.context_token_budget),
        "wire_format_version": str(args.wire_format),
        "deferred_adoption_policy_version": str(args.adoption_policy),
        "max_deferred_adoption_targets_per_event": int(args.max_adoption_targets),
        "allowed_bounds_mode": rbench.ALLOWED_BOUNDS_PARITY_MODE,
        "source_code_digest": rbench.real_science_source_code_digest(),
    }
    dir_protocol = {
        **{k: v for k, v in cfg.items() if k != "out_dir"},
        "suites": list(suites),
        "variants": list(variants),
        "arms": list(arms),
        "world_prefix_digest": rbench._json_sha256([sp.u4_spec.public_prefix_digest() for sp in specs]),
        "real_scoring_digest": rbench._json_sha256([rbench.real_spec_scoring_digest(sp) for sp in specs]),
    }
    rbench._enforce_directory_protocol(out_dir, dir_protocol)
    jobs = [(sp, arm, cfg) for sp in specs for arm in arms]
    if args.workers <= 1 or len(jobs) == 1:
        rows = [_long_worker((*j, accounts[0])) for j in jobs]
        peak, disp_meta = {accounts[0]: 1}, {"effective_cap": 1}
    else:
        rows, peak, disp_meta = u4_transport.dispatch_u4_jobs_bounded(
            jobs,
            worker_fn=_long_worker,
            workers=int(args.workers),
            accounts=accounts,
            max_workers_per_account=int(args.max_workers_per_account),
            transport_mode=args.transport,
        )
    completed_rows = [r for r in rows if r is not None]
    report = rbench.aggregate_real_benchmark_results(
        completed_rows,
        meta={**cfg, "suites": list(suites), "variants": list(variants), "arms": list(arms), "accounts": list(accounts), "peak_per_account": peak, "dispatch": disp_meta},
        expected_streams=len(jobs),
        out_dir=out_dir,
    )
    report["schema_version"] = "external_real_science_long_benchmark_v1"
    summary_path = out_dir / "real_science_long_benchmark_summary.json"
    write_json_checkpoint(summary_path, report, base=summary_path, allow_nan=False)
    is_complete = report["batch_status"] == "completed"
    if is_complete:
        rbench._seal_sha256_manifest(out_dir)

    banner = "COMPLETE" if is_complete else "PAUSED / INCOMPLETE"
    print(f"\n=== LONG-HORIZON EXTERNAL REAL-SCIENCE BENCHMARK {banner} ({args.transport}) ===")
    print(f"Summary: {summary_path}")
    print(f"Batch status: {report['batch_status']} ({report['completed_streams']}/{report['expected_streams']}) | Ledger conserved: {report['ledger_conservation']['conserved']} | Total calls: {report['grand_call_ledger']['call_count']} | Total Scope-1 v2: {report['grand_call_ledger']['scope1_v2_display']}")
    for arm, s in report["arm_summaries"].items():
        print(f"  {arm:28s}: done={s['completed_streams']}/{s['n_streams']} onlineU={s['online_utility_mean']} termU={s['terminal_utility']} R2={s['terminal_pooled_r2']} ZC={s['zero_call_closure_rate']} calls={s['total_llm_calls']} cost={s['total_scope1_v2_cost']:.1f} errs={s['engine_error_count']}")
    return 0 if is_complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
