"""Command-line entry point for the CEPR-Drift benchmark."""

import argparse
from pathlib import Path
import sys

# Support the documented invocation directly from a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cepr_drift.runner import (
    ABLATIONS, DEFAULT_ARMS, SUITES, TRACKS, assert_unsealed_seed, run_benchmark, summary_tables, write_reports,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controlled_proposer", "live_llm"), default="controlled_proposer")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--tracks", nargs="+", choices=TRACKS, help="Select tracks within the requested suites.")
    parser.add_argument("--max-live-calls", type=int, help="Maximum launches for the entire live block.")
    parser.add_argument("--max-spend-proxy", type=int, help="Hard proxy-unit ceiling for the live block.")
    parser.add_argument("--arms", nargs="+", choices=DEFAULT_ARMS, help="Defaults to all arms.")
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, help="Run these ablations alone or alongside --arms.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="gpt-6.2-sol", help="Model for live_llm mode.")
    parser.add_argument("--reasoning-effort", default="medium", help="Reasoning effort for live_llm mode.")
    parser.add_argument("--proposer-timeout-sec", type=float,
                        help="Live timeout per attempt in seconds (default 300 for xhigh/max/ultra, 120 otherwise).")
    parser.add_argument("--checkpoint-jsonl", type=Path, help="Append completed episodes and resume a matching run.")
    parser.add_argument("--rearm-circuit-breaker", action="store_true", help="Resume a checkpoint after its failure circuit has opened.")
    parser.add_argument("--max-consecutive-infra-failures", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True, help="Output stem or JSON path. Writes JSON and Markdown.")
    args = parser.parse_args()
    # Reserve the entire Round 10 lot before dispatch, including legacy resumes.
    assert_unsealed_seed(args.seed, protocol="active_revocation_v1")
    arms = tuple(dict.fromkeys((args.arms or []) + (args.ablations or []))) or DEFAULT_ARMS
    report = run_benchmark(
        tracks=args.tracks, max_live_calls=args.max_live_calls, max_spend_proxy=args.max_spend_proxy,
        mode=args.mode, suites=args.suites, arms=arms, seed=args.seed,
        model=args.model, reasoning_effort=args.reasoning_effort, proposer_timeout_sec=args.proposer_timeout_sec,
        checkpoint_jsonl=args.checkpoint_jsonl,
        max_consecutive_infra_failures=args.max_consecutive_infra_failures, rearm_circuit_breaker=args.rearm_circuit_breaker,
    )
    json_path, md_path = write_reports(report, args.out)
    print(summary_tables(report["overall"]))
    print(f"\n{len(report['episodes'])} episodes · {args.mode} · SHA-256 {report['evidence_sha256']}")
    print(f"{json_path}\n{md_path}")
    if report["status"] == "halted_integrity_failure":
        raise SystemExit("Live launch integrity failed. Partial evidence saved.")
    if report["status"] == "budget_exhausted":
        raise SystemExit("Live budget exhausted. Partial evidence saved.")
    if report["status"] == "circuit_open":
        raise SystemExit("Consecutive infrastructure failure limit reached. Partial evidence saved.")


if __name__ == "__main__":
    main()
