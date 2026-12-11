"""Command-line entry point for the CEPR-Drift benchmark."""

import argparse
from pathlib import Path
import sys

# Support the documented invocation directly from a checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cepr_drift.runner import ABLATIONS, DEFAULT_ARMS, SUITES, run_benchmark, summary_tables, write_reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controlled_proposer", "live_llm"), default="controlled_proposer")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--arms", nargs="+", choices=DEFAULT_ARMS, help="Defaults to all ten arms.")
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, help="Run these ablations alone or alongside --arms.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="gpt-6.2-sol", help="Model for live_llm mode.")
    parser.add_argument("--reasoning-effort", default="medium", help="Reasoning effort for live_llm mode.")
    parser.add_argument("--out", type=Path, required=True, help="Output stem or JSON path. Writes JSON and Markdown.")
    args = parser.parse_args()
    arms = tuple(dict.fromkeys((args.arms or []) + (args.ablations or []))) or DEFAULT_ARMS
    report = run_benchmark(
        mode=args.mode, suites=args.suites, arms=arms, seed=args.seed,
        model=args.model, reasoning_effort=args.reasoning_effort,
    )
    json_path, md_path = write_reports(report, args.out)
    print(summary_tables(report["overall"]))
    print(f"\n{len(report['episodes'])} episodes · {args.mode} · SHA-256 {report['evidence_sha256']}")
    print(f"{json_path}\n{md_path}")


if __name__ == "__main__":
    main()
