#!/usr/bin/env python3
"""Run or resume the preregistered M1 benchmark with live dispatch disabled."""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hegel_machine.cognition.m14_m1_runner import DEFAULT_OUTPUT_DIR, run_m1_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--oracle-workers", type=int, default=12)
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Resume from this directory (default beside the output directory)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-single-thread-audit", action="store_true", help="Smoke mode only")
    args = parser.parse_args()
    if args.mode == "full" and args.skip_single_thread_audit:
        parser.error("--skip-single-thread-audit is only available in smoke mode")
    if min(args.workers, args.oracle_workers) < 1:
        parser.error("worker counts must be positive")
    manifest = run_m1_benchmark(**vars(args))
    print(args.output_dir / "evidence_manifest.json")
    print("M2-B", manifest["m2b_live_release_status"])


if __name__ == "__main__":
    main()
