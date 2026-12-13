#!/usr/bin/env python3
"""Verify the sealed Stage 2 manifest or explicitly release the registered run."""

import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run-manifest", action="store_true")
    mode.add_argument("--release-stage2", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    from hegel_ad.sumo_h1_external import dry_run_manifest, run_stage2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the destination before releasing a one-shot run.
    with args.output.open("x", encoding="utf-8") as output:
        if args.release_stage2:
            result = run_stage2(release_stage2=args.release_stage2, workers=args.workers)
        else:
            result = dry_run_manifest()
        json.dump(result, output, sort_keys=True, separators=(",", ":"), allow_nan=False)
        output.write("\n")
    print("manifest_sha256", result["seed_audit"]["manifest_sha256"])
    print("registered_runs", result["registered_runs"])
    if result.get("incomplete_execution"):
        raise SystemExit("Stage 2 incomplete, reserve list exhausted")
    if args.release_stage2:
        print("stage2_external_passed", result["stage2_external_passed"])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
