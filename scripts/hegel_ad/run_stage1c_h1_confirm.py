#!/usr/bin/env python3
"""Verify the Stage 1C manifest or explicitly release the locked confirmation batch."""

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run-manifest", action="store_true",
                      help="verify the R4 nominal rebuild and seed custody only")
    mode.add_argument("--release-confirmation", action="store_true",
                      help="unblind and run all Stage 1C assignments once")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    from hegel_ad import h1_confirm

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Fail before either evaluator runs if the destination is already occupied.
    output = args.output.open("x", encoding="utf-8")
    try:
        with output:
            if args.release_confirmation:
                ledger = h1_confirm.run_confirmation(
                    args.workers, release_confirmation=args.release_confirmation)
            else:
                ledger = h1_confirm.dry_run_manifest(args.workers)
            json.dump(ledger, output, allow_nan=False, separators=(",", ":"))
            output.write("\n")
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise
    audit = ledger["preregistration"]
    print(f"{ledger['mode']} | {ledger['ensemble']['weight_hashes_matched']}/5 R4 ledger | "
          f"{audit['matches']}/5 Section 2.2 | "
          f"{ledger['seed_audit']['unique_seeds']} seeds | {args.output}", file=sys.stderr)
    if not audit["pins_match"]:
        print("Release BLOCKED. Section 2.2 head 4 differs from the verified R4 ledger.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
