#!/usr/bin/env python3
"""Run both Phase 1B.0 Dev experiments and write the standalone JSON ledger."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from hegel_ad.h2_pilot import run_pilot

DEFAULT = (ROOT / "workflow/03_diagnosis/"
           "batch_003_r3_stage1a1_erratum_and_stage1b0_h2_pilot/stage1b0_h2_pilot.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    ledger = run_pilot(args.workers, progress=lambda msg: print(msg, flush=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ledger, allow_nan=False, separators=(",", ":")) + "\n",
                           encoding="utf-8")
    for shield, arm in ledger["arms"].items():
        summary = arm["summary"]
        print(shield, "N", summary["n"], "stop", summary["stop_rule_triggered"],
              summary["stop_rule_explanation"])
    print(f"{ledger['runtime_s']:.2f} s | {args.output}")


if __name__ == "__main__":
    main()
