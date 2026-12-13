#!/usr/bin/env python3
"""Run the fixed prospective H1 Dev screen and write the episode ledger."""

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegel_ad.h1_screen import DETECTORS, run_screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    ledger = run_screen(args.workers, progress=lambda message: print(message, flush=True))
    payload = json.dumps(ledger, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    for d in DETECTORS:
        nominal = ledger["nominal"]
        shift = ledger["shifted"]["overall"][d]
        print(d, f"FAR {nominal['false_alarms'][d]}/{nominal['n']}",
              f"hit@5 {shift['hit5']}/{shift['n']}")
    for name, pair in ledger["comparisons"].items():
        print(name, ledger["verdict"][name], pair["status"],
              f"delta {pair['hit5_difference']:+.4f}",
              f"95% CI [{pair['ci95_low']:+.4f}, {pair['ci95_high']:+.4f}]")
    print(f"{ledger['runtime_s']:.2f} s | {args.output}")


if __name__ == "__main__":
    main()
