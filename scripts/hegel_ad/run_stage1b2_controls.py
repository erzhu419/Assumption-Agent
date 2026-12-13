#!/usr/bin/env python3
"""Run the Stage 1B.2 Dev controls and write the complete paired ledger."""

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    # One process per stream. The support fit solves at most a 30x30 system.
    for library in ("OPENBLAS", "OMP", "MKL"):
        os.environ[f"{library}_NUM_THREADS"] = "1"

from hegel_ad.controls_eval import BASE, BAYES, HEGEL, run_controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    report = run_controls(args.workers, progress=lambda msg: print(msg, flush=True))
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print("Method                       Cold     Warm     Self     Base    Bayes    Hegel  Contact Road Override Infeasible")
    for name, r in report["transfer"]["overall"].items():
        w = r["warm"]
        deltas = [r["delta_self"], *(r["delta_total"][k] for k in (BASE, BAYES, HEGEL))]
        line = " ".join(f"{d['mean']:+8.5f}" for d in deltas)
        print(f"{name:26} {r['U_0']:.5f} {r['U_1']:.5f} {line} "
              f"{w['contacts']:5} {w['road_departures']:4} {w['shield_override_rate']:8.2%} "
              f"{w['infeasible_ticks']:8}")
    print(f"{report['runtime_s']:.2f} s | {args.output}")


if __name__ == "__main__":
    main()
