"""Run the deterministic Fast Gate 2 Layer 1 experiment suite."""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hegel_drive_2d.experiments.reporting import run_suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--action-regime", choices=("A1", "A2", "both"), default="both")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("fast_gate2_layer1"))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    summary = run_suite(**vars(args))
    print(f"Kill-2 verdict {summary['kill_2']['verdict']}")
    for name, row in summary["regimes"].items():
        print(f"{name}  M_11 J {row['E3']['J']['M_11']:.5f}  I_VH {row['E3']['I_VH']:.5f}  "
              f"completion {row['kill_2']['completion_mode']}")
    print(f"Report saved to {args.out_dir / 'fast_gate2_report.md'}")


if __name__ == "__main__":
    main()
