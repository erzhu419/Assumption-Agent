"""Run the frozen E6 study. Smoke leaves Test-Real sealed."""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hegel_drive_2d.experiments.e6_reporting import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1 or not 0 <= args.shard_idx < args.num_shards:
        parser.error("Expected positive workers and a zero-based shard within range")
    result = run(**vars(args))
    print(result["status"], result["ablation"]["decision"], result["ablation"]["status"])
    if result["kill_3b"]:
        print("Kill-3b", result["kill_3b"]["status"])


if __name__ == "__main__":
    main()
