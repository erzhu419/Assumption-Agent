"""Compute a sealed continuous shared-prefix lower bound from an O2 v2 DEV receipt.

Run strict publication from a Git worktree containing both pinned commits.
On a tarball-only compute node, only historical reproduction is available.
"""

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hegel_contingency.causal_frontier_o2 import TURN12, validate_dev_path
from hegel_contingency.shared_lower_bound_o2 import SOLVER_PRIMAL_TOLERANCE, compute_shared_lp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-receipt", type=Path, required=True)
    parser.add_argument("--expected-input-sha256", required=True,
                        help="independent SHA-256 of the original receipt bytes")
    parser.add_argument("--historical-reproduction", action="store_true",
                        help="reproduce only the immutable Turn-15 stale-clock export")
    parser.add_argument("--expected-archive-commit", default=TURN12,
                        help="publication archive revision (defaults to Turn-12, %(default)s)")
    parser.add_argument("--expected-analysis-commit", default=os.environ.get("HEGEL_CODE_COMMIT") or None,
                        help="full analysis commit required for publication (defaults to HEGEL_CODE_COMMIT)")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    args = parser.parse_args(argv)
    source = validate_dev_path(args.input_receipt)
    output = validate_dev_path(args.output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")

    result = compute_shared_lp(
        source, expected_input_sha256=args.expected_input_sha256,
        historical_reproduction=args.historical_reproduction,
        expected_archive_commit=args.expected_archive_commit,
        expected_analysis_commit=args.expected_analysis_commit)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")

    print(f"{result['schema']}   {result['mode']}   "
          f"{result['N']} roots   {result['class_count']} classes")
    print(f"HiGHS primal feasibility tolerance   {SOLVER_PRIMAL_TOLERANCE:g}")
    print(f"{'Variant':<25} {'Solver primal':>16} {'Dual lower bound':>16} "
          f"{'Max excess':>15} {'Max class gap':>15}")
    for name, stats in result["variants"].items():
        print(f"{name:<25} {stats['solver_primal_mean']:16.12f} "
              f"{stats['rational_dual_lower_bound_mean']:16.12f} "
              f"{stats['dual_minus_solver_primal_max_excess']:15.3e} "
              f"{stats['max_class_duality_gap']:15.3e}")
    print(f"SHA-256  {result['sha256']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
