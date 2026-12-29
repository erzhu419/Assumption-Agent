"""Compute a sealed continuous shared-prefix lower bound from an O2 v2 DEV receipt."""

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hegel_contingency.shared_lower_bound_o2 import compute_shared_lp, validate_dev_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-receipt", type=Path, required=True)
    parser.add_argument("--expected-input-sha256", help="SHA-256 of the original receipt bytes")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    args = parser.parse_args(argv)
    source = validate_dev_path(args.input_receipt)
    output = validate_dev_path(args.output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")

    result = compute_shared_lp(source, expected_input_sha256=args.expected_input_sha256)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")

    print(f"{result['schema']}   {result['N']} roots   {result['class_count']} classes")
    print(f"{'Variant':<25} {'Primal mean':>16} {'Dual mean':>16} {'Max class gap':>15}")
    for name, stats in result["variants"].items():
        print(f"{name:<25} {stats['primal_mean']:16.12f} {stats['dual_mean']:16.12f} "
              f"{stats['max_class_duality_gap']:15.3e}")
    print(f"SHA-256  {result['sha256']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
