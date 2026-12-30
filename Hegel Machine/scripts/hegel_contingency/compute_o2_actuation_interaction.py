"""Certify the zero/six-tick interaction on the sealed Turn-16 DEV receipts."""

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hegel_contingency.actuation_interaction_o2 import LP_RECEIPT, O2_RECEIPT, compute_actuation_interaction
from hegel_contingency.causal_frontier_o2 import validate_dev_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--o2-receipt", type=Path, default=O2_RECEIPT)
    parser.add_argument("--lp-receipt", type=Path, default=LP_RECEIPT)
    parser.add_argument("--output", type=Path, help="new receipt file (default stdout)")
    args = parser.parse_args(argv)
    if args.output is not None:
        output = validate_dev_path(args.output)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"refusing to overwrite {output}")
        if not output.parent.is_dir():
            raise FileNotFoundError(output.parent)
    receipt = compute_actuation_interaction(args.o2_receipt, args.lp_receipt)
    if args.output is None:
        json.dump(receipt, sys.stdout, sort_keys=True, indent=2, allow_nan=False)
        print()
        return 0
    with output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    for d, interval in receipt["P_share"].items():
        print(f"P_share({d})  {interval['outward_8dp']}")
    print(f"Interaction  {receipt['interaction']['outward_8dp']}")
    print(f"Amplification  {receipt['amplification_ratio_interval']['outward_8dp']}")
    print(f"SHA-256  {receipt['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
