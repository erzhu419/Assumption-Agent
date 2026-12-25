"""Explicit operator entry point for the two Stage 1 bookings.

Both verification modes require --grant. An exit code of 0 from --verify-bundle
confirms exact offline reproduction of a sealed bundle. Its scientific result
is the JSON field "passed", which may be true or false.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--block", choices=("V3-L1", "V3-L2-LOCK"))
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--campaign-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print-grant-template", action="store_true")
    action.add_argument("--verify-grant-only", action="store_true")
    action.add_argument("--verify-bundle", action="store_true")
    action.add_argument("--execute-v3-live", action="store_true")
    args = parser.parse_args(argv)
    if (args.verify_grant_only or args.verify_bundle) and args.grant is None:
        parser.error("--grant is required for verification")
    if not args.print_grant_template and (
        not args.grant or not (args.verify_grant_only or args.verify_bundle or args.execute_v3_live)
    ):
        print("HEGEL-TRACKB-MK2-V3 live transport is on HOLD (no action taken; authorized=false, permitted_gross=0).")
        return 0

    from hegel_machine.track_b_v3 import transport as live

    try:
        if args.print_grant_template:
            template = live.build_v3_grant_template(args.block or live.L1, campaign_dir=args.campaign_dir,
                                                    output_dir=str(args.output_dir or "run"))
            print(json.dumps(template, indent=2, sort_keys=True))
            return 0
        # Historical verification evaluates expiry at the recorded preflight.
        grant = json.loads(live.b1._read_path(args.grant), object_pairs_hook=live.b1._unique)
        root = live._campaign_root(args.campaign_dir or grant["campaign_dir"])
        output = root / grant["output_dir"]
        if (args.block and args.block != grant["block"] or str(root) != grant["campaign_dir"]
                or args.output_dir and root / args.output_dir != output):
            raise ValueError("Grant destination mismatch")
        if args.verify_bundle:
            result = live.verify_v3_sealed_bundle(output, root)
            if live.canonical(grant) != live.b1._read_path(output / live._GRANT):
                raise ValueError("Wrong grant")
        elif args.verify_grant_only:
            live.verify_v3_offline_preflight(grant)
            print("V3 offline grant checks passed. No provider calls made.")
            return 0
        else:
            result = live.execute_v3_live(args.grant, campaign_dir=root, expected_grant=grant)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0 if args.verify_bundle or result["passed"] else 1
    except (Exception, KeyboardInterrupt):
        print("V3 stopped on HOLD. Check the campaign journal offline. No retry.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
