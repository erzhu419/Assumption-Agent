"""Opt-in B2 transport. The default path does not even import the SDK."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--campaign-dir", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute-b2-live", action="store_true")
    action.add_argument("--verify-grant-only", action="store_true")
    action.add_argument("--print-grant-template", action="store_true")
    args = parser.parse_args(argv)
    if not args.print_grant_template and (
        not args.grant or not (args.execute_b2_live or args.verify_grant_only)
    ):
        print("B2 live transport is on HOLD (no action taken; authorized=false, permitted_gross=0).")
        return 0

    from hegel_machine.track_b import live_b2_transport as b2

    try:
        if args.print_grant_template:
            template = b2.build_b2_grant_template(campaign_dir=args.campaign_dir)
            print(json.dumps(template, indent=2, sort_keys=True))
            return 0
        if args.verify_grant_only:
            grant = b2.read_b2_grant(args.grant)
            if args.campaign_dir and str(args.campaign_dir.resolve()) != grant["campaign_dir"]:
                raise ValueError("unapproved B2 campaign directory")
            b2.verify_b2_offline_preflight(grant)
            print("B2 offline grant checks passed. No provider calls made.")
            return 0
        result = b2.execute_b2_live(args.grant, campaign_dir=args.campaign_dir or b2.DEFAULT_CAMPAIGN_DIR)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        if result["passed"] is True:
            return 0
        raise ValueError("B2 held")
    except (Exception, KeyboardInterrupt):
        print("B2 stopped on HOLD. Check the campaign journal offline. No retry.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
