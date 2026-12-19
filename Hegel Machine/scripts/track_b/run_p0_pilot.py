"""Run the Track B Mk2 calibration pilot. Live reservations require confirmation."""

import argparse
import math
import sys
from pathlib import Path

DC_REVISIONS = ("L0-DC-v1", "L0-DC-v1.1")


def parse_args(argv=None) -> argparse.Namespace:
    """Validate the launch arguments without loading the chamber adapter."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    parser.add_argument("--calibration-revision", choices=("L0-v2.1", *DC_REVISIONS), default="L0-v2.1")
    parser.add_argument("--out-dir", type=Path, help="Defaults to workflow/02_p0_pilot/dry_run or live")
    parser.add_argument("--parent-dir", type=Path, help="Read-only parent generation with sealed custody")
    parser.add_argument("--global-budget-file", type=Path,
                        help="Shared budget, defaults to pilot_global_budget.json beside --out-dir "
                             "when --parent-dir is set")
    parser.add_argument("--light-chamber-id", help="Required for live mode")
    parser.add_argument("--wind-chamber-id", help="Enable live wind calibration on this chamber")
    parser.add_argument(
        "--credentials-file", type=Path,
        help="Live INI file. Otherwise use CAUSALCHAMBER_USER and CAUSALCHAMBER_PASSWORD "
             "or ~/.config/causalchamber/credentials.ini",
    )
    parser.add_argument("--max-credits", type=int, default=1000,
                        help="Cumulative reservation ceiling for this output directory (1 to 1000)")
    parser.add_argument("--budget-ceiling-usd", type=float,
                        help="Pre-VAT Option B planning ceiling including contingency, no spending authority")
    parser.add_argument("--blocks", help="Comma-separated pilot blocks, e.g. L0,L1,L2")
    parser.add_argument("--queue", action="store_true", help="Queue fixed grids only (L0, L1, L2, W0)")
    parser.add_argument("--confirm-live", action="store_true", help="Authorize live spending up to the ceiling")
    parser.add_argument("--seed", type=int, default=20261218)
    mock = parser.add_argument_group("Offline mock controls")
    mock.add_argument("--mock-ir-drift", action="store_true")
    mock.add_argument("--mock-wind-mismatch", action="store_true")
    mock.add_argument("--mock-switch-transient", action="store_true")
    mock.add_argument("--mock-slowdown", type=float, default=1.0)
    args = parser.parse_args(argv)
    if not 1 <= args.max_credits <= 1000:
        parser.error("--max-credits must be between 1 and 1000")
    if args.budget_ceiling_usd is not None and (
            not math.isfinite(args.budget_ceiling_usd) or args.budget_ceiling_usd < 0):
        parser.error("--budget-ceiling-usd must be finite and nonnegative")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not math.isfinite(args.mock_slowdown) or args.mock_slowdown < 1:
        parser.error("--mock-slowdown must be finite and at least 1")
    blocks = None
    if args.blocks is not None:
        blocks = [item.strip() for item in args.blocks.split(",")]
        if len(set(blocks)) != len(blocks) or not all(blocks):
            parser.error("--blocks must contain unique, nonempty names")
        if args.queue and set(blocks) - {"L0", "L1", "L2", "W0"}:
            parser.error("--queue supports only L0, L1, L2 and W0")

    revision = args.calibration_revision
    dc = revision in DC_REVISIONS
    if dc and (blocks != ["L0"] or args.queue or args.wind_chamber_id is not None):
        parser.error(f"{revision} requires --blocks L0 only, without --queue or --wind-chamber-id")
    live = args.mode == "live"
    if dc and not live and args.global_budget_file is None:
        parser.error(f"{revision} dry runs require an isolated --global-budget-file")
    if live:
        if dc and not args.parent_dir:
            parser.error(f"Live {revision} requires --parent-dir for the registered L0-v2.1 generation")
        if not args.light_chamber_id:
            parser.error("Live mode requires --light-chamber-id")
        if (args.mock_ir_drift or args.mock_wind_mismatch or args.mock_switch_transient
                or args.mock_slowdown != 1):
            parser.error("Mock controls require --mode dry-run")
        if not args.confirm_live:
            if not sys.stdin.isatty():
                parser.error("Noninteractive live mode requires --confirm-live")
            limit = min(60, args.max_credits) if dc else args.max_credits
            phrase = f"LIVE {limit}"
            print(f"Live pilot on {args.light_chamber_id} with wind chamber "
                  f"{args.wind_chamber_id or 'disabled'} may spend up to {limit} credits.")
            try:
                confirmed = input(f"Type {phrase!r} to proceed > ") == phrase
            except (EOFError, KeyboardInterrupt):
                confirmed = False
            if not confirmed:
                parser.error("Live pilot canceled before login")

    args.blocks = blocks
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    live = args.mode == "live"
    out_dir = args.out_dir or Path("workflow/02_p0_pilot") / ("live" if live else "dry_run")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/hegel_machine/track_b"))
    from remote_pilot import MockChamberAdapter, run_pilot

    try:
        adapter = None if live else MockChamberAdapter(
            seed=args.seed, ir_drift=args.mock_ir_drift, wind_mismatch=args.mock_wind_mismatch,
            slowdown=args.mock_slowdown, switch_transient=args.mock_switch_transient,
        )
        result = run_pilot(
            out_dir, mode=args.mode, parent_dir=args.parent_dir, global_budget_file=args.global_budget_file,
            calibration_revision=args.calibration_revision,
            light_chamber_id=args.light_chamber_id,
            wind_chamber_id=args.wind_chamber_id, credentials_file=args.credentials_file,
            blocks=args.blocks, max_credits=args.max_credits, queue=args.queue,
            confirm_live=live, seed=args.seed, adapter=adapter, budget_ceiling_usd=args.budget_ceiling_usd,
        )
    except KeyboardInterrupt:
        print("Pilot interrupted. Check custody records before restarting.", file=sys.stderr)
        return 130
    except Exception as error:
        # Provider errors can include INI contents or signed download links.
        print(f"Pilot failed ({type(error).__name__}). Check arguments and custody records.", file=sys.stderr)
        return 1
    print(f"{result['mode']} pilot {result['status']}. Credits spent {result['credits_spent']}. "
          f"Cumulative reservations {result['cumulative_reserved_credits']}/{result['max_credits']}. "
          f"Output in {result['output_dir']}.")
    if result["reserve"].get("status") == "skipped_not_needed":
        print("Reserve: skipped_not_needed (0 credits spent)")
    return int(result["status"] == "interrupted")


if __name__ == "__main__":
    raise SystemExit(main())
