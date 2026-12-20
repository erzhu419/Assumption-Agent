"""Run the Track B Mk2 calibration pilot. Live reservations require confirmation."""

import argparse
import math
import sys
from pathlib import Path

DC_REVISIONS = ("L0-DC-v1", "L0-DC-v1.1", "L0-DC-v1.2")
C3_REVISION = "C3-v1"
C3_L2_REVISION = "C3-v2"
C3_L3_REVISION = "C3-v3"
C3_V4_REVISION = "C3-v4"
C3_V5_REVISION = "C3-v5"
C3_V5_CAP = 130
C3_RECIPES = ("G255", "B255", "C255")
C3_CAP = 110
C3_L2_CAP = 145
C3_L3_CAP = 120
C3_V4_CAP = 115
C3_L2_PROBE_ANGLE_DEG = 30.0
C3_L3_PROBE_ANGLE_DEG = 30.0
C3_V4_PROBE_ANGLE_DEG = 30.0
PILOT_DIR = Path("workflow/02_p0_pilot")
GLOBAL_BUDGET_FILE = "pilot_global_budget.json"


def _pilot_module():
    sys.dont_write_bytecode = True
    module_dir = str(Path(__file__).resolve().parents[2] / "src/hegel_machine/track_b")
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    import remote_pilot
    return remote_pilot


def parse_args(argv=None) -> argparse.Namespace:
    """Validate launch arguments before constructing a chamber adapter."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    parser.add_argument(
        "--calibration-revision",
        choices=("L0-v2.1", *DC_REVISIONS, C3_REVISION, C3_L2_REVISION, C3_L3_REVISION, C3_V4_REVISION, C3_V5_REVISION),
        default="L0-v2.1",
    )
    parser.add_argument("--out-dir", type=Path, help="Defaults to workflow/02_p0_pilot/dry_run or live")
    parser.add_argument("--parent-dir", type=Path, help="Read-only parent generation with sealed custody")
    parser.add_argument("--l1-certificate", type=Path,
                        help="Immutable offline L1 certificate JSON required for C3-v2, C3-v3, C3-v4 and C3-v5")
    parser.add_argument("--l2-certificate", type=Path,
                        help="Immutable offline L2 evidence certificate JSON required for C3-v3, C3-v4 and C3-v5")
    parser.add_argument("--transfer-certificate", type=Path,
                        help="Immutable offline two-session L2 transfer certificate JSON required for C3-v4 and C3-v5")
    parser.add_argument("--global-budget-file", type=Path,
                        help="Shared budget, defaults to pilot_global_budget.json beside --out-dir "
                             "for live runs or when --parent-dir is set. Required for live output "
                             "outside the registered workflow directory.")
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
    parser.add_argument("--frames-per-observation", type=int, choices=(1, 4, 6, 9), default=1)
    parser.add_argument("--discard-frames", type=int, default=0,
                        help="Additional raw rows to discard after each optical command change in L1–L4")
    parser.add_argument("--settling-wait-ms", type=int, default=0)
    parser.add_argument("--probe-angle-deg", type=float, default=45., help="Use 35 for C3")
    parser.add_argument("--reference-mode", choices=("auto", "vis_fallback"), default="auto",
                        help="Select automatic L2 reference qualification or a standalone signed VIS audit")
    parser.add_argument("--paired-k-values", default="1,4", help="Feedback boundaries, e.g. 1,10,12 for C3")
    parser.add_argument("--provider-recovery-note", type=str.strip,
                        help="Record affirmative ETH recovery evidence before live L0-DC-v1.2")
    parser.add_argument("--full-detector-grid", action="store_true", help="Request all eight L1 modes")
    parser.add_argument("--queue", action="store_true", help="Queue fixed grids only (L0, L1, L2, W0)")
    parser.add_argument("--confirm-live", action="store_true", help="Authorize live spending up to the ceiling")
    parser.add_argument("--seed", type=int, default=20261218)
    mock = parser.add_argument_group("Offline mock controls")
    mock.add_argument("--recipes", nargs=3, help="Offline L1–L4 recipe IDs, e.g. G255 B255 C255")
    mock.add_argument("--mock-hardware-profile",
                      choices=("default", "run2_lt_aeon_dlpv", "c3_lt_aeon_dlpv"),
                      default=None)
    mock.add_argument("--mock-cv", type=float, default=.012)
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
    if args.discard_frames < 0 or args.settling_wait_ms < 0:
        parser.error("Discarded frames and settling wait must be nonnegative")
    if not 0 < args.probe_angle_deg <= 90:
        parser.error("--probe-angle-deg must be in (0, 90]")
    try:
        args.paired_k_values = tuple(int(k) for k in args.paired_k_values.split(","))
    except ValueError:
        parser.error("--paired-k-values must be comma-separated integers")
    if (len(set(args.paired_k_values)) != len(args.paired_k_values)
            or set(args.paired_k_values) - {1, 2, 4, 6, 8, 10, 12}):
        parser.error("--paired-k-values requires distinct supported batch sizes")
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
    c3 = revision == C3_REVISION
    c3_l2 = revision == C3_L2_REVISION
    c3_l3 = revision == C3_L3_REVISION
    c3_v4 = revision == C3_V4_REVISION
    c3_v5 = revision == C3_V5_REVISION
    if not c3_v5 and "L4A" in (blocks or ()):
        parser.error("L4A requires C3-v5")
    if c3_v5:
        if (blocks != ["L4A"] or args.queue or args.wind_chamber_id is not None
                or args.provider_recovery_note is not None or args.full_detector_grid):
            parser.error("C3-v5 permits only interactive --blocks L4A without recovery or wind")
        if (args.light_chamber_id != "lt-aeon-dlpv" or not args.parent_dir or not args.out_dir
                or not args.global_budget_file or not args.l1_certificate
                or not args.l2_certificate or not args.transfer_certificate):
            parser.error("C3-v5 requires lt-aeon-dlpv, parent, fresh output, registry and all three certificates")
        if args.max_credits != C3_V5_CAP:
            parser.error("C3-v5 requires exactly 130 credits")
        if (tuple(args.recipes or ()) != C3_RECIPES or args.frames_per_observation != 1
                or args.discard_frames or args.settling_wait_ms or args.probe_angle_deg != 30
                or args.reference_mode != "auto" or args.paired_k_values != (1, 10, 12)
                or args.seed != 20261218):
            parser.error("C3-v5 requires the frozen nominal L4A settings and seed")
    if args.l1_certificate is not None and not (c3_l2 or c3_l3 or c3_v4 or c3_v5):
        parser.error("--l1-certificate is supported only for C3-v2, C3-v3, C3-v4 and C3-v5")
    if args.l2_certificate is not None and not (c3_l3 or c3_v4 or c3_v5):
        parser.error("--l2-certificate is supported only for C3-v3, C3-v4 and C3-v5")
    if args.transfer_certificate is not None and not (c3_v4 or c3_v5):
        parser.error("--transfer-certificate is supported only for C3-v4 and C3-v5")
    if dc and (blocks != ["L0"] or args.queue or args.wind_chamber_id is not None):
        parser.error(f"{revision} requires --blocks L0 only, without --queue or --wind-chamber-id")
    if c3:
        if blocks != ["L1"] or args.queue or args.wind_chamber_id is not None or args.full_detector_grid:
            parser.error(f"{revision} requires --blocks L1 only, without --queue, --wind-chamber-id or --full-detector-grid")
        if args.max_credits > C3_CAP:
            parser.error(f"{revision} requires --max-credits <= {C3_CAP}")
        if not args.parent_dir:
            parser.error(f"{revision} requires --parent-dir for the sealed L0-DC-v1.2 generation")
        if tuple(args.recipes or ()) != C3_RECIPES:
            parser.error(f"{revision} requires --recipes G255 B255 C255 in exact order")
        if args.frames_per_observation != 1 or args.discard_frames != 0 or args.settling_wait_ms != 0:
            parser.error(f"{revision} requires uniform frames_per_observation=1, discard_frames=0 and settling_wait_ms=0")
    if c3_l2:
        if blocks != ["L2"] or args.queue or args.wind_chamber_id is not None or args.full_detector_grid:
            parser.error(f"{revision} requires --blocks L2 only, without --queue, --wind-chamber-id or --full-detector-grid")
        if args.max_credits > C3_L2_CAP:
            parser.error(f"{revision} requires --max-credits <= {C3_L2_CAP}")
        if not args.parent_dir:
            parser.error(f"{revision} requires --parent-dir for the sealed C3-v1 generation")
        if not args.l1_certificate:
            parser.error(f"{revision} requires --l1-certificate for the offline L1 certificate")
        if tuple(args.recipes or ()) != C3_RECIPES:
            parser.error(f"{revision} requires --recipes G255 B255 C255 in exact order")
        if args.frames_per_observation != 1 or args.discard_frames != 0 or args.settling_wait_ms != 0:
            parser.error(f"{revision} requires uniform frames_per_observation=1, discard_frames=0 and settling_wait_ms=0")
        if float(args.probe_angle_deg) != C3_L2_PROBE_ANGLE_DEG:
            parser.error(f"{revision} requires --probe-angle-deg 30")
        if args.reference_mode != "auto":
            parser.error(f"{revision} requires --reference-mode auto")
    if c3_l3:
        if blocks != ["L3"] or args.queue or args.wind_chamber_id is not None or args.full_detector_grid:
            parser.error(f"{revision} requires --blocks L3 only, without --queue, --wind-chamber-id or --full-detector-grid")
        if args.max_credits > C3_L3_CAP:
            parser.error(f"{revision} requires --max-credits <= {C3_L3_CAP}")
        if not args.parent_dir:
            parser.error(f"{revision} requires --parent-dir for the sealed C3-v2 generation")
        if not args.l1_certificate:
            parser.error(f"{revision} requires --l1-certificate for the offline L1 certificate")
        if not args.l2_certificate:
            parser.error(f"{revision} requires --l2-certificate for the offline L2 evidence certificate")
        if tuple(args.recipes or ()) != C3_RECIPES:
            parser.error(f"{revision} requires --recipes G255 B255 C255 in exact order")
        if args.frames_per_observation != 1 or args.discard_frames != 0 or args.settling_wait_ms != 0:
            parser.error(f"{revision} requires uniform frames_per_observation=1, discard_frames=0 and settling_wait_ms=0")
        if float(args.probe_angle_deg) != C3_L3_PROBE_ANGLE_DEG:
            parser.error(f"{revision} requires --probe-angle-deg 30")
        if args.paired_k_values != (1, 10, 12):
            parser.error(f"{revision} requires --paired-k-values 1,10,12")
        if args.reference_mode != "auto":
            parser.error(f"{revision} requires --reference-mode auto")
    if c3_v4:
        if blocks != ["L3"] or args.queue or args.wind_chamber_id is not None or args.full_detector_grid:
            parser.error(f"{revision} requires --blocks L3 only, without --queue, --wind-chamber-id or --full-detector-grid")
        if args.max_credits > C3_V4_CAP:
            parser.error(f"{revision} requires --max-credits <= {C3_V4_CAP}")
        if not args.parent_dir:
            parser.error(f"{revision} requires --parent-dir for the sealed C3-v3 generation")
        if not args.l1_certificate:
            parser.error(f"{revision} requires --l1-certificate for the offline L1 certificate")
        if not args.l2_certificate:
            parser.error(f"{revision} requires --l2-certificate for the offline L2 evidence certificate")
        if not args.transfer_certificate:
            parser.error(f"{revision} requires --transfer-certificate for the two-session L2 transfer certificate")
        if tuple(args.recipes or ()) != C3_RECIPES:
            parser.error(f"{revision} requires --recipes G255 B255 C255 in exact order")
        if args.frames_per_observation != 1 or args.discard_frames != 0 or args.settling_wait_ms != 0:
            parser.error(f"{revision} requires uniform frames_per_observation=1, discard_frames=0 and settling_wait_ms=0")
        if float(args.probe_angle_deg) != C3_V4_PROBE_ANGLE_DEG:
            parser.error(f"{revision} requires --probe-angle-deg 30")
        if args.paired_k_values != (1, 10, 12):
            parser.error(f"{revision} requires --paired-k-values 1,10,12")
        if args.reference_mode != "auto":
            parser.error(f"{revision} requires --reference-mode auto")
    live = args.mode == "live"
    if (dc or c3 or c3_l2 or c3_l3 or c3_v4) and not live and args.global_budget_file is None:
        parser.error(f"{revision} dry runs require an isolated --global-budget-file")
    if live:
        if revision == "L0-DC-v1.2" and not args.provider_recovery_note:
            parser.error("Live L0-DC-v1.2 requires --provider-recovery-note with affirmative ETH recovery evidence")
        if dc and not args.parent_dir:
            parser.error(f"Live {revision} requires --parent-dir for the registered L0-v2.1 generation")
        if not args.light_chamber_id:
            parser.error("Live mode requires --light-chamber-id")
        if (c3 or c3_l2 or c3_l3 or c3_v4) and args.light_chamber_id != "lt-aeon-dlpv":
            parser.error(f"Live {revision} requires --light-chamber-id lt-aeon-dlpv")
        # Locate the campaign even with an explicit registry or no output path.
        candidates = (PILOT_DIR, Path(__file__).resolve().parents[3] / PILOT_DIR)
        registered = next((d for d in candidates if (d / GLOBAL_BUDGET_FILE).is_file()), None)
        args.out_dir = args.out_dir or (registered or PILOT_DIR) / "live"
        if args.global_budget_file is None:
            directory = args.out_dir.resolve().parent
            if registered is not None and directory != registered.resolve():
                parser.error("Live output outside the pilot directory requires --global-budget-file")
            args.global_budget_file = directory / GLOBAL_BUDGET_FILE
        if not c3_v5:  # C3-v5 pins its exact campaign and full registry under the directory lock.
            _pilot_module().require_live_budget(args.out_dir, args.light_chamber_id, args.global_budget_file)
        live_recipes_allowed = (c3 or c3_l2 or c3_l3 or c3_v4 or c3_v5) and tuple(args.recipes or ()) == C3_RECIPES
        if (args.mock_ir_drift or args.mock_wind_mismatch or args.mock_switch_transient
                or args.mock_slowdown != 1 or args.mock_hardware_profile not in (None, "default")
                or args.mock_cv != .012 or (args.recipes and not live_recipes_allowed)):
            parser.error("Mock controls require --mode dry-run")
        if not args.confirm_live:
            if not sys.stdin.isatty():
                parser.error("Noninteractive live mode requires --confirm-live")
            limit = (min(60, args.max_credits) if dc
                     else min(C3_CAP, args.max_credits) if c3
                     else min(C3_L2_CAP, args.max_credits) if c3_l2
                     else min(C3_L3_CAP, args.max_credits) if c3_l3
                     else min(C3_V4_CAP, args.max_credits) if c3_v4
                     else args.max_credits)
            phrase = f"LIVE {limit}"
            print(f"Live pilot on {args.light_chamber_id} with wind chamber "
                  f"{args.wind_chamber_id or 'disabled'} may spend up to {limit} credits.")
            try:
                confirmed = input(f"Type {phrase!r} to proceed > ") == phrase
            except (EOFError, KeyboardInterrupt):
                confirmed = False
            if not confirmed:
                parser.error("Live pilot canceled before login")

    if args.mock_hardware_profile is None:
        args.mock_hardware_profile = "c3_lt_aeon_dlpv" if ((c3_l3 or c3_v4 or c3_v5) and not live) else "default"
    args.blocks = blocks
    return args


def _qualified_complete(pilot, result) -> bool:
    if (result.get("status") != "complete"
            or result.get("acquisition_status") != "complete"
            or result.get("wallet_reconciled") is not True):
        return False
    if result.get("calibration_revision") == C3_V5_REVISION or "L4A" in result.get("selected", ()):
        return pilot._l4a_complete(result)
    if "L0_DC" in result:
        return result["L0_DC"].get("screen_qualified") is True
    if result.get("calibration_revision") == C3_L2_REVISION and (
            result.get("l1_certified") is not True
            or result.get("l2_ready") is not True
            or result.get("L2", {}).get("qualified_reference") != "ir_3_branch_aware"):
        return False
    if result.get("calibration_revision") == C3_L3_REVISION:
        l3 = result.get("L3", {})
        if (result.get("l1_certified") is not True
                or result.get("l2_evidence_certified") is not True
                or result.get("l2_ready") is not False
                or result.get("L2", {}).get("qualified_reference") is not None
                or l3.get("entry_check", {}).get("passed") is not True
                or l3.get("remedy_ordering_robust") is not True):
            return False
    if result.get("calibration_revision") == C3_V4_REVISION:
        l3 = result.get("L3", {})
        if (result.get("l1_certified") is not True
                or result.get("l2_evidence_certified") is not True
                or result.get("l2_transfer_certified") is not True
                or result.get("l2_ready") is not False
                or result.get("c3_v3_entry_check_passed") is not False
                or result.get("L2", {}).get("qualified_reference") is not None
                or l3.get("c3_v3_entry_check_passed") is not False
                or l3.get("b255_entry_passed") is not True
                or l3.get("b255_entry_check", {}).get("passed") is not True
                or l3.get("diagnostic_acquisition_status") != "complete"
                or l3.get("calibration_status") != "qualified"
                or l3.get("remedy_reference_consistent") is not True
                or l3.get("remedy_ordering_robust") is not True
                or not l3.get("cheapest_primitive")):
            return False
    for block in result.get("selected", ()):
        if block in ("L0", "L1", "L2", "W0", "W1") and not pilot._ready(result, block):
            return False
        if block == "L3":
            l3 = result.get("L3", {})
            if not l3.get("cheapest_primitive") or l3.get("remedy_ordering_robust") is False:
                return False
        if block == "L4":
            l4 = result.get("L4", {})
            if l4.get("s_0") is None or l4.get("gamma_star") is None:
                return False
        if block == "W2":
            rounds = result.get("W2", {}).get("rounds", ())
            if len(rounds) != 2 or not all(r.get("complete") for r in rounds):
                return False
    return True


def main(argv=None) -> int:
    args = parse_args(argv)
    live = args.mode == "live"
    out_dir = args.out_dir or PILOT_DIR / ("live" if live else "dry_run")
    pilot = _pilot_module()

    try:
        adapter = None if live else pilot.MockChamberAdapter(
            seed=args.seed, ir_drift=args.mock_ir_drift, wind_mismatch=args.mock_wind_mismatch,
            slowdown=args.mock_slowdown, switch_transient=args.mock_switch_transient,
            hardware_profile=args.mock_hardware_profile, cv=args.mock_cv,
        )
        result = pilot.run_pilot(
            out_dir, mode=args.mode, parent_dir=args.parent_dir, global_budget_file=args.global_budget_file,
            calibration_revision=args.calibration_revision,
            provider_recovery_note=args.provider_recovery_note,
            l1_certificate=args.l1_certificate,
            l2_certificate=args.l2_certificate,
            transfer_certificate=args.transfer_certificate,
            discard_frames=args.discard_frames, settling_wait_ms=args.settling_wait_ms,
            probe_angle_deg=args.probe_angle_deg, paired_k_values=args.paired_k_values,
            frames_per_observation=args.frames_per_observation, full_detector_grid=args.full_detector_grid,
            recipes=args.recipes, reference_mode=args.reference_mode,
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
        error_class = pilot._transport_error_class(error)
        print(f"Pilot failed ({error_class}). Check arguments and custody records.", file=sys.stderr)
        return 1
    print(f"{result['mode']} pilot {result['status']}. Credits spent {result['credits_spent']}. "
          f"Cumulative reservations {result['cumulative_reserved_credits']}/{result['max_credits']}. "
          f"Output in {result['output_dir']}.")
    if result["reserve"].get("status") == "skipped_not_needed":
        print("Reserve: skipped_not_needed (0 credits spent)")
    return 0 if _qualified_complete(pilot, result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
