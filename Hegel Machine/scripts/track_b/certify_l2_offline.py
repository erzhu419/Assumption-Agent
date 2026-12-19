"""Deterministically generate and verify the immutable offline C3-v2 L2 evidence certificate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_C3_V2_DIR = Path("workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v2")
DEFAULT_L1_CERT = Path("workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json")
DEFAULT_GLOBAL_BUDGET = Path("workflow/02_p0_pilot/pilot_global_budget.json")
DEFAULT_CERT_OUT = Path("workflow/02_p0_pilot/certificates/c3_v2_l2_cert_v1.json")


def _pilot_module():
    sys.dont_write_bytecode = True
    module_dir = str(Path(__file__).resolve().parents[2] / "src/hegel_machine/track_b")
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    import remote_pilot
    return remote_pilot


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--c3-v2-dir", type=Path, default=DEFAULT_C3_V2_DIR,
        help="Read-only sealed C3-v2 directory (never modified)",
    )
    parser.add_argument(
        "--c3-v1-dir", type=Path, default=None,
        help="Optional read-only sealed C3-v1 parent directory (defaults to C3-v2 parent_dir)",
    )
    parser.add_argument(
        "--l1-certificate", type=Path, default=DEFAULT_L1_CERT,
        help="Read-only verified C3-v1 L1 certificate JSON (never modified)",
    )
    parser.add_argument(
        "--global-budget-file", type=Path, default=DEFAULT_GLOBAL_BUDGET,
        help="Read-only global pilot budget registry (never modified)",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_CERT_OUT,
        help="Output L2 certificate JSON path (must reside outside sealed C3-v1 and C3-v2 directories)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow replacing an existing certificate file that differs",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    pilot = _pilot_module()
    c3_v2_root = args.c3_v2_dir.resolve()
    c3_v1_root = args.c3_v1_dir.resolve() if args.c3_v1_dir is not None else None
    l1_cert_path = args.l1_certificate.resolve()
    budget_path = args.global_budget_file.resolve()
    out_path = args.out.resolve()

    if out_path.is_relative_to(c3_v2_root):
        raise ValueError("L2 certificate output must reside outside the sealed C3-v2 directory")
    if c3_v1_root is not None and out_path.is_relative_to(c3_v1_root):
        raise ValueError("L2 certificate output must reside outside the sealed C3-v1 directory")
    if out_path == budget_path:
        raise ValueError("L2 certificate output must not overwrite the global budget registry")
    if out_path == l1_cert_path:
        raise ValueError("L2 certificate output must not overwrite the L1 certificate")

    cert = pilot.certify_l2_from_sealed(
        c3_v2_root,
        c3_v1_dir=c3_v1_root,
        l1_certificate=l1_cert_path,
        global_budget_file=budget_path,
    )
    resolved_c3_v1 = Path(cert["lineage"]["parent_c3_v1"]["dir"]).resolve()
    if out_path.is_relative_to(resolved_c3_v1):
        raise ValueError("L2 certificate output must reside outside the sealed C3-v1 parent directory")

    encoded = pilot._encode(cert, 2).encode("utf8")
    file_sha256 = hashlib.sha256(encoded).hexdigest()

    if out_path.exists():
        if out_path.is_symlink() or not out_path.is_file():
            raise ValueError("Certificate output target is not a regular file")
        existing = out_path.read_bytes()
        if existing != encoded and not args.overwrite:
            raise FileExistsError(
                f"Existing certificate at {out_path} differs; pass --overwrite to replace"
            )
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    if not out_path.exists() or out_path.read_bytes() != encoded:
        with tempfile.NamedTemporaryFile(dir=out_path.parent, delete=False) as tmp:
            tmp.write(encoded)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, out_path)

    verified = pilot.verify_l2_certificate(
        out_path,
        c3_v2_root,
        c3_v1_dir=c3_v1_root,
        l1_certificate=l1_cert_path,
        global_budget_file=budget_path,
    )
    gate = verified["gate_reproduction"]
    summary = dict(
        certificate_path=str(out_path),
        certificate_version=verified["certificate_version"],
        certificate_sha256=verified["certificate_sha256"],
        file_sha256=file_sha256,
        session_id=verified["session_id"],
        acquisition_complete=verified["acquisition_complete"],
        original_gate_passed=verified["original_gate_passed"],
        qualified_reference=verified["qualified_reference"],
        l2_ready=verified["l2_ready"],
        candidate_reference=verified["candidate_reference"],
        eligible_for_l3_transfer_check=verified["eligible_for_l3_transfer_check"],
        authorized_child_revision=verified["authorized_child_revision"],
        authorized_child_blocks=verified["authorized_child_blocks"],
        total_raw_frames=verified["L2"]["timing_provenance"]["total_raw_frames"],
        max_conditional_bias=gate["max_conditional_bias"],
        max_switch_transient=gate["max_switch_transient"],
        max_settled_conditional_bias=gate["max_settled_conditional_bias"],
        max_first_obs_error=gate["max_first_obs_error"],
        max_prediction_error=gate["max_prediction_error"],
        censored_near_extinction_max_error_bound=gate["censored_near_extinction_max_error_bound"],
        max_abs_pol_1_readback_diff_deg=verified["readback_verification"]["max_abs_pol_1_readback_diff_deg"],
        max_abs_pol_2_readback_diff_deg=verified["readback_verification"]["max_abs_pol_2_readback_diff_deg"],
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
