"""Deterministically generate and verify the immutable offline C3-v1 L1 certificate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_C3_V1_DIR = Path("workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v1")
DEFAULT_GLOBAL_BUDGET = Path("workflow/02_p0_pilot/pilot_global_budget.json")
DEFAULT_CERT_OUT = Path("workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json")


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
        "--c3-v1-dir", type=Path, default=DEFAULT_C3_V1_DIR,
        help="Read-only sealed C3-v1 directory (never modified)",
    )
    parser.add_argument(
        "--global-budget-file", type=Path, default=DEFAULT_GLOBAL_BUDGET,
        help="Read-only global pilot budget registry (never modified)",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_CERT_OUT,
        help="Output certificate JSON path (must reside outside --c3-v1-dir)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow replacing an existing certificate file that differs",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    pilot = _pilot_module()
    c3_v1_root = args.c3_v1_dir.resolve()
    budget_path = args.global_budget_file.resolve()
    out_path = args.out.resolve()

    if out_path.is_relative_to(c3_v1_root):
        raise ValueError("L1 certificate output must reside outside the sealed C3-v1 directory")
    if out_path == budget_path:
        raise ValueError("L1 certificate output must not overwrite the global budget registry")

    cert = pilot.certify_l1_from_sealed(c3_v1_root, global_budget_file=budget_path)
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

    verified = pilot.verify_l1_certificate(out_path, c3_v1_root, global_budget_file=budget_path)
    summary = dict(
        certificate_path=str(out_path),
        certificate_version=verified["certificate_version"],
        certificate_sha256=verified["certificate_sha256"],
        file_sha256=file_sha256,
        session_id=verified["session_id"],
        ready_L1=verified["ready_L1"],
        b_mode=verified["L1"]["b_mode"],
        alpha_hw=verified["L1"]["alpha_hw"],
        gain_spread=verified["L1"]["gain_spread"],
        centered_nominal_signal=verified["L1"]["centered_nominal_signal"],
        total_raw_frames=verified["L1"]["timing_provenance"]["total_raw_frames"],
        max_abs_pol_1_readback_diff_deg=verified["readback_verification"]["max_abs_pol_1_readback_diff_deg"],
        max_abs_pol_2_readback_diff_deg=verified["readback_verification"]["max_abs_pol_2_readback_diff_deg"],
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
