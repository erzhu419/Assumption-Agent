"""Deterministically generate and verify the immutable offline two-session C3-v3 L2 transfer certificate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_C3_V3_DIR = Path("workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v3")
DEFAULT_L1_CERT = Path("workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json")
DEFAULT_L2_CERT = Path("workflow/02_p0_pilot/certificates/c3_v2_l2_cert_v1.json")
DEFAULT_GLOBAL_BUDGET = Path("workflow/02_p0_pilot/pilot_global_budget.json")
DEFAULT_CERT_OUT = Path("workflow/02_p0_pilot/certificates/c3_v3_l2_transfer_cert_v1.json")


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
        "--c3-v3-dir", type=Path, default=DEFAULT_C3_V3_DIR,
        help="Read-only sealed C3-v3 directory (never modified)",
    )
    parser.add_argument(
        "--c3-v2-dir", type=Path, default=None,
        help="Optional read-only sealed C3-v2 parent directory (defaults to C3-v3 parent_dir)",
    )
    parser.add_argument(
        "--c3-v1-dir", type=Path, default=None,
        help="Optional read-only sealed C3-v1 ancestor directory (defaults to C3-v2 parent_dir)",
    )
    parser.add_argument(
        "--l1-certificate", type=Path, default=DEFAULT_L1_CERT,
        help="Read-only verified C3-v1 L1 certificate JSON (never modified)",
    )
    parser.add_argument(
        "--l2-certificate", type=Path, default=DEFAULT_L2_CERT,
        help="Read-only verified C3-v2 L2 evidence certificate JSON (never modified)",
    )
    parser.add_argument(
        "--global-budget-file", type=Path, default=DEFAULT_GLOBAL_BUDGET,
        help="Read-only global pilot budget registry (never modified)",
    )
    parser.add_argument(
        "--archive-dir", type=Path, default=None,
        help="Optional off-worktree eight-generation archive root for read-only SHA-256 parity audit",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_CERT_OUT,
        help="Output two-session transfer certificate JSON path (outside all sealed custody directories)",
    )
    parser.add_argument(
        "--mirror-out", type=Path, default=None,
        help="Optional off-worktree byte-identical mirror path for the transfer certificate JSON",
    )
    parser.add_argument(
        "--seed", type=int, default=20261218,
        help="Committed campaign RNG seed (default: 20261218)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow replacing an existing certificate file that differs",
    )
    return parser.parse_args(argv)


def _atomic_write_certificate(target: Path, encoded: bytes, *, overwrite: bool) -> None:
    if target.exists():
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"Certificate output target {target} is not a regular file")
        existing = target.read_bytes()
        if existing != encoded and not overwrite:
            raise FileExistsError(
                f"Existing certificate at {target} differs; pass --overwrite to replace"
            )
    else:
        target.parent.mkdir(parents=True, exist_ok=True)

    if not target.exists() or target.read_bytes() != encoded:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            tmp.write(encoded)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, target)


def _validate_target_path(
    target: Path,
    *,
    protected_files: tuple[Path, ...],
    protected_dirs: tuple[Path, ...],
) -> None:
    if target in protected_files:
        raise ValueError(f"Transfer certificate output {target} must not overwrite protected custody or certificates")
    for sealed_dir in protected_dirs:
        if target.is_relative_to(sealed_dir):
            raise ValueError(f"Transfer certificate output {target} must reside outside sealed directory {sealed_dir}")


def main(argv=None) -> int:
    args = parse_args(argv)
    pilot = _pilot_module()
    c3_v3_root = args.c3_v3_dir.resolve()
    c3_v2_root = args.c3_v2_dir.resolve() if args.c3_v2_dir is not None else None
    c3_v1_root = args.c3_v1_dir.resolve() if args.c3_v1_dir is not None else None
    l1_cert_path = args.l1_certificate.resolve()
    l2_cert_path = args.l2_certificate.resolve()
    budget_path = args.global_budget_file.resolve()
    archive_root = args.archive_dir.resolve() if args.archive_dir is not None else None
    out_path = args.out.resolve()
    mirror_path = args.mirror_out.resolve() if args.mirror_out is not None else None

    if mirror_path is not None and mirror_path == out_path:
        raise ValueError("--mirror-out must differ from --out")

    initial_protected_dirs = tuple(d for d in (c3_v3_root, c3_v2_root, c3_v1_root) if d is not None)
    protected_files = (budget_path, l1_cert_path, l2_cert_path)
    _validate_target_path(out_path, protected_files=protected_files, protected_dirs=initial_protected_dirs)
    if mirror_path is not None:
        _validate_target_path(mirror_path, protected_files=protected_files, protected_dirs=initial_protected_dirs)

    cert = pilot.certify_l2_transfer_from_sealed(
        c3_v3_root,
        c3_v2_dir=c3_v2_root,
        c3_v1_dir=c3_v1_root,
        l1_certificate=l1_cert_path,
        l2_certificate=l2_cert_path,
        global_budget_file=budget_path,
        seed=args.seed,
        archive_dir=archive_root,
    )

    all_sealed_dirs = tuple(
        Path(d).resolve()
        for d in (
            *cert["global_budget_snapshot"]["generations"].keys(),
            cert["lineage"]["ancestor_l0_v2_1"]["dir"],
            cert["lineage"]["ancestor_l0_dc_v1_2"]["dir"],
            cert["lineage"]["ancestor_c3_v1"]["dir"],
            cert["lineage"]["ancestor_c3_v2"]["dir"],
            cert["lineage"]["parent_c3_v3"]["dir"],
        )
    )
    _validate_target_path(out_path, protected_files=protected_files, protected_dirs=all_sealed_dirs)
    if mirror_path is not None:
        _validate_target_path(mirror_path, protected_files=protected_files, protected_dirs=all_sealed_dirs)
        if archive_root is not None:
            archived_sealed_dirs = tuple(
                (archive_root / Path(gen_dir).name).resolve()
                for gen_dir in cert["global_budget_snapshot"]["generations"]
            )
            archived_protected_files = (
                (archive_root / budget_path.name).resolve(),
                (archive_root / "certificates" / l1_cert_path.name).resolve(),
                (archive_root / "certificates" / l2_cert_path.name).resolve(),
            )
            _validate_target_path(
                mirror_path,
                protected_files=archived_protected_files,
                protected_dirs=archived_sealed_dirs,
            )

    encoded = pilot._encode(cert, 2).encode("utf8")
    file_sha256 = hashlib.sha256(encoded).hexdigest()

    _atomic_write_certificate(out_path, encoded, overwrite=args.overwrite)
    verified = pilot.verify_l2_transfer_certificate(
        out_path,
        c3_v3_root,
        c3_v2_dir=c3_v2_root,
        c3_v1_dir=c3_v1_root,
        l1_certificate=l1_cert_path,
        l2_certificate=l2_cert_path,
        global_budget_file=budget_path,
        archive_dir=archive_root,
    )

    mirror_file_sha256 = None
    if mirror_path is not None:
        _atomic_write_certificate(mirror_path, encoded, overwrite=args.overwrite)
        if mirror_path.read_bytes() != out_path.read_bytes():
            raise ValueError("Off-worktree mirror bytes disagree with primary transfer certificate")
        pilot.verify_l2_transfer_certificate(
            mirror_path,
            c3_v3_root,
            c3_v2_dir=c3_v2_root,
            c3_v1_dir=c3_v1_root,
            l1_certificate=l1_cert_path,
            l2_certificate=l2_cert_path,
            global_budget_file=budget_path,
            archive_dir=archive_root,
        )
        mirror_file_sha256 = hashlib.sha256(mirror_path.read_bytes()).hexdigest()

    pooled = verified["two_session_descriptive_summary"]
    summary = dict(
        certificate_path=str(out_path),
        mirror_path=(str(mirror_path) if mirror_path is not None else None),
        certificate_version=verified["certificate_version"],
        certificate_sha256=verified["certificate_sha256"],
        file_sha256=file_sha256,
        mirror_file_sha256=mirror_file_sha256,
        session_ids=verified["session_ids"],
        original_l2_gate_passed=verified["original_l2_gate_passed"],
        l2_ready=verified["l2_ready"],
        qualified_reference=verified["qualified_reference"],
        c3_v3_entry_check_passed=verified["c3_v3_entry_check_passed"],
        c3_v3_diagnostics_acquired=verified["c3_v3_diagnostics_acquired"],
        retroactive_l2_qualification_mutation=verified["retroactive_l2_qualification_mutation"],
        candidate_reference=verified["candidate_reference"],
        authorized_child_revision=verified["authorized_child_revision"],
        authorized_child_blocks=verified["authorized_child_blocks"],
        authorized_illumination=verified["authorized_illumination"],
        l2_certificate_authorized_child_revision=verified["l2_certificate_authorized_child_revision"],
        generations_verified=verified["global_budget_snapshot"]["generation_count"],
        c3_v2_total_raw_frames=verified["source_c3_v2"]["total_raw_frames"],
        c3_v3_total_raw_frames=verified["source_c3_v3"]["total_raw_frames"],
        c3_v3_failed_checks=verified["c3_v3_entry_reproduction"]["failed_checks"],
        b255_nominal_a_direction_dependence=pooled["b255_nominal_a_direction_dependence"],
        c255_reduced_b_sign_reversal=pooled["c255_reduced_b_sign_reversal"],
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
