"""Freeze, execute once, or independently replay the Cycle 42 diagnostics.

For an uninstalled source tree, isolated Python can launch this file directly:
python3 -I -B -W error exit2_audit_toolkit/mcfg_diagnostics/runner.py --help
The -m entry point works when the namespace package is on the import path.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from hashlib import sha256
from itertools import chain
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # -I deliberately omits the working directory. Resolve only this checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "exit2_audit_toolkit.mcfg_diagnostics"

from . import FROZEN_MANIFEST_SHA256
from .independent_verifier import verify_archive
from .types_and_tariff import canonical_instance_bytes, canonical_json_bytes, strip_to_blind_target


def _checked_manifest(data: bytes) -> dict:
    if sha256(data).hexdigest() != FROZEN_MANIFEST_SHA256:
        raise ValueError("manifest SHA-256 differs from the pre-run freeze")
    doc = json.loads(data)
    if (doc["schema_version"] != "exit2.mcfg_diagnostics.manifest.v1"
            or [len(doc[key]) for key in ("primary_cases", "verifier_exclusions",
                                          "sensitivity_catalog")] != [145, 2, 60]):
        raise ValueError("malformed diagnostic manifest")
    for name, digest in doc["source_sha256"].items():
        if sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"implementation differs from pre-run freeze in {name}")
    return doc


def freeze_manifest(out: Path) -> str:
    from .families import build_manifest

    data = canonical_json_bytes(build_manifest())
    _checked_manifest(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if out.read_bytes() != data:
            raise ValueError("refusing to overwrite a different manifest")
    else:
        with out.open("xb") as stream:
            stream.write(data)
    return FROZEN_MANIFEST_SHA256


def _preflight(manifest):
    """Bind all input bytes before the first costed invocation."""
    from .families import iter_cases

    expected = chain(manifest["primary_cases"], manifest["verifier_exclusions"],
                     manifest["sensitivity_catalog"])
    inputs = []
    for row, (generated, inst) in zip(expected, iter_cases(), strict=True):
        if (canonical_json_bytes(row) != canonical_json_bytes(generated)
                or sha256(canonical_instance_bytes(inst)).hexdigest() != row["input_sha256"]):
            raise ValueError(f"constructor drift for {row['case_id']}")
        inputs.append((row, inst))
    return inputs


def _scrambled(instance):
    def opaque(label):
        return sha256(("blind-id-control/" + label).encode("utf-8")).hexdigest()

    return replace(instance, instance_id=opaque(instance.instance_id),
                   family_id=opaque(instance.family_id), version_tag=opaque(instance.version_tag),
                   hard_tables=tuple(replace(t, table_id=opaque(t.table_id))
                                     for t in instance.hard_tables))


def _blind_control(row, instance, original):
    from .blind_dispatcher import dispatch

    repeated = dispatch(strip_to_blind_target(_scrambled(instance)))
    if (repeated.route_trace != original.route_trace or repeated.verdict != original.verdict
            or canonical_json_bytes(repeated.proof_payload) != canonical_json_bytes(original.proof_payload)
            or repeated.proof_bytes_sha256 != original.proof_bytes_sha256
            or repeated.invoice_1_total_units != original.invoice_1_total_units
            or repeated.op_tape != original.op_tape):
        raise ValueError(f"blind-ID control failed for {row['case_id']}")
    return dict(case_id=row["case_id"], family_id=row["family_id"], identical=True,
                route_trace=repeated.route_trace, verdict=repeated.verdict,
                proof_bytes_sha256=repeated.proof_bytes_sha256,
                invoice_1_total_units=repeated.invoice_1_total_units)


def _write_ledger(stream, records):
    """One canonical record per line in a standard JSON array."""
    digest = sha256()

    def emit(chunk):
        stream.write(chunk)
        digest.update(chunk)

    emit(b"[\n")
    for i, record in enumerate(records):
        if i:
            emit(b",\n")
        emit(canonical_json_bytes(record))
    emit(b"\n]")
    return digest.hexdigest()


def _audit(directory, *, run_mutation_controls=False):
    report = verify_archive(directory, run_mutation_controls=run_mutation_controls)
    if report["verified"] is not True:
        raise ValueError("archive verification failed")
    (directory / "verification_report.json").write_bytes(canonical_json_bytes(report))
    return report


def run_suite(manifest_path: Path, out_dir: Path) -> dict:
    data = manifest_path.read_bytes()
    manifest = _checked_manifest(data)
    inputs = _preflight(manifest)
    from .blind_dispatcher import dispatch

    # Never reuse a previous or partially populated archive.
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise ValueError("archive destination must be empty")
    for name in ("inputs", "proofs"):
        (out_dir / name).mkdir()
    hashes = {}

    def archive(name, blob):
        with (out_dir / name).open("xb") as stream:
            stream.write(blob)
        hashes[name] = sha256(blob).hexdigest()

    archive("manifest_v1.json", data)
    first = {}
    for row in manifest["primary_cases"]:
        first.setdefault(row["family_id"], row["case_id"])
    controls = []

    def outcomes():
        for row, instance in inputs:
            case_id = row["case_id"]
            archive(f"inputs/{case_id}.json", canonical_instance_bytes(instance))
            result = dispatch(strip_to_blind_target(instance))
            if result.verdict in ("SAT", "UNSAT"):
                archive(f"proofs/{case_id}.json", canonical_json_bytes(result.proof_payload))
            if case_id == first.get(row["family_id"]):
                controls.append(_blind_control(row, instance, result))
            yield dict(case_id=case_id, **result.to_dict())

    with (out_dir / "outcome_ledger.json").open("xb") as stream:
        hashes["outcome_ledger.json"] = _write_ledger(stream, outcomes())
    archive("blind_id_control.json", canonical_json_bytes(controls))
    archive("archive_manifest_sha256.json", canonical_json_bytes(hashes))
    return _audit(out_dir)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-manifest", help="rebuild the pre-run manifest only")
    freeze.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run-suite", help="collect the frozen costed results once")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    audit = commands.add_parser("verify-archive", help="replay an existing archive offline")
    audit.add_argument("--archive-dir", type=Path, required=True)
    audit.add_argument("--run-mutation-controls", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze-manifest":
            print(freeze_manifest(args.out))
            return 0
        if args.command == "verify-archive":
            report = _audit(args.archive_dir, run_mutation_controls=args.run_mutation_controls)
        else:
            report = run_suite(args.manifest, args.out_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Verified {report['cases_checked']} records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
