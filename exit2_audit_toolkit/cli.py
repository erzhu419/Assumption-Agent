"""Offline audit and reward-table commands. Usage is in the package docstring."""
import argparse
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path, PurePosixPath
import platform
import tarfile
import tempfile
import time

from . import __version__
from .controls import run_controls
from .gate1_identifiability import run_gate1
from .gate2_verifier_floor import run_gate2
from .gate3_economic_frontier import run_gate3
from .generic_adapter import audit_table, load_table
from .jssp_replay import run_jssp_corruption_controls, run_jssp_replay
from .planning_appendix import run_planning_appendix
from .schema import AuditCertificate, canonical_json_bytes, require, sha256_bytes

DATA = Path(__file__).parent / "data"
ARCHIVE_V1_TAR_SHA256 = "5d3f8f7a1ec92bd8ed5fb71c87fb311032a9e466208debd31d6260fc5e8f435d"


def _safe_extract_archive_tar(tar_path: Path, dest: Path) -> Path:
    require(sha256_bytes(tar_path.read_bytes()) == ARCHIVE_V1_TAR_SHA256,
            "archive_v1.tar.gz SHA-256 mismatch")
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            rel = PurePosixPath(member.name)
            require(not rel.is_absolute() and ".." not in rel.parts, "unsafe tar member path")
            require(rel.parts and rel.parts[0] == "archive_v1", "unexpected tar root")
            require(member.isdir() or member.isreg(), "disallowed tar member type")
            target = dest.joinpath(*rel.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                require(src is not None, "unreadable tar member")
                target.write_bytes(src.read())
    return dest / "archive_v1"


def mcfg_diagnostics_replay():
    """The sibling verifier owns its archive format. Never run a constructor."""
    mcfg_dir = DATA / "mcfg_diagnostics_v1"
    archive = mcfg_dir / "archive_v1"
    tar_path = mcfg_dir / "archive_v1.tar.gz"
    module = f"{__package__}.mcfg_diagnostics.independent_verifier"
    absent = {"status": "NOT_BUNDLED_YET"}
    has_raw = (archive / "outcome_ledger.json").is_file()
    has_tar = tar_path.is_file()
    if not has_raw and not has_tar:
        return absent
    try:
        verifier = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name in (module, module.rsplit(".", 1)[0]):
            return absent
        raise
    # An installed verifier's errors must propagate, never become missing data.
    if has_raw:
        return verifier.verify_archive(archive, run_mutation_controls=True)
    with tempfile.TemporaryDirectory() as tmp:
        extracted = _safe_extract_archive_tar(tar_path, Path(tmp))
        return verifier.verify_archive(extracted, run_mutation_controls=True)


def build_report():
    example = DATA / "examples" / "generic_reward_table_example.json"
    return dict(
        toolkit=dict(version=__version__, track="GO_OFFLINE_THREE_GATE_TOOLKIT_AND_REPLAY_ONLY",
                     dependencies=["Python >=3.10 standard library (PSF License Version 2)"],
                     license="MIT License (exit2_audit_toolkit/LICENSE; author-created code and synthetic traces only)",
                     distribution="Pre-publication internal offline review artifact "
                                  "(SUBMISSION = HOLD; PUBLIC_RELEASE = HOLD_PENDING_TURN24_REVIEW).",
                     example_sha256=sha256_bytes(example.read_bytes())),
        gate1=run_gate1(), gate2=run_gate2(), gate3=run_gate3(),
        controls=run_controls(), generic_adapter_example=audit_table(load_table(example)),
        jssp_trace_replay=run_jssp_replay(),
        jssp_corruption_controls=run_jssp_corruption_controls(),
        planning_appendix=run_planning_appendix(),
        mcfg_diagnostics_replay=mcfg_diagnostics_replay(),
    )


def _certificates(obj):
    if isinstance(obj, AuditCertificate):
        yield obj
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from _certificates(x)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _certificates(x)


def run(out):
    start = time.perf_counter()
    report = build_report()
    certificates = sorted(_certificates(report), key=lambda c: (c.claim_id, c.gate))
    require(len({(c.claim_id, c.gate) for c in certificates}) == len(certificates),
            "duplicate certificate identity")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ledger = {}
    for filename, obj in (("audit_report.json", report), ("certificates.json", certificates)):
        payload = canonical_json_bytes(obj)
        (out / filename).write_bytes(payload)
        ledger[filename] = sha256_bytes(payload)
    ledger["combined_sha256"] = sha256_bytes(canonical_json_bytes(ledger))
    (out / "deterministic_sha256.json").write_bytes(canonical_json_bytes(ledger))
    host = dict(python_version=platform.python_version(), platform=platform.platform(),
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                wall_seconds=time.perf_counter()-start)
    (out / "host_metadata.json").write_bytes(canonical_json_bytes(host))
    return ledger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    full = commands.add_parser("run", help="Replay all bundled checks offline")
    full.add_argument("--out", type=Path, required=True, help="output directory")
    table = commands.add_parser("audit-table", help="Audit an exact JSON or CSV reward table")
    table.add_argument("--input", type=Path, required=True)
    table.add_argument("--out", type=Path, required=True, help="output JSON file")
    args = parser.parse_args(argv)
    if args.command == "run":
        print(canonical_json_bytes(run(args.out)).decode())
    else:
        try:
            result = canonical_json_bytes(audit_table(load_table(args.input)))
        except (KeyError, ValueError, TypeError, OSError) as exc:
            parser.error(f"invalid reward table ({exc})")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(result)

