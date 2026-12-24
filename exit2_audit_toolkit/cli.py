"""Offline audit and reward-table commands. Usage is in the package docstring."""
import argparse
from datetime import datetime, timezone
import gc
from pathlib import Path
import platform
import time

from . import __version__
from .controls import run_controls
from .gate1_identifiability import run_gate1
from .gate2_verifier_floor import run_gate2
from .gate3_economic_frontier import run_gate3
from .generic_adapter import audit_table, load_table
from .jssp_replay import run_jssp_corruption_controls, run_jssp_replay
from .mcfg_archive_audit import ArchiveAuditError, audit_bundled_archive
from .planning_appendix import run_planning_appendix
from .schema import AuditCertificate, canonical_json_bytes, require, sha256_bytes

DATA = Path(__file__).parent / "data"


def mcfg_diagnostics_replay(*, allow_missing=False):
    return audit_bundled_archive(DATA / "mcfg_diagnostics_v1", allow_missing=allow_missing)


def build_report(*, allow_missing=False):
    diagnostics = mcfg_diagnostics_replay(allow_missing=allow_missing)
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
        mcfg_diagnostics_replay=diagnostics,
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


def run(out, *, allow_missing=False):
    start = time.perf_counter()
    report = build_report(allow_missing=allow_missing)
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
    full.add_argument("--dev-allow-unbundled", action="store_true",
                      help="Development only. Mark missing M-CFG data or verifier as unverified.")
    table = commands.add_parser("audit-table", help="Audit an exact JSON or CSV reward table")
    table.add_argument("--input", type=Path, required=True)
    table.add_argument("--out", type=Path, required=True, help="output JSON file")
    args = parser.parse_args(argv)
    if args.command == "run":
        # Each ledger row creates thousands of short-lived, acyclic event
        # lists. Avoid repeated cyclic garbage scans within a single row.
        thresholds = gc.get_threshold()
        try:
            if thresholds[0] and thresholds[0] < 50_000:
                gc.set_threshold(50_000)
            print(canonical_json_bytes(run(args.out, allow_missing=args.dev_allow_unbundled)).decode())
        except ArchiveAuditError as exc:
            parser.error(f"M-CFG archive audit failed ({exc})")
        finally:
            gc.set_threshold(*thresholds)
    else:
        try:
            result = canonical_json_bytes(audit_table(load_table(args.input)))
        except (KeyError, ValueError, TypeError, OSError, OverflowError) as exc:
            parser.error(f"invalid reward table ({exc})")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(result)

