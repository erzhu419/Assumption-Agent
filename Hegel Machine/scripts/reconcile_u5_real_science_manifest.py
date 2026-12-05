#!/usr/bin/env python3
"""Reconcile the frozen U5 live cohort from retained summaries and call receipts."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from hegel_machine.cognition import cost_policy  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import write_json_checkpoint  # noqa: E402

DEFAULT_EVIDENCE_DIR = _REPO_ROOT / "docs" / "evidence"
MANIFEST_NAME = "u5_real_science_cohort_manifest.json"
_SHORT_SUMMARY = "real_science_benchmark_summary.json"
_LONG_SUMMARY = "real_science_long_benchmark_summary.json"
_PRE_GUARD = "091885b31"
_POST_GUARD = "dca3c23c1"
_EXCLUDED_LINEAGE = "r2_real_01"
_ABORTED_DIR = "u5_external_real_science_long_gpt62sol_high_20261205"
_ABORT_REASON = "aborted_4worker_single_account_429_burst"
# Snapshot labels and acceptance totals are from the handoff, not inferred from
# the summaries or used as ledger inputs.
_OFFICIAL_RUNS = (
    ("u5_external_real_science_gpt62sol_high_20261205_v2", _SHORT_SUMMARY, _PRE_GUARD, 32, 350),
    ("u5_external_real_science_gpt61terra_high_20261205", _SHORT_SUMMARY, _POST_GUARD, 32, 406),
    ("u5_external_real_science_gpt6luna_high_20261205", _SHORT_SUMMARY, _POST_GUARD, 32, 348),
    ("u5_external_real_science_long_gpt61terra_high_20261205", _LONG_SUMMARY, _POST_GUARD, 24, 1030),
    ("u5_external_real_science_long_gpt62sol_high_20261205_v2", _LONG_SUMMARY, _POST_GUARD, 12, 425),
    ("u5_external_real_science_long_gpt62sol_high_20261205_v2_var1", _LONG_SUMMARY, _POST_GUARD, 12, 452),
)
_USAGE_FIELDS = ("prompt_tokens", "cached_tokens", "completion_tokens", "usage_unknown_attempt_count", "usage_known")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _verify_sha256(root: Path, *, required: bool) -> dict[str, Any]:
    manifest = root / "SHA256SUMS.txt"
    if not manifest.is_file():
        if required:
            raise FileNotFoundError(manifest)
        return {"exists": False, "entry_count": 0, "verified": None}

    listed: set[str] = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, _, relative = line.partition("  ")
        member = Path(relative)
        if len(expected) != 64 or not relative or member.is_absolute() or ".." in member.parts or relative in listed:
            raise ValueError(f"Invalid checksum entry in {manifest}: {line!r}")
        digest = hashlib.sha256()
        with (root / member).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {root / member}")
        listed.add(relative)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p != manifest}
    if not listed or listed != actual:
        raise ValueError(f"{manifest} does not cover the retained files")
    return {"exists": True, "entry_count": len(listed), "verified": True}


def _checkpoint_calls(root: Path) -> dict[str, dict[str, Any]]:
    calls: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "checkpoints" / "calls").glob("*/*.json")):
        payload = _read_json(path)
        call = payload.get("receipt", payload)
        cid = call["call_uuid"]
        if not cid or cid in calls or call["mode"] != "live":
            raise ValueError(f"Missing or duplicate live call identity: {path}")
        calls[cid] = call
    return calls


def _ledger(calls: Iterable[dict[str, Any]]) -> dict[str, Any]:
    led = cost_policy.aggregate_call_usages(calls)
    return {**led, "scope1_v2_known": led["scope1_v2_known_tenths"] / 10}


def _check_ledger(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=expected, named_partition_ledgers={"checkpoint_calls": [actual]}, context_label=label,
    )


def _call_status_counts(calls: Iterable[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(c["status"] for c in calls))


def _stream_totals(
    streams: list[dict[str, Any]], calls: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    receipts = [calls[r["call_uuid"]] for s in streams for r in s["raw_call_receipts"]]
    return {
        "lineages": len({s["lineage_id"] for s in streams}),
        "streams": len(streams),
        "stream_status_counts": dict(Counter(s["status"] for s in streams)),
        "engine_error_count": sum(s["engine_error_count"] for s in streams),
        "call_status_counts": _call_status_counts(receipts),
        "call_ledger": _ledger(receipts),
    }


def _official_run(root: Path, summary_name: str, commit: str) -> tuple[dict[str, Any], set[str]]:
    sha = _verify_sha256(root, required=True)
    summary = _read_json(root / summary_name)
    if summary["meta"]["transport"] != "live" or not summary["ledger_conservation"]["conserved"]:
        raise ValueError(f"Not a conserved live summary: {root / summary_name}")
    calls = _checkpoint_calls(root)
    streams = summary["streams"]
    seen_calls: set[str] = set()
    seen_streams: set[tuple[str, str]] = set()
    for stream in streams:
        key = (stream["lineage_id"], stream["arm"])
        if key in seen_streams:
            raise ValueError(f"Duplicate stream identity in {root}: {key}")
        seen_streams.add(key)
        stream_calls = []
        for receipt in stream["raw_call_receipts"]:
            cid = receipt["call_uuid"]
            call = calls[cid]
            if cid in seen_calls or any(call[k] != receipt[k] for k in (*_USAGE_FIELDS, "status")):
                raise ValueError(f"Conflicting or duplicate call receipt in {root}: {cid}")
            seen_calls.add(cid)
            stream_calls.append(call)
        _check_ledger(_ledger(stream_calls), stream["call_ledger"], f"{root.name}/{key}")
    if seen_calls != calls.keys():
        raise ValueError(f"Unreconciled checkpoint call receipts in {root}")

    totals = _stream_totals(streams, calls)
    _check_ledger(totals["call_ledger"], summary["grand_call_ledger"], root.name)
    run = {
        "directory": root.name,
        "summary": summary_name,
        "commit": commit,
        "model": summary["meta"]["model"],
        "reasoning_effort": summary["meta"]["reasoning_effort"],
        "sha256_manifest": sha,
        **totals,
    }
    if commit == _PRE_GUARD:
        excluded = [s for s in streams if s["lineage_id"] == _EXCLUDED_LINEAGE]
        clean = [s for s in streams if s["lineage_id"] != _EXCLUDED_LINEAGE]
        excluded_totals = _stream_totals(excluded, calls)
        clean_totals = _stream_totals(clean, calls)
        assert (totals["lineages"], clean_totals["lineages"], excluded_totals["engine_error_count"]) == (8, 7, 3)
        assert clean_totals["engine_error_count"] == 0
        run["lineage_views"] = {
            "all_8": totals,
            "clean_7": clean_totals,
            "excluded": {"lineage_id": _EXCLUDED_LINEAGE, **excluded_totals},
        }
    return run, set(calls.keys())


def _aborted_run(root: Path) -> tuple[dict[str, Any], set[str]]:
    if (root / _LONG_SUMMARY).exists() or any((root / "checkpoints" / "streams").glob("*.json")):
        raise ValueError(f"Unexpected stream result for aborted run: {root}")
    calls = _checkpoint_calls(root)
    raw_dirs = sorted(p for p in (root / "raw_events").iterdir() if p.is_dir())
    intent_only = []
    for path in sorted((root / "raw_events").glob("*/*.json")):
        raw = _read_json(path)
        if raw["call_uuid"] not in calls:
            if raw.get("status") != "in_flight":
                raise ValueError(f"Unreconciled finalized raw event in {root}: {path}")
            intent_only.append(path.relative_to(root).as_posix())
    return {
        "directory": root.name,
        "reason": _ABORT_REASON,
        "official_completed_streams": 0,
        "stream_directories": len(raw_dirs),
        "sha256_manifest": _verify_sha256(root, required=False),
        "call_status_counts": _call_status_counts(calls.values()),
        "engine_error_count": None,
        "call_ledger": _ledger(calls.values()),
        "unreceipted_in_flight_intents": intent_only,
    }, set(calls.keys())


def reconcile_u5_real_science_manifest(evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, Any]:
    """Return the deterministic cohort manifest without modifying its sources."""
    official_runs = []
    global_call_uuids: set[str] = set()
    for name, summary, commit, streams, calls in _OFFICIAL_RUNS:
        run, run_uuids = _official_run(evidence_dir / name, summary, commit)
        assert (run["streams"], run["call_ledger"]["call_count"]) == (streams, calls), name
        overlap = global_call_uuids & run_uuids
        if overlap:
            raise ValueError(f"Cross-directory duplicate call_uuid(s) in {name}: {sorted(overlap)[:5]}")
        global_call_uuids.update(run_uuids)
        official_runs.append(run)
    aborted, aborted_uuids = _aborted_run(evidence_dir / _ABORTED_DIR)
    aborted_overlap = global_call_uuids & aborted_uuids
    if aborted_overlap:
        raise ValueError(f"Cross-directory duplicate call_uuid(s) in {_ABORTED_DIR}: {sorted(aborted_overlap)[:5]}")
    global_call_uuids.update(aborted_uuids)

    official_ledger = cost_policy.sum_aggregated_ledgers(r["call_ledger"] for r in official_runs)
    live_ledger = cost_policy.sum_aggregated_ledgers([official_ledger, aborted["call_ledger"]])
    official_streams = sum(r["streams"] for r in official_runs)
    official_calls = official_ledger["call_count"]
    aborted_calls = aborted["call_ledger"]["call_count"]
    grand_total_live_calls = live_ledger["call_count"]
    assert (official_streams, official_calls, aborted_calls, grand_total_live_calls) == (144, 3011, 22, 3033)
    assert len(global_call_uuids) == grand_total_live_calls == 3033
    snapshot_streams = Counter()
    for run in official_runs:
        snapshot_streams[run["commit"]] += run["streams"]
    assert snapshot_streams == {_PRE_GUARD: 32, _POST_GUARD: 112}

    return {
        "schema_version": "u5_real_science_cohort_manifest_v1",
        "official_streams": official_streams,
        "official_completed_streams": sum(r["stream_status_counts"].get("completed", 0) for r in official_runs),
        "official_engine_error_count": sum(r["engine_error_count"] for r in official_runs),
        "official_calls": official_calls,
        "aborted_calls": aborted_calls,
        "grand_total_live_calls": grand_total_live_calls,
        "global_unique_finalized_call_uuids": len(global_call_uuids),
        "cross_directory_call_uuid_overlap": 0,
        "official_call_ledger": {**official_ledger, "scope1_v2_known": official_ledger["scope1_v2_known_tenths"] / 10},
        "grand_total_live_call_ledger": {**live_ledger, "scope1_v2_known": live_ledger["scope1_v2_known_tenths"] / 10},
        "commit_snapshots": dict(snapshot_streams),
        "commit_snapshot_source": "Neon handoff (retained summaries do not embed a Git commit)",
        "official_runs": official_runs,
        "aborted_attempts": [aborted],
        "exclusions_and_caveats": {
            _EXCLUDED_LINEAGE: (
                "Pre-guard log1p(<= -1) covariate shift (errs=3). Retain all 8 lineages and all paid calls "
                "in the official cohort. The paired clean view removes this lineage in every arm (N=7 vs all-8)."
            ),
            _ABORTED_DIR: (
                f"{_ABORT_REASON} (handoff attribution). No completed streams, no sealed SHA256SUMS.txt. "
                "Finalized call receipts enter only the aborted and grand live ledgers. Unreceipted in-flight "
                "intents are listed separately and do not establish finalized call usage or cost."
            ),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--output", type=Path, help=f"Defaults to {MANIFEST_NAME} inside --evidence-dir")
    args = parser.parse_args(argv)
    output = args.output if args.output is not None else args.evidence_dir / MANIFEST_NAME
    manifest = reconcile_u5_real_science_manifest(args.evidence_dir)
    write_json_checkpoint(output, manifest, allow_nan=False)
    print(f"{output}: {manifest['official_streams']} official streams, {manifest['grand_total_live_calls']} recorded live calls")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
