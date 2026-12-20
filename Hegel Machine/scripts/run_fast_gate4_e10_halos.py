"""Guarded, read-only vector replay and content-bound sharding for Fast Gate 4."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np

from hegel_drive_2d.layer2 import atomic_write, file_sha256, json_bytes, pins
from hegel_drive_2d.layer2.e10_halos_eval import (
    ARMS, PROTOCOL, check_license, evaluate_scene, load_scene, predicate_status, summarize,
)


def _tags(raw):
    raw = (raw or "").strip()
    try:
        values = json.loads(raw)
    except ValueError:
        values = re.split("[,;|]", raw)
    if not isinstance(values, list):
        values = [values]
    return {str(v).strip() for v in values if str(v).strip()}


def _manifest(root):
    check_license(root)
    data = (root / "manifest.csv").read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    required = {"artifact_uuid", "source_clip_id", "scenario_tags", "path", "bytes", "sha256"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("Missing Halos manifest columns")
    # A scene may appear once per asset. Score the scene exactly once.
    groups = {}
    for number, row in enumerate(reader):
        uuid = row["artifact_uuid"] or ""
        entry = groups.setdefault(uuid or number, dict(
            artifact_uuid=uuid, source_clip_id=row["source_clip_id"], scenario_tags=set(), assets=[]))
        if not row["source_clip_id"] or entry["source_clip_id"] != row["source_clip_id"]:
            entry["error"] = "Missing or inconsistent source clip for artifact UUID"
        entry["scenario_tags"].update(_tags(row["scenario_tags"]))
        entry["assets"].append((row["path"], row["bytes"], row["sha256"]))
    for entry in groups.values():
        entry["scenario_tags"] = sorted(entry["scenario_tags"] or {"untagged"})
    if not groups:
        raise ValueError("Empty Halos manifest")
    return list(groups.values()), sha256(data).hexdigest()


def _evaluate(root, entry, policy):
    row = {k: entry[k] for k in ("artifact_uuid", "source_clip_id", "scenario_tags")}
    if "error" in entry:
        return dict(row, reason=entry["error"])
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scene = load_scene(root, row["artifact_uuid"])
        for path, size, digest in entry["assets"]:
            name = Path(path or "").name
            if name not in ("rig_trajectories.json", "sequence_tracks.json"):
                continue
            # A manifest may instead bind an archive containing both assets.
            # Never follow arbitrary paths or open other release assets.
            source = root / "releases" / "26.12" / "scenes" / row["artifact_uuid"] / name
            if digest and (file_sha256(source) != digest.lower() or source.stat().st_size != int(size)):
                raise ValueError(f"Manifest integrity mismatch for {name}")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            row.update(evaluate_scene(scene, policy))
    except PermissionError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
        row["reason"] = f"{type(exc).__name__} {exc}"
    return row


def _report(summary):
    def fmt(value):
        return "n/a" if value is None else f"{value:.6g}"

    lines = ["# Fast Gate 4 E10 Halos-366", ""]
    for key, value in PROTOCOL.items():
        lines.extend([f"**{key}** {value}", ""])
    for key in ("policy_sha256", "manifest_sha256", "navsim_commit", "wote_commit"):
        lines.append(f"- {key} `{summary[key]}`")
    lines.extend(["", "## Frozen predicates", ""])
    for name, status in summary["predicate_status"].items():
        lines.append(f"- `{name}` {status}")
    for label, stats in [("Overall", summary), *summary["by_scenario_tag"].items()]:
        lines.extend(["", f"## {label}", "",
                      f"Evaluated {stats['n_evaluated']} of {stats['n_total']}. "
                      f"Excluded {stats['n_excluded']}. "
                      f"Executable predicate coverage {fmt(stats['predicate_coverage'])}. "
                      f"Abstention rate {fmt(stats['abstention_rate'])}. "
                      f"Shield vetoes {stats['shield_veto_count']}. "
                      f"No feasible action on {stats['no_feasible_action_count']} clips.", "",
                      "| Arm | Collisions | Rate | LCB95 | UCB95 | Clearance m | TTC s | Progress m | Comfort |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for name in ARMS:
            arm = stats["arms"][name]
            values = [fmt(arm[key]) for key in ("collisions", "collision_rate", "collision_lcb95",
                                                "collision_ucb95", "min_clearance_m", "min_ttc_s",
                                                "progress_m", "comfort")]
            lines.append("| " + " | ".join([name, *values]) + " |")
    lines.extend(["", "## Exclusions", ""])
    lines.extend(f"- `{r['artifact_uuid']}` {r['reason']}" for r in summary["exclusions"])
    return ("\n".join(lines)+"\n").encode()


def _shard(out, i, n):
    return out / f"fast_gate4_e10_halos_{i:05d}_of_{n:05d}.json"


def _run(args, out, versions):
    root = args.halos_dir.resolve()
    if out.is_relative_to(root):
        raise PermissionError("Writing inside Halos is forbidden")
    entries, digest = _manifest(root)
    raw = args.policy_json.read_bytes()
    policy = json.loads(raw)
    i, n = args.shard_idx, args.num_shards
    meta = dict(**PROTOCOL, **versions, halos_dir=str(root), policy_sha256=sha256(raw).hexdigest(),
                manifest_sha256=digest, predicate_status=predicate_status(policy), num_shards=n,
                shard_idx=i)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda entry: _evaluate(root, entry, policy), entries[i::n]))
    shard = _shard(out, i, n)
    data = json_bytes(dict(meta, rows=rows))
    atomic_write(shard, data)
    atomic_write(shard.with_suffix(".receipt.json"), json_bytes(dict(meta, sha256=sha256(data).hexdigest())))


def _merge(args, out, versions):
    n = args.num_shards
    shards = [_shard(out, i, n) for i in range(n)]
    first = json.loads(shards[0].with_suffix(".receipt.json").read_bytes())
    root = (args.halos_dir or Path(first["halos_dir"])).resolve()
    if out.is_relative_to(root):
        raise PermissionError("Writing inside Halos is forbidden")
    entries, digest = _manifest(root)
    policy_digest = file_sha256(args.policy_json) if args.policy_json else first["policy_sha256"]
    expected = dict(**PROTOCOL, **versions, halos_dir=str(root), policy_sha256=policy_digest,
                    manifest_sha256=digest, predicate_status=first["predicate_status"], num_shards=n)
    rows = [None] * len(entries)
    hashes = []
    for i, shard in enumerate(shards):
        data = shard.read_bytes()
        receipt = json.loads(shard.with_suffix(".receipt.json").read_bytes())
        actual = json.loads(data)
        part = actual.pop("rows")
        checksum = sha256(data).hexdigest()
        if (receipt != dict(actual, sha256=checksum) or actual != dict(expected, shard_idx=i)
                or len(part) != len(entries[i::n])
                or any(r[k] != e[k] for r, e in zip(part, entries[i::n])
                       for k in ("artifact_uuid", "source_clip_id", "scenario_tags"))):
            raise ValueError(f"Stale or mismatched E10 shard {i}")
        rows[i::n] = part
        hashes.append(checksum)
    summary = dict(expected, shard_sha256=hashes)
    summary.update(summarize(rows, first["predicate_status"]))
    result = json_bytes(summary)
    report = _report(summary)
    atomic_write(out / "fast_gate4_e10_halos_summary.json", result)
    atomic_write(out / "fast_gate4_e10_halos_report.md", report)
    atomic_write(out / "fast_gate4_e10_halos_receipt.json", json_bytes(dict(
        expected, shard_sha256=hashes, summary_sha256=sha256(result).hexdigest(),
        report_sha256=sha256(report).hexdigest())))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("eval-halos-shard", "merge-halos"):
        sub = commands.add_parser(command)
        sub.add_argument("--halos-dir", type=Path, required=command == "eval-halos-shard")
        sub.add_argument("--policy-json", type=Path, required=command == "eval-halos-shard")
        sub.add_argument("--out-dir", type=Path, required=True)
        sub.add_argument("--num-shards", type=int, default=1)
        sub.add_argument("--shard-idx", type=int, default=0)
        sub.add_argument("--workers", type=int, default=1)
        sub.add_argument("--navsim-checkout", type=Path)
        sub.add_argument("--wote-checkout", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1 or not 0 <= args.shard_idx < args.num_shards:
        parser.error("Invalid workers or shard selection")
    versions = pins(args.navsim_checkout, args.wote_checkout)
    command = _run if args.command == "eval-halos-shard" else _merge
    command(args, args.out_dir.resolve(), versions)


if __name__ == "__main__":
    main()
