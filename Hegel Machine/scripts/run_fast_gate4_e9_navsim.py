"""Fast Gate 4 E9. Blind decisions, terminal scoring and navtrain evolution are separate jobs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

from hegel_drive_2d.layer15 import cache_io, shards
from hegel_drive_2d.layer2 import atomic_write, file_sha256, json_bytes, pins
from hegel_drive_2d.layer2 import e9_policy_runner as runner


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in ("infer-policy-shard", "score-one-stage-shard", "merge-one-stage",
                 "score-two-stage-shard", "merge-two-stage", "run-track-b-dev-stream"):
        p = commands.add_parser(name)
        p.add_argument("--roots-json", required=True, type=Path)
        p.add_argument("--out-dir", required=True, type=Path)
        p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--shard-idx", type=int, default=0)
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--navsim-checkout", type=Path)
        p.add_argument("--wote-checkout", type=Path)
        if name in ("infer-policy-shard", "run-track-b-dev-stream"):
            p.add_argument("--policy-json", required=True, type=Path)
            p.add_argument("--policy-sha256")
            p.add_argument("--navtrain-roots-json", required=True, type=Path)
            p.add_argument("--features-dir", type=Path)
            p.add_argument("--features-sha256")
            p.add_argument("--shortlist-labels-npz", type=Path)
            p.add_argument("--cache-dir", required=True, type=Path)
        if name.startswith("score") or name.startswith("run"):
            p.add_argument("--metric-cache-dir", required=True, type=Path)
            p.add_argument("--maps-root", type=Path, default=os.environ.get("NUPLAN_MAPS_ROOT"))
        if "two-stage" in name:
            p.add_argument("--mappings-json", required=True, type=Path)
            p.add_argument("--stage1-traffic-mode", choices=("reactive", "non_reactive"), default="reactive",
                           help="Official NAVSIM v2 run_pdm_score.py uses reactive IDM for both Stage 1 and Stage 2")
        if name.startswith("merge"):
            p.add_argument("--bootstrap-repetitions", type=int, default=2000)
            p.add_argument("--seed", type=int, default=20261220)
        if name.startswith("run"):
            p.add_argument("--rounds", type=int, default=3)
            p.add_argument("--capacity", type=int, default=256)
    return parser


def _part(args, kind, i):
    return args.out_dir / f"e9_{kind}_{i:05d}_of_{args.num_shards:05d}.json.gz"


def _save_part(args, kind, rows, meta):
    path = _part(args, kind, args.shard_idx)
    data = gzip.compress(json_bytes(dict(meta, rows=rows)), compresslevel=3, mtime=0)
    atomic_write(path, data)
    atomic_write(path.with_suffix(".receipt.json"), json_bytes(dict(meta, sha256=sha256(data).hexdigest())))


def _read_part(args, kind, meta, subset):
    path = _part(args, kind, meta["shard_idx"])
    receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if receipt.get("sha256") != digest:
        raise ValueError(f"Invalid {kind} shard SHA-256")
    actual = json.loads(gzip.decompress(data))
    rows = actual.pop("rows")
    if (receipt != dict(actual, sha256=digest) or any(actual.get(k) != v for k, v in meta.items())
            or [r["token"] for r in rows] != [r["token"] for r in subset]):
        raise ValueError(f"Inconsistent {kind} shard provenance or coverage")
    return rows, actual, digest


def _policy(args, roots):
    return runner.load_frozen_policy(
        args.policy_json, args.navtrain_roots_json, features_dir=args.features_dir,
        labels_npz=args.shortlist_labels_npz, expected_sha256=args.policy_sha256,
        features_sha256=args.features_sha256, excluded_tokens=[r["token"] for r in roots])


def _infer(args, roots, subset, meta):
    policy = _policy(args, roots)
    tokens = [r["token"] for r in subset]
    cache = dict(cache_io.load_wote(args.cache_dir, roots, tokens))

    def predict(token):
        return dict(token=token, decisions=runner.infer_root(cache[token], policy))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(predict, tokens))
    source = args.cache_dir / "infer_manifest.json"
    _save_part(args, "infer", rows, dict(meta, policy=policy.provenance,
               policy_sha256=policy.policy_sha256, cache_dir=str(args.cache_dir.resolve()),
               wote_manifest_sha256=file_sha256(source) if source.exists() else None))


def _score_identity(args, base, subset, frames):
    inferred, meta, digest = _read_part(args, "infer", base, subset)
    if "two-stage" in args.command:
        meta["mappings_sha256"] = file_sha256(args.mappings_json)
        orig_policy = ("NavsimIDMTrafficAgents" if getattr(args, "stage1_traffic_mode", "reactive") == "reactive"
                       else "LogReplay")
    else:
        orig_policy = "LogReplay"
    meta.update(infer_sha256=digest, human_penalty_filter=True, ORIGINAL=orig_policy,
                SYNTHETIC="NavsimIDMTrafficAgents" if frames else None)
    return inferred, meta


def _score(args, kind, meta, subset, frames):
    inferred, meta = _score_identity(args, meta, subset, frames)
    two = "two-stage" in args.command
    s1_mode = getattr(args, "stage1_traffic_mode", "reactive") if two else "non_reactive"
    jobs = [(root, {a: row["decisions"][a]["trajectory"] for a in runner.ARMS},
             frames.get(root["token"], "ORIGINAL"), args.metric_cache_dir, args.maps_root,
             ("reactive" if frames.get(root["token"], "ORIGINAL") == "SYNTHETIC" else s1_mode))
            for root, row in zip(subset, inferred)]
    rows = shards._jobs(runner.score_root, jobs, args.workers)
    _save_part(args, kind, rows, dict(meta, metric_cache_dir=str(args.metric_cache_dir.resolve()),
                                      maps_root=str(args.maps_root) if args.maps_root else None))


def _write_report(args, name, summary, lines):
    data = json_bytes(summary)
    report = ("\n".join(lines) + "\n").encode()
    atomic_write(args.out_dir / f"{name}_summary.json", data)
    atomic_write(args.out_dir / f"{name}_report.md", report)
    receipt = dict(summary["manifest"], summary_sha256=sha256(data).hexdigest(),
                   report_sha256=sha256(report).hexdigest())
    atomic_write(args.out_dir / f"{name}_receipt.json", json_bytes(receipt))


def _merge(args, kind, base, roots, frames, mappings):
    def load(i):
        subset = roots[i::args.num_shards]
        inferred, meta = _score_identity(args, dict(base, shard_idx=i), subset, frames)
        rows, check, digest = _read_part(args, kind, meta, subset)
        return inferred, rows, check, digest

    decisions, results = [None]*len(roots), [None]*len(roots)
    manifest, hashes, ridge_hashes = None, [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (inferred, rows, check, digest) in enumerate(pool.map(load, range(args.num_shards))):
            hashes.append(dict(score_sha256=digest, infer_sha256=check.pop("infer_sha256")))
            check.pop("shard_idx")
            pol = check.get("policy")
            if isinstance(pol, dict) and "ridge_sha256" in pol:
                ridge_hashes.append(pol["ridge_sha256"])
                if pol.get("selected_verified"):
                    check = dict(check, policy={k: v for k, v in pol.items() if k != "ridge_sha256"})
            if manifest is not None and manifest != check:
                raise ValueError("Mixed E9 score or policy receipts")
            manifest = check
            decisions[i::args.num_shards] = [row["decisions"] for row in inferred]
            results[i::args.num_shards] = rows
    if ridge_hashes and isinstance(manifest.get("policy"), dict) and "ridge_sha256" not in manifest["policy"]:
        manifest["policy"] = dict(manifest["policy"], ridge_sha256_unique=sorted({json.dumps(r, sort_keys=True) for r in ridge_hashes}))
    summary = runner.summarize(roots, decisions, results, mappings, args.bootstrap_repetitions, args.seed)
    summary.update(manifest=dict(manifest, shards=hashes), policy_sha256=manifest["policy_sha256"])
    lines = [f"# Fast Gate 4 E9 Track A on {base['dataset']}", "",
             f"Frozen A1 policy `{summary['policy_sha256']}`", "",
             f"NAVSIM `{manifest['navsim_commit']}` and WoTE `{manifest['wote_commit']}`", "",
             f"Paired units {summary['n_units']} across {summary['n_clusters']} trips.",
             f"Invalid tokens {len(summary['invalid_tokens'])}.",
             f"Interaction {summary['I_VH']:.6f}. Gain over {summary['strongest_comparator']} "
             f"{summary['incremental_gain']:.6f}.", "",
             "| Arm | J | NC | DAC | EP | TTC | Comfort | P95 ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in runner.ARMS:
        m = summary["metrics"][arm]
        vals = [m[k] for k in ("score", "NC", "DAC", "EP", "TTC", "comfort")]
        vals.append(summary["latency_ms"][arm]["P95"])
        lines.append(f"| {arm} | " + " | ".join(f"{v:.6f}" for v in vals) + " |")
    lines.extend(["", "## Paired gains against A", "",
                  f"95% intervals use parent trips and {args.bootstrap_repetitions} paired bootstrap draws. "
                  "A single trip has no interval.", "",
                  "| Arm | Mean gain | Cluster interval | Bootstrap interval |", "|---|---:|---|---|"])

    def interval(bounds):
        return "unavailable" if bounds is None else f"[{bounds[0]:.6f}, {bounds[1]:.6f}]"

    for arm, row in summary["paired_vs_A"].items():
        lines.append(f"| {arm} | {row['mean']:.6f} | {interval(row['cluster_ci95'])} | "
                     f"{interval(row['bootstrap_ci95'])} |")
    ci = summary["bootstrap_ci95"]
    lines.extend(["", f"Interaction interval {interval(ci['I_VH'])}. "
                  f"Incremental gain interval {interval(ci['incremental_gain'])}."])
    if mappings:
        lines.extend(["", f"ORIGINAL uses {manifest['ORIGINAL']}. SYNTHETIC uses {manifest['SYNTHETIC']}.", "",
                      "| Arm | J fixed | Weight delta | Mean effective branches | Fallback rate | Invalid | Sign flips |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for arm, d in summary["two_stage"].items():
            lines.append(f"| {arm} | {d['J_fixed']:.6f} | {d['Delta_weight']:.6f} | "
                         f"{d['N_eff_branch']['mean']:.4f} | {d['uniform_fallback_rate']:.4f} | "
                         f"{d['invalid_mapping_count']} | {d['sign_disagreement_count']} |")
    retention = summary["retention"]
    hard, nominal = retention["L1"], retention["L2"]
    lines.extend(["", "## D retention against A", "",
                  f"- L1 hard-set mean gain on {hard['n']} units was {hard['mean_gain']}."
                  if hard["n"] else "- L1 had no designated hard units.",
                  f"- L2 observed {nominal['k']} harms in {nominal['n']} nominal units. "
                  f"The one-sided 95% population upper bound is {nominal['population_ucb95']:.6f}."
                  if nominal["n"] else "- L2 had no designated nominal units.",
                  f"- L3 recorded {retention['L3']['new_at_fault_collisions']} new at-fault collisions.",
                  f"- L4 measured a maximum of {retention['L4']['max_ms']:.6f} ms against a strict 5 ms limit.",
                  f"- L5 found {retention['L5']['mismatches']} mismatches on repeated inference."])
    _write_report(args, "fast_gate4_e9_" + kind, summary, lines)


def _stream(args, roots, meta):
    runner.validate_navtrain(roots, runner.STREAM)
    policy = _policy(args, roots)
    result = runner.run_track_b(roots, policy, args.cache_dir, args.metric_cache_dir,
                                rounds=args.rounds, capacity=args.capacity, workers=args.workers,
                                shard_idx=args.shard_idx, num_shards=args.num_shards)
    result["manifest"] = dict(meta, policy=policy.provenance, policy_sha256=policy.policy_sha256,
                              cache_dir=str(args.cache_dir.resolve()),
                              metric_cache_dir=str(args.metric_cache_dir.resolve()))
    lines = ["# Fast Gate 4 E9 Track B", "", "Sequential navtrain batches only. "
             "Native PAR has separate trajectory authority. No Track A ranking.", "",
             result["feedback"], "", f"Capacity {args.capacity} per arm.", ""]
    for name, arm in result["arms"].items():
        lines.extend([f"## {name} ({arm['authority']})", ""])
        for r in arm["rounds"]:
            lines.append(f"- Round {r['round']} scored {r['J']:.6f} on {r['n']} roots with "
                         f"{r['feedback_calls']} feedback calls and {r['memory_after']} retained examples.")
        lines.append("")
    suffix = f"_{args.shard_idx:05d}_of_{args.num_shards:05d}" if args.num_shards > 1 else ""
    _write_report(args, "fast_gate4_e9_track_b" + suffix, result, lines)


def main(argv=None):
    args = _parser().parse_args(argv)
    if not 0 <= args.shard_idx < args.num_shards or args.workers < 1:
        raise ValueError("Invalid shard or worker count")
    if getattr(args, "maps_root", None):
        args.maps_root = args.maps_root.resolve()
        os.environ["NUPLAN_MAPS_ROOT"] = str(args.maps_root)
    for key in ("metric_cache_dir", "cache_dir"):
        source = getattr(args, key, None)
        if source and args.out_dir.resolve().is_relative_to(source.resolve()):
            raise PermissionError("Keep reports outside read-only caches")
    roots = runner.read_roots(args.roots_json)
    subset = shards._partition(roots, args.shard_idx, args.num_shards)
    versions = pins(args.navsim_checkout, args.wote_checkout)
    meta = dict(versions, roots_sha256=file_sha256(args.roots_json), num_shards=args.num_shards)
    if args.command.startswith("run"):
        return _stream(args, roots, dict(meta, shard_idx=args.shard_idx))
    dataset = roots[0]["split"]
    if (dataset not in ("navtest", "navhard_two_stage")
            or any(r["split"] != dataset or r.get("dataset", dataset) != dataset for r in roots)):
        raise ValueError("Expected a single Track A split")
    meta["dataset"] = dataset
    if args.command == "infer-policy-shard":
        return _infer(args, roots, subset, dict(meta, shard_idx=args.shard_idx))
    two = "two-stage" in args.command
    if two != (dataset == "navhard_two_stage"):
        raise ValueError("Wrong terminal scoring protocol for this split")
    kind = "two_stage" if two else "one_stage"
    mappings, frames = runner.read_mappings(args.mappings_json, roots) if two else (None, {})
    if args.command.startswith("merge"):
        return _merge(args, kind, meta, roots, frames, mappings)
    return _score(args, kind, dict(meta, shard_idx=args.shard_idx), subset, frames)


if __name__ == "__main__":
    main()
