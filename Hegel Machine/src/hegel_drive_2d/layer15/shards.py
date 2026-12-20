"""Root-strided jobs and content-bound receipts for Fast Gate 3 E8."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import rif_eval
from .cache_io import load_replay, load_roots, load_wote, read_metric_cache
from .continuation import evaluate_continuation
from .features import (
    WOTE, build_candidate_bank, extract_deployable_wote_features, extract_gt_predecision_features,
)


SELECTED = "e8_selected_trajectories.npz"
REPLAY = "e8_replay_and_policies.json"
FEATURES = "e8_features.npz"
ADDITIONS = "e8_a2_replay.npz"


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(obj):
    return sha256(_json(obj).encode()).hexdigest()


def _file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix="."+path.name, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _write(path, obj):
    with _atomic(path) as stream:
        stream.write((obj if isinstance(obj, str) else _json(obj)+"\n").encode())


def _npz(path, arrays):
    with _atomic(path) as stream:
        np.savez_compressed(stream, **arrays)


def _load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _tokens(rows):
    return [r["token"] for r in rows]


def _metadata(roots, rows):
    return {"roots_sha256": _digest(roots), "tokens_sha256": _digest(_tokens(rows))}


def _jobs(fn, items, workers):
    if workers == 1:
        return list(map(fn, items))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def _partition(rows, k, m):
    if not 0 <= k < m <= len(rows):
        raise ValueError("Expected 0 <= shard-idx < num-shards <= cohort size")
    return rows[k::m]


def _path(directory, kind, k, m):
    return directory / f"{kind}_shards" / f"{k:05d}_of_{m:05d}.npz"


def _save_part(directory, kind, k, m, arrays, roots, **bindings):
    path = _path(directory, kind, k, m)
    _npz(path, arrays)
    _write(path.with_suffix(".json"), dict(
        **_metadata(roots, _partition(roots, k, m)), shard_idx=k, num_shards=m,
        sha256=_file_digest(path), **bindings))


def _read_part(directory, kind, k, m, roots):
    path = _path(directory, kind, k, m)
    if not path.is_file() or not path.with_suffix(".json").is_file():
        raise ValueError(f"Missing {kind} shard {k} of {m}")
    meta = json.loads(path.with_suffix(".json").read_text())
    rows = _partition(roots, k, m)
    expected = dict(**_metadata(roots, rows), shard_idx=k, num_shards=m, sha256=_file_digest(path))
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Invalid {kind} shard receipt or checksum")
    data = _load(path)
    if data["tokens"].tolist() != _tokens(rows):
        raise ValueError(f"Invalid {kind} shard token order")
    return data, meta


def _extract(job):
    root, raw, directory = job
    deploy = extract_deployable_wote_features(**raw)
    gt = extract_gt_predecision_features(read_metric_cache(directory, root))
    return dict(gt=gt, **deploy)


def extract_features_shard(args):
    """Seal prefix features before the optional, independent A2 label job."""
    roots = load_roots(args.roots_json)
    k, m = args.shard_idx, args.num_shards
    rows = _partition(roots, k, m)
    tokens = _tokens(rows)
    cache = dict(load_wote(args.cache_dir, roots, tokens))
    features = _jobs(_extract, ((r, cache[r["token"]], args.metric_cache_dir) for r in rows),
                     args.workers)
    arrays = {"tokens": np.asarray(tokens)}
    for key in WOTE:
        arrays[key] = np.stack([cache[token][key] for token in tokens])
    for key in ("gt", "scene", "candidate"):
        names = sorted(features[0][key])
        arrays[key+"_keys"] = np.asarray(names)
        arrays[key] = np.array([[f[key][name] for name in names] for f in features])
    _save_part(args.out_dir, "features", k, m, arrays, roots, regime=args.action_regime)


def _expanded_scores(job):
    root, raw, directory = job
    poses = build_candidate_bank(**raw, regime="A2")[0][256:]
    cache = read_metric_cache(directory, root)
    labels = rif_eval.evaluate_replay(cache, dict(enumerate(poses)))
    return sha256(poses.tobytes()).hexdigest(), [labels[i][0] for i in range(len(poses))]


def score_a2_shard(args):
    """Only the label worker opens official evaluation fields. No results enter features."""
    roots = load_roots(args.roots_json)
    k, m = args.shard_idx, args.num_shards
    rows = _partition(roots, k, m)
    data, meta = _read_part(args.out_dir, "features", k, m, roots)
    jobs = ((r, {key: data[key][i] for key in WOTE}, args.metric_cache_dir) for i, r in enumerate(rows))
    result = _jobs(_expanded_scores, jobs, args.workers)
    counts = [len(scores) for _, scores in result]
    padded = np.zeros((len(rows), max(counts)))
    for i, (_, scores) in enumerate(result):
        padded[i, :len(scores)] = scores
    arrays = dict(tokens=data["tokens"], scores=padded, counts=counts,
                  poses_sha256=[digest for digest, _ in result])
    _save_part(args.out_dir, "a2", k, m, arrays, roots, features_sha256=meta["sha256"])


def _combine(parts, roots):
    keys = set(parts[0])
    if any(set(p) != keys for p in parts):
        raise ValueError("Shard schemas differ")
    tokens = [t for p in parts for t in p["tokens"].tolist()]
    positions = {t: i for i, t in enumerate(tokens)}
    if len(positions) != len(tokens) or set(tokens) != set(_tokens(roots)):
        raise ValueError("Incomplete or duplicate token coverage")
    order = [positions[t] for t in _tokens(roots)]
    merged = {}
    for key in sorted(keys):
        if key.endswith("_keys"):
            if any(not np.array_equal(p[key], parts[0][key]) for p in parts):
                raise ValueError("Feature names differ between shards")
            merged[key] = parts[0][key]
        else:
            if any(len(p[key]) != len(p["tokens"]) for p in parts):
                raise ValueError("Shard row count mismatch")
            merged[key] = np.concatenate([p[key] for p in parts])[order]
    return merged


def merge_features(args):
    roots = load_roots(args.roots_json)
    directory, m = args.out_dir, args.num_shards
    parts, receipts = zip(*(_read_part(directory, "features", k, m, roots) for k in range(m)))
    regimes = {r["regime"] for r in receipts}
    if len(regimes) != 1:
        raise ValueError("Mixed extraction regimes")
    regime = args.action_regime or regimes.pop()
    meta = dict(**_metadata(roots, roots), regime=regime)
    if regime != "A1":
        extra = []
        for k, receipt in enumerate(receipts):
            data, label_meta = _read_part(directory, "a2", k, m, roots)
            if label_meta["features_sha256"] != receipt["sha256"]:
                raise ValueError("Stale A2 labels")
            extra.append(data)
        width = max(p["scores"].shape[1] for p in extra)
        for p in extra:
            p["scores"] = np.pad(p["scores"], ((0, 0), (0, width-p["scores"].shape[1])))
        _npz(directory / ADDITIONS, _combine(extra, roots))
        meta["a2_sha256"] = _file_digest(directory / ADDITIONS)
    _npz(directory / FEATURES, _combine(parts, roots))
    meta["features_sha256"] = _file_digest(directory / FEATURES)
    _write(directory / "e8_features.json", meta)


def fit_and_eval_replay(args):
    from .bridge_e8 import ARMS, TIMES, fit_and_evaluate

    roots = load_roots(args.roots_json)
    held = [r for r in roots if r["split"] == "train_calibration"]
    directory = args.features_dir or args.out_dir
    meta = json.loads((directory / "e8_features.json").read_text())
    if (any(meta.get(k) != v for k, v in _metadata(roots, roots).items())
            or meta["features_sha256"] != _file_digest(directory / FEATURES)):
        raise ValueError("Features and frozen roots differ")
    data = _load(directory / FEATURES)
    if data["tokens"].tolist() != _tokens(roots):
        raise ValueError("Merged feature order differs from roots")
    replay = load_replay(args.replay_npz, roots)
    regime = args.action_regime or meta["regime"]
    regimes = ["A1", "A2"] if regime == "both" else [regime]
    extra = None
    if "A2" in regimes:
        if not meta.get("a2_sha256") or meta["a2_sha256"] != _file_digest(directory / ADDITIONS):
            raise ValueError("Run score-a2-shard and merge-features --action-regime both for A2")
        extra = _load(directory / ADDITIONS)
        if not np.array_equal(extra["tokens"], data["tokens"]):
            raise ValueError("A2 label order differs from features")
    summaries, results = {}, []
    for name in regimes:
        summary, result = fit_and_evaluate(roots, data, replay, name, args.seed, extra)
        summaries[name] = summary
        results.append(result)
    metadata = _metadata(roots, held)
    arrays = {k: np.stack([r[k] for r in results], axis=1) for k in results[0]}
    _npz(args.out_dir / SELECTED, dict(**arrays, tokens=_tokens(held), regimes=regimes, arms=ARMS,
                                       timing_keys=TIMES, **metadata))
    _write(args.out_dir / REPLAY, dict(**metadata, regimes=summaries, seed=args.seed,
                                       selected_sha256=_file_digest(args.out_dir / SELECTED),
                                       replay_sha256=_file_digest(args.replay_npz)))


def _read_decisions(args):
    roots = load_roots(args.roots_json)
    rows = [r for r in roots if r["split"] == "train_calibration"]
    directory = args.policies_dir or args.out_dir
    replay = json.loads((directory / REPLAY).read_text())
    path = directory / SELECTED
    if replay["selected_sha256"] != _file_digest(path):
        raise ValueError("Frozen trajectory checksum mismatch")
    selected = _load(path)
    for k, v in _metadata(roots, rows).items():
        if selected[k].item() != v or replay[k] != v:
            raise ValueError("Root or calibration token checksum mismatch")
    if selected["tokens"].tolist() != _tokens(rows) or selected["regimes"].tolist() != list(replay["regimes"]):
        raise ValueError("Mismatched policy archive")
    return rows, replay, selected


def _eval(job):
    root, trajectories, regimes, arms, directory, maps = job
    cache = read_metric_cache(directory, root)
    # One WoTE reference and one frozen sequence even when both regimes run.
    def key(name, arm):
        return "A" if arm == "A" else name+"/"+arm

    combined = {key(name, arm): trajectories[i, j]
                for i, name in enumerate(regimes) for j, arm in enumerate(arms)}
    if any(not np.array_equal(combined["A"], bank[arms.index("A")]) for bank in trajectories):
        raise ValueError("A1 and A2 must share the same A0 reference")
    continuation = evaluate_continuation(cache, combined)
    rif = rif_eval.evaluate_rif(cache, combined, maps)
    result = {"token": root["token"]}
    for name in regimes:
        result[name] = {kind: {arm: values[key(name, arm)] for arm in arms}
                        for kind, values in (("rif", rif), ("continuation", continuation))}
    return result


def eval_rif_shard(args):
    rows, replay, selected = _read_decisions(args)
    k, m = args.shard_idx, args.num_shards
    subset = _partition(rows, k, m)
    regimes, arms = selected["regimes"].tolist(), selected["arms"].tolist()
    jobs = ((r, poses, regimes, arms, args.metric_cache_dir, args.maps_root)
            for r, poses in zip(subset, selected["trajectories"][k::m]))
    results = _jobs(_eval, jobs, args.workers)
    _write(_path(args.out_dir, "rif", k, m).with_suffix(".json"),
           dict(shard_idx=k, num_shards=m, tokens_sha256=_digest(_tokens(subset)),
                selected_sha256=replay["selected_sha256"], rows_sha256=_digest(results), rows=results))


def merge_e8(args):
    from .reporting import render_report, summarize

    roots, replay, selected = _read_decisions(args)
    m, by_token = args.num_shards, {}
    for k in range(m):
        path = _path(args.out_dir, "rif", k, m).with_suffix(".json")
        if not path.is_file():
            raise ValueError(f"Missing R/I/F shard {k} of {m}")
        part = json.loads(path.read_text())
        rows = part["rows"]
        tokens = _tokens(_partition(roots, k, m))
        if (part["shard_idx"] != k or part["num_shards"] != m
                or part["selected_sha256"] != replay["selected_sha256"]
                or part["tokens_sha256"] != _digest(tokens) or _tokens(rows) != tokens
                or _digest(rows) != part["rows_sha256"]):
            raise ValueError(f"Invalid R/I/F receipt, tokens or checksum in shard {k}")
        by_token.update((r["token"], r) for r in rows)
    ordered = [by_token[t] for t in _tokens(roots)]
    if len(by_token) != len(roots) or _digest(_tokens(ordered)) != replay["tokens_sha256"]:
        raise ValueError("Calibration token coverage mismatch")
    scores = np.array([[[r[name]["rif"][arm]["R"][0] for arm in selected["arms"]]
                        for name in selected["regimes"]] for r in ordered])
    error = float(np.max(np.abs(scores-selected["replay_scores"])))
    if not np.isfinite(error) or error > 1e-6:
        raise ValueError(f"Official replay differs from frozen labels by {error}")
    summary = summarize(replay, ordered, [r["weight"] for r in roots])
    summary["max_replay_error"] = error
    report = render_report(summary)
    _write(args.out_dir / "fast_gate3_e8_summary.json", summary)
    _write(args.out_dir / "fast_gate3_e8_report.md", report)
