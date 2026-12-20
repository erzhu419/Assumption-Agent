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
from .cache_io import eval_split_name, load_replay, load_roots, load_wote, read_metric_cache
from .continuation import evaluate_continuation
from .features import (
    WOTE, build_candidate_bank, deployable_shortlist, extract_deployable_wote_features,
    extract_gt_predecision_features,
)


SELECTED = "e8_selected_trajectories.npz"
REPLAY = "e8_replay_and_policies.json"
FEATURES = "e8_features.npz"
ADDITIONS = "e8_a2_replay.npz"
SHORTLIST_LABELS = "e8_shortlist_labels.npz"
_LABEL_COLUMNS = ("shortlist_indices", "replay_scores", "idm_scores", "b0_collision",
                  "b1_collision", "b0_q", "b1_q")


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


def _read_features(directory, roots, keys=None):
    manifest = (directory / "e8_features.json").read_bytes()
    meta = json.loads(manifest)
    if (any(meta.get(k) != v for k, v in _metadata(roots, roots).items())
            or meta["features_sha256"] != _file_digest(directory / FEATURES)):
        raise ValueError("Features and frozen roots differ")
    with np.load(directory / FEATURES, allow_pickle=False) as archive:
        if archive["tokens"].tolist() != _tokens(roots):
            raise ValueError("Merged feature order differs from roots")
        data = {key: archive[key] for key in (archive.files if keys is None else keys)}
    return data, dict(meta, features_json_sha256=sha256(manifest).hexdigest())


def _label_pool(roots, dev_only):
    held = eval_split_name(roots)
    return [r for r in roots if not dev_only or r["split"] != held]


def _score_shortlist(job):
    root, raw, regime, size, directory, maps = job
    poses, parents, _ = build_candidate_bank(**raw, regime=regime)
    indices = deployable_shortlist(raw["final_rewards"][parents], raw["sim_rewards"][parents], k=size)
    trajectories = {f"c{j}": poses[idx] for j, idx in enumerate(indices)}
    cache = read_metric_cache(directory, root)
    # The continuation controller requires the native reference. c0 is always A.
    forks = evaluate_continuation(cache, dict(A=trajectories["c0"], **trajectories))
    scores = rif_eval.evaluate_replay_idm(cache, trajectories, maps)
    result = dict(shortlist_indices=indices, poses_sha256=sha256(poses[256:].tobytes()).hexdigest(),
                  replay_scores=[scores[t]["R"][0] for t in trajectories],
                  idm_scores=[scores[t]["I"][0] for t in trajectories])
    for prefix, mode in (("b0", "B0-Intent"), ("b1", "B1")):
        result[prefix+"_collision"] = [forks[t][mode]["collision"] for t in trajectories]
        result[prefix+"_q"] = [forks[t][mode]["Q"] for t in trajectories]
    return result


def _shortlist_canary(args, roots, data, positions, results):
    """Check native anchors against Gate 1 or a fresh independent replay call."""
    dev = _label_pool(roots, True)
    replay = None
    if args.replay_npz is not None:
        # A dev-only replay archive can be used without opening a lockbox archive.
        with np.load(args.replay_npz, allow_pickle=False) as archive:
            rows = dev if len(archive["tokens"]) == len(dev) else roots
        replay = dict(zip(_tokens(rows), load_replay(args.replay_npz, rows)))
    # A small shard can contain fewer than five dev roots. Fill from other
    # strides with replay-only probes, without adding them to this shard.
    sample = sorted(dev, key=lambda r: r["token"] not in results)[:5]
    errors = []
    for root in sample:
        token = root["token"]
        i = positions[token]
        ids = deployable_shortlist(data["final_rewards"][i], data["sim_rewards"][i], k=args.shortlist_k)

        def single():
            cache = read_metric_cache(args.metric_cache_dir, root)
            values = rif_eval.evaluate_replay(cache, dict(enumerate(data["all_trajectory"][i, ids])))
            return np.array([values[j][0] for j in range(len(ids))])

        observed = results[token]["replay_scores"][:len(ids)] if token in results else single()
        reference = replay[token][ids] if replay is not None else single()
        errors.append(np.max(np.abs(observed - reference)))
    error = float(np.max(errors))
    return dict(parity_ok=error <= 1e-6, parity_n=len(sample), max_parity_diff=error,
                parity_source="batch" if replay is not None else "repeat_single")


def score_shortlist_shard(args):
    roots = load_roots(args.roots_json)
    pool = _label_pool(roots, args.dev_only)
    k, m = args.shard_idx, args.num_shards
    rows = _partition(pool, k, m)
    directory = args.features_dir or args.out_dir
    data, meta = _read_features(directory, roots, WOTE)
    positions = {r["token"]: i for i, r in enumerate(roots)}
    regime = "A1" if meta["regime"] == "A1" else "A2"
    jobs = ((r, {key: data[key][positions[r["token"]]] for key in WOTE}, regime,
             args.shortlist_k, args.metric_cache_dir, args.maps_root) for r in rows)
    results = _jobs(_score_shortlist, jobs, args.workers)
    counts = [len(item["shortlist_indices"]) for item in results]
    arrays = dict(tokens=_tokens(rows), counts=counts,
                  poses_sha256=[item["poses_sha256"] for item in results])
    width = max(counts)
    for key in _LABEL_COLUMNS:
        arrays[key] = np.stack([np.pad(item[key], (0, width-n), constant_values=-1)
                                for item, n in zip(results, counts)])
    parity = {}
    if k == 0:
        parity = _shortlist_canary(args, roots, data, positions, dict(zip(_tokens(rows), results)))
    _save_part(args.out_dir, "shortlist", k, m, arrays, pool, shortlist_k=args.shortlist_k,
               dev_only=args.dev_only, features_dir=str(directory.resolve()),
               features_json_sha256=meta["features_json_sha256"], **parity)
    if k == 0 and not parity["parity_ok"]:
        raise ValueError(f"Shortlist replay parity failed: {parity['max_parity_diff']}")


def _check_shortlist(data, size):
    counts = data["counts"]
    ids = data["shortlist_indices"]
    if (type(size) is not int or size <= 0 or ids.ndim != 2 or ids.dtype != np.int64
            or len(ids) != len(data["tokens"]) or counts.shape != (len(ids),)
            or counts.dtype.kind not in "iu" or data["poses_sha256"].shape != counts.shape
            or np.any(counts < min(size, 256)) or np.any(counts > ids.shape[1])):
        raise ValueError("Invalid shortlist dimensions or counts")
    active = np.arange(ids.shape[1]) < counts[:, None]
    if np.any(ids[~active] != -1) or np.any(ids[active] < 0):
        raise ValueError("Invalid shortlist padding")
    base = min(size, 256)
    for row, n in zip(ids, counts):
        if (len(np.unique(row[:base])) != base or np.any(row[:base] >= 256)
                or not np.array_equal(row[base:n], np.arange(256, 256 + n - base))):
            raise ValueError("Invalid shortlist anchor or expansion indices")
    for key in _LABEL_COLUMNS[1:]:
        values = data[key]
        if values.shape != ids.shape or not np.isfinite(values[active]).all():
            raise ValueError(f"Invalid shortlist label {key}")
        if key.endswith("collision") and not np.isin(values[active], (0, 1)).all():
            raise ValueError("Expected binary collision flags")


def _check_shortlist_parity(receipt, roots):
    if (receipt.get("parity_ok") is not True or not 0. <= receipt.get("max_parity_diff", -1.) <= 1e-6
            or receipt.get("parity_n") != min(5, len(_label_pool(roots, True)))
            or receipt.get("parity_source") not in ("batch", "repeat_single")):
        raise ValueError("Missing or failed shortlist replay parity canary")


def merge_shortlist_labels(args):
    roots = load_roots(args.roots_json)
    pool = _label_pool(roots, args.dev_only)
    directory, m = args.out_dir, args.num_shards
    parts, receipts = zip(*(_read_part(directory, "shortlist", k, m, pool) for k in range(m)))
    first = receipts[0]
    size = first["shortlist_k"]
    _, meta = _read_features(Path(first["features_dir"]), roots, ())
    bindings = dict(shortlist_k=size, dev_only=args.dev_only,
                    features_json_sha256=meta["features_json_sha256"])
    if any(r.get(key) != v for r in receipts for key, v in bindings.items()):
        raise ValueError("Mixed or stale shortlist shard receipts")
    _check_shortlist_parity(first, roots)
    width = max(p["shortlist_indices"].shape[1] for p in parts)
    for part in parts:
        _check_shortlist(part, size)
        for key in _LABEL_COLUMNS:
            padding = width - part[key].shape[1]
            part[key] = np.pad(part[key], ((0, 0), (0, padding)), constant_values=-1)
    path = directory / SHORTLIST_LABELS
    _npz(path, _combine(parts, pool))
    parity = {k: first[k] for k in ("parity_ok", "parity_n", "max_parity_diff", "parity_source")}
    _write(path.with_suffix(".json"), dict(**_metadata(roots, pool), **bindings, **parity,
                                           num_shards=m, sha256=_file_digest(path)))


def _read_shortlist_labels(path, roots, features_dir, shortlist_k):
    meta = json.loads(path.with_suffix(".json").read_text())
    _check_shortlist_parity(meta, roots)
    pool = _label_pool(roots, meta["dev_only"])
    size = meta["shortlist_k"]
    expected = dict(**_metadata(roots, pool), sha256=_file_digest(path),
                    features_json_sha256=_file_digest(features_dir / "e8_features.json"))
    if shortlist_k not in (0, size) or any(meta.get(key) != v for key, v in expected.items()):
        raise ValueError("Shortlist labels, features, roots, width or checksum mismatch")
    data = _load(path)
    if data["tokens"].tolist() != _tokens(pool):
        raise ValueError("Shortlist label order differs from roots")
    if not meta["dev_only"]:
        split = eval_split_name(roots)
        dev = [i for i, row in enumerate(pool) if row["split"] != split]
        data = {key: values[dev] for key, values in data.items()}
    _check_shortlist(data, size)
    return data, size


def fit_and_eval_replay(args):
    from .bridge_e8 import ARMS, TIMES, fit_and_evaluate

    roots = load_roots(args.roots_json)
    split = eval_split_name(roots)
    held = [r for r in roots if r["split"] == split]
    directory = args.features_dir or args.out_dir
    data, meta = _read_features(directory, roots, (*WOTE, "gt", "gt_keys"))
    replay = load_replay(args.replay_npz, roots) if args.replay_npz else None
    labels, size = None, args.shortlist_k
    if args.shortlist_labels_npz:
        labels, size = _read_shortlist_labels(args.shortlist_labels_npz, roots, directory, size)
    regime = args.action_regime or meta["regime"]
    regimes = ["A1", "A2"] if regime == "both" else [regime]
    extra = None
    if "A2" in regimes and replay is not None:
        if not meta.get("a2_sha256") or meta["a2_sha256"] != _file_digest(directory / ADDITIONS):
            raise ValueError("Run score-a2-shard and merge-features --action-regime both for A2")
        extra = _load(directory / ADDITIONS)
        if extra["tokens"].tolist() != _tokens(roots):
            raise ValueError("A2 label order differs from features")
    summaries, results = {}, []
    for name in regimes:
        summary, result = fit_and_evaluate(roots, data, replay, name, args.seed, extra,
                                           shortlist_k=size, shortlist_labels=labels)
        summaries[name] = summary
        results.append(result)
    metadata = _metadata(roots, held)
    arrays = {k: np.stack([r[k] for r in results], axis=1) for k in results[0]}
    arrays["transfer_sha256"] = [_digest(summaries[name]["frozen_transfer_matrix"]) for name in regimes]
    _npz(args.out_dir / SELECTED, dict(**arrays, tokens=_tokens(held), regimes=regimes, arms=ARMS,
                                       timing_keys=TIMES, **metadata))
    _write(args.out_dir / REPLAY, dict(**metadata, regimes=summaries, seed=args.seed, eval_split=split,
                                       selected_sha256=_file_digest(args.out_dir / SELECTED),
                                       replay_sha256=_file_digest(args.replay_npz) if replay is not None else None,
                                       shortlist_labels_sha256=(_file_digest(args.shortlist_labels_npz)
                                                                if labels is not None else None)))


def _read_decisions(args):
    roots = load_roots(args.roots_json)
    split = eval_split_name(roots)
    rows = [r for r in roots if r["split"] == split]
    directory = args.policies_dir or args.out_dir
    replay = json.loads((directory / REPLAY).read_text())
    path = directory / SELECTED
    if replay["selected_sha256"] != _file_digest(path):
        raise ValueError("Frozen trajectory checksum mismatch")
    selected = _load(path)
    for k, v in _metadata(roots, rows).items():
        if selected[k].item() != v or replay[k] != v:
            raise ValueError("Root or evaluation token checksum mismatch")
    if selected["tokens"].tolist() != _tokens(rows) or selected["regimes"].tolist() != list(replay["regimes"]):
        raise ValueError("Mismatched policy archive")
    if "transfer_sha256" in selected and selected["transfer_sha256"].tolist() != [
            _digest(policy["frozen_transfer_matrix"]) for policy in replay["regimes"].values()]:
        raise ValueError("Frozen transfer matrix checksum mismatch")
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
    from .bridge_e8 import _score_summary, _score_transfer_matrix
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
        raise ValueError("Evaluation token coverage mismatch")
    weights = [r["weight"] for r in roots]
    arms = selected["arms"].tolist()
    error, checked = 0., 0
    invalid_idm_tokens = []
    for j, name in enumerate(selected["regimes"]):
        policy = replay["regimes"][name]
        design = policy.get("frozen_transfer_matrix")
        valid_idm = [all(r[name]["rif"][arm]["I"][0] is not None and r[name]["rif"][arm]["F"][0] is not None
                         for arm in arms) for r in ordered]
        bad_tokens = [r["token"] for r, ok in zip(ordered, valid_idm) if not ok]
        if bad_tokens and not invalid_idm_tokens:
            invalid_idm_tokens = bad_tokens
        for mode, key in (("R", "replay"), ("I", "idm")):
            if mode == "I":
                sub_rows = [r for r, ok in zip(ordered, valid_idm) if ok]
                sub_roots = [rt for rt, ok in zip(roots, valid_idm) if ok]
                sub_weights = [wt for wt, ok in zip(weights, valid_idm) if ok]
                if not sub_rows:
                    raise ValueError("No valid IDM rows")
            else:
                sub_rows, sub_roots, sub_weights = ordered, roots, weights
            scores = np.array([[r[name]["rif"][arm][mode][0] for arm in arms] for r in sub_rows], dtype=float)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite official scores")
            if mode == "R":
                known = selected["replay_scores"][:, j]
                finite = np.isfinite(known)
                if np.isinf(known).any() or (replay.get("replay_sha256") and not finite.all()):
                    raise ValueError("Invalid frozen replay labels")
                if finite.any():
                    checked += int(finite.sum())
                    error = max(error, float(np.abs(scores[finite] - known[finite]).max()))
                    if error > 1e-6:
                        raise ValueError(f"Official replay differs from frozen labels by {error}")
            policy[key] = _score_summary(scores, sub_weights, arms)
            if design is not None:
                matrix = _score_transfer_matrix(design, sub_roots, scores, arms)
                policy["frozen_transfer_matrix" if mode == "R" else "frozen_transfer_matrix_idm"] = matrix
                policy.setdefault("paired_linear_contrast", {})[mode] = matrix["paired_linear_contrast"]
    summary = summarize(replay, ordered, weights)
    summary["invalid_idm_tokens"] = invalid_idm_tokens
    summary["invalid_idm_count"] = len(invalid_idm_tokens)
    summary["valid_idm_count"] = len(ordered) - len(invalid_idm_tokens)
    summary["replay_parity_entries"] = checked
    summary["max_replay_error"] = error if checked else None
    report = render_report(summary)
    _write(args.out_dir / "fast_gate3_e8_summary.json", summary)
    _write(args.out_dir / "fast_gate3_e8_report.md", report)
