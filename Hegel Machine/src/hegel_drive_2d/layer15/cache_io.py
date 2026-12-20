"""Read Fast Gate 1 split metadata, inference batches, scores and trusted NAVSIM caches."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import pickle
import re

import numpy as np


_SHAPES = {
    "all_trajectory": (256, 8, 3), "top1_index": (), "final_rewards": (256,),
    "im_rewards": (256,), "sim_rewards": (256, 5), "ego_status": (8,),
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value):
    # Match Fast Gate 1's serialization exactly, including whitespace.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def eval_split_name(roots):
    """Resolve the held-out role without relying on the order of the sample."""
    return "train_lockbox" if any(r["split"] == "train_lockbox" for r in roots) else "train_calibration"


def validate_splits(roots):
    """Require one complete split design and one role per parent trip."""
    owners = {}
    for row in roots:
        parent, split = row["parent_trip"], row["split"]
        if owners.setdefault(parent, split) != split:
            raise ValueError(f"Overlapping parent trip across splits: {parent}")
    if set(owners.values()) not in ({"train_discovery", "train_calibration"},
                                    {"train_discovery", "train_bridge", "train_lockbox"}):
        raise ValueError("Expected discovery and calibration or discovery, bridge and lockbox splits")


def _check_sampling(path, metadata, rows):
    manifest = path.with_name("navtrain_split_manifest.json")
    if manifest.is_file():
        data = manifest.read_bytes()
        if "manifest_sha256" in metadata and hashlib.sha256(data).hexdigest() != metadata["manifest_sha256"]:
            raise ValueError("Frozen split manifest checksum mismatch")
        splits = json.loads(data)["splits"]
        owners = {r["parent_trip"]: r["split"] for r in rows}
        for split in {row["split"] for row in rows}:
            if split not in splits:
                raise ValueError(f"Missing frozen split {split}")
            part = splits[split]
            for parent in part.get("parent_trips", ()):
                if owners.setdefault(parent, split) != split:
                    raise ValueError(f"Overlapping parent trip in frozen manifest: {parent}")
            for key, field in (("token", "tokens"), ("log_name", "log_names"), ("parent_trip", "parent_trips")):
                if field in part:
                    allowed = set(part[field])
                    if any(row[key] not in allowed for row in rows if row["split"] == split):
                        raise ValueError(f"Unexpected {key} outside the frozen {split} split")

    counts = Counter((row.get("source_split", row["split"]), row["stratum"]) for row in rows)
    groups = {(split, label): group for split, part in metadata.get("counts", {}).items()
              for label, group in part["strata"].items()}
    for key, group in groups.items():
        if group["n_h"] != counts[key]:
            raise ValueError(f"Incomplete sampling stratum {key}")
    for row in rows:
        key = row.get("source_split", row["split"]), row["stratum"]
        if "n_h" in row or "N_h" in row:
            if row.get("n_h") != counts[key] or row.get("N_h", 0) / counts[key] != row["weight"]:
                raise ValueError(f"Invalid inverse inclusion weight or count for {key}")
        if "counts" in metadata:
            if key not in groups or any(groups[key][k] != row.get(k) for k in ("N_h", "weight")):
                raise ValueError(f"Sampling metadata mismatch for {key}")


def load_roots(path):
    """Keep the sampled order for striding and reject logs or trips shared by splits."""
    path = Path(path)
    payload = _read_json(path)
    metadata = payload if isinstance(payload, dict) and "roots" in payload else {}
    rows = metadata.get("roots", payload)
    if isinstance(rows, dict):
        if any(row.get("token", token) != token for token, row in rows.items()):
            raise ValueError("Root key and token differ")
        rows = [dict(row, token=token) for token, row in rows.items()]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of roots")
    tokens, logs = set(), {}
    for row in rows:
        for key in ("token", "stratum", "split", "log_name", "parent_trip"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Missing or invalid root field {key}")
        token, log, parent = row["token"], row["log_name"], row["parent_trip"]
        if token in tokens or any(Path(s).name != s or s == ".." or "\\" in s for s in (token, log)):
            raise ValueError(f"Duplicate token or invalid cache path for {token}")
        tokens.add(token)
        match = re.fullmatch(r"(\d{4}(?:\.\d{2}){5}_veh-\d+)(?:_[^/\\]+)?", log)
        if (match and match.group(1) != parent) or ("_veh-" in log and not match):
            raise ValueError(f"Unexpected NAVSIM parent trip for {log}")
        if logs.setdefault(log, parent) != parent:
            raise ValueError(f"Inconsistent log or parent trip assignment for {log}")
        weight = row.get("weight")
        if type(weight) not in (int, float) or not np.isfinite(weight) or weight < 1:
            raise ValueError(f"Invalid sampling weight for {token}")
    validate_splits(rows)
    _check_sampling(path, metadata, rows)
    return rows


def _tokens(archive):
    values = archive["tokens"]
    if values.ndim != 1 or values.dtype.kind not in "SU":
        raise ValueError("Expected a vector of string tokens")
    return values.astype(str).tolist()


def _parts(directory, roots):
    """Index all tokens from receipts. Without receipts, read only each NPZ token member."""
    manifest_path = directory / "infer_manifest.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else None
    signature = None
    if manifest is not None:
        if (manifest["n_roots"] != len(roots)
                or manifest["roots_sha256"] != _digest(sorted(roots, key=lambda row: row["token"]))
                or manifest["shapes"] != {k: list(v) for k, v in _SHAPES.items()}
                or manifest["sim_rewards"] != ["S_NC", "S_DAC", "S_EP", "S_TTC", "S_COMFORT"]
                or manifest["im_rewards"] != "softmax"):
            raise ValueError("WoTE inputs or model output schema changed")
        signature = _digest(manifest)
        receipts = [directory / name for name in manifest["shards"]]
    else:
        receipts = sorted(directory.glob("shard_*/receipt.json"))
        if not receipts:
            for path in sorted(directory.glob("shard_*/batch_*.npz")):
                with np.load(path, allow_pickle=False) as archive:
                    yield path, _tokens(archive), None, None, None
            return

    by_token = {row["token"]: row for row in roots}
    original_order = [None] * len(roots)
    for index, path in enumerate(receipts):
        receipt = _read_json(path)
        if signature is None:
            signature = receipt["signature"]
        tokens = [token for part in receipt["parts"] for token in part["tokens"]]
        if (receipt["shard_index"] != index or receipt["signature"] != signature
                or receipt["n_tokens"] != len(tokens) or receipt["n_parity"] != min(10, len(tokens))
                or not 0 <= receipt["max_parity_diff"] <= 1e-5
                or receipt["roots_sha256"] != _digest([by_token.get(t) for t in tokens])):
            raise ValueError(f"Incompatible WoTE shard receipt {path}")
        if manifest is not None:
            original_order[index::len(receipts)] = tokens
        checked = 0
        for part in receipt["parts"]:
            checks = min(len(part["tokens"]), 10 - checked)
            yield path.parent / part["file"], part["tokens"], part["sha256"], signature, checks
            checked += checks
    if manifest is not None and _digest(original_order) != manifest["order_sha256"]:
        raise ValueError("WoTE inference token order checksum mismatch")


def _read_batch(path, tokens, checksum, signature, checks):
    if checksum is not None and hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"WoTE checkpoint checksum mismatch in {path}")
    with np.load(path, allow_pickle=False) as archive:
        if _tokens(archive) != tokens:
            raise ValueError(f"WoTE token order mismatch in {path}")
        if signature is not None and (archive["signature"].item() != signature
                                      or archive["n_parity"].item() != checks):
            raise ValueError(f"Incompatible WoTE checkpoint {path}")
        if signature is not None or "max_parity_diff" in archive:
            if not 0 <= archive["max_parity_diff"].item() <= 1e-5:
                raise ValueError(f"Failed WoTE parity check in {path}")
        batch = {key: archive[key] for key in _SHAPES}
    for key, shape in _SHAPES.items():
        array = batch[key]
        dtype = np.int64 if key == "top1_index" else np.float32
        if (array.shape != (len(tokens),) + shape or array.dtype != dtype
                or not np.isfinite(array).all()):
            raise ValueError(f"Invalid WoTE {key} in {path}")
    if not np.array_equal(batch.pop("top1_index"), batch["final_rewards"].argmax(axis=1)):
        raise ValueError(f"WoTE top-1 mismatch in {path}")
    return batch


def load_wote(cache_dir, roots, tokens):
    """Validate full token coverage but decompress features only for batches on this shard."""
    wanted = set(tokens)
    parts = list(_parts(Path(cache_dir), roots))
    expected = {row["token"] for row in roots}
    actual = [token for _, batch, *_ in parts for token in batch]
    if set(actual) != expected or len(actual) != len(expected) or not wanted <= expected:
        raise ValueError("Missing, duplicate or unexpected WoTE tokens")
    for part in parts:
        if wanted.isdisjoint(part[1]):
            continue
        batch = _read_batch(*part)
        for i, token in enumerate(part[1]):
            if token in wanted:
                yield token, {key: array[i] for key, array in batch.items()}


def load_replay(path, roots):
    """Align Fast Gate 1's scalar-only replay archive to the frozen root order."""
    with np.load(path, allow_pickle=False) as archive:
        tokens = _tokens(archive)
        scores = archive["pdm_score"]
    indices = {token: i for i, token in enumerate(tokens)}
    order = [row["token"] for row in roots]
    if len(tokens) != len(indices) or set(indices) != set(order):
        raise ValueError("Missing, duplicate or unexpected replay tokens")
    if scores.shape != (len(tokens), 256) or not np.isfinite(scores).all():
        raise ValueError("Expected 256 finite replay scores per root")
    return scores[[indices[token] for token in order]]


def read_metric_cache(metric_cache_dir, root):
    """Deserialize a trusted local cache without inspecting any of its fields."""
    path = Path(metric_cache_dir) / root["log_name"] / "unknown" / root["token"] / "metric_cache.pkl.gz"
    with path.open("rb") as stream:
        opener = gzip.open if stream.read(2) == b"\x1f\x8b" else lzma.open
    with opener(path, "rb") as stream:
        return pickle.load(stream)
