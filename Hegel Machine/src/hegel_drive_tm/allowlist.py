"""Exclusive input boundary for the sealed, coordinate-only discovery pack."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data_allowlist"
PACK = DATA / "disc_train_35_geometry_pack.json.gz"
MANIFEST = DATA / "disc_train_35_manifest.json"
MANIFEST_SHA256 = "2fa36e1a30b50fe162c8e37fcb9b9220f00d7501e1e0d3ef002640a7904f98a9"
SCHEMA = "tm_gate0_allowlist_v1"


class FirewallError(ValueError):
    """Input failed the closed discovery-only admission policy."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise FirewallError(reason)


def manifest() -> dict:
    # Pin the manifest itself so a replacement pair cannot authorize new trips.
    _require(not DATA.is_symlink() and not MANIFEST.is_symlink(), "redirected manifest")
    raw = MANIFEST.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA256, "manifest hash mismatch")
    m = json.loads(raw)
    _require(m["schema_version"] == SCHEMA and m["pack_file"] == PACK.name, "schema")
    _require(len(set(m["allowed_parent_trips"])) == len(m["allowed_parent_trips"]) == 35,
             "expected 35 discovery parents")
    return m


def validate(payload: dict, m: dict) -> None:
    """Require complete provenance and unique physical donor observations."""
    _require(payload["allowlist_policy"] == "ONLY_35_DISC_TRAIN_PARENT_TRIPS", "policy")
    for field in ("schema_version", "allowed_parent_trips", "roots_json_sha256", "n_valid_roots"):
        _require(payload[field] == m[field], "provenance mismatch on " + field)
    roots = payload["roots"]
    allowed = set(m["allowed_parent_trips"])
    _require(len(roots) == m["n_valid_roots"], "missing roots")
    _require({r["parent_trip"] for r in roots} == allowed, "unrecognized or missing parent")
    for r in roots:
        _require(r["log_name"].startswith(r["parent_trip"] + "_"), "unrecognized donor log")
    _require(len({r["token"] for r in roots}) == len(roots), "duplicate token")
    _require(len({(r["parent_trip"], r["timepoint"]) for r in roots}) == len(roots),
             "duplicate observation")


def load_roots(path: Path = PACK) -> list:
    # Reject aliases before resolving or opening the supplied path. Read the
    # fixed file once and parse exactly the bytes which passed the seal.
    _require(Path(path).absolute() == PACK, "only the sealed 35-trip pack is permitted")
    m = manifest()
    _require(not PACK.is_symlink(), "redirected pack")
    raw = PACK.read_bytes()
    _require(len(raw) == m["pack_size_bytes"] and
             hashlib.sha256(raw).hexdigest() == m["pack_sha256"], "pack hash mismatch")
    payload = json.loads(gzip.decompress(raw))
    validate(payload, m)
    return payload["roots"]
