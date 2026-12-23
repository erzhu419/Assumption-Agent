"""Turn 18 public JSON metadata diagnostics. No source admission or census.

Turn 18 permits offline qualification with invented inputs only. A complete
pass is diagnostic. An unresolved repository identity seals the observed
prefix and leaves the rest of the roster unvisited.

The private roster and the two authorizations use canonical JSON. To prepare a
pass offline, sign the human scope returned by authorization_scope(), including
the review digest and validity interval. The operator signs start_commitment().
An independent witness must acknowledge that exact signed start, once, before
access. Signatures are lowercase Ed25519 hex over the canonical object without
signature_hex. The detached inventory signature covers the exact file bytes.

The trust anchors supplied by the reviewer must be checked independently of the
files. External custody, the review basis and the witness's single-use register
cannot be established by a local receipt. Preserve the original roster for
independent replay without publishing any raw repository IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from math import ceil
from pathlib import Path
from uuid import UUID

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


SCHEMA_VERSION = "hegel_dual.arena_a1.json_metadata_custodian.v3"
TURN17_RULING_SHA256 = "e05b7705f6e0d352da79542d74217ad282b25c2a6f8baa06ca31718361e65d55"
TURN18_RULING_SHA256 = "0557dacc39d28d0e2d04ba3596957408b7acd9c0da0cf4e7d102de80f3b9b3c3"
ARCHIVED_ORIGINAL_NOMINEE_SLUGS = frozenset({
    "PX4/PX4-Autopilot", "commaai/openpilot", "ros-navigation/navigation2", "JMRI/JMRI",
    "LinuxCNC/linuxcnc", "esphome/esphome", "foxBMS/foxbms-2", "EVerest/EVerest",
})
ARCHIVED_ORIGINAL_NOMINEE_IDS = frozenset({
    "PX4_AUTOPILOT", "OPENPILOT", "NAVIGATION2", "JMRI",
    "LINUXCNC", "ESPHOME", "FOXBMS_2", "EVEREST",
})
UNRESOLVED_ITEMS = (
    "COMPLETE_AUTHORSHIP", "COMPLETE_ANCESTRY_DAG", "NATIVE_PROPERTY_SEMANTICS",
    "PER_ASSET_LEGAL_GRANTS", "SIGNED_STRUCTURED_HUMAN_REVIEW",
)
_ISOLATION = {
    "transport_separate_from_projection": True,
    "discarded_fields_never_deserialized": True,
    "free_text_classification_enabled": False,
}
_MAX_BYTES = 512 * 1024
_MAX_ID = 2**63 - 1
_MIN_INTERVAL = Fraction(1, 2)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MAX_BRANCH_BYTES = 255
_VISIBILITIES = ("public", "private", "internal")
_AMBIGUOUS = "PROJECTION_AMBIGUOUS"
_HOLD = "HOLD_INCOMPLETE_OR_AMBIGUOUS_METADATA"
_BLOCK = "BLOCKED_FORK_OR_RESTRICTED_SPDX"
_REVIEW = "JSON_METADATA_OBSERVED_HUMAN_REVIEW_REQUIRED"
_QUARANTINE = "QUARANTINED_ALIAS_OR_IDENTITY_CONFLICT"
_SKIPPED = "SKIPPED_AFTER_GLOBAL_STOP"
_END = "END_OF_ROSTER"
_IDENTITY_FAILURE = "GLOBAL_IDENTITY_FAILURE"
_DIAGNOSTIC = "DIAGNOSTIC_END_OF_ROSTER_NO_CLEARANCE"
_HALTED = "HALTED_ZERO_CLEARANCE_NO_CAPACITY_CONCLUSION"
_EMPTY_NEXT = "ADVERTISED_NEXT_EMPTY_PAGE"
_EMPTY_LAST = "ADVERTISED_LAST_EMPTY_PAGE"
_EARLY_PUBLICATION = "RELEASE_PUBLISHED_BEFORE_REPO_CREATED"
# Exact declared identifiers only. These tokens convey no grant or legal conclusion.
_RESTRICTED = frozenset({"BUSL-1.1", "SSPL-1.0", "Elastic-2.0"})
_SPDX = _RESTRICTED | frozenset({
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSL-1.0", "CC0-1.0",
    "EPL-1.0", "EPL-2.0", "ISC", "MIT", "MPL-2.0", "Unlicense", "Zlib",
    "GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "AGPL-3.0",
    *(f"{base}-{suffix}" for base in ("GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "AGPL-3.0")
      for suffix in ("only", "or-later")),
})


def _require(ok, reason="invalid record"):
    if not ok:
        raise ValueError(reason)


def _matches(pattern, value):
    return type(value) is str and re.fullmatch(pattern, value, re.ASCII) is not None


def _integer(value, lower=1, upper=_MAX_ID):
    return type(value) is int and lower <= value <= upper


def _hex(value, length=64):
    return _matches(f"[0-9a-f]{{{length}}}", value) and int(value, 16) != 0


def _keys(obj, keys):
    _require(type(obj) is dict and obj.keys() == set(keys))


def _timestamp(value):
    _require(_matches(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value))
    return datetime.fromisoformat(value[:-1]).replace(tzinfo=timezone.utc)


def _epoch_seconds(instant: datetime) -> Fraction:
    return Fraction((instant - _EPOCH) // timedelta(microseconds=1), 1_000_000)


def _window_end(started: datetime, expires: datetime | None, max_wall: Fraction) -> Fraction:
    """Exclusive upper bound given the truncated start and authorization expiry."""
    wall_end = _epoch_seconds(started) + 1 + max_wall
    return wall_end if expires is None else min(wall_end, _epoch_seconds(expires) + 1)


def _event_cutoff(cutoff: datetime, remaining_requests: int, window_end: Fraction | None) -> datetime:
    """Latest whole UTC second observable before all remaining dispatches."""
    before = _epoch_seconds(cutoff) + 1
    if window_end is not None:
        _require(isinstance(window_end, Fraction))
        before = min(before, window_end)
    # The first remaining request could start immediately on receipt of this response.
    before -= _min_dispatch_seconds(remaining_requests)
    # For integral timestamps, ts < before iff ts <= ceil(before) - 1.
    try:
        return min(cutoff, _EPOCH + timedelta(seconds=ceil(before) - 1))
    except OverflowError:
        raise ValueError("observation outside UTC date range") from None


def _utc_clock():
    return datetime.now(timezone.utc)


def _utc_text(instant):
    return instant.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _utc_now():
    return _utc_text(_utc_clock())


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _canonical_object(raw):
    """Only for local structured records. Never used on response envelopes."""
    if type(raw) is str:
        raw = raw.encode("utf-8")
    _require(type(raw) is bytes)
    obj = json.loads(raw)
    _require(type(obj) is dict and canonical_json(obj) == raw, "noncanonical JSON")
    return obj


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(obj):
    return _sha(canonical_json(obj))


def _id_hash(value):
    _require(_integer(value))
    return _sha(str(value).encode("ascii"))


def _slug_hash(value):
    _require(_matches(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?/"
                      r"[A-Za-z0-9_.-]{1,100}", value))
    name = value.split("/")[1].lower()
    _require(name not in {".", ".."} and not name.endswith(".git"))
    return _sha(value.lower().encode("ascii"))


_ARCHIVED_SLUG_LENGTHS = {_slug_hash(s): len(s.encode("ascii")) for s in ARCHIVED_ORIGINAL_NOMINEE_SLUGS}
_ARCHIVED_SLUG_HASHES = frozenset(_ARCHIVED_SLUG_LENGTHS)


def custodian_sha256():
    return _sha(Path(__file__).read_bytes())


def _check_slot(slot, nominee_id, reason):
    _require(_matches(r"N(?:0[1-9]|[12][0-9]|3[0-2])", slot))
    _require(_matches(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", nominee_id))
    _require(nominee_id.upper() not in ARCHIVED_ORIGINAL_NOMINEE_IDS)
    _require(_matches(r"[A-Z][A-Z0-9_]{0,47}", reason))


@dataclass(frozen=True, slots=True)
class Nominee:
    slot: str
    nominee_id: str
    repo_slug: str
    expected_repo_id: int | None
    inclusion_reason_code: str

    def __post_init__(self):
        _check_slot(self.slot, self.nominee_id, self.inclusion_reason_code)
        _require(_slug_hash(self.repo_slug) not in _ARCHIVED_SLUG_HASHES)
        _require(self.expected_repo_id is None or _integer(self.expected_repo_id))

    def public(self):
        return {
            "slot": self.slot, "nominee_id": self.nominee_id,
            "repo_slug_sha256": _slug_hash(self.repo_slug),
            "expected_repo_id_sha256": (
                None if self.expected_repo_id is None else _id_hash(self.expected_repo_id)
            ),
            "inclusion_reason_code": self.inclusion_reason_code,
        }


def _min_dispatch_seconds(total_requests: int) -> Fraction:
    return max(0, total_requests - 1) * _MIN_INTERVAL


def _validate_frame(frame, *, total_requests=0) -> Fraction:
    """Validate the frame and attempted prefix, returning the exact wall budget."""
    _keys(frame, {"nominees", "max_total_requests", "max_release_pages", "releases_per_page",
                  "max_bytes_per_endpoint", "max_wall_seconds"})
    entries = frame["nominees"]
    _require(type(entries) is list and 24 <= len(entries) <= 32)
    pages = frame["max_release_pages"]
    _require(_integer(pages, 1, 5) and _integer(frame["releases_per_page"], 1, 50))
    _require(_integer(frame["max_bytes_per_endpoint"], 1, _MAX_BYTES))
    wall = frame["max_wall_seconds"]
    _require(type(wall) is float and 0 < wall <= 300)
    _require(_integer(frame["max_total_requests"])
             and frame["max_total_requests"] == len(entries) * (2 + pages))
    # A stopped prefix may fit even when a full roster would exhaust the budget.
    _require(_integer(total_requests, 0, frame["max_total_requests"]))
    max_wall = Fraction(str(wall))
    _require(_min_dispatch_seconds(total_requests) <= max_wall, "dispatch schedule exceeds wall budget")
    for entry in entries:
        _keys(entry, {"slot", "nominee_id", "repo_slug_sha256", "expected_repo_id_sha256",
                      "inclusion_reason_code"})
        _check_slot(entry["slot"], entry["nominee_id"], entry["inclusion_reason_code"])
        _require(_hex(entry["repo_slug_sha256"]))
        expected = entry["expected_repo_id_sha256"]
        _require(expected is None or _hex(expected))
    for field in ("slot", "nominee_id", "repo_slug_sha256", "expected_repo_id_sha256"):
        values = [e[field].lower() for e in entries if e[field] is not None]
        _require(len(set(values)) == len(values), "duplicate roster identity")
    _require(_ARCHIVED_SLUG_HASHES.isdisjoint(e["repo_slug_sha256"] for e in entries))
    return max_wall


@dataclass(frozen=True, slots=True)
class ProspectiveRoster:
    nominees: tuple[Nominee, ...]
    max_release_pages: int = 2
    releases_per_page: int = 20
    max_bytes_per_endpoint: int = _MAX_BYTES
    max_wall_seconds: float = 180.0

    def __post_init__(self):
        _require(type(self.nominees) is tuple and 24 <= len(self.nominees) <= 32)
        _require(all(type(n) is Nominee for n in self.nominees))
        _require(_integer(self.max_release_pages, 1, 5))
        _validate_frame(self.public_frame())

    @property
    def max_total_requests(self):
        return len(self.nominees) * (2 + self.max_release_pages)

    def _limits(self):
        return {
            "max_total_requests": self.max_total_requests, "max_release_pages": self.max_release_pages,
            "releases_per_page": self.releases_per_page, "max_bytes_per_endpoint": self.max_bytes_per_endpoint,
            "max_wall_seconds": self.max_wall_seconds,
        }

    def payload(self):
        return {**self._limits(), "nominees": [asdict(n) for n in self.nominees]}

    @property
    def roster_sha256(self):
        return _digest(self.payload())

    def public_frame(self):
        return {**self._limits(), "nominees": [n.public() for n in self.nominees]}

    @classmethod
    def from_json(cls, raw):
        obj = _canonical_object(raw)
        entries = obj.pop("nominees", None)
        _require(type(entries) is list and 24 <= len(entries) <= 32, "invalid roster size")
        declared = {k: obj.pop(k) for k in ("max_total_requests", "roster_sha256") if k in obj}
        try:
            roster = cls(tuple(Nominee(**n) for n in entries), **obj)
        except TypeError:
            raise ValueError("invalid roster schema") from None
        for name, value in declared.items():
            _require(canonical_json(value) == canonical_json(getattr(roster, name)))
        return roster


def load_roster(path):
    return ProspectiveRoster.from_json(Path(path).read_bytes())


# JSON lexical rules only. No decoding of skipped values, including strings.
_STRING_EDGE = re.compile(rb'["\\\x00-\x1f\x80-\xff]')
_UTF8_UNIT = re.compile(
    rb"[\xc2-\xdf][\x80-\xbf]|"
    rb"(?:\xe0[\xa0-\xbf]|[\xe1-\xec\xee\xef][\x80-\xbf]|\xed[\x80-\x9f])[\x80-\xbf]|"
    rb"(?:\xf0[\x90-\xbf]|[\xf1-\xf3][\x80-\xbf]|\xf4[\x80-\x8f])[\x80-\xbf]{2}"
)
_ESCAPE = re.compile(rb"u([0-9a-fA-F]{4})")
_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_LICENSE_SCHEMA = {b"spdx_id": "spdx"}
_SCHEMAS = {
    "repo": {
        b"id": "id", b"full_name": "slug", b"private": "bool", b"visibility": "visibility",
        b"fork": "bool", b"parent": {b"id": "id", b"full_name": "slug"}, b"created_at": "date",
        b"default_branch": "branch", b"archived": "bool", b"disabled": "bool",
        b"license": _LICENSE_SCHEMA,
    },
    "license": {b"license": _LICENSE_SCHEMA},
    "releases": [{
        b"id": "id", b"published_at": "day_or_null", b"draft": "bool", b"prerelease": "bool",
        b"tag_name": "opaque", b"target_commitish": "opaque",
    }],
}


def _valid_branch(value):
    """Check the branch shorthand and each ref component before discarding it."""
    return (
        1 <= len(value.encode("utf-8")) <= _MAX_BRANCH_BYTES
        and value not in ("@", "HEAD") and not value.startswith("-") and not value.endswith(".")
        and ".." not in value and "@{" not in value
        and not re.search(r"[\x00-\x1f\x7f\s~^:?*\[\\]", value)
        and all(part and not part.startswith(".") and not part.endswith(".lock")
                for part in value.split("/"))
    )


class _Projector:
    """Single forward cursor over a bounded byte envelope. None means skip."""

    def __init__(self, data):
        self.data = data
        self.i = 0

    def whitespace(self):
        while self.i < len(self.data) and self.data[self.i] in b" \t\n\r":
            self.i += 1

    def take(self, token):
        if self.data.startswith(token, self.i):
            self.i += len(token)
            return True
        return False

    def escape_unit(self):
        match = _ESCAPE.match(self.data, self.i)
        _require(match)
        self.i = match.end()
        return int(match[1], 16)

    def string(self, *, key=False, keep=False):
        start = self.i
        _require(self.take(b'"'))
        while True:
            edge = _STRING_EDGE.search(self.data, self.i)
            _require(edge)
            self.i = edge.start()
            if self.take(b'"'):
                if key:
                    return self.data[start + 1:self.i - 1]
                if keep:
                    token = self.data[start:self.i].decode("utf-8")
                    return json.decoder.scanstring(token, 1)[0]
                return None
            if self.take(b"\\"):
                _require(not key)
                if self.data[self.i] in b'"\\/bfnrt':
                    self.i += 1
                else:
                    code = self.escape_unit()
                    if 0xD800 <= code <= 0xDBFF:
                        _require(self.take(b"\\") and 0xDC00 <= self.escape_unit() <= 0xDFFF)
                    else:
                        _require(not 0xDC00 <= code <= 0xDFFF)
            else:
                unit = _UTF8_UNIT.match(self.data, self.i)
                _require(unit)
                self.i = unit.end()

    def container(self, schema, depth, obj):
        _require(depth <= 64)
        _require(schema is None or type(schema) is (dict if obj else list))
        end = b"}" if obj else b"]"
        result = None if schema is None else ({} if obj else [])
        seen = set()
        self.whitespace()
        if self.take(end):
            return result
        while True:
            self.whitespace()
            if obj:
                key = self.string(key=True)
                _require(key not in seen)
                seen.add(key)
                self.whitespace()
                _require(self.take(b":"))
                field = schema.get(key) if schema is not None else None
                item = self.value(field, depth)
                if field is not None:
                    result[key] = item
            else:
                if schema is not None:
                    _require(len(result) < 50)
                    result.append(self.value(schema[0], depth))
                else:
                    self.value(None, depth)
            self.whitespace()
            if self.take(end):
                return result
            _require(self.take(b","))

    def value(self, schema, depth=0):
        self.whitespace()
        if self.take(b"{"):
            return self.container(schema, depth + 1, True)
        if self.take(b"["):
            return self.container(schema, depth + 1, False)
        if self.take(b"null"):
            _require(schema in (None, "spdx", "day_or_null") or
                     (depth > 0 and type(schema) is dict and
                      (schema is _LICENSE_SCHEMA or schema is _SCHEMAS["repo"][b"parent"])))
            return None
        if self.take(b"true"):
            _require(schema in (None, "bool"))
            return True
        if self.take(b"false"):
            _require(schema in (None, "bool"))
            return False
        if self.data[self.i] == 34:
            _require(schema in (None, "spdx", "opaque", "branch", "date", "day_or_null",
                                "slug", "visibility"))
            value = self.string(keep=schema is not None)
            if schema is None:
                return None
            if schema == "spdx":
                return value if value in _SPDX else "UNKNOWN"
            if schema == "slug":
                return _slug_hash(value)
            if schema == "visibility":
                _require(value.isascii(), _AMBIGUOUS)
                visibility = value.lower()
                _require(visibility in _VISIBILITIES, _AMBIGUOUS)
                return "public" if visibility == "public" else "nonpublic"
            _require(value)
            if schema == "branch":
                _require(_valid_branch(value), _AMBIGUOUS)
                return True
            if schema == "opaque":
                return _sha(value.encode("utf-8"))
            _timestamp(value)
            return value
        match = _NUMBER.match(self.data, self.i)
        _require(match and schema in (None, "id"))
        self.i = match.end()
        if schema == "id":
            _require(len(match[0]) <= 19 and match[0].isdigit())
            number = int(match[0])
            _require(_integer(number))
            return number
        return None


def _project_json(kind: str, raw: bytes):
    """Read only the selected paths. Map all malformed inputs to a closed diagnostic."""
    try:
        _require(type(raw) is bytes and 0 < len(raw) <= _MAX_BYTES)
        parser = _Projector(raw)
        data = parser.value(_SCHEMAS[kind])
        parser.whitespace()
        _require(parser.i == len(raw))
        if kind == "releases":
            rows = [{
                "id": item[b"id"], "published_at": item[b"published_at"],
                "draft": item[b"draft"], "prerelease": item[b"prerelease"],
                "tag_name_sha256": item[b"tag_name"], "target_commitish_sha256": item[b"target_commitish"],
            } for item in data]
            _validate_pages([rows], 50, 1)
            return rows
        result = {"spdx_id": (data.get(b"license") or {}).get(b"spdx_id") or "UNKNOWN"}
        if kind == "repo":
            parent = data.get(b"parent")
            result.update(
                repo_id_sha256=_id_hash(data[b"id"]),
                repo_slug_sha256=data[b"full_name"],
                private=data[b"private"], visibility=data[b"visibility"],
                parent_repo_id_sha256=None if parent is None else _id_hash(parent[b"id"]),
                parent_repo_slug_sha256=None if parent is None else parent[b"full_name"],
                fork=data[b"fork"], created_at=data[b"created_at"],
                default_branch_present=data[b"default_branch"],
                archived=data[b"archived"], disabled=data[b"disabled"],
            )
            _check_projection(kind, result)
        return result
    except (ValueError, IndexError, KeyError, TypeError):
        raise ValueError(_AMBIGUOUS) from None


def _utc_second(value, observed_cutoff_utc):
    instant = _timestamp(value)
    _require(observed_cutoff_utc is None or instant <= observed_cutoff_utc)


def _validate_pages(pages, per_page, max_pages, *, observed_cutoff_utc=None):
    """A tag and an ID must each identify exactly one observation in the snapshot."""
    try:
        _require(_integer(per_page, 1, 50) and _integer(max_pages, 1, 5))
        _require(type(pages) is list and 1 <= len(pages) <= max_pages)
        ids, tags = set(), set()
        for index, page in enumerate(pages):
            _require(type(page) is list and len(page) <= per_page)
            _require(index == 0 or len(pages[index - 1]) == per_page)
            for row in page:
                _keys(row, {"id", "published_at", "draft", "prerelease", "tag_name_sha256",
                            "target_commitish_sha256"})
                _require(type(row["draft"]) is bool and type(row["prerelease"]) is bool)
                if row["published_at"] is not None:
                    _utc_second(row["published_at"], observed_cutoff_utc)
                tag = row["tag_name_sha256"]
                _require(_hex(tag) and _hex(row["target_commitish_sha256"]))
                _require(_integer(row["id"]) and row["id"] not in ids and tag not in tags)
                ids.add(row["id"])
                tags.add(tag)
        return len(pages) == max_pages and len(pages[-1]) == per_page
    except (ValueError, TypeError):
        raise ValueError(_AMBIGUOUS) from None


_BASE = "https://api.github.com/repos/{slug}"
_PATHS = {"repo": "", "license": "/license", "releases": "/releases?per_page={per_page}&page={page}"}
_HEADERS = {"Accept-Encoding": "identity", "Accept": "application/vnd.github+json, application/json"}
_FAILURES = frozenset({
    "REDIRECT", "HTTP_ERROR", "TRANSPORT_ERROR", "INVALID_HEADERS", "BINARY",
    "BYTE_LIMIT", "TRUNCATED", "TIMEOUT", "RATE_LIMIT", _AMBIGUOUS,
})
# No status without a validated repository body can authorize another request.
_TRUSTWORTHY_REPO_NOBODY_STATUSES = frozenset()
_RESOLVED_NEGATIVES = frozenset({"IDENTITY_MISMATCH", "NONPUBLIC_REPOSITORY"})
_TERMINAL_STATUSES = frozenset({"TIMEOUT", "RATE_LIMIT"})


def _valid_failure_code(kind, status):
    # Preserve novel repo codes without admitting free text or a bodyless resolution.
    if type(status) is not str or status == "OK" or status in _RESOLVED_NEGATIVES:
        return False
    return status in _FAILURES or (kind == "repo" and _matches(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,63}", status))


def _check_transport_bytes(event, cap):
    size, status = event["bytes_read"], event["status"]
    _require(_integer(size, 0, cap))
    if status in ("REDIRECT", "HTTP_ERROR", "RATE_LIMIT", "INVALID_HEADERS"):
        _require(size == 0, "body bytes recorded before a body read")
    elif status == "BINARY":
        _require(size > 0, "binary signature requires body bytes")
    elif status == "BYTE_LIMIT":
        # Either Content-Length exceeded the cap or an unbounded stream reached it.
        _require(size in (0, cap), "inconsistent byte limit")


def _policy_hash(frame):
    return _digest({
        "schema_version": SCHEMA_VERSION, "turn17_ruling_sha256": TURN17_RULING_SHA256,
        "turn18_ruling_sha256": TURN18_RULING_SHA256,
        "frame": frame, "base": _BASE, "paths": _PATHS, "headers": _HEADERS, "method": "GET",
        "minimum_interval_seconds": float(_MIN_INTERVAL), "redirects": 0, "retries": 0,
        "fixed_roster_order": True, "replacement_endpoints": 0, "resumption_allowed": False,
        "count_dispatched_attempts_only": True,
        "terminal_failures": sorted(_TERMINAL_STATUSES | {_IDENTITY_FAILURE}),
        "known_repo_failure_causes": sorted(_FAILURES),
        "trustworthy_repo_nobody_statuses": sorted(_TRUSTWORTHY_REPO_NOBODY_STATUSES),
        "resolved_repo_negatives_with_reservations": sorted(_RESOLVED_NEGATIVES),
        "require_identity_before_continuation": True, "require_explicit_public_and_flags": True,
        "visibility_tokens": list(_VISIBILITIES), "private_must_match_visibility": True,
        "require_valid_branch": True, "max_branch_bytes": _MAX_BRANCH_BYTES,
        "require_minimum_encoded_json_bytes": True, "require_signed_wall_window": True,
        "preserve_skipped_quarantines": True,
        "require_complete_fork_parent": True, "stop_on_any_unresolved_repo": True,
        "global_stop_absorbing": True, "unvisited_after_stop": _SKIPPED,
        "post_identity_endpoint_failures_local_hold_unless_terminal": True,
        "stop_on_short_page": True, "snapshot_anomalies_hold": [_EMPTY_NEXT, _EMPTY_LAST, _EARLY_PUBLICATION],
        "pass_status_on_completion": _DIAGNOSTIC, "pass_status_on_stop": _HALTED,
        "pass_clearance_awarded": False, "usable_capacity_conclusion": False,
        "envelope_isolation": _ISOLATION,
        "restricted_spdx": sorted(_RESTRICTED), "recognized_spdx": sorted(_SPDX),
        "unresolved_items": list(UNRESOLVED_ITEMS),
    })


def endpoint_policy_sha256(roster):
    return _policy_hash(roster.public_frame())


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

    def http_error_302(self, request, response, code, message, headers):
        # Do not let the standard handler drain the body or resolve a new URL.
        return response

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class _Rejected(Exception):
    pass


def _header(headers, name, *, lowercase=True):
    if hasattr(headers, "get_all"):
        values = headers.get_all(name, [])
    elif hasattr(headers, "items"):
        values = [v for k, v in headers.items() if k.lower() == name.lower()]
    else:
        raise _Rejected("INVALID_HEADERS")
    if not values:
        return None
    if len(values) != 1 or type(values[0]) is not str or "\r" in values[0] or "\n" in values[0]:
        raise _Rejected("INVALID_HEADERS")
    value = values[0].strip(" \t")
    return value.lower() if lowercase else value


_LINK_ENTRY = re.compile(
    r'<([^<>?\s]+)\?([^<>&\s]+)&([^<>&\s]+)>[ \t]*;[ \t]*rel[ \t]*=[ \t]*"(next|prev|first|last)"',
    re.ASCII | re.IGNORECASE,
)


def _valid_pagination(page, has_next, last):
    return type(has_next) is bool and (last is None or _integer(last, page + 1 if has_next else page))


def _pagination(headers, url, page, per_page):
    """Check the advertised schedule without retaining or following any URL."""
    link = _header(headers, "Link", lowercase=False)
    if link is None:
        return False, None
    endpoint = url.partition("?")[0]
    targets = {}
    for entry in link.split(","):
        match = _LINK_ENTRY.fullmatch(entry.strip(" \t"))
        if not match or match[1] != endpoint:
            raise _Rejected("INVALID_HEADERS")
        size, number = match[2], match[3]
        if size.startswith("page="):
            size, number = number, size
        rel = match[4].lower()
        if (rel in targets or size != f"per_page={per_page}"
                or not _matches(r"page=[1-9][0-9]{0,18}", number)):
            raise _Rejected("INVALID_HEADERS")
        targets[rel] = int(number[5:])
    for rel, expected in (("prev", page - 1), ("first", 1), ("next", page + 1)):
        if rel in targets and targets[rel] != expected:
            raise _Rejected("INVALID_HEADERS")
    has_next, last = "next" in targets, targets.get("last")
    if not _valid_pagination(page, has_next, last):
        raise _Rejected("INVALID_HEADERS")
    return has_next, last


def _check_page_links(event, page, per_page, previous_last, previous_next, anomalies):
    """A missing Link cannot cancel a last page advertised earlier in the pass."""
    has_next, last = event["pagination_next_advertised"], event["pagination_last_page"]
    size = len(event["projection"])
    if page >= 2 and size == 0:
        # Keep the empty observation even if it falls short of an earlier last link.
        # An explicit next link takes precedence when both links covered this page.
        if previous_next:
            anomalies.append(_EMPTY_NEXT)
            return previous_last
        if previous_last is not None and page <= previous_last:
            anomalies.append(_EMPTY_LAST)
            return previous_last
    if previous_last is not None:
        _require(last in (None, previous_last))
        _require(not has_next or page < previous_last)
        _require(size == 0 or page <= previous_last)
        last = previous_last
    if size < per_page:
        _require(not has_next and (last is None or last <= page))
    return last


def _http_failure(status, headers):
    if 300 <= status < 400:
        return "REDIRECT"
    if status == 429 or (status == 403 and headers is not None and (
        _header(headers, "X-RateLimit-Remaining") == "0" or _header(headers, "Retry-After") is not None
    )):
        return "RATE_LIMIT"
    return "HTTP_ERROR"


def _response_size(response, url, cap):
    headers = response.headers
    if response.geturl() != url or _header(headers, "Location") is not None:
        raise _Rejected("REDIRECT")
    if not _integer(response.status, 100, 599):
        raise _Rejected("HTTP_ERROR")
    if response.status != 200:
        raise _Rejected(_http_failure(response.status, headers))
    mime = _header(headers, "Content-Type") or ""
    if (not _matches(r'application/(?:json|vnd\.github\+json)(?:\s*;\s*charset=(?:utf-8|"utf-8"))?', mime)
            or _header(headers, "Content-Encoding") not in (None, "identity")
            or _header(headers, "Content-Range") is not None
            or _header(headers, "Content-Disposition") not in (None, "inline")):
        raise _Rejected("INVALID_HEADERS")
    length = _header(headers, "Content-Length")
    transfer = _header(headers, "Transfer-Encoding")
    if transfer is not None and (transfer != "chunked" or length is not None):
        raise _Rejected("INVALID_HEADERS")
    if length is None:
        return None
    if not _matches("[0-9]+", length):
        raise _Rejected("INVALID_HEADERS")
    if len(length) > 19 or int(length) > cap:
        raise _Rejected("BYTE_LIMIT")
    return int(length)


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


@contextmanager
def _alarm(deadline):
    def expired(signum, frame):
        raise TimeoutError

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(0.000001, _remaining(deadline)))
        yield
        _remaining(deadline)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


_MAGIC = (b"PK\x03\x04", b"PK\x05\x06", b"\x1f\x8b", b"\x7fELF", b"%PDF-", b"\x89PNG",
          b"\xff\xd8\xff", b"GIF8", b"BZh", b"\xfd7zXZ", b"7z\xbc\xaf", b"Rar!", b"\x00")


def _read_envelope(response, url, cap, deadline, event, *, page=None, per_page=None):
    size = _response_size(response, url, cap)
    if page is not None:
        has_next, last = _pagination(response.headers, url, page, per_page)
        event.update(pagination_next_advertised=has_next, pagination_last_page=last)
    limit = cap if size is None else size
    data = bytearray()
    while len(data) < limit:
        _remaining(deadline)
        amount = min(limit - len(data), 16384)
        try:
            chunk = response.read(amount)
        except http.client.IncompleteRead as exc:
            event["bytes_read"] += len(exc.partial)
            raise _Rejected("TRUNCATED") from None
        if type(chunk) is not bytes or len(chunk) > amount:
            raise _Rejected("TRANSPORT_ERROR")
        if not chunk:
            if size is not None:
                raise _Rejected("TRUNCATED")
            break
        data.extend(chunk)
        event["bytes_read"] = len(data)
        if data.startswith(_MAGIC):
            raise _Rejected("BINARY")
    if size is None and len(data) == cap:
        raise _Rejected("BYTE_LIMIT")
    return bytes(data)


class _Transport:
    """Use only validated roster entries and the deterministic scheduler below."""

    def __init__(self, roster, opener, expires_at=None):
        self.roster = roster
        self.slugs = {n.slot: n.repo_slug for n in roster.nominees}
        self.opener = opener
        self.expires_at = expires_at
        self.deadline = time.monotonic() + roster.max_wall_seconds
        if expires_at is not None:
            self.deadline = min(self.deadline, time.monotonic() + (expires_at - _utc_clock()).total_seconds())
        self.next_request = 0.0

    def __call__(self, slot, kind, page):
        _require(slot in self.slugs and kind in _PATHS)
        _require(_integer(page, 1, self.roster.max_release_pages) if kind == "releases" else page is None)
        delay = self.next_request - time.monotonic()
        if delay > 0:
            time.sleep(min(delay, max(0.0, self.deadline - time.monotonic())))
        if time.monotonic() >= self.deadline or (self.expires_at and _utc_clock() >= self.expires_at):
            return None
        url = (_BASE + _PATHS[kind]).format(slug=self.slugs[slot],
                                            per_page=self.roster.releases_per_page, page=page)
        request = urllib.request.Request(url, headers=_HEADERS, method="GET")
        event = {"status": "OK", "bytes_read": 0, "projection": None}
        if kind == "releases":
            event.update(pagination_next_advertised=False, pagination_last_page=None)
        attempted = False
        try:
            with _alarm(self.deadline):
                self.next_request = time.monotonic() + float(_MIN_INTERVAL)
                timeout = _remaining(self.deadline)
                attempted = True
                with self.opener.open(request, timeout=timeout) as response:
                    raw = _read_envelope(response, url, self.roster.max_bytes_per_endpoint,
                                         self.deadline, event, page=page,
                                         per_page=self.roster.releases_per_page)
                # The collector checks page contents against current and earlier Link headers.
                event["projection"] = _project_json(kind, raw)
        except _Rejected as exc:
            event["status"] = str(exc)
        except urllib.error.HTTPError as exc:
            exc.close()
            try:
                event["status"] = _http_failure(exc.code, exc.headers)
            except _Rejected as rejected:
                event["status"] = str(rejected)
        except (OSError, http.client.HTTPException) as exc:
            timed_out = isinstance(getattr(exc, "reason", exc), TimeoutError)
            event["status"] = "TIMEOUT" if timed_out else "TRANSPORT_ERROR"
        except ValueError:
            event["status"] = _AMBIGUOUS
        if not attempted:
            return None
        if time.monotonic() >= self.deadline:
            event["status"] = "TIMEOUT"
        if event["status"] != "OK":
            event["projection"] = None
        return event


def _check_projection(kind, obj, *, observed_cutoff_utc=None):
    if kind == "license":
        _keys(obj, {"spdx_id"})
    else:
        _require(kind == "repo")
        _keys(obj, {"repo_id_sha256", "repo_slug_sha256", "parent_repo_id_sha256",
                    "parent_repo_slug_sha256", "private", "visibility", "fork", "created_at",
                    "default_branch_present", "archived", "disabled", "spdx_id"})
        for flag in ("private", "archived", "disabled", "fork"):
            _require(type(obj[flag]) is bool)
        _require(type(obj["visibility"]) is str
                 and obj["visibility"] == ("nonpublic" if obj["private"] else "public"), _AMBIGUOUS)
        for field in ("repo_id_sha256", "repo_slug_sha256"):
            _require(_hex(obj[field]))
            parent = obj["parent_" + field]
            if obj["fork"]:
                _require(_hex(parent) and parent != obj[field])
            else:
                _require(parent is None)
        _require(obj["default_branch_present"] is True, _AMBIGUOUS)
        _utc_second(obj["created_at"], observed_cutoff_utc)
    _require(type(obj["spdx_id"]) is str and (obj["spdx_id"] == "UNKNOWN" or obj["spdx_id"] in _SPDX))


def _min_release_item_bytes(item) -> int:
    # The ID must be decimal digits. Both opaque strings must be nonempty.
    return len(canonical_json({
        "id": item["id"], "published_at": item["published_at"],
        "draft": item["draft"], "prerelease": item["prerelease"],
        "tag_name": "a", "target_commitish": "a",
    }))


def _min_valid_json_bytes(kind: str, projection, *, slug_len=None, id_len=None,
                          parent_slug_len=None, parent_id_len=None) -> int:
    """Lower bound for a validated projection, using shortest legal redacted fields.

    All retained literals are ASCII with fixed JSON encodings. Compact encoding
    counts the required keys, quotes and separators. Escapes, extra fields and
    whitespace can only add bytes. Known ASCII identity lengths replace the
    three-byte slugs and one-digit IDs used for unknown identities.
    """
    if kind == "releases":
        return 2 + max(0, len(projection) - 1) + sum(_min_release_item_bytes(r) for r in projection)

    _require(kind in ("repo", "license"))
    minimal = {}
    extra = 0
    if kind == "repo":
        extra = (slug_len or 3) - 3 + (id_len or 1) - 1
        minimal = {
            "id": 1, "full_name": "a/b", "default_branch": "a",
            "private": projection["private"], "fork": projection["fork"],
            # Both private and internal project to nonpublic. Private is shorter.
            "visibility": "private" if projection["private"] else "public",
            "created_at": projection["created_at"],
            "archived": projection["archived"], "disabled": projection["disabled"],
        }
        if projection["fork"]:
            minimal["parent"] = {"id": 2, "full_name": "a/c"}
            extra += (parent_slug_len or 3) - 3 + (parent_id_len or 1) - 1
    if projection["spdx_id"] != "UNKNOWN":
        minimal["license"] = {"spdx_id": projection["spdx_id"]}
    return len(canonical_json(minimal)) + extra


def _check_repo_bytes(log, roster: ProspectiveRoster | None = None):
    """Check validated repository projections, including resolved negative observations."""
    known_slug_len = _ARCHIVED_SLUG_LENGTHS.copy()
    known_id_len = {}
    if roster is not None:
        for nominee in roster.nominees:
            slug, identity = nominee.repo_slug, nominee.expected_repo_id
            known_slug_len[_slug_hash(slug)] = len(slug.encode("ascii"))
            if identity is not None:
                known_id_len[_id_hash(identity)] = len(str(identity))

    slack_by_id = {}
    for event in log:
        repo = event["projection"]
        if repo is None or not event["endpoint"].endswith(".repo"):
            continue
        identity = repo["repo_id_sha256"]
        minimum = _min_valid_json_bytes(
            "repo", repo, slug_len=known_slug_len.get(repo["repo_slug_sha256"]),
            id_len=known_id_len.get(identity),
            parent_slug_len=known_slug_len.get(repo["parent_repo_slug_sha256"]),
            parent_id_len=known_id_len.get(repo["parent_repo_id_sha256"]),
        )
        _require(event["bytes_read"] >= minimum, "insufficient repository identity bytes")
        # Each distinct top-level ID needs room for its digits in every occurrence.
        # Count the tightest occurrence once, using the generic one-digit minimum.
        slack = event["bytes_read"] - _min_valid_json_bytes("repo", repo)
        slack_by_id[identity] = min(slack_by_id.get(identity, slack), slack)
    min_extra_digits = sum(len(str(k)) - 1 for k in range(1, len(slack_by_id) + 1))
    _require(sum(slack_by_id.values()) >= min_extra_digits,
             "insufficient bytes for distinct repository IDs")


def _disposition(repo, license_data, releases, truncated, anomalies):
    codes = {repo["spdx_id"], (license_data or {}).get("spdx_id", "UNKNOWN")}
    if license_data is None or releases is None or truncated or anomalies:
        return _HOLD
    if repo["fork"] or codes & _RESTRICTED:
        return _BLOCK
    if (repo["archived"] or repo["disabled"] or "UNKNOWN" in codes or len(codes) != 1
            or not any(r["published_at"] and not r["draft"] for r in releases)):
        return _HOLD
    return _REVIEW


def _nominee_row(nominee, *, skipped=False, quarantined=False):
    return {
        "slot": nominee["slot"], "nominee_id": nominee["nominee_id"],
        "disposition": _SKIPPED if skipped else _HOLD,
        "identity_status": _SKIPPED if skipped else "IDENTITY_UNESTABLISHED",
        "repo_id_sha256": None, "parent_repo_id_sha256": None, "endpoint_statuses": {},
        "release_count_observed": None, "releases_pagination_truncated": False,
        "snapshot_anomalies": [], "quarantined": quarantined,
    }


def _collect(frame, exchange, *, started_at_utc=None, snapshot_time_fn=None):
    """Seal the visited prefix at the first unresolved identity or global time/rate stop."""
    max_wall = _validate_frame(frame)
    if snapshot_time_fn is None:
        began = started_at_utc if started_at_utc is not None else _utc_now()
        window_end = _window_end(_timestamp(began), getattr(exchange, "expires_at", None), max_wall)

        def snapshot_time_fn():
            return _event_cutoff(_timestamp(_utc_now()), 0, window_end)

    log, rows = [], []
    stop = None
    per_page = frame["releases_per_page"]
    max_pages = frame["max_release_pages"]
    quarantined = set()
    id_to_slot = {n["expected_repo_id_sha256"]: n["slot"] for n in frame["nominees"]
                  if n["expected_repo_id_sha256"] is not None}
    slug_to_slot = {n["repo_slug_sha256"]: n["slot"] for n in frame["nominees"]}

    def reserve(index, key):
        # Retain all signed reservations, including those of unfetched nominees.
        if key is not None:
            other = index.setdefault(key, slot)
            if other != slot:
                quarantined.update((slot, other))

    def record_identity(repo):
        identity, parent = repo["repo_id_sha256"], repo["parent_repo_id_sha256"]
        slug, parent_slug = repo["repo_slug_sha256"], repo["parent_repo_slug_sha256"]
        row.update(repo_id_sha256=identity, parent_repo_id_sha256=parent)
        # Reserve both identities and parents before any continuation, even on a mismatch.
        reserve(id_to_slot, identity)
        reserve(id_to_slot, parent)
        reserve(slug_to_slot, slug)
        reserve(slug_to_slot, parent_slug)
        if slug in _ARCHIVED_SLUG_HASHES or parent_slug in _ARCHIVED_SLUG_HASHES:
            quarantined.add(slot)
        if slug != nominee["repo_slug_sha256"] or (expected is not None and identity != expected):
            row["identity_status"] = "IDENTITY_MISMATCH"
            quarantined.add(slot)
            return "IDENTITY_MISMATCH"
        if repo["private"] is not False or repo["visibility"] != "public":
            row["identity_status"] = "NONPUBLIC_REJECTED"
            return "NONPUBLIC_REPOSITORY"
        row["identity_status"] = "IDENTITY_ESTABLISHED"
        return "OK"

    def observe(kind, page=None):
        nonlocal stop, advertised_last
        _require(stop is None, "dispatch after global stop")
        alias = f"{slot}.{kind}" + (f".p{page}" if page is not None else "")
        event = None
        if _min_dispatch_seconds(len(log) + 1) <= max_wall:
            event = exchange(slot, kind, page)
        if event is None:  # Deadline during pacing. The pending endpoint was never attempted.
            stop = ("TIMEOUT", "TIMEOUT", slot, alias)
            return None
        fields = {"status", "bytes_read", "projection"}
        if kind == "releases":
            if event["status"] != "OK":
                event = {"pagination_next_advertised": False, "pagination_last_page": None, **event}
            fields.update(("pagination_next_advertised", "pagination_last_page"))
        _keys(event, fields)
        _check_transport_bytes(event, frame["max_bytes_per_endpoint"])
        status, value = event["status"], event["projection"]
        if kind == "releases":
            _require(_valid_pagination(page, event["pagination_next_advertised"],
                                       event["pagination_last_page"]))
        if status == "OK":
            try:
                if kind == "releases":
                    _validate_pages([*pages, value], per_page, max_pages,
                                    observed_cutoff_utc=snapshot_time_fn())
                else:
                    cutoff = snapshot_time_fn() if kind == "repo" else None
                    _check_projection(kind, value, observed_cutoff_utc=cutoff)
                # Check the wire evidence before reserving any identity or recording anomalies.
                _require(event["bytes_read"] >= _min_valid_json_bytes(kind, value))
                if kind == "repo":
                    status = record_identity(value)
                elif kind == "releases":
                    advertised_last = _check_page_links(event, page, per_page, advertised_last,
                                                        advertised_next, anomalies)
            except ValueError:
                status, value = _AMBIGUOUS, None
        else:
            # Transport failures never convey a trusted projection, even for a novel status.
            value = None
            if not _valid_failure_code(kind, status):
                status = _AMBIGUOUS
        if status in _TERMINAL_STATUSES:
            stop = (status, status, slot, alias)
        elif kind == "repo" and value is None and status not in _TRUSTWORTHY_REPO_NOBODY_STATUSES:
            stop = (_IDENTITY_FAILURE, status, slot, alias)
        observed = {**event, "endpoint": alias, "status": status, "projection": value}
        log.append(observed)
        row["endpoint_statuses"][alias] = status
        return observed

    for nominee in frame["nominees"]:
        slot, expected = nominee["slot"], nominee["expected_repo_id_sha256"]
        row = _nominee_row(nominee)
        if slot in quarantined:
            rows.append(row)
            continue
        event = observe("repo")
        if event is None:
            break
        rows.append(row)
        if stop:
            break
        if slot in quarantined or row["identity_status"] != "IDENTITY_ESTABLISHED":
            continue
        repo = event["projection"]
        license_event = observe("license")
        if stop:
            break
        pages = []
        advertised_last = None
        advertised_next = False
        anomalies = row["snapshot_anomalies"]
        for page in range(1, max_pages + 1):
            event = observe("releases", page)
            if event is None or event["status"] != "OK":
                break
            result = event["projection"]
            advertised_next = event["pagination_next_advertised"]
            # Timestamps are fixed-width UTC seconds. A migration can explain earlier publication.
            if _EARLY_PUBLICATION not in anomalies and any(
                r["published_at"] is not None and r["published_at"] < repo["created_at"] for r in result
            ):
                anomalies.append(_EARLY_PUBLICATION)
            pages.append(result)
            if len(result) < per_page or page == max_pages:
                releases = [item for items in pages for item in items]
                # A valid next link requires a full page. An explicit last link cannot clear the cap.
                truncated = page == max_pages and len(result) == per_page
                row["release_count_observed"] = len(releases)
                row["releases_pagination_truncated"] = truncated
                row["disposition"] = _disposition(repo, license_event["projection"], releases,
                                                  truncated, anomalies)
                break
        if stop:
            break

    for row in rows:
        if row["slot"] in quarantined:
            row.update(disposition=_QUARANTINE, quarantined=True)
    # A preempted nominee is part of the processed prefix. A pending repo at timeout is not.
    visited = len(rows)
    rows.extend(_nominee_row(n, skipped=True, quarantined=n["slot"] in quarantined)
                for n in frame["nominees"][visited:])
    reason, cause, trigger_slot, trigger_endpoint = stop or (_END, None, None, None)
    _require(len(log) <= frame["max_total_requests"])
    return {
        "nominees": rows, "observed_access_log": log, "stop_reason": reason,
        "quarantined_slots": sorted(quarantined),
        "terminal_record": {
            "halted": stop is not None, "stop_reason": reason, "stop_cause": cause,
            "trigger_slot": trigger_slot, "trigger_endpoint": trigger_endpoint,
            "visited_nominee_count": visited, "skipped_nominee_count": len(rows) - visited,
        },
        "pass_status": _HALTED if stop else _DIAGNOSTIC, "pass_complete": stop is None,
        "pass_clearance_awarded": False, "zero_clearance_enforced": True,
        "usable_capacity_conclusion": False,
        "total_requests": len(log), "total_bytes": sum(e["bytes_read"] for e in log),
        "failed_requests": sum(e["status"] != "OK" for e in log),
    }


def _replay(frame, log, stop_reason, cutoff, *, window_end: Fraction | None = None):
    _require(type(log) is list)
    _validate_frame(frame, total_requests=len(log))
    _require(isinstance(cutoff, datetime) and cutoff.utcoffset() is not None)
    events = iter(log)
    remaining = len(log)

    def exchange(slot, kind, page):
        nonlocal remaining
        event = next(events, None)
        if event is None:
            _require(stop_reason == "TIMEOUT")
            return None
        _require(type(event) is dict and "endpoint" in event and type(event.get("status")) is str)
        remaining -= 1
        result = event.copy()
        del result["endpoint"]
        if (kind == "repo" and result.get("projection") is not None
                and result["status"] in _RESOLVED_NEGATIVES):
            result["status"] = "OK"  # Recompute the decision from the bounded projection.
        return result

    summary = _collect(frame, exchange,
                       snapshot_time_fn=lambda: _event_cutoff(cutoff, remaining, window_end))
    _require(summary["stop_reason"] == stop_reason, "inconsistent replay stop")
    _require(canonical_json(log) == canonical_json(summary["observed_access_log"]))
    _check_repo_bytes(log)
    return summary


def _audit_repo(nominee, event, row, claims, quarantined, cutoff):
    """Check a claimed resolution and compare its entire identity set to all owners."""
    repo = event["projection"]
    _check_projection("repo", repo, observed_cutoff_utc=cutoff)
    slot = nominee["slot"]
    identity, slug = repo["repo_id_sha256"], repo["repo_slug_sha256"]
    parent, parent_slug = repo["parent_repo_id_sha256"], repo["parent_repo_slug_sha256"]
    observed = {("id", identity), ("slug", slug)}
    if repo["fork"]:
        observed.update({("id", parent), ("slug", parent_slug)})
    for other, reserved in claims.items():
        if other != slot and observed & reserved:
            quarantined.update((other, slot))
    claims[slot].update(observed)
    if _ARCHIVED_SLUG_HASHES.intersection((slug, parent_slug)):
        quarantined.add(slot)

    row.update(repo_id_sha256=identity, parent_repo_id_sha256=parent)
    if slug != nominee["repo_slug_sha256"] or nominee["expected_repo_id_sha256"] not in (None, identity):
        _require(event["status"] == "IDENTITY_MISMATCH")
        row["identity_status"] = "IDENTITY_MISMATCH"
        quarantined.add(slot)
    elif repo["private"] or repo["visibility"] != "public":
        _require(event["status"] == "NONPUBLIC_REPOSITORY")
        row["identity_status"] = "NONPUBLIC_REJECTED"
    else:
        _require(event["status"] == "OK")
        row["identity_status"] = "IDENTITY_ESTABLISHED"


def _audit_access_prefix(frame, log, cutoff, *, window_end=None):
    """Consume a fixed schedule against the log, independently of dispatch and replay."""
    claims = {n["slot"]: {("slug", n["repo_slug_sha256"])} for n in frame["nominees"]}
    for n in frame["nominees"]:
        if n["expected_repo_id_sha256"] is not None:
            claims[n["slot"]].add(("id", n["expected_repo_id_sha256"]))
    quarantined = set()
    per_page, cap = frame["releases_per_page"], frame["max_release_pages"]
    schedule = [("repo", None), ("license", None)]
    schedule.extend((f"releases.p{p}", p) for p in range(1, cap + 1))
    rows = []
    cursor = 0
    cause = trigger = None
    for nominee in frame["nominees"]:
        if cause is not None:
            break
        slot = nominee["slot"]
        row = _nominee_row(nominee)
        if slot in quarantined:
            rows.append(row)
            continue
        pages = []
        advertised_last = license_data = None
        advertised_next = False
        for suffix, page in schedule:
            endpoint = f"{slot}.{suffix}"
            if cursor == len(log):
                # Only a pre-dispatch timeout can end an otherwise unfinished schedule.
                cause, trigger = "TIMEOUT", endpoint
                break
            event = log[cursor]
            cursor += 1
            fields = {"endpoint", "status", "bytes_read", "projection"}
            if page is not None:
                fields.update(("pagination_next_advertised", "pagination_last_page"))
            _keys(event, fields)
            _require(event["endpoint"] == endpoint, "out-of-order or unauthorized dispatch")
            _check_transport_bytes(event, frame["max_bytes_per_endpoint"])
            if page is not None:
                _require(_valid_pagination(page, event["pagination_next_advertised"],
                                           event["pagination_last_page"]))
            status, value = event["status"], event["projection"]
            row["endpoint_statuses"][endpoint] = status
            if value is None:
                _require(_valid_failure_code(suffix, status))
                if suffix == "repo" or status in ("TIMEOUT", "RATE_LIMIT"):
                    cause, trigger = status, endpoint
                    break
                if suffix == "license":
                    continue
                break

            if suffix == "repo":
                observed = _event_cutoff(cutoff, len(log) - cursor, window_end)
                _audit_repo(nominee, event, row, claims, quarantined, observed)
                if slot in quarantined or status != "OK":
                    break
                repo = value
                continue
            _require(status == "OK")
            if suffix == "license":
                _check_projection("license", value)
                _require(event["bytes_read"] >= _min_valid_json_bytes("license", value))
                license_data = value
                continue

            pages.append(value)
            observed = _event_cutoff(cutoff, len(log) - cursor, window_end)
            capped = _validate_pages(pages, per_page, cap, observed_cutoff_utc=observed)
            _require(event["bytes_read"] >= _min_valid_json_bytes("releases", value))
            anomalies = row["snapshot_anomalies"]
            advertised_last = _check_page_links(event, page, per_page, advertised_last,
                                                advertised_next, anomalies)
            advertised_next = event["pagination_next_advertised"]
            for release in value:
                published = release["published_at"]
                if published and _timestamp(published) < _timestamp(repo["created_at"]):
                    if _EARLY_PUBLICATION not in anomalies:
                        anomalies.append(_EARLY_PUBLICATION)
                    break
            if len(value) < per_page or capped:
                releases = [item for items in pages for item in items]
                row.update(release_count_observed=len(releases), releases_pagination_truncated=capped,
                           disposition=_disposition(repo, license_data, releases, capped, anomalies))
                break
        if row["endpoint_statuses"]:
            rows.append(row)
    _require(cursor == len(log), "extra dispatch after stop or end of roster")
    # A later conflict can change a visited disposition without invalidating earlier attempts.
    for row in rows:
        if row["slot"] in quarantined:
            row.update(disposition=_QUARANTINE, quarantined=True)
    return rows, cause, trigger, quarantined


def verify_access_log_and_summary(frame, summary, cutoff, *, roster: ProspectiveRoster | None = None,
                                  window_end: Fraction | None = None):
    """Validate the submitted summary (or receipt) independently of collection and replay.

    The cutoff is inclusive. A signed window can further restrict observations
    with an exclusive end in epoch seconds. The private roster supplies identity lengths.
    """
    try:
        _require(isinstance(cutoff, datetime) and cutoff.utcoffset() is not None)
        log = summary["observed_access_log"]
        _require(type(log) is list)
        _validate_frame(frame, total_requests=len(log))
        if roster is not None:
            _require(canonical_json(roster.public_frame()) == canonical_json(frame))
        rows, cause, endpoint, quarantined = _audit_access_prefix(
            frame, log, cutoff, window_end=window_end,
        )
        _check_repo_bytes(log, roster)
        visited = len(rows)
        for n in frame["nominees"][visited:]:
            rows.append(_nominee_row(n, skipped=True, quarantined=n["slot"] in quarantined))
        _require(type(summary["quarantined_slots"]) is list
                 and summary["quarantined_slots"] == sorted(quarantined), "inconsistent quarantines")
        _require(type(summary["nominees"]) is list
                 and canonical_json(summary["nominees"]) == canonical_json(rows),
                 "inconsistent visited prefix or skipped suffix")
        halted = cause is not None
        reason = _END
        if halted:
            reason = cause if cause in ("TIMEOUT", "RATE_LIMIT") else _IDENTITY_FAILURE
        expected = {
            "stop_reason": reason,
            "terminal_record": {
                "halted": halted, "stop_reason": reason, "stop_cause": cause,
                "trigger_slot": endpoint.split(".")[0] if halted else None,
                "trigger_endpoint": endpoint, "visited_nominee_count": visited,
                "skipped_nominee_count": len(rows) - visited,
            },
            "pass_status": _HALTED if halted else _DIAGNOSTIC, "pass_complete": not halted,
            "pass_clearance_awarded": False, "zero_clearance_enforced": True,
            "usable_capacity_conclusion": False, "total_requests": len(log),
            "total_bytes": sum(e["bytes_read"] for e in log),
            "failed_requests": sum(e["status"] != "OK" for e in log),
        }
        # Canonical comparison distinguishes booleans from integer counts and floats.
        _require(canonical_json({k: summary[k] for k in expected}) == canonical_json(expected),
                 "inconsistent terminal record, clearance or attempt accounting")
    except (KeyError, TypeError, IndexError, AttributeError, RecursionError, OverflowError):
        raise ValueError("invalid access log or summary") from None


def _public_key(key):
    return key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ).hex()


def _sign(fields, key):
    _require("signature_hex" not in fields)
    return {**fields, "signature_hex": key.sign(canonical_json(fields)).hex()}


def _verify_signature(public_key, message, signature):
    _require(_hex(public_key) and type(signature) is bytes and len(signature) == 64)
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key)).verify(signature, message)
    except InvalidSignature:
        raise ValueError("unverified signature") from None


def _check_signed(record, fields, public_key):
    _keys(record, set(fields) | {"signature_hex"})
    _require(_hex(record["signature_hex"], 128))
    signed = dict(record)
    signature = bytes.fromhex(signed.pop("signature_hex"))
    _require(canonical_json(signed) == canonical_json(fields), "commitment mismatch")
    _verify_signature(public_key, canonical_json(signed), signature)


def _scope(frame, roster_hash, head, run_id, operator, human, witness, output_hash):
    _require(_hex(head, 40) and _hex(roster_hash) and _hex(output_hash))
    _require(type(run_id) is str and str(UUID(run_id)) == run_id and UUID(run_id).int != 0)
    _require(all(_hex(k) for k in (operator, human, witness)))
    _require(len({operator, human, witness}) == 3, "independent signing keys required")
    return {
        "schema_version": SCHEMA_VERSION, "turn17_ruling_sha256": TURN17_RULING_SHA256,
        "turn18_ruling_sha256": TURN18_RULING_SHA256,
        "run_id": run_id, "reviewed_git_head": head, "custodian_sha256": custodian_sha256(),
        "roster_sha256": roster_hash, "endpoint_policy_sha256": _policy_hash(frame),
        "operator_public_key_hex": operator, "human_public_key_hex": human,
        "witness_public_key_hex": witness, "output_dir_sha256": output_hash,
    }


def _directory_hash(fd):
    info = os.fstat(fd)
    return _digest({"device": info.st_dev, "inode": info.st_ino})


def authorization_scope(roster, reviewed_git_head, run_id, operator_public_key_hex,
                        human_public_key_hex, witness_public_key_hex, output_dir):
    """Add review_basis_sha256, issued_at_utc, expires_at_utc and sign this object."""
    with _directory(output_dir) as fd:
        return _scope(roster.public_frame(), roster.roster_sha256, reviewed_git_head, run_id,
                      operator_public_key_hex, human_public_key_hex, witness_public_key_hex,
                      _directory_hash(fd))


def _start_fields(auth):
    return {
        "run_id": auth["run_id"], "reviewed_git_head": auth["reviewed_git_head"],
        "custodian_sha256": auth["custodian_sha256"], "roster_sha256": auth["roster_sha256"],
        "endpoint_policy_sha256": auth["endpoint_policy_sha256"],
        "operator_public_key_hex": auth["operator_public_key_hex"],
        "human_authorization_sha256": _digest(auth),
    }


def start_commitment(authorization, operator_key):
    """Produce the exact operator-signed message for the external witness."""
    _require(_public_key(operator_key) == authorization["operator_public_key_hex"])
    return _sign(_start_fields(authorization), operator_key)


def witness_scope(start):
    """The witness adds witnessed_at_utc and signs after checking the signed start."""
    return {**{k: v for k, v in start.items() if k not in ("signature_hex", "human_authorization_sha256")},
            "start_sha256": _digest(start)}


def _check_gate(scope, auth, start, witness, when):
    _require(_hex(auth["review_basis_sha256"]))
    issued, expires = auth["issued_at_utc"], auth["expires_at_utc"]
    _check_signed(auth, {
        **scope, "review_basis_sha256": auth["review_basis_sha256"],
        "issued_at_utc": issued, "expires_at_utc": expires,
    }, scope["human_public_key_hex"])
    _check_signed(start, _start_fields(auth), scope["operator_public_key_hex"])
    observed = witness["witnessed_at_utc"]
    _check_signed(witness, {**witness_scope(start), "witnessed_at_utc": observed},
                  scope["witness_public_key_hex"])
    _require(_timestamp(issued) <= _timestamp(observed) <= _timestamp(when) < _timestamp(expires),
             "invalid authorization interval")


def _body(scope, frame, auth, start, witness, began, finished, summary):
    return {
        **scope, "frame": frame, "human_authorization": auth, "start_commitment": start,
        "external_witness": witness, "started_at_utc": began, "finished_at_utc": finished,
        "envelope_isolation": dict(_ISOLATION), "unresolved_items": list(UNRESOLVED_ITEMS),
        "source_admission": "NONE", "census_execution": "HOLD", **summary,
    }


def _seal(body, key):
    return _sign({**body, "body_sha256": _digest(body)}, key)


def verify_export_sanitization(receipt, *, roster=None, human_auth_pubkey_hex=None,
                               witness_pubkey_hex=None, detached_signature=None):
    """Verify a canonical file or decoded record, including every scheduled attempt.

    The embedded keys attest internal consistency. Supply independent trust pins,
    the private roster and the detached signature to authenticate external inputs.
    """
    try:
        if type(receipt) is not dict:
            receipt = _canonical_object(receipt)
        raw = canonical_json(receipt)
        _require(json.loads(raw) == receipt)
        frame = receipt["frame"]
        attempts = len(receipt["observed_access_log"])
        max_wall = _validate_frame(frame, total_requests=attempts)
        scope = _scope(
            frame, receipt["roster_sha256"], receipt["reviewed_git_head"], receipt["run_id"],
            receipt["operator_public_key_hex"], receipt["human_public_key_hex"],
            receipt["witness_public_key_hex"], receipt["output_dir_sha256"],
        )
        if roster is not None:
            _require(roster.roster_sha256 == scope["roster_sha256"])
        if human_auth_pubkey_hex is not None:
            _require(scope["human_public_key_hex"] == human_auth_pubkey_hex)
        if witness_pubkey_hex is not None:
            _require(scope["witness_public_key_hex"] == witness_pubkey_hex)
        auth, start = receipt["human_authorization"], receipt["start_commitment"]
        witness = receipt["external_witness"]
        began, finished = receipt["started_at_utc"], receipt["finished_at_utc"]
        _check_gate(scope, auth, start, witness, began)
        started_dt, finished_dt = _timestamp(began), _timestamp(finished)
        expires_dt = _timestamp(auth["expires_at_utc"])
        _require(started_dt <= finished_dt <= expires_dt, "finish outside authorization interval")
        # Truncating both endpoints puts the duration strictly between elapsed ± 1.
        elapsed = (finished_dt - started_dt) // timedelta(seconds=1)
        _require(elapsed - 1 < max_wall, "signed wall budget exceeded")
        _require(_min_dispatch_seconds(attempts) < elapsed + 1,
                 "signed interval too short for dispatch schedule")
        window_end = _window_end(started_dt, expires_dt, max_wall)
        verify_access_log_and_summary(frame, receipt, finished_dt, roster=roster, window_end=window_end)
        summary = _replay(frame, receipt["observed_access_log"], receipt["stop_reason"], finished_dt,
                          window_end=window_end)
        body = _body(scope, frame, auth, start, witness, began, finished, summary)
        _check_signed(receipt, {**body, "body_sha256": _digest(body)}, scope["operator_public_key_hex"])
        if detached_signature is not None:
            _verify_signature(scope["operator_public_key_hex"], raw, detached_signature)
    except (KeyError, TypeError, IndexError, AttributeError, RecursionError, OverflowError):
        raise ValueError("invalid inventory schema") from None


_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_PROTECTED = frozenset({
    "workflow", "raw_cache", "custody", "protected", "protected_custody", ".git",
    "hegel machine", "stage1",
})


def _outside_custody(path):
    for component in path.parts:
        name = component.lower()
        _require(name not in _PROTECTED and name != ".."
                 and not name.startswith(("stage0_k0", "stage0_arena_")), "protected path")


@contextmanager
def _directory(path):
    """Pin each component, including ancestors, without following any links."""
    path = Path(path).absolute()
    _outside_custody(path)
    fd = os.open(path.anchor, _DIR_FLAGS)
    try:
        for component in path.parts[1:]:
            child = os.open(component, _DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read_signing_key(path):
    path = Path(path).absolute()
    _outside_custody(path)

    def check(info):
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == 32,
                 "invalid operator key file")

    with _directory(path.parent) as directory:
        before = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
        check(before)
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            opened = os.fstat(fd)
            check(opened)
            _require(os.path.samestat(before, opened))
            raw = os.read(fd, 33)
            check(os.fstat(fd))
            _require(len(raw) == 32)
            return Ed25519PrivateKey.from_private_bytes(raw)
        finally:
            os.close(fd)


def _reserve_outputs(directory, stack):
    names = ("inventory.json", "inventory.sig")
    for name in names:
        try:
            os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            continue
        raise ValueError("output already exists")
    files = []
    for name in names:
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=directory)
        files.append(stack.enter_context(os.fdopen(fd, "wb")))
    os.fsync(directory)
    return files


def _verify_checkout(head):
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), *args], stderr=subprocess.DEVNULL,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        )

    _require(git("rev-parse", "HEAD").strip() == head.encode("ascii"), "unreviewed HEAD")
    _require(not git("status", "--porcelain", "--untracked-files=normal"), "unclean checkout")
    relative = Path(__file__).resolve().relative_to(root)
    _require(_sha(git("show", f"{head}:{relative}")) == custodian_sha256())
    ruling = root / "workflow/05_handoff/attachments_turn17_cycle36/Hegel_Dual_T17_Independent_Ruling.md"
    _require(_sha(ruling.read_bytes()) == TURN17_RULING_SHA256, "ruling pin mismatch")
    ruling = root / "workflow/05_handoff/attachments_turn18_cycle37/Hegel_Dual_T18_Independent_Ruling.md"
    _require(_sha(ruling.read_bytes()) == TURN18_RULING_SHA256, "ruling pin mismatch")


def _build_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for option in ("roster-file", "reviewed-git-head", "run-id", "human-authorization-file",
                   "human-auth-pubkey-hex", "external-witness-file", "witness-pubkey-hex",
                   "signing-key", "output-dir"):
        parser.add_argument("--" + option, required=True)
    stage = "arguments"
    opened = False
    try:
        args = parser.parse_args(argv)
        stage = "roster"
        roster = load_roster(args.roster_file)
        frame = roster.public_frame()
        stage = "reviewed head"
        _require(_hex(args.reviewed_git_head, 40))
        stage = "operator signing key"
        key = _read_signing_key(args.signing_key)
        stage = "human authorization"
        auth = _canonical_object(Path(args.human_authorization_file).read_bytes())
        stage = "external witness"
        witness = _canonical_object(Path(args.external_witness_file).read_bytes())
        stage = "wall-clock guard"
        _require(threading.current_thread() is threading.main_thread())
        _require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0))
        stage = "output directory"
        with _directory(args.output_dir) as directory, ExitStack() as stack:
            stage = "scope and signed commitments"
            scope = _scope(frame, roster.roster_sha256, args.reviewed_git_head, args.run_id,
                           _public_key(key), args.human_auth_pubkey_hex, args.witness_pubkey_hex,
                           _directory_hash(directory))
            start = start_commitment(auth, key)
            _check_gate(scope, auth, start, witness, _utc_now())
            stage = "reviewed checkout"
            _verify_checkout(args.reviewed_git_head)
            stage = "exclusive output reservation"
            inventory, signature = _reserve_outputs(directory, stack)
            began = _utc_now()
            _check_gate(scope, auth, start, witness, began)
            stage = "single pass"
            opened = True
            transport = _Transport(roster, _build_opener(), _timestamp(auth["expires_at_utc"]))
            summary = _collect(frame, transport, started_at_utc=began)
            stage = "inventory verification"
            body = _body(scope, frame, auth, start, witness, began, _utc_now(), summary)
            raw = canonical_json(_seal(body, key))
            detached = key.sign(raw)
            verify_export_sanitization(
                raw, roster=roster, human_auth_pubkey_hex=args.human_auth_pubkey_hex,
                witness_pubkey_hex=args.witness_pubkey_hex, detached_signature=detached,
            )
            stage = "inventory persistence"
            for stream, data in ((inventory, raw), (signature, detached)):
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            print(canonical_json({
                "inventory_sha256": _sha(raw), "signature_sha256": _sha(detached),
                "body_sha256": _digest(body), "total_requests": summary["total_requests"],
                "stop_reason": summary["stop_reason"],
            }).decode("ascii"))
            return 0
    except SystemExit as exc:
        if exc.code:
            print("HOLD: invalid arguments, no access", file=sys.stderr)
        return exc.code
    except (OSError, ValueError, TypeError, KeyError, RecursionError, subprocess.SubprocessError):
        message = "pass stopped" if opened else "no access"
        print(f"HOLD: {stage} failed, {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
