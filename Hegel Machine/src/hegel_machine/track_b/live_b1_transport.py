"""Single-use B1 transport. Only the explicit execution path constructs a live adapter."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager, ExitStack, suppress
import base64
import codecs
import csv
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from decimal import Context, Decimal, InvalidOperation, localcontext
from email import errors as mime_errors, message_from_string, policy as mime_policy
from email.message import Message
from email.utils import quote
from enum import IntEnum
import fcntl
from fractions import Fraction
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import inspect
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import threading
import time
from types import SimpleNamespace
from typing import NamedTuple, Protocol
from urllib.parse import unquote_to_bytes
import warnings

import numpy as np
import pandas as pd

from . import bridge_replay
from .bridge_b255 import (
    C, ECHO_TOLERANCE, FLOORS, HEALTH, HOLDS, LEDS, PROTOCOL, ROW_METADATA, STANDARD_COLUMNS, STEP, TARGET, UPSTREAM,
    canonical, crossed, digest, finite as _bridge_finite, frame_map, groups, plans, require, score_b1,
)
from .bridge_eval import load_knots
from .bridge_ledger import bind_executable_commit, build_ledger
from .bridge_timing import BASE, CLEANUP, PREOPEN, STRESS, boundary, host_allowance, serialize
from .p0_closure import ARCHIVE_DIR, C3_V5_ARCHIVE_DIR, PILOT_DIR, SESSION_ID

GRANT_VERSION = "b1_live_grant_v1"
REVIEWED_OFFLINE_COMMIT = "27dd8fc1688cd2abcb02b12954fcbab0fabc4a40"
REVIEWED_OFFLINE_MANIFEST_SHA256 = "3ed264ce7eba8c0b01c60f073a31ec795f1a7c533fe680d608ecc9e13dcd4524"
INACTIVE_BRIDGE_LEDGER_SHA256 = "a74a2663015cb3753696fdf148f318f7bd60c76d5c99bbb472ef22f4bffea679"
EXECUTABLE_BUNDLE_SHA256 = "c9042218dd2b310a627c3bd1d0114bf10015698733bcc899e7bb6b1d7d3c2b0e"
P0_CLOSURE_SHA256 = "67a156f1edb27abd9ee2c9b9dd0cd3342c6a32c12fbbe01d9df42e83e4d8eff3"
P1_INACTIVE_SHA256 = "1f43a927236fcc50790456e94f8a501c989d09c67e0b4e6a783f0689ce1793d9"
B1_PLAN_SHA256 = "b4367d36d3fd93e4e2e4a2c799f18cd4d766207f60de9a418d58fa929c6c4c7a"
B1_WIRE_LIST_SHA256 = "fd5aed7ab1d2044108bdebd1354e802bb18bd4abe6e59fc9f376365e9336181e"
B1_SINGLE_WIRE_SHA256 = "27af6e4c61bd577f5ec43ef33358c664c2a40b9c6ca9288644d1d1131eaae6f8"
B1_FRAME_MAP_SHA256 = "b8d87ac3aa7bd624df952ed7ac72507a7bbf5600697b0352fb1deaab2e3bd618"

CHAMBER_ID, CONFIG, CONFIG_VERSION = "lt-aeon-dlpv", "standard", "1.1"
CHAMBER_MODEL, CHAMBER_MODE = "Light Tunnel Mk2", "interactive"
CODEBASE_VERSION = "181cb9027176ae615ad878ac1578ea156609f927"
SDK_VERSION = "1.0.0"
EXPECTED_INITIAL_WALLET, B1_GROSS_CAP, MIN_WALLET_AFTER = 458, 90, 368
B1_PRIOR_ATTEMPT_SESSION_ID, B1_PRIOR_ATTEMPT_NET_DEBIT = "63d78c6f-d57f-42f8-b8e4-a3f53466a521", 26
B1_MAX_CROSS_HOST_SKEW_S = 3.0
B1_REQUEST_HARD_CAP_S, B1_CLEANUP_RESERVE_S, B1_PREOPEN_S = 54., CLEANUP, PREOPEN
_TIMER_RESOLUTION_S = 1e-6  # ITIMER_REAL uses a microsecond timeval.
_TIMER_FLOOR = Decimal("0.000001")
_ENTRY_GUARD_S = 1e-3  # Leave room for the scalar checks and Python call itself.
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MIN_EPOCH = (datetime.min.replace(tzinfo=UTC) - _EPOCH).days * 86400
_EPOCH_LIMIT = (datetime.max.replace(tzinfo=UTC) - _EPOCH).days * 86400 + 86400
# Allow even the smallest finite float spelling, plus space for whole epoch seconds.
_DECIMAL_CONTEXT = Context(prec=384)
# Compare against the frozen bridge under its original decimal precision.
_BRIDGE_CONTEXT = Context(prec=28)
_DECIMAL_TOKEN = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_ISO_INSTANT = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2})(?::(\d{2})(?:[.,](\d+))?)?"
    r"(?:[Zz]|([+-])(\d{2})(?:(?P<sep>:?)(\d{2})(?:(?P=sep)(\d{2})(?:[.,](\d+))?)?)?)\Z",
    re.ASCII,
)
_BOOKED_END = "opening.started_on+booked_duration"
_DURATION_END = "opening.started_on+duration_seconds"
_ALTERNATE_DEADLINES = ("deadline_remaining_s", "expires_at")
_HANDLE_DEADLINES = (*_ALTERNATE_DEADLINES, "expires_on")
_RELATIVE_DEADLINES = ("deadline_remaining_s", "opening.deadline_remaining_s")
DEFAULT_CAMPAIGN_DIR = PILOT_DIR / "bridge_b255_live_b1_r2"
_CALIBRATION = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
_CODE_ROOT = Path(__file__).absolute().parents[3]
_CODE = ("src/hegel_machine/track_b/live_b1_transport.py", "scripts/track_b/run_b1_live.py")
_HOLDS = dict(HOLDS, b2_to_b4_held=True, p1_held=True)
_DEVICE = dict(chamber_id=CHAMBER_ID, config=CONFIG, config_version=CONFIG_VERSION, model=CHAMBER_MODEL)
_FIXED = dict(
    version=GRANT_VERSION, bridge_protocol="TRACKB-BRIDGE-B255-v1", block="B1", authorized=True,
    reviewed_offline_commit=REVIEWED_OFFLINE_COMMIT,
    reviewed_offline_manifest_sha256=REVIEWED_OFFLINE_MANIFEST_SHA256,
    inactive_bridge_ledger_sha256=INACTIVE_BRIDGE_LEDGER_SHA256,
    executable_bundle_sha256=EXECUTABLE_BUNDLE_SHA256,
    p0_closure_sha256=P0_CLOSURE_SHA256, p1_inactive_sha256=P1_INACTIVE_SHA256,
    plan_sha256=B1_PLAN_SHA256, wire_list_sha256=B1_WIRE_LIST_SHA256,
    single_request_wire_sha256=B1_SINGLE_WIRE_SHA256, frame_map_sha256=B1_FRAME_MAP_SHA256,
    **_DEVICE, mode=CHAMBER_MODE, codebase_version=CODEBASE_VERSION, sdk_version=SDK_VERSION,
    expected_initial_wallet=EXPECTED_INITIAL_WALLET, permitted_gross=B1_GROSS_CAP,
    min_wallet_after=MIN_WALLET_AFTER, max_bookings=1, max_requests=1, max_retries=0,
    allow_purchases=False, allow_reserve=False, allow_transfers=False, allow_refund_reuse=False,
    allow_successors=False,
)
_VARIABLE = {"operator_authorization_ref", "live_b1_code_sha256", "host_allowance_s", "cross_host_skew_s",
             "output_dir", "campaign_dir", "approved_transport_commit",
             "readback_and_start_positions_confirmed", "readback_and_start_positions_evidence",
             "expires_utc", "provider_limits_confirmed", "provider_limits_evidence", "grant_sha256"}
_HOLD = "HOLD: provider admission for 162 ops / 38 MSR / 228 rows is not confirmed"
_CONSUMED = "B1 authority slot already consumed; zero retries and zero reuse"


@contextmanager
def _directory(path, *, create=False):
    """Walk from the root, never following a symlink in any component."""
    path = Path(path).absolute()
    require(".." not in path.parts, "unsafe path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                else:
                    os.fsync(fd)
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read_at(fd, name):
    require(Path(name).name == name, "unsafe filename")
    entry = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(entry, "rb") as stream:
        info = os.fstat(entry)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "expected regular private file")
        return stream.read()


def _read_path(path):
    path = Path(path)
    with _directory(path.parent) as fd:
        return _read_at(fd, path.name)


def _write_at(fd, name, data, *, append=False):
    flags = os.O_WRONLY | os.O_NOFOLLOW | (os.O_APPEND if append else os.O_CREAT | os.O_EXCL)
    entry = os.open(name, flags, 0o600, dir_fd=fd)
    with os.fdopen(entry, "ab" if append else "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(entry)
    os.fsync(fd)


def _unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "duplicate JSON key")
    return obj


def compute_live_b1_code_hashes():
    return {name: sha256(_read_path(_CODE_ROOT / name)).hexdigest() for name in _CODE}


def build_b1_grant_template(*, operator_authorization_ref="", expires_utc="", output_dir="b1",
                            host_allowance_s=1.0, cross_host_skew_s=0.0,
                            provider_limits_evidence="", campaign_dir=None):
    """Return an inactive template. No login, file creation or authority."""
    template = dict(_FIXED, authorized=False, provider_limits_confirmed=False,
                    campaign_dir=str(Path(campaign_dir or DEFAULT_CAMPAIGN_DIR).resolve()),
                    approved_transport_commit="", readback_and_start_positions_confirmed=False,
                    readback_and_start_positions_evidence="",
                    provider_limits_evidence=provider_limits_evidence, output_dir=output_dir,
                    live_b1_code_sha256=compute_live_b1_code_hashes(), host_allowance_s=host_allowance_s,
                    cross_host_skew_s=cross_host_skew_s,
                    operator_authorization_ref=operator_authorization_ref, expires_utc=expires_utc)
    return dict(template, grant_sha256=digest(template))


def _clean_text(text, limit):
    # isprintable also excludes Unicode format controls and line separators.
    return type(text) is str and 1 <= len(text) <= limit and text == text.strip() and text.isprintable()


def _affirmative(text, patterns):
    # A scope check on a human attestation. Its authenticity requires independent review.
    negative = (
        r"\b(?:not|no|unconfirmed|unknown|pending|denied|refused|unverified|cannot|can['’]t|won['’]t|"
        r"declined|rejected|unsupported|insufficient|exceeds|blocked|unable|failed|fail|hold|without|"
        r"uncertain|unavailable|missing|incorrect|false|nonzero|unproven|invalid|unreviewed|"
        r"unapproved|incompatible|unclear|isn['’]t|wasn['’]t|aren['’]t|doesn['’]t|never)\b")
    return (_clean_text(text, 1024) and all(re.search(pattern, text, re.I) for pattern in patterns)
            and not re.search(negative, text, re.I))


def _admission_evidence(text):
    return _affirmative(text, (
        r"\b162\s*(?:ops|operations)\b", r"\b38\s*MSR\b", r"\b228\s*rows\b",
        r"(?:up to|max(?:imum)?(?: of)?|<=|≤)\s*13\b", r"\b(?:one|1|single)\s+request\b",
    ))


def _start_evidence(text):
    if not _affirmative(text, (r"\bstandard\b", r"\bv?1\.1\b(?!\.\d)", r"\breadback\b")):
        return False
    if not re.search(r"\bpol_[12]\b", text, re.I):
        return bool(re.search(r"\bzero (?:start|initial) positions\b", text, re.I))
    return all(len(re.findall(rf"\bpol_{i}\b", text, re.I)) == 1
               and re.search(rf"\bpol_{i}\s*=\s*0(?:\.0+)?\b(?!\.\d)", text, re.I)
               for i in (1, 2))


def _safe_segment(name):
    return (type(name) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name)
            and ".." not in name and name != "campaign.lock" and not name.startswith("transition-"))


def validate_b1_grant(grant, *, now_utc=None, expected_code_hashes=None, allow_unconfirmed_limits=False):
    require(type(grant) is dict and all(type(k) is str for k in grant)
            and grant.keys() == _FIXED.keys() | _VARIABLE, "invalid B1 grant fields")
    for key, expected in _FIXED.items():
        require(type(grant[key]) is type(expected) and grant[key] == expected, f"invalid B1 grant {key}")
    confirmed, evidence = grant["provider_limits_confirmed"], grant["provider_limits_evidence"]
    if allow_unconfirmed_limits is not True and (confirmed is not True or not _admission_evidence(evidence)):
        raise PermissionError(_HOLD)
    require(type(confirmed) is bool and _clean_text(evidence, 1024), "invalid provider attestation")
    require(grant["readback_and_start_positions_confirmed"] is True
            and _start_evidence(grant["readback_and_start_positions_evidence"]),
            "missing standard 1.1 readback and zero start evidence")
    commit, root = grant["approved_transport_commit"], grant["campaign_dir"]
    require(type(commit) is str and re.fullmatch(r"[0-9a-f]{40}", commit)
            and commit != REVIEWED_OFFLINE_COMMIT, "invalid approved transport commit")
    require(_clean_text(root, 4096) and Path(root).is_absolute() and ".." not in Path(root).parts
            and str(Path(root).resolve()) == root, "invalid B1 campaign directory")
    ref = grant["operator_authorization_ref"]
    require(_clean_text(ref, 256), "invalid authorization reference")
    expected = compute_live_b1_code_hashes() if expected_code_hashes is None else expected_code_hashes
    hashes = grant["live_b1_code_sha256"]
    require(type(hashes) is dict and hashes.keys() == set(_CODE)
            and all(type(k) is str and type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v)
                    for k, v in hashes.items()) and hashes == expected, "changed B1 code")
    require(_safe_segment(grant["output_dir"]), "unsafe B1 output")
    expires = grant["expires_utc"]
    require(type(expires) is str and _utc(expires) > _utc(datetime.now(UTC) if now_utc is None else now_utc),
            "expired B1 grant")
    host = grant["host_allowance_s"]
    require(type(host) in (float, int) and 1. <= host <= 3. and finite(host), "invalid host allowance")
    skew = grant["cross_host_skew_s"]
    require(type(skew) in (float, int) and 0. <= skew <= B1_MAX_CROSS_HOST_SKEW_S and finite(skew),
            "invalid cross-host clock skew")
    require(type(grant["grant_sha256"]) is str and grant["grant_sha256"] ==
            digest({k: v for k, v in grant.items() if k != "grant_sha256"}), "changed B1 grant")
    boundary("B1", 0, elapsed=0., deadline_remaining=90., host_bound=host, boot_complete=False)
    return grant


def read_b1_grant(path, *, check_code_hashes=True):
    grant = json.loads(_read_path(path), object_pairs_hook=_unique)
    expected = grant.get("live_b1_code_sha256") if not check_code_hashes and type(grant) is dict else None
    return validate_b1_grant(grant, expected_code_hashes=expected)


def _plan():
    schedule = plans()["B1"]
    steps, = schedule
    wire = serialize(steps)
    groups = [key for op, key, _ in steps if op == "MSR"]
    frames = frame_map("B1")
    require(Counter(step[0] for step in steps) == {"SET": 124, "MSR": 38}
            and max(groups) == 13 and sum(groups) == len(frames) == 228
            and digest(schedule) == B1_PLAN_SHA256 and digest([wire]) == B1_WIRE_LIST_SHA256
            and digest(wire) == B1_SINGLE_WIRE_SHA256 and digest(frames) == B1_FRAME_MAP_SHA256,
            "B1 plan, wire or frame map changed")
    return steps, wire


def _verify_transport_commit(grant):
    """Bind the reviewed revision and both working files without changing the checkout."""
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=_CODE_ROOT,
                                       stderr=subprocess.DEVNULL, env=dict(os.environ, GIT_NO_LAZY_FETCH="1"))

    commit = grant["approved_transport_commit"]
    try:
        require(git("rev-parse", "HEAD").strip() == commit.encode(), "unapproved transport HEAD")
        for name in _CODE:
            blob = git("show", f"{commit}:Hegel Machine/{name}")
            require(sha256(blob).hexdigest() == grant["live_b1_code_sha256"][name],
                    "transport differs from approved commit")
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("cannot verify approved transport commit") from None


def verify_b1_offline_preflight(grant):
    validate_b1_grant(grant)
    _verify_transport_commit(grant)
    require(version("causalchamber") == SDK_VERSION and PROTOCOL == _FIXED["bridge_protocol"],
            "changed protocol or SDK")
    ledger = build_ledger()
    require(len(ledger["source_sha256"]) == 14 and ledger["executable_bundle_sha256"] == EXECUTABLE_BUNDLE_SHA256
            and ledger["p0_closure_sha256"] == P0_CLOSURE_SHA256 and ledger["p1_inactive_sha256"] == P1_INACTIVE_SHA256
            and digest(ledger) == INACTIVE_BRIDGE_LEDGER_SHA256
            and digest(bind_executable_commit(ledger, REVIEWED_OFFLINE_COMMIT)) == REVIEWED_OFFLINE_MANIFEST_SHA256,
            "changed offline predecessor")
    _plan()
    return ledger


def finite(value):
    """The JSON decoder can return integers outside the bridge's float range."""
    try:
        return _bridge_finite(value)
    except OverflowError:
        return False


def _integer(value):
    return type(value) is int and finite(value)


def _identifier(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value) is not None


def _transactions(rows):
    """Project at the trust boundary. Never keep provider notes, names or account fields."""
    require(type(rows) is list, "invalid transaction history")
    projected = []
    for row in rows:
        if type(row) is not dict:
            projected.append({"kind": None})
            continue
        item = {k: row[k] if _integer(row[k]) else None for k in ("amount", "balance_after") if k in row}
        for key in ("kind", "transaction_id"):
            if key in row:
                value = row[key]
                valid = _identifier(value) or (key == "transaction_id" and _integer(value))
                item[key] = value if valid else None
        if "session_id" in row:
            # A top-up may carry JSON null. Keep a malformed ID distinct
            # across repeated projection without retaining its contents.
            value = row["session_id"]
            item["session_id"] = value if value is None or _identifier(value) else ""
        projected.append(item)
    return projected


def _transaction_ids(rows):
    # Preserve malformed fields for diagnostics, but never use such a row
    # as authority, even in the retained suffix of the transaction window.
    require(all(type(r) is dict and "kind" in r and "amount" in r
                and _identifier(r["kind"]) and _integer(r["amount"])
                and ("balance_after" not in r or _integer(r["balance_after"]))
                and ("transaction_id" not in r or _identifier(r["transaction_id"]) or _integer(r["transaction_id"]))
                and ("session_id" not in r or r["session_id"] is None or _identifier(r["session_id"]))
                for r in rows),
            "invalid transaction fields")
    ids = [r["transaction_id"] for r in rows if "transaction_id" in r]
    require(len(set(map(str, ids))) == len(ids), "duplicate transaction ID")
    return ids


def _prior_ids(prior):
    require(len(prior) <= 20, "oversized transaction history")
    if prior and "balance_after" in prior[0]:
        require(prior[0]["balance_after"] == EXPECTED_INITIAL_WALLET, "inconsistent preflight balance")
    return _transaction_ids(prior)


def _fresh(prior, current):
    """The SDK returns a newest-first window. Only its oldest suffix can roll off."""
    old_ids = set(map(str, _prior_ids(prior)))
    require(len(prior) <= len(current) <= 20, "invalid transaction window")
    _transaction_ids(current)
    k = 0
    for row in current:
        if "transaction_id" not in row or str(row["transaction_id"]) in old_ids:
            break
        require("balance_after" in row, "missing fresh transaction balance")
        k += 1
    retained = prior[:len(current) - k] if len(current) == 20 else prior
    require(current[k:] == retained, "discontinuous transaction window")
    return current[:k]


def _new_session_id(value, prior):
    return _identifier(value) and value != SESSION_ID and all(r.get("session_id") != value for r in prior)


def _exact_decimal(operation):
    """Isolate timing and evidence arithmetic from the caller's decimal settings."""
    @wraps(operation)
    def exact(*args, **kwargs):
        with localcontext(_DECIMAL_CONTEXT):
            return operation(*args, **kwargs)
    return exact


def _microseconds(digits):
    require(not digits[6:].strip("0"), "unsupported B1 timestamp precision")
    return int(digits[:6].ljust(6, "0"))


def _utc(value):
    """Validate complete instants before datetime can normalize a malformed offset."""
    stamp = value
    if isinstance(value, str):
        match = _ISO_INSTANT.fullmatch(value)
        require(match is not None, "invalid B1 timezone-aware instant")
        year, month, day, hour, minute, second, fraction, sign, oh, _, om, os_, ofrac = match.groups("0")
        require(int(oh) < 24 and int(om) < 60 and int(os_) < 60, "invalid B1 UTC offset")
        offset = timedelta(hours=int(oh), minutes=int(om), seconds=int(os_), microseconds=_microseconds(ofrac))
        stamp = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second),
                         _microseconds(fraction), tzinfo=timezone(-offset if sign == "-" else offset))
    require(isinstance(stamp, datetime) and stamp.tzinfo is not None and stamp.utcoffset() is not None,
            "timezone-aware instant required")
    try:
        return stamp.astimezone(UTC)
    except OverflowError as exc:
        raise ValueError("out-of-range B1 timestamp") from exc


@_exact_decimal
def _json_timestamp(value, *, allow_zero=False):
    """Project exact JSON seconds without rounding a fractional token through binary64."""
    if finite(value):
        # Keep ordinary numbers, including invalid numeric evidence, for diagnostics.
        return value
    if type(value) is str and _DECIMAL_TOKEN.fullmatch(value):
        try:
            value = Decimal(value)
        except InvalidOperation:
            return None
    if (not isinstance(value, Decimal) or not value.is_finite()
            or not 0 <= value < _EPOCH_LIMIT or (not allow_zero and not value)):
        return None
    # Reject unsupported precision before adding whole seconds could erase a digit.
    if value.as_tuple().exponent < -(_DECIMAL_CONTEXT.prec - 16):
        return None
    number = float(value)
    if math.isfinite(number) and Decimal(str(number)) == value:
        return number
    return str(value.normalize())


def _config_version(value):
    # Numeric 1.10 and 1.1 denote the same version even after exact decoding.
    return _json_timestamp(value) if isinstance(value, Decimal) else value


def _session_identity(row):
    if type(row) is not dict:
        return {"session_id": None}
    identity = {key: row[key] if _identifier(row[key]) else None
                for key in ("session_id", "chamber_id", "chamber_config") if key in row}
    for key in ("chamber_model", "config_version", "codebase_version"):
        if key in row:
            value = row[key]
            if key == "config_version":
                value = _config_version(value)
            valid = _clean_text(value, 128) or (key == "config_version" and finite(value))
            identity[key] = value if valid else None
    return identity


@_exact_decimal
def _session_timing(row):
    """Keep exact timing fields and explicit invalid markers at every observation."""
    if type(row) is not dict:
        return {"started_on": None}
    timing = {key: _json_timestamp(row[key]) for key in ("started_on", "expires_on") if key in row}
    if "duration_seconds" in row:
        duration = row["duration_seconds"]
        timing["duration_seconds"] = duration if finite(duration) else None
    for key in _ALTERNATE_DEADLINES:
        if key in row:
            raw = row[key]
            if key == "expires_at" and type(raw) is str and not _DECIMAL_TOKEN.fullmatch(raw):
                try:
                    _utc(raw)
                except (ValueError, OverflowError):
                    raw = None
                timing[key] = raw
            else:
                timing[key] = _json_timestamp(raw)
    return timing


def _opening_timing(row):
    return _session_timing(row)


def _session_observation(row):
    return {**_session_identity(row), **_session_timing(row)}


def _project_account_snapshot(account):
    require(type(account) is dict, "invalid provider account")
    sessions, experiments = account.get("sessions"), account.get("experiments")
    require(type(sessions) is list and type(experiments) is list, "invalid provider activity")
    wallet = account.get("wallet")
    credits = wallet.get("credits") if type(wallet) is dict else None
    fields = ("experiment_id", "chamber_id", "status")
    return dict(wallet_credits=credits if _integer(credits) else None,
                active_sessions=[_session_observation(s) for s in sessions],
                active_experiments=[{k: e[k] if type(e) is dict and _identifier(e.get(k)) else None
                                     for k in fields} for e in experiments])


def _account_agrees(sdk, wire):
    def agrees(key, value, exact):
        # A content reader can have rounded a fractional JSON token to binary64.
        return value == exact or (
            key in ("started_on", "expires_on", *_ALTERNATE_DEADLINES)
            and type(value) is float and type(exact) is str and _json_timestamp(exact) == exact
            and float(Decimal(exact)) == value)

    sessions, observed = sdk["active_sessions"], wire["active_sessions"]
    return (sdk["wallet_credits"] == wire["wallet_credits"]
            and sdk["active_experiments"] == wire["active_experiments"]
            and len(sessions) == len(observed)
            and all(row.keys() == source.keys() and all(agrees(k, row[k], v) for k, v in source.items())
                    for row, source in zip(sessions, observed)))


@_exact_decimal
def _valid_session_timing(timing):
    duration = timing.get("duration_seconds", B1_GROSS_CAP)
    if type(duration) is not int or duration != B1_GROSS_CAP:
        return False
    try:
        start = _utc_epoch(_json_timestamp(timing["started_on"])) if "started_on" in timing else None
        if start is not None and start <= 0:
            return False
        if "expires_on" in timing and _utc_epoch(_json_timestamp(timing["expires_on"])) <= (start or 0):
            return False
        for key in _ALTERNATE_DEADLINES:
            if key in timing:
                end = _deadline_instant(key, timing[key], None)
                if end is not None and start is not None and end <= start:
                    return False
    except (ValueError, OverflowError):
        return False
    return True


def _identity_agrees(identity, session_id):
    expected = dict(session_id=session_id, chamber_id=CHAMBER_ID, chamber_config=CONFIG,
                    chamber_model=CHAMBER_MODEL, config_version=CONFIG_VERSION, codebase_version=CODEBASE_VERSION)
    return all(value is not None and expected.get(key) == (str(value) if key == "config_version" else value)
               for key, value in identity.items())


def _opening_agrees(identity, timing, session_id):
    return _identity_agrees(identity, session_id) and _valid_session_timing(timing)


def _active_agrees(row, session_id):
    return (type(row) is dict and row.get("session_id") == session_id and row.get("chamber_id") == CHAMBER_ID
            and _opening_agrees(_session_identity(row), _session_timing(row), session_id))


def _project_stop_response(raw):
    """Keep explicit invalid fields as null so they cannot look like omitted evidence."""
    if raw is None:
        return None
    result = _session_observation(raw)
    if type(raw) is not dict:
        return result
    for key in ("refund", "unused_seconds"):
        if key in raw:
            value = raw[key]
            if key == "unused_seconds":
                result[key] = _json_timestamp(value, allow_zero=True)
            else:
                result[key] = value if finite(value) else None
    return result


def _combined_timing(opening, *observations):
    # Only the booking fields are invariant. Each alternate deadline is
    # evaluated at its own observation in _session_bounds.
    if type(opening) is not dict:
        return None
    combined = {}
    for row in (opening, *observations):
        if row is None:
            continue
        if type(row) is not dict or not _valid_session_timing(row):
            return None
        for key in ("started_on", "expires_on", "duration_seconds"):
            if key in row and combined.setdefault(key, row[key]) != row[key]:
                return None
    return combined if _valid_session_timing(combined) else None


@_exact_decimal
def _stop_agrees(stop, session_id, refund, opening_timing, http_stop_response=None):
    """Neither an omitted SDK echo nor a conversion can weaken the HTTP evidence."""
    if _combined_timing(opening_timing, stop, http_stop_response) is None:
        return False
    if stop is not None and http_stop_response is not None and any(
            stop[key] != http_stop_response[key] for key in stop.keys() & http_stop_response.keys()):
        return False
    for echo in (stop, http_stop_response):
        if echo is None:
            continue
        unused = _json_timestamp(echo.get("unused_seconds", refund), allow_zero=True)
        if (unused is None or not _identity_agrees(_session_identity(echo), session_id)
                or type(echo.get("refund", refund)) is not int or echo.get("refund", refund) != refund):
            return False
        unused = _decimal_seconds(unused)
        if not 0 <= unused <= B1_GROSS_CAP or math.floor(unused) != refund:
            return False
    return True


def _recovery_agrees(observation, session_id, fresh):
    if observation is None:
        return True
    if type(observation) is not dict or observation.get("errors") != {}:
        return False
    active = observation.get("active_sessions")
    count = observation.get("active_experiment_count")
    wallet = observation.get("wallet_credits")
    if (type(count) is not int or count != 0 or type(active) is not list or len(active) > 1
            or type(wallet) is not int or not MIN_WALLET_AFTER <= wallet <= EXPECTED_INITIAL_WALLET
            or observation.get("stopped_session_id") not in (None, session_id)):
        return False
    if active and not _active_agrees(active[0], session_id):
        return False
    # The newest-first recovery prefix can only grow at its head before postflight.
    try:
        observed = _transactions(observation.get("fresh_transactions"))
    except ValueError:
        return False
    if not observed:
        return wallet == EXPECTED_INITIAL_WALLET and not active
    return observed == fresh[-len(observed):] and observed[0].get("balance_after") == wallet


def reconcile_b1_transactions(preflight_transactions, transactions, *, wallet_after, session_id=None,
                              opening_refused=False, active_sessions=None, opening_uncertain=False,
                              active_experiments=None, stop_response=None, http_stop_response=None,
                              recovery_observation=None, opening_timing=None, opening_identity=None):
    """Financial reconciliation never releases the slot, even for a full refund."""
    before, cap = EXPECTED_INITIAL_WALLET, B1_GROSS_CAP
    after = wallet_after if _integer(wallet_after) else None
    audit = dict(**_HOLDS, matched=False, wallet_before=before, wallet_after=after,
                 session_id=session_id if _identifier(session_id) else None,
                 charge=None, refund=None, net_debit=None, transactions=[],
                 opening_refused=opening_refused is True,
                 opening_uncertain=opening_uncertain is True or recovery_observation is not None)
    # For a lost handle the session ID is unknown until the entire fresh
    # transaction prefix proves a unique charge and any matching refund.
    discover = session_id is None and opening_refused is False
    if discover or not _opening_agrees(opening_identity or {}, opening_timing or {}, session_id):
        audit["opening_uncertain"] = True
    try:
        prior, current = _transactions(preflight_transactions), _transactions(transactions)
        fresh = _fresh(prior, current)
    except ValueError:
        return audit
    audit["transactions"] = fresh
    if (type(opening_refused) is not bool or type(opening_uncertain) is not bool
            or after is None or not MIN_WALLET_AFTER <= after <= before):
        return audit
    idle = all(rows is None or (type(rows) is list and not rows) for rows in (active_sessions, active_experiments))
    if opening_refused:
        if (idle and not audit["opening_uncertain"] and session_id is stop_response is http_stop_response is None
                and not fresh and after == before):
            audit.update(matched=True, charge=0, refund=0, net_debit=0)
        return audit
    # Preserve a complete ledger delta independently of attribution, activity
    # and stop evidence. Only a consistent session can be marked matched.
    observed_id = fresh[-1].get("session_id") if fresh else None
    if not _new_session_id(observed_id, prior) or any(row.get("session_id") != observed_id for row in fresh):
        return audit
    debit = before - after
    refund = cap - debit
    if len(fresh) != (2 if refund > 0 else 1):
        return audit
    charge = fresh[-1]
    if (charge["kind"] == "charge" and charge["amount"] == -cap
            and charge["balance_after"] == MIN_WALLET_AFTER
            and (refund == 0 or (fresh[0]["kind"] in ("reconciliation", "refund")
                                 and fresh[0]["amount"] == refund and fresh[0]["balance_after"] == after))):
        audit.update(charge=cap, refund=refund, net_debit=debit)
        if (idle and (discover or observed_id == session_id)
                and _opening_agrees(opening_identity or {}, opening_timing or {}, observed_id)
                and _recovery_agrees(recovery_observation, observed_id, fresh)
                and _stop_agrees(stop_response, observed_id, refund, opening_timing or {}, http_stop_response)):
            audit.update(matched=True, opening_uncertain=False, session_id=observed_id)
    return audit


class B1TransportAdapter(Protocol):
    deadline_ts: float
    cleanup_ts: float

    def clock(self) -> float: ...
    def utc_now(self) -> datetime: ...
    def account_snapshot(self) -> dict: ...
    def transactions(self) -> list[dict]: ...
    def inspect_chamber(self, chamber_id: str, config: str) -> dict: ...
    def open_session(self, chamber_id: str, config: str, duration: int): ...
    def stop_session(self, session_id: str) -> dict | None: ...
    def submit_batch(self, batch) -> object: ...


def _check_device(info):
    expected = dict(_DEVICE, mode=CHAMBER_MODE, chamber_state="ready", idle=True)
    require(type(info) is dict and all(type(info.get(k)) is type(v) and info[k] == v for k, v in expected.items())
            and info.get("codebase_version") in (None, CODEBASE_VERSION), "B1 chamber not ready or changed")
    if "positions_verified" in info:
        require(type(info["positions_verified"]) is bool, "invalid position observation")
        expected["positions_verified"] = info["positions_verified"]
    return dict(expected, codebase_version=info.get("codebase_version"))


def _project_chamber_inspection(info):
    require(any(c["chamber_config"] == CONFIG
                and str(_config_version(c["config_version"])) == CONFIG_VERSION
                for c in info["configs"]), "missing B1 configuration")
    inspection = dict(chamber_id=info["chamber_id"], config=CONFIG, config_version=CONFIG_VERSION,
                      model=info["chamber_model"], mode=info["mode"], chamber_state=info["chamber_state"],
                      idle=info["session"] is None, codebase_version=info.get("codebase_version"))
    if "positions_verified" in info:
        inspection["positions_verified"] = info["positions_verified"]
    return _check_device(inspection)


def _position_evidence(grant, inspection):
    confirmed = grant["readback_and_start_positions_confirmed"]
    return dict(grant_confirmed=confirmed,
                grant_evidence_sha256=digest(grant["readback_and_start_positions_evidence"]),
                inspection_positions_verified=inspection.get("positions_verified"),
                effective_positions_verified=bool(confirmed and inspection.get("positions_verified", True)))


def _claim_cleanup(adapter):
    """The handle and recovery-by-ID paths share a single stop attempt."""
    require(not getattr(adapter, "_cleanup_attempted", False), "invalid B1 cleanup")
    adapter._cleanup_attempted = True


class _LiveSession:
    """Keep the underlying SDK session and its unbounded stop out of the runner."""

    def __init__(self, adapter, session, opening_timing=None, opening_identity=None, opening_received=None):
        self._adapter, self._session = adapter, session
        self.opening_identity = opening_identity or {}
        self.opening_timing = opening_timing or {}
        self.opening_received = opening_received
        if "expires_on" in self.opening_timing:
            self.expires_on = self.opening_timing["expires_on"]

    def __getattr__(self, key):
        if key in (*_DEVICE, "session_id", "codebase_version", "deadline_remaining_s", "expires_at", "expires_on"):
            return getattr(self._session, key)
        raise AttributeError(key)

    def new_batch(self):
        return self._session.new_batch()

    def stop(self):
        _claim_cleanup(self._adapter)
        return _project_stop_response(self._adapter.call(self._session.stop, cleanup=True))


class _Redirect(Exception):
    """Keep only the status. SDK 1.0.0 rewrites Requests exceptions to LabError(1)."""

    def __init__(self, status):
        self.status = status


def _bounded_timeout(timeout, remaining):
    """Keep any shorter Requests connect, read or total limit."""
    from requests.adapters import TimeoutSauce

    def bound(value):
        return remaining if value is None else min(value, remaining)

    if isinstance(timeout, tuple):
        return tuple(map(bound, timeout))
    if isinstance(timeout, TimeoutSauce):
        timeout = timeout.clone()
        timeout.total = bound(timeout.total)
        return timeout
    return bound(timeout)


def _http_countdown(*, interrupted_read, clock, deadline):
    if not interrupted_read:
        return signal.getitimer(signal.ITIMER_REAL)[0]
    # A timer inspection itself failed during known-handle recovery.
    # setitimer returns the previous countdown atomically. Never send on
    # a spent timer or extend a shorter guard to authorize the request.
    left = deadline - clock()
    if not _TIMER_RESOLUTION_S < left <= 1.:
        return 0.
    before = time.monotonic()
    previous, _ = signal.setitimer(signal.ITIMER_REAL, left)
    if not previous > 0:
        return 0.
    if previous < left:
        # ITIMER_REAL can have advanced farther than the adapter clock.
        # Charge the whole inspection against its shorter prior reading
        # and leave installation slack before checking the guard again.
        remaining = previous - (time.monotonic() - before)
        left = remaining - min(1e-3, remaining * .01)
        if not left > _TIMER_RESOLUTION_S:
            return 0.
        _check_watchdog()
        active, _ = signal.setitimer(signal.ITIMER_REAL, left)
        if not active >= left or time.monotonic() - before + left > previous:
            return 0.
    return left


def _buffered_body(response):
    """Snapshot only completed Requests bytes, without triggering a body read."""
    if (getattr(response, "_content_consumed", False)
            and isinstance(getattr(response, "_content", None), (bytes, bytearray))):
        return bytes(response._content), getattr(response, "encoding", None)
    return None


def _reject_json_constant(token):
    raise ValueError("invalid B1 JSON constant")


@_exact_decimal
def _decode_opening_json(raw, encoding):
    if encoding is not None and (not isinstance(encoding, str) or codecs.lookup(encoding).name != "utf-8"):
        raise ValueError("expected UTF-8 B1 JSON")
    try:
        return json.loads(raw.decode("utf-8"), parse_float=Decimal, parse_constant=_reject_json_constant,
                          object_pairs_hook=_unique)
    except (InvalidOperation, RecursionError) as exc:
        raise ValueError("invalid B1 JSON") from exc


_JSON_CAPTURE_LIMIT = 1 << 20  # Per streamed reply. Never spool provider bodies to disk.


def _raw_told(raw):
    """Wire bytes consumed, where the parser exposes a counter."""
    unavailable = (AttributeError, OSError, TypeError, ValueError, NotImplementedError)
    with suppress(*unavailable):
        position = raw.tell()
        if type(position) is int:
            return position
    with suppress(*unavailable):
        position = raw._fp_bytes_read
        if type(position) is int:
            return position
    return None


def _header_tokens(source, name):
    headers = getattr(source, "headers", None)
    if not isinstance(headers, Mapping):
        return
    # Iterating items on a Requests mapping would also look up unrelated
    # fields, including Content-Type before the CSV reader takes custody.
    for key in headers:
        if key.lower() == name:
            value = headers[key]
            for token in value.split(",") if isinstance(value, str) else ("",):
                yield token.strip(" \t")


def _declared_content_length(response, raw):
    """Reconcile repeated fields and both header views. -1 denotes invalid framing."""
    length = None
    for source in (raw, response):
        for token in _header_tokens(source, "content-length"):
            if not re.fullmatch(r"[0-9]+", token):
                return -1
            try:
                value = int(token)
            except ValueError:
                return -1
            if length is not None and length != value:
                return -1
            length = value
    return length


def _invalid_transfer_encoding(response, raw):
    """Each declared list must describe exactly the one layer the parser removes."""
    declared = False
    for source in (raw, response):
        tokens = [token.lower() for token in _header_tokens(source, "transfer-encoding")]
        if tokens:
            if tokens != ["chunked"]:
                return True
            declared = True
    return declared and (not getattr(raw, "chunked", False)
                         or _declared_content_length(response, raw) is not None)


def _invalid_stream_origin(response, *, cache_only=False):
    raw = getattr(response, "raw", None)
    # read_chunked can consume a whole chunk without advancing tell().
    if getattr(raw, "chunked", False) and (getattr(raw, "chunk_left", None) is not None
                                         or getattr(getattr(raw, "_fp", None), "chunk_left", None) is not None):
        return True
    if ((_raw_told(raw) or 0) > 0 or getattr(raw, "_decoded_buffer", None)
            or getattr(raw, "_uncached_read_occurred", False) or getattr(raw, "_decoder", None) is not None
            or getattr(raw, "_has_decoded_content", False)):
        return True
    try:
        remaining = raw.length_remaining
    except AttributeError:
        # A CSV iterator without parser metadata can expose a lazy MIME
        # header property. Leave it untouched until unfinished() checks both
        # views with the delivered bytes already in custody.
        if cache_only and isinstance(inspect.getattr_static(raw, "headers", None), property):
            return _invalid_transfer_encoding(response, None)
        return _invalid_transfer_encoding(response, raw)
    # urllib3 can treat a malformed length as unknown. Reject that
    # declaration even when the parser has no remaining count to compare.
    declared = _declared_content_length(response, raw)
    return (_invalid_transfer_encoding(response, raw) or declared == -1
            or (declared is not None and remaining is not None and declared != remaining))


def _content_codings(raw):
    return [token.lower() for token in _header_tokens(raw, "content-encoding")
            if token and token.lower() != "identity"]


def _decoded_residual(raw, *, limit):
    """Snapshot already-decoded urllib3 bytes locally, without reading or mutating."""
    buf = getattr(raw, "_decoded_buffer", None)
    chunks = getattr(buf, "buffer", None)
    if not buf or chunks is None or limit <= 0:
        return b""
    try:
        if len(buf) > limit:
            return None
    except TypeError:
        return b""
    parts, size = [], 0
    for chunk in chunks:
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            return b""
        part = bytes(chunk)
        size += len(part)
        if size > limit:
            return None
        parts.append(part)
    return b"".join(parts)


def _decoder_incomplete(raw):
    """Require a finished decoder for every declared coding, without reading or flushing it."""
    if getattr(raw, "_decoded_buffer", None):
        return True
    decoder = getattr(raw, "_decoder", None)
    codings = _content_codings(raw)
    if not codings and decoder is None:
        return False

    import urllib3

    response = urllib3.response
    if codings and (decoder is None or getattr(raw, "_has_decoded_content", False) is not True
                    or any(code not in response.BaseHTTPResponse.CONTENT_DECODERS for code in codings)):
        return True

    # MultiDecoder stores its layers in header order, even though decoding
    # runs in reverse. A successfully decoded subset is insufficient.
    actual = []

    def finished(layer):
        if isinstance(layer, response.MultiDecoder):
            layers = getattr(layer, "_decoders", None)
            return bool(layers) and all(map(finished, layers))
        if getattr(layer, "has_unconsumed_tail", False):
            return False
        obj = getattr(layer, "_obj", None)
        if isinstance(layer, getattr(response, "BrotliDecoder", ())):
            actual.append("br")
            done = getattr(obj, "is_finished", None)
            return callable(done) and done() is True
        if getattr(obj, "eof", False) is not True or getattr(obj, "unused_data", b""):
            return False
        if isinstance(layer, getattr(response, "ZstdDecoder", ())):
            actual.append("zstd")
            return True
        if getattr(obj, "unconsumed_tail", b""):
            return False
        if isinstance(layer, response.GzipDecoder):
            actual.append("gzip")
            return (getattr(layer, "_state", None) != response.GzipDecoderState.SWALLOW_DATA
                    and not getattr(layer, "_unconsumed_tail", b""))
        if isinstance(layer, response.DeflateDecoder):
            actual.append("deflate")
            return not (getattr(layer, "_unfed_data", b"") or getattr(layer, "_first_try_data", b""))
        return False

    if not finished(decoder):
        return True
    return bool(codings) and actual != ["gzip" if code == "x-gzip" else code for code in codings]


@dataclass(repr=False)
class _RawLedger:
    """Count outermost urllib3 output even before a Requests response exists."""

    raw: object
    started_clean: bool
    total_bytes: int = 0
    digest_hasher: object = field(default_factory=sha256)
    read_error: bool = False
    capturing: bool = False
    eof_seen: bool = False

    @contextmanager
    def reading(self):
        self.capturing = True
        try:
            yield
        except BaseException:
            self.read_error = True
            raise
        finally:
            self.capturing = False

    def record(self, data):
        if not isinstance(data, (bytes, bytearray)):
            self.read_error = True
            return
        self.total_bytes += len(data)
        self.digest_hasher.update(data)

    def read(self, name, operation, args, kwargs):
        with self.reading():
            amount = args[0] if args else kwargs.get("amt")
            if name in ("stream", "read_chunked"):
                return self.chunks(iter(operation(self.raw, *args, **kwargs)), allow_eof=amount != 0)
            was_closed = self.raw.closed
            data = operation(self.raw, *args, **kwargs)
            self.record(data)
            if not was_closed and amount != 0 and (self.raw.closed or data == b""
                    or (name == "read" and (amount is None or amount < 0))):
                self.eof_seen = True
            return data

    def chunks(self, iterator, *, allow_eof):
        # Release the guard between yields. A direct read may intervene.
        while True:
            with self.reading():
                was_closed = self.raw.closed
                try:
                    data = next(iterator)
                except StopIteration:
                    if allow_eof and not was_closed:
                        self.eof_seen = True
                    return
                self.record(data)
                if allow_eof and not was_closed and self.raw.closed:
                    self.eof_seen = True
            yield data

    def matches(self, data):
        # A finished decoder alone cannot rule out another close-delimited member.
        return (self.started_clean and not self.read_error and (self.raw.length_remaining == 0 or self.eof_seen)
                and len(data) == self.total_bytes
                and sha256(data).hexdigest() == self.digest_hasher.hexdigest())


@dataclass(repr=False)
class _BodyCapture:
    """Observe SDK reads without consuming the stream or duplicating nested reads."""

    response: object
    buffered: tuple | None = None
    on_complete: object = None
    chunk_complete: set[int] = field(default_factory=set)
    captured: bytearray = field(default_factory=bytearray)
    total_bytes: int = 0
    digest_hasher: object = field(default_factory=sha256)
    total_sha256: str | None = None
    bypassed_cache: bool = False
    origin_invalid: bool = False
    cache_only: bool = False
    capture_overflow: bool = False
    read_error: bool = False
    read_started: bool = False
    capturing: bool = False
    stream_open: bool = False
    stream_eof: bool = False
    eof_seen: bool = False
    complete: bool = False
    delivered: bool = False
    may_have_relative: bool = False
    _scan_tail: bytes = b""

    @contextmanager
    def reading(self, *, start=True):
        self.capturing = True
        if start:
            self.read_started = True
        try:
            yield
        except BaseException:
            self.read_started = self.read_error = True
            raise
        finally:
            self.capturing = False

    def append(self, chunk, *, via_cache=False):
        if not isinstance(chunk, (bytes, bytearray)):
            self.read_error = True
            return
        if chunk and not via_cache:
            self.bypassed_cache = True
        self.total_bytes += len(chunk)
        self.digest_hasher.update(chunk)
        if self.complete and chunk:
            # A decoder that emits more bytes after declaring completion
            # invalidates the earlier snapshot.
            self.read_error = True
            return
        # Scan across the join without copying a potentially unbounded chunk.
        if not self.cache_only and not self.may_have_relative:
            join = self._scan_tail + chunk[:32]
            self.may_have_relative = _may_have_relative_deadline(chunk) or _may_have_relative_deadline(join)
            self._scan_tail = bytes(chunk[-32:]) if len(chunk) >= 32 else join[-32:]
        if self.total_bytes > _JSON_CAPTURE_LIMIT:
            self.capture_overflow = True
            self.captured.clear()
        elif not self.read_error:
            self.captured.extend(chunk)

    decoder_pending = staticmethod(_decoder_incomplete)

    def chunked_unfinished(self, raw):
        if not getattr(raw, "chunked", False):
            return False
        from http.client import HTTPResponse

        fp = getattr(raw, "_fp", None)
        if (isinstance(fp, HTTPResponse) and id(fp) not in self.chunk_complete
                and id(raw) not in self.chunk_complete):
            return True
        if not self.stream_eof and getattr(raw, "chunk_left", None) != 0:
            # read/read1 can delegate all chunk framing to http.client.
            closed = getattr(fp, "isclosed", None)
            return not (self.eof_seen and ((callable(closed) and closed())
                        or getattr(fp, "chunk_left", None) == 0 or getattr(raw, "closed", False)))
        return False

    def delivery_complete(self):
        raw = getattr(self.response, "raw", None)
        if getattr(raw, "length_remaining", None) or self.decoder_pending(raw):
            return False
        if getattr(raw, "length_remaining", None) == 0 and not getattr(raw, "chunked", False):
            return True
        return self.eof_seen and not self.chunked_unfinished(raw)

    def unfinished(self):
        raw = getattr(self.response, "raw", None)
        if (_invalid_transfer_encoding(self.response, raw) or (self.stream_open and not self.delivery_complete())
                or getattr(raw, "length_remaining", None) or self.decoder_pending(raw)):
            return True
        return self.chunked_unfinished(raw)

    def finish(self):
        if self.complete or self.origin_invalid or self.read_error or self.unfinished():
            return
        self.total_sha256 = self.digest_hasher.hexdigest()
        self.complete = True
        if not self.capture_overflow:
            self.buffered = bytes(self.captured), getattr(self.response, "encoding", None)
            self.captured.clear()
        self.notify_delivered()

    def notify_delivered(self):
        if not self.delivered:
            self.delivered = True
            if self.on_complete is not None:
                self.on_complete(self.response, self.buffered, self.may_have_relative)

    def chunks(self, iterator, *, allow_eof, via_cache):
        # Release the guard between yields so a caller can switch accessors.
        raw = getattr(self.response, "raw", None)
        closed_on_delivery = False
        self.stream_open = True
        while True:
            with self.reading():
                was_closed = getattr(raw, "closed", False)
                try:
                    chunk = next(iterator)
                except StopIteration:
                    self.stream_open = False
                    self.stream_eof = allow_eof and (not was_closed or closed_on_delivery)
                else:
                    # urllib3 can close on a short final read. Distinguish
                    # that from a local close while the caller holds a chunk.
                    if not was_closed and allow_eof and getattr(raw, "closed", False):
                        closed_on_delivery = True
                        self.eof_seen = True
                    self.append(chunk, via_cache=via_cache)
            if not self.stream_open:
                if self.stream_eof and not self.cache_only:
                    self.finish()
                return
            if not self.cache_only and self.delivery_complete():
                self.finish()
            yield chunk

    def access(self, name, operation, args, kwargs):
        if self.capturing or self.complete:
            return operation(*args, **kwargs)
        if name == "iter_content" and (args[1] if len(args) > 1 else kwargs.get("decode_unicode")):
            # Capture bytes at raw.stream, before Requests converts to text.
            return operation(*args, **kwargs)
        amount = args[0] if args else kwargs.get("amt", kwargs.get("size", kwargs.get("chunk_size")))
        if name in ("iter_content", "stream", "read_chunked"):
            # A custom iterator factory may itself call another accessor.
            # stream(0) stops immediately without looking for remote EOF.
            with self.reading(start=False):
                return self.chunks(iter(operation(*args, **kwargs)), allow_eof=amount != 0,
                                   via_cache=name == "iter_content" and self.total_bytes == 0)
        with self.reading():
            raw = getattr(self.response, "raw", None)
            was_closed = getattr(raw, "closed", False)
            data = operation(*args, **kwargs)
            self.append(data)
            closed_on_read = not was_closed and amount != 0 and getattr(raw, "closed", False)
        if (closed_on_read
                or (not was_closed and ((name == "read" and (amount is None or amount < 0))
                                        or (amount != 0 and data == b"")))):
            self.eof_seen = True
        if not self.cache_only and self.delivery_complete():
            self.finish()
        return data

    def clear(self):
        self.captured.clear()
        self._scan_tail = b""
        self.response = self.buffered = self.on_complete = None


def _complete_local_body(response, capture, *, allow_unobserved_encoded=True):
    """Use a Requests cache only when it covers every decoded byte from the start."""
    if capture is None:
        local = _buffered_body(response)
        raw = getattr(response, "raw", None)
        if local is None or _invalid_transfer_encoding(response, raw):
            return None
        if raw is None:
            return local
        # An already populated cache cannot attest to a missing trailer.
        if getattr(raw, "chunked", False) or getattr(raw, "length_remaining", None) or _decoder_incomplete(raw):
            return None
        declared, told = _declared_content_length(response, raw), _raw_told(raw)
        if declared == -1:
            return None
        encoded = _content_codings(raw)
        if encoded:
            # Both counters refer to the encoded bytes, unlike the cache.
            if told == 0 or (declared is not None and told is not None and declared != told):
                return None
        elif any(n is not None and n != len(local[0]) for n in (declared, told)):
            return None
        ledgers = getattr(_watchdog, "raw_ledgers", None)
        ledger = ledgers.get(id(raw)) if ledgers is not None else None
        if ledger is not None:
            if not ledger.matches(local[0]):
                return None
        elif ledgers is not None or not allow_unobserved_encoded:
            # Standalone decoder checks can inspect a pre-drained cache. In a
            # live call the wire count alone proves neither decoded origin
            # nor EOF on a close-delimited stream, even for identity coding.
            if encoded or (declared is None and getattr(raw, "length_remaining", 0) is None):
                return None
        return local
    if capture.origin_invalid or not capture.complete or capture.read_error or capture.unfinished():
        return None
    if capture.buffered is not None:
        return capture.buffered
    local = _buffered_body(response)
    if (local is not None and len(local[0]) == capture.total_bytes
            and sha256(local[0]).hexdigest() == capture.total_sha256):
        return local
    return None


def _body_consumed(response, capture):
    """Check for any prior consumption without pulling another byte."""
    if (capture is not None and capture.read_started) or getattr(response, "_content_consumed", False):
        return True
    return (_raw_told(getattr(response, "raw", None)) or 0) > 0


@dataclass(repr=False)
class _StopReply(_BodyCapture):
    decoded: bool = False
    placeholder: bool = False


@dataclass(repr=False)
class _StopEvidence:
    """Keep each distinct 200 until the watchdog is disarmed, including streamed reads."""

    observed: dict[int, _StopReply] = field(default_factory=dict)
    json_started: bool = False
    invalid: bool = False
    projected: dict | None = None

    def observe(self, response):
        reply = self.observed.get(id(response))
        if reply is None:
            cached = _buffered_body(response) is not None
            local = _complete_local_body(response, None, allow_unobserved_encoded=False) if cached else None
            advanced = not cached and _invalid_stream_origin(response)
            reply = self.observed[id(response)] = _StopReply(
                response, local, complete=local is not None, origin_invalid=advanced, read_started=advanced,
                placeholder=local is not None and getattr(response, "raw", False) is None)
        return reply

    def decoded(self, envelope):
        if type(envelope) is dict and type(envelope.get("session")) is dict:
            projected = _project_stop_response(envelope["session"])
            if self.projected is not None and self.projected != projected:
                self.invalid = True
            else:
                self.projected = projected
        else:
            self.invalid = True

    def resolve(self, result, *, returned, exc=None):
        # The watchdog is disarmed. Only inspect already completed local bytes.
        for reply in self.observed.values():
            if reply.read_started and (not reply.complete or reply.read_error or reply.unfinished()):
                self.invalid = True
                continue
            if reply.decoded:
                continue
            local = _complete_local_body(reply.response, reply, allow_unobserved_encoded=False)
            raw = getattr(reply.response, "raw", None)
            if local is None:
                # Consumption outside the guarded accessors leaves no usable
                # evidence. A wholly unread reply does not justify another read.
                if _body_consumed(reply.response, reply):
                    self.invalid = True
                continue
            try:
                envelope = _decode_opening_json(*local)
            except (ValueError, LookupError):
                self.invalid = True
            else:
                # Legacy non-wire stubs supply a placeholder and a separate SDK echo.
                if (envelope == {} and len(self.observed) == 1 and reply.placeholder and raw is None
                        and not self.json_started and returned and exc is None
                        and type(result) is dict and result):
                    continue
                self.decoded(envelope)
        if self.invalid:
            self.projected = {"session_id": None}
            return self.projected
        # A wrapper may deliberately omit an otherwise valid echo on return.
        if self.projected is not None and type(result) is dict and not result:
            return None
        return result if returned or result is not None else self.projected


@contextmanager
def _sdk_http(on_response=None, *, send_budget, retain_late=False, on_opening=None, on_pending=None, on_observe=None,
              strict_json=False, stop_evidence=None):
    """Guard the SDK's Requests session and its urllib3 I/O on the watchdog thread."""
    from http import client
    from http.client import HTTPConnection, HTTPResponse
    import requests
    import urllib3
    from causalchamber.lab import api

    def enforce_budget():
        _check_watchdog()
        if not _watchdog_active():
            raise _WatchdogTimeout("missing B1 SDK watchdog")
        left = send_budget()
        if not left > 0:
            _watchdog.alarm[0] = True
            raise _WatchdogTimeout("B1 SDK watchdog")
        _check_watchdog()
        return left

    owner = threading.current_thread()
    response_type = urllib3.response.HTTPResponse
    chunk_complete = set()
    connection, http = urllib3.util.connection, urllib3.connection.HTTPConnection
    sockets, connect = connection.socket, connection.create_connection

    def guarded_io(operation):
        def guarded(*args, **kwargs):
            if threading.current_thread() is owner:
                enforce_budget()
            return operation(*args, **kwargs)
        return guarded

    class _GuardedStream:
        # Preserve the file's actual capabilities, including absence of
        # read1, peek, fp or isclosed. Closing must remain possible on expiry.
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            operation = getattr(self.stream, name)
            if name in ("read", "read1", "readline", "readinto", "readinto1", "readlines", "peek", "_safe_read"):
                return guarded_io(operation)
            return operation

    def guard_parser(raw):
        if threading.current_thread() is not owner or not isinstance(raw, response_type):
            return
        fp = getattr(raw, "_fp", None)
        parent, attr = (fp, "fp") if isinstance(fp, HTTPResponse) else (raw, "_fp")
        stream = getattr(parent, attr, None)
        if stream is not None and not isinstance(stream, _GuardedStream):
            replace(parent, attr, _GuardedStream(stream))

    def guarded_parser_io(operation):
        def guarded(raw, *args, **kwargs):
            if threading.current_thread() is owner:
                enforce_budget()
                guard_parser(raw)
            return operation(raw, *args, **kwargs)
        return guarded

    class GuardedSockets:
        # urllib3 catches OSError (including TimeoutError) per address.
        # Check every attempt while leaving the socket itself intact for TLS.
        getaddrinfo = staticmethod(guarded_io(sockets.getaddrinfo))
        socket = staticmethod(guarded_io(sockets.socket))

        def __getattr__(self, name):
            return getattr(sockets, name)

    def guarded_connect(address, timeout=urllib3.util.Timeout.DEFAULT_TIMEOUT, *args, **kwargs):
        if threading.current_thread() is not owner:
            return connect(address, timeout, *args, **kwargs)
        left = enforce_budget()
        if timeout is urllib3.util.Timeout.DEFAULT_TIMEOUT:
            timeout = None
        sock = connect(address, _bounded_timeout(timeout, left), *args, **kwargs)
        try:
            enforce_budget()
        except BaseException:
            with suppress(Exception):
                sock.close()
            raise
        return sock

    def unresolved_status(status):
        return isinstance(status, int) and 100 <= status <= 200

    captures, raw_captures, raw_ledgers, pending_transport = {}, {}, {}, {}
    pending_restores = []
    completion = on_opening if on_opening is not None else (on_observe if on_response is None else None)

    def capture_method(target, name, access):
        operation = getattr(target, name, None)
        if not callable(operation):
            return

        def wrapped(*args, **kwargs):
            return access(name, operation, args, kwargs)

        # A read-only raw object may still be covered by iter_content.
        with suppress(AttributeError, TypeError):
            replace(target, name, wrapped)

    def capture_stream(response, reply):
        if id(response) in captures or _buffered_body(response) is not None:
            return
        # Install hooks now, but distinguish a cache supplied before the first
        # read from one populated after the wrapper has consumed a prefix.
        if reply is None and _invalid_stream_origin(response, cache_only=on_response is not None):
            reply = _BodyCapture(response, origin_invalid=True, read_started=True, chunk_complete=chunk_complete,
                                 cache_only=on_response is not None)
            if completion is not None:
                completion(response, capture=reply)
        captures[id(response)] = reply

        def access(name, operation, args, kwargs):
            capture = captures[id(response)]
            if capture is None:
                capture = captures[id(response)] = _BodyCapture(
                    response, on_complete=completion, chunk_complete=chunk_complete, cache_only=on_response is not None)
                if completion is not None:
                    completion(response, capture=capture)
            return capture.access(name, operation, args, kwargs)

        capture_method(response, "iter_content", access)
        raw = getattr(response, "raw", None)
        if raw is not None:
            raw_captures[id(raw)] = access
            for name in ("stream", "read", "read1", "read_chunked"):
                # The class guards below already wrap urllib3's implementations.
                if (not isinstance(raw, response_type)
                        or inspect.getattr_static(raw, name, None) is not getattr(response_type, name, None)):
                    capture_method(raw, name, access)

    def guard_capture(name, operation):
        def guarded(raw, *args, **kwargs):
            if threading.current_thread() is not owner or not isinstance(raw, response_type):
                return operation(raw, *args, **kwargs)
            ledger = raw_ledgers.get(id(raw))
            if ledger is None:
                source = SimpleNamespace(raw=raw, headers=getattr(raw, "headers", {}))
                ledger = raw_ledgers[id(raw)] = _RawLedger(raw, started_clean=not _invalid_stream_origin(source))
            if ledger.capturing:
                return operation(raw, *args, **kwargs)

            def read(*args, **kwargs):
                return ledger.read(name, operation, args, kwargs)

            access = raw_captures.get(id(raw))
            return read(*args, **kwargs) if access is None else access(name, read, args, kwargs)
        return guarded

    def observe(response):
        guard_parser(getattr(response, "raw", None))
        if response.status_code == 200:
            if on_response is not None and on_observe is not None:
                pending_transport[id(response)] = response
            if captures.get(id(response)) is None:
                if on_opening is not None:
                    on_opening(response)
                if on_observe is not None:
                    on_observe(response)
            reply = stop_evidence.observe(response) if stop_evidence is not None else None
            if reply is not None:
                reply.chunk_complete = chunk_complete
            if strict_json or completion is not None or on_response is not None:
                capture_stream(response, reply)
        elif on_opening is not None and unresolved_status(response.status_code):
            on_opening(None)

    def check_transport(response):
        if id(response) not in pending_transport:
            return
        capture = captures.get(id(response))
        cached = _buffered_body(response)
        if (cached is None and capture is not None and capture.read_started
                and not capture.capture_overflow and not capture.origin_invalid):
            # A late framing or length error can prevent Requests assigning _content
            # after the complete CSV part has already been decoded locally.
            budget = _JSON_CAPTURE_LIMIT - len(capture.captured)
            residual = _decoded_residual(getattr(response, "raw", None), limit=budget)
            retained = bytes(capture.captured) + (residual or b"")
            if retained:
                on_observe(response, transport_complete=False, raw_bytes=retained)
                del pending_transport[id(response)]
                return
        if capture is not None and (capture.stream_eof or capture.delivery_complete()):
            capture.finish()
        if (capture is not None and capture.origin_invalid and not capture.total_bytes and not capture.read_error
                and not _content_codings(response.raw) and _declared_content_length(response, response.raw) is not None):
            # An adapter may attach a preloaded fixed-length cache *after*
            # build_response. Only the independent cache and wire counts
            # can prove coverage here. The advanced stream stays invalid.
            capture = None
        local = _complete_local_body(response, capture, allow_unobserved_encoded=False)
        on_observe(response, transport_complete=local is not None and local == cached)
        del pending_transport[id(response)]

    def observe_status(raw):
        guard_parser(raw)
        # An interim response may leave a final 200 unread. A 200 remains
        # unresolved until Requests has supplied a usable opening body.
        if on_opening is not None and unresolved_status(getattr(raw, "status", None)):
            on_opening(None)

    class GuardedHTTPAdapter(requests.adapters.HTTPAdapter):
        def build_response(self, req, resp):
            observe_status(resp)
            response = super().build_response(req, resp)
            observe(response)
            return response

        def send(self, request, *args, **kwargs):
            response = super().send(request, *args, **kwargs)
            # Requests measures elapsed time before dispatching response hooks.
            observe(response)
            return response

    def check_response(response, **kwargs):
        observe(response)
        # Even with redirects disabled, Session.send can prepare a next request.
        # Reject here, before Requests tries to resolve a Location.
        if 300 <= response.status_code < 400:
            try:
                response.close()
            except TimeoutError:
                raise
            except Exception:
                raise _Redirect(response.status_code) from None
            raise _Redirect(response.status_code)
        return response

    class GuardedSession(requests.Session):
        def send(self, request, **kwargs):
            # Requests may swallow OSError (including SIGALRM) while preparing
            # proxies. Check after all preparation and before adapter dispatch.
            want_stream = bool(kwargs.get("stream", False))
            kwargs["timeout"] = _bounded_timeout(kwargs.get("timeout"), enforce_budget())
            _check_watchdog()
            # Defer Requests' eager body read until the adapter has returned
            # and a fresh check proves that a new read can still start.
            response = super().send(request, **{**kwargs, "stream": True})
            try:
                if not getattr(response, "_content_consumed", False):
                    enforce_budget()
                    if not want_stream:
                        _ = response.content
                observe(response)
            except BaseException:
                # A getter may already have buffered a complete reply. An
                # unread opening 200 must also remain explicit in recovery.
                with suppress(Exception):
                    observe(response)
                if on_response is not None and response.status_code == 200:
                    with suppress(Exception):
                        check_transport(response)
                        if getattr(response, "_content_consumed", False):
                            on_response(response)
                with suppress(Exception):
                    response.close()
                raise
            # The CSV reader snapshots buffered bytes before checking the
            # latch, even if the adapter swallowed an alarm on its way out.
            if on_response is not None and response.status_code == 200:
                if getattr(response, "_content_consumed", False):
                    check_transport(response)
                on_response(response)
                if getattr(response, "_content_consumed", False):
                    check_transport(response)
            if not (retain_late and response.status_code == 200):
                _check_watchdog()
            if strict_json and response.status_code == 200 and callable(getattr(response, "json", None)):
                original_json = response.json

                @_exact_decimal
                def strict_response_json(**json_kwargs):
                    reply = None
                    if stop_evidence is not None:
                        stop_evidence.json_started = True
                        reply = stop_evidence.observe(response)
                    try:
                        capture = reply or captures.get(id(response))
                        local = _complete_local_body(response, capture, allow_unobserved_encoded=False)
                        if local is None and inspect.getattr_static(response, "content", None) is not None:
                            _ = response.content
                            capture = reply or captures.get(id(response))
                            local = _complete_local_body(response, capture, allow_unobserved_encoded=False)
                        if local is not None:
                            decoded = _decode_opening_json(*local)
                        else:
                            require(not _body_consumed(response, capture) and capture is None,
                                    "incomplete B1 JSON response")
                            decoded = original_json(**{**json_kwargs, "parse_float": Decimal,
                                                       "parse_constant": _reject_json_constant,
                                                       "object_pairs_hook": _unique})
                    except (ValueError, LookupError):
                        if stop_evidence is not None:
                            stop_evidence.invalid = True
                        raise
                    if stop_evidence is not None:
                        stop_evidence.decoded(decoded)
                        reply.decoded = True
                    return decoded

                replace(response, "json", strict_response_json)
            return response

    with GuardedSession() as session, ExitStack() as restore:
        previous_ledgers = getattr(_watchdog, "raw_ledgers", None)

        def final_restore():
            # Local trailer cleanup itself can be interrupted at callback entry.
            # This outer stack unwinds after call() has disarmed the watchdog.
            previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
            try:
                for undo in reversed(pending_restores):
                    undo()
                # An alarm can interrupt Requests after caching the body but
                # before the CSV callback. Check local evidence before clearing it.
                for response in tuple(pending_transport.values()):
                    try:
                        check_transport(response)
                    except Exception:
                        on_observe(response, transport_complete=False)
            finally:
                raw_ledgers.clear()
                _watchdog.raw_ledgers = previous_ledgers
                pending_transport.clear()
                pending_restores.clear()
                for capture in captures.values():
                    if capture is not None:
                        capture.clear()
                captures.clear()
                raw_captures.clear()
                chunk_complete.clear()
                signal.pthread_sigmask(signal.SIG_SETMASK, previous)

        restore.callback(final_restore)
        _watchdog.raw_ledgers = raw_ledgers
        for prefix in ("http://", "https://"):
            session.mount(prefix, GuardedHTTPAdapter(max_retries=0))
        session.max_redirects = 0

        def request(method, url, **kwargs):
            kwargs.update(allow_redirects=False, hooks={"response": check_response})
            return session.request(method, url, **kwargs)

        def replace(obj, name, value, stack=restore):
            # A slot can shadow an instance dictionary entry of the same name.
            missing = object()
            desc = inspect.getattr_static(type(obj), name, missing)
            descriptor = (hasattr(desc, "__get__") and hasattr(desc, "__set__")
                          and not (isinstance(desc, property) and desc.fset is None))

            def binding():
                if not descriptor:
                    return vars(obj).get(name, missing)
                try:
                    return desc.__get__(obj, type(obj))
                except AttributeError:
                    return missing

            prior = binding()

            def undo():
                if binding() is not value:
                    return
                if descriptor:
                    if prior is missing:
                        desc.__delete__(obj)
                    else:
                        desc.__set__(obj, prior)
                elif prior is missing:  # HTTPConnection.send may be inherited.
                    delattr(obj, name)
                else:
                    setattr(obj, name, prior)

            def restore_binding():
                # Cover interruption even on entry to undo. Rechecking ownership
                # makes a retry safe if the first restoration already took effect.
                try:
                    undo()
                except BaseException:
                    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
                    try:
                        undo()
                    finally:
                        signal.pthread_sigmask(signal.SIG_SETMASK, previous)
                    raise

            # An alarm can arrive immediately after the assignment. A failed
            # assignment to a read-only stream must leave nothing to undo.
            stack.callback(restore_binding)
            pending_restores.append(undo)
            setattr(obj, name, value)

        begin = HTTPResponse.begin
        read_status = HTTPResponse._read_status
        status_ambiguous = False
        in_tunnel = 0
        if on_opening is not None:
            def guard_tunnel(tunnel):
                def guarded_tunnel(*args, **kwargs):
                    nonlocal in_tunnel
                    if threading.current_thread() is not owner:
                        return tunnel(*args, **kwargs)
                    in_tunnel += 1
                    try:
                        return tunnel(*args, **kwargs)
                    finally:
                        in_tunnel -= 1
                return guarded_tunnel

            # urllib3 can provide its own backport of the CONNECT parser.
            for cls in dict.fromkeys((HTTPConnection, http, urllib3.connection.HTTPSConnection)):
                if "_tunnel" in vars(cls):
                    replace(cls, "_tunnel", guard_tunnel(cls._tunnel))

        def guard_headers(response):
            enforce_budget()
            if getattr(response, "fp", None) is not None and not isinstance(response.fp, _GuardedStream):
                replace(response, "fp", _GuardedStream(response.fp))

        def guarded_status(response):
            nonlocal status_ambiguous
            if threading.current_thread() is not owner:
                return read_status(response)
            # CONNECT reads status and headers directly, bypassing begin().
            guard_headers(response)
            if on_opening is None or in_tunnel:
                return read_status(response)
            # The parser can consume the status line and be interrupted
            # before its return tuple or response.status is assigned.
            status_ambiguous = True
            if on_pending is not None:
                on_pending(True)
            result = read_status(response)
            if result[1] == 200:
                on_opening(None)
            elif result[1] >= 200:  # Only a final origin error rules out a booking.
                status_ambiguous = False
                if on_pending is not None:
                    on_pending(False)
            return result

        replace(HTTPResponse, "_read_status", guarded_status)

        def guarded_begin(response):
            nonlocal status_ambiguous
            if threading.current_thread() is not owner:
                return begin(response)
            # getresponse() returns only after all interim and final headers.
            guard_headers(response)
            if on_opening is None or in_tunnel:
                return begin(response)
            status_ambiguous = False
            try:
                return begin(response)
            finally:
                if status_ambiguous or unresolved_status(getattr(response, "status", None)):
                    on_opening(None)
                status_ambiguous = False

        replace(HTTPResponse, "begin", guarded_begin)

        getresponse = http.getresponse

        def guarded_getresponse(*args, **kwargs):
            if threading.current_thread() is not owner:
                return getresponse(*args, **kwargs)
            enforce_budget()
            raw = getresponse(*args, **kwargs)
            observe_status(raw)
            return raw

        get_chunk_left = HTTPResponse._get_chunk_left
        read_size = HTTPResponse._read_next_chunk_size
        read_trailer = HTTPResponse._read_and_discard_trailer

        def guarded_http_get_chunk_left(response):
            if threading.current_thread() is owner and response.chunk_left == 0:
                # Consume the delimiter once, then resume at the next size line.
                if not isinstance(response.fp, _GuardedStream):
                    enforce_budget()
                if response._safe_read(2) != b"\r\n":
                    response._close_conn()
                    raise client.IncompleteRead(b"")
                response.chunk_left = None
            return get_chunk_left(response)

        def chunk_size_token(line):
            size = line[:-2].partition(b";")[0].rstrip(b" \t")
            return size if re.fullmatch(rb"[0-9A-Fa-f]+", size) else None

        def http_chunk_line(response, kind):
            if not isinstance(response.fp, _GuardedStream):
                enforce_budget()
            line = response.fp.readline(client._MAXLINE + 1)
            if len(line) > client._MAXLINE:
                raise client.LineTooLong(kind)
            if not line.endswith(b"\r\n") or b"\r" in line[:-2] or b"\n" in line[:-2]:
                response._close_conn()
                raise client.IncompleteRead(b"")
            return line

        def guarded_http_chunk_size(response):
            if threading.current_thread() is not owner:
                return read_size(response)
            size = chunk_size_token(http_chunk_line(response, "chunk size"))
            if size is None:
                response._close_conn()
                raise ValueError("invalid chunk size")
            return int(size, 16)

        def guarded_http_trailer(response):
            if threading.current_thread() is not owner:
                return read_trailer(response)
            while http_chunk_line(response, "trailer line") != b"\r\n":
                pass
            chunk_complete.add(id(response))

        replace(HTTPResponse, "_get_chunk_left", guarded_http_get_chunk_left)
        replace(HTTPResponse, "_read_next_chunk_size", guarded_http_chunk_size)
        replace(HTTPResponse, "_read_and_discard_trailer", guarded_http_trailer)
        read_chunked = response_type.read_chunked
        update_chunk_length = response_type._update_chunk_length
        handle_chunk = response_type._handle_chunk

        def guarded_handle_chunk(response, amt):
            if (threading.current_thread() is not owner
                    or (amt is not None and response.chunk_left is not None and amt < response.chunk_left)):
                return handle_chunk(response, amt)
            data = response._fp._safe_read(response.chunk_left)
            if not isinstance(getattr(response._fp, "fp", None), _GuardedStream):
                enforce_budget()
            if response._fp._safe_read(2) != b"\r\n":
                response.close()
                raise urllib3.exceptions.ProtocolError("Invalid chunk delimiter")
            response.chunk_left = None
            return data

        @contextmanager
        def checked_chunk_lines(response):
            parser = getattr(response, "_fp", None)
            if isinstance(parser, _GuardedStream):
                parser = parser.stream
            fp = getattr(parser, "fp", None)
            readline = getattr(fp, "readline", None)
            if not callable(readline) or getattr(readline, "_chunk_response", None) is response:
                yield
                return

            def guarded_readline(*args, **kwargs):
                # Validate the line before even a permissive int(line, 16).
                if threading.current_thread() is not owner:
                    return readline(*args, **kwargs)
                if not isinstance(fp, _GuardedStream):
                    enforce_budget()
                line = readline(*args, **kwargs)
                trailer = response.chunk_left == 0
                if not line.endswith(b"\r\n") or b"\r" in line[:-2] or b"\n" in line[:-2]:
                    response.close()
                    raise urllib3.exceptions.ProtocolError(
                        "Response chunk trailer ended prematurely" if trailer else "Response ended prematurely")
                if not trailer and chunk_size_token(line) is None:
                    response.close()
                    raise urllib3.exceptions.ProtocolError("Invalid chunk length")
                if trailer and line == b"\r\n":
                    chunk_complete.add(id(parser))
                    chunk_complete.add(id(response))
                return line

            # read_chunked calls _update_chunk_length for every new size.
            # Guard standalone calls too, without stacking hooks on nested calls.
            guarded_readline._chunk_response = response
            with ExitStack() as restore_line:
                try:
                    replace(fp, "readline", guarded_readline, restore_line)
                except (AttributeError, TypeError):
                    proxy = _GuardedStream(fp)
                    proxy.readline = guarded_readline
                    replace(parser, "fp", proxy, restore_line)
                yield

        def guarded_update_chunk_length(response):
            if threading.current_thread() is not owner or response.chunk_left is not None:
                return update_chunk_length(response)
            with checked_chunk_lines(response):
                return update_chunk_length(response)

        def guarded_read_chunked(response, *args, **kwargs):
            iterator = read_chunked(response, *args, **kwargs)
            if threading.current_thread() is not owner:
                return iterator

            def chunks():
                with checked_chunk_lines(response):
                    yield from iterator

            return chunks()

        replace(connection, "socket", GuardedSockets())
        replace(connection, "create_connection", guarded_connect)
        replace(http, "send", guarded_io(http.send))
        replace(http, "getresponse", guarded_getresponse)
        replace(response_type, "_handle_chunk", guarded_parser_io(guarded_handle_chunk))
        replace(response_type, "_update_chunk_length", guarded_parser_io(guarded_update_chunk_length))
        replace(response_type, "read_chunked", guard_capture("read_chunked", guarded_parser_io(guarded_read_chunked)))
        replace(response_type, "stream", guard_capture("stream", response_type.stream))
        # Chunk framing and compressed streams can issue several lower-level
        # reads before returning from a single public read.
        for name in ("read", "read1", "_raw_read", "_fp_read"):
            if hasattr(response_type, name):
                operation = guarded_parser_io(getattr(response_type, name))
                replace(response_type, name, guard_capture(name, operation) if name in ("read", "read1") else operation)
        replace(api, "requests", SimpleNamespace(request=request, exceptions=requests.exceptions))
        yield chunk_complete


class _WatchdogTimeout(TimeoutError):
    """Distinguish the SDK alarm from recoverable parser failures."""


_watchdog = threading.local()


@contextmanager
def _watchdog_scope():
    """Keep delivery evidence even if a dependency catches or translates SIGALRM."""
    previous = getattr(_watchdog, "alarm", None)
    alarm = _watchdog.alarm = [False]
    try:
        yield alarm
    finally:
        _watchdog.alarm = previous


def _watchdog_active():
    return getattr(_watchdog, "alarm", None) is not None


def _watchdog_fired():
    return _watchdog_active() and _watchdog.alarm[0]


def _check_watchdog():
    if _watchdog_fired():
        raise _WatchdogTimeout("B1 SDK watchdog")


def _r56_exception(exc):
    # The frozen diagnostic allowlist matches exact exception class names.
    return TimeoutError() if isinstance(exc, _WatchdogTimeout) else exc


class _ProviderFailure(Exception):
    """Drop SDK text at the adapter boundary while retaining the R56 fields."""

    def __init__(self, exc):
        from .remote_pilot import _transport_diagnostic

        fields = _transport_diagnostic(_r56_exception(exc), 0.)
        if isinstance(exc, _Redirect):
            fields.update(error_class="HTTPError", http_status=exc.status)
        super().__init__(fields["error_class"])
        self.fields = {key: fields[key] for key in ("error_class", "http_status", "private")}


def _sdk_boundary(method):
    """These methods defer the invocation timestamp to the SDK watchdog."""
    method.sdk_boundary = True
    return method


def _csv_surplus(text):
    # pandas can compress an inferred 0..n-1 index into a default RangeIndex.
    try:
        rows = csv.reader(StringIO(text, newline=""), strict=True)
        header = next(rows, [])
        return max((len(row) - len(header) for row in rows), default=0)
    except (csv.Error, ValueError):
        return None


def _csv_part_error(exc):
    if _watchdog_fired() and not isinstance(exc, KeyboardInterrupt):
        return "TimeoutError"
    if type(exc) in (pd.errors.ParserError, pd.errors.EmptyDataError):
        return type(exc).__name__
    return _error_class(exc)


def _csv_part(index, text, literal=None):
    if literal is None:
        literal = text.encode("utf-8")
    part = dict(part_index=index, status="unvisited", raw_csv_utf8=text, raw_csv_byte_length=len(literal),
                raw_csv_sha256=sha256(literal).hexdigest(), csv_surplus_fields=None,
                shape=None, columns=None, ordered_dtypes=None, row_count=None, parse_error=None, frame=None)
    if text is None:
        part["raw_csv_base64"] = base64.b64encode(literal).decode("ascii")
    return part


def _header_fields(value, delimiter, *, strip_comments=False):
    """Split HTTP lists or MIME parameters without unescaping quoted values."""
    fields, field = [], []
    comments = 0
    quoted = escaped = False
    for char in value:
        in_comment = bool(comments)
        if escaped:
            escaped = False
        elif char == "\\" and (quoted or comments):
            escaped = True
        elif char == '"' and not comments:
            quoted = not quoted
        elif char == "(" and not quoted:
            if strip_comments and not comments:
                field.append(" ")
            comments += 1
        elif char == ")" and comments:
            comments -= 1
        elif char == delimiter and not quoted and not comments:
            fields.append("".join(field).strip())
            field.clear()
            continue
        if not strip_comments or not (in_comment or comments):
            field.append(char)
    return [*fields, "".join(field).strip()]


def _content_types(headers):
    """Keep repeated HTTP fields and any additional declarations visible to Requests."""
    fields, combined = headers
    raw = [item for field in fields for item in _header_fields(field, ",")]
    joined = _header_fields(combined, ",") if combined else ()
    # Requests usually exposes the same fields joined by commas. Count each
    # occurrence once across the two views, including identical duplicates.
    return (*raw, *(Counter(joined) - Counter(raw)).elements())


_MIME_ATTRIBUTE = r"[!#$&+.^_`{|}~a-zA-Z0-9-]"
_MIME_NAME = re.compile(rf"({_MIME_ATTRIBUTE}+)(?:\*([0-9]+))?(\*)?")
_RFC2046_BOUNDARY = re.compile(r"^[0-9A-Za-z'()+_,-./:=? ]{0,69}[0-9A-Za-z'()+_,-./:=?]$")


def _mime_parameter_value(sections):
    """Assemble RFC 2231 octets before decoding, even across multibyte splits."""
    data = bytearray()
    charset = "ascii"
    for i, (index, extended, raw) in enumerate(sorted(sections, key=lambda s: int(s[0]))):
        # Also rejects gaps, leading zeroes, and duplicate section numbers.
        if index != str(i):
            raise ValueError
        if re.fullmatch(r'"(?:[^"\\\r\n]|\\.)*"', raw):
            raw = re.sub(r"\\(.)", r"\1", raw[1:-1])
        elif not re.fullmatch(rf"(?:{_MIME_ATTRIBUTE}|[%'*])*", raw):
            raise ValueError
        if extended:
            if i == 0:
                charset, language, raw = raw.split("'", 2)
                if not re.fullmatch(rf"{_MIME_ATTRIBUTE}*", charset) or not re.fullmatch(
                        r"(?:[a-zA-Z]+(?:-[a-zA-Z0-9]+)*)?", language):
                    raise ValueError
            if not re.fullmatch(rf"(?:{_MIME_ATTRIBUTE}|%[0-9a-fA-F]{{2}})*", raw):
                raise ValueError
            data.extend(unquote_to_bytes(raw))
        else:
            data.extend(raw.encode("ascii"))
    return data.decode(charset or "ascii", errors="strict")


def _mime_parameters(raw, defects):
    """Keep every independent declaration, including conflicting values."""
    try:
        fields = _header_fields(re.sub(r"\r?\n([ \t])", r"\1", raw), ";", strip_comments=True)
    except TimeoutError:
        raise
    except Exception:
        _check_watchdog()
        defects.add("InvalidHeaderDefect")
        return []
    _check_watchdog()
    declarations, continued = [], {}
    for field in fields[1:]:
        key, sep, value = field.partition("=")
        match = _MIME_NAME.fullmatch(key.strip())
        if not sep or not match:
            defects.add("InvalidHeaderDefect")
            continue
        key, index, extended = match.groups()
        key, value = key.lower(), value.strip()
        if not value:
            defects.add("InvalidHeaderDefect")
        if index is None:
            declarations.append((key, [("0", extended, value)]))
        else:
            occurrences = continued.setdefault(key, {}).setdefault(index, set())
            if occurrences:
                defects.add("InvalidHeaderDefect")
            occurrences.add((extended, value))
    # Repeated sections invalidate the header. Recover their octets only
    # when every copy agrees before unquoting or decoding.
    for key, sections in continued.items():
        if all(len(pairs) == 1 for pairs in sections.values()):
            declarations.append((key, [(index, *next(iter(pairs))) for index, pairs in sections.items()]))
    if len({key for key, _ in declarations}) != len(declarations):
        defects.add("InvalidHeaderDefect")
    parameters = []
    for key, sections in declarations:
        try:
            parameters.append((key, _mime_parameter_value(sections)))
        except TimeoutError:
            raise
        except Exception:
            defects.add("InvalidHeaderDefect")
        _check_watchdog()
    return parameters


def _mime_message(source, defects):
    # The feed parser consults Content-Type while building the tree, before
    # the raw header walk. Keep the part accessible even on a parser fault.
    def fetch(name, raw):
        try:
            value = mime_policy.default.header_fetch_parse(name, raw)
        except TimeoutError:
            _check_watchdog()
            raise
        except Exception:
            _check_watchdog()
            defects.add("InvalidHeaderDefect")
            return raw.partition(";")[0].strip()
        _check_watchdog()
        return value

    message = message_from_string(source, policy=mime_policy.default.clone(header_fetch_parse=fetch))
    _check_watchdog()
    return message


def _mime_csv_payloads(message, defects, *, buffered=False):
    payloads = []
    for part in message.walk():
        defects.update(type(d).__name__ for d in part.defects)
        counts = Counter()
        charsets, encodings = set(), []
        csv_part = False
        for name, raw in part.raw_items():
            header = name.lower()
            counts[header] += 1
            if header in ("content-type", "content-disposition"):
                params = _mime_parameters(raw, defects)
                _check_watchdog()
                if header == "content-type":
                    charsets.update(value for key, value in params if key == "charset")
            try:
                value = part.policy.header_fetch_parse(name, raw)
                _check_watchdog()
                defects.update(type(d).__name__ for d in getattr(value, "defects", ()))
                if header == "content-type":
                    csv_part |= value.content_type == "text/csv"
                    charset = value.params.get("charset")
                    if charset is not None:
                        charsets.add(charset)
                elif header == "content-transfer-encoding":
                    encodings.append(str(value).strip().lower())
            except TimeoutError:
                raise
            except Exception:
                _check_watchdog()
                defects.add("InvalidHeaderDefect")
                if header == "content-type":
                    csv_part |= raw.partition(";")[0].strip().lower() == "text/csv"
        if counts["content-type"] > 1:
            defects.add("DuplicateContentTypeDefect")
        if counts["content-transfer-encoding"] > 1 or counts["content-disposition"] > 1:
            defects.add("DuplicateHeaderDefect")
        if not csv_part:
            continue
        payload = part.get_payload()
        _check_watchdog()
        if isinstance(payload, str):
            if buffered:
                literal = payload.encode("latin-1")
                try:
                    payload = literal.decode("utf-8")
                except UnicodeDecodeError:
                    payload = None
                    defects.add("UnsupportedCharsetDefect")
            else:
                literal = payload.encode("utf-8")
            payloads.append((payload, literal))
            _check_watchdog()
            for charset in charsets:
                try:
                    compatible = charset and literal.decode(charset, errors="strict") == payload
                except TimeoutError:
                    raise
                except Exception:
                    # Codecs can raise other errors, including warnings promoted to errors.
                    compatible = False
                _check_watchdog()
                if not compatible:
                    defects.add("UnsupportedCharsetDefect")
        for encoding in encodings:
            if encoding not in ("7bit", "8bit", "binary"):
                defects.add("UnsupportedTransferEncodingDefect")
            if encoding in ("base64", "quoted-printable") and isinstance(payload, str):
                # SDK 1.0.0 consumes the literal text. Probe a disposable copy
                # solely for defects that surface during transfer decoding.
                probe = Message(policy=mime_policy.default)
                probe["Content-Transfer-Encoding"] = encoding
                probe.set_payload(payload)
                probe.get_payload(decode=True)
                _check_watchdog()
                defects.update(type(d).__name__ for d in probe.defects)
    return payloads


def _outer_boundaries(message, defects):
    candidates = set()
    for name, raw in message.raw_items():
        if name.lower() != "content-type":
            continue
        parameters = _mime_parameters(raw, defects)
        _check_watchdog()
        for key, value in parameters:
            if key != "boundary":
                continue
            if not _RFC2046_BOUNDARY.fullmatch(value) or candidates:
                defects.add("InvalidHeaderDefect")
            candidate = value.rstrip()
            if candidate and "\r" not in value and "\n" not in value:
                candidates.add(candidate)
    return candidates


def _multipart_csv(headers, body, defects):
    # Scan ASCII boundaries using a one-to-one view of the buffered bytes.
    # This keeps literal transfer encodings intact and defers UTF-8 decoding
    # to each CSV part, independent of Requests' outer charset selection.
    buffered = isinstance(body, bytes)
    text = body.decode("latin-1") if buffered else body
    message = _mime_message(f"{headers}\r\n\r\n{text}", defects)
    return message, _mime_csv_payloads(message, defects, buffered=buffered)


def _recover_boundary_csv(candidates, body, defects):
    resolved = []
    for candidate in sorted(candidates):
        if not candidate or "\r" in candidate or "\n" in candidate:
            continue
        header = f'Content-Type: multipart/mixed; boundary="{quote(candidate)}"'
        local = set()
        _, payloads = _multipart_csv(header, body, local)
        if payloads:
            defects.update(local)
            if resolved and [b for _, b in resolved] != [b for _, b in payloads]:
                defects.add("AmbiguousBoundaryDefect")
            resolved = payloads
    return [] if "AmbiguousBoundaryDefect" in defects else resolved


def _raw_header_values(raw):
    """Snapshot separate Content-Type fields from a local HTTPHeaderDict without invoking overrides."""
    container = getattr(raw, "_container", None)
    if any(cls.__name__ == "HTTPHeaderDict" for cls in type(raw).__mro__) and type(container) is dict:
        entry = container.get("content-type")
        if isinstance(entry, (list, tuple)) and len(entry) > 1 and all(type(v) is str for v in entry[1:]):
            return tuple(entry[1:])
        return ()
    return None


@dataclass(repr=False)
class _ResponseContentType:
    """Keep local header views only until Content-Type has been resolved."""

    combined: object
    raw: object
    combined_value: str | None = None
    raw_values: tuple | None = None

    def resolve(self):
        if self.combined_value is None:
            self.combined_value = self.combined.get("Content-Type", "")
        _check_watchdog()
        if self.raw_values is None:
            # Recovery can still inspect untouched raw headers, but must
            # never repeat a getlist that was itself interrupted.
            getlist = getattr(self.raw, "getlist", None)
            _check_watchdog()
            if callable(getlist):
                try:
                    self.raw_values = tuple(getlist("Content-Type"))
                except BaseException as exc:
                    # A signal or trace hook can supply its own traceback
                    # frame before the first instruction of getlist runs.
                    tb = exc.__traceback__
                    caller = tb.tb_next
                    code = getattr(getlist, "__code__", None)
                    if code is None:
                        code = getattr(getattr(getlist, "__call__", None), "__code__", None)
                    line_start = min((start for start, _, line in tb.tb_frame.f_code.co_lines()
                                      if line == tb.tb_lineno), default=tb.tb_lasti)
                    entered = (code is None or (caller is not None and caller.tb_frame.f_code is code)
                               or tb.tb_lasti > line_start)
                    if entered:
                        snapshot = _raw_header_values(self.raw)
                        self.raw_values = () if snapshot is None else snapshot
                    raise
                _check_watchdog()
            else:
                self.raw_values = ()
        return self.raw_values, self.combined_value


class _SdkCsvReader:
    """Bind each SDK read to its ordinal in the decoded multipart response."""

    def __init__(self):
        self.parts = []
        self.visited = 0
        self.multipart = False
        self._observed_response = None
        self._raw_pending = None
        self._raw_buffer = None
        self._raw_multipart = None
        self.transport_complete = None
        self.envelope_complete = None
        self.envelope_defects = []
        self.extracted = False
        self._extract_error = None

    def __getattr__(self, name):
        return getattr(pd, name)

    def observe_response(self, response, *, transport_complete=None, raw_bytes=None):
        self._observed_response = response
        if raw_bytes and self._raw_buffer is None and not self.extracted:
            self._raw_buffer = raw_bytes
        if transport_complete is not None and self.transport_complete is not False:
            self.transport_complete = transport_complete
            if transport_complete is False:
                self._check_transport()

    def _check_transport(self):
        if self.transport_complete is False:
            self.envelope_complete = False
            self.envelope_defects = sorted(set(self.envelope_defects) | {"IncompleteHttpResponseDefect"})

    def _multipart_headers(self, headers):
        declarations = _content_types(headers)
        _check_watchdog()
        if len(declarations) > 1:
            self.envelope_defects = ["DuplicateContentTypeDefect"]
        content_type = next((value for value in declarations if value.lower().startswith("multipart/")), None)
        return (content_type, declarations) if content_type is not None else None

    def capture_response(self, response):
        self.observe_response(response)
        self.envelope_complete = False
        require(self._raw_pending is self._raw_buffer is self._raw_multipart is None
                and not self.multipart and not self.parts,
                "unexpected second multipart reply")

        def snapshot_buffer():
            # Requests can finish its single body read inside .text and then
            # fail during encoding detection. Never trigger another read.
            if self._raw_buffer is None and not self.extracted:
                body = _buffered_body(response)
                if body is not None:
                    self._raw_buffer = body[0]

        try:
            # Even the first header lookup can be interrupted. Preserve both
            # untouched header views with any already-consumed body first.
            self._raw_pending = _ResponseContentType(
                response.headers, getattr(getattr(response, "raw", None), "headers", None))
            snapshot_buffer()
            _check_watchdog()
            self._raw_multipart = self._multipart_headers(self._raw_pending.resolve())
            if self._raw_multipart is None:
                self._observed_response = self._raw_pending = self._raw_buffer = None
                _check_watchdog()
                return
            if self._raw_buffer is None:
                text = response.text
                snapshot_buffer()
                if self._raw_buffer is None:
                    self._raw_buffer = text
            self._raw_pending = None
            _check_watchdog()
            self._extract_from_raw()
            _check_watchdog()
        except BaseException as exc:
            snapshot_buffer()
            self._extract_error = _csv_part_error(exc)
            raise

    def _extract_from_raw(self):
        content_type, declarations = self._raw_multipart
        others = list(declarations)
        others.remove(content_type)
        headers = "\r\n".join(f"Content-Type: {value}" for value in (content_type, *others))
        defects = set(self.envelope_defects)
        message, csv_payloads = _multipart_csv(headers, self._raw_buffer, defects)
        candidates = _outer_boundaries(message, defects)
        if len(candidates) != 1 or message.get_boundary() not in candidates:
            csv_payloads = _recover_boundary_csv(candidates, self._raw_buffer, defects)
        self.envelope_defects = sorted(defects)
        self.envelope_complete = bool(candidates) and not defects
        self._check_transport()
        self.multipart = True
        for index, (text, literal) in enumerate(csv_payloads):
            if index >= len(self.parts):
                self.parts.append(_csv_part(index, text, literal))
        self.extracted = True
        self._raw_buffer = self._raw_multipart = None

    def finalize_custody(self):
        """Resume only local MIME extraction after release, never an SDK or pandas call."""
        try:
            if not self.extracted and self._observed_response is not None:
                # An alarm can precede capture_response or its first header access.
                response = self._observed_response
                if self._raw_buffer is None and getattr(response, "status_code", None) == 200:
                    body = _buffered_body(response)
                    if body is not None:
                        self._raw_buffer = body[0]
                if self._raw_buffer is not None and self._raw_pending is self._raw_multipart is None:
                    combined = raw_headers = None
                    try:
                        combined = response.headers
                    except Exception as exc:
                        self._extract_error = self._extract_error or _csv_part_error(exc)
                    try:
                        raw_headers = getattr(getattr(response, "raw", None), "headers", None)
                    except Exception as exc:
                        # The surviving header view can still locate CSV for quarantine.
                        self._extract_error = self._extract_error or _csv_part_error(exc)
                    if combined is not None or raw_headers is not None:
                        self._raw_pending = _ResponseContentType(combined or {}, raw_headers)
            if not self.extracted and self._raw_buffer is not None:
                if self._raw_multipart is None and self._raw_pending is not None:
                    self._raw_multipart = self._multipart_headers(self._raw_pending.resolve())
                if self._raw_multipart is not None:
                    self._extract_from_raw()
        except (Exception, KeyboardInterrupt) as exc:
            # Keep any available prefix even if extraction fails again.
            self.envelope_complete = False
            self._extract_error = self._extract_error or _csv_part_error(exc)
            raise
        finally:
            self._check_transport()
            self._observed_response = None
            self._raw_pending = self._raw_buffer = self._raw_multipart = None
            if self._extract_error:
                part = next((p for p in self.parts if p["status"] != "parsed"), None)
                if part and part["status"] in ("unvisited", "captured"):
                    part.update(status="inspection_failed", parse_error=self._extract_error, csv_surplus_fields=None)

    def read_csv(self, stream):
        _check_watchdog()
        text = stream.getvalue()
        if not self.multipart:
            # A direct in-memory SDK parser can run without a Requests hook.
            if self.envelope_complete is None:
                self.envelope_complete = True
            self.parts.append(_csv_part(self.visited, text))
        require(self.visited < len(self.parts), "unexpected SDK CSV part")
        part = self.parts[self.visited]
        part["status"] = "captured"
        try:
            require(part["raw_csv_utf8"] == text, "changed SDK CSV part")
            part["csv_surplus_fields"] = _csv_surplus(text)
            _check_watchdog()
        except BaseException as exc:
            part.update(status="inspection_failed", parse_error=_csv_part_error(exc), csv_surplus_fields=None)
            raise
        try:
            frame = pd.read_csv(stream)
            _check_watchdog()
        except BaseException as exc:
            part.update(status="parse_failed", parse_error=_csv_part_error(exc))
            raise
        part["frame"] = frame
        try:
            metadata = dict(row_count=len(frame), shape=list(frame.shape), columns=list(frame.columns),
                            ordered_dtypes=list(map(str, frame.dtypes)))
            if part["csv_surplus_fields"] != 0:
                frame.attrs["b1_csv_surplus_fields"] = part["csv_surplus_fields"]
        except BaseException as exc:
            part.update(status="metadata_failed", parse_error=_csv_part_error(exc))
            raise
        part.update(status="parsed", **metadata)
        self.visited += 1
        _check_watchdog()
        return frame


@contextmanager
def _sdk_csv_evidence():
    from causalchamber.lab import chamber

    original = chamber.pd
    require(original is pd or isinstance(original, _SdkCsvReader), "unexpected SDK CSV reader")
    reader = _SdkCsvReader()
    try:
        chamber.pd = reader
        yield reader
        require(reader.visited == len(reader.parts), "SDK skipped CSV part")
    except BaseException as exc:
        # The first incomplete part may only become available after release.
        reader._extract_error = reader._extract_error or _csv_part_error(exc)
        raise
    finally:
        chamber.pd = original


def _prepare_invocation(adapter, initial, limit, cutoff, before_invoke):
    """Rearm within the admitted window until the gate can enter or must refuse."""
    arm_clock, armed_seconds = initial, limit
    max_tightenings = 8
    overhead, abs_cutoff = 0., cutoff
    for attempt in range(max_tightenings + 1):
        started = adapter.clock()
        require(started >= initial, "invalid B1 invocation clock")
        gate = before_invoke(started)
        if len(gate) == 2:
            gate = (*gate, 0.)
        if len(gate) == 3:
            gate = (*gate, None)
        mark_invoked, window, min_work, verify_at = gate
        abs_cutoff = min(abs_cutoff, started + window)
        # Each arm starts no earlier than arm_clock. The countdown
        # read before 'after' can only bound expiry from above.
        min_expiry = arm_clock + armed_seconds - _TIMER_RESOLUTION_S
        armed, _ = signal.getitimer(signal.ITIMER_REAL)
        after = adapter.clock()
        left = abs_cutoff - after
        if not (after >= started and window > 0 and left > 0 and armed > 0
                and finite(min_work) and min_work >= 0):
            raise TimeoutError("B1 SDK watchdog")
        armed_expiry = after + armed
        min_remaining = min_expiry - after
        if armed_expiry <= abs_cutoff and min_remaining > 0 and min_remaining >= min_work:
            if verify_at is None and armed < min_work:
                raise TimeoutError("insufficient B1 watchdog duration")
            rearm = (verify_at(after, armed, abs_cutoff, min_expiry)
                     if verify_at is not None else None)
            if rearm is None:
                mark_invoked()
                return min(limit, armed), min(abs_cutoff, armed_expiry)
            after, tighter_cutoff = rearm
            abs_cutoff = min(abs_cutoff, tighter_cutoff)
            left = abs_cutoff - after
            if not left > 0:
                raise TimeoutError("B1 SDK watchdog")
        if attempt == max_tightenings:
            raise TimeoutError("B1 watchdog failed to converge")
        # A tighter UTC budget is already reflected in left.
        # Use the original countdown observation here, before verification.
        install_overhead = max(0., armed_expiry - (arm_clock + armed_seconds))
        overhead = max(overhead, install_overhead)
        slack = min(1e-3, left * .01)
        next_seconds = left - overhead - slack
        if next_seconds <= _TIMER_RESOLUTION_S or next_seconds < min_work:
            raise TimeoutError("B1 SDK watchdog")
        arm_clock, armed_seconds = after, next_seconds
        signal.setitimer(signal.ITIMER_REAL, armed_seconds)


class _InferredReleaseWithdrawn(Exception):
    """The ID was eligible at discovery but authority lapsed before stop."""

    def __init__(self, reason, check_bracket=None):
        super().__init__(reason)
        self.reason, self.check_bracket = reason, check_bracket


@dataclass
class _CleanupWindow:
    """Intersection of the prefix limits, expressed relative to a nearby sample."""

    origin: float
    seconds: Decimal
    end: datetime | None
    host_origin: float | None = None
    last_host: float | None = None
    host_deadline: Decimal | None = None
    last_utc: datetime | None = None
    host_decision: float | None = None
    last_anchor: float | None = None
    last_at: float | None = None
    entered: bool = False
    check_host_origin: bool = False

    @_exact_decimal
    def __post_init__(self):
        if self.last_host is None:
            self.last_host = self.host_origin
        if self.host_deadline is None and finite(self.host_origin):
            self.host_deadline = Decimal(str(self.host_origin)) + self.seconds

    @classmethod
    def from_record(cls, record, origin, *, host_origin=None):
        end, seconds = _cleanup_limits(record, include_recv=True, include_close_start=True, now=origin)
        return cls(origin, seconds, end, host_origin)

    @_exact_decimal
    def remaining(self, at, anchor=None, utc=None):
        left = _limit(self.origin, self.seconds, at)
        if utc is not None and self.end is not None:
            left = min(left, _project(self.end, anchor, utc, at))
        return left

    @_exact_decimal
    def tighten(self, anchor, stamp):
        """Carry the strictest UTC projection through further checks and replay."""
        self.last_utc = _utc(stamp)
        self.seconds = self.remaining(self.origin, anchor, self.last_utc)
        if self.host_decision is not None:
            self.host_deadline = min(self.host_deadline, Decimal(str(self.host_decision)) + self.seconds)

    def _sample_host(self):
        now = time.monotonic()
        require(finite(self.host_origin) and finite(self.last_host) and finite(now) and now >= self.last_host,
                "invalid B1 fallback clock")
        self.last_host = now
        return now

    def host_at(self):
        """Translate elapsed host time from the far side of the decision bracket."""
        # A recovered adapter reading may already be ahead of this lower bound.
        previous = self.last_at if self.last_at is not None else self.origin
        return max(previous, self.origin + (self.last_host - self.host_decision))

    def publish_host(self, adapter):
        """Extend the latest UTC bracket without taking another clock reading."""
        anchor = self.last_anchor if self.last_anchor is not None else self.origin
        if self.entered and getattr(adapter, "_last_cleanup_invoke", None) is not None:
            # A new HTTP check cannot start inside the preceding SDK bracket.
            anchor = max(anchor, adapter._last_cleanup_invoke)
        return _cleanup_observation(adapter, self, self.host_at(), anchor=anchor, utc=self.last_utc.isoformat())

    @_exact_decimal
    def host_remaining(self, deadline=None, adapter=None, *, refresh_utc=True):
        """Charge setup and timer inspection even if the adapter clock failed."""
        try:
            now = self._sample_host()
            left = self.host_deadline - Decimal(str(now))
            if (refresh_utc and self.end is not None and adapter is not None and hasattr(adapter, "utc_now")
                    and not _timer_expired(left)):
                before = now
                if self.host_decision is not None:
                    anchor = self.host_at()
                    _cleanup_observation(adapter, self, anchor)
                utc = _utc(adapter.utc_now())
                if self.host_decision is not None:
                    _cleanup_observation(adapter, self, anchor, utc=utc.isoformat(), pending=True)
                else:
                    require(self.last_utc is None or utc >= self.last_utc, "reversed B1 fallback UTC")
                    self.last_utc = utc
                utc_deadline = Decimal(str(before)) + _decimal_seconds(self.end - utc)
                self.host_deadline = min(self.host_deadline, utc_deadline)
                now = self._sample_host()
                if self.host_decision is not None:
                    _cleanup_observation(adapter, self, self.host_at(), anchor=anchor, utc=utc.isoformat())
                left = self.host_deadline - Decimal(str(now))
        except (TimeoutError, _InferredReleaseWithdrawn):
            raise
        except Exception as exc:
            raise _InferredReleaseWithdrawn("clock_error") from exc
        if _timer_expired(left) or (deadline is not None and deadline - now <= _TIMER_RESOLUTION_S):
            if adapter is not None and self.host_decision is not None and self.last_utc is not None:
                self.publish_host(adapter)
            # The last adapter bracket can still look live on replay. Bind
            # the independent expiry as a pre-entry watchdog timeout.
            raise _InferredReleaseWithdrawn("expired") from TimeoutError("B1 cleanup expired")
        return float(left)


@_exact_decimal
def _timer_expired(remaining):
    return remaining <= _TIMER_FLOOR or float(remaining) <= _TIMER_RESOLUTION_S


@_exact_decimal
def _elapsed_upper(start, end):
    """Charge both binary64 conversion roundings at each distinct inspection endpoint."""
    start_f, end_f = float(start), float(end)
    dt = Decimal.from_float(end_f) - Decimal.from_float(start_f)
    if end_f == start_f:
        return dt

    def endpoint_error(value):
        # CPython can round integer nanoseconds before dividing by 1e9.
        # Round outwards when locating the nanosecond spacing at a power of two.
        ns_upper = math.nextafter(abs(value), math.inf) * 1_000_000_000.
        require(math.isfinite(ns_upper), "invalid B1 inspection clock")
        return (Decimal.from_float(math.ulp(value)) / 2
                + Decimal.from_float(math.ulp(ns_upper)) / 2_000_000_000)

    return dt + endpoint_error(start_f) + endpoint_error(end_f)


def _cleanup_observation(adapter, window, at, *, anchor=None, utc=None, initial=False, pending=False):
    """Publish each usable endpoint before the next operation can fail."""
    if anchor is None:
        anchor = at
    if not initial and not window.entered:
        adapter._last_cleanup_invoke_anchor = anchor
        adapter._last_cleanup_invoke = at
        adapter._last_cleanup_invoke_utc = utc
    remaining = window.remaining(at, anchor, utc)
    check = getattr(adapter, "_cleanup_inferred_check", None)
    if check is not None:
        if not finite(at) or (window.last_at is not None and at < window.last_at):
            raise _InferredReleaseWithdrawn("clock_error")
        window.last_anchor, window.last_at = anchor, at
        check(dict(anchor=anchor, at=at, utc=utc), remaining, pending=pending)
        if utc is not None:
            if window.last_utc is not None and _utc(utc) < window.last_utc:
                raise _InferredReleaseWithdrawn("clock_error")
            window.tighten(anchor, utc)
        if _timer_expired(remaining):
            raise _InferredReleaseWithdrawn("expired")
    return remaining


class _CleanupTimerFailure(Exception):
    """An unavailable timer cannot guard an SDK stop."""


def _arm_cleanup(seconds):
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as exc:
        _check_watchdog()
        raise _CleanupTimerFailure from exc
    _check_watchdog()


def _fresh_cleanup(adapter, window, initial):
    """Check the leading endpoint before UTC, then charge the whole observation."""
    before = adapter.clock()
    if window.last_at is not None and finite(before) and before < window.last_at:
        raise _InferredReleaseWithdrawn("clock_error")
    require(finite(before) and before >= initial, "invalid B1 stop clock")
    _cleanup_observation(adapter, window, before)
    stamp = _utc(adapter.utc_now()).isoformat()
    _cleanup_observation(adapter, window, before, utc=stamp, pending=True)
    after = adapter.clock()
    if window.last_at is not None and finite(after) and after < before:
        raise _InferredReleaseWithdrawn("clock_error")
    require(finite(after) and after >= before, "invalid B1 stop clock")
    return after, _cleanup_observation(adapter, window, after, anchor=before, utc=stamp)


def _prepare_cleanup(adapter, initial, initial_limit, window, *, inferred=False):
    """Check each pre-stop observation and shorten the running watchdog if needed."""
    _fresh_cleanup(adapter, window, initial)
    _fit_cleanup_timer(adapter, window, initial, initial_limit, inferred)


def _refresh_cleanup(adapter, window, initial):
    """Advance the last bracket without inventing a new UTC observation."""
    previous = adapter._last_cleanup_invoke
    stamp = adapter._last_cleanup_invoke_utc
    post = adapter.clock()
    require(finite(post) and post >= (initial if previous is None else previous), "invalid B1 stop clock")
    anchor = post if stamp is None else adapter._last_cleanup_invoke_anchor
    remaining = _cleanup_observation(adapter, window, post, anchor=anchor, utc=stamp,
                                     initial=previous is None and post == window.origin)
    return post, remaining


def _fit_cleanup_timer(adapter, window, arm_clock, armed_seconds, inferred):
    """Prove the countdown fits even if installation or inspection took time."""
    overhead, max_adjustments = 0., 8
    for attempt in range(max_adjustments + 1):
        armed, _ = signal.getitimer(signal.ITIMER_REAL)
        _check_watchdog()
        observe = _fresh_cleanup if inferred else _refresh_cleanup
        after, remaining = observe(adapter, window, arm_clock)
        if inferred and not armed > _TIMER_RESOLUTION_S:
            raise _InferredReleaseWithdrawn("expired") from TimeoutError("B1 cleanup watchdog expired")
        expired = _timer_expired(remaining)
        want = 1. if expired else min(CLEANUP, float(remaining))
        if 0 < armed <= want:
            return
        if attempt == max_adjustments:
            break
        # Some countdowns are computed by differencing two absolute stamps.
        # On an overrun, shorten by at least one representable clock step.
        install_overhead = (after - arm_clock) + (armed - armed_seconds)
        overhead = max(overhead, install_overhead)
        adjustment = overhead if want - overhead > _TIMER_RESOLUTION_S else 0.
        if armed > want and armed_seconds <= want:
            adjustment = max(adjustment, math.ulp(after))
        if inferred:
            # The next countdown inspection also has to cover a UTC read.
            adjustment = max(adjustment, min(.001, want * .01, (want - _TIMER_RESOLUTION_S) / 2))
        arm_clock = after
        armed_seconds = want - adjustment if not expired and want - adjustment > _TIMER_RESOLUTION_S else want
        _arm_cleanup(armed_seconds)

    if inferred:
        raise _InferredReleaseWithdrawn("watchdog")
    adapter._cleanup_clock_error = TimeoutError("B1 cleanup watchdog failed to converge")
    if armed <= 0:
        _arm_cleanup(1.)


def _replace_cleanup_alarm(adapter, alarm, fault):
    """A spent alarm before known-handle entry can never guard the stop."""
    adapter._cleanup_clock_error = fault if isinstance(fault, TimeoutError) else _WatchdogTimeout("B1 SDK watchdog")
    # A pending old signal can interrupt the replacement itself. Allow one
    # more installation in that case. Never recover a broken timer facility.
    for attempt in range(2):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
            alarm[0] = False
            signal.setitimer(signal.ITIMER_REAL, 1.)
            _check_watchdog()
            return
        except TimeoutError:
            if attempt:
                raise
        except (OSError, RuntimeError) as exc:
            adapter._cleanup_clock_error = exc
            raise


class _InterruptedTimerRead(_WatchdogTimeout):
    """The timer accessor itself was interrupted during known-handle recovery."""


def _cleanup_timer_active():
    try:
        armed, _ = signal.getitimer(signal.ITIMER_REAL)
        _check_watchdog()
        return armed > 0
    except Exception as exc:
        if isinstance(exc, TimeoutError) or _watchdog_fired():
            raise _InterruptedTimerRead("B1 SDK watchdog") from None
        raise


def _arm_inferred_fallback(adapter, window):
    """Use the wrapper's independent deadline without restarting its duration."""
    if window.host_origin is None:
        # A standalone helper can model the wrapper decision without a
        # second clock. The SDK boundary always requires the host anchor.
        if _timer_expired(window.seconds):
            raise _InferredReleaseWithdrawn("expired")
        limit = min(1., float(window.seconds))
        _arm_cleanup(limit)
        return limit
    limit = min(1., window.host_remaining(adapter=adapter))
    for _ in range(9):
        _arm_cleanup(limit)
        armed, _ = signal.getitimer(signal.ITIMER_REAL)
        _check_watchdog()
        remaining = min(1., window.host_remaining(adapter=adapter))
        if not armed > _TIMER_RESOLUTION_S:
            raise _InferredReleaseWithdrawn("expired") from TimeoutError("B1 cleanup watchdog expired")
        if armed <= remaining:
            return limit
        # Leave installation slack, then measure again after the new arm.
        limit = remaining - min(.001, remaining * .01)
        if limit <= _TIMER_RESOLUTION_S:
            break
    raise _InferredReleaseWithdrawn("watchdog")


def _guard_cleanup(adapter, window, inferred):
    """Only pre-entry setup may replace an alarm. No SDK call occurs here."""
    adapter._last_cleanup_invoke = adapter._last_cleanup_invoke_utc = None
    adapter._last_cleanup_invoke_anchor = adapter._cleanup_clock_error = None
    initial, limit, armed_once = None, 1., False
    try:
        try:
            sample = adapter.clock()
            require(finite(sample), "invalid B1 cleanup clock")
            initial = sample
            remaining = _cleanup_observation(adapter, window, initial, initial=True)
            if not _timer_expired(remaining):
                limit = min(CLEANUP, float(remaining))
            _arm_cleanup(limit)
            armed_once = True
            _prepare_cleanup(adapter, initial, limit, window, inferred=inferred)
            _check_watchdog()
        except (_InferredReleaseWithdrawn, _CleanupTimerFailure):
            raise
        except (Exception, KeyboardInterrupt) as exc:
            adapter._cleanup_clock_error = exc
            if isinstance(exc, TimeoutError):
                raise
            _check_watchdog()
            if inferred:
                if initial is None:
                    limit = _arm_inferred_fallback(adapter, window)
                else:
                    # Charge time spent in the failed operation. A second fault
                    # here leaves no current proof and propagates before entry.
                    post, remaining = _fresh_cleanup(adapter, window, initial)
                    if not armed_once:
                        initial, limit = post, min(1., float(remaining))
                        _arm_cleanup(limit)
                    _fit_cleanup_timer(adapter, window, initial, limit, inferred)
            elif not _cleanup_timer_active():
                _check_watchdog()
                _arm_cleanup(1.)
    except _CleanupTimerFailure as fault:
        adapter._cleanup_clock_error = fault.__cause__
        if inferred:
            raise _InferredReleaseWithdrawn("watchdog") from fault.__cause__
        raise fault.__cause__
    return initial, limit


def _may_have_relative_deadline(data):
    # A JSON escape can hide part of a field name. Avoid extra clock reads
    # for bodies that cannot contain a relative lifetime.
    return b'"deadline_remaining_s"' in data or b"\\u" in data


def _stamp_receipt(adapter, kind):
    """Keep each successful clock reading even if the other fails or the SDK unwinds."""
    # Validated pair, acquisition fault, then both raw readings. A signal
    # can interrupt validation or UTC normalization after a clock returns.
    state = [None, None, None, None, None]
    setattr(adapter, f"_{kind}_receipt_state", state)
    mono = stamp = None
    try:
        try:
            value = state[3] = adapter.clock()
            require(finite(value), "invalid receipt clock")
            state[0] = mono = value
        except _WatchdogTimeout as exc:
            state[2] = exc
            raise
        except (Exception, KeyboardInterrupt) as exc:
            state[2] = exc
        try:
            raw_utc = state[4] = adapter.utc_now()
            state[1] = stamp = _utc(raw_utc).isoformat()
        except _WatchdogTimeout as exc:
            state[2] = exc
            raise
        except (Exception, KeyboardInterrupt) as exc:
            if state[2] is None or isinstance(exc, KeyboardInterrupt):
                state[2] = exc
    finally:
        setattr(adapter, f"_last_{kind}_received", (mono, stamp))


def _finalize_receipt(adapter, kind):
    """Publish any interrupted receipt after disarm, without taking a later sample."""
    state = getattr(adapter, f"_{kind}_receipt_state", None)
    if state is None:
        if not getattr(adapter, f"_{kind}_receipt_needed", False):
            return
        mono = stamp = None
        fault = _WatchdogTimeout("B1 SDK watchdog")
    else:
        mono, stamp, fault, raw_mono, raw_utc = state
        if mono is None and raw_mono is not None and finite(raw_mono):
            mono = raw_mono
        if stamp is None and raw_utc is not None:
            with suppress(Exception):
                stamp = _utc(raw_utc).isoformat()
    previous = getattr(adapter, f"_last_{kind}_received", None) or (None, None)
    merged = (previous[0] if previous[0] is not None else mono,
              previous[1] if previous[1] is not None else stamp)
    setattr(adapter, f"_last_{kind}_received", merged)
    if fault is None and None in merged:
        fault = _WatchdogTimeout("B1 SDK watchdog")
    if fault is not None and getattr(adapter, f"_{kind}_clock_error", None) is None:
        setattr(adapter, f"_{kind}_clock_error", _event(fault, "close", None)["diagnostic"])
    setattr(adapter, f"_{kind}_receipt_state", None)
    setattr(adapter, f"_{kind}_receipt_needed", False)


def _sdk_json_projection(adapter, endpoint, project, operation, *args, **kwargs):
    """Bind the SDK view to every consumed HTTP 200, including content-only readers."""
    observed = {}
    wire = None
    account = endpoint == "account"

    def observe(response, local=None, may_have_relative=False, *, capture=None):
        key = id(response)
        if capture is not None:
            observed[key] = response, capture
            return
        _, stream = observed.setdefault(key, (response, None))
        if not account or adapter._account_receipt_needed or adapter._account_receipt_state is not None:
            return
        local = local or _complete_local_body(response, stream, allow_unobserved_encoded=False)
        if may_have_relative or (local is not None and _may_have_relative_deadline(local[0])):
            adapter._account_receipt_needed = True
            _stamp_receipt(adapter, "account")

    def validate_bodies():
        nonlocal wire
        for response, stream in observed.values():
            if stream is not None and stream.read_started:
                require(stream.delivered and not stream.read_error
                        and (not account or not stream.may_have_relative or adapter._last_account_received is not None),
                        f"incomplete B1 {endpoint} response")
            local = _complete_local_body(response, stream, allow_unobserved_encoded=False)
            if local is None:
                require(not _body_consumed(response, stream), f"incomplete B1 {endpoint} response")
                continue
            if getattr(response, "raw", None) is None and local[0] == b"{}":
                continue  # Placeholder from a non-wire SDK double.
            try:
                envelope = _decode_opening_json(*local)
            except (ValueError, LookupError) as exc:
                raise ValueError(f"invalid B1 {endpoint} response") from exc
            payload = envelope.get(endpoint, envelope) if type(envelope) is dict else envelope
            snapshot = project(payload)
            require(wire is None or snapshot == wire, f"ambiguous B1 {endpoint} responses")
            wire = snapshot

    try:
        result = adapter.call(operation, *args, on_observe=observe, after_return=validate_bodies, **kwargs)
    finally:
        if account:
            if adapter._account_receipt_state is None and adapter._last_account_received is None:
                for response, stream in observed.values():
                    delivered = (_complete_local_body(response, None, allow_unobserved_encoded=False)
                                 if stream is None else None)
                    if ((stream is not None and (stream.delivered or stream.complete) and stream.may_have_relative)
                            or (delivered is not None and _may_have_relative_deadline(delivered[0]))):
                        adapter._account_receipt_needed = True
                        break
            _finalize_receipt(adapter, "account")
        observed.clear()
    sdk = project(result)
    if wire is None:
        return sdk
    require(_account_agrees(sdk, wire) if account else sdk == wire, f"conflicting B1 {endpoint} response")
    return wire


class LiveB1ChamberAdapter:
    deadline_ts = cleanup_ts = math.inf

    def clock(self):
        now = time.monotonic()
        require(finite(now) and now >= getattr(self, "_last_clock", now), "invalid B1 clock")
        self._last_clock = now
        return now

    def utc_now(self):
        origin = getattr(self, "_utc_origin", None)
        mono = getattr(self, "_mono_origin", None)
        if origin is None or mono is None:
            return datetime.now(UTC)
        return origin + timedelta(seconds=time.monotonic() - mono)

    def __init__(self):
        from causalchamber import lab

        self._opened = self._submitted = self._cleanup_attempted = False
        self._mono_origin = time.monotonic()
        self._utc_origin = datetime.now(UTC)
        env = os.getenv("CAUSALCHAMBER_USER") or os.getenv("CAUSALCHAMBER_PASSWORD")
        path = None if env else str(Path("~/.config/causalchamber/credentials.ini").expanduser())
        try:
            self._lab = self.call(lab.login, credentials_file=path, verbose=False)
        except Exception as exc:
            if isinstance(exc, _ProviderFailure) and exc.fields["error_class"] == "KeyboardInterrupt":
                raise KeyboardInterrupt from None
            raise RuntimeError("B1 login failed") from None

    def call(self, operation, *args, cleanup=False, retain_late=False, before_invoke=None,
             on_response=None, on_opening=None, on_pending=None, on_observe=None, after_return=None, **kwargs):
        """One POSIX watchdog around the entire SDK operation, including streamed reads."""
        inferred = cleanup and getattr(self, "_cleanup_inferred_check", None) is not None
        if threading.current_thread() is not threading.main_thread() or any(signal.getitimer(signal.ITIMER_REAL)):
            if inferred:
                raise _InferredReleaseWithdrawn("watchdog")
            raise RuntimeError("B1 requires the main thread and an unused ITIMER_REAL")
        if signal.SIGALRM in signal.pthread_sigmask(signal.SIG_BLOCK, set()):
            if inferred:
                raise _InferredReleaseWithdrawn("watchdog")
            raise RuntimeError("B1 requires unblocked SIGALRM")
        cutoff = self.cleanup_ts if cleanup else self.deadline_ts

        def expired(*_):
            alarm[0] = True
            raise _WatchdogTimeout("B1 SDK watchdog")

        def cleanup_remaining(now):
            return window.remaining(now, self._last_cleanup_invoke_anchor, self._last_cleanup_invoke_utc)

        @_exact_decimal
        def inferred_budget(before):
            _check_watchdog()
            if not before > _TIMER_RESOLUTION_S:
                raise _InferredReleaseWithdrawn("expired") from TimeoutError("B1 cleanup watchdog expired")
            after = None
            if initial is None:
                # Without an absolute expiry, installation supplies the
                # pre-entry host sample. Refresh it for each HTTP check.
                if window.end is not None or window.entered:
                    window.host_remaining(adapter=self)
                if window.check_host_origin:
                    # Only the recovered clock can charge a pause within
                    # the wrapper bracket against the upper start bound.
                    try:
                        after, remaining = _fresh_cleanup(self, window, window.origin)
                    except _InferredReleaseWithdrawn:
                        raise
                    except Exception as exc:
                        _check_watchdog()
                        raise _InferredReleaseWithdrawn("clock_error") from exc
            else:
                after, remaining = _fresh_cleanup(self, window, initial)

            # The countdown can be sampled anywhere inside this inspection.
            # Charge the longest measured interval to its lower bound only.
            if initial is None and after is not None:
                window.host_remaining(adapter=self, refresh_utc=False)
            host_before = window.last_host
            armed, _ = signal.getitimer(signal.ITIMER_REAL)
            _check_watchdog()
            elapsed = Decimal(0)
            left = safe_cap = _decimal_seconds(CLEANUP)
            if initial is None:
                window.host_remaining(adapter=self, refresh_utc=False)
                elapsed = _elapsed_upper(host_before, window.last_host)
                safe_cap = 1 - elapsed
                left = min(window.host_deadline - _decimal_seconds(window.last_host),
                           _limit(host_before, 1, window.last_host))
                if after is None and window.host_decision is not None and window.last_utc is not None:
                    at = window.host_at()
                    if at > (window.last_at if window.last_at is not None else window.origin):
                        left = min(left, window.publish_host(self))
            if after is not None:
                post = self.clock()
                require(finite(post) and post >= after, "invalid B1 stop clock")
                adapter_elapsed = _elapsed_upper(after, post)
                elapsed = max(elapsed, adapter_elapsed)
                safe_cap = min(safe_cap, _decimal_seconds(CLEANUP) - adapter_elapsed)
                if post > after:
                    # Extend this UTC bracket, keeping SDK entry distinct
                    # from subsequent HTTP checks on the same watchdog.
                    remaining = _cleanup_observation(self, window, post, anchor=window.last_anchor,
                                                     utc=window.last_utc.isoformat())
                left = min(left, _limit(after, CLEANUP, post), remaining)
            armed_dec = _decimal_seconds(armed)
            budget = min(armed_dec - elapsed, safe_cap, left)
            if _timer_expired(budget):
                if (initial is None and after is not None and window.host_decision is not None
                        and window.last_utc is not None):
                    window.publish_host(self)
                raise _InferredReleaseWithdrawn("expired") from TimeoutError("B1 cleanup watchdog expired")
            # A fresh countdown can exactly equal the measured window. Apply
            # endpoint uncertainty only to the guaranteed duration above.
            if armed_dec > left:
                raise _InferredReleaseWithdrawn("watchdog")
            return float(budget)

        def send_budget():
            if inferred:
                try:
                    return inferred_budget(signal.getitimer(signal.ITIMER_REAL)[0])
                except Exception:
                    # The SDK already entered. Latch cancellation at HTTP
                    # without retroactively withdrawing the stop claim.
                    return 0.
            armed = _http_countdown(interrupted_read=interrupted_read, clock=emergency_clock, deadline=emergency_end)
            _check_watchdog()
            if not armed > 0:
                return 0.
            if emergency_end is not None:
                left = emergency_end - emergency_clock()
            else:
                now = self.clock()
                left = float(cleanup_remaining(now)) if cleanup else http_cutoff - now
            return min(left, armed)

        emergency_clock, emergency_end, interrupted_read = time.monotonic, None, False
        result = None
        invoked = returned = False
        strict_json = on_opening is None and on_response is None
        stop_evidence = _StopEvidence() if cleanup else None
        with (warnings.catch_warnings(),
              _sdk_http(on_response, send_budget=send_budget, retain_late=retain_late,
                        on_opening=on_opening, on_pending=on_pending, on_observe=on_observe,
                        strict_json=strict_json, stop_evidence=stop_evidence),
              _watchdog_scope() as alarm):
            warnings.filterwarnings("error", module=r"causalchamber\.lab\.lab")
            previous = signal.signal(signal.SIGALRM, expired)
            try:
                try:
                    if cleanup:
                        window = getattr(self, "_cleanup_window", None) or _CleanupWindow(cutoff, Decimal(0), None)
                        if inferred and not finite(window.host_origin):
                            raise _InferredReleaseWithdrawn("clock_error")
                        try:
                            initial, limit = _guard_cleanup(self, window, inferred)
                            _check_watchdog()
                        except (Exception, KeyboardInterrupt) as fault:
                            if inferred or (not alarm[0] and not isinstance(fault, TimeoutError)):
                                raise
                            interrupted_read = isinstance(fault, _InterruptedTimerRead)
                            if interrupted_read and self._last_cleanup_invoke is not None:
                                emergency_clock = self.clock
                            emergency_end = emergency_clock() + 1.
                            _replace_cleanup_alarm(self, alarm, fault)
                            initial, limit = self._last_cleanup_invoke, 1.
                        if inferred:
                            try:
                                inferred_budget(signal.getitimer(signal.ITIMER_REAL)[0])
                            except (TimeoutError, _InferredReleaseWithdrawn):
                                raise
                            except Exception as exc:
                                raise _InferredReleaseWithdrawn("clock_error") from exc
                            _check_watchdog()
                            window.entered = True
                        elif emergency_end is None:
                            if self._cleanup_clock_error is not None or _timer_expired(
                                    cleanup_remaining(self._last_cleanup_invoke)):
                                emergency_end = time.monotonic() + min(1., limit)
                    else:
                        initial = self.clock()
                        remaining = cutoff - initial
                        if not remaining > _TIMER_RESOLUTION_S:
                            raise TimeoutError("B1 deadline reached")
                        limit = min(B1_REQUEST_HARD_CAP_S, remaining)
                        http_cutoff = min(cutoff, initial + limit)
                        signal.setitimer(signal.ITIMER_REAL, limit)
                        if before_invoke is not None:
                            limit, http_cutoff = _prepare_invocation(self, initial, limit, cutoff, before_invoke)
                        _check_watchdog()
                    invoked = True
                    result = operation(*args, **kwargs)
                    returned = True
                finally:
                    try:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                    finally:
                        signal.signal(signal.SIGALRM, previous)
                if retain_late:
                    # A returned handle is still needed to stop the session.
                    if result is None:
                        _check_watchdog()
                    else:
                        self._opening_watchdog_fired = alarm[0]
                    return result
                _check_watchdog()
                if on_response is not None:
                    # Batch receipt has its own clock sample and deadline check.
                    return result
                now = self.clock()
                if ((initial is not None and now > min(cutoff, initial + limit))
                        or (cleanup and cleanup_remaining(now) < 0)):
                    raise TimeoutError("B1 deadline exceeded on return")
                if after_return is not None:
                    # Disarmed, with the local captures still intact.
                    after_return()
                return stop_evidence.resolve(result, returned=True) if cleanup else result
            except BaseException as exc:
                if alarm[0] and not isinstance(exc, (TimeoutError, KeyboardInterrupt, _InferredReleaseWithdrawn)):
                    exc = _WatchdogTimeout("B1 SDK watchdog")
                if not invoked:
                    if inferred and not isinstance(exc, _InferredReleaseWithdrawn):
                        reason = "expired" if isinstance(exc, TimeoutError) else "watchdog"
                        raise _InferredReleaseWithdrawn(reason) from exc
                    raise exc
                if alarm[0] and retain_late and result is not None and isinstance(exc, TimeoutError):
                    self._opening_watchdog_fired = True
                    return result
                failure = _ProviderFailure(exc)
                if cleanup:
                    # A late stop can still contradict the final wallet.
                    echo = stop_evidence.resolve(result, returned=returned, exc=exc)
                    failure.stop_response = _project_stop_response(echo)
                    failure.http_stop_response = stop_evidence.projected
            finally:
                if cleanup:
                    # Both SDK cleanup routes share this boundary. Keep only
                    # projected fields after disarm, independent of the return.
                    self._last_http_stop_response = stop_evidence.projected
                    for reply in stop_evidence.observed.values():
                        reply.clear()
                    stop_evidence.observed.clear()
        raise failure

    def account_snapshot(self):
        self._account_receipt_needed = False
        self._account_receipt_state = self._last_account_received = self._account_clock_error = None
        return _sdk_json_projection(self, "account", _project_account_snapshot, self._lab.get_account)

    def transactions(self):
        return _sdk_json_projection(self, "transactions", _transactions, self._lab.get_transactions,
                                    verbose=False, fetch_max=20)

    def inspect_chamber(self, chamber_id, config):
        require((chamber_id, config) == (CHAMBER_ID, CONFIG), "not the B1 chamber")
        return _sdk_json_projection(self, "chamber", _project_chamber_inspection, self._lab.get_chamber,
                                    chamber_id, verbose=False)

    @_sdk_boundary
    def open_session(self, chamber_id, config, duration):
        self._opening_watchdog_fired = False
        self._opening_receipt_needed = False
        self._last_opening_timing, self._last_opening_identity = {}, {}
        self._opening_receipt_state = self._last_opening_received = self._opening_clock_error = None
        require(type(duration) is int and (chamber_id, config, duration) == (CHAMBER_ID, CONFIG, B1_GROSS_CAP),
                "only the exact B1 booking is permitted")
        require(not self._opened and math.isfinite(self.deadline_ts), "missing or consumed B1 window")
        self._opened = True
        api = self._lab._API
        original = api.make_request
        requested = False
        opening_unresolved = opening_pending = capture_started = False
        opening_response = opening_capture = buffered = None

        def stamp_body(local):
            if self._opening_receipt_needed or self._opening_receipt_state is not None or (
                    local is not None and not _may_have_relative_deadline(local[0])):
                return
            self._opening_receipt_needed = True
            _stamp_receipt(self, "opening")

        def on_pending(pending):
            # Publish before the parser consumes an origin status. Even the
            # first line of its finally block can be interrupted by SIGALRM.
            nonlocal opening_pending
            opening_pending = pending

        def on_opening(response, local=None, may_have_relative=False, *, capture=None):
            nonlocal opening_unresolved, opening_response, opening_capture, buffered
            opening_unresolved = True
            if response is None:
                return
            if response is not opening_response:
                opening_response, opening_capture, buffered = response, None, None
            if capture is not None:
                opening_capture = capture
                return
            if buffered is None:
                buffered = local or _complete_local_body(response, opening_capture, allow_unobserved_encoded=False)
                if buffered is not None or may_have_relative:
                    stamp_body(buffered)

        def local_body(response):
            if response is not opening_response:
                return _complete_local_body(response, None, allow_unobserved_encoded=False)
            if opening_capture is not None and (
                    not opening_capture.delivered or opening_capture.read_error
                    or (opening_capture.may_have_relative and self._opening_receipt_state is None
                        and not self._opening_receipt_needed)):
                return None
            return buffered or _complete_local_body(response, opening_capture, allow_unobserved_encoded=False)

        def project(body):
            payload = body.get("session") if type(body) is dict else None
            require(type(payload) is dict, "invalid B1 opening response")
            self._last_opening_timing = _opening_timing(payload)
            identity = _session_identity(payload)
            require(identity or self._last_opening_timing, "empty B1 opening response")
            self._last_opening_identity = identity

        def capture(method, path, *args, **kwargs):
            nonlocal requested, capture_started
            require(not requested and (method, path) == ("POST", "sessions"), "unexpected opening request")
            requested = True
            response = original(method, path, *args, **kwargs)
            # A reply that failed to decode or was interrupted mid-projection
            # cannot be treated as a reply that omitted all optional fields.
            self._last_opening_identity = {"session_id": None}
            capture_started = True
            status = getattr(response, "status_code", None)
            if status is not None and 100 <= status < 200:
                return response
            # A synthetic SDK reply can supply its own JSON method. Whenever
            # local bytes exist, only their strict decode can supply evidence.
            local = local_body(response)
            if ((opening_capture is not None and response is not opening_response)
                    or (local is None and _body_consumed(response, opening_capture))):
                return response
            custom_json = "json" in getattr(response, "__dict__", {})
            if local is None and not custom_json and inspect.getattr_static(response, "content", None) is not None:
                # Requests' content property consumes a stream on first access.
                _ = response.content
                local = local_body(response)
            if custom_json or (local is None and opening_capture is None):
                body = response.json()
                local = local or local_body(response)
            if local is None and (opening_capture is not None or _body_consumed(response, None)):
                return response
            if status == 200 and opening_capture is None:
                stamp_body(local)
            if local is not None:
                try:
                    body = _decode_opening_json(*local)
                except (ValueError, LookupError):
                    # Leave identity unresolved. If the SDK can construct a
                    # handle, the runner must still release it exactly once.
                    return response
                # The SDK may derive handle deadlines from the same reply.
                # Give it the exact numbers already validated for the receipt.
                response.json = lambda **kwargs: body
            project(body)
            return response

        try:
            api.make_request = capture
            session = self.call(self._lab.new_session, chamber_id, config, duration, verbose=False,
                                retain_late=True, on_opening=on_opening, on_pending=on_pending,
                                before_invoke=getattr(self, "_before_open_invoke", None))
        finally:
            api.make_request = original
            if self._opening_receipt_state is None and self._last_opening_received is None:
                delivered = buffered or (_complete_local_body(opening_response, None, allow_unobserved_encoded=False)
                                         if opening_capture is None else None)
                if ((opening_capture is not None and (opening_capture.delivered or opening_capture.complete)
                     and opening_capture.may_have_relative)
                        or (delivered is not None and _may_have_relative_deadline(delivered[0]))):
                    self._opening_receipt_needed = True
            try:
                if (opening_unresolved or opening_pending) and not capture_started:
                    # Recover only completed local bytes after watchdog disarm.
                    # Never retry an interrupted decode or projection.
                    self._last_opening_identity = {"session_id": None}
                    with suppress(Exception):
                        local = local_body(opening_response)
                        if local is not None:
                            project(_decode_opening_json(*local))
            finally:
                _finalize_receipt(self, "opening")
                opening_response = opening_capture = buffered = None
        return _LiveSession(self, session, self._last_opening_timing, self._last_opening_identity,
                            self._last_opening_received)

    def stop_session(self, session_id):
        require(self._opened and _identifier(session_id) and session_id != SESSION_ID, "invalid B1 cleanup")
        _claim_cleanup(self)
        return _project_stop_response(self.call(self._lab.stop_session, session_id, verbose=False, cleanup=True))

    @_sdk_boundary
    def submit_batch(self, batch):
        require(self._opened and not self._submitted and digest(batch.instructions) == B1_SINGLE_WIRE_SHA256,
                "not the single B1 request")
        self._submitted = True
        with _sdk_csv_evidence() as reader:
            self._last_csv_reader = reader
            return self.call(batch.submit, on_response=reader.capture_response, on_observe=reader.observe_response,
                             before_invoke=getattr(self, "_before_submit_invoke", None))


DISCRETE_INT_COLUMNS = frozenset({
    "counter", "intervention", "red", "green", "blue", *UPSTREAM,
    "diode_ir_3", "t_ir_3", "diode_vis_3", "t_vis_3", *LEDS,
})
_CSV = "raw_sdk_response.csv"
_QUARANTINE = "raw_sdk_response_quarantine.json"
_SUPPORTED_STD_DTYPES = frozenset({
    "float16", "float32", "float64", "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
})


def _has_default_range_index(frame):
    index = frame.index
    return (type(index) is pd.RangeIndex and index.start == 0 and index.stop == len(frame)
            and index.step == 1 and index.name is None)


def _scalar(column, value):
    if type(value) is int or isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        return int(value)
    if isinstance(value, np.floating) and value.dtype.itemsize > 8:
        # A wide scalar can hide inside an otherwise supported object column.
        return bridge_replay._snapshot(value)
    if type(value) is float or isinstance(value, np.floating):
        if np.isfinite(value):
            number = float(value)
            if column in DISCRETE_INT_COLUMNS and number.is_integer() and value == int(number):
                return int(number)
            return number
    return value


def _frame_values(frame):
    # Column arrays retain object values and NumPy scalar types. Iterating a
    # common-dtype matrix could silently turn invalid booleans into numbers.
    arrays = [frame.iloc[:, i].array for i in range(frame.shape[1])]
    return zip(*arrays, strict=True) if arrays else (() for _ in frame.index)


def _convert(frame, columns, duplicate):
    expected = frame_map("B1")
    values = _frame_values(frame)
    if duplicate or any(type(k) is not str for k in columns) or set(columns) != STANDARD_COLUMNS:
        # Never overwrite conflicting SDK fields with planned metadata.
        return [{"quarantined_pairs": [[k, v] for k, v in zip(columns, row, strict=True)]} for row in values]
    rows = []
    for i, values_i in enumerate(values):
        row = {col: _scalar(col, v) for col, v in zip(columns, values_i, strict=True)}
        target = expected[i] if i < len(expected) else dict(block="B1", request=0, index=i, local=0, label="extra")
        row.update({k: target[k] for k in ROW_METADATA})
        rows.append(row)
    return rows


def _typed_value(value):
    """Keep source types even when a short CSV spelling would collapse two observations."""
    kind = type(value)
    if isinstance(value, (complex, np.complexfloating)):
        snapshot = dict(real=_typed_value(value.real), imag=_typed_value(value.imag))
    elif isinstance(value, (datetime, pd.Timedelta, np.datetime64, np.timedelta64)):
        snapshot = str(value)
    else:
        snapshot = bridge_replay._snapshot(value)
        if isinstance(snapshot, dict) and "__custody_type__" in snapshot and kind is not dict:
            return snapshot
    return {"__custody_type__": f"{kind.__module__}.{kind.__qualname__}", "value": snapshot}


def _frame_csv(frame, schema, *, index):
    try:
        with np.errstate(invalid="ignore"):
            return frame.to_csv(index=index).encode("utf-8")
    except OSError:
        raise
    except (Exception, KeyboardInterrupt) as exc:
        # A broken label or cell must not prevent the ordered typed snapshot.
        if isinstance(exc, KeyboardInterrupt):
            schema["csv_interrupted"] = True
        return None


def _part_summary(parts):
    return dict(csv_part_count=len(parts), csv_part_row_counts=[p["row_count"] for p in parts],
                csv_part_sha256s=[p["raw_csv_sha256"] for p in parts])


def _memory_summary(schema):
    # Direct adapters supply a single in-memory frame, with no upstream CSV text.
    parts = [] if "shape" not in schema else [dict(row_count=schema["shape"][0],
                                                  raw_csv_sha256=schema.get("raw_csv_sha256"))]
    return _part_summary(parts)


def _typed_frame(frame):
    return dict(index_values=[_typed_value(frame.index[i]) for i in range(len(frame))],
                typed_rows=[[_typed_value(v) for v in row] for row in _frame_values(frame)])


def _quarantined_part(part):
    data = part.copy()
    frame = data.pop("frame")
    if data["status"] == "parsed":
        data.update(_typed_frame(frame))
    elif data["status"] == "unvisited" and data["raw_csv_utf8"] is not None:
        try:
            data["csv_surplus_fields"] = _csv_surplus(data["raw_csv_utf8"])
        except OSError:
            raise
        except (Exception, KeyboardInterrupt) as exc:
            # A later successful inspection cannot reconstruct a transient
            # interruption. Keep it separate from the SDK's single failure.
            data["width_error"] = _csv_part_error(exc)
    return data


def _complete_envelope(schema):
    return schema["envelope_complete"] is True and schema["envelope_defects"] == []


def seal_and_convert_b1_response(response, *, seal=None, csv_parts=None, envelope_complete=True,
                                 envelope_defects=(), quarantine_only=False, synced_csv=None):
    """Sync the SDK DataFrame reserialization or quarantine before replay conversion."""
    multipart = isinstance(response, tuple) and len(response) == 2 and isinstance(response[0], pd.DataFrame)
    if multipart:
        response, images = response
    observed = csv_parts is not None
    envelope = dict(envelope_complete=envelope_complete, envelope_defects=list(envelope_defects))
    schema = dict(quarantined=True, sdk_csv_observed=observed, **envelope)
    # The SDK returns only its last parsed frame. Never single it out when
    # custody spans multiple parts, including a failure on a later part.
    if observed and (len(csv_parts) > 1 or response is None):
        payload = dict(schema=schema)
    elif isinstance(response, pd.DataFrame):
        columns = list(response.columns)
        # Use positional labels for broken indexes so even an unhashable
        # column name cannot prevent quarantine of the remaining cells.
        frame = response
        if not all(type(c) is str for c in columns):
            frame = response.copy(deep=False)
            frame.columns = range(len(columns))
            columns = bridge_replay._snapshot(columns)
        names = [c if type(c) is str else canonical(c).decode() for c in columns]
        dtypes = list(map(str, frame.dtypes))
        duplicate = len(names) != len(set(names))
        index = frame.index
        surplus = csv_parts[0]["csv_surplus_fields"] if csv_parts else frame.attrs.get("b1_csv_surplus_fields", 0)
        schema = dict(**envelope, sdk_csv_observed=observed, shape=list(frame.shape), columns=columns,
                      has_duplicate_columns=duplicate,
                      dtypes=dict(zip(names, dtypes, strict=True)), ordered_dtypes=dtypes,
                      unsupported_dtypes=sorted(set(dtypes) - _SUPPORTED_STD_DTYPES - {"object"}),
                      index_type=type(index).__name__, index_dtype=str(index.dtype),
                      index_name=bridge_replay._snapshot(index.name),
                      index_names=bridge_replay._snapshot(list(index.names)),
                      index_range=[index.start, index.stop, index.step] if type(index) is pd.RangeIndex else None,
                      csv_surplus_fields=surplus,
                      has_default_range_index=_has_default_range_index(frame) and surplus == 0)
        # A disarmed conversion fault can still leave a fully parsed frame.
        # Never repeat serialization or numeric verification on this path.
        raw = synced_csv if quarantine_only else _frame_csv(response, schema, index=False)
        if raw is not None:
            schema["raw_csv_sha256"] = sha256(raw).hexdigest()
            schema.update(_part_summary(csv_parts) if observed else _memory_summary(schema))
            if observed and len(csv_parts) == 1:
                schema["sdk_csv_utf8"] = csv_parts[0]["raw_csv_utf8"]
            if (not quarantine_only and _complete_envelope(schema) and not multipart
                    and (not observed or (len(csv_parts) == 1 and csv_parts[0]["status"] == "parsed"
                                          and csv_parts[0]["frame"] is response))
                    and _lossless_frame(raw, frame, schema)):
                if seal is not None:
                    seal(_CSV, raw, schema)
                rows = _convert(frame, columns, duplicate or frame is not response)
                return dict(raw_bytes=raw, raw_filename=_CSV, schema=schema, rows=rows)
        schema["quarantined"] = True
        schema.pop("sdk_csv_utf8", None)
        payload = dict(schema=schema, **_typed_frame(frame))
        if raw is not None:
            payload.update(raw_csv_utf8=raw.decode("utf-8"), raw_csv_sha256=schema["raw_csv_sha256"])
            if quarantine_only:
                schema["synced_csv_sha256"] = schema["raw_csv_sha256"]
        if not quarantine_only and not schema["has_default_range_index"]:
            indexed = _frame_csv(response, schema, index=True)
            if indexed is not None:
                schema["raw_csv_with_index_sha256"] = sha256(indexed).hexdigest()
                payload.update(raw_csv_with_index_utf8=indexed.decode("utf-8"),
                               raw_csv_with_index_sha256=schema["raw_csv_with_index_sha256"])
    else:
        payload = bridge_replay._snapshot(response)
        if observed:
            payload = dict(schema=schema, unexpected_response=payload)
    if multipart:
        if isinstance(images, list):
            payload["image_count"] = len(images)
            payload["images"] = [dict(shape=list(image.shape), dtype=str(image.dtype))
                                 if isinstance(image, np.ndarray) else bridge_replay._snapshot(image)
                                 for image in images]
        else:
            payload["images"] = bridge_replay._snapshot(images)
    width_timeout = None
    if observed:
        payload["csv_parts"] = []
        for part in csv_parts:
            try:
                data = _quarantined_part(part)
            except TimeoutError as exc:
                if _watchdog_active() or part["status"] != "unvisited":
                    raise
                # Release is complete. Preserve the unparsed tail before
                # reporting this separate local interruption to _capture.
                width_timeout = exc
                data = dict(part, width_error=_csv_part_error(exc))
                data.pop("frame")
            payload["csv_parts"].append(data)
    schema.update(_part_summary(csv_parts) if observed else _memory_summary(schema))
    raw = canonical(payload)
    if seal is not None:
        seal(_QUARANTINE, raw, schema)
    if width_timeout is not None:
        raise width_timeout
    return dict(raw_bytes=raw, raw_filename=_QUARANTINE, schema=schema,
                rows=[{"quarantined_response": payload}])


_GENESIS = dict(**_HOLDS, block="B1", gross_reserved=0, attempts=0, retries=0, purchases=0,
                inactive_bridge_ledger_sha256=INACTIVE_BRIDGE_LEDGER_SHA256)
_BINDINGS = ("grant_sha256", "approved_transport_commit", "reviewed_offline_commit", "reviewed_offline_manifest_sha256",
             "inactive_bridge_ledger_sha256", "executable_bundle_sha256", "live_b1_code_sha256",
             "plan_sha256", "wire_list_sha256", "single_request_wire_sha256", "frame_map_sha256", "output_dir")


def _intent(grant, prior, when, authority_root):
    fields = {key: grant[key] for key in _BINDINGS}
    return dict(_GENESIS, **fields, intent_utc=when, wallet_before=EXPECTED_INITIAL_WALLET,
                campaign_root=grant["campaign_dir"], authority_root=authority_root,
                gross_reserved=B1_GROSS_CAP, attempts=1, frozen=True, reconciled=False, passed=False,
                conditioning_screen_passed=False, preflight_transaction_ids=_transaction_ids(prior),
                preflight_transaction_count=len(prior), preflight_transaction_sha256=digest(prior))


def _transition(previous, state):
    return dict(predecessor=digest(previous), state=state, sha256=digest(state))


def _acknowledgment(payload, receipt_sha256):
    return canonical(dict(transition_sha256=sha256(payload).hexdigest(), receipt_sha256=receipt_sha256))


class B1AuthorityJournal:
    """Hold the campaign lock from before provider access through independent readback."""

    def __init__(self, campaign_root):
        self.root = Path(campaign_root).absolute()
        require(not self.root.is_relative_to(PILOT_DIR) or self.root == DEFAULT_CAMPAIGN_DIR,
                "cannot use a historical pilot directory")
        require(not any(self.root.is_relative_to(p) for p in (ARCHIVE_DIR, C3_V5_ARCHIVE_DIR)),
                "cannot use an archive")
        self._fd = None

    @contextmanager
    def locked(self, *, anchor=None):
        with _directory(self.root, create=True) as fd:
            self.root = self.root.resolve(strict=True)
            require(os.path.samestat(os.fstat(fd), self.root.stat()), "changed B1 campaign")
            if anchor is not None and os.path.sameopenfile(fd, anchor._fd):
                yield anchor
                return
            info = os.fstat(fd)
            require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700,
                    "B1 requires a private campaign directory")
            lock = os.open("campaign.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                           0o600, dir_fd=fd)
            try:
                info = os.fstat(lock)
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.geteuid()
                        and stat.S_IMODE(info.st_mode) == 0o600, "unsafe campaign lock")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.fsync(fd)
                self._fd = fd
                yield self
            finally:
                self._fd = None
                os.close(lock)

    def check_unused(self, output_dir=None):
        require(self._fd is not None, "campaign lock required")
        files = os.listdir(self._fd)
        if any(name.startswith("transition-") for name in files):
            raise PermissionError(_CONSUMED)
        if output_dir is not None:
            require(_safe_segment(output_dir) and output_dir not in files, "occupied B1 output")

    @contextmanager
    def output(self, name):
        self.check_unused(name)
        os.mkdir(name, 0o700, dir_fd=self._fd)
        os.fsync(self._fd)
        out = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self._fd)
        try:
            yield out
        finally:
            os.close(out)

    def begin_b1(self, grant, prior, when, authority_root):
        self.check_unused()
        intent = _intent(grant, prior, when, authority_root)
        _write_at(self._fd, "transition-0.json", canonical(_transition(_GENESIS, intent)))
        return intent

    def finish(self, intent, final):
        require(self._fd is not None and final["frozen"] is True and final["attempts"] == 1
                and _read_at(self._fd, "transition-0.json") == canonical(_transition(_GENESIS, intent)),
                "missing or changed B1 intent")
        payload = canonical(_transition(intent, final))
        _write_at(self._fd, "transition-1.json", payload)
        # Publish the acknowledgment only after both the file and directory sync succeeded.
        marker = _acknowledgment(payload, final["receipt_sha256"])
        try:
            _write_at(self._fd, "transition-1.committed", marker)
        except BaseException:
            self._withdraw_marker()
            raise

    def _withdraw_marker(self):
        """Best effort under lock. Both transition JSON files are permanent."""
        try:
            os.unlink("transition-1.committed", dir_fd=self._fd)
            os.fsync(self._fd)
        except OSError:
            pass


def _log(fd, event, **data):
    _write_at(fd, "events.jsonl", canonical(dict(event=event, **data)) + b"\n", append=True)


def _preflight(adapter):
    try:
        account = adapter.account_snapshot()
        require(type(account) is dict and type(account["wallet_credits"]) is int
                and account["wallet_credits"] == EXPECTED_INITIAL_WALLET
                and type(account["active_sessions"]) is list and not account["active_sessions"]
                and type(account.get("active_experiments", [])) is list and not account.get("active_experiments"),
                "unavailable B1 wallet")
        prior = _transactions(adapter.transactions())
        _prior_ids(prior)
        chamber = _check_device(adapter.inspect_chamber(CHAMBER_ID, CONFIG))
        return prior, chamber
    except Exception:
        raise PermissionError("B1 provider preflight failed") from None


@_exact_decimal
def _opening_bounds(timing, *, include_booked=False):
    bounds = {f"opening.{key}": timing[key] for key in _ALTERNATE_DEADLINES if key in timing}
    if "expires_on" in timing:
        bounds["opening.expires_on"] = _json_timestamp(timing["expires_on"])
    # Reject an invalid component independently. It must neither participate
    # in addition nor hide a valid expiry on the response or the handle.
    start = _json_timestamp(timing.get("started_on"))
    duration = timing.get("duration_seconds")
    if "duration_seconds" in timing and (type(duration) is not int or duration != B1_GROSS_CAP):
        bounds["opening.duration_seconds"] = duration = None
    if "started_on" in timing:
        if not _valid_session_timing({"started_on": start}):
            bounds["opening.started_on"] = None
        elif duration is not None or include_booked:
            # Preserve an exact decimal sum even across a change of float spacing.
            end = start + B1_GROSS_CAP if type(start) is int else _utc_epoch(start) + B1_GROSS_CAP
            bounds[_DURATION_END if duration is not None else _BOOKED_END] = _json_timestamp(end)
    return bounds


@_exact_decimal
def _decimal_seconds(duration):
    if isinstance(duration, timedelta):
        return Decimal(duration // timedelta(microseconds=1)) / 1_000_000
    return Decimal(str(duration))


@_exact_decimal
def _utc_epoch(value):
    """Return exact epoch seconds without rounding Unix timestamps to microseconds."""
    if type(value) is str and _DECIMAL_TOKEN.fullmatch(value):
        try:
            value = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError("invalid Unix timestamp") from exc
    elif isinstance(value, (datetime, str)):
        return _decimal_seconds(_utc(value) - _EPOCH)
    if not isinstance(value, Decimal):
        require(finite(value), "invalid Unix timestamp")
        value = _decimal_seconds(value)
    require(value.is_finite() and _MIN_EPOCH <= value < _EPOCH_LIMIT, "Unix timestamp out of range")
    return value


@_exact_decimal
def _floor_utc(epoch):
    """Only live timer cutoffs and serialized UTC stamps use whole microseconds."""
    return _EPOCH + timedelta(microseconds=math.floor(epoch * 1_000_000))


@_exact_decimal
def _limit(mono, duration, now=None):
    """Return an absolute stamp for the trace or exact seconds left for a timer."""
    if now is None:
        return float(_decimal_seconds(mono) + _decimal_seconds(duration))
    # Never convert a short residual to a large absolute float and back.
    return _decimal_seconds(duration) - (Decimal(str(now)) - Decimal(str(mono)))


@_exact_decimal
def _project(instant, mono, utc, now=None):
    return _limit(mono, _utc_epoch(instant) - _utc_epoch(utc), now)


def _gate_brackets(record, gate):
    """A UTC reading falls somewhere between its two monotonic endpoints."""
    samples = record.get(f"{gate}_clock_samples") or ()
    for sample in samples:
        yield sample["mono"], sample.get("after", sample["mono"]), sample["utc"]
    stamp = record.get(f"{gate}_checked_utc")
    if stamp is not None and (not samples or samples[-1]["utc"] != stamp):
        mono = record[f"t_{gate}_invoke"]
        yield mono, mono, stamp


def _open_anchors(record):
    for mono, _, utc in _gate_brackets(record, "open"):
        yield mono, utc


class _Phase(IntEnum):
    """Observation order is independent of ties on either clock."""

    BOOKING = 0
    OPENING_RECEIVED = 1
    BOOT = 2
    ADMISSION = 3
    SUBMIT = 4
    RECEIVE = 5
    SNAPSHOT_RECEIVED = 6
    SNAPSHOT = 7
    DISCOVERY = 8
    CLOSE_START = 9
    CLOSE_INVOKE = 10
    CLOSE_HTTP = 11
    CLOSE_END = 12
    POSTFLIGHT = 13


def _ranked_brackets(record, *, through, include_recv=True):
    """Yield each independent UTC reading once, only up to the decision being replayed."""
    errors = record.get("clock_errors", ())

    def point(rank, phase, mono, utc):
        # Only receipts can retain a validated pair after an interrupted
        # conversion. Other failed clocks can contain copied elapsed stamps.
        recovered = (phase in ("opening_received", "recovery_snapshot_received")
                     and record.get("local_errors", {}).get(phase, {}).get("error_class") == "TimeoutError")
        if mono is not None and utc is not None and (phase not in errors or recovered):
            yield rank, mono, mono, utc

    for bracket in _gate_brackets(record, "open"):
        yield _Phase.BOOKING, *bracket
    yield from point(_Phase.OPENING_RECEIVED, "opening_received", record.get("t_opening_received"),
                     record.get("opening_received_utc"))
    yield from point(_Phase.BOOT, "open", record.get("t_open"), record.get("t_open_utc"))
    if through == "boot":
        return
    yield from point(_Phase.ADMISSION, "admission", record.get("t_dispatch_check"), record.get("dispatch_checked_utc"))
    for bracket in _gate_brackets(record, "submit"):
        yield _Phase.SUBMIT, *bracket
    if through == "submit":
        return
    if include_recv:
        yield from point(_Phase.RECEIVE, "receive", record.get("t_recv"), record.get("t_recv_utc"))
    if through == "receipt":
        return
    recovery = record.get("recovery_observation") or {}
    yield from point(_Phase.SNAPSHOT_RECEIVED, "recovery_snapshot_received", recovery.get("snapshot_received_at"),
                     recovery.get("snapshot_received_utc"))
    yield from point(_Phase.SNAPSHOT, "recovery_snapshot", recovery.get("snapshot_at"), recovery.get("snapshot_utc"))
    if recovery.get("observed_utc") is not None and "recovery_observed" not in errors:
        yield _Phase.DISCOVERY, recovery["observed_anchor_at"], recovery["observed_at"], recovery["observed_utc"]
    checks = recovery.get("release_checks") or ()
    if checks:
        for check in checks:
            if check["utc"] is not None:
                invoked = check is checks[-1] and record.get("t_close_invoke") is not None
                rank = _Phase.CLOSE_INVOKE if invoked else _Phase.CLOSE_START
                yield rank, check["anchor"], check["at"], check["utc"]
    else:
        yield from point(_Phase.CLOSE_START, "close_start", record.get("t_close_start"), record.get("t_close_start_utc"))
        if record.get("t_close_invoke_utc") is not None:
            yield (_Phase.CLOSE_INVOKE, record["t_close_invoke_anchor"], record["t_close_invoke"],
                   record["t_close_invoke_utc"])
    if through == "settlement":
        for check in record.get("close_http_samples") or ():
            yield _Phase.CLOSE_HTTP, check["anchor"], check["at"], check["utc"]
        yield from point(_Phase.CLOSE_END, "close_end", record.get("t_close_end"), record.get("t_close_end_utc"))
        yield from point(_Phase.POSTFLIGHT, "postflight", record.get("last_clock"), record.get("postflight_utc"))


def _provider_brackets(record, *, through, include_recv=True):
    for _, mono, at, utc in _ranked_brackets(record, through=through, include_recv=include_recv):
        yield mono, at, utc


def _ranked_anchors(record, *, include_recv=False, include_close_start=False, include_settlement=False):
    through = ("settlement" if include_settlement else "release" if include_close_start
               else "receipt" if include_recv else "submit")
    for rank, mono, _, utc in _ranked_brackets(record, through=through, include_recv=include_recv):
        yield rank, mono, utc


def _provider_anchors(record, *, include_recv=False, include_close_start=False, include_settlement=False):
    """Absolute deadlines use the leading endpoint of each observation from booking onward."""
    for _, mono, utc in _ranked_anchors(record, include_recv=include_recv, include_close_start=include_close_start,
                                       include_settlement=include_settlement):
        yield mono, utc


def _grant_anchors(record):
    yield record["t_preflight"], record["preflight_utc"]
    yield from _provider_anchors(record)


def _grant_valid(record, expiry, mono, utc):
    return utc < expiry and mono < min(_project(expiry, m, u) for m, u in _grant_anchors(record))


@_exact_decimal
def _start_projection(start, mono, utc):
    return _decimal_seconds(mono) + (_utc_epoch(start) - _utc_epoch(utc))


@_exact_decimal
def _project_start(start, anchors):
    """Independent observations constrain start even when their UTC values coincide."""
    return float(max(_start_projection(start, mono, utc) for mono, utc in anchors))


@_exact_decimal
def _start_in_bracket(start, anchor, at, utc, invoked, active_at):
    """The range of projected starts must intersect [invocation, first activity]."""
    return (_start_projection(start, anchor, utc) <= _decimal_seconds(active_at)
            and (invoked is None or _start_projection(start, at, utc) >= _decimal_seconds(invoked)))


@_exact_decimal
def _clock_skew(record):
    skew = record.get("cross_host_skew_s", 0.0)
    return _decimal_seconds(skew) if skew else Decimal(0)


@_exact_decimal
def _start_fits_booking(record, start, active_at, *, through):
    """Require a feasible start in [t_open_invoke, active_at] within bounded cross-host NTP skew."""
    invoked = record["t_open_invoke"]
    start = _utc_epoch(start)
    skew = _clock_skew(record)
    open_brackets = list(_gate_brackets(record, "open"))
    if (invoked is None or active_at is None or not open_brackets
            or start + skew < _utc_epoch(record["preflight_utc"])
            or any(start + skew < _utc_epoch(utc) for _, _, utc in open_brackets)):
        return False

    def latest(brackets):
        return max(_start_projection(start, anchor, utc) for anchor, _, utc in brackets)

    # Only the final gate and first activity can establish the lower bound.
    # Neither a preliminary observation nor a later UTC stall can rescue it.
    initial = [open_brackets[-1]]
    phase, at, stamp = "open", record.get("t_open"), record.get("t_open_utc")
    if at is None:
        recovery = record.get("recovery_observation") or {}
        phase, at, stamp = "recovery_snapshot", recovery.get("snapshot_at"), recovery.get("snapshot_utc")
    if at is not None and stamp is not None and phase not in record.get("clock_errors", ()):
        initial.append((at, at, stamp))
    if latest(initial) + skew < _decimal_seconds(invoked):
        return False

    # Every independent pair available at this decision still limits the latest possible start.
    preflight = _start_projection(start, record["t_preflight"], record["preflight_utc"])
    return max(preflight, latest(_provider_brackets(record, through=through))) - skew <= _decimal_seconds(active_at)


@_exact_decimal
def _opening_started(record):
    """Use only observations available at boot completion, including during replay."""
    if "started_on" not in record["opening_timing"]:
        return True
    start = _utc_epoch(record["opening_timing"]["started_on"])
    skew = _clock_skew(record)
    return (start - skew <= _utc_epoch(record["provider_deadline"]["observed_utc"])
            and _start_fits_booking(record, start, record["t_open"], through="boot"))


class _RelativeBound(NamedTuple):
    phase: _Phase
    mono: float | None
    utc: str | datetime | None
    duration: Decimal
    utc_end: Decimal | None


class _SessionBounds(NamedTuple):
    start: Decimal | None
    absolute_end: Decimal | None
    relative_bounds: tuple[_RelativeBound, ...]
    combined_end: Decimal | None


def _opening_origin(record):
    # Without a handle the opening may date back to the booking check.
    if record.get("t_open") is None:
        return _Phase.BOOKING, record.get("t0"), record.get("open_checked_utc")
    receipt = _opening_receipt(record)
    if receipt is not None:
        return _Phase.OPENING_RECEIVED, *receipt
    mono = None if "open" in record.get("clock_errors", ()) else record["t_open"]
    return _Phase.BOOT, mono, record.get("t_open_utc")


def _snapshot_origin(recovery):
    if "snapshot_received_at" in recovery or "snapshot_received_utc" in recovery:
        return _Phase.SNAPSHOT_RECEIVED, recovery.get("snapshot_received_at"), recovery.get("snapshot_received_utc")
    return _Phase.SNAPSHOT, recovery.get("snapshot_at"), recovery.get("snapshot_utc")


def _stop_origin(record):
    for rank, key in ((_Phase.CLOSE_INVOKE, "t_close_invoke"), (_Phase.CLOSE_START, "t_close_start"),
                      (_Phase.CLOSE_END, "t_close_end")):
        stamp = record.get(key + "_utc")
        if stamp is not None:
            return rank, record.get(key), stamp
    return _Phase.CLOSE_END, None, None


@_exact_decimal
def _session_bounds(record, *, discovery):
    """Keep absolute ends separate from durations that begin at different observations."""
    recovery = record.get("recovery_observation") or {}
    active = recovery.get("active_sessions")
    row = active[0] if active and len(active) == 1 else None
    stops = () if discovery else (record.get("stop_response"), record.get("http_stop_response"))
    opening = record["opening_timing"]
    timing = _combined_timing(opening, row, *stops)
    if timing is None:
        return None
    try:
        start = _utc_epoch(timing["started_on"]) if "started_on" in timing else None
        absolute = [_utc_epoch(timing["expires_on"])] if "expires_on" in timing else []
        if start is not None:
            absolute.append(_utc_epoch(start + B1_GROSS_CAP))
        relative = []
        observations = [(opening, _opening_origin(record)), (row, _snapshot_origin(recovery))]
        observations.extend((stop, _stop_origin(record)) for stop in stops if stop is not None)
        for observation, (phase, mono, stamp) in observations:
            if observation is None:
                continue
            if "expires_at" in observation:
                absolute.append(_deadline_instant("expires_at", observation["expires_at"], None))
            if "deadline_remaining_s" in observation:
                duration = observation["deadline_remaining_s"]
                end = _deadline_instant("deadline_remaining_s", duration, stamp)
                if end is None and phase >= _Phase.SNAPSHOT_RECEIVED:
                    return None
                relative.append(_RelativeBound(phase, mono, stamp, _decimal_seconds(duration), end))
        combined = min([*absolute, *(b.utc_end for b in relative if b.utc_end is not None)], default=None)
        if start is not None and combined is not None and start >= combined:
            return None
        return _SessionBounds(start, min(absolute, default=None), tuple(relative), combined)
    except TimeoutError:
        raise
    except (OverflowError, OSError, ValueError):
        return None


def _session_interval(record, *, discovery):
    bounds = _session_bounds(record, discovery=discovery)
    return None if bounds is None else (bounds.start, bounds.combined_end)


def _first_active_observation(record):
    if record["t_open"] is not None:
        observed = (record["provider_deadline"] or {}).get("observed_utc")
        mono = None if "open" in record.get("clock_errors", ()) else record["t_open"]
        return mono, record.get("t_open_utc") or observed
    recovery = record["recovery_observation"]
    if recovery and recovery.get("active_sessions"):
        return recovery["snapshot_at"], recovery["snapshot_utc"]
    return None, None


def _snapshot_start_limit(record):
    """A genuine body receipt can tighten the upper bound before the wrapper returns."""
    recovery = record["recovery_observation"]
    at = recovery["snapshot_at"]
    phase = "recovery_snapshot_received"
    if (phase in record.get("clock_errors", ())
            and record.get("local_errors", {}).get(phase, {}).get("error_class") != "TimeoutError"):
        return at, None
    received = recovery.get("snapshot_received_at")
    return (min(at, received) if received is not None else at), recovery.get("snapshot_received_utc")


def _relative_cutoff(bound, anchors, now, *, settlement=False):
    """Only a lost monotonic origin permits projection across earlier pairs."""
    cutoff = math.inf if bound.mono is None else _limit(bound.mono, bound.duration, now)
    if bound.utc_end is None:
        return cutoff
    origin = _utc_epoch(bound.utc)
    for phase, mono, utc in anchors:
        if bound.mono is not None and (phase < bound.phase or mono < bound.mono):
            continue
        stamp = _utc_epoch(utc)
        if phase >= bound.phase:
            if settlement and stamp < origin:
                return None
            left = bound.duration - max(Decimal(0), stamp - origin)
        else:
            left = bound.utc_end - stamp
        cutoff = min(cutoff, _limit(mono, left, now))
    return cutoff


@_exact_decimal
def _lifetime_limits(record, explicit_end=None, *, bounds=None, include_recv=True, include_close_start=True,
                     include_settlement=False, now=None, through=_Phase.POSTFLIGHT):
    """Project absolute ends from booking and each duration from its own phase."""
    if bounds is None and (explicit_end is not None or include_settlement) and "opening_timing" in record:
        bounds = _session_bounds(record, discovery=not include_settlement)
    # An interval end passed back by a caller can come from a duration.
    # Project its constituent bounds separately instead of backdating that duration.
    if bounds is not None and explicit_end == bounds.combined_end:
        explicit_end = None
    anchors = tuple(_ranked_anchors(record, include_recv=include_recv, include_close_start=include_close_start,
                                    include_settlement=include_settlement))
    active_at, active_utc = _first_active_observation(record)
    end, cutoff = explicit_end, math.inf
    relative = []
    if bounds is not None:
        if bounds.absolute_end is not None:
            end = bounds.absolute_end if end is None else min(end, bounds.absolute_end)
        relative.extend(b for b in bounds.relative_bounds if b.phase <= through)
    if end is not None:
        for _, mono, utc in anchors:
            cutoff = min(cutoff, _project(end, mono, utc, now))
    if active_at is not None or active_utc is not None:
        phase = _Phase.BOOT if record.get("t_open") is not None else _Phase.SNAPSHOT
        active_end = None if active_utc is None else _utc_epoch(active_utc) + B1_GROSS_CAP
        relative.append(_RelativeBound(phase, active_at, active_utc, Decimal(B1_GROSS_CAP), active_end))
    for bound in relative:
        bound_cutoff = _relative_cutoff(bound, anchors, now, settlement=include_settlement)
        if bound_cutoff is None:
            return None, None
        cutoff = min(cutoff, bound_cutoff)
        if bound.utc_end is not None:
            end = bound.utc_end if end is None else min(end, bound.utc_end)
    return end, cutoff


@_exact_decimal
def _settlement_remaining(record, explicit_end, mono, utc, *, bounds=None, through=_Phase.POSTFLIGHT):
    """Intersect lifetime and provider limits on both clocks, excluding synthetic stress charges."""
    limit, remaining = _lifetime_limits(record, explicit_end, bounds=bounds, include_settlement=True,
                                        now=mono, through=through)
    if remaining is None:
        return None
    evidence = record["provider_deadline"]
    if evidence is not None:
        relative = evidence["sources"].keys() & _RELATIVE_DEADLINES
        receipt = _opening_receipt(record)
        if (relative and (receipt is None or "deadline_remaining_s" in relative) and evidence["observed_utc"] is None
                and "open" in record.get("clock_errors", ())):
            # A live timer can fall back to booking. Neither boot clock can
            # establish the unused-time maximum for financial reconciliation.
            return None
        provider_end, provider_remaining = _provider_limits(
            record, include_recv=True, include_close_start=True, include_settlement=True, now=mono)
        if provider_remaining is None:
            return None
        if provider_end is not None:
            limit = min(limit, provider_end) if limit is not None else provider_end
        remaining = min(remaining, provider_remaining)
        if utc is not None:
            if evidence["observed_utc"] is not None and _utc_epoch(utc) < _utc_epoch(evidence["observed_utc"]):
                return None
            for source in relative:
                _, stamp = _deadline_origin(source, None, evidence["observed_utc"], receipt)
                if stamp is None:
                    continue
                elapsed = _utc_epoch(utc) - _utc_epoch(stamp)
                if elapsed < 0:
                    return None
                duration = _decimal_seconds(evidence["sources"][source])
                remaining = min(remaining, duration - elapsed)
    if utc is not None and limit is not None:
        remaining = min(remaining, limit - _utc_epoch(utc))
    return remaining


@_exact_decimal
def _unused_fits(record, start, end, refund):
    """Intersect expiry and booked lifetime at the latest known pre-stop time."""
    active_at, active_utc = _first_active_observation(record)
    if record["t_close_invoke"] is not None:
        mono = record["t_close_invoke"]
        utc = record["t_close_invoke_utc"] or record["t_close_start_utc"]
    elif record["t_close_start"] is not None:
        mono, utc = record["t_close_start"], record["t_close_start_utc"]
    elif active_at is None:
        return True  # Automatic closure was already observed before recovery.
    elif record["t_recv"] is not None:
        mono, utc = record["t_recv"], record["t_recv_utc"]
    elif record["t_send"] is not None:
        mono, utc = record["t_send"], record["submit_checked_utc"]
    else:
        mono, utc = active_at, active_utc
    if start is not None:
        booked_end = start + B1_GROSS_CAP
        end = booked_end if end is None else min(end, booked_end)
    if end is not None and utc is None:
        return False
    remaining = _settlement_remaining(record, end, mono, _utc(utc) if utc is not None else None)
    if remaining is None:
        return False
    maximum = min(Decimal(B1_GROSS_CAP), remaining + _clock_skew(record))
    if maximum < 0:
        return False
    for stop in (record["stop_response"], record.get("http_stop_response")):
        if stop is None or "unused_seconds" not in stop:
            continue
        unused = _json_timestamp(stop["unused_seconds"], allow_zero=True)
        if unused is None or not 0 <= _decimal_seconds(unused) <= maximum:
            return False
    return not refund or refund <= math.floor(maximum)


@_exact_decimal
def _session_covers_activity(record, refund=None, *, discovery=False):
    """Reconstruct discovery using only evidence available before the stop."""
    if record.get("receipt_reversals"):
        return False
    recovery = record["recovery_observation"]
    if recovery and recovery.get("release_outcome") == "withdrawn":
        return False
    active = recovery and recovery["active_sessions"]
    bounds = _session_bounds(record, discovery=discovery)
    if bounds is None:
        return False
    start, end = bounds.start, bounds.combined_end
    if not discovery:
        faults = {"opening_received", "recovery_snapshot_received", "cleanup_watchdog",
                  "close_start_utc", "close_invoke_utc", "close_end_utc"}
        if record.get("t_open_utc") is not None:
            faults.add("postflight_utc")
        if (record.get("postflight_reversal_utc") is not None
                or faults.intersection(record["local_errors"]) or not _close_invoke_in_order(record)
                or not _close_utc_in_order(record)):
            return False
    if not discovery and recovery:
        for key in ("t_close_start", "t_close_invoke", "t_close_end"):
            if record[key] is None:
                continue
            utc = record[key + "_utc"]
            if utc is None or recovery["observed_utc"] is None or _utc(utc) < _utc(recovery["observed_utc"]):
                return False
    active_at, active_utc = _first_active_observation(record)
    # A matched charge and full refund leave the original wallet unchanged.
    settled = recovery and not active and (
        recovery["wallet_credits"] not in (None, EXPECTED_INITIAL_WALLET)
        or recovery["fresh_transactions"]
        or (not discovery and recovery["fresh_transactions"] is None
            and recovery["active_sessions"] is not None and bool(refund))
    )
    if (active or settled) and recovery["snapshot_utc"] is None:
        return False
    if record["t_open"] is None and start is end is active_at is None:
        return discovery or _unused_fits(record, start, end, refund)
    if record["t_open"] is not None:
        observed_mono, observed_utc = active_at, active_utc
    elif recovery:
        observed_mono, observed_utc = recovery["observed_at"], recovery["observed_utc"]
    else:
        observed_mono, observed_utc = record["last_clock"], record["postflight_utc"]
    # With no SDK echo or absolute session timing, a direct handle can
    # still prove the HTTP unused-time bound on the monotonic clock alone.
    # A failed boot clock always disqualifies the screen.
    need_utc = discovery or recovery is not None or end is not None or record["stop_response"] is not None
    if (need_utc and observed_utc is None) or record["open_checked_utc"] is None:
        return False
    observed = _utc_epoch(observed_utc) if observed_utc is not None else None
    if active or settled:
        snapshot_at, snapshot = recovery["snapshot_at"], _utc_epoch(recovery["snapshot_utc"])
    skew = _clock_skew(record)
    if start is not None:
        first = snapshot_at if active or settled else observed_mono
        limit = first
        if active or settled:
            limit, received_utc = _snapshot_start_limit(record)
            if received_utc is not None and start - skew > _utc_epoch(received_utc):
                return False
        through = "release" if discovery else "settlement"
        if (start - skew > observed or ((active or settled) and start - skew > snapshot)
                or not _start_fits_booking(record, start, limit, through=through)):
            return False
    # Check the receipt reserve with evidence from that phase. Later stop
    # samples further restrict release and refunds, without repricing receipt.
    explicit_end = end
    end, mono_end = _lifetime_limits(record, bounds=bounds, include_close_start=bool(recovery), now=0)
    if active and (end is None or end <= snapshot or mono_end <= _decimal_seconds(snapshot_at)):
        return False
    if end is not None and (end <= _utc_epoch(record["open_checked_utc"])
                            or mono_end <= _decimal_seconds(record["t_open_invoke"])
                            or ((active or discovery)
                                and (end <= observed or mono_end <= _decimal_seconds(observed_mono)))):
        return False
    if recovery:
        for check in recovery.get("release_checks") or ():
            if (check["utc"] is None or end is None or not observed <= _utc_epoch(check["utc"]) < end
                    or _decimal_seconds(check["at"]) >= mono_end):
                return False
    if discovery:
        return True
    for mono_key in ("t_send", "t_recv", "t_close_start", "t_close_invoke", "t_close_end"):
        mono = record[mono_key]
        if mono is None:
            continue
        utc_key = "submit_checked_utc" if mono_key == "t_send" else mono_key + "_utc"
        if record[utc_key] is None and need_utc:
            return False
        utc = _utc(record[utc_key]) if record[utc_key] is not None else None
        if start is not None and (_utc_epoch(utc) + skew < start or mono < first):
            return False
        if mono_key in ("t_send", "t_recv"):
            if (_decimal_seconds(mono) > mono_end - _decimal_seconds(CLEANUP)
                    or (end is not None and utc is not None and end - _utc_epoch(utc) < CLEANUP)):
                return False
        else:
            remaining = _settlement_remaining(record, explicit_end, mono, utc, bounds=bounds)
            if remaining is None or remaining < 0:
                return False
    return _unused_fits(record, start, explicit_end, refund)


@_exact_decimal
def _deadline_instant(source, raw, observed):
    """Return the exact UTC epoch of a deadline, if its origin is known."""
    field = source.removeprefix("opening.")
    require(source in (_DURATION_END, _BOOKED_END) or field in _HANDLE_DEADLINES,
            "unknown provider deadline")
    if field == "expires_at" and type(raw) is str and not _DECIMAL_TOKEN.fullmatch(raw):
        return _utc_epoch(_utc(raw))
    value = _utc_epoch(_json_timestamp(raw))
    require(value > 0, "invalid provider deadline")
    if source in _RELATIVE_DEADLINES:
        return None if observed is None else _utc_epoch(_utc_epoch(observed) + value)
    return value


def _opening_receipt(record):
    mono, stamp = record.get("t_opening_received"), record.get("opening_received_utc")
    if mono is not None or stamp is not None:
        return mono, stamp
    if "opening_received" in record.get("clock_errors", ()):
        return record["t0"], None
    return None


def _deadline_origin(source, opened, observed, opening_received):
    if source == "opening.deadline_remaining_s" and opening_received is not None:
        return opening_received
    return opened, observed


def _boot_clocks(record):
    """Use the booking origin only for a relative timer with neither boot clock."""
    valid = "open" not in record["clock_errors"]
    return dict(opened=record["t_open"] if valid else record["t0"], observed_utc=record["t_open_utc"],
                open_mono_valid=valid, open_anchors=_open_anchors(record), opening_received=_opening_receipt(record))


@_exact_decimal
def _deadline_evidence(candidates, observed_utc, opened, *, open_invoke=None, open_checked_utc=None,
                       open_anchors=(), open_mono_valid=True, opening_received=None):
    """Project absolute bounds and price each relative source at its own observation."""
    require((open_invoke is None) == (open_checked_utc is None), "incomplete B1 clock pair")
    observed = _utc(observed_utc) if observed_utc is not None else None
    anchors = list(open_anchors)
    if opening_received is not None and finite(opening_received[0]) and opening_received[1] is not None:
        anchors.append(opening_received)
    if observed is not None and open_mono_valid:
        anchors.append((opened, observed))
    if open_invoke is not None:
        anchors.append((open_invoke, open_checked_utc))
    sources, invalid, deadlines = {}, [], []
    for source, raw in candidates.items():
        if isinstance(raw, Decimal) or (type(raw) is str and _DECIMAL_TOKEN.fullmatch(raw)):
            raw = _json_timestamp(raw)
        mono, stamp = _deadline_origin(source, opened if open_mono_valid else None, observed, opening_received)
        use_origin = source in _RELATIVE_DEADLINES and (mono is not None or stamp is None)
        if raw is None or (not anchors and not use_origin):
            invalid.append(source)
            continue
        try:
            instant = _deadline_instant(source, raw, stamp)
        except (ValueError, OverflowError, OSError):
            invalid.append(source)
            continue
        sources[source] = raw
        if use_origin:
            cutoff = _limit(mono if mono is not None else opened, raw, now=0)
            if (source == "opening.deadline_remaining_s" and instant is not None and observed is not None
                    and open_mono_valid and opened >= mono):
                cutoff = min(cutoff, _project(instant, opened, observed, now=0))
        else:
            cutoff = min(_project(instant, mono, utc, now=0) for mono, utc in anchors)
        deadlines.append((cutoff, source, instant))
    # The requested lifetime can tighten an independent source, never replace it.
    require(sources.keys() - {_BOOKED_END},
            "invalid provider deadline" if invalid else "missing authoritative provider deadline")
    cutoff, source, _ = min(deadlines)
    # With a relative and an absolute source the earliest UTC and
    # monotonic limits need not come from the same source.
    utc_limit = min((instant for _, _, instant in deadlines if instant is not None), default=None)
    evidence = dict(source=source, raw_value=sources[source], sources=sources,
                    observed_utc=observed.isoformat() if observed is not None else None,
                    provider_deadline_utc=_floor_utc(utc_limit).isoformat() if utc_limit is not None else None,
                    monotonic_cutoff=float(cutoff))
    if invalid:
        evidence["invalid_sources"] = sorted(invalid)
    return evidence


def _provider_deadline(session, adapter, opened, *, observed_utc=None, open_invoke=None, open_checked_utc=None,
                       open_anchors=(), open_mono_valid=True, opening_received=None):
    opening = {}
    if isinstance(session, _LiveSession):
        opening = session.opening_timing
        if opening_received is None:
            opening_received = session.opening_received
        session = session._session
    candidates = _opening_bounds(opening, include_booked=True)
    missing = object()
    for field in _HANDLE_DEADLINES:
        try:
            # Only genuinely absent fields may fall through to __getattr__.
            if inspect.getattr_static(session, field, missing) is missing:
                value = getattr(session, field, missing)
            else:
                value = type(session).__getattribute__(session, field)
            if value is missing:
                continue
            if field == "deadline_remaining_s" and callable(value):
                value = value()
            if field == "expires_at" and isinstance(value, datetime):
                value = _utc(value).isoformat()
        except Exception:
            # A handle accessor can fail independently of all other bounds.
            value = None
        candidates[field] = value
    if observed_utc is None and adapter is not None:
        observed_utc = adapter.utc_now()
    return _deadline_evidence(candidates, observed_utc, opened, open_anchors=open_anchors,
                              open_mono_valid=open_mono_valid, open_invoke=open_invoke,
                              open_checked_utc=open_checked_utc, opening_received=opening_received)


def _session_cutoffs(record):
    timing, opened = record["timing"], record["t_open"]
    if "open" in record["clock_errors"]:
        # There is no observed monotonic boot time from which to price a dispatch.
        cleanup = min(record["t0"] + B1_GROSS_CAP, record["provider_deadline"]["monotonic_cutoff"])
        return cleanup, cleanup - CLEANUP, 0.
    charged = timing["preopen_s"] + max(STRESS.boot, timing["boot_s"])
    cleanup = min(record["t0"] + B1_GROSS_CAP, record["provider_deadline"]["monotonic_cutoff"],
                  opened + (B1_GROSS_CAP - charged))
    budget = min(B1_GROSS_CAP, charged + (cleanup - opened)) if cleanup > opened else 0.
    return cleanup, cleanup - CLEANUP, budget


@_exact_decimal
def _provider_limits(record, *, include_recv, include_close_start, include_settlement=False, now=None):
    """Intersect all independent source limits, including handle-only attributes."""
    evidence = record["provider_deadline"]
    require(evidence["sources"], "missing authoritative provider deadline")
    observed = _utc(evidence["observed_utc"]) if evidence["observed_utc"] is not None else None
    observed_epoch = _utc_epoch(observed) if observed is not None else None
    opened = None if "open" in record.get("clock_errors", ()) else record["t_open"]
    limit, cutoff = None, math.inf
    anchors = tuple(_ranked_anchors(record, include_recv=include_recv, include_close_start=include_close_start,
                                    include_settlement=include_settlement))
    receipt = _opening_receipt(record)
    for source, raw in evidence["sources"].items():
        origin, stamp = _deadline_origin(source, opened, observed, receipt)
        end = _deadline_instant(source, raw, stamp)
        if observed is not None and end is not None:
            # Boot UTC survives a lost monotonic reading. No subsequent
            # observation can make more time available than remained then.
            boot_left = end - observed_epoch
            if now is not None:
                cutoff = min(cutoff, boot_left)
            elif opened is None and include_close_start and record.get("t_close_start") is not None:
                cutoff = min(cutoff, _limit(record["t_close_start"], boot_left))
        if source in _RELATIVE_DEADLINES:
            rank = (_Phase.OPENING_RECEIVED if source == "opening.deadline_remaining_s" and receipt is not None
                    else _Phase.BOOT)
            if origin is stamp is None:
                origin = record["t0"]
            bound = _RelativeBound(rank, origin, stamp, _decimal_seconds(raw), end)
            relative = _relative_cutoff(bound, anchors, now, settlement=include_settlement)
            if relative is None:
                return None, None
            cutoff = min(cutoff, relative)
            # The conservative UTC stamp guards live cleanup. Settlement
            # compares the original duration against elapsed time directly.
            if include_settlement or end is None:
                continue
        else:
            for _, mono, utc in anchors:
                cutoff = min(cutoff, _project(end, mono, utc, now))
        limit = end if limit is None else min(limit, end)
    return limit, cutoff


@_exact_decimal
def _cleanup_limits(record, *, include_recv, include_close_start, now=None):
    """Tighten the original budget using just the observations available at this phase."""
    end, cutoff = None, record["cleanup_ts"]
    if now is not None:
        if record["provider_deadline"] is None:
            # The pre-opening cap starts at the first gate sample, before
            # the SDK invocation can advance t0.
            origin = record["open_clock_samples"][0]["mono"]
            cutoff = _limit(origin, B1_GROSS_CAP, now)
        elif "open" in record.get("clock_errors", ()):
            cutoff = _limit(record["t0"], B1_GROSS_CAP, now)
        else:
            # Rebuild the two stress bounds separately from provider evidence.
            # The recorded boot minimum may already contain a rounded UTC projection.
            timing = record["timing"]
            charged = timing["preopen_s"] + max(STRESS.boot, timing["boot_s"])
            cutoff = min(_limit(record["t0"], B1_GROSS_CAP, now),
                         _limit(record["t_open"], B1_GROSS_CAP - charged, now))
    if record["provider_deadline"] is not None:
        end, provider = _provider_limits(record, include_recv=include_recv, include_close_start=include_close_start,
                                         now=now)
        cutoff = min(cutoff, provider)
    bounds = None
    if include_close_start:
        # A lost handle can still have a provider expiry or a known start.
        bounds = _session_bounds(record, discovery=True)
    active_end, lifetime = _lifetime_limits(record, bounds=bounds, include_recv=include_recv,
                                            include_close_start=include_close_start, now=now)
    if active_end is not None:
        end = active_end if end is None else min(end, active_end)
    return _floor_utc(end) if end is not None else None, min(cutoff, lifetime)


def _effective_cleanup_ts(record, *, include_recv=False, include_close_start=False):
    return _cleanup_limits(record, include_recv=include_recv, include_close_start=include_close_start)[1]


def _effective_deadline_ts(record, *, include_recv=False):
    return _effective_cleanup_ts(record, include_recv=include_recv) - CLEANUP


def _admit_open(timing, allowance):
    require(timing["positions_verified"] is True, "unverified start positions")
    return boundary("B1", 0, elapsed=0., deadline_remaining=B1_GROSS_CAP - (timing["preopen_s"] - PREOPEN),
                    host_bound=allowance, boot_complete=False)


def _admit_dispatch(timing, allowance, spent):
    model = STRESS.observe(boot=timing["boot_s"])
    elapsed = timing["preopen_s"] + model.boot + spent
    return boundary("B1", 0, elapsed=elapsed, deadline_remaining=timing["deadline_s"] - elapsed,
                    host_bound=allowance, host_spent=spent, observed=model, boot_complete=True,
                    positions_verified=timing["positions_verified"])


def _admit_submission(record, allowance, started, checked_utc):
    admission = _admit_dispatch(record["timing"], allowance, 0.)
    return _submission_window(record, admission, started, checked_utc)


@_exact_decimal
def _dispatch_expiry(record):
    evidence = record["provider_deadline"]
    active_utc = record.get("t_open_utc") or evidence["observed_utc"]
    # Minimal timer fixtures may supply only a UTC cutoff. Full receipts
    # always retain the original values, including fractional Unix seconds.
    sources = evidence.get("sources")
    receipt = _opening_receipt(record)
    expiry = _utc_epoch(active_utc) + B1_GROSS_CAP
    if not sources:
        return min(expiry, _utc_epoch(evidence["provider_deadline_utc"]))
    for key, raw in sources.items():
        _, stamp = _deadline_origin(key, None, evidence["observed_utc"], receipt)
        instant = _deadline_instant(key, raw, stamp)
        if instant is not None:
            expiry = min(expiry, instant)
    return expiry


@_exact_decimal
def _submission_window(record, admission, started, checked_utc, *, cutoff=math.inf):
    """Reprice only elapsed host time against the invariant zero-spend admission."""
    spent = started - record["t_open"]
    require(0 <= spent <= host_allowance("B1") and started < record["deadline_ts"], "late B1 dispatch")
    evidence = record["provider_deadline"]
    require(checked_utc >= _utc(evidence["observed_utc"]), "inconsistent B1 provider clock")
    if "started_on" in record.get("opening_timing", {}):
        start = _utc_epoch(record["opening_timing"]["started_on"])
        require(_utc_epoch(checked_utc) + _clock_skew(record) >= start and _start_fits_booking(
            record, start, record["t_open"], through="submit"),
                "B1 session start incompatible with booking")
    utc_left = _dispatch_expiry(record) - _utc_epoch(checked_utc)
    # The monotonic cutoff already reserves cleanup. Reserve it once on
    # the absolute clock as well, retaining the outstanding host charge.
    available = _decimal_seconds(record["deadline_ts"]) - _decimal_seconds(started)
    if "cleanup_ts" in record:
        _, remaining = _cleanup_limits(record, include_recv=False, include_close_start=False, now=started)
        available = min(available, remaining - _decimal_seconds(CLEANUP))
    window = min(_decimal_seconds(cutoff) - _decimal_seconds(started), available, utc_left - _decimal_seconds(CLEANUP))
    required = admission["remaining_s"] - min(spent, admission["host_left_s"])
    require(window > 0 and window >= _decimal_seconds(required - CLEANUP),
            "insufficient B1 request window")
    return float(window)


@_exact_decimal
def _receipt_in_time(record):
    if record["t_recv_utc"] is None:
        return False
    received = _utc(record["t_recv_utc"])
    expiry = _dispatch_expiry(record)
    _, remaining = _cleanup_limits(record, include_recv=True, include_close_start=False, now=record["t_recv"])
    return (remaining >= CLEANUP and record["t_recv"] <= record["t_send"] + B1_REQUEST_HARD_CAP_S
            and received >= _utc(record["submit_checked_utc"])
            and expiry - _utc_epoch(received) >= CLEANUP)


def _close_invoke_in_order(record, *, allow_clock_errors=False):
    """Failed receipts may lack a flagged sample. A direct adapter has no SDK invocation."""
    if not {"t_close_invoke_anchor", "t_close_invoke", "t_close_invoke_utc"} <= record.keys():
        return False
    local = record["local_errors"]
    anchor = record["t_close_invoke_anchor"]
    mono, utc = record["t_close_invoke"], record["t_close_invoke_utc"]
    start, end = record["t_close_start"], record["t_close_end"]
    if mono is None:
        return (anchor is utc is None and "close_invoke_utc" not in local
                and ("close_invoke" not in local or (allow_clock_errors and start is not None)))
    if ("close_invoke" in local or not all(map(finite, (start, anchor, mono, end)))
            or not start <= anchor <= mono <= end):
        return False
    if utc is None:
        return allow_clock_errors and "close_invoke_utc" in local
    before, after = record["t_close_start_utc"], record["t_close_end_utc"]
    return ("close_invoke_utc" not in local
            and (allow_clock_errors or (before is not None and after is not None))
            and (before is None or _utc(before) <= _utc(utc))
            and (after is None or _utc(utc) <= _utc(after)))


@_exact_decimal
def _release_in_time(record):
    if (not _close_invoke_in_order(record) or record["t_close_start_utc"] is None or record["t_close_end_utc"] is None
            or _cleanup_limits(record, include_recv=True, include_close_start=True, now=record["t_close_end"])[1] < 0):
        return False
    evidence = record["provider_deadline"]
    if record["t_open"] is not None and (record["t_open_utc"] is None
                                         or (evidence and record["t_open_utc"] != evidence["observed_utc"])):
        return False
    start, end = _utc(record["t_close_start_utc"]), _utc(record["t_close_end_utc"])
    previous = _before_close(record)
    active_end, _ = _lifetime_limits(record)
    return (_utc(previous) <= start <= end and (active_end is None or _utc_epoch(end) <= active_end)
            and (evidence is None or _utc_epoch(end) <= _dispatch_expiry(record)))


def _event(exc, phase, elapsed):
    event = asdict(bridge_replay.interruption_event(
        "B1", _r56_exception(exc), request=0 if phase == "request" else None, phase=phase, elapsed_s=elapsed))
    if isinstance(exc, _ProviderFailure):
        event["diagnostic"].update(exc.fields)
    return event


def _frozen_event(event):
    """R56 permits only 4xx/5xx. Validate our extension before projecting a copy."""
    if event is not None:
        diagnostic = event["diagnostic"]
        status = diagnostic["http_status"]
        if type(status) is int and 300 <= status < 400:
            require(diagnostic["error_class"] == "HTTPError"
                    and diagnostic["private"] == dict(request_id=None, scheduler_id=None),
                    "invalid redirect diagnostic")
            return dict(event, diagnostic=dict(diagnostic, http_status=None))
    return event


def _local_failure(record, phase, exc):
    # Keep local failures separate from frozen open/request/close diagnostics.
    record["local_errors"][phase] = _event(exc, "close", None)["diagnostic"]
    if record["local_errors"][phase]["error_class"] == "KeyboardInterrupt":
        record["deferred_interrupt"] = True


@contextmanager
def _defer_sigint(cancel):
    """Defer ordinary Ctrl-C across handoffs where an exception could lose a returned object."""
    previous = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or previous is not signal.default_int_handler:
        yield
        return

    def interrupt(*_):
        cancel["interrupted"] = True

    signal.signal(signal.SIGINT, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if cancel["sealed"] and cancel["interrupted"]:
        raise KeyboardInterrupt


def _sample(adapter, record, phase, *, strict=False):
    """Keep cleanup and sealing possible after a bad read. A flagged trace can never pass."""
    previous = record["last_clock"]
    try:
        now = adapter.clock()
        require(finite(now) and now >= previous and (not strict or now > previous)
                and finite(now - record["t_start"]), "invalid B1 clock")
    except (Exception, KeyboardInterrupt) as exc:
        record["clock_errors"].append(phase)
        _local_failure(record, phase, exc)
        return previous
    record["last_clock"] = now
    return now


def _sample_utc(adapter, record, phase, *, previous=None):
    try:
        now = _utc(adapter.utc_now())
        if previous is not None and now < _utc(previous):
            if phase == "postflight_utc":
                # A rejected reading proves a contradiction even without a boot UTC.
                # A failed read can raise the same ValueError without supplying a time.
                record["postflight_reversal_utc"] = now.isoformat()
            raise ValueError("inconsistent B1 observation clock")
        return now.isoformat()
    except (Exception, KeyboardInterrupt) as exc:
        record["clock_errors"].append(phase)
        _local_failure(record, phase, exc)
        return None


def _record_receipt(record, phase, pair, fault, previous_utc):
    """Advance chronology independently on each clock, without replacing missing readings."""
    if pair is None and fault is None:
        return None, None
    mono, stamp = pair or (None, None)
    reversal = {}
    if finite(mono) and mono < record["last_clock"]:
        reversal["mono"] = mono
        mono = None
    elif not finite(mono) or not finite(mono - record["t_start"]):
        mono = None
    else:
        record["last_clock"] = mono
    if stamp is not None:
        try:
            instant = _utc(stamp)
            stamp = instant.isoformat()
            if instant < _utc(previous_utc):
                reversal["utc"] = stamp
                stamp = None
        except (ValueError, OverflowError):
            stamp = None
    if reversal:
        record.setdefault("receipt_reversals", {})[phase] = reversal
        if fault is not None and fault["error_class"] == "KeyboardInterrupt":
            _local_failure(record, "sigint", KeyboardInterrupt())
    if fault is not None or mono is None or stamp is None:
        record["clock_errors"].append(phase)
        if reversal or fault is None:
            _local_failure(record, phase, ValueError("missing or reversed receipt clock"))
        else:
            record["local_errors"][phase] = fault
            if fault["error_class"] == "KeyboardInterrupt":
                record["deferred_interrupt"] = True
    return mono, stamp


def _before_close(record):
    recovery = record.get("recovery_observation")
    # A refused gate can end with a reversal. Its earlier UTC readings
    # still constrain cleanup and postflight even without an SDK call.
    stamps = [record.get("preflight_utc"), record.get("open_checked_utc"), record.get("opening_received_utc")]
    stamps.extend(sample.get("utc") for sample in record.get("open_clock_samples") or ())
    if recovery is not None:
        stamps.extend((recovery.get("snapshot_received_utc"), recovery.get("snapshot_utc"), recovery.get("observed_utc")))
    else:
        stamps.extend(record.get(key) for key in ("t_open_utc", "dispatch_checked_utc", "submit_checked_utc", "t_recv_utc"))
        stamps.extend(sample.get("utc") for sample in record.get("submit_clock_samples") or ())
    return max((stamp for stamp in stamps if stamp is not None), key=_utc, default=None)


def _close_utc_in_order(record):
    previous = _before_close(record)
    for key in ("t_close_start_utc", "t_close_invoke_utc", "t_close_end_utc"):
        stamp = record.get(key)
        if stamp is not None:
            if previous is not None and _utc(stamp) < _utc(previous):
                return False
            previous = stamp
    postflight = record.get("postflight_utc")
    if "postflight_reversal_utc" in record:
        rejected = record["postflight_reversal_utc"]
        return (postflight is None and type(rejected) is str and rejected == _utc(rejected).isoformat()
                and _utc(rejected) < _utc(_before_postflight(record))
                and record["local_errors"].get("postflight_utc", {}).get("error_class") == "ValueError")
    return postflight is None or _utc(postflight) >= _utc(_before_postflight(record))


def _record_cleanup_invoke(adapter, record):
    anchor = getattr(adapter, "_last_cleanup_invoke_anchor", None)
    mono = getattr(adapter, "_last_cleanup_invoke", None)
    utc = getattr(adapter, "_last_cleanup_invoke_utc", None)
    error = getattr(adapter, "_cleanup_clock_error", None)
    if mono is utc is error is None:
        return
    phase = "close_invoke"
    try:
        if mono is not None:
            require(finite(anchor) and finite(mono) and record["last_clock"] <= anchor <= mono
                    and finite(mono - record["t_start"]),
                    "invalid B1 stop clock")
            record["t_close_invoke_anchor"] = anchor
            record["last_clock"] = record["t_close_invoke"] = mono
            phase = "close_invoke_utc"
        if error is not None and utc is None:
            adapter._cleanup_clock_error = None
            raise error
        start = record["t_close_start_utc"] or _before_close(record)
        require(mono is not None and utc is not None and (start is None or _utc(utc) >= _utc(start)),
                "inconsistent B1 stop clock")
        record["t_close_invoke_utc"] = utc
        if error is not None:
            phase = "cleanup_watchdog"
            adapter._cleanup_clock_error = None
            raise error
    except (Exception, KeyboardInterrupt) as exc:
        record["clock_errors"].append(phase)
        _local_failure(record, phase, exc)


def _wrapper_lapse(record, window):
    """Classify a failed ownership check using just the wrapper prefix."""
    start, _ = _session_interval(record, discovery=True)
    active_at, _ = _snapshot_start_limit(record)
    if start is not None and not _start_fits_booking(record, start, active_at, through="release"):
        return "chronology"
    if _timer_expired(window.seconds) or not _session_covers_activity(record, discovery=True):
        return "expired"
    return None


@_exact_decimal
def _inferred_lapse(bracket, remaining, earliest, start, active_at):
    """The wrapper has proved the prefix. Only the candidate pair can add an upper start constraint."""
    stamp = bracket["utc"]
    if stamp is not None:
        if _utc(stamp) < _utc(earliest):
            return "clock_error"
        if start is not None and _start_projection(start, bracket["anchor"], stamp) > _decimal_seconds(active_at):
            return "chronology"
    return "expired" if _timer_expired(remaining) else None


def _close(adapter, stop, record):
    error = None
    inferred = record["t_open"] is None and "cleanup_session_id" in record
    recovery = record["recovery_observation"]
    start = record["t_close_start"] = record["last_clock"]
    previous_utc = _before_close(record)

    def remember(bracket, *, http=False):
        # Keep the wrapper distinct. A completed bracket replaces its
        # provisional leading pair, including when both endpoints coincide.
        checks = record.setdefault("close_http_samples", []) if http else recovery["release_checks"]
        first = 0 if http else 1
        if (len(checks) > first and checks[-1]["anchor"] == bracket["anchor"]
                and checks[-1]["utc"] == bracket["utc"] and checks[-1]["at"] <= bracket["at"]):
            checks[-1] = bracket
        elif len(checks) == first or checks[-1] != bracket:
            checks.append(bracket)

    def check_inferred(bracket, remaining, *, pending):
        if bracket["anchor"] < decision:
            raise _InferredReleaseWithdrawn("clock_error")
        reason = _inferred_lapse(bracket, remaining, window.last_utc, session_start, start_limit)
        if window.entered and bracket["utc"] is not None and reason != "clock_error":
            # Even a check that blocks HTTP can tighten the settlement bound.
            remember(bracket, http=True)
        if reason:
            raise _InferredReleaseWithdrawn(reason, bracket)
        if bracket["utc"] is not None and not window.entered:
            remember(bracket)

    release = not inferred
    try:
        try:
            for key in ("_last_cleanup_invoke_anchor", "_last_cleanup_invoke", "_last_cleanup_invoke_utc",
                        "_cleanup_clock_error", "_last_http_stop_response"):
                if hasattr(adapter, key):
                    setattr(adapter, key, None)
            start = record["t_close_start"] = _sample(adapter, record, "close_start")
            stamp = record["t_close_start_utc"] = _sample_utc(
                adapter, record, "close_start_utc", previous=previous_utc)
            host_origin = None
            if inferred:
                decision = record["last_clock"]
                try:
                    host_origin = time.monotonic()
                    decision = _sample(adapter, record, "recovery_release")
                    host_decision = time.monotonic()
                    require(finite(host_origin) and finite(host_decision) and host_decision >= host_origin,
                            "invalid B1 host clock")
                except (Exception, KeyboardInterrupt) as exc:
                    # Keep the wrapper bracket for replay even on host clock failure.
                    record["clock_errors"].append("recovery_release")
                    _local_failure(record, "recovery_release", exc)
                recovery["release_checks"].append(dict(anchor=start, at=decision, utc=stamp))
                clock_fault = any(key.startswith(("recovery", "close_start")) for key in record["clock_errors"])
                if clock_fault:
                    raise _InferredReleaseWithdrawn("clock_error")
            window = adapter._cleanup_window = _CleanupWindow.from_record(
                record, decision if inferred else start, host_origin=host_origin)
            if inferred:
                reason = _wrapper_lapse(record, window)
                if reason:
                    raise _InferredReleaseWithdrawn(reason)
                window.last_utc = _utc(stamp)
                window.last_host = window.host_decision = host_decision
                session_start, _ = _session_interval(record, discovery=True)
                start_limit, _ = _snapshot_start_limit(record)
                window.check_host_origin = session_start is not None
                adapter._cleanup_inferred_check = check_inferred
            adapter.cleanup_ts = min(adapter.cleanup_ts, window.origin + float(window.seconds))
            release = True
        finally:
            if release:
                record["stop_response"] = _project_stop_response(stop())
    except _InferredReleaseWithdrawn as exc:
        bracket = exc.check_bracket
        if bracket is None and exc.reason != "clock_error" and getattr(adapter, "_last_cleanup_invoke", None) is not None:
            bracket = dict(anchor=adapter._last_cleanup_invoke_anchor, at=adapter._last_cleanup_invoke,
                           utc=adapter._last_cleanup_invoke_utc)
        if bracket is not None:
            remember(bracket)
        record["last_clock"] = recovery["release_checks"][-1]["at"]
        if exc.reason == "watchdog" or isinstance(exc.__cause__, TimeoutError):
            # A pre-entry alarm or an unavailable timer can withdraw a
            # still-live bracket. Preserve that independent cause for replay.
            record["clock_errors"].append("cleanup_watchdog")
            _local_failure(record, "cleanup_watchdog", exc.__cause__ or RuntimeError("no B1 cleanup watchdog"))
        if exc.reason == "clock_error":
            recovery["errors"]["clock"] = "ValueError"
            if not clock_fault:
                record["clock_errors"].append("recovery_invoke")
                _local_failure(record, "recovery_invoke", ValueError("invalid B1 release clock"))
        recovery.update(release_outcome="withdrawn", release_reason=exc.reason, release_decision_at=None)
        del record["cleanup_session_id"]
        record.update(t_close_start=None, t_close_start_utc=None, opening_uncertain=True)
        return
    except BaseException as exc:
        error = exc
    finally:
        adapter._cleanup_window = None
        adapter._cleanup_inferred_check = None
        record["http_stop_response"] = getattr(adapter, "_last_http_stop_response", None)
    _record_cleanup_invoke(adapter, record)
    if inferred:
        if record["t_close_invoke"] is not None:
            remember(dict(anchor=record["t_close_invoke_anchor"], at=record["t_close_invoke"],
                          utc=record["t_close_invoke_utc"]))
        recovery.update(release_outcome="authorized", release_decision_at=recovery["release_checks"][-1]["at"])
    previous_utc = record["t_close_invoke_utc"] or record["t_close_start_utc"] or previous_utc
    if record.get("close_http_samples"):
        last = record["close_http_samples"][-1]
        record["last_clock"], previous_utc = last["at"], last["utc"]
    end = record["t_close_end"] = _sample(adapter, record, "close_end")
    record["t_close_end_utc"] = _sample_utc(adapter, record, "close_end_utc", previous=previous_utc)
    gap = start - record["t_recv"] if record["t_recv"] is not None else 0.
    record.update(actual_close_s=end - start, actual_post_recv_gap_s=gap, total_session_s=end - record["t0"])
    record["timing"]["close_s"] = max(CLEANUP, gap + record["actual_close_s"])
    if record["breach"] in (None, "request") and not _release_in_time(record):
        record["breach"] = "cleanup_deadline"
    if error is not None:
        if isinstance(error, _ProviderFailure):
            record["stop_response"] = getattr(error, "stop_response", None)
            record["http_stop_response"] = getattr(error, "http_stop_response", record["http_stop_response"])
        failure = _event(error, "close", record["actual_close_s"])
        record["close_interruption"] = failure
        if record["interruption"] is None:
            record["interruption"] = failure


def _run_session(adapter: B1TransportAdapter, grant, prior, fd, record, steps, wire, cancel):
    """There is exactly one call site for opening, dispatch and normal release."""
    t0 = _sample(adapter, record, "before_open")
    preopen = t0 - record["t_start"]
    timing = dict(synthetic=False, preopen_s=max(PREOPEN, preopen), boot_s=0., close_s=CLEANUP,
                  deadline_s=90., positions_verified=record["start_positions_evidence"]["effective_positions_verified"],
                  fresh=True, ambiguous=False, requests=[])
    record.update(timing=timing, t0=t0, t_open=None, t_open_utc=None, t_send=None, t_recv=None, actual_preopen_s=preopen,
                  t_opening_received=None, opening_received_utc=None,
                  t_open_invoke=None, t_dispatch_logged=None, t_dispatch_check=None, t_submit_invoke=None,
                  open_checked_utc=None, dispatch_checked_utc=None, submit_checked_utc=None,
                  open_clock_samples=[], submit_clock_samples=[], close_http_samples=[],
                  opening_invoked=False, sdk_submitted=False,
                  t_recv_utc=None, t_close_start_utc=None, t_close_invoke_utc=None, t_close_end_utc=None,
                  t_close_start=None, t_close_invoke_anchor=None, t_close_invoke=None, t_close_end=None,
                  actual_post_recv_gap_s=0., total_session_s=None,
                  actual_close_s=0., session_id=None, response_received=False, interruption=None,
                  stop_response=None, http_stop_response=None, recovery_observation=None,
                  opening_identity={}, opening_timing={},
                  provider_deadline=None,
                  cleanup_ts=t0 + B1_GROSS_CAP, deadline_ts=t0 + B1_GROSS_CAP - CLEANUP,
                  close_interruption=None, breach=None, opening_refused=False, opening_uncertain=False)
    session = response = None
    phase, phase_start, step = "open", t0, "before_open"
    adapter.deadline_ts, adapter.cleanup_ts = record["deadline_ts"], record["cleanup_ts"]
    allowance = grant["host_allowance_s"]
    require(record.get("cross_host_skew_s", 0.0) == grant["cross_host_skew_s"], "unbound B1 clock skew")
    expiry = _utc(grant["expires_utc"])

    def mark_open():
        nonlocal step
        require(not cancel["interrupted"] and not record["deferred_interrupt"], "cancelled before booking")
        adapter._before_open_invoke = None
        record["opening_invoked"] = True
        step = "opening"

    def stamp_open(started, stamp):
        nonlocal phase_start
        phase_start = record["t0"] = record["t_open_invoke"] = started
        record["actual_preopen_s"] = started - record["t_start"]
        timing["preopen_s"] = max(PREOPEN, record["actual_preopen_s"])
        record["open_checked_utc"] = stamp

    def observe(gate, mono, *, setup=False):
        """Keep the observation even if it causes this gate to refuse entry."""
        samples = record[f"{gate}_clock_samples"]
        baseline = "preflight_utc" if gate == "open" else "dispatch_checked_utc"
        previous = samples[-1]["utc"] if samples else record[baseline]
        require(finite(mono) and finite(mono - record["t_start"]), "invalid invocation clock")
        checked = _utc(adapter.utc_now())
        pair = dict(mono=mono, utc=checked.isoformat())
        if not samples or samples[-1] != pair:
            samples.append(pair)
        require(mono >= record["last_clock"], "invalid invocation clock")
        record["last_clock"] = mono
        if gate == "submit":
            record.update(t_submit_invoke=mono, submit_checked_utc=pair["utc"])
        elif not setup:
            stamp_open(mono, pair["utc"])
        require(checked >= _utc(previous), "inconsistent B1 invocation clock")
        require(_grant_valid(record, expiry, mono, checked), "expired B1 grant")
        return checked

    def timer_verifier(min_work, *, booking=False):
        gate = "open" if booking else "submit"
        samples = record[f"{gate}_clock_samples"]

        def verify_at(after, armed, abs_cutoff, min_expiry):
            # Finish all pricing, UTC arithmetic and anchor scans inside
            # the observation bracket, including on every watchdog rearm.
            checked = observe(gate, after)
            sample = samples[-1]
            if booking:
                price = _admit_open(timing, allowance)
                require(B1_GROSS_CAP - (timing["preopen_s"] - PREOPEN) >= price["remaining_s"],
                        "remaining work violates cap or deadline")
                max_open_mono = record["t_start"] + PREOPEN + (B1_GROSS_CAP - price["remaining_s"])
                cutoff = min(abs_cutoff, record["deadline_ts"])
            else:
                left = _submission_window(record, admission, after, checked, cutoff=abs_cutoff)
                cutoff = min(abs_cutoff, after + left)
                t_open, deadline_ts = record["t_open"], record["deadline_ts"]
                max_host_mono = t_open + host_allowance("B1")
                with localcontext(_DECIMAL_CONTEXT):
                    utc_left_cap = float(_dispatch_expiry(record) - _utc_epoch(checked) - _decimal_seconds(CLEANUP))
                req_base, host_left = admission["remaining_s"], admission["host_left_s"]
            grant_mono_limit = min(_project(expiry, m, u) for m, u in _grant_anchors(record))

            # From here to SDK entry use only bounded scalar checks and stamps.
            post = adapter.clock()
            require(finite(post) and finite(post - record["t_start"]), "invalid invocation clock")
            if post < after:
                samples.append(dict(mono=post, utc=sample["utc"]))
                raise ValueError("invalid invocation clock")
            if post > after:
                sample["after"] = post
            record["last_clock"] = post
            if booking:
                stamp_open(post, sample["utc"])
            else:
                record["t_submit_invoke"] = post
            require(post + _ENTRY_GUARD_S < grant_mono_limit, "expired B1 grant")
            if booking:
                require(post <= max_open_mono, "remaining work violates cap or deadline")
            else:
                spent = post - t_open
                require(0 <= spent <= max_host_mono - t_open and post < deadline_ts,
                        "late B1 dispatch")
                window = min(cutoff - post, utc_left_cap)
                required = req_base - min(spent, host_left)
                require(window > 0 and window >= required - CLEANUP, "insufficient B1 request window")
            require(not cancel["interrupted"] and not record["deferred_interrupt"], "cancelled before invocation")
            # The countdown was read no later than 'after'. Only its lower
            # bound loses the time spent inside the verification bracket.
            remaining = min(min_expiry - post, armed - (post - after))
            if after + armed > cutoff or remaining <= 0 or remaining < min_work:
                return post, cutoff
            return None

        return verify_at

    def before_open(started):
        observe("open", started)
        price = _admit_open(timing, allowance)
        observe("open", adapter.clock())
        require(B1_GROSS_CAP - (timing["preopen_s"] - PREOPEN) >= price["remaining_s"],
                "remaining work violates cap or deadline")
        require(not cancel["interrupted"] and not record["deferred_interrupt"], "cancelled before booking")
        return mark_open, record["deadline_ts"] - started, 0., timer_verifier(0., booking=True)

    def mark_submit():
        nonlocal phase, phase_start, step
        require(not cancel["interrupted"] and not record["deferred_interrupt"], "cancelled before dispatch")
        adapter._before_submit_invoke = None
        record.update(t_send=record["t_submit_invoke"], sdk_submitted=True)
        phase, phase_start, step = "request", record["t_send"], "request"

    def before_submit(started):
        require(adapter.deadline_ts == record["deadline_ts"] and adapter.cleanup_ts == record["cleanup_ts"],
                "changed B1 deadline")
        checked = observe("submit", started)
        window = _admit_submission(record, allowance, started, checked)
        mono = adapter.clock()
        checked = observe("submit", mono)
        left = _submission_window(record, admission, mono, checked)
        require(not cancel["interrupted"] and not record["deferred_interrupt"], "cancelled before dispatch")
        cutoff = min(started + window, mono + left)
        min_work = admission["remaining_s"] - CLEANUP - admission["host_left_s"]
        return mark_submit, cutoff - started, min_work, timer_verifier(min_work)

    try:
        # The intent fsync is itself part of the measured pre-opening cost.
        require(not record["clock_errors"] and finite(preopen) and preopen >= 0, "invalid preopening clock")
        sdk_open = getattr(adapter.open_session, "sdk_boundary", False)
        if sdk_open:
            # The preliminary check constrains later samples even if UTC slews
            # during SDK setup. It is not yet an invocation timestamp.
            observe("open", t0, setup=True)
            _admit_open(timing, allowance)
            require(not cancel["interrupted"], "booking refused")
            adapter._before_open_invoke = before_open
        else:
            before_open(t0)
            mark_open()
        try:
            session = adapter.open_session(CHAMBER_ID, CONFIG, B1_GROSS_CAP)
        finally:
            pair = fault = None
            if sdk_open:
                adapter._before_open_invoke = None
                _finalize_receipt(adapter, "opening")
                record["opening_identity"] = dict(adapter._last_opening_identity)
                record["opening_timing"] = dict(adapter._last_opening_timing)
                pair = getattr(adapter, "_last_opening_received", None)
                fault = getattr(adapter, "_opening_clock_error", None)
            elif isinstance(session, _LiveSession):
                pair = session.opening_received
            record["t_opening_received"], record["opening_received_utc"] = _record_receipt(
                record, "opening_received", pair, fault, record["open_checked_utc"])
        require(session is not None, "missing session handle")
        opened = record["t_open"] = _sample(adapter, record, "open")
        record["t_open_utc"] = _sample_utc(adapter, record, "open_utc",
                                            previous=record["opening_received_utc"] or record["open_checked_utc"])
        timing["boot_s"] = opened - record["t0"]
        if isinstance(session, _LiveSession):
            record["opening_identity"] = session.opening_identity
            record["opening_timing"] = session.opening_timing
        step = "session_identity"
        # The handle is already subject to its shortest local deadline, even
        # when a late reply or a metadata conflict precludes admission.
        evidence = None
        try:
            evidence = _provider_deadline(session, None, **_boot_clocks(record))
        except ValueError:
            # Defer missing or wholly invalid evidence to admission.
            pass
        else:
            record["provider_deadline"] = evidence
            adapter.cleanup_ts, adapter.deadline_ts, timing["deadline_s"] = _session_cutoffs(record)
            record.update(cleanup_ts=adapter.cleanup_ts, deadline_ts=adapter.deadline_ts)
        identity = session.session_id
        if _identifier(identity):
            record["session_id"] = identity
        if getattr(adapter, "_opening_watchdog_fired", False):
            record["opening_uncertain"] = (
                not _new_session_id(identity, prior)
                or not _opening_agrees(record["opening_identity"], record["opening_timing"], identity)
            )
            raise _WatchdogTimeout("B1 SDK watchdog")
        require(record["opening_invoked"] and "open" not in record["clock_errors"], "invalid opening clock")
        require(_new_session_id(identity, prior), "unexpected B1 session")
        if not _identity_agrees(record["opening_identity"], identity):
            record["opening_uncertain"] = True
            raise ValueError("contradictory B1 opening response")
        record["opening_uncertain"] = not _valid_session_timing(record["opening_timing"])
        metadata = dict(_DEVICE, codebase_version=CODEBASE_VERSION)
        require(all((str(_config_version(session.config_version)) if key == "config_version"
                     else getattr(session, key)) == value
                    for key, value in metadata.items()), "changed B1 session")
        record["session"] = metadata
        step = "admission"
        if evidence is None:
            timing["deadline_s"] = 0.
        require(not record["clock_errors"], "invalid opening clock")
        require(evidence is not None, "missing authoritative provider deadline")
        require(not evidence.get("invalid_sources") and not record["opening_uncertain"], "invalid provider deadline")
        require(_opening_started(record), "B1 session start incompatible with booking")
        admission = _admit_dispatch(timing, allowance, 0.)
        step = "wire"
        batch = session.new_batch()
        for op, key, value in steps:
            if op == "SET":
                batch.set(key, value)
            else:
                require(op == "MSR", "unexpected B1 operation")
                batch.measure(key, 0)
        require(batch.instructions == wire and digest(batch.instructions) == B1_SINGLE_WIRE_SHA256,
                "changed B1 batch")
        step = "dispatch"
        record["t_dispatch_logged"] = _sample(adapter, record, "dispatch")
        _log(fd, "dispatch", session_id=identity, instructions=wire, request=0, admission=admission,
             plan_digest=B1_SINGLE_WIRE_SHA256, retries=0, timestamp=record["t_dispatch_logged"])
        dispatch_check = record["t_dispatch_check"] = _sample(adapter, record, "admission")
        dispatch_utc = _utc(adapter.utc_now())
        record["dispatch_checked_utc"] = dispatch_utc.isoformat()
        require(dispatch_utc >= _utc(evidence["observed_utc"])
                and _grant_valid(record, expiry, dispatch_check, dispatch_utc), "invalid grant at dispatch")
        _admit_dispatch(timing, allowance, dispatch_check - opened)
        sent = _sample(adapter, record, "send")
        require(not record["clock_errors"] and not cancel["interrupted"], "dispatch refused")
        sdk_submit = getattr(adapter.submit_batch, "sdk_boundary", False)
        if sdk_submit:
            adapter._before_submit_invoke = before_submit
        else:
            before_submit(sent)
            mark_submit()
        try:
            response = adapter.submit_batch(batch)
        finally:
            if sdk_submit:
                adapter._before_submit_invoke = None
        record["response_received"] = True
        record["t_recv"] = _sample(adapter, record, "receive", strict=True)
        record["t_recv_utc"] = _sample_utc(adapter, record, "receive_utc")
        if not _receipt_in_time(record):
            record["breach"] = "receive_deadline"
    except BaseException as exc:
        elapsed = _sample(adapter, record, "interruption") - phase_start
        event = record["interruption"] = _event(exc, phase, elapsed)
        record["breach"] = step
        if session is None:
            timing["boot_s"] = elapsed
            status = event["diagnostic"]["http_status"]
            record["opening_refused"] = step == "before_open" or (
                event["diagnostic"]["error_class"] == "UserError" and status in (400, 401, 402, 403, 409, 422))
            record["opening_uncertain"] = not record["opening_refused"]
        elif record["session_id"] is None:
            record["opening_uncertain"] = True
    finally:
        if session is not None:
            _close(adapter, lambda: session.stop(), record)
    return record, response


def _capture(adapter, fd, record, response, steps):
    syncing = False
    synced_csv = synced_quarantine = None

    def seal(name, raw, schema):
        nonlocal syncing, synced_csv, synced_quarantine
        metadata = bridge_replay._snapshot(schema)
        checksum = sha256(raw).hexdigest()
        # TimeoutError is also an OSError. A failure inside this boundary
        # must leave the chain incomplete, even if bytes reached the file.
        syncing = True
        _write_at(fd, name, raw)
        syncing = False
        record.update(raw_filename=name, raw_sdk_sha256=checksum, schema=metadata)
        if name == _CSV:
            synced_csv = raw
        elif name == _QUARANTINE:
            synced_quarantine = raw

    def convert(*, quarantine_only=False):
        custody = {}
        if reader is not None:
            custody = dict(csv_parts=reader.parts, envelope_complete=reader.envelope_complete is True,
                           envelope_defects=reader.envelope_defects)
        payload = seal_and_convert_b1_response(response, seal=seal, **custody,
                                               quarantine_only=quarantine_only, synced_csv=synced_csv)
        if record["response_received"] and not quarantine_only:
            record["rows"] = bridge_replay._snapshot(payload["rows"])
        return payload["raw_bytes"]

    started = record["t_capture_start"] = _sample(adapter, record, "capture_start")
    record.update(rows=[], csv_roundtrip_verified=False, capture_interrupted=False, replay_interrupted=False)
    reader = getattr(adapter, "_last_csv_reader", None)
    try:
        if reader is not None:
            reader.finalize_custody()
        raw = convert()
        if record["schema"].get("csv_interrupted"):
            record["capture_interrupted"] = True
            _local_failure(record, "capture", KeyboardInterrupt())
        record["csv_roundtrip_verified"] = _csv_roundtrip_verified(raw, record)
    except (Exception, KeyboardInterrupt) as exc:
        if syncing or _watchdog_active() or (isinstance(exc, OSError) and not isinstance(exc, TimeoutError)):
            raise
        if synced_quarantine is None and (synced_csv is None or not isinstance(exc, KeyboardInterrupt)):
            convert(quarantine_only=True)
        if synced_quarantine is not None and record["response_received"]:
            # The canonical bytes survived the local copy fault. Reconstruct
            # the row without another snapshot, provider read or file write.
            payload = json.loads(synced_quarantine, object_pairs_hook=_unique)
            record["rows"] = [{"quarantined_response": payload}]
        record["capture_interrupted"] = True
        _local_failure(record, "capture", exc)
    _log(fd, "raw_sealed", raw_sdk_sha256=record["raw_sdk_sha256"], schema=record["schema"])
    end = record["t_capture_end"] = _sample(adapter, record, "capture_end")
    if record["response_received"]:
        release = record["t_send"] - record["t_open"]
        wall = record["t_recv"] - record["t_send"]
        evaluation = end - started
        timing = record["timing"]
        timing["requests"].append(dict(request=0, steps_sha256=digest(steps), wall_s=wall,
                                       host_s=release + evaluation, evaluation_s=evaluation, policy_cpu_s=0.,
                                       release_to_dispatch_s=release, observed=dict(asdict(BASE), boot=timing["boot_s"])))
    return record["rows"]


def _replay(record, rows, knots):
    event = record["interruption"]
    projected = _frozen_event(event)
    with localcontext(_BRIDGE_CONTEXT):
        result = bridge_replay.replay("B1", [rows] if record["response_received"] else [], knots,
                                      timing=record["timing"], interruption=projected)
    if projected is not event:
        result["private"].update(interruption=event, transport_diagnostic=event["diagnostic"])
    return result


def _processing_stopped(record):
    return record["deferred_interrupt"] or record["capture_interrupted"] or record["replay_interrupted"]


def _failed_replay(record):
    """Reconstruct an interrupted processing receipt without rerunning the failed stage."""
    return dict(**_HOLDS, name="B1", passed=False, stopped=True, planned=1,
                attempted=int(record["t_send"] is not None), received=int(record["response_received"]),
                retries=0, conditioning_screen_passed=False, loss_interval=[0., 1.],
                private=dict(local_errors=record["local_errors"], rows_sha256=digest(record["rows"])))


def _account_after(adapter):
    account = adapter.account_snapshot()
    wallet, active = account["wallet_credits"], account["active_sessions"]
    experiments = account.get("active_experiments", [])
    require(_integer(wallet) and type(active) is list and all(type(row) is dict for row in active)
            and type(experiments) is list, "invalid account snapshot")
    return wallet, active, experiments


def _recovery_owner(record, prior):
    """Rebuild the proof for a stop by ID from the observations made before release."""
    observation = record["recovery_observation"]
    active = observation["active_sessions"]
    if (observation["errors"].keys() - {"stop_session"} or not active or len(active) != 1
            or observation["active_experiment_count"] != 0 or observation["wallet_credits"] != MIN_WALLET_AFTER):
        return None
    row = active[0]
    identity = row.get("session_id")
    if (not _new_session_id(identity, prior) or not _active_agrees(row, identity)
            or not _opening_agrees(record["opening_identity"], record["opening_timing"], identity)
            or not _session_covers_activity(record, discovery=True)):
        return None
    fresh = observation["fresh_transactions"]
    if not fresh or len(fresh) != 1:
        return None
    audit = reconcile_b1_transactions(prior, (fresh + prior)[:20], wallet_after=MIN_WALLET_AFTER,
                                      session_id=identity)
    return identity if audit["matched"] else None


def _recover_opening(adapter, record, prior):
    """Require the full debit for this exact session before attempting a stop by ID."""
    if not record["opening_uncertain"] or record["t_open"] is not None:
        return
    # The opening watchdog may already have expired. Bound the discovery
    # read separately, retaining the original cutoff for cleanup.
    adapter.deadline_ts = _sample(adapter, record, "recovery") + CLEANUP
    observation = record["recovery_observation"] = dict(
        wallet_credits=None, active_sessions=None, active_experiment_count=None,
        snapshot_at=None, snapshot_utc=None, observed_anchor_at=None, observed_at=None, observed_utc=None,
        fresh_transactions=None, stopped_session_id=None, errors={}, release_checks=[],
        release_outcome="not_eligible", release_reason=None, release_decision_at=None)
    errors = observation["errors"]
    previous = record.get("opening_received_utc") or record["open_checked_utc"]
    try:
        try:
            wallet, active, experiments = _account_after(adapter)
        finally:
            _finalize_receipt(adapter, "account")
            prior_mono = record["last_clock"]
            mono, stamp = _record_receipt(
                record, "recovery_snapshot_received", getattr(adapter, "_last_account_received", None),
                getattr(adapter, "_account_clock_error", None), previous)
            if "mono" in record.get("receipt_reversals", {}).get("recovery_snapshot_received", {}):
                # Discovery can begin well after the last opening observation.
                observation["snapshot_prior_at"] = prior_mono
            if mono is not None:
                observation["snapshot_received_at"] = mono
            if stamp is not None:
                observation["snapshot_received_utc"] = previous = stamp
            # History latency cannot make a future session active at the snapshot.
            observation["snapshot_at"] = _sample(adapter, record, "recovery_snapshot")
            observation["snapshot_utc"] = _sample_utc(adapter, record, "recovery_snapshot_utc",
                                                       previous=previous)
        active = [_session_observation(row) for row in active]
        observation.update(wallet_credits=wallet, active_sessions=active, active_experiment_count=len(experiments))
    except (Exception, KeyboardInterrupt) as exc:
        errors["account_snapshot"] = _error_class(exc)
    try:
        txs = _transactions(adapter.transactions())
        observation["fresh_transactions"] = _fresh(prior, txs)
    except (Exception, KeyboardInterrupt) as exc:
        errors["transactions"] = _error_class(exc)
    # Charge both discovery reads before deciding whether an ID is still active.
    observation["observed_anchor_at"] = _sample(adapter, record, "recovery_observed")
    observation["observed_utc"] = _sample_utc(adapter, record, "recovery_utc",
                                               previous=observation["snapshot_utc"] or previous)
    observation["observed_at"] = _sample(adapter, record, "recovery_decision")
    if any(key.startswith("recovery") for key in record["clock_errors"]):
        errors["clock"] = "ValueError"
    identity = _recovery_owner(record, prior)
    if identity is not None:
        record["cleanup_session_id"] = identity
        _close(adapter, lambda: adapter.stop_session(identity), record)
        if "cleanup_session_id" not in record:
            return
        if record["close_interruption"] is None:
            observation["stopped_session_id"] = identity
        else:
            errors["stop_session"] = record["close_interruption"]["diagnostic"]["error_class"]


def _error_class(exc):
    from .remote_pilot import _transport_error_class

    if isinstance(exc, _ProviderFailure):
        return exc.fields["error_class"]
    return _transport_error_class(_r56_exception(exc))


def _before_postflight(record):
    # A withdrawn release can end with a reversed or missing UTC. Keep the
    # latest genuine lower bound, even if the stop never reached the SDK.
    recovery = record.get("recovery_observation") or {}
    stamps = [_before_close(record), record.get("t_close_start_utc"), record.get("t_close_invoke_utc"),
              record.get("t_close_end_utc")]
    stamps.extend(check["utc"] for check in recovery.get("release_checks", ()))
    stamps.extend(check["utc"] for check in record.get("close_http_samples", ()))
    return max((stamp for stamp in stamps if stamp is not None), key=_utc, default=record.get("preflight_utc"))


def _postflight(adapter, record):
    # The paid window is closed. Allow bounded, read-only checks even after a timeout.
    adapter.deadline_ts = _sample(adapter, record, "postflight") + B1_REQUEST_HARD_CAP_S
    record["postflight_utc"] = _sample_utc(adapter, record, "postflight_utc", previous=_before_postflight(record))
    errors = record["postflight_errors"] = {}
    try:
        after, active, experiments = _account_after(adapter)
        record.update(wallet_after=after, active_session_count=len(active),
                      active_experiment_count=len(experiments))
    except BaseException as exc:
        errors["account_snapshot"] = _error_class(exc)
        record.update(wallet_after=None, active_session_count=None, active_experiment_count=None)
    try:
        record["postflight_transactions"] = _transactions(adapter.transactions())
    except BaseException as exc:
        errors["transactions"] = _error_class(exc)
        record["postflight_transactions"] = None


def _billing(record):
    audit = reconcile_b1_transactions(
        record["preflight_transactions"], record["postflight_transactions"],
        wallet_after=record["wallet_after"], session_id=record.get("cleanup_session_id", record["session_id"]),
        opening_refused=record["opening_refused"], opening_uncertain=record["opening_uncertain"],
        stop_response=record.get("stop_response"), http_stop_response=record.get("http_stop_response"),
        recovery_observation=record.get("recovery_observation"),
        opening_timing=record["opening_timing"], opening_identity=record["opening_identity"],
        active_sessions=[] if record["active_session_count"] == 0 else [{}],
        active_experiments=[] if record["active_experiment_count"] == 0 else [{}])
    if audit["matched"] and not _session_covers_activity(record, audit["refund"]):
        audit["matched"] = False
        if record["opening_uncertain"]:
            audit["opening_uncertain"] = True
            if "cleanup_session_id" not in record:
                audit["session_id"] = None
    return audit


def _valid_gate_samples(record, gate):
    """A refusal may keep one final reversal, never an intervening one."""
    samples = record.get(f"{gate}_clock_samples")
    invoke, stamp = record[f"t_{gate}_invoke"], record[f"{gate}_checked_utc"]
    if type(samples) is not list:
        return False
    if not samples:
        return invoke is stamp is None
    if gate == "open":
        mono, utc = record["t_preflight"], record["preflight_utc"]
        refused = record["breach"] == "before_open" and not record["opening_invoked"]
    else:
        mono, utc = record["t_dispatch_check"], record["dispatch_checked_utc"]
        refused = record["breach"] == "dispatch" and not record["sdk_submitted"]
    if not finite(mono) or utc is None:
        return False
    previous = _utc(utc)
    endpoint = None
    for i, sample in enumerate(samples):
        if (type(sample) is not dict or sample.keys() not in ({"mono", "utc"}, {"mono", "after", "utc"})
                or not finite(sample["mono"])
                or ("after" in sample and (not finite(sample["after"]) or sample["after"] <= sample["mono"]))
                or type(sample["utc"]) is not str or sample == endpoint):
            return False
        try:
            checked = _utc(sample["utc"])
        except (ValueError, OverflowError):
            return False
        if sample["utc"] != checked.isoformat():
            return False
        if sample["mono"] < mono or checked < previous:
            if not refused or i != len(samples) - 1 or "after" in sample:
                return False
            if sample["mono"] < mono:
                # The failed monotonic check leaves elapsed time at the last valid stamp.
                break
        endpoint = sample
        mono, previous = sample.get("after", sample["mono"]), checked
    if endpoint is None:
        return invoke is stamp is None
    if gate == "open" and refused and invoke is stamp is None:
        return len(samples) == 1 and mono == record["t0"]  # Refused before the SDK watchdog callback.
    return finite(invoke) and invoke == endpoint.get("after", endpoint["mono"]) and stamp == endpoint["utc"]


def _valid_release_checks(record):
    """Bind the history, wrapper and successive SDK observations in order."""
    recovery = record["recovery_observation"]
    if (type(recovery) is not dict or not {
            "observed_anchor_at", "observed_at", "observed_utc", "release_checks", "release_outcome",
            "release_reason", "release_decision_at", "errors"} <= recovery.keys()
            or not finite(recovery["observed_anchor_at"]) or not finite(recovery["observed_at"])
            or type(recovery["release_checks"]) is not list or type(recovery["errors"]) is not dict):
        return False
    checks, decision = recovery["release_checks"], recovery["release_decision_at"]
    outcome, reason = recovery["release_outcome"], recovery["release_reason"]
    local = record["local_errors"]
    authorized = outcome == "authorized"
    if (outcome not in ("authorized", "withdrawn", "not_eligible")
            or authorized != ("cleanup_session_id" in record)
            or authorized != (record["t_close_start"] is not None)
            or (outcome == "not_eligible") != (not checks)):
        return False
    if outcome == "withdrawn":
        if (reason not in ("clock_error", "expired", "chronology", "watchdog")
                or (reason == "clock_error") != ("clock" in recovery["errors"])):
            return False
    elif reason is not None:
        return False
    previous, stamp = recovery["observed_at"], recovery["observed_utc"]
    for i, check in enumerate(checks):
        if (type(check) is not dict or check.keys() != {"anchor", "at", "utc"}
                or not finite(check["anchor"]) or not finite(check["at"])
                or not previous <= check["anchor"] <= check["at"] or stamp is None):
            return False
        utc = check["utc"]
        if utc is None:
            if i == 0:
                if "close_start_utc" not in local:
                    return False
            elif check["anchor"] != check["at"]:
                return False
            elif authorized and "close_invoke_utc" not in local:
                return False
            elif not authorized and reason not in ("expired", "watchdog"):
                return False
        elif (type(utc) is not str or _utc(utc).isoformat() != utc
              or (_utc(utc) < _utc(stamp) and not (i and "recovery_invoke" in local))):
            return False
        previous, stamp = check["at"], utc
    if not authorized:
        return (decision is None and record["close_interruption"] is None
                and record["t_close_invoke_anchor"] is record["t_close_invoke"] is record["t_close_end"] is None
                and finite(record["t_capture_start"]) and previous <= record["t_capture_start"])
    if (not finite(decision) or decision != previous or not finite(record["t_close_end"])
            or decision > record["t_close_end"] or checks[0]["anchor"] != record["t_close_start"]
            or checks[0]["utc"] != record["t_close_start_utc"]):
        return False
    if len(checks) > 1:
        return checks[-1] == dict(anchor=record["t_close_invoke_anchor"], at=record["t_close_invoke"],
                                  utc=record["t_close_invoke_utc"])
    # Direct adapters may leave only the wrapper decision.
    return record["t_close_invoke"] is None


def _valid_close_http_samples(record):
    """Only post-entry UTC brackets may supplement the original stop decision."""
    samples = record.get("close_http_samples", [])
    if type(samples) is not list:
        return False
    if not samples:
        return True
    mono = record["t_close_invoke"]
    if mono is None:
        mono = record["t_close_start"]
    stamp = record["t_close_invoke_utc"] or record["t_close_start_utc"]
    end, end_utc = record["t_close_end"], record["t_close_end_utc"]
    if (not finite(mono) or not finite(end) or stamp is None or "cleanup_session_id" not in record
            or (end_utc is None and "close_end_utc" not in record["local_errors"])):
        return False
    previous = None
    for sample in samples:
        if (type(sample) is not dict or sample.keys() != {"anchor", "at", "utc"} or sample == previous
                or not finite(sample["anchor"]) or not finite(sample["at"])
                or not mono <= sample["anchor"] <= sample["at"] <= end or type(sample["utc"]) is not str):
            return False
        try:
            observed = _utc(sample["utc"])
            if (observed.isoformat() != sample["utc"] or observed < _utc(stamp)
                    or (end_utc is not None and observed > _utc(end_utc))):
                return False
        except (ValueError, OverflowError):
            return False
        mono, stamp, previous = sample["at"], sample["utc"], sample
    return True


def _valid_receipt(mono, stamp, fault, earliest, latest, previous, following, *, allow_complete_fault=False):
    if mono is None and stamp is None:
        return True
    if mono is None or stamp is None:
        if not fault:
            return False
    elif fault and not allow_complete_fault:
        return False
    if mono is not None and (not all(map(finite, (mono, earliest, latest))) or not earliest <= mono <= latest):
        return False
    if stamp is None:
        return True
    if type(stamp) is not str:
        return False
    try:
        observed = _utc(stamp)
        return (stamp == observed.isoformat() and _utc(previous) <= observed
                and (following is None or observed <= _utc(following)))
    except (ValueError, OverflowError):
        return False


def _consistent_clock(record):
    timing = record["timing"]
    if not all(_valid_gate_samples(record, stage) for stage in ("open", "submit")):
        return False
    opened, evidence = record.get("t_open_utc"), record["provider_deadline"]
    recovery = record["recovery_observation"]
    if not {"t_opening_received", "opening_received_utc"} <= record.keys():
        return False
    received, stamp = record["t_opening_received"], record["opening_received_utc"]
    fault = "opening_received" in record["clock_errors"]
    if not record["opening_invoked"] and (received is not None or stamp is not None or fault):
        return False
    upper = record["t_open"]
    if upper is None:
        if recovery is not None:
            upper = recovery.get("snapshot_received_at")
            if upper is None:
                upper = recovery.get("snapshot_at")
        else:
            upper = record.get("t_capture_start", record["last_clock"])
    following = opened
    if following is None and recovery is not None:
        following = recovery.get("snapshot_received_utc") or recovery.get("snapshot_utc")
    timeout = record["local_errors"].get("opening_received", {}).get("error_class") == "TimeoutError"
    if not _valid_receipt(received, stamp, fault, record["t0"], upper, record["open_checked_utc"], following,
                          allow_complete_fault=timeout):
        return False
    if ("t_open_utc" not in record
            or (opened is not None) != (record["t_open"] is not None and "open_utc" not in record["local_errors"])
            or (opened is not None and (opened != _utc(opened).isoformat()
                                        or _utc(opened) < _utc(record["open_checked_utc"])))
            or (evidence is not None and opened != evidence["observed_utc"])):
        return False
    if recovery is not None and not _valid_release_checks(record):
        return False
    if ("t_close_start_utc" not in record or (record["t_close_start_utc"] is not None) !=
            (record["t_close_start"] is not None and "close_start_utc" not in record["local_errors"])):
        return False
    if (not _close_invoke_in_order(record, allow_clock_errors=True)
            or not _valid_close_http_samples(record) or not _close_utc_in_order(record)):
        return False
    # A reversal must prevent qualification. Failed receipts retain the
    # offending samples so readback can reproduce the gate that stopped them.
    utc = [_utc(stamp) for _, stamp in _grant_anchors(record)]
    utc.extend(_utc(record[k]) for k in ("t_recv_utc", "t_close_start_utc", "t_close_invoke_utc", "t_close_end_utc")
               if record[k] is not None)
    if utc != sorted(utc) and record["breach"] is None:
        return False
    samples = [record[key] for key in (
        "t_start", "login_start", "login_end", "first_adapter_clock", "t_preflight", "t0",
        "t_open_invoke", "t_opening_received", "t_open", "t_dispatch_logged", "t_dispatch_check",
        "t_submit_invoke", "t_send", "t_recv",
        "t_close_start", "t_close_invoke_anchor", "t_close_invoke", "t_close_end",
        "t_capture_start", "t_capture_end", "last_clock") if record[key] is not None]
    preopen, close, gap = (record[key] for key in ("actual_preopen_s", "actual_close_s", "actual_post_recv_gap_s"))
    if not (all(map(finite, samples)) and samples == sorted(samples)
            and all(finite(record[k]) for k in ("login_start", "login_end", "first_adapter_clock", "t_preflight"))
            and record["preflight_utc"] == _utc(record["preflight_utc"]).isoformat()
            and record["t_start"] == record["login_start"]
            and finite(record["t_start"]) and finite(record["t0"]) and finite(record["last_clock"])
            and all(finite(v) and v >= 0 for v in (preopen, close, gap))
            and preopen == record["t0"] - record["t_start"]
            and timing["preopen_s"] == max(PREOPEN, preopen)
            and timing["close_s"] == max(CLEANUP, gap + close)
            and finite(timing["boot_s"]) and timing["boot_s"] >= 0
            and (record["t_open"] is None or timing["boot_s"] == record["t_open"] - record["t0"])
            and finite(timing["deadline_s"]) and 0 <= timing["deadline_s"] <= B1_GROSS_CAP
            and finite(record["t_capture_start"]) and finite(record["t_capture_end"])):
        return False
    start, end, received = record["t_close_start"], record["t_close_end"], record["t_recv"]
    if end is None:
        return (start is record["t_open"] is record["total_session_s"] is None
                and received is None and gap == close == 0.)
    return (start is not None and close == end - start and finite(record["total_session_s"])
            and record["total_session_s"] == end - record["t0"]
            and gap == (0. if received is None else start - received))


def _within_session_budget(record):
    if record["clock_errors"] or record["provider_deadline"] is None or not all(finite(record[k]) for k in (
            "t_open", "t_send", "t_recv", "t_close_end", "deadline_ts", "cleanup_ts")):
        return False
    timing = record["timing"]
    request, = timing["requests"]
    charged = (timing["preopen_s"] + max(STRESS.boot, timing["boot_s"])
               + request["wall_s"] + request["host_s"] + timing["close_s"])
    return (record["t_send"] < record["t_recv"] and _receipt_in_time(record) and _release_in_time(record)
            and _session_covers_activity(record)
            and record["total_session_s"] <= B1_GROSS_CAP
            and charged <= timing["deadline_s"])


def _reports(replayed, billing, record):
    passed = (replayed["passed"] is True and billing["matched"] is True and not billing["opening_uncertain"]
              and billing["wallet_after"] >= MIN_WALLET_AFTER and record["breach"] is None
              and record["interruption"] is None and record["response_received"] is True
              and record["close_interruption"] is None and not record["local_errors"]
              and record["provider_deadline"] is not None and record["timing"]["positions_verified"] is True
              and record["csv_roundtrip_verified"] is True
              and _consistent_clock(record) and _within_session_budget(record))
    result = dict(**_HOLDS, passed=passed, conditioning_screen_passed=passed)
    screen = dict(replayed, **result, replay_sha256=digest(replayed))
    public = dict(result, block="B1", frozen=True, reconciled=billing["matched"],
                  opening_uncertain=billing["opening_uncertain"], opening_refused=billing["opening_refused"],
                  received=replayed["received"], retries=0, gross_reserved=B1_GROSS_CAP)
    return screen, public


def _final_state(intent, record, screen, public, billing, manifest):
    receipt = dict(public, session_id=billing["session_id"], wallet_before=billing["wallet_before"],
                   wallet_after=billing["wallet_after"], charge=billing["charge"], refund=billing["refund"],
                   net_debit=billing["net_debit"], grant_sha256=intent["grant_sha256"],
                   raw_sdk_sha256=record["raw_sdk_sha256"], screen_sha256=digest(screen),
                   private_sha256=digest(record), billing_sha256=digest(billing), manifest_sha256=digest(manifest))
    return dict(intent, **receipt, receipt_sha256=digest(receipt))


_GRANT = "b1_grant_copy.json"
_PRIVATE = "b1_private.json"
_SCREEN = "b1_screen.json"
_PUBLIC = "b1_public.json"
_BILLING = "b1_billing_reconciliation.json"
_MANIFEST = "b1_custody_manifest.json"
_FILES = {_GRANT, _PRIVATE, _SCREEN, _PUBLIC, _BILLING, "events.jsonl"}


def _manifest(fd, record, intent):
    raw_name = record["raw_filename"]
    require(raw_name in (_CSV, _QUARANTINE), "unknown raw return")
    hashes = {name: sha256(_read_at(fd, name)).hexdigest() for name in _FILES | {raw_name}}
    require(hashes[raw_name] == record["raw_sdk_sha256"], "manifest raw digest disagrees with sealed receipt")
    if "synced_csv_sha256" in record["schema"]:
        # A local verification failure after sync preserves both files.
        hashes[_CSV] = sha256(_read_at(fd, _CSV)).hexdigest()
        require(raw_name == _QUARANTINE and record["capture_interrupted"] and record["response_received"]
                and hashes[_CSV] == record["schema"]["synced_csv_sha256"] == record["schema"]["raw_csv_sha256"],
                "unbound synced CSV")
    parts = {key: record["schema"][key] for key in (
        "envelope_complete", "envelope_defects", "csv_part_count", "csv_part_row_counts", "csv_part_sha256s")}
    return dict(**_HOLDS, **parts, block="B1", intent_sha256=digest(intent), sha256=hashes)


def _verify_raw_seal(fd, record):
    """Bind the synced file to the final receipt both before publication and on readback."""
    name = record["raw_filename"]
    require(name in (_CSV, _QUARANTINE), "unknown raw return")
    raw = _read_at(fd, name)
    if name == _CSV:
        schema = record["schema"]
        require(sha256(raw).hexdigest() == record["raw_sdk_sha256"], "changed CSV bytes")
        require(schema.get("quarantined") is not True and schema.get("raw_csv_sha256") == record["raw_sdk_sha256"],
                "unbound CSV seal")
        _verify_single_part(raw, schema, reparse=True)
        require(record["response_received"]
                and (len(record["rows"]) == schema["shape"][0]
                     or (record["capture_interrupted"] and not record["rows"])), "invalid B1 CSV seal")
    else:
        require(sha256(raw).hexdigest() == record["raw_sdk_sha256"], "changed quarantine bytes")
        _verify_quarantine(raw, record)
    return raw


def _seal(fd, intent, record, replayed, cancel=None):
    _verify_raw_seal(fd, record)
    billing = _billing(record)
    evidence = record["provider_deadline"]
    rejected = {"provider_deadline_sha256": digest(evidence)} if evidence and evidence.get("invalid_sources") else {}
    if "postflight_reversal_utc" in record:
        rejected["postflight_reversal_utc"] = record["postflight_reversal_utc"]
    if "receipt_reversals" in record:
        rejected["receipt_reversals"] = record["receipt_reversals"]
    _log(fd, "closed", interruption=record["interruption"], close_interruption=record["close_interruption"],
         recovery_sha256=digest(record["recovery_observation"]),
         opening_timing_sha256=digest(record.get("opening_timing", {})),
         t_opening_received=record.get("t_opening_received"), opening_received_utc=record.get("opening_received_utc"),
         stop_response_sha256=digest(record.get("stop_response")),
         http_stop_response_sha256=digest(record.get("http_stop_response")),
         close_http_samples_sha256=digest(record.get("close_http_samples", [])),
         t_close_invoke_anchor=record["t_close_invoke_anchor"],
         t_close_invoke=record["t_close_invoke"], t_close_invoke_utc=record["t_close_invoke_utc"],
         reconciled=billing["matched"], frozen=True, **rejected)
    # Consume any pending signal before freezing the private bytes. A later
    # signal remains pending through both journals and propagates on exit.
    if cancel is not None:
        if cancel["interrupted"]:
            cancel["interrupted"] = False
            _local_failure(record, "sigint", KeyboardInterrupt())
        cancel["sealed"] = True
    _write_at(fd, _PRIVATE, canonical(record))
    if _processing_stopped(record):
        replayed = _failed_replay(record)
    screen, public = _reports(replayed, billing, record)
    for filename, value in ((_SCREEN, screen), (_PUBLIC, public), (_BILLING, billing)):
        _write_at(fd, filename, canonical(value))
    manifest = _manifest(fd, record, intent)
    _write_at(fd, _MANIFEST, canonical(manifest))
    return _final_state(intent, record, screen, public, billing, manifest)


def _verify_receipt_reversals(record, closed):
    """Replay rejected readings against the last observation on each clock."""
    recovery = record["recovery_observation"]
    reason = "unbound B1 receipt reversal"
    if "receipt_reversals" not in record:
        require("receipt_reversals" not in closed and "snapshot_prior_at" not in (recovery or {}), reason)
        return
    reversals = record["receipt_reversals"]
    require(type(reversals) is dict and reversals and reversals == closed.get("receipt_reversals")
            and reversals.keys() <= {"opening_received", "recovery_snapshot_received"}, reason)
    for phase, rejected in reversals.items():
        require(type(rejected) is dict and rejected and rejected.keys() <= {"mono", "utc"}
                and phase in record["clock_errors"]
                and record["local_errors"][phase]["error_class"] == "ValueError", reason)
        prior_mono, prior_utc = record["t0"], record["open_checked_utc"]
        mono, stamp = record["t_opening_received"], record["opening_received_utc"]
        if phase == "recovery_snapshot_received":
            require(recovery is not None, reason)
            prior_utc = stamp or prior_utc
            if "mono" in rejected:
                prior_mono = recovery.get("snapshot_prior_at")
                require(finite(prior_mono) and finite(recovery["snapshot_at"])
                        and (mono if mono is not None else record["t0"]) <= prior_mono <= recovery["snapshot_at"],
                        reason)
            mono, stamp = recovery.get("snapshot_received_at"), recovery.get("snapshot_received_utc")
        if "mono" in rejected:
            require(mono is None and finite(rejected["mono"]) and rejected["mono"] < prior_mono, reason)
        if "utc" in rejected:
            instant = _utc(rejected["utc"])
            require(stamp is None and rejected["utc"] == instant.isoformat() and instant < _utc(prior_utc), reason)
    require(("snapshot_prior_at" in (recovery or {})) ==
            ("mono" in reversals.get("recovery_snapshot_received", {})), reason)


def _verify_trace(record, events, grant, wire, *, passed=False):
    timing = record["timing"]
    inspection = _check_device(events[0]["inspection"])
    positions = _position_evidence(grant, inspection)
    require(timing["synthetic"] is False and _consistent_clock(record)
            and record["preflight_utc"] == events[0]["when"]
            and record["t_preflight"] == events[0]["t_preflight"]
            and _utc(record["preflight_utc"]) < _utc(grant["expires_utc"])
            and timing["fresh"] is True and timing["ambiguous"] is False
            and canonical(record["start_positions_evidence"]) == canonical(positions)
            and timing["positions_verified"] is positions["effective_positions_verified"]
            and type(record["response_received"]) is bool and type(record["clock_errors"]) is list
            and (not passed or timing["positions_verified"]),
            "invalid B1 clock from preflight through postflight")
    local = record["local_errors"]
    for diagnostic in local.values():
        bridge_replay.validate_interruption("B1", dict(phase="close", request=None, diagnostic=diagnostic))
    require(set(local) - {"capture", "replay", "sigint"} == set(record["clock_errors"])
            and record["capture_interrupted"] is ("capture" in local)
            and record["replay_interrupted"] is ("replay" in local)
            and record["deferred_interrupt"] is any(d["error_class"] == "KeyboardInterrupt" for d in local.values())
            and (not local or not passed), "unbound local interruption")
    _verify_receipt_reversals(record, events[-1])
    require(all(key in record and record[key] == _project_stop_response(record[key])
                for key in ("stop_response", "http_stop_response"))
            and events[-1].get("http_stop_response_sha256") == digest(record["http_stop_response"])
            and (record["recovery_observation"] is not None) == (record["opening_uncertain"] and record["t_open"] is None),
            "unbound stop or recovery")
    recovery = record["recovery_observation"]
    if recovery is not None:
        snapshot = recovery["snapshot_utc"]
        prior_utc = record["opening_received_utc"] or record["open_checked_utc"]
        prior_mono = record["t_opening_received"] if record["t_opening_received"] is not None else record["t0"]
        timeout = local.get("recovery_snapshot_received", {}).get("error_class") == "TimeoutError"
        require(_valid_receipt(recovery.get("snapshot_received_at"), recovery.get("snapshot_received_utc"),
                               "recovery_snapshot_received" in local, prior_mono, recovery["snapshot_at"],
                               prior_utc, snapshot, allow_complete_fault=timeout), "unbound B1 snapshot receipt")
        prior_utc = recovery.get("snapshot_received_utc") or prior_utc
        observed = recovery["observed_utc"]
        active = recovery["active_sessions"]
        until = record["t_close_start"] if record["t_close_start"] is not None else record["t_capture_start"]
        clock_fault = any(key.startswith("recovery") or key.startswith("close_start") for key in local)
        release_fault = bool({"close_start", "close_start_utc", "recovery_release", "recovery_invoke"} & local.keys())
        require(record["open_clock_samples"]
                and record["cleanup_ts"] == record["open_clock_samples"][0]["mono"] + B1_GROSS_CAP
                and finite(recovery["snapshot_at"]) and finite(recovery["observed_anchor_at"])
                and finite(recovery["observed_at"])
                and record["t0"] <= recovery["snapshot_at"] <= recovery["observed_anchor_at"]
                <= recovery["observed_at"] <= until
                and (snapshot is None) == ("recovery_snapshot_utc" in local)
                and (observed is None) == ("recovery_utc" in local)
                and (snapshot is None or _utc(snapshot) >= _utc(prior_utc))
                and (observed is None or _utc(observed) >= _utc(snapshot or prior_utc))
                and ("clock" in recovery["errors"]) == clock_fault
                and (not clock_fault or recovery["errors"]["clock"] == "ValueError")
                and (recovery["release_reason"] == "clock_error") == release_fault
                and (active is None or (type(active) is list and all(
                    type(row) is dict and row == _session_observation(row) for row in active))),
                "unbound B1 recovery observation")
        # Reconstruct initial eligibility without the later decision or any
        # post-discovery clock fault. A withdrawal requires an eligible ID.
        errors = recovery["errors"].copy()
        if recovery["release_reason"] == "clock_error":
            errors.pop("clock")
        history = dict(recovery, release_checks=[], release_outcome="not_eligible", release_reason=None,
                       release_decision_at=None, errors=errors)
        discovered = dict(record, recovery_observation=history, t_close_start=None, t_close_start_utc=None,
                          t_close_invoke_utc=None)
        owner = _recovery_owner(discovered, record["preflight_transactions"])
        require((owner is None) == (recovery["release_outcome"] == "not_eligible"),
                "unbound B1 recovery eligibility")
        checks = recovery["release_checks"]
        if checks:
            first = checks[0]
            wrapper = dict(discovered, recovery_observation=dict(history, release_checks=[first]),
                           t_close_start=first["anchor"], t_close_start_utc=first["utc"])
            wrapper_fault = release_fault and "recovery_invoke" not in local
            window = _CleanupWindow.from_record(wrapper, first["at"])
            reason = "clock_error" if wrapper_fault else _wrapper_lapse(wrapper, window)
            window.last_utc = first["utc"]
            start, _ = _session_interval(wrapper, discovery=True)
            start_limit, _ = _snapshot_start_limit(wrapper)
            for candidate in checks[1:]:
                require(reason is None, "unproven B1 release decision")
                anchor, at, stamp = candidate["anchor"], candidate["at"], candidate["utc"]
                if stamp is not None:
                    require(not _timer_expired(window.remaining(anchor)), "expired before B1 release UTC")
                    # The leading UTC check can be decisive even when both
                    # monotonic stamps coincide. Only then check the trailing bound.
                    leading = dict(candidate, at=anchor)
                    reason = _inferred_lapse(leading, window.remaining(anchor, anchor, stamp), window.last_utc,
                                             start, start_limit)
                    require(reason is None or at == anchor, "expired before B1 release completion")
                if reason is None:
                    reason = _inferred_lapse(candidate, window.remaining(at, anchor, stamp), window.last_utc,
                                             start, start_limit)
                if stamp is not None:
                    window.tighten(anchor, stamp)
            if reason is None:
                if "recovery_invoke" in local:
                    reason = "clock_error"
                elif recovery["release_outcome"] == "withdrawn" and "cleanup_watchdog" in local:
                    alarm = local["cleanup_watchdog"]["error_class"] == "TimeoutError"
                    reason = "expired" if alarm else "watchdog"
            require(reason == recovery["release_reason"], "unbound B1 release expiry")
    postflight = record["postflight_utc"]
    require((postflight is None) == ("postflight_utc" in local)
            and events[-1].get("postflight_reversal_utc") == record.get("postflight_reversal_utc"),
            "unbound B1 postflight observation")
    dispatch = record["t_dispatch_logged"] is not None
    submitted = record["sdk_submitted"]
    invoked = record["opening_invoked"]
    breach = record["breach"]
    expiry = _utc(grant["expires_utc"])
    allowance = grant["host_allowance_s"]
    require(record.get("cross_host_skew_s", 0.0) == grant["cross_host_skew_s"], "unbound B1 clock skew")
    identity, opening = record["opening_identity"], record["opening_timing"]
    require(type(identity) is dict and identity == _session_identity(identity)
            and type(opening) is dict and opening == _opening_timing(opening)
            and (invoked or not (identity or opening))
            and (record["t_open_invoke"] is None or record["t_open_invoke"] == record["t0"])
            and invoked is (breach != "before_open"), "unbound B1 opening")
    if invoked:
        _admit_open(timing, allowance)
        # Replay each gate with only the anchors available at that point.
        # A subsequent forward step can cause a valid refusal after booking.
        at_open = dict(record, t_open=None, t_open_utc=None, provider_deadline=None, dispatch_checked_utc=None,
                       t_opening_received=None, opening_received_utc=None,
                       submit_clock_samples=[], submit_checked_utc=None)
        checked = _utc(record["open_checked_utc"])
        require(record["t_open_invoke"] == record["t0"] and checked >= _utc(record["preflight_utc"])
                and _grant_valid(at_open, expiry, record["t0"], checked),
                "unauthorized B1 opening")
    else:
        require(record["t_open"] is None and record["opening_refused"] is True
                and record["opening_uncertain"] is False, "unbound opening refusal")
    audit = _billing(record)
    require(events[-1]["reconciled"] is audit["matched"] and (not passed or audit["matched"]),
            "unbound B1 session reconciliation")
    attributed = record.get("cleanup_session_id", record["session_id"]) or audit["session_id"]
    if not _opening_agrees(identity, opening, attributed):
        timing_refused = (breach == "admission" and record["t_open"] is not None
                          and record["opening_uncertain"] and _identity_agrees(identity, attributed))
        require((timing_refused or (breach == "opening" and record["provider_deadline"] is None)
                 or (breach == "session_identity" and record["t_open"] is not None))
                and not dispatch
                and not passed and events[-1]["reconciled"] is False and "cleanup_session_id" not in record
                and (record["t_open"] is not None or record["opening_uncertain"] is True),
                "contradictory B1 opening response")
    if not _session_covers_activity(record, audit["refund"]):
        require(not passed and events[-1]["reconciled"] is False, "contradictory B1 session lifetime")
    if "cleanup_session_id" in record:
        recovered = record["cleanup_session_id"]
        require(_identifier(recovered) and record["t_open"] is None and record["opening_uncertain"] is True
                and recovery is not None and recovered == owner
                and record["t_close_end"] is not None and breach == "opening"
                and record["recovery_observation"]["stopped_session_id"] ==
                (recovered if record["close_interruption"] is None else None), "unproven B1 cleanup")
    elif record["t_open"] is None:
        require(record["t_close_end"] is record["stop_response"] is record["http_stop_response"] is None
                and (record["recovery_observation"] or {}).get("stopped_session_id") is None,
                "unattributed B1 release")
    require(submitted is (record["t_send"] is not None)
            and dispatch == (submitted or breach == "dispatch")
            and (not dispatch or (invoked and record["t_open"] is not None))
            and (dispatch or record["t_submit_invoke"] is record["t_dispatch_check"]
                 is record["dispatch_checked_utc"] is None)
            and (not submitted or breach != "dispatch"), "unbound B1 invocation")
    evidence = record["provider_deadline"]
    invalid = (evidence or {}).get("invalid_sources", [])
    require(type(invalid) is list and all(type(field) is str for field in invalid)
            and (not invalid or (not dispatch and breach in ("session_identity", "admission") and not passed))
            and events[-1].get("provider_deadline_sha256") == (digest(evidence) if invalid else None),
            "unbound invalid provider deadline")
    if evidence is None:
        require(not dispatch and record["breach"] in ("before_open", "opening", "session_identity", "admission"),
                "missing authoritative provider deadline")
        if record["t_open"] is not None:
            # Even an early refusal must retain any independently verifiable
            # opening deadline. Handle-only sources cannot be rediscovered.
            try:
                _deadline_evidence(_opening_bounds(opening), **_boot_clocks(record))
            except ValueError:
                pass
            else:
                raise ValueError("missing authoritative provider deadline")
    else:
        require(record["t_open"] is not None
                and evidence["observed_utc"] == record["t_open_utc"]
                and (record["t_open_utc"] is None or _utc(record["t_open_utc"]) >= _utc(record["open_checked_utc"]))
                and (not dispatch or (record["t_open_utc"] is not None
                                      and not {"open", "open_utc", "opening_received"}.intersection(
                                          record["clock_errors"]))),
                "inconsistent B1 provider clock")
        # Reconstruct opening bounds independently. Invalid handle fields carry
        # names only, so replay them as explicit nulls, never as missing fields.
        candidates = _opening_bounds(opening, include_booked=True)
        for field in _HANDLE_DEADLINES:
            if field in invalid or field in evidence["sources"]:
                candidates[field] = None if field in invalid else evidence["sources"][field]
        rebuilt = _deadline_evidence(candidates, **_boot_clocks(record))
        require(canonical(evidence) == canonical(rebuilt)
                and (record["cleanup_ts"], record["deadline_ts"], timing["deadline_s"]) == _session_cutoffs(record),
                "unbound provider deadline")
    expected = ["intent"]
    if dispatch:
        expected.append("dispatch")
    require([event["event"] for event in events] == [*expected, "raw_sealed", "closed"]
            and events[0]["grant_sha256"] == grant["grant_sha256"]
            and events[0]["inspection"] == inspection
            and events[-2]["raw_sdk_sha256"] == record["raw_sdk_sha256"]
            and events[-2]["schema"] == record["schema"]
            and events[-1]["interruption"] == record["interruption"]
            and events[-1].get("recovery_sha256") == digest(recovery)
            and events[-1].get("stop_response_sha256") == digest(record["stop_response"])
            and events[-1].get("opening_timing_sha256") == digest(opening)
            and {"t_opening_received", "opening_received_utc"} <= events[-1].keys()
            and events[-1]["t_opening_received"] == record["t_opening_received"]
            and events[-1]["opening_received_utc"] == record["opening_received_utc"]
            and events[-1].get("close_http_samples_sha256") == digest(record.get("close_http_samples", []))
            and events[-1]["t_close_invoke_anchor"] == record["t_close_invoke_anchor"]
            and events[-1]["t_close_invoke"] == record["t_close_invoke"]
            and events[-1]["t_close_invoke_utc"] == record["t_close_invoke_utc"]
            and events[-1]["close_interruption"] == record["close_interruption"], "invalid event sequence")
    if record["interruption"] is not None:
        event = bridge_replay.validate_interruption("B1", _frozen_event(record["interruption"]))
        require(event.phase == ("close" if record["response_received"] else "request" if submitted else "open"),
                "unbound interruption phase")
    if record["close_interruption"] is not None:
        require(bridge_replay.validate_interruption("B1", _frozen_event(record["close_interruption"])).phase == "close",
                "invalid close evidence")
    if dispatch:
        require(record["session"] == dict(_DEVICE, codebase_version=CODEBASE_VERSION)
                and _opening_started(record)
                and _new_session_id(record["session_id"], record["preflight_transactions"])
                and events[1]["session_id"] == record["session_id"] and events[1]["instructions"] == wire
                and events[1]["plan_digest"] == B1_SINGLE_WIRE_SHA256
                and finite(events[1]["timestamp"]) and events[1]["timestamp"] == record["t_dispatch_logged"]
                and finite(record["cleanup_ts"]) and record["deadline_ts"] == record["cleanup_ts"] - CLEANUP
                and events[1]["admission"] == _admit_dispatch(timing, allowance, 0.),
                "unbound dispatch")
    if submitted or record["t_submit_invoke"] is not None:
        dispatch_utc = _utc(record["dispatch_checked_utc"])
        at_dispatch = dict(record, submit_clock_samples=[], submit_checked_utc=None)
        require(finite(record["t_dispatch_check"]) and dispatch_utc >= _utc(evidence["observed_utc"])
                and _grant_valid(at_dispatch, expiry, record["t_dispatch_check"], dispatch_utc),
                "unauthorized B1 dispatch")
    if submitted:
        checked = _utc(record["submit_checked_utc"])
        require(record["t_send"] == record["t_submit_invoke"] and dispatch_utc <= checked
                and _grant_valid(record, expiry, record["t_send"], checked),
                "unauthorized B1 submission")
        _admit_submission(record, allowance, record["t_send"], checked)
    require((record["t_open_utc"] is not None) == (record["t_open"] is not None and "open_utc" not in local)
            and (record["t_recv_utc"] is not None) == (record["response_received"] and "receive_utc" not in local)
            and (record["t_close_start_utc"] is not None) == (record["t_close_start"] is not None
                                                             and "close_start_utc" not in local)
            and (record["t_close_end_utc"] is not None) == (record["t_close_end"] is not None
                                                           and "close_end_utc" not in local)
            and (not passed or _within_session_budget(record)), "invalid B1 session budget")
    if record["response_received"]:
        expected_breach = None
        if not _receipt_in_time(record):
            expected_breach = "receive_deadline"
        elif not _release_in_time(record):
            expected_breach = "cleanup_deadline"
        require(breach == expected_breach, "unbound B1 session deadline")
        entry, = timing["requests"]
        require(submitted and entry["wall_s"] == record["t_recv"] - record["t_send"]
                and (entry["wall_s"] > 0 or "receive" in record["clock_errors"])
                and entry["evaluation_s"] == record["t_capture_end"] - record["t_capture_start"]
                and entry["release_to_dispatch_s"] == record["t_send"] - record["t_open"]
                and entry["policy_cpu_s"] == 0. and entry["host_s"] == entry["evaluation_s"] + entry["release_to_dispatch_s"]
                and entry["observed"] == dict(asdict(BASE), boot=timing["boot_s"]),
                "unbound request clock")
    else:
        require(not record["rows"] and not timing["requests"] and record["interruption"] is not None,
                "missing response evidence")
        if submitted:
            expected_breach = "request" if _release_in_time(record) else "cleanup_deadline"
            require(breach == expected_breach, "unbound B1 session deadline")


def _default_index_schema(schema):
    return (type(schema["csv_surplus_fields"]) is int and schema["csv_surplus_fields"] == 0
            and schema["index_type"] == "RangeIndex" and schema["index_dtype"] == "int64"
            and schema["index_name"] is None and schema["index_names"] == [None]
            and schema["index_range"] == [0, schema["shape"][0], 1])


def _verify_part_summary(schema, expected):
    require(canonical({key: schema[key] for key in expected}) == canonical(expected),
            "changed CSV part evidence")


def _equivalent_csv_index(index, expected):
    """Allow pandas to compact an inferred integer Index to a RangeIndex."""
    parsed = expected["index_values"]
    stored = canonical(index)
    if stored == canonical(parsed):
        return True
    if expected["csv_surplus_fields"] != 1 or not parsed:
        return False
    # Compare complete sequences so a mix of unrelated per-row tag changes
    # cannot pose as a different representation of the same index.
    labels = [item["value"] for item in parsed]
    integers = all(type(value) is int and -2**63 <= value < 2**63 for value in labels)
    if integers:
        steps = {b - a for a, b in zip(labels, labels[1:])}
        if len(steps) <= 1 and 0 not in steps:
            for kind in (int, np.int64):
                if stored == canonical([_typed_value(kind(n)) for n in labels]):
                    return True
    # Only canonical base-ten labels can cross the int/string boundary.
    # In particular, leading zeroes, whitespace and signs must survive.
    try:
        rows = csv.reader(StringIO(expected["raw_csv_utf8"], newline=""), strict=True)
        next(rows)
        tokens = [row[0] for row in rows if row]
    except (csv.Error, StopIteration):
        return False
    if tokens != list(map(str, labels)) or not all(re.fullmatch(r"0|-?[1-9][0-9]{0,18}", t) for t in tokens):
        return False
    if integers:
        return stored == canonical([_typed_value(token) for token in tokens])
    if all(type(value) is str for value in labels) and all(-2**63 <= int(t) < 2**63 for t in tokens):
        return stored == canonical([_typed_value(np.int64(t)) for t in tokens])
    return False


def _portable_csv_scalar(item):
    """Normalize only equivalent Python/NumPy scalar tags, retaining JSON types."""
    require(type(item) is dict and set(item) == {"__custody_type__", "value"}
            and type(item["__custody_type__"]) is str, "invalid parsed CSV part value")
    tag, value = item["__custody_type__"], item["value"]
    if tag == "numpy.str_" and type(value) is dict:
        text = value.get("text")
        require(type(text) is str and _typed_value(np.str_(text)) == item, "invalid parsed CSV part string")
        return _typed_value(text)
    aliases = {"numpy.str_": "builtins.str", "numpy.int64": "builtins.int", "numpy.float64": "builtins.float"}
    return {"__custody_type__": aliases.get(tag, tag), "value": value}


def _parsed_part_matches(part, expected):
    """Keep ordinary replay exact. Only quarantined parses may differ across pandas versions."""
    if canonical(part) == canonical(expected):
        return True
    dtypes, rows, index = (part.get(key) for key in ("ordered_dtypes", "typed_rows", "index_values"))
    height, width = expected["shape"]
    if (type(dtypes) is not list or len(dtypes) != width or type(index) is not list or len(index) != height
            or type(rows) is not list or len(rows) != height
            or any(type(row) is not list or len(row) != width for row in rows)
            or not _equivalent_csv_index(index, expected)):
        return False

    def portable(data):
        # Canonical comparison still binds every other field and the exact
        # values, including signed zero and the distinction between 1 and 1.0.
        types = ["object" if t in ("str", "string") else t for t in data["ordered_dtypes"]]
        cells = [[_portable_csv_scalar(item) for item in row] for row in data["typed_rows"]]
        return canonical(dict(data, ordered_dtypes=types, typed_rows=cells, index_values=expected["index_values"]))

    return portable(part) == portable(expected)


def _quarantined_csv_bytes(part, schema):
    text = part["raw_csv_utf8"]
    if type(text) is str:
        return text.encode("utf-8")
    encoded = part.get("raw_csv_base64")
    require(text is None and type(encoded) is str and part["status"] in ("inspection_failed", "unvisited")
            and "UnsupportedCharsetDefect" in schema["envelope_defects"], "invalid undecodable CSV part")
    literal = base64.b64decode(encoded, validate=True)
    require(base64.b64encode(literal).decode("ascii") == encoded, "noncanonical CSV base64")
    try:
        literal.decode("utf-8")
    except UnicodeDecodeError:
        return literal
    raise ValueError("valid UTF-8 CSV stored as base64")


def _verify_quarantined_parts(parts, schema, received):
    required = {"part_index", "status", "raw_csv_utf8", "raw_csv_byte_length", "raw_csv_sha256", "row_count",
                "parse_error"}
    require(type(parts) is list and all(type(part) is dict and required <= part.keys() for part in parts),
            "missing CSV parts")
    _verify_part_summary(schema, _part_summary(parts))
    failed_seen = False
    errors = bridge_replay._ERROR_CLASSES | {"ParserError", "EmptyDataError"}
    for i, part in enumerate(parts):
        text, status = part["raw_csv_utf8"], part.get("status")
        require(type(part.get("part_index")) is int and part["part_index"] == i
                and (status == "unvisited") == failed_seen, "invalid CSV part order")
        literal = _quarantined_csv_bytes(part, schema)
        require(type(part.get("raw_csv_byte_length")) is int and part["raw_csv_byte_length"] == len(literal)
                and part["raw_csv_sha256"] == sha256(literal).hexdigest(), "changed CSV part bytes")
        if status == "parsed":
            # Reconstruct successful parts independently, including every
            # typed cell and index value. Never repeat a failed parse.
            reader = _SdkCsvReader()
            reader.read_csv(StringIO(text))
            expected = _quarantined_part(reader.parts[0])
            expected["part_index"] = i
            require(_parsed_part_matches(part, expected), "changed parsed CSV part")
            continue
        require(not received, "incomplete CSV response")
        expected = _csv_part(i, text, literal)
        expected.pop("frame")
        if status == "unvisited":
            if text is None:
                require("width_error" not in part, "unexpected CSV width failure")
            elif "width_error" in part:
                require(part["width_error"] in errors, "invalid CSV width failure")
                expected["width_error"] = part["width_error"]
            else:
                expected["csv_surplus_fields"] = _csv_surplus(text)
        else:
            require(status in ("inspection_failed", "parse_failed", "metadata_failed")
                    and part["parse_error"] in errors, "invalid CSV failure")
            failed_seen = True
            expected.update(status=status, parse_error=part["parse_error"])
            if status != "inspection_failed":
                expected["csv_surplus_fields"] = _csv_surplus(text)
        require(canonical(part) == canonical(expected), "changed quarantine CSV part")


def _bound_quarantine(raw, record):
    payload = json.loads(raw, object_pairs_hook=_unique)
    rows = [{"quarantined_response": payload}] if record["response_received"] else []
    require(record["schema"]["quarantined"] is True and canonical(payload) == raw
            and canonical(record["rows"]) == canonical(rows), "unbound quarantine")
    return payload


def _verify_quarantine(raw, record):
    payload = _bound_quarantine(raw, record)
    schema = record["schema"]
    defects = schema["envelope_defects"]
    allowed = {name for name, cls in vars(mime_errors).items()
               if isinstance(cls, type) and issubclass(cls, mime_errors.MessageDefect)}
    allowed.update(("DuplicateContentTypeDefect", "DuplicateHeaderDefect", "IncompleteHttpResponseDefect",
                    "UnsupportedTransferEncodingDefect", "UnsupportedCharsetDefect", "AmbiguousBoundaryDefect"))
    require(type(schema["envelope_complete"]) is bool and type(defects) is list
            and all(type(d) is str and d in allowed for d in defects) and defects == sorted(set(defects))
            and (not schema["envelope_complete"] or not defects), "invalid MIME envelope evidence")
    parts = []
    if schema["sdk_csv_observed"] is True:
        require(type(payload) is dict and "csv_parts" in payload and canonical(payload["schema"]) == canonical(schema),
                "changed part schema")
        parts = payload["csv_parts"]
        _verify_quarantined_parts(parts, schema, record["response_received"])
        require("shape" in schema or not {"typed_rows", "index_values"} & payload.keys(),
                "incomplete quarantine schema")
    else:
        require(schema["sdk_csv_observed"] is False and _complete_envelope(schema), "invalid CSV source")
        _verify_part_summary(schema, _memory_summary(schema))
    if "shape" not in schema:
        return
    frame_fields = {"shape", "columns", "ordered_dtypes", "csv_surplus_fields"}
    required = frame_fields | {"index_type", "index_dtype", "index_name", "index_names", "index_range",
                               "has_duplicate_columns", "dtypes", "unsupported_dtypes", "has_default_range_index"}
    require(required <= schema.keys(), "incomplete quarantine schema")
    if len(parts) == 1 and parts[0]["status"] == "parsed":
        # Both views came from the same writer. Only the independent
        # reparse above may use cross-version pandas equivalences.
        outer = {key: schema[key] for key in frame_fields}
        outer.update(typed_rows=payload["typed_rows"], index_values=payload["index_values"])
        require(canonical(outer) == canonical({key: parts[0][key] for key in outer}),
                "quarantine frame disagrees with parsed CSV part")
    height, width = schema["shape"]
    require(payload["schema"] == schema and len(payload["typed_rows"]) == height
            and len(payload["index_values"]) == height and len(schema["columns"]) == width
            and len(schema["ordered_dtypes"]) == width
            and all(len(row) == width for row in payload["typed_rows"])
            and schema["has_default_range_index"] is _default_index_schema(schema),
            "unbound quarantine schema")
    for values in (payload["index_values"], *payload["typed_rows"]):
        require(all(set(item) == {"__custody_type__", "value"} and type(item["__custody_type__"]) is str
                    for item in values), "untyped quarantine value")
    for field in ("raw_csv", "raw_csv_with_index"):
        key = field + "_sha256"
        if key in schema:
            require(schema[key] == payload[key] == sha256(payload[field + "_utf8"].encode()).hexdigest(),
                    "changed quarantine CSV")


def _verify_single_part(raw, schema, *, reparse=False):
    require(_complete_envelope(schema) and schema["sdk_csv_observed"] is ("sdk_csv_utf8" in schema)
            and schema["shape"] == [228, len(STANDARD_COLUMNS)], "unbound B1 CSV source")
    source = schema["sdk_csv_utf8"].encode() if "sdk_csv_utf8" in schema else raw
    _verify_part_summary(schema, _part_summary([dict(row_count=228, raw_csv_sha256=sha256(source).hexdigest())]))
    if reparse and "sdk_csv_utf8" in schema:
        text = schema["sdk_csv_utf8"]
        frame = pd.read_csv(StringIO(text))
        require(_csv_surplus(text) == 0 and _has_default_range_index(frame)
                and list(frame.shape) == schema["shape"] and list(frame.columns) == schema["columns"]
                and list(map(str, frame.dtypes)) == schema["ordered_dtypes"]
                and frame.to_csv(index=False).encode() == raw, "changed SDK CSV source")
        # Even if conversion was interrupted and no replay rows survived,
        # check the original tokens against the independently parsed frame.
        _verify_source_csv(text, schema, _frame_values(frame), from_frame=True)


def _digital_threshold(first, second):
    return abs(Fraction(first) - Fraction(second) - C * Fraction(STEP)) >= 85


_HEALTH_F = Fraction(Decimal(str(HEALTH)))
_TARGET_F = Fraction(Decimal(str(TARGET)))
_EPS_F = Fraction(1, 10**14)


def _strictly_below_f(value, bound):
    return abs(value) < bound and bound - abs(value) > _EPS_F


def _loss_f(value):
    return min(Fraction(1), abs(1 - value / _TARGET_F))


def _exact_b1_comparison(resets, witnesses):
    difference = sum(h["vis_3"] - s["vis_3"] for h, s in zip(*resets, strict=True))
    if not _strictly_below_f(difference / (len(resets[0]) * _HEALTH_F), Fraction(1, 100)):
        return False
    losses = []
    for h, s in zip(*witnesses, strict=True):
        if not _strictly_below_f((h["vis_3"] - s["vis_3"]) / _HEALTH_F, Fraction(4, 100)):
            return False
        losses.append(_loss_f(h["vis_3"]) - _loss_f(s["vis_3"]))
    for k in (1, 12):
        elapsed = [path[k]["timestamp"] - reset[-1]["timestamp"]
                   for path, reset in zip(witnesses, resets, strict=True)]
        if (abs(elapsed[0] - elapsed[1]) >= Fraction(20, 1000)
                or not _strictly_below_f(sum(losses[:k+1]), Fraction(k + 1, 100))):
            return False
    return True


def _exact_b1_aggregates(rows):
    """Mirror the frozen B1 aggregate predicates using only rational arithmetic."""
    bursts = groups(rows)
    blank = bursts["blank"]
    if len(blank) != 4:
        return False
    for key, limit in (("vis_3", 2), ("ir_3", 5)):
        readings = sorted(r[key] for r in blank)
        if (readings[1] + readings[2]) / 2 > limit:
            return False
    opening = None
    for label, burst in bursts.items():
        if label in ("open", "close") or label.endswith("/return"):
            tail = tuple(sum(r[key] for r in burst[-4:]) / 4 for key in ("vis_3", "vis_1", "ir_1"))
            if len(burst) < 4 or min(tail) <= 0 or abs(tail[0] - _HEALTH_F) > Fraction(5, 100) * _HEALTH_F:
                return False
            if opening is None:
                opening = tail
            if any(abs(x - y) > Fraction(3, 100) * y for x, y in zip(tail, opening, strict=True)):
                return False
    prefixes = [key.removesuffix("challenge/previous") for key in bursts if key.endswith("challenge/previous")]
    for prefix in prefixes:
        resets = [bursts[prefix + kind + "/return"] for kind in ("challenge", "sham")]
        witnesses = [bursts[prefix + kind + "/witness"] for kind in ("challenge", "sham")]
        if not _exact_b1_comparison(resets, witnesses):
            return False
    return len(prefixes) == 6


@_exact_decimal
def _verify_source_csv(text, schema, rows, *, from_frame):
    """Compare decoded measurement tokens with both B1 targets and SDK values."""
    reader = csv.reader(StringIO(text, newline=""), strict=True)
    header = next(reader, None)
    require(header == schema["columns"] and len(header) == len(STANDARD_COLUMNS)
            and set(header) == STANDARD_COLUMNS, "invalid source CSV columns")
    targets = [row for row in frame_map("B1") if row["request"] == 0]
    require(len(targets) == 228, "invalid B1 frame map")
    angles = ("angle_1_digital", "angle_2_digital")
    aggregate_keys = ("timestamp", "vis_3", "vis_1", "ir_1", "ir_3")
    frac_rows, sdk_rows = [], []
    previous = None
    for fields, values, target in zip(reader, rows, targets, strict=True):
        row = ({k: _scalar(k, v) for k, v in zip(header, values, strict=True)} if from_frame else values)
        source = {}
        for key, token in zip(header, fields, strict=True):
            dec = source[key] = Decimal(token)
            expected = row[key]
            require(dec.is_finite() and finite(expected), "nonfinite source CSV value")
            dtype = schema["dtypes"][key]
            if key in DISCRETE_INT_COLUMNS or type(target.get(key)) is int:
                require(type(expected) is int and dec == dec.to_integral_value()
                        and dec == expected == target.get(key, expected), "invalid source CSV integer")
            elif type(expected) is int:
                require(dec == expected, "source CSV integer disagrees with SDK")
            else:
                value = float(np.dtype(dtype).type(token)) if dtype in ("float16", "float32") else float(dec)
                require(value == expected and (expected != 0. or dec.is_signed() == (math.copysign(1., expected) < 0)),
                        "source CSV disagrees with SDK value or zero sign")
        for key in ("pol_1", "pol_2"):
            # Comparing with the fixed grid endpoints avoids rounding the
            # source itself under the Decimal context's subtraction precision.
            center = Decimal(str(target[key]))
            require(center - ECHO_TOLERANCE <= source[key] <= center + ECHO_TOLERANCE, "source CSV motor echo")
        # Reject underflow before expanding a potentially huge negative exponent.
        for key in (*angles, *aggregate_keys):
            require(row[key] != 0 or source[key].is_zero(), "source CSV underflow")
        exact_angle = _digital_threshold(*(source[k] for k in angles))
        require(exact_angle == _digital_threshold(*(Decimal(str(row[k])) for k in angles)),
                "changed source CSV angle threshold")
        require(previous is None or source["timestamp"] > previous, "unordered source CSV timestamp")
        previous = source["timestamp"]
        for key, floor in FLOORS.items():
            require(0 <= source[key] < Decimal("0.95") * 65535
                    and (source[key] <= floor) == (row[key] <= floor), "invalid source CSV ADC reading")
            # The frozen floor exception can round a sub-threshold angle up to 85.
            if target["blue"] and source[key] <= floor and not exact_angle:
                with localcontext(_BRIDGE_CONTEXT):
                    require(not crossed(row), "changed source CSV angle threshold")
        exact = {"label": target["label"]}
        for key in aggregate_keys:
            exact[key] = Fraction(source[key]) if source[key] else Fraction(0)
        frac_rows.append(exact)
        if from_frame:
            row.update({key: target[key] for key in ROW_METADATA})
        sdk_rows.append(row)
    # Frozen replay always gates qualification. If the exact screen fails,
    # quarantine a rounded pass but preserve genuine failed measurements.
    if not _exact_b1_aggregates(frac_rows):
        try:
            with localcontext(_BRIDGE_CONTEXT):
                sdk_passed = score_b1(sdk_rows)["passed"]
        except ValueError:
            return  # Frozen request validation already rejects these observations.
        require(not sdk_passed, "changed source CSV qualification")


def _lossless_frame(raw, frame, schema):
    """Check SDK serialization against source cells before choosing the file format."""
    try:
        if "sdk_csv_utf8" in schema:
            require(_csv_surplus(schema["sdk_csv_utf8"]) == 0, "invalid SDK CSV width")
        _verify_numeric_csv(raw, dict(schema=schema), frame=frame)
    except OSError:
        raise
    except Exception:
        return False
    return True


@_exact_decimal
def _verify_numeric_csv(raw, record, *, frame=None):
    """Bind the passing rows to the SDK reserialization without pandas type inference."""
    reader = csv.reader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    header = next(reader, None)
    schema = record["schema"]
    require(_complete_envelope(schema) and type(schema["csv_part_count"]) is int and schema["csv_part_count"] == 1
            and header == schema["columns"] and len(header) == len(STANDARD_COLUMNS)
            and set(header) == STANDARD_COLUMNS and schema["has_duplicate_columns"] is False
            and schema["shape"] == [228, len(header)] and (frame is not None or len(record["rows"]) == 228)
            and schema["has_default_range_index"] is True and _default_index_schema(schema)
            and schema["ordered_dtypes"] == [schema["dtypes"][key] for key in header]
            and not schema["unsupported_dtypes"]
            and set(schema["ordered_dtypes"]) <= _SUPPORTED_STD_DTYPES | {"object"}, "changed SDK schema")
    rows = record["rows"] if frame is None else _frame_values(frame)
    for fields, row in zip(reader, rows, strict=True):
        for i, (key, text) in enumerate(zip(header, fields, strict=True)):
            dtype = schema["dtypes"][key]
            expected = row[key] if frame is None else _scalar(key, row[i])
            require(finite(expected), "non-numeric SDK value")
            if dtype in ("float16", "float32"):
                # Only these column dtypes justify a short, lower-precision spelling.
                value = float(np.dtype(dtype).type(text))
                matches = value == expected
            else:
                matches = Decimal(text) == Decimal(str(expected))
            require(matches, "SDK bytes disagree with replay rows")
            if type(expected) is float and expected == 0.:
                require(Decimal(text).is_signed() == (math.copysign(1., expected) < 0),
                        "SDK bytes disagree with replay zero sign")
    _verify_single_part(raw, schema)
    if "sdk_csv_utf8" in schema:
        rows = record["rows"] if frame is None else _frame_values(frame)
        _verify_source_csv(schema["sdk_csv_utf8"], schema, rows, from_frame=frame is not None)


def _csv_roundtrip_verified(raw, record):
    if record["raw_filename"] != _CSV:
        return False
    # The candidate already passed the source check before sync. Any new
    # verification failure must be recorded by _capture or reject readback.
    _verify_numeric_csv(raw, record)
    return True


def _transition_pair(fd):
    names = ("transition-0.json", "transition-1.json", "transition-1.committed")
    require({k for k in os.listdir(fd) if k.startswith("transition-")} == set(names), "unexpected B1 transitions")
    first, last, marker = (_read_at(fd, name) for name in names)
    state = json.loads(last, object_pairs_hook=_unique)["state"]
    require(marker == _acknowledgment(last, state["receipt_sha256"]), "unacknowledged B1 transition")
    return first, last, marker


def verify_b1_sealed_bundle(output_dir, campaign_dir, *, expected_code_hashes=None, knots_loader=None):
    """Rebuild both transitions, the decision and the transaction delta solely from disk."""
    output, root = Path(output_dir).absolute(), Path(campaign_dir).absolute()
    require(output.parent == root and _safe_segment(output.name), "wrong B1 campaign")
    with _directory(root) as campaign, _directory(output) as fd:
        first, last, marker = _transition_pair(campaign)
        grant = json.loads(_read_at(fd, _GRANT), object_pairs_hook=_unique)
        state = json.loads(first, object_pairs_hook=_unique)["state"]
        when, authority = state["intent_utc"], Path(state["authority_root"])
        require(state["campaign_root"] == grant["campaign_dir"] == str(root.resolve(strict=True))
                and os.path.samestat(root.stat(), os.fstat(campaign))
                and os.path.samestat(os.stat(output.name, dir_fd=campaign, follow_symlinks=False), os.fstat(fd)),
                "unbound B1 campaign")
        if state["authority_root"] != state["campaign_root"]:
            with _directory(authority) as anchor:
                require(str(authority.resolve(strict=True)) == state["authority_root"]
                        and not os.path.sameopenfile(anchor, campaign)
                        and _transition_pair(anchor) == (first, last, marker), "split B1 authority")
        validate_b1_grant(grant, now_utc=when, expected_code_hashes=expected_code_hashes)
        require(grant["output_dir"] == output.name and canonical(grant) == _read_at(fd, _GRANT), "unbound grant")
        record = json.loads(_read_at(fd, _PRIVATE), object_pairs_hook=_unique)
        require(_consistent_clock(record), "invalid B1 clock")
        intent = _intent(grant, _transactions(record["preflight_transactions"]), when, str(authority))
        require(first == canonical(_transition(_GENESIS, intent)), "changed B1 intent")
        raw_name = record["raw_filename"]
        manifest = _manifest(fd, record, intent)
        require(set(os.listdir(fd)) == set(manifest["sha256"]) | {_MANIFEST}
                and _read_at(fd, _MANIFEST) == canonical(manifest)
                and record["raw_sdk_sha256"] == manifest["sha256"][raw_name], "changed B1 custody")
        raw = _verify_raw_seal(fd, record)
        events = [json.loads(line, object_pairs_hook=_unique) for line in _read_at(fd, "events.jsonl").splitlines()]
        _, wire = _plan()
        knots = load_knots(_CALIBRATION) if knots_loader is None else knots_loader()
        replayed = (_failed_replay(record) if _processing_stopped(record)
                    else _replay(record, record["rows"], knots))
        verified = not record["capture_interrupted"] and _csv_roundtrip_verified(raw, record)
        require(record["csv_roundtrip_verified"] is verified, "changed B1 CSV verification")
        billing = _billing(record)
        require(events[0]["when"] == when and events[-1]["reconciled"] is billing["matched"]
                and events[-1]["frozen"] is True, "invalid B1 event chronology or reconciliation")
        screen, public = _reports(replayed, billing, record)
        _verify_trace(record, events, grant, wire, passed=public["passed"])
        for filename, value in ((_SCREEN, screen), (_BILLING, billing), (_PUBLIC, public)):
            require(_read_at(fd, filename) == canonical(value), "B1 result does not reproduce")
        final = _final_state(intent, record, screen, public, billing, manifest)
        require(last == canonical(_transition(intent, final)),
                "changed B1 reconciliation")
        return public


def execute_b1_live(grant_path, *, campaign_dir=DEFAULT_CAMPAIGN_DIR, adapter_factory=None,
                    offline_preflight_fn=None, knots_loader=None, check_code_hashes=True):
    """Refuse before provider access or consume one slot and return the verified public result."""
    live = adapter_factory is None or adapter_factory is LiveB1ChamberAdapter
    require(not live or
            (offline_preflight_fn is None and knots_loader is None and check_code_hashes is True),
            "live execution requires full offline checks")
    grant = read_b1_grant(grant_path, check_code_hashes=check_code_hashes)
    (offline_preflight_fn or verify_b1_offline_preflight)(grant)
    knots = load_knots(_CALIBRATION) if knots_loader is None else knots_loader()
    steps, wire = _plan()
    with ExitStack() as locks:
        journal = B1AuthorityJournal(campaign_dir)
        # A CLI override relocates custody but cannot mint a second live slot.
        # Mock adapters use only their own temporary campaign.
        anchor = None
        if live and journal.root != DEFAULT_CAMPAIGN_DIR:
            anchor = locks.enter_context(B1AuthorityJournal(DEFAULT_CAMPAIGN_DIR).locked())
            anchor.check_unused()
        journal = locks.enter_context(journal.locked(anchor=anchor))
        if journal is anchor:
            anchor = None
        journal.check_unused(grant["output_dir"])
        require(str(journal.root) == grant["campaign_dir"], "unapproved B1 campaign directory")
        require(_utc(grant["expires_utc"]) > datetime.now(UTC), "expired before provider access")
        login_start = time.monotonic() if live else 0.
        require(finite(login_start), "invalid login clock")
        adapter = LiveB1ChamberAdapter() if adapter_factory is None else adapter_factory()
        login_end = time.monotonic() if live else 0.
        now = adapter.clock()
        if not live:
            login_start = login_end = now
        require(all(map(finite, (login_start, login_end, now))) and login_start <= login_end <= now,
                "invalid login clock")
        record = dict(t_start=login_start, login_start=login_start, login_end=login_end, first_adapter_clock=now,
                      last_clock=now, clock_errors=[], local_errors={}, deferred_interrupt=False,
                      cross_host_skew_s=grant["cross_host_skew_s"])
        prior, inspection = _preflight(adapter)
        record.update(preflight_transactions=prior, start_positions_evidence=_position_evidence(grant, inspection))
        checked = _sample(adapter, record, "preflight")
        require(not record["clock_errors"], "invalid preflight clock")
        when = _utc(adapter.utc_now())
        record.update(t_preflight=checked, preflight_utc=when.isoformat())
        validate_b1_grant(grant, now_utc=when,
                          expected_code_hashes=None if check_code_hashes else grant["live_b1_code_sha256"])
        extra = max(0., checked - login_start - PREOPEN)
        boundary("B1", 0, elapsed=0., deadline_remaining=90. - extra,
                 host_bound=grant["host_allowance_s"], boot_complete=False)
        cancel = dict(interrupted=False, sealed=False)
        with journal.output(grant["output_dir"]) as fd, _defer_sigint(cancel):
            _write_at(fd, "events.jsonl", b"")
            _log(fd, "intent", grant_sha256=grant["grant_sha256"], when=when.isoformat(),
                 t_preflight=checked, inspection=inspection)
            _write_at(fd, _GRANT, canonical(grant))
            authority = str((anchor or journal).root)
            if anchor is not None:
                anchor.begin_b1(grant, prior, when.isoformat(), authority)
            intent = journal.begin_b1(grant, prior, when.isoformat(), authority)
            try:
                record, response = _run_session(adapter, grant, prior, fd, record, steps, wire, cancel)
                _recover_opening(adapter, record, prior)
                rows = _capture(adapter, fd, record, response, steps)
                replayed = None
                if not cancel["interrupted"] and not _processing_stopped(record):
                    try:
                        replayed = _replay(record, rows, knots)
                    except (Exception, KeyboardInterrupt) as exc:
                        record["replay_interrupted"] = True
                        _local_failure(record, "replay", exc)
            finally:
                _postflight(adapter, record)
            final = _seal(fd, intent, record, replayed, cancel)
            if anchor is not None:
                anchor.finish(intent, final)
            try:
                journal.finish(intent, final)
            except BaseException:
                if anchor is not None:
                    anchor._withdraw_marker()
                raise
        return verify_b1_sealed_bundle(journal.root / grant["output_dir"], journal.root, knots_loader=knots_loader,
                                       expected_code_hashes=None if check_code_hashes else grant["live_b1_code_sha256"])
