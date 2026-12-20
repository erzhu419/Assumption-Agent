"""Single-use B1 transport. Only the explicit execution path constructs a live adapter."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, ExitStack
import csv
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
import fcntl
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import threading
import time
from typing import Protocol
import warnings

import numpy as np
import pandas as pd

from . import bridge_replay
from .bridge_b255 import (
    HOLDS, LEDS, PROTOCOL, ROW_METADATA, STANDARD_COLUMNS, UPSTREAM,
    canonical, digest, finite, frame_map, plans, require,
)
from .bridge_eval import load_knots
from .bridge_ledger import _utc, bind_executable_commit, build_ledger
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
EXPECTED_INITIAL_WALLET, B1_GROSS_CAP, MIN_WALLET_AFTER = 484, 90, 394
B1_REQUEST_HARD_CAP_S, B1_CLEANUP_RESERVE_S, B1_PREOPEN_S = 54., CLEANUP, PREOPEN
DEFAULT_CAMPAIGN_DIR = PILOT_DIR / "bridge_b255_live_b1"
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
_VARIABLE = {"operator_authorization_ref", "live_b1_code_sha256", "host_allowance_s", "output_dir",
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
                            host_allowance_s=1.0, provider_limits_evidence=""):
    """Return an inactive template. No login, file creation or authority."""
    template = dict(_FIXED, authorized=False, provider_limits_confirmed=False,
                    provider_limits_evidence=provider_limits_evidence, output_dir=output_dir,
                    live_b1_code_sha256=compute_live_b1_code_hashes(), host_allowance_s=host_allowance_s,
                    operator_authorization_ref=operator_authorization_ref, expires_utc=expires_utc)
    return dict(template, grant_sha256=digest(template))


def _clean_text(text, limit):
    # isprintable also excludes Unicode format controls and line separators.
    return type(text) is str and 1 <= len(text) <= limit and text == text.strip() and text.isprintable()


def _admission_evidence(text):
    # A scope check on a human attestation. Its authenticity requires independent review.
    return (_clean_text(text, 1024) and all(re.search(pattern, text, re.I) for pattern in (
        r"\b162\s*(?:ops|operations)\b", r"\b38\s*MSR\b", r"\b228\s*rows\b",
        r"(?:up to|max(?:imum)?(?: of)?|<=|≤)\s*13\b",
        r"\b(?:one|1|single)\s+request\b",
    )) and not re.search(
        r"\b(?:not|no|unconfirmed|unknown|pending|denied|refused|unverified|cannot|can['’]t|won['’]t|"
        r"declined|rejected|unsupported|insufficient|exceeds|blocked|unable|failed|fail|hold|without)\b",
        text, re.I))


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


def verify_b1_offline_preflight(grant):
    validate_b1_grant(grant)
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


def _identifier(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value) is not None


def _transactions(rows):
    """Project at the trust boundary. Never keep provider notes, names or account fields."""
    require(type(rows) is list and all(type(r) is dict for r in rows), "invalid transaction history")
    projected = []
    for row in rows:
        item = {k: row[k] for k in ("kind", "amount", "balance_after", "session_id", "transaction_id") if k in row}
        require(_identifier(item.get("kind")) and type(item.get("amount")) is int
                and ("balance_after" not in item or type(item["balance_after"]) is int)
                and (item.get("session_id") is None or _identifier(item["session_id"]))
                and ("transaction_id" not in item or type(item["transaction_id"]) is int
                     or _identifier(item["transaction_id"])), "invalid transaction fields")
        projected.append(item)
    return projected


def _transaction_ids(rows):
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


def reconcile_b1_transactions(preflight_transactions, transactions, *, wallet_after, session_id=None,
                              opening_refused=False, active_sessions=None, opening_uncertain=False,
                              active_experiments=None):
    """Financial reconciliation never releases the slot, even for a full refund."""
    before, cap = EXPECTED_INITIAL_WALLET, B1_GROSS_CAP
    after = wallet_after if type(wallet_after) is int else None
    audit = dict(**_HOLDS, matched=False, wallet_before=before, wallet_after=after,
                 session_id=session_id if _identifier(session_id) else None,
                 charge=None, refund=None, net_debit=None, transactions=[],
                 opening_refused=opening_refused is True, opening_uncertain=opening_uncertain is True)
    try:
        prior, current = _transactions(preflight_transactions), _transactions(transactions)
        fresh = _fresh(prior, current)
    except ValueError:
        return audit
    audit["transactions"] = fresh
    if (type(opening_refused) is not bool or type(opening_uncertain) is not bool
            or (active_sessions is not None and (type(active_sessions) is not list or active_sessions))
            or (active_experiments is not None and (type(active_experiments) is not list or active_experiments))
            or after is None or not MIN_WALLET_AFTER <= after <= before):
        return audit
    if opening_refused:
        if not opening_uncertain and session_id is None and not fresh and after == before:
            audit.update(matched=True, charge=0, refund=0, net_debit=0)
        return audit
    if opening_uncertain and session_id is None and fresh:
        session_id = fresh[0].get("session_id")
    if not _new_session_id(session_id, prior) or any(row.get("session_id") != session_id for row in fresh):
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
        audit.update(matched=True, opening_uncertain=False, session_id=session_id,
                     charge=cap, refund=refund, net_debit=debit)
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
    def stop_session(self, session_id: str) -> dict: ...
    def submit_batch(self, batch) -> object: ...


def _check_device(info):
    expected = dict(_DEVICE, mode=CHAMBER_MODE, chamber_state="ready", idle=True)
    require(type(info) is dict and all(type(info.get(k)) is type(v) and info[k] == v for k, v in expected.items())
            and info.get("codebase_version") in (None, CODEBASE_VERSION), "B1 chamber not ready or changed")
    return dict(expected, codebase_version=info.get("codebase_version"))


class _LiveSession:
    """Keep the underlying SDK session and its unbounded stop out of the runner."""

    def __init__(self, adapter, session):
        self._adapter, self._session = adapter, session

    def __getattr__(self, key):
        if key in (*_DEVICE, "session_id", "codebase_version", "deadline_remaining_s", "expires_at", "expires_on"):
            return getattr(self._session, key)
        raise AttributeError(key)

    def new_batch(self):
        return self._session.new_batch()

    def stop(self):
        self._adapter.call(self._session.stop, cleanup=True)


class _ProviderFailure(Exception):
    """Drop SDK text at the adapter boundary while retaining the R56 fields."""

    def __init__(self, exc):
        from .remote_pilot import _transport_diagnostic

        fields = _transport_diagnostic(exc, 0.)
        super().__init__(fields["error_class"])
        self.fields = {key: fields[key] for key in ("error_class", "http_status", "private")}


class LiveB1ChamberAdapter:
    deadline_ts = cleanup_ts = math.inf

    def clock(self):
        now = time.monotonic()
        require(finite(now) and now >= getattr(self, "_last_clock", now), "invalid B1 clock")
        self._last_clock = now
        return now

    @staticmethod
    def utc_now():
        return datetime.now(UTC)

    def __init__(self):
        from causalchamber import lab

        self._opened = self._submitted = self._cleanup_attempted = False
        env = os.getenv("CAUSALCHAMBER_USER") or os.getenv("CAUSALCHAMBER_PASSWORD")
        path = None if env else str(Path("~/.config/causalchamber/credentials.ini").expanduser())
        try:
            self._lab = self.call(lab.login, credentials_file=path, verbose=False)
        except Exception as exc:
            if isinstance(exc, _ProviderFailure) and exc.fields["error_class"] == "KeyboardInterrupt":
                raise KeyboardInterrupt from None
            raise RuntimeError("B1 login failed") from None

    def call(self, operation, *args, cleanup=False, **kwargs):
        """One POSIX watchdog around the entire SDK operation, including streamed reads."""
        if threading.current_thread() is not threading.main_thread() or any(signal.getitimer(signal.ITIMER_REAL)):
            raise RuntimeError("B1 requires the main thread and an unused ITIMER_REAL")
        remaining = (self.cleanup_ts if cleanup else self.deadline_ts) - self.clock()
        if cleanup:
            remaining = min(CLEANUP, remaining) if remaining > 0 else 1.
        if not remaining > 0:
            raise TimeoutError("B1 deadline reached")

        def expired(*_):
            raise TimeoutError("B1 SDK watchdog")

        with warnings.catch_warnings():
            warnings.filterwarnings("error", module=r"causalchamber\.lab\.lab")
            previous = signal.signal(signal.SIGALRM, expired)
            try:
                try:
                    signal.setitimer(signal.ITIMER_REAL, min(B1_REQUEST_HARD_CAP_S, remaining))
                    return operation(*args, **kwargs)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, previous)
            except BaseException as exc:
                failure = _ProviderFailure(exc)
        raise failure

    def account_snapshot(self):
        account = self.call(self._lab.get_account)
        sessions, experiments = account.get("sessions"), account.get("experiments")
        require(type(sessions) is list and type(experiments) is list, "invalid provider activity")
        return dict(wallet_credits=account["wallet"]["credits"],
                    active_sessions=[dict(session_id=s["session_id"], chamber_id=s["chamber_id"],
                                          **({"chamber_config": s["chamber_config"]} if "chamber_config" in s else {}))
                                     for s in sessions],
                    active_experiments=[dict(experiment_id=e.get("experiment_id"), chamber_id=e.get("chamber_id"),
                                             status=e.get("status")) for e in experiments])

    def transactions(self):
        return _transactions(self.call(self._lab.get_transactions, verbose=False, fetch_max=20))

    def inspect_chamber(self, chamber_id, config):
        require((chamber_id, config) == (CHAMBER_ID, CONFIG), "not the B1 chamber")
        info = self.call(self._lab.get_chamber, chamber_id, verbose=False)
        require(any(c["chamber_config"] == CONFIG and str(c["config_version"]) == CONFIG_VERSION
                    for c in info["configs"]), "missing B1 configuration")
        return _check_device(dict(chamber_id=info["chamber_id"], config=CONFIG, config_version=CONFIG_VERSION,
                                  model=info["chamber_model"], mode=info["mode"], chamber_state=info["chamber_state"],
                                  idle=info["session"] is None, codebase_version=info.get("codebase_version")))

    def open_session(self, chamber_id, config, duration):
        require(type(duration) is int and (chamber_id, config, duration) == (CHAMBER_ID, CONFIG, B1_GROSS_CAP),
                "only the exact B1 booking is permitted")
        require(not self._opened and math.isfinite(self.deadline_ts), "missing or consumed B1 window")
        self._opened = True
        session = self.call(self._lab.new_session, chamber_id, config, duration, verbose=False)
        return _LiveSession(self, session)

    def stop_session(self, session_id):
        require(self._opened and not self._cleanup_attempted and _identifier(session_id) and session_id != SESSION_ID,
                "invalid B1 cleanup")
        self._cleanup_attempted = True
        self.call(self._lab.stop_session, session_id, verbose=False, cleanup=True)
        return dict(session_id=session_id)

    def submit_batch(self, batch):
        require(self._opened and not self._submitted and digest(batch.instructions) == B1_SINGLE_WIRE_SHA256,
                "not the single B1 request")
        self._submitted = True
        return self.call(batch.submit)


DISCRETE_INT_COLUMNS = frozenset({
    "counter", "intervention", "red", "green", "blue", *UPSTREAM,
    "diode_ir_3", "t_ir_3", "diode_vis_3", "t_vis_3", *LEDS,
})
_CSV = "raw_sdk_response.csv"
_QUARANTINE = "raw_sdk_response_quarantine.json"


def _scalar(column, value):
    if type(value) is int or isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        return int(value)
    if type(value) is float or isinstance(value, np.floating):
        if np.isfinite(value):
            number = float(value)
            if column in DISCRETE_INT_COLUMNS and number.is_integer() and value == int(number):
                return int(number)
            return number
    return value


def _convert(frame, columns, duplicate):
    expected = frame_map("B1")
    # Column arrays retain object values and NumPy scalar types. Iterating a
    # common-dtype matrix could silently turn invalid booleans into numbers.
    arrays = [frame.iloc[:, i].array for i in range(len(columns))]
    values = zip(*arrays, strict=True) if arrays else (() for _ in frame.index)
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


def seal_and_convert_b1_response(response, *, seal=None):
    """Capture SDK bytes first. The runner supplies a synchronous durable writer."""
    multipart = isinstance(response, tuple) and len(response) == 2 and isinstance(response[0], pd.DataFrame)
    if multipart:
        response, images = response
    if isinstance(response, pd.DataFrame):
        columns = list(response.columns)
        try:
            with np.errstate(invalid="ignore"):
                raw = response.to_csv(index=False).encode("utf-8")
        except Exception:
            raw = None
        if raw is not None and not multipart and seal is not None:
            seal(_CSV, raw)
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
        schema = dict(shape=list(frame.shape), columns=columns, has_duplicate_columns=duplicate,
                      dtypes=dict(zip(names, dtypes, strict=True)), ordered_dtypes=dtypes)
        if raw is not None:
            schema["raw_csv_sha256"] = sha256(raw).hexdigest()
            if not multipart:
                rows = _convert(frame, columns, duplicate or frame is not response)
                return dict(raw_bytes=raw, raw_filename=_CSV, schema=schema, rows=rows)
            # The standard configuration cannot return images. Preserve the
            # full measurement CSV without treating the tuple as valid rows.
            response = dict(schema=schema, raw_csv_utf8=raw.decode("utf-8"))
        else:
            response = dict(schema=schema, rows=_convert(frame, columns, True))
        if multipart:
            if isinstance(images, list):
                response["image_count"] = len(images)
                response["images"] = [dict(shape=list(image.shape), dtype=str(image.dtype))
                                      if isinstance(image, np.ndarray) else image for image in images]
            else:
                response["images"] = images
    payload = bridge_replay._snapshot(response)
    raw = canonical(payload)
    if seal is not None:
        seal(_QUARANTINE, raw)
    return dict(raw_bytes=raw, raw_filename=_QUARANTINE, schema=dict(quarantined=True),
                rows=[{"quarantined_response": payload}])


_GENESIS = dict(**_HOLDS, block="B1", gross_reserved=0, attempts=0, retries=0, purchases=0,
                inactive_bridge_ledger_sha256=INACTIVE_BRIDGE_LEDGER_SHA256)
_BINDINGS = ("grant_sha256", "reviewed_offline_commit", "reviewed_offline_manifest_sha256",
             "inactive_bridge_ledger_sha256", "executable_bundle_sha256", "live_b1_code_sha256",
             "plan_sha256", "wire_list_sha256", "single_request_wire_sha256", "frame_map_sha256", "output_dir")


def _intent(grant, prior, when):
    fields = {key: grant[key] for key in _BINDINGS}
    return dict(_GENESIS, **fields, intent_utc=when, wallet_before=EXPECTED_INITIAL_WALLET,
                gross_reserved=B1_GROSS_CAP, attempts=1, frozen=True, reconciled=False, passed=False,
                conditioning_screen_passed=False, preflight_transaction_ids=_transaction_ids(prior),
                preflight_transaction_count=len(prior), preflight_transaction_sha256=digest(prior))


def _transition(previous, state):
    return dict(predecessor=digest(previous), state=state, sha256=digest(state))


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

    def begin_b1(self, grant, prior, when):
        self.check_unused()
        intent = _intent(grant, prior, when)
        _write_at(self._fd, "transition-0.json", canonical(_transition(_GENESIS, intent)))
        return intent

    def finish(self, intent, final):
        require(self._fd is not None and final["frozen"] is True and final["attempts"] == 1
                and _read_at(self._fd, "transition-0.json") == canonical(_transition(_GENESIS, intent)),
                "missing or changed B1 intent")
        _write_at(self._fd, "transition-1.json", canonical(_transition(intent, final)))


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


def _provider_deadline(session, adapter, opened):
    remaining = getattr(session, "deadline_remaining_s", None)
    if callable(remaining):
        remaining = remaining()
    deadlines = [math.inf]
    if remaining is not None:
        require(finite(remaining) and remaining > 0, "invalid provider deadline")
        deadlines.append(opened + remaining)
    for field in ("expires_at", "expires_on"):
        expires = getattr(session, field, None)
        if expires is None:
            continue
        if field == "expires_at" and isinstance(expires, (str, datetime)):
            instant = _utc(expires)
        else:
            require(finite(expires) and expires > 0, "invalid provider deadline")
            instant = datetime.fromtimestamp(expires, UTC)
        deadlines.append(opened + (instant - _utc(adapter.utc_now())).total_seconds())
    return min(deadlines)


def _admit_dispatch(timing, allowance, spent):
    model = STRESS.observe(boot=timing["boot_s"])
    elapsed = timing["preopen_s"] + model.boot + spent
    return boundary("B1", 0, elapsed=elapsed, deadline_remaining=timing["deadline_s"] - elapsed,
                    host_bound=allowance, host_spent=spent, observed=model, boot_complete=True)


def _event(exc, phase, elapsed):
    event = asdict(bridge_replay.interruption_event(
        "B1", exc, request=0 if phase == "request" else None, phase=phase, elapsed_s=elapsed))
    if isinstance(exc, _ProviderFailure):
        event["diagnostic"].update(exc.fields)
    return event


def _sample(adapter, record, phase, *, strict=False):
    """Keep cleanup and sealing possible after a bad read. A flagged trace can never pass."""
    previous = record["last_clock"]
    try:
        now = adapter.clock()
        require(finite(now) and now >= previous and (not strict or now > previous)
                and finite(now - record["t_start"]), "invalid B1 clock")
    except Exception:
        record["clock_errors"].append(phase)
        return previous
    record["last_clock"] = now
    return now


def _close(adapter, stop, record):
    start = record["t_close_start"] = _sample(adapter, record, "close_start")
    error = None
    try:
        stop()
    except BaseException as exc:
        error = exc
    end = record["t_close_end"] = _sample(adapter, record, "close_end")
    gap = start - record["t_recv"] if record["t_recv"] is not None else 0.
    record.update(actual_close_s=end - start, actual_post_recv_gap_s=gap, total_session_s=end - record["t0"])
    record["timing"]["close_s"] = max(CLEANUP, gap + record["actual_close_s"])
    if record["breach"] is None and end > adapter.cleanup_ts:
        record["breach"] = "cleanup_deadline"
    if error is not None:
        failure = _event(error, "close", record["actual_close_s"])
        if failure["diagnostic"]["http_status"] != 409:
            record["close_interruption"] = failure
            if record["interruption"] is None:
                record["interruption"] = failure


def _run_session(adapter: B1TransportAdapter, grant, prior, fd, record, steps, wire):
    """There is exactly one call site for opening, dispatch and normal release."""
    t0 = _sample(adapter, record, "before_open")
    preopen = t0 - record["t_start"]
    timing = dict(synthetic=False, preopen_s=max(PREOPEN, preopen), boot_s=0., close_s=CLEANUP,
                  deadline_s=90., positions_verified=True, fresh=True, ambiguous=False, requests=[])
    record.update(timing=timing, t0=t0, t_open=None, t_send=None, t_recv=None, actual_preopen_s=preopen,
                  t_close_start=None, t_close_end=None, actual_post_recv_gap_s=0., total_session_s=None,
                  actual_close_s=0., session_id=None, response_received=False, interruption=None,
                  close_interruption=None, breach=None, opening_refused=False, opening_uncertain=False)
    session = response = None
    phase, phase_start, step = "open", t0, "before_open"
    adapter.deadline_ts, adapter.cleanup_ts = t0 + 90. - CLEANUP, t0 + 90.
    try:
        # The intent fsync is itself part of the measured pre-opening cost.
        require(not record["clock_errors"] and finite(preopen) and preopen >= 0, "invalid preopening clock")
        boundary("B1", 0, elapsed=0., deadline_remaining=90. - (timing["preopen_s"] - PREOPEN),
                 host_bound=grant["host_allowance_s"], boot_complete=False)
        require(_utc(grant["expires_utc"]) > _utc(adapter.utc_now()), "expired before booking")
        step = "opening"
        session = adapter.open_session(CHAMBER_ID, CONFIG, B1_GROSS_CAP)
        require(session is not None, "missing session handle")
        opened = record["t_open"] = _sample(adapter, record, "open")
        timing["boot_s"] = opened - t0
        step = "session_identity"
        identity = session.session_id
        if _identifier(identity):
            record["session_id"] = identity
        require(not record["clock_errors"], "invalid opening clock")
        require(_new_session_id(identity, prior), "unexpected B1 session")
        metadata = dict(_DEVICE, codebase_version=CODEBASE_VERSION)
        require(all(getattr(session, key) == value for key, value in metadata.items()), "changed B1 session")
        record["session"] = metadata
        step = "admission"
        timing["deadline_s"] = 0.
        deadline = _provider_deadline(session, adapter, opened)
        # Replay uses a charged clock, including preopen and the boot floor.
        # Map the provider's remaining time onto that same clock exactly once.
        charged = timing["preopen_s"] + max(STRESS.boot, timing["boot_s"])
        adapter.cleanup_ts = min(adapter.cleanup_ts, deadline, opened + (B1_GROSS_CAP - charged))
        adapter.deadline_ts = adapter.cleanup_ts - CLEANUP
        record.update(cleanup_ts=adapter.cleanup_ts, deadline_ts=adapter.deadline_ts)
        if adapter.cleanup_ts > opened:
            timing["deadline_s"] = min(B1_GROSS_CAP, charged + (adapter.cleanup_ts - opened))
        admission = _admit_dispatch(timing, grant["host_allowance_s"], 0.)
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
        _log(fd, "dispatch", session_id=identity, instructions=wire, request=0, admission=admission,
             plan_digest=B1_SINGLE_WIRE_SHA256, retries=0, timestamp=_sample(adapter, record, "dispatch"))
        require(_utc(grant["expires_utc"]) > _utc(adapter.utc_now()), "expired before dispatch")
        _admit_dispatch(timing, grant["host_allowance_s"], _sample(adapter, record, "admission") - opened)
        sent = _sample(adapter, record, "send")
        # The frozen replay's measured host limit still applies if admission
        # reserved a larger host allowance.
        require(not record["clock_errors"] and 0 <= sent - opened <= host_allowance("B1") and sent < adapter.deadline_ts,
                "late B1 dispatch")
        record["t_send"] = sent
        phase, phase_start, step = "request", sent, "request"
        response = adapter.submit_batch(batch)
        record["t_recv"] = _sample(adapter, record, "receive", strict=True)
        record["response_received"] = True
        if record["t_recv"] > adapter.deadline_ts:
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
    started = record["t_capture_start"] = _sample(adapter, record, "capture_start")
    payload = seal_and_convert_b1_response(response, seal=lambda name, raw: _write_at(fd, name, raw))
    record.update(raw_filename=payload["raw_filename"], raw_sdk_sha256=sha256(payload["raw_bytes"]).hexdigest(),
                  schema=bridge_replay._snapshot(payload["schema"]))
    _log(fd, "raw_sealed", raw_sdk_sha256=record["raw_sdk_sha256"], schema=record["schema"])
    rows = payload["rows"] if record["response_received"] else []
    record["rows"] = bridge_replay._snapshot(rows)
    record["csv_roundtrip_verified"] = _csv_roundtrip_verified(payload["raw_bytes"], record)
    end = record["t_capture_end"] = _sample(adapter, record, "capture_end")
    if record["response_received"]:
        release = record["t_send"] - record["t_open"]
        wall = record["t_recv"] - record["t_send"]
        evaluation = end - started
        timing = record["timing"]
        timing["requests"].append(dict(request=0, steps_sha256=digest(steps), wall_s=wall,
                                       host_s=release + evaluation, evaluation_s=evaluation, policy_cpu_s=0.,
                                       release_to_dispatch_s=release, observed=dict(asdict(BASE), boot=timing["boot_s"])))
    return rows


def _replay(record, rows, knots):
    return bridge_replay.replay("B1", [rows] if record["response_received"] else [], knots,
                                timing=record["timing"], interruption=record["interruption"])


def _account_after(adapter):
    account = adapter.account_snapshot()
    wallet, active = account["wallet_credits"], account["active_sessions"]
    experiments = account.get("active_experiments", [])
    require(type(wallet) is int and type(active) is list and all(type(row) is dict for row in active)
            and type(experiments) is list, "invalid account snapshot")
    return wallet, active, experiments


def _recover_opening(adapter, record, prior):
    """Require the full debit for this exact session before attempting a stop by ID."""
    if not record["opening_uncertain"] or record["t_open"] is not None:
        return
    # The opening watchdog may already have expired. Bound the discovery
    # read separately, retaining the original cutoff for cleanup.
    adapter.deadline_ts = _sample(adapter, record, "recovery") + CLEANUP
    try:
        wallet, active, experiments = _account_after(adapter)
        txs = _transactions(adapter.transactions())
    except BaseException:
        return
    if len(active) != 1 or experiments or wallet != MIN_WALLET_AFTER:
        return
    row = active[0]
    identity = row.get("session_id")
    if (row.get("chamber_id") == CHAMBER_ID and row.get("chamber_config", CONFIG) == CONFIG
            and _new_session_id(identity, prior)
            and reconcile_b1_transactions(prior, txs, wallet_after=wallet, session_id=identity)["matched"]):
        record["cleanup_session_id"] = identity
        _close(adapter, lambda: adapter.stop_session(identity), record)


def _error_class(exc):
    from .remote_pilot import _transport_error_class

    return exc.fields["error_class"] if isinstance(exc, _ProviderFailure) else _transport_error_class(exc)


def _postflight(adapter, record):
    # The paid window is closed. Allow bounded, read-only checks even after a timeout.
    adapter.deadline_ts = _sample(adapter, record, "postflight") + B1_REQUEST_HARD_CAP_S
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
    return reconcile_b1_transactions(
        record["preflight_transactions"], record["postflight_transactions"],
        wallet_after=record["wallet_after"], session_id=record.get("cleanup_session_id", record["session_id"]),
        opening_refused=record["opening_refused"], opening_uncertain=record["opening_uncertain"],
        active_sessions=[] if record["active_session_count"] == 0 else [{}],
        active_experiments=[] if record["active_experiment_count"] == 0 else [{}])


def _consistent_clock(record):
    timing = record["timing"]
    samples = [record[key] for key in (
        "t_start", "t0", "t_open", "t_send", "t_recv", "t_close_start", "t_close_end",
        "t_capture_start", "t_capture_end", "last_clock") if record[key] is not None]
    preopen, close, gap = (record[key] for key in ("actual_preopen_s", "actual_close_s", "actual_post_recv_gap_s"))
    if not (all(map(finite, samples)) and samples == sorted(samples)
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
    if record["clock_errors"] or not all(finite(record[k]) for k in (
            "t_open", "t_send", "t_recv", "t_close_end", "deadline_ts", "cleanup_ts")):
        return False
    timing = record["timing"]
    request, = timing["requests"]
    charged = (timing["preopen_s"] + max(STRESS.boot, timing["boot_s"])
               + request["wall_s"] + request["host_s"] + timing["close_s"])
    return (record["t_send"] < record["t_recv"] <= record["deadline_ts"]
            and record["t_close_end"] <= record["cleanup_ts"]
            and record["total_session_s"] <= B1_GROSS_CAP
            and charged <= timing["deadline_s"])


def _reports(replayed, billing, record):
    passed = (replayed["passed"] is True and billing["matched"] is True and not billing["opening_uncertain"]
              and billing["wallet_after"] >= MIN_WALLET_AFTER and record["breach"] is None
              and record["interruption"] is None and record["response_received"] is True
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


def _manifest(fd, raw_name, intent):
    require(raw_name in (_CSV, _QUARANTINE), "unknown raw return")
    hashes = {name: sha256(_read_at(fd, name)).hexdigest() for name in _FILES | {raw_name}}
    return dict(**_HOLDS, block="B1", intent_sha256=digest(intent), sha256=hashes)


def _seal(fd, intent, record, replayed):
    billing = _billing(record)
    screen, public = _reports(replayed, billing, record)
    _log(fd, "closed", interruption=record["interruption"], close_interruption=record["close_interruption"],
         reconciled=billing["matched"], frozen=True)
    for filename, value in ((_PRIVATE, record), (_SCREEN, screen), (_PUBLIC, public), (_BILLING, billing)):
        _write_at(fd, filename, canonical(value))
    manifest = _manifest(fd, record["raw_filename"], intent)
    _write_at(fd, _MANIFEST, canonical(manifest))
    return _final_state(intent, record, screen, public, billing, manifest)


def _verify_trace(record, events, grant, wire, *, passed=False):
    timing = record["timing"]
    require(timing["synthetic"] is False and _consistent_clock(record)
            and timing["positions_verified"] is timing["fresh"] is True and timing["ambiguous"] is False
            and type(record["response_received"]) is bool and type(record["clock_errors"]) is list
            and (not passed or _within_session_budget(record)),
            "invalid B1 clock")
    dispatch = record["t_send"] is not None
    expected = ["intent"]
    if dispatch or record["breach"] == "dispatch":
        expected.append("dispatch")
    require([event["event"] for event in events] == [*expected, "raw_sealed", "closed"]
            and events[0]["grant_sha256"] == grant["grant_sha256"]
            and events[0]["inspection"] == _check_device(events[0]["inspection"])
            and events[-2]["raw_sdk_sha256"] == record["raw_sdk_sha256"]
            and events[-2]["schema"] == record["schema"]
            and events[-1]["interruption"] == record["interruption"]
            and events[-1]["close_interruption"] == record["close_interruption"], "invalid event sequence")
    if record["interruption"] is not None:
        bridge_replay.validate_interruption("B1", record["interruption"])
    if record["close_interruption"] is not None:
        require(bridge_replay.validate_interruption("B1", record["close_interruption"]).phase == "close",
                "invalid close evidence")
    if dispatch:
        charged = timing["preopen_s"] + max(STRESS.boot, timing["boot_s"])
        require(record["session"] == dict(_DEVICE, codebase_version=CODEBASE_VERSION)
                and _new_session_id(record["session_id"], record["preflight_transactions"])
                and events[1]["session_id"] == record["session_id"] and events[1]["instructions"] == wire
                and events[1]["plan_digest"] == B1_SINGLE_WIRE_SHA256
                and finite(events[1]["timestamp"]) and record["t_open"] <= events[1]["timestamp"] <= record["t_send"]
                and record["t_send"] - record["t_open"] <= host_allowance("B1")
                and finite(record["cleanup_ts"]) and record["deadline_ts"] == record["cleanup_ts"] - CLEANUP
                and record["t_send"] < record["deadline_ts"]
                and timing["deadline_s"] == min(B1_GROSS_CAP, charged + (record["cleanup_ts"] - record["t_open"]))
                and events[1]["admission"] == _admit_dispatch(timing, grant["host_allowance_s"], 0.),
                "unbound dispatch")
    if record["response_received"]:
        entry, = timing["requests"]
        require(dispatch and entry["wall_s"] == record["t_recv"] - record["t_send"]
                and (entry["wall_s"] > 0 or "receive" in record["clock_errors"])
                and entry["evaluation_s"] == record["t_capture_end"] - record["t_capture_start"]
                and entry["release_to_dispatch_s"] == record["t_send"] - record["t_open"]
                and entry["policy_cpu_s"] == 0. and entry["host_s"] == entry["evaluation_s"] + entry["release_to_dispatch_s"]
                and entry["observed"] == dict(asdict(BASE), boot=timing["boot_s"]),
                "unbound request clock")
    else:
        require(not record["rows"] and not timing["requests"] and record["interruption"] is not None,
                "missing response evidence")


def _verify_numeric_csv(raw, record):
    """Bind the passing rows to the actual SDK CSV without pandas type inference."""
    reader = csv.reader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    header = next(reader, None)
    schema = record["schema"]
    require(header == schema["columns"] and len(header) == len(STANDARD_COLUMNS)
            and set(header) == STANDARD_COLUMNS and schema["has_duplicate_columns"] is False
            and schema["shape"] == [228, len(header)], "changed SDK schema")
    for fields, row in zip(reader, record["rows"], strict=True):
        for key, text in zip(header, fields, strict=True):
            # CSV writes short round-trip strings at the column precision.
            dtype = schema["dtypes"][key].lower()
            if dtype in ("float16", "float32"):
                value = float(np.dtype(dtype).type(text))
            elif type(row[key]) is int:
                value = Decimal(text)
            else:
                value = float(text)
            expected = row[key]
            require(value == expected, "SDK bytes disagree with replay rows")
            if type(value) is float and type(expected) is float and value == 0.:
                require(math.copysign(1., value) == math.copysign(1., expected),
                        "SDK bytes disagree with replay zero sign")


def _csv_roundtrip_verified(raw, record):
    if record["raw_filename"] != _CSV:
        return False
    try:
        _verify_numeric_csv(raw, record)
    except Exception:
        # In particular, object columns can lose a NumPy scalar's precision
        # in CSV. Preserve the observations and seal a failed decision.
        return False
    return True


def verify_b1_sealed_bundle(output_dir, campaign_dir, *, expected_code_hashes=None, knots_loader=None):
    """Rebuild both transitions, the decision and the transaction delta solely from disk."""
    output, root = Path(output_dir).absolute(), Path(campaign_dir).absolute()
    require(output.parent == root and _safe_segment(output.name), "wrong B1 campaign")
    with _directory(root) as campaign, _directory(output) as fd:
        require({k for k in os.listdir(campaign) if k.startswith("transition-")} ==
                {"transition-0.json", "transition-1.json"}, "unexpected B1 transitions")
        first = _read_at(campaign, "transition-0.json")
        grant = json.loads(_read_at(fd, _GRANT), object_pairs_hook=_unique)
        when = json.loads(first)["state"]["intent_utc"]
        validate_b1_grant(grant, now_utc=when, expected_code_hashes=expected_code_hashes)
        require(grant["output_dir"] == output.name and canonical(grant) == _read_at(fd, _GRANT), "unbound grant")
        record = json.loads(_read_at(fd, _PRIVATE), object_pairs_hook=_unique)
        intent = _intent(grant, _transactions(record["preflight_transactions"]), when)
        require(first == canonical(_transition(_GENESIS, intent)), "changed B1 intent")
        raw_name = record["raw_filename"]
        manifest = _manifest(fd, raw_name, intent)
        require(set(os.listdir(fd)) == set(manifest["sha256"]) | {_MANIFEST}
                and _read_at(fd, _MANIFEST) == canonical(manifest)
                and record["raw_sdk_sha256"] == manifest["sha256"][raw_name], "changed B1 custody")
        if raw_name == _CSV:
            require(record["response_received"] and record["schema"]["raw_csv_sha256"] == record["raw_sdk_sha256"]
                    and len(record["rows"]) == record["schema"]["shape"][0], "invalid B1 CSV seal")
        else:
            raw = json.loads(_read_at(fd, raw_name))
            require(record["rows"] == ([{"quarantined_response": raw}] if record["response_received"] else []),
                    "unbound quarantine")
        events = [json.loads(line, object_pairs_hook=_unique) for line in _read_at(fd, "events.jsonl").splitlines()]
        _, wire = _plan()
        knots = load_knots(_CALIBRATION) if knots_loader is None else knots_loader()
        replayed = _replay(record, record["rows"], knots)
        require(record["csv_roundtrip_verified"] is _csv_roundtrip_verified(_read_at(fd, raw_name), record),
                "changed B1 CSV verification")
        billing = _billing(record)
        require(events[0]["when"] == when and events[-1]["reconciled"] is billing["matched"]
                and events[-1]["frozen"] is True, "invalid B1 event chronology or reconciliation")
        screen, public = _reports(replayed, billing, record)
        _verify_trace(record, events, grant, wire, passed=public["passed"])
        for filename, value in ((_SCREEN, screen), (_BILLING, billing), (_PUBLIC, public)):
            require(_read_at(fd, filename) == canonical(value), "B1 result does not reproduce")
        final = _final_state(intent, record, screen, public, billing, manifest)
        require(_read_at(campaign, "transition-1.json") == canonical(_transition(intent, final)),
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
        require(_utc(grant["expires_utc"]) > datetime.now(UTC), "expired before provider access")
        login_start = time.monotonic() if live else 0.
        require(finite(login_start), "invalid login clock")
        adapter = LiveB1ChamberAdapter() if adapter_factory is None else adapter_factory()
        login_end = time.monotonic() if live else 0.
        now = adapter.clock()
        require(finite(login_end) and login_end >= login_start and finite(now), "invalid login clock")
        start = now - (login_end - login_start)
        require(finite(start), "invalid starting clock")
        record = dict(t_start=start, last_clock=now, clock_errors=[])
        prior, inspection = _preflight(adapter)
        when = _utc(adapter.utc_now())
        validate_b1_grant(grant, now_utc=when,
                          expected_code_hashes=None if check_code_hashes else grant["live_b1_code_sha256"])
        checked = _sample(adapter, record, "preflight")
        require(not record["clock_errors"], "invalid preflight clock")
        extra = max(0., checked - start - PREOPEN)
        boundary("B1", 0, elapsed=0., deadline_remaining=90. - extra,
                 host_bound=grant["host_allowance_s"], boot_complete=False)
        with journal.output(grant["output_dir"]) as fd:
            _write_at(fd, "events.jsonl", b"")
            _log(fd, "intent", grant_sha256=grant["grant_sha256"], when=when.isoformat(), inspection=inspection)
            _write_at(fd, _GRANT, canonical(grant))
            if anchor is not None:
                anchor.begin_b1(grant, prior, when.isoformat())
            intent = journal.begin_b1(grant, prior, when.isoformat())
            record, response = _run_session(adapter, grant, prior, fd, record, steps, wire)
            record["preflight_transactions"] = prior
            try:
                _recover_opening(adapter, record, prior)
                rows = _capture(adapter, fd, record, response, steps)
                replayed = _replay(record, rows, knots)
            finally:
                _postflight(adapter, record)
            final = _seal(fd, intent, record, replayed)
            journal.finish(intent, final)
            if anchor is not None:
                anchor.finish(intent, final)
        return verify_b1_sealed_bundle(journal.root / grant["output_dir"], journal.root, knots_loader=knots_loader,
                                       expected_code_hashes=None if check_code_hashes else grant["live_b1_code_sha256"])
