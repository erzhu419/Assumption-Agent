"""Single-use Stage 1 authority, acquisition and offline evidence replay.

Only execute_v3_live constructs a provider. The protocol reuses the pinned
120-second opening, cleanup and clock primitives without changing v1 globals.
"""
from __future__ import annotations

from contextlib import ExitStack
import csv
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from hashlib import sha256
from http.client import IncompleteRead
from importlib.metadata import version
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
from zoneinfo import ZoneInfo
import zlib

from hegel_machine.track_b import bridge_eval, live_b1_transport as b1, live_b2_transport as b2
from hegel_machine.track_b.bridge_b255 import (
    ECHO_TOLERANCE, ROW_METADATA, STANDARD_COLUMNS, canonical, digest, require, strictly_below,
)
from hegel_machine.track_b.bridge_timing import CLEANUP, PREOPEN, STRESS, _price, serialize
from hegel_machine.track_b.live_b1_transport import (
    CHAMBER_ID, CONFIG, _decimal_seconds, _directory, _read_at, _read_path,
    _sample, _sample_utc, _transaction_ids, _transactions, _utc, _write_at, finite,
)
from hegel_machine.track_b.live_b2_transport import _elapsed_clock
from hegel_machine.track_b.p0_closure import ARCHIVE_DIR, C3_V5_ARCHIVE_DIR, PILOT_DIR
from . import evaluator as ev, spec as s

V3_AUTHORITY_DIR = PILOT_DIR.parent / "03_trackb_v3"
V3_L1_CAMPAIGN_DIR = V3_AUTHORITY_DIR / "v3_l1"
V3_L2_LOCK_CAMPAIGN_DIR = V3_AUTHORITY_DIR / "v3_l2_lock"
L1, L2 = s.V3_BLOCKS
CAP = s.V3_GROSS_CAP
ROOT = Path(__file__).absolute().parents[3]
CALIBRATION = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
_CODE = ("src/hegel_machine/track_b_v3/__init__.py",
         "src/hegel_machine/track_b_v3/spec.py", "src/hegel_machine/track_b_v3/evaluator.py",
         "src/hegel_machine/track_b_v3/transport.py", "scripts/track_b_v3/run_v3_live.py")
_HISTORICAL_COMMITS = {b1.REVIEWED_OFFLINE_COMMIT, b2.ACCEPTED_B1_R2_COMMIT, b2.B2_ATTEMPT_1_COMMIT,
                       b2.TURN57_B2_R2_110S_COMMIT, "beacff2c2152bff266bb3ddc2a53f03cba78fc3c",
                       "34780a1d8898c9e86b739539129ca29c8fc67fbc"}
_GRANT, _PRIVATE, _PUBLIC = "v3_grant_copy.json", "v3_private.json", "v3_public.json"
_BILLING, _EVALUATION = "v3_billing_reconciliation.json", "v3_evaluation.json"
_MANIFEST = "v3_custody_manifest.json"
_FILES = {_GRANT, _PRIVATE, _PUBLIC, _BILLING, _EVALUATION, "events.jsonl"}
_TRANSITIONS = {"transition-0.json", "transition-1.json", "transition-1.committed"}
_ZURICH = ZoneInfo("Europe/Zurich")
_L1_FIELDS = ("l1_campaign_dir", "l1_output_dir", "l1_receipt_sha256", "l1_postflight_ids_sha256",
              "l1_wallet_after", "l1_close_utc", "l1_zurich_date", "l1_open_last4_mean_e",
              "l1_open_last4_mean_e_by_method", "l1_paired_context_draw", "l1_calendar_policy_sha256")
_CONTEXT = ("last_configuration", "known_start", "known_end_or_censoring", "intervening_uncertainty",
            "idle_interval", "illumination_history", "ambient_temperature", "device_temperature",
            "startup", "zurich_date", "time_bin", "encoder_approach", "context_stratum")
_STACK = dict(causalchamber="1.0.0", requests="2.34.2", urllib3=["2.7", "2.8"], pandas=["2.2.3", "3.1.2"])


def _authority_dir(block):
    return {L1: V3_L1_CAMPAIGN_DIR, L2: V3_L2_LOCK_CAMPAIGN_DIR}[block]


def _campaign_root(path):
    root = Path(path).absolute()
    require(".." not in root.parts and root.resolve() == root
            and not any(root.is_relative_to(p) for p in (PILOT_DIR, ARCHIVE_DIR, C3_V5_ARCHIVE_DIR)),
            "historical or redirected V3 campaign")
    return root


def _sha(raw):
    return sha256(raw).hexdigest()


def compute_v3_code_hashes():
    return {path: _sha(_read_path(ROOT / path)) for path in _CODE}


def _verify_transport_commit(grant):
    """Check the live checkout locally, without allowing Git to fetch missing blobs."""
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT,
                                       env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL=""),
                                       stderr=subprocess.DEVNULL)

    try:
        require(git("rev-parse", "HEAD").strip().decode() == grant["approved_transport_commit"],
                "unapproved V3 checkout")
        for name in _CODE:
            data = git("show", f"HEAD:Hegel Machine/{name}")
            require(data == _read_path(ROOT / name) and _sha(data) == grant["v3_code_sha256"][name],
                    "V3 code differs from approved revision")
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("cannot verify V3 checkout") from None


def verify_v3_lineage():
    """Recheck public closure evidence independently of the private C3 inputs."""
    data = _read_path(ROOT / s.TURN60_ARCHIVE_FILE)
    require(len(data) == 17364 and _sha(data) == s.TURN60_ARCHIVE_SHA256, "changed Turn-60 archive")
    archive = json.loads(data, object_pairs_hook=b1._unique)
    require(archive["authorized"] is False and archive["permitted_gross"] == 0
            and archive["last_recorded_wallet"] == s.V3_INITIAL_WALLET
            and archive["b2_r2_evidence"]["postflight_transaction_ids_sha256"] == s.TURN60_POSTFLIGHT_IDS_SHA256,
            "invalid Turn-60 closure")
    review, _ = b2._predecessor()
    frozen = review["turn26_file_sha256"]
    require(len(frozen) == 45, "incomplete Turn-26 manifest")
    for name, pin in {**frozen, **archive["live_b2_code_sha256"],
                      "docs/track_b/TrackB_Turn60_Ruling.md": s.TURN60_RULING_SHA256,
                      "docs/track_b/TrackB_Turn60_Verify.py": s.TURN60_VERIFY_SHA256}.items():
        require(_sha(_read_path(ROOT / name)) == pin, f"changed frozen file {name}")
    for name, pin in s.V1_PINNED_MODULES.items():
        require(_sha(_read_path(ROOT / "src/hegel_machine/track_b" / name)) == pin, "changed v1 module")
    return archive


def _load_knots():
    ev.verify_c3_v2_reference(CALIBRATION.with_name("0001_L2.csv"))
    return bridge_eval.load_knots(CALIBRATION)


def _stack():
    versions = {name: version(name) for name in _STACK}
    require(versions["causalchamber"] == b1.SDK_VERSION == _STACK["causalchamber"]
            and versions["requests"] == _STACK["requests"] and versions["pandas"] in _STACK["pandas"]
            and re.fullmatch(r"2\.[78]\.\d+", versions["urllib3"]), "unreviewed dependencies")
    return versions


def _plans(grant, completed=0, action=None):
    draw = grant["randomization_commitment"]
    if grant["block"] == L1:
        return [s.v3_l1_plan(draw["opening_direction"])]
    return s.v3_l2_compatible_plans(draw["fault_sign"], draw["probe_first"], completed, action)


def _commitment(block, opening_direction, fault_sign, probe_first, target_context_stratum, paired_context_draw):
    fields = (dict(opening_direction=opening_direction) if block == L1
              else dict(fault_sign=fault_sign, probe_first=probe_first))
    fields.update(target_context_stratum=target_context_stratum, paired_context_draw=paired_context_draw)
    return dict(fields, commitment_sha256=digest(fields))


def build_v3_grant_template(block, *, campaign_dir=None, output_dir="run", opening_direction=1,
                            fault_sign=1, probe_first=False, target_context_stratum=None, paired_context_draw=None,
                            predecessor=None, operator_authorization_ref="", expires_utc="",
                            host_allowance_s=None, cross_host_skew_s=0., calendar_policy=None,
                            pre_access_context=None, host_ntp_sync_evidence=None):
    """Return an unsigned, inactive proposal. The operator commits the draw before access."""
    require(block in s.V3_BLOCKS, "unknown V3 block")
    root = _campaign_root(campaign_dir or _authority_dir(block))
    if paired_context_draw is None and block == L2:
        paired_context_draw = (predecessor or {}).get("l1_paired_context_draw")
    if paired_context_draw is None:
        paired_context_draw = dict(l1_stratum="", l2_stratum="")
    if target_context_stratum is None:
        target_context_stratum = paired_context_draw.get("l1_stratum" if block == L1 else "l2_stratum")
    draw = _commitment(block, opening_direction, fault_sign, probe_first, target_context_stratum, paired_context_draw)
    maximum = 1. if block == L1 else 2.
    g = dict(version="v3_l1_live_grant_v1" if block == L1 else "v3_l2_lock_live_grant_v1",
             protocol=s.PROTOCOL_V3, block=block, authorized=False, campaign_dir=str(root), output_dir=output_dir,
             turn60_archive_sha256=s.TURN60_ARCHIVE_SHA256, turn60_ruling_sha256=s.TURN60_RULING_SHA256,
             turn60_verify_sha256=s.TURN60_VERIFY_SHA256, turn60_postflight_ids_sha256=s.TURN60_POSTFLIGHT_IDS_SHA256,
             v1_pinned_modules=dict(s.V1_PINNED_MODULES), v3_code_sha256=compute_v3_code_hashes(),
             approved_transport_commit="",
             calibration_sha256=s.CALIBRATION_SHA256, c3_l2_csv_sha256=s.C3_L2_CSV_SHA256,
             **b2._DEVICE, mode=b1.CHAMBER_MODE, sdk_version=b1.SDK_VERSION, dependencies=json.loads(canonical(_STACK)),
             permitted_gross=CAP, max_bookings=1, max_requests=2 if block == L1 else 6, max_retries=0,
             allow_purchases=False, allow_reserve=False, allow_transfers=False, allow_refund_reuse=False,
             allow_successors=False, reserve_policy=s.V3_RESERVE_POLICY, stage1_floor_wallet=s.V3_STAGE1_FLOOR_WALLET,
             host_allowance_s=maximum if host_allowance_s is None else host_allowance_s,
             cross_host_skew_s=cross_host_skew_s, settlement_skew_s=0., expires_utc=expires_utc,
             operator_authorization_ref=operator_authorization_ref, randomization_commitment=draw,
             calendar_policy=calendar_policy or dict(qualifying_windows=[], ambiguous_context_precedence="unknown",
                                                     calendar_stop_utc=""),
             pre_access_context=pre_access_context or dict.fromkeys(_CONTEXT, "unknown"),
             host_ntp_sync_evidence=host_ntp_sync_evidence or {}, host_ntp_sync_confirmed=False,
             provider_limits_confirmed=False, readback_and_start_positions_confirmed=False,
             readback_and_start_positions_evidence="")
    if block == L2:
        g.update({k: (predecessor or {}).get(k) for k in _L1_FIELDS})
    wallet = s.V3_INITIAL_WALLET if block == L1 else g["l1_wallet_after"]
    g.update(expected_initial_wallet=wallet, min_wallet_after=wallet - CAP if b1._integer(wallet) else None)
    g["plans_sha256"] = digest(_plans(g))
    return dict(g, grant_sha256=digest(g))


def _zurich(instant):
    return _utc(instant).astimezone(_ZURICH).date().isoformat()


def _check_cross_day(now_utc, l1_close_utc, l1_zurich_date):
    now, close = _utc(now_utc), _utc(l1_close_utc)
    require((now - close).total_seconds() >= 86400 and _zurich(now) > l1_zurich_date
            and _zurich(now) > _zurich(close), "L2 requires 24 hours and a later Zurich date")


def _expiry(grant):
    return min(_utc(grant["expires_utc"]), _utc(grant["calendar_policy"]["calendar_stop_utc"]))


def _freshness(grant, now):
    policy = grant["calendar_policy"]
    require(type(policy) is dict and policy.keys() == {
        "qualifying_windows", "ambiguous_context_precedence", "calendar_stop_utc"
    } and type(policy["calendar_stop_utc"]) is str and type(grant["expires_utc"]) is str, "invalid calendar")
    require(now < _expiry(grant), "expired grant or calendar stop")
    b2._check_preconditions(grant, now)
    context = grant["pre_access_context"]
    require(type(context) is dict and context.keys() == set(_CONTEXT)
            and all(b1._clean_text(v, 512) for v in context.values()), "missing pre-access context")
    windows = policy["qualifying_windows"]
    require(type(windows) is list and windows and all(b1._clean_text(w, 256) for w in windows)
            and b1._clean_text(policy["ambiguous_context_precedence"], 256), "invalid calendar policy")
    actual = context["context_stratum"]
    if actual == "unknown":
        actual = policy["ambiguous_context_precedence"]
    require(actual == grant["randomization_commitment"]["target_context_stratum"]
            and (actual in windows or context["time_bin"] in windows)
            and context["zurich_date"] in ("unknown", _zurich(now)), "ineligible context or window")
    if grant["block"] == L2:
        _check_cross_day(now, grant["l1_close_utc"], grant["l1_zurich_date"])


def validate_v3_grant(grant, *, now_utc=None):
    require(type(grant) is dict and grant.get("block") in s.V3_BLOCKS, "invalid grant")
    require(type(grant.get("randomization_commitment")) is dict
            and "target_context_stratum" in grant["randomization_commitment"]
            and b1._clean_text(grant.get("campaign_dir"), 4096)
            and b1._safe_segment(grant.get("output_dir")), "invalid draw or destination")
    block, draw = grant["block"], grant["randomization_commitment"]
    pair = draw.get("paired_context_draw")
    require(type(pair) is dict and pair.keys() == {"l1_stratum", "l2_stratum"}
            and all(b1._clean_text(v, 256) and v.casefold() != "unknown" for v in pair.values())
            and pair["l1_stratum"] != pair["l2_stratum"]
            and draw["target_context_stratum"] == pair["l1_stratum" if block == L1 else "l2_stratum"],
            "invalid paired V3 context draw")
    commit = grant.get("approved_transport_commit")
    require(type(commit) is str and re.fullmatch("[0-9a-f]{40}", commit)
            and commit not in _HISTORICAL_COMMITS, "unapproved V3 revision")
    expected = build_v3_grant_template(
        block, campaign_dir=grant["campaign_dir"], output_dir=grant["output_dir"],
        opening_direction=draw.get("opening_direction"), fault_sign=draw.get("fault_sign"),
        probe_first=draw.get("probe_first"), target_context_stratum=draw["target_context_stratum"],
        paired_context_draw=pair, predecessor=grant)
    require(grant.keys() == expected.keys() and grant["authorized"] is True, "missing V3 authority")
    variable = ("operator_authorization_ref", "host_allowance_s", "cross_host_skew_s", "expires_utc",
                "calendar_policy", "pre_access_context", "host_ntp_sync_evidence",
                "readback_and_start_positions_evidence", "approved_transport_commit")
    expected.update({k: grant[k] for k in variable})
    expected.update(authorized=True, host_ntp_sync_confirmed=True, provider_limits_confirmed=True,
                    readback_and_start_positions_confirmed=True)
    del expected["grant_sha256"]
    require(canonical(grant) == canonical(dict(expected, grant_sha256=digest(expected))), "changed V3 grant")
    evidence = grant["readback_and_start_positions_evidence"]
    require(b1._clean_text(grant["operator_authorization_ref"], 256)
            and b1._start_evidence(evidence) and b2._affirmative(evidence), "unconfirmed V3 preconditions")
    host, skew = grant["host_allowance_s"], grant["cross_host_skew_s"]
    require(finite(host) and 1 <= host <= (1 if block == L1 else 2) and finite(skew) and 0 <= skew <= 1,
            "invalid clock allowances")
    if block == L2:
        tails = grant["l1_open_last4_mean_e_by_method"]
        require(grant["l1_paired_context_draw"] == pair
                and grant["l1_calendar_policy_sha256"] == digest(grant["calendar_policy"]),
                "changed L1 paired draw or calendar policy")
        require(type(tails) is dict and tails.keys() == {"M2_roll16", "M1_open16", "raw_v1"}
                and all(v is None or finite(v) for v in tails.values())
                and finite(grant["l1_open_last4_mean_e"])
                and tails["M2_roll16"] == grant["l1_open_last4_mean_e"], "invalid L1 opening tails")
        require(b1._integer(grant["l1_wallet_after"]) and 217 <= grant["l1_wallet_after"] <= 337
                and grant["min_wallet_after"] >= s.V3_STAGE1_FLOOR_WALLET
                and all(b1._clean_text(grant[k], 4096) for k in
                        ("l1_campaign_dir", "l1_output_dir", "l1_close_utc", "l1_zurich_date"))
                and _campaign_root(grant["l1_output_dir"]).parent == _campaign_root(grant["l1_campaign_dir"])
                and strictly_below(grant["l1_open_last4_mean_e"], .010)
                and all(isinstance(grant[k], str) and re.fullmatch("[0-9a-f]{64}", grant[k])
                        for k in ("l1_receipt_sha256", "l1_postflight_ids_sha256")), "invalid L1 reference")
    _freshness(grant, datetime.now(UTC) if now_utc is None else _utc(now_utc))
    return grant


def read_v3_grant(path):
    return validate_v3_grant(json.loads(_read_path(path), object_pairs_hook=b1._unique))


def _predecessor(grant):
    verify_v3_lineage()
    _stack()
    require(_campaign_root(grant["campaign_dir"]) == _authority_dir(grant["block"]), "unapproved V3 root")
    if grant["block"] == L2:
        require(_campaign_root(grant["l1_campaign_dir"]) == _authority_dir(L1), "unexpected L1 authority")
        reference = l1_reference(grant["l1_output_dir"], grant["l1_campaign_dir"])
        require(canonical(reference) == canonical({k: grant[k] for k in _L1_FIELDS}), "changed L1 receipt")
    return _load_knots()


def verify_v3_offline_preflight(grant):
    validate_v3_grant(grant)
    _verify_transport_commit(grant)
    knots = _predecessor(grant)
    _admit_open(grant, PREOPEN, datetime.now(UTC))
    return knots


_GENESIS = dict(s.V3_HOLDS, protocol=s.PROTOCOL_V3, attempts=0, gross_reserved=0, permitted_gross=0)


class V3AuthorityJournal:
    """An exclusive single-use root per block, consumed before the first booking attempt."""

    locked = b1.B1AuthorityJournal.locked
    output = b1.B1AuthorityJournal.output
    _withdraw_marker = b1.B1AuthorityJournal._withdraw_marker

    def __init__(self, campaign_root):
        self.root = _campaign_root(campaign_root)
        self._fd = None

    def check_unused(self, output_dir=None):
        require(self._fd is not None, "campaign lock required")
        if set(os.listdir(self._fd)) != {"campaign.lock"}:
            raise PermissionError("V3 requires an unused campaign")
        require(output_dir is None or b1._safe_segment(output_dir), "unsafe output")

    def begin_v3(self, intent):
        require(set(os.listdir(self._fd)) == {"campaign.lock", intent["output_dir"]}, "occupied V3 campaign")
        _write_at(self._fd, "transition-0.json", canonical(b1._transition(_GENESIS, intent)))

    def finish(self, intent, final):
        require(final["frozen"] is True and final["attempts"] == 1
                and _read_at(self._fd, "transition-0.json") == canonical(b1._transition(_GENESIS, intent)),
                "changed V3 intent")
        payload = canonical(b1._transition(intent, final))
        _write_at(self._fd, "transition-1.json", payload)
        _verify_bundle(self.root / intent["output_dir"], self.root, pending=payload)
        try:
            _write_at(self._fd, "transition-1.committed", b1._acknowledgment(payload, final["receipt_sha256"]))
        except BaseException:
            self._withdraw_marker()
            raise


def _v3_chunk_observer(reader, restore):
    """Mirror decoded chunk data, including reads urllib3 discards on framing failure."""
    source = None
    body = bytearray()
    limit = b1._JSON_CAPTURE_LIMIT

    def observe(response, *, transport_complete=None, raw_bytes=None):
        nonlocal source
        raw = getattr(response, "raw", None)
        if (source is None and transport_complete is None and response.status_code == 200
                and getattr(raw, "chunked", False)
                and (codings := tuple(b1._content_codings(raw))) in ((), ("gzip",), ("x-gzip",), ("deflate",))
                and not b1._invalid_stream_origin(response, cache_only=True)):
            source = response
            parser = raw._fp
            safe_read = parser._safe_read
            delimiter = False
            gzip = codings in (("gzip",), ("x-gzip",))
            decoder = zlib.decompressobj(31 if gzip else zlib.MAX_WBITS) if codings else None
            probe = bytearray() if codings == ("deflate",) else None

            def retain(data):
                nonlocal decoder, probe
                if not codings:
                    body.extend(data[:limit - len(body)])
                    return
                if decoder is None or len(body) == limit:
                    return
                # A raw deflate stream can split its first bytes across chunks.
                # Keep the probe only until the wrapped decoder produces output.
                if probe is not None:
                    probe.extend(data[:limit - len(probe)])
                try:
                    while data and len(body) < limit:
                        if gzip and decoder.eof:
                            decoder = zlib.decompressobj(31)
                        body.extend(decoder.decompress(data, max_length=limit - len(body)))
                        data = decoder.unused_data if gzip else b""
                    if len(body) == limit or (not gzip and decoder.eof):
                        decoder = None
                    if body or decoder is None:
                        probe = None
                except zlib.error:
                    if probe is None:
                        decoder = None
                        return
                    data, probe = probe, None
                    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
                    retain(data)

            def read(amt):
                nonlocal delimiter
                # urllib3 leaves chunk_left unchanged during the framing CRLF.
                payload = not delimiter and raw.chunk_left is not None and 0 < amt <= raw.chunk_left
                try:
                    data = safe_read(amt)
                except IncompleteRead as exc:
                    if payload and exc.partial:
                        retain(exc.partial)
                    raise
                delimiter = payload and amt == raw.chunk_left
                if payload:
                    retain(data)
                return data

            if "_safe_read" in vars(parser):
                restore.callback(setattr, parser, "_safe_read", safe_read)
            else:
                restore.callback(vars(parser).pop, "_safe_read", None)
            parser._safe_read = read
        elif transport_complete in (False, True):
            if transport_complete is False and response is source and body and body.startswith(raw_bytes or b""):
                # The SDK may already hold a decoded prefix. Supply a single copy.
                raw_bytes = bytes(body)
            cached = raw_bytes if raw_bytes else getattr(response, "_content", None)
            if isinstance(cached, (bytes, bytearray)) and cached:
                reader.v3_partial_payload = bytes(cached[:limit])
        reader.observe_response(response, transport_complete=transport_complete, raw_bytes=raw_bytes)

    return observe


class LiveV3ChamberAdapter(b2.LiveB2ChamberAdapter):
    """Delegate the protected 120-second opening and the entire HTTP watchdog to Turn 59."""

    @b1._sdk_boundary
    def open_session(self, chamber_id, config, duration):
        require(type(duration) is int and duration == CAP == b2.B2_GROSS_CAP, "invalid V3 duration")
        return super().open_session(chamber_id, config, duration)

    @b1._sdk_boundary
    def submit_batch(self, batch, *, request_index, max_requests, expected_wire_sha256):
        require(self._opened and not self._cleanup_attempted and type(request_index) is int
                and type(max_requests) is int and max_requests in (2, 6)
                and self._submitted == request_index and 0 <= request_index < max_requests
                and digest(batch.instructions) == expected_wire_sha256, "unapproved V3 submission")
        self._submitted += 1
        with b1._sdk_csv_evidence() as reader, ExitStack() as restore:
            self._last_csv_reader = reader
            with b2._roundtrip_pandas_csv():
                return self.call(batch.submit, on_response=reader.capture_response,
                                 on_observe=_v3_chunk_observer(reader, restore),
                                 before_invoke=self._before_submit_invoke)


def _numeric_rows_v3(block, schedule, q, frame, text):
    """Require exact agreement of source decimals, SDK scalars and the serialized frame."""
    targets = [r for r in s.v3_frame_map(block, schedule) if r["request"] == q]
    count, columns = len(targets), list(frame.columns)
    dtypes = list(map(str, frame.dtypes))
    require(count and frame.shape == (count, 100) and set(columns) == STANDARD_COLUMNS
            and b1._has_default_range_index(frame) and set(dtypes) <= b1._SUPPORTED_STD_DTYPES, "invalid SDK schema")
    source = csv.reader(StringIO(text, newline=""), strict=True)
    serialized = csv.reader(StringIO(frame.to_csv(index=False), newline=""), strict=True)
    require(next(source) == next(serialized) == columns, "changed CSV header")
    rows = []
    for fields, tokens, values, target in zip(source, serialized, b1._frame_values(frame), targets, strict=True):
        row = {key: target[key] for key in ROW_METADATA}
        for key, token, saved, scalar in zip(columns, fields, tokens, values, strict=True):
            value, dec = b1._scalar(key, scalar), Decimal(token)
            require(finite(value) and dec.is_finite() and dec == Decimal(saved) == Decimal(str(value)),
                    "lossy V3 CSV cell")
            if key in b1.DISCRETE_INT_COLUMNS:
                require(type(value) is int and dec == value == target.get(key, value), "invalid V3 discrete echo")
                row[key] = value
            else:
                row[key] = float(dec)
                if not dec:
                    require(dec.is_signed() == Decimal(saved).is_signed() == (math.copysign(1., value) < 0),
                            "changed CSV zero sign")
            if key in ("pol_1", "pol_2"):
                require(abs(Decimal(str(target[key])) - dec) <= ECHO_TOLERANCE, "V3 motor echo")
        rows.append(row)
    checksum = _sha(text.encode())
    schema = dict(envelope_complete=True, transport_complete=True, envelope_defects=[], sdk_csv_observed=True,
                  csv_part_count=1, csv_part_row_counts=[count], csv_part_sha256s=[checksum],
                  shape=[count, 100], columns=columns, ordered_dtypes=dtypes, has_duplicate_columns=False,
                  has_default_range_index=True, index_range=[0, count, 1], index_type="RangeIndex",
                  csv_surplus_fields=0, raw_csv_sha256=checksum, quarantined=False)
    return schema, rows


def _restore_partial_csv_ending(reader):
    """Restore a final line break stripped by MIME at an absent closing boundary."""
    body = getattr(reader, "v3_partial_payload", None)
    if (not body or not body.endswith((b"\r", b"\n")) or not reader.parts
            or "CloseBoundaryNotFoundDefect" not in reader.envelope_defects):
        return
    part = reader.parts[-1]
    if part["status"] not in ("inspection_failed", "unvisited", "parsed"):
        return
    width = 2 if body.endswith(b"\r\n") else 1
    start = len(body) - width - part["raw_csv_byte_length"]
    # Bind the exact suffix to the MIME header separator and the extracted
    # part before restoring it under the ordinary quarantine digest checks.
    if (start >= 0 and body.endswith((b"\r\n\r\n", b"\n\n"), 0, start)
            and _sha(body[start:-width]) == part["raw_csv_sha256"]):
        literal = body[start:]
        text = literal.decode() if part["raw_csv_utf8"] is not None else None
        if part["status"] == "parsed":
            reader.parts[-1] = dict(part, raw_csv_utf8=text, raw_csv_byte_length=len(literal),
                                    raw_csv_sha256=_sha(literal))
        else:
            reader.parts[-1] = dict(b1._csv_part(part["part_index"], text, literal),
                                    status=part["status"], parse_error=part["parse_error"])


def _capture(fd, block, schedule, req, response, reader, record):
    """Seal incomplete evidence too, including bytes received before a watchdog alarm."""
    try:
        reader.finalize_custody()
        require(reader.transport_complete is True and reader.multipart and reader.envelope_complete is True
                and not reader.envelope_defects and reader.visited == len(reader.parts) == 1, "incomplete envelope")
        part = reader.parts[0]
        require(req["response_received"] and part["status"] == "parsed" and part["frame"] is response
                and part["csv_surplus_fields"] == 0, "unbound SDK parse")
        text = part["raw_csv_utf8"]
        schema, rows = _numeric_rows_v3(block, schedule, req["request"], response, text)
        raw, valid = text.encode(), True
    except (Exception, KeyboardInterrupt) as exc:
        req["capture_error"] = b1._error_class(exc)
        _restore_partial_csv_ending(reader)
        with b2._roundtrip_pandas_csv():
            payload = b1.seal_and_convert_b1_response(
                response, csv_parts=reader.parts, envelope_complete=reader.envelope_complete is True,
                envelope_defects=reader.envelope_defects, quarantine_only=True)
        raw, schema = payload["raw_bytes"], payload["schema"]
        rows, valid = payload["rows"] if req["response_received"] else [], False
    name = b2._raw_name(req["request"], valid)
    try:
        _write_at(fd, name, raw)
        if _read_at(fd, name) != raw:
            raise OSError("raw capture readback mismatch")
    except OSError as exc:
        req["capture_io_error"] = b1._error_class(exc)
        record["local_errors"][f"capture_req{req['request']}"] = req["capture_io_error"]
        # A failed write can leave a prefix on disk. Inventory it in the
        # manifest without claiming a verified CSV or a complete quarantine.
        if name in os.listdir(fd):
            req["capture_artifact"] = name
        return
    req.update(schema=schema, raw_filename=name, raw_sdk_sha256=_sha(raw),
               csv_roundtrip_verified=valid, rows=rows, capture_persisted=True)


def _raw_event(req):
    if req["capture_persisted"]:
        return b2._raw_event(req)
    return dict(event="capture_failed", request=req["request"], capture_io_error=req["capture_io_error"],
                capture_artifact=req.get("capture_artifact"))


def _verify_raw(fd, block, schedule, req):
    q, valid = req["request"], req["csv_roundtrip_verified"]
    if req["capture_persisted"] is False:
        name = b2._raw_name(q, "capture_error" not in req)
        require(valid is False and req["raw_filename"] is None and req["raw_sdk_sha256"] is None
                and req["schema"] is None and req["rows"] == [] and b1._clean_text(req["capture_io_error"], 128)
                and ("capture_artifact" not in req or req["capture_artifact"] == name)
                and not {"audit", "observation", "t_release", "continuation"}.intersection(req),
                "inconsistent failed capture")
        return
    require(req["capture_persisted"] is True and "capture_io_error" not in req and "capture_artifact" not in req
            and type(valid) is bool and req["raw_filename"] == b2._raw_name(q, valid), "changed raw name")
    raw = _read_at(fd, req["raw_filename"])
    require(req["raw_sdk_sha256"] == _sha(raw), "changed raw bytes")
    if valid:
        text = raw.decode()
        schema, rows = _numeric_rows_v3(block, schedule, q, b2._read_csv_exact(text), text)
        require(req["response_received"] is True and canonical(schema) == canonical(req["schema"])
                and canonical(rows) == canonical(req["rows"]), "changed CSV or SDK frame")
    else:
        with b2._roundtrip_pandas_csv():
            b1._verify_quarantine(raw, req)


def _initial_ids_sha256():
    return s.TURN60_POSTFLIGHT_IDS_SHA256


def _ids(page):
    ids = _transaction_ids(page)
    require(len(page) == len(ids) == 20, "incomplete transaction page")
    return ids


def _prior(grant, rows):
    ids = _ids(rows)
    if grant["block"] == L1:
        sid = s.TURN60_B2_R2_SESSION_ID
        require(digest(ids) == _initial_ids_sha256() and rows[:2] == [
            dict(kind="reconciliation", transaction_id=s.TURN60_B2_R2_RECON_TX_ID,
                 session_id=sid, amount=67, balance_after=337),
            dict(kind="charge", transaction_id=s.TURN60_B2_R2_CHARGE_TX_ID,
                 session_id=sid, amount=-120, balance_after=270)], "changed Turn-60 transaction page")
    else:
        # The predecessor was replayed before access. Bind its full projected page
        # as well as its ordered IDs, including the retained older transactions.
        path = Path(grant["l1_output_dir"]) / _PRIVATE
        prior_record = json.loads(_read_path(path), object_pairs_hook=b1._unique)
        require(digest(ids) == grant["l1_postflight_ids_sha256"]
                and canonical(rows) == canonical(prior_record["postflight_transactions"])
                and rows[0].get("balance_after") == grant["l1_wallet_after"], "discontinuous L1 page")
    return rows


def _fresh(prior, current):
    known = set(map(str, _ids(prior)))
    ids = _ids(current)
    n = next((i for i, key in enumerate(ids) if str(key) in known), 20)
    require(n <= 2 and current[n:] == prior[:20-n], "discontinuous transaction history")
    return current[:n]


def _new_id(sid, prior):
    return sid != s.TURN60_B2_R2_SESSION_ID and b2._new_id(sid, prior)


def _charge(row, sid, minimum):
    return (row.get("session_id") == sid and row["kind"] == "charge"
            and row["amount"] == -CAP and row["balance_after"] == minimum)


def _opening_matches(record, sid):
    identity = record["opening_identity"]
    if not b1._identifier(sid):
        return False
    if identity.get("session_id") == sid and b1._identity_agrees(identity, sid):
        return True
    # An explicit null session ID is the adapter's pending marker. Keep the
    # original projection intact and check every other supplied field.
    supplied = {k: v for k, v in identity.items() if k != "session_id" or v is not None}
    if not b1._identity_agrees(supplied, sid):
        return False
    interruption = record["interruption"] or {}
    recovery = record["recovery_observation"] or {}
    active = recovery.get("active_sessions") or []
    if (record["opening_timing"] or not record["opening_invoked"]
            or interruption.get("phase") != "open" or len(active) != 1):
        return False
    observed = active[0]
    expected = dict(session_id=sid, chamber_id=CHAMBER_ID, chamber_config=CONFIG, chamber_model=b1.CHAMBER_MODEL,
                    codebase_version=b1.CODEBASE_VERSION, config_version=b1.CONFIG_VERSION)
    active_identity = b1._session_identity(observed)
    if active_identity.get("config_version") is None:
        return False
    active_identity["config_version"] = str(active_identity["config_version"])
    if "config_version" in supplied:
        supplied["config_version"] = str(supplied["config_version"])
    return (active_identity == expected and supplied.items() <= active_identity.items()
            and observed.get("duration_seconds") == CAP
            and "started_on" in observed and "expires_on" in observed)


def _recovery_owner(record):
    """Infer ownership only from a unique new matching charge and live session."""
    obs = record["recovery_observation"]
    active, fresh = obs["active_sessions"], obs["fresh_transactions"]
    minimum = record["wallet_before"] - CAP
    if (obs["errors"] or obs["wallet_credits"] != minimum or obs["active_experiment_count"] != 0
            or not active or len(active) != 1 or not fresh or len(fresh) != 1):
        return None
    row = active[0]
    sid = row.get("session_id")
    if (not _new_id(sid, record["preflight_transactions"]) or not _charge(fresh[0], sid, minimum)
            or row.get("chamber_id") != CHAMBER_ID or not b1._identity_agrees(b1._session_identity(row), sid)
            or not _opening_matches(record, sid)):
        return None
    # Undo only observations made after the decision to release the recovered handle.
    prefix = dict(record, recovery_observation=dict(obs, release_checks=[]), t_close_start=None,
                  t_close_start_utc=None, t_close_invoke=None, t_close_invoke_utc=None)
    try:
        start, end, left = b2._lifetime(prefix, obs["observed_at"])
        b2._check_start(prefix, start)
        if (all(k.startswith(("close_", "cleanup_", "postflight")) for k in record["clock_errors"])
                and left > 0 and (end is None or end > b1._utc_epoch(obs["observed_utc"]))):
            return sid
    except (TypeError, ValueError, ArithmeticError):
        pass
    return None


def _settled(record, sid, refund):
    # The optional skew allowance is for opening identity only.
    b2._settled(record, sid, refund)


def _billing(record):
    before, after = record["wallet_before"], record["wallet_after"]
    sid = record.get("cleanup_session_id", record["session_id"])
    audit = dict(matched=False, wallet_before=before, wallet_after=after, session_id=sid, charge=None,
                 refund=None, net_debit=None, transactions=[], postflight_transaction_ids_sha256=None)
    try:
        prior = record["preflight_transactions"]
        post = _transactions(record["postflight_transactions"])
        fresh = audit["transactions"] = _fresh(prior, post)
        minimum = before - CAP
        require(b1._integer(after) and s.V3_STAGE1_FLOOR_WALLET <= minimum <= after <= before
                and record["active_session_count"] == record["active_experiment_count"] == 0
                and not record["postflight_errors"], "invalid postflight")
        if record["opening_refused"]:
            require(not fresh and after == before and sid is None, "charge after refusal")
            audit.update(matched=True, charge=0, refund=0, net_debit=0)
            return audit
        refund = after - minimum
        require(_new_id(sid, prior) and len(fresh) == 1 + int(refund > 0)
                and _charge(fresh[-1], sid, minimum), "unmatched charge")
        if refund:
            credit = fresh[0]
            require(credit.get("session_id") == sid and credit["kind"] in ("reconciliation", "refund")
                    and credit["amount"] == refund and credit["balance_after"] == after, "unmatched refund")
        audit.update(charge=CAP, refund=refund, net_debit=before-after)
        require(_opening_matches(record, sid), "unmatched session")
        if record["recovery_observation"] is not None:
            require(_recovery_owner(record) == sid and record["recovery_observation"]["fresh_transactions"]
                    == fresh[-1:], "unverified recovery")
        _settled(record, sid, refund)
        audit.update(matched=True, postflight_transaction_ids_sha256=digest(_ids(post)))
    except (KeyError, ValueError, TypeError, ArithmeticError):
        pass
    return audit


def _expiry_mono(record, grant):
    expiry = _expiry(grant)
    return min(b1._project(expiry, m, u) for m, u in b1._grant_anchors(record))


def _admit_open(grant, preopen, now_utc, *, projected_left=math.inf):
    host = grant["host_allowance_s"]
    left = min(CAP - max(0., preopen - PREOPEN), (_expiry(grant) - _utc(now_utc)).total_seconds(),
               projected_left)
    return s.v3_boundary(_plans(grant), 0, elapsed=0., deadline_remaining=left,
                         host_bound=host, host_limit=host, boot_complete=False)


def _admit_dispatch(record, grant, q, action, model, now):
    """Charge host work once and price all remedies still possible at this checkpoint."""
    timing = record["timing"]
    spent, host = b2._session_usage(record, q, now)
    elapsed = timing["preopen_s"] + model.boot + spent
    start, _, remaining = b2._lifetime(record, now)
    b2._check_start(record, start)
    samples = record["submit_clock_samples"]
    now_utc = _utc(samples[-1]["utc"] if samples else record["t_open_utc"])
    grant_left = min(_expiry_mono(record, grant) - now, (_expiry(grant) - now_utc).total_seconds())
    require(grant_left >= 0, "expired V3 continuation")
    allowance = grant["host_allowance_s"]
    result = s.v3_boundary(_plans(grant, q, action), q, elapsed=elapsed, host_spent=host,
                           deadline_remaining=min(timing["deadline_s"] - elapsed, float(remaining), grant_left),
                           host_bound=allowance, host_limit=allowance, observed=model,
                           positions_verified=timing["positions_verified"])
    require(remaining >= _decimal_seconds(result["remaining_s"]), "insufficient provider time")
    return result


class _Protocol:
    """The same deterministic state transitions drive acquisition and sealed replay."""

    def __init__(self, grant, knots):
        self.grant, self.knots = grant, knots
        self.block, self.draw = grant["block"], grant["randomization_commitment"]
        self.opening = self.gains = self.action = self.probe_prefix = None
        self.state = ev.M2WindowState()
        self.trace = {}
        self.schedule = _plans(grant)[0]
        self.predictions = []
        self.partials = []

    def observe(self, q, rows):
        """Validate and freeze the request before projecting any permitted controller input."""
        opening = s.validate_v3_request(self.block, self.schedule, q, rows, opening=self.opening)
        events = []
        if self.block == L1:
            report = ev.evaluate_v3_l1_sweep(self.draw["opening_direction"], rows, self.knots,
                                             state=self.state, opening=self.opening, opening_medians=self.gains)
            self.partials.append(report)
            self.state = ev.M2WindowState(report["next_window"])
            self.gains = report["opening_medians"]
            self.opening = opening
            return dict(passed=report["passed"], sweep_sha256=digest(report)), events

        gate = None
        if q == 0:
            gate, self.state, self.opening = ev.evaluate_v3_l2_q0_gate(
                self.schedule, rows, self.knots, l1_open_last4_mean_e=self.grant["l1_open_last4_mean_e"])
            predictions = gate["predictions"]
            events.append(dict(event="q0_gate", request=q, gate=gate))
        else:
            predictions, self.state = ev.predict_m2_sequence(rows, self.knots, self.state)
            returned = [i for i, r in enumerate(rows) if r["label"].endswith("/return")]
            if returned:
                tag = rows[returned[0]]["label"]
                gate = ev.evaluate_v3_l2_return_gate(tag, [rows[i] for i in returned],
                                                     [predictions[i] for i in returned])
                events.append(dict(event="return_validated", request=q, tag=tag, gate=gate))
        self.predictions.extend(predictions)
        individual_failures = []
        bridge_eval._join(list(ev._illuminated(rows)), predictions, individual_failures)
        passed = (gate is None or gate["passed"]) and not individual_failures
        audit = dict(gate=gate, predictions=predictions, individual_failures=individual_failures, passed=passed)
        if not passed:
            return audit, events
        first = self.draw["probe_first"]
        if q == s.v3_l2_probe_prefix_index(first):
            self.probe_prefix = {"vis_3": rows[-1]["vis_3"]}
        elif q in (s.v3_l2_align_prefix_index(first), s.v3_l2_diagnostic_index(first)):
            diagnostic = q == s.v3_l2_diagnostic_index(first)
            arm = "probe" if diagnostic else "align"
            prefix = self.probe_prefix if diagnostic else rows[-1]
            trace = s.public_trace_v3(arm, prefix, rows[1] if diagnostic else None)
            events.append(dict(event="public_release", request=q, **trace))
            if diagnostic:
                events.append(dict(event="action_committed", request=q, ticks=trace["decision"]["ticks"]))
        return audit, events

    def published(self, item):
        """Apply only events that reached the durable log, in publication order."""
        if item["event"] == "public_release":
            self.trace[item["public"]["arm"]] = dict(public=item["public"], decision=item["decision"])
        elif item["event"] == "action_committed":
            self.action = item["ticks"]

    def advance(self, q):
        # The service batch is constructed only after publication and durable commitment.
        self.schedule = _plans(self.grant, q+1, self.action)[0]

    def result(self, record):
        requests = record["requests"]
        rows = [row for req in requests if req["csv_roundtrip_verified"] for row in req["rows"]]
        if len(requests) != len(self.schedule) or any("audit" not in req for req in requests):
            report = dict(complete=False, passed=False, failures=["Incomplete acquisition"],
                          partials=self.partials, predictions=self.predictions, loss_interval=[0., 1.])
            if self.block == L2 and "probe" in self.trace:
                expected = "A+" if self.draw["fault_sign"] == 1 else "A-"
                predicted = self.trace["probe"]["decision"]["classification"]
                report.update(expected_state=expected, predicted_state=predicted,
                              diagnostic_correct=predicted == expected)
            return report
        if self.block == L1:
            report = ev.evaluate_v3_l1_day(self.draw["opening_direction"], rows, self.knots)
            require(canonical(report["partials"]) == canonical(self.partials), "L1 partial replay mismatch")
        else:
            report = ev.evaluate_v3_l2_lock(
                self.schedule, rows, self.knots, fault_sign=self.draw["fault_sign"],
                probe_first=self.draw["probe_first"], committed_action=self.action,
                timings=record["timing"], public_trace=self.trace,
                l1_open_last4_mean_e=self.grant["l1_open_last4_mean_e"],
                l1_open_last4_mean_e_by_method=self.grant["l1_open_last4_mean_e_by_method"])
            require(canonical(report["predictions"]) == canonical(self.predictions), "L2 online replay mismatch")
        return report


def _rollback_event(fd, before, item):
    """Remove only the suffix from this failed append under the campaign lock."""
    entry = os.open("events.jsonl", os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(entry, "r+b") as stream:
        info = os.fstat(entry)
        if (not os.path.samestat(before, info) or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1 or info.st_size <= before.st_size):
            return
        stream.seek(before.st_size)
        line = canonical(item) + b"\n"
        if line.startswith(stream.read(len(line) + 1)):
            stream.truncate(before.st_size)
            os.fsync(entry)


def _append_event(fd, record, item) -> bool:
    """Keep a contiguous log, even if a write fails during flush or sync."""
    if record.get("event_log_truncated"):
        return False
    before = None
    try:
        before = os.stat("events.jsonl", dir_fd=fd, follow_symlinks=False)
        b2._write_event(fd, item)
        return True
    except OSError as exc:
        record["local_errors"][f"event_append_{item['event']}"] = b1._error_class(exc)
        record["event_log_truncated"] = True
        # If storage remains unavailable, readback will refuse acknowledgment.
        if before is not None:
            try:
                _rollback_event(fd, before, item)
            except OSError as rollback:
                record["local_errors"]["event_rollback"] = b1._error_class(rollback)
        return False


def _dispatch(record, q, wire, now, stamp, admission):
    return dict(event="dispatch", request=q, timestamp=now, utc=stamp, plan_digest=digest(wire),
                session_id=record["session_id"], retries=0, admission=admission)


def _verify_opening(record, grant):
    identity = record["session_id"]
    require(record["opening_invoked"] and _new_id(identity, record["preflight_transactions"])
            and record["session"] == b2._DEVICE and b1._opening_started(record)
            and b1._integer(record["opening_timing"]["duration_seconds"])
            and record["opening_timing"]["duration_seconds"] == CAP
            and record["opening_identity"].get("session_id") == identity
            and b1._identity_agrees(record["opening_identity"], identity)
            and not record["provider_deadline"].get("invalid_sources"), "unverified V3 opening")
    if grant["block"] == L2:
        _check_cross_day(b2._dates(record)["started_on_utc"], grant["l1_close_utc"], grant["l1_zurich_date"])


class _Run(b2._Run):
    """Use the pinned clock record, checkpoint and close-once primitives at the identical cap."""

    def __init__(self, adapter, grant, record, fd, cancel, knots):
        self.protocol = _Protocol(grant, knots)
        super().__init__(adapter, grant, record, fd, cancel, (self.protocol.schedule, None), knots)
        self.expiry = _expiry(grant)

    def _admit(self, q, at):
        return _admit_dispatch(self.record, self.grant, q, self.protocol.action, self.model, at)

    def _gate(self, req=None, min_work=0.):
        """Supply admission callbacks to the shared watchdog, including every rearm."""
        record, adapter = self.record, self.adapter
        booking = req is None
        samples = record["open_clock_samples" if booking else "submit_clock_samples"]

        def check(at):
            self._ready()
            previous = samples[-1]["utc"] if samples else record["preflight_utc" if booking else "t_open_utc"]
            checked = _utc(adapter.utc_now())
            require(at >= record["last_clock"] and checked >= _utc(previous), "reversed V3 gate clock")
            sample = dict(mono=at, utc=checked.isoformat())
            samples.append(sample)
            record["last_clock"] = at
            expiry = _expiry_mono(record, self.grant)
            require(at < expiry and checked < self.expiry, "expired V3 grant")
            if booking:
                _freshness(self.grant, checked)
                preopen = b2._preopen_span(record, at, checked)
                price = _admit_open(self.grant, preopen, checked, projected_left=expiry-at)
                last = at + (PREOPEN - preopen) + (CAP - price["remaining_s"])
                cutoff = record["deadline_ts"]
            else:
                q = req["request"]
                require(digest(self.batch.instructions) == req["wire_sha256"], "changed submission")
                admission = self._admit(q, at)
                start, _, remaining = b2._lifetime(record, at)
                b2._check_start(record, start)
                cutoff = min(record["deadline_ts"], at + float(remaining - _decimal_seconds(CLEANUP)))
                last = at + admission["host_left_s"]
                req["admission"] = admission
            cutoff = min(cutoff, expiry - CLEANUP)
            post = adapter.clock()
            require(at <= post <= last, "insufficient V3 entry time")
            if booking:
                post_adm = _admit_open(self.grant, b2._preopen_span(record, post, checked), checked,
                                       projected_left=expiry-post)
            else:
                post_adm = self._admit(q, post)
            terminal = adapter.clock()
            if not booking and terminal > post:
                # Recheck the provider bounds, then charge the check itself before entry.
                final = self._admit(q, terminal)
                verified, terminal = terminal, adapter.clock()
                require(0 <= terminal - verified <= min(final["host_left_s"], final["margin_s"]),
                        "insufficient V3 verification time")
            require(at <= post <= terminal <= last and terminal < cutoff and terminal + min_work <= cutoff
                    and terminal + b1._ENTRY_GUARD_S < expiry
                    and terminal - post <= min(post_adm["host_left_s"], post_adm["margin_s"]),
                    "insufficient V3 entry time")
            record["last_clock"] = sample["after"] = terminal
            self._ready()
            return terminal, cutoff

        def mark():
            self._ready()
            terminal, stamp = samples[-1]["after"], samples[-1]["utc"]
            if booking:
                record.update(opening_invoked=True, t_open_invoke=terminal, open_checked_utc=stamp, t0=terminal)
                record["timing"]["preopen_s"] = max(PREOPEN, b2._preopen_span(record, terminal, stamp))
                self.step = "open"
            else:
                req.update(t_send=terminal, t_send_utc=stamp, sample_count=len(samples))
                record["requests"].append(req)
                self.step = "request"

        def verify(after, armed, abs_cutoff, min_expiry):
            terminal, cutoff = check(after)
            cutoff = min(cutoff, abs_cutoff)
            remaining = min(min_expiry - terminal, armed - (terminal - after))
            if after + armed > cutoff or remaining <= 0 or remaining < min_work:
                return terminal, cutoff
            return None

        def before(at):
            terminal, cutoff = check(at)
            return mark, cutoff - terminal, min_work, verify

        return before

    def _open(self):
        record, adapter = self.record, self.adapter
        timing = record["timing"]
        self._ready()
        require(timing["positions_verified"], "V3 start positions unavailable")
        _admit_open(self.grant, timing["preopen_s"], record["preflight_utc"],
                    projected_left=_expiry_mono(record, self.grant) - record["t0"])
        adapter._before_open_invoke = self._gate()
        try:
            self.session = adapter.open_session(CHAMBER_ID, CONFIG, CAP)
        finally:
            adapter._before_open_invoke = None
            record.update(opening_identity=adapter._last_opening_identity, opening_timing=adapter._last_opening_timing)
            record["t_opening_received"], record["opening_received_utc"] = b1._record_receipt(
                record, "opening_received", adapter._last_opening_received,
                adapter._opening_clock_error, record["open_checked_utc"])
        self.step = "opening_identity"
        session = self.session
        opened = record["t_open"] = _sample(adapter, record, "open")
        record["t_open_utc"] = _sample_utc(adapter, record, "open_utc",
                                            previous=record["opening_received_utc"] or record["open_checked_utc"])
        timing["boot_s"] = b2._span(record["t0"], opened, record["open_checked_utc"], record["t_open_utc"])
        identity = session.session_id
        require(_new_id(identity, record["preflight_transactions"]), "reused V3 session")
        record["session_id"] = identity
        for key in b1._HANDLE_DEADLINES:
            if hasattr(session._session, key):
                value = getattr(session._session, key)
                if key == "deadline_remaining_s" and callable(value):
                    value = value()
                if key == "expires_at" and isinstance(value, datetime):
                    value = _utc(value).isoformat()
                record["handle_deadlines"][key] = value
        record["provider_deadline"] = b2._provider_deadline(record)
        adapter.cleanup_ts, adapter.deadline_ts, timing["deadline_s"] = b2._cutoffs(record)
        record.update(cleanup_ts=adapter.cleanup_ts, deadline_ts=adapter.deadline_ts)
        self._ready()
        require(not adapter._opening_watchdog_fired and timing["boot_s"] < s.V3_REQUEST_HARD_CAP_S,
                "opening watchdog")
        require(all((str(b1._config_version(session.config_version)) if key == "config_version"
                     else getattr(session, key)) == expected for key, expected in b2._DEVICE.items()),
                "changed V3 chamber")
        record["session"] = b2._DEVICE.copy()
        _verify_opening(record, self.grant)
        self.step = "admission"
        self.model = STRESS.observe(boot=timing["boot_s"])
        record["boot_admission"] = self._admit(0, opened)

    def _log(self, item):
        if not _append_event(self.fd, self.record, item):
            self.step = "event_log"
            raise OSError("V3 event append failed")

    def _submit(self, q):
        self.step = "admission"
        self._ready()
        record, adapter, protocol = self.record, self.adapter, self.protocol
        steps = protocol.schedule[q]
        price, _ = _price(steps, self.positions, self.model)
        wire = serialize(steps)
        self.batch = self.session.new_batch()
        for op, key, value in steps:
            if op == "SET":
                self.batch.set(key, value)
            else:
                require(op == "MSR", "invalid V3 command")
                self.batch.measure(key, 0)
        require(self.batch.instructions == wire, "changed V3 wire")
        now, stamp = self._checkpoint("dispatch")
        event = _dispatch(record, q, wire, now, stamp, self._admit(q, now))
        record["dispatches"].append(event)
        self._log(event)
        req = dict(request=q, response_received=False, t_recv=None, t_recv_utc=None, wire_sha256=digest(wire),
                   csv_roundtrip_verified=False, raw_filename=None, raw_sdk_sha256=None, schema=None,
                   rows=[], capture_persisted=False)
        adapter._before_submit_invoke = self._gate(req, price)
        adapter._last_csv_reader = None
        response = None
        try:
            response = adapter.submit_batch(self.batch, request_index=q, max_requests=self.grant["max_requests"],
                                            expected_wire_sha256=req["wire_sha256"])
            req["response_received"] = True
            req["t_recv"] = _sample(adapter, record, "receive", strict=True)
            req["t_recv_utc"] = _sample_utc(adapter, record, "receive_utc", previous=req["t_send_utc"])
            if req["t_recv_utc"] is not None:
                record["submit_clock_samples"].append(dict(mono=req["t_recv"], utc=req["t_recv_utc"]))
            self.step = "capture"
        finally:
            adapter._before_submit_invoke = None
            if "t_send" in req:
                _capture(self.fd, protocol.block, protocol.schedule, req, response, adapter._last_csv_reader, record)
                self._log(_raw_event(req))
        self._ready()
        require(req["csv_roundtrip_verified"], "unusable envelope")
        self.step = "receipt"
        wall = b2._request_wall(req)
        require(0 < wall < s.V3_REQUEST_HARD_CAP_S and b2._lifetime(record, req["t_recv"])[2] >= CLEANUP,
                "late V3 receipt")
        self.step = "validation"
        rates = req["observation"] = s.v3_derive_timing(protocol.schedule, q, req["rows"], wall, self.model)
        audit, events = protocol.observe(q, req["rows"])
        req["audit"] = audit
        req["t_evaluated"] = _sample(adapter, record, "evaluation")
        for item in events:
            self._log(item)
            protocol.published(item)
        self.step = "gate"
        require(audit["passed"], "failed V3 optical gate")
        protocol.advance(q)
        self.model = self.model.observe(**rates)
        self.step = "admission"
        req["t_release"], req["t_release_utc"] = self._checkpoint("release")
        req["continuation"] = self._admit(q+1, req["t_release"])


    def _recover(self):
        record, adapter = self.record, self.adapter
        adapter.deadline_ts = _sample(adapter, record, "recovery") + CLEANUP
        obs = record["recovery_observation"] = dict(active_sessions=None, wallet_credits=None,
                active_experiment_count=None, fresh_transactions=None, snapshot_at=None, snapshot_utc=None,
                errors={}, release_checks=[])
        previous = record["opening_received_utc"] or record["open_checked_utc"]
        try:
            wallet, active, experiments = b1._account_after(adapter)
            pair = b1._record_receipt(record, "recovery_snapshot_received", adapter._last_account_received,
                                     adapter._account_clock_error, previous)
            if pair != (None, None):
                obs["snapshot_received_at"], obs["snapshot_received_utc"] = pair
            obs.update(wallet_credits=wallet, active_sessions=[b1._session_observation(r) for r in active],
                       active_experiment_count=len(experiments), snapshot_at=_sample(adapter, record, "recovery_snapshot"),
                       snapshot_utc=_sample_utc(adapter, record, "recovery_snapshot_utc", previous=pair[1] or previous))
        except (Exception, KeyboardInterrupt) as exc:
            obs["errors"]["account_snapshot"] = b1._error_class(exc)
        try:
            obs["fresh_transactions"] = _fresh(record["preflight_transactions"], _transactions(adapter.transactions()))
        except (Exception, KeyboardInterrupt) as exc:
            obs["errors"]["transactions"] = b1._error_class(exc)
        obs["observed_anchor_at"] = _sample(adapter, record, "recovery_observed")
        obs["observed_utc"] = _sample_utc(adapter, record, "recovery_utc", previous=obs["snapshot_utc"] or previous)
        obs["observed_at"] = _sample(adapter, record, "recovery_decision")
        sid = _recovery_owner(record)
        if sid is not None:
            record["cleanup_session_id"] = sid
            self._close(lambda: adapter.stop_session(sid), inferred=True)

    def run(self):
        record = self.record
        try:
            self._open()
            for q in range(self.grant["max_requests"]):
                self._submit(q)
        except BaseException as exc:
            record["breach"] = self.step
            now = _sample(self.adapter, record, "failure")
            if self.session is None:
                event = record["interruption"] = b2._event(exc, "open", now - record["t0"])
                diagnostic = event["diagnostic"]
                refused = not record["opening_invoked"] or (
                    diagnostic["error_class"] == "UserError" and diagnostic["http_status"] in (400, 401, 402, 403, 409, 422))
                record.update(opening_refused=refused, opening_uncertain=not refused)
            elif self.step == "request":
                req = record["requests"][-1]
                fields = dict(error_class=b1._error_class(exc), local_elapsed_s=now-req["t_send"],
                              plan_digest=req["wire_sha256"])
                if isinstance(exc, b1._ProviderFailure):
                    fields.update(exc.fields)
                record["interruption"] = dict(phase="request", request=req["request"], diagnostic=fields)
            else:
                record["failure_class"] = b1._error_class(exc)
                if self.step == "opening_identity":
                    record["opening_uncertain"] = True
        finally:
            try:
                if self.session is not None and _new_id(self.session.session_id, record["preflight_transactions"]):
                    self._close(self.session.stop)
                elif record["opening_uncertain"]:
                    self._recover()
            finally:
                b1._postflight(self.adapter, record)
        record["timing"]["requests"] = b2._timing_entries(record, self.protocol.schedule)
        record["public_trace"] = self.protocol.trace
        record["committed_action"] = self.protocol.action


def _within_budget(record, grant):
    timing = record["timing"]
    charged = timing["preopen_s"] + max(timing["boot_s"], STRESS.boot)
    elapsed, host = b2._session_usage(record, len(record["requests"]),
                                      record["t_close_start"], record["t_close_start_utc"])
    return (0 <= host <= grant["host_allowance_s"] and charged + elapsed + timing["close_s"] <= timing["deadline_s"]
            and record["t_close_end"] <= min(record["cleanup_ts"], _expiry_mono(record, grant))
            and _utc(record["t_close_end_utc"]) <= _expiry(grant) and record["actual_close_s"] <= CLEANUP)


def _reports(record, protocol):
    grant, requests = protocol.grant, record["requests"]
    report, billing = protocol.result(record), _billing(record)
    persisted = all(r["capture_persisted"] for r in requests)
    complete = (persisted and not record.get("event_log_truncated") and len(requests) == grant["max_requests"]
                and all("continuation" in r for r in requests))
    technical = (complete and not record["clock_errors"] and not record["local_errors"]
                 and not record["deferred_interrupt"] and record["breach"] is None
                 and record["interruption"] is None and record["close_interruption"] is None
                 and record["t_close_invoke"] is not None and _within_budget(record, grant))
    gates = persisted and bool(report["passed"])
    # Report successful reproduction of a complete path independently of
    # the optical verdict. Publication also requires the sealed readback.
    replay = bool(complete and not record["clock_errors"])
    correct = report.get("diagnostic_correct")
    ready = bool(technical and gates and replay and billing["matched"] and (protocol.block == L1 or correct))
    public = dict(s.V3_HOLDS, **b2._dates(record), protocol=s.PROTOCOL_V3, block=protocol.block, frozen=True,
                  technical_passed=technical, rehearsal_gates_passed=gates, diagnostic_correct=correct,
                  committed_action=protocol.action, replay_passed=replay, escalation_ready=ready, passed=ready,
                  reconciled=billing["matched"], opening_refused=record["opening_refused"],
                  opening_uncertain=record["opening_uncertain"], gross_reserved=CAP, retries=0,
                  planned=grant["max_requests"], attempted=len(requests),
                  received=sum(r["response_received"] for r in requests))
    if protocol.block == L2 and "probe" in protocol.trace:
        public.update(expected_state=report["expected_state"], predicted_state=report["predicted_state"])
    return public, report, billing


def _intent(grant, record):
    return dict(_GENESIS, block=grant["block"], frozen=True, attempts=1, gross_reserved=CAP,
                campaign_dir=grant["campaign_dir"], output_dir=grant["output_dir"],
                grant_sha256=grant["grant_sha256"], intent_utc=record["preflight_utc"],
                wallet_before=record["wallet_before"], transaction_sha256=digest(record["preflight_transactions"]),
                preflight_transaction_ids_sha256=digest(_ids(record["preflight_transactions"])))


def _intent_event(intent):
    return dict(event="intent", when=intent["intent_utc"], intent_sha256=digest(intent))


def _bundle_files(record):
    """Include any unverified bytes left on disk by a failed capture."""
    names = _FILES | {r["raw_filename"] for r in record["requests"] if r["capture_persisted"]}
    names.update(r["capture_artifact"] for r in record["requests"] if "capture_artifact" in r)
    return names


def _manifest(fd, record, intent, protocol):
    names = _bundle_files(record)
    # On a stopped run, never present an unrealized remedy as the chosen path.
    schedule = protocol.schedule[:len(record["dispatches"])]
    return dict(protocol=s.PROTOCOL_V3, block=protocol.block, intent_sha256=digest(intent),
                paired_context_draw=protocol.draw["paired_context_draw"],
                calendar_policy_sha256=digest(protocol.grant["calendar_policy"]),
                sha256={name: _sha(_read_at(fd, name)) for name in names}, dependencies=record["dependencies"],
                schedule=schedule, wire=[serialize(step) for step in schedule],
                frames=s.v3_frame_map(protocol.block, schedule), committed_action=protocol.action,
                compatible_plans=_plans(protocol.grant, len(record["requests"]), protocol.action),
                primary="M2_roll16", shadows=["M1_open16", "raw_v1"], window=s.M2_WINDOW, phase=s.PHASE,
                references=[s.VIS1_REF, s.IR1_REF], support=s.SUPPORT, s1_config=s.S1_CONFIG,
                target=s.TARGET, scale=s.SCALE, health=s.HEALTH, gamma=s.GAMMA,
                thresholds=dict(encoder_consistency_deg=s.ENCODER_CONSISTENCY_TOLERANCE_DEG,
                                individual=.04, aggregate=.01, sensitivity=.01, drift=.03,
                                health=.05, wall_s=s.V3_REQUEST_HARD_CAP_S))


def _final_state(intent, record, public, report, billing, manifest):
    receipt = dict(intent, **public, wallet_after=billing["wallet_after"], session_id=billing["session_id"],
                   postflight_transaction_ids_sha256=billing["postflight_transaction_ids_sha256"],
                   open_last4_mean_e=report.get("open_last4_mean_e"), manifest_sha256=digest(manifest),
                   open_last4_mean_e_by_method=report.get("open_last4_mean_e_by_method"),
                   paired_context_draw=manifest["paired_context_draw"],
                   calendar_policy_sha256=manifest["calendar_policy_sha256"],
                   timing_sha256=digest(record["timing"]), evaluation_sha256=digest(report),
                   private_sha256=digest(record), billing_sha256=digest(billing))
    return dict(receipt, receipt_sha256=digest(receipt))


def _seal(fd, intent, record, protocol, cancel):
    record["deferred_interrupt"] |= cancel["interrupted"]
    cancel["sealed"] = True
    _append_event(fd, record, b2._closed_event(record, _billing(record)))
    public, report, billing = _reports(record, protocol)
    for name, value in ((_PRIVATE, record), (_EVALUATION, report), (_BILLING, billing), (_PUBLIC, public)):
        _write_at(fd, name, canonical(value))
    manifest = _manifest(fd, record, intent, protocol)
    _write_at(fd, _MANIFEST, canonical(manifest))
    return _final_state(intent, record, public, report, billing, manifest)


def _verify_clocks(record, grant):
    """Bind preflight, invocation, receipt, provider and cleanup clocks to their source observations."""
    timing = record["timing"]
    inspection = b1._check_device(record["inspection"])
    positions = b1._position_evidence(grant, inspection)
    require(record["start_positions_evidence"] == positions and positions["effective_positions_verified"]
            and record["cross_host_skew_s"] == grant["cross_host_skew_s"]
            and timing["positions_verified"] is True and timing["synthetic"] is False
            and timing["fresh"] is True and timing["ambiguous"] is False
            and record["t_start"] <= record["login_end"] <= record["t_preflight"] <= record["t0"],
            "changed preflight")
    _admit_open(grant, record["t_preflight"] - record["t_start"], record["preflight_utc"])
    if record["opening_invoked"]:
        previous, utc = record["t_preflight"], _utc(record["preflight_utc"])
        expiry = _expiry(grant)
        cutoff = b1._project(expiry, previous, utc)
        for point in record["open_clock_samples"]:
            stamp = _utc(point["utc"])
            require(previous <= point["mono"] <= point["after"] and stamp >= utc, "reversed booking clocks")
            _freshness(grant, stamp)
            cutoff = min(cutoff, b1._project(expiry, point["mono"], stamp))
            for at in (point["mono"], point["after"]):
                _admit_open(grant, b2._preopen_span(record, at, stamp), stamp, projected_left=cutoff-at)
            previous, utc = point["after"], stamp
        require(record["open_clock_samples"] and record["t0"] == record["t_open_invoke"] == previous
                and utc == _utc(record["open_checked_utc"])
                and timing["preopen_s"] == max(PREOPEN, b2._preopen_span(record, previous, utc)),
                "changed booking clocks")
    if record["t_open"] is not None:
        require(timing["boot_s"] == b2._span(record["t0"], record["t_open"], record["open_checked_utc"],
                                              record["t_open_utc"]), "changed boot duration")
    if record["t_close_end"] is not None:
        duration = b2._span(record["t_close_start"], record["t_close_end"],
                            record["t_close_start_utc"], record["t_close_end_utc"])
        require(record["actual_close_s"] == duration and timing["close_s"] == max(CLEANUP, duration),
                "changed cleanup duration")
    if record["provider_deadline"] is not None:
        require(canonical(record["provider_deadline"]) == canonical(b2._provider_deadline(record))
                and (record["cleanup_ts"], record["deadline_ts"], timing["deadline_s"]) == b2._cutoffs(record),
                "changed provider deadlines")
    if record["requests"] or "boot_admission" in record:
        _verify_opening(record, grant)
    if "cleanup_session_id" in record:
        require(_recovery_owner(record) == record["cleanup_session_id"], "changed recovery owner")


def _verify_trace(fd, record, grant, knots, intent):
    """Reconstruct events, using only clock anchors and decisions already observed at each boundary."""
    _verify_clocks(record, grant)
    protocol = _Protocol(grant, knots)
    requests, dispatches = record["requests"], record["dispatches"]
    require(len(requests) <= len(dispatches) <= min(len(requests)+1, grant["max_requests"]),
            "unbound dispatches")
    truncated = record.get("event_log_truncated", False)
    errors = {key.removeprefix("event_append_"): value for key, value in record["local_errors"].items()
              if key.startswith("event_append_")}
    require(type(truncated) is bool and len(errors) == int(truncated)
            and all(b1._clean_text(value, 128) for value in errors.values()), "unbound V3 event failure")
    failed = next(iter(errors), None)
    stopped = failed not in (None, "closed")
    require(stopped == (record["breach"] == "event_log") and (not stopped or dispatches),
            "changed V3 event stop")
    events = [_intent_event(intent)]
    model = STRESS.observe(boot=record["timing"]["boot_s"])
    samples = record["submit_clock_samples"]
    prefix = dict(record, submit_clock_samples=[], t_close_start=None, t_close_start_utc=None,
                  t_close_invoke=None, t_close_invoke_utc=None)
    cursor, previous = 0, record["t_open"]
    previous_utc = record["t_open_utc"]

    def consume(mono, utc, *, gate=False):
        nonlocal cursor, previous, previous_utc
        sample = samples[cursor]
        expected = dict(mono=mono, utc=utc)
        if gate:
            expected["after"] = sample["after"]
        require(sample == expected and previous <= mono <= sample.get("after", mono)
                and _utc(utc) >= _utc(previous_utc), "unbound V3 clock sample")
        previous, previous_utc = sample.get("after", mono), utc
        cursor += 1
        prefix["submit_clock_samples"] = samples[:cursor]

    def price(q, now):
        return _admit_dispatch(prefix, grant, q, protocol.action, model, now)

    if "boot_admission" in record or dispatches:
        require(canonical(record["boot_admission"]) == canonical(price(0, previous)), "changed boot admission")
    for q, event in enumerate(dispatches):
        halted = stopped and q + 1 == len(dispatches)
        now, stamp = event["timestamp"], event["utc"]
        consume(now, stamp)
        wire = serialize(protocol.schedule[q])
        expected = _dispatch(record, q, wire, now, stamp, price(q, now))
        require(canonical(event) == canonical(expected), "changed V3 dispatch")
        events.append(expected)
        if q == len(requests):
            require(record["breach"] is not None, "missing send")
            break
        req = requests[q]
        count = req["sample_count"]
        require(type(req["request"]) is int and req["request"] == q and cursor < count <= len(samples)
                and req["wire_sha256"] == digest(wire), "changed V3 request")
        for point in samples[cursor:count]:
            consume(point["mono"], point["utc"], gate=True)
            admission = price(q, point["mono"])
            final = price(q, point["after"])
            require(point["after"] <= point["mono"] + admission["host_left_s"]
                    and min(final["host_left_s"], final["margin_s"]) >= 0, "invalid V3 terminal admission")
        require(req["t_send"] == point["after"] and req["t_send_utc"] == point["utc"]
                and canonical(req["admission"]) == canonical(admission), "changed send admission")
        _verify_raw(fd, protocol.block, protocol.schedule, req)
        if not req["capture_persisted"]:
            require(q + 1 == len(dispatches) and record["breach"]
                    and record["local_errors"].get(f"capture_req{q}") == req["capture_io_error"],
                    "unbound V3 capture failure")
        events.append(_raw_event(req))
        if halted:
            require("t_release" not in req and "continuation" not in req
                    and (failed != events[-1]["event"] or "audit" not in req), "continued after V3 event failure")
        if req["response_received"] and req["t_recv_utc"] is not None:
            consume(req["t_recv"], req["t_recv_utc"])
        if "audit" in req:
            wall = b2._request_wall(req)
            require(req["csv_roundtrip_verified"] and 0 < wall < s.V3_REQUEST_HARD_CAP_S
                    and req["t_send"] < req["t_recv"] <= req["t_evaluated"] <= record["t_close_start"]
                    and b2._lifetime(prefix, req["t_recv"])[2] >= CLEANUP, "late receipt")
            rates = s.v3_derive_timing(protocol.schedule, q, req["rows"], wall, model)
            audit, releases = protocol.observe(q, req["rows"])
            require(canonical(audit) == canonical(req["audit"]) and rates == req["observation"],
                    "changed V3 gate or observations")
            for item in releases:
                events.append(item)
                if halted and item["event"] == failed:
                    break
                protocol.published(item)
            if audit["passed"] and not halted:
                protocol.advance(q)
            model = model.observe(**rates)
            if "t_release" in req:
                require(audit["passed"] and req["t_evaluated"] <= req["t_release"] <= record["t_close_start"],
                        "unqualified release")
                consume(req["t_release"], req["t_release_utc"])
            if "continuation" in req:
                require(audit["passed"] and canonical(req["continuation"]) == canonical(price(q+1, req["t_release"])),
                        "changed continuation")
        if q+1 < len(dispatches) or not record["breach"]:
            require(req.get("audit", {}).get("passed") and "continuation" in req, "unqualified dispatch")
    require((cursor == len(samples) or record["breach"]) and protocol.action == record["committed_action"]
            and canonical(protocol.trace) == canonical(record["public_trace"])
            and canonical(record["timing"]["requests"]) == canonical(b2._timing_entries(record, protocol.schedule)),
            "changed V3 path or timing")
    if not stopped:
        events.append(b2._closed_event(record, _billing(record)))
    if truncated:
        # Only the failed final append may be absent. No earlier line may be
        # shortened, skipped or replaced, and there can be no later appends.
        require(events.pop()["event"] == failed, "changed V3 failed append")
    require(_read_at(fd, "events.jsonl") == b"".join(canonical(item) + b"\n" for item in events),
            "changed V3 event log")
    return protocol


def _private_files(fd, names):
    b2._private_mode(fd, 0o700)
    for name in names:
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.geteuid()
                and stat.S_IMODE(info.st_mode) == 0o600, "unsafe V3 file")


def _verify_bundle(output_dir, campaign_dir, *, required_block=None, pending=None):
    root, output = _campaign_root(campaign_dir), Path(output_dir).absolute()
    require(output.parent == root and b1._safe_segment(output.name), "unbound V3 evidence directory")
    with _directory(root) as campaign, _directory(output) as fd, localcontext(b1._BRIDGE_CONTEXT):
        transitions = _TRANSITIONS if pending is None else _TRANSITIONS - {"transition-1.committed"}
        require(os.path.samestat(os.stat(output.name, dir_fd=campaign, follow_symlinks=False), os.fstat(fd))
                and set(os.listdir(campaign)) == transitions | {"campaign.lock", output.name}, "changed authority")
        _private_files(campaign, transitions | {"campaign.lock"})
        _private_files(fd, os.listdir(fd))
        if pending is None:
            first, last, _ = b1._transition_pair(campaign)
        else:
            first, last = _read_at(campaign, "transition-0.json"), _read_at(campaign, "transition-1.json")
            require(last == pending, "changed pending V3 receipt")
        grant = json.loads(_read_at(fd, _GRANT), object_pairs_hook=b1._unique)
        record = json.loads(_read_at(fd, _PRIVATE), object_pairs_hook=b1._unique)
        require(_read_at(fd, _GRANT) == canonical(grant) and _read_at(fd, _PRIVATE) == canonical(record)
                and grant["campaign_dir"] == str(root) and grant["output_dir"] == output.name
                and (required_block is None or grant["block"] == required_block), "unbound V3 record")
        require(set(os.listdir(fd)) == _bundle_files(record) | {_MANIFEST}, "changed V3 file inventory")
        validate_v3_grant(grant, now_utc=record["preflight_utc"])
        knots = _predecessor(grant)
        _prior(grant, record["preflight_transactions"])
        require(record["wallet_before"] == grant["expected_initial_wallet"], "changed wallet")
        intent = _intent(grant, record)
        require(first == canonical(b1._transition(_GENESIS, intent)), "changed V3 intent")
        protocol = _verify_trace(fd, record, grant, knots, intent)
        manifest = _manifest(fd, record, intent, protocol)
        require(_read_at(fd, _MANIFEST) == canonical(manifest), "changed V3 custody")
        public, report, billing = _reports(record, protocol)
        for name, value in ((_PUBLIC, public), (_EVALUATION, report), (_BILLING, billing)):
            require(_read_at(fd, name) == canonical(value), "V3 result does not reproduce")
        final = _final_state(intent, record, public, report, billing, manifest)
        require(last == canonical(b1._transition(intent, final)), "changed V3 receipt")
        return public, final


def verify_v3_sealed_bundle(output_dir, campaign_dir):
    """Rebuild the decision offline, including its predecessor where applicable."""
    return _verify_bundle(output_dir, campaign_dir)[0]


def l1_reference(output_dir, campaign_dir):
    """Only a verified full, reconciled L1 can advance the wallet and page anchor."""
    public, state = _verify_bundle(output_dir, campaign_dir, required_block=L1)
    require(public["passed"] and public["reconciled"] and public["replay_passed"], "L1 did not qualify")
    return dict(l1_campaign_dir=str(_campaign_root(campaign_dir)), l1_output_dir=str(Path(output_dir).absolute()),
                l1_receipt_sha256=state["receipt_sha256"],
                l1_postflight_ids_sha256=state["postflight_transaction_ids_sha256"],
                l1_wallet_after=state["wallet_after"], l1_close_utc=public["completed_utc"],
                l1_zurich_date=public["zurich_date"], l1_open_last4_mean_e=state["open_last4_mean_e"],
                l1_open_last4_mean_e_by_method=state["open_last4_mean_e_by_method"],
                l1_paired_context_draw=state["paired_context_draw"],
                l1_calendar_policy_sha256=state["calendar_policy_sha256"])


def execute_v3_live(grant_path, *, campaign_dir=None, adapter_factory=None, expected_grant=None):
    """Consume exactly one separately authorized block. All local checks precede provider construction."""
    grant = read_v3_grant(grant_path)
    require(expected_grant is None or canonical(grant) == canonical(expected_grant), "changed operator grant")
    knots = verify_v3_offline_preflight(grant)
    journal = V3AuthorityJournal(campaign_dir or grant["campaign_dir"])
    require(str(journal.root) == grant["campaign_dir"], "unapproved campaign")
    with journal.locked(), localcontext(b1._BRIDGE_CONTEXT):
        journal.check_unused(grant["output_dir"])
        validate_v3_grant(grant)
        start = _elapsed_clock()
        adapter = (adapter_factory or LiveV3ChamberAdapter)()
        require(isinstance(adapter, LiveV3ChamberAdapter), "stock V3 transport required")
        login_end = _elapsed_clock()
        _freshness(grant, _utc(adapter.utc_now()))
        try:
            account = adapter.account_snapshot()
            wallet = account["wallet_credits"]
            require(b1._integer(wallet) and wallet == grant["expected_initial_wallet"]
                    and account["active_sessions"] == [] and account["active_experiments"] == [], "unavailable account")
            prior = _prior(grant, _transactions(adapter.transactions()))
            inspection = b1._check_device(adapter.inspect_chamber(CHAMBER_ID, CONFIG))
        except Exception:
            raise PermissionError("V3 provider preflight failed") from None
        checked, when = adapter.clock(), _utc(adapter.utc_now())
        require(all(map(finite, (start, login_end, checked))) and start <= login_end <= checked,
                "invalid V3 login clock")
        validate_v3_grant(grant, now_utc=when)
        _admit_open(grant, checked-start, when)
        positions = b1._position_evidence(grant, inspection)
        require(positions["effective_positions_verified"], "unverified initial positions")
        record = dict(t_start=start, login_end=login_end, last_clock=checked, t_preflight=checked,
                      preflight_utc=when.isoformat(), preflight_transactions=prior, inspection=inspection,
                      start_positions_evidence=positions, cross_host_skew_s=grant["cross_host_skew_s"],
                      wallet_before=wallet, dependencies=_stack(), local_errors={}, clock_errors=[],
                      deferred_interrupt=False)
        cancel = dict(interrupted=False, sealed=False)
        with journal.output(grant["output_dir"]) as fd, b1._defer_sigint(cancel):
            intent = _intent(grant, record)
            _write_at(fd, _GRANT, canonical(grant))
            _write_at(fd, "events.jsonl", canonical(_intent_event(intent)) + b"\n")
            journal.begin_v3(intent)
            runner = _Run(adapter, grant, record, fd, cancel, knots)
            runner.run()
            final = _seal(fd, intent, record, runner.protocol, cancel)
            journal.finish(intent, final)
        return verify_v3_sealed_bundle(journal.root / grant["output_dir"], journal.root)
