"""Single-use B2-r2 transport and offline receipt verifier. Only execution constructs a provider."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager, suppress
import csv
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
import types
from zoneinfo import ZoneInfo

import pandas as pd

_PANDAS_MAJOR = int(pd.__version__.split(".", 1)[0])

from . import bridge_ledger, bridge_replay, live_b1_transport as b1
from .bridge_b255 import (
    ECHO_TOLERANCE, HOLDS, PROTOCOL, ROW_METADATA, STANDARD_COLUMNS, canonical, digest, finite as _bridge_finite,
    frame_map, plans, require, validate_request,
)
from .bridge_eval import day_digest, evaluate_day, evaluate_sweep, load_knots
from .bridge_timing import BASE, CLEANUP, PREOPEN, STRESS, Profile, _price, derive_timing, host_allowance, serialize
from .live_b1_transport import (
    CHAMBER_ID, CHAMBER_MODE, CHAMBER_MODEL, CODEBASE_VERSION, CONFIG, CONFIG_VERSION,
    EXECUTABLE_BUNDLE_SHA256, INACTIVE_BRIDGE_LEDGER_SHA256, P0_CLOSURE_SHA256,
    P1_INACTIVE_SHA256, REVIEWED_OFFLINE_COMMIT, REVIEWED_OFFLINE_MANIFEST_SHA256, SDK_VERSION,
    _decimal_seconds, _defer_sigint, _directory, _exact_decimal, _floor_utc, _identifier,
    _integer, _json_timestamp, _limit, _opening_started, _project, _read_at, _read_path,
    _safe_segment, _sample, _sample_utc, _sdk_boundary, _sdk_csv_evidence, _transaction_ids,
    _transactions, _transition, _unique, _utc, _utc_epoch, _write_at, finite,
)
from .p0_closure import ARCHIVE_DIR, C3_V5_ARCHIVE_DIR, PILOT_DIR, SESSION_ID

# Historical charges and the superseded proposal are independent of the new booking.
FROZEN_TURN26_CAP_S = 110
_B2_ATTEMPT_1_CHARGE = 110
_TURN55_EXCEPTION_ID = "TRACKB-BRIDGE-B255-B2-R2-GROSS-EXCEPTION-v1"
_TURN55_BUDGET = dict(previous_gross=290, incremental_gross=110, through_b2_r2=400,
                      original_through_b2=200, original_ceiling=400, projected_through_b4=600)
TURN55_B2_R2_REF_SHA256 = "a3ec7ec566d2bf7bcc8a666e5b2cdbc618e943838a9a11642c4ed0c7e227d43c"
TURN57_B2_R2_110S_COMMIT = "fe767f43f09952f91b41b9969c69e96e17817561"

GRANT_VERSION = "b2_r2_120s_live_grant_v1"
BLOCK = "B2"
B2_GROSS_CAP = 120
EXPECTED_INITIAL_WALLET = 390
MIN_WALLET_AFTER = 270
B2_REQUEST_HARD_CAP_S = 54.
_MAX_ABS_NTP_OFFSET_S = .15
B2_BUDGET_EXCEPTION_ID = "TRACKB-BRIDGE-B255-B2-R2-120S-GROSS-EXCEPTION-v1"
COLD_START_POLICY = "cold_boot_safe_120s_superseding_warm_standard_v1"
_BUDGET = dict(previous_gross=290, incremental_gross=B2_GROSS_CAP, through_b2_r2=410,
               original_through_b2=200, original_ceiling=400, projected_through_b4=610)
TURN58_EFFECTIVE_REF_SHA256 = "5d71e25226d12c0b575eef6637a084f7eb18357023d1e08f4b65503c26900494"
_CAMPAIGN_NAME = "bridge_b255_live_b2_r2"
DEFAULT_CAMPAIGN_DIR = PILOT_DIR / _CAMPAIGN_NAME
_CODE_ROOT = Path(__file__).absolute().parents[3]
_CODE = ("src/hegel_machine/track_b/live_b2_transport.py", "scripts/track_b/run_b2_live.py")
_CALIBRATION = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
_TURN52_FILE = "docs/track_b/TRACKB_TURN52_B1_PREDECESSOR.json"
B1_LIVE_PREDECESSOR_PATH = _CODE_ROOT / _TURN52_FILE
B1_LIVE_PREDECESSOR_SHA256 = "7d7a6cb851008eb5e73b0cbebacaf680671b89a6f36ae18c506f7b4fa8ec2c8c"
B2_ATTEMPT_1_PREDECESSOR_PATH = _CODE_ROOT / "docs/track_b/TRACKB_TURN55_B2_PREDECESSOR.json"
B2_ATTEMPT_1_PREDECESSOR_SHA256 = "e54fdd4d4d43169ba41699e832025c95f426c0f197441d960664f6562e12ad87"
B2_ATTEMPT_1_COMMIT = "e005c93c63785bb8ed5466abfc50df70bd94d0c2"
B2_ATTEMPT_1_SESSION_ID = "b1d5b581-4323-4d42-adae-5b72d37a7836"
_B2_ATTEMPT_1_IDS_SHA256 = "c90f87966da2408f1e83f64ec15ac99114d2c521a65a13ea6f1710c8d19d2084"
_B2_ATTEMPT_1_CODE = {
    _CODE[0]: "c598a3a3f253f1012babeb00caceeca13af7b6dd4cca7b1b36850aea12d03390",
    _CODE[1]: "dda76b26f5f63bc8a0a6a822f16551e8921ef68eee3df48b836290fb7fdaff25",
}
_SESSION_POLICY = dict(frozen_turn26_cap_s=FROZEN_TURN26_CAP_S, session_cap_s=B2_GROSS_CAP,
                       cold_start_policy=COLD_START_POLICY)
_SUPERSESSION = dict(
    b1_live_predecessor_sha256=B1_LIVE_PREDECESSOR_SHA256,
    b2_attempt_1_predecessor_sha256=B2_ATTEMPT_1_PREDECESSOR_SHA256,
    b2_attempt_1_commit=B2_ATTEMPT_1_COMMIT,
    turn55_b2_r2_reference_sha256=TURN55_B2_R2_REF_SHA256,
    turn58_effective_reference_sha256=TURN58_EFFECTIVE_REF_SHA256,
    superseded_budget_exception_id=_TURN55_EXCEPTION_ID, budget_exception_id=B2_BUDGET_EXCEPTION_ID,
    **_SESSION_POLICY,
)
ACCEPTED_B1_R2_COMMIT = "3d2fba492157b7a2e67cd1592cae1d008f0a6059"
B1_LIVE_TRANSPORT_SHA256 = "e4c336fef319eedc4d71427f6a48f962e4576ac88d717c5fd43a2f2244170b11"
B1_RUN_CLI_SHA256 = "fb88188cde7f984913776afdd8205c16910b6a9f63e60924ce56a87c9a82704f"
_B1_CODE = {"src/hegel_machine/track_b/live_b1_transport.py": B1_LIVE_TRANSPORT_SHA256,
            "scripts/track_b/run_b1_live.py": B1_RUN_CLI_SHA256}
_ATTEMPTS = (
    ("attempt_1_clock_skew_abort", "bridge_b255_live_b1", "63d78c6f-d57f-42f8-b8e4-a3f53466a521"),
    ("attempt_2_b1_r2_pass", "bridge_b255_live_b1_r2", "8e8e2dd6-613a-4db5-a055-6590a4165289"),
)
B2_PLAN_SHA256 = "7e87b71173147cf4b61361108003c1ef6991a19e49dd81d1b99e202322ca958e"
B2_WIRE_LIST_SHA256 = "c53044fe19ce5ab66ffeca369cd12d8fc1063ef337db8b46e2c485d112555b3a"
B2_REQUEST_WIRE_SHA256S = (
    "c4eac4273e1c3c8cc53412d403a904b6422b499da7374ad69a399376269f46c4",
    "908607b56a8805c5e27bb81cf923bea787fe5af66936877f504be3a757ac33dc",
)
B2_REQ0_WIRE_SHA256, B2_REQ1_WIRE_SHA256 = B2_REQUEST_WIRE_SHA256S
B2_REQUEST_ROW_COUNTS = (176, 160)
B2_FRAME_MAP_SHA256 = "0bf72ba9eb11a57355c7cf28ea074be8e125d9c4daa3a9b36c5bcf082f0c5121"
CALIBRATION_SHA256 = "d83719566d5dd9c0d937dbd466f3b9abb8bd01d16554715065df4f89690738ae"
_HOLDS = dict(HOLDS, b3_held=True, b4_held=True, p1_held=True)
_DEVICE = dict(chamber_id=CHAMBER_ID, config=CONFIG, config_version=CONFIG_VERSION,
               model=CHAMBER_MODEL, codebase_version=CODEBASE_VERSION)
_FIXED = dict(
    version=GRANT_VERSION, bridge_protocol="TRACKB-BRIDGE-B255-v1", block=BLOCK, authorized=True,
    reviewed_offline_commit=REVIEWED_OFFLINE_COMMIT,
    reviewed_offline_manifest_sha256=REVIEWED_OFFLINE_MANIFEST_SHA256,
    inactive_bridge_ledger_sha256=INACTIVE_BRIDGE_LEDGER_SHA256,
    executable_bundle_sha256=EXECUTABLE_BUNDLE_SHA256,
    p0_closure_sha256=P0_CLOSURE_SHA256, p1_inactive_sha256=P1_INACTIVE_SHA256,
    **_SUPERSESSION, accepted_b1_r2_commit=ACCEPTED_B1_R2_COMMIT,
    b1_live_code_sha256=_B1_CODE, plan_sha256=B2_PLAN_SHA256, wire_list_sha256=B2_WIRE_LIST_SHA256,
    request_wire_sha256s=list(B2_REQUEST_WIRE_SHA256S), frame_map_sha256=B2_FRAME_MAP_SHA256,
    calibration_sha256=CALIBRATION_SHA256,
    **_DEVICE, mode=CHAMBER_MODE, sdk_version=SDK_VERSION,
    expected_initial_wallet=EXPECTED_INITIAL_WALLET, permitted_gross=B2_GROSS_CAP,
    min_wallet_after=MIN_WALLET_AFTER, max_bookings=1, max_requests=2, max_retries=0,
    allow_purchases=False, allow_reserve=False, allow_transfers=False, allow_refund_reuse=False,
    allow_successors=False,
)
_VARIABLE = {
    "operator_authorization_ref", "live_b2_code_sha256", "host_allowance_s", "cross_host_skew_s",
    "output_dir", "campaign_dir", "approved_transport_commit", "budget_exception_acknowledged",
    "budget_exception_evidence", "provider_limits_confirmed", "provider_limits_evidence",
    "readback_and_start_positions_confirmed", "readback_and_start_positions_evidence",
    "host_ntp_sync_confirmed", "host_ntp_sync_evidence", "expires_utc", "grant_sha256",
}


def _sha(raw):
    return sha256(raw).hexdigest()


def compute_live_b2_code_hashes():
    return {name: _sha(_read_path(_CODE_ROOT / name)) for name in _CODE}


def build_b2_grant_template(*, operator_authorization_ref="", expires_utc="", output_dir="b2",
                            host_allowance_s=1., cross_host_skew_s=0., campaign_dir=None,
                            provider_limits_evidence="", budget_exception_evidence=""):
    template = dict(json.loads(canonical(_FIXED)), authorized=False,
                    operator_authorization_ref=operator_authorization_ref, expires_utc=expires_utc,
                    campaign_dir=str(Path(campaign_dir or DEFAULT_CAMPAIGN_DIR).resolve()), output_dir=output_dir,
                    live_b2_code_sha256=compute_live_b2_code_hashes(), approved_transport_commit="",
                    host_allowance_s=host_allowance_s, cross_host_skew_s=cross_host_skew_s,
                    budget_exception_acknowledged=False, budget_exception_evidence=budget_exception_evidence,
                    provider_limits_confirmed=False, provider_limits_evidence=provider_limits_evidence,
                    host_ntp_sync_confirmed=False, host_ntp_sync_evidence={},
                    readback_and_start_positions_confirmed=False, readback_and_start_positions_evidence="")
    return dict(template, grant_sha256=digest(template))


def _affirmative(text, *patterns):
    return (b1._affirmative(text, patterns)
            and not re.search(r"[?]|\b(?:maybe|possibly|may|might|could|unsure|uncertainty|tentative|likely|"
                              r"unresolved|awaiting|doubt(?:s|ful)?|provisional|conditional|partially|neither|nor|"
                              r"prohibit(?:s|ed)?|revoked|invalidated|unaccepted|disallowed|forbidden|"
                              r"refuses|declines|rejects|denies|tbd)\b", text, re.I))


def _budget_evidence(text):
    if not _affirmative(text, r"\b290\b", r"\b120\b", r"\b410\b", r"\b210\b",
                        r"\b200\b", r"\b400\b", r"\b10\b", r"\b610\b"):
        return False
    gross = re.search(r"\bgross\b", text, re.I) and re.search(r"\bexception\b", text, re.I)
    return bool(gross or _affirmative(text, r"\bappend[- ]only\b", r"\bfrozen\b", r"\bledger\b"))


def _provider_evidence(text):
    if (not _affirmative(text, r"\b(?:2|two)\s+(?:sequential|consecutive)\s+requests\b",
                         r"(?<!\.)\b120\s*(?:s|sec(?:ond)?s?)\b")
            or re.search(r"\b110(?:\.0+)?\s*-?\s*(?:s|sec(?:ond)?s?)\b", text, re.I)):
        return False
    # Bind the row and MSR bounds to their respective operation counts.
    sections = re.split(r"\b(\d+)\s*(?:ops|operations)\b", text, flags=re.I)
    if sections[1::2] != ["93", "91"]:
        return False
    for section, rows, group in zip(sections[2::2], B2_REQUEST_ROW_COUNTS, (16, 12), strict=True):
        if not (re.search(rf"\b{rows}\s*rows\b", section, re.I)
                and re.search(rf"\bMSR(?:\s+(?:groups?|rows?))?\s*(?:(?:of )?(?:up to|max(?:imum)?"
                              rf"(?: of)?|<=|≤|=|:))?\s*{group}\b|\b{group}[- ]rows? MSR\b", section, re.I)):
            return False
    return True


def _campaign_root(path):
    root = Path(path).absolute()
    require(".." not in root.parts and root.resolve() == root and root != PILOT_DIR
            and (not root.is_relative_to(PILOT_DIR) or root == DEFAULT_CAMPAIGN_DIR)
            and not any(root.is_relative_to(p) for p in (ARCHIVE_DIR, C3_V5_ARCHIVE_DIR)),
            "historical or redirected B2 campaign directory")
    return root


def _check_freshness(grant, now):
    observed = grant["host_ntp_sync_evidence"]["observed_utc"]
    require(type(observed) is str and -5 <= (now - _utc(observed)).total_seconds() <= 900,
            "stale or future B2-r2 host_ntp_sync_evidence")


def _check_preconditions(grant, now):
    ntp = grant["host_ntp_sync_evidence"]
    require(grant["host_ntp_sync_confirmed"] is True and type(ntp) is dict
            and ntp.keys() == {"source", "host", "observed_utc", "offset_s", "rtt_s"}
            and b1._clean_text(ntp["source"], 256) and b1._clean_text(ntp["host"], 256)
            and finite(ntp["offset_s"]) and abs(ntp["offset_s"]) <= _MAX_ABS_NTP_OFFSET_S
            and finite(ntp["rtt_s"]) and 0 < ntp["rtt_s"] <= 1, "unverified execution host NTP sync")
    _check_freshness(grant, now)


def validate_b2_grant(grant, *, now_utc=None):
    require(type(grant) is dict and grant.keys() == _FIXED.keys() | _VARIABLE, "invalid B2 grant fields")
    for key, value in _FIXED.items():
        require(type(grant[key]) is type(value) and grant[key] == value, f"invalid B2 grant {key}")
    commit = grant["approved_transport_commit"]
    require(type(commit) is str and re.fullmatch("[0-9a-f]{40}", commit)
            and commit not in (REVIEWED_OFFLINE_COMMIT, ACCEPTED_B1_R2_COMMIT, B2_ATTEMPT_1_COMMIT,
                               TURN57_B2_R2_110S_COMMIT),
            "unapproved B2 revision")
    require(b1._clean_text(grant["operator_authorization_ref"], 256), "missing B2 operator authority")
    require(grant["budget_exception_acknowledged"] is True and _budget_evidence(grant["budget_exception_evidence"]),
            "missing B2 gross exception")
    require(grant["provider_limits_confirmed"] is True and _provider_evidence(grant["provider_limits_evidence"]),
            "unconfirmed B2 provider limits")
    evidence = grant["readback_and_start_positions_evidence"]
    require(grant["readback_and_start_positions_confirmed"] is True and b1._start_evidence(evidence)
            and _affirmative(evidence), "unconfirmed standard readback or initial positions")
    root = grant["campaign_dir"]
    require(b1._clean_text(root, 4096) and str(_campaign_root(root)) == root
            and _safe_segment(grant["output_dir"]), "unsafe B2 destination")
    now = datetime.now(UTC) if now_utc is None else _utc(now_utc)
    require(type(grant["expires_utc"]) is str and _utc(grant["expires_utc"]) > now, "expired B2 grant")
    _check_preconditions(grant, now)
    host, skew = grant["host_allowance_s"], grant["cross_host_skew_s"]
    require(finite(host) and 1 <= host <= 3 and finite(skew) and 0 <= skew <= 1, "invalid B2 clock allowances")
    _b2_boundary(0, elapsed=0., deadline_remaining=float(B2_GROSS_CAP), host_bound=host, boot_complete=False)
    require(grant["live_b2_code_sha256"] == compute_live_b2_code_hashes(), "changed B2 code")
    require(grant["grant_sha256"] == digest({k: v for k, v in grant.items() if k != "grant_sha256"}),
            "changed B2 grant")
    return grant


def read_b2_grant(path):
    return validate_b2_grant(json.loads(_read_path(path), object_pairs_hook=_unique))


def _plan():
    schedule = plans()[BLOCK]
    wires = [serialize(steps) for steps in schedule]
    require(digest(schedule) == B2_PLAN_SHA256 and digest(wires) == B2_WIRE_LIST_SHA256
            and tuple(map(digest, wires)) == B2_REQUEST_WIRE_SHA256S
            and digest(frame_map(BLOCK)) == B2_FRAME_MAP_SHA256, "changed B2 schedule")
    for q, steps in enumerate(schedule):
        groups = [key for op, key, _ in steps if op == "MSR"]
        require(Counter(op for op, _, _ in steps) == {"SET": (70, 69)[q], "MSR": (23, 22)[q]}
                and sum(groups) == B2_REQUEST_ROW_COUNTS[q] and max(groups) == (16, 12)[q], "changed B2 groups")
    return schedule, wires


def _predecessor():
    raw = _read_path(B1_LIVE_PREDECESSOR_PATH)
    require(len(raw) == 13768 and _sha(raw) == B1_LIVE_PREDECESSOR_SHA256, "changed Turn-52 predecessor")
    review = json.loads(raw, object_pairs_hook=_unique)
    require(raw == canonical(review) and review["accepted_b1_r2_commit"] == ACCEPTED_B1_R2_COMMIT
            and all(_FIXED[k] == v for k, v in review["frozen"].items())
            and _B1_CODE == review["attempts"][_ATTEMPTS[1][0]]["live_b1_code_sha256"]
            and b1.compute_live_b1_code_hashes() == _B1_CODE, "changed B1 code or review")
    raw = _read_path(B2_ATTEMPT_1_PREDECESSOR_PATH)
    require(len(raw) == 9353 and _sha(raw) == B2_ATTEMPT_1_PREDECESSOR_SHA256, "changed Turn-55 predecessor")
    turn55 = json.loads(raw, object_pairs_hook=_unique)
    require(raw == canonical(turn55) and turn55["schema"] == "track_b_turn55_evidence_v1"
            and turn55["authorized"] is False and turn55["permitted_gross"] == 0
            and all(turn55[k] == "HOLD" for k in ("b2_r2", "b3", "b4", "p1"))
            and turn55["frozen"] == review["frozen"] and turn55["b1_live_code_sha256"] == _B1_CODE
            and turn55["accepted_b1_r2_commit"] == ACCEPTED_B1_R2_COMMIT
            and turn55["turn52_file"] == _TURN52_FILE and turn55["turn52_bytes"] == 13768
            and turn55["b1_live_predecessor_sha256"] == B1_LIVE_PREDECESSOR_SHA256, "invalid Turn-55 links")
    for key, name, sid in _ATTEMPTS:
        original = review["attempts"][key]
        link = turn55["b1_attempts"][name]
        expected = dict(original, **original["public"], turn52_key=key, turn52_entry_sha256=digest(original))
        require(link["session_id"] == sid and all(expected[k] == v for k, v in link.items()),
                "changed Turn-55 B1 history")
    attempt = turn55["b2_attempt_1"]
    require(attempt["campaign_dir_name"] == "bridge_b255_live_b2" and attempt["output_dir"] == "b2"
            and attempt["journal_approved_transport_commit"] == B2_ATTEMPT_1_COMMIT
            and attempt["live_b2_code_sha256"] == _B2_ATTEMPT_1_CODE
            and attempt["session_id"] == B2_ATTEMPT_1_SESSION_ID and attempt["slot_consumed"] is True
            and attempt["postflight_transaction_ids_sha256"] == _B2_ATTEMPT_1_IDS_SHA256
            and attempt["reconciliation_transaction_id"] == "646ad0d4-1f78-43dc-b345-062cd8b7eb79"
            and attempt["charge_transaction_id"] == "d7ad5b3c-d955-44e4-b308-7f0e1027ec64"
            and attempt["disposition"] == "failed_frozen_unmatched" and attempt["matched"] is False
            and attempt["wallet_before"] == review["b2_reference"]["expected_wallet"]
            and attempt["balance_after_charge"] == review["b2_reference"]["wallet_floor"]
            and attempt["charge"] == _B2_ATTEMPT_1_CHARGE and attempt["refund"] == 84
            and attempt["wallet_before"] - attempt["charge"] == attempt["balance_after_charge"]
            and attempt["balance_after_charge"] + attempt["refund"] == attempt["wallet_after"]
            and attempt["wallet_after"] == EXPECTED_INITIAL_WALLET
            and turn55["budget_history"]["gross"] == _TURN55_BUDGET["previous_gross"], "invalid B2 attempt 1")
    reference = dict(review["b2_reference"], **_TURN55_BUDGET, budget_exception_id=_TURN55_EXCEPTION_ID,
                     campaign_dir_name=_CAMPAIGN_NAME, expected_wallet=attempt["wallet_after"],
                     wallet_floor=280, cap_s=FROZEN_TURN26_CAP_S, cleanup_reserve_s=CLEANUP,
                     host_allowance_s=host_allowance(BLOCK), request_hard_cap_s=B2_REQUEST_HARD_CAP_S,
                     max_abs_ntp_offset_s=str(_MAX_ABS_NTP_OFFSET_S), settlement_skew_allowance_s=0,
                     max_bookings=_FIXED["max_bookings"], max_requests=_FIXED["max_requests"],
                     max_retries=_FIXED["max_retries"])
    original = turn55["b2_r2_reference"]
    require(original == reference and digest(original) == TURN55_B2_R2_REF_SHA256,
            "changed Turn-55 B2-r2 reference")
    # Preserve every other field, including the original JSON numeric types.
    effective = dict(original, budget_exception_id=B2_BUDGET_EXCEPTION_ID, cap_s=B2_GROSS_CAP,
                     incremental_gross=_BUDGET["incremental_gross"], wallet_floor=MIN_WALLET_AFTER,
                     through_b2_r2=_BUDGET["through_b2_r2"], projected_through_b4=_BUDGET["projected_through_b4"])
    require(digest(effective) == TURN58_EFFECTIVE_REF_SHA256, "changed Turn-58 B2-r2 reference")
    return review, attempt


def _git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=_CODE_ROOT,
                                   env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL=""),
                                   stderr=subprocess.DEVNULL)


def _read_csv_exact(text):
    if _PANDAS_MAJOR < 3:
        return pd.read_csv(StringIO(text), float_precision="round_trip")
    return pd.read_csv(StringIO(text))


@contextmanager
def _roundtrip_pandas_csv():
    if _PANDAS_MAJOR >= 3:
        yield
        return
    original = pd.read_csv

    def exact(*args, **kwargs):
        kwargs.setdefault("float_precision", "round_trip")
        return original(*args, **kwargs)

    pd.read_csv = exact
    try:
        yield
    finally:
        pd.read_csv = original


def _verify_attempt_1_seal(attempt):
    commit = attempt["journal_approved_transport_commit"]
    hashes = attempt["live_b1_code_sha256"]
    try:
        blobs = {path: _git("show", f"{commit}:Hegel Machine/{path}") for path in hashes}
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("cannot load Turn-51 B1 verifier") from None
    require(all(_sha(blobs[path]) == digest_hex for path, digest_hex in hashes.items()),
            "changed Turn-51 B1 verifier")
    mod = types.ModuleType("_hegel_b1_attempt1_verifier")
    mod.__package__ = "hegel_machine.track_b"
    mod.__file__ = str(_CODE_ROOT / "src/hegel_machine/track_b/live_b1_transport.py")
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(blobs["src/hegel_machine/track_b/live_b1_transport.py"], mod.__file__, "exec"), mod.__dict__)
        root = PILOT_DIR / "bridge_b255_live_b1"
        with _roundtrip_pandas_csv():
            public = mod.verify_b1_sealed_bundle(root / "b1", root, expected_code_hashes=hashes)
    finally:
        sys.modules.pop(mod.__name__, None)
    require(public == attempt["public"] and public["passed"] is False and public["reconciled"] is False
            and public["frozen"] is True, "unverified B1 attempt 1 seal")


def _verify_b2_attempt_1_seal(attempt):
    root = PILOT_DIR / attempt["campaign_dir_name"]
    files = {**attempt["file_sha256"], _MANIFEST: attempt["custody_manifest_sha256"]}
    transitions = attempt["transition_file_sha256"]
    with _directory(root) as campaign, _directory(root / "b2") as fd:
        require(set(os.listdir(fd)) == files.keys() == _FILES | {_MANIFEST}
                and all(_sha(_read_at(fd, k)) == v for k, v in files.items()), "changed B2 attempt 1 custody")
        journal = {name: _read_at(campaign, name) for name in transitions}
        require(set(os.listdir(campaign)) == {"campaign.lock", "b2", *transitions}
                and {k: _sha(v) for k, v in journal.items()} == transitions,
                "changed B2 attempt 1 transitions")
        final = json.loads(journal["transition-1.json"], object_pairs_hook=_unique)
        require(final["predecessor"] == attempt["intent_sha256"]
                and final["sha256"] == attempt["transition_1_state_sha256"]
                and final["state"]["receipt_sha256"] == attempt["receipt_sha256"],
                "changed B2 attempt 1 receipt")

    # Turn 54 hashes its own runtime and Turn-52 predecessor relative to __file__.
    # Only that code root moves. The imported pilot and calibration paths stay original.
    hashes = {**_B2_ATTEMPT_1_CODE, _TURN52_FILE: B1_LIVE_PREDECESSOR_SHA256}
    try:
        blobs = {path: _git("show", f"{B2_ATTEMPT_1_COMMIT}:Hegel Machine/{path}") for path in hashes}
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("cannot load Turn-54 B2 verifier") from None
    require(all(_sha(blobs[path]) == pin for path, pin in hashes.items()), "changed Turn-54 B2 verifier")
    with tempfile.TemporaryDirectory() as directory:
        hist_root = Path(directory)
        with _directory(hist_root) as fd:
            _private_mode(fd, 0o700)
        for name, data in blobs.items():
            path = hist_root / name
            with _directory(path.parent, create=True) as fd:
                _write_at(fd, path.name, data)
        mod = types.ModuleType("_hegel_b2_attempt1_verifier")
        mod.__package__ = "hegel_machine.track_b"
        mod.__file__ = str(hist_root / _CODE[0])
        sys.modules[mod.__name__] = mod
        try:
            exec(compile(blobs[_CODE[0]], mod.__file__, "exec"), mod.__dict__)
            require(mod._CODE_ROOT == hist_root and mod.PILOT_DIR == PILOT_DIR and mod._CALIBRATION == _CALIBRATION,
                    "unbound Turn-54 B2 verifier")
            with _roundtrip_pandas_csv():
                public = mod.verify_b2_sealed_bundle(root / "b2", root)
        finally:
            sys.modules.pop(mod.__name__, None)
    require(public == attempt["public"] and public["passed"] is False and public["reconciled"] is False
            and public["frozen"] is True, "unverified B2 attempt 1 seal")


def _verify_history(review, b2_attempt):
    frozen = review["turn26_file_sha256"]
    require(len(frozen) == 45 and all(_sha(_read_path(_CODE_ROOT / k)) == v for k, v in frozen.items()),
            "changed Turn-26 files")
    for key, name, sid in _ATTEMPTS:
        attempt = review["attempts"][key]
        root = PILOT_DIR / name
        files = dict(attempt["file_sha256"], **{"b1_custody_manifest.json": attempt["custody_manifest_sha256"]})
        with _directory(root) as campaign, _directory(root / "b1") as fd:
            require(attempt["session_id"] == sid and set(os.listdir(fd)) == set(files)
                    and all(_sha(_read_at(fd, k)) == v for k, v in files.items()), "changed B1 custody")
            require(tuple(map(_sha, b1._transition_pair(campaign))) ==
                    (attempt["transition_0_file_sha256"], attempt["transition_1_file_sha256"],
                     attempt["transition_1_committed_sha256"]), "changed B1 transitions")
    _verify_attempt_1_seal(review["attempts"][_ATTEMPTS[0][0]])
    root = PILOT_DIR / "bridge_b255_live_b1_r2"
    with _roundtrip_pandas_csv():
        require(b1.verify_b1_sealed_bundle(root / "b1", root) == review["attempts"][_ATTEMPTS[1][0]]["public"],
                "unverified B1-r2 screen")
    _verify_b2_attempt_1_seal(b2_attempt)


def _verify_transport_commit(grant):
    try:
        require(_git("rev-parse", "HEAD").strip().decode() == grant["approved_transport_commit"],
                "unapproved B2 checkout")
        for name in _CODE:
            data = _git("show", f"HEAD:Hegel Machine/{name}")
            require(data == _read_path(_CODE_ROOT / name) and _sha(data) == grant["live_b2_code_sha256"][name],
                    "B2 code differs from approved revision")
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("cannot verify B2 checkout") from None


def verify_b2_offline_preflight(grant):
    validate_b2_grant(grant)
    review, b2_attempt = _predecessor()
    require(version("causalchamber") == SDK_VERSION and version("requests") == "2.34.2"
            and re.fullmatch(r"2\.[78]\.\d+", version("urllib3"))
            and PROTOCOL == _FIXED["bridge_protocol"] and b1.B1_REQUEST_HARD_CAP_S == B2_REQUEST_HARD_CAP_S,
            "unreviewed protocol or transport stack")
    ledger = bridge_ledger.build_ledger()
    require(digest(ledger) == INACTIVE_BRIDGE_LEDGER_SHA256
            and ledger["executable_bundle_sha256"] == EXECUTABLE_BUNDLE_SHA256
            and digest(bridge_ledger.bind_executable_commit(ledger, REVIEWED_OFFLINE_COMMIT))
            == REVIEWED_OFFLINE_MANIFEST_SHA256 and ledger["calibration_sha256"] == CALIBRATION_SHA256,
            "changed offline ledger")
    load_knots(_CALIBRATION)
    _plan()
    _verify_history(review, b2_attempt)
    _verify_transport_commit(grant)
    return ledger


_GENESIS = dict(_HOLDS, block=BLOCK, attempts=0, retries=0, purchases=0, gross_reserved=0,
                inactive_bridge_ledger_sha256=INACTIVE_BRIDGE_LEDGER_SHA256, **_SUPERSESSION)


def _intent(grant, record, authority):
    prior = record["preflight_transactions"]
    bindings = {k: grant[k] for k in (
        "grant_sha256", "approved_transport_commit", "live_b2_code_sha256", "accepted_b1_r2_commit",
        "b1_live_code_sha256", "reviewed_offline_commit", "reviewed_offline_manifest_sha256",
        "executable_bundle_sha256", "plan_sha256", "wire_list_sha256", "request_wire_sha256s",
        "frame_map_sha256", "calibration_sha256", "output_dir")}
    return dict(_GENESIS, **bindings, frozen=True, attempts=1, gross_reserved=B2_GROSS_CAP,
                budget_exception=dict(evidence_sha256=digest(grant["budget_exception_evidence"]), **_BUDGET),
                host_ntp_sync_evidence_sha256=digest(grant["host_ntp_sync_evidence"]),
                reconciled=False, passed=False, campaign_root=grant["campaign_dir"], authority_root=authority,
                intent_utc=record["preflight_utc"], wallet_before=EXPECTED_INITIAL_WALLET,
                preflight_transaction_ids=_transaction_ids(prior), preflight_transaction_sha256=digest(prior))


class B2AuthorityJournal:
    """Reuse only the POSIX lock and output mechanics. The authority and genesis are B2's."""

    locked = b1.B1AuthorityJournal.locked
    output = b1.B1AuthorityJournal.output
    _withdraw_marker = b1.B1AuthorityJournal._withdraw_marker

    def __init__(self, campaign_root):
        self.root = _campaign_root(campaign_root)
        self._fd = None

    def check_unused(self, output_dir=None):
        require(self._fd is not None, "campaign lock required")
        files = os.listdir(self._fd)
        if any(name.startswith("transition-") for name in files):
            raise PermissionError("B2 authority already consumed")
        if output_dir is not None:
            require(_safe_segment(output_dir) and output_dir not in files, "occupied B2 output")

    def begin_b2(self, intent):
        self.check_unused()
        _write_at(self._fd, "transition-0.json", canonical(_transition(_GENESIS, intent)))

    def finish(self, intent, final):
        require(self._fd is not None and final["frozen"] is True and final["attempts"] == 1
                and _read_at(self._fd, "transition-0.json") == canonical(_transition(_GENESIS, intent)),
                "changed B2 intent")
        payload = canonical(_transition(intent, final))
        _write_at(self._fd, "transition-1.json", payload)
        try:
            _write_at(self._fd, "transition-1.committed", b1._acknowledgment(payload, final["receipt_sha256"]))
        except BaseException:
            self._withdraw_marker()
            raise


def _elapsed_clock():
    if hasattr(time, "CLOCK_BOOTTIME"):
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    return time.monotonic()


def _chunk_observer(reader, restore):
    """Keep the last identity payload until B1 accepts its HTTP data delimiter."""
    source = pending = None
    offset = 0

    def observe(response, *, transport_complete=None, raw_bytes=None):
        nonlocal source
        raw = getattr(response, "raw", None)
        if (source is None and transport_complete is None and response.status_code == 200
                and getattr(raw, "chunked", False) and not b1._content_codings(raw)
                and not b1._invalid_stream_origin(response, cache_only=True)):
            source = response
            parser = raw._fp
            safe_read = parser._safe_read

            def read(amt):
                nonlocal offset, pending
                data = safe_read(amt)
                if pending is not None:
                    if amt == 2 and data == b"\r\n":
                        offset += len(pending)
                        pending = None
                elif amt == raw.chunk_left:
                    pending = data[:max(0, b1._JSON_CAPTURE_LIMIT - offset)]
                else:
                    offset += len(data)
                return data

            # Register restoration before the assignment, also covering an alarm during installation.
            if "_safe_read" in vars(parser):
                restore.callback(setattr, parser, "_safe_read", safe_read)
            else:
                restore.callback(vars(parser).pop, "_safe_read", None)
            parser._safe_read = read
        elif transport_complete is False and response is source and pending:
            retained = raw_bytes or b""
            if len(retained) == offset:
                raw_bytes = retained + pending
        reader.observe_response(response, transport_complete=transport_complete, raw_bytes=raw_bytes)

    return observe


class LiveB2ChamberAdapter(b1.LiveB1ChamberAdapter):
    """The shared call() owns SIGALRM, HTTP framing, redirects and the cleanup watchdog."""

    def clock(self):
        now = _elapsed_clock()
        require(finite(now) and now >= getattr(self, "_last_clock", now), "invalid B2 clock")
        self._last_clock = now
        return now

    def utc_now(self):
        origin = getattr(self, "_utc_origin", None)
        mono = getattr(self, "_mono_origin", None)
        wall = datetime.now(UTC)
        if origin is None or mono is None:
            return wall
        # Never reverse on WSL2 backward NTP steps, while still observing genuine forward time after host sleep.
        # A manually supplied origin without a clock sample uses the original monotonic domain.
        now = self.clock() if hasattr(self, "_last_clock") else time.monotonic()
        steered = origin + timedelta(seconds=now - mono)
        current = max(steered, wall, getattr(self, "_last_utc", steered))
        self._last_utc = current
        return current

    def __init__(self):
        from causalchamber import lab

        self._opened = self._cleanup_attempted = False
        self._submitted = 0
        self._mono_origin, self._utc_origin = self.clock(), datetime.now(UTC)
        self._last_utc = self._utc_origin
        env = os.getenv("CAUSALCHAMBER_USER") or os.getenv("CAUSALCHAMBER_PASSWORD")
        path = None if env else str(Path("~/.config/causalchamber/credentials.ini").expanduser())
        try:
            self._lab = self.call(lab.login, credentials_file=path, verbose=False)
        except Exception as exc:
            if isinstance(exc, b1._ProviderFailure) and exc.fields["error_class"] == "KeyboardInterrupt":
                raise KeyboardInterrupt from None
            raise RuntimeError("B2 login failed") from None

    @_sdk_boundary
    def open_session(self, chamber_id, config, duration):
        require(not self._opened and finite(self.deadline_ts) and type(duration) is int
                and (chamber_id, config, duration) == (CHAMBER_ID, CONFIG, B2_GROSS_CAP),
                "invalid B2 booking")
        self._opened = True
        self._opening_watchdog_fired = self._opening_receipt_needed = False
        self._last_opening_identity, self._last_opening_timing = {}, {}
        self._opening_receipt_state = self._last_opening_received = self._opening_clock_error = None
        api = self._lab._API
        original = api.make_request
        requested = pending = projected = conflict = False
        reply = stream = buffered = None

        def on_pending(value):
            nonlocal pending
            pending = value

        def observe(response, local=None, may_have_relative=False, *, capture=None):
            nonlocal reply, stream, buffered, conflict
            # An unread success or interim status cannot prove a failed booking.
            self._last_opening_identity = {"session_id": None}
            if response is None:
                return
            if reply is not None and reply is not response:
                conflict = True
                raise ValueError("multiple booking replies")
            reply = response
            if capture is not None:
                stream = capture
                return
            buffered = local or b1._complete_local_body(response, stream, allow_unobserved_encoded=False)
            if not self._opening_receipt_needed and (
                    may_have_relative or (buffered and b1._may_have_relative_deadline(buffered[0]))):
                self._opening_receipt_needed = True
                b1._stamp_receipt(self, "opening")

        def local_body(response):
            if conflict or response is None or response is not reply:
                return None
            if stream is not None and (
                    not stream.delivered or stream.read_error
                    or (stream.may_have_relative and self._opening_receipt_state is None
                        and not self._opening_receipt_needed)):
                return None
            return buffered or b1._complete_local_body(response, stream, allow_unobserved_encoded=False)

        def project(body):
            payload = body.get("session") if type(body) is dict else None
            require(type(payload) is dict, "invalid B2 opening response")
            self._last_opening_timing = b1._opening_timing(payload)
            identity = b1._session_identity(payload)
            require(identity or self._last_opening_timing, "empty B2 opening response")
            self._last_opening_identity = identity

        def booking(method, path, *args, **kwargs):
            nonlocal requested, projected, conflict
            require(not requested and (method, path) == ("POST", "sessions"), "unexpected B2 booking call")
            requested = True
            response = original(method, path, *args, **kwargs)
            # Preserve the handle for cleanup even if the SDK accepts an invalid body.
            self._last_opening_identity = {"session_id": None}
            if response is not reply:
                conflict = True
                return response
            if response.status_code != 200:
                return response
            local = local_body(response)
            if local is None:
                return response
            try:
                body = b1._decode_opening_json(*local)
                project(body)
                projected = True
                response.json = lambda **kwargs: body
            except (KeyError, TypeError, ValueError, LookupError):
                pass
            return response

        try:
            api.make_request = booking
            session = self.call(self._lab.new_session, chamber_id, config, duration, verbose=False,
                                retain_late=True, on_opening=observe, on_pending=on_pending,
                                before_invoke=self._before_open_invoke)
        finally:
            api.make_request = original
            try:
                if (pending or reply is not None) and not projected:
                    # Recover completed local bytes after watchdog disarm without extra I/O.
                    self._last_opening_identity = {"session_id": None}
                    with suppress(Exception):
                        if reply is not None and getattr(reply, "status_code", None) == 200:
                            local = local_body(reply)
                            if local is not None:
                                project(b1._decode_opening_json(*local))
                elif pending and not self._last_opening_identity:
                    self._last_opening_identity = {"session_id": None}
            finally:
                b1._finalize_receipt(self, "opening")
        return b1._LiveSession(self, session, self._last_opening_timing, self._last_opening_identity,
                               self._last_opening_received)

    @_sdk_boundary
    def submit_batch(self, batch, *, request_index):
        require(self._opened and not self._cleanup_attempted and type(request_index) is int
                and self._submitted == request_index in (0, 1)
                and digest(batch.instructions) == B2_REQUEST_WIRE_SHA256S[request_index],
                "invalid B2 submission")
        self._submitted += 1
        with _sdk_csv_evidence() as reader, ExitStack() as restore:
            self._last_csv_reader = reader
            with _roundtrip_pandas_csv():
                return self.call(batch.submit, on_response=reader.capture_response,
                                 on_observe=_chunk_observer(reader, restore), before_invoke=self._before_submit_invoke)


def _numeric_rows(q, frame, text):
    """Bind every source decimal, SDK scalar and reserialized decimal to the same value."""
    count = B2_REQUEST_ROW_COUNTS[q]
    columns = list(frame.columns)
    dtypes = list(map(str, frame.dtypes))
    require(frame.shape == (count, 100) and set(columns) == STANDARD_COLUMNS
            and b1._has_default_range_index(frame) and set(dtypes) <= b1._SUPPORTED_STD_DTYPES,
            "invalid B2 SDK schema")
    source = csv.reader(StringIO(text, newline=""), strict=True)
    serialized = csv.reader(StringIO(frame.to_csv(index=False), newline=""), strict=True)
    require(next(source) == next(serialized) == columns, "changed B2 CSV header")
    targets = frame_map(BLOCK)
    targets = targets[:176] if q == 0 else targets[176:]
    rows = []
    for fields, tokens, values, target in zip(source, serialized, b1._frame_values(frame), targets, strict=True):
        row = {key: target[key] for key in ROW_METADATA}
        for key, token, saved, scalar in zip(columns, fields, tokens, values, strict=True):
            value = b1._scalar(key, scalar)
            dec = Decimal(token)
            require(finite(value) and dec.is_finite() and Decimal(saved) == Decimal(str(value)),
                    "lossy B2 CSV cell")
            if key in b1.DISCRETE_INT_COLUMNS:
                require(type(value) is int and dec == dec.to_integral_value()
                        and dec == value == target.get(key, value), "invalid B2 command echo")
                row[key] = value
            else:
                exact = float(dec)
                require(finite(exact), "nonfinite B2 CSV cell")
                require(dec == Decimal(str(value)), "lossy B2 CSV cell")
                if not exact:
                    require(dec.is_signed() == Decimal(saved).is_signed() == (math.copysign(1., value) < 0),
                            "changed CSV zero sign")
                row[key] = exact
            if key in ("pol_1", "pol_2"):
                center = Decimal(str(target[key]))
                require(center - ECHO_TOLERANCE <= dec <= center + ECHO_TOLERANCE, "B2 motor echo")
        rows.append(row)
    checksum = _sha(text.encode())
    schema = dict(envelope_complete=True, transport_complete=True, envelope_defects=[], sdk_csv_observed=True,
                  csv_part_count=1, csv_part_row_counts=[count], csv_part_sha256s=[checksum],
                  shape=[count, 100], columns=columns, ordered_dtypes=dtypes, has_duplicate_columns=False,
                  has_default_range_index=True, index_range=[0, count, 1], index_type="RangeIndex",
                  csv_surplus_fields=0, raw_csv_sha256=checksum, quarantined=False)
    return schema, rows


def _raw_name(q, valid):
    return f"raw_sdk_response_req{q}" + (".csv" if valid else "_quarantine.json")


def _capture(fd, req, response, reader):
    """One independent envelope per dispatch. Extraction after disarm uses only local bytes."""
    q = req["request"]
    try:
        reader.finalize_custody()
        require(reader.transport_complete is True and reader.multipart and reader.envelope_complete is True
                and not reader.envelope_defects and reader.visited == len(reader.parts) == 1,
                "incomplete B2 envelope")
        part = reader.parts[0]
        require(part["status"] == "parsed" and part["frame"] is response and part["csv_surplus_fields"] == 0,
                "unbound B2 SDK parse")
        text = part["raw_csv_utf8"]
        schema, rows = _numeric_rows(q, response, text)
        raw, valid = text.encode(), True
    except (Exception, KeyboardInterrupt) as exc:
        req["capture_error"] = b1._error_class(exc)
        with _roundtrip_pandas_csv():
            payload = b1.seal_and_convert_b1_response(
                response, csv_parts=reader.parts, envelope_complete=reader.envelope_complete is True,
                envelope_defects=reader.envelope_defects, quarantine_only=True)
        raw, schema = payload["raw_bytes"], payload["schema"]
        rows, valid = payload["rows"] if req["response_received"] else [], False
    name = _raw_name(q, valid)
    _write_at(fd, name, raw)
    require(_read_at(fd, name) == raw, "B2 raw write failed")
    req.update(schema=schema, raw_filename=name, raw_sdk_sha256=_sha(raw),
               csv_roundtrip_verified=valid, rows=rows)


def _verify_raw(fd, req):
    q, valid = req["request"], req["csv_roundtrip_verified"]
    require(type(valid) is bool and req["raw_filename"] == _raw_name(q, valid), "changed B2 raw name")
    raw = _read_at(fd, req["raw_filename"])
    require(req["raw_sdk_sha256"] == _sha(raw), "changed B2 raw bytes")
    if valid:
        text = raw.decode()
        schema, rows = _numeric_rows(q, _read_csv_exact(text), text)
        require(req["response_received"] is True and canonical(schema) == canonical(req["schema"])
                and canonical(rows) == canonical(req["rows"]), "changed B2 CSV or frame")
    else:
        with _roundtrip_pandas_csv():
            b1._verify_quarantine(raw, req)


def _prior_ids_sha256(attempt):
    return attempt["postflight_transaction_ids_sha256"]


def _prior(prior):
    attempt = _predecessor()[1]
    ids = _transaction_ids(prior)
    require(len(prior) == 20 and digest(ids) == _prior_ids_sha256(attempt),
            "changed B2 attempt 1 transaction page")
    reconciliation, charge = prior[:2]
    require(reconciliation.get("transaction_id") == attempt["reconciliation_transaction_id"]
            and reconciliation.get("kind") == "reconciliation"
            and reconciliation.get("session_id") == attempt["session_id"]
            and reconciliation.get("amount") == attempt["refund"]
            and reconciliation.get("balance_after") == EXPECTED_INITIAL_WALLET,
            "changed B2 attempt 1 reconciliation")
    require(charge.get("transaction_id") == attempt["charge_transaction_id"]
            and charge.get("kind") == "charge"
            and charge.get("session_id") == attempt["session_id"]
            and charge.get("amount") == -attempt["charge"]
            and charge.get("balance_after") == attempt["balance_after_charge"],
            "changed B2 attempt 1 charge")
    return prior


def _fresh(prior, current):
    """Newest-first history may roll off only at the far end of a full page."""
    old = set(map(str, _transaction_ids(_prior(prior))))
    _transaction_ids(current)
    require(len(prior) <= len(current) <= 20, "invalid B2 history window")
    count = 0
    for row in current:
        if "transaction_id" not in row or str(row["transaction_id"]) in old:
            break
        require("balance_after" in row, "missing B2 transaction balance")
        count += 1
    retained = prior[:20-count] if len(current) == 20 else prior
    require(current[count:] == retained, "discontinuous B2 transactions")
    return current[:count]


def _new_id(sid, prior):
    return (_identifier(sid) and sid not in (SESSION_ID, B2_ATTEMPT_1_SESSION_ID)
            and all(sid != old for _, _, old in _ATTEMPTS)
            and all(row.get("session_id") != sid for row in prior))


def _preflight(adapter):
    account = adapter.account_snapshot()
    require(_integer(account["wallet_credits"]) and account["wallet_credits"] == EXPECTED_INITIAL_WALLET
            and account["active_sessions"] == [] and account["active_experiments"] == [], "B2 account unavailable")
    prior = _prior(_transactions(adapter.transactions()))
    # Inspection can omit the codebase. Conflicting advertisements fail here,
    # and the opened session must always supply the pinned version.
    inspection = b1._check_device(adapter.inspect_chamber(CHAMBER_ID, CONFIG))
    return prior, inspection


@_exact_decimal
def _provider_deadline(record):
    """The stock handle omits the booking duration. Price the HTTP evidence independently."""
    timing = record["opening_timing"]
    candidates = {"opening." + k: timing[k] for k in b1._HANDLE_DEADLINES if k in timing}
    if "started_on" in timing:
        start = _utc_epoch(_json_timestamp(timing["started_on"]))
        require(start > 0, "invalid B2 start")
        candidates[b1._DURATION_END] = _json_timestamp(start + B2_GROSS_CAP)
    candidates.update(record["handle_deadlines"])
    return b1._deadline_evidence(candidates, **b1._boot_clocks(record))


def _cutoffs(record):
    timing = record["timing"]
    charged = timing["preopen_s"] + max(STRESS.boot, timing["boot_s"])
    opened = record["t_open"]
    cleanup = min(record["t0"] + B2_GROSS_CAP, record["provider_deadline"]["monotonic_cutoff"],
                  opened + (B2_GROSS_CAP - charged))
    return cleanup, cleanup - CLEANUP, max(0., min(B2_GROSS_CAP, charged + (cleanup - opened)))


def _observations(record, settlement):
    """Each alternate duration has its own origin. Never backdate a relative timer."""
    yield record["opening_timing"], b1._opening_origin(record)
    recovery = record["recovery_observation"]
    if recovery and recovery["active_sessions"]:
        yield recovery["active_sessions"][0], b1._snapshot_origin(recovery)
    if settlement:
        for key in ("stop_response", "http_stop_response"):
            if record[key] is not None:
                yield record[key], b1._stop_origin(record)


@_exact_decimal
def _lifetime(record, now, *, settlement=False):
    """Return earliest absolute end and exact remaining seconds across all clock pairs.

    submit_clock_samples includes both submissions and their receipts. No later
    observation can restore time lost to an earlier projection. Synthetic stress
    charges constrain execution only, never the provider's unused-time calculation.
    """
    anchors = tuple(b1._ranked_anchors(record, include_recv=True, include_close_start=True,
                                       include_settlement=settlement))
    absolute, relative, invariant = [], [], {}
    for row, origin in _observations(record, settlement):
        for key in ("duration_seconds", "started_on", "expires_on"):
            if key not in row:
                continue
            value = row[key]
            if key == "duration_seconds":
                require(type(value) is int and value == B2_GROSS_CAP, "wrong B2 duration")
            else:
                value = _utc_epoch(_json_timestamp(value))
                require(value > 0, "invalid B2 lifetime")
            require(invariant.setdefault(key, value) == value, "contradictory B2 session times")
        if "expires_at" in row:
            absolute.append(b1._deadline_instant("expires_at", row["expires_at"], None))
        if "deadline_remaining_s" in row:
            duration = row["deadline_remaining_s"]
            end = b1._deadline_instant("deadline_remaining_s", duration, origin[2])
            relative.append(b1._RelativeBound(*origin, _decimal_seconds(duration), end))
    start = invariant.get("started_on")
    if start is not None:
        absolute.append(start + B2_GROSS_CAP)
    if "expires_on" in invariant:
        absolute.append(invariant["expires_on"])
    active, stamp = b1._first_active_observation(record)
    if active is not None:
        phase = b1._Phase.BOOT if record["t_open"] is not None else b1._Phase.SNAPSHOT
        end = None if stamp is None else _utc_epoch(stamp) + B2_GROSS_CAP
        relative.append(b1._RelativeBound(phase, active, stamp, Decimal(B2_GROSS_CAP), end))

    end = min(absolute, default=None)
    remaining = Decimal("Infinity")
    if end is not None:
        remaining = min(_project(end, mono, utc, now) for _, mono, utc in anchors)
    for bound in relative:
        cutoff = b1._relative_cutoff(bound, anchors, now, settlement=settlement)
        require(cutoff is not None, "invalid B2 relative expiry")
        remaining = min(remaining, cutoff)
        if bound.utc_end is not None:
            end = min(end, bound.utc_end) if end is not None else bound.utc_end
    if record["provider_deadline"] is not None:
        bound, cutoff = b1._provider_limits(record, include_recv=True, include_close_start=True,
                                            include_settlement=settlement, now=now)
        require(cutoff is not None, "invalid B2 provider expiry")
        remaining = min(remaining, cutoff)
        if bound is not None:
            end = min(end, bound) if end is not None else bound
    require(start is None or end is None or start < end, "empty B2 lifetime")
    if not settlement:
        remaining = min(remaining, _limit(record["t0"], B2_GROSS_CAP, now),
                        _limit(record["cleanup_ts"], 0, now))
    return start, end, remaining


@_exact_decimal
def _check_start(record, start, *, settlement=False):
    if start is None:
        return
    active, utc = b1._first_active_observation(record)
    if record["t_open"] is None:
        active, received = b1._snapshot_start_limit(record)
        if received:
            utc = min(utc, received, key=_utc)
    require(start - b1._clock_skew(record) <= _utc_epoch(utc)
            and b1._start_fits_booking(record, start, active, through="settlement" if settlement else "release"),
            "B2 start outside booking")


@_exact_decimal
def _settled(record, sid, refund):
    """A stop error can coexist with independent proof of account settlement."""
    require(not record["clock_errors"] and b1._close_utc_in_order(record)
            and b1._close_invoke_in_order(record) and not record.get("receipt_reversals"),
            "inconsistent B2 settlement clocks")
    stop, http = record["stop_response"], record["http_stop_response"]
    if stop is not None and http is not None:
        require(all(stop[k] == http[k] for k in stop.keys() & http.keys()), "conflicting stop evidence")
    invoke = record["t_close_invoke"]
    if invoke is None:
        invoke = record["t_close_start"]
    require(invoke is not None, "missing B2 release")
    start, end, remaining = _lifetime(record, invoke, settlement=True)
    _check_start(record, start, settlement=True)
    skew = b1._clock_skew(record)
    for req in record["requests"]:
        for key in ("t_send", "t_recv"):
            mono, stamp = req.get(key), req.get(key + "_utc")
            if mono is None:
                continue
            require((start is None or _utc_epoch(stamp) + skew >= start)
                    and (end is None or _utc_epoch(stamp) + _decimal_seconds(CLEANUP) <= end)
                    and remaining + _decimal_seconds(invoke) - _decimal_seconds(mono) >= CLEANUP,
                    "activity beyond B2 cleanup reserve")
    for key in ("t_close_start", "t_close_invoke", "t_close_end"):
        if record[key] is not None:
            stamp = _utc_epoch(record[key + "_utc"])
            require((start is None or stamp + skew >= start) and (end is None or stamp <= end)
                    and _lifetime(record, record[key], settlement=True)[2] >= 0, "late B2 stop")
    maximum = min(Decimal(B2_GROSS_CAP), remaining)
    require(refund <= maximum, "refund exceeds B2 lifetime")
    for echo in (stop, http):
        if echo is None:
            continue
        unused = _decimal_seconds(_json_timestamp(echo.get("unused_seconds", refund), allow_zero=True))
        require(b1._identity_agrees(b1._session_identity(echo), sid)
                and _integer(echo.get("refund", refund)) and echo.get("refund", refund) == refund
                and 0 <= unused <= maximum and math.floor(unused) == refund, "invalid B2 stop echo")


def _charge(row, sid):
    return (row.get("session_id") == sid and row["kind"] == "charge"
            and row["amount"] == -B2_GROSS_CAP and row["balance_after"] == MIN_WALLET_AFTER)


def _billing(record):
    before, after = EXPECTED_INITIAL_WALLET, record["wallet_after"]
    sid = record.get("cleanup_session_id", record["session_id"])
    audit = dict(_HOLDS, matched=False, wallet_before=before, wallet_after=after, session_id=sid,
                 charge=None, refund=None, net_debit=None, transactions=[],
                 opening_refused=record["opening_refused"], opening_uncertain=record["opening_uncertain"])
    try:
        prior = record["preflight_transactions"]
        fresh = audit["transactions"] = _fresh(prior, _transactions(record["postflight_transactions"]))
        require(_integer(after) and MIN_WALLET_AFTER <= after <= before, "invalid B2 wallet")
        idle = record["active_session_count"] == record["active_experiment_count"] == 0
        if record["opening_refused"]:
            if idle and not fresh and after == before and sid is None:
                audit.update(matched=True, charge=0, refund=0, net_debit=0)
            return audit
        refund = after - MIN_WALLET_AFTER
        require(_new_id(sid, prior) and len(fresh) == 1 + int(refund > 0)
                and _charge(fresh[-1], sid), "unmatched B2 charge")
        if refund:
            credit = fresh[0]
            require(credit.get("session_id") == sid and credit["kind"] in ("reconciliation", "refund")
                    and credit["amount"] == refund and credit["balance_after"] == after, "unmatched B2 refund")
        audit.update(charge=B2_GROSS_CAP, refund=refund, net_debit=before-after)
        require(idle and b1._identity_agrees(record["opening_identity"], sid), "unmatched B2 session")
        if record["recovery_observation"] is not None:
            require(_recovery_owner(record) == sid and record["recovery_observation"]["fresh_transactions"]
                    == fresh[-1:], "unverified B2 recovery")
        _settled(record, sid, refund)
        audit.update(matched=True, opening_uncertain=False)
    except (KeyError, ValueError, TypeError, ArithmeticError):
        pass
    return audit


def _span(m0, m1, u0=None, u1=None):
    """Use the longer elapsed interval without subtracting any cross-host skew."""
    elapsed = m1 - m0
    if u0 is not None and u1 is not None:
        elapsed = max(elapsed, (_utc(u1) - _utc(u0)).total_seconds())
    return elapsed


def _preopen_span(record, now, stamp):
    # The first UTC observation is at preflight. Keep the login work before it.
    checked = record["t_preflight"]
    return checked - record["t_start"] + _span(checked, now, record["preflight_utc"], stamp)


def _request_wall(req):
    return _span(req["t_send"], req["t_recv"], req.get("t_send_utc"), req.get("t_recv_utc"))


def _session_usage(record, q, now, until_utc=None):
    """Charge each completed request once and preserve host time even with sampling jitter."""
    opened, origin = record["t_open"], record["t_open_utc"]
    mono, utc = opened, origin
    wall = host = 0.
    for req in record["requests"][:q]:
        host += _span(mono, req["t_send"], utc, req["t_send_utc"])
        wall += _request_wall(req)
        mono, utc = req["t_recv"], req["t_recv_utc"]
    samples = record["submit_clock_samples"]
    if until_utc is None:
        until_utc = next((s["utc"] for s in reversed(samples) if s["mono"] <= now), None)
    host += _span(mono, now, utc, until_utc)
    spent = wall + host
    # A later UTC stall cannot give back a forward step seen at any earlier gate.
    for sample in samples:
        at = sample["mono"]
        if at <= now:
            spent = max(spent, _span(opened, at, origin, sample["utc"]) + (now - at))
    return spent, max(host, spent - wall)


def _b2_boundary(completed, *, elapsed, deadline_remaining, host_spent=0., host_bound=0.,
                 observed=STRESS, boot_complete=True, positions_verified=True, fresh=True,
                 ambiguous=False, cap_s=B2_GROSS_CAP):
    """Frozen boundary specialized to the single B2 schedule with a local session cap."""
    require(positions_verified is True and fresh is True and ambiguous is False, "unverified boundary")
    require(all(_bridge_finite(v) and v >= 0 for v in (elapsed, deadline_remaining, host_spent))
            and host_spent <= elapsed and type(boot_complete) is bool, "invalid boundary clock")
    model = STRESS.observe(**asdict(observed))
    requests = plans()[BLOCK]
    require(type(completed) is int and 0 <= completed <= len(requests), "unknown schedule boundary")
    require((boot_complete and elapsed >= PREOPEN + model.boot) or
            (not boot_complete and completed == elapsed == 0), "invalid opening")
    positions = dict(pol_1=0., pol_2=0.)
    for steps in requests[:completed]:
        for op, key, value in steps:
            if op == "SET" and key in positions:
                positions[key] = value
    remaining = sum(_price(steps, positions, model)[0] for steps in requests[completed:])
    host_left = max(0., host_allowance(BLOCK, host_bound) - host_spent)
    required = remaining + host_left + CLEANUP + (0. if boot_complete else PREOPEN + model.boot)
    margin = min(cap_s - elapsed, deadline_remaining) - required
    require(margin >= 0, "remaining work violates cap or deadline")
    return dict(remaining_s=required, cleanup_s=CLEANUP, host_left_s=host_left, margin_s=margin,
                branches=1, floors=asdict(model))


def _admit_open(preopen, host):
    extra = max(0., preopen - PREOPEN)
    return _b2_boundary(0, elapsed=0., deadline_remaining=B2_GROSS_CAP - extra,
                        host_bound=host, boot_complete=False)


def _admit_dispatch(record, q, model, now, host_bound):
    """Charge the complete continuation against the session, one request against its watchdog."""
    timing = record["timing"]
    spent, host = _session_usage(record, q, now)
    require(0 <= host <= host_allowance(BLOCK), "exhausted B2 host allowance")
    elapsed = timing["preopen_s"] + model.boot + spent
    _, _, remaining = _lifetime(record, now)
    admission = _b2_boundary(q, elapsed=elapsed,
                             deadline_remaining=min(timing["deadline_s"] - elapsed, float(remaining)),
                             host_bound=host_bound, host_spent=host, observed=model,
                             positions_verified=timing["positions_verified"])
    require(remaining >= _decimal_seconds(admission["remaining_s"]), "insufficient B2 provider time")
    return admission


def _event(exc, phase, elapsed, q=None):
    event = asdict(bridge_replay.interruption_event(
        BLOCK, b1._r56_exception(exc), phase=phase, request=q, elapsed_s=elapsed))
    if isinstance(exc, b1._ProviderFailure):
        event["diagnostic"].update(exc.fields)
    return event


def _recovery_owner(record):
    """A lost handle grants no stop authority without a unique new, fully charged session."""
    recovery = record["recovery_observation"]
    # Later release and settlement observations can disqualify settlement.
    # They cannot rewrite the evidence available at discovery.
    record = dict(record, recovery_observation=dict(recovery, release_checks=[]),
                  t_close_start=None, t_close_start_utc=None, t_close_invoke=None, t_close_invoke_utc=None,
                  clock_errors=[key for key in record["clock_errors"]
                                if not key.startswith(("close_", "cleanup_", "postflight"))])
    active = recovery["active_sessions"]
    fresh = recovery["fresh_transactions"]
    if (recovery["errors"] or recovery["wallet_credits"] != MIN_WALLET_AFTER
            or recovery["active_experiment_count"] != 0 or not active or len(active) != 1
            or not fresh or len(fresh) != 1 or record["clock_errors"]):
        return None
    row = active[0]
    sid = row.get("session_id")
    if (not _new_id(sid, record["preflight_transactions"]) or not _charge(fresh[0], sid)
            or row.get("chamber_id") != CHAMBER_ID or not b1._identity_agrees(b1._session_identity(row), sid)
            or not b1._identity_agrees(record["opening_identity"], sid)):
        return None
    try:
        start, end, left = _lifetime(record, recovery["observed_at"])
        _check_start(record, start)
        if left > 0 and (end is None or end > _utc_epoch(recovery["observed_utc"])):
            return sid
    except (TypeError, ValueError, ArithmeticError):
        pass
    return None


def _request_timing(req, steps, boot, until, until_utc=None):
    """Partition host time into evaluation, fixed-policy work and the remaining handoff."""
    received = req["t_recv"]
    host = _span(received, until, req.get("t_recv_utc"), until_utc)
    evaluated = req.get("t_evaluated", until)
    released = req.get("t_release", until)
    evaluation = evaluated - received
    cpu = min(req.get("policy_cpu_s", 0.), max(0., released - evaluated))
    release = until - released
    # Keep floating subtraction from making the partitions exceed their measured sum.
    if evaluation + cpu + release > host:
        release = math.nextafter(release, 0.)
    return dict(request=req["request"], steps_sha256=digest(steps), wall_s=_request_wall(req),
                host_s=host, evaluation_s=evaluation, policy_cpu_s=cpu, release_to_dispatch_s=release,
                observed=dict(req.get("observation", asdict(STRESS)), boot=boot))


def _timing_entries(record, schedule):
    requests = record["requests"]
    entries = []
    for q, req in enumerate(requests):
        if req["response_received"]:
            target, key = (requests[q+1], "t_send") if q+1 < len(requests) else (record, "t_close_start")
            entries.append(_request_timing(req, schedule[q], record["timing"]["boot_s"],
                                           target[key], target[key + "_utc"]))
    return entries


def _write_event(fd, item):
    _write_at(fd, "events.jsonl", canonical(item) + b"\n", append=True)


def _raw_event(req):
    return dict(event="raw_sealed", request=req["request"], raw_filename=req["raw_filename"],
                raw_sdk_sha256=req["raw_sdk_sha256"], schema_sha256=digest(req["schema"]))


def _sweep_ok(sweep):
    partial = sweep.get("D_lock_partial", {})
    return (sweep["passed"] is True and set(partial) == {"1", "12"}
            and all(point["weighted_worst"] < .010 and all(s["worst"] < .010 for s in point["states"].values())
                    for point in partial.values()))


class _Run:
    """Mutable handles live here. Only projected JSON observations enter the receipt."""

    def __init__(self, adapter, grant, record, fd, cancel, plan, knots):
        self.adapter, self.grant, self.record = adapter, grant, record
        self.fd, self.cancel, self.knots = fd, cancel, knots
        self.schedule, self.wires = plan
        self.host, self.expiry = grant["host_allowance_s"], _utc(grant["expires_utc"])
        self.session = self.opening_ref = None
        self.model, self.positions = STRESS, dict(pol_1=0., pol_2=0.)
        self.step = "before_open"
        t0 = _sample(adapter, record, self.step)
        timing = dict(synthetic=False, preopen_s=max(PREOPEN, t0-record["t_start"]), boot_s=0.,
                      close_s=CLEANUP, deadline_s=float(B2_GROSS_CAP), requests=[],
                      positions_verified=record["start_positions_evidence"]["effective_positions_verified"],
                      fresh=True, ambiguous=False)
        record.update(timing=timing, t0=t0, t_open_invoke=None, t_open=None, t_open_utc=None,
                      t_opening_received=None, opening_received_utc=None, open_checked_utc=None,
                      open_clock_samples=[], submit_clock_samples=[], close_http_samples=[],
                      opening_invoked=False, opening_identity={}, opening_timing={}, handle_deadlines={},
                      opening_refused=False, opening_uncertain=False, session_id=None, provider_deadline=None,
                      requests=[], dispatches=[], breach=None, interruption=None, close_interruption=None,
                      t_close_start=None, t_close_start_utc=None, t_close_invoke_anchor=None, t_close_invoke=None,
                      t_close_invoke_utc=None, t_close_end=None, t_close_end_utc=None, actual_close_s=0.,
                      recovery_observation=None, stop_response=None, http_stop_response=None,
                      cleanup_ts=t0+B2_GROSS_CAP, deadline_ts=t0+B2_GROSS_CAP-CLEANUP)
        adapter.deadline_ts, adapter.cleanup_ts = record["deadline_ts"], record["cleanup_ts"]

    def _ready(self):
        require(not self.cancel["interrupted"] and not self.record["clock_errors"]
                and not self.record["deferred_interrupt"], "B2 invocation refused")

    def _gate(self, req=None, min_work=0.):
        """Supply admission callbacks to the shared watchdog, including every rearm."""
        record, adapter = self.record, self.adapter
        booking = req is None
        samples = record["open_clock_samples" if booking else "submit_clock_samples"]

        def check(at):
            self._ready()
            previous = samples[-1]["utc"] if samples else record["preflight_utc" if booking else "t_open_utc"]
            checked = _utc(adapter.utc_now())
            require(at >= record["last_clock"] and checked >= _utc(previous), "reversed B2 gate clock")
            sample = dict(mono=at, utc=checked.isoformat())
            samples.append(sample)
            record["last_clock"] = at
            expiry = min(_project(self.expiry, m, u) for m, u in b1._grant_anchors(record))
            require(at < expiry and checked < self.expiry, "expired B2 grant")
            if booking:
                _check_freshness(self.grant, checked)
                preopen = _preopen_span(record, at, checked)
                price = _admit_open(preopen, self.host)
                last = at + (PREOPEN - preopen) + (B2_GROSS_CAP - price["remaining_s"])
                cutoff = record["deadline_ts"]
            else:
                q = req["request"]
                require(digest(self.batch.instructions) == B2_REQUEST_WIRE_SHA256S[q], "changed submission")
                admission = _admit_dispatch(record, q, self.model, at, self.host)
                start, _, remaining = _lifetime(record, at)
                _check_start(record, start)
                cutoff = min(record["deadline_ts"], at + float(remaining - _decimal_seconds(CLEANUP)))
                host_spent = self.host - admission["host_left_s"]
                last = min(at + (host_allowance(BLOCK) - host_spent),
                           at + admission["host_left_s"] + admission["margin_s"])
                req["admission"] = admission
            post = adapter.clock()
            require(at <= post <= last and post < cutoff and post + b1._ENTRY_GUARD_S < expiry,
                    "insufficient B2 entry time")
            record["last_clock"] = sample["after"] = post
            self._ready()
            return post, cutoff

        def mark():
            self._ready()
            post, stamp = samples[-1]["after"], samples[-1]["utc"]
            if booking:
                record.update(opening_invoked=True, t_open_invoke=post, open_checked_utc=stamp, t0=post)
                record["timing"]["preopen_s"] = max(PREOPEN, _preopen_span(record, post, stamp))
                self.step = "open"
            else:
                req.update(t_send=post, t_send_utc=stamp, sample_count=len(samples))
                record["requests"].append(req)
                self.step = "request"

        def verify(after, armed, abs_cutoff, min_expiry):
            post, cutoff = check(after)
            cutoff = min(cutoff, abs_cutoff)
            remaining = min(min_expiry - post, armed - (post - after))
            if after + armed > cutoff or remaining <= 0 or remaining < min_work:
                return post, cutoff
            return None

        def before(at):
            _, cutoff = check(at)
            return mark, cutoff - at, min_work, verify

        return before

    def _open(self):
        record, adapter = self.record, self.adapter
        timing = record["timing"]
        self._ready()
        require(timing["positions_verified"], "B2 start positions unavailable")
        _admit_open(timing["preopen_s"], self.host)
        adapter._before_open_invoke = self._gate()
        try:
            self.session = adapter.open_session(CHAMBER_ID, CONFIG, B2_GROSS_CAP)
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
        timing["boot_s"] = _span(record["t0"], opened, record["open_checked_utc"], record["t_open_utc"])
        identity = session.session_id
        require(_new_id(identity, record["preflight_transactions"]), "reused B2 session")
        record["session_id"] = identity
        for key in b1._HANDLE_DEADLINES:
            if hasattr(session._session, key):
                value = getattr(session._session, key)
                if key == "deadline_remaining_s" and callable(value):
                    value = value()
                if key == "expires_at" and isinstance(value, datetime):
                    value = _utc(value).isoformat()
                record["handle_deadlines"][key] = value
        evidence = record["provider_deadline"] = _provider_deadline(record)
        adapter.cleanup_ts, adapter.deadline_ts, timing["deadline_s"] = _cutoffs(record)
        record.update(cleanup_ts=adapter.cleanup_ts, deadline_ts=adapter.deadline_ts)
        self._ready()
        require(record["opening_invoked"] and not adapter._opening_watchdog_fired
                and _integer(record["opening_timing"].get("duration_seconds"))
                and record["opening_timing"]["duration_seconds"] == B2_GROSS_CAP
                and record["opening_identity"].get("session_id") == identity
                and b1._identity_agrees(record["opening_identity"], identity), "unverified B2 opening")
        require(all((str(b1._config_version(session.config_version)) if key == "config_version"
                     else getattr(session, key)) == expected for key, expected in _DEVICE.items()),
                "changed B2 chamber")
        record["session"] = _DEVICE.copy()
        self.step = "admission"
        require(not evidence.get("invalid_sources") and _opening_started(record), "invalid B2 start or deadline")
        self.model = STRESS.observe(boot=timing["boot_s"])
        record["boot_admission"] = _admit_dispatch(record, 0, self.model, opened, self.host)

    def _checkpoint(self, phase):
        """Record the host clock pair used for dispatch or release, before pricing the next step."""
        now = _sample(self.adapter, self.record, phase)
        stamp = _sample_utc(self.adapter, self.record, phase + "_utc", previous=b1._before_close(self.record))
        self._ready()
        self.record["submit_clock_samples"].append(dict(mono=now, utc=stamp))
        return now, stamp

    def _submit(self, q):
        record, adapter = self.record, self.adapter
        self.step = "admission"
        self._ready()
        steps = self.schedule[q]
        price, _ = _price(steps, self.positions, self.model)
        self.batch = self.session.new_batch()
        for op, key, value in steps:
            if op == "SET":
                self.batch.set(key, value)
            else:
                require(op == "MSR", "invalid B2 command")
                self.batch.measure(key, 0)
        require(self.batch.instructions == self.wires[q], "changed B2 wire")
        now, stamp = self._checkpoint("dispatch")
        admission = _admit_dispatch(record, q, self.model, now, self.host)
        event = dict(event="dispatch", request=q, plan_digest=B2_REQUEST_WIRE_SHA256S[q], timestamp=now, utc=stamp,
                     session_id=record["session_id"], admission=admission, retries=0)
        record["dispatches"].append(event)
        _write_event(self.fd, event)
        req = dict(request=q, response_received=False, t_recv=None, t_recv_utc=None, sweep=None)
        adapter._before_submit_invoke = self._gate(req, price)
        adapter._last_csv_reader = None
        response = None
        try:
            response = adapter.submit_batch(self.batch, request_index=q)
            req["response_received"] = True
            req["t_recv"] = _sample(adapter, record, "receive", strict=True)
            req["t_recv_utc"] = _sample_utc(adapter, record, "receive_utc", previous=req["t_send_utc"])
            if req["t_recv_utc"] is not None:
                record["submit_clock_samples"].append(dict(mono=req["t_recv"], utc=req["t_recv_utc"]))
            self.step = "capture"
        finally:
            adapter._before_submit_invoke = None
            if "t_send" in req:
                _capture(self.fd, req, response, adapter._last_csv_reader)
                _write_event(self.fd, _raw_event(req))
        self._ready()
        require(req["csv_roundtrip_verified"], "unusable B2 envelope")
        self.step = "receipt"
        wall = _request_wall(req)
        require(0 < wall < B2_REQUEST_HARD_CAP_S and _lifetime(record, req["t_recv"])[2] >= CLEANUP,
                "late B2 receipt")
        self.step = "sweep"
        rows = req["rows"]
        opening = validate_request(BLOCK, q, rows, opening=self.opening_ref)
        rates = req["observation"] = derive_timing(BLOCK, q, rows, wall, self.model)
        sweep = req["sweep"] = evaluate_sweep(BLOCK, rows, self.knots, opening=self.opening_ref)
        req["t_evaluated"] = _sample(adapter, record, "evaluation")
        cpu = time.process_time()
        try:
            require(_sweep_ok(sweep), "failed B2 sweep")
            self.opening_ref, self.model = opening, self.model.observe(**rates)
        finally:
            req["policy_cpu_s"] = max(0., time.process_time()-cpu)
        self.step = "admission"
        req["t_release"], req["t_release_utc"] = self._checkpoint("release")
        req["continuation"] = _admit_dispatch(record, q+1, self.model, req["t_release"], self.host)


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

    def _close(self, stop, *, inferred=False):
        record, adapter = self.record, self.adapter
        host = b1.time.monotonic() if inferred else None
        at = record["t_close_start"] = _sample(adapter, record, "close_start")
        stamp = record["t_close_start_utc"] = _sample_utc(
            adapter, record, "close_start_utc", previous=b1._before_close(record))
        try:
            start, end, remaining = _lifetime(record, at)
            expiry = None if end is None else _floor_utc(end)
        except (ValueError, ArithmeticError, TypeError):
            # A known handle still gets the guarded one-second emergency release.
            start, expiry, remaining = None, None, Decimal(0)
            record["breach"] = "cleanup_clock"
        window = adapter._cleanup_window = b1._CleanupWindow(at, remaining, expiry, host)
        adapter.cleanup_ts = min(adapter.cleanup_ts, at + float(remaining))
        error = None
        try:
            if inferred:
                require(stamp is not None and not record["clock_errors"] and remaining > 0,
                        "withdrawn B2 release")
                recovery = record["recovery_observation"]
                active, _ = b1._snapshot_start_limit(record)
                window.last_utc, window.host_decision = _utc(stamp), b1.time.monotonic()
                window.check_host_origin = start is not None

                def check(bracket, left, *, pending):
                    if bracket["utc"] is not None:
                        checks = record["close_http_samples"] if window.entered else recovery["release_checks"]
                        checks.append(bracket)
                        if (start is not None and b1._start_projection(start, bracket["anchor"], bracket["utc"])
                                - b1._clock_skew(record) > _decimal_seconds(active)):
                            raise b1._InferredReleaseWithdrawn("chronology")

                adapter._cleanup_inferred_check = check
            record["stop_response"] = b1._project_stop_response(stop())
        except BaseException as exc:
            error = exc
            record["stop_response"] = getattr(exc, "stop_response", None)
        finally:
            adapter._cleanup_window = adapter._cleanup_inferred_check = None
            record["http_stop_response"] = getattr(adapter, "_last_http_stop_response", None)
        b1._record_cleanup_invoke(adapter, record)
        end = record["t_close_end"] = _sample(adapter, record, "close_end")
        record["t_close_end_utc"] = _sample_utc(adapter, record, "close_end_utc",
                                                previous=record["t_close_invoke_utc"] or stamp)
        duration = record["actual_close_s"] = _span(at, end, stamp, record["t_close_end_utc"])
        record["timing"]["close_s"] = max(CLEANUP, duration)
        if error is not None:
            event = record["close_interruption"] = _event(error, "close", duration)
            record["interruption"] = record["interruption"] or event
        if end > adapter.cleanup_ts or duration > CLEANUP:
            record["breach"] = record["breach"] or "cleanup_deadline"

    def run(self):
        record = self.record
        try:
            self._open()
            for q in range(2):
                self._submit(q)
        except BaseException as exc:
            record["breach"] = self.step
            now = _sample(self.adapter, record, "failure")
            if self.session is None:
                event = record["interruption"] = _event(exc, "open", now - record["t0"])
                diagnostic = event["diagnostic"]
                refused = not record["opening_invoked"] or (
                    diagnostic["error_class"] == "UserError" and diagnostic["http_status"] in (400, 401, 402, 403, 409, 422))
                record.update(opening_refused=refused, opening_uncertain=not refused)
            elif self.step == "request":
                req = record["requests"][-1]
                record["interruption"] = _event(exc, "request", now-req["t_send"], req["request"])
            else:
                # A scientifically failed response remains a received envelope in frozen replay.
                record["failure_class"] = b1._error_class(exc)
                if self.step == "opening_identity":
                    record["opening_uncertain"] = True
        finally:
            try:
                if self.session is not None and _new_id(self.session.session_id, record["preflight_transactions"]):
                    self._close(self.session.stop)
                elif self.session is None and record["opening_uncertain"]:
                    self._recover()
            finally:
                b1._postflight(self.adapter, record)
        record["timing"]["requests"] = _timing_entries(record, self.schedule)


def _dates(record):
    stamp = record["t_open_utc"]
    start = record["opening_timing"].get("started_on")
    if start is not None:
        with suppress(ValueError, OverflowError):
            if _utc_epoch(start) > 0:
                stamp = _floor_utc(_utc_epoch(start)).isoformat()
    date = _utc(stamp).astimezone(ZoneInfo("Europe/Zurich")).date().isoformat() if stamp else None
    return dict(started_on_utc=stamp, completed_utc=record["t_close_end_utc"], zurich_date=date)


def _b2_admit(timing, observations, *, cap_s=B2_GROSS_CAP):
    """Rebuild the frozen timing floors from each observed B2 prefix."""
    schedule = plans()[BLOCK]
    preopen = timing.get("preopen_s", PREOPEN)
    require(_bridge_finite(preopen) and preopen >= PREOPEN
            and _bridge_finite(timing["boot_s"]) and timing["boot_s"] >= 0
            and _bridge_finite(timing["deadline_s"]) and timing["deadline_s"] >= 0, "invalid session clock")
    require(_bridge_finite(timing["close_s"]) and timing["close_s"] >= CLEANUP, "cleanup budget")
    model = STRESS.observe(boot=timing["boot_s"])
    boot_charged = model.boot
    elapsed, host = preopen + boot_charged, 0.
    for q, observation in enumerate(observations):
        entry = timing["requests"][q]
        require(type(entry["request"]) is int and entry["request"] == q
                and type(entry["steps_sha256"]) is str and entry["steps_sha256"] == digest(schedule[q])
                and isinstance(entry["observed"], dict) and entry["observed"].keys() == asdict(BASE).keys(),
                "unmatched request metadata")
        require(all(_bridge_finite(entry[key]) and entry[key] >= 0 for key in (
            "wall_s", "host_s", "evaluation_s", "policy_cpu_s", "release_to_dispatch_s"))
            and 0 < entry["wall_s"] < B2_REQUEST_HARD_CAP_S and
            entry["evaluation_s"] + entry["policy_cpu_s"] + entry["release_to_dispatch_s"] <= entry["host_s"],
            "invalid request clock")
        model = model.observe(**entry["observed"]).observe(**observation)
        require(entry["observed"]["boot"] <= timing["boot_s"], "conflicting boot measurement")
        elapsed += model.boot - boot_charged
        boot_charged = model.boot
        elapsed += entry["wall_s"] + entry["host_s"]
        host += entry["host_s"]
    require(host <= host_allowance(BLOCK), "host budget exceeded")
    extra = timing["close_s"] - CLEANUP
    return _b2_boundary(len(observations), elapsed=elapsed + extra,
                        deadline_remaining=timing["deadline_s"] - elapsed - extra,
                        host_spent=host, observed=model, fresh=timing["fresh"], ambiguous=timing["ambiguous"],
                        positions_verified=timing["positions_verified"], cap_s=cap_s)


def _b2_replay(rows, knots, *, timing, interruption=None, cap_s=B2_GROSS_CAP):
    """Mirror bridge_replay.replay for B2, routing only admission through the local cap."""
    require(BLOCK in plans() and "q4" not in BLOCK, "unknown or shadow-only schedule")
    if isinstance(interruption, tuple):
        require(len(interruption) == 2, "expected request and exception")
        interruption = bridge_replay.interruption_event(BLOCK, interruption[1], request=interruption[0])
    elif interruption is not None:
        interruption = bridge_replay.validate_interruption(BLOCK, interruption)
    if timing is None:
        timing = bridge_replay.fixture_timing(BLOCK)
    requests = plans()[BLOCK]
    result = dict(**HOLDS, name=BLOCK, passed=False, planned=len(requests), attempted=0, received=0,
                  diagnostic_reached=False, retries=0, prefix_decision_required=False,
                  public={}, private=dict(boundaries=[], raw=[]))
    private = result["private"]
    received = []
    opening = None
    private.update(timing=bridge_replay._snapshot(timing), observations=[])
    closing = interruption is not None and interruption.phase == "close"
    try:
        if interruption is not None and interruption.phase == "open":
            return bridge_replay._stop(result, interruption)
        private["boundaries"].append(_b2_admit(timing, private["observations"], cap_s=cap_s))
        stop_at = interruption.request if interruption is not None else None
        responses = [] if stop_at == 0 else bridge_replay._responses(BLOCK, rows, private, stop_at)
        for q, steps in enumerate(requests):
            result["attempted"] = q + 1
            if stop_at == q:
                return bridge_replay._stop(result, interruption)
            require(q < len(responses), "missing request envelope")
            part = responses[q]
            # Preserve custody even when validation or timing lookup fails.
            private["raw"].append(bridge_replay._raw_record(q, part))
            result["received"] += 1
            result["diagnostic_reached"] |= any(tag == "probe/diagnostic" for op, _, tag in steps if op == "MSR")
            require("unpartitioned_payload" not in private, "ambiguous flat fixture")
            opening = validate_request(BLOCK, q, part, opening)
            require(isinstance(timing["requests"], list) and q < len(timing["requests"]) <= len(requests),
                    "unmatched request metadata")
            wall = timing["requests"][q]["wall_s"]
            current = Profile(**private["boundaries"][-1]["floors"])
            private["observations"].append(derive_timing(BLOCK, q, part, wall, current))
            private["boundaries"].append(_b2_admit(timing, private["observations"], cap_s=cap_s))
            sweep = evaluate_sweep(BLOCK, part, knots, opening=opening)
            if not sweep["passed"]:
                result["failed_sweep"] = sweep
                if q == 0:
                    result["missing_sweeps"] = sweep["missing_sweeps"]
                raise ValueError("failed held-out sweep")
            received.extend(part)
        if closing:
            return bridge_replay._stop(result, interruption)
        result.update(evaluate_day(BLOCK, received, knots))
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError):
        return bridge_replay._stop(result, interruption if closing and result["received"] == len(requests) else None)
    return result


def _reports(record, knots):
    requests = record["requests"]
    parts = [r["rows"] for r in requests if r["response_received"]]
    interruption = b1._frozen_event(record["interruption"])
    replayed = _b2_replay(parts, knots, timing=record["timing"], interruption=interruption, cap_s=B2_GROSS_CAP)
    counterfactual = bridge_replay.replay(BLOCK, parts, knots, timing=record["timing"], interruption=interruption)
    diagnostic = dict(cap_s=FROZEN_TURN26_CAP_S, passed=bool(counterfactual["passed"]),
                      stopped=bool(counterfactual.get("stopped", False)), replay_sha256=digest(counterfactual))
    billing = _billing(record)
    missing = [sign for sign, r in zip(("+1", "-1"), requests) if not r["csv_roundtrip_verified"]]
    missing.extend(("+1", "-1")[len(requests):])
    failed = next((r["sweep"] for r in requests if r["sweep"] and not _sweep_ok(r["sweep"])), None)
    report = dict(_HOLDS, block=BLOCK, complete=False, passed=False, failures=["Incomplete B2 day"])
    if not missing:
        report = evaluate_day(BLOCK, parts[0] + parts[1], knots)
    day_hash = None
    if report["passed"] is True:
        require(len(report["rows"]) == 332 and len(report["cells"]) == 28 and len(report["roles"]) == 8
                and set(report["D_lock"]) == {"1", "12"}, "incomplete B2 evaluation")
        day_hash = day_digest(report)
    complete = (len(requests) == 2 and all(r["sweep"] and _sweep_ok(r["sweep"])
                                           and "continuation" in r for r in requests))
    passed = (complete and day_hash is not None and replayed["passed"] is True
              and day_digest(replayed) == day_hash and billing["matched"] is True
              and not billing["opening_uncertain"] and not record["clock_errors"] and not record["local_errors"]
              and not record["deferred_interrupt"] and record["breach"] is None
              and record["interruption"] is None and record["close_interruption"] is None
              and record["t_close_invoke"] is not None and _within_budget(record))
    dates = _dates(record)
    day = dict(report, **dates, **_SESSION_POLICY, frozen_110s_counterfactual=diagnostic,
               day_digest=day_hash, failed_sweep=failed, missing_sweeps=missing,
               replay_sha256=digest(replayed), replay_passed=replayed["passed"],
               boundaries=replayed["private"]["boundaries"])
    public = dict(_HOLDS, **dates, **_SESSION_POLICY, frozen_110s_counterfactual_passed=diagnostic["passed"],
                  block=BLOCK, frozen=True, gross_reserved=B2_GROSS_CAP, retries=0,
                  planned=2, attempted=len(requests), received=len(parts), passed=bool(passed),
                  missing_sweeps=missing, day_digest=day_hash, reconciled=billing["matched"],
                  opening_refused=billing["opening_refused"], opening_uncertain=billing["opening_uncertain"])
    return public, day, billing


def _within_budget(record):
    timing = record["timing"]
    charged = timing["preopen_s"] + max(timing["boot_s"], STRESS.boot)
    elapsed, host = _session_usage(record, len(record["requests"]),
                                   record["t_close_start"], record["t_close_start_utc"])
    return (0 <= host <= host_allowance(BLOCK) and charged + elapsed + timing["close_s"] <= timing["deadline_s"]
            and record["t_close_end"] <= record["cleanup_ts"] and record["actual_close_s"] <= CLEANUP)


_GRANT = "b2_grant_copy.json"
_PRIVATE = "b2_private.json"
_PUBLIC = "b2_public.json"
_DAY = "b2_day.json"
_BILLING = "b2_billing_reconciliation.json"
_MANIFEST = "b2_custody_manifest.json"
_FILES = {_GRANT, _PRIVATE, _PUBLIC, _DAY, _BILLING, "events.jsonl"}


def _intent_event(record, grant):
    return dict(event="intent", when=record["preflight_utc"], inspection=record["inspection"],
                t_preflight=record["t_preflight"], grant_sha256=grant["grant_sha256"],
                **_SUPERSESSION)


def _closed_event(record, billing):
    return dict(event="closed", frozen=True, reconciled=billing["matched"], private_sha256=digest(record),
                interruption=record["interruption"], close_interruption=record["close_interruption"])


def _manifest(fd, record, intent):
    raw = {req["raw_filename"]: req["raw_sdk_sha256"] for req in record["requests"]}
    hashes = {name: _sha(_read_at(fd, name)) for name in _FILES | raw.keys()}
    require(all(hashes[name] == value for name, value in raw.items()), "changed B2 response")
    return dict(_HOLDS, block=BLOCK, intent_sha256=digest(intent), sha256=hashes)


def _final_state(intent, record, public, day, billing, manifest):
    receipt = dict(public, grant_sha256=intent["grant_sha256"], session_id=billing["session_id"],
                   wallet_before=billing["wallet_before"], wallet_after=billing["wallet_after"],
                   charge=billing["charge"], refund=billing["refund"], net_debit=billing["net_debit"],
                   timing_sha256=digest(record["timing"]), private_sha256=digest(record),
                   raw_sdk_sha256=[r["raw_sdk_sha256"] for r in record["requests"]],
                   replay_sha256=day["replay_sha256"], day_sha256=digest(day), billing_sha256=digest(billing),
                   manifest_sha256=digest(manifest), **_SUPERSESSION)
    return dict(intent, **receipt, receipt_sha256=digest(receipt))


def _seal(fd, intent, record, knots, cancel):
    if cancel["interrupted"]:
        record["deferred_interrupt"] = True
    cancel["sealed"] = True
    for req in record["requests"]:
        _verify_raw(fd, req)
    public, day, billing = _reports(record, knots)
    _write_event(fd, _closed_event(record, billing))
    for name, value in ((_PRIVATE, record), (_DAY, day), (_PUBLIC, public), (_BILLING, billing)):
        _write_at(fd, name, canonical(value))
    manifest = _manifest(fd, record, intent)
    _write_at(fd, _MANIFEST, canonical(manifest))
    return _final_state(intent, record, public, day, billing, manifest)


def _verify_trace(fd, record, grant, knots, billing):
    """Reprice each observed prefix, without using future receipts to approve a dispatch."""
    schedule, wires = _plan()
    requests, timing = record["requests"], record["timing"]
    inspection = b1._check_device(record["inspection"])
    positions = b1._position_evidence(grant, inspection)
    require(record["start_positions_evidence"] == positions
            and timing["positions_verified"] is positions["effective_positions_verified"]
            and record["cross_host_skew_s"] == grant["cross_host_skew_s"]
            and timing["synthetic"] is False and timing["fresh"] is True and timing["ambiguous"] is False
            and 0 <= len(requests) <= len(record["dispatches"]) <= min(2, len(requests)+1)
            and canonical(timing["requests"]) == canonical(_timing_entries(record, schedule)),
            "unbound B2 trace")
    host = grant["host_allowance_s"]
    _admit_open(record["t_preflight"] - record["t_start"], host)
    if record["opening_invoked"]:
        _check_freshness(grant, _utc(record["open_checked_utc"]))
        require(record["t_start"] <= record["login_end"] <= record["t_preflight"] <= record["t0"]
                and timing["preopen_s"] == max(PREOPEN, _preopen_span(record, record["t0"], record["open_checked_utc"]))
                and record["t0"] == record["t_open_invoke"] == record["open_clock_samples"][-1]["after"]
                and record["open_checked_utc"] == record["open_clock_samples"][-1]["utc"],
                "changed B2 booking clocks")
        _admit_open(timing["preopen_s"], host)
    if record["t_open"] is not None:
        require(timing["boot_s"] == _span(record["t0"], record["t_open"], record["open_checked_utc"],
                                          record["t_open_utc"]), "changed B2 boot duration")
    if record["t_close_end"] is not None:
        duration = _span(record["t_close_start"], record["t_close_end"],
                         record["t_close_start_utc"], record["t_close_end_utc"])
        require(record["actual_close_s"] == duration and timing["close_s"] == max(CLEANUP, duration),
                "changed B2 close duration")
    if record["provider_deadline"] is not None:
        require(canonical(record["provider_deadline"]) == canonical(_provider_deadline(record))
                and (record["cleanup_ts"], record["deadline_ts"], timing["deadline_s"]) == _cutoffs(record),
                "changed B2 deadlines")
    model = STRESS.observe(boot=timing["boot_s"])
    if requests:
        require(record["opening_invoked"] and _new_id(record["session_id"], record["preflight_transactions"])
                and record["session"] == _DEVICE and _opening_started(record)
                and record["opening_timing"]["duration_seconds"] == B2_GROSS_CAP
                and record["opening_identity"].get("session_id") == record["session_id"]
                and b1._identity_agrees(record["opening_identity"], record["session_id"])
                and not record["provider_deadline"].get("invalid_sources"),
                "changed B2 opening")
    if "cleanup_session_id" in record:
        require(_recovery_owner(record) == record["cleanup_session_id"], "changed B2 recovery")
    events = [_intent_event(record, grant)]
    opening = None
    cursor = 0
    previous = record["t_open"]
    samples = record["submit_clock_samples"]
    # Keep the same set of provider anchors as was available at each gate.
    prefix = dict(record, submit_clock_samples=[], t_close_start=None, t_close_start_utc=None,
                  t_close_invoke=None, t_close_invoke_utc=None)

    def checkpoint(mono, utc):
        nonlocal cursor
        require(cursor < len(samples) and samples[cursor] == dict(mono=mono, utc=utc),
                "unbound B2 clock sample")
        cursor += 1
        prefix["submit_clock_samples"] = samples[:cursor]

    if requests:
        require(canonical(record["boot_admission"]) == canonical(
            _admit_dispatch(prefix, 0, model, record["t_open"], host)), "changed B2 boot admission")
    for q, event in enumerate(record["dispatches"]):
        now = event["timestamp"]
        require(previous <= now, "B2 dispatch before release")
        checkpoint(now, event["utc"])
        admission = _admit_dispatch(prefix, q, model, now, host)
        events.append(dict(event="dispatch", request=q, plan_digest=digest(wires[q]), timestamp=now, utc=event["utc"],
                           session_id=record["session_id"], admission=admission, retries=0))
        require(canonical(event) == canonical(events[-1]), "changed B2 dispatch")
        if q == len(requests):
            require(record["breach"] is not None, "missing B2 send")
            break
        req = requests[q]
        _verify_raw(fd, req)
        events.append(_raw_event(req))
        count = req["sample_count"]
        require(type(req["request"]) is int and req["request"] == q and cursor < count <= len(samples)
                and now <= samples[cursor]["mono"] and samples[count-1]["after"] == req["t_send"]
                and samples[count-1]["utc"] == req["t_send_utc"], "unbound B2 send")
        prefix["submit_clock_samples"] = samples[:count]
        last = samples[count-1]
        admission = _admit_dispatch(prefix, q, model, last["mono"], host)
        require(canonical(req["admission"]) == canonical(admission)
                and b1._grant_valid(prefix, _utc(grant["expires_utc"]), req["t_send"], _utc(req["t_send_utc"])),
                "unapproved B2 dispatch")
        _admit_dispatch(prefix, q, model, req["t_send"], host)
        cursor = count
        if req["response_received"] and req["t_recv_utc"] is not None:
            checkpoint(req["t_recv"], req["t_recv_utc"])
        if req["sweep"] is not None:
            wall = _request_wall(req)
            require(0 < wall < B2_REQUEST_HARD_CAP_S and req["csv_roundtrip_verified"]
                    and req["t_send"] < req["t_recv"] <= req["t_evaluated"]
                    <= record["t_close_start"] and _lifetime(prefix, req["t_recv"])[2] >= CLEANUP,
                    "late B2 sweep")
            rows = req["rows"]
            reference = validate_request(BLOCK, q, rows, opening=opening)
            rates = derive_timing(BLOCK, q, rows, wall, model)
            sweep = evaluate_sweep(BLOCK, rows, knots, opening=opening)
            require(canonical(req["sweep"]) == canonical(sweep) and rates == req["observation"],
                    "changed B2 sweep or timing observations")
            model, opening, previous = model.observe(**rates), reference, req["t_evaluated"]
            if "t_release" in req:
                checkpoint(req["t_release"], req["t_release_utc"])
            if "continuation" in req:
                previous = req["t_release"]
                require(req["t_evaluated"] <= previous <= record["t_close_start"]
                        and canonical(req["continuation"]) == canonical(
                            _admit_dispatch(prefix, q+1, model, previous, host)), "changed B2 release")
        if q+1 < len(record["dispatches"]):
            require(req["sweep"] and _sweep_ok(req["sweep"]) and "continuation" in req,
                    "unqualified second B2 dispatch")
    events.append(_closed_event(record, billing))
    require(_read_at(fd, "events.jsonl") == b"".join(canonical(item) + b"\n" for item in events),
            "changed B2 event log")


def _private_mode(fd, mode):
    info = os.fstat(fd)
    require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == mode, "unsafe B2 permissions")


def verify_b2_sealed_bundle(output_dir, campaign_dir):
    """Reconstruct the committed decision from local evidence. Never contact a provider."""
    root, output = _campaign_root(campaign_dir), Path(output_dir).absolute()
    require(output.parent == root and _safe_segment(output.name), "wrong B2 evidence destination")
    _predecessor()
    knots = load_knots(_CALIBRATION)
    with _directory(root) as campaign, _directory(output) as fd, localcontext(b1._BRIDGE_CONTEXT):
        _private_mode(campaign, 0o700)
        _private_mode(fd, 0o700)
        require(os.path.samestat(os.stat(output.name, dir_fd=campaign, follow_symlinks=False), os.fstat(fd)),
                "unbound B2 campaign")
        first, last, marker = b1._transition_pair(campaign)
        authority = DEFAULT_CAMPAIGN_DIR
        if root != authority:
            with _directory(authority) as anchor:
                require(not os.path.sameopenfile(anchor, campaign)
                        and b1._transition_pair(anchor) == (first, last, marker), "split B2 authority")
        grant = json.loads(_read_at(fd, _GRANT), object_pairs_hook=_unique)
        record = json.loads(_read_at(fd, _PRIVATE), object_pairs_hook=_unique)
        require(_read_at(fd, _GRANT) == canonical(grant) and _read_at(fd, _PRIVATE) == canonical(record)
                and grant["campaign_dir"] == str(root) and grant["output_dir"] == output.name,
                "unbound B2 grant or record")
        validate_b2_grant(grant, now_utc=record["preflight_utc"])
        _prior(record["preflight_transactions"])
        intent = _intent(grant, record, str(authority))
        require(first == canonical(_transition(_GENESIS, intent)), "changed B2 intent")
        manifest = _manifest(fd, record, intent)
        require(set(os.listdir(fd)) == manifest["sha256"].keys() | {_MANIFEST}
                and _read_at(fd, _MANIFEST) == canonical(manifest), "changed B2 custody")
        for name in os.listdir(fd):
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600, "unsafe B2 file")
        public, day, billing = _reports(record, knots)
        _verify_trace(fd, record, grant, knots, billing)
        for name, value in ((_PUBLIC, public), (_DAY, day), (_BILLING, billing)):
            require(_read_at(fd, name) == canonical(value), "B2 result does not reproduce")
        final = _final_state(intent, record, public, day, billing, manifest)
        require(last == canonical(_transition(intent, final)), "changed B2 final receipt")
        return public


def execute_b2_live(grant_path, *, campaign_dir=None, adapter_factory=None):
    """One exclusive B2 campaign. No login until all local checks and both locks succeed."""
    grant = read_b2_grant(grant_path)
    verify_b2_offline_preflight(grant)
    knots = load_knots(_CALIBRATION)
    plan = _plan()
    journal = B2AuthorityJournal(campaign_dir or DEFAULT_CAMPAIGN_DIR)
    require(str(journal.root) == grant["campaign_dir"], "unapproved B2 campaign")
    with ExitStack() as stack, localcontext(b1._BRIDGE_CONTEXT):
        authority = journal
        if journal.root != DEFAULT_CAMPAIGN_DIR:
            authority = stack.enter_context(B2AuthorityJournal(DEFAULT_CAMPAIGN_DIR).locked())
            authority.check_unused()
        journal = stack.enter_context(journal.locked(anchor=authority if authority is not journal else None))
        journal.check_unused(grant["output_dir"])
        require(str(journal.root) == grant["campaign_dir"], "changed B2 root")
        validate_b2_grant(grant)
        start = _elapsed_clock()
        adapter = (adapter_factory or LiveB2ChamberAdapter)()
        require(isinstance(adapter, LiveB2ChamberAdapter), "stock B2 transport required")
        login_end = _elapsed_clock()
        _check_freshness(grant, _utc(adapter.utc_now()))
        try:
            prior, inspection = _preflight(adapter)
        except Exception:
            raise PermissionError("B2 provider preflight failed") from None
        _predecessor()
        checked, when = adapter.clock(), _utc(adapter.utc_now())
        require(all(map(finite, (start, login_end, checked))) and start <= login_end <= checked,
                "invalid B2 login clock")
        validate_b2_grant(grant, now_utc=when)
        _admit_open(checked - start, grant["host_allowance_s"])
        positions = b1._position_evidence(grant, inspection)
        require(positions["effective_positions_verified"], "unverified initial positions")
        record = dict(t_start=start, login_end=login_end, last_clock=checked, t_preflight=checked,
                      preflight_utc=when.isoformat(), preflight_transactions=prior, inspection=inspection,
                      start_positions_evidence=positions, cross_host_skew_s=grant["cross_host_skew_s"],
                      local_errors={}, clock_errors=[], deferred_interrupt=False)
        cancel = dict(interrupted=False, sealed=False)
        with journal.output(grant["output_dir"]) as fd, _defer_sigint(cancel):
            _write_at(fd, _GRANT, canonical(grant))
            _write_at(fd, "events.jsonl", canonical(_intent_event(record, grant)) + b"\n")
            intent = _intent(grant, record, str(authority.root))
            authority.begin_b2(intent)
            if authority is not journal:
                journal.begin_b2(intent)
            _Run(adapter, grant, record, fd, cancel, plan, knots).run()
            final = _seal(fd, intent, record, knots, cancel)
            authority.finish(intent, final)
            if authority is not journal:
                try:
                    journal.finish(intent, final)
                except BaseException:
                    authority._withdraw_marker()
                    raise
        return verify_b2_sealed_bundle(journal.root / grant["output_dir"], journal.root)

