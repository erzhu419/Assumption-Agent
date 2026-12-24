"""Offline B2 release tests. All provider traffic terminates inside HTTPAdapter.send."""
from datetime import UTC, datetime, timedelta
import fcntl
from hashlib import sha256
from http.client import HTTPResponse
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import signal
import socket
from stat import S_IMODE
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo
import zlib

from causalchamber import lab
from causalchamber.lab import api, chamber
from causalchamber.lab.lab import Lab
import pandas as pd
import pytest
import requests
import urllib3

from hegel_machine.track_b import bridge_b255 as bridge, bridge_eval, bridge_replay, bridge_timing
from hegel_machine.track_b import live_b1_transport as b1, live_b2_transport as live
from hegel_machine.track_b.p0_closure import PILOT_DIR
from track_b import run_b2_live as cli

ROOT = Path(__file__).resolve().parents[1]
PIN = "7d7a6cb851008eb5e73b0cbebacaf680671b89a6f36ae18c506f7b4fa8ec2c8c"
B2_PIN = "e54fdd4d4d43169ba41699e832025c95f426c0f197441d960664f6562e12ad87"
B2_COMMIT = "e005c93c63785bb8ed5466abfc50df70bd94d0c2"
TURN57_COMMIT = "fe767f43f09952f91b41b9969c69e96e17817561"
POLICY = dict(frozen_turn26_cap_s=110, session_cap_s=120,
              cold_start_policy="cold_boot_safe_120s_superseding_warm_standard_v1")
BINDINGS = dict(
    **POLICY, b1_live_predecessor_sha256=PIN, b2_attempt_1_predecessor_sha256=B2_PIN,
    b2_attempt_1_commit=B2_COMMIT,
    turn55_b2_r2_reference_sha256="a3ec7ec566d2bf7bcc8a666e5b2cdbc618e943838a9a11642c4ed0c7e227d43c",
    turn58_effective_reference_sha256="5d71e25226d12c0b575eef6637a084f7eb18357023d1e08f4b65503c26900494",
    superseded_budget_exception_id="TRACKB-BRIDGE-B255-B2-R2-GROSS-EXCEPTION-v1",
    budget_exception_id="TRACKB-BRIDGE-B255-B2-R2-120S-GROSS-EXCEPTION-v1",
)
B2_ID = "b1d5b581-4323-4d42-adae-5b72d37a7836"
SID = "00000000-0000-0000-0000-000000000002"
B1_IDS = ("63d78c6f-d57f-42f8-b8e4-a3f53466a521", "8e8e2dd6-613a-4db5-a055-6590a4165289")
CANARY = "SECRET_PROVIDER_TOKEN_XYZ"
START = "Reviewed standard 1.1 readback schema and start positions pol_1=0, pol_2=0"
LIMITS = ("Provider confirms 2 sequential requests, 93 ops / 176 rows with max MSR 16, "
          "91 ops / 160 rows with max MSR 12, 120 s session")
EXCEPTION = ("Approved append-only B2-r2 gross exception, 290 prior + 120 = 410 through B2-r2, "
             "210 above the original through-B2 plan of 200 and 10 above the original total ceiling of 400, "
             "610 projected through B4, preserving the frozen Turn-26 ledger")
HOLD = "B2 live transport is on HOLD (no action taken; authorized=false, permitted_gross=0)."
STOP = "B2 stopped on HOLD. Check the campaign journal offline. No retry."
TRANSITIONS = ("transition-0.json", "transition-1.json", "transition-1.committed")
REFUSAL = (ValueError, PermissionError)
ORIGIN = "https://offline.invalid/"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    attempts = []

    def block(*args, **kwargs):
        attempts.append(True)
        pytest.fail("Unexpected network or provider access")

    monkeypatch.setattr(socket.socket, "connect", block)
    monkeypatch.setattr(socket.socket, "connect_ex", block)
    monkeypatch.setattr(socket, "create_connection", block)
    monkeypatch.setattr(socket, "getaddrinfo", block)
    monkeypatch.setattr(lab, "login", block)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("NETRC", os.devnull)
    yield
    assert not attempts


def read(path):
    return json.loads(path.read_bytes())


def signed(grant, **changes):
    fields = dict(grant, **changes)
    fields.pop("grant_sha256", None)
    return dict(fields, grant_sha256=bridge.digest(fields))


@pytest.fixture
def grant(tmp_path):
    # This fictitious revision cannot pass the live checkout check.
    template = live.build_b2_grant_template(campaign_dir=tmp_path / "campaign")
    now = datetime.now(UTC)
    return signed(template, authorized=True, operator_authorization_ref="offline-fixture-only",
                  approved_transport_commit="a" * 40, budget_exception_acknowledged=True,
                  budget_exception_evidence=EXCEPTION, provider_limits_confirmed=True,
                  provider_limits_evidence=LIMITS, readback_and_start_positions_confirmed=True,
                  readback_and_start_positions_evidence=START,
                  host_ntp_sync_confirmed=True, host_ntp_sync_evidence=dict(
                      source="fixture NTP", host="offline WSL2", observed_utc=now.isoformat(), offset_s=-.1, rtt_s=.2),
                  expires_utc=(now + timedelta(days=4)).isoformat())


@pytest.mark.parametrize("args", [[], ["--grant", "missing"], ["--execute-b2-live"]])
def test_cli_default_hold_without_transport_import_or_writes(args, monkeypatch, tmp_path, capsys):
    import builtins

    original = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        assert not name.startswith("causalchamber")
        assert "live_b2_transport" not in name and "live_b2_transport" not in (fromlist or ())
        return original(name, globals, locals, fromlist, level)

    monkeypatch.chdir(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", guarded)
        main = runpy.run_path(str(ROOT / "scripts/track_b/run_b2_live.py"))["main"]
        assert main(args) == 0
    assert capsys.readouterr().out.strip() == HOLD
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("option", ["--retries", "--execute-b1-live", "--execute-b2", "--cap", "--purchase"])
def test_cli_rejects_scope_expansion(option):
    with pytest.raises(SystemExit) as error:
        cli.main([option])
    assert error.value.code == 2


def test_cli_template_and_verify_only(grant, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--print-grant-template"]) == 0
    template = json.loads(capsys.readouterr().out)
    assert template["authorized"] is template["budget_exception_acknowledged"] is False
    assert template["provider_limits_confirmed"] is template["readback_and_start_positions_confirmed"] is False
    assert template["host_ntp_sync_confirmed"] is False and template["host_ntp_sync_evidence"] == {}
    assert not any(key.startswith("warm_standard_") for key in template)
    assert template["cross_host_skew_s"] == 0. and template["host_allowance_s"] == 1.
    assert template["campaign_dir"] == str(PILOT_DIR / "bridge_b255_live_b2_r2")
    assert template == signed(template) and not list(tmp_path.iterdir())
    path = tmp_path / "test.json"
    path.write_bytes(bridge.canonical(grant))
    args = ["--verify-grant-only", "--grant", str(path)]
    assert cli.main(args) == 1
    assert capsys.readouterr().err.strip() == STOP
    checks = []
    monkeypatch.setattr(live, "verify_b2_offline_preflight", checks.append)
    assert cli.main(args) == 0 and checks == [grant]
    assert cli.main([*args, "--campaign-dir", str(tmp_path / "unapproved")]) == 1
    assert list(tmp_path.iterdir()) == [path]


def test_cli_redacts_failed_execution(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise PermissionError(CANARY)

    monkeypatch.setattr(live, "execute_b2_live", refuse)
    assert cli.main(["--execute-b2-live", "--grant", "missing"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.strip() == STOP


def test_fixed_pins_and_invariance(grant):
    raw = live.B1_LIVE_PREDECESSOR_PATH.read_bytes()
    assert len(raw) == 13768 and sha256(raw).hexdigest() == live.B1_LIVE_PREDECESSOR_SHA256 == PIN
    predecessor = json.loads(raw)
    assert bridge.canonical(predecessor) == raw
    frozen = predecessor["turn26_file_sha256"]
    assert len(frozen) == 45
    assert {k: sha256((ROOT / k).read_bytes()).hexdigest() for k in frozen} == frozen
    raw = live.B2_ATTEMPT_1_PREDECESSOR_PATH.read_bytes()
    assert len(raw) == 9353 and sha256(raw).hexdigest() == live.B2_ATTEMPT_1_PREDECESSOR_SHA256 == B2_PIN
    turn55 = json.loads(raw)
    assert bridge.canonical(turn55) == raw and turn55["frozen"] == predecessor["frozen"]
    assert turn55["b2_attempt_1"]["session_id"] == live.B2_ATTEMPT_1_SESSION_ID == B2_ID
    assert turn55["b2_attempt_1"]["live_b2_code_sha256"] == live._B2_ATTEMPT_1_CODE
    reference = turn55["b2_r2_reference"]
    assert reference["requests"] == predecessor["b2_reference"]["requests"]
    assert reference["budget_exception_id"] == BINDINGS["superseded_budget_exception_id"]
    assert bridge.digest(reference) == BINDINGS["turn55_b2_r2_reference_sha256"]
    effective = dict(reference, budget_exception_id=BINDINGS["budget_exception_id"], cap_s=120,
                     incremental_gross=120, wallet_floor=270, through_b2_r2=410, projected_through_b4=610)
    assert bridge.digest(effective) == BINDINGS["turn58_effective_reference_sha256"]
    assert bridge.CAPS["B2"] == 110 and live.TURN57_B2_R2_110S_COMMIT == TURN57_COMMIT
    expected = dict(predecessor["frozen"], version="b2_r2_120s_live_grant_v1", block="B2", authorized=True,
                    **BINDINGS, accepted_b1_r2_commit=predecessor["accepted_b1_r2_commit"],
                    b1_live_code_sha256=b1.compute_live_b1_code_hashes(),
                    expected_initial_wallet=390, permitted_gross=120, min_wallet_after=270,
                    max_bookings=1, max_requests=2, max_retries=0, allow_purchases=False,
                    allow_reserve=False, allow_transfers=False, allow_refund_reuse=False, allow_successors=False,
                    request_wire_sha256s=[r["wire_sha256"] for r in reference["requests"]])
    expected.update({k: reference[k] for k in ("plan_sha256", "wire_list_sha256",
                                               "frame_map_sha256", "calibration_sha256")})
    assert live._FIXED == expected
    for key, value in expected.items():
        assert grant[key] == value
        with pytest.raises(REFUSAL):
            live.validate_b2_grant(signed(grant, **{key: None}))
    assert live.compute_live_b2_code_hashes() == {
        k: sha256((ROOT / k).read_bytes()).hexdigest()
        for k in ("src/hegel_machine/track_b/live_b2_transport.py", "scripts/track_b/run_b2_live.py")}


@pytest.mark.parametrize("pin", ["TURN55_B2_R2_REF_SHA256", "TURN58_EFFECTIVE_REF_SHA256"])
def test_predecessor_requires_both_reference_pins(pin, monkeypatch):
    monkeypatch.setattr(live, pin, "0" * 64)
    with pytest.raises(ValueError, match="changed Turn-.* B2-r2 reference"):
        live._predecessor()


@pytest.mark.parametrize("field", ["B1_LIVE_PREDECESSOR_PATH", "B2_ATTEMPT_1_PREDECESSOR_PATH"])
def test_offline_preflight_rejects_changed_predecessor(grant, tmp_path, monkeypatch, field):
    path = tmp_path / "changed-predecessor.json"
    raw = getattr(live, field).read_bytes()
    path.write_bytes(raw[:-1] + b" ")
    monkeypatch.setattr(live, field, path)
    with pytest.raises(ValueError, match="changed Turn-.* predecessor"):
        live.verify_b2_offline_preflight(grant)


@pytest.fixture
def history():
    if not all((PILOT_DIR / name).is_dir() for name in
               ("bridge_b255_live_b1", "bridge_b255_live_b1_r2", "bridge_b255_live_b2")):
        pytest.skip("requires the three sealed operator campaigns")
    return read(live.B2_ATTEMPT_1_PREDECESSOR_PATH)["b2_attempt_1"]


def test_offline_preflight_replays_three_real_seals(grant, history, monkeypatch):
    # Only the new, uncommitted checkout lacks a real approval.
    monkeypatch.setattr(live, "_verify_transport_commit", lambda g: None)
    roundtrip = live._roundtrip_pandas_csv
    replays = []
    roots = []

    def observe():
        if "_hegel_b1_attempt1_verifier" in sys.modules:
            replays.append("B1")
        elif "_hegel_b2_attempt1_verifier" in sys.modules:
            mod = sys.modules["_hegel_b2_attempt1_verifier"]
            root = mod._CODE_ROOT
            assert root != ROOT and S_IMODE(root.stat().st_mode) == 0o700
            assert mod.PILOT_DIR == PILOT_DIR and mod._CALIBRATION == live._CALIBRATION
            assert mod.compute_live_b2_code_hashes() == history["live_b2_code_sha256"]
            assert mod.B1_LIVE_PREDECESSOR_PATH == root / "docs/track_b/TRACKB_TURN52_B1_PREDECESSOR.json"
            roots.append(root)
            replays.append("B2")
        else:
            replays.append("B1-r2")
        return roundtrip()

    monkeypatch.setattr(live, "_roundtrip_pandas_csv", observe)
    live.verify_b2_offline_preflight(grant)
    assert replays == ["B1", "B1-r2", "B2"]
    assert "_hegel_b2_attempt1_verifier" not in sys.modules and not roots[0].exists()


@pytest.mark.parametrize("changed", ["b2_private.json", "b2_custody_manifest.json", *TRANSITIONS])
def test_history_rejects_changed_b2_bytes(history, monkeypatch, changed):
    read_at = live._read_at

    def tamper(fd, name):
        return read_at(fd, name) + (b"\n" if name == changed else b"")

    monkeypatch.setattr(live, "_read_at", tamper)
    with pytest.raises(ValueError, match="changed B2 attempt 1"):
        live._verify_b2_attempt_1_seal(history)


def test_history_rejects_extra_b2_file(history, monkeypatch):
    listdir = os.listdir

    def extra(fd):
        names = listdir(fd)
        return names + ["extra"] if "b2_private.json" in names else names

    monkeypatch.setattr(live.os, "listdir", extra)
    with pytest.raises(ValueError, match="changed B2 attempt 1 custody"):
        live._verify_b2_attempt_1_seal(history)


def test_history_requires_original_receipt_and_failed_public(history):
    with pytest.raises(ValueError, match="changed B2 attempt 1 receipt"):
        live._verify_b2_attempt_1_seal(dict(history, receipt_sha256="0" * 64))
    with pytest.raises(ValueError, match="unverified B2 attempt 1 seal"):
        live._verify_b2_attempt_1_seal(dict(history, public=dict(history["public"], reconciled=True)))


@pytest.mark.parametrize("changed", [*live._CODE, "docs/track_b/TRACKB_TURN52_B1_PREDECESSOR.json"])
def test_history_rejects_changed_turn54_blobs(history, monkeypatch, changed):
    git = live._git

    def tamper(command, spec):
        assert command == "show" and spec.startswith(B2_COMMIT + ":Hegel Machine/")
        return git(command, spec) + (b"\n" if spec.endswith("/" + changed) else b"")

    monkeypatch.setattr(live, "_git", tamper)
    with pytest.raises(ValueError, match="changed Turn-54 B2 verifier"):
        live._verify_b2_attempt_1_seal(history)
    assert "_hegel_b2_attempt1_verifier" not in sys.modules


@pytest.mark.parametrize("changed", [None, *live._CODE])
def test_checkout_binds_each_committed_file(grant, monkeypatch, changed):
    looked_up = []

    def git(command, **kwargs):
        if command[-2:] == ["rev-parse", "HEAD"]:
            return grant["approved_transport_commit"].encode() + b"\n"
        assert command[-2] == "show" and command[-1].startswith("HEAD:Hegel Machine/")
        path = command[-1].removeprefix("HEAD:Hegel Machine/")
        looked_up.append(path)
        return (ROOT / path).read_bytes() + (b" " if path == changed else b"")

    monkeypatch.setattr(live.subprocess, "check_output", git)
    if changed:
        with pytest.raises(REFUSAL):
            live._verify_transport_commit(grant)
        assert changed in looked_up
    else:
        live._verify_transport_commit(grant)
        assert set(looked_up) == set(live._CODE)


@pytest.mark.parametrize("field,value", [
    ("version", "b2_live_grant_v1"), ("version", "b2_r2_live_grant_v1"),
    ("approved_transport_commit", B2_COMMIT), ("approved_transport_commit", TURN57_COMMIT),
    ("approved_transport_commit", "A" * 40), ("approved_transport_commit", "a" * 39),
    ("approved_transport_commit", live.REVIEWED_OFFLINE_COMMIT),
    ("approved_transport_commit", live.ACCEPTED_B1_R2_COMMIT),
    ("budget_exception_acknowledged", 1), ("budget_exception_evidence", "Pending " + EXCEPTION),
    ("budget_exception_evidence", "Revoked " + EXCEPTION),
    ("budget_exception_evidence", "Approved"), ("budget_exception_evidence", EXCEPTION + "x" * 1024),
    ("budget_exception_id", "TRACKB-BRIDGE-B255-B2-GROSS-EXCEPTION-v1"),
    ("budget_exception_id", BINDINGS["superseded_budget_exception_id"]),
    *(("budget_exception_evidence", EXCEPTION.replace(f" {n}", " 0"))
      for n in (290, 120, 410, 210, 200, 400, 10, 610)),
    ("budget_exception_evidence", "Approved 290 120 410 210 200 400 10 610"),
    ("provider_limits_confirmed", False), ("provider_limits_evidence", "Unconfirmed " + LIMITS),
    ("provider_limits_evidence", LIMITS.replace("confirms", "prohibits")),
    ("provider_limits_evidence", LIMITS.replace("confirms", "may allow")),
    ("provider_limits_evidence", "Maybe " + LIMITS),
    ("provider_limits_evidence", LIMITS.replace("sequential ", "")),
    ("provider_limits_evidence", LIMITS.replace("MSR 16", "MSR 13")),
    ("provider_limits_evidence", LIMITS.replace("MSR 12", "MSR 16")),
    ("provider_limits_evidence", LIMITS.replace("91 ops", "92 ops")),
    ("provider_limits_evidence", LIMITS.replace("120 s", "90 s")),
    ("provider_limits_evidence", LIMITS.replace("120 s", "110 s")),
    ("provider_limits_evidence", LIMITS.replace("120 s", "0.120 s")),
    ("provider_limits_evidence", LIMITS + " with 110 seconds approved"),
    ("provider_limits_evidence", LIMITS + " with 110.0 s approved"),
    ("provider_limits_evidence", LIMITS.replace("176 rows", "175 rows")),
    ("provider_limits_evidence", LIMITS.replace("160 rows", "159 rows")),
    ("provider_limits_evidence", LIMITS.replace("93 ops", "91 ops")),
    ("readback_and_start_positions_confirmed", False), ("readback_and_start_positions_evidence", "No " + START),
    ("readback_and_start_positions_evidence", START + ", pol_1=1"),
    ("host_ntp_sync_confirmed", False), ("host_ntp_sync_confirmed", 1), ("host_ntp_sync_evidence", {}),
    ("warm_standard_confirmed", True), ("warm_standard_evidence", {}),
    ("cross_host_skew_s", -.001), ("cross_host_skew_s", 1.001), ("cross_host_skew_s", False),
    ("host_allowance_s", True), ("host_allowance_s", .999), ("host_allowance_s", 3.001),
    ("operator_authorization_ref", " "), ("output_dir", "../b1"),
    ("expires_utc", "2020-01-01T00:00:00Z"), ("expires_utc", "2099-01-01T00:00:00"),
    ("unexpected", None),
])
def test_grant_refusals(grant, field, value):
    with pytest.raises(REFUSAL):
        live.validate_b2_grant(signed(grant, **{field: value}))


def test_ntp_freshness_and_exact_fields(grant):
    evidence = grant["host_ntp_sync_evidence"]
    now = datetime.fromisoformat(evidence["observed_utc"])

    def with_age(age):
        observed = (now - timedelta(seconds=age)).isoformat()
        return signed(grant, host_ntp_sync_evidence=dict(evidence, observed_utc=observed))

    for age in (-5., 900.):
        live.validate_b2_grant(with_age(age), now_utc=now)
    for age in (-5.000001, 900.000001):
        with pytest.raises(ValueError, match="stale or future"):
            live.validate_b2_grant(with_age(age), now_utc=now)
    for invalid in (dict(evidence, extra=True), dict(evidence, observed_utc="2026-12-24T13:00:00"),
                    dict(evidence, observed_utc=0), {k: v for k, v in evidence.items() if k != "observed_utc"}):
        with pytest.raises(REFUSAL):
            live.validate_b2_grant(signed(grant, host_ntp_sync_evidence=invalid))


@pytest.mark.parametrize("field,value", [
    ("source", ""), ("source", "x" * 257), ("host", " WSL2"), ("host", "test\nhost"),
    ("offset_s", True), ("offset_s", ".15"), ("offset_s", -.150001), ("offset_s", .150001), ("offset_s", .3168),
    ("rtt_s", False), ("rtt_s", 0), ("rtt_s", -.01), ("rtt_s", 1.000001),
])
def test_ntp_refusals(grant, field, value):
    evidence = dict(grant["host_ntp_sync_evidence"], **{field: value})
    with pytest.raises(ValueError, match="NTP"):
        live.validate_b2_grant(signed(grant, host_ntp_sync_evidence=evidence))


def test_grant_precision_and_hash_checks(grant, tmp_path):
    assert live.validate_b2_grant(grant) == grant
    for offset in (-.15, 0, .15):
        ntp = dict(grant["host_ntp_sync_evidence"], offset_s=offset, rtt_s=1)
        live.validate_b2_grant(signed(grant, host_ntp_sync_evidence=ntp))
    live.validate_b2_grant(signed(grant, host_allowance_s=3., cross_host_skew_s=1.,
                                  readback_and_start_positions_evidence="standard 1.1 readback zero initial positions"))
    with pytest.raises(REFUSAL):
        live.validate_b2_grant(dict(grant, grant_sha256="0" * 64))
    code = {name: "0" * 64 for name in grant["live_b2_code_sha256"]}
    with pytest.raises(REFUSAL):
        live.validate_b2_grant(signed(grant, live_b2_code_sha256=code))
    path = tmp_path / "duplicate.json"
    path.write_bytes(b'{"authorized":false,' + bridge.canonical(grant)[1:])
    with pytest.raises(REFUSAL):
        live.read_b2_grant(path)


@pytest.fixture(scope="module")
def knots():
    if b1._CALIBRATION.is_file():
        return bridge_eval.load_knots(b1._CALIBRATION)
    return {k: bridge_eval._Curve((0., 800.), (0., 800.), (0., 800.)) for k in ("pos", "neg")}


@pytest.fixture(scope="module")
def csv_parts(knots):
    data = pd.DataFrame(bridge.simulate_rows("B2", knots))
    frame = data.reindex(columns=sorted(bridge.STANDARD_COLUMNS), fill_value=0).astype("float64")
    for key in ("pol_1", "pol_2"):
        frame[key] = frame[key].astype("float32").astype("float64")
    frame["timestamp"] += 10000.
    assert frame.shape == (336, 100)
    return [part.to_csv(index=False) for part in (frame.iloc[:176], frame.iloc[176:])]


def http_response(sender, request, body, content_type="application/json", *,
                  truncated=False, gzip=False, chunk_end=None):
    """Send literal HTTP through http.client, urllib3, Requests and the SDK parser."""
    head = f"HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nConnection: close\r\n"
    if gzip:
        head += "Content-Encoding: gzip\r\n"
        body = zlib.compress(body, wbits=31)
    if chunk_end is None:
        head += f"Content-Length: {len(body)}\r\n\r\n"
    else:
        head += f"Transfer-Encoding: chunked\r\n\r\n{len(body):x}\r\n"
        body += chunk_end
    stream = BytesIO(head.encode() + (body[:-2] if truncated else body))
    parser = HTTPResponse(SimpleNamespace(makefile=lambda _: stream), method=request.method)
    parser.begin()
    raw = urllib3.response.HTTPResponse(body=parser, original_response=parser, status=200,
                                        preload_content=False, decode_content=False, headers=dict(parser.getheaders()))
    return sender.build_response(request, raw)


def attempt_1_page():
    """Use the three public transaction pairs and synthetic older IDs."""
    turn55 = read(live.B2_ATTEMPT_1_PREDECESSOR_PATH)
    b1_attempts = turn55["b1_attempts"]
    rows = []
    for attempt in (turn55["b2_attempt_1"], b1_attempts["bridge_b255_live_b1_r2"],
                    b1_attempts["bridge_b255_live_b1"]):
        rows.append(dict(kind="reconciliation", amount=attempt["refund"], balance_after=attempt["wallet_after"],
                         session_id=attempt["session_id"], transaction_id=attempt["reconciliation_transaction_id"]))
        rows.append(dict(kind="charge", amount=-attempt["charge"], balance_after=attempt["balance_after_charge"],
                         session_id=attempt["session_id"], transaction_id=attempt["charge_transaction_id"]))
    rows[0]["memo"] = CANARY
    for i in range(7):
        balance = 484 + 2 * i
        rows.append(dict(kind="reconciliation", amount=88, balance_after=balance,
                         session_id=f"older-{i}", transaction_id=f"refund-{i}"))
        rows.append(dict(kind="charge", amount=-90, balance_after=balance - 88,
                         session_id=f"older-{i}", transaction_id=f"charge-{i}"))
    return rows


class LocalProvider:
    """A single paused clock and a fresh account for each test, with no SDK login."""

    def __init__(self, tmp_path, grant, csv_parts):
        self.grant, self.path = grant, tmp_path / "offline.json"
        self.root = Path(grant["campaign_dir"])
        self.out = self.root / grant["output_dir"]
        self.now = 100.
        self.start = (datetime.now(UTC) + timedelta(days=1)).replace(hour=23, minute=30, second=0, microsecond=0)
        self.preopen, self.boot, self.wall = 5., 25., [33., 31.]
        self.parts = csv_parts.copy()
        self.calls, self.wires, self.alarms, self.limits = [], [], [], []
        self.wallet = 390
        self.history = attempt_1_page()
        self.chamber = dict(chamber_id="lt-aeon-dlpv", chamber_model="Light Tunnel Mk2",
                            mode="interactive", chamber_state="ready", session=None,
                            codebase_version="181cb9027176ae615ad878ac1578ea156609f927",
                            configs=[dict(chamber_config="standard", config_version="1.1")])
        self.opening = dict(session_id=SID, chamber_config="standard", config_version="1.1",
                            duration_seconds=120, notes=CANARY,
                            **{k: self.chamber[k] for k in ("chamber_id", "chamber_model", "codebase_version")})
        self.offset, self.lifetime = 0., 120.
        self.charge, self.balance_after_charge = -120, 270
        self.refund, self.unused = 8, 8.5
        self.stop_status, self.wallet_error, self.echo_error = 200, 0, 0
        self.active, self.experiments = [], []
        self.postflight_activity = None
        self.cut = self.timeout = None
        self.chunk_end = [None, None]
        self.gzip = self.lose_handle = self.omit_start = False
        self.adapters = []

    def clock(self):
        return self.now

    def utc_now(self):
        return self.start + timedelta(seconds=self.now - 100.)

    def run(self, **changes):
        self.grant = signed(self.grant, **changes)
        self.path.write_bytes(bridge.canonical(self.grant))
        return live.execute_b2_live(self.path, campaign_dir=self.root)

    def reply(self, sender, request):
        assert request.url.startswith(ORIGIN)
        path = request.url.removeprefix(ORIGIN).partition("?")[0]
        op = {"account": "account", "transactions": "history", "chambers/lt-aeon-dlpv": "inspect",
              "sessions": "open", f"sessions/{self.opening['session_id']}/instructions": "submit",
              f"sessions/{self.opening['session_id']}/stop": "stop"}[path]
        self.calls.append(op)
        armed, _ = signal.getitimer(signal.ITIMER_REAL)
        self.alarms.append((op, armed))
        self.limits.append((self.adapter.deadline_ts - self.now, self.adapter.cleanup_ts - self.now))
        assert request.method == ("GET" if op in {"account", "history", "inspect"} else "POST")
        if op == "account":
            payload = dict(account=dict(wallet=dict(credits=self.wallet, wallet_id="test-wallet"),
                                        sessions=self.active, experiments=self.experiments, email=CANARY))
        elif op == "history":
            assert request.url.endswith("?limit=20")
            payload = dict(transactions=self.history[:20])
        elif op == "inspect":
            self.now += self.preopen
            payload = dict(chamber=self.chamber)
        elif op == "open":
            self.intent = read(self.root / "transition-0.json")
            self.booking = json.loads(request.body)
            started = self.utc_now().timestamp() + self.offset
            self.opening.update(started_on=started, expires_on=started + self.lifetime)
            if self.omit_start:
                del self.opening["started_on"]
            self.now += self.boot
            self.wallet = self.balance_after_charge
            self.active = [self.opening]
            self.history.insert(0, dict(kind="charge", amount=self.charge, balance_after=self.balance_after_charge,
                                        session_id=self.opening["session_id"], transaction_id="charge"))
            payload = dict(session=self.opening.copy())
            if self.lose_handle:
                del payload["session"]["session_id"]
        elif op == "submit":
            q = len(self.wires)
            self.wires.append(json.loads(request.body)["instructions"])
            if q == 1:
                self.first_persisted = (self.out / "raw_sdk_response_req0.csv").read_bytes()
            if self.timeout == q:
                # Shorten the armed POSIX timer inside the real transport boundary.
                signal.setitimer(signal.ITIMER_REAL, .01)
                time.sleep(.15)
                pytest.fail("SIGALRM failed to interrupt the HTTP send")
            self.now += self.wall[q]
            mime = f"--B2\r\nContent-Type: text/csv\r\n\r\n{self.parts[q]}\r\n--B2--\r\n".encode()
            response = http_response(sender, request, mime, "multipart/mixed; boundary=B2",
                                     truncated=self.cut == q, gzip=self.gzip, chunk_end=self.chunk_end[q])
            if self.cut == q:
                self.cut_raw = response.raw
            return response
        else:
            self.release_at = self.now
            self.now += .75
            self.active = []
            if self.postflight_activity == "session":
                self.active = [self.opening]
            if self.postflight_activity == "experiment":
                self.experiments = [dict(experiment_id="other")]
            self.wallet = self.balance_after_charge + self.refund + self.wallet_error
            if self.refund:
                self.history.insert(0, dict(kind="reconciliation", amount=self.refund,
                                            balance_after=self.balance_after_charge + self.refund,
                                            session_id=self.opening["session_id"],
                                            transaction_id="refund", memo=CANARY))
            payload = dict(session=dict(session_id=self.opening["session_id"],
                                        refund=self.refund + self.echo_error, unused_seconds=self.unused))
            if self.stop_status != 200:
                response = requests.Response()
                response.status_code, response.request, response.url = self.stop_status, request, request.url
                response._content, response._content_consumed = b'{"error":"already stopped"}', True
                return response
        return http_response(sender, request, json.dumps(payload).encode())


@pytest.fixture
def case(grant, tmp_path, csv_parts, monkeypatch, knots):
    provider = LocalProvider(tmp_path, grant, csv_parts)
    # Pin once, before tests can alter the page or the provider can add new rows.
    prior_digest = bridge.digest(live._transaction_ids(provider.history))
    monkeypatch.setattr(live, "_prior_ids_sha256", lambda attempt: prior_digest)

    # Align grant validation and observations with the simulated Zurich rollover.
    class PreloginClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return provider.start

    monkeypatch.setattr(live, "datetime", PreloginClock)
    ntp = dict(grant["host_ntp_sync_evidence"], observed_utc=provider.start.isoformat())
    provider.grant = signed(grant, host_ntp_sync_evidence=ntp)

    class Disconnected(live.LiveB2ChamberAdapter):
        def __init__(self):
            self._opened = self._cleanup_attempted = False
            self._submitted = 0
            self._lab = object.__new__(Lab)
            client = self._lab._API = SimpleNamespace(_endpoint=ORIGIN, endpoint=ORIGIN, _stats_timing={},
                                                      _api_user="", _api_password="")
            client.make_request = api.API.make_request.__get__(client)
            provider.adapter = self
            provider.adapters.append(self)

        def clock(self):
            return provider.clock()

        def utc_now(self):
            return provider.utc_now()

    def reply(sender, request, **kwargs):
        return provider.reply(sender, request)

    sessions = []
    send = requests.Session.send

    def observe(session, request, **kwargs):
        sessions.append((session, kwargs["allow_redirects"]))
        return send(session, request, **kwargs)

    previous = signal.getsignal(signal.SIGALRM)
    reader = chamber.pd
    monkeypatch.setattr(live, "LiveB2ChamberAdapter", Disconnected)
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=provider.clock, process_time=time.process_time))
    monkeypatch.setattr(live, "DEFAULT_CAMPAIGN_DIR", provider.root)
    monkeypatch.setattr(live, "verify_b2_offline_preflight", live.validate_b2_grant)
    if not b1._CALIBRATION.is_file():
        monkeypatch.setattr(live, "load_knots", lambda path: knots)
    monkeypatch.setattr(requests.Session, "send", observe)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    yield provider
    assert signal.getsignal(signal.SIGALRM) == previous and signal.getitimer(signal.ITIMER_REAL) == (0., 0.)
    assert chamber.pd is reader
    assert len(sessions) == len(provider.calls) == len({id(s) for s, _ in sessions})
    for session, redirects in sessions:
        assert redirects is False and session.max_redirects == 0
        assert all(a.max_retries.total == 0 for a in session.adapters.values())
    for op, armed in provider.alarms:
        assert 0 < armed <= (6. if op == "stop" else 54.)


def sealed(case, *, passed=False, reconciled=True, submissions=2, **changes):
    public = case.run(**changes)
    assert public == read(case.out / "b2_public.json") == live.verify_b2_sealed_bundle(case.out, case.root)
    assert public["passed"] is passed and public["reconciled"] is reconciled
    assert public["b3_held"] is public["b4_held"] is public["p1_held"] is True
    assert public["retries"] == 0 and public["gross_reserved"] == 120 and public["frozen"] is True
    day = read(case.out / "b2_day.json")
    for report in (public, day):
        assert POLICY.items() <= report.items()
    assert public["frozen_110s_counterfactual_passed"] is day["frozen_110s_counterfactual"]["passed"]
    for key, value in bridge.HOLDS.items():
        assert public[key] is value
    assert case.calls.count("open") == 1 and case.calls.count("submit") == submissions
    assert case.calls[-2:] == ["account", "history"]
    assert case.booking == dict(chamber_id="lt-aeon-dlpv", chamber_config="standard", duration_seconds=120)
    assert case.intent == read(case.root / TRANSITIONS[0])
    final = read(case.root / TRANSITIONS[1])
    assert final["predecessor"] == case.intent["sha256"] == bridge.digest(case.intent["state"])
    assert final["sha256"] == bridge.digest(final["state"])
    assert case.intent["predecessor"] == bridge.digest(live._GENESIS)
    event = json.loads((case.out / "events.jsonl").read_bytes().splitlines()[0])
    for item in (live._GENESIS, case.intent["state"], event, final["state"]):
        assert BINDINGS.items() <= item.items()
        assert not any(key.startswith("warm_standard_") for key in item)
    assert case.intent["state"]["host_ntp_sync_evidence_sha256"] == bridge.digest(case.grant["host_ntp_sync_evidence"])
    assert case.intent["state"]["budget_exception"] == dict(
        evidence_sha256=bridge.digest(EXCEPTION), previous_gross=290, incremental_gross=120,
        through_b2_r2=410, original_through_b2=200, original_ceiling=400, projected_through_b4=610)
    assert read(case.root / TRANSITIONS[2])["transition_sha256"] == bridge.digest(final)
    assert read(case.out / "b2_grant_copy.json") == case.grant
    billing = read(case.out / "b2_billing_reconciliation.json")
    assert billing["matched"] is reconciled
    assert [bridge.digest(wire) for wire in case.wires] == list(live.B2_REQUEST_WIRE_SHA256S[:submissions])
    for path in [case.root, *case.root.rglob("*")]:
        assert S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)
        if path.is_file():
            assert CANARY.encode() not in path.read_bytes()
    return SimpleNamespace(public=public, private=read(case.out / "b2_private.json"), day=day, billing=billing)


def test_two_stock_requests_replay_and_zurich_receipt(case, knots):
    assert version("causalchamber") == "1.0.0" and version("requests") == "2.34.2"
    assert version("urllib3").startswith(("2.7.", "2.8."))
    result = sealed(case, passed=True)
    assert case.calls == ["account", "history", "inspect", "open", "submit", "submit", "stop", "account", "history"]
    assert case.limits[3] == (114., 120.)
    assert case.first_persisted == (case.out / "raw_sdk_response_req0.csv").read_bytes()
    assert [len(wire) for wire in case.wires] == [93, 91]
    assert result.public["received"] == 2
    assert result.billing["wallet_before"] == 390 and result.billing["wallet_after"] == 278
    assert [r["amount"] for r in result.billing["transactions"]] == [8, -120]
    assert [r["balance_after"] for r in result.billing["transactions"]] == [278, 270]
    assert [result.billing[k] for k in ("charge", "refund", "net_debit")] == [120, 8, 112]
    timing = result.private["timing"]
    assert timing["synthetic"] is False and timing["positions_verified"] is True
    assert timing["boot_s"] == case.boot and timing["preopen_s"] == 5.
    envelopes = []
    for q, n in enumerate((176, 160)):
        record = result.private["requests"][q]
        clock = timing["requests"][q]
        assert clock["wall_s"] == record["t_recv"] - record["t_send"] == case.wall[q]
        assert 0 <= sum(clock[k] for k in ("evaluation_s", "policy_cpu_s", "release_to_dispatch_s")) <= clock["host_s"]
        assert record["schema"]["shape"] == [n, 100] and record["schema"]["envelope_complete"] is True
        assert record["schema"]["has_default_range_index"] is True
        saved = case.out / f"raw_sdk_response_req{q}.csv"
        assert saved.read_bytes() == case.parts[q].encode()
        assert len(record["rows"]) == n and all(row["request"] == q for row in record["rows"])
        assert record["sweep"]["passed"] is True and set(record["sweep"]["D_lock_partial"]) == {"1", "12"}
        envelopes.append(record["rows"])
    events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
    dispatch = [(e["request"], e["plan_digest"]) for e in events if e["event"] == "dispatch"]
    assert dispatch == list(enumerate(live.B2_REQUEST_WIRE_SHA256S))
    replayed = bridge_replay.replay("B2", envelopes, knots, timing=timing)
    assert replayed["passed"] is True and replayed["received"] == 2
    assert result.day["frozen_110s_counterfactual"] == dict(
        cap_s=110, passed=True, stopped=False, replay_sha256=bridge.digest(replayed))
    day = bridge_eval.evaluate_day("B2", envelopes[0] + envelopes[1], knots)
    assert len(day["rows"]) == 332 and len(day["cells"]) == 28 and len(day["roles"]) == 8
    assert day["passed"] and set(day["D_lock"]) == {"1", "12"}
    assert bridge_eval.day_digest(result.day) == bridge_eval.day_digest(day)
    started = case.start + timedelta(seconds=case.preopen)
    for report in (result.day, result.public):
        assert report["day_digest"] == bridge_eval.day_digest(day)
        assert datetime.fromisoformat(report["started_on_utc"]) == started
        assert datetime.fromisoformat(report["completed_utc"]) >= started
        assert report["zurich_date"] == started.astimezone(ZoneInfo("Europe/Zurich")).date().isoformat()
        assert report["zurich_date"] != started.date().isoformat()


TURN58_TIMINGS = [
    # Charged preopen, boot, effective deadline, frozen 110 s pass, amended 120 s pass.
    (5., 27., 120., True, True),
    (5., 28.357225, 120., False, True),
    (5., 28.357225, 110., False, False),
    (5., 37.6469, 120., False, True),
    (5., 37.647, 120., False, False),
    (15.6469, 28.357225, 120., False, False),
]


def frozen_control(rows, knots, timing, interruption=None):
    frozen = bridge_replay.replay("B2", rows, knots, timing=timing, interruption=interruption)
    control = live._b2_replay(rows, knots, timing=timing, interruption=interruption, cap_s=110)
    assert bridge.canonical(control) == bridge.canonical(frozen)
    assert bridge.CAPS["B2"] == 110
    return frozen


@pytest.mark.parametrize("preopen,boot,deadline,old_pass,new_pass", TURN58_TIMINGS)
def test_turn58_replay_matrix_preserves_scientific_day(knots, preopen, boot, deadline, old_pass, new_pass):
    rows = bridge.simulate_rows("B2", knots)
    parts = bridge_replay.request_envelopes("B2", rows)
    timing = dict(bridge_replay.fixture_timing("B2"), preopen_s=preopen, boot_s=boot, deadline_s=deadline)
    original = bridge.digest([parts, timing])
    frozen = frozen_control(parts, knots, timing)
    amended = live._b2_replay(parts, knots, timing=timing)
    assert bridge.digest([parts, timing]) == original
    expected = bridge_eval.day_digest(bridge_eval.evaluate_day("B2", rows, knots))
    for result, passed in ((frozen, old_pass), (amended, new_pass)):
        assert result["passed"] is passed
        assert result["private"]["timing"] == timing
        if passed:
            assert len(result["private"]["boundaries"]) == 3
            assert bridge_eval.day_digest(result) == expected
        else:
            assert result["stopped"] and result["attempted"] == 0


@pytest.mark.parametrize("preopen,boot,deadline,old_pass,new_pass", TURN58_TIMINGS)
def test_turn58_stock_gates_and_sealed_diagnostic(case, knots, preopen, boot, deadline, old_pass, new_pass):
    case.preopen, case.boot = preopen, boot
    if deadline == 110.:
        # The provider lifetime starts at booking, after the charged preopen.
        case.lifetime = deadline - preopen
    result = sealed(case, passed=new_pass, submissions=2 if new_pass else 0)
    timing = result.private["timing"]
    assert (timing["preopen_s"], timing["boot_s"], timing["deadline_s"]) == pytest.approx(
        (preopen, boot, deadline), abs=1e-9)
    parts = [request["rows"] for request in result.private["requests"]]
    frozen = bridge_replay.replay("B2", parts, knots, timing=timing)
    amended = live._b2_replay(parts, knots, timing=timing)
    assert result.day["frozen_110s_counterfactual"] == dict(
        cap_s=110, passed=old_pass, stopped=not old_pass, replay_sha256=bridge.digest(frozen))
    assert result.public["frozen_110s_counterfactual_passed"] is old_pass
    assert result.day["replay_sha256"] == bridge.digest(amended)
    assert result.day["replay_passed"] is result.day["passed"] is new_pass
    if new_pass:
        assert result.public["day_digest"] == bridge_eval.day_digest(amended)
    else:
        assert result.private["breach"] == "admission" and not result.private["dispatches"]


@pytest.mark.parametrize("phase,request_index,received", [
    ("open", None, 0), ("request", 0, 0), ("request", 1, 1), ("close", None, 2),
])
def test_frozen_replay_interruption_parity(knots, phase, request_index, received):
    parts = bridge_replay.request_envelopes("B2", bridge.simulate_rows("B2", knots))
    timing = dict(bridge_replay.fixture_timing("B2"), deadline_s=120.)
    event = bridge_replay.interruption_event("B2", TimeoutError(), phase=phase, request=request_index)
    result = frozen_control(parts, knots, timing, event)
    assert result["stopped"] and result["received"] == received
    assert result["private"]["interruption"]["phase"] == phase
    if phase == "request":
        assert frozen_control(parts, knots, timing, (request_index, TimeoutError())) == result
    invalid = dict(result["private"]["interruption"], extra=True)
    with pytest.raises(ValueError, match="invalid interruption fields"):
        live._b2_replay(parts, knots, timing=timing, interruption=invalid)


@pytest.mark.parametrize("fault", ["empty", "missing", "truncated", "flat", "metadata", "failed_close"])
def test_frozen_replay_incomplete_parity(knots, fault):
    rows = bridge.simulate_rows("B2", knots)
    parts = bridge_replay.request_envelopes("B2", rows)
    timing = dict(bridge_replay.fixture_timing("B2"), deadline_s=120.)
    event = None
    if fault == "empty":
        parts = []
    elif fault == "missing":
        parts.pop()
    elif fault == "flat":
        parts = rows[:-1]
    elif fault == "metadata":
        timing["requests"].pop()
    else:
        parts[1].pop()
        if fault == "failed_close":
            event = bridge_replay.interruption_event("B2", TimeoutError(), phase="close")
    result = frozen_control(parts, knots, timing, event)
    assert not result["passed"] and result["stopped"]
    assert ("interruption" in result["private"]) == (event is not None)


def test_opening_must_confirm_codebase_when_chamber_listing_omits_it(case):
    del case.chamber["codebase_version"]
    result = sealed(case, passed=True)
    assert result.private["opening_identity"]["codebase_version"] == case.grant["codebase_version"]


def test_advancing_clock_reprices_both_dispatches_and_release(case, monkeypatch):
    def tick():
        case.now += .00001
        return case.now

    monkeypatch.setattr(case, "clock", tick)
    result = sealed(case, passed=True)
    first, second = result.private["requests"]
    a, b = result.private["timing"]["requests"]
    assert 0 < a["host_s"] == second["t_send"] - first["t_recv"]
    assert 0 < b["host_s"] == result.private["t_close_start"] - second["t_recv"]
    assert first["admission"]["host_left_s"] > second["admission"]["host_left_s"]


def test_conflicting_opening_codebase_cannot_release_first_request(case):
    case.opening["codebase_version"] = "0" * 40
    sealed(case, submissions=0, reconciled=False)
    assert case.calls.count("stop") == 1


def test_first_sweep_objective_failure_stops_before_negative_sweep(case):
    part = pd.read_csv(BytesIO(case.parts[0].encode()))
    rows = [r["index"] for r in bridge.frame_map("B2") if r["label"] == "+1/-50.7375/N/cell"]
    part.loc[rows, "ir_3"] += 50
    case.parts[0] = part.to_csv(index=False)
    result = sealed(case, submissions=1)
    assert result.public["received"] == 1 and result.day["missing_sweeps"] == ["-1"]
    failed = result.day["failed_sweep"]
    assert not failed["passed"] and set(failed["D_lock_partial"]) == {"1", "12"}
    assert "K=12/+1/A-: objective error" in failed["failures"]
    assert (case.out / "raw_sdk_response_req0.csv").read_bytes() == case.parts[0].encode()
    assert not list(case.out.glob("raw_sdk_response_req1*"))
    assert case.release_at == result.private["requests"][0]["t_recv"]
    assert case.calls[-3:] == ["stop", "account", "history"]


def test_negative_sweep_failure_keeps_both_envelopes(case):
    part = pd.read_csv(BytesIO(case.parts[1].encode()))
    rows = [r["index"] for r in bridge.frame_map("B2") if r["label"] == "-1/-50.7375/N/cell"]
    part.loc[rows, "ir_3"] += 50
    case.parts[1] = part.to_csv(index=False)
    result = sealed(case)
    assert result.public["received"] == 2 and result.public["day_digest"] is None
    assert "K=12/-1/A-: objective error" in result.day["failed_sweep"]["failures"]
    assert result.private["requests"][0]["sweep"]["passed"]
    for q, text in enumerate(case.parts):
        assert (case.out / f"raw_sdk_response_req{q}.csv").read_bytes() == text.encode()


@pytest.mark.parametrize("short", [False, True])
def test_stock_sensor_exact_in_live_and_quarantined_frames(case, short):
    sensor = "-0.014856100082397461"
    for q, text in enumerate(case.parts):
        lines = text.splitlines()
        column = lines[0].split(",").index("current_led_2_ir")
        row = lines[18].split(",")
        row[column] = sensor
        lines[18] = ",".join(row)
        if short and q == 1:
            lines.pop()
        case.parts[q] = "\n".join(lines) + "\n"
    result = sealed(case, passed=not short)
    for q, req in enumerate(result.private["requests"]):
        if short and q == 1:
            part, = read(case.out / req["raw_filename"])["csv_parts"]
            assert part["raw_csv_utf8"] == case.parts[q]
            column = part["columns"].index("current_led_2_ir")
            assert part["typed_rows"][17][column]["value"] == float(sensor)
        else:
            assert req["rows"][17]["current_led_2_ir"] == float(sensor)


@pytest.mark.parametrize("fault", ["surplus", "echo", "fraction", "lossy_sensor", "truncated_rows", "duplicate_column"])
def test_malformed_first_envelope_cannot_release_second(case, fault):
    lines = case.parts[0].splitlines()
    names, row = lines[0].split(","), lines[1].split(",")
    if fault == "surplus":
        row.append("123")
    elif fault == "echo":
        row[names.index("pol_1")] = "2.0"
    elif fault == "fraction":
        # The normal float parser rounds this non-integral counter to 1.0.
        second = lines[2].split(",")
        second[names.index("counter")] = "1.00000000000000000001"
        lines[2] = ",".join(second)
    elif fault == "lossy_sensor":
        row[names.index("current_led_2_ir")] = "-0.0148561000823974611"
    elif fault == "truncated_rows":
        lines.pop()
    else:
        names[0] = names[1]
    lines[0], lines[1] = ",".join(names), ",".join(row)
    case.parts[0] = "\n".join(lines) + "\n"
    result = sealed(case, submissions=1)
    assert case.calls.count("stop") == 1 and not list(case.out.glob("raw_sdk_response_req1*"))
    assert list(case.out.glob("raw_sdk_response_req0*"))
    assert result.public["day_digest"] is None


def test_second_sweep_must_reuse_first_opening_reference(case):
    part = pd.read_csv(BytesIO(case.parts[1].encode()))
    part.loc[:3, "vis_1"] = 530.
    part.loc[156:, "vis_1"] = 530.
    case.parts[1] = part.to_csv(index=False)
    result = sealed(case)
    first, second = [r["rows"] for r in result.private["requests"]]
    ref = bridge.validate_request("B2", 0, first)
    assert bridge.validate_request("B2", 1, second) != ref
    with pytest.raises(ValueError, match="center drift"):
        bridge.validate_request("B2", 1, second, opening=ref)
    assert result.public["day_digest"] is None


@pytest.mark.parametrize("q", [0, 1])
@pytest.mark.parametrize("gzip", [False, True])
def test_short_fixed_length_quarantines_decoded_tail(case, q, gzip):
    case.cut, case.gzip = q, gzip
    result = sealed(case, submissions=q + 1)
    assert len(case.cut_raw._decoded_buffer) > 0
    if q:
        assert (case.out / "raw_sdk_response_req0.csv").read_bytes() == case.parts[0].encode()
    else:
        assert not list(case.out.glob("raw_sdk_response_req1*"))
    assert case.calls.count("stop") == 1 and not (case.out / f"raw_sdk_response_req{q}.csv").exists()
    quarantined = read(case.out / f"raw_sdk_response_req{q}_quarantine.json")
    part, = quarantined["csv_parts"]
    assert part["raw_csv_utf8"] == case.parts[q]
    assert part["raw_csv_sha256"] == sha256(case.parts[q].encode()).hexdigest()
    schema = result.private["requests"][q]["schema"]
    assert schema["envelope_complete"] is False
    assert "IncompleteHttpResponseDefect" in schema["envelope_defects"]
    assert result.public["day_digest"] is None


@pytest.mark.parametrize("q", [0, 1])
@pytest.mark.parametrize("ending", [b"\r\n0\r\n\r\n", b"\r\n", b"\r", b"", b"XX"])
def test_chunk_data_survives_delimiter_failure(case, q, ending):
    case.chunk_end[q] = ending
    if ending == b"XX":
        # A malformed delimiter after a single small read leaves no prior captured prefix.
        case.parts[q] = "counter\n0\n"
    complete = ending == b"\r\n0\r\n\r\n"
    result = sealed(case, passed=complete, submissions=2 if complete else q + 1)
    req = result.private["requests"][q]
    assert req["csv_roundtrip_verified"] is complete
    raw = (case.out / req["raw_filename"]).read_bytes()
    if not complete:
        assert "IncompleteHttpResponseDefect" in req["schema"]["envelope_defects"]
        assert not req["rows"]
        part, = json.loads(raw)["csv_parts"]
        raw = part["raw_csv_utf8"].encode()
    assert raw == case.parts[q].encode()


@pytest.mark.parametrize("q", [0, 1])
def test_real_posix_watchdog_interrupts_each_request(case, q):
    case.timeout = q
    result = sealed(case, submissions=q + 1)
    assert case.calls[-3:] == ["stop", "account", "history"]
    assert result.private["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert result.public["received"] == q


@pytest.mark.parametrize("q", [0, 1])
def test_request_cap_is_strict_even_with_skew(case, q):
    case.boot = 5.
    case.wall[q] = 54.
    case.refund = case.unused = 0
    result = sealed(case, submissions=q + 1, cross_host_skew_s=1.)
    assert case.calls.count("stop") == 1 and not result.public["passed"]


@pytest.mark.parametrize("q,pause", [(0, 0), (0, 9), (0, 22), (1, 24)])
def test_suspended_request_charged_to_wall_and_repriced(case, monkeypatch, q, pause):
    case.boot = 5.
    utc = case.utc_now
    monkeypatch.setattr(case, "utc_now", lambda: utc() + timedelta(seconds=pause if len(case.wires) > q else 0))
    result = sealed(case, passed=not pause, submissions=1 if pause and not q else 2)
    req = result.private["requests"][q]
    timing = result.private["timing"]["requests"][q]
    assert timing["wall_s"] == case.wall[q] + pause and timing["host_s"] == 0.
    assert (req["sweep"] is None) == (timing["wall_s"] >= 54.)
    assert case.calls.count("stop") == 1


@pytest.mark.parametrize("before,after", [(0., 1.001), (.75, .375)])
def test_suspension_during_evaluation_debits_host_budget(case, monkeypatch, before, after):
    evaluate, utc = live.evaluate_sweep, case.utc_now

    def gate_clock():
        # UTC can advance before dispatch, then lose its lead over the course of the request.
        sending = not case.wires and getattr(case.adapter, "_before_submit_invoke", None)
        return utc() + timedelta(seconds=before if sending else 0.)

    def delayed(*args, **kwargs):
        monkeypatch.setattr(case, "utc_now", lambda: utc() + timedelta(seconds=after))
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(case, "utc_now", gate_clock)
    monkeypatch.setattr(live, "evaluate_sweep", delayed)
    result = sealed(case, submissions=1)
    timing, = result.private["timing"]["requests"]
    assert timing["wall_s"] == case.wall[0] and timing["host_s"] == after
    assert "continuation" not in result.private["requests"][0]
    assert case.calls.count("stop") == 1


def test_evidence_expires_during_offline_checks_before_login(case, monkeypatch):
    def wait(grant):
        live.validate_b2_grant(grant)
        case.start += timedelta(seconds=901)

    monkeypatch.setattr(live, "verify_b2_offline_preflight", wait)
    with pytest.raises(ValueError, match="stale or future"):
        case.run()
    assert not case.adapters and not (case.root / TRANSITIONS[0]).exists()


def test_ntp_expires_during_login_before_provider_preflight(case, monkeypatch):
    observed = (case.start - timedelta(seconds=899)).isoformat()
    monkeypatch.setattr(case, "utc_now", lambda: case.start + timedelta(seconds=2))
    with pytest.raises(ValueError, match="stale or future"):
        case.run(host_ntp_sync_evidence=dict(case.grant["host_ntp_sync_evidence"], observed_utc=observed))
    assert len(case.adapters) == 1 and not case.calls
    assert not (case.root / TRANSITIONS[0]).exists()


def test_ntp_expires_during_inspection_before_intent(case):
    observed = (case.start - timedelta(seconds=896)).isoformat()
    with pytest.raises(ValueError, match="stale or future"):
        case.run(host_ntp_sync_evidence=dict(case.grant["host_ntp_sync_evidence"], observed_utc=observed))
    assert case.calls == ["account", "history", "inspect"]
    assert not (case.root / TRANSITIONS[0]).exists()


def test_ntp_expires_after_intent_before_booking_without_charge(case, monkeypatch):
    utc = case.utc_now
    monkeypatch.setattr(case, "utc_now", lambda: utc() + timedelta(
        seconds=.25 if (case.root / TRANSITIONS[0]).exists() else 0))
    observed = (case.start - timedelta(seconds=895)).isoformat()
    public = case.run(host_ntp_sync_evidence=dict(case.grant["host_ntp_sync_evidence"], observed_utc=observed))
    assert "open" not in case.calls and public["opening_refused"] and public["frozen"] and not public["passed"]
    assert public["reconciled"] and live.verify_b2_sealed_bundle(case.out, case.root) == public
    billing = read(case.out / "b2_billing_reconciliation.json")
    assert billing["wallet_after"] == billing["wallet_before"] == 390 and billing["transactions"] == []
    assert billing["charge"] == billing["refund"] == billing["net_debit"] == 0
    assert (case.root / TRANSITIONS[2]).is_file()


def test_preopen_refuses_before_intent_at_15647_ms(case):
    case.preopen = 15.647
    with pytest.raises(REFUSAL):
        case.run()
    assert case.calls == ["account", "history", "inspect"]
    assert not (case.root / "transition-0.json").exists()


def test_preopen_uses_unrounded_boundary(case):
    case.preopen = 15.6469
    result = sealed(case, passed=True)
    assert result.private["timing"]["preopen_s"] == pytest.approx(15.6469)


def test_preopen_boot_and_close_charge_utc_pauses(case, monkeypatch):
    utc = case.utc_now

    def paused():
        extra = .25 if (case.root / "transition-0.json").exists() else 0.
        if case.active or "stop" in case.calls:
            extra += 2.125
        if "stop" in case.calls:
            extra += 1.
        return utc() + timedelta(seconds=extra)

    monkeypatch.setattr(case, "utc_now", paused)
    result = sealed(case, passed=True)
    timing = result.private["timing"]
    assert (timing["preopen_s"], timing["boot_s"], result.private["actual_close_s"]) == (5.25, 27.125, 1.75)


def test_increased_overhead_alone_exhausts_second_request_budget(case, knots):
    case.wall[0] = 42.
    result = sealed(case, submissions=1)
    rows = result.private["requests"][0]["rows"]
    assert bridge_eval.evaluate_sweep("B2", rows, knots)["passed"]
    model = bridge_timing.STRESS
    rates = bridge_timing.derive_timing("B2", 0, rows, case.wall[0], model)
    assert rates["overhead"] > model.overhead
    elapsed = 5 + model.boot + case.wall[0]
    args = dict(elapsed=elapsed, deadline_remaining=120 - elapsed)
    assert live._b2_boundary(1, **args)["margin_s"] > 0
    with pytest.raises(ValueError, match="remaining work"):
        live._b2_boundary(1, observed=model.observe(**rates), **args)
    assert case.calls[-3:] == ["stop", "account", "history"]


@pytest.mark.parametrize("delay,allowed", [(.125, True), (1.001, False)])
def test_mid_session_evaluation_charged_to_host_allowance(case, monkeypatch, delay, allowed):
    evaluate = live.evaluate_sweep

    def delayed(*args, **kwargs):
        if case.calls[-1] == "submit" and len(case.wires) == 1:
            assert (case.out / "raw_sdk_response_req0.csv").read_bytes() == case.parts[0].encode()
            case.now += delay
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(live, "evaluate_sweep", delayed)
    result = sealed(case, passed=allowed, submissions=2 if allowed else 1)
    if allowed:
        first = result.private["timing"]["requests"][0]
        assert first["evaluation_s"] >= delay and first["host_s"] >= delay
    assert case.calls.count("stop") == 1


def test_host_allowance_is_cumulative_across_sweeps(case, monkeypatch):
    evaluate = live.evaluate_sweep

    def delayed(*args, **kwargs):
        if case.calls[-1] == "submit":
            case.now += .625
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(live, "evaluate_sweep", delayed)
    result = sealed(case)
    assert [r["host_s"] for r in result.private["timing"]["requests"]] == [.625, .625]
    assert result.day["replay_passed"] is False


def test_wrong_booking_and_reordered_wires_stop_before_http(case):
    adapter = live.LiveB2ChamberAdapter()
    adapter.deadline_ts = adapter.clock() + 114.
    for duration in (90, 110):
        with pytest.raises(REFUSAL):
            adapter.open_session("lt-aeon-dlpv", "standard", duration)
    adapter._opened = True
    second = SimpleNamespace(instructions=bridge_timing.serialize(bridge.plans()["B2"][1]))
    for index in (0, 1):
        with pytest.raises(REFUSAL):
            adapter.submit_batch(second, request_index=index)
    assert not case.calls


@pytest.mark.parametrize("offset,skew,allowed", [(-1., 0., False), (-1., 1., True), (-1.001, 1., False)])
def test_clock_skew_tolerates_only_bounded_start_offset(case, offset, skew, allowed):
    case.offset = offset
    result = sealed(case, passed=allowed, reconciled=allowed, submissions=2 if allowed else 0,
                    cross_host_skew_s=skew)
    assert result.private["cross_host_skew_s"] == skew
    assert case.limits[3] == (114., 120.) and case.calls.count("stop") == 1


def test_missing_provider_start_uses_boot_receipt_for_zurich_date(case):
    case.omit_start = True
    result = sealed(case, passed=True)
    assert result.public["started_on_utc"] == result.private["t_open_utc"]
    assert result.day["zurich_date"] == case.utc_now().astimezone(ZoneInfo("Europe/Zurich")).date().isoformat()


@pytest.mark.parametrize("duration", [90, 110, 121])
def test_wrong_duration_uses_one_second_emergency_stop(case, duration):
    case.opening["duration_seconds"] = duration
    sealed(case, submissions=0, reconciled=False)
    stop_timer, = [timer for op, timer in case.alarms if op == "stop"]
    assert 0 < stop_timer <= 1.


def test_positive_skew_cannot_extend_deadline(case):
    case.boot = 5.
    case.lifetime = 82.
    # 77 s remain at boot return. Adding 1 s of skew would wrongly admit both sweeps.
    result = sealed(case, submissions=0, cross_host_skew_s=1.)
    assert result.private["timing"]["deadline_s"] < 110
    assert case.calls.count("stop") == 1


@pytest.mark.parametrize("refund,unused,skew,allowed", [
    (0, 0., 0., True), (31, 31., 0., True), (31, 31.001, 0., False),
    (31, 31., 1., True), (31, 31.001, 1., False), (32, 32., 1., False), (34, 34., 1., False),
])
def test_refund_ceiling_and_wallet_floor(case, refund, unused, skew, allowed):
    assert case.lifetime - case.boot - sum(case.wall) == 31
    case.refund, case.unused = refund, unused
    result = sealed(case, passed=allowed, reconciled=allowed, cross_host_skew_s=skew)
    assert result.billing["wallet_after"] == 270 + refund
    if allowed:
        assert result.billing["charge"] == 120 and result.billing["net_debit"] == 120 - refund


@pytest.mark.parametrize("fault", ["wallet_error", "echo_error", "charge"])
def test_financial_mismatch_blocks_otherwise_passing_day(case, fault):
    setattr(case, fault, 1)
    result = sealed(case, reconciled=False)
    assert result.public["received"] == 2 and case.calls.count("stop") == 1


@pytest.mark.parametrize("activity", ["session", "experiment"])
def test_postflight_activity_blocks_settlement(case, activity):
    case.postflight_activity = activity
    result = sealed(case, reconciled=False)
    assert result.billing["wallet_after"] == 278 and result.public["received"] == 2


def test_http_409_at_stop_has_one_attempt_and_independent_billing(case):
    case.stop_status = 409
    result = sealed(case)
    assert case.calls.count("stop") == 1 and result.public["received"] == 2
    assert result.private["close_interruption"]["diagnostic"]["http_status"] == 409


def test_prior_requires_real_turn55_postflight_ids():
    pin = "c90f87966da2408f1e83f64ec15ac99114d2c521a65a13ea6f1710c8d19d2084"
    attempt = live._predecessor()[1]
    assert live._prior_ids_sha256(attempt) == attempt["postflight_transaction_ids_sha256"] == pin
    synthetic = live._transactions(attempt_1_page())
    assert len(synthetic) == 20 and bridge.digest(live._transaction_ids(synthetic)) != pin
    with pytest.raises(ValueError, match="changed B2 attempt 1 transaction page"):
        live._prior(synthetic)
    private = PILOT_DIR / "bridge_b255_live_b2/b2/b2_private.json"
    if private.is_file():
        real = read(private)["postflight_transactions"]
        observed = bridge.digest(live._transaction_ids(real))
        assert observed == pin
        live._prior(real)


@pytest.mark.parametrize("refund,count", [(0, 1), (8, 2)])
def test_matching_attempt_1_page_rolls_off_only_oldest_rows(case, refund, count):
    prior = live._transactions(case.history)
    case.refund, case.unused = refund, float(refund)
    result = sealed(case, passed=True)
    assert len(prior) == 20 and result.private["preflight_transactions"] == prior
    current = result.private["postflight_transactions"]
    assert len(current) == 20 and current[count:] == prior[:20 - count]
    assert current[:count] == result.billing["transactions"]


def assert_history_refused_before_intent(case):
    with pytest.raises(PermissionError, match="B2 provider preflight failed"):
        case.run()
    assert case.calls == ["account", "history"]
    assert not (case.root / TRANSITIONS[0]).exists()


def test_different_account_with_same_wallet_path_refused_before_intent(case):
    for i, row in enumerate(case.history):
        row.update(transaction_id=f"other-tx-{i}", session_id=f"other-session-{i // 2}")
    assert len(case.history) == 20 and case.wallet == 390
    assert [r["balance_after"] for r in case.history[:3]] == [390, 306, 416]
    assert_history_refused_before_intent(case)


@pytest.mark.parametrize("change", ["incomplete", "swapped", "reordered"])
def test_preflight_requires_complete_ordered_attempt_1_page(case, change):
    if change == "incomplete":
        case.history.pop()
    elif change == "swapped":
        case.history[:2] = reversed(case.history[:2])
    else:
        case.history[-2:] = reversed(case.history[-2:])
    assert_history_refused_before_intent(case)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("field,value", [
    ("transaction_id", "other-tx"), ("session_id", SID), ("kind", "refund"), ("amount", 1), ("balance_after", 389),
])
def test_preflight_rejects_altered_attempt_1_entries(case, index, field, value):
    case.history[index][field] = value
    assert_history_refused_before_intent(case)


def test_readback_rejects_divergent_attempt_1_page(case):
    record = sealed(case, passed=True).private
    record["preflight_transactions"][-1]["transaction_id"] = "different-oldest-id"
    (case.out / "b2_private.json").write_bytes(bridge.canonical(record))
    with pytest.raises(ValueError, match="changed B2 attempt 1 transaction page"):
        live.verify_b2_sealed_bundle(case.out, case.root)


@pytest.mark.parametrize("change", ["duplicate", "unrelated", "retained"])
def test_full_history_binds_prior_page_and_only_one_charge(case, change, monkeypatch):
    reply = case.reply

    def page(sender, request):
        if request.url.startswith(ORIGIN + "transactions") and "stop" in case.calls:
            if change == "duplicate":
                case.history[0]["transaction_id"] = case.history[1]["transaction_id"]
            elif change == "unrelated":
                case.history[0]["session_id"] = B1_IDS[0]
            elif change == "retained":
                case.history[-3]["amount"] += 1
        return reply(sender, request)

    monkeypatch.setattr(case, "reply", page)
    result = sealed(case, reconciled=False)
    assert result.public["received"] == 2 and case.calls.count("stop") == 1


def test_uncertain_opening_recovers_unique_charge_and_releases_by_id(case):
    case.lose_handle = True
    result = sealed(case, submissions=0)
    assert case.calls[4:] == ["account", "history", "stop", "account", "history"]
    assert result.billing["session_id"] == SID and case.calls.count("stop") == 1
    recovery = result.private["recovery_observation"]
    charge, = recovery["fresh_transactions"]
    assert recovery["wallet_credits"] == charge["balance_after"] == 270
    assert charge["amount"] == -120 and charge["session_id"] == SID
    assert result.billing["charge"] == 120 and result.billing["wallet_after"] == 278


@pytest.mark.parametrize("amount,balance", [(-90, 270), (-110, 270), (-120, 280), (-110, 280)])
def test_recovery_refuses_incorrect_charge(case, amount, balance):
    case.lose_handle, case.charge, case.balance_after_charge = True, amount, balance
    result = sealed(case, submissions=0, reconciled=False)
    assert "stop" not in case.calls and result.public["opening_uncertain"]


def test_recovery_decision_survives_a_later_failed_clock(case, monkeypatch):
    case.lose_handle = True
    utc = case.utc_now

    def stop_clock():
        if case.calls[-1:] == ["stop"]:
            raise ValueError("clock unavailable")
        return utc()

    monkeypatch.setattr(case, "utc_now", stop_clock)
    result = sealed(case, submissions=0, reconciled=False)
    assert result.private["cleanup_session_id"] == SID
    assert "close_end_utc" in result.private["clock_errors"]
    assert case.calls.count("stop") == 1


@pytest.mark.parametrize("value", [live.SESSION_ID, *B1_IDS, B2_ID, "older-0"])
def test_forbid_reusing_any_old_session(case, value):
    case.opening["session_id"] = value
    # Exercise the historical exclusions even after those IDs roll off the page.
    assert not live._new_id(value, case.history[6:])
    result = sealed(case, submissions=0, reconciled=False)
    assert not case.wires and not result.public["passed"]


@pytest.mark.parametrize("fault", ["wallet", "history", "active", "experiments", "busy", "version", "codebase"])
def test_provider_must_be_idle_funded_and_pinned_before_intent(case, fault):
    if fault == "wallet":
        case.wallet = 416
    elif fault == "history":
        case.history[0]["balance_after"] = 416
    elif fault == "active":
        case.active.append(case.opening)
    elif fault == "experiments":
        case.experiments.append(dict(experiment_id="old"))
    elif fault == "busy":
        case.chamber["session"] = case.opening
    elif fault == "codebase":
        case.chamber["codebase_version"] = "0" * 40
    else:
        case.chamber["configs"][0]["config_version"] = "1.0"
    with pytest.raises(PermissionError, match="B2 provider preflight failed"):
        case.run()
    assert "open" not in case.calls and not (case.root / TRANSITIONS[0]).exists()


def test_override_consumes_default_and_declines_duplicate_before_login(case, tmp_path, monkeypatch):
    authority = tmp_path / "default"
    monkeypatch.setattr(live, "DEFAULT_CAMPAIGN_DIR", authority)
    sealed(case, passed=True)
    for name in TRANSITIONS:
        assert (authority / name).read_bytes() == (case.root / name).read_bytes()
    before = case.calls.copy()
    for destination in (case.root, authority, tmp_path / "new-override"):
        case.root = destination
        with pytest.raises(REFUSAL):
            case.run(campaign_dir=str(destination))
    assert case.calls == before and len(case.adapters) == 1


@pytest.mark.parametrize("fault", ["stale", "lock", "symlink"])
def test_existing_intent_or_unsafe_lock_blocks_login(case, tmp_path, fault):
    case.root.mkdir(mode=0o700)
    if fault == "stale":
        (case.root / TRANSITIONS[0]).write_bytes(b"{}")
    path = case.root / "campaign.lock"
    if fault == "symlink":
        path.symlink_to(tmp_path / "elsewhere")
    if fault == "lock":
        path.touch(mode=0o600)
        with path.open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(BlockingIOError):
                case.run()
    else:
        with pytest.raises((*REFUSAL, OSError)):
            case.run()
    assert not case.calls and not case.adapters


def test_historical_campaign_paths_forbidden_before_lock(grant):
    for path in (PILOT_DIR / "bridge_b255_live_b1", PILOT_DIR / "bridge_b255_live_b1_r2",
                 PILOT_DIR / "bridge_b255_live_b2", PILOT_DIR / "live_lt_aeon_dlpv_c3_v2",
                 live.ARCHIVE_DIR, live.C3_V5_ARCHIVE_DIR):
        with pytest.raises(REFUSAL):
            live.validate_b2_grant(signed(grant, campaign_dir=str(path)))


def test_readback_checks_evidence_at_recorded_preflight(case):
    result = sealed(case, passed=True)
    case.start += timedelta(days=1)
    assert live.verify_b2_sealed_bundle(case.out, case.root) == result.public
    observed = datetime.fromisoformat(result.private["preflight_utc"]) - timedelta(seconds=901)
    stale = signed(case.grant, host_ntp_sync_evidence=dict(
        case.grant["host_ntp_sync_evidence"], observed_utc=observed.isoformat()))
    (case.out / "b2_grant_copy.json").write_bytes(bridge.canonical(stale))
    with pytest.raises(ValueError, match="stale or future"):
        live.verify_b2_sealed_bundle(case.out, case.root)


def test_readback_rejects_all_changed_links(case, monkeypatch, tmp_path):
    sealed(case, passed=True)
    paths = [case.out / name for name in ("raw_sdk_response_req0.csv", "raw_sdk_response_req1.csv",
             "b2_day.json", "b2_public.json", "b2_private.json", "b2_billing_reconciliation.json",
             "b2_custody_manifest.json", "b2_grant_copy.json", "events.jsonl")]
    for path in [*paths, *(case.root / name for name in TRANSITIONS)]:
        raw = path.read_bytes()
        if path.name in ("b2_day.json", "b2_public.json"):
            changed = bridge.canonical(dict(json.loads(raw), day_digest="0" * 64))
        elif path.name == "b2_billing_reconciliation.json":
            changed = bridge.canonical(dict(json.loads(raw), matched=False))
        else:
            changed = raw + b"\n"
        path.write_bytes(changed)
        with pytest.raises(REFUSAL):
            live.verify_b2_sealed_bundle(case.out, case.root)
        path.write_bytes(raw)
    assert live.verify_b2_sealed_bundle(case.out, case.root)["passed"]
    changed_pin = tmp_path / "changed-predecessor.json"
    for field in ("B1_LIVE_PREDECESSOR_PATH", "B2_ATTEMPT_1_PREDECESSOR_PATH"):
        changed_pin.write_bytes(getattr(live, field).read_bytes() + b"\n")
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="changed Turn-.* predecessor"):
            patch.setattr(live, field, changed_pin)
            live.verify_b2_sealed_bundle(case.out, case.root)


def test_live_adapter_login_credential_precedence_and_sigint(monkeypatch):
    from causalchamber import lab

    seen = []

    def fake_login(*, credentials_file=None, verbose=True):
        seen.append((credentials_file, verbose))
        return SimpleNamespace(_API=SimpleNamespace())

    monkeypatch.setattr(lab, "login", fake_login)
    monkeypatch.delenv("CAUSALCHAMBER_USER", raising=False)
    monkeypatch.delenv("CAUSALCHAMBER_PASSWORD", raising=False)
    live.LiveB2ChamberAdapter()
    assert seen[-1] == (str(Path("~/.config/causalchamber/credentials.ini").expanduser()), False)

    monkeypatch.setenv("CAUSALCHAMBER_USER", "u")
    live.LiveB2ChamberAdapter()
    assert seen[-1] == (None, False)

    def interrupt(**kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(lab, "login", interrupt)
    with pytest.raises(KeyboardInterrupt):
        live.LiveB2ChamberAdapter()


def test_live_adapter_steers_from_suspend_inclusive_clock(monkeypatch):
    boot = [1000.]
    monkeypatch.setattr(live, "time", SimpleNamespace(CLOCK_BOOTTIME=7, monotonic=lambda: 100.,
                                                     clock_gettime=lambda clock: boot[0] if clock == 7 else None))
    monkeypatch.setattr(lab, "login", lambda **kwargs: SimpleNamespace())
    adapter = live.LiveB2ChamberAdapter()
    assert adapter._mono_origin == 1000.
    boot[0] += 60.
    assert adapter.utc_now() == adapter._utc_origin + timedelta(seconds=60.)
    for invalid in (1059., float("inf")):
        boot[0] = invalid
        with pytest.raises(ValueError):
            adapter.clock()


def test_live_adapter_utc_now_resists_backward_ntp_and_detects_host_suspend(monkeypatch):
    base = datetime(2026, 12, 24, 7, 0, 0, tzinfo=UTC)
    wall = [base + timedelta(seconds=3.)]
    mono = [1005.]

    class FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return wall[0]

    adapter = object.__new__(live.LiveB2ChamberAdapter)
    adapter._mono_origin = 1000.
    adapter._utc_origin = base
    adapter._last_utc = base
    monkeypatch.setattr(live, "datetime", FakeDateTime)
    monkeypatch.setattr(live.time, "monotonic", lambda: mono[0])
    # Backward wall step (-2 s behind monotonic progress) is ignored.
    first = adapter.utc_now()
    assert first == base + timedelta(seconds=5.)
    # Forward host suspension (+60 s wall while monotonic pauses) is observed immediately.
    wall[0] = base + timedelta(seconds=65.)
    second = adapter.utc_now()
    assert second == base + timedelta(seconds=65.)
    # Subsequent backward wall jump cannot move utc_now backward.
    wall[0] = base + timedelta(seconds=40.)
    third = adapter.utc_now()
    assert third == second


def test_alarm_after_complete_opening_200_preserves_identity_for_recovery(case, monkeypatch):
    case.lose_handle = False
    original_send = requests.adapters.HTTPAdapter.send

    def alarm_after_open(sender, request, **kwargs):
        resp = original_send(sender, request, **kwargs)
        if request.url.endswith("/sessions") and request.method == "POST":
            _ = resp.content
            os.kill(os.getpid(), signal.SIGALRM)
        return resp

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", alarm_after_open)
    result = sealed(case, passed=False, reconciled=True, submissions=0)
    assert result.private["opening_identity"]["session_id"] == SID
    assert result.private["cleanup_session_id"] == SID
    assert case.calls.count("stop") == 1


@pytest.mark.parametrize("boundary", ["call", "return"])
def test_alarm_at_opening_identity_projection_recovers_once(case, boundary):
    previous = sys.gettrace()

    def interrupt(frame, event, arg):
        if (event == boundary and frame.f_code.co_filename == live.__file__
                and frame.f_code.co_name == "project" and frame.f_back.f_code.co_name == "booking"):
            sys.settrace(None)
            os.kill(os.getpid(), signal.SIGALRM)
        return interrupt

    sys.settrace(interrupt)
    try:
        result = sealed(case, submissions=0)
    finally:
        sys.settrace(previous)
    assert result.private["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert result.private["opening_identity"]["session_id"] == result.private["cleanup_session_id"] == SID
    assert case.calls.count("stop") == 1
