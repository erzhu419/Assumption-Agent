"""Offline B1 transport contracts. Only test-specific, invalid-on-disk code pins."""

import base64
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
import fcntl
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import signal
import socket
from stat import S_IMODE
import subprocess
import time
from types import SimpleNamespace

from causalchamber import lab
from causalchamber.lab.exceptions import LabError, UserError
from causalchamber.lab.lab import Lab, Session
import numpy as np
import pandas as pd
import pytest

from hegel_machine.track_b import bridge_b255 as bridge, bridge_ledger as book
from hegel_machine.track_b import bridge_replay, bridge_timing, live_b1_transport as live
from hegel_machine.track_b.bridge_eval import _Curve, load_knots
from hegel_machine.track_b.p0_closure import PILOT_DIR, SESSION_ID
from track_b import run_b1_live as cli

ROOT = Path(__file__).resolve().parents[1]
_CALIBRATION = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
_CUSTODY = PILOT_DIR / "live_lt_aeon_dlpv_c3_v5/pilot_custody_manifest.json"
_HAS_PRIVATE_PILOT = _CALIBRATION.is_file() and _CUSTODY.is_file()
SOURCES = ("src/hegel_machine/track_b/live_b1_transport.py", "scripts/track_b/run_b1_live.py")
ADAPTER_CLASS = live.LiveB1ChamberAdapter
SOURCE_HASHES = live.compute_live_b1_code_hashes
CANARY = "SECRET_PROVIDER_TOKEN_XYZ"
HOLD = "B1 live transport is on HOLD (no action taken; authorized=false, permitted_gross=0)."
CONSUMED = "B1 authority slot already consumed; zero retries and zero reuse"
TRANSITIONS = ("transition-0.json", "transition-1.json", "transition-1.committed")
EVIDENCE = "Provider confirms 162 operations, 38 MSR groups of up to 13, 228 rows in one request"
START_EVIDENCE = "Reviewed standard 1.1 readback schema and start positions pol_1=0, pol_2=0"
DEVICE = dict(chamber_id="lt-aeon-dlpv", config="standard", config_version="1.1",
              model="Light Tunnel Mk2", codebase_version="181cb9027176ae615ad878ac1578ea156609f927")
SID = "00000000-0000-0000-0000-000000000001"
PRIOR = dict(kind="reconciliation", amount=76, balance_after=458, session_id=SESSION_ID, transaction_id="old")
CHARGE = dict(kind="charge", amount=-90, balance_after=368, session_id=SID, transaction_id="charge")
CREDIT = dict(kind="reconciliation", amount=15, balance_after=383, session_id=SID, transaction_id="credit")
TOPUP = dict(kind="topup", amount=458, balance_after=458, transaction_id="topup-0")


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
    yield
    assert not attempts


def signed(**fields):
    fields.pop("grant_sha256", None)
    return dict(fields, grant_sha256=bridge.digest(fields))


@pytest.fixture
def grant(monkeypatch):
    # Even a leaked pytest fixture cannot pass the actual source comparison.
    synthetic = {name: sha256(("mock:" + name).encode()).hexdigest() for name in SOURCES}
    monkeypatch.setattr(live, "compute_live_b1_code_hashes", synthetic.copy)
    # An injected mock login and the first adapter sample share one monotonic time base.
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: FakeB1Adapter.START_CLOCK))
    base = live.build_b1_grant_template()
    base.update(authorized=True, operator_authorization_ref="pytest-mock-only",
                approved_transport_commit="a" * 40, readback_and_start_positions_confirmed=True,
                readback_and_start_positions_evidence=START_EVIDENCE,
                provider_limits_confirmed=True, provider_limits_evidence=EVIDENCE,
                expires_utc=(datetime.now(UTC) + timedelta(days=1)).isoformat(),
                output_dir="mock-B1", host_allowance_s=1.)
    return signed(**base)


def test_frozen_offline_invariance_and_live_source_binding():
    hashes = live.compute_live_b1_code_hashes()
    assert hashes == {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}
    # The executable pins can be checked even when custody cannot be reconstructed.
    package = ROOT / "src/hegel_machine/track_b"
    sources = [*package.glob("bridge*.py"), *ROOT.glob("tests/test_track_b_bridge*.py"),
               ROOT / "scripts/track_b/verify_bridge_b255_offline.py",
               package / "p0_closure.py", package / "remote_pilot.py", package / "p1_planning.py"]
    pins = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in sources}
    assert len(pins) == 14
    assert bridge.digest(pins) == live.EXECUTABLE_BUNDLE_SHA256 == (
        "c9042218dd2b310a627c3bd1d0114bf10015698733bcc899e7bb6b1d7d3c2b0e")
    if not _HAS_PRIVATE_PILOT:
        with pytest.raises(ValueError):
            book.build_ledger()
        return
    ledger = book.build_ledger()
    assert ledger["source_sha256"] == pins and ledger["executable_bundle_sha256"] == live.EXECUTABLE_BUNDLE_SHA256
    assert bridge.digest(ledger) == live.INACTIVE_BRIDGE_LEDGER_SHA256 == (
        "a74a2663015cb3753696fdf148f318f7bd60c76d5c99bbb472ef22f4bffea679")
    bound = book.bind_executable_commit(ledger, "27dd8fc1688cd2abcb02b12954fcbab0fabc4a40")
    assert bridge.digest(bound) == live.REVIEWED_OFFLINE_MANIFEST_SHA256 == (
        "3ed264ce7eba8c0b01c60f073a31ec795f1a7c533fe680d608ecc9e13dcd4524")
    with pytest.raises(PermissionError):
        book.refuse_live(ledger)


@pytest.mark.parametrize("missing", [_CALIBRATION.parent.name, _CUSTODY.parent.name])
def test_offline_preflight_requires_private_mirrors(grant, monkeypatch, missing):
    monkeypatch.setattr(live, "_verify_transport_commit", lambda g: None)
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: missing not in path.parts and is_file(path))
    with pytest.raises(ValueError):
        live.verify_b1_offline_preflight(grant)


@pytest.mark.parametrize("args", [[], ["--grant", "missing"], ["--execute-b1-live"]])
def test_cli_hold(tmp_path, monkeypatch, capsys, args):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live, "execute_b1_live", lambda *a, **kw: pytest.fail("execution reached"))
    assert cli.main(args) == 0
    assert capsys.readouterr().out.strip() == HOLD
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [
    *[["--block", block] for block in ("B2", "B3", "B4", "P0", "P1")],
    ["--retries", "1"], ["--purchase"], ["--plan"], ["--cap", "91"], ["--execute-b1"],
])
def test_cli_rejects_extra_scope(args):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


def test_cli_template_and_offline_verification(tmp_path, grant, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--print-grant-template"]) == 0
    inactive = json.loads(capsys.readouterr().out)
    assert inactive["authorized"] is inactive["provider_limits_confirmed"] is False
    assert inactive["approved_transport_commit"] == inactive["readback_and_start_positions_evidence"] == ""
    assert inactive["campaign_dir"] == str(live.DEFAULT_CAMPAIGN_DIR.resolve())
    assert inactive["readback_and_start_positions_confirmed"] is False
    assert not list(tmp_path.iterdir())
    with pytest.raises((ValueError, PermissionError)):
        live.validate_b1_grant(inactive)
    path = tmp_path / "mock.json"
    path.write_bytes(bridge.canonical(grant))
    assert cli.main(["--grant", str(path), "--verify-grant-only"]) == 1
    monkeypatch.setattr(live, "_verify_transport_commit", lambda g: None)
    calls = []
    verify = live.verify_b1_offline_preflight if _HAS_PRIVATE_PILOT else live.validate_b1_grant

    def seen(value):
        calls.append(value)
        return verify(value)

    monkeypatch.setattr(live, "verify_b1_offline_preflight", seen)
    assert cli.main(["--grant", str(path), "--campaign-dir", str(tmp_path), "--verify-grant-only"]) == 1
    assert not calls
    assert cli.main(["--grant", str(path), "--verify-grant-only"]) == 0
    assert calls == [grant] and list(tmp_path.iterdir()) == [path]


def test_preflight_binds_git_head_and_both_runtime_blobs(grant, monkeypatch, tmp_path):
    # Test a clean view of the actual HEAD without committing or replacing the working files.
    # This in-memory check never writes a grant or constructs an adapter.
    if not (ROOT.parent / ".git").exists():
        with pytest.raises(ValueError, match="transport"):
            live.verify_b1_offline_preflight(grant)
        return

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT)

    head = git("rev-parse", "HEAD").decode().strip()
    files = {ROOT / name: git("show", "HEAD:Hegel Machine/" + name) for name in SOURCES}
    monkeypatch.setattr(live, "compute_live_b1_code_hashes", SOURCE_HASHES)
    monkeypatch.setattr(live, "_read_path", files.__getitem__)

    def scope(commit):
        return signed(**dict(grant, approved_transport_commit=commit, campaign_dir=str(tmp_path.resolve()),
                             live_b1_code_sha256=SOURCE_HASHES()))

    with pytest.raises(ValueError, match="HEAD"):
        live.verify_b1_offline_preflight(scope("b" * 40))
    for path, blob in files.items():
        files[path] = blob + b"\n# local drift"
        with pytest.raises(ValueError, match="differs from approved commit"):
            live.verify_b1_offline_preflight(scope(head))
        files[path] = blob
    if _HAS_PRIVATE_PILOT:
        assert bridge.digest(live.verify_b1_offline_preflight(scope(head))) == live.INACTIVE_BRIDGE_LEDGER_SHA256
    else:
        live._verify_transport_commit(scope(head))
        with pytest.raises(ValueError):
            live.verify_b1_offline_preflight(scope(head))


def test_grant_shape_digest_and_exact_types(grant):
    live.validate_b1_grant(grant)
    for key in grant:
        missing = grant.copy()
        del missing[key]
        with pytest.raises((ValueError, PermissionError)):
            live.validate_b1_grant(missing if key == "grant_sha256" else signed(**missing))
    for invalid in (None, [], signed(**grant, extra=True), dict(grant, grant_sha256="0" * 64),
                    dict(grant, output_dir="changed")):
        with pytest.raises((ValueError, PermissionError)):
            live.validate_b1_grant(invalid)
    for key, current in grant.items():
        if type(current) in (bool, int):
            alternate = int(current) if type(current) is bool else float(current)
            with pytest.raises((ValueError, PermissionError)):
                live.validate_b1_grant(signed(**dict(grant, **{key: alternate})))


@pytest.mark.parametrize("key,value", [
    ("version", "v2"), ("bridge_protocol", "other"), ("block", "B2"), ("authorized", False),
    ("operator_authorization_ref", "  "), ("operator_authorization_ref", "x" * 257),
    ("reviewed_offline_commit", "0" * 40), ("live_b1_code_sha256", {}),
    *(("approved_transport_commit", v) for v in ("", "A" * 40, "b" * 41, "a" * 39, live.REVIEWED_OFFLINE_COMMIT)),
    *(("campaign_dir", v) for v in ("", "relative", "/tmp/../root", "/tmp//root", "/tmp/dir\n")),
    ("readback_and_start_positions_confirmed", False),
    *(("readback_and_start_positions_evidence", v) for v in (
        "", START_EVIDENCE + " ", START_EVIDENCE + "\n", START_EVIDENCE + " refused",
        "unverified " + START_EVIDENCE, START_EVIDENCE + "a" * 1024, START_EVIDENCE + ".1",
        START_EVIDENCE.replace("1.1", "1.2"), START_EVIDENCE.replace("pol_1=0", "pol_1=90"),
        START_EVIDENCE.replace("readback", ""), START_EVIDENCE.replace("standard", "other"))),
    *((key + "_sha256", "0" * 64) for key in (
        "reviewed_offline_manifest", "inactive_bridge_ledger", "executable_bundle", "p0_closure",
        "p1_inactive", "plan", "wire_list", "single_request_wire", "frame_map")),
    ("chamber_id", "wrong"), ("config", "alternate"), ("config_version", "1.2"), ("model", "other"),
    ("mode", "queue"), ("codebase_version", "0" * 40), ("sdk_version", "1.0.1"),
    ("expected_initial_wallet", 485), ("permitted_gross", 89), ("permitted_gross", 91),
    ("min_wallet_after", 393), ("max_bookings", 2), ("max_requests", 2), ("max_retries", 1),
    *(("allow_" + key, True) for key in ("purchases", "reserve", "transfers", "refund_reuse", "successors")),
    ("max_retries", False), ("max_requests", True), ("host_allowance_s", True),
    ("host_allowance_s", .99), ("host_allowance_s", 3.01), ("expires_utc", "2000-01-01T00:00:00Z"),
    ("expires_utc", "2099-01-01T00:00:00"),
    *(("output_dir", value) for value in ("../escape", "..", ".hidden", "", "/abs", "a/b", "a" * 129)),
])
def test_redigested_field_cannot_expand_grant(grant, key, value):
    with pytest.raises((ValueError, PermissionError)):
        live.validate_b1_grant(signed(**dict(grant, **{key: value})))


def test_expiry_boundary_and_external_code_pins(grant):
    live.validate_b1_grant(signed(**dict(grant, readback_and_start_positions_evidence=
                                         "Standard v1.1 readback and zero start positions confirmed")))
    now = datetime.fromisoformat(grant["expires_utc"])
    with pytest.raises((ValueError, PermissionError)):
        live.validate_b1_grant(grant, now_utc=now)
    for allowance in (1, 2.5, 3.):
        live.validate_b1_grant(signed(**dict(grant, host_allowance_s=allowance)), now_utc=now - timedelta(seconds=1))
    for value in ("0" * 64, "g" * 64, "x", True):
        hashes = {**grant["live_b1_code_sha256"], SOURCES[0]: value}
        changed = signed(**dict(grant, live_b1_code_sha256=hashes))
        with pytest.raises((ValueError, PermissionError)):
            live.validate_b1_grant(changed)
        if value != "0" * 64:
            with pytest.raises((ValueError, PermissionError)):
                live.validate_b1_grant(changed, expected_code_hashes=hashes)


@pytest.fixture(scope="module")
def knots():
    if _HAS_PRIVATE_PILOT:
        return load_knots(_CALIBRATION)
    return {key: _Curve((0., 800.), (0., 800.), (0., 800.)) for key in ("pos", "neg")}


@pytest.fixture
def frame(knots):
    rows = bridge.simulate_rows("B1", knots)
    data = pd.DataFrame(rows).reindex(columns=sorted(bridge.STANDARD_COLUMNS), fill_value=0).astype("float64")
    for key in ("pol_1", "pol_2"):
        data[key] = data[key].astype("float32").astype("float64")
    data["timestamp"] += 10000.
    assert data.shape == (228, 100) and (data.dtypes == "float64").all()
    assert list(data["counter"]) == list(range(228))
    # Local multipart replies may be parsed before the fake adapter is called.
    # Use the production CSV evidence collector for those SDK calls too.
    with live._sdk_csv_evidence():
        yield data


class FakeBatch:
    def __init__(self):
        self.instructions = []

    def set(self, name, value):
        self.instructions.append(f"SET,{name},{float(value)}")

    def measure(self, count, delay):
        self.instructions.append(f"MSR,{count},{delay}")


class FakeB1Adapter:
    """All wallet movements and both clocks are local to a single fake account."""

    START_CLOCK = 100.

    def __init__(self, root, frame):
        self.root, self.response = root, frame
        self.now = self.START_CLOCK
        self.start = datetime.now(UTC)
        self.deadline_ts = self.cleanup_ts = float("inf")
        # The direct adapter returns a 15-credit refund even on a tight
        # 55.2 s handle. Keep that control feasible after the device span.
        self.boot, self.wall, self.close = 25.24, 40., 1.74
        self.wallet, self.stop_refund, self.credit_kind = 458, 15, "reconciliation"
        self._refund = None
        self.info = dict(DEVICE, mode="interactive", chamber_state="ready", idle=True)
        self.session = SimpleNamespace(**DEVICE, session_id=SID, new_batch=FakeBatch, stop=self.stop,
                                       expires_on=(self.start + timedelta(seconds=90)).timestamp())
        self.prior = [dict(PRIOR, notes=CANARY, email=CANARY)]
        self.active, self.calls = [], []
        self.open_error = self.submit_error = self.close_error = None
        self.opened_despite_error = self.wallet_unreachable = False
        self.change_history = lambda rows: rows

    @property
    def refund(self):
        if self._refund is not None:
            return self._refund
        return self.stop_refund if "stop" in self.calls else CREDIT["amount"]

    @refund.setter
    def refund(self, value):
        self._refund = value

    def clock(self):
        return self.now

    def utc_now(self):
        # Expose only complete microseconds on the simulated wall clock.
        # Nearest rounding would report a future tick for sub-microsecond steps.
        elapsed = Decimal(str(self.now)) - Decimal(str(self.START_CLOCK))
        return self.start + timedelta(microseconds=int(elapsed * 1_000_000))

    def factory(self):
        self.calls.append("factory")
        return self

    def account_snapshot(self):
        self.calls.append("account")
        if "open" in self.calls and self.wallet_unreachable:
            raise TimeoutError(CANARY)
        return dict(wallet_credits=self.wallet, active_sessions=self.active.copy())

    def transactions(self):
        self.calls.append("history")
        if "open" not in self.calls:
            return self.prior.copy()
        rows = self.prior.copy()
        if self.charged:
            rows.insert(0, dict(CHARGE, notes=CANARY))
            if self.refund and not self.active:
                rows.insert(0, dict(CREDIT, kind=self.credit_kind, amount=self.refund,
                                    balance_after=self.wallet, memo=CANARY))
        return self.change_history(rows)

    def inspect_chamber(self, chamber_id, config):
        self.calls.append("inspect")
        self.inspected = (chamber_id, config)
        return self.info.copy()

    def open_session(self, chamber_id, config, duration):
        self.calls.append("open")
        self.booking = (chamber_id, config, duration)
        self.limits_at_open = (self.deadline_ts - self.now, self.cleanup_ts - self.now)
        self.intent_at_open = read(self.root / "transition-0.json")
        self.now += self.boot
        self.charged = self.open_error is None or self.opened_despite_error
        if self.charged:
            self.wallet -= duration
            self.active = [dict(session_id=SID, chamber_id=chamber_id, config=config)]
        if self.open_error:
            raise self.open_error
        return self.session

    def submit_batch(self, batch):
        self.calls.append("submit")
        self.instructions = batch.instructions.copy()
        self.events_at_send = [json.loads(row) for row in (self.root / "mock-B1/events.jsonl").read_bytes().splitlines()]
        self.now += self.wall
        if self.submit_error:
            raise self.submit_error
        return self.response

    def stop(self):
        self.calls.append("stop")
        # Keep the exact simulated boundary (e.g. 169.74 + 1.74 = 171.48).
        self.now = float(Decimal(str(self.now)) + Decimal(str(self.close)))
        self.active = []
        self.wallet += self.refund
        if self.close_error:
            raise self.close_error

    def stop_session(self, session_id):
        self.calls.append(("cleanup", session_id))
        self.stop()
        return {}


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def case(tmp_path, frame, grant, knots):
    path, root = tmp_path / "mock.json", tmp_path / "campaign"
    grant = signed(**dict(grant, campaign_dir=str(root.resolve())))
    path.write_bytes(bridge.canonical(grant))
    fake = FakeB1Adapter(root, frame)

    def knots_loader():
        return knots

    def run():
        return live.execute_b1_live(path, campaign_dir=root, adapter_factory=fake.factory,
                                    offline_preflight_fn=lambda g: None, knots_loader=knots_loader)

    return SimpleNamespace(path=path, root=root, out=root / grant["output_dir"], fake=fake,
                           run=run, grant=grant, knots_loader=knots_loader)


def sealed(case, *, passed=False, matched=True):
    public = case.run()
    assert public == read(case.out / "b1_public.json") == live.verify_b1_sealed_bundle(
        case.out, case.root, knots_loader=case.knots_loader)
    intent = read(case.root / "transition-0.json")
    final = read(case.root / "transition-1.json")
    assert intent == case.fake.intent_at_open
    assert intent["sha256"] == bridge.digest(intent["state"]) == final["predecessor"]
    assert final["sha256"] == bridge.digest(final["state"])
    state = final["state"]
    assert intent["state"]["reconciled"] is False
    for entry in (intent["state"], state):
        assert entry["frozen"] is True and entry["gross_reserved"] == 90
        assert entry["attempts"] == 1 and entry["retries"] == entry["purchases"] == 0
    for entry in (public, state):
        assert entry["passed"] is entry["conditioning_screen_passed"] is passed
        assert entry["b2_to_b4_held"] is entry["p1_held"] is True
    for field, value in bridge.HOLDS.items():
        assert public[field] is value
    billing = read(case.out / "b1_billing_reconciliation.json")
    assert state["reconciled"] is billing["matched"] is matched
    assert case.fake.calls.count("open") == 1 and case.fake.calls.count("submit") <= 1
    for path in case.root.rglob("*"):
        if path.is_file():
            assert CANARY.encode() not in path.read_bytes()
    return SimpleNamespace(state=state, billing=billing, screen=read(case.out / "b1_screen.json"),
                           private=read(case.out / "b1_private.json"))


@pytest.mark.parametrize("updates", [
    {"provider_limits_confirmed": False}, {"provider_limits_evidence": " "},
    {"provider_limits_evidence": "162 operations, 38 MSR groups, 228 rows"},
    {"provider_limits_evidence": "162 operations, 38 MSR groups of up to 13"},
])
def test_provider_admission_hold_precedes_factory(case, updates):
    case.path.write_bytes(bridge.canonical(signed(**{**case.grant, **updates})))
    with pytest.raises(PermissionError, match="HOLD: provider admission for 162 ops / 38 MSR / 228 rows"):
        case.run()
    assert not case.fake.calls and not case.root.exists()


@pytest.mark.parametrize("bad", ["grant", "parent", "lock", "output", "existing", "duplicate-key"])
def test_rejects_redirected_or_ambiguous_inputs_before_adapter(case, bad):
    if bad == "grant":
        target = case.path.rename(case.path.with_suffix(".real"))
        case.path.symlink_to(target)
    elif bad == "duplicate-key":
        case.path.write_bytes(b'{"authorized":false,' + case.path.read_bytes()[1:])
    elif bad == "parent":
        case.root.symlink_to(case.path.parent, target_is_directory=True)
    else:
        case.root.mkdir(mode=0o700)
        if bad == "existing":
            case.out.mkdir()
        else:
            (case.root / "campaign.lock" if bad == "lock" else case.out).symlink_to(case.path.parent / "absent")
    with pytest.raises((OSError, ValueError)):
        case.run()
    assert case.fake.calls == []
    assert not (case.root / "transition-0.json").exists()


@pytest.mark.parametrize("content", [b"", b"{", b"{}"])
def test_any_existing_intent_consumes_authority(case, content):
    case.root.mkdir(mode=0o700)
    intent = case.root / "transition-0.json"
    intent.write_bytes(content)
    with pytest.raises(PermissionError, match=CONSUMED):
        case.run()
    assert case.fake.calls == [] and intent.read_bytes() == content


def test_exclusive_lock_precedes_provider(case):
    case.root.mkdir(mode=0o700)
    lock = case.root / "campaign.lock"
    lock.touch(mode=0o600)
    with lock.open("rb") as sibling:
        fcntl.flock(sibling, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises((BlockingIOError, PermissionError)):
            case.run()
        assert not case.fake.calls and not case.out.exists()


@pytest.mark.parametrize("boot,refund,kind", [(25.24, 15, "reconciliation"), (27., 0, "refund"), (27., 15, "refund")])
def test_complete_one_use_booking(case, boot, refund, kind):
    fake = case.fake
    fake.boot, fake.refund, fake.credit_kind = boot, refund, kind
    result = sealed(case, passed=True)
    assert fake.calls == ["factory", "account", "history", "inspect", "open", "submit", "stop", "account", "history"]
    assert fake.booking == (*fake.inspected, 90) == ("lt-aeon-dlpv", "standard", 90)
    assert fake.limits_at_open == (84., 90.)
    assert fake.instructions == bridge_timing.serialize(bridge.plans()["B1"][0])
    assert bridge.digest(fake.instructions) == live.B1_SINGLE_WIRE_SHA256
    assert [event["event"] for event in fake.events_at_send].count("dispatch") == 1
    assert read(case.out / "b1_grant_copy.json") == case.grant
    for key in ("grant_sha256", "reviewed_offline_commit", "reviewed_offline_manifest_sha256",
                "inactive_bridge_ledger_sha256", "live_b1_code_sha256", "plan_sha256",
                "single_request_wire_sha256", "frame_map_sha256", "output_dir"):
        assert fake.intent_at_open["state"][key] == case.grant[key]
    assert fake.intent_at_open["state"]["preflight_transaction_count"] == 1
    assert fake.intent_at_open["state"]["preflight_transaction_ids"] == ["old"]
    for entry in (result.billing, result.state):
        assert (entry["wallet_before"], entry["wallet_after"]) == (458, 368 + refund)
        assert (entry["charge"], entry["refund"], entry["net_debit"]) == (90, refund, 90 - refund)
        assert entry["session_id"] == SID
    assert result.screen["conditioning_screen_passed"] is True
    timing = result.private["timing"]
    assert timing["synthetic"] is False and timing["preopen_s"] == 5. and timing["close_s"] == 6.
    assert timing["positions_verified"] is timing["fresh"] is True and timing["ambiguous"] is False
    request, = timing["requests"]
    assert request["wall_s"] == pytest.approx(fake.wall)
    assert request["observed"]["boot"] == timing["boot_s"] == pytest.approx(boot)
    assert len(result.private["rows"]) == 228
    raw = (case.out / "raw_sdk_response.csv").read_bytes()
    assert raw == fake.response.to_csv(index=False).encode()
    assert result.state["raw_sdk_sha256"] == sha256(raw).hexdigest()
    assert result.state["screen_sha256"] == bridge.digest(result.screen)
    for path in (case.root, *case.root.rglob("*")):
        assert S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)
    # A different output and a different (also synthetic) grant cannot spend the refund.
    calls = fake.calls.copy()
    case.path.write_bytes(bridge.canonical(signed(**dict(case.grant, output_dir="second"))))
    with pytest.raises(PermissionError, match=CONSUMED):
        case.run()
    assert fake.calls == calls and not (case.root / "second").exists()


@pytest.mark.parametrize("bad", [False, True])
def test_cli_returns_mock_result_status_and_redacts_provider_text(case, bad, monkeypatch, capsys):
    if bad:
        case.fake.submit_error = LabError(503, CANARY)
    execute = live.execute_b1_live

    def mocked(path, *, campaign_dir):
        return execute(path, campaign_dir=campaign_dir, adapter_factory=case.fake.factory,
                       offline_preflight_fn=lambda g: None, knots_loader=case.knots_loader)

    monkeypatch.setattr(live, "execute_b1_live", mocked)
    status = cli.main(["--grant", str(case.path), "--campaign-dir", str(case.root), "--execute-b1-live"])
    capture = capsys.readouterr()
    assert status == int(bad) and CANARY not in capture.out + capture.err
    assert case.fake.calls.count("submit") == case.fake.calls.count("stop") == 1
    assert read(case.root / "transition-1.json")["state"]["passed"] is (not bad)


def test_mock_execution_and_readback_propagate_loader(case, monkeypatch, tmp_path):
    monkeypatch.setattr(live, "_CALIBRATION", tmp_path / "missing.json")
    sealed(case, passed=True)
    with pytest.raises(ValueError, match="calibration"):
        live.verify_b1_sealed_bundle(case.out, case.root)


def test_independent_readback_rejects_modified_seals(case):
    sealed(case, passed=True)
    for path in [*case.out.iterdir(), *case.root.glob("transition-*")]:
        original = path.read_bytes()
        path.write_bytes(original + b"x")
        with pytest.raises((ValueError, PermissionError)):
            live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
        path.write_bytes(original)


@pytest.mark.parametrize("field", ["transition_sha256", "receipt_sha256"])
def test_forged_acknowledgement_cannot_verify_or_retry(case, field):
    state = sealed(case, passed=True).state
    marker = case.root / "transition-1.committed"
    final = (case.root / "transition-1.json").read_bytes()
    expected = dict(transition_sha256=sha256(final).hexdigest(), receipt_sha256=state["receipt_sha256"])
    assert marker.read_bytes() == bridge.canonical(expected)
    expected[field] = "0" * 64
    marker.write_bytes(bridge.canonical(expected))
    with pytest.raises(ValueError):
        live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    with pytest.raises(PermissionError, match=CONSUMED):
        case.run()


@pytest.mark.parametrize("directory", [False, True])
def test_failed_final_sync_leaves_visible_unacknowledged_transition(case, monkeypatch, directory):
    final = case.root / "transition-1.json"
    target = case.root if directory else final
    sync = os.fsync

    def fail_sync(fd):
        if final.exists() and os.path.samestat(target.stat(), os.fstat(fd)):
            raise OSError("unconfirmed final sync")
        sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError, match="unconfirmed final sync"):
            case.run()
    assert read(final)["state"]["passed"] and not (case.root / "transition-1.committed").exists()
    with pytest.raises(ValueError, match="transitions"):
        live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    with pytest.raises(PermissionError, match=CONSUMED):
        case.run()
    assert case.fake.calls.count("open") == case.fake.calls.count("stop") == 1


@pytest.mark.parametrize("field,value", [
    ("wallet", 457), ("wallet", 500), ("wallet", 458.), ("active", [{"session_id": "busy"}]),
    ("prior", None), ("prior", ["invalid"]), ("prior", [PRIOR, PRIOR]),
    ("chamber_state", "busy"), ("idle", False), ("idle", 1), ("mode", "queue"),
    ("config", "other"), ("config_version", "1.0"), ("model", "wrong"), ("chamber_id", "other"),
    ("codebase_version", "0" * 40),
    ("positions_verified", 1), ("positions_verified", None),
])
def test_preflight_refusal_never_charges(case, field, value):
    fake = case.fake
    if field == "prior":
        fake.transactions = lambda: value
    elif field in ("wallet", "active"):
        setattr(fake, field, value)
    else:
        fake.info[field] = value
    with pytest.raises((ValueError, PermissionError)):
        case.run()
    assert "open" not in fake.calls and not case.out.exists()
    assert not (case.root / "transition-0.json").exists()


@pytest.mark.parametrize("field,value", [
    ("codebase_version", "different"), ("model", "other"), ("chamber_id", "other"),
    ("config", "wrong"), ("config_version", "1.0"), ("deadline_remaining_s", 54.),
    ("boot", 31.), ("wire", "changed"),
])
def test_postopen_breach_releases_without_submission(case, field, value):
    if field == "boot":
        case.fake.boot = value
    elif field == "wire":
        batch = FakeBatch()
        batch.instructions.append(value)
        case.fake.session.new_batch = lambda: batch
    else:
        setattr(case.fake.session, field, value)
    result = sealed(case)
    assert "submit" not in case.fake.calls and case.fake.calls.count("stop") == 1
    assert result.billing["wallet_after"] == 383
    assert result.private["breach"] or result.private["interruption"]


@pytest.mark.parametrize("error", [TimeoutError(CANARY), LabError(503, CANARY, "abc", "bad/" + CANARY)])
def test_request_failure_keeps_first_diagnostic_and_cleanup(case, error, capsys):
    case.fake.submit_error = error
    case.fake.close_error = LabError(500, CANARY)
    result = sealed(case)
    assert result.screen["stopped"] and result.screen["loss_interval"] == [0., 1.]
    assert case.fake.calls.count("stop") == 1
    event = bridge_replay.validate_interruption("B1", result.private["interruption"])
    assert event.phase == "request" and event.request == 0
    assert event.diagnostic == dict(
        error_class=type(error).__name__, http_status=getattr(error, "code", None),
        operation_count=162, planned_frames=228, local_elapsed_s=pytest.approx(case.fake.wall),
        plan_digest=live.B1_SINGLE_WIRE_SHA256,
        private=dict(request_id=getattr(error, "request_id", None), scheduler_id=None))
    assert result.private["close_interruption"]["phase"] == "close"
    capture = capsys.readouterr()
    assert CANARY not in capture.out + capture.err


@pytest.mark.parametrize("cause", ["54", "over", "close", "failed-screen", "already-stopped"])
def test_interrupted_or_failed_screen_retains_complete_response(case, cause):
    if cause in ("54", "over"):
        case.fake.wall = 54. if cause == "54" else 54.5
        case.fake.stop_refund = 10  # Even the overrun leaves 10.26 seconds.
    elif cause in ("close", "already-stopped"):
        case.fake.close_error = LabError(503, CANARY) if cause == "close" else UserError(409, CANARY)
    else:
        for i, target in enumerate(bridge.frame_map("B1")):
            if target["label"].endswith("challenge/witness"):
                case.fake.response.loc[i, "vis_3"] += 20.
    result = sealed(case)
    record, = result.screen["private"]["raw"]
    assert len(record["rows"]) == 228 and record["rows"] == result.private["rows"]
    assert case.fake.calls.count("stop") == 1
    assert (case.out / "raw_sdk_response.csv").read_bytes() == case.fake.response.to_csv(index=False).encode()
    if cause in ("close", "already-stopped"):
        assert result.screen["private"]["interruption"]["phase"] == "close"
        assert result.private["close_interruption"]["diagnostic"]["http_status"] == (409 if cause == "already-stopped" else 503)
        assert result.screen["conditioning_screen_passed"] is False
    elif cause == "failed-screen":
        assert len(result.screen["comparisons"]) == 6 and result.screen["passed"] is False


def test_lossless_dataframe_types_and_metadata(frame):
    frame["red"] = frame["red"].astype(np.int32)
    frame["counter"] = frame["counter"].astype(np.float32)
    payload = live.seal_and_convert_b1_response(frame)
    assert payload["raw_filename"] == "raw_sdk_response.csv"
    assert payload["raw_bytes"] == frame.to_csv(index=False).encode()
    schema = payload["schema"]
    assert schema["envelope_complete"] is True and schema["envelope_defects"] == []
    assert list(schema["shape"]) == [228, 100]
    assert schema["columns"] == list(frame.columns) and schema["has_duplicate_columns"] is False
    assert schema["dtypes"] == {c: str(frame[c].dtype) for c in frame.columns}
    assert schema["raw_csv_sha256"] == sha256(payload["raw_bytes"]).hexdigest()
    bridge.validate_request("B1", 0, payload["rows"])
    for row, planned in zip(payload["rows"], bridge.frame_map("B1"), strict=True):
        assert all(type(row[key]) is int for key in live.DISCRETE_INT_COLUMNS)
        assert all(row[key] == planned[key] for key in bridge.ROW_METADATA)


@pytest.mark.parametrize("invalid", [False, np.bool_(False), None, "0", Decimal("0"), np.array([0]),
                                      np.nan, np.inf, -np.inf, pd.NA])
def test_invalid_scalar_never_converted_to_numeric(frame, invalid):
    # A scalar .at assignment would squeeze a one-element array to shape ().
    frame["counter"] = pd.Series([invalid, *frame["counter"].iloc[1:]], dtype=object)
    payload = live.seal_and_convert_b1_response(frame)
    assert payload["raw_filename"] == live._QUARANTINE
    raw = json.loads(payload["raw_bytes"])
    assert raw["typed_rows"][0][frame.columns.get_loc("counter")] == live._typed_value(invalid)
    rows = live._convert(frame, list(frame.columns), False)
    with pytest.raises(ValueError):
        bridge.validate_request("B1", 0, rows)
    assert bridge_replay._snapshot(rows[0]["counter"]) == bridge_replay._snapshot(invalid)


@pytest.mark.parametrize("source", ["clean", "combined", "raw"])
def test_first_content_type_lookup_keeps_buffer_and_header_views(case, sdk_http, sdk_timer, monkeypatch, source):
    import requests

    send = requests.adapters.HTTPAdapter.send
    lookup = requests.structures.CaseInsensitiveDict.__getitem__
    headers, reads = [], []

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open", "batch"]:
            assert response._content_consumed and response._content
            response.headers["X-Private"] = CANARY
            if source == "raw":
                response.headers["Content-Type"] = "multipart/mixed; boundary=other"
                response.raw = SimpleNamespace(headers=SimpleNamespace(getlist=lambda key: [sdk_http.content_type]))
            headers.append(response.headers)
        return response

    def access(mapping, key):
        if headers and mapping is headers[0] and key.lower() == "content-type":
            reads.append((sdk_http.calls.copy(), live._watchdog_active()))
            if source != "clean" and len(reads) == 1:
                _fire_sdk_alarm()
        return lookup(mapping, key)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    monkeypatch.setattr(requests.structures.CaseInsensitiveDict, "__getitem__", access)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and public["passed"] is (source == "clean")
    assert record["schema"]["csv_part_sha256s"] == [sha256(sdk_http.parts[0].encode()).hexdigest()]
    reader = case.fake._last_csv_reader
    assert reader._raw_pending is reader._raw_buffer is reader._raw_multipart is None
    if source != "clean":
        assert reads == [(["open", "batch"], True), (sdk_http.calls, False)]
        part, = _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
        assert part["parse_error"] == "TimeoutError"
        assert ("DuplicateContentTypeDefect" in record["schema"]["envelope_defects"]) is (source == "raw")


@pytest.mark.parametrize("source,error", [
    (live._QUARANTINE, None), (live._QUARANTINE, TimeoutError), (live._QUARANTINE, KeyboardInterrupt),
    (live._CSV, TimeoutError),
])
def test_row_copy_fault_binds_synced_quarantine(case, sdk_http, monkeypatch, source, error):
    if source == live._QUARANTINE:
        sdk_http.multipart_end = ""
    snapshot, faults = bridge_replay._snapshot, []

    def copy(value, *args, **kwargs):
        if (error and not faults and isinstance(value, list) and value and (case.out / source).exists()):
            faults.append((sdk_http.calls.copy(), live._watchdog_active()))
            raise error(CANARY)
        return snapshot(value, *args, **kwargs)

    monkeypatch.setattr(bridge_replay, "_snapshot", copy)
    public, record = checked_sdk(case)
    assert faults == ([(["open", "batch", "stop"], False)] if error else [])
    assert not public["passed"] and record["capture_interrupted"] is bool(error)
    assert record["response_received"] and record["raw_filename"] == live._QUARANTINE
    raw = (case.out / live._QUARANTINE).read_bytes()
    assert record["rows"] == [{"quarantined_response": json.loads(raw)}]
    assert (case.out / live._CSV).exists() is (source == live._CSV)
    with pytest.raises(ValueError, match="unbound quarantine"):
        live._verify_quarantine(raw, dict(record, rows=[]))


@pytest.mark.parametrize("fault,reason", [
    (None, None), ("part", None), ("source", None),
    ("missing", "unbound CSV seal"), ("changed", "unbound CSV seal"), ("quarantined", "unbound CSV seal"),
    ("dtype", "changed SDK CSV source"), ("bytes", "changed CSV bytes"),
])
def test_numeric_csv_validated_before_publication(case, sdk_http, monkeypatch, fault, reason):
    snapshot, write = bridge_replay._snapshot, live._write_at
    faults = []

    def copy(value, *args, **kwargs):
        data = snapshot(value, *args, **kwargs)
        if (not faults and fault not in (None, "bytes") and isinstance(value, dict)
                and value.get("shape") == [228, 100] and "sdk_csv_utf8" in value):
            faults.append(fault)
            if fault == "missing":
                del data["raw_csv_sha256"]
            elif fault == "changed":
                data["raw_csv_sha256"] = "0" * 64
            elif fault == "quarantined":
                data["quarantined"] = True
            elif fault == "dtype":
                data["dtypes"][data["columns"][0]] = data["ordered_dtypes"][0] = "object"
            elif fault == "part":
                data["csv_part_sha256s"] = ["0" * 64]
            elif fault == "source":
                data["sdk_csv_utf8"] += " "
        return data

    def write_file(fd, name, data, **kwargs):
        if fault == "bytes" and name == live._CSV:
            faults.append(fault)
            data += b" "
        write(fd, name, data, **kwargs)

    monkeypatch.setattr(bridge_replay, "_snapshot", copy)
    monkeypatch.setattr(live, "_write_at", write_file)
    if reason is None:
        public, record = checked_sdk(case)
        assert public["passed"] is (fault is None)
        assert record["raw_filename"] == (live._CSV if fault is None else live._QUARANTINE)
    else:
        with pytest.raises(ValueError, match=reason):
            case.run()
        assert read(case.root / "transition-0.json")["state"]["gross_reserved"] == 90
        publications = (live._PRIVATE, live._SCREEN, live._PUBLIC, live._BILLING, live._MANIFEST)
        assert not any((case.out / name).exists() for name in publications)
        assert not any((case.root / name).exists() for name in TRANSITIONS[1:])
        with pytest.raises(PermissionError, match=CONSUMED):
            case.run()
    assert faults == ([] if fault is None else [fault])
    assert sdk_http.calls == ["open", "batch", "stop"] and (case.out / live._CSV).exists()


@pytest.mark.parametrize("raw_name", [live._CSV, live._QUARANTINE])
def test_manifest_read_must_agree_with_sealed_raw_digest(case, sdk_http, monkeypatch, raw_name):
    if raw_name == live._QUARANTINE:
        sdk_http.multipart_end = ""
    read_at = live._read_at
    reads = []

    def inconsistent(fd, name):
        data = read_at(fd, name)
        if name == raw_name:
            reads.append(sha256(data).hexdigest())
            if (case.out / live._PUBLIC).exists():
                return data[:-1]
        return data

    monkeypatch.setattr(live, "_read_at", inconsistent)
    with pytest.raises(ValueError, match="manifest raw digest disagrees with sealed receipt"):
        case.run()
    assert len(reads) >= 2 and set(reads) == {read(case.out / live._PRIVATE)["raw_sdk_sha256"]}
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert (case.root / TRANSITIONS[0]).exists() and not (case.out / live._MANIFEST).exists()
    assert not any((case.root / name).exists() for name in TRANSITIONS[1:])


def test_unbound_quarantine_cannot_publish_completion(case, sdk_http, monkeypatch):
    sdk_http.multipart_end = ""
    snapshot = bridge_replay._snapshot

    def missing_rows(value, *args, **kwargs):
        if isinstance(value, list) and value and (case.out / live._QUARANTINE).exists():
            return []
        return snapshot(value, *args, **kwargs)

    monkeypatch.setattr(bridge_replay, "_snapshot", missing_rows)
    with pytest.raises(ValueError, match="unbound quarantine"):
        case.run()
    assert sdk_http.calls == ["open", "batch", "stop"] and (case.out / live._QUARANTINE).exists()
    assert read(case.root / "transition-0.json")["state"]["gross_reserved"] == 90
    assert not (case.root / "transition-1.committed").exists()


@pytest.mark.parametrize("fault,reason", [
    ("metadata", "changed part schema"), ("part", "changed parsed CSV part"),
    ("outer", "frame disagrees"), ("index", "frame disagrees"),
])
def test_corrupt_quarantine_blocks_receipt_and_completion(case, sdk_http, monkeypatch, fault, reason):
    sdk_http.parts = ["name,count\n0,first,12\n1,second,45\n"]
    snapshot, encode = bridge_replay._snapshot, live._typed_frame
    faults, frames = [], []

    def copy(value, *args, **kwargs):
        data = snapshot(value, *args, **kwargs)
        if fault == "metadata" and not faults and isinstance(value, dict) and value.get("quarantined"):
            data.pop("index_dtype")
            faults.append(fault)
        return data

    def encode_frame(frame):
        data = encode(frame)
        frames.append(frame)
        if (fault == "outer" and len(frames) == 1) or (fault == "part" and len(frames) == 2):
            data["typed_rows"][1][1]["value"] = 456
            faults.append(fault)
        elif fault == "index" and len(frames) == 1:
            data["index_values"].reverse()
            faults.append(fault)
        return data

    monkeypatch.setattr(bridge_replay, "_snapshot", copy)
    monkeypatch.setattr(live, "_typed_frame", encode_frame)
    with pytest.raises(ValueError, match=reason):
        case.run()
    assert faults == [fault] and frames[0] is frames[1]
    assert sdk_http.calls == ["open", "batch", "stop"] and (case.out / live._QUARANTINE).exists()
    assert (case.root / "transition-0.json").exists()
    assert not any((case.out / name).exists() for name in (live._PRIVATE, live._MANIFEST))
    assert not any((case.root / name).exists() for name in TRANSITIONS[1:])


def test_quarantine_binds_complete_frame_schema_even_with_matching_receipt():
    reader = live._SdkCsvReader()
    frame = reader.read_csv(StringIO("name,count\n0,first,12\n1,second,45\n"))
    result = live.seal_and_convert_b1_response(frame, csv_parts=reader.parts)
    payload = json.loads(result["raw_bytes"])

    def verify(schema):
        changed = dict(payload, schema=schema)
        receipt = dict(schema=schema, response_received=True, rows=[{"quarantined_response": changed}])
        live._verify_quarantine(bridge.canonical(changed), receipt)

    schema = payload["schema"]
    verify(schema)
    for field in ("index_type", "index_dtype", "index_name", "index_names", "index_range",
                  "has_duplicate_columns", "dtypes", "unsupported_dtypes", "csv_surplus_fields",
                  "has_default_range_index", "columns", "ordered_dtypes", "shape"):
        with pytest.raises(ValueError, match="incomplete quarantine schema"):
            verify({key: value for key, value in schema.items() if key != field})
    alternate = "str" if schema["ordered_dtypes"][0] == "object" else "object"
    for change in (dict(shape=[2., 2]), dict(columns=["label", "count"]),
                   dict(ordered_dtypes=[alternate, "int64"]), dict(csv_surplus_fields=True)):
        with pytest.raises(ValueError, match="frame disagrees"):
            verify(dict(schema, **change))


def test_quarantine_reparse_checks_every_value_across_pandas_representations():
    reader = live._SdkCsvReader()
    reader.read_csv(StringIO("name,count\n0,first,12\n1,second,45\n"))
    part = live._quarantined_part(reader.parts[0])
    schema = live._part_summary([part])

    def verify(**changes):
        live._verify_quarantined_parts([dict(part, **changes)], schema, True)

    verify()
    for dtype in ("str", "string", "object"):
        for kind in (int, np.int64, str):
            index = [live._typed_value(kind(i)) for i in range(2)]
            verify(ordered_dtypes=[dtype, "int64"], index_values=index)
    rows = [[live._typed_value(np.str_("first")), live._typed_value(12)], part["typed_rows"][1]]
    verify(typed_rows=rows)
    # Exercise the portable path even when the rest of the evidence was altered.
    alternate = "str" if part["ordered_dtypes"][0] == "object" else "object"
    part["ordered_dtypes"][0] = alternate
    first, second = part["typed_rows"]
    for change in (
        dict(raw_csv_utf8=part["raw_csv_utf8"] + "\n"), dict(raw_csv_sha256="a" * 64),
        dict(csv_surplus_fields=0), dict(part_index=True), dict(row_count=1), dict(shape=[1, 2]),
        dict(columns=["count", "name"]), dict(ordered_dtypes=["str"]), dict(ordered_dtypes=["str", "object"]),
        dict(ordered_dtypes=["bogus", "int64"]), dict(typed_rows=[first]), dict(typed_rows=[first, second[:1]]),
        dict(typed_rows=[first, [dict(second[0], value="changed"), second[1]]]),
        dict(typed_rows=[first, [second[0], dict(second[1], value=45.)]]),
        dict(typed_rows=[first, [dict(second[0], __custody_type__="fake.str"), second[1]]]),
        dict(typed_rows=[first, [second[0], dict(second[1], extra=True)]]),
        dict(index_values=[]), dict(index_values=part["index_values"][::-1]),
        dict(index_values=[live._typed_value("0"), live._typed_value("01")]),
        dict(index_values=[live._typed_value(0), dict(part["index_values"][1], __custody_type__="fake.int")]),
    ):
        with pytest.raises(ValueError):
            verify(**change)


def test_quarantine_index_alias_requires_exact_csv_label_spelling():
    reader = live._SdkCsvReader()
    reader.read_csv(StringIO("name,count\n00,first,12\n01,second,45\n"))
    part = live._quarantined_part(reader.parts[0])
    schema = live._part_summary([part])
    live._verify_quarantined_parts([part], schema, True)
    changed = dict(part, index_values=[live._typed_value("0"), live._typed_value("1")])
    with pytest.raises(ValueError, match="parsed CSV part"):
        live._verify_quarantined_parts([changed], schema, True)


def test_sdk_image_tuple_quarantines_full_csv(case):
    frame = case.fake.response
    case.fake.response = (frame, [np.zeros((2, 2))])
    result = sealed(case)
    payload = read(case.out / "raw_sdk_response_quarantine.json")
    raw = frame.to_csv(index=False).encode()
    assert payload["raw_csv_utf8"].encode() == raw
    assert payload["schema"]["raw_csv_sha256"] == sha256(raw).hexdigest()
    assert payload["schema"]["columns"] == list(frame.columns)
    assert payload["image_count"] == 1 and payload["images"] == [{"shape": [2, 2], "dtype": "float64"}]
    assert result.private["rows"] == [{"quarantined_response": payload}]
    assert result.private["csv_roundtrip_verified"] is result.screen["passed"] is False


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("mixed", [True, False])
def test_narrow_float_csv_roundtrip_gates_decision(case, dtype, mixed):
    frame = case.fake.response
    frame["current_supply"] = frame["current_supply"].astype(object if mixed else dtype)
    frame.at[0, "current_supply"] = dtype(.1)
    result = sealed(case, passed=not mixed)
    rows = live._convert(frame, list(frame.columns), False)
    assert rows[0]["current_supply"] == float(dtype(.1))
    assert result.private["csv_roundtrip_verified"] is result.screen["passed"] is (not mixed)
    # The conditioning screen alone would have passed these observations.
    replay = bridge_replay.replay("B1", [rows], None, timing=result.private["timing"])
    assert replay["passed"] is True
    if mixed:
        payload = read(case.out / live._QUARANTINE)
        value = payload["typed_rows"][0][frame.columns.get_loc("current_supply")]
        assert value["value"] == float(dtype(.1)) and not (case.out / live._CSV).exists()
        assert result.private["rows"] == [{"quarantined_response": payload}]
    else:
        assert result.private["rows"] == rows and result.screen["replay_sha256"] == bridge.digest(replay)


@pytest.mark.parametrize("zero", [-0., 0.])
def test_csv_verification_detects_changed_zero_sign(frame, zero):
    frame.at[0, "current_supply"] = zero
    payload = live.seal_and_convert_b1_response(frame)
    live._verify_numeric_csv(payload["raw_bytes"], payload)
    payload["rows"][0]["current_supply"] = -zero
    with pytest.raises(ValueError, match="zero sign"):
        live._verify_numeric_csv(payload["raw_bytes"], payload)


@pytest.mark.parametrize("fault", ["none", "list", "short", "long", "duplicate", "nan", "fraction", "bool"])
def test_malformed_sdk_return_is_sealed_before_rejection(case, fault):
    frame = case.fake.response
    if fault == "none":
        case.fake.response = None
    elif fault == "list":
        case.fake.response = [1, 2]
    elif fault == "short":
        case.fake.response = frame.iloc[:-1]
    elif fault == "long":
        case.fake.response = pd.concat((frame, frame.iloc[:1]), ignore_index=True)
    elif fault == "duplicate":
        case.fake.response = pd.concat((frame, frame[["vis_3"]]), axis=1)
    elif fault == "nan":
        frame.loc[5, "vis_3"] = np.nan
    elif fault == "fraction":
        frame.loc[5, "blue"] = 255.5
    else:
        frame["counter"] = frame["counter"].astype(object)
        frame.at[0, "counter"] = False
    result = sealed(case)
    assert result.screen["received"] == 1 and result.screen["passed"] is False
    raw, = result.screen["private"]["raw"]
    assert raw["sha256"] == bridge.digest(raw["rows"]) and raw["rows"] == result.private["rows"]
    response = case.fake.response
    if isinstance(response, pd.DataFrame):
        rows = live._convert(response, list(response.columns), response.columns.has_duplicates)
        if fault == "fraction":
            assert (case.out / live._CSV).read_bytes() == response.to_csv(index=False).encode()
            assert raw["rows"][5]["blue"] == 255.5
        else:
            payload = read(case.out / live._QUARANTINE)
            assert not (case.out / live._CSV).exists() and payload["raw_csv_utf8"] == response.to_csv(index=False)
            assert raw["rows"] == [{"quarantined_response": payload}]
            assert len(payload["typed_rows"]) == len(response)
        if fault == "bool":
            assert payload["typed_rows"][0][response.columns.get_loc("counter")]["value"] is False
            assert rows[0]["counter"] is False
        elif fault == "long":
            assert rows[-1]["label"] == "extra"
        elif fault == "duplicate":
            with pytest.raises(ValueError, match="unexpected hardware columns"):
                bridge.validate_request("B1", 0, rows)
    else:
        assert read(case.out / "raw_sdk_response_quarantine.json") == bridge_replay._snapshot(response)


@pytest.mark.parametrize("experiments", [[{"status": "queued"}], [{"status": "running"}], None, ()])
def test_shared_wallet_experiment_blocks_before_intent(case, experiments):
    snapshot = case.fake.account_snapshot
    case.fake.account_snapshot = lambda: dict(snapshot(), active_experiments=experiments)
    with pytest.raises(PermissionError, match="preflight"):
        case.run()
    assert case.fake.calls == ["factory", "account"]
    assert not case.out.exists() and not (case.root / "transition-0.json").exists()


def test_postflight_experiment_prevents_reconciliation(case):
    fake = case.fake
    snapshot = fake.account_snapshot

    def current_account():
        activity = [dict(status="queued", note=CANARY)] if "open" in fake.calls else []
        return dict(snapshot(), active_experiments=activity)

    fake.account_snapshot = current_account
    result = sealed(case, matched=False)
    assert result.private["active_experiment_count"] == 1
    assert result.private["active_session_count"] == 0


@pytest.mark.parametrize("code", [400, 401, 402, 403, 409, 422])
def test_definite_opening_refusal_requires_unchanged_account(case, code):
    case.fake.open_error = UserError(code, CANARY)
    result = sealed(case)
    assert result.state["opening_refused"] is True and result.state["opening_uncertain"] is False
    assert result.state["wallet_after"] == 458 and result.state["session_id"] is None
    assert result.state["charge"] == result.state["refund"] == result.state["net_debit"] == 0
    assert "stop" not in case.fake.calls and "submit" not in case.fake.calls
    with pytest.raises(PermissionError, match=CONSUMED):
        case.run()


@pytest.mark.parametrize("error", [LabError(404, CANARY), LabError(400, CANARY), LabError(503, CANARY),
                                   UserError(404, CANARY)])
def test_ambiguous_open_status_does_not_prove_refusal(case, error):
    case.fake.open_error = live._ProviderFailure(error)
    result = sealed(case, matched=False)
    assert result.state["opening_refused"] is False and result.state["opening_uncertain"] is True
    assert "submit" not in case.fake.calls and "stop" not in case.fake.calls


@pytest.mark.parametrize("unreachable", [True, False])
def test_ambiguous_opening_without_new_evidence_never_reconciles(case, unreachable):
    case.fake.open_error = TimeoutError(CANARY)
    case.fake.wallet_unreachable = unreachable
    result = sealed(case, matched=False)
    assert result.state["opening_uncertain"] is True and result.state["opening_refused"] is False
    assert "stop" not in case.fake.calls and "submit" not in case.fake.calls
    with pytest.raises(PermissionError, match=CONSUMED):
        case.run()


@pytest.mark.parametrize("error", [TimeoutError(CANARY), LabError(503, CANARY)])
def test_ambiguous_open_with_new_session_cleans_up_once_and_matches_debit(case, error):
    case.fake.open_error = error
    case.fake.opened_despite_error = True
    result = sealed(case)
    assert case.fake.calls.count(("cleanup", SID)) == case.fake.calls.count("stop") == 1
    assert "submit" not in case.fake.calls and case.fake.calls.count("account") >= 3
    assert result.state["session_id"] == SID and result.state["opening_uncertain"] is False
    assert result.state["opening_refused"] is False and result.state["net_debit"] == 75
    assert result.private["interruption"]["phase"] == "open"


@pytest.mark.parametrize("fault", [
    "unchanged-wallet", "no-charge", "unavailable", "other-session", "wrong-balance", "competing-debit",
    "wrong-config", "active-experiment",
])
def test_ambiguous_open_requires_ownership_before_stopping(case, fault):
    fake = case.fake
    fake.open_error = TimeoutError(CANARY)
    fake.opened_despite_error = True
    snapshot = fake.account_snapshot

    def current_account():
        data = snapshot()
        if "open" in fake.calls:
            if fault == "unchanged-wallet":
                data["wallet_credits"] = 458
            elif fault == "wrong-config":
                data["active_sessions"][0]["chamber_config"] = "other"
            elif fault == "active-experiment":
                data["active_experiments"] = [dict(status="queued")]
        return data

    def history(rows):
        charge, prior = rows
        if fault == "no-charge":
            return [prior]
        if fault == "unavailable":
            raise TimeoutError(CANARY)
        if fault == "other-session":
            charge["session_id"] = "other"
        if fault == "wrong-balance":
            charge["balance_after"] = 395
        if fault == "competing-debit":
            return [dict(charge, transaction_id="extra"), *rows]
        return rows

    fake.account_snapshot, fake.change_history = current_account, history
    result = sealed(case, matched=False)
    assert result.state["opening_uncertain"] is True and result.state["frozen"] is True
    assert result.private["active_session_count"] == 1
    assert ("cleanup", SID) not in fake.calls and "stop" not in fake.calls and "submit" not in fake.calls


def test_postflight_retains_only_sanitized_error_classes(case):
    def unavailable(rows):
        raise live._ProviderFailure(LabError(503, CANARY, "req_1"))

    case.fake.wallet_unreachable = True
    case.fake.change_history = unavailable
    result = sealed(case, matched=False)
    assert result.private["postflight_errors"] == {"account_snapshot": "TimeoutError", "transactions": "LabError"}
    assert result.private["wallet_after"] is result.private["postflight_transactions"] is None


@pytest.mark.parametrize("fault", [
    "wallet", "missing", "duplicate", "reused", "different", "refund", "short", "query", "amount", "extra",
])
def test_unmatched_billing_suppresses_pass_and_freezes(case, fault):
    def corrupt(rows):
        credit, charge, prior = rows
        if fault == "missing":
            return [credit, prior]
        if fault == "duplicate":
            credit["transaction_id"] = charge["transaction_id"]
        if fault == "reused":
            credit["transaction_id"] = prior["transaction_id"]
        if fault == "different":
            charge["session_id"] = "other"
        if fault == "refund":
            credit["amount"] = 91
        if fault == "short":
            return [charge, credit]
        if fault == "amount":
            charge["amount"] = -90.
        if fault == "extra":
            return rows + [dict(charge, transaction_id="extra")]
        return rows

    case.fake.change_history = corrupt
    case.fake.wallet_unreachable = fault == "query"
    if fault == "wallet":
        case.fake.refund = -1
    result = sealed(case, matched=False)
    assert len(result.private["rows"]) == 228 and case.fake.calls.count("stop") == 1
    before = case.fake.calls.copy()
    with pytest.raises(PermissionError, match=CONSUMED):
        case.run()
    assert case.fake.calls == before


def test_transaction_identity_and_optional_fields():
    def matched(prior, rows, *, session=SID, wallet=383, active=None, **options):
        audit = live.reconcile_b1_transactions(
            prior, rows, wallet_after=wallet, session_id=session, active_sessions=active or [], **options)
        assert CANARY not in json.dumps(audit)
        return audit["matched"]

    prior = [dict(PRIOR, note=CANARY)]
    fresh = [dict(CREDIT, note=CANARY), dict(CHARGE, email=CANARY)]
    current = [*fresh, PRIOR]
    assert matched(prior, current)
    assert matched([], [dict(CHARGE, transaction_id=1)], wallet=368)
    assert not matched([], [dict(kind="charge", amount=-90, session_id=SID)], wallet=368)
    assert matched(prior, current, session=None, opening_uncertain=True)
    assert not matched(prior, current, session=None, opening_refused=True)
    assert not matched(prior, current, active=[dict(session_id=SID)])
    assert not matched(prior, current, wallet=383.)
    assert not matched(prior, [CREDIT, dict(CHARGE, balance_after=395), PRIOR])
    assert not matched(prior, [dict(CREDIT, balance_after=408), CHARGE, PRIOR])
    assert not matched(prior, [dict(CREDIT, kind="purchase"), CHARGE, PRIOR])
    assert not matched(prior, [*fresh, dict(PRIOR, amount=75)])
    assert not matched([], [dict(CHARGE, session_id=SESSION_ID)], wallet=368, session=SESSION_ID)
    reused = [dict(PRIOR, session_id=SID)]
    assert not matched(reused, [*fresh, *reused])


@pytest.mark.parametrize("field,value", [
    ("kind", 1), ("amount", True), ("balance_after", 458.), ("transaction_id", False), ("session_id", []),
])
def test_transaction_ids_validates_every_retained_row(field, value):
    with pytest.raises(ValueError, match="invalid transaction fields"):
        live._transaction_ids([PRIOR, dict(TOPUP, **{field: value})])


@pytest.mark.parametrize("value", [10**350, [], "", True, {}, {"note": CANARY}])
def test_malformed_topup_session_id_blocks_intent(case, value):
    prior = [dict(TOPUP, session_id=value)]
    projected = live._transactions(prior)
    assert projected == live._transactions(projected) == [dict(TOPUP, session_id="")]
    case.fake.transactions = lambda: projected
    with pytest.raises(PermissionError, match="preflight failed"):
        case.run()
    assert "open" not in case.fake.calls and not case.out.exists()
    assert not (case.root / "transition-0.json").exists()


@pytest.mark.parametrize("fields", [{}, {"session_id": None}, {"session_id": "previous"}])
def test_preflight_preserves_optional_topup_session_id(case, fields):
    prior = case.fake.prior = [dict(TOPUP, **fields)]
    assert live._transactions(prior) == prior
    assert live._preflight(case.fake)[0] == prior


@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("fields", [
    {"session_id": None}, {}, {"session_id": "other"}, {"session_id": 10**350},
    {"session_id": []}, {"session_id": ""}, {"session_id": True}, {"session_id": {"note": CANARY}},
])
def test_retained_topup_requires_unchanged_null_session_id(case, inferred, fields):
    fake = case.fake
    fake.prior = [dict(TOPUP, session_id=None)]
    fake.change_history = lambda rows: live._transactions([*rows[:-1], dict(TOPUP, **fields)])
    if inferred:
        fake.open_error, fake.opened_despite_error = TimeoutError(CANARY), True
    unchanged = fields == {"session_id": None}
    result = sealed(case, passed=unchanged and not inferred, matched=unchanged)
    assert result.private["preflight_transactions"] == fake.prior
    assert fake.calls.count("stop") == int(not inferred or unchanged)
    assert fake.calls.count(("cleanup", SID)) == int(inferred and unchanged)
    if inferred:
        recovery = result.private["recovery_observation"]
        assert recovery["release_outcome"] == ("authorized" if unchanged else "not_eligible")
        assert recovery["fresh_transactions"] == ([CHARGE] if unchanged else None)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("field", ["balance_after", "transaction_id", "session_id"])
@pytest.mark.parametrize("invalid", ["missing", None, False])
def test_fresh_transaction_requires_id_and_integer_balance(index, field, invalid):
    rows = [CREDIT.copy(), CHARGE.copy(), PRIOR]
    if invalid == "missing":
        del rows[index][field]
    else:
        rows[index][field] = invalid
    assert not live.reconcile_b1_transactions([PRIOR], rows, wallet_after=383, session_id=SID)["matched"]


@pytest.mark.parametrize("balance", [457, 458., None, True])
def test_inconsistent_prior_balance_blocks_booking_and_reconciliation(case, balance):
    prior = case.fake.prior = [dict(PRIOR, balance_after=balance)]
    with pytest.raises(PermissionError):
        case.run()
    assert "open" not in case.fake.calls and not (case.root / "transition-0.json").exists()
    assert not live.reconcile_b1_transactions(prior, [CREDIT, CHARGE, *prior],
                                               wallet_after=383, session_id=SID)["matched"]


@pytest.mark.parametrize("rows", [[PRIOR, CHARGE, CREDIT], [CHARGE, CREDIT, PRIOR],
                                  [CREDIT, PRIOR, CHARGE], [PRIOR, CREDIT, CHARGE]])
def test_new_transactions_must_be_a_newest_first_prefix(rows):
    assert not live.reconcile_b1_transactions([PRIOR], rows, wallet_after=383, session_id=SID)["matched"]


@pytest.mark.parametrize("amount", [0, -1])
def test_no_nonpositive_credit_row(amount):
    rows = [dict(CREDIT, amount=amount, balance_after=368), CHARGE, PRIOR]
    assert not live.reconcile_b1_transactions([PRIOR], rows, wallet_after=368, session_id=SID)["matched"]


@pytest.mark.parametrize("bad", ["sdk", "ledger", "serializer"])
def test_changed_offline_dependency_refuses_before_provider(case, monkeypatch, bad):
    monkeypatch.setattr(live, "_verify_transport_commit", lambda g: None)
    if bad == "sdk":
        monkeypatch.setattr(live, "version", lambda name: "1.0.1")
    elif bad == "ledger":
        ledger = book.build_ledger() if _HAS_PRIVATE_PILOT else {"source_sha256": {}}
        monkeypatch.setattr(live, "build_ledger", lambda: dict(ledger, status="changed"))
    else:
        monkeypatch.setattr(live, "serialize", lambda steps: ["altered"])
        if not _HAS_PRIVATE_PILOT:
            monkeypatch.setattr(live, "verify_b1_offline_preflight", lambda grant: live._plan())
    with pytest.raises(ValueError, match={"sdk": "SDK", "ledger": "offline predecessor", "serializer": "wire"}[bad]):
        live.execute_b1_live(case.path, campaign_dir=case.root, adapter_factory=case.fake.factory,
                             knots_loader=case.knots_loader)
    assert not case.fake.calls and not case.root.exists()


def test_paid_surface_and_watchdog_do_not_need_an_sdk_session(monkeypatch):
    adapter = object.__new__(live.LiveB1ChamberAdapter)
    adapter.deadline_ts = adapter.cleanup_ts = float("inf")
    for cls in (live.B1TransportAdapter, live.LiveB1ChamberAdapter):
        for name in ("topup", "new_experiment", "queue", "change_chamber_mode", "new_session"):
            assert not hasattr(cls, name)
    for arguments in (("wrong", "standard", 90), ("lt-aeon-dlpv", "other", 90),
                      ("lt-aeon-dlpv", "standard", 89), ("lt-aeon-dlpv", "standard", 90.)):
        with pytest.raises((ValueError, PermissionError)):
            adapter.open_session(*arguments)
    monkeypatch.setattr(signal, "getitimer", lambda timer: (1., 0.))
    with pytest.raises(RuntimeError):
        adapter.call(lambda: pytest.fail("active timer displaced"))


@pytest.fixture
def live_override(case, tmp_path, monkeypatch):
    anchor = tmp_path / "authority"
    monkeypatch.setattr(live, "DEFAULT_CAMPAIGN_DIR", anchor)
    monkeypatch.setattr(live, "LiveB1ChamberAdapter", case.fake.factory)
    monkeypatch.setattr(live, "_verify_transport_commit", lambda g: None)
    if not _HAS_PRIVATE_PILOT:
        monkeypatch.setattr(live, "verify_b1_offline_preflight", live.validate_b1_grant)
        monkeypatch.setattr(live, "load_knots", lambda path: case.knots_loader())
    return anchor


def test_live_override_cannot_reinitialize_campaign(case, tmp_path, live_override):
    anchor = live_override
    public = live.execute_b1_live(case.path, campaign_dir=case.root)
    assert public["passed"] is True
    for name in TRANSITIONS:
        assert (anchor / name).read_bytes() == (case.root / name).read_bytes()
    calls = case.fake.calls.copy()
    for path in (anchor, tmp_path / "renamed"):
        with pytest.raises(PermissionError, match=CONSUMED):
            live.execute_b1_live(case.path, campaign_dir=path)
    assert case.fake.calls == calls


def test_interrupted_intent_cannot_be_reused(case, monkeypatch):
    def fail(*args):
        raise OSError("simulated crash after intent fsync")

    monkeypatch.setattr(live, "_run_session", fail)
    with pytest.raises(OSError, match="simulated crash after intent fsync"):
        case.run()
    assert read(case.root / "transition-0.json")["state"]["gross_reserved"] == 90
    assert "open" not in case.fake.calls and not (case.root / "transition-1.json").exists()
    before = case.fake.calls.copy()
    with pytest.raises(PermissionError, match=CONSUMED):
        case.run()
    assert case.fake.calls == before


@pytest.mark.parametrize("fault", ["past", "low", "fits"])
def test_absolute_provider_deadline_is_relative_to_actual_open(case, fault):
    fake = case.fake
    fake.wall = 44.5
    left = dict(past=-500, low=55., fits=55.2)[fault]
    fake.stop_refund = 10  # 10.7 seconds remain in the passing case.
    fake.session.expires_at = (fake.start + timedelta(seconds=fake.boot + left)).isoformat()
    result = sealed(case, passed=fault == "fits", matched=fault != "past")
    assert fake.calls.count("submit") == int(fault == "fits")
    assert fake.calls.count("stop") == 1
    if fault == "fits":
        assert result.private["timing"]["deadline_s"] == pytest.approx(87.2)


@pytest.mark.parametrize("bad", ["expired", "overrun"])
def test_no_booking_if_intent_consumed_available_time(case, monkeypatch, bad):
    original = live.B1AuthorityJournal.begin_b1

    def delayed(*args):
        intent = original(*args)
        if bad == "expired":
            case.fake.start += timedelta(days=2)
        else:
            case.fake.now += 8.
        return intent

    monkeypatch.setattr(live.B1AuthorityJournal, "begin_b1", delayed)
    assert case.run()["passed"] is False
    assert "open" not in case.fake.calls and "submit" not in case.fake.calls
    state = read(case.root / "transition-1.json")["state"]
    assert state["frozen"] is True and state["charge"] == 0


def test_ambiguous_already_closed_open_is_discovered_from_transactions(case):
    fake = case.fake
    fake.open_error = TimeoutError(CANARY)
    fake.opened_despite_error = True
    original = fake.open_session

    def stopped_by_provider(*args):
        try:
            original(*args)
        finally:
            fake.active.clear()
            fake.wallet += fake.refund

    fake.open_session = stopped_by_provider
    state = sealed(case).state
    assert state["opening_uncertain"] is False and state["session_id"] == SID and state["refund"] == 15
    assert "stop" not in fake.calls and "submit" not in fake.calls


@pytest.mark.parametrize("session", [SESSION_ID, "preexisting"])
def test_reused_session_never_dispatched_or_reconciled(case, session):
    if session != SESSION_ID:
        case.fake.prior.append(dict(PRIOR, session_id=session, transaction_id="prior"))
    case.fake.session.session_id = session
    sealed(case, matched=False)
    assert "submit" not in case.fake.calls and case.fake.calls.count("stop") == 1


def test_transaction_window_only_drops_oldest_suffix():
    prior = [dict(PRIOR, transaction_id=i) for i in range(20)]
    current = [CREDIT, CHARGE, *prior[:-2]]
    kwargs = dict(wallet_after=383, session_id=SID)
    assert live.reconcile_b1_transactions(prior, current, **kwargs)["matched"]
    for bad in ([CREDIT, CHARGE, *prior[2:]], current[:-1], [CREDIT, CHARGE, *prior[:17], prior[-1]]):
        assert live.reconcile_b1_transactions(prior, bad, **kwargs)["matched"] is False
    assert not live.reconcile_b1_transactions(prior[:-1], [CREDIT, CHARGE, *prior[:-1]], **kwargs)["matched"]
    assert not live.reconcile_b1_transactions(prior[:4], [CREDIT, CHARGE, *prior[:3]], **kwargs)["matched"]
    oversized = [*prior, dict(PRIOR, transaction_id=20)]
    assert not live.reconcile_b1_transactions(oversized, oversized, wallet_after=458, opening_refused=True)["matched"]


def test_csv_sealed_before_conversion_and_replay(case, monkeypatch):
    calls = []
    convert, replay = live._convert, bridge_replay.replay
    expected = case.fake.response.to_csv(index=False).encode()

    def converting(*args, **kwargs):
        assert (case.out / "raw_sdk_response.csv").read_bytes() == expected
        calls.append("convert")
        return convert(*args, **kwargs)

    def replaying(*args, **kwargs):
        assert (case.out / "raw_sdk_response.csv").read_bytes() == expected
        calls.append("replay")
        return replay(*args, **kwargs)

    monkeypatch.setattr(live, "_convert", converting)
    monkeypatch.setattr(bridge_replay, "replay", replaying)
    assert case.run()["passed"] is True
    assert calls == ["convert", "replay", "replay"]


@pytest.mark.parametrize("change", ["metadata", "subset", "empty", "object"])
def test_wrong_sdk_schema_cannot_be_repaired_by_overlay(case, change):
    data = case.fake.response
    if change == "metadata":
        data["index"] = 0
    elif change == "subset":
        case.fake.response = data[sorted(bridge.MEASURED_COLUMNS)]
    elif change == "empty":
        case.fake.response = data.iloc[:0]
    else:
        data["counter"] = data["counter"].astype(object)
        data.at[0, "counter"] = object()
    result = sealed(case)
    assert result.screen["received"] == 1
    payload = read(case.out / live._QUARANTINE)
    assert len(payload["typed_rows"]) == len(case.fake.response)
    assert payload["schema"]["columns"] == list(case.fake.response.columns)
    assert result.private["rows"] == [{"quarantined_response": payload}]
    assert not (case.out / live._CSV).exists()


def test_watchdog_deadlines_restoration_and_redaction(monkeypatch):
    # Replace the timer interface itself. No signals are armed on the test process.
    armed, handlers = [], []
    previous = object()
    monkeypatch.setattr(signal, "getitimer", lambda timer: (0., 0.))
    monkeypatch.setattr(signal, "setitimer", lambda timer, limit: armed.append((timer, limit)))
    monkeypatch.setattr(signal, "signal", lambda sig, fn: handlers.append(fn) or previous)
    adapter = object.__new__(live.LiveB1ChamberAdapter)
    adapter.clock = lambda: 100.
    adapter.deadline_ts, adapter.cleanup_ts = 184., 190.
    assert adapter.call(lambda: 17) == 17
    assert armed == [(signal.ITIMER_REAL, 54.), (signal.ITIMER_REAL, 0)]
    assert handlers[-1] is previous
    adapter.deadline_ts = 131.5

    def fail():
        raise LabError(503, CANARY, "req_1", "invalid/identifier")

    with pytest.raises(Exception) as failure:
        adapter.call(fail)
    assert CANARY not in str(failure.value) and failure.value.__context__ is None
    diagnostic = live._event(failure.value, "request", .01)["diagnostic"]
    assert diagnostic["error_class"] == "LabError" and diagnostic["http_status"] == 503
    assert diagnostic["private"] == dict(request_id="req_1", scheduler_id=None)
    assert armed[-2:] == [(signal.ITIMER_REAL, 31.5), (signal.ITIMER_REAL, 0)]
    assert handlers[-1] is previous
    adapter.deadline_ts = adapter.cleanup_ts = 100.
    with pytest.raises(TimeoutError):
        adapter.call(lambda: pytest.fail("late request sent"))
    adapter.call(lambda: None, cleanup=True)
    assert armed[-2:] == [(signal.ITIMER_REAL, 1.), (signal.ITIMER_REAL, 0)]


@pytest.mark.parametrize("experiments", ["absent", None, (), {}])
def test_sdk_account_requires_experiment_list(experiments):
    account = dict(wallet=dict(credits=458), sessions=[])
    if experiments != "absent":
        account["experiments"] = experiments
    adapter = object.__new__(live.LiveB1ChamberAdapter)
    adapter.call = lambda fn, **kwargs: fn()
    adapter._lab = SimpleNamespace(get_account=lambda: account)
    with pytest.raises(ValueError):
        adapter.account_snapshot()


def test_live_projection_and_single_use_with_stub_sdk():
    calls = []
    adapter = object.__new__(live.LiveB1ChamberAdapter)
    adapter._opened = adapter._submitted = adapter._cleanup_attempted = False
    adapter.deadline_ts = 84.

    def local_call(fn, *args, cleanup=False, retain_late=False, before_invoke=None, after_return=None,
                   on_response=None, on_opening=None, on_pending=None, on_observe=None, **kwargs):
        return fn(*args, **kwargs)

    adapter.call = local_call
    batch = FakeBatch()
    batch.instructions = bridge_timing.serialize(bridge.plans()["B1"][0])
    batch.submit = lambda: calls.append("submit")
    session = SimpleNamespace(**DEVICE, session_id=SID, new_batch=lambda: batch, stop=lambda: calls.append("stop"))
    active = dict(chamber_id=DEVICE["chamber_id"], session_id=SID, chamber_config="standard",
                  chamber_model=DEVICE["model"], config_version=1.1, codebase_version=DEVICE["codebase_version"],
                  started_on=100., duration_seconds=90, expires_on=190.)
    adapter._lab = SimpleNamespace(
        _API=SimpleNamespace(make_request=None),
        get_account=lambda: dict(wallet=dict(credits=458, note=CANARY), email=CANARY,
                                 sessions=[dict(active, name=CANARY)],
                                 experiments=[dict(chamber_id="other", experiment_id="trial", status="queued",
                                                   note=CANARY, tags=[CANARY])]),
        get_transactions=lambda **kw: calls.append(kw) or [dict(PRIOR, note=CANARY)],
        get_chamber=lambda cid, verbose: dict(
            chamber_id=cid, mode="interactive", chamber_model=DEVICE["model"], chamber_state="ready",
            session=None, configs=[dict(chamber_config="standard", config_version="1.1")]),
        new_session=lambda *a, **kw: calls.append((a, kw)) or session,
    )
    assert adapter.account_snapshot() == dict(
        wallet_credits=458, active_sessions=[active],
        active_experiments=[dict(experiment_id="trial", chamber_id="other", status="queued")])
    assert adapter.transactions() == [PRIOR] and adapter.inspect_chamber(live.CHAMBER_ID, live.CONFIG)["idle"]
    handle = adapter.open_session(live.CHAMBER_ID, live.CONFIG, 90)
    assert handle.session_id == SID and handle.model == DEVICE["model"]
    adapter.submit_batch(handle.new_batch())
    handle.stop()
    assert adapter._cleanup_attempted
    with pytest.raises(ValueError, match="invalid B1 cleanup"):
        handle.stop()
    with pytest.raises(ValueError, match="invalid B1 cleanup"):
        adapter.stop_session(SID)
    with pytest.raises(ValueError):
        adapter.open_session(live.CHAMBER_ID, live.CONFIG, 90)
    with pytest.raises(ValueError):
        adapter.submit_batch(batch)
    assert calls == [dict(verbose=False, fetch_max=20),
                     (("lt-aeon-dlpv", "standard", 90), dict(verbose=False)), "submit", "stop"]


@pytest.mark.parametrize("extra", [0, 1, 2])
def test_submit_observes_sdk_csv_width_and_restores_reader(extra):
    from causalchamber.lab import chamber

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._opened, adapter._submitted = True, False
    batch = FakeBatch()
    batch.instructions = bridge_timing.serialize(bridge.plans()["B1"][0])
    rows = "a,b\n" + "".join((str(i) + ",") * extra + "4,5\n" for i in range(3))
    mime = "--B1\r\nContent-Type: text/csv\r\n\r\n" + rows + "\r\n--B1--\r\n"
    batch.submit = lambda: chamber._parse_multipart_response(mime, "multipart/mixed; boundary=B1")[0]
    assert chamber.pd is pd
    response = adapter.submit_batch(batch)
    assert chamber.pd is pd and response.to_numpy().tolist() == [[4, 5]] * 3
    payload = live.seal_and_convert_b1_response(response)
    assert payload["schema"]["csv_surplus_fields"] == extra
    assert payload["schema"]["has_default_range_index"] is (extra == 0)
    if extra:
        assert json.loads(payload["raw_bytes"])["raw_csv_with_index_utf8"] == response.to_csv(index=True)


def test_pre_dispatch_host_overrun_stops_even_with_larger_reservation(case):
    case.path.write_bytes(bridge.canonical(signed(**dict(case.grant, host_allowance_s=3.))))

    def delayed_batch():
        case.fake.now += 1.05
        return FakeBatch()

    case.fake.session.new_batch = delayed_batch
    result = sealed(case)
    assert result.private["breach"] == "dispatch"
    assert "submit" not in case.fake.calls and case.fake.calls.count("stop") == 1


def test_csv_verification_detects_inconsistent_numeric_evidence(case):
    result = sealed(case, passed=True)
    raw = (case.out / "raw_sdk_response.csv").read_bytes()
    result.private["rows"][0]["current_supply"] += 1.
    with pytest.raises(ValueError, match="disagree"):
        live._verify_numeric_csv(raw, result.private)


@pytest.mark.parametrize("session", [SESSION_ID, "other-chamber"])
def test_timeout_cannot_stop_prior_or_unrelated_session(case, session):
    fake = case.fake
    fake.open_error = TimeoutError(CANARY)
    original = fake.account_snapshot

    def competing():
        data = original()
        if "open" in fake.calls:
            chamber = live.CHAMBER_ID if session == SESSION_ID else "unrelated"
            data["active_sessions"] = [dict(session_id=session, chamber_id=chamber)]
        return data

    fake.account_snapshot = competing
    assert sealed(case, matched=False).state["opening_uncertain"] is True
    assert not any(isinstance(call, tuple) for call in fake.calls)
    assert "stop" not in fake.calls


@pytest.mark.parametrize("control", ["\x00", "\n", "\r", "\t", "\u200b", "\u2028", "\u202e"])
@pytest.mark.parametrize("key", ["operator_authorization_ref", "provider_limits_evidence"])
def test_nonprintable_grant_text_rejected(grant, key, control):
    changed = signed(**{**grant, key: grant[key] + control + "confirmed"})
    with pytest.raises((ValueError, PermissionError)):
        live.validate_b1_grant(changed)


@pytest.mark.parametrize("negative", [
    "cannot admit", "can't admit", "won't admit", "DECLINED", "rejected", "unsupported", "insufficient",
    "exceeds", "blocked", "unable", "failed", "fail", "HOLD", "without", "can’t admit",
])
def test_negative_attestation_with_complete_scope_stays_on_hold(grant, negative):
    text = EVIDENCE.replace("confirms", negative)
    with pytest.raises(PermissionError, match="HOLD"):
        live.validate_b1_grant(signed(**dict(grant, provider_limits_evidence=text)))


def test_attestation_length_and_whitespace(grant):
    legal = EVIDENCE + "." * (1024 - len(EVIDENCE))
    live.validate_b1_grant(signed(**dict(grant, provider_limits_evidence=legal)))
    for text in (" " + EVIDENCE, EVIDENCE + " ", legal + "."):
        with pytest.raises(PermissionError):
            live.validate_b1_grant(signed(**dict(grant, provider_limits_evidence=text)))


def test_interrupted_login_propagates_before_intent(case, live_override, monkeypatch):
    # Simulate only the sanitized watchdog failure. Never invoke the login callable.
    def interrupt(self, operation, **kwargs):
        assert operation is lab.login
        raise live._ProviderFailure(KeyboardInterrupt(CANARY))

    monkeypatch.setattr(ADAPTER_CLASS, "call", interrupt)
    monkeypatch.setattr(live, "LiveB1ChamberAdapter", ADAPTER_CLASS)
    with pytest.raises(KeyboardInterrupt) as error:
        live.execute_b1_live(case.path, campaign_dir=case.root)
    assert CANARY not in str(error.value)
    assert not case.out.exists() and not any(live_override.glob("transition-*"))


@pytest.mark.parametrize("failed", ["anchor", "override"])
def test_global_intent_precedes_override_even_on_crash(case, live_override, monkeypatch, failed):
    anchor = live_override
    original = live.B1AuthorityJournal.begin_b1
    attempts = []

    def begin(journal, *args):
        attempts.append(journal.root)
        if journal.root == (anchor if failed == "anchor" else case.root):
            raise OSError("intent write failed")
        return original(journal, *args)

    monkeypatch.setattr(live.B1AuthorityJournal, "begin_b1", begin)
    with pytest.raises(OSError, match="intent write failed"):
        live.execute_b1_live(case.path, campaign_dir=case.root)
    assert attempts == ([anchor] if failed == "anchor" else [anchor, case.root])
    assert not (case.root / "transition-0.json").exists()
    assert "open" not in case.fake.calls
    if failed == "override":
        assert read(anchor / "transition-0.json")["state"]["gross_reserved"] == 90
        before = case.fake.calls.copy()
        with pytest.raises(PermissionError, match=CONSUMED):
            live.execute_b1_live(case.path, campaign_dir=case.root.parent / "retry")
        assert case.fake.calls == before


def test_same_directory_alias_uses_one_lock_and_one_intent(case, live_override):
    # POSIX preserves the double slash lexically. Both names open the same directory on Linux.
    alias = Path("/" + str(live_override))
    assert alias != live_override
    case.fake.root = live_override
    case.path.write_bytes(bridge.canonical(signed(**dict(case.grant, campaign_dir=str(live_override.resolve())))))
    assert live.execute_b1_live(case.path, campaign_dir=alias)["passed"] is True
    assert alias.samefile(live_override)
    assert case.fake.calls.count("open") == 1
    with pytest.raises(PermissionError, match=CONSUMED):
        live.execute_b1_live(case.path, campaign_dir=live_override)
    assert case.fake.calls.count("factory") == 1


@pytest.mark.parametrize("left", [None, -1., 0., 55., 55.2])
def test_expires_on_controls_admission_alongside_other_deadlines(case, left):
    fake = case.fake
    fake.wall = 44.5
    fake.stop_refund = 10
    opened = fake.start + timedelta(seconds=fake.boot)
    fake.session.expires_on = 0 if left is None else (opened + timedelta(seconds=left)).timestamp()
    fake.session.expires_at = (opened + timedelta(seconds=90)).timestamp()
    fake.session.deadline_remaining_s = lambda: 80.
    assert live._LiveSession(fake, fake.session).expires_on == fake.session.expires_on
    result = sealed(case, passed=left == 55.2, matched=left is None or left > 0.)
    assert fake.calls.count("submit") == int(left == 55.2)
    assert fake.calls.count("stop") == 1
    if left is None:
        assert result.private["provider_deadline"]["invalid_sources"] == ["expires_on"]
        assert result.private["timing"]["deadline_s"] == 90.
        assert result.private["breach"] == "admission"
    elif left <= 0.:
        assert result.private["timing"]["deadline_s"] == 0.
    else:
        assert result.private["timing"]["deadline_s"] == pytest.approx(32. + left)


@pytest.mark.parametrize("field", ["expires_on", "expires_at", "deadline_remaining_s"])
@pytest.mark.parametrize("invalid", [False, True, 0, -1., float("nan"), float("inf")])
def test_provider_deadline_rejects_invalid_values(field, invalid):
    with pytest.raises(ValueError, match="invalid provider deadline"):
        live._provider_deadline(SimpleNamespace(**{field: invalid}), None, 100.)


def test_tighter_relative_deadline_wins(case):
    fake = case.fake
    fake.session.expires_on = (fake.start + timedelta(seconds=120.)).timestamp()
    fake.session.deadline_remaining_s = 45.
    result = sealed(case)
    assert result.private["timing"]["deadline_s"] == pytest.approx(77.)
    assert "submit" not in fake.calls and fake.calls.count("stop") == 1


@pytest.mark.parametrize("delta", [-1., float("nan"), float("inf")])
def test_bad_clock_after_intent_refuses_before_booking(case, monkeypatch, delta):
    begin = live.B1AuthorityJournal.begin_b1

    def bad_clock(*args):
        intent = begin(*args)
        case.fake.now += delta
        return intent

    monkeypatch.setattr(live.B1AuthorityJournal, "begin_b1", bad_clock)
    public = case.run()
    assert public["passed"] is False and public["opening_refused"] is True
    assert "open" not in case.fake.calls and case.fake.wallet == 458
    assert "before_open" in read(case.out / "b1_private.json")["clock_errors"]
    assert read(case.root / "transition-1.json")["state"]["charge"] == 0


@pytest.mark.parametrize("samples", [(float("nan"),), (100., 99.), (100., float("inf"))])
def test_bad_clock_before_intent_consumes_no_slot(case, samples):
    case.fake.clock = iter(samples).__next__
    with pytest.raises(ValueError, match="clock"):
        case.run()
    assert "open" not in case.fake.calls and not (case.root / "transition-0.json").exists()


@pytest.mark.parametrize("field,delta,phase", [
    ("boot", -1., "open"), ("boot", float("nan"), "open"),
    ("wall", 0., "receive"), ("wall", -1., "receive"), ("wall", float("inf"), "receive"),
    ("close", -1., "close_end"), ("close", float("nan"), "close_end"),
])
def test_invalid_session_clock_still_releases_once_and_never_passes(case, field, delta, phase):
    setattr(case.fake, field, delta)
    # A zero-length request fails strict monotonic ordering but leaves UTC
    # intact. The other injected faults also invalidate a close UTC sample.
    result = sealed(case, matched=delta == 0.)
    if delta != 0.:
        assert {"close_start_utc", "close_end_utc"}.intersection(result.private["clock_errors"])
    assert phase in result.private["clock_errors"]
    assert case.fake.calls.count("stop") == 1
    assert case.fake.calls.count("submit") == int(field != "boot")
    if field != "boot":
        assert len(result.private["rows"]) == 228


@pytest.mark.parametrize("gap,passed,matched", [
    (-1., False, False), (5., True, True), (13., False, True), (25., False, False),
])
def test_receive_to_cleanup_gap_counts_toward_session_budget(case, monkeypatch, gap, passed, matched):
    close = live._close
    case.fake.wall = 44.5
    case.fake.stop_refund = 0  # Expiry still blocks settlement without any refund.

    def delayed(adapter, stop, record):
        adapter.now += gap
        close(adapter, stop, record)

    monkeypatch.setattr(live, "_close", delayed)
    result = sealed(case, passed=passed, matched=matched)
    trace = result.private
    assert case.fake.calls.count("stop") == 1
    if gap < 0:
        assert {"close_start", "close_start_utc"} <= set(trace["clock_errors"])
        return
    assert trace["t_close_start"] - trace["t_recv"] == trace["actual_post_recv_gap_s"] == gap
    assert trace["actual_close_s"] == pytest.approx(case.fake.close)
    assert trace["timing"]["close_s"] == pytest.approx(max(6., gap + case.fake.close))
    assert trace["total_session_s"] == trace["t_close_end"] - trace["t0"]
    if gap == 25.:
        assert trace["total_session_s"] > 90.
    if not passed:
        assert trace["t_close_end"] > trace["cleanup_ts"]
        assert live._replay(trace, trace["rows"], case.knots_loader())["passed"] is False


@pytest.mark.parametrize("evaluation", [-1., float("nan"), 1.05])
def test_host_reservation_never_relaxes_measured_evaluation_budget(case, monkeypatch, evaluation):
    case.path.write_bytes(bridge.canonical(signed(**dict(case.grant, host_allowance_s=2.5))))
    convert = live.seal_and_convert_b1_response

    def measured(*args, **kwargs):
        payload = convert(*args, **kwargs)
        case.fake.now += evaluation
        return payload

    monkeypatch.setattr(live, "seal_and_convert_b1_response", measured)
    trace = sealed(case, matched=evaluation > 1.).private
    if evaluation > 1.:
        assert trace["timing"]["requests"][0]["host_s"] == pytest.approx(evaluation)
        assert live._replay(trace, trace["rows"], case.knots_loader())["passed"] is False
    else:
        assert {"capture_end", "postflight_utc"} <= set(trace["clock_errors"])


def test_clock_readback_rejects_unbound_durations_and_cutoffs(case):
    # Direct adapters have no SDK invocation hook. Never reuse stale samples.
    case.fake._last_cleanup_invoke, case.fake._last_cleanup_invoke_utc = 0., case.grant["expires_utc"]
    trace = sealed(case, passed=True).private
    assert trace["t_close_invoke"] is trace["t_close_invoke_utc"] is None
    events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
    for field, value in (
        ("login_start", trace["t_start"] - 1.), ("login_end", trace["first_adapter_clock"] + .1),
        ("first_adapter_clock", trace["t0"] + 1.), ("provider_deadline", None),
        ("t_preflight", trace["t0"] + .1), ("preflight_utc", case.grant["expires_utc"]),
        ("opening_invoked", False), ("t_open_invoke", trace["t0"] - 1.),
        ("open_checked_utc", case.grant["expires_utc"]), ("submit_checked_utc", case.grant["expires_utc"]),
        ("t_dispatch_logged", None), ("t_submit_invoke", trace["t_send"] + .5), ("sdk_submitted", False),
        ("opening_identity", {"chamber_id": "different"}), ("opening_timing", {"duration_seconds": 90.}),
        ("opening_timing", {"started_on": case.fake.start.timestamp(), "duration_seconds": 90}),
        ("start_positions_evidence", dict(trace["start_positions_evidence"], grant_evidence_sha256="0" * 64)),
        ("actual_preopen_s", -1.), ("actual_preopen_s", float("nan")), ("actual_close_s", -1.),
        ("actual_post_recv_gap_s", -1.), ("t_close_start", trace["t_recv"] - 1.),
        ("t_close_end", trace["t0"] + 91.), ("total_session_s", 91.), ("deadline_ts", trace["t_recv"] - 1.),
        ("cleanup_ts", trace["t_close_end"] - 1.), ("t_capture_end", trace["t_capture_start"] - 1.),
    ):
        with pytest.raises(ValueError):
            live._verify_trace({**trace, field: value}, events, case.grant, case.fake.instructions, passed=True)
    for field, value in (("source", "expires_at"), ("raw_value", 42), ("monotonic_cutoff", trace["t_open"]),
                         ("provider_deadline_utc", "2000-01-01T00:00:00+00:00")):
        changed = dict(trace, provider_deadline={**trace["provider_deadline"], field: value})
        with pytest.raises(ValueError, match="provider deadline"):
            live._verify_trace(changed, events, case.grant, case.fake.instructions, passed=True)
    for gate in ("open", "submit"):
        key = f"{gate}_clock_samples"
        endpoint, = trace[key]
        stamp = datetime.fromisoformat(endpoint["utc"])
        for samples in (
            None, [], {}, [None], [dict(endpoint, extra=1)], [dict(mono=endpoint["mono"])],
            [dict(endpoint, mono=float("inf"))], [dict(endpoint, mono=True)], [dict(endpoint, utc="")],
            [dict(endpoint, mono=endpoint["mono"] - .1)], [endpoint, endpoint],
            [dict(endpoint, mono=endpoint["mono"] + .1), endpoint],
            [dict(endpoint, utc=(stamp + timedelta(microseconds=1)).isoformat()), endpoint],
        ):
            with pytest.raises(ValueError, match="invalid B1 clock"):
                live._verify_trace({**trace, key: samples}, events, case.grant, case.fake.instructions, passed=True)


@pytest.mark.parametrize("phase", ["dispatch", "admission", "send", "capture_start", "postflight"])
def test_intermediate_clock_regression_blocks_pass(case, monkeypatch, phase):
    sample = live._sample

    def misordered(adapter, record, name, **kwargs):
        if name == phase:
            adapter.now -= .1
        return sample(adapter, record, name, **kwargs)

    monkeypatch.setattr(live, "_sample", misordered)
    trace = sealed(case, matched=False).private
    assert phase in trace["clock_errors"] and case.fake.calls.count("stop") == 1
    assert {"close_start_utc", "postflight_utc"}.intersection(trace["clock_errors"])
    assert case.fake.calls.count("submit") == int(phase in ("capture_start", "postflight"))


def test_interrupted_request_keeps_cleanup_and_sealed_diagnostic(case):
    case.fake.submit_error = live._ProviderFailure(KeyboardInterrupt(CANARY))
    trace = sealed(case).private
    assert trace["interruption"]["diagnostic"]["error_class"] == "KeyboardInterrupt"
    assert case.fake.calls.count("stop") == 1
    assert trace["postflight_errors"] == {}


def test_real_clock_watchdog_converges_before_entry():
    import gc

    adapter = object.__new__(ADAPTER_CLASS)
    windows = []

    def before_invoke(started):
        assert len(windows) < 2  # Bound the test even if the tightening loop regresses.
        windows.append(adapter.deadline_ts - started)
        return lambda: None, windows[-1]

    # Collect cycles from earlier fixtures before timing these 20 calls.
    # Automatic collection stays enabled throughout the measured interval.
    gc.collect()
    start = time.monotonic()
    for _ in range(20):
        windows.clear()
        adapter.deadline_ts = time.monotonic() + 10.
        armed = adapter.call(lambda: signal.getitimer(signal.ITIMER_REAL)[0], before_invoke=before_invoke)
        assert 1 <= len(windows) <= 2
        assert 0 < armed <= windows[-1]
    assert time.monotonic() - start < .05


def _submission_record(opened, utc):
    return dict(t_open=opened, deadline_ts=opened + 52.,
                timing=dict(preopen_s=5., boot_s=25.24, deadline_s=90., positions_verified=True),
                provider_deadline=dict(observed_utc=utc.isoformat(),
                                       provider_deadline_utc=(utc + timedelta(seconds=64.76)).isoformat()))


@pytest.mark.parametrize("full_price", [False, True])
def test_real_watchdog_absolute_expiry_at_entry(full_price):
    adapter = object.__new__(ADAPTER_CLASS)
    previous = signal.getsignal(signal.SIGALRM)
    for _ in range(50):
        record = _submission_record(time.monotonic(), datetime.now(UTC))
        adapter.deadline_ts = record["deadline_ts"]
        checks = []

        def before(started):
            checks.append(started)
            left = (live._admit_submission(record, 1., started, adapter.utc_now())
                    if full_price else adapter.deadline_ts - started)
            return lambda: None, left

        armed, stamp = adapter.call(lambda: (signal.getitimer(signal.ITIMER_REAL)[0], time.monotonic()),
                                    before_invoke=before, retain_late=True)
        assert 1 <= len(checks) <= 3 and armed > 0
        assert stamp + armed <= adapter.deadline_ts + 1e-6
        assert signal.getitimer(signal.ITIMER_REAL) == (0., 0.) and signal.getsignal(signal.SIGALRM) is previous


@pytest.mark.parametrize("installation,calculation,read_delay", [
    (0., 0., 0.), (0., .005, 0.), (.003, 0., 0.), (.003, .005, 0.), (.003, 0., .005),
])
def test_watchdog_accounts_for_installation_and_calculation(monkeypatch, installation, calculation, read_delay):
    adapter = object.__new__(ADAPTER_CLASS)
    origin = datetime(2030, 1, 1, tzinfo=UTC)
    now, expiry = 100., 0.
    record = _submission_record(now, origin)
    adapter.clock = lambda: now
    adapter.deadline_ts = record["deadline_ts"]
    arms, calls = [], []

    def timer(which):
        nonlocal now
        assert which == signal.ITIMER_REAL
        if expiry:
            now += read_delay
        return max(0., expiry - now), 0.

    def arm(which, seconds):
        nonlocal now, expiry
        previous = max(0., expiry - now), 0.
        if seconds:
            arms.append(seconds)
            now += installation
        expiry = now + seconds if seconds else 0.
        return previous

    def before(started):
        nonlocal now
        window = live._admit_submission(record, 1., started, origin + timedelta(seconds=started - record["t_open"]))
        now += calculation
        return lambda: calls.append("mark"), window

    monkeypatch.setattr(signal, "getitimer", timer)
    monkeypatch.setattr(signal, "setitimer", arm)
    adapter.call(lambda: calls.append(expiry), before_invoke=before, retain_late=True)
    assert len(arms) <= 3 and expiry == 0.
    assert len(calls) == 2 and calls[0] == "mark" and now < calls[1] <= 152.


@pytest.mark.parametrize("armed,window", [(47., 52.), (52., 48.0005)])
def test_watchdog_rejects_short_countdown_or_rearm_before_mark(monkeypatch, armed, window):
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.clock, adapter.deadline_ts = lambda: 100., 152.
    arms, calls = [], []
    monkeypatch.setattr(signal, "setitimer", lambda which, seconds: arms.append(seconds))
    monkeypatch.setattr(signal, "getitimer", lambda which: (armed if arms else 0., 0.))
    with pytest.raises(TimeoutError):
        adapter.call(lambda: calls.append("sdk"),
                     before_invoke=lambda started: (lambda: calls.append("mark"), window, 48.))
    assert arms == [52., 0.] and not calls


@pytest.mark.parametrize("window,minimum", [(.5e-6, ()), (48.0000005, (48.,))])
def test_custom_gate_needs_positive_time_and_full_work_after_timer_resolution(monkeypatch, window, minimum):
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.clock, adapter.deadline_ts = lambda: 0., window
    arms, calls = [], []
    monkeypatch.setattr(signal, "setitimer", lambda which, seconds: arms.append(seconds))
    monkeypatch.setattr(signal, "getitimer", lambda which: (arms[-1] if arms else 0., 0.))
    with pytest.raises(TimeoutError):
        adapter.call(lambda: calls.append("sdk"),
                     before_invoke=lambda started: (lambda: calls.append("mark"), window, *minimum))
    assert not calls and arms[-1] == 0.
    assert (arms == [0] if window <= live._TIMER_RESOLUTION_S else 2 <= len(arms) <= 10)


def test_real_clock_watchdog_refuses_repeated_arming_pauses(monkeypatch):
    adapter = object.__new__(ADAPTER_CLASS)
    timer, previous = signal.setitimer, signal.getsignal(signal.SIGALRM)
    limits, calls = [], []

    def delayed_arm(which, seconds):
        if seconds:
            assert len(limits) < 9
            # Make every installation miss the same cutoff, even after
            # the watchdog adapts to the previous installation delay.
            time.sleep(max(0., cutoff - time.monotonic() - seconds) + .003)
            limits.append(seconds)
        return timer(which, seconds)

    def before_invoke(started):
        return lambda: calls.append("mark"), cutoff - started

    monkeypatch.setattr(signal, "setitimer", delayed_arm)
    adapter.deadline_ts = cutoff = time.monotonic() + 5.
    with pytest.raises(TimeoutError, match="B1 watchdog failed to converge"):
        adapter.call(lambda: calls.append("sdk"), before_invoke=before_invoke)
    assert len(limits) == 9 and not calls
    assert signal.getsignal(signal.SIGALRM) is previous and signal.getitimer(signal.ITIMER_REAL) == (0., 0.)


def test_watchdog_refuses_disarmed_timer_before_entry(monkeypatch):
    adapter = object.__new__(ADAPTER_CLASS)

    def unexpected():
        pytest.fail("invocation with an inactive watchdog")

    monkeypatch.setattr(signal, "getitimer", lambda which: (0., 0.))
    with pytest.raises(TimeoutError, match="B1 SDK watchdog"):
        adapter.call(unexpected, before_invoke=lambda started: (unexpected, 60.))


@pytest.mark.parametrize("stage,delay,fault", [
    ("open", 0., None), ("open", .5, None), ("batch", .5, None),
    ("open", .5, "expiry"), ("batch", .5, "expiry"),
    ("open", 8., "budget"), ("batch", 4., "budget"),
    ("open", 0., "cancel"), ("batch", 0., "cancel"), ("batch", .5, "cancel-on-tighten"),
])
def test_admission_after_watchdog_arming(case, sdk_http, monkeypatch, stage, delay, fault):
    fake = case.fake
    if fault == "expiry":
        lifetime = .25 + (fake.boot if stage == "batch" else 0.)
        expires = (fake.start + timedelta(seconds=lifetime)).isoformat()
        case.path.write_bytes(bridge.canonical(signed(**dict(case.grant, expires_utc=expires))))
    alarm, timer = signal.getsignal(signal.SIGALRM), signal.setitimer
    armed = []
    arm_count = 2 if fault == "cancel-on-tighten" else 1

    def pause(timer_id, limit, *args):
        pending = (fake._submitted and not sdk_http.submitted if stage == "batch"
                   else fake._opened and not fake._submitted)
        if limit > 0 and pending and len(armed) < arm_count:
            if not armed:
                fake.now += delay
            armed.append(fake.clock())
            if fault in ("cancel", "cancel-on-tighten") and len(armed) == arm_count:
                # Exercise the temporary Python handler without sending a process signal.
                handler = signal.getsignal(signal.SIGINT)
                assert handler is not signal.default_int_handler
                handler(signal.SIGINT, None)
        return timer(timer_id, limit, *args)

    monkeypatch.setattr(signal, "setitimer", pause)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        public, trace = checked_sdk(case)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)
    assert signal.getsignal(signal.SIGALRM) is alarm and signal.getitimer(signal.ITIMER_REAL) == (0., 0.)
    assert len(armed) == arm_count
    assert trace["deferred_interrupt"] is (fault in ("cancel", "cancel-on-tighten"))
    assert public["passed"] is trace["sdk_submitted"] is (fault is None)
    if fault is None:
        assert sdk_http.calls == ["open", "batch", "stop"]
        assert sdk_http.opened == [trace["t0"]] == [trace["t_open_invoke"]]
        assert sdk_http.submitted == [trace["t_send"]] == [trace["t_submit_invoke"]]
        assert armed == (sdk_http.opened if stage == "open" else sdk_http.submitted)
        assert trace["actual_preopen_s"] == (delay if stage == "open" else 0.)
        assert trace["timing"]["requests"][0]["host_s"] == (delay if stage == "batch" else 0.)
    elif stage == "open":
        assert sdk_http.calls == [] and not trace["opening_invoked"]
        assert public["opening_refused"] and not public["opening_uncertain"]
        assert trace["breach"] == "before_open" and trace["actual_preopen_s"] == delay
    else:
        assert sdk_http.calls == ["open", "stop"] and trace["t_send"] is None
        assert trace["breach"] == "dispatch" and trace["t_dispatch_logged"] is not None


def _expire_mock_after(case, seconds):
    expiry = (case.fake.start + timedelta(seconds=seconds)).isoformat()
    case.path.write_bytes(bridge.canonical(signed(**dict(case.grant, expires_utc=expiry))))


@pytest.fixture
def sdk_timer(case, sdk_http, monkeypatch):
    """Run the watchdog and mock SDK on the same monotonic clock."""
    fake = case.fake
    timer = SimpleNamespace(expiry=0., arms=[], cleanup=[], on_cleanup=lambda: None,
                            on_arm=lambda gate: None, on_read=lambda gate: None)

    def pending():
        if getattr(fake, "_before_open_invoke", None) and not sdk_http.calls:
            return "open"
        if getattr(fake, "_before_submit_invoke", None) and sdk_http.calls == ["open"]:
            return "submit"
        return None

    def left():
        return max(0., timer.expiry - fake.now), 0.

    def countdown(which):
        assert which == signal.ITIMER_REAL
        if timer.expiry and pending():
            timer.on_read(pending())
        return left()

    def arm(which, seconds):
        assert which == signal.ITIMER_REAL
        previous = left()
        if seconds and pending():
            timer.on_arm(pending())
            timer.arms.append((pending(), seconds))
        elif seconds:
            timer.cleanup.append(seconds)
            timer.on_cleanup()
        timer.expiry = fake.now + seconds if seconds else 0.
        return previous

    monkeypatch.setattr(signal, "getitimer", countdown)
    monkeypatch.setattr(signal, "setitimer", arm)
    yield timer
    assert timer.expiry == 0.


@pytest.mark.parametrize("point", ["after", "post", "price"])
@pytest.mark.parametrize("pause,accepted", [(.1, True), (.35, False)])
def test_rearmed_watchdog_covers_work_at_final_sample(case, sdk_http, sdk_timer, monkeypatch, point, pause, accepted):
    fake, clock = case.fake, case.fake.clock
    fake.boot = 29.9
    expiries = []
    price = live._submission_window
    priced = []

    def delayed_price(*args, **kwargs):
        if point == "price" and len(expiries) == 2 and "cutoff" in kwargs and not priced:
            priced.append(fake.now)
            fake.now += pause
        return price(*args, **kwargs)

    def sampled(stage):
        if stage != "submit":
            return
        expiries.append(sdk_timer.expiry)
        if len(expiries) == 2 and point == "price":
            return

        def delayed():
            fake.clock = clock
            fake.now += .4 if len(expiries) == 1 else pause
            return clock()

        def before_verification():
            fake.clock = delayed
            return clock()

        # The first stale countdown forces a rearm. Delay the second
        # monotonic observation either side of the final UTC checks.
        fake.clock = before_verification if len(expiries) == 2 and point == "post" else delayed

    sdk_timer.on_read = sampled
    monkeypatch.setattr(live, "_submission_window", delayed_price)
    public, record = checked_sdk(case)
    assert len(expiries) == 2 and public["passed"] is record["sdk_submitted"] is accepted
    if point == "price":
        assert priced == [record["t_open"] + .4]
        assert record["t_submit_invoke"] == priced[0] + pause
    assert sdk_http.calls == (["open", "batch", "stop"] if accepted else ["open", "stop"])
    if accepted:
        assert sdk_http.submitted == [record["t_send"]]
        assert record["t_send"] + 48.08454486273229 <= expiries[-1] <= record["deadline_ts"]
    else:
        assert not sdk_http.submitted and record["t_send"] is None


@pytest.mark.parametrize("point", ["countdown", "verification"])
@pytest.mark.parametrize("gate,delay,expiring", [
    ("open", .5, False), ("open", .5, True), ("open", 8., False),
    ("submit", .5, False), ("submit", .5, True), ("submit", 2., False),
])
def test_timer_acceptance_rechecks_entry(case, sdk_http, sdk_timer, point, gate, delay, expiring):
    fake = case.fake
    origin = fake.START_CLOCK + (fake.boot if gate == "submit" else 0.)
    if expiring:
        _expire_mock_after(case, origin - fake.START_CLOCK + .25)
    reads = []

    def pause(stage):
        if stage != gate or reads:
            return
        reads.append(fake.now)
        if point == "countdown":
            fake.now += delay
        else:
            # The first verification pair precedes a pause inside its UTC read.
            clock = fake.utc_now

            def delayed():
                stamp = clock()
                fake.now += delay
                fake.utc_now = clock
                return stamp

            fake.utc_now = delayed

    sdk_timer.on_read = pause
    public, record = checked_sdk(case)
    accepted = not expiring and delay == .5
    assert reads == [origin] and public["passed"] is accepted
    assert record[f"t_{gate}_invoke"] == origin + delay
    samples = record[f"{gate}_clock_samples"]
    if point == "verification":
        assert samples == [dict(mono=origin, after=origin + delay, utc=record[f"{gate}_checked_utc"])]
    else:
        assert [s["mono"] for s in samples] == [origin, origin + delay]
        assert all("after" not in s for s in samples)
    if accepted:
        assert sdk_http.opened == [record["t0"]] == [record["t_open_invoke"]]
        assert sdk_http.submitted == [record["t_send"]] == [record["t_submit_invoke"]]
        if point == "verification" and gate == "submit":
            # The countdown already ran during verification. Its upper
            # bound still fits exactly, so a second arm would be redundant.
            armed, = [seconds for stage, seconds in sdk_timer.arms if stage == gate]
            assert armed - delay == pytest.approx(record["deadline_ts"] - record["t_send"])
    else:
        assert sdk_http.calls == ([] if gate == "open" else ["open", "stop"])
        assert record["t_send"] is None and not record["sdk_submitted"]


@pytest.mark.parametrize("gate,pause,lifetime,accepted", [
    ("open", .5, None, True), ("open", 8., None, False), ("open", .5, .25, False),
    ("submit", .5, None, True), ("submit", 1.001, None, False), ("submit", .5, .25, False),
])
def test_single_verification_utc_read_charges_whole_bracket(case, sdk_http, sdk_timer, gate, pause, lifetime, accepted):
    fake, utc = case.fake, case.fake.utc_now
    fake.boot = 25.25
    offset = 0. if gate == "open" else fake.boot
    if lifetime:
        _expire_mock_after(case, offset + lifetime)
    if accepted:
        # The start coincides with handle return. The second end of a bracket
        # cannot independently move the projected start past that return.
        start = fake.boot + (pause if gate == "open" else 0.)
        sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=start)).timestamp()
    checks = []

    def delayed():
        pending = getattr(fake, f"_before_{gate}_invoke", None)
        if pending and sdk_http.calls == ([] if gate == "open" else ["open"]):
            checks.append(fake.now)
            stamp = utc()
            fake.now += pause
            return stamp
        return utc()

    def arm_delay(stage):
        if stage == gate:
            fake.utc_now = delayed

    sdk_timer.on_read = arm_delay
    public, record = checked_sdk(case)
    assert checks == [fake.START_CLOCK + offset]
    assert public["passed"] is accepted
    key = f"{gate}_clock_samples"
    sample, = record[key]
    assert sample == dict(mono=checks[0], after=checks[0] + pause, utc=record[f"{gate}_checked_utc"])
    assert sample["after"] == record[f"t_{gate}_invoke"]
    entries = sdk_http.opened if gate == "open" else sdk_http.submitted
    assert entries == ([sample["after"]] if accepted else [])
    if accepted:
        assert record["t_open_utc"] == (fake.start + timedelta(seconds=start)).isoformat()
        assert record["t_send"] - record["t_open"] == (pause if gate == "submit" else 0.)
    else:
        assert record["breach"] == ("before_open" if gate == "open" else "dispatch")
        assert record["t_send"] is None
    before = dict(mono=sample["mono"], utc=sample["utc"])
    for invalid in (before, dict(sample, after=sample["mono"]), dict(sample, after=sample["after"] + .125),
                    dict(sample, after=True), dict(sample, extra=1)):
        with pytest.raises(ValueError, match="invalid B1 clock"):
            _replay_rehashed_trace(case, dict(record, **{key: [invalid]}))
    if accepted:
        with pytest.raises(ValueError, match="invalid B1 clock"):
            overlap = [dict(sample, after=sample["mono"] + .25), dict(sample, mono=sample["mono"] + .125)]
            _replay_rehashed_trace(case, dict(record, **{key: overlap}))
        # Splitting one read into two independent observations pushes the
        # projected start beyond the first confirmed activity.
        split = [before, dict(before, mono=sample["after"])]
        with pytest.raises(ValueError, match="reconciliation"):
            _replay_rehashed_trace(case, dict(record, **{key: split}))


@pytest.mark.parametrize("gate", ["open", "submit"])
@pytest.mark.parametrize("residual,allow", [(.0005, False), (.001, False), (.05, True)])
def test_entry_guard_preserves_exact_replay_expiry(case, sdk_http, sdk_timer, gate, residual, allow):
    fake = case.fake
    fake.boot = 25.25
    _expire_mock_after(case, residual + (fake.boot if gate == "submit" else 0.))
    public, record = checked_sdk(case)
    entries = sdk_http.opened if gate == "open" else sdk_http.submitted
    assert bool(entries) is allow
    assert public["passed"] is (allow and gate == "submit")
    assert record[f"{gate}_clock_samples"] == [
        dict(mono=record[f"t_{gate}_invoke"], utc=record[f"{gate}_checked_utc"])]
    if not allow:
        # Replay checks exact grant validity. Only live entry pays the guard.
        expiry = datetime.fromisoformat(read(case.path)["expires_utc"])
        assert live._grant_valid(record, expiry, record[f"t_{gate}_invoke"],
                                 datetime.fromisoformat(record[f"{gate}_checked_utc"]))


@pytest.mark.parametrize("gate,pause,expiry,allowed", [
    ("open", .125, None, True), ("open", .5, .25, False), ("open", 8., None, False),
    ("submit", .125, .25, True), ("submit", .5, .25, False), ("submit", 1.1, None, False),
])
def test_final_price_charged_before_sdk_entry(case, sdk_http, sdk_timer, monkeypatch, gate, pause, expiry, allowed):
    fake = case.fake
    origin = fake.START_CLOCK + (fake.boot if gate == "submit" else 0.)
    if expiry:
        _expire_mock_after(case, origin - fake.START_CLOCK + expiry)
    name = "boundary" if gate == "open" else "_submission_window"
    price = getattr(live, name)
    priced = []

    def delayed(*args, **kwargs):
        if not priced and (gate == "open" or "cutoff" in kwargs):
            priced.append(fake.now)
            fake.now += pause
        return price(*args, **kwargs)

    def on_countdown(stage):
        if stage == gate:
            monkeypatch.setattr(live, name, delayed)

    sdk_timer.on_read = on_countdown
    public, record = checked_sdk(case)
    assert priced == [origin] and public["passed"] is allowed
    assert record[f"t_{gate}_invoke"] == origin + pause
    assert record[f"{gate}_clock_samples"] == [
        dict(mono=origin, after=origin + pause, utc=record[f"{gate}_checked_utc"])]
    entries = sdk_http.opened if gate == "open" else sdk_http.submitted
    assert entries == ([origin + pause] if allowed else [])
    if not allowed:
        assert record["breach"] == ("before_open" if gate == "open" else "dispatch")
    elif gate == "submit":
        # UTC alone still precedes expiry. Projecting from the leading
        # sample charges the price calculation and reaches expiry exactly.
        sample, = record["submit_clock_samples"]
        stamp = (datetime.fromisoformat(sample["utc"]) + timedelta(seconds=pause)).isoformat()
        changed = dict(record, submit_checked_utc=stamp, submit_clock_samples=[dict(sample, utc=stamp)])
        with pytest.raises(ValueError, match="unauthorized B1 submission"):
            _replay_rehashed_trace(case, changed)


@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("start,eligible", [(25., True), (26., False)])
def test_equal_utc_reads_retain_independent_start_limits(case, sdk_http, sdk_timer, inferred, start, eligible):
    fake, now = case.fake, case.fake.utc_now
    fake.boot, fake.close = 25.25, .125
    if inferred:
        del sdk_http.opening["session_id"]
    instant = fake.start.timestamp() + start
    sdk_http.opening.update(started_on=instant, expires_on=instant + 90)

    def delay(stage):
        if stage == "open" and not sdk_timer.arms:
            fake.now += 1.

    sdk_timer.on_arm = delay
    fake.utc_now = lambda: now() if sdk_http.calls else fake.start
    public, record = checked_sdk(case)
    assert record["open_clock_samples"] == [
        dict(mono=fake.START_CLOCK + offset, utc=fake.start.isoformat()) for offset in (0., 1.)]
    assert public["reconciled"] is eligible
    assert ("stop" in sdk_http.calls if inferred else "batch" in sdk_http.calls) is eligible


@pytest.mark.parametrize("at_read", [False, True])
@pytest.mark.parametrize("shift,allowed", [(34.9, True), (35., False), (39., False)])
def test_first_activity_limits_dispatch_and_rearm(case, sdk_http, sdk_timer, at_read, shift, allowed):
    fake = case.fake
    fake.boot, fake.close = 25.25, .125
    sdk_http.opening["expires_on"] = fake.start.timestamp() + 160.
    _mock_unused(fake, sdk_http, 0.)
    initial = fake.start

    def advance(stage):
        if stage == "submit":
            fake.start = initial + timedelta(seconds=shift)

    if at_read:
        sdk_timer.on_read = advance
    else:
        sdk_timer.on_arm = advance
    public, record = checked_sdk(case)
    assert public["passed"] is record["sdk_submitted"] is allowed
    assert sdk_http.calls == (["open", "batch", "stop"] if allowed else ["open", "stop"])
    assert live._effective_deadline_ts(record) == pytest.approx(record["t_open"] + 90. - shift - live.CLEANUP)
    if allowed:
        first, second = [seconds for gate, seconds in sdk_timer.arms if gate == "submit"]
        assert first > second and second == pytest.approx(90. - shift - live.CLEANUP - .001)
        # Preserve the endpoint binding and UTC order. Only 55 seconds
        # remain, less than the full stress request plus host and cleanup.
        stamp = (initial + timedelta(seconds=fake.boot + 35.)).isoformat()
        samples = record["submit_clock_samples"]
        changed = [*samples[:-1], dict(samples[-1], utc=stamp)]
        with pytest.raises(ValueError, match="insufficient B1 request window"):
            _replay_rehashed_trace(case, dict(record, submit_checked_utc=stamp, submit_clock_samples=changed))


@pytest.mark.parametrize("shift,allowed", [(39.5, True), (39.500001, False)])
def test_receipt_keeps_cleanup_inside_first_activity_lifetime(case, sdk_http, sdk_timer, shift, allowed):
    fake, now = case.fake, case.fake.utc_now
    fake.boot, fake.close = 25.25, .125
    sdk_http.opening["expires_on"] = fake.start.timestamp() + 160.
    _mock_unused(fake, sdk_http, 0.)
    fake.utc_now = lambda: now() + timedelta(seconds=shift if "batch" in sdk_http.calls else 0.)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert public["passed"] is live._receipt_in_time(record) is allowed
    assert record["breach"] == (None if allowed else "receive_deadline")


@pytest.mark.parametrize("rollback", [False, True])
def test_acceptance_tightens_timer_and_rechecks_utc_on_rearm(case, sdk_http, sdk_timer, rollback):
    fake = case.fake
    initial = fake.start
    reads = []

    def jump(stage):
        if stage == "submit" and not reads:
            reads.append(fake.now)
            fake.start += timedelta(seconds=9)

    def adjust(stage):
        if stage == "submit" and reads and rollback:
            fake.start -= timedelta(microseconds=1)

    sdk_timer.on_read, sdk_timer.on_arm = jump, adjust
    public, record = checked_sdk(case)
    first, second = [seconds for gate, seconds in sdk_timer.arms if gate == "submit"]
    assert first == pytest.approx(52.) and second == pytest.approx(90. - fake.boot - 9. - live.CLEANUP - .001)
    samples = record["submit_clock_samples"]
    offsets = [(datetime.fromisoformat(s["utc"]) - initial).total_seconds() for s in samples]
    assert offsets == ([25.24, 34.24, 34.239999] if rollback else [25.24, 34.24])
    assert public["passed"] is record["sdk_submitted"] is not rollback
    assert sdk_http.calls == (["open", "stop"] if rollback else ["open", "batch", "stop"])


@pytest.mark.parametrize("delay,arms", [(.1, 1), (.2, 2)])
def test_read_countdown_must_cover_work_after_verification(case, sdk_http, sdk_timer, monkeypatch, delay, arms):
    fake, read_timer, utc = case.fake, signal.getitimer, case.fake.utc_now
    expiries = []

    def delay_utc():
        fake.utc_now = utc
        stamp = utc()
        fake.now += delay
        return stamp

    def countdown(which):
        left, interval = read_timer(which)
        if left and getattr(fake, "_before_submit_invoke", None):
            if not expiries:
                # Even when the requested arm has ample time, the actual
                # countdown can imply a shorter remaining duration.
                left = 48.2
                fake.utc_now = delay_utc
            expiries.append(fake.now + left)
        return left, interval

    monkeypatch.setattr(signal, "getitimer", countdown)
    public, record = checked_sdk(case)
    assert public["passed"] and len(expiries) == arms and sdk_http.submitted == [record["t_send"]]
    assert expiries[-1] - record["t_send"] >= 48.08454486273229
    if arms == 2:
        assert expiries[0] - record["t_send"] < 48.08454486273229
        assert sdk_timer.arms[-1][1] == pytest.approx(record["deadline_ts"] - record["t_send"] - .001)


@pytest.mark.parametrize("gate,source", [
    ("open", "grant"), ("submit", "grant"), ("open", "provider"), ("submit", "provider"),
    ("submit", "replay"),
])
def test_pricing_keeps_earliest_projection(case, sdk_http, sdk_timer, monkeypatch, gate, source):
    fake, price = case.fake, live.boundary
    base = fake.start
    shift = 9. if gate == "submit" and source == "provider" else 1.
    origin = fake.START_CLOCK + (fake.boot if gate == "submit" else 0.)
    if source == "grant":
        _expire_mock_after(case, origin - fake.START_CLOCK + shift + .26)
    elif gate == "submit" and source == "provider":
        fake.wall, fake.refund = 49.4, 4
        sdk_http.stopping.update(refund=4, unused_seconds=4.5)
    pending = False

    def arm(stage):
        nonlocal pending
        if stage == gate and fake.start == base:
            fake.start += timedelta(seconds=shift)
            pending = True

    def correct(*args, **kwargs):
        nonlocal pending
        result = price(*args, **kwargs)
        if pending:
            pending = False
            fake.now += .5
            fake.start -= timedelta(seconds=.3)
        return result

    sdk_timer.on_arm = arm
    monkeypatch.setattr(live, "boundary", correct)
    public, record = checked_sdk(case)
    first, last = record[f"{gate}_clock_samples"][-2:]
    assert (first["mono"], last["mono"]) == (origin, origin + .5)
    assert datetime.fromisoformat(last["utc"]) - datetime.fromisoformat(first["utc"]) == timedelta(seconds=.2)
    if source == "grant":
        assert not public["passed"] and sdk_http.calls == ([] if gate == "open" else ["open", "stop"])
        assert datetime.fromisoformat(last["utc"]) < datetime.fromisoformat(read(case.path)["expires_utc"])
    elif source == "replay":
        assert public["passed"]
        events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
        expires = base + timedelta(seconds=fake.boot + shift + .26)
        assert datetime.fromisoformat(last["utc"]) < expires
        with pytest.raises(ValueError, match="unauthorized B1 submission"):
            live._verify_trace(record, events, dict(case.grant, expires_utc=expires.isoformat()),
                               events[1]["instructions"], passed=True)
    elif gate == "open":
        assert public["passed"] and record["provider_deadline"]["monotonic_cutoff"] == 189.
    else:
        assert not public["passed"] and record["breach"] == "receive_deadline"
        assert live._effective_deadline_ts(record) == 175. < record["t_recv"] < 175.3


@pytest.mark.parametrize("gate", ["open", "submit"])
def test_monotonic_reversal_during_verification_is_retained(case, sdk_http, sdk_timer, gate):
    fake = case.fake
    clock = fake.clock

    def reverse_post(stage):
        if stage == gate:
            samples = iter([fake.now, fake.now - .25])
            fake.clock = lambda: next(samples, clock())

    sdk_timer.on_read = reverse_post
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ([] if gate == "open" else ["open", "stop"])
    valid, refused = record[f"{gate}_clock_samples"]
    assert valid["mono"] == record[f"t_{gate}_invoke"] == refused["mono"] + .25
    assert valid["utc"] == refused["utc"]


@pytest.mark.parametrize("stage,delay,reason", [
    ("open", 0., None), ("open", 6., None), ("open", .5, "expiry"), ("open", 8., "budget"),
    ("batch", .5, None), ("batch", .5, "expiry"), ("batch", 4., "budget"), ("batch", 0., "utc"),
    ("open", 0., "cancel"), ("batch", 0., "cancel"),
])
def test_post_price_invocation_samples(case, sdk_http, monkeypatch, stage, delay, reason):
    fake, original = case.fake, live.boundary
    if reason == "expiry":
        _expire_mock_after(case, .25 + (fake.boot if stage == "batch" else 0.))
    samples = []

    def price(*args, **kwargs):
        result = original(*args, **kwargs)
        pending = (fake._opened and not sdk_http.calls if stage == "open"
                   else fake._submitted and sdk_http.calls == ["open"])
        if pending and not samples:
            fake.now += delay
            if reason == "utc":
                fake.start += timedelta(seconds=15)
            if reason == "cancel":
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            samples.append((fake.clock(), fake.utc_now().isoformat()))
        return result

    monkeypatch.setattr(live, "boundary", price)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        public, record = checked_sdk(case)
    finally:
        signal.signal(signal.SIGINT, previous)
    key = "open" if stage == "open" else "submit"
    assert samples == [(record[f"t_{key}_invoke"], record[f"{key}_checked_utc"])]
    assert record["deferred_interrupt"] is (reason == "cancel")
    assert public["passed"] is record["sdk_submitted"] is (reason is None)
    if reason is not None:
        assert sdk_http.calls == ([] if stage == "open" else ["open", "stop"])
        assert record["t_send"] is None
        return
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert sdk_http.opened == [record["t0"]] == [record["t_open_invoke"]]
    assert sdk_http.submitted == [record["t_send"]] == [record["t_submit_invoke"]]
    assert record["actual_preopen_s"] == (delay if stage == "open" else 0.)
    assert record["timing"]["preopen_s"] == max(5., record["actual_preopen_s"])
    request, = record["timing"]["requests"]
    assert request["host_s"] == request["release_to_dispatch_s"] == (delay if stage == "batch" else 0.)
    assert request["wall_s"] == pytest.approx(fake.wall)
    if stage == "batch":
        assert record["t_send"] == 125.74


@pytest.mark.parametrize("shift,passed", [
    (0., True), (-.000001, False), (15., False), (75., False),
    (7., True), (9., True), (9.5, True), (10., False),
    # The remaining host second puts the stress boundary between these two microseconds.
    (9.675455, True), (9.675456, False),
])
def test_submission_rechecks_absolute_utc_and_tightens_watchdog(case, sdk_http, monkeypatch, shift, passed):
    limits = []
    timer = signal.setitimer

    def shift_while_arming(timer_id, limit, *args):
        if limit > 0 and case.fake._submitted and sdk_http.calls == ["open"]:
            if not limits:
                case.fake.start += timedelta(seconds=shift)
            limits.append(limit)
        return timer(timer_id, limit, *args)

    monkeypatch.setattr(signal, "setitimer", shift_while_arming)
    public, trace = checked_sdk(case)
    evidence = trace["provider_deadline"]
    checked = datetime.fromisoformat(trace["submit_checked_utc"])
    assert checked == datetime.fromisoformat(evidence["observed_utc"]) + timedelta(seconds=shift)
    assert public["passed"] is trace["sdk_submitted"] is passed
    assert sdk_http.calls == (["open", "batch", "stop"] if passed else ["open", "stop"])
    if passed:
        mono_left = trace["deadline_ts"] - trace["t_send"]
        utc_left = (datetime.fromisoformat(evidence["provider_deadline_utc"]) - checked).total_seconds() - 6.
        assert limits[0] == pytest.approx(mono_left)
        stress, _ = bridge_timing._price(bridge.plans()["B1"][0], dict(pol_1=0., pol_2=0.), bridge_timing.STRESS)
        assert stress <= limits[-1] <= min(utc_left, mono_left)
        if utc_left < mono_left:
            assert len(limits) == 2 and limits[-1] == pytest.approx(utc_left - .001, abs=1e-12)
        else:
            assert limits == pytest.approx([mono_left])
    else:
        assert limits and trace["breach"] == "dispatch" and trace["t_send"] is None


def test_second_utc_shift_during_watchdog_tightening(case, sdk_http, monkeypatch):
    timer = signal.setitimer
    limits = []

    def tighten(which, seconds):
        if seconds and case.fake._submitted and sdk_http.calls == ["open"]:
            if len(limits) < 2:
                case.fake.start += timedelta(seconds=7.5 if not limits else 1.3)
            limits.append(seconds)
        return timer(which, seconds)

    monkeypatch.setattr(signal, "setitimer", tighten)
    public, trace = checked_sdk(case)
    assert public["passed"] and sdk_http.calls == ["open", "batch", "stop"]
    assert len(limits) == 3 and limits[0] == pytest.approx(52.)
    assert 0. < limits[2] < 49.96 < limits[1] < 51.26
    assert datetime.fromisoformat(trace["submit_checked_utc"]) == (
        datetime.fromisoformat(trace["provider_deadline"]["observed_utc"]) + timedelta(seconds=8.8))


def test_backward_utc_at_provider_observation_refuses_before_wire(case):
    fake = case.fake
    now = fake.utc_now

    def build_batch():
        fake.calls.append("wire")
        return FakeBatch()

    # The rollback would turn a 30-second window into an admissible 60 seconds.
    fake.session.expires_on = (fake.start + timedelta(seconds=fake.boot + 30)).timestamp()
    fake.utc_now = lambda: now() - timedelta(seconds=30 if "open" in fake.calls else 0)
    fake.session.new_batch = build_batch
    trace = sealed(case, matched=False).private
    assert {"open_utc", "close_start_utc", "close_end_utc"} <= set(trace["clock_errors"])
    assert trace["breach"] == "admission" and trace["t_dispatch_logged"] is None
    assert "wire" not in fake.calls and "submit" not in fake.calls and fake.calls.count("stop") == 1


@pytest.mark.parametrize("source", [
    "expires_on", "expires_at", "opening.expires_on", "opening.started_on+duration_seconds", "deadline_remaining_s",
])
def test_boot_rollback_preserves_earliest_absolute_deadline(case, source):
    fake = case.fake
    now = fake.utc_now
    fake.utc_now = lambda: now() - timedelta(seconds=25 if "open" in fake.calls else 0)
    end = fake.start + timedelta(seconds=56)
    if source.startswith("opening."):
        timing = (dict(expires_on=end.timestamp()) if source == "opening.expires_on"
                  else dict(started_on=end.timestamp() - 90, duration_seconds=90))
        fake.session = live._LiveSession(SimpleNamespace(call=lambda op, **kw: op()), fake.session, timing)
    elif source == "deadline_remaining_s":
        fake.session.deadline_remaining_s = 30.
    else:
        setattr(fake.session, source, end.isoformat() if source == "expires_at" else end.timestamp())
    record = sealed(case, matched=source != "opening.started_on+duration_seconds").private
    evidence = record["provider_deadline"]
    assert evidence["source"] == source and datetime.fromisoformat(evidence["observed_utc"]) > fake.start
    expected = record["t_open"] + 30 if source == "deadline_remaining_s" else 156.
    assert evidence["monotonic_cutoff"] == record["cleanup_ts"] == pytest.approx(expected)
    assert "submit" not in fake.calls and fake.calls.count("stop") == 1


@pytest.mark.parametrize("shift,grant_seconds,expiry,cutoff", [
    (0, 20, 90, 190.), (-25, 20, 90, 190.), (-25, 3600, 56, 156.), (10, 3600, 90, 180.),
])
def test_boot_clock_adjustment_cannot_extend_grant_or_provider_window(
        case, sdk_http, shift, grant_seconds, expiry, cutoff):
    fake = case.fake
    _expire_mock_after(case, grant_seconds)
    sdk_http.opening["expires_on"] = fake.start.timestamp() + expiry
    now = fake.utc_now
    fake.utc_now = lambda: now() + timedelta(seconds=shift if "open" in sdk_http.calls else 0)
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "stop"] and record["t_send"] is None
    assert record["provider_deadline"]["monotonic_cutoff"] == pytest.approx(cutoff)


def test_readback_retains_preboot_grant_bound(case):
    record = sealed(case, passed=True).private
    events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
    # A rollback leaves UTC ordered, but submission is already 25.24 s
    # after booking on the monotonic clock. The earlier projection still applies.
    observed = (case.fake.start + timedelta(seconds=.24)).isoformat()
    record["provider_deadline"]["observed_utc"] = observed
    record.update(t_open_utc=observed, dispatch_checked_utc=observed, submit_checked_utc=observed)
    record["submit_clock_samples"] = [dict(mono=record["t_submit_invoke"], utc=observed)]
    live._verify_trace(record, events, case.grant, case.fake.instructions, passed=True)
    shortened = dict(case.grant, expires_utc=(case.fake.start + timedelta(seconds=20)).isoformat())
    with pytest.raises(ValueError, match="unauthorized B1 dispatch"):
        live._verify_trace(record, events, shortened, case.fake.instructions, passed=True)


@pytest.mark.parametrize("lifetime,rollback,book,send", [
    (1., 0., False, False), (1., 1.75, False, False), (26., 0., True, False),
    (26., 1.75, True, False), (28., 1.75, True, True), (28., 2.1, False, False),
])
def test_preflight_grant_survives_intent_delay(case, sdk_http, monkeypatch, lifetime, rollback, book, send):
    fake, original = case.fake, live.B1AuthorityJournal.begin_b1
    _expire_mock_after(case, lifetime)

    def delay(*args):
        intent = original(*args)
        fake.now += 2.
        fake.start -= timedelta(seconds=rollback)
        return intent

    monkeypatch.setattr(live.B1AuthorityJournal, "begin_b1", delay)
    public, record = checked_sdk(case)
    assert record["preflight_utc"] == read(case.root / "transition-0.json")["state"]["intent_utc"]
    assert record["t_preflight"] == fake.START_CLOCK
    assert bool(sdk_http.opened) is book and bool(sdk_http.submitted) is public["passed"] is send
    assert all(t < record["t_preflight"] + lifetime for t in sdk_http.opened + sdk_http.submitted)


@pytest.mark.parametrize("rollback", [0., .3])
def test_dispatch_grant_survives_setup_delay(case, sdk_http, monkeypatch, rollback):
    fake, log, arm = case.fake, live._log, signal.setitimer
    _expire_mock_after(case, 26.5)

    def forward(fd, event, **fields):
        log(fd, event, **fields)
        if event == "dispatch":
            fake.start += timedelta(seconds=1.)

    def adjust(which, seconds):
        if seconds and fake._submitted and sdk_http.calls == ["open"]:
            fake.now += .5
            fake.start -= timedelta(seconds=rollback)
        return arm(which, seconds)

    monkeypatch.setattr(live, "_log", forward)
    monkeypatch.setattr(signal, "setitimer", adjust)
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "stop"]
    assert record["t_submit_invoke"] == record["t_dispatch_check"] + .5
    assert record["submit_checked_utc"] > record["dispatch_checked_utc"]


@pytest.mark.parametrize("wall,rollback,passed", [(44.5, 0., True), (50.5, 0., False), (50.5, 9., False)])
def test_receipt_cannot_outlast_submission_projection(case, sdk_http, wall, rollback, passed):
    fake, utc = case.fake, case.fake.utc_now
    fake.wall = wall

    def corrected():
        offset = 9. if fake._submitted else 0.
        return utc() + timedelta(seconds=offset - (rollback if "batch" in sdk_http.calls else 0.))

    fake.utc_now = corrected
    public, record = checked_sdk(case)
    assert public["passed"] is passed and sdk_http.calls == ["open", "batch", "stop"]
    assert live._effective_deadline_ts(record) == pytest.approx(record["t_send"] + 49.76)
    assert record["breach"] == (None if passed else "receive_deadline")


def test_release_cannot_outlast_receipt_projection(case):
    fake, utc = case.fake, case.fake.utc_now
    fake.wall = 44.5
    fake.stop_refund = 6  # 6.26 seconds remain after the receipt correction.
    fake.close = 7.
    fake.utc_now = lambda: utc() + timedelta(seconds=9 if "stop" in fake.calls else 14 if "submit" in fake.calls else 0)
    record = sealed(case, matched=False).private
    assert record["breach"] == "cleanup_deadline"
    assert record["t_recv_utc"] < record["t_close_end_utc"] < record["provider_deadline"]["provider_deadline_utc"]
    assert live._effective_cleanup_ts(record, include_recv=True) < record["t_close_end"] < record["cleanup_ts"]


def test_release_uses_pre_stop_projection_even_after_utc_correction(case, monkeypatch):
    fake, close = case.fake, live._close
    fake.wall = 44.5
    fake.stop_refund = 1  # 1.26 seconds remain before the correction.

    def shifted(adapter, stop, record):
        fake.start += timedelta(seconds=19)

        def corrected():
            fake.start -= timedelta(seconds=.5)
            return stop()

        close(adapter, corrected, record)

    monkeypatch.setattr(live, "_close", shifted)
    record = sealed(case, matched=False).private
    assert record["breach"] == "cleanup_deadline"
    assert record["t_close_start_utc"] < record["t_close_end_utc"] < record["provider_deadline"]["provider_deadline_utc"]
    assert record["t_close_end"] < live._effective_cleanup_ts(record, include_recv=True)
    assert live._effective_cleanup_ts(record, include_recv=True, include_close_start=True) < record["t_close_end"]


def test_each_absolute_source_tightens_independently_of_relative_duration(case):
    fake = case.fake
    fake.wall = 44.5
    fake.stop_refund = 11  # Only 11.5 seconds remain on the relative timer.
    fake.session.deadline_remaining_s = 56.
    fake.session.expires_at = (fake.start + timedelta(seconds=85)).isoformat()
    record = sealed(case, passed=True).private
    # A correction before handle return changes only absolute projections.
    # At and after return both endpoints must follow every independent pair.
    boot = record["provider_deadline"]
    assert boot["source"] == "deadline_remaining_s"
    assert boot["monotonic_cutoff"] == record["t_open"] + 56.

    def shifted(gate, offset):
        samples = [dict(s, utc=(datetime.fromisoformat(s["utc"]) + timedelta(seconds=offset)).isoformat())
                   for s in record[f"{gate}_clock_samples"]]
        return dict(record, **{f"{gate}_checked_utc": samples[-1]["utc"], f"{gate}_clock_samples": samples})

    for offset, expected in [(0, 181.24), (2, 181.24), (5, 180.)]:
        changed = shifted("open", offset)
        assert live._effective_cleanup_ts(changed) == pytest.approx(expected)
        assert live._effective_deadline_ts(changed) == pytest.approx(expected - live.CLEANUP)
        changed = shifted("submit", offset)
        assert live._effective_cleanup_ts(changed) == pytest.approx(181.24 - offset)
        assert live._effective_deadline_ts(changed) == pytest.approx(181.24 - offset - live.CLEANUP)
        assert changed["provider_deadline"]["monotonic_cutoff"] == record["t_open"] + 56.


def test_cleanup_intersects_relative_utc_endpoint_from_handle(case):
    fake = case.fake
    fake.wall = 44.5
    fake.stop_refund = 11
    del fake.session.expires_on
    fake.session.deadline_remaining_s = 56.
    record = sealed(case, passed=True).private
    utc = datetime.fromisoformat(record["t_close_start_utc"])
    for shift in (0., 8.):
        shifted = dict(record, t_close_start_utc=(utc + timedelta(seconds=shift)).isoformat())
        assert live._effective_cleanup_ts(shifted, include_recv=True, include_close_start=True) == pytest.approx(
            record["t_open"] + 56. - shift)


def test_failed_submission_close_cannot_predate_submit_check(case):
    fake = case.fake
    now = fake.utc_now

    def delayed_batch():
        fake.now += .5
        return FakeBatch()

    fake.session.new_batch = delayed_batch
    fake.submit_error = TimeoutError(CANARY)
    close = fake.start + timedelta(seconds=fake.boot + .25)
    fake.utc_now = lambda: close if "stop" in fake.calls else now()
    trace = sealed(case, matched=False).private
    assert trace["t_close_end_utc"] is None and "close_end_utc" in trace["clock_errors"]
    assert fake.calls.count("submit") == fake.calls.count("stop") == 1
    assert trace["t_recv_utc"] is None and trace["interruption"]["phase"] == "request"
    observed = datetime.fromisoformat(trace["provider_deadline"]["observed_utc"])
    assert observed < close < datetime.fromisoformat(trace["submit_checked_utc"])
    assert trace["breach"] == "cleanup_deadline" and not live._release_in_time(trace)
    events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
    with pytest.raises(ValueError, match="unbound B1 session deadline"):
        live._verify_trace(dict(trace, breach="request"), events, case.grant, fake.instructions)


@pytest.mark.parametrize("phase,shift,within,refund,matched", [
    ("receive", 14.26, True, 5, True), ("receive", 14.260001, False, 5, True),
    ("receive", -44.500001, False, 5, False), ("close", -1.740001, False, 5, False),
    # Completion leaves 1.74 seconds at release. Only one whole credit fits,
    # even when release finishes exactly at the provider's deadline.
    ("close", 18.52, True, 1, True), ("close", 18.520001, False, 1, False),
    ("close", 18.52, True, 5, False), ("close", 18.520001, False, 5, False),
])
def test_utc_receipt_and_close_bounds(case, phase, shift, within, refund, matched):
    fake = case.fake
    fake.wall = 44.5
    fake.stop_refund = refund
    now = fake.utc_now
    after = "submit" if phase == "receive" else "stop"
    fake.utc_now = lambda: now() + timedelta(seconds=shift if after in fake.calls else 0.)
    trace = sealed(case, passed=within and matched, matched=matched).private
    assert fake.calls.count("submit") == fake.calls.count("stop") == 1
    assert len(trace["rows"]) == 228
    received = datetime.fromisoformat(trace["submit_checked_utc"]) + timedelta(seconds=fake.wall)
    if phase == "receive":
        received += timedelta(seconds=shift)
        if not within:
            assert trace["breach"] == "receive_deadline"
    assert trace["t_recv_utc"] == received.isoformat()
    if shift < 0:
        key = "close_start_utc" if phase == "receive" else "close_end_utc"
        assert key in trace["clock_errors"] and trace["t_" + key] is None
    if phase == "receive" or shift >= 0:
        assert trace["t_close_end_utc"] == fake.utc_now().isoformat()
    assert live._within_session_budget(trace) is within


def test_rollback_through_postflight_keeps_receipt_as_utc_floor(case, monkeypatch):
    fake, close = case.fake, live._close

    def rollback(adapter, stop, record):
        fake.start -= timedelta(seconds=3)
        close(adapter, stop, record)

    monkeypatch.setattr(live, "_close", rollback)
    trace = sealed(case, matched=False).private
    assert fake.calls.count("submit") == fake.calls.count("stop") == 1
    assert trace["t_open_utc"] < fake.utc_now().isoformat() < trace["t_recv_utc"]
    assert trace["t_close_start_utc"] is trace["t_close_end_utc"] is trace["postflight_utc"] is None
    assert {"close_start_utc", "close_end_utc", "postflight_utc"} <= set(trace["clock_errors"])


@pytest.mark.parametrize("after,field", [("submit", "t_recv_utc"), ("stop", "t_close_end_utc")])
def test_utc_sample_failure_preserves_measurements_and_releases_once(case, after, field):
    fake = case.fake
    now = fake.utc_now

    def interrupt():
        if fake.calls[-1] == after:
            raise KeyboardInterrupt(CANARY)
        return now()

    fake.utc_now = interrupt
    trace = sealed(case, matched=False).private
    assert trace[field] is None and trace["clock_errors"] and trace["deferred_interrupt"]
    assert {"close_start_utc", "close_end_utc"}.intersection(trace["local_errors"])
    assert len(trace["rows"]) == 228 and fake.calls.count("stop") == 1


def _replay_rehashed_trace(case, record):
    """Regenerate every enclosing digest before checking a modified trace on disk."""
    intent = read(case.root / "transition-0.json")["state"]
    screen, public, billing = (read(case.out / key) for key in (live._SCREEN, live._PUBLIC, live._BILLING))
    manifest = read(case.out / live._MANIFEST)
    for key in ("envelope_complete", "envelope_defects", "csv_part_count", "csv_part_row_counts", "csv_part_sha256s"):
        manifest[key] = record["schema"][key]
    data = bridge.canonical(record)
    (case.out / live._PRIVATE).write_bytes(data)
    manifest["sha256"][live._PRIVATE] = sha256(data).hexdigest()
    (case.out / live._MANIFEST).write_bytes(bridge.canonical(manifest))
    final = live._final_state(intent, record, screen, public, billing, manifest)
    transition = bridge.canonical(live._transition(intent, final))
    (case.root / "transition-1.json").write_bytes(transition)
    (case.root / "transition-1.committed").write_bytes(live._acknowledgment(transition, final["receipt_sha256"]))
    return live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)


def test_rehashed_pass_cannot_hide_invalid_utc_samples(case):
    trace = sealed(case, passed=True).private
    observed = datetime.fromisoformat(trace["provider_deadline"]["observed_utc"])
    expires = datetime.fromisoformat(trace["provider_deadline"]["provider_deadline_utc"])
    tick = timedelta(microseconds=1)
    for changes in (
        {}, dict(preflight_utc=case.fake.start - tick),
        dict(open_checked_utc=observed + tick), dict(dispatch_checked_utc=observed - tick),
        dict(dispatch_checked_utc=observed + tick),
        dict(submit_checked_utc=observed - tick), dict(submit_checked_utc=expires - timedelta(seconds=55)),
        dict(t_recv_utc=observed - tick),
        dict(t_recv_utc=expires - timedelta(seconds=6) + tick, t_close_end_utc=expires),
        dict(t_close_start_utc=datetime.fromisoformat(trace["t_recv_utc"]) - tick),
        dict(t_close_start_utc=datetime.fromisoformat(trace["t_close_end_utc"]) + tick),
        dict(t_close_end_utc=datetime.fromisoformat(trace["t_recv_utc"]) - tick),
        dict(t_close_end_utc=expires + tick),
    ):
        record = dict(trace, **{key: value.isoformat() for key, value in changes.items()})
        if changes:
            with pytest.raises(ValueError):
                _replay_rehashed_trace(case, record)
        else:
            assert _replay_rehashed_trace(case, record)["passed"]


@pytest.mark.parametrize("stage,delay,lifetime,passed", [
    ("open", 6., 3600., True), ("open", 12., 3600., False), ("open", 4., 3., False),
    ("send", .5, 3600., True), ("send", .5, 25.49, False), ("send", 4., 3600., False),
    ("send", 53., 3600., False),
    pytest.param("open", None, 3600., False, id="opening-watchdog-unavailable"),
    pytest.param("send", None, 3600., False, id="submission-watchdog-unavailable"),
])
def test_watchdog_sample_is_the_invocation_boundary(case, monkeypatch, stage, delay, lifetime, passed):
    from causalchamber.lab import chamber

    fake = case.fake
    fake.wall = 44.5
    fake.stop_refund = 14  # The six-second opening delay leaves 14.26 seconds at stop.
    fake.start += timedelta(hours=1)
    fake.session.expires_on = (fake.start + timedelta(seconds=90)).timestamp()
    expires = (fake.start + timedelta(seconds=lifetime)).isoformat()
    case.path.write_bytes(bridge.canonical(signed(**dict(case.grant, expires_utc=expires))))
    fake._opened = fake._submitted = False
    open_mock, submit_mock = fake.open_session, fake.submit_batch
    fake._lab = SimpleNamespace(_API=SimpleNamespace(make_request=None),
                                new_session=lambda *args, verbose: open_mock(*args))
    batch = FakeBatch()

    def submit():
        csv = submit_mock(batch).to_csv(index=False)
        mime = "--B1\r\nContent-Type: text/csv\r\n\r\n" + csv + "\r\n--B1--\r\n"
        return chamber._parse_multipart_response(mime, "multipart/mixed; boundary=B1")[0]

    batch.submit = submit
    fake.session.new_batch = lambda: batch
    clock = fake.clock
    trigger = "_opened" if stage == "open" else "_submitted"

    def delayed():
        nonlocal delay
        if getattr(fake, trigger):
            fake.now += delay
            delay = 0.
        return clock()

    if delay is None:
        set_timer = signal.setitimer

        def fail_once(timer, limit):
            if limit and getattr(fake, trigger):
                monkeypatch.setattr(signal, "setitimer", set_timer)
                raise OSError("watchdog unavailable")
            return set_timer(timer, limit)

        monkeypatch.setattr(signal, "setitimer", fail_once)
    else:
        fake.clock = delayed
    for name in ("call", "open_session", "submit_batch"):
        setattr(fake, name, getattr(ADAPTER_CLASS, name).__get__(fake))
    public = case.run()
    trace = read(case.out / "b1_private.json")
    assert public == live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    assert public["passed"] is trace["sdk_submitted"] is passed
    assert fake.calls.count("submit") == int(passed)
    assert fake.calls.count("open") == fake.calls.count("stop") == int(stage == "send" or passed)
    if stage == "open":
        assert trace["opening_invoked"] is passed
        assert trace["t_open_invoke"] == (None if delay is None else trace["t0"])
        assert trace["actual_preopen_s"] == trace["t0"] - fake.START_CLOCK
        assert trace["timing"]["preopen_s"] == max(5., trace["actual_preopen_s"])
        if not passed:
            assert public["opening_refused"] and not public["opening_uncertain"]
            assert trace["breach"] == "before_open" and fake.wallet == 458
    elif passed:
        assert trace["t_send"] == trace["t_submit_invoke"] == trace["t_dispatch_logged"] + .5
        request, = trace["timing"]["requests"]
        assert request["release_to_dispatch_s"] == request["host_s"] == .5
        assert request["wall_s"] == pytest.approx(fake.wall)
    else:
        assert trace["t_dispatch_logged"] is not None and trace["t_send"] is None
        assert trace["breach"] == "dispatch" and public["received"] == 0


@pytest.mark.parametrize("left", [45., 55., 55.2])
def test_one_sdk_open_captures_discarded_expiry(case, left):
    fake = case.fake
    fake.wall = 44.5
    fake.refund = 10  # 10.7 s left at receipt in the tightest passing case.
    expiry = (fake.start + timedelta(seconds=fake.boot + left)).timestamp()
    opening = dict(expires_on=expiry, started_on=fake.start.timestamp(), duration_seconds=90)
    calls = []

    def request(method, path, body):
        calls.append((method, path, body))
        row = dict(**opening, session_id=SID, chamber_model=DEVICE["model"],
                   config_version=DEVICE["config_version"], codebase_version=DEVICE["codebase_version"],
                   notes=CANARY)
        return SimpleNamespace(json=lambda: {"session": row})

    def stop(identity, *, verbose):
        assert identity == SID and not verbose
        fake.stop()
        return dict(**opening, session_id=identity, refund=10, unused_seconds=10.5, message=CANARY)

    stub = SimpleNamespace(_API=SimpleNamespace(make_request=request), stop_session=stop)
    stub.new_session = lambda *args, **kw: Lab.new_session(stub, *args, **kw)
    adapter = object.__new__(ADAPTER_CLASS)
    adapter._lab, adapter._opened = stub, False
    adapter.clock, adapter.deadline_ts, adapter.cleanup_ts = fake.clock, 184., 190.
    fake.session = adapter.open_session(live.CHAMBER_ID, live.CONFIG, 90)
    assert isinstance(fake.session._session, Session) and fake.session.expires_on == expiry
    assert stub._API.make_request is request
    trace = sealed(case, passed=left == 55.2).private
    assert calls == [("POST", "sessions", dict(chamber_id=live.CHAMBER_ID, chamber_config="standard",
                                              duration_seconds=90))]
    assert fake.calls.count("stop") == 1 and fake.calls.count("submit") == int(left == 55.2)
    assert trace["opening_timing"] == opening
    assert trace["opening_identity"] == dict(session_id=SID, chamber_model=DEVICE["model"],
                                             config_version=DEVICE["config_version"],
                                             codebase_version=DEVICE["codebase_version"])
    assert trace["stop_response"] == dict(**opening, session_id=SID, refund=10, unused_seconds=10.5)
    evidence = trace["provider_deadline"]
    assert evidence["source"] == "opening.expires_on" and evidence["raw_value"] == expiry
    assert evidence["provider_deadline_utc"] == datetime.fromtimestamp(expiry, UTC).isoformat()
    assert evidence["monotonic_cutoff"] - trace["t_open"] == pytest.approx(left)


@pytest.mark.parametrize("key,value", [
    ("chamber_id", "wrong"), ("chamber_config", "wrong"), ("session_id", "other"),
    ("chamber_model", "other"), ("config_version", "1.2"), ("codebase_version", "other"),
    ("chamber_id", False), ("chamber_config", None), ("chamber_model", {}), ("config_version", True),
    ("duration_seconds", 90.), ("duration_seconds", True), ("duration_seconds", None),
    ("duration_seconds", 45), ("started_on", 0), ("started_on", float("nan")),
    ("expires_on", -1), ("expires_on", float("inf")), ("started_on", 10**10),
])
def test_opening_conflict_is_retained_and_blocks_dispatch(case, key, value):
    fake = case.fake
    row = dict(session_id=SID, chamber_id=live.CHAMBER_ID, chamber_config=live.CONFIG,
               started_on=fake.start.timestamp(), expires_on=fake.session.expires_on, duration_seconds=90)
    row[key] = value
    # The SDK handle looks valid even where the original response disagrees.
    api = SimpleNamespace(make_request=lambda *a: SimpleNamespace(json=lambda: {"session": row}))

    def open_sdk(*args, **kwargs):
        api.make_request("POST", "sessions")
        return fake.session

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._lab = SimpleNamespace(_API=api, new_session=open_sdk)
    adapter._opened, adapter.clock, adapter.deadline_ts = False, fake.clock, 184.
    fake.session = adapter.open_session(live.CHAMBER_ID, live.CONFIG, 90)
    trace = sealed(case, matched=False).private
    retained = {**trace["opening_identity"], **trace["opening_timing"]}
    assert key in retained and retained[key] == (value if type(value) is str or bridge.finite(value) else None)
    timing = key in ("started_on", "duration_seconds", "expires_on")
    assert trace["breach"] == ("admission" if timing else "session_identity")
    assert "submit" not in fake.calls and trace["opening_uncertain"]
    if timing:
        assert trace["provider_deadline"]["sources"]["expires_on"] == fake.session._session.expires_on
    assert fake.calls.count("stop") == 1


def test_start_plus_duration_can_be_the_earliest_opening_deadline(case):
    fake = case.fake
    timing = dict(started_on=fake.start.timestamp() - 20, duration_seconds=90, expires_on=fake.session.expires_on)
    fake.session = live._LiveSession(SimpleNamespace(call=lambda op, **kw: op()), fake.session, timing,
                                     dict(config_version=1.1))
    trace = sealed(case, matched=False).private
    assert trace["provider_deadline"]["monotonic_cutoff"] == pytest.approx(fake.START_CLOCK + 70.)
    assert "submit" not in fake.calls and fake.calls.count("stop") == 1


def test_open_hook_restored_on_sdk_failure():
    def fail(*args):
        raise TimeoutError(CANARY)

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._opened, adapter.clock, adapter.deadline_ts = False, lambda: 100., 184.
    stub = adapter._lab = SimpleNamespace(_API=SimpleNamespace(make_request=fail))
    stub.new_session = lambda *args, **kw: Session(stub, *args, **kw)
    with pytest.raises(live._ProviderFailure):
        adapter.open_session(live.CHAMBER_ID, live.CONFIG, 90)
    assert stub._API.make_request is fail


def test_no_authoritative_deadline_still_closes_and_seals(case):
    del case.fake.session.expires_on
    trace = sealed(case).private
    assert trace["breach"] == "admission" and trace["provider_deadline"] is None
    assert "submit" not in case.fake.calls and case.fake.calls.count("stop") == 1


def test_booked_duration_cannot_supply_missing_provider_deadline(case, sdk_http):
    fake = case.fake
    del sdk_http.opening["duration_seconds"], sdk_http.opening["expires_on"]
    sdk_http.opening["started_on"] = fake.start.timestamp()
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "stop"]
    assert record["provider_deadline"] is None and record["breach"] == "admission"
    session = live._LiveSession(fake, SimpleNamespace(), record["opening_timing"])
    with pytest.raises(ValueError, match="missing authoritative provider deadline"):
        live._provider_deadline(session, fake, record["t_open"])


@pytest.mark.parametrize("phase,shift,seconds,breach", [
    ("submit", 9., 6., None), ("submit", 10., 6., "dispatch"),
    ("receive", 16., 4.25, "receive_deadline"), ("close", 16., 4.25, None),
    ("close", 20., .25, "cleanup_deadline"), ("close", 21., 1., "cleanup_deadline"),
])
def test_booked_cap_tightens_admission_and_cleanup_without_duration_echo(
        case, sdk_http, sdk_timer, monkeypatch, phase, shift, seconds, breach):
    fake, close, utc = case.fake, live._close, case.fake.utc_now
    fake.boot, fake.close, fake.refund = 25.25, .75, 0
    sdk_http.stopping.update(refund=0, unused_seconds=0.)
    start = fake.start.timestamp()
    del sdk_http.opening["duration_seconds"]
    sdk_http.opening.update(started_on=start, expires_on=start + 160.)

    def adjusted():
        shifted = (phase == "submit" and fake._submitted) or (phase == "receive" and "batch" in sdk_http.calls)
        return utc() + timedelta(seconds=shift if shifted else 0.)

    def release(*args):
        if phase == "close":
            fake.start += timedelta(seconds=shift)
        close(*args)

    fake.utc_now = adjusted
    monkeypatch.setattr(live, "_close", release)
    public, record = checked_sdk(case)
    assert sdk_http.calls == (["open", "stop"] if breach == "dispatch" else ["open", "batch", "stop"])
    assert public["passed"] is (breach is None) and record["breach"] == breach
    assert record["provider_deadline"]["source"] == "opening.started_on+booked_duration"
    assert record["provider_deadline"]["raw_value"] == start + 90.
    assert record["cleanup_ts"] == live._session_cutoffs(record)[0]
    assert sdk_timer.cleanup == [seconds]
    if phase == "submit" and breach is None:
        # Dropping the later provider expiry leaves the chosen cutoff unchanged.
        # Replay must still require an independent provider source.
        events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
        evidence = dict(record["provider_deadline"], sources={"opening.started_on+booked_duration": start + 90.})
        forged = dict(record, opening_timing=dict(started_on=start), provider_deadline=evidence)
        with pytest.raises(ValueError, match="missing authoritative provider deadline"):
            live._verify_trace(forged, events, case.grant, events[1]["instructions"], passed=True)


def test_start_first_seen_at_stop_limits_release_without_duration_echo(case, sdk_http):
    fake, utc = case.fake, case.fake.utc_now
    fake.refund = 0
    del sdk_http.opening["duration_seconds"]
    sdk_http.opening["expires_on"] = fake.start.timestamp() + 160.
    sdk_http.stopping.update(started_on=fake.start.timestamp(), refund=0, unused_seconds=0.)
    fake.utc_now = lambda: utc() + timedelta(seconds=19 if "stop" in fake.calls else 0)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and record["breach"] is None
    assert not public["reconciled"] and not public["passed"]
    assert read(case.out / live._BILLING)["transactions"] == [CHARGE]


def test_opening_and_sdk_expiry_use_earliest_bound(case):
    fake = case.fake
    fake.session.expires_on = (fake.start + timedelta(seconds=fake.boot + 45.)).timestamp()
    fake.session = live._LiveSession(SimpleNamespace(call=lambda op, **kw: op()), fake.session,
                                     dict(expires_on=(fake.start + timedelta(seconds=90.)).timestamp()))
    trace = sealed(case).private
    assert trace["provider_deadline"]["source"] == "expires_on"
    assert trace["cleanup_ts"] - trace["t_open"] == pytest.approx(45.)
    assert "submit" not in fake.calls and fake.calls.count("stop") == 1


@pytest.mark.parametrize("left,right", [(99., 100.), (70., 71.), (99., 101.), (float("nan"), 100.)])
def test_login_continuity_before_intent(case, live_override, monkeypatch, left, right):
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=iter((left, right)).__next__))
    if (left, right) != (99., 100.):
        with pytest.raises(ValueError):
            live.execute_b1_live(case.path, campaign_dir=case.root)
        assert "open" not in case.fake.calls and not (live_override / "transition-0.json").exists()
        return
    assert live.execute_b1_live(case.path, campaign_dir=case.root)["passed"]
    trace = read(case.out / "b1_private.json")
    assert trace["t_start"] == trace["login_start"] == left
    assert trace["login_end"] == trace["first_adapter_clock"] == right


def test_watchdog_refuses_blocked_signal_and_detects_late_returns(monkeypatch):
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = 110.
    adapter.clock = iter([100., 111., 100.]).__next__
    monkeypatch.setattr(signal, "pthread_sigmask", lambda *args: {signal.SIGALRM})
    with pytest.raises(RuntimeError, match="unblocked"):
        adapter.call(lambda: pytest.fail("operation ran with SIGALRM blocked"))
    monkeypatch.setattr(signal, "pthread_sigmask", lambda *args: set())
    with pytest.raises(live._ProviderFailure) as error:
        adapter.call(lambda: 7)
    assert error.value.fields["error_class"] == "TimeoutError"
    assert adapter.call(lambda: 7, retain_late=True) == 7
    # The return fits the original five-second window but misses the tightened timer.
    adapter.deadline_ts = 106.
    adapter.clock = iter([100.] * 5 + [104.9995]).__next__
    with pytest.raises(live._ProviderFailure) as error:
        adapter.call(lambda: 7, before_invoke=lambda started: (lambda: None, 5.))
    assert error.value.fields["error_class"] == "TimeoutError"


@pytest.mark.parametrize("verified", [False, True])
def test_start_evidence_binds_inspection_and_grant(case, verified):
    case.fake.info["positions_verified"] = verified
    public = case.run()
    assert public == live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    assert public["passed"] is verified and public["opening_refused"] is not verified
    trace = read(case.out / "b1_private.json")
    assert trace["opening_invoked"] is verified
    assert read(case.root / "transition-1.json")["state"]["charge"] == (90 if verified else 0)
    assert trace["start_positions_evidence"] == dict(
        grant_confirmed=True, grant_evidence_sha256=bridge.digest(START_EVIDENCE),
        inspection_positions_verified=verified, effective_positions_verified=verified)
    assert trace["timing"]["positions_verified"] is verified
    assert all(case.fake.calls.count(op) == int(verified) for op in ("open", "submit", "stop"))


@pytest.mark.parametrize("phase", ["receive", "close_start", "close_end", "capture_start", "convert", "replay"])
def test_interruption_after_return_is_verifiable_even_after_restoring_code(case, phase, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt(CANARY)

    with monkeypatch.context() as patch:
        if phase in ("convert", "replay"):
            patch.setattr(live, "_" + phase, interrupt)
        else:
            sample = live._sample

            def fail_clock(adapter, record, name, **kwargs):
                with monkeypatch.context() as clocks:
                    if name == phase:
                        clocks.setattr(adapter, "clock", interrupt)
                    return sample(adapter, record, name, **kwargs)

            patch.setattr(live, "_sample", fail_clock)
        result = sealed(case)
    trace = result.private
    assert result.screen["stopped"] and result.screen["loss_interval"] == [0., 1.]
    assert trace["response_received"] and trace["deferred_interrupt"]
    assert trace["local_errors"]["capture" if phase == "convert" else phase]["error_class"] == "KeyboardInterrupt"
    assert len(trace["rows"]) == (0 if phase == "convert" else 228)
    assert trace["capture_interrupted"] is (phase == "convert")
    assert trace["replay_interrupted"] is (phase == "replay")
    assert case.fake.calls.count("stop") == 1
    assert case.fake.calls.count("account") == case.fake.calls.count("history") == 2
    assert (case.out / "raw_sdk_response.csv").read_bytes() == case.fake.response.to_csv(index=False).encode()
    public = live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    assert not public["passed"] and public["frozen"] and public["received"] == 1


@pytest.mark.parametrize("stage", ["postflight", "seal", "b1_private.json", "transition-1.json"])
def test_sigint_at_finalization_handoff(case, monkeypatch, stage):
    early = stage in ("postflight", "seal")
    target = "_" + stage if early else "_write_at"
    original = getattr(live, target)

    def interrupt(*args, **kwargs):
        if early or args[1] == stage:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        return original(*args, **kwargs)

    monkeypatch.setattr(live, target, interrupt)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        if early:
            result = sealed(case)
            assert result.private["deferred_interrupt"] and result.screen["loss_interval"] == [0., 1.]
            assert result.private["local_errors"]["sigint"]["error_class"] == "KeyboardInterrupt"
        else:
            with pytest.raises(KeyboardInterrupt):
                case.run()
            assert not read(case.out / "b1_private.json")["deferred_interrupt"]
            assert live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)["passed"]
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)
    assert case.fake.calls.count("stop") == 1


@pytest.mark.parametrize("failure", ["anchor", "override"])
def test_final_write_failure_never_verifies_one_root_alone(case, live_override, monkeypatch, failure):
    finish = live.B1AuthorityJournal.finish
    attempted = []

    def fail(journal, *args):
        attempted.append(journal.root)
        if journal.root == (live_override if failure == "anchor" else case.root):
            raise OSError("final write")
        finish(journal, *args)

    monkeypatch.setattr(live.B1AuthorityJournal, "finish", fail)
    with pytest.raises(OSError, match="final write"):
        live.execute_b1_live(case.path, campaign_dir=case.root)
    assert attempted == ([live_override] if failure == "anchor" else [live_override, case.root])
    assert not (case.root / "transition-1.json").exists()
    with pytest.raises(ValueError, match="transitions"):
        live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    with pytest.raises(PermissionError, match=CONSUMED):
        live.execute_b1_live(case.path, campaign_dir=case.root.parent / "other")


@pytest.mark.parametrize("layout", ["single", "dual-anchor", "dual-campaign"])
@pytest.mark.parametrize("point", ["file", "directory"])
def test_marker_sync_failure_withdraws_acknowledgments(case, live_override, monkeypatch, layout, point):
    if layout == "single":
        monkeypatch.setattr(live, "DEFAULT_CAMPAIGN_DIR", case.root)
    roots = [case.root] if layout == "single" else [live_override, case.root]
    destination = live_override if layout == "dual-anchor" else case.root
    marker = destination / "transition-1.committed"
    target = marker if point == "file" else destination
    sync = os.fsync
    snapshots = {}

    def fail_sync(fd):
        if not snapshots and marker.exists() and os.path.samestat(target.stat(), os.fstat(fd)):
            for root in roots:
                for name in TRANSITIONS[:2]:
                    path = root / name
                    if path.exists():
                        snapshots[path] = path.read_bytes()
            raise OSError("marker sync failed")
        if snapshots and os.path.samestat(destination.stat(), os.fstat(fd)):
            raise OSError("secondary cleanup sync failed")
        sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError, match="marker sync failed"):
            live.execute_b1_live(case.path, campaign_dir=case.root)
    assert destination / "transition-1.json" in snapshots
    for path, data in snapshots.items():
        assert path.read_bytes() == data
    for root in roots:
        assert read(root / "transition-0.json")["state"]["gross_reserved"] == 90
        assert not (root / "transition-1.committed").exists()
    with pytest.raises(ValueError, match="transitions"):
        live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    calls = case.fake.calls.copy()
    with pytest.raises(PermissionError, match=CONSUMED):
        live.execute_b1_live(case.path, campaign_dir=case.root)
    assert case.fake.calls == calls and calls.count("open") == calls.count("stop") == 1


def test_override_binds_both_journals_and_exact_directory(case, live_override):
    with pytest.raises(ValueError, match="unapproved B1 campaign"):
        live.execute_b1_live(case.path, campaign_dir=case.root.parent / "elsewhere")
    assert not case.fake.calls
    assert live.execute_b1_live(case.path, campaign_dir=case.root)["passed"]
    state = read(case.root / "transition-0.json")["state"]
    assert state["authority_root"] == str(live_override) and state["campaign_root"] == str(case.root)
    assert state["approved_transport_commit"] == case.grant["approved_transport_commit"]
    for name in TRANSITIONS:
        path = live_override / name
        saved = path.read_bytes()
        path.write_bytes(saved + b" ")
        with pytest.raises(ValueError):
            live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
        path.write_bytes(saved)
    (live_override / "transition-1.json").rename(live_override / "incomplete")
    with pytest.raises(ValueError, match="transitions"):
        live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)


@pytest.mark.parametrize("conflict", [
    {}, {"refund": 7}, {"refund": 15.}, {"session_id": "other"}, {"chamber_id": "other"},
    {"chamber_config": "other"}, {"unused_seconds": -1}, {"unused_seconds": 16.},
    {"unused_seconds": float("nan")}, {"unused_seconds": True},
    {"duration_seconds": 10}, {"duration_seconds": 90.}, {"duration_seconds": True},
    {"started_on": 100., "expires_on": 99.}, {"started_on": 100., "expires_on": 100.},
])
def test_stop_projection_and_ledger_contradictions(conflict):
    raw = dict(session_id=SID, chamber_id=live.CHAMBER_ID, chamber_config=live.CONFIG, refund=15,
               duration_seconds=90, unused_seconds=15.999, notes=CANARY, email=CANARY)
    stop = live._project_stop_response({**raw, **conflict})
    assert CANARY not in str(stop)
    audit = live.reconcile_b1_transactions([PRIOR], [CREDIT, CHARGE, PRIOR], wallet_after=383,
                                           session_id=SID, stop_response=stop)
    assert audit["matched"] is (not conflict)


@pytest.mark.parametrize("unused", [90., 90.5])
def test_stop_bounds_unused_time_before_rounding(unused):
    rows = [dict(CREDIT, amount=90, balance_after=458), CHARGE, PRIOR]
    audit = live.reconcile_b1_transactions([PRIOR], rows, wallet_after=458, session_id=SID,
                                           stop_response=dict(refund=90, unused_seconds=unused))
    assert audit["matched"] is (unused == 90.)


@pytest.mark.parametrize("fresh,wallet,active,matched", [
    ([], 458, False, True), ([], 458, True, False), ([], 420, False, False),
    ([], 368, False, False), ([], 383, False, False),
    ([CHARGE], 368, True, True), ([CHARGE], 383, False, False),
    ([CREDIT], 383, False, False), ([CREDIT, CHARGE], 383, False, True),
])
def test_recovery_wallet_requires_matching_transaction_prefix(fresh, wallet, active, matched):
    observation = dict(observed_at=100., errors={}, wallet_credits=wallet, active_experiment_count=0,
                       active_sessions=[dict(session_id=SID, chamber_id=live.CHAMBER_ID)] if active else [],
                       fresh_transactions=fresh, stopped_session_id=None)
    audit = live.reconcile_b1_transactions([PRIOR], [CREDIT, CHARGE, PRIOR], wallet_after=383,
                                           opening_uncertain=True, recovery_observation=observation)
    assert audit["matched"] is matched and audit["opening_uncertain"] is (not matched)


def test_changed_recovery_charge_id_stays_uncertain(case):
    fake = case.fake
    fake.open_error, fake.opened_despite_error = TimeoutError(CANARY), True

    def change(rows):
        if fake.calls.count("history") == 2:
            rows[0]["transaction_id"] = "discovery"
        return rows

    fake.change_history = change
    result = sealed(case, matched=False)
    observation = result.private["recovery_observation"]
    assert observation["stopped_session_id"] == SID and observation["wallet_credits"] == 368
    assert observation["fresh_transactions"] == [dict(CHARGE, transaction_id="discovery")]
    assert result.state["opening_uncertain"] and result.billing["transactions"][-1] == CHARGE


@pytest.mark.parametrize("index", [pd.RangeIndex(228, name="counter"), pd.RangeIndex(1, 229),
                                    pd.Index(np.arange(228)), pd.Index(np.arange(1000, 1228))])
def test_nondefault_index_kept_in_quarantine(frame, index):
    frame.index = index
    response = live.seal_and_convert_b1_response(frame)
    assert response["raw_filename"] == "raw_sdk_response_quarantine.json"
    payload = json.loads(response["raw_bytes"])
    assert payload["schema"]["has_default_range_index"] is False
    assert payload["schema"]["index_name"] == index.name
    assert [v["value"] for v in payload["index_values"]] == list(index)
    assert payload["raw_csv_with_index_utf8"] == frame.to_csv(index=True)
    live._verify_quarantine(response["raw_bytes"], dict(response, response_received=True))


def test_quarantine_keeps_wide_and_mixed_precision(frame):
    frame["pol_2"] = frame["pol_2"].astype(np.longdouble)
    reading = np.nextafter(np.longdouble("0.0001"), np.longdouble(1))
    frame.at[0, "pol_2"] = reading
    frame["current_supply"] = frame["current_supply"].astype(object)
    for i, dtype in enumerate((np.float16, np.float32, float)):
        frame.at[i, "current_supply"] = dtype(.1)
    response = live.seal_and_convert_b1_response((frame, []))
    payload = json.loads(response["raw_bytes"])
    assert str(reading) in payload["raw_csv_utf8"]
    values = [row[frame.columns.get_loc("current_supply")] for row in payload["typed_rows"][:3]]
    assert [v["value"] for v in values] == [float(np.float16(.1)), float(np.float32(.1)), .1]
    assert len({v["__custody_type__"] for v in values}) == 3
    if np.dtype(np.longdouble).itemsize > 8:
        assert str(reading) == payload["typed_rows"][0][frame.columns.get_loc("pol_2")]["value"]
        assert payload["schema"]["unsupported_dtypes"] == [str(frame["pol_2"].dtype)]


@pytest.mark.parametrize("dtype", ["float64", "object"])
def test_csv_decimal_overrun_cannot_round_back_to_tolerance(frame, dtype):
    frame["pol_2"] = frame["pol_2"].astype(dtype)
    frame.at[0, "pol_2"] = .0001
    payload = live.seal_and_convert_b1_response(frame)
    live._verify_numeric_csv(payload["raw_bytes"], payload)
    changed = payload["raw_bytes"].replace(b",0.0001,", b",0.00010000000000000000001,", 1)
    with pytest.raises(ValueError, match="disagree"):
        live._verify_numeric_csv(changed, payload)


def test_sigint_during_return_is_deferred_until_sealing(case, monkeypatch):
    submit = case.fake.submit_batch
    previous = signal.getsignal(signal.SIGINT)

    def cancel_on_return(batch):
        result = submit(batch)
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        return result

    monkeypatch.setattr(case.fake, "submit_batch", cancel_on_return)
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        trace = sealed(case).private
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)
    assert trace["deferred_interrupt"] and trace["response_received"]
    assert len(trace["rows"]) == 228 and case.fake.calls.count("stop") == 1
    assert trace["local_errors"]["sigint"]["error_class"] == "KeyboardInterrupt"


def test_csv_interruption_keeps_typed_measurements_and_billing(case, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt(CANARY)

    monkeypatch.setattr(pd.DataFrame, "to_csv", interrupt)
    result = sealed(case)
    trace = result.private
    assert trace["capture_interrupted"] and trace["deferred_interrupt"] and trace["response_received"]
    assert trace["schema"]["csv_interrupted"] and trace["schema"]["quarantined"]
    raw = read(case.out / "raw_sdk_response_quarantine.json")
    assert len(raw["typed_rows"]) == 228 and len(raw["typed_rows"][0]) == 100
    assert result.screen["received"] == 1 and result.billing["net_debit"] == 75
    assert case.fake.calls.count("stop") == 1


@pytest.mark.parametrize("reply,expected", [
    (dict(session_id=SID, refund=7, unused_seconds=7.2, note=CANARY),
     dict(session_id=SID, refund=7, unused_seconds=7.2)),
    (dict(session_id=SID, refund=15, unused_seconds=10**350),
     dict(session_id=SID, refund=15, unused_seconds=None)),
    (10**350, dict(session_id=None, started_on=None)),
    ([], dict(session_id=None, started_on=None)),
])
def test_late_stop_keeps_contradictory_refund(case, reply, expected):
    fake = case.fake
    adapter = object.__new__(ADAPTER_CLASS)
    # Initial arm, UTC bracket, countdown inspection, then the late return.
    adapter.clock = iter([100., 100., 100., 100., 107.]).__next__
    adapter.cleanup_ts = 106.

    def stop():
        fake.stop()
        return reply

    fake.session.stop = stop
    fake.session = live._LiveSession(adapter, fake.session)
    result = sealed(case, matched=False)
    assert result.private["stop_response"] == expected
    assert result.private["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert fake.calls.count("stop") == 1


@pytest.fixture
def sdk_http(case, monkeypatch):
    """Exercise SDK 1.0.0 and Requests down to the adapter with local replies only."""
    from causalchamber.lab import api, chamber
    import requests

    fake = case.fake
    # Leave room for UTC tightening after dispatch. Automatic settlement
    # without a stop retains the independent 15-credit history fixture.
    fake.wall, fake.stop_refund = 44.5, 10
    # Begin the SDK fixture on a whole second. Adding a decimal delay to
    # an arbitrary Unix float can otherwise create an unintended partial tick.
    fake.start = fake.start.replace(microsecond=0) + timedelta(hours=1)
    fake._opened = fake._submitted = fake._cleanup_attempted = False
    book_session = fake.open_session
    origin = "https://offline.invalid/"
    client = SimpleNamespace(_endpoint=origin, _stats_timing={}, _api_user="", _api_password="")
    make_request = client.make_request = api.API.make_request.__get__(client)
    stub = fake._lab = SimpleNamespace(_API=client)
    for method in ("new_session", "stop_session"):
        setattr(stub, method, getattr(Lab, method).__get__(stub))
    for method in ("call", "open_session", "submit_batch", "stop_session"):
        setattr(fake, method, getattr(ADAPTER_CLASS, method).__get__(fake))
    trace = SimpleNamespace(
        calls=[], opened=[], submitted=[], redirect={}, parts=[fake.response.to_csv(index=False)],
        content_type="multipart/mixed; boundary=B1", multipart_end="--B1--\r\n",
        opening=dict(session_id=SID, chamber_id=live.CHAMBER_ID, chamber_config=live.CONFIG,
                     chamber_model=live.CHAMBER_MODEL, config_version=live.CONFIG_VERSION,
                     codebase_version=live.CODEBASE_VERSION, duration_seconds=90,
                     expires_on=fake.utc_now().timestamp() + 90, notes=CANARY),
        stopping=dict(session_id=SID, refund=fake.stop_refund, unused_seconds=fake.stop_refund + .5))
    paths = {"sessions": "open", f"sessions/{SID}/instructions": "batch", f"sessions/{SID}/stop": "stop"}
    sessions, redirect_flags, retry_limits = [], [], []
    send = requests.Session.send

    def observe(session, request, **kwargs):
        sessions.append(session)
        redirect_flags.append(kwargs.get("allow_redirects", True))
        retry_limits.extend(session.adapters[prefix].max_retries.total for prefix in ("http://", "https://"))
        return send(session, request, **kwargs)

    def reply(adapter, request, **kwargs):
        assert request.method == "POST" and request.url.startswith(origin)
        op = paths[request.url.removeprefix(origin).partition("?")[0]]
        trace.calls.append(op)
        response = requests.Response()
        response.request, response.url, response.status_code = request, request.url, 200
        response._content, response._content_consumed = b"", True
        if op in trace.redirect and trace.calls.count(op) == 1:
            response.status_code = trace.redirect[op]
            if response.status_code in (307, 308):
                response.headers["Location"] = request.url + "?next=" + CANARY
            return response
        if op == "open":
            trace.opened.append(fake.clock())
            body = json.loads(request.body)
            assert body == dict(chamber_id=live.CHAMBER_ID, chamber_config=live.CONFIG, duration_seconds=90)
            book_session(body["chamber_id"], body["chamber_config"], body["duration_seconds"])
            row = trace.opening
        elif op == "batch":
            trace.submitted.append(fake.clock())
            assert bridge.digest(json.loads(request.body)["instructions"]) == live.B1_SINGLE_WIRE_SHA256
            fake.now += fake.wall
            mime = "".join("--B1\r\nContent-Type: text/csv\r\n\r\n" + part + "\r\n" for part in trace.parts)
            response.headers["Content-Type"] = trace.content_type
            response._content = (mime + trace.multipart_end).encode()
            return response
        else:
            fake.stop()
            row = trace.stopping
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps({"session": row}).encode()
        return response

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("NETRC", os.devnull)
    monkeypatch.setattr(requests.Session, "send", observe)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    reader = chamber.pd
    yield trace
    assert client.make_request is make_request and api.requests is requests and chamber.pd is reader
    assert len(set(sessions)) == len(sessions) == len(trace.calls)
    assert all(session.max_redirects == 0 for session in sessions)
    assert not any(redirect_flags) and all(limit == 0 for limit in retry_limits)


def checked_sdk(case):
    public = case.run()
    assert public == live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    assert public["frozen"] and public["gross_reserved"] == 90 and public["retries"] == 0
    assert all(CANARY.encode() not in path.read_bytes() for path in case.out.iterdir())
    return public, read(case.out / "b1_private.json")


@pytest.mark.parametrize("first", ["refused", "alarm", "swallowed", "disarmed"])
def test_http_address_attempts_require_live_budget(monkeypatch, first):
    import urllib3

    connection, http = urllib3.util.connection, urllib3.connection.HTTPConnection
    connect, send, read = connection.create_connection, http.send, http.getresponse
    inherited = "send" not in vars(http)
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.clock, adapter.deadline_ts = lambda: 100., 102.
    opened, closed = [], []

    class Socket:
        def settimeout(self, timeout):
            assert 0 < timeout <= 2.

        def connect(self, address):
            opened.append(address)
            if first == "refused" and len(opened) == 1:
                raise ConnectionRefusedError
            if first == "alarm":
                _fire_sdk_alarm()
            if first == "swallowed":
                with pytest.raises(OSError):
                    _fire_sdk_alarm()
            if first == "disarmed":
                signal.setitimer(signal.ITIMER_REAL, 0.)

        def close(self):
            closed.append(self)

    def resolve(host, port, *args):
        assert host == "offline.invalid"
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, port)) for ip in ("192.0.2.1", "192.0.2.2")]

    sockets = SimpleNamespace(getaddrinfo=resolve, socket=lambda *args: Socket(),
                              AF_UNSPEC=socket.AF_UNSPEC, AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM)
    monkeypatch.setattr(connection, "socket", sockets)

    def attempt():
        return connection.create_connection(("offline.invalid", 443), timeout=5.)

    if first == "refused":
        assert type(adapter.call(attempt)) is Socket
        assert opened == [("192.0.2.1", 443), ("192.0.2.2", 443)]
    else:
        with pytest.raises(live._ProviderFailure) as error:
            adapter.call(attempt)
        assert error.value.fields["error_class"] == "TimeoutError"
        assert opened == [("192.0.2.1", 443)]
    assert len(closed) == 1
    assert connection.socket is sockets and connection.create_connection is connect
    assert http.send is send and http.getresponse is read and ("send" not in vars(http)) == inherited


@pytest.mark.parametrize("method", ["send", "getresponse", "read", "read1", "read_chunked", "_raw_read", "_fp_read"])
def test_http_guard_at_write_and_response_entry(monkeypatch, method):
    from concurrent.futures import ThreadPoolExecutor
    import urllib3

    http = urllib3.connection.HTTPConnection if method in ("send", "getresponse") else urllib3.response.HTTPResponse
    calls = []

    def operation(*args):
        calls.append(args)

    monkeypatch.setattr(http, method, operation)
    remaining = iter([.1, 0.])
    with live._sdk_http(send_budget=remaining.__next__), live._watchdog_scope() as alarm:
        getattr(http, method)("first")
        with pytest.raises(TimeoutError):
            getattr(http, method)("spent")
        assert alarm[0]
        with pytest.raises(TimeoutError):
            getattr(http, method)("latched")
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(getattr(http, method), "unrelated").result()
    assert calls == [("first",), ("unrelated",)] and getattr(http, method) is operation


@pytest.mark.parametrize("framing", ["plain", "chunked", "gzip"])
@pytest.mark.parametrize("alarm", ["none", "propagated", "swallowed"])
def test_http_stream_checks_watchdog_before_next_chunk(monkeypatch, alarm, framing):
    import gzip
    from io import BytesIO
    import random
    from causalchamber.lab import api
    import requests
    import urllib3

    reads = []
    data = b"x" * (requests.models.CONTENT_CHUNK_SIZE + 1)
    if framing == "gzip":
        # An incompressible first block takes multiple raw reads to decode.
        data = random.Random(100).randbytes(2 * requests.models.CONTENT_CHUNK_SIZE)
        wire = gzip.compress(data)
        headers = {"Content-Length": str(len(wire)), "Content-Encoding": "gzip"}
    elif framing == "chunked":
        # A single HTTP chunk spans two Requests reads in the same urllib3 generator.
        headers = {"Transfer-Encoding": "chunked"}
        wire = f"{len(data):x}\r\n".encode() + data + b"\r\n0\r\n\r\n"
    else:
        headers = {"Content-Length": str(len(data))}
        wire = data

    class Body(BytesIO):
        @property
        def fp(self):
            return self

        def read(self, size=-1):
            reads.append(live._watchdog_fired())
            chunk = super().read(size)
            if len(reads) == 1 and alarm != "none":
                try:
                    _fire_sdk_alarm()
                except OSError:
                    if alarm == "propagated":
                        raise
            return chunk

        _safe_read = read  # http.client.HTTPResponse interface for urllib3's chunked reader.

    def reply(adapter, request, **kwargs):
        raw = urllib3.response.HTTPResponse(body=Body(wire), headers=headers, status=200, preload_content=False)
        return adapter.build_response(request, raw)

    def consume():
        return api.requests.request("POST", "https://offline.invalid/body").content

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("NETRC", os.devnull)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 2.
    if alarm == "none":
        assert adapter.call(consume) == data
        assert len(reads) >= 2 and not any(reads)
    else:
        with pytest.raises(live._ProviderFailure) as error:
            adapter.call(consume)
        assert error.value.fields["error_class"] == "TimeoutError"
        assert reads == [False]


@pytest.mark.parametrize("instance_method", [False, True])
@pytest.mark.parametrize("interrupt_at", [None, 0, 1, 2])
def test_http_chunk_trailers_stop_after_swallowed_alarm(instance_method, interrupt_at):
    from io import BytesIO
    import urllib3

    reads = []

    class Lines(BytesIO):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if interrupt_at == 0 and name == "readline" and live._watchdog_active() and value is not original:
                _fire_sdk_alarm()  # Assignment succeeded before replace() could return.

        def readline(self, *args):
            reads.append(live._watchdog_fired())
            line = super().readline(*args)
            if len(reads) == interrupt_at:
                with pytest.raises(OSError):
                    _fire_sdk_alarm()
            return line

    body = BytesIO()
    lines = body.fp = Lines(b"0\r\nFinal: yes\r\n\r\n")
    if instance_method:
        lines.readline = lambda *args: Lines.readline(lines, *args)
    original = vars(lines).get("readline")
    raw = urllib3.response.HTTPResponse(body=body, status=200, preload_content=False,
                                        headers={"Transfer-Encoding": "chunked"})
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 2.

    def consume():
        return b"".join(raw.read_chunked())

    if interrupt_at is None:
        assert adapter.call(consume) == b""
    else:
        with pytest.raises(live._ProviderFailure) as error:
            adapter.call(consume)
        assert error.value.fields["error_class"] == "TimeoutError"
    assert reads == [False] * (3 if interrupt_at is None else interrupt_at)
    assert ("readline" in vars(lines)) is instance_method and vars(lines).get("readline") is original


@pytest.mark.parametrize("mode", ["clean", "csv", "csv_alarm", "stream", "late", "late_stream", "late_buffered"])
def test_http_guard_before_new_body_read(monkeypatch, mode):
    from causalchamber.lab import api
    import requests

    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 2.
    reader = live._SdkCsvReader()
    events = []
    data = b"--B1\r\nContent-Type: text/csv\r\n\r\nx\n45\n\r\n--B1--\r\n"

    class Body:
        def stream(self, *args, **kwargs):
            events.append("read")
            yield data

        def close(self):
            events.append("close")

    def reply(self, request, **kwargs):
        assert kwargs["stream"]
        response = requests.Response()
        response.status_code, response.raw, response.encoding = 200, Body(), "utf-8"
        response.headers["Content-Type"] = "multipart/mixed; boundary=B1"
        if mode == "late_buffered":
            response._content, response._content_consumed = data, True
        if mode.startswith("late"):
            with pytest.raises(OSError):
                _fire_sdk_alarm()
        return response

    def capture(response):
        assert response._content_consumed
        reader.capture_response(response)

    def request():
        return api.requests.request("POST", "https://offline.invalid/body", stream=mode.endswith("stream"))

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("NETRC", os.devnull)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    if mode == "csv_alarm":
        content = requests.Response.content.fget

        def interrupted(response):
            content(response)
            assert response._content_consumed
            _fire_sdk_alarm()

        monkeypatch.setattr(requests.Response, "content", property(interrupted))
        with pytest.raises(live._ProviderFailure) as error:
            adapter.call(request, retain_late=True, on_response=capture)
        assert error.value.fields["error_class"] == "TimeoutError" and events == ["read"]
        reader.finalize_custody()
        assert reader.parts[0]["raw_csv_utf8"] == "x\n45\n"
    elif mode in ("late", "late_stream"):
        with pytest.raises(live._ProviderFailure) as error:
            adapter.call(request, retain_late=True)
        assert error.value.fields["error_class"] == "TimeoutError" and events == ["close"]
    else:
        response = adapter.call(request, retain_late=True, on_response=capture if mode == "csv" else None)
        assert events == (["read"] if mode in ("clean", "csv") else [])
        if mode == "stream":
            assert not response._content_consumed
            response.close()
        else:
            assert response.content == data
        if mode == "csv":
            assert reader.parts[0]["raw_csv_utf8"] == "x\n45\n"
        if mode == "late_buffered":
            assert adapter._opening_watchdog_fired


@pytest.mark.parametrize("stage", ["open", "batch", "stop"])
@pytest.mark.parametrize("failure", ["latched", "disarmed", "deadline"])
def test_http_preparation_cannot_outlive_watchdog(case, sdk_http, sdk_timer, monkeypatch, stage, failure):
    import requests

    fake = case.fake
    merge = requests.Session.merge_environment_settings
    prefixes = {"open": [], "batch": ["open"], "stop": ["open", "batch"]}
    faults = []

    def delayed(session, *args, **kwargs):
        settings = merge(session, *args, **kwargs)
        if not faults and sdk_http.calls == prefixes[stage]:
            faults.append(stage)
            if failure == "latched":
                # Even an apparently healthy countdown cannot clear a
                # delivery swallowed by Requests during proxy preparation.
                with pytest.raises(TimeoutError):
                    signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
                assert sdk_timer.expiry > fake.now
            elif failure == "disarmed":
                signal.setitimer(signal.ITIMER_REAL, 0.)
            else:
                fake.now = fake.cleanup_ts if stage == "stop" else fake.deadline_ts
                sdk_timer.expiry = fake.now + 1.
        return settings

    monkeypatch.setattr(requests.Session, "merge_environment_settings", delayed)
    public, record = checked_sdk(case)
    assert not public["passed"] and faults == [stage]
    assert sdk_http.calls == (["open", "stop"] if stage == "batch" else prefixes[stage])
    assert record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert not live._watchdog_active()
    with pytest.raises(ValueError):
        _replay_rehashed_trace(case, dict(record, interruption=None))


@pytest.mark.parametrize("timeout,expected", [
    (None, .75), (5., .75), (.25, .25), ((.125, None), (.125, .75)), ((2., .25), (.75, .25)),
])
def test_http_send_caps_requests_timeouts(monkeypatch, timeout, expected):
    from causalchamber.lab import api
    import requests

    adapter = object.__new__(ADAPTER_CLASS)
    # Initial arm, adapter entry, streamed response handoff and SDK return.
    adapter.clock = iter([100., 105.25, 105.25, 105.25]).__next__
    adapter.deadline_ts = 106.
    captured = []

    def mock(adapter, request, **kwargs):
        captured.append((kwargs["timeout"], kwargs["stream"]))
        response = requests.Response()
        response.status_code = 200
        return response

    def action():
        return api.requests.request("POST", "https://offline.invalid/timeout", timeout=timeout, stream=True)

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("NETRC", os.devnull)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", mock)
    adapter.call(action)
    assert captured == [(expected, True)]


@pytest.mark.parametrize("op", ["open", "batch"])
def test_http_send_uses_running_timer_and_checks_latch_on_return(case, sdk_http, sdk_timer, monkeypatch, op):
    import requests

    merge, send = requests.Session.merge_environment_settings, requests.adapters.HTTPAdapter.send
    returned = []

    def tighten(session, *args, **kwargs):
        settings = merge(session, *args, **kwargs)
        if (op == "open" and not sdk_http.calls) or (op == "batch" and sdk_http.calls == ["open"]):
            sdk_timer.expiry = case.fake.now + 30.
        return settings

    def receive(adapter, request, **kwargs):
        response = send(adapter, request, **kwargs)
        if sdk_http.calls[-1:] == [op]:
            assert kwargs["timeout"] == pytest.approx(30.)
            with pytest.raises(TimeoutError):
                _fire_sdk_alarm()
        return response

    original = case.fake._lab.new_session

    def create(*args, **kwargs):
        session = original(*args, **kwargs)
        returned.append(session)
        return session

    monkeypatch.setattr(requests.Session, "merge_environment_settings", tighten)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", receive)
    case.fake._lab.new_session = create
    public, record = checked_sdk(case)
    assert len(returned) == 1 and not public["passed"]
    assert sdk_http.calls == (["open", "stop"] if op == "open" else ["open", "batch", "stop"])
    assert record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert record["recovery_observation"] is None and record["t_open"] is not None
    if op == "batch":
        assert not record["response_received"] and record["schema"]["csv_part_count"] == 1


@pytest.mark.parametrize("prior", [1., .25, 0.])
def test_interrupted_timer_read_requires_live_replacement(case, sdk_http, sdk_timer, monkeypatch, prior):
    import requests

    fake = case.fake
    fake.close = .125
    utc, inspect, merge = fake.utc_now, signal.getitimer, requests.Session.merge_environment_settings
    faults = []

    def fail_utc():
        fake.utc_now = utc
        faults.append("utc")
        raise ValueError(CANARY)

    def interrupted(which):
        if faults:
            faults.append("inspection")
            _fire_sdk_alarm()
        return inspect(which)

    def prepare(session, *args, **kwargs):
        settings = merge(session, *args, **kwargs)
        if faults:
            sdk_timer.expiry = fake.now + prior
        return settings

    def install():
        if len(sdk_timer.cleanup) == 1:
            fake.utc_now = fail_utc

    monkeypatch.setattr(signal, "getitimer", interrupted)
    monkeypatch.setattr(requests.Session, "merge_environment_settings", prepare)
    sdk_timer.on_cleanup = install
    public, record = checked_sdk(case)
    assert faults == ["utc", "inspection"] and not public["passed"]
    assert sdk_http.calls == (["open", "batch", "stop"] if prior else ["open", "batch"])
    assert (record["close_interruption"] is None) is bool(prior)
    if prior:
        assert 0 < sdk_timer.cleanup[-1] <= prior


def test_http_caller_cannot_reenable_redirects(case, sdk_http):
    from causalchamber.lab import api

    sdk_http.redirect["open"] = 307
    endpoint = case.fake._lab._API._endpoint

    def request():
        return api.requests.request("POST", endpoint + "sessions", allow_redirects=True)

    with pytest.raises(live._ProviderFailure) as error:
        case.fake.call(request)
    assert sdk_http.calls == ["open"] and error.value.fields["http_status"] == 307


def test_routing_response_close_cannot_mask_watchdog(case, sdk_http, monkeypatch):
    import requests

    sdk_http.redirect["batch"] = 307
    close = requests.Response.close

    def interrupted_close(response):
        if response.status_code == 307:
            raise live._WatchdogTimeout(CANARY)
        close(response)

    monkeypatch.setattr(requests.Response, "close", interrupted_close)
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "batch", "stop"]
    assert record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"


@pytest.mark.parametrize("status", [300, 307, 308, 399])
@pytest.mark.parametrize("operation", ["open", "batch", "stop", "recovery_stop"])
def test_sdk_rejects_first_routing_response(case, sdk_http, operation, status):
    if operation == "recovery_stop":
        del sdk_http.opening["session_id"]
    sdk_http.redirect["stop" if operation == "recovery_stop" else operation] = status
    public, record = checked_sdk(case)
    assert not public["passed"]
    if operation == "open":
        assert sdk_http.calls == ["open"]
        assert not public["opening_refused"] and public["opening_uncertain"] and not public["reconciled"]
        assert record["recovery_observation"]["fresh_transactions"] == []
    elif operation == "recovery_stop":
        assert sdk_http.calls == ["open", "stop"] and record["cleanup_session_id"] == SID
    else:
        assert sdk_http.calls == ["open", "batch", "stop"]
    if operation == "batch":
        assert record["close_interruption"] is None and case.fake.calls.count("stop") == 1
    event = record["close_interruption" if operation.endswith("stop") else "interruption"]
    assert event["phase"] == {"open": "open", "batch": "request"}.get(operation, "close")
    assert event["diagnostic"]["http_status"] == status


@pytest.mark.parametrize("split", ["valid_split", "equal_split", "bad_split", "reverse_split"])
def test_opening_and_release_form_one_valid_interval(case, sdk_http, split):
    opening, stop = sdk_http.opening, sdk_http.stopping
    if split == "reverse_split":
        opening["started_on"] = opening.pop("expires_on") - 90
        stop["expires_on"] = opening["started_on"] - 1
    else:
        stop["started_on"] = opening["expires_on"] + {"valid_split": -90, "equal_split": 0, "bad_split": 1}[split]
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert record["opening_timing"] == {k: opening[k] for k in ("started_on", "expires_on", "duration_seconds")
                                        if k in opening}
    assert record["stop_response"] == stop
    assert public["reconciled"] is public["passed"] is (split == "valid_split")


@pytest.mark.parametrize("conflict", [{}, {"chamber_id": "other-device"}, {"duration_seconds": 45}])
def test_constructor_failure_keeps_opening_evidence_before_recovery(case, sdk_http, conflict):
    del sdk_http.opening["session_id"]
    sdk_http.opening.update(conflict)
    public, record = checked_sdk(case)
    assert record["opening_invoked"] and record["t_open"] is record["provider_deadline"] is None
    assert record["breach"] == "opening" and record["interruption"]["phase"] == "open"
    assert not public["passed"] and not public["opening_refused"]
    assert public["reconciled"] is (not conflict) and public["opening_uncertain"] is bool(conflict)
    assert record["opening_identity"]["chamber_id"] == sdk_http.opening["chamber_id"]
    assert "session_id" not in record["opening_identity"]
    assert record["opening_timing"] == {k: sdk_http.opening[k] for k in ("duration_seconds", "expires_on")}
    assert sdk_http.calls == (["open"] if conflict else ["open", "stop"])
    assert record["recovery_observation"]["stopped_session_id"] == (None if conflict else SID)
    if conflict:
        assert "cleanup_session_id" not in record
        # Even a closed session with a complete ledger cannot override a conflicting reply.
        for session_id in (None, SID):
            audit = live.reconcile_b1_transactions(
                [PRIOR], [CREDIT, CHARGE, PRIOR], wallet_after=383, session_id=session_id,
                opening_uncertain=session_id is None, opening_identity=record["opening_identity"],
                opening_timing=record["opening_timing"])
            assert not audit["matched"] and audit["opening_uncertain"]


@pytest.mark.parametrize("start,utc_shift,passed", [
    (-.000001, 0, False), (0, 0, True), (25.24, 0, True), (89, 0, False), (26, 1, False),
])
def test_submission_requires_known_start_on_both_clocks(case, sdk_http, start, utc_shift, passed):
    fake = case.fake
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=start)).timestamp()
    now = fake.utc_now
    fake.utc_now = lambda: now() + timedelta(seconds=utc_shift if "open" in sdk_http.calls else 0.)
    public, record = checked_sdk(case)
    assert public["passed"] is public["reconciled"] is record["sdk_submitted"] is passed
    assert (record["t_dispatch_logged"] is not None) is passed
    assert sdk_http.calls == (["open", "batch", "stop"] if passed else ["open", "stop"])


@pytest.mark.parametrize("key,offset,close,passed", [
    ("expires_on", 90, 1.74, True), ("expires_on", 10, 1.74, False),
    ("expires_on", 75.74, 1.74, True), ("expires_on", 75.739999, 1.74, False),
    ("expires_on", 76, 7., False), ("started_on", 89, 1.74, False), ("started_on", 25.24, 1.74, True),
    ("started_on", -15, 1.74, False),  # Start plus the opening duration ends before the cleanup reserve.
])
def test_stop_bounds_must_cover_activity_without_erasing_debit(case, sdk_http, key, offset, close, passed):
    origin = case.fake.start.timestamp()
    case.fake.close = close
    # Isolate the cleanup boundary even when only six seconds remain.
    case.fake.refund = 5
    sdk_http.stopping.update(refund=5, unused_seconds=5.5)
    if key == "expires_on":
        del sdk_http.opening["expires_on"]
        sdk_http.opening["started_on"] = origin
    sdk_http.stopping[key] = (case.fake.start + timedelta(seconds=offset)).timestamp()
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and record["response_received"]
    assert public["passed"] is public["reconciled"] is passed
    billing = read(case.out / live._BILLING)
    assert billing["matched"] is passed and billing["transactions"] == [dict(CREDIT, amount=5, balance_after=373), CHARGE]
    assert (billing["wallet_after"], billing["charge"], billing["refund"], billing["net_debit"]) == (373, 90, 5, 85)


@pytest.mark.parametrize("stage", ["discovery", "stop"])
@pytest.mark.parametrize("key,value", [
    ("chamber_config", "other"), ("chamber_model", "other"), ("config_version", "1.2"),
    ("codebase_version", "other"), ("chamber_model", {}), ("config_version", False), ("codebase_version", []),
])
def test_explicit_session_scope_conflict_preserves_ledger(case, sdk_http, stage, key, value):
    if stage == "discovery":
        del sdk_http.opening["session_id"]
        snapshot = case.fake.account_snapshot

        def changed():
            data = snapshot()
            for row in data["active_sessions"]:
                row[key] = value
            return data

        case.fake.account_snapshot = changed
    else:
        sdk_http.stopping[key] = value
    public, record = checked_sdk(case)
    assert not public["passed"] and not public["reconciled"]
    assert sdk_http.calls == (["open"] if stage == "discovery" else ["open", "batch", "stop"])
    if stage == "discovery":
        assert public["opening_uncertain"] and "cleanup_session_id" not in record
        row, = record["recovery_observation"]["active_sessions"]
    else:
        row = record["stop_response"]
    assert row[key] == (value if isinstance(value, str) else None)
    billing = read(case.out / live._BILLING)
    assert billing["charge"] == 90 and billing["transactions"][-1] == CHARGE
    assert billing["net_debit"] == 90 - billing["refund"] == 458 - billing["wallet_after"]


@pytest.mark.parametrize("offset", [-1000, -45, -.000001, 0, 15, 1000])
@pytest.mark.parametrize("source", ["opening", "active"])
def test_recovery_interval_precedes_stop_by_id(case, sdk_http, offset, source):
    fake = case.fake
    start = fake.start.timestamp() + offset
    interval = dict(started_on=start, expires_on=start + 90)
    del sdk_http.opening["session_id"]
    if source == "opening":
        sdk_http.opening.update(interval)
    else:
        del sdk_http.opening["expires_on"]
        snapshot = fake.account_snapshot

        def timed():
            data = snapshot()
            for row in data["active_sessions"]:
                row.update(interval)
            return data

        fake.account_snapshot = timed
    public, record = checked_sdk(case)
    owned = 0 <= offset <= fake.boot
    assert not public["passed"] and public["reconciled"] is owned
    assert public["opening_uncertain"] is not owned
    assert sdk_http.calls == (["open", "stop"] if owned else ["open"])
    recovery = record["recovery_observation"]
    assert recovery["observed_utc"] == (fake.start + timedelta(seconds=fake.boot)).isoformat()
    assert record["postflight_utc"] == fake.utc_now().isoformat()
    if not owned:
        billing = read(case.out / live._BILLING)
        assert "cleanup_session_id" not in record and billing["session_id"] is None
        assert billing["transactions"] == [CHARGE]
        assert (billing["wallet_after"], billing["charge"], billing["refund"], billing["net_debit"]) == (368, 90, 0, 90)
    else:
        events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
        for changes in (dict(snapshot_at=record["t0"] - 1), dict(snapshot_at=recovery["observed_at"] + 1),
                        dict(snapshot_utc=None), dict(snapshot_utc=case.grant["expires_utc"]),
                        dict(observed_at=record["t0"] - 1), dict(observed_utc=None),
                        dict(observed_utc=case.grant["expires_utc"])):
            changed = dict(record, recovery_observation={**recovery, **changes})
            with pytest.raises(ValueError):
                live._verify_trace(changed, events, case.grant, [])
        with pytest.raises(ValueError, match="postflight"):
            live._verify_trace(dict(record, postflight_utc=record["open_checked_utc"]), events, case.grant, [])
        earlier = datetime.fromisoformat(recovery["observed_utc"]) - timedelta(microseconds=1)
        assert not live._billing(dict(record, t_close_start_utc=earlier.isoformat()))["matched"]


@pytest.mark.parametrize("field,offset,utc_step,unused,seconds,matched", [
    ("started_on", 25.25, 0., 88., 6., True), ("started_on", 25.250001, 0., 10., None, False),
    ("expires_on", 27.25, 0., 0., None, False), ("expires_on", 29.25, 0., 2., 2., True),
    ("started_on", 0., 60.75, 2., 2., True),
    ("started_on", 0., 0., 62.75, 6., True),
    (None, None, 0., 88., 6., True), (None, None, 0., 88.5, 6., False),
    (None, None, .25, 88., 6., False),
])
def test_recovery_snapshot_limits_ownership_and_unused_time(
        case, sdk_http, sdk_timer, field, offset, utc_step, unused, seconds, matched):
    fake, origin = case.fake, case.fake.start
    fake.boot, fake.refund = 25.25, int(unused)
    sdk_http.stopping.update(refund=fake.refund, unused_seconds=unused)
    del sdk_http.opening["session_id"], sdk_http.opening["expires_on"], sdk_http.opening["duration_seconds"]
    if field:
        sdk_http.opening[field] = origin.timestamp() + offset

    def delayed_history(rows):
        fake.change_history = lambda rows: rows
        fake.now += 2.
        fake.start += timedelta(seconds=utc_step)
        return rows

    fake.change_history = delayed_history
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert recovery["snapshot_at"] == record["t0"] + fake.boot == recovery["observed_at"] - 2.
    assert recovery["snapshot_utc"] == (origin + timedelta(seconds=fake.boot)).isoformat()
    assert recovery["observed_utc"] == (fake.start + timedelta(seconds=fake.boot + 2.)).isoformat()
    assert not public["passed"] and public["reconciled"] is matched and public["opening_uncertain"] is not matched
    assert sdk_http.calls == (["open"] if seconds is None else ["open", "stop"])
    assert sdk_timer.cleanup == ([] if seconds is None else [seconds])
    assert record["t_close_invoke"] == (None if seconds is None else recovery["observed_at"])
    if field == "started_on" and not matched:
        # Even if one snapshot clock alone permits the stated start, the
        # other must still disqualify a stop by inferred ID.
        for changes in (dict(snapshot_at=recovery["observed_at"]), dict(snapshot_utc=recovery["observed_utc"])):
            changed = dict(record, recovery_observation={**recovery, **changes})
            assert live._recovery_owner(changed, [PRIOR]) is None
    billing = read(case.out / live._BILLING)
    assert billing["transactions"][-1] == CHARGE and billing["charge"] == 90
    assert billing["refund"] == (0 if seconds is None else fake.refund)
    assert billing["net_debit"] == 90 - billing["refund"] == 458 - billing["wallet_after"]


def test_booking_start_integer_projection_oracle():
    """Independently compare nanosecond bounds for boot, recovery and settlement."""
    from itertools import product

    base = datetime(2026, 1, 1, tzinfo=UTC)

    def stamp(us):
        return (base + timedelta(microseconds=us)).isoformat()

    count = accepted = 0
    offsets = (249_999, 250_000, 499_999, 500_000, 500_001, 25_249_999, 25_250_000, 25_250_001)
    for origin, lost, jump, ns, offset, idle, final, phase in product(
            (100, 1_000, 1_000_000), (False, True), (0, 5_000_000), (-1, 0, 1), offsets,
            (0, 250_000), (-1, 0, 1, 9_000_000), ("boot", "settlement")):
        if lost and phase == "boot":
            continue

        def mono(delta_ns):
            return origin + delta_ns / 1_000_000_000

        def latest(pairs):
            return max(t + (offset - utc) * 1_000 for t, utc in pairs)

        # Pairs contain monotonic nanoseconds and UTC microseconds relative to independent origins.
        pre, earlier, gate = (0, -idle - jump), (0, -jump), (0, 0)
        invoked, active = 500_000_000 + ns, 25_250_000_000 + ns
        boot = (active, 25_250_000)
        close = (active + 500_000_000, 25_750_000 + min(final, 0))
        post = (active + 600_000_000, 25_850_000 + final)
        samples = [dict(mono=mono(0), utc=stamp(earlier[1]))] if jump else []
        samples.append(dict(mono=mono(0), after=mono(invoked), utc=stamp(0)))
        snapshot = dict(snapshot_at=mono(active), snapshot_utc=stamp(boot[1]))
        record = dict(t_preflight=mono(0), preflight_utc=stamp(pre[1]), t_open_invoke=mono(invoked),
                      open_checked_utc=stamp(0), open_clock_samples=samples, t_open=None if lost else mono(active),
                      t_open_utc=None if lost else stamp(boot[1]), recovery_observation=snapshot if lost else None,
                      t_close_end=mono(close[0]), t_close_end_utc=stamp(close[1]),
                      last_clock=mono(post[0]), postflight_utc=stamp(post[1]))
        initial = [gate, boot]
        all_pairs = [pre, earlier, gate, boot] + ([close, post] if phase == "settlement" else [])
        expected = latest(initial) >= invoked and latest(all_pairs) <= active
        start = base + timedelta(microseconds=offset)
        actual = live._start_fits_booking(record, start, mono(active), through=phase)
        assert actual is expected, (record, offset, phase)
        accepted += actual
        count += 1
    assert (count, accepted) == (3_456, 1_032)


@pytest.mark.parametrize("inferred", [False, True])
def test_only_genuine_first_activity_can_support_start_after_final_gate(inferred):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    stamp = base.isoformat()
    start = base + timedelta(seconds=.25)
    first = (base + timedelta(seconds=25)).isoformat()
    snapshot = dict(snapshot_at=125.25, snapshot_utc=first)
    record = dict(t_preflight=100., preflight_utc=stamp, t_open_invoke=100.5, open_checked_utc=stamp,
                  open_clock_samples=[dict(mono=100., after=100.5, utc=stamp)],
                  t_open=None if inferred else 125.25, t_open_utc=None if inferred else first,
                  recovery_observation=snapshot if inferred else None, last_clock=126., postflight_utc=first)
    # The final gate projects to 100.25, first activity to 100.5 and the later stall to 101.25.
    assert live._start_fits_booking(record, start, 125.25, through="settlement")
    record["clock_errors"] = ["recovery_snapshot" if inferred else "open"]
    assert not live._start_fits_booking(record, start, 125.25, through="settlement")


@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("early_us", [250_000, 1, 0])
def test_preliminary_open_cannot_validate_predated_start(case, sdk_http, sdk_timer, inferred, early_us):
    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=62.)
    origin, utc = fake.start, fake.utc_now
    start = origin + timedelta(seconds=5.625, microseconds=-early_us)
    sdk_http.opening["started_on"] = start.timestamp()

    def pause():
        fake.utc_now = utc
        stamp = utc()
        fake.now += .5
        return stamp

    def step(gate):
        if gate == "open":
            sdk_timer.on_read = lambda gate: None
            fake.start += timedelta(seconds=5)
            fake.now += .125
            fake.utc_now = pause

    sdk_timer.on_read = step
    public, record = checked_sdk(case)
    preliminary, final = record["open_clock_samples"]
    assert preliminary == dict(mono=100., utc=origin.isoformat())
    assert final == dict(mono=100.125, after=100.625, utc=(origin + timedelta(seconds=5.125)).isoformat())
    assert final["after"] == record["t_open_invoke"]
    assert public["reconciled"] is (early_us == 0)
    assert public["passed"] is (not inferred and early_us == 0)
    assert ("batch" in sdk_http.calls) is (not inferred and early_us == 0)
    assert sdk_http.calls.count("stop") == int(not inferred or early_us == 0)
    if inferred:
        assert record["recovery_observation"]["release_outcome"] == ("not_eligible" if early_us else "authorized")


@pytest.mark.parametrize("origin", [100, 1_000_000])
def test_start_bracket_uses_opposite_endpoints_at_nanosecond_precision(origin):
    utc = datetime(2026, 1, 1, tzinfo=UTC)
    # With one UTC read in the bracket, either endpoint can be the true instant.
    assert live._start_in_bracket(utc, origin, origin + .5, utc, origin + .5, origin + .5)
    assert live._start_in_bracket(utc, origin, origin + .5, utc, origin, origin)
    assert not live._start_in_bracket(utc, origin, origin + .5 - 1e-9, utc, origin + .5, origin + 1)
    assert not live._start_in_bracket(utc, origin + 1e-9, origin + .5, utc, origin, origin)


@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("offset_us", [-1, 0, 1])
def test_booking_invocation_is_lower_start_bound(case, sdk_http, sdk_timer, inferred, offset_us):
    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=64.)
    start = fake.start + timedelta(seconds=.375, microseconds=offset_us)
    sdk_http.opening["started_on"] = start.timestamp()
    utc = fake.utc_now

    def delayed():
        fake.utc_now = utc
        stamp = utc()
        fake.now += .375
        return stamp

    def at_verification(gate):
        if gate == "open":
            fake.utc_now = delayed
            sdk_timer.on_read = lambda gate: None

    sdk_timer.on_read = at_verification
    public, record = checked_sdk(case)
    sample, = record["open_clock_samples"]
    assert sample["after"] == record["t_open_invoke"] == sample["mono"] + .375
    assert record["open_checked_utc"] < start.isoformat()
    feasible = offset_us >= 0
    assert public["reconciled"] is feasible and public["passed"] is (feasible and not inferred)
    assert ("batch" in sdk_http.calls) is (feasible and not inferred)
    assert sdk_http.calls.count("stop") == int(feasible or not inferred)
    if inferred:
        assert record["recovery_observation"]["release_outcome"] == ("authorized" if feasible else "not_eligible")
    if not offset_us:
        earlier = dict(record["opening_timing"], started_on=(start - timedelta(microseconds=1)).timestamp())
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, opening_timing=earlier))


@pytest.mark.parametrize("mode", ["preflight_jump", "post_boot_stall"])
def test_booking_lower_bound_resists_preflight_jump_and_post_boot_stall(case, sdk_http, sdk_timer, mode):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=64.)
    utc = fake.utc_now
    if mode == "preflight_jump":
        # A +5 s forward UTC jump between preflight and booking must not hide a start 250 ms before t_open_invoke.
        start = fake.start + timedelta(seconds=5.25)
        sdk_http.opening["started_on"] = start.timestamp()
        stepped = []

        def preflight_then_jump():
            stamp = utc()
            if not stepped:
                stepped.append(True)
                fake.start += timedelta(seconds=5.)
            return stamp

        def open_pause(gate):
            if gate == "open":
                sdk_timer.on_read = lambda g: None
                orig = fake.utc_now

                def pause():
                    fake.utc_now = orig
                    s = orig()
                    fake.now += .5
                    return s

                fake.utc_now = pause

        fake.utc_now = preflight_then_jump
        sdk_timer.on_read = open_pause
    else:
        # A late UTC stall after handle return must not rescue a start that already predated t_open_invoke.
        start = fake.start + timedelta(seconds=.25)
        sdk_http.opening["started_on"] = start.timestamp()

        def open_pause(gate):
            if gate == "open":
                sdk_timer.on_read = lambda g: None

                def pause():
                    fake.utc_now = utc
                    s = utc()
                    fake.now += .5
                    return s

                fake.utc_now = pause

        sdk_timer.on_read = open_pause
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"]
    assert not public["passed"] and not public["reconciled"]


@pytest.mark.parametrize("stage", [
    "status_return", "first_header", "getresponse", "get_encoding_from_headers", "extract_cookies_to_jar",
])
def test_raw_opening_status_precedes_metadata(case, sdk_http, sdk_timer, monkeypatch, stage):
    from http.client import HTTPResponse
    from io import BytesIO
    import requests
    import urllib3

    sdk_http.opening["session_id"] = "other-session"
    send = requests.adapters.HTTPAdapter.send
    http = urllib3.connection.HTTPConnection
    alarms = []

    class Unread(BytesIO):
        def read(self, *args, **kwargs):
            pytest.fail("interrupted opening started a body read")

        def readline(self, *args, **kwargs):
            if self.tell():
                interrupt()
            return super().readline(*args, **kwargs)

    def interrupt(*args):
        alarms.append(stage)
        _fire_sdk_alarm()

    def reply(adapter, request, **kwargs):
        response = send(adapter, request, **kwargs)
        if stage in ("status_return", "first_header"):
            stream = Unread(b"HTTP/1.1 200 OK\r\n\r\n" + response._content)
            with HTTPResponse(SimpleNamespace(makefile=lambda mode: stream)) as parser:
                parser.begin()
            pytest.fail("missing alarm")
        raw = urllib3.response.HTTPResponse(body=Unread(response._content), headers=response.headers,
                                            status=200, preload_content=False)
        if stage == "getresponse":
            assert http.getresponse(raw) is raw
            interrupt()
        return adapter.build_response(request, raw)

    if stage == "status_return":
        read_status = HTTPResponse._read_status

        def interrupted_status(parser):
            assert read_status(parser)[1] == 200 and parser.status != 200
            interrupt()

        monkeypatch.setattr(HTTPResponse, "_read_status", interrupted_status)
    elif stage == "getresponse":
        monkeypatch.setattr(http, "getresponse", lambda raw: raw)
    elif stage != "first_header":
        monkeypatch.setattr(requests.adapters, stage, interrupt)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert alarms == [stage] and sdk_http.calls == ["open"]
    assert record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert record["opening_identity"] == {"session_id": None} and record["opening_timing"] == {}
    assert record["recovery_observation"]["release_outcome"] == "not_eligible"
    assert public["opening_uncertain"] and not public["reconciled"] and not public["passed"]


def test_opening_status_hook_only_marks_success_and_restores_parser():
    from http.client import HTTPResponse
    from io import BytesIO

    original = HTTPResponse._read_status, HTTPResponse.begin
    seen = []
    with live._sdk_http(send_budget=lambda: 1., on_opening=seen.append), live._watchdog_scope():
        for status in (100, 400, 409, 500, 200):
            stream = BytesIO(f"HTTP/1.1 {status} Test\r\n\r\n".encode())
            with HTTPResponse(SimpleNamespace(makefile=lambda mode: stream)) as parser:
                assert parser._read_status()[1] == status
            assert seen == ([None] if status == 200 else [])
    assert original == (HTTPResponse._read_status, HTTPResponse.begin)


@pytest.mark.parametrize("stack", [None, "stdlib", "urllib3"])
@pytest.mark.parametrize("status", [100, 102, 103])
def test_only_final_origin_error_clears_informational_status(stack, status):
    from http.client import HTTPConnection, HTTPResponse
    from io import BytesIO
    import urllib3

    cls = HTTPConnection if stack == "stdlib" else urllib3.connection.HTTPSConnection
    original = cls._tunnel
    seen, sent = [], []
    with live._sdk_http(send_budget=lambda: 1., on_opening=seen.append), live._watchdog_scope():
        if stack is not None:
            proxy = cls("proxy.invalid")
            proxy.set_tunnel("offline.invalid", 443)
            handshake = BytesIO(b"HTTP/1.1 200 Connection established\r\n\r\n")
            proxy.sock = SimpleNamespace(sendall=sent.append, makefile=lambda *_: handshake, close=lambda: None)
            proxy._tunnel()
            proxy.close()
            assert sent[0].startswith(b"CONNECT offline.invalid:443") and not seen
        interim = f"HTTP/1.1 {status} Interim\r\n\r\n".encode()
        final = b"503 Unavailable" if status == 100 else b"200 OK"
        reply = BytesIO(interim + b"HTTP/1.1 " + final + b"\r\n\r\n")
        with HTTPResponse(SimpleNamespace(makefile=lambda *_: reply)) as parser:
            parser.begin()
            if status == 100:
                assert parser.status == 503 and not seen
            else:
                assert parser.status == status and reply.tell() == len(interim)
                assert seen == [None]
    assert cls._tunnel is original


@pytest.mark.parametrize("status", [100, 102, 103, 200, 503])
@pytest.mark.parametrize("tunnel", [False, True])
@pytest.mark.parametrize("interrupt", [False, True])
def test_interrupted_parser_retains_pending_origin(case, sdk_http, sdk_timer, monkeypatch, status, tunnel, interrupt):
    from http.client import HTTPConnection, HTTPResponse
    from io import BytesIO
    import linecache
    import requests
    import sys

    send = requests.adapters.HTTPAdapter.send
    fired = []

    def pause(frame, event, arg):
        if event == "line" and frame.f_globals is live.__dict__ and frame.f_code.co_name == "guarded_begin":
            statement = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if statement.startswith("if status_ambiguous or "):
                fired.append(frame.f_locals["response"].status)
                _fire_sdk_alarm()
        return pause

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls != ["open"]:
            return response
        if tunnel:
            proxy = HTTPConnection("proxy.invalid")
            proxy.set_tunnel("offline.invalid", 443)
            handshake = BytesIO(b"HTTP/1.1 200 Connection established\r\n\r\n")
            proxy.sock = SimpleNamespace(sendall=lambda _: None, makefile=lambda *_: handshake, close=lambda: None)
            proxy._tunnel()
            proxy.close()
        interim = f"HTTP/1.1 {status} Interim\r\n\r\n".encode() if status < 200 else b""
        final = b"503 Unavailable" if status == 503 else b"200 OK"
        stream = BytesIO(interim + b"HTTP/1.1 " + final + b'\r\n\r\n{"session":{"session_id":"other"}}')
        with HTTPResponse(SimpleNamespace(makefile=lambda _: stream)) as parser:
            previous = sys.gettrace()
            try:
                if interrupt:
                    sys.settrace(pause)
                parser.begin()
            finally:
                sys.settrace(previous)
                if status in (102, 103):
                    assert stream.tell() == len(interim)
        raise TimeoutError(CANARY)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert fired == ([200 if status == 100 else status] if interrupt else [])
    assert record["opening_identity"] == ({} if status == 503 else {"session_id": None})
    assert sdk_http.calls == (["open", "stop"] if status == 503 else ["open"])
    assert public["reconciled"] is (status == 503) and not public["passed"]


def test_interrupted_status_callback_keeps_unassigned_200():
    from http.client import HTTPResponse
    from io import BytesIO

    calls = []

    def observe(response):
        calls.append(response)
        if len(calls) == 1:
            raise TimeoutError(CANARY)

    stream = BytesIO(b"HTTP/1.1 200 OK\r\n\r\n")
    with live._sdk_http(send_budget=lambda: 1., on_opening=observe), live._watchdog_scope():
        with HTTPResponse(SimpleNamespace(makefile=lambda mode: stream)) as parser:
            with pytest.raises(TimeoutError):
                parser.begin()
            assert parser.status != 200 and stream.tell() == len(b"HTTP/1.1 200 OK\r\n")
    assert calls == [None, None]


@pytest.mark.parametrize("custom_json", [False, True])
@pytest.mark.parametrize("extra", [b"", b'"session_id":"other",', b'"invalid":"\xff",'])
def test_streamed_opening_validates_newly_buffered_bytes(case, sdk_http, sdk_timer, monkeypatch, extra, custom_json):
    import requests

    request, send = requests.Session.request, requests.adapters.HTTPAdapter.send
    create = case.fake._lab.new_session
    reads = []

    def stream_open(session, *args, **kwargs):
        if not sdk_http.calls:
            kwargs["stream"] = True
        return request(session, *args, **kwargs)

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open"]:
            data = response._content.replace(b'"session_id":', extra + b'"session_id":', 1)

            def stream(*args, **kwargs):
                reads.append(True)
                yield data

            response._content, response._content_consumed = False, False
            response.raw, response.encoding = SimpleNamespace(stream=stream), "utf-8"
            if custom_json:
                response.json = lambda: requests.Response.json(response)
        return response

    def fail_constructor(*args, **kwargs):
        create(*args, **kwargs)
        raise TimeoutError(CANARY)

    case.fake._lab.new_session = fail_constructor
    monkeypatch.setattr(requests.Session, "request", stream_open)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert reads == [True] and not public["passed"]
    assert sdk_http.calls == (["open"] if extra else ["open", "stop"])
    assert public["opening_uncertain"] is bool(extra) and public["reconciled"] is (not extra)
    assert record["opening_identity"]["session_id"] == (None if extra else SID)


@pytest.mark.parametrize("stage,evidence", [
    ("prehook_unread", "matching"), ("prehook_buffered", "conflict"), ("prehook_completed", "conflict"),
    ("getter", "conflict"), ("getter", "expired"), ("getter", "matching"),
    ("post_send", "conflict"), ("post_send", "expired"), ("post_send", "matching"), ("post_send", "utf16"),
    ("getter", "invalid_json"), ("post_send", "empty"), ("post_send", "bad_encoding"),
    ("hook", "matching"), ("unread", "matching"), ("partial", "matching"), ("json", "matching"),
])
def test_interrupted_opening_response_preserves_only_complete_evidence(
        case, sdk_http, sdk_timer, monkeypatch, stage, evidence):
    import requests

    fake = case.fake
    if evidence == "conflict":
        sdk_http.opening["session_id"] = "other-session"
    elif evidence == "expired":
        sdk_http.opening["expires_on"] = fake.start.timestamp() + 25.
    elif evidence == "empty":
        sdk_http.opening = {}
    reads, projections, pending = [], [], []
    send, content = requests.adapters.HTTPAdapter.send, requests.Response.content.fget
    session_send, clock = requests.Session.send, requests.sessions.preferred_clock
    request, timing = fake._lab._API.make_request, live._session_timing

    class Body:
        def stream(self, *args, **kwargs):
            reads.append(True)
            if stage == "partial":
                yield b'{"session":'
                _fire_sdk_alarm()
            yield data

        def close(self):
            pass

    encoding = ("utf-16-le" if evidence == "utf16" else "UTF8") if stage == "post_send" else None
    data = json.dumps({"session": sdk_http.opening}).encode(encoding or "utf-8")
    if evidence == "invalid_json":
        data = b"{"

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open"]:
            response.raw, response._content, response._content_consumed = Body(), False, False
            response.encoding = "unknown-codec" if evidence == "bad_encoding" else encoding
            if stage.startswith("prehook"):
                if stage == "prehook_buffered":
                    response._content, response._content_consumed = data, True
                pending.append(response)
            if stage == "unread":
                with pytest.raises(OSError):
                    _fire_sdk_alarm()
            if stage == "json":
                response.json = _fire_sdk_alarm
        return response

    def elapsed():
        if pending:
            response = pending.pop()
            if stage == "prehook_completed":
                # Only the transient response reference can see this local buffer.
                response._content, response._content_consumed = data, True
            _fire_sdk_alarm()
        return clock()

    def after_hook(*args, **kwargs):
        response = session_send(*args, **kwargs)
        if stage == "hook" and isinstance(response.raw, Body):
            assert not response._content_consumed
            _fire_sdk_alarm()
        return response

    def get_body(response):
        raw = content(response)
        if stage == "getter" and isinstance(response.raw, Body):
            assert response._content_consumed and raw == data
            _fire_sdk_alarm()
        return raw

    def after_http(*args, **kwargs):
        response = request(*args, **kwargs)
        if stage == "post_send" and isinstance(response.raw, Body):
            assert response._content_consumed and response._content == data
            response._content = b""  # Recovery must already hold an independent snapshot.
            _fire_sdk_alarm()
        return response

    def project(row):
        if isinstance(row, dict) and row.get("notes") == CANARY:
            projections.append((live._watchdog_active(), sdk_timer.expiry))
        return timing(row)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    monkeypatch.setattr(requests.sessions, "preferred_clock", elapsed)
    monkeypatch.setattr(requests.Session, "send", after_hook)
    monkeypatch.setattr(requests.Response, "content", property(get_body))
    monkeypatch.setattr(live, "_session_timing", project)
    with monkeypatch.context() as hooks:
        hooks.setattr(fake._lab._API, "make_request", after_http)
        public, record = checked_sdk(case)
        assert fake._lab._API.make_request is after_http

    complete = (stage in ("getter", "post_send", "prehook_buffered", "prehook_completed")
                and evidence in ("conflict", "expired", "matching"))
    eligible = complete and evidence == "matching"
    assert not pending and reads == ([] if stage in ("hook", "unread") or stage.startswith("prehook") else [True])
    assert projections == ([(False, 0.)] if complete else [])
    assert record["t_open"] is None and record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    if complete:
        assert record["opening_identity"]["session_id"] == sdk_http.opening["session_id"]
        assert record["opening_timing"] == {key: sdk_http.opening[key] for key in ("duration_seconds", "expires_on")}
    else:
        assert record["opening_identity"] == {"session_id": None} and record["opening_timing"] == {}
    assert sdk_http.calls == (["open", "stop"] if eligible else ["open"])
    assert record["recovery_observation"]["release_outcome"] == ("authorized" if eligible else "not_eligible")
    assert not public["passed"] and public["reconciled"] is eligible and public["opening_uncertain"] is not eligible


@pytest.mark.parametrize("stage", ["constructor", "interrupted", "handle", "override"])
@pytest.mark.parametrize("key,conflict", [
    (b'"session":', b'"session": {}, "session":'),
    (b'"session_id":', b'"session_id": "other", "session_id":'),
    (b'"expires_on":', b'"expires_on": 1, "expires_on":'),
    (b'"notes":', b'"metadata": {"key": 1, "key": 2}, "notes":'),
    (b'"notes":', b'"invalid": "\xff", "notes":'),
    (b'"notes":', b'"invalid\xff": 1, "notes":'),
])
def test_ambiguous_opening_bytes_never_authorize_recovery(
        case, sdk_http, sdk_timer, monkeypatch, stage, key, conflict):
    import requests

    send = requests.adapters.HTTPAdapter.send
    create = case.fake._lab.new_session

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open"]:
            assert key in response._content
            response._content = response._content.replace(key, conflict, 1)
            response.encoding = "utf-8"
            if stage == "override":
                def override():
                    body = {"session": sdk_http.opening}
                    response._content = json.dumps(body).encode()
                    return body

                response.json = override
        return response

    def elapsed():
        if stage == "interrupted" and sdk_http.calls == ["open"]:
            _fire_sdk_alarm()
        return time.monotonic()

    def open_handle(*args, **kwargs):
        session = create(*args, **kwargs)
        if stage == "constructor":
            raise TimeoutError(CANARY)
        session.deadline_remaining_s = lambda: 2.5
        return session

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    monkeypatch.setattr(requests.sessions, "preferred_clock", elapsed)
    case.fake._lab.new_session = open_handle
    public, record = checked_sdk(case)
    assert record["opening_identity"] == {"session_id": None} and record["opening_timing"] == {}
    assert public["opening_uncertain"] and not public["passed"] and not public["reconciled"]
    if stage in ("handle", "override"):
        assert sdk_http.calls == ["open", "stop"] and record["breach"] == "session_identity"
        assert record["provider_deadline"]["sources"] == {"deadline_remaining_s": 2.5}
        assert max(sdk_timer.cleanup) == 2.5
    else:
        assert sdk_http.calls == ["open"] and record["t_open"] is None
        assert record["recovery_observation"]["release_outcome"] == "not_eligible"


def test_late_200_opening_response_retains_handle_after_send_alarm(case, sdk_http, monkeypatch):
    import requests

    send = requests.adapters.HTTPAdapter.send
    fired = []

    def fire_on_open_return(*args, **kwargs):
        resp = send(*args, **kwargs)
        if sdk_http.calls == ["open"] and not fired:
            fired.append(True)
            try:
                signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
            except TimeoutError:
                pass
        return resp

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fire_on_open_return)
    public, record = checked_sdk(case)
    assert fired and sdk_http.calls == ["open", "stop"]
    assert record["t_open"] is not None and not public["passed"]
    assert record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"


@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("phase", ["preflight", "close_end", "postflight"])
@pytest.mark.parametrize("late", [False, True])
def test_first_activity_checks_genuine_phase_observations(
        case, sdk_http, sdk_timer, monkeypatch, inferred, phase, late):
    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=89.75)
    fake.close = .5
    lag = timedelta(seconds=.25, microseconds=int(late))
    start = fake.start + timedelta(seconds=25.)
    if phase == "preflight":
        start += lag
        utc = fake.utc_now

        def idle():
            fake.utc_now = utc
            stamp = utc()
            fake.start += lag
            return stamp

        fake.utc_now = idle
    elif phase == "close_end":
        stop = fake.stop

        def complete():
            stop()
            fake.start -= lag

        fake.stop = complete
    else:
        postflight = live._postflight

        def settle(*args):
            fake.now += lag.total_seconds()
            fake.start -= lag
            postflight(*args)

        monkeypatch.setattr(live, "_postflight", settle)
    sdk_http.opening["started_on"] = start.timestamp()
    public, record = checked_sdk(case)
    eligible = phase != "preflight" or not late
    assert public["reconciled"] is not late and public["passed"] is (not late and not inferred)
    assert public["opening_uncertain"] is (inferred and late)
    assert ("batch" in sdk_http.calls) is (eligible and not inferred)
    assert sdk_http.calls.count("stop") == int(eligible or not inferred)
    if inferred:
        recovery = record["recovery_observation"]
        assert recovery["release_outcome"] == ("authorized" if eligible else "not_eligible")
        assert live._recovery_owner(record, record["preflight_transactions"]) == (SID if eligible else None)
    if phase == "postflight" and not late:
        with pytest.raises(ValueError, match="reconciliation"):
            _replay_rehashed_trace(case, dict(record, last_clock=record["last_clock"] + .000001))


@pytest.mark.parametrize("shift_us,matched", [(0, True), (-10_000, True), (-10_001, False), (None, True)])
def test_inferred_postflight_distinguishes_reversal_from_unavailable_sample(
        case, sdk_http, sdk_timer, monkeypatch, shift_us, matched):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=15.)
    _mock_unused(fake, sdk_http, 14.)
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=25.24)).timestamp()
    postflight, utc = live._postflight, fake.utc_now

    def sample():
        if shift_us is None:
            raise ValueError(CANARY)
        return utc() + timedelta(microseconds=shift_us)

    def settle(*args):
        fake.now += .01
        fake.utc_now = sample
        postflight(*args)

    monkeypatch.setattr(live, "_postflight", settle)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"] and record["t_open_utc"] is None
    assert live._billing(record)["matched"] is public["reconciled"] is matched
    assert public["opening_uncertain"] is not matched and not public["passed"]
    previous = datetime.fromisoformat(record["t_close_end_utc"])
    earlier = (previous - timedelta(microseconds=1)).isoformat()
    if not matched or shift_us is None:
        assert record["postflight_utc"] is None and record["clock_errors"] == ["postflight_utc"]
        assert record["local_errors"]["postflight_utc"]["error_class"] == "ValueError"
    if not matched:
        assert record["postflight_reversal_utc"] == earlier
        assert not live._consistent_clock(dict(record, postflight_reversal_utc=previous.isoformat()))
        with pytest.raises(ValueError, match="postflight"):
            _replay_rehashed_trace(case, dict(record, postflight_reversal_utc=record["t_close_start_utc"]))
    else:
        assert "postflight_reversal_utc" not in record
        changed = dict(record, postflight_utc=earlier)
        assert not live._consistent_clock(changed) and not live._billing(changed)["matched"]


@pytest.mark.parametrize("late", [False, True])
def test_postflight_limits_settled_snapshot_start(case, sdk_http, sdk_timer, monkeypatch, late):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=89.75)
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=fake.boot)).timestamp()
    create, postflight = fake._lab.new_session, live._postflight
    fake.refund = 90

    def lost(*args, **kwargs):
        create(*args, **kwargs)
        fake.active.clear()
        fake.wallet += fake.refund
        raise TimeoutError(CANARY)

    def settled(*args):
        if late:
            fake.now += .000001
            fake.start -= timedelta(microseconds=1)
        postflight(*args)

    fake._lab.new_session = lost
    monkeypatch.setattr(live, "_postflight", settled)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open"] and not public["passed"]
    assert public["reconciled"] is not late and public["opening_uncertain"] is late
    assert record["recovery_observation"]["wallet_credits"] == record["wallet_after"] == 458
    assert read(case.out / live._BILLING)["refund"] == 90


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("echo", [False, True])
@pytest.mark.parametrize("shift_us", [13_500_000, 13_500_001, 14_000_001])
def test_zero_refund_requires_coverage_through_stop_completion(
        case, sdk_http, sdk_timer, monkeypatch, relative, echo, shift_us):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    fake.close = .5
    if not echo:
        del sdk_http.stopping["unused_seconds"]
    create, postflight = fake._lab.new_session, live._postflight

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        if relative:
            handle.deadline_remaining_s = 58.5
        else:
            handle.expires_on = (fake.utc_now() + timedelta(seconds=58.5)).timestamp()
        return handle

    def settle(*args):
        fake.start += timedelta(microseconds=shift_us)
        postflight(*args)

    fake._lab.new_session = attach
    monkeypatch.setattr(live, "_postflight", settle)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and record["breach"] is None
    assert (record["t_close_invoke"], record["t_close_end"]) == (169.75, 170.25)
    assert live._receipt_in_time(record) and live._release_in_time(record)
    covered = shift_us == 13_500_000
    assert public["passed"] is public["reconciled"] is live._within_session_budget(record) is covered
    assert live._billing(record)["matched"] is covered
    # At invocation there can still be time left for a zero refund even when completion is late.
    interval = live._session_interval(record, discovery=False)
    for stop in (record["stop_response"], None):
        assert live._unused_fits(dict(record, stop_response=stop), *interval, 0) is (shift_us <= 14_000_000)
    if covered:
        late = datetime.fromisoformat(record["postflight_utc"]) + timedelta(microseconds=1)
        with pytest.raises(ValueError, match="reconciliation"):
            _replay_rehashed_trace(case, dict(record, postflight_utc=late.isoformat()))


@pytest.mark.parametrize("phase", ["close_end", "postflight"])
@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("unused,matched", [(13.999999, True), (13.9999995, False), (None, False)])
def test_completion_tightens_unrounded_unused_seconds(
        case, sdk_http, sdk_timer, monkeypatch, phase, relative, unused, matched):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14. if unused is None else unused)
    if unused is None:
        del sdk_http.stopping["unused_seconds"]
    create, stop, postflight = fake._lab.new_session, fake.stop, live._postflight
    end = fake.start + timedelta(seconds=fake.boot + 58.5)

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        if relative:
            handle.deadline_remaining_s = 58.5
        else:
            handle.expires_at = end
        return handle

    def complete():
        stop()
        if phase == "close_end":
            fake.start += timedelta(microseconds=1)

    def settle(*args):
        if phase == "postflight":
            fake.start += timedelta(microseconds=1)
        postflight(*args)

    fake._lab.new_session, fake.stop = attach, complete
    monkeypatch.setattr(live, "_postflight", settle)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and record["breach"] is None
    assert public["reconciled"] is public["passed"] is matched
    assert live._receipt_in_time(record) and live._release_in_time(record)
    billing = read(case.out / live._BILLING)
    assert (billing["charge"], billing["refund"], billing["net_debit"]) == (90, fake.refund, 90 - fake.refund)
    if matched:
        stop = dict(record["stop_response"], unused_seconds=13.9999995)
        with pytest.raises(ValueError, match="reconciliation"):
            _replay_rehashed_trace(case, dict(record, stop_response=stop))


@pytest.mark.parametrize("duration,micros", [(58.5, 58_500_000), (58.4999999, 58_499_999), (58.499999, 58_499_999)])
@pytest.mark.parametrize("shift,refund", [(13.5, 0), (1., 13)])
def test_relative_settlement_keeps_submicrosecond_precision(
        case, sdk_http, sdk_timer, monkeypatch, duration, micros, shift, refund):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    fake.close = .5
    _mock_unused(fake, sdk_http, float(refund))
    del sdk_http.stopping["unused_seconds"]
    create, postflight = fake._lab.new_session, live._postflight

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.deadline_remaining_s = duration
        return handle

    def settle(*args):
        fake.start += timedelta(seconds=shift)
        postflight(*args)

    fake._lab.new_session = attach
    monkeypatch.setattr(live, "_postflight", settle)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and record["breach"] is None
    evidence = record["provider_deadline"]
    observed = datetime.fromisoformat(evidence["observed_utc"])
    assert evidence["provider_deadline_utc"] == (observed + timedelta(microseconds=micros)).isoformat()
    assert public["passed"] is public["reconciled"] is (duration == 58.5)
    for key, elapsed in (("t_close_invoke", "44.5"), ("t_close_end", "45")):
        mono, utc = record[key], datetime.fromisoformat(record[key + "_utc"])
        left = Decimal(str(duration)) - Decimal(elapsed) - Decimal(str(shift))
        assert live._settlement_remaining(record, None, mono, utc) == left
        # A tighter direct UTC observation must also use the original duration.
        later = utc + timedelta(seconds=shift + 1)
        assert live._settlement_remaining(record, None, mono, later) == left - 1


@pytest.mark.parametrize("form", ["decimal", "callable", "text"])
@pytest.mark.parametrize("refund", [2, 3])
def test_relative_decimal_handle_caps_cleanup_and_refund(case, sdk_http, sdk_timer, form, refund):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, float(refund))
    duration = Decimal("2.4999999999999999")
    create = fake._lab.new_session

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.deadline_remaining_s = {"decimal": duration, "callable": lambda: duration, "text": str(duration)}[form]
        return handle

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"] and max(sdk_timer.cleanup) <= 2.5
    assert record["provider_deadline"]["raw_value"] == str(duration)
    assert live._settlement_remaining(record, None, record["t_close_invoke"], record["t_close_invoke_utc"]) == duration
    assert not public["passed"] and public["reconciled"] is (refund == 2)


@pytest.mark.parametrize("field", ["deadline_remaining_s", "expires_at"])
@pytest.mark.parametrize("bad", [Decimal("0"), Decimal("-1"), Decimal("NaN"), Decimal("Infinity"),
                                 Decimal("2." + "9" * 369), "1e-369"])
def test_unsupported_deadline_decimal_is_invalid(field, bad):
    with pytest.raises(ValueError, match="invalid provider deadline"):
        live._deadline_evidence({field: bad}, datetime(2026, 1, 1, tzinfo=UTC), 100.)


def test_relative_deadline_precision_grid():
    """Compare each provider projection against an independent integer-nanosecond oracle."""
    from itertools import product

    base = datetime(2026, 1, 1, tzinfo=UTC)
    checked = late = below_thirteen = 0
    for origin, elapsed_ms, jump_ms in product((100., 10_000., 1_000_000.), (44_500, 45_000), (1_000, 13_500)):
        event = base + timedelta(milliseconds=elapsed_ms)
        record = dict(t_open=origin, t_open_utc=base.isoformat(), recovery_observation=None,
                      t_close_end=origin + 45, t_close_end_utc=(base + timedelta(seconds=45)).isoformat(),
                      last_clock=origin + 46,
                      postflight_utc=(base + timedelta(seconds=46, milliseconds=jump_ms)).isoformat())
        for ns in range(58_499_999_500, 58_500_000_501):
            raw = ns / 1_000_000_000
            assert Decimal(str(raw)) == Decimal(ns) / 10**9
            evidence = record["provider_deadline"] = live._deadline_evidence(
                {"deadline_remaining_s": raw}, base, origin)
            left = live._settlement_remaining(record, None, origin + elapsed_ms / 1000, event)
            expected = Decimal(ns - (elapsed_ms + jump_ms) * 1_000_000) / 10**9
            assert left == expected, (origin, elapsed_ms, jump_ms, ns)
            assert evidence["provider_deadline_utc"] == (base + timedelta(microseconds=ns // 1000)).isoformat()
            checked += 1
            late += left < 0
            below_thirteen += elapsed_ms == 44_500 and jump_ms == 1_000 and left < 13
    assert (checked, late, below_thirteen) == (12_012, 1_500, 1_500)


def _wire_opening_epoch(case, sdk_http, monkeypatch, field, token, stage):
    """Supply an unquoted JSON number without passing it through a Python float."""
    from io import BytesIO
    import requests

    sdk_http.opening[field] = "RAW_EPOCH"
    send, getter = requests.adapters.HTTPAdapter.send, requests.Response.content.fget
    api = case.fake._lab._API
    request = api.make_request
    interrupted = []

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open"]:
            raw = response._content.replace(b'"RAW_EPOCH"', token.encode())
            assert json.loads(raw, parse_float=Decimal)["session"][field] == Decimal(token)
            response.raw, response._content, response._content_consumed = BytesIO(raw), False, False
        return response

    def interrupt(response):
        assert response._content_consumed and token.encode() in response._content
        interrupted.append(stage)
        _fire_sdk_alarm()

    def content(response):
        raw = getter(response)
        if stage == "getter" and sdk_http.calls == ["open"]:
            interrupt(response)
        return raw

    def after_http(*args, **kwargs):
        response = request(*args, **kwargs)
        if stage == "return" and sdk_http.calls == ["open"]:
            interrupt(response)
        return response

    with monkeypatch.context() as patch:
        patch.setattr(requests.adapters.HTTPAdapter, "send", reply)
        patch.setattr(requests.Response, "content", property(content))
        patch.setattr(api, "make_request", after_http)
        public, record = checked_sdk(case)
    assert interrupted == ([] if stage == "ordinary" else [stage])
    timing = record["opening_timing"]
    assert Decimal(str(timing[field])) == Decimal(token)
    assert live._session_timing(timing) == timing
    assert live._billing(record) == read(case.out / live._BILLING)
    return public, record


@pytest.mark.parametrize("stage", ["ordinary", "getter", "return"])
@pytest.mark.parametrize("field,token,stop,matched", [
    ("started_on", "1767225600.000000000", True, True),
    ("started_on", "1767225599.999999999", False, False),
    ("started_on", "1767225599.9999999", False, False),
    ("started_on", "1767225599.9999998", False, False),
    ("started_on", "1767225625.250000001", False, False),
    ("started_on", "1767225625.2500001", False, False),
    ("started_on", "1767225625.2500002", False, False),
    ("expires_on", "1767225625.3750000", True, True),
    ("expires_on", "1767225625.374999999", True, False),
    ("expires_on", "1767225625.3749999", True, False),
    ("expires_on", "1767225625.3749998", True, False),
])
def test_wire_epoch_recovery(case, sdk_http, sdk_timer, monkeypatch, stage, field, token, stop, matched):
    case.fake.start = datetime(2026, 1, 1, tzinfo=UTC)
    _mock_release_window(case, sdk_http, inferred=True, lifetime=40.)
    public, record = _wire_opening_epoch(case, sdk_http, monkeypatch, field, token, stage)
    assert sdk_http.calls == (["open", "stop"] if stop else ["open"])
    assert record["recovery_observation"]["release_outcome"] == ("authorized" if stop else "not_eligible")
    assert not public["passed"] and public["reconciled"] is matched
    assert public["opening_uncertain"] is not matched


@pytest.mark.parametrize("token", [
    "1767225683.75", "1767225683.749999999", "1767225683.7499999", "1767225683.7499998",
])
def test_wire_epoch_refund_and_replay(case, sdk_http, sdk_timer, monkeypatch, token):
    case.fake.start = datetime(2026, 1, 1, tzinfo=UTC)
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14.)
    del sdk_http.stopping["unused_seconds"]
    public, record = _wire_opening_epoch(case, sdk_http, monkeypatch, "expires_on", token, "ordinary")
    assert sdk_http.calls == ["open", "batch", "stop"] and len(record["rows"]) == 228
    evidence = record["provider_deadline"]
    assert evidence["sources"]["opening.expires_on"] == record["opening_timing"]["expires_on"]
    end = live._session_interval(record, discovery=False)[1]
    utc = datetime.fromisoformat(record["t_close_invoke_utc"])
    remaining = Decimal(token) - Decimal("1767225669.75")
    assert live._settlement_remaining(record, end, record["t_close_invoke"], utc) == remaining
    assert public["conditioning_screen_passed"] is public["reconciled"] is (remaining >= 14)
    if token == "1767225683.7499999":
        assert remaining == Decimal("13.9999999")
        rounded = dict(record["opening_timing"], expires_on=float(token))
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, opening_timing=rounded))


@pytest.mark.parametrize("precision", [12, 28])
def test_epoch_math_isolated_from_caller_context(case, sdk_http, sdk_timer, precision):
    from decimal import localcontext

    case.fake.start = datetime(2026, 1, 1, microsecond=1000, tzinfo=UTC)
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    fake.close = .5
    _mock_unused(fake, sdk_http, 14.)
    del sdk_http.stopping["unused_seconds"]
    create = fake._lab.new_session

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.expires_on = 1767225683.7509
        return handle

    fake._lab.new_session = attach
    with localcontext() as context:
        context.prec = precision
        public, record = checked_sdk(case)
        assert sdk_http.calls == ["open", "batch", "stop"] and record["breach"] is None
        utc = datetime.fromisoformat(record["t_close_invoke_utc"])
        assert live._settlement_remaining(record, None, record["t_close_invoke"], utc) == Decimal("13.9999")
        assert not public["reconciled"] and not public["conditioning_screen_passed"]
        assert context.prec == precision


@pytest.mark.parametrize("bad", ["bad", "NaN", "Infinity", "1e1000", "", "-5", " 1.0 ", "1_000"])
def test_invalid_epoch_text_cannot_supply_timing_or_deadline(bad):
    timing = live._session_timing(dict(started_on=bad, expires_on=bad, duration_seconds=90))
    assert timing == dict(started_on=None, expires_on=None, duration_seconds=90)
    assert not live._valid_session_timing(timing)
    for source in ("opening.expires_on", "expires_on", live._DURATION_END, live._BOOKED_END):
        with pytest.raises(ValueError):
            live._deadline_instant(source, bad, None)


def test_exact_epoch_order_and_derived_deadlines():
    from decimal import localcontext

    start, end = Decimal("1767225600.000000001"), Decimal("1767225600.000000002")
    raw = b'{"started_on":1767225600.000000001,"expires_on":1767225600.000000002}'
    with localcontext() as context:
        context.prec = 12
        row = live._decode_opening_json(raw, None)
        assert row == dict(started_on=start, expires_on=end)
        timing = live._session_timing(row)
        assert context.prec == 12
    assert timing == dict(started_on=str(start), expires_on=str(end))
    assert live._valid_session_timing(timing)
    assert not live._valid_session_timing(dict(timing, started_on=str(end)))
    assert not live._valid_session_timing(dict(started_on=str(end), expires_on=str(start)))
    assert live._valid_session_timing(dict(started_on=1767225600., expires_on=str(end)))
    for bad in (90., Decimal(90), "90"):
        assert not live._valid_session_timing(live._session_timing(dict(timing, duration_seconds=bad)))
    for row, source in ((timing, live._BOOKED_END), (dict(timing, duration_seconds=90), live._DURATION_END)):
        bounds = live._opening_bounds(row, include_booked=True)
        assert live._deadline_instant(source, bounds[source], None) == start + 90


@pytest.mark.parametrize("token,fits", [("14.0", True), ("14.0000000000000001", False)])
def test_decimal_stop_echo_cannot_round_down_to_unused_limit(token, fits):
    stop = live._project_stop_response(dict(unused_seconds=Decimal(token), refund=14))
    assert live._project_stop_response(json.loads(bridge.canonical(stop))) == stop
    assert live._stop_agrees(stop, SID, 14, {})
    record = dict(stop_response=stop, t_open=100., t_open_utc="2026-01-01T00:00:00+00:00",
                  t_close_invoke=176., t_close_invoke_anchor=176., t_close_invoke_utc="2026-01-01T00:01:16+00:00",
                  provider_deadline=None, recovery_observation=None)
    assert live._unused_fits(record, None, None, 14) is fits


@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("at_gate", [False, True])
@pytest.mark.parametrize("outside", [False, True])
def test_unix_start_submicrosecond_bounds(case, sdk_http, sdk_timer, inferred, at_gate, outside):
    import math

    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=62.)
    start = fake.start.timestamp() + (0. if at_gate else fake.boot)
    if outside:
        start = math.nextafter(start, -math.inf if at_gate else math.inf)
    sdk_http.opening["started_on"] = start
    public, record = checked_sdk(case)
    assert record["opening_timing"]["started_on"] == start
    assert public["reconciled"] is (not outside)
    assert public["passed"] is ("batch" in sdk_http.calls) is (not inferred and not outside)
    assert sdk_http.calls.count("stop") == int(not inferred or not outside)


@pytest.mark.parametrize("as_text", [False, True])
@pytest.mark.parametrize("micros", [-500_000, 0, 1, 500_000, 1_000_000])
def test_handle_expiry_preserves_fractional_zone_offset(case, sdk_http, sdk_timer, as_text, micros):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14.)
    zone = timezone(timedelta(microseconds=micros))
    local = (fake.start + timedelta(seconds=83.75)).replace(tzinfo=zone)
    create = fake._lab.new_session

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.expires_at = local.isoformat() if as_text else local
        return handle

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert record["provider_deadline"]["provider_deadline_utc"] == local.astimezone(UTC).isoformat()
    assert public["reconciled"] is public["conditioning_screen_passed"] is (micros <= 0)


@pytest.mark.parametrize("bad", [datetime(2026, 1, 1), "2026-01-01T00:00:00",
                                 "9999-12-31T23:59:59.999999-00:00:00.000001",
                                 "2026-01-01T00:00:00+00:00:00.0000001"])
def test_handle_expiry_rejects_naive_or_unrepresentable_instants(bad):
    with pytest.raises(ValueError, match="invalid provider deadline"):
        live._provider_deadline(SimpleNamespace(expires_at=bad), None, 100., observed_utc=datetime.now(UTC))


@pytest.mark.parametrize("suffix", [
    "-00:60", "-00:00:60", "-0060", "-000060", "+00:0001", "+0000:01", "+24", "+00:00:00.5\x00",
    "+00:00:00.5000001", ".0000001Z", "Z\n",
])
def test_grant_and_handle_require_complete_exact_instants(grant, suffix):
    stamp = "2099-01-01T00:00:00" + suffix
    with pytest.raises(ValueError):
        live.validate_b1_grant(signed(**dict(grant, expires_utc=stamp)))
    with pytest.raises(ValueError, match="invalid provider deadline"):
        live._provider_deadline(SimpleNamespace(expires_at=stamp), None, 100., observed_utc=datetime.now(UTC))


def test_exact_iso_forms_across_midnight():
    expected = datetime(2026, 1, 1, tzinfo=UTC)
    for stamp in ("2026-01-01 00:00z", "2026-01-01T02:00+02", "2025-12-31T23:30:00-0030",
                  "2025-12-31T23:59:59,5000000-000000,5000000", "2026-01-01T00:00:00.1+00:00:00.1"):
        assert live._utc(stamp) == expected


def test_opening_expiry_survives_sdk_datetime_conversion(case, sdk_http, sdk_timer):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14.)
    wall = fake.start + timedelta(seconds=83.75)
    stamp = sdk_http.opening["expires_at"] = wall.isoformat() + ":00.500000"
    create = fake._lab.new_session

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.expires_at = wall  # SDK lost the fractional offset.
        return handle

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    evidence = record["provider_deadline"]
    assert sdk_http.calls == ["open", "batch", "stop"] and not public["reconciled"] and not public["passed"]
    assert record["opening_timing"]["expires_at"] == evidence["sources"]["opening.expires_at"] == stamp
    assert evidence["provider_deadline_utc"] == (wall - timedelta(microseconds=500_000)).isoformat()
    with pytest.raises(ValueError):
        _replay_rehashed_trace(case, dict(record, opening_timing=dict(record["opening_timing"], expires_at=None)))


@pytest.mark.parametrize("field", ["expires_at", "deadline_remaining_s"])
def test_lost_handle_respects_expired_opening_bounds(case, sdk_http, sdk_timer, field):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    sdk_http.opening[field] = fake.start.timestamp() + fake.boot if field == "expires_at" else fake.boot
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open"] and record["recovery_observation"]["release_outcome"] == "not_eligible"
    assert not public["passed"] and not public["reconciled"]


@pytest.mark.parametrize("source", ["opening", "handle"])
@pytest.mark.parametrize("jump,refund", [(0., 14), (1., 13), (13.5, 0)])
@pytest.mark.parametrize("early", [False, True])
def test_absolute_expiry_and_refund_precision(case, sdk_http, sdk_timer, monkeypatch, source, jump, refund, early):
    import math

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    fake.close = .5
    _mock_unused(fake, sdk_http, float(refund))
    del sdk_http.stopping["unused_seconds"]
    endpoint = fake.start + timedelta(seconds=fake.boot + 58.5)
    raw = math.nextafter(endpoint.timestamp(), -math.inf) if early else endpoint.timestamp()
    create, postflight = fake._lab.new_session, live._postflight

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        session.expires_on = raw
        return session

    def settle(*args):
        fake.start += timedelta(seconds=jump)
        postflight(*args)

    if source == "opening":
        sdk_http.opening["expires_on"] = raw
    else:
        fake._lab.new_session = attach
    monkeypatch.setattr(live, "_postflight", settle)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert public["passed"] is public["reconciled"] is (not early)
    evidence = record["provider_deadline"]
    assert evidence["raw_value"] == raw
    assert evidence["provider_deadline_utc"] == (endpoint - timedelta(microseconds=int(early))).isoformat()
    end = live._session_interval(record, discovery=False)[1]
    for phase in ("t_close_invoke", "t_close_end"):
        stamp = datetime.fromisoformat(record[phase + "_utc"])
        expected = Decimal(str(raw)) - Decimal(str(stamp.timestamp())) - Decimal(str(jump))
        assert live._settlement_remaining(record, end, record[phase], stamp) == expected


@pytest.mark.parametrize("duration", [False, True])
def test_exact_booked_end_across_float_spacing_change(duration):
    start = 2147483647.9999998
    timing = dict(started_on=start, expires_on=2147483800.)
    if duration:
        timing["duration_seconds"] = 90
    opened = datetime.fromtimestamp(2147483650, UTC)
    evidence = live._deadline_evidence(live._opening_bounds(timing, include_booked=True), opened, 100.)
    record = dict(t_open=100., t_open_utc=opened.isoformat(), provider_deadline=evidence,
                  opening_timing=timing, recovery_observation=None, stop_response=None)
    expected = Decimal("2147483737.9999998")
    assert live._session_interval(record, discovery=False)[1] == live._dispatch_expiry(record) == expected
    assert live._settlement_remaining(record, None, 188., opened + timedelta(seconds=88)) == Decimal("-0.0000002")


def test_copied_timestamps_never_create_independent_provider_pairs():
    record = dict(t_recv=5., t_recv_utc="receive", t_close_end=6., t_close_end_utc="close_end",
                  last_clock=7., postflight_utc="postflight")
    assert list(live._provider_anchors(record, include_recv=True, include_settlement=True)) == [
        (5., "receive"), (6., "close_end"), (7., "postflight")]
    record["clock_errors"] = ["receive", "close_end", "postflight"]
    assert not list(live._provider_anchors(record, include_recv=True, include_settlement=True))


@pytest.mark.parametrize("source", ["opening.expires_on", "deadline_remaining_s", "expires_on"])
@pytest.mark.parametrize("refund", [2, 3])
def test_bad_deadline_siblings_retain_shorter_valid_evidence(case, sdk_http, sdk_timer, source, refund):
    opening = source == "opening.expires_on"
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=2.5 if opening else 62.)
    _mock_unused(fake, sdk_http, float(refund))
    create = fake._lab.new_session
    end = fake.start + timedelta(seconds=fake.boot + 2.5)

    def bad_read():
        raise ValueError(CANARY)

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.deadline_remaining_s = 2.5 if source == "deadline_remaining_s" else bad_read
        handle.expires_at = "invalid"
        if source == "expires_on":
            handle.expires_on = end.timestamp()
        return handle

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    evidence = record["provider_deadline"]
    assert sdk_http.calls == ["open", "stop"] and record["breach"] == "admission"
    assert not public["passed"] and public["reconciled"] is (refund == 2)
    assert evidence["source"] == source and max(sdk_timer.cleanup) == 2.5
    invalid = sorted({"expires_at", "deadline_remaining_s"} - {source})
    assert evidence["invalid_sources"] == invalid
    assert read(case.out / live._BILLING)["refund"] == refund
    for labels in ([], ["unrecognized"], [*invalid, source]):
        altered = dict(evidence, invalid_sources=labels)
        with pytest.raises(ValueError, match="invalid provider deadline"):
            _replay_rehashed_trace(case, dict(record, provider_deadline=altered))


@pytest.mark.parametrize("field,bad", [
    ("expires_on", -1), ("duration_seconds", None), ("started_on", False),
    ("expires_at", "2099-01-01T00:00:00-00:60"), ("deadline_remaining_s", CANARY),
])
def test_invalid_opening_component_cannot_hide_handle_bound(case, sdk_http, sdk_timer, field, bad):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=64.)
    sdk_http.opening["started_on"] = fake.start.timestamp()
    sdk_http.opening[field] = bad
    create = fake._lab.new_session

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.deadline_remaining_s = .75
        return handle

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    assert sdk_timer.cleanup == [.75] and sdk_http.calls == ["open", "stop"]
    assert record["breach"] == "admission" and record["provider_deadline"]["invalid_sources"] == ["opening." + field]
    assert public["opening_uncertain"] and not public["reconciled"] and not public["passed"]


def test_bad_deadline_refuses_dispatch_even_with_ample_time(case, sdk_http, sdk_timer):
    create = case.fake._lab.new_session

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.deadline_remaining_s = 1e300
        return handle

    case.fake._lab.new_session = attach
    public, record = checked_sdk(case)
    assert not public["passed"] and record["breach"] == "admission" and record["t_dispatch_logged"] is None
    assert record["provider_deadline"]["invalid_sources"] == ["deadline_remaining_s"]
    assert record["timing"]["deadline_s"] == 90 and sdk_http.calls == ["open", "stop"]


def test_recovery_snapshot_utc_reversal_blocks_inferred_release(case, sdk_http):
    fake, utc = case.fake, case.fake.utc_now
    del sdk_http.opening["session_id"]

    def reversed_snapshot():
        if sdk_http.calls == ["open"] and fake.calls[-1] == "account":
            return fake.start - timedelta(microseconds=1)
        return utc()

    fake.utc_now = reversed_snapshot
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert sdk_http.calls == ["open"] and public["opening_uncertain"] and not public["reconciled"]
    assert recovery["snapshot_utc"] is None and recovery["observed_utc"] == fake.utc_now().isoformat()
    assert record["clock_errors"] == ["recovery_snapshot_utc"]
    assert recovery["fresh_transactions"] == read(case.out / live._BILLING)["transactions"] == [CHARGE]


@pytest.mark.parametrize("early", [False, True])
def test_start_between_idle_and_booking_blocks_wire_but_releases_handle(case, sdk_http, monkeypatch, early):
    begin = live.B1AuthorityJournal.begin_b1

    def delay(*args):
        intent = begin(*args)
        case.fake.now += .5
        return intent

    monkeypatch.setattr(live.B1AuthorityJournal, "begin_b1", delay)
    start = case.fake.start + timedelta(seconds=.5, microseconds=-int(early))
    sdk_http.opening["started_on"] = start.timestamp()
    public, record = checked_sdk(case)
    assert record["preflight_utc"] < start.isoformat() <= record["open_checked_utc"]
    assert (record["t_dispatch_logged"] is None) is early
    assert public["passed"] is public["reconciled"] is (not early)
    assert sdk_http.calls == (["open", "stop"] if early else ["open", "batch", "stop"])
    billing = read(case.out / live._BILLING)
    assert billing["transactions"] == [dict(CREDIT, amount=10, balance_after=404), CHARGE]
    assert (billing["wallet_after"], billing["charge"], billing["refund"], billing["net_debit"]) == (404, 90, 10, 80)


@pytest.mark.parametrize("key,seconds,correction", [
    ("expires_on", 25.24, 0.), ("expires_on", 25., -1.), ("started_on", 26., 1.),
])
def test_recovery_requires_active_interval_on_both_clocks(case, sdk_http, key, seconds, correction):
    del sdk_http.opening["session_id"]
    fake = case.fake
    sdk_http.opening[key] = fake.start.timestamp() + seconds
    now = fake.utc_now
    fake.utc_now = lambda: now() + timedelta(seconds=correction if "open" in sdk_http.calls else 0.)
    public, _ = checked_sdk(case)
    assert sdk_http.calls == ["open"] and public["opening_uncertain"] and not public["reconciled"]


@pytest.mark.parametrize("unused,matched", [
    (19., True), (20., True), (20.25, True), (20.27, False), (30.5, False), (89.5, False), (90., False),
])
def test_unused_seconds_bounded_by_receipt_before_rounding(case, sdk_http, unused, matched):
    sdk_http.opening["started_on"] = case.fake.start.timestamp()
    refund = case.fake.refund = int(unused)
    sdk_http.stopping.update(unused_seconds=unused, refund=refund)
    public, record = checked_sdk(case)
    assert 90. - (record["t_recv"] - record["t0"]) == pytest.approx(20.26)
    assert public["reconciled"] is public["passed"] is matched
    billing = read(case.out / live._BILLING)
    assert billing["transactions"] == [dict(CREDIT, amount=refund, balance_after=368 + refund), CHARGE]
    assert (billing["wallet_after"], billing["charge"], billing["refund"], billing["net_debit"]) == (
        368 + refund, 90, refund, 90 - refund)


@pytest.mark.parametrize("explicit,refund,matched", [(True, 20, True), (True, 21, False),
                                                   (False, 45, True), (False, 46, False)])
def test_refund_without_stop_fields_uses_known_activity(case, explicit, refund, matched):
    fake = case.fake
    fake.wall = 44.5
    fake.refund = refund
    if explicit:
        timing = dict(started_on=fake.start.timestamp(), duration_seconds=90)
        fake.session = live._LiveSession(SimpleNamespace(call=lambda op, **kw: op()), fake.session, timing)
    else:
        fake.session.expires_on = fake.start.timestamp() + 160.  # Isolate the first-active bound.
    result = sealed(case, passed=matched, matched=matched)
    assert result.private["stop_response"] is None and result.billing["refund"] == refund


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("wall,matched", [(40., True), (44.5, False)])
def test_direct_handle_deadline_bounds_credit_even_without_stop_echo(case, relative, wall, matched):
    fake = case.fake
    fake.wall = wall
    if relative:
        fake.session.deadline_remaining_s = 58.
    else:
        fake.session.expires_on = (fake.start + timedelta(seconds=fake.boot + 55.2)).timestamp()
    result = sealed(case, passed=matched, matched=matched)
    assert result.private["stop_response"] is None and result.billing["refund"] == 15
    remaining = result.private["provider_deadline"]["monotonic_cutoff"] - result.private["t_close_start"]
    assert (remaining >= 15) is matched


def test_monotonic_unused_bound_survives_utc_correction(case, sdk_http):
    fake = case.fake
    now = fake.utc_now
    fake.utc_now = lambda: now() + timedelta(seconds=9 if fake._submitted and "batch" not in sdk_http.calls else 0)
    fake.refund = 12
    sdk_http.stopping.update(unused_seconds=12., refund=12)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and record["breach"] is None
    assert not public["passed"] and not public["reconciled"]


@pytest.mark.parametrize("evidence,delay,utc_step,unused,matched", [
    ("start", 4., 0., 16., True), ("start", 4., 0., 20., False),
    ("parse_failure", 0., 0., 30., False),
    ("no_duration", 0., 0., 21., False),
    ("active", 0., 0., 45.5, True), ("active", 0., 0., 45.500001, False),
    ("active", 0., .000001, 45.5, False),
    ("recovery", 1., 0., 89., True), ("recovery", 1., 0., 89.5, False),
    ("recovery", 0., 1., 89.5, False),
])
def test_unused_intersects_duration_and_expiry_at_stop(case, sdk_http, monkeypatch,
                                                       evidence, delay, utc_step, unused, matched):
    fake = case.fake
    fake.boot = 25.25  # Exact binary64 endpoints for the 45.5 s duration boundary.
    if evidence in ("start", "parse_failure", "no_duration"):
        sdk_http.opening["started_on"] = fake.start.timestamp()
    if evidence in ("active", "recovery", "no_duration"):
        sdk_http.opening["expires_on"] = fake.start.timestamp() + 160
    if evidence == "no_duration":
        del sdk_http.opening["duration_seconds"]
    if evidence == "recovery":
        del sdk_http.opening["session_id"]
    if evidence == "parse_failure":
        sdk_http.parts = ["a,b\n1,2\n3,4,5\n"]
    refund = fake.refund = int(unused)
    sdk_http.stopping.update(refund=refund, unused_seconds=unused)
    close = live._close

    def delayed(*args):
        fake.now += delay
        fake.start += timedelta(seconds=utc_step)
        close(*args)

    monkeypatch.setattr(live, "_close", delayed)
    public, record = checked_sdk(case)
    assert sdk_http.calls == (["open", "stop"] if evidence == "recovery" else ["open", "batch", "stop"])
    assert public["reconciled"] is matched
    assert public["passed"] is (matched and evidence != "recovery")
    assert (record["t_recv"] is None) is (evidence in ("parse_failure", "recovery"))
    assert record["t_close_start_utc"] == (fake.utc_now() - timedelta(seconds=fake.close)).isoformat()
    billing = read(case.out / live._BILLING)
    assert billing["transactions"] == [dict(CREDIT, amount=refund, balance_after=368 + refund), CHARGE]
    assert (billing["wallet_after"], billing["charge"], billing["refund"], billing["net_debit"]) == (
        368 + refund, 90, refund, 90 - refund)


@pytest.mark.parametrize("delay,utc_step,unused,matched", [
    (1., 0., 19.25, True), (1., 0., 19.250001, False), (0., 1., 20., False),
])
def test_cleanup_invoke_bounds_refund_after_arming(case, sdk_http, sdk_timer, delay, utc_step, unused, matched):
    fake = case.fake
    fake.boot, fake.refund = 25.25, int(unused)
    sdk_http.stopping.update(refund=fake.refund, unused_seconds=unused)

    def pause():
        fake.now += delay
        fake.start += timedelta(seconds=utc_step)

    sdk_timer.on_cleanup = pause
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and public["reconciled"] is public["passed"] is matched
    assert record["t_close_start"] == record["t_recv"] == record["t_close_invoke"] - delay
    assert record["t_close_invoke_utc"] == (fake.utc_now() - timedelta(seconds=fake.close)).isoformat()
    assert record["actual_close_s"] == pytest.approx(delay + fake.close)
    assert record["actual_post_recv_gap_s"] == 0. and record["timing"]["close_s"] == 6.
    billing = read(case.out / live._BILLING)
    assert billing["transactions"] == [dict(CREDIT, amount=fake.refund, balance_after=368 + fake.refund), CHARGE]
    assert (billing["wallet_after"], billing["charge"], billing["refund"], billing["net_debit"]) == (
        368 + fake.refund, 90, fake.refund, 90 - fake.refund)
    if matched:
        events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
        for changes in (dict(t_close_invoke=record["t_close_start"] - 1.), dict(t_close_invoke=None),
                        dict(t_close_invoke=None, t_close_invoke_utc=None),
                        dict(t_close_invoke=record["t_close_end"] + 1.), dict(t_close_invoke_utc=None),
                        dict(t_close_invoke_utc=record["submit_checked_utc"]),
                        dict(t_close_invoke_utc=case.grant["expires_utc"])):
            with pytest.raises(ValueError):
                live._verify_trace({**record, **changes}, events, case.grant, events[1]["instructions"], passed=True)


@pytest.mark.parametrize("clock,fault", [
    ("clock", "error"), ("clock", "reversed"), ("utc_now", "error"), ("utc_now", "reversed"),
    ("utc_now", "watchdog"),
])
def test_cleanup_invoke_clock_failure_still_releases_once(case, sdk_http, sdk_timer, clock, fault):
    fake = case.fake
    original = getattr(fake, clock)

    def fail_once():
        sdk_timer.on_cleanup = lambda: None
        setattr(fake, clock, original)
        if fault == "reversed":
            return original() - (1. if clock == "clock" else timedelta(seconds=1))
        if fault == "watchdog":
            fake.now = sdk_timer.expiry
            signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
        raise ValueError(CANARY)

    sdk_timer.on_cleanup = lambda: setattr(fake, clock, fail_once)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and not public["passed"]
    assert sdk_timer.cleanup == ([6., 1.] if fault == "watchdog" else [6.])
    assert record["clock_errors"] == ["close_invoke" if clock == "clock" else "close_invoke_utc"]
    assert not public["reconciled"] and record["t_close_invoke_utc"] is None
    assert read(case.out / live._BILLING)["refund"] == 10


def test_missing_pre_stop_utc_still_releases_once(case, sdk_http, monkeypatch):
    sample = live._sample_utc

    def fail(adapter, record, phase, **kwargs):
        with monkeypatch.context() as patch:
            if phase == "close_start_utc":
                patch.setattr(adapter, "utc_now", lambda: None)
            return sample(adapter, record, phase, **kwargs)

    monkeypatch.setattr(live, "_sample_utc", fail)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert record["clock_errors"] == ["close_start_utc"] and record["t_close_start_utc"] is None
    assert not public["passed"] and not public["reconciled"]
    assert read(case.out / live._BILLING)["refund"] == 10


@pytest.mark.parametrize("evidence,matched", [
    ("missing", True), ("conflict", False), ("matching", True), ("duration", False), ("ambiguous", False),
    ("past", False), ("overlap", False), ("future", False),
])
def test_already_closed_booking_requires_unique_proof_and_consistent_reply(case, sdk_http, evidence, matched):
    fake = case.fake
    if evidence == "missing":
        del sdk_http.opening["session_id"]
    elif evidence == "conflict":
        sdk_http.opening["session_id"] = "00000000-0000-0000-0000-000000000009"
    elif evidence == "duration":
        sdk_http.opening["duration_seconds"] = 45
    elif evidence in ("past", "overlap", "future"):
        start = fake.start.timestamp() + {"past": -1000, "overlap": -20, "future": 1000}[evidence]
        sdk_http.opening.update(started_on=start, expires_on=start + 90)
    elif evidence == "ambiguous":
        fake.change_history = lambda rows: [*rows[:2], dict(CHARGE, session_id="other", transaction_id="extra"), PRIOR]
    new_session = fake._lab.new_session

    def lose_handle(*args, **kwargs):
        try:
            new_session(*args, **kwargs)
        finally:
            fake.active.clear()
            fake.wallet += fake.refund
        raise TimeoutError(CANARY)

    fake._lab.new_session = lose_handle
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open"] and not public["passed"] and record["t_open"] is None
    assert public["reconciled"] is matched and public["opening_uncertain"] is (not matched)
    billing = read(case.out / live._BILLING)
    assert billing["wallet_after"] == 383 and record["recovery_observation"]["stopped_session_id"] is None
    if matched:
        assert billing["session_id"] == SID and billing["net_debit"] == 75
    elif evidence in ("past", "overlap", "future"):
        assert billing["transactions"] == [CREDIT, CHARGE] and billing["session_id"] is None
        assert (billing["charge"], billing["refund"], billing["net_debit"]) == (90, 15, 75)


def test_unknown_session_id_requires_a_complete_fresh_prefix():
    for prefix, ok in (([CREDIT, CHARGE], True), ([CREDIT], False), ([CHARGE], False), ([], False)):
        billing = live.reconcile_b1_transactions(
            [PRIOR], [*prefix, PRIOR], wallet_after=383, opening_identity={"session_id": SID},
            active_sessions=[], active_experiments=[])
        assert billing["matched"] is ok and billing["opening_uncertain"] is (not ok)
        assert billing["session_id"] == (SID if ok else None)


@pytest.mark.parametrize("with_part", [True, False])
def test_sdk_frame_without_csv_observation_cannot_qualify(case, sdk_http, monkeypatch, with_part):
    from causalchamber.lab import chamber

    if not with_part:
        sdk_http.parts.clear()
    monkeypatch.setattr(chamber, "_parse_multipart_response", lambda *args: (case.fake.response, []))
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and not public["passed"]
    assert record["raw_filename"] == live._QUARANTINE and record["schema"]["csv_part_count"] == int(with_part)
    if with_part:
        part, = read(case.out / live._QUARANTINE)["csv_parts"]
        assert part["raw_csv_utf8"] == sdk_http.parts[0] and not record["response_received"]
        assert part["status"] == "inspection_failed" and part["parse_error"] == "ValueError"
        assert "typed_rows" not in part


@pytest.mark.parametrize("fault", ["short", "surplus", "parse_error", "missing_value"])
def test_single_unsupported_csv_part_keeps_original_text(case, sdk_http, fault):
    header, *rows = sdk_http.parts[0].splitlines()
    if fault == "short":
        rows.pop()
    elif fault == "surplus":
        rows = [f"{i},{row}" for i, row in enumerate(rows)]
    elif fault == "parse_error":
        rows[-1] += ",0"
    else:
        rows[0] = "," + rows[0].partition(",")[2]
    text = sdk_http.parts[0] = "\n".join([header, *rows]) + "\n"
    public, record = checked_sdk(case)
    assert not public["passed"] and not (case.out / live._CSV).exists()
    assert record["schema"]["csv_part_count"] == 1
    part, = read(case.out / live._QUARANTINE)["csv_parts"]
    assert part["raw_csv_utf8"] == text and part["raw_csv_sha256"] == sha256(text.encode()).hexdigest()
    if fault == "parse_error":
        assert part["parse_error"] == "ParserError" and not record["response_received"]
    else:
        assert part["csv_surplus_fields"] == int(fault == "surplus")
        assert part["row_count"] == len(part["typed_rows"]) == len(rows)


def _csv_cell(text, row, key, token):
    header, *rows = text.splitlines()
    cells = rows[row].split(",")
    cells[header.split(",").index(key)] = token
    rows[row] = ",".join(cells)
    return "\n".join([header, *rows]) + "\n"


@pytest.mark.parametrize("row,key,token,passed", [
    (0, "pol_2", "0.0001", True), (0, "pol_2", "1e-4", True), (0, "pol_2", "0.00010", True),
    (0, "pol_2", "0.0002", False), (0, "pol_2", "0.00010000000000001", False),
    (0, "pol_2", "0.00010000000000000000001", False),
    (1, "counter", "1.00", True), (1, "counter", "1e0", True),
    (1, "counter", "1.5", False), (1, "counter", "1.0000000000000001", False),
])
def test_sdk_source_decimal_decision_and_custody(case, sdk_http, row, key, token, passed):
    source = sdk_http.parts[0] = _csv_cell(sdk_http.parts[0], row, key, token)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert public["passed"] is record["csv_roundtrip_verified"] is passed
    assert record["schema"]["csv_part_sha256s"] == [sha256(source.encode()).hexdigest()]
    if passed:
        assert record["schema"]["sdk_csv_utf8"] == source and record["raw_filename"] == live._CSV
    else:
        assert record["raw_filename"] == live._QUARANTINE and not (case.out / live._CSV).exists()
        part, = read(case.out / live._QUARANTINE)["csv_parts"]
        assert part["status"] == "parsed" and part["raw_csv_utf8"] == source and len(part["typed_rows"]) == 228


@pytest.mark.parametrize("key,token", [
    ("intervention", "1.00000000000000001"), ("t_vis_3", "2.0"),
    ("vis_1", "1.00000000000000001"), ("ir_3", "62258.25"), ("ir_2", "-1e-999"),
    ("timestamp", "20000"), ("current_supply", "inf"), ("angle_2_digital", "1.91250000000000000001"),
])
def test_original_sdk_values_cannot_change_discrete_optical_or_time_decisions(frame, key, token):
    row = 0
    if key == "angle_2_digital":
        row = next(i for i, target in enumerate(bridge.frame_map("B1"))
                   if target["pol_1"] == bridge.deg(bridge.C + bridge.D + bridge.B))
        frame.at[row, "angle_1_digital"] = 85.
    source = _csv_cell(frame.to_csv(index=False), row, key, token)
    reader = live._SdkCsvReader()
    parsed = reader.read_csv(StringIO(source))
    if key == "angle_2_digital":
        assert bridge.crossed(parsed.iloc[row])
    response = live.seal_and_convert_b1_response(parsed, csv_parts=reader.parts)
    assert response["raw_filename"] == live._QUARANTINE
    assert json.loads(response["raw_bytes"])["csv_parts"][0]["raw_csv_utf8"] == source


def test_readback_rechecks_original_decimal_even_after_source_rehash(case, sdk_http):
    sdk_http.parts[0] = _csv_cell(sdk_http.parts[0], 0, "pol_2", "0.0001")
    public, record = checked_sdk(case)
    assert public["passed"]
    raw = (case.out / live._CSV).read_bytes()
    for i, key, token in [(0, "pol_2", "0.00010000000000000000001"), (1, "counter", "1.0000000000000001")]:
        source = _csv_cell(sdk_http.parts[0], i, key, token)
        assert pd.read_csv(StringIO(source)).to_csv(index=False).encode() == raw
        changed = dict(record["schema"], sdk_csv_utf8=source, csv_part_sha256s=[sha256(source.encode()).hexdigest()])
        with pytest.raises(ValueError):
            live._verify_numeric_csv(raw, dict(record, schema=changed))


@pytest.mark.parametrize("counts", [[228], [], [1, 228], [1, 227], [1, None]],
                         ids=["single", "absent", "extra", "split-228", "later-parse-error"])
def test_sdk_csv_custody_covers_every_part(case, sdk_http, counts):
    frame = case.fake.response
    if not counts:
        sdk_http.parts.clear()
    elif len(counts) > 1:
        first = frame.iloc[[0]].assign(counter=999.).to_csv(index=False)
        # A longer second data row raises a pandas ParserError.
        second = "a,b\n1,2\n3,4,5\n" if counts[1] is None else frame.iloc[:counts[1]].to_csv(index=False)
        sdk_http.parts = [first, second]
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert public["passed"] is record["csv_roundtrip_verified"] is (counts == [228])
    digests = [sha256(text.encode()).hexdigest() for text in sdk_http.parts]
    for binding in (record["schema"], read(case.out / "b1_custody_manifest.json")):
        assert binding["csv_part_count"] == len(counts)
        assert binding["csv_part_row_counts"] == counts
        assert binding["csv_part_sha256s"] == digests
    if counts == [228]:
        assert record["raw_filename"] == live._CSV and len(record["rows"]) == 228
        for key, value in (("csv_part_count", 2), ("csv_part_count", True),
                           ("envelope_complete", False), ("envelope_complete", 1),
                           ("envelope_defects", ["CloseBoundaryNotFoundDefect"]),
                           ("csv_part_row_counts", [227]), ("csv_part_sha256s", ["a" * 64])):
            changed = dict(record, schema={**record["schema"], key: value})
            with pytest.raises(ValueError):
                live._verify_numeric_csv((case.out / live._CSV).read_bytes(), changed)
            with pytest.raises(ValueError):
                live._verify_single_part((case.out / live._CSV).read_bytes(), changed["schema"], reparse=True)
        return

    assert record["raw_filename"] == live._QUARANTINE and not (case.out / live._CSV).exists()
    payload = read(case.out / live._QUARANTINE)
    parts = payload["csv_parts"]
    assert len(parts) == len(counts)
    for i, part in enumerate(parts):
        assert part["part_index"] == i and part["raw_csv_utf8"] == sdk_http.parts[i]
        assert part["raw_csv_sha256"] == digests[i]
        if counts[i] is None:
            assert record["interruption"]["phase"] == "request"
            assert part["parse_error"] and part["shape"] is None and part["csv_surplus_fields"] == 1
            continue
        assert part["parse_error"] is None and part["csv_surplus_fields"] == 0
        assert part["shape"] == [counts[i], 100] and part["columns"] == list(frame.columns)
        assert part["ordered_dtypes"] == ["float64"] * 100
        assert len(part["typed_rows"]) == counts[i] and all(len(row) == 100 for row in part["typed_rows"])
        counter = part["columns"].index("counter")
        assert [row[counter]["value"] for row in part["typed_rows"]] == ([999] if i == 0 else list(range(counts[i])))
    if parts:
        # Keep the outer payload bound while changing individual part fields.
        if record["response_received"]:
            record["rows"] = [{"quarantined_response": payload}]
        for key, value in (("part_index", 1), ("row_count", 0), ("raw_csv_utf8", parts[0]["raw_csv_utf8"] + "\n")):
            original = parts[0][key]
            parts[0][key] = value
            with pytest.raises(ValueError):
                live._verify_quarantine(bridge.canonical(payload), record)
            parts[0][key] = original
        parts[0]["typed_rows"][0][0]["value"] = 1000000.
        with pytest.raises(ValueError, match="parsed CSV part"):
            live._verify_quarantine(bridge.canonical(payload), record)


@pytest.mark.parametrize("ending,defects", [
    ("", ["CloseBoundaryNotFoundDefect"]),
    ("--B1\r\nContent-Ty", ["CloseBoundaryNotFoundDefect", "MissingHeaderBodySeparatorDefect"]),
    ("--B1\r\nContent-Ty\r\n--B1--\r\n", ["MissingHeaderBodySeparatorDefect"]),
])
def test_mime_defects_quarantine_complete_measurement_prefix(case, sdk_http, ending, defects):
    sdk_http.multipart_end = ending
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and not public["passed"]
    assert record["raw_filename"] == live._QUARANTINE and not record["csv_roundtrip_verified"]
    part, = read(case.out / live._QUARANTINE)["csv_parts"]
    assert part["status"] == "parsed" and len(part["typed_rows"]) == 228
    assert part["raw_csv_utf8"].startswith(sdk_http.parts[0])
    for source in (record["schema"], read(case.out / live._MANIFEST)):
        assert source["envelope_complete"] is False and source["envelope_defects"] == defects
        assert source["csv_part_row_counts"] == [228]
        assert source["csv_part_sha256s"] == [sha256(part["raw_csv_utf8"].encode()).hexdigest()]


def _serve_csv_http_body(monkeypatch, sdk_http, framing, coding, ending, preloaded, *,
                         stream=False, raw_read=False, tamper=False):
    """Keep a valid multipart document intact while varying the outer HTTP evidence."""
    from io import BytesIO
    import requests

    body = f"--B1\r\nContent-Type: text/csv\r\n\r\n{sdk_http.parts[0]}\r\n--B1--\r\n".encode()
    if ending == "short-epilogue":
        # Leave the entire MIME document before the final, short Requests read.
        body += b" " * 32768
    prefix = b"{}" if framing == "advanced" else b""
    short = framing in ("short", "short-permissive")
    wire = _framed_json(prefix + body + (b"x" if short else b""),
                        "chunked" if framing == "chunked" else "fixed",
                        coding if coding in ("gzip", "deflate") else None, ending)
    content_type = sdk_http.content_type.encode()
    if coding == "unsupported":
        content_type += b"\r\nContent-Encoding: unsupported"
    wire = wire.replace(b"application/json", content_type, 1)
    if ending == "trailer-short":
        assert wire.endswith(b"Done: yes\r\n\r\n")
        wire = wire[:-2]
    if framing == "invalid-length":
        wire = wire.replace(b"Content-Length: ", b"Content-Length: invalid", 1)
    raw = _parsed_http_response(BytesIO(wire[:-1] if short else wire))
    raw.enforce_content_length = framing != "short-permissive"
    if prefix:
        assert raw.read(len(prefix)) == prefix
    if preloaded:
        # No parser witness survives a handoff of an already populated Requests cache.
        cached = requests.Response()
        cached.status_code, cached.encoding, cached.raw = 200, "utf-8", raw
        cached.headers.update(raw.headers)
        assert cached.content == body
    send = requests.adapters.HTTPAdapter.send
    if stream:
        session_request = requests.Session.request

        def stream_batch(session, *args, **kwargs):
            if sdk_http.calls == ["open"]:
                kwargs["stream"] = True
            return session_request(session, *args, **kwargs)

        monkeypatch.setattr(requests.Session, "request", stream_batch)

    def reply(sender, request, **kwargs):
        response = send(sender, request, **kwargs)
        if sdk_http.calls[-1] != "batch":
            return response
        if preloaded == "after-build":
            response = sender.build_response(request, raw)
            response._content, response._content_consumed = cached.content, True
            return response
        if preloaded:
            cached.request, cached.url = request, request.url
            return cached
        response = sender.build_response(request, raw)
        if raw_read:
            response._content, response._content_consumed = raw.read(decode_content=True), True
            assert response.content == body
        if tamper:
            # A different whitespace byte leaves the MIME structure and numbers intact.
            changed = response.content.replace(b",  ", b",\t ", 1)
            assert changed != body and len(changed) == len(body)
            response._content = changed
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    return body


@pytest.mark.parametrize("framing,coding,ending,preloaded,large", [
    ("fixed", coding, ending, False, False)
    for coding in ("gzip", "deflate") for ending in ("complete", "short", "sync")
] + [
    ("fixed", "gzip", ending, False, True) for ending in ("complete", "short")
] + [
    ("chunked", "identity", ending, preload, False)
    for ending in ("size-cut", "trailer-cut") for preload in (False, True)
] + [
    (framing, "identity", "complete", preload, False)
    for framing in ("fixed", "short-permissive", "advanced") for preload in (False, True, "after-build")
] + [
    ("fixed", "unsupported", "complete", False, False),
    ("invalid-length", "identity", "complete", False, False),
    ("short", "identity", "complete", False, False),
    ("chunked", "identity", "complete", False, False),
])
def test_csv_qualification_requires_complete_http_body(
        case, sdk_http, sdk_timer, monkeypatch, framing, coding, ending, preloaded, large):
    if large:
        header, rows = sdk_http.parts[0].split("\n", 1)
        sdk_http.parts[0] = header + "\n" + rows.replace(",", "," + " " * 48)
        assert len(sdk_http.parts[0]) > live._JSON_CAPTURE_LIMIT
    _serve_csv_http_body(monkeypatch, sdk_http, framing, coding, ending, preloaded)
    public, record = checked_sdk(case)
    complete = framing in ("fixed", "chunked") and ending == "complete" and coding != "unsupported"
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert live._billing(record)["matched"] is public["reconciled"] is True
    assert public["passed"] is record["csv_roundtrip_verified"] is complete
    if framing == "short" or (framing == "chunked" and not preloaded and not complete):
        # The parser itself refused delivery before the SDK could obtain a CSV.
        assert not record["response_received"]
        if framing == "chunked":
            _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
        return
    assert record["response_received"]
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert binding["envelope_complete"] is complete
        assert binding["envelope_defects"] == ([] if complete else ["IncompleteHttpResponseDefect"])
        assert binding["csv_part_row_counts"] == [228]
        assert binding["csv_part_sha256s"] == [sha256(sdk_http.parts[0].encode()).hexdigest()]
    if complete:
        assert record["raw_filename"] == live._CSV and len(record["rows"]) == 228
    else:
        assert record["raw_filename"] == live._QUARANTINE and not (case.out / live._CSV).exists()
        part, = read(case.out / live._QUARANTINE)["csv_parts"]
        assert part["status"] == "parsed" and part["raw_csv_utf8"] == sdk_http.parts[0]
        assert len(part["typed_rows"]) == 228
        counter = part["columns"].index("counter")
        assert [row[counter]["value"] for row in part["typed_rows"]] == list(range(228))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("framing,ending", [
    ("chunked", "size-cut"), ("chunked", "trailer-cut"), ("chunked", "trailer-short"),
    ("short", "short-epilogue"),
], ids=["chunk-cut", "chunk-blank", "chunk-short", "short-length"])
def test_late_csv_framing_error_quarantines_delivered_part(
        case, sdk_http, sdk_timer, monkeypatch, framing, ending, stream):
    body = _serve_csv_http_body(monkeypatch, sdk_http, framing, "identity", ending, False, stream=stream)
    delivered = bytearray()
    append = live._BodyCapture.append

    def observe(capture, chunk, **kwargs):
        if sdk_http.calls == ["open", "batch"]:
            delivered.extend(chunk)
        return append(capture, chunk, **kwargs)

    monkeypatch.setattr(live._BodyCapture, "append", observe)
    public, record = checked_sdk(case)
    assert body.startswith(delivered) and delivered.startswith(body.rstrip(b" "))
    assert live._billing(record)["matched"] is public["reconciled"] is True
    _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert binding["envelope_complete"] is False
        assert binding["envelope_defects"] == ["IncompleteHttpResponseDefect"]
    reader = case.fake._last_csv_reader
    assert reader.visited == 0 and reader._raw_buffer is None


@pytest.mark.parametrize("mode,coding", [
    ("epilogue-cut", "identity"), ("cut", "identity"), ("cut", "gzip"), ("cut", "deflate"),
])
def test_short_fixed_length_csv_quarantines_buffered_tail(
        case, sdk_http, sdk_timer, monkeypatch, mode, coding):
    from io import BytesIO
    import requests
    import zlib

    original = sdk_http.parts[0].encode()
    mime = b"--B1\r\nContent-Type: text/csv\r\n\r\n" + original + b"\r\n--B1--\r\n"
    head = b"HTTP/1.1 200 OK\r\nContent-Type: multipart/mixed; boundary=B1\r\nConnection: close\r\n"
    if coding != "identity":
        head += b"Content-Encoding: " + coding.encode() + b"\r\n"
        encoded = zlib.compress(mime, wbits=31 if coding == "gzip" else 15)
    else:
        encoded = mime
    if mode == "epilogue-cut":
        head += b"Content-Length: %d\r\n" % (len(encoded) + 1)
        payload = encoded
    else:
        head += b"Content-Length: %d\r\n" % len(encoded)
        payload = encoded[:-2]
    wire = head + b"\r\n" + payload
    raw_holder = []
    send = requests.adapters.HTTPAdapter.send

    def reply(sender, request, **kwargs):
        response = send(sender, request, **kwargs)
        if sdk_http.calls[-1] != "batch":
            return response
        raw = _parsed_http_response(BytesIO(wire))
        raw_holder.append(raw)
        return sender.build_response(request, raw)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert len(raw_holder) == 1 and len(raw_holder[0]._decoded_buffer) > 0
    assert live._billing(record)["matched"] is public["reconciled"] is True
    assert not public["passed"] and not record["response_received"] and not record["rows"]
    assert record["raw_filename"] == live._QUARANTINE
    _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
    saved = read(case.out / live._QUARANTINE)
    part, = saved["csv_parts"]
    assert part["raw_csv_utf8"].encode() == original
    assert part["raw_csv_sha256"] == sha256(original).hexdigest()
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert binding["envelope_complete"] is False
        assert "IncompleteHttpResponseDefect" in binding["envelope_defects"]
        assert binding["csv_part_count"] == 1
        assert binding["csv_part_sha256s"] == [sha256(original).hexdigest()]


def test_decoded_residual_respects_size_limit_and_non_mutation():
    import urllib3

    buf = urllib3.response.BytesQueueBuffer()
    buf.put(b"abc")
    buf.put(b"def")
    raw = SimpleNamespace(_decoded_buffer=buf)
    assert live._decoded_residual(raw, limit=6) == b"abcdef"
    assert live._decoded_residual(raw, limit=5) is None
    assert len(buf) == 6 and buf.get_all() == b"abcdef"


def test_capture_overflow_binds_entire_stream_including_prefix():
    suffix = b" " * (1 << 20) + b"{}"
    response = SimpleNamespace(_content=suffix, _content_consumed=True)
    capture = live._BodyCapture(response)
    capture.append(b"{}")
    capture.append(suffix)
    assert capture.capture_overflow and not capture.captured
    capture.finish()
    assert capture.complete and capture.buffered is None
    assert live._complete_local_body(response, capture) is None
    response._content = b"{}" + suffix
    assert capture.total_bytes == len(response._content)
    assert capture.total_sha256 == sha256(response._content).hexdigest()
    assert live._complete_local_body(response, capture) == (response._content, None)


@pytest.mark.parametrize("coding", ["identity", "gzip"])
@pytest.mark.parametrize("raw_read", [False, True], ids=["stream", "raw"])
@pytest.mark.parametrize("size,tamper", [
    (1_048_575, False), (1_048_576, False), (1_048_577, False), (1_048_577, True),
])
def test_csv_cache_agreement_at_capture_limit(
        case, sdk_http, sdk_timer, monkeypatch, coding, raw_read, size, tamper):
    # Distribute the padding among numeric fields, keeping all 228 measurements.
    text, = sdk_http.parts
    header, rows = text.split("\n", 1)
    width = len(b"--B1\r\nContent-Type: text/csv\r\n\r\n\r\n--B1--\r\n") + len(text.encode())
    places, extra = divmod(size - width, rows.count(","))
    rows = rows.replace(",", "," + " " * places).replace(",", ", ", extra)
    sdk_http.parts[0] = header + "\n" + rows
    body = _serve_csv_http_body(monkeypatch, sdk_http, "fixed", coding, "complete", False,
                                stream=True, raw_read=raw_read, tamper=tamper)
    assert len(body) == size
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert live._billing(record)["matched"] is public["reconciled"] is True
    assert public["passed"] is record["csv_roundtrip_verified"] is (not tamper)
    cached = sdk_http.parts[0].replace(",  ", ",\t ", 1) if tamper else sdk_http.parts[0]
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert binding["envelope_complete"] is (not tamper)
        assert binding["envelope_defects"] == (["IncompleteHttpResponseDefect"] if tamper else [])
        assert binding["csv_part_row_counts"] == [228]
        assert binding["csv_part_sha256s"] == [sha256(cached.encode()).hexdigest()]
    if tamper:
        assert record["raw_filename"] == live._QUARANTINE
    else:
        assert record["raw_filename"] == live._CSV and len(record["rows"]) == 228


@pytest.mark.parametrize("stage", ["transport", "capture"])
def test_csv_http_defect_survives_interrupted_capture(case, sdk_http, sdk_timer, monkeypatch, stage):
    _serve_csv_http_body(monkeypatch, sdk_http, "fixed", "gzip", "sync", False)
    observed = live._SdkCsvReader.observe_response
    checks = []

    def observe(reader, response, *, transport_complete=None):
        if transport_complete is not None:
            checks.append((live._watchdog_active(), transport_complete))
            if stage == "transport" and live._watchdog_active():
                _fire_sdk_alarm()
        observed(reader, response, transport_complete=transport_complete)

    def interrupt(reader, response):
        assert stage == "capture" and response._content_consumed
        _fire_sdk_alarm()

    monkeypatch.setattr(live._SdkCsvReader, "observe_response", observe)
    monkeypatch.setattr(live._SdkCsvReader, "capture_response", interrupt)
    public, record = checked_sdk(case)
    assert checks == ([(True, False), (False, False)] if stage == "transport" else [(True, False)])
    assert public["reconciled"] and record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
    assert record["schema"]["envelope_complete"] is False
    assert record["schema"]["envelope_defects"] == ["IncompleteHttpResponseDefect"]


def test_missing_mime_boundary_records_defects_and_clears_body(case, sdk_http):
    sdk_http.content_type = "multipart/mixed"
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and not public["passed"]
    assert case.fake._last_csv_reader._raw_multipart is None
    assert record["raw_filename"] == live._QUARANTINE and not record["schema"]["envelope_complete"]
    assert "NoBoundaryInMultipartDefect" in record["schema"]["envelope_defects"]
    assert read(case.out / live._QUARANTINE)["csv_parts"] == []


@pytest.mark.parametrize("declaration,defect", [
    ("boundary", "InvalidHeaderDefect"), ("envelope", "DuplicateContentTypeDefect"),
    ("http", "DuplicateContentTypeDefect"), ("http-joined", "DuplicateContentTypeDefect"),
    ("plain-first", "DuplicateContentTypeDefect"),
    ("csv-first", "DuplicateContentTypeDefect"), ("plain-only", "DuplicateContentTypeDefect"),
    ("encoding", "DuplicateHeaderDefect"), ("disposition", "DuplicateHeaderDefect"),
    ("filename", "InvalidHeaderDefect"),
])
def test_ambiguous_mime_preserves_only_declared_measurements(case, sdk_http, monkeypatch, declaration, defect):
    expected = sdk_http.parts.copy()
    if declaration == "boundary":
        sdk_http.content_type += "; boundary=B2"
    elif declaration == "envelope":
        sdk_http.content_type += "\r\nContent-Type: text/plain"
    elif declaration.startswith("http"):
        import requests

        send = requests.adapters.HTTPAdapter.send

        def duplicate(*args, **kwargs):
            reply = send(*args, **kwargs)
            if sdk_http.calls[-1] == "batch":
                values = ["text/plain", reply.headers["Content-Type"]]
                reply.raw = SimpleNamespace(headers=SimpleNamespace(getlist=lambda key: values))
                if declaration == "http-joined":
                    reply.headers["Content-Type"] = ", ".join(values)
            return reply

        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", duplicate)
    else:
        headers = {
            "plain-first": "Content-Type: text/plain\r\nContent-Type: text/csv",
            "csv-first": "Content-Type: text/csv\r\nContent-Type: text/plain",
            "plain-only": "Content-Type: text/plain\r\nContent-Type: text/plain",
            "encoding": "Content-Transfer-Encoding: 7bit\r\nContent-Transfer-Encoding: 8bit",
            "disposition": "Content-Disposition: inline\r\nContent-Disposition: attachment",
            "filename": "Content-Disposition: attachment; filename=A; filename=B",
        }[declaration]
        payload = CANARY
        if "text/csv" in headers:
            payload = case.fake.response.iloc[:1].to_csv(index=False)
            expected.append(payload)
        sdk_http.multipart_end = f"--B1\r\n{headers}\r\nX-Note: {CANARY}\r\n\r\n{payload}\r\n--B1--\r\n"
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "batch", "stop"]
    assert record["raw_filename"] == live._QUARANTINE
    parts = read(case.out / live._QUARANTINE)["csv_parts"]
    assert [part["raw_csv_utf8"] for part in parts] == expected
    for source in (record["schema"], read(case.out / live._MANIFEST)):
        assert source["envelope_complete"] is False and source["envelope_defects"] == [defect]
        assert source["csv_part_sha256s"] == [sha256(text.encode()).hexdigest() for text in expected]
    changed = dict(record, schema=dict(record["schema"], envelope_defects=[CANARY]))
    with pytest.raises(ValueError, match="invalid MIME envelope evidence"):
        live._verify_quarantine((case.out / live._QUARANTINE).read_bytes(), changed)


@pytest.mark.parametrize("parameter,accepted", [
    ("boundary=B1", True), ('boundary="B1"', True), ("BOUNDARY=B1", False), ("boundary = B1", False),
    ('boundary=B1; name="a,b; boundary=x"', True),
])
def test_structured_mime_boundary_preserves_csv_before_sdk_parse(case, sdk_http, parameter, accepted):
    sdk_http.content_type = "multipart/mixed; " + parameter
    public, record = checked_sdk(case)
    assert public["passed"] is accepted and sdk_http.calls == ["open", "batch", "stop"]
    assert case.fake._last_csv_reader._raw_multipart is None
    for source in (record["schema"], read(case.out / live._MANIFEST)):
        assert source["envelope_complete"] is True and source["envelope_defects"] == []
        assert source["csv_part_sha256s"] == [sha256(sdk_http.parts[0].encode()).hexdigest()]
    if not accepted:
        part, = read(case.out / live._QUARANTINE)["csv_parts"]
        assert part["status"] == "inspection_failed" and part["raw_csv_utf8"] == sdk_http.parts[0]


@pytest.mark.parametrize("headers,defect", [
    ("Content-Type: text/csv; charset=utf-8; Charset=utf-8", "InvalidHeaderDefect"),
    ("Content-Type: text/plain\r\nContent-Type: text/csv; name=A; NAME=B", "InvalidHeaderDefect"),
    ('Content-Type: text/csv\r\nContent-Disposition: inline; filename="a;b"; FileName=b', "InvalidHeaderDefect"),
    ("Content-Type: text/csv\r\nContent-Disposition: inline\r\n"
     "Content-Disposition: attachment; filename=A; FILENAME=B", "InvalidHeaderDefect"),
    ("Content-Type: text/plain\r\nContent-Type: text/csv\r\n"
     "Content-Transfer-Encoding: quoted-printable", "UnsupportedTransferEncodingDefect"),
])
def test_mime_checks_every_header_instance(case, sdk_http, headers, defect):
    source = sdk_http.parts.pop()
    sdk_http.multipart_end = f"--B1\r\n{headers}\r\n\r\n{source}\r\n--B1--\r\n"
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "batch", "stop"]
    part, = read(case.out / live._QUARANTINE)["csv_parts"]
    assert part["raw_csv_utf8"] == source
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert not binding["envelope_complete"] and defect in binding["envelope_defects"]


@pytest.mark.parametrize("parameters,expected,invalid", [
    ('(note; (nested)) boundary (field) = "a(b)\\1"', {"a(b)1"}, False),
    ('(note; (nested)) boundary (field) = "a(b)\\1  "', {"a(b)1"}, True),
    ('boundary="B1\t"', {"B1"}, True),
    ('boundary="B1@2"', {"B1@2"}, True),
    ('boundary="B 1"', {"B 1"}, False),
    ("boundary*=us-ascii''B1%0D%0A", set(), True),
    ("BOUNDARY*1*=%31;\r\n boundary*0*=utf-8'en'%42", {"B1"}, False),
    ("boundary*0*=utf-8''B; boundary*1=1; boundary*2*=%58", {"B1X"}, False),
    ("boundary=b1; Boundary*=us-ascii''B%31; boundary*0=B; boundary*1=2", {"b1", "B1", "B2"}, True),
    ("boundary=X; boundary*1=B1", {"X"}, True),
    ("boundary=X; boundary*0=B; boundary*2=1", {"X"}, True),
    ("boundary=X; boundary*00=B; boundary*01=1", {"X"}, True),
    ("boundary*0=B; BOUNDARY*0=B; boundary*1=1", {"B1"}, True),
    ("boundary*0*=utf-8''B; boundary*1*=%31; Boundary*1*=%31", {"B1"}, True),
    ("boundary*0=B; boundary*1=1; boundary*1*=1", set(), True),
    ('boundary*0=B; BOUNDARY*0="B"; boundary*1=1', set(), True),
    ("boundary=X; boundary*0=B; BOUNDARY*0=C; boundary*1=1", {"X"}, True),
    ("boundary=X; boundary*=utf-8''%GG", {"X"}, True),
    ("boundary=X; boundary*0*=utf-8''B; boundary*1*=%3", {"X"}, True),
    ("boundary=X; boundary*=utf-8''%FF", {"X"}, True),
    ("boundary=X; boundary*=utf-8'B1", {"X"}, True),
])
def test_raw_mime_boundary_candidates(parameters, expected, invalid):
    message = live.message_from_string(f"Content-Type: multipart/mixed; {parameters}\r\n\r\n",
                                       policy=live.mime_policy.default)
    defects = set()
    assert live._outer_boundaries(message, defects) == expected
    assert defects == ({"InvalidHeaderDefect"} if invalid else set())


@pytest.mark.parametrize("boundary,valid", [
    ("B 1", True), ("A" * 70, True), ("A" * 71, False),
    ("B1 ", False), ("B1\t", False), ("B@1", False),
])
def test_outer_mime_boundary_validated_before_trimming(case, sdk_http, boundary, valid):
    source = sdk_http.parts.pop()
    marker = "--" + boundary.rstrip()
    sdk_http.content_type = f'multipart/mixed; boundary="{boundary}"'
    sdk_http.multipart_end = f"{marker}\r\nContent-Type: text/csv\r\n\r\n{source}\r\n{marker}--\r\n"
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and public["passed"] is valid
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert binding["envelope_complete"] is valid
        assert ("InvalidHeaderDefect" in binding["envelope_defects"]) is (not valid)
        assert binding["csv_part_sha256s"] == [sha256(source.encode()).hexdigest()]
    if not valid:
        raw = (case.out / live._QUARANTINE).read_bytes()
        part, = json.loads(raw)["csv_parts"]
        assert part["raw_csv_utf8"] == source
        changed = dict(record, schema=dict(record["schema"], envelope_complete=True, envelope_defects=[]))
        with pytest.raises(ValueError, match="changed part schema"):
            _replay_rehashed_trace(case, changed)


@pytest.mark.parametrize("parameters,ambiguous", [
    ("boundary=B2; boundary*0=B; boundary*1=1", False),
    ("boundary=B2; boundary*0=B; boundary*1=1; BOUNDARY*1=1; BOUNDARY*0=B", False),
    ("boundary*0=B; boundary*1=1; boundary*0=B; boundary*1=1", False),
    ("boundary=B1; boundary*0=B; boundary*1=2; Boundary*0=B; Boundary*1=2", True),
    ("boundary*0*=utf-8''B; boundary*1*=%31; boundary=B2", False),
    ("boundary*1=2; boundary=B1", False),
    ("boundary=B1; boundary*0=B; boundary*1=2", True),
    ("boundary*0=B; boundary*1=1\r\nContent-Type: multipart/mixed; boundary*0=B; boundary*1=2", True),
])
def test_continued_mime_boundary_recovery(case, sdk_http, parameters, ambiguous):
    sdk_http.content_type = "multipart/mixed; " + parameters
    if ambiguous:
        sdk_http.multipart_end += f"--B2\r\nContent-Type: text/csv\r\n\r\n{CANARY}\r\n--B2--\r\n"
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "batch", "stop"]
    expected = [] if ambiguous else sdk_http.parts
    parts = read(case.out / live._QUARANTINE)["csv_parts"]
    assert [part["raw_csv_utf8"] for part in parts] == expected
    for source in (record["schema"], read(case.out / live._MANIFEST)):
        assert not source["envelope_complete"] and "InvalidHeaderDefect" in source["envelope_defects"]
        assert ("AmbiguousBoundaryDefect" in source["envelope_defects"]) is ambiguous
        assert source["csv_part_sha256s"] == [sha256(text.encode()).hexdigest() for text in expected]
    changed = dict(record["schema"], csv_part_sha256s=["a" * 64] if ambiguous else [])
    with pytest.raises(ValueError, match="changed CSV part evidence"):
        live._verify_quarantined_parts(parts, changed, record["response_received"])
    with pytest.raises(ValueError, match="changed part schema"):
        _replay_rehashed_trace(case, dict(record, schema=changed))


@pytest.mark.parametrize("parameters,valid", [
    ("filename*1*=cd;\r\n filename*0*=utf-8''a%62", True),
    ('filename="a;b(c)\\"d"', True),
    ("filename*=utf-8''ab; filename*1*=cd", False),
    ("filename*0*=utf-8''cd; FILENAME*=utf-8''ab", False),
    ("filename*=utf-8''ab; filename*=utf-8''cd", False),
    ("filename*0=ab; filename*01=cd", False),
    ("filename*=utf-8''%ZZ", False),
])
def test_following_mime_note_never_erases_csv(case, sdk_http, parameters, valid):
    sdk_http.multipart_end = ("--B1\r\nContent-Type: text/plain\r\n"
                              f"Content-Disposition: attachment; {parameters}\r\n\r\n{CANARY}\r\n--B1--\r\n")
    public, record = checked_sdk(case)
    assert public["passed"] is valid and sdk_http.calls == ["open", "batch", "stop"]
    schema = record["schema"]
    assert schema["envelope_complete"] is valid
    assert schema["csv_part_sha256s"] == [sha256(sdk_http.parts[0].encode()).hexdigest()]
    if not valid:
        assert "InvalidHeaderDefect" in schema["envelope_defects"]
        part, = read(case.out / live._QUARANTINE)["csv_parts"]
        assert part["status"] == "parsed" and part["raw_csv_utf8"] == sdk_http.parts[0]


def test_mime_structured_header_exception_is_local(monkeypatch):
    policy = type(live.mime_policy.default)
    parse = policy.header_fetch_parse

    def fail_disposition(self, name, raw):
        if name.lower() == "content-disposition":
            raise TypeError(CANARY)
        return parse(self, name, raw)

    monkeypatch.setattr(policy, "header_fetch_parse", fail_disposition)
    reader = live._SdkCsvReader()
    reader.capture_response(SimpleNamespace(
        headers={"Content-Type": "multipart/mixed; boundary=B1"},
        text=("--B1\r\nContent-Type: text/csv\r\n\r\na\n1\r\n"
              f"--B1\r\nContent-Type: text/plain\r\nContent-Disposition: inline\r\n\r\n{CANARY}\r\n"
              "--B1\r\nContent-Type: text/csv\r\n\r\nb\n2\r\n--B1--\r\n")))
    assert reader.extracted and reader.envelope_defects == ["InvalidHeaderDefect"]
    assert [part["raw_csv_utf8"] for part in reader.parts] == ["a\n1", "b\n2"]


@pytest.mark.parametrize("site", ["parameter", "signal", "header", "fields", "swallowed", "translated"])
def test_mime_timeout_releases_before_local_recovery(case, sdk_http, monkeypatch, site):
    sdk_http.multipart_end = ("--B1\r\nContent-Type: text/plain\r\n"
                              f"Content-Disposition: attachment; filename=note\r\n\r\n{CANARY}\r\n--B1--\r\n")
    attempts = []

    def inspect():
        armed = signal.getitimer(signal.ITIMER_REAL)[0] > 0
        attempts.append((sdk_http.calls.copy(), armed))
        if len(attempts) == 1:
            if site in ("signal", "swallowed", "translated"):
                assert armed and callable(signal.getsignal(signal.SIGALRM))
                signal.raise_signal(signal.SIGALRM)
                pytest.fail("SDK alarm did not interrupt extraction")
            raise TimeoutError(CANARY)

    if site in ("header", "swallowed", "translated"):
        policy = type(live.mime_policy.default)
        parse = policy.header_fetch_parse

        def fetch(self, name, raw):
            if name.lower() == "content-disposition":
                try:
                    inspect()
                except TimeoutError:
                    # A nested parser can consume the signal or replace its exception.
                    if site == "translated":
                        raise ValueError(CANARY) from None
                    if site != "swallowed":
                        raise
            return parse(self, name, raw)

        monkeypatch.setattr(policy, "header_fetch_parse", fetch)
    elif site == "fields":
        fields = live._header_fields

        def split(raw, *args, **kwargs):
            if "filename=note" in raw:
                inspect()
            return fields(raw, *args, **kwargs)

        monkeypatch.setattr(live, "_header_fields", split)
    else:
        value = live._mime_parameter_value

        def decode(sections):
            if sections[0][-1] == "note":
                inspect()
            return value(sections)

        monkeypatch.setattr(live, "_mime_parameter_value", decode)
    monkeypatch.setattr(live._SdkCsvReader, "read_csv", lambda *a: pytest.fail("CSV parse after timeout"))
    public, record = checked_sdk(case)
    assert attempts == [(["open", "batch"], True), (["open", "batch", "stop"], False)]
    assert record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    part, = _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
    assert part["parse_error"] == "TimeoutError"
    with pytest.raises(ValueError, match="invalid CSV failure"):
        live._verify_quarantined_parts([dict(part, parse_error="_WatchdogTimeout")], record["schema"], False)
    diagnostic = dict(record["interruption"]["diagnostic"], error_class="UnexpectedError")
    with pytest.raises(ValueError, match="invalid event sequence"):
        _replay_rehashed_trace(case, dict(record, interruption=dict(record["interruption"], diagnostic=diagnostic)))


def test_watchdog_timeout_uses_frozen_diagnostic_class():
    alarm = live._WatchdogTimeout(CANARY)
    for exc in (alarm, live._ProviderFailure(alarm)):
        assert live._error_class(exc) == "TimeoutError"
        event = live._event(exc, "request", .125)
        assert bridge_replay.validate_interruption("B1", event).diagnostic["error_class"] == "TimeoutError"
        assert CANARY not in str(event)


@pytest.mark.parametrize("error", [TimeoutError, live._WatchdogTimeout])
def test_capture_fallbacks_propagate_timeout(case, sdk_timer, monkeypatch, error):
    def interrupt(*args, **kwargs):
        assert live._watchdog_active()
        raise error(CANARY)

    monkeypatch.setattr(live, "_verify_numeric_csv", interrupt)
    monkeypatch.setattr(live, "_csv_surplus", interrupt)
    message = live._mime_message("Content-Type: text/csv; charset=utf-8\r\n\r\nx", set())
    payload = SimpleNamespace(decode=interrupt)

    class Text(str):
        def encode(self, encoding):
            return payload

    message.get_payload = lambda: Text("x")
    operations = (
        lambda: live._frame_csv(SimpleNamespace(to_csv=interrupt), {}, index=False),
        lambda: live._quarantined_part(live._csv_part(0, "x\n1\n")),
        lambda: live._lossless_frame(b"", None, {}),
        lambda: live._csv_roundtrip_verified(b"", dict(raw_filename=live._CSV)),
        lambda: live._mime_csv_payloads(message, set()),
    )
    for operation in operations:
        with pytest.raises(live._ProviderFailure) as failure:
            case.fake.call(operation)
        assert failure.value.fields["error_class"] == "TimeoutError"


@pytest.mark.parametrize("site,error", [
    ("serialize", ValueError), ("serialize", TimeoutError), ("verify", ValueError),
    ("verify", TimeoutError), ("roundtrip", TimeoutError), ("finalize", TimeoutError), ("width", TimeoutError),
])
def test_disarmed_capture_keeps_typed_sdk_part(case, sdk_http, monkeypatch, site, error):
    owner, name = {"serialize": (pd.DataFrame, "to_csv"), "width": (live, "_csv_surplus"),
                   "finalize": (live._SdkCsvReader, "finalize_custody")}.get(site, (live, "_verify_numeric_csv"))
    original, faults = getattr(owner, name), []

    def fail(*args, **kwargs):
        if "stop" in sdk_http.calls and (site != "roundtrip" or kwargs.get("frame") is None):
            faults.append(signal.getitimer(signal.ITIMER_REAL))
            if site == "width":
                # Disk replay checks the width of every successfully parsed part.
                monkeypatch.setattr(owner, name, original)
            raise error(CANARY)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, fail)
    public, record = checked_sdk(case)
    assert faults == [(0., 0.)] and sdk_http.calls == ["open", "batch", "stop"]
    assert case.fake.calls[-2:] == ["account", "history"] and public["reconciled"]
    assert not public["passed"] and record["response_received"] and record["schema"]["quarantined"]
    assert record["raw_filename"] == live._QUARANTINE and not record["csv_roundtrip_verified"]
    if error is TimeoutError:
        assert record["capture_interrupted"] and record["local_errors"]["capture"]["error_class"] == "TimeoutError"
    manifest = read(case.out / live._MANIFEST)
    for binding in (record["schema"], manifest):
        assert binding["csv_part_row_counts"] == [228]
        assert binding["csv_part_sha256s"] == [sha256(sdk_http.parts[0].encode()).hexdigest()]
    part, = read(case.out / live._QUARANTINE)["csv_parts"]
    assert part["raw_csv_utf8"] == sdk_http.parts[0] and len(part["typed_rows"]) == 228
    if site == "roundtrip":
        for filename in (live._CSV, live._QUARANTINE):
            assert manifest["sha256"][filename] == sha256((case.out / filename).read_bytes()).hexdigest()
        (case.out / live._CSV).write_bytes(b"changed")
        with pytest.raises(ValueError, match="synced CSV|custody"):
            live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)


@pytest.mark.parametrize("filename,error", [(live._CSV, TimeoutError), (live._QUARANTINE, OSError)])
def test_raw_sync_fault_never_certifies_capture(case, sdk_http, monkeypatch, filename, error):
    if filename == live._QUARANTINE:
        sdk_http.multipart_end = ""
    target, sync = case.out / filename, os.fsync

    def fail(fd):
        if target.exists() and os.path.samestat(target.stat(), os.fstat(fd)):
            raise error("unsynced raw file")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(error, match="unsynced raw file"):
        case.run()
    assert sdk_http.calls == ["open", "batch", "stop"] and case.fake.calls[-2:] == ["account", "history"]
    assert not (case.out / live._MANIFEST).exists() and not (case.root / "transition-1.json").exists()
    assert read(case.root / "transition-0.json")["state"]["gross_reserved"] == 90
    with pytest.raises(ValueError, match="transitions"):
        live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)


def _fire_sdk_alarm():
    """Deliver the installed handler synchronously after a mock one-shot expiry."""
    signal.setitimer(signal.ITIMER_REAL, 0.)
    signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
    pytest.fail("watchdog handler did not raise")


def test_sdk_csv_reader_rechecks_alarm_before_touching_stream(case, sdk_timer):
    reads = []

    def after_parser():
        with pytest.raises(TimeoutError):
            _fire_sdk_alarm()
        stream = SimpleNamespace(getvalue=lambda: reads.append(True))
        live._SdkCsvReader().read_csv(stream)

    with pytest.raises(live._ProviderFailure) as failure:
        case.fake.call(after_parser)
    assert failure.value.fields["error_class"] == "TimeoutError"
    assert not reads and not live._watchdog_active()


@pytest.mark.parametrize("stage,outcome", [
    ("open", "return"), ("batch", "return"), ("batch", "translate"),
    ("batch", "interrupt"), ("stop", "return"), ("batch", "normal"),
])
def test_sdk_alarm_survives_library_boundary(case, sdk_http, sdk_timer, monkeypatch, stage, outcome):
    from causalchamber.lab.chamber import Batch

    owner, name = {"open": (case.fake._lab, "new_session"), "batch": (Batch, "submit"),
                   "stop": (Session, "stop")}[stage]
    original, alarms = getattr(owner, name), []

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        if outcome != "normal":
            try:
                _fire_sdk_alarm()
            except TimeoutError:
                alarms.append(live._watchdog_fired())
                if outcome == "translate":
                    raise LabError(503, CANARY, "req_1", "scheduler_1") from None
                if outcome == "interrupt":
                    raise KeyboardInterrupt(CANARY) from None
        return result

    monkeypatch.setattr(owner, name, wrapped)
    public, record = checked_sdk(case)
    assert not live._watchdog_fired() and not live._watchdog_active()
    assert sdk_http.calls == (["open", "stop"] if stage == "open" else ["open", "batch", "stop"])
    if outcome == "normal":
        assert not alarms and public["passed"] and record["interruption"] is None
        return
    assert alarms == [True] and not public["passed"]
    diagnostic = record["interruption"]["diagnostic"]
    assert diagnostic["error_class"] == ("KeyboardInterrupt" if outcome == "interrupt" else "TimeoutError")
    assert diagnostic["http_status"] is None and not any(diagnostic["private"].values())
    if stage != "stop":
        assert record["close_interruption"] is None
    if stage == "open":
        assert record["t_open"] is not None and record["recovery_observation"] is None
    elif stage == "batch":
        _check_failed_parts(case, sdk_http, public, record, ["parsed"])
    else:
        assert record["close_interruption"] == record["interruption"]


@pytest.mark.parametrize("fault", [
    "none", "already_fired", "inspection", "swallowed", "translated", "arming", "timeout", "replacement",
])
def test_known_cleanup_alarm_during_fallback_keeps_one_stop(case, sdk_http, sdk_timer, monkeypatch, fault):
    fake = case.fake
    fake.close = .25
    utc, read_timer, stop = fake.utc_now, signal.getitimer, fake.stop
    entries = []

    def inspect(which):
        monkeypatch.setattr(signal, "getitimer", read_timer)
        if fault == "inspection":
            _fire_sdk_alarm()
        if fault in ("swallowed", "translated"):
            try:
                _fire_sdk_alarm()
            except TimeoutError:
                if fault == "translated":
                    raise RuntimeError(CANARY) from None
                return 1., 0.  # An obsolete reading cannot clear a delivered alarm.
        if fault in ("arming", "timeout"):
            sdk_timer.expiry = 0.
        return read_timer(which)

    def fail_utc():
        fake.utc_now = utc
        monkeypatch.setattr(signal, "getitimer", inspect)
        if fault in ("already_fired", "replacement"):
            with pytest.raises(TimeoutError):
                _fire_sdk_alarm()
        raise ValueError(CANARY)

    def arm():
        if len(sdk_timer.cleanup) == 1:
            fake.utc_now = fail_utc
        elif len(sdk_timer.cleanup) == 2:
            if fault in ("arming", "replacement"):
                _fire_sdk_alarm()
            if fault == "timeout":
                raise TimeoutError(CANARY)

    def release():
        entries.append((read_timer(signal.ITIMER_REAL)[0], live._watchdog_fired()))
        return stop()

    sdk_timer.on_cleanup, fake.stop = arm, release
    public, record = checked_sdk(case)
    assert fake._cleanup_attempted and sdk_http.calls == ["open", "batch", "stop"]
    assert entries == [(6. if fault == "none" else 1., False)]
    assert not public["reconciled"] and not public["passed"] and record["close_interruption"] is None
    assert record["local_errors"]["close_invoke_utc"]["error_class"] == (
        "ValueError" if fault == "none" else "TimeoutError")


@pytest.mark.parametrize("failure", [OSError, RuntimeError])
@pytest.mark.parametrize("fallback", [False, True])
def test_cleanup_timer_installation_failure_is_terminal(case, sdk_http, sdk_timer, fallback, failure):
    fake = case.fake
    utc = fake.utc_now

    def fail_utc():
        fake.utc_now = utc
        sdk_timer.expiry = 0.
        raise ValueError(CANARY)

    def arm():
        if fallback and len(sdk_timer.cleanup) == 1:
            fake.utc_now = fail_utc
            return
        raise failure(CANARY)

    sdk_timer.on_cleanup = arm
    public, record = checked_sdk(case)
    assert sdk_timer.cleanup == ([6., 1.] if fallback else [6.])
    assert fake._cleanup_attempted and sdk_http.calls == ["open", "batch"]
    assert not public["passed"] and not public["reconciled"]
    assert record["close_interruption"]["diagnostic"]["error_class"] == failure.__name__


@pytest.mark.parametrize("stage", ["delay", "raw", "combined"])
def test_early_csv_alarm_recovers_one_local_copy_after_release(case, sdk_http, sdk_timer, monkeypatch, stage):
    import requests

    send = requests.adapters.HTTPAdapter.send
    capture = live._SdkCsvReader.capture_response
    lookup = requests.structures.CaseInsensitiveDict.__getitem__
    reads, alarms = [], []

    def interrupt(site):
        if site == stage and not alarms:
            assert live._watchdog_active() and reader._observed_response is reply
            assert reply._content_consumed and reply._content == payload
            alarms.append(site)
            _fire_sdk_alarm()

    class Body:
        def stream(self, *args, **kwargs):
            reads.append(sdk_http.calls.copy())
            yield payload

        @property
        def headers(self):
            interrupt("raw")
            if stage == "raw":
                assert not live._watchdog_active()
                raise ValueError(CANARY)
            return {}

    def local_reply(*args, **kwargs):
        nonlocal reply, payload, reader
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open", "batch"]:
            reply, payload, reader = response, response._content, case.fake._last_csv_reader
            response._content, response._content_consumed, response.raw = False, False, Body()
        return response

    def delayed(self, response):
        interrupt("delay")
        return capture(self, response)

    def combined(headers, key):
        if reply is not None and headers is reply.headers and key.lower() == "content-type":
            interrupt("combined")
        return lookup(headers, key)

    reply = payload = reader = None
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", local_reply)
    monkeypatch.setattr(live._SdkCsvReader, "capture_response", delayed)
    monkeypatch.setattr(requests.structures.CaseInsensitiveDict, "__getitem__", combined)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pytest.fail("unexpected CSV parse"))
    public, record = checked_sdk(case)
    assert reads == [["open", "batch"]] and alarms == [stage]
    assert reader._observed_response is reader._raw_pending is reader._raw_buffer is reader._raw_multipart is None
    part, = _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
    assert part["parse_error"] == record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"


@pytest.mark.parametrize("first", ['text/plain; junk="a', "text/plain; (bad", 'text/plain; charset=utf-16; junk="a'])
@pytest.mark.parametrize("after_raw", [False, None, True], ids=["before", "lookup", "after"])
def test_header_view_alarm_preserves_csv_and_single_raw_lookup(
        case, sdk_http, sdk_timer, monkeypatch, first, after_raw):
    import requests

    send, check = requests.adapters.HTTPAdapter.send, live._check_watchdog
    fields = [first, sdk_http.content_type]
    reads, lookups, alarms = [], [], []

    class Combined(dict):
        def get(self, name, default=None):
            if name == "Content-Type":
                lookups.append(("combined", live._watchdog_active()))
            return super().get(name, default)

    def getlist(name):
        assert name == "Content-Type"
        lookups.append(("raw", live._watchdog_active()))
        return fields

    class Raw:
        @property
        def getlist(self):
            if after_raw is None and not alarms:
                alarms.append(True)
                _fire_sdk_alarm()
            return getlist

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open", "batch"]:
            payload = response._content

            def stream(*args, **kwargs):
                reads.append(True)
                yield payload

            response.headers = Combined({"Content-Type": ", ".join(fields)})
            response.encoding = requests.utils.get_encoding_from_headers({"content-type": first})
            response._content, response._content_consumed = False, False
            response.raw = SimpleNamespace(stream=stream, headers=Raw())
        return response

    def interrupt():
        if after_raw is not None and not alarms and len(lookups) == 1 + int(after_raw):
            alarms.append(True)
            _fire_sdk_alarm()
        check()

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    monkeypatch.setattr(live, "_check_watchdog", interrupt)
    public, record = checked_sdk(case)
    assert reads == alarms == [True] and lookups == [("combined", True), ("raw", bool(after_raw))]
    part, = _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
    assert part["parse_error"] == record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert "DuplicateContentTypeDefect" in record["schema"]["envelope_defects"]


@pytest.mark.parametrize("interrupted", [False, True])
def test_conflicting_outer_charset_preserves_buffered_csv_in_quarantine(frame, interrupted):
    import linecache
    import sys

    reader = live._SdkCsvReader()
    fields = ['text/plain; charset=utf-16; junk="a', "multipart/mixed; boundary=B1"]
    payload = frame.to_csv(index=False)
    body = f"--B1\r\nContent-Type: text/csv\r\n\r\n{payload}\r\n--B1--\r\n".encode()
    calls = []

    def getlist(name):
        calls.append((name, live._watchdog_active()))
        return fields

    response = SimpleNamespace(headers={"Content-Type": ", ".join(fields)}, _content_consumed=True, encoding="utf-16",
                               _content=body, raw=SimpleNamespace(headers=SimpleNamespace(getlist=getlist)))

    def pause(current, event, arg):
        if event == "line" and current.f_code is live._ResponseContentType.resolve.__code__:
            if "tuple(getlist(" in linecache.getline(current.f_code.co_filename, current.f_lineno):
                assert not calls
                raise TimeoutError
        return pause

    with live._watchdog_scope():
        if interrupted:
            previous = sys.gettrace()
            with pytest.raises(TimeoutError):
                try:
                    sys.settrace(pause)
                    reader.capture_response(response)
                finally:
                    sys.settrace(previous)
        else:
            reader.capture_response(response)
    reader.finalize_custody()
    assert calls == [("Content-Type", not interrupted)] and not reader.envelope_complete
    assert "DuplicateContentTypeDefect" in reader.envelope_defects
    part, = reader.parts
    assert part["raw_csv_utf8"] == payload and part["status"] == ("inspection_failed" if interrupted else "unvisited")
    sealed = live.seal_and_convert_b1_response(None, csv_parts=reader.parts,
                                               envelope_complete=reader.envelope_complete,
                                               envelope_defects=reader.envelope_defects)
    assert sealed["raw_filename"] == live._QUARANTINE
    assert json.loads(sealed["raw_bytes"])["csv_parts"][0]["raw_csv_utf8"] == payload


@pytest.mark.parametrize("source", ["raw", "combined", "cached", "unbuffered", "getlist"])
def test_content_type_alarm_preserves_only_buffered_bytes(case, sdk_http, sdk_timer, monkeypatch, source):
    import requests

    send, fields = requests.adapters.HTTPAdapter.send, live._header_fields
    request = requests.Session.request
    wrong = "multipart/mixed; boundary=other"
    sdk_http.multipart_end = f"--B1\r\nContent-Type: text/plain\r\n\r\n{CANARY}\r\n--B1--\r\n"
    reads = []

    def getlist(name):
        reads.append(sdk_http.calls.copy())
        if source == "getlist":
            _fire_sdk_alarm()
        return [sdk_http.content_type if source == "raw" else wrong]

    def request_body(session, *args, **kwargs):
        # Only an explicitly streamed handoff can still have an unread body
        # at the header callback. Eager consumption marks cached bytes complete.
        if source == "unbuffered" and sdk_http.calls == ["open"]:
            kwargs["stream"] = True
        return request(session, *args, **kwargs)

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open", "batch"]:
            response.raw = SimpleNamespace(headers=SimpleNamespace(getlist=getlist),
                                           read=lambda *a, **kw: pytest.fail("unexpected provider read"))
            if source == "raw":
                response.headers["Content-Type"] = wrong
            if source in ("cached", "unbuffered"):
                response._content_consumed = False
            if source == "unbuffered":
                response._content = False
        return response

    def split(raw, delimiter, **kwargs):
        if delimiter == "," and source != "getlist":
            monkeypatch.setattr(live, "_header_fields", fields)
            _fire_sdk_alarm()
        return fields(raw, delimiter, **kwargs)

    monkeypatch.setattr(requests.Session, "request", request_body)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    monkeypatch.setattr(live, "_header_fields", split)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: pytest.fail("CSV parse after alarm"))
    public, record = checked_sdk(case)
    assert reads == [["open", "batch"]] and sdk_http.calls == ["open", "batch", "stop"]
    assert not public["passed"] and record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    reader = case.fake._last_csv_reader
    assert reader._raw_pending is reader._raw_buffer is reader._raw_multipart is None
    if source == "unbuffered":
        assert not reader.parts and record["schema"]["csv_part_count"] == 0
    else:
        part, = _check_failed_parts(case, sdk_http, public, record, ["inspection_failed"])
        assert part["parse_error"] == "TimeoutError"
        assert ("DuplicateContentTypeDefect" in record["schema"]["envelope_defects"]) is (source != "getlist")


@pytest.mark.parametrize("declaration,compatible", [
    ("charset=UTF-8", True), ('charset=\r\n "US-ASCII" (literal)', True),
    ("charset*0*=utf-8''us%2D; charset*1=ascii", True),
    ("charset=utf-16le", False), ("charset=utf-32", False), (f"charset={CANARY}", False),
    ('charset=""', False), ("charset=", False),
    ("charset=utf-8; charset*=utf-8''utf%2D16", False),
    ("charset*0*=utf-8''utf%2D; charset*1*=16", False),
    ("charset=utf-8\r\nContent-Type: text/csv; charset=utf-16", False),
])
def test_declared_csv_charset_must_recover_literal_text(case, sdk_http, declaration, compatible):
    source = sdk_http.parts.pop()
    sdk_http.multipart_end = f"--B1\r\nContent-Type: text/csv; {declaration}\r\n\r\n{source}\r\n--B1--\r\n"
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and public["passed"] is compatible
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert binding["envelope_complete"] is compatible
        assert binding["csv_part_sha256s"] == [sha256(source.encode()).hexdigest()]
        assert ("UnsupportedCharsetDefect" in binding["envelope_defects"]) is (not compatible)
    if not compatible:
        raw = (case.out / live._QUARANTINE).read_bytes()
        part, = json.loads(raw)["csv_parts"]
        assert part["raw_csv_utf8"] == source
        changed = dict(record, schema=dict(record["schema"], envelope_complete=True))
        with pytest.raises(ValueError, match="invalid MIME envelope evidence"):
            live._verify_quarantine(raw, changed)


@pytest.mark.parametrize("charset,compatible", [("UTF-8", True), ("latin-1", False), ("ascii", False)])
@pytest.mark.parametrize("buffered", [False, True])
def test_mime_charset_must_preserve_non_ascii_text(charset, compatible, buffered):
    source = "x,y\n1,µ\n"
    reader = live._SdkCsvReader()
    text = f"--B1\r\nContent-Type: text/csv; charset={charset}\r\n\r\n{source}\r\n--B1--\r\n"
    body = dict(_content=text.encode(), _content_consumed=True) if buffered else dict(text=text)
    reader.capture_response(SimpleNamespace(headers={"Content-Type": "multipart/mixed; boundary=B1"}, **body))
    assert reader.envelope_complete is compatible and reader.parts[0]["raw_csv_utf8"] == source
    assert reader.envelope_defects == ([] if compatible else ["UnsupportedCharsetDefect"])


def _literal_csv_quarantine(first, second=None, *, competing=False):
    def part(boundary, data):
        charset = b"; charset=ascii" if second is None else b""
        return b"--" + boundary + b"\r\nContent-Type: text/csv" + charset + b"\r\n\r\n" + data + b"\r\n"

    declaration = "multipart/mixed; boundary=B1"
    body = part(b"B1", first)
    if second is not None and not competing:
        body += part(b"B1", second)
    body += b"--B1--\r\n"
    if competing:
        declaration += "; boundary=B2"
        body += part(b"B2", second) + b"--B2--\r\n"
    reader = live._SdkCsvReader()
    reader.capture_response(SimpleNamespace(headers={"Content-Type": declaration}, _content_consumed=True,
                                            _content=body))
    if reader.parts:
        # The SDK's text conversion cannot substitute a different payload.
        with pytest.raises(ValueError, match="changed SDK CSV part"):
            reader.read_csv(StringIO("x,y\n1,?\n"))
    reader.finalize_custody()
    sealed = live.seal_and_convert_b1_response(None, csv_parts=reader.parts,
                                              envelope_complete=reader.envelope_complete,
                                              envelope_defects=reader.envelope_defects)
    raw = sealed["raw_bytes"]
    live._verify_quarantine(raw, dict(schema=sealed["schema"], response_received=False, rows=[]))
    return json.loads(raw)


def test_csv_quarantine_preserves_literal_bytes_and_order():
    utf8, latin = b"x,y\n1,\xc2\xb5\n", b"x,y\n1,\xb5\n"
    for literals in ((utf8,), (latin,), (utf8, latin), (latin, utf8)):
        payload = _literal_csv_quarantine(*literals)
        assert "UnsupportedCharsetDefect" in payload["schema"]["envelope_defects"]
        for i, (part, literal) in enumerate(zip(payload["csv_parts"], literals, strict=True)):
            assert part["part_index"] == i and part["raw_csv_byte_length"] == len(literal)
            assert part["raw_csv_sha256"] == sha256(literal).hexdigest()
            if literal == utf8:
                assert part["raw_csv_utf8"] == "x,y\n1,µ\n" and "raw_csv_base64" not in part
            else:
                assert part["raw_csv_utf8"] is part["csv_surplus_fields"] is None
                assert base64.b64decode(part["raw_csv_base64"], validate=True) == latin
    for other in (utf8, latin):
        payload = _literal_csv_quarantine(utf8, other, competing=True)
        assert ("AmbiguousBoundaryDefect" in payload["schema"]["envelope_defects"]) is (other != utf8)
        assert len(payload["csv_parts"]) == int(other == utf8)


def test_csv_quarantine_rejects_rebound_byte_tampering():
    payload = _literal_csv_quarantine(b"x,y\n1,\xb5\n")
    part, = payload["csv_parts"]
    valid = "x,y\n1,µ\n".encode()
    for change in (
        dict(raw_csv_base64="!"), dict(raw_csv_base64=part["raw_csv_base64"][:-2] + "p="),
        dict(raw_csv_byte_length=9), dict(raw_csv_sha256="0" * 64), dict(part_index=False),
        dict(csv_surplus_fields=0), dict(status="parsed"),
        dict(raw_csv_base64=base64.b64encode(valid).decode(), raw_csv_byte_length=len(valid),
             raw_csv_sha256=sha256(valid).hexdigest()),
    ):
        parts = [dict(part, **change)]
        schema = dict(payload["schema"], **live._part_summary(parts))
        raw = bridge.canonical(dict(payload, csv_parts=parts, schema=schema))
        with pytest.raises(ValueError):
            live._verify_quarantine(raw, dict(schema=schema, response_received=False, rows=[]))
    schema = dict(payload["schema"], envelope_defects=[])
    with pytest.raises(ValueError):
        live._verify_quarantine(bridge.canonical(dict(payload, schema=schema)),
                                dict(schema=schema, response_received=False, rows=[]))


@pytest.mark.parametrize("encoding,compatible", [
    ("7bit", True), (" 8BIT ", True), ("Binary", True), ("bAsE64", False),
    ("quoted-printable", False), (CANARY, False), ("", False),
])
def test_csv_transfer_encoding_requires_literal_payload(case, sdk_http, encoding, compatible):
    source = sdk_http.parts.pop()
    sdk_http.multipart_end = (f"--B1\r\nContent-Type: text/csv\r\nContent-Transfer-Encoding: {encoding}\r\n"
                              f"\r\n{source}\r\n--B1--\r\n")
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and public["passed"] is compatible
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert binding["envelope_complete"] is compatible
        assert binding["csv_part_sha256s"] == [sha256(source.encode()).hexdigest()]
        assert ("UnsupportedTransferEncodingDefect" in binding["envelope_defects"]) is (not compatible)
        if encoding == "bAsE64":
            assert any(d.startswith("InvalidBase64") for d in binding["envelope_defects"])
    if not compatible:
        part, = read(case.out / live._QUARANTINE)["csv_parts"]
        assert part["raw_csv_utf8"] == source


@pytest.mark.parametrize("source,defect", [
    ("YQ==", None), ("A", "InvalidBase64LengthDefect"), ("B1=", "InvalidBase64PaddingDefect"),
    ("x,y\n1,2\n", "InvalidBase64CharactersDefect"),
])
def test_base64_defects_preserve_undecoded_measurement(source, defect):
    reader = live._SdkCsvReader()
    reader.capture_response(SimpleNamespace(
        headers={"Content-Type": "multipart/mixed; boundary=B1"},
        text=f"--B1\r\nContent-Type: text/csv\r\nContent-Transfer-Encoding: base64\r\n\r\n{source}\r\n--B1--\r\n"))
    assert not reader.envelope_complete and reader.parts[0]["raw_csv_utf8"] == source
    assert reader.envelope_defects == ([defect] if defect else []) + ["UnsupportedTransferEncodingDefect"]


@pytest.mark.parametrize("parameters,defect,status", [
    ('boundary=B1; bOuNdArY="b1"', "InvalidHeaderDefect", "parsed"),
    ("boundary=B1; Boundary=B1", "InvalidHeaderDefect", "parsed"),
    ("boundary=b1; boundary=B1", "InvalidHeaderDefect", "inspection_failed"),
    ('boundary="b,1", multipart/mixed; BOUNDARY=B1', "DuplicateContentTypeDefect", "inspection_failed"),
])
def test_quarantine_recovers_only_the_matching_boundary(case, sdk_http, parameters, defect, status):
    sdk_http.content_type = "multipart/mixed; " + parameters
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "batch", "stop"]
    part, = read(case.out / live._QUARANTINE)["csv_parts"]
    assert part["raw_csv_utf8"] == sdk_http.parts[0] and part["status"] == status
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert not binding["envelope_complete"] and defect in binding["envelope_defects"]
        assert binding["csv_part_sha256s"] == [sha256(sdk_http.parts[0].encode()).hexdigest()]


@pytest.mark.parametrize("first,second", [("B1", "b1"), ("b1", "B1")])
def test_ambiguous_boundaries_never_select_or_merge_alternative_csv(case, sdk_http, first, second):
    sdk_http.content_type = f"multipart/mixed; boundary={first}; Boundary={second}"
    sdk_http.multipart_end += f"--b1\r\nContent-Type: text/csv\r\n\r\n{CANARY}\r\n--b1--\r\n"
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "batch", "stop"]
    assert read(case.out / live._QUARANTINE)["csv_parts"] == []
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert not binding["envelope_complete"] and "AmbiguousBoundaryDefect" in binding["envelope_defects"]
        assert binding["csv_part_sha256s"] == []


def _check_failed_parts(case, sdk_http, public, record, statuses):
    assert not public["passed"] and not record["response_received"] and record["rows"] == []
    assert sdk_http.calls == ["open", "batch", "stop"] and record["raw_filename"] == live._QUARANTINE
    digests = [sha256(text.encode()).hexdigest() for text in sdk_http.parts]
    counts = [228 if status == "parsed" else None for status in statuses]
    for binding in (record["schema"], read(case.out / live._MANIFEST)):
        assert binding["csv_part_count"] == len(statuses) and binding["csv_part_row_counts"] == counts
        assert binding["csv_part_sha256s"] == digests
    parts = read(case.out / live._QUARANTINE)["csv_parts"]
    assert [part["status"] for part in parts] == statuses
    for i, part in enumerate(parts):
        assert part["part_index"] == i and part["raw_csv_sha256"] == digests[i]
        assert part["raw_csv_utf8"] == sdk_http.parts[i] and part["row_count"] == counts[i]
        if part["status"] == "parsed":
            assert len(part["typed_rows"]) == len(part["index_values"]) == 228
        else:
            assert "typed_rows" not in part and "index_values" not in part
            assert part["shape"] is part["columns"] is part["ordered_dtypes"] is None
        if part["status"] in ("parsed", "unvisited"):
            assert part["parse_error"] is None and part["csv_surplus_fields"] == 0
    return parts


@pytest.mark.parametrize("stage,buffering", [
    ("text", "ready"), ("apparent_encoding", "ready"), ("apparent_encoding", "lazy"),
    ("apparent_encoding", "lazy-conflict"),
])
def test_interrupted_sdk_decode_keeps_previously_captured_parts(case, sdk_http, monkeypatch, stage, buffering):
    import requests

    sdk_http.parts.insert(0, case.fake.response.iloc[:1].to_csv(index=False))
    sdk_http.multipart_end = f"--B1\r\nContent-Type: text/plain\r\n\r\n{CANARY}\r\n--B1--\r\n"
    getter = getattr(requests.Response, stage).fget
    attempts = []

    if buffering != "ready":
        from io import BytesIO
        from urllib3 import HTTPHeaderDict, HTTPResponse

        send = requests.adapters.HTTPAdapter.send

        def lazy(adapter, request, **kwargs):
            reply = send(adapter, request, **kwargs)
            if sdk_http.calls[-1] != "batch":
                return reply
            headers = HTTPHeaderDict()
            if buffering == "lazy-conflict":
                headers.add("Content-Type", "multipart/mixed; boundary=B2")
            headers.add("Content-Type", sdk_http.content_type)
            raw = HTTPResponse(body=BytesIO(reply._content), headers=headers, status=200, preload_content=False)
            response = adapter.build_response(request, raw)
            if buffering == "lazy-conflict":
                # Only the raw headers retain the matching boundary.
                response.headers["Content-Type"] = "multipart/mixed; boundary=B2"
            assert not response._content_consumed
            return response

        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", lazy)

    def interrupt(response):
        if sdk_http.calls == ["open", "batch"]:
            assert response._content_consumed and response._content.endswith(b"--B1--\r\n")
            reader = case.fake._last_csv_reader
            assert reader.extracted and [p["raw_csv_utf8"] for p in reader.parts] == sdk_http.parts
            attempts.append(stage)
            raise TimeoutError(CANARY)
        return getter(response)

    monkeypatch.setattr(requests.Response, stage, property(interrupt))
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("unexpected CSV parse"))
    public, record = checked_sdk(case)
    assert attempts == [stage]
    reader = case.fake._last_csv_reader
    assert reader.extracted and reader._raw_buffer is reader._raw_multipart is None
    first, _ = _check_failed_parts(case, sdk_http, public, record, ["inspection_failed", "unvisited"])
    assert first["parse_error"] == "TimeoutError"
    if buffering == "lazy-conflict":
        assert "DuplicateContentTypeDefect" in record["schema"]["envelope_defects"]


def test_unfinished_body_never_triggers_another_read():
    class Incomplete:
        headers = {"Content-Type": "multipart/mixed; boundary=B1"}
        _content_consumed = False
        _content = b"--B1\r\nContent-Type: text/csv\r\n\r\npartial"

        @property
        def text(self):
            raise TimeoutError(CANARY)

        @property
        def content(self):
            pytest.fail("unexpected provider read")

    reader = live._SdkCsvReader()
    with pytest.raises(TimeoutError):
        reader.capture_response(Incomplete())
    reader.finalize_custody()
    assert not reader.parts and reader._raw_buffer is reader._raw_multipart is None


@pytest.mark.parametrize("encoding,codec", [
    ("latin-1", "latin-1"), ("unknown-codec", "utf-8"), (None, "utf-8"), ("utf-16", "utf-8"),
])
def test_buffered_mime_ignores_outer_encoding_and_preserves_http_defect(encoding, codec):
    class Reply:
        headers = {"Content-Type": "multipart/mixed; boundary=B1"}
        raw = SimpleNamespace(headers=SimpleNamespace(getlist=lambda key: ["multipart/mixed; boundary=B1", "text/plain"]))
        _content_consumed = True
        _content = "--B1\r\nContent-Type: text/csv\r\n\r\na,b\n1,é\n\r\n--B1--\r\n".encode(codec)

        @property
        def text(self):
            pytest.fail("buffered MIME must not consult response.text")

    response = Reply()
    response.encoding = encoding
    reader = live._SdkCsvReader()
    reader.capture_response(response)
    reader.finalize_custody()
    assert reader._raw_buffer is reader._raw_multipart is None
    defects = ["DuplicateContentTypeDefect"] + (["UnsupportedCharsetDefect"] if codec != "utf-8" else [])
    assert not reader.envelope_complete and reader.envelope_defects == defects
    part, = reader.parts
    literal = "a,b\n1,é\n".encode(codec)
    assert part["status"] == "unvisited" and part["raw_csv_sha256"] == sha256(literal).hexdigest()
    if codec == "utf-8":
        assert part["raw_csv_utf8"] == literal.decode() and "raw_csv_base64" not in part
    else:
        assert part["raw_csv_utf8"] is None and base64.b64decode(part["raw_csv_base64"], validate=True) == literal


@pytest.mark.parametrize("stage", ["envelope", "part0", "part1", "sdk"])
def test_interrupted_extraction_finishes_locally_after_stop(case, sdk_http, monkeypatch, stage):
    from causalchamber.lab import chamber

    sdk_http.parts.insert(0, case.fake.response.iloc[:1].to_csv(index=False))
    sdk_http.multipart_end = f"--B1\r\nContent-Type: text/plain\r\n\r\n{CANARY}\r\n--B1--\r\n"
    owner, name = {"envelope": (live, "message_from_string"),
                   "sdk": (chamber, "_parse_multipart_response")}.get(stage, (live, "_csv_part"))
    original, extract = getattr(owner, name), live._SdkCsvReader._extract_from_raw
    attempts, interrupted, parses = [], [], []

    def interrupt(*args, **kwargs):
        if not interrupted and (stage in ("envelope", "sdk") or stage == f"part{args[0]}"):
            interrupted.append(stage)
            raise TimeoutError(CANARY)
        return original(*args, **kwargs)

    def inspect(reader, **kwargs):
        active = signal.getitimer(signal.ITIMER_REAL)[0] > 0.
        attempts.append((sdk_http.calls.copy(), len(reader.parts), active))
        return extract(reader, **kwargs)

    monkeypatch.setattr(owner, name, interrupt)
    monkeypatch.setattr(live._SdkCsvReader, "_extract_from_raw", inspect)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **kw: parses.append(True))
    public, record = checked_sdk(case)
    assert interrupted == [stage] and not parses
    expected = [(["open", "batch"], 0, True)]
    if stage != "sdk":
        expected.append((["open", "batch", "stop"], int(stage == "part1"), False))
    assert attempts == expected
    reader = case.fake._last_csv_reader
    assert reader.extracted and reader._raw_multipart is None
    assert record["schema"]["envelope_complete"] and record["schema"]["envelope_defects"] == []
    first, _ = _check_failed_parts(case, sdk_http, public, record, ["inspection_failed", "unvisited"])
    assert first["parse_error"] == "TimeoutError"


@pytest.mark.parametrize("prefix,tail", [(1, 0), (0, 1), (1, 1)], ids=["bad_last", "bad_first", "bad_middle"])
def test_sdk_parser_failure_retains_unvisited_measurements(case, sdk_http, prefix, tail):
    good = sdk_http.parts[0]
    sdk_http.parts = [good] * prefix + ["a,b\n1,2\n3,4,5\n"] + [good] * tail
    public, record = checked_sdk(case)
    statuses = ["parsed"] * prefix + ["parse_failed"] + ["unvisited"] * tail
    parts = _check_failed_parts(case, sdk_http, public, record, statuses)
    assert parts[prefix]["parse_error"] == "ParserError" and parts[prefix]["csv_surplus_fields"] == 1
    # Keep the digest list intact while changing failure order or fabricating recovered metadata.
    invalid = [(prefix, dict(status="unvisited", parse_error=None)), (prefix, dict(typed_rows=[]))]
    if tail:
        invalid.extend([(-1, dict(status="metadata_failed", parse_error="TimeoutError")),
                        (-1, dict(csv_surplus_fields=1)), (-1, dict(parse_error="TimeoutError"))])
    for index, change in invalid:
        altered = parts.copy()
        altered[index] = dict(parts[index], **change)
        with pytest.raises(ValueError):
            live._verify_quarantined_parts(altered, record["schema"], False)


@pytest.mark.parametrize("point,status", [
    ("surplus", "inspection_failed"), ("parse", "parse_failed"), ("metadata", "metadata_failed"),
])
def test_csv_capture_interruption_keeps_raw_and_sanitized_stage(case, sdk_http, monkeypatch, point, status):
    sdk_http.parts.append(sdk_http.parts[0])
    interrupted = []

    def interrupt(*args, **kwargs):
        interrupted.append(point)
        raise TimeoutError(CANARY)

    with monkeypatch.context() as patch:
        if point == "surplus":
            inspect = live._csv_surplus
            patch.setattr(live, "_csv_surplus", lambda text: inspect(text) if interrupted else interrupt())
        elif point == "parse":
            patch.setattr(pd, "read_csv", interrupt)
        else:
            parse = pd.read_csv

            def interrupt_metadata(stream):
                result = parse(stream)
                patch.setattr(pd.DataFrame, "dtypes", property(interrupt))
                return result

            patch.setattr(pd, "read_csv", interrupt_metadata)
        public, record = checked_sdk(case)
    assert interrupted == [point]
    parts = _check_failed_parts(case, sdk_http, public, record, [status, "unvisited"])
    assert parts[0]["parse_error"] == "TimeoutError"
    assert parts[0]["csv_surplus_fields"] == (None if point == "surplus" else 0)
    assert public == live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)


def test_interrupted_width_check_on_unvisited_tail_does_not_invent_a_second_parse(case, sdk_http, monkeypatch):
    tail = sdk_http.parts[0]
    sdk_http.parts.insert(0, "a,b\n1,2\n3,4,5\n")
    inspect = live._csv_surplus
    attempts = []

    def interrupt(text):
        if text == tail:
            attempts.append(True)
            raise TimeoutError(CANARY)
        return inspect(text)

    with monkeypatch.context() as patch:
        patch.setattr(live, "_csv_surplus", interrupt)
        public, record = checked_sdk(case)
    assert attempts == [True] and not public["passed"] and not record["response_received"]
    assert record["capture_interrupted"] and record["local_errors"]["capture"]["error_class"] == "TimeoutError"
    first, last = read(case.out / live._QUARANTINE)["csv_parts"]
    assert first["status"] == "parse_failed" and first["parse_error"] == "ParserError"
    assert last["status"] == "unvisited" and last["width_error"] == "TimeoutError"
    assert last["raw_csv_utf8"] == tail and last["csv_surplus_fields"] is last["parse_error"] is None
    assert public == live.verify_b1_sealed_bundle(case.out, case.root, knots_loader=case.knots_loader)
    for change in (dict(width_error=CANARY), dict(csv_surplus_fields=0), dict(parse_error="TimeoutError")):
        with pytest.raises(ValueError):
            live._verify_quarantined_parts([first, dict(last, **change)], record["schema"], False)


@pytest.mark.parametrize("endpoint,reset,stamp,passed,quarantine", [
    (18, "10004.279946000004", "10004.623945", True, False),
    (18, "10004.279946000004", "10004.623946000004", False, True),
    (18, "10004.279946000004", "10004.6239460000042", False, True),
    (18, "10004.279946000004", "10004.623947", False, False),
    (29, "10004.2799460000015", "10005.8449460000015", False, True),
    (18, "1730000004.2799536", "1730000004.6239537", False, True),
])
def test_exact_elapsed_decision_and_agreeing_failures(case, sdk_http, endpoint, reset, stamp, passed, quarantine):
    frame = case.fake.response
    if Decimal(reset) > 10**9:
        frame["timestamp"] = [Decimal(str(x)).quantize(Decimal(".000001")) + 1729990000 for x in frame["timestamp"]]
    text = _csv_cell(frame.to_csv(index=False), 16, "timestamp", reset)
    source = sdk_http.parts[0] = _csv_cell(text, endpoint, "timestamp", stamp)
    public, record = checked_sdk(case)
    assert public["passed"] is passed and record["csv_roundtrip_verified"] is not quarantine
    assert record["schema"]["csv_part_sha256s"] == [sha256(source.encode()).hexdigest()]
    if quarantine:
        part, = read(case.out / live._QUARANTINE)["csv_parts"]
        assert part["raw_csv_utf8"] == source and len(part["typed_rows"]) == 228
    else:
        assert record["raw_filename"] == live._CSV and record["schema"]["sdk_csv_utf8"] == source
        assert bridge.score_b1(record["rows"])["passed"] is passed


@pytest.mark.parametrize("key,edits", [
    pytest.param("vis_3", [(0, ["1", "1", "3.00000000000000001", "4"])], id="blank-visible"),
    pytest.param("ir_3", [(0, ["4", "4", "6.00000000000000001", "7"])], id="blank-infrared"),
    pytest.param("vis_3", [(8, ["460"] * 4), (13, ["446.97499999999999999"] * 4), (31, ["447"] * 4)],
                 id="health"),
    pytest.param("vis_1", [(13, ["515.0000000000000001"] * 4)], id="drift"),
    # Each exact normalized difference below is at the 1e-14 exclusion boundary.
    pytest.param("vis_3", [(13, ["469.814999999995295"] * 4), (31, ["465.11"] * 4)], id="mean-return"),
    pytest.param("vis_3", [(19, ["483.819999999995295"])], id="witness"),
    pytest.param("vis_3", [(17, ["474.294502090989140748954503106"])], id="loss-k1"),
    pytest.param("vis_3", [(19, ["480.1135658978637436872386257765"] * 4), (37, ["465.01"] * 4)],
                 id="loss-k12"),
])
def test_exact_optical_decisions_at_seal_and_rehashed_readback(frame, key, edits):
    _check_optical_rejection(frame, key, edits)


def test_exact_loss_k12_with_short_decimal_tokens(frame):
    # Each edited value and its paired sham reading are above TARGET. The
    # exact sum falls inside the exclusion band even though float scoring passes.
    tokens = ["480", "480", "480.0023", "480.411963591455"]
    assert (frame.loc[37:40, "vis_3"] == 465).all()
    delta = sum(Decimal(t) - 465 for t in tokens)
    target = Decimal(str(bridge.TARGET))
    assert (Decimal(".13") - Decimal("1e-14")) * target < delta < Decimal(".13") * target
    _check_optical_rejection(frame, "vis_3", [(19, tokens)], require_exact_conversion=True)


def _check_optical_rejection(frame, key, edits, *, require_exact_conversion=False):
    source = frame.to_csv(index=False)
    for start, tokens in edits:
        for i, token in enumerate(tokens, start):
            source = _csv_cell(source, i, key, token)
    reader = live._SdkCsvReader()
    parsed = reader.read_csv(StringIO(source))
    # Some pandas parsers differ from direct binary64 conversion by one
    # ULP near a midpoint. Such a disagreement must fail before aggregation.
    agrees = all(parsed.at[i, key] == float(Decimal(token))
                 for start, tokens in edits for i, token in enumerate(tokens, start))
    if require_exact_conversion:
        assert agrees
    reason = "changed source CSV qualification" if agrees else "source CSV disagrees with SDK value or zero sign"
    rounded = live.seal_and_convert_b1_response(parsed)
    assert bridge.score_b1(rounded["rows"])["passed"]
    sealed_part = live.seal_and_convert_b1_response(parsed, csv_parts=reader.parts)
    assert sealed_part["raw_filename"] == live._QUARANTINE
    assert json.loads(sealed_part["raw_bytes"])["csv_parts"][0]["raw_csv_utf8"] == source
    # A matching digest and byte-identical reserialization cannot justify a rounded pass.
    schema = dict(rounded["schema"], sdk_csv_observed=True, sdk_csv_utf8=source,
                  csv_part_sha256s=[sha256(source.encode()).hexdigest()])
    with pytest.raises(ValueError, match=reason):
        live._verify_numeric_csv(rounded["raw_bytes"], dict(rounded, schema=schema))
    with pytest.raises(ValueError, match=reason):
        live._verify_single_part(rounded["raw_bytes"], schema, reparse=True)


@pytest.mark.parametrize("second,passed,quarantine", [
    ("1.9999999999999E-14", True, False), ("2.0000000000000E-14", True, False),
    ("2.0000000000001E-14", False, True), ("2.000000000001E-14", False, False),
])
@pytest.mark.parametrize("precision", [12, 28, 64])
def test_illuminated_floor_requires_exact_crossed_angle(case, sdk_http, second, passed, quarantine, precision):
    from decimal import localcontext

    source = _csv_cell(sdk_http.parts[0], 12, "vis_3", "2.0")
    source = _csv_cell(source, 12, "angle_1_digital", "83.08750000000002")
    sdk_http.parts[0] = _csv_cell(source, 12, "angle_2_digital", second)
    with localcontext() as context:
        context.prec = precision
        public, record = checked_sdk(case)
        assert context.prec == precision
    assert public["passed"] is passed and record["csv_roundtrip_verified"] is not quarantine
    if quarantine:
        part, = read(case.out / live._QUARANTINE)["csv_parts"]
        assert part["raw_csv_utf8"] == sdk_http.parts[0] and part["status"] == "parsed"
        parsed = pd.read_csv(StringIO(part["raw_csv_utf8"]))
        assert bridge.crossed(parsed.iloc[12])
        with pytest.raises(ValueError, match="changed source CSV angle threshold"):
            live._verify_source_csv(part["raw_csv_utf8"], record["schema"], live._frame_values(parsed), from_frame=True)
    else:
        assert record["raw_filename"] == live._CSV and record["schema"]["sdk_csv_utf8"] == sdk_http.parts[0]
        assert bridge.crossed(record["rows"][12]) is passed


@pytest.mark.parametrize("key", ["angle_1_digital", "angle_2_digital"])
def test_source_angle_underflow_refused_before_fraction_expansion(frame, key):
    source = _csv_cell(frame.to_csv(index=False), 0, key, "1e-999")
    parsed = pd.read_csv(StringIO(source))
    rounded = live.seal_and_convert_b1_response(parsed)
    assert parsed.at[0, key] == 0
    with pytest.raises(ValueError, match="source CSV underflow"):
        live._verify_source_csv(source, rounded["schema"], rounded["rows"], from_frame=False)


@pytest.mark.parametrize("start,tokens", [(0, ("1", "1", "3.1", "4")), (19, ("0",))])
def test_failed_optical_validation_preserves_numeric_source(case, sdk_http, start, tokens):
    for i, token in enumerate(tokens, start):
        sdk_http.parts[0] = _csv_cell(sdk_http.parts[0], i, "vis_3", token)
    public, record = checked_sdk(case)
    assert not public["passed"] and record["csv_roundtrip_verified"]
    assert record["raw_filename"] == live._CSV and record["schema"]["sdk_csv_utf8"] == sdk_http.parts[0]
    with pytest.raises(ValueError, match="blank|optical floor"):
        bridge.validate_request("B1", 0, record["rows"])


def _mock_unused(fake, sdk_http, unused):
    fake.refund = int(unused)
    sdk_http.stopping.update(refund=fake.refund, unused_seconds=unused)


@pytest.mark.parametrize("expiry,age,remaining", [
    (None, 89.5, .5), (None, 90., None), (None, 91., None), (160., 90., None), (114., 89., None),
])
def test_first_active_snapshot_bounds_inferred_release(case, sdk_http, sdk_timer, expiry, age, remaining):
    fake = case.fake
    fake.boot, fake.close = 25.25, .125
    del sdk_http.opening["session_id"], sdk_http.opening["expires_on"]
    if expiry is not None:
        sdk_http.opening["expires_on"] = fake.start.timestamp() + expiry
    _mock_unused(fake, sdk_http, 0.)

    def delay_history(rows):
        fake.change_history = lambda rows: rows
        fake.now += 2.
        fake.start += timedelta(seconds=age - 2.)
        return rows

    fake.change_history = delay_history
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert recovery["observed_at"] == recovery["observed_anchor_at"] == recovery["snapshot_at"] + 2.
    assert not public["passed"] and public["opening_uncertain"] is (remaining is None)
    assert sdk_http.calls == (["open"] if remaining is None else ["open", "stop"])
    assert sdk_timer.cleanup == ([] if remaining is None else [remaining])
    assert read(case.out / live._BILLING)["transactions"] == [CHARGE]


@pytest.mark.parametrize("phase,expiry,inferred,stop", [
    ("recovery_utc", 26., True, False), ("recovery_utc", 28., True, True),
    ("close_start_utc", 26., True, False), ("close_start_utc", 28., True, True),
    ("close_start_utc", 26., False, True),
])
def test_release_rechecks_inference_after_utc_work(case, sdk_http, monkeypatch, phase, expiry, inferred, stop):
    fake, sample = case.fake, live._sample_utc
    fake.boot, fake.close = 25.25, .125
    if inferred:
        del sdk_http.opening["session_id"]
    sdk_http.opening["expires_on"] = fake.start.timestamp() + expiry
    _mock_unused(fake, sdk_http, 0.)

    def delayed(adapter, record, key, **kwargs):
        if key == phase:
            # UTC still precedes either expiry. Monotonic time rules out the shorter window.
            fake.now += 1.
            fake.start -= timedelta(seconds=.75)
        return sample(adapter, record, key, **kwargs)

    monkeypatch.setattr(live, "_sample_utc", delayed)
    public, record = checked_sdk(case)
    assert sdk_http.calls == (["open", "stop"] if stop else ["open"])
    assert not public["passed"] and ("cleanup_session_id" in record) is (inferred and stop)
    if not stop:
        assert public["opening_uncertain"] and not public["reconciled"] and not fake._cleanup_attempted
        assert record["t_close_start"] is record["t_close_start_utc"] is record["t_close_end"] is None
        assert read(case.out / live._BILLING)["transactions"] == [CHARGE]
    if inferred:
        obs = record["recovery_observation"]
        assert obs["observed_anchor_at"] == obs["snapshot_at"]
        assert obs["observed_at"] == obs["observed_anchor_at"] + float(phase == "recovery_utc")
        if phase == "close_start_utc":
            check = obs["release_checks"][0]
            assert check["anchor"] == obs["observed_at"] == check["at"] - 1.
            observed = datetime.fromisoformat(obs["observed_utc"])
            assert datetime.fromisoformat(check["utc"]) == observed + timedelta(seconds=.25)
        assert obs["release_outcome"] == ("authorized" if stop else
                                          "not_eligible" if phase == "recovery_utc" else "withdrawn")
        assert obs["stopped_session_id"] == (SID if stop else None)
        for invalid in (None, obs["snapshot_at"] - 1., obs["observed_at"] + 1.):
            with pytest.raises(ValueError):
                _replay_rehashed_trace(case, dict(record, recovery_observation=dict(obs, observed_anchor_at=invalid)))
    if inferred and stop:
        obs = record["recovery_observation"]
        delay = float(phase == "close_start_utc")
        assert record["t_close_start"] + delay == obs["release_decision_at"] == record["t_close_invoke_anchor"]
        for invalid in (None, record["t_close_start"] - .01, record["t_close_invoke_anchor"] + .01):
            with pytest.raises(ValueError):
                _replay_rehashed_trace(case, dict(record, recovery_observation=dict(obs, release_decision_at=invalid)))


@pytest.mark.parametrize("phase", ["close_start", "recovery_release"])
def test_unproven_release_clock_withdraws_inferred_id(case, sdk_http, monkeypatch, phase):
    del sdk_http.opening["session_id"]
    sample = live._sample

    def fault(adapter, record, key, **kwargs):
        with monkeypatch.context() as patch:
            if key == phase:
                patch.setattr(adapter, "clock", lambda: None)
            return sample(adapter, record, key, **kwargs)

    monkeypatch.setattr(live, "_sample", fault)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open"] and not case.fake._cleanup_attempted
    assert not public["reconciled"] and public["opening_uncertain"]
    assert "cleanup_session_id" not in record and record["t_close_start"] is None
    assert record["clock_errors"] == [phase] and "clock" in record["recovery_observation"]["errors"]


@pytest.mark.parametrize("phase", ["open_utc", "close_start_utc"])
def test_release_on_clock_fault_requires_established_handle(case, sdk_http, monkeypatch, phase):
    known = phase == "open_utc"
    if not known:
        del sdk_http.opening["session_id"]
    sample = live._sample_utc

    def fail(adapter, record, key, **kwargs):
        with monkeypatch.context() as patch:
            if key == phase:
                patch.setattr(adapter, "utc_now", lambda: None)
            return sample(adapter, record, key, **kwargs)

    monkeypatch.setattr(live, "_sample_utc", fail)
    public, record = checked_sdk(case)
    assert sdk_http.calls == (["open", "stop"] if known else ["open"])
    assert record["clock_errors"] == [phase] and record["t_open_utc"] is None
    assert not public["passed"] and not public["reconciled"]
    assert "cleanup_session_id" not in record
    if not known:
        assert public["opening_uncertain"] and record["recovery_observation"]["errors"] == {"clock": "ValueError"}


@pytest.mark.parametrize("start,expiry,step,matched", [
    (25.25, 115.25, 0., True), (24., 25., 0., True),
    (25.250001, 115.25, 0., False), (26., 116., 1., False), (25., 115., -1., False),
])
def test_already_settled_wallet_limits_start_on_both_clocks(case, sdk_http, start, expiry, step, matched):
    fake, create = case.fake, case.fake._lab.new_session
    fake.boot = 25.25
    sdk_http.opening.update(started_on=fake.start.timestamp() + start, expires_on=fake.start.timestamp() + expiry)

    def lose_handle(*args, **kwargs):
        create(*args, **kwargs)
        fake.active.clear()
        fake.wallet += fake.refund
        fake.start += timedelta(seconds=step)
        raise TimeoutError(CANARY)

    def delay_history(rows):
        fake.change_history = lambda rows: rows
        fake.now += 2.
        return rows

    fake._lab.new_session, fake.change_history = lose_handle, delay_history
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    assert not obs["active_sessions"] and obs["wallet_credits"] == 383
    assert obs["snapshot_at"] == obs["observed_at"] - 2.
    assert sdk_http.calls == ["open"] and not public["passed"]
    assert public["reconciled"] is matched and public["opening_uncertain"] is not matched
    assert read(case.out / live._BILLING)["transactions"] == [CREDIT, CHARGE]


@pytest.mark.parametrize("offset,matched", [(0., True), (.000001, False), (1., False)])
def test_handle_observation_survives_missing_deadline(case, sdk_http, monkeypatch, offset, matched):
    fake, close = case.fake, live._close
    del sdk_http.opening["duration_seconds"], sdk_http.opening["expires_on"]
    observed = fake.start + timedelta(seconds=fake.boot)
    sdk_http.opening["started_on"] = (observed + timedelta(seconds=offset)).timestamp()

    def delayed(*args):
        fake.now += 2.
        return close(*args)

    monkeypatch.setattr(live, "_close", delayed)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"] and not public["passed"]
    assert record["provider_deadline"] is None and record["t_open_utc"] == observed.isoformat()
    assert record["t_close_start"] == record["t_open"] + 2. and public["reconciled"] is matched
    assert read(case.out / live._BILLING)["transactions"] == [dict(CREDIT, amount=10, balance_after=404), CHARGE]
    with pytest.raises(ValueError):
        _replay_rehashed_trace(case, dict(record, t_open_utc=None))


@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("read_number,error", [(1, ValueError), (1, KeyboardInterrupt), (2, ValueError),
                                               ("utc", ValueError), (3, ValueError)])
def test_cleanup_clock_fault_preserves_claim_and_trace(case, sdk_http, sdk_timer, recovery, read_number, error):
    fake, clock, utc = case.fake, case.fake.clock, case.fake.utc_now
    # Keep the simulated six-second arm exactly representable at both endpoints.
    fake.boot, fake.close = 25.25, .25
    if recovery:
        del sdk_http.opening["session_id"]
    reads = []

    def observe(source):
        if fake._cleanup_attempted and "stop" not in sdk_http.calls:
            reads.append(source)
            if (source == "utc" and read_number == "utc") or (source == "mono" and reads.count(source) == read_number):
                raise error(CANARY)
        return utc() if source == "utc" else clock()

    fake.clock, fake.utc_now = lambda: observe("mono"), lambda: observe("utc")
    public, record = checked_sdk(case)
    if recovery and read_number == "utc":
        # Both UTC attempts fail. A known handle can still be released,
        # but inferred entry requires a successful fresh observation.
        assert reads.count("utc") == 3 and sdk_http.calls == ["open"]  # Includes postflight.
        assert record["postflight_utc"] is None and "postflight_utc" in record["clock_errors"]
        assert not public["passed"] and not public["reconciled"] and public["opening_uncertain"]
        assert record["recovery_observation"]["release_outcome"] == "withdrawn"
        assert "cleanup_session_id" not in record and record["t_close_invoke"] is None
        return
    assert sdk_http.calls == (["open", "stop"] if recovery else ["open", "batch", "stop"])
    assert sdk_timer.cleanup == ([1.] if read_number == 1 else [6.])
    if read_number == 1:
        # Inferred fallback refreshes expiry before arming, after installation,
        # at SDK entry and at the HTTP send. A known handle keeps its guard.
        assert reads == ["mono"] + (["utc"] * 4 if recovery else [])
    assert not public["passed"] and not public["reconciled"] and record["close_interruption"] is None
    phase = ("cleanup_watchdog" if recovery or read_number == 3 else
             "close_invoke_utc" if read_number == "utc" else "close_invoke")
    assert record["clock_errors"] == [phase]
    assert record["deferred_interrupt"] is (error is KeyboardInterrupt)
    # A failed trailing sample cannot erase the leading pair.
    assert record["t_close_invoke_utc"] == (record["t_close_start_utc"] if recovery or read_number == 3 else None)
    assert record["t_close_invoke_anchor"] == record["t_close_invoke"] == (
        record["t_close_start"] if recovery or read_number in ("utc", 3) else None)
    assert read(case.out / live._BILLING)["refund"] == 10


@pytest.mark.parametrize("utc_elapsed,unused,matched", [
    (0., 19.25, True), (0., 19.250001, False), (0., 20., False), (1., 18.25, True), (1., 19., False),
])
def test_stop_utc_bracket_charges_elapsed_time(case, sdk_http, sdk_timer, utc_elapsed, unused, matched):
    fake, utc = case.fake, case.fake.utc_now
    fake.boot = 25.25
    _mock_unused(fake, sdk_http, unused)

    def delayed():
        fake.utc_now = utc
        fake.now += 1.
        fake.start += timedelta(seconds=utc_elapsed - 1.)
        return utc()

    sdk_timer.on_cleanup = lambda: setattr(fake, "utc_now", delayed)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and sdk_timer.cleanup == [6.]
    assert record["t_close_start"] == record["t_close_invoke_anchor"] == record["t_close_invoke"] - 1.
    assert record["t_close_invoke"] == pytest.approx(record["t_close_end"] - fake.close)
    assert record["actual_close_s"] == pytest.approx(1. + fake.close)
    assert public["passed"] is public["reconciled"] is matched
    assert read(case.out / live._BILLING)["wallet_after"] == 368 + int(unused)
    if matched and not utc_elapsed:
        assert record["t_open_utc"] == record["provider_deadline"]["observed_utc"]
        for change in (dict(t_open_utc=record["open_checked_utc"]), dict(t_close_invoke_anchor=None),
                       dict(t_close_invoke_anchor=record["t_close_start"] - .1),
                       dict(t_close_invoke_anchor=record["t_close_invoke"] + .1)):
            with pytest.raises(ValueError):
                _replay_rehashed_trace(case, dict(record, **change))


@pytest.mark.parametrize("boot_step,submit_step,unused,matched", [
    (-3., 0., 45.5, True), (0., 2., 43.5, True), (0., 2., 43.500001, False), (0., 2., 45., False),
])
def test_refund_projects_activity_from_handle_through_submission(
        case, sdk_http, boot_step, submit_step, unused, matched):
    fake, utc = case.fake, case.fake.utc_now
    fake.boot = 25.25
    sdk_http.opening["expires_on"] = fake.start.timestamp() + 160.
    _mock_unused(fake, sdk_http, unused)

    def adjusted():
        shift = boot_step if sdk_http.calls else 0.
        if fake._submitted and "batch" not in sdk_http.calls:
            shift += submit_step
        return utc() + timedelta(seconds=shift)

    fake.utc_now = adjusted
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and record["breach"] is None
    assert public["passed"] is public["reconciled"] is matched
    billing = read(case.out / live._BILLING)
    assert billing["transactions"] == [dict(CREDIT, amount=int(unused), balance_after=368 + int(unused)), CHARGE]


@pytest.mark.parametrize("expiry,before,step,delays,expected", [
    (90., 0., 0., (), [6.]), (90., 16., 0., (3.,), [4.25, 1.25]),
    (90., 0., 19., (0., .25), [6., 1.25, .75]), (90., 0., 21., (), [6., 1.]),
    (160., 0., 44., (), [6., 1.5]),
])
def test_cleanup_tightens_after_each_install(
        case, sdk_http, sdk_timer, monkeypatch, expiry, before, step, delays, expected):
    fake, close, stop = case.fake, live._close, case.fake.stop
    fake.boot, fake.close = 25.25, .125
    sdk_http.opening["expires_on"] = fake.start.timestamp() + expiry
    _mock_unused(fake, sdk_http, 0.)
    entries = []

    def shift_before_close(*args):
        fake.start += timedelta(seconds=before)
        return close(*args)

    def install():
        count = len(sdk_timer.cleanup)
        if count == 1:
            fake.start += timedelta(seconds=step)
        if count <= len(delays):
            fake.now += delays[count - 1]

    def at_stop():
        entries.append((fake.now, sdk_timer.expiry - fake.now))
        return stop()

    monkeypatch.setattr(live, "_close", shift_before_close)
    fake.stop, sdk_timer.on_cleanup = at_stop, install
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and sdk_timer.cleanup == expected
    assert entries == [(record["t_close_invoke"], expected[-1])]
    assert not getattr(fake, "_cleanup_cutoff_at", None)
    tight = live._effective_cleanup_ts(record, include_recv=True, include_close_start=True)
    assert public["passed"] is (record["t_close_end"] <= tight)


def test_cleanup_tightening_fault_still_attempts_release_once(case, sdk_http, sdk_timer):
    fake = case.fake
    _mock_unused(fake, sdk_http, 1.)

    def install():
        if len(sdk_timer.cleanup) == 1:
            fake.start += timedelta(seconds=16.)
        else:
            # The original watchdog is still armed when shortening fails.
            assert sdk_timer.expiry > fake.now
            raise ValueError(CANARY)

    sdk_timer.on_cleanup = install
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and len(sdk_timer.cleanup) == 2
    assert record["clock_errors"] and not public["passed"] and not public["reconciled"]
    assert not getattr(fake, "_cleanup_cutoff_at", None)
    assert read(case.out / live._BILLING)["refund"] == 1


def test_interruption_clock_fault_preserves_proven_inferred_release_and_readback(case, sdk_http, monkeypatch):
    del sdk_http.opening["session_id"]
    sample = live._sample

    def fault(adapter, record, key, **kwargs):
        with monkeypatch.context() as patch:
            if key == "interruption":
                patch.setattr(adapter, "clock", lambda: None)
            return sample(adapter, record, key, **kwargs)

    monkeypatch.setattr(live, "_sample", fault)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"]
    assert not public["passed"] and public["reconciled"] and not public["opening_uncertain"]
    assert record["clock_errors"] == ["interruption"]
    assert "clock" not in record["recovery_observation"]["errors"]
    assert record["cleanup_session_id"] == SID


@pytest.mark.parametrize("where,charset,expect_charset_defect", [
    ("outer", None, False), ("csv", "utf-8", False), ("csv", "utf-16", True),
])
def test_mixed_rfc2231_content_type_headers_preserve_csv(case, sdk_http, where, charset, expect_charset_defect):
    expected_hash = sha256(sdk_http.parts[0].encode()).hexdigest()
    if where == "outer":
        sdk_http.content_type = "multipart/mixed; boundary=B1; x*=utf-8''a; x*1*=b"
    else:
        source = sdk_http.parts.pop()
        sdk_http.multipart_end = (
            f"--B1\r\nContent-Type: text/csv; charset={charset}; x*=utf-8''a; x*1*=b\r\n\r\n"
            f"{source}\r\n--B1--\r\n"
        )
    public, record = checked_sdk(case)
    defects = record["schema"]["envelope_defects"]
    assert not public["passed"] and "InvalidHeaderDefect" in defects
    assert ("UnsupportedCharsetDefect" in defects) is expect_charset_defect
    assert record["schema"]["csv_part_sha256s"] == [expected_hash]


def _pause_first_cleanup_countdown(fake, timer, monkeypatch, delay):
    read_timer = signal.getitimer

    def inspect(which):
        if fake._cleanup_attempted and timer.expiry:
            monkeypatch.setattr(signal, "getitimer", read_timer)
            fake.now += delay
        return read_timer(which)

    monkeypatch.setattr(signal, "getitimer", inspect)


@pytest.mark.parametrize("arm_delay,read_delay,utc_step,authorized", [
    (.25, .125, 0., True), (.75, 0., 0., False), (0., .75, 0., False), (0., 0., .75, False),
])
def test_inferred_stop_requires_both_release_checks(
        case, sdk_http, sdk_timer, monkeypatch, arm_delay, read_delay, utc_step, authorized):
    fake = case.fake
    fake.boot, fake.close = 25.25, .125
    del sdk_http.opening["session_id"]
    sdk_http.opening["expires_on"] = fake.start.timestamp() + 26.
    _mock_unused(fake, sdk_http, 0.)

    def install():
        if len(sdk_timer.cleanup) == 1:
            fake.now += arm_delay
            fake.start += timedelta(seconds=utc_step)

    sdk_timer.on_cleanup = install
    _pause_first_cleanup_countdown(fake, sdk_timer, monkeypatch, read_delay)
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    first, installed, *later = obs["release_checks"]
    assert first == dict(anchor=obs["observed_at"], at=obs["observed_at"], utc=obs["observed_utc"])
    assert installed["anchor"] == installed["at"] == first["at"] + arm_delay
    assert len(later) == int(read_delay > 0)
    last = obs["release_checks"][-1]
    assert last["anchor"] == last["at"] == installed["at"] + read_delay
    # An expired leading endpoint withdraws before reading UTC.
    if arm_delay + read_delay >= .75:
        assert last["utc"] is None
    else:
        assert datetime.fromisoformat(last["utc"]) == datetime.fromisoformat(first["utc"]) + timedelta(
            seconds=arm_delay + read_delay + utc_step)
    assert sdk_http.calls == (["open", "stop"] if authorized else ["open"])
    assert not public["passed"] and public["reconciled"] is authorized
    assert public["opening_uncertain"] is not authorized
    assert live._recovery_owner(record, record["preflight_transactions"]) == (SID if authorized else None)
    if authorized:
        assert obs["release_outcome"] == "authorized" and obs["release_reason"] is None
        assert obs["release_decision_at"] == record["t_close_invoke"] == last["at"]
        assert record["cleanup_session_id"] == obs["stopped_session_id"] == SID
    else:
        assert obs["release_outcome"] == "withdrawn" and obs["release_reason"] == "expired"
        assert obs["release_decision_at"] is obs["stopped_session_id"] is None
        assert "cleanup_session_id" not in record and record["close_interruption"] is None
        assert all(value is None for key, value in record.items() if key.startswith("t_close_"))
    incomplete = dict(last, utc=None) if last["utc"] else dict(first, utc=None)
    for edit in (dict(release_outcome="not_eligible"), dict(release_reason="clock_error"),
                 dict(release_decision_at=last["at"] + .125),
                 dict(release_checks=[first, dict(last, anchor=first["at"] - .125)]),
                 dict(release_checks=[first, dict(last, at=last["anchor"] - .125)]),
                 dict(release_checks=[first, incomplete])):
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, recovery_observation=dict(obs, **edit)))


def test_withdrawal_preserves_history_despite_later_automatic_settlement(case, sdk_http, monkeypatch):
    fake, origin, close = case.fake, case.fake.start, live._close
    fake.boot = 25.25
    del sdk_http.opening["session_id"]
    sdk_http.opening["expires_on"] = origin.timestamp() + 26.25
    _mock_unused(fake, sdk_http, 0.)

    def history(rows):
        fake.change_history = lambda rows: rows
        fake.now += .125
        fake.start += timedelta(seconds=.625)
        return rows

    def delayed(*args):
        # History implies expiry at 125.625. The next UTC pair alone gives 125.875.
        fake.now += .375
        fake.start -= timedelta(seconds=.25)
        close(*args)
        fake.now += 2.
        fake.active.clear()

    fake.change_history = history
    monkeypatch.setattr(live, "_close", delayed)
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    assert obs["snapshot_at"] == 125.25 and obs["snapshot_utc"] == (origin + timedelta(seconds=25.25)).isoformat()
    assert obs["observed_anchor_at"] == obs["observed_at"] == 125.375
    assert obs["observed_utc"] == (origin + timedelta(seconds=26.)).isoformat()
    later = (origin + timedelta(seconds=26.125)).isoformat()
    assert obs["release_checks"] == [dict(anchor=125.75, at=125.75, utc=later)]
    assert obs["release_outcome"] == "withdrawn" and obs["release_reason"] == "expired"
    assert sdk_http.calls == ["open"] and not fake._cleanup_attempted
    assert read(case.out / live._BILLING)["transactions"] == [CHARGE]
    assert public["opening_uncertain"] and not public["reconciled"]
    assert live._recovery_owner(record, record["preflight_transactions"]) is None
    for edit in (dict(release_checks=[]), dict(release_outcome="authorized"), dict(release_reason=None),
                 dict(observed_at=125.875)):
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, recovery_observation=dict(obs, **edit)))


@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("fault", ["resolution", "alarm", "setup"])
def test_initial_cleanup_arm_preserves_one_claim(case, sdk_http, sdk_timer, inferred, fault):
    fake = case.fake
    fake.boot, fake.close = 25.25, .125
    if inferred:
        del sdk_http.opening["session_id"]
    if fault == "resolution":
        sdk_http.opening["expires_on"] = (fake.start + timedelta(seconds=fake.boot, microseconds=1)).timestamp()
    _mock_unused(fake, sdk_http, 0.)

    def fail_once():
        sdk_timer.on_cleanup = lambda: None
        if fault == "alarm":
            signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
        if fault == "setup":
            raise ValueError(CANARY)

    sdk_timer.on_cleanup = fail_once
    public, record = checked_sdk(case)
    # At the resolution floor the wrapper withdraws before claiming SDK cleanup.
    assert fake._cleanup_attempted is not (inferred and fault == "resolution")
    assert not public["passed"] and not public["reconciled"]
    if inferred and fault != "setup":
        assert sdk_http.calls == ["open"] and record["close_interruption"] is None
        obs = record["recovery_observation"]
        assert obs["release_outcome"] == "withdrawn" and obs["release_reason"] == "expired"
        assert "cleanup_session_id" not in record and obs["release_decision_at"] is None
        assert sdk_timer.cleanup == ([] if fault == "resolution" else [6.])
    else:
        assert sdk_http.calls.count("stop") == 1
        assert sdk_timer.cleanup == ([1.] if fault == "resolution" else [6., 1.])
        if fault != "resolution":
            assert record["clock_errors"]
        if fault == "alarm":
            assert record["local_errors"]["close_invoke"]["error_class"] == "TimeoutError"
            with pytest.raises(ValueError):
                _replay_rehashed_trace(case, dict(record, clock_errors=[], local_errors={}))


@pytest.mark.parametrize("inferred", [False, True])
def test_setup_alarm_after_final_cleanup_sample_precedes_stop(case, sdk_http, sdk_timer, monkeypatch, inferred):
    if inferred:
        del sdk_http.opening["session_id"]
    case.fake.boot = 25.25
    prepare = live._prepare_cleanup

    def interrupt(*args, **kwargs):
        prepare(*args, **kwargs)
        signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)

    monkeypatch.setattr(live, "_prepare_cleanup", interrupt)
    public, record = checked_sdk(case)
    assert record["local_errors"]["cleanup_watchdog"]["error_class"] == "TimeoutError"
    assert not public["passed"] and not public["reconciled"]
    assert sdk_http.calls == (["open"] if inferred else ["open", "batch", "stop"])
    if inferred:
        recovery = record["recovery_observation"]
        assert len(recovery["release_checks"]) == 2
        assert recovery["release_outcome"] == "withdrawn" and recovery["release_reason"] == "expired"
        assert "cleanup_session_id" not in record and record["t_close_invoke"] is None
        with pytest.raises(ValueError, match="release expiry"):
            _replay_rehashed_trace(case, dict(record, clock_errors=[], local_errors={}))


@pytest.mark.parametrize("inferred", [False, True])
def test_alarm_inside_stop_never_retries_or_withdraws(case, sdk_http, sdk_timer, inferred):
    case.fake.boot = 25.25
    if inferred:
        del sdk_http.opening["session_id"]

    def entered():
        signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)

    case.fake.stop = entered
    public, record = checked_sdk(case)
    assert sdk_timer.cleanup == [6.] and sdk_http.calls.count("stop") == 1
    assert not public["passed"] and not public["reconciled"]
    assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    if inferred:
        assert record["cleanup_session_id"] == SID
        assert record["recovery_observation"]["release_outcome"] == "authorized"


@pytest.mark.parametrize("reason", ["clock_error", "watchdog"])
def test_inferred_stop_withdraws_on_clock_reversal_or_failed_watchdog(case, sdk_http, sdk_timer, reason):
    fake = case.fake
    fake.boot = 25.25
    del sdk_http.opening["session_id"]
    sdk_http.opening["expires_on"] = fake.start.timestamp() + 29.5

    def install():
        if reason == "clock_error":
            fake.start -= timedelta(seconds=.125)
        else:
            fake.now += len(sdk_timer.cleanup) / 64

    sdk_timer.on_cleanup = install
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    assert sdk_http.calls == ["open"] and public["opening_uncertain"] and not public["reconciled"]
    assert len(obs["release_checks"]) == 1 + len(sdk_timer.cleanup) and obs["release_decision_at"] is None
    assert obs["release_outcome"] == "withdrawn" and obs["release_reason"] == reason
    assert ("clock" in obs["errors"]) is (reason == "clock_error")
    if reason == "clock_error":
        assert record["postflight_utc"] is None
        assert record["postflight_reversal_utc"] == fake.utc_now().isoformat() < obs["observed_utc"]
    assert "cleanup_session_id" not in record and not getattr(fake, "_cleanup_inferred_check", None)
    changed = dict(obs, errors={} if obs["errors"] else {"clock": "ValueError"})
    with pytest.raises(ValueError):
        _replay_rehashed_trace(case, dict(record, recovery_observation=changed))


@pytest.mark.parametrize("increasing", [False, True])
def test_cleanup_installation_overhead_and_exhaustion(case, sdk_http, sdk_timer, monkeypatch, increasing):
    fake, close, stop = case.fake, live._close, case.fake.stop
    fake.boot, fake.close = 25.25, .125
    _mock_unused(fake, sdk_http, 0.)
    entries = []

    def shifted(*args):
        fake.start += timedelta(seconds=16.)
        return close(*args)

    def delayed():
        fake.now += len(sdk_timer.cleanup) / 64 if increasing else .25

    def at_stop():
        entries.append((fake.now, sdk_timer.expiry - fake.now))
        return stop()

    monkeypatch.setattr(live, "_close", shifted)
    sdk_timer.on_cleanup, fake.stop = delayed, at_stop
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    (invoked, armed), = entries
    assert invoked == record["t_close_invoke"]
    assert public["passed"] is public["reconciled"] is (not increasing)
    if increasing:
        assert len(sdk_timer.cleanup) == 9 and record["clock_errors"]
        assert record["local_errors"][record["clock_errors"][0]]["error_class"] == "TimeoutError"
        with pytest.raises(ValueError, match="reconciliation"):
            _replay_rehashed_trace(case, dict(record, clock_errors=[], local_errors={}))
    else:
        assert sdk_timer.cleanup == [4.25, 3.75] and 0 < armed <= 174. - invoked


@pytest.mark.parametrize("delay,matched", [(.25, True), (.251, False)])
def test_cleanup_countdown_read_is_charged_before_stop(case, sdk_http, sdk_timer, monkeypatch, delay, matched):
    fake = case.fake
    fake.boot = 25.25
    _mock_unused(fake, sdk_http, 20.)
    _pause_first_cleanup_countdown(fake, sdk_timer, monkeypatch, delay)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and sdk_timer.cleanup == [6.]
    assert record["t_close_invoke"] == record["t_close_invoke_anchor"] + delay
    assert public["passed"] is public["reconciled"] is matched
    assert read(case.out / live._BILLING)["refund"] == 20
    if matched:
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, t_close_invoke=record["t_close_invoke_anchor"]))


@pytest.mark.parametrize("source", ["deadline_remaining_s", "expires_on", "expires_at"])
@pytest.mark.parametrize("unused,matched", [(17.5, True), (17.500001, False), (None, False)])
def test_refund_limited_by_handle_deadlines_without_stress_charge(case, sdk_http, source, unused, matched):
    fake, create = case.fake, case.fake._lab.new_session
    fake.boot = 25.25
    end = fake.start + timedelta(seconds=fake.boot + 62.)

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        deadlines = {"deadline_remaining_s": 62., "expires_on": end.timestamp(), "expires_at": end}
        setattr(handle, source, deadlines[source])
        return handle

    fake._lab.new_session = attach
    _mock_unused(fake, sdk_http, 18. if unused is None else unused)
    if unused is None:
        del sdk_http.stopping["unused_seconds"]
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert record["provider_deadline"]["monotonic_cutoff"] - record["t_close_invoke"] == 17.5
    assert record["cleanup_ts"] - record["t_close_invoke"] < 17.5
    assert public["passed"] is public["reconciled"] is matched
    assert read(case.out / live._BILLING)["refund"] == fake.refund
    if matched:
        changed = dict(record["stop_response"], unused_seconds=17.500001)
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, stop_response=changed))


@pytest.mark.parametrize("inferred,delay", [(False, .24999975), (True, .7499995)])
def test_cleanup_shortening_never_arms_submicrosecond_timer(case, sdk_http, sdk_timer, inferred, delay):
    fake = case.fake
    fake.boot, fake.close = 25.25, .125
    if inferred:
        del sdk_http.opening["session_id"]
        sdk_http.opening["expires_on"] = fake.start.timestamp() + 26.
    else:
        # Dispatch refuses and enters cleanup with 0.5 s remaining; after a
        # 0.24999975 s install delay, want - overhead = 0.5 us must not disarm ITIMER_REAL.
        sdk_http.opening["expires_on"] = fake.start.timestamp() + 25.75
    _mock_unused(fake, sdk_http, 0.)

    def install():
        if len(sdk_timer.cleanup) == 1:
            fake.now += delay

    sdk_timer.on_cleanup = install
    public, record = checked_sdk(case)
    assert all(seconds > live._TIMER_RESOLUTION_S for seconds in sdk_timer.cleanup)
    assert not public["passed"]
    if inferred:
        assert sdk_http.calls == ["open"]
        assert record["recovery_observation"]["release_outcome"] == "withdrawn"
        assert record["recovery_observation"]["release_reason"] == "expired"
    else:
        assert sdk_http.calls == ["open", "stop"]
        assert sdk_timer.cleanup == pytest.approx([.5, .25000025])


def _mock_release_window(case, sdk_http, *, inferred, lifetime):
    fake = case.fake
    fake.boot, fake.close = 25.25, .125
    _mock_unused(fake, sdk_http, 0.)
    if inferred:
        del sdk_http.opening["session_id"]
    end = fake.start + timedelta(seconds=fake.boot + lifetime)
    sdk_http.opening["expires_on"] = end.timestamp()
    return fake


@pytest.mark.parametrize("lag,seconds", [(0., .25), (.125, .125), (.249999, None), (.2499995, None)])
def test_inferred_wrapper_charges_lag_before_first_clock_fault(
        case, sdk_http, sdk_timer, monkeypatch, lag, seconds):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.25)
    sample, clock = live._sample, fake.clock
    attempts = []

    def delayed(adapter, record, phase, **kwargs):
        if phase == "recovery_release":
            fake.now += lag
        return sample(adapter, record, phase, **kwargs)

    def first_clock():
        if fake._cleanup_attempted and "stop" not in sdk_http.calls:
            attempts.append(fake.now)
            raise ValueError(CANARY)
        return clock()

    monkeypatch.setattr(live, "_sample", delayed)
    fake.clock = first_clock
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    check, *fallback = recovery["release_checks"]
    assert len(fallback) == int(seconds is not None)
    assert check["at"] == check["anchor"] + lag
    assert not public["passed"] and not public["reconciled"]
    if seconds is None:
        assert not attempts and not fake._cleanup_attempted and not sdk_timer.cleanup
        assert sdk_http.calls == ["open"] and recovery["release_reason"] == "expired"
        forged = dict(recovery, release_checks=[dict(check, at=check["anchor"])])
        with pytest.raises(ValueError, match="release expiry"):
            _replay_rehashed_trace(case, dict(record, recovery_observation=forged))
    else:
        assert attempts == [check["at"]] and sdk_timer.cleanup == [seconds]
        assert sdk_http.calls == ["open", "stop"] and recovery["release_decision_at"] == check["at"]


@pytest.mark.parametrize("fault", ["utc", "after", "inspection"])
@pytest.mark.parametrize("expired", [False, True])
def test_inferred_timer_rechecks_current_bound_on_fault(
        case, sdk_http, sdk_timer, monkeypatch, fault, expired):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.5)
    clock, utc, inspect = fake.clock, fake.utc_now, signal.getitimer

    def fail_after():
        fake.clock = clock
        raise ValueError(CANARY)

    def fail_inspection(which):
        monkeypatch.setattr(signal, "getitimer", inspect)
        fake.now += .25 if expired else .125
        raise ValueError(CANARY)

    def observe():
        fake.utc_now = utc
        if fault == "utc":
            fake.now += .25 if expired else .125
            raise ValueError(CANARY)
        if fault == "after":
            fake.start += timedelta(seconds=.25 if expired else .125)
            fake.clock = fail_after
        else:
            monkeypatch.setattr(signal, "getitimer", fail_inspection)
        return utc()

    def installation():
        sdk_timer.on_cleanup = lambda: None
        fake.now += .25
        fake.utc_now = observe

    sdk_timer.on_cleanup = installation
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    wrapper, *checks = recovery["release_checks"]
    assert len(checks) == (2 if fault == "inspection" else 1)
    last = checks[-1]
    assert not public["passed"] and not public["reconciled"]
    assert (last["utc"] is None) is (expired and fault != "after")
    assert last["at"] == wrapper["at"] + (.25 if fault == "after" else .5 if expired else .375)
    if expired:
        assert sdk_http.calls == ["open"] and sdk_timer.cleanup == [.5]
        assert recovery["release_reason"] == "expired"
    else:
        assert sdk_http.calls == ["open", "stop"] and 0 < sdk_timer.cleanup[-1] <= .125
        assert recovery["release_decision_at"] == last["at"] == record["t_close_invoke"]
        assert record["clock_errors"] == ["cleanup_watchdog"]
        with pytest.raises(ValueError, match="invalid B1 clock"):
            forged = dict(recovery, release_checks=[wrapper], release_decision_at=wrapper["at"])
            _replay_rehashed_trace(case, dict(record, recovery_observation=forged))


@pytest.mark.parametrize("mode,reason", [("stall", "chronology"), ("jump", "expired")])
def test_inferred_leading_lapse_precedes_trailing_start_bound(case, sdk_http, sdk_timer, mode, reason):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.5 if mode == "stall" else .25)
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=25.)).timestamp()

    def shift():
        sdk_timer.on_cleanup = lambda: None
        if mode == "stall":
            fake.now += .3
            fake.start -= timedelta(seconds=.3)
        else:
            fake.start += timedelta(seconds=.25)

    sdk_timer.on_cleanup = shift
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert sdk_http.calls == ["open"] and public["opening_uncertain"]
    assert recovery["release_outcome"] == "withdrawn" and recovery["release_reason"] == reason
    assert recovery["release_checks"][-1]["at"] == recovery["release_checks"][-1]["anchor"]
    with pytest.raises(ValueError, match="release expiry"):
        _replay_rehashed_trace(case, dict(record, recovery_observation=dict(recovery, release_reason="watchdog")))


@pytest.mark.parametrize("failure", ["lost_clock", "delayed_rearm", "nonconvergent"])
def test_unbounded_fault_recovery_withdraws_before_stop(case, sdk_http, sdk_timer, failure):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.5)
    utc, clock = fake.utc_now, fake.clock

    def unavailable():
        fake.clock = clock
        raise ValueError(CANARY)

    def fault():
        fake.utc_now = utc
        if failure == "lost_clock":
            fake.clock = unavailable
        raise ValueError(CANARY)

    def installation():
        if len(sdk_timer.cleanup) == 1:
            fake.utc_now = fault
            fake.now += .25
        elif failure == "delayed_rearm":
            fake.now += .25
        else:
            fake.now += len(sdk_timer.cleanup) / 1024

    sdk_timer.on_cleanup = installation
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert recovery["release_outcome"] == "withdrawn" and recovery["release_decision_at"] is None
    assert recovery["release_reason"] == ("expired" if failure == "delayed_rearm" else "watchdog")
    assert public["opening_uncertain"] and not public["reconciled"]
    assert sdk_http.calls == ["open"] and all(arm > 1e-6 for arm in sdk_timer.cleanup)


@pytest.mark.parametrize("origin", [100, 1_000, 1_000_000])
@pytest.mark.parametrize("ns", [999, 1_000, 1_001, 2_000])
def test_nanosecond_oracle_at_cleanup_floor(case, sdk_http, sdk_timer, monkeypatch, origin, ns):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.5)
    monkeypatch.setattr(type(fake), "START_CLOCK", float(origin))
    fake.now = float(origin)
    utc = fake.utc_now
    anchor_ns = origin * 10**9 + 25_250_000_000

    def pause():
        fake.utc_now = utc
        value = utc()
        fake.now = (anchor_ns + 500_000_000 - ns) / 10**9
        return value

    def install():
        sdk_timer.on_cleanup = lambda: None
        fake.utc_now = pause

    sdk_timer.on_cleanup = install
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    first, *checks = recovery["release_checks"]
    last = checks[-1]
    assert len(checks) == (2 if ns > 1_000 else 1)
    assert live._limit(first["at"], .5, last["at"]) == Decimal(ns) / 10**9
    assert live._limit(first["at"], float("inf"), last["at"]) == Decimal("Infinity")
    assert all(arm > 1e-6 for arm in sdk_timer.cleanup)
    assert ("stop" in sdk_http.calls) is (ns > 1_000)
    assert recovery["release_reason"] == (None if ns > 1_000 else "expired")
    assert not public["passed"]


def test_initial_cleanup_observation_can_withdraw_before_arming(case, sdk_http, sdk_timer):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.75)
    clock = fake.clock

    def delay_entry():
        if fake._cleanup_attempted:
            fake.clock = clock
            fake.now += .75
        return clock()

    fake.clock = delay_entry
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    first, last = obs["release_checks"]
    assert last == dict(anchor=first["at"] + .75, at=first["at"] + .75, utc=None)
    assert obs["release_reason"] == "expired" and obs["release_outcome"] == "withdrawn"
    assert public["opening_uncertain"] and not public["reconciled"]
    assert sdk_http.calls == ["open"] and not sdk_timer.cleanup


@pytest.mark.parametrize("delay", [.125, .75])
@pytest.mark.parametrize("fault", ["utc", "after", "inspection", "post"])
def test_inferred_lapse_preempts_next_observation_fault(case, sdk_http, sdk_timer, monkeypatch, delay, fault):
    """Reach the limit at the leading sample, UTC read or trailing sample independently."""
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.75)
    clock, utc, read_timer = fake.clock, fake.utc_now, signal.getitimer
    samples = []

    def observe(key):
        if not (fake._cleanup_attempted and sdk_timer.expiry and sdk_http.calls == ["open"]):
            return
        if key == "mono":
            key = "before" if not samples else "post" if "inspection" in samples else "after"
        first = key not in samples
        samples.append(key)
        if first and key == fault:
            raise ValueError(CANARY)
        if key == "before":
            if fault == "utc":
                fake.now += delay
            elif fault == "after":
                fake.start += timedelta(seconds=delay)
        if key == "after" and fault in ("inspection", "post"):
            fake.now += delay

    fake.clock = lambda: observe("mono") or clock()
    fake.utc_now = lambda: observe("utc") or utc()
    monkeypatch.setattr(signal, "getitimer", lambda which: observe("inspection") or read_timer(which))
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    assert not public["passed"] and not public["reconciled"]
    if delay < .75:
        assert fault in samples and sdk_http.calls == ["open", "stop"]
        assert obs["release_outcome"] == "authorized" and record["clock_errors"]
        assert record["local_errors"][record["clock_errors"][0]]["error_class"] == "ValueError"
    else:
        assert fault not in samples and sdk_http.calls == ["open"]
        assert public["opening_uncertain"] and obs["release_outcome"] == "withdrawn"
        assert obs["release_reason"] == "expired" and "cleanup_session_id" not in record
        last = obs["release_checks"][-1]
        assert last["at"] == obs["snapshot_at"] + (0. if fault == "after" else delay)
        assert (last["utc"] is None) is (fault == "utc")
        assert record["t_close_invoke"] is None and record["close_interruption"] is None


@pytest.mark.parametrize("phase", ["dispatch", "verify", "history", "wrapper", "arm", "known_arm"])
@pytest.mark.parametrize("lag,inside", [(.25, False), (.250001, False), (.5, True)])
def test_first_activity_survives_a_single_lagged_utc_pair(
        case, sdk_http, sdk_timer, monkeypatch, phase, lag, inside):
    """A delay inside one UTC bracket must not create a second independent pair."""
    inferred = phase in ("history", "wrapper", "arm")
    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=89.75)
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=25)).timestamp()
    paused = []

    def pause():
        if paused:
            return
        now = fake.utc_now
        paused.append(now())
        if not inside:
            fake.now += lag

        def delayed():
            fake.utc_now = now
            if inside:
                fake.now += lag
            return paused[0]

        fake.utc_now = delayed

    if phase == "dispatch":
        log = live._log

        def after_log(fd, event, **fields):
            log(fd, event, **fields)
            if event == "dispatch":
                pause()

        monkeypatch.setattr(live, "_log", after_log)
    elif phase == "verify":
        sdk_timer.on_read = lambda gate: gate == "submit" and pause()
    elif phase == "history":
        fake.change_history = lambda rows: pause() or rows
    elif phase == "wrapper":
        close = live._close

        def before_close(*args):
            pause()
            return close(*args)

        monkeypatch.setattr(live, "_close", before_close)
    else:
        sdk_timer.on_cleanup = pause

    public, record = checked_sdk(case)
    valid = inside or lag <= .25
    assert paused and public["reconciled"] is valid
    if inferred:
        obs = record["recovery_observation"]
        assert public["opening_uncertain"] is not valid
        assert sdk_http.calls == (["open", "stop"] if valid else ["open"])
        if valid:
            assert obs["release_outcome"] == "authorized" and obs["stopped_session_id"] == SID
        elif phase == "history":
            assert obs["release_outcome"] == "not_eligible" and not obs["release_checks"]
        else:
            assert obs["release_outcome"] == "withdrawn" and obs["release_reason"] == "chronology"
            assert len(obs["release_checks"]) == (1 if phase == "wrapper" else 2)
            # Removing only the start contradiction must invalidate the recorded withdrawal.
            earlier = dict(record["opening_timing"], started_on=(fake.start + timedelta(seconds=24)).timestamp())
            with pytest.raises(ValueError):
                _replay_rehashed_trace(case, dict(record, opening_timing=earlier))
    else:
        assert sdk_http.calls == (["open", "batch", "stop"] if valid or phase == "known_arm" else ["open", "stop"])
        assert public["passed"] is valid
        if not valid and phase != "known_arm":
            assert record["breach"] == "dispatch" and record["t_send"] is None


@pytest.mark.parametrize("jump,wall,breach", [
    (2.5, 49., None), (2.5, 49.000001, "receive_deadline"), (3., 44.5, "dispatch"),
])
def test_relative_deadline_keeps_earliest_dispatch_projection(
        case, sdk_http, sdk_timer, monkeypatch, jump, wall, breach):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    fake.wall = wall
    create, log, utc = fake._lab.new_session, live._log, fake.utc_now

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        session.deadline_remaining_s = 58.
        return session

    def adjust():
        # The later submission sample sees identical UTC after half a second of work.
        fake.utc_now = utc
        stamp = utc() + timedelta(seconds=jump)
        fake.now += .5
        fake.start += timedelta(seconds=jump - .5)
        return stamp

    def dispatch(fd, event, **fields):
        log(fd, event, **fields)
        if event == "dispatch":
            fake.utc_now = adjust

    fake._lab.new_session = attach
    monkeypatch.setattr(live, "_log", dispatch)
    public, record = checked_sdk(case)
    original = record["t_open"] + 58.
    assert record["provider_deadline"]["monotonic_cutoff"] == original
    assert live._effective_cleanup_ts(record) == original - jump
    assert record["breach"] == breach and public["passed"] is (breach is None)
    if breach == "dispatch":
        assert sdk_http.calls == ["open", "stop"]
    else:
        assert sdk_http.calls == ["open", "batch", "stop"]
        assert record["t_send"] == record["t_dispatch_check"] + .5
        assert record["dispatch_checked_utc"] == record["submit_checked_utc"]
        gate, seconds = sdk_timer.arms[-1]
        assert gate == "submit" and record["t_send"] + seconds <= original - jump - live.CLEANUP
        if breach is None:
            # Tightening just the dispatch observations invalidates equality at receipt.
            shifted = (datetime.fromisoformat(record["dispatch_checked_utc"]) + timedelta(microseconds=1)).isoformat()
            samples = [dict(sample, utc=shifted) for sample in record["submit_clock_samples"]]
            altered = dict(record, dispatch_checked_utc=shifted, submit_checked_utc=shifted,
                           submit_clock_samples=samples)
            assert not live._receipt_in_time(altered)
            with pytest.raises(ValueError):
                _replay_rehashed_trace(case, altered)


@pytest.mark.parametrize("offset,history_lag,settled,matched", [
    (0., 0., True, True), (.000001, 0., True, False), (0., .000001, True, False),
    (.000001, 0., False, True),
])
def test_full_refund_uses_fresh_settlement_evidence(case, sdk_http, sdk_timer, offset, history_lag, settled, matched):
    fake, create = case.fake, case.fake._lab.new_session
    fake.boot, fake.refund = 25.25, 90
    start = fake.start + timedelta(seconds=fake.boot + offset)
    sdk_http.opening.update(started_on=start.timestamp(), expires_on=(start + timedelta(seconds=90)).timestamp())

    def lose_handle(*args, **kwargs):
        create(*args, **kwargs)
        fake.active.clear()
        fake.wallet += fake.refund
        raise TimeoutError(CANARY)

    def history(rows):
        fake.change_history = lambda rows: rows
        fake.now += .5
        fake.start -= timedelta(seconds=history_lag)
        # In the control the matching pair first appears after discovery.
        return rows if settled else fake.prior.copy()

    fake._lab.new_session, fake.change_history = lose_handle, history
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    assert sdk_http.calls == ["open"] and obs["active_sessions"] == []
    assert obs["wallet_credits"] == 458 and len(obs["fresh_transactions"]) == (2 if settled else 0)
    assert public["opening_uncertain"] is not matched and public["reconciled"] is matched
    billing = read(case.out / live._BILLING)
    assert (billing["charge"], billing["refund"], billing["net_debit"]) == (90, 90, 0)
    assert read(case.root / "transition-1.json")["state"]["gross_reserved"] == 90
    if matched and settled:
        late = dict(record["opening_timing"], started_on=(start + timedelta(microseconds=1)).timestamp())
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, opening_timing=late))


@pytest.mark.parametrize("origin", [100., 1000., 1e6])
@pytest.mark.parametrize("phase,microseconds", [
    *((phase, us) for phase in ("initial", "rearm", "utc") for us in (1, 2)),
    *(("rearm", us) for us in (.25, .5, .75)),
])
def test_inferred_resolution_is_origin_independent(case, sdk_http, sdk_timer, monkeypatch, origin, phase, microseconds):
    # Fractional residuals come from elapsed monotonic time. UTC has whole microseconds.
    shift = 0. if phase == "initial" else .5
    lifetime = shift + (microseconds * 1e-6 if microseconds >= 1 else 0.)
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=lifetime)
    monkeypatch.setattr(type(fake), "START_CLOCK", origin)
    fake.now = origin

    def install():
        sdk_timer.on_cleanup = lambda: None
        if phase == "utc":
            fake.start += timedelta(seconds=shift)
        elif phase == "rearm":
            fake.now += shift - (microseconds * 1e-6 if microseconds < 1 else 0.)

    sdk_timer.on_cleanup = install
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    assert not public["passed"] and all(seconds > 1e-6 for seconds in sdk_timer.cleanup)
    if microseconds > 1:
        assert sdk_http.calls == ["open", "stop"] and obs["release_outcome"] == "authorized"
        assert 0 < sdk_timer.cleanup[-1] <= microseconds * 1e-6 + 1e-10
    else:
        assert sdk_http.calls == ["open"] and obs["release_outcome"] == "withdrawn"
        assert obs["release_reason"] == "expired" and public["opening_uncertain"]
        if phase == "initial":
            assert not sdk_timer.cleanup
        later = dict(record["opening_timing"], expires_on=record["opening_timing"]["expires_on"] + .125)
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, opening_timing=later))


@pytest.mark.parametrize("mode", ["short_initial_fault", "expired_timer_after_arm"])
def test_inferred_cleanup_fallback_never_exceeds_remaining_or_rearms_expired_timer(case, sdk_http, sdk_timer, mode):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.25)
    clock, utc = fake.clock, fake.utc_now
    faulted = []

    if mode == "short_initial_fault":
        def fail_first_clock():
            if fake._cleanup_attempted and not faulted:
                faulted.append(True)
                raise ValueError(CANARY)
            return clock()

        fake.clock = fail_first_clock
    else:
        def expire_and_fail_utc():
            if fake._cleanup_attempted and sdk_timer.cleanup and not faulted:
                faulted.append(True)
                sdk_timer.expiry = 0.
                raise ValueError(CANARY)
            return utc()

        fake.utc_now = expire_and_fail_utc

    public, record = checked_sdk(case)
    assert faulted and not public["passed"] and not public["reconciled"]
    obs = record["recovery_observation"]
    if mode == "short_initial_fault":
        assert sdk_http.calls == ["open", "stop"] and obs["release_outcome"] == "authorized"
        assert sdk_timer.cleanup == [pytest.approx(.25)]
    else:
        assert sdk_http.calls == ["open"] and obs["release_outcome"] == "withdrawn"
        assert obs["release_reason"] == "expired" and public["opening_uncertain"]
        assert sdk_timer.cleanup == [pytest.approx(.25)]


def test_zero_net_full_refund_enforces_snapshot_chronology_when_recovery_history_fails(case, sdk_http, sdk_timer):
    fake = case.fake
    fake.boot, fake.refund = 25.25, 90
    start = fake.start + timedelta(seconds=26.)
    sdk_http.opening.update(started_on=start.timestamp(), expires_on=(start + timedelta(seconds=90)).timestamp())
    create = fake._lab.new_session
    failed = []

    def lost(*args, **kwargs):
        create(*args, **kwargs)
        fake.active.clear()
        fake.wallet += fake.refund
        raise TimeoutError("lost handle")

    def fail_recovery_history(rows):
        if not failed:
            failed.append(True)
            fake.now += 2.
            raise ValueError("transient recovery transactions fault")
        return rows

    fake._lab.new_session = lost
    fake.change_history = fail_recovery_history
    public, record = checked_sdk(case)
    obs = record["recovery_observation"]
    assert failed and obs["fresh_transactions"] is None and obs["wallet_credits"] == 458
    assert not public["passed"] and not public["reconciled"] and public["opening_uncertain"]
    assert sdk_http.calls == ["open"]


def test_opening_watchdog_with_stale_prior_session_id_stays_uncertain(case, sdk_http, sdk_timer):
    fake = case.fake
    fake.prior = [dict(PRIOR, session_id=SID)]
    create = fake._lab.new_session

    def late_stale(*args, **kwargs):
        session = create(*args, **kwargs)
        try:
            signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
        except TimeoutError:
            pass
        return session

    fake._lab.new_session = late_stale
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"]
    assert not public["passed"] and not public["reconciled"] and public["opening_uncertain"]
    assert record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"


@pytest.mark.parametrize("stage", ["idle", "sample", "install", "entry", "send"])
@pytest.mark.parametrize("delay", [.125, .249999, .32])
def test_inferred_host_deadline_survives_first_clock_fault(case, sdk_http, sdk_timer, monkeypatch, stage, delay):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.25)
    clock, inspect_timer = fake.clock, signal.getitimer
    guard, stop = live._guard_cleanup, fake._lab.stop_session
    entries = []
    # The host and the adapter have different origins. A delay during the
    # final checks may leave a positive but overlong countdown.
    host = SimpleNamespace(now=1_000_000.)
    monkeypatch.setattr(live.time, "monotonic", lambda: host.now)

    def pause(point):
        if point == stage:
            host.now += delay
            if point not in ("entry", "send"):
                fake.now += delay

    def idle(which):
        if fake._cleanup_attempted:
            monkeypatch.setattr(signal, "getitimer", inspect_timer)
            pause("idle")
        return inspect_timer(which)

    def first_sample():
        if fake._cleanup_attempted:
            fake.clock = clock
            pause("sample")
            raise ValueError(CANARY)
        return clock()

    def install():
        sdk_timer.on_cleanup = lambda: None
        pause("install")

    def guarded(*args):
        result = guard(*args)
        pause("entry")
        return result

    def enter(*args, **kwargs):
        entries.append(host.now)
        pause("send")
        return stop(*args, **kwargs)

    fake.clock, fake._lab.stop_session, sdk_timer.on_cleanup = first_sample, enter, install
    monkeypatch.setattr(signal, "getitimer", idle)
    monkeypatch.setattr(live, "_guard_cleanup", guarded)
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert not public["passed"] and not public["reconciled"]
    assert all(seconds > 1e-6 for seconds in sdk_timer.cleanup)
    if stage == "send":
        assert len(entries) == 1 and sdk_http.calls == ["open"]
        assert recovery["release_outcome"] == "authorized"
        assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    elif delay >= .249999 or stage == "entry":
        assert not entries and sdk_http.calls == ["open"]
        assert recovery["release_outcome"] == "withdrawn" and "cleanup_session_id" not in record
        assert recovery["release_reason"] == ("watchdog" if delay == .125 else "expired")
        if stage in ("idle", "sample"):
            assert not sdk_timer.cleanup
    else:
        assert entries == [1_000_000.125] and sdk_http.calls == ["open", "stop"]
        assert 0 < sdk_timer.cleanup[-1] <= .125
        assert len(sdk_timer.cleanup) == (2 if stage == "install" else 1)


@pytest.mark.parametrize("fault", ["host_reversal", "utc_reversal", "utc_jump", "utc_error"])
@pytest.mark.parametrize("stage", ["install", "entry", "send"])
def test_inferred_fallback_rechecks_both_clocks(case, sdk_http, sdk_timer, monkeypatch, fault, stage):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.25)
    clock, utc, guard, stop = fake.clock, fake.utc_now, live._guard_cleanup, fake._lab.stop_session
    host = SimpleNamespace(now=1_000_000., fault=False)
    entered = []

    def fail_first():
        if fake._cleanup_attempted:
            fake.clock = clock
            host.now += .125
            raise ValueError(CANARY)
        return clock()

    def inject(point):
        if point == stage:
            host.fault = True
            if fault == "host_reversal":
                host.now = 1_000_000.124  # Still later than the wrapper origin.

    def sample_utc():
        if host.fault and fault != "host_reversal":
            host.fault = False
            if fault == "utc_error":
                raise ValueError(CANARY)
            return utc() + timedelta(seconds=.32 if fault == "utc_jump" else -.001)
        return utc()

    def guarded(*args):
        result = guard(*args)
        inject("entry")
        return result

    def enter(*args, **kwargs):
        entered.append(True)
        inject("send")
        return stop(*args, **kwargs)

    fake.clock, fake.utc_now, fake._lab.stop_session = fail_first, sample_utc, enter
    monkeypatch.setattr(live.time, "monotonic", lambda: host.now)
    monkeypatch.setattr(live, "_guard_cleanup", guarded)
    sdk_timer.on_cleanup = lambda: inject("install")
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert not public["passed"] and not public["reconciled"] and sdk_http.calls == ["open"]
    assert sdk_timer.cleanup == [.125]
    if stage == "send":
        assert entered == [True] and recovery["release_outcome"] == "authorized"
        assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    else:
        assert not entered and recovery["release_outcome"] == "withdrawn"
        assert recovery["release_reason"] == ("expired" if fault == "utc_jump" else "clock_error")
        assert "cleanup_session_id" not in record


@pytest.mark.parametrize("shift,arm,reason", [
    (-.001, None, "clock_error"), (.125, .125, None), (.249999, None, "expired"), (.32, None, "expired"),
])
def test_initial_clock_fault_refreshes_absolute_expiry(case, sdk_http, sdk_timer, shift, arm, reason):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.25)
    clock = fake.clock

    def fail_first():
        if fake._cleanup_attempted:
            fake.clock = clock
            fake.start += timedelta(seconds=shift)
            raise ValueError(CANARY)
        return clock()

    fake.clock = fail_first
    public, record = checked_sdk(case)
    assert not public["passed"] and not public["reconciled"]
    assert sdk_timer.cleanup == ([] if arm is None else [arm])
    assert sdk_http.calls == (["open"] if arm is None else ["open", "stop"])
    assert record["recovery_observation"]["release_reason"] == reason


def test_fallback_utc_projection_charges_bracket_and_never_extends(monkeypatch):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    window = live._CleanupWindow(125., Decimal(".5"), base + timedelta(seconds=.25), 1_000_000.)
    adapter = SimpleNamespace(utc_now=lambda: base)
    samples = iter([1_000_000.1, 1_000_000.125, 1_000_000.2, 1_000_000.25, 1_000_000.3, 1_000_000.299])
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=samples.__next__))
    assert window.host_remaining(adapter=adapter) == .225
    assert window.host_deadline == Decimal("1000000.35")
    assert window.host_remaining(adapter=adapter) == .1
    with pytest.raises(live._InferredReleaseWithdrawn, match="clock_error"):
        window.host_remaining(adapter=adapter)


@pytest.mark.parametrize("phase", ["entry", "http"])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("left_us", [0, 1])
def test_fallback_expiry_keeps_last_measured_endpoint(
        case, sdk_http, sdk_timer, monkeypatch, phase, started, left_us):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.5)
    if started:
        sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=25.24)).timestamp()
    clock, utc, stop = fake.clock, fake.utc_now, fake._lab.stop_session
    guard, timer = live._guard_cleanup, signal.getitimer
    faults, inspected = [], []
    endpoint = 125.75 - left_us / 1e6

    def first_clock():
        if fake._cleanup_attempted:
            faults.append(clock())
            fake.clock = clock
            raise ValueError(CANARY)
        return clock()

    def slow_inspection(which):
        monkeypatch.setattr(signal, "getitimer", timer)
        inspected.append(clock())
        fake.now = endpoint
        return timer(which)

    def stamp():
        fake.utc_now = utc
        monkeypatch.setattr(signal, "getitimer", slow_inspection)
        return utc()

    def guarded(*args):
        result = guard(*args)
        if phase == "entry":
            fake.utc_now = stamp
        return result

    def enter(*args, **kwargs):
        assert phase == "http"
        fake.now += .125
        fake.utc_now = stamp
        return stop(*args, **kwargs)

    fake.clock, fake._lab.stop_session = first_clock, enter
    monkeypatch.setattr(live.time, "monotonic", clock)
    monkeypatch.setattr(live, "_guard_cleanup", guarded)
    public, record = checked_sdk(case)
    assert faults == [125.25] and sdk_http.calls == ["open"]
    assert not public["passed"] and not public["reconciled"]
    recovery = record["recovery_observation"]
    if phase == "entry":
        assert recovery["release_reason"] == "expired" and not record["close_http_samples"]
        checks = recovery["release_checks"]
    else:
        assert recovery["release_outcome"] == "authorized" and recovery["release_decision_at"] == 125.25
        checks = record["close_http_samples"]
    anchor = 125.25 if phase == "entry" else 125.375
    assert inspected == [anchor]
    stamp = (fake.start + timedelta(seconds=anchor - 100)).isoformat()
    assert checks[-1] == dict(at=endpoint, anchor=anchor, utc=stamp)
    checks[-1]["at"] = anchor
    with pytest.raises(ValueError):
        _replay_rehashed_trace(case, record)


@pytest.mark.parametrize("entered", [False, True])
def test_fallback_host_expiry_without_absolute_end(monkeypatch, entered):
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    window = live._CleanupWindow(125.25, Decimal(".5"), None, host_origin=1_000_000.,
                                 host_decision=1_000_000., last_utc=stamp, entered=entered)
    checks = []
    original = 125.375 if entered else None
    adapter = SimpleNamespace(_last_cleanup_invoke=original,
                              _cleanup_inferred_check=lambda bracket, *a, **kw: checks.append(bracket))
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: 1_000_000.5))
    with pytest.raises(live._InferredReleaseWithdrawn, match="expired"):
        window.host_remaining(adapter=adapter)
    assert checks == [dict(anchor=original or window.origin, at=125.75, utc=stamp.isoformat())]
    assert adapter._last_cleanup_invoke == (original if entered else 125.75)


def test_timer_inspection_never_undercharges_binary_endpoints():
    end_ns = 9_000_006 * 10**9 - 1000
    for offset_ns in range(128):
        end = end_ns + offset_ns
        for duration_us in (1, 2, 10, 31, 125, 250, 499, 500, 750, 999):
            start = end - duration_us * 1000
            charged = live._elapsed_upper(start / 10**9, end / 10**9)
            assert charged >= Decimal(duration_us) / 10**6
            if offset_ns == 32 and duration_us == 499:
                assert live._timer_expired(Decimal(".000500") - charged)


def test_timer_inspection_covers_double_rounding_of_nanosecond_clocks():
    for offset_ns in range(128):
        end = 37_000_006 * 10**9 + offset_ns - 1000
        for duration_us in range(1, 1000):
            start = end - duration_us * 1000
            charged = live._elapsed_upper(float(start) / 1e9, float(end) / 1e9)
            assert charged >= Decimal(duration_us) / 10**6, (offset_ns, duration_us)
    assert live._elapsed_upper(37_000_000., 37_000_000.) == 0
    with pytest.raises(ValueError, match="inspection clock"):
        live._elapsed_upper(0., 1e300)


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("phase", ["entry", "http"])
@pytest.mark.parametrize("delay,inspection_us,deadline_ns", [
    *((delay, None, None) for delay in (
        "floor", "feasible", "inspection", "cleanup_cap", "fresh", "last_1us", "last_2us")),
    *((delay, us, 9_000_006 * 10**9 + 32 + 25_250_000_000)
      for us in (500, 1000) for delay in ("last_1us", "last_2us")),
    *((delay, 500, 37_000_006 * 10**9 + offset)
      for offset in (0, 44) for delay in ("last_1us", "last_2us")),
])
def test_inferred_countdown_after_utc_observation(
        case, sdk_http, sdk_timer, monkeypatch, fallback, phase, delay, inspection_us, deadline_ns):
    # Round each endpoint independently, including the integer-to-float conversion.
    def before_deadline(us):
        return float(deadline_ns - us * 1000) / 1e9

    remainder_us = 1 if delay == "last_1us" else 2
    lifetime = 14. if delay in ("cleanup_cap", "fresh") else .25
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=lifetime)
    origin = before_deadline(inspection_us) - fake.boot if inspection_us else 100.
    monkeypatch.setattr(type(fake), "START_CLOCK", origin)
    fake.now = origin
    clock, utc, stop = fake.clock, fake.utc_now, fake._lab.stop_session
    guard, timer = live._guard_cleanup, signal.getitimer
    entries, samples = [], []

    def first_clock():
        if fallback and fake._cleanup_attempted:
            fake.clock = clock
            raise ValueError(CANARY)
        return clock()

    def slow_timer(which):
        monkeypatch.setattr(signal, "getitimer", timer)
        if delay == "fresh":
            # A fresh reading can still equal the full cap less inspection.
            fake.now += .000001
            return round(timer(which)[0], 6), 0.
        if delay.startswith("last_"):
            if inspection_us:
                assert fake.now == before_deadline(inspection_us)
                sdk_timer.expiry = before_deadline(0)
                fake.now = before_deadline(remainder_us)
                return inspection_us / 10**6, 0.
            # A stale 1 ms reading can leave only 1 or 2 us at entry.
            sdk_timer.expiry = fake.now + .001
            fake.now += .000999 if delay == "last_1us" else .000998
            return .001, 0.
        reading = timer(which)
        fake.now += .125
        return reading

    def delayed_utc():
        fake.utc_now = utc
        samples.append(clock())
        stamp = utc()
        if delay in ("inspection", "cleanup_cap", "fresh", "last_1us", "last_2us"):
            monkeypatch.setattr(signal, "getitimer", slow_timer)
        else:
            # Leave 1 us on a shorter watchdog or 125 ms on both clocks.
            fake.now += .124999 if delay == "floor" else .125
        return stamp

    def guarded(*args):
        result = guard(*args)
        if delay == "floor":
            sdk_timer.expiry -= .125
        if phase == "entry":
            fake.utc_now = delayed_utc
        return result

    def enter(*args, **kwargs):
        entries.append(clock())
        if phase == "http":
            fake.utc_now = delayed_utc
        return stop(*args, **kwargs)

    fake.clock, fake._lab.stop_session = first_clock, enter
    monkeypatch.setattr(live.time, "monotonic", lambda: fake.now)
    monkeypatch.setattr(live, "_guard_cleanup", guarded)
    _, record = checked_sdk(case)
    assert samples == [origin + 25.25]
    feasible = delay in ("feasible", "fresh", "last_2us")
    assert bool(entries) == (phase == "http" or feasible)
    assert sdk_http.calls == (["open", "stop"] if feasible else ["open"])
    recovery = record["recovery_observation"]
    assert recovery["release_outcome"] == ("authorized" if entries else "withdrawn")
    if delay in ("fresh", "last_1us", "last_2us"):
        at = (before_deadline(remainder_us) if inspection_us else
              samples[0] + {"fresh": .000001, "last_1us": .000999, "last_2us": .000998}[delay])
        if phase == "http":
            assert record["t_close_invoke"] == recovery["release_decision_at"] == samples[0]
            assert record["close_http_samples"][0]["at"] == at
        elif entries:
            assert record["t_close_invoke"] == recovery["release_decision_at"] == entries[0] == at


@pytest.mark.parametrize("delay_us,refund", [(0, 14), (1, 14), (1, 13), (500_000, 14)])
def test_final_timer_inspection_extends_release_bracket(case, sdk_http, sdk_timer, monkeypatch, delay_us, refund):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=14.125)
    _mock_unused(fake, sdk_http, float(refund))
    guard, timer, utc, stop = live._guard_cleanup, signal.getitimer, fake.utc_now, fake._lab.stop_session
    entries = []

    def inspect(which):
        monkeypatch.setattr(signal, "getitimer", timer)
        fake.now += delay_us / 1_000_000
        return timer(which)

    def delayed_utc():
        fake.utc_now = utc
        stamp = utc()
        fake.now += .125
        monkeypatch.setattr(signal, "getitimer", inspect)
        return stamp

    def guarded(*args):
        result = guard(*args)
        fake.utc_now = delayed_utc
        return result

    def enter(*args, **kwargs):
        entries.append(fake.now)
        return stop(*args, **kwargs)

    monkeypatch.setattr(live, "_guard_cleanup", guarded)
    fake._lab.stop_session = enter
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    at = 125.375 + delay_us / 1_000_000
    assert entries == [at] and recovery["release_decision_at"] == record["t_close_invoke"] == at
    wrapper, decision = recovery["release_checks"]
    assert decision == dict(wrapper, at=at) and decision["anchor"] == 125.25
    assert public["reconciled"] is (refund == 13 or delay_us == 0)
    assert not live._valid_release_checks(dict(record, t_close_invoke=at - .000001))


def test_refused_submission_preserves_earlier_utc_peak(case, sdk_http, sdk_timer):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    utc = fake.utc_now
    peak = fake.start + timedelta(seconds=25.375, microseconds=1)

    def first_submit():
        if getattr(fake, "_before_submit_invoke", None):
            fake.utc_now = utc
            return peak
        return utc()

    fake.utc_now = first_submit
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"] and record["breach"] == "dispatch"
    assert not public["reconciled"] and not public["passed"]
    assert record["submit_clock_samples"][0]["utc"] == live._before_close(record) == peak.isoformat()
    assert "postflight_utc" in record["clock_errors"] and record["postflight_reversal_utc"] == utc().isoformat()
    earlier = dict(record, postflight_utc=record["postflight_reversal_utc"])
    del earlier["postflight_reversal_utc"]
    assert not live._close_utc_in_order(earlier)
    assert not live._close_utc_in_order(dict(record, t_close_start_utc=utc().isoformat()))
    # Opening checks constrain recovery even if a later observation is earlier.
    inferred = dict(record, recovery_observation=dict(observed_utc=utc().isoformat()),
                    open_clock_samples=[dict(utc=peak.isoformat())])
    assert live._before_close(inferred) == live._before_postflight(inferred) == peak.isoformat()


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("window_ns,timer_ns", [(0, 0), (1000, 1000), (2000, 1000), (1000, 2000), (2000, 2000)])
def test_inferred_http_send_requires_more_than_one_microsecond(
        case, sdk_http, sdk_timer, monkeypatch, fallback, window_ns, timer_ns):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.25)
    clock, stop, read_timer = fake.clock, fake._lab.stop_session, signal.getitimer
    entered = []

    def sample():
        if fallback and fake._cleanup_attempted:
            fake.clock = clock
            raise ValueError(CANARY)
        return clock()

    def enter(*args, **kwargs):
        entered.append(fake.now)
        fake.now = (125_500_000_000 - window_ns) / 1_000_000_000
        return stop(*args, **kwargs)

    def countdown(which):
        if entered and sdk_timer.expiry:
            return timer_ns / 1_000_000_000, 0.
        return read_timer(which)

    fake.clock, fake._lab.stop_session = sample, enter
    monkeypatch.setattr(live.time, "monotonic", lambda: fake.now)
    monkeypatch.setattr(signal, "getitimer", countdown)
    public, record = checked_sdk(case)
    assert entered == [125.25] and not public["passed"]
    assert record["recovery_observation"]["release_outcome"] == "authorized"
    if min(window_ns, timer_ns) > 1000:
        assert sdk_http.calls == ["open", "stop"]
    else:
        assert sdk_http.calls == ["open"]
        assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"


@pytest.mark.parametrize("origin,now", [(None, 80.), (80., 79.), (80., float("nan")), (float("inf"), 80.)])
def test_inferred_cleanup_cannot_use_incomparable_host_clock(monkeypatch, origin, now):
    adapter = object.__new__(ADAPTER_CLASS)
    adapter._cleanup_inferred_check = lambda *args, **kwargs: None
    adapter._cleanup_window = live._CleanupWindow(125., Decimal(".25"), None, origin)
    adapter.clock = lambda: None
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: now))
    arms = []
    monkeypatch.setattr(signal, "setitimer", lambda which, seconds: arms.append(seconds))
    with pytest.raises(live._InferredReleaseWithdrawn, match="clock_error"):
        adapter.call(lambda: pytest.fail("unproven inferred release"), cleanup=True)
    assert not any(arms)


def test_inferred_fallback_refuses_nonconverging_timer(case, sdk_http, sdk_timer, monkeypatch):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.25)
    read_timer, clock = signal.getitimer, fake.clock

    def overlong(which):
        if fake._cleanup_attempted and sdk_timer.expiry:
            return .5, 0.
        return read_timer(which)

    def first_sample():
        if fake._cleanup_attempted:
            fake.clock = clock
            raise ValueError(CANARY)
        return clock()

    fake.clock = first_sample
    monkeypatch.setattr(signal, "getitimer", overlong)
    public, record = checked_sdk(case)
    assert len(sdk_timer.cleanup) == 9 and sdk_http.calls == ["open"]
    assert not public["reconciled"] and record["recovery_observation"]["release_reason"] == "watchdog"


@pytest.mark.parametrize("bad", [10**350, -(10**350), [], {}, True, None])
def test_json_projection_keeps_valid_siblings_and_rejects_malformed_financial_proof(bad):
    row = dict(session_id=SID, config_version=bad, chamber_model=bad, started_on=bad,
               duration_seconds=90, expires_on=190.)
    expected = dict(row, config_version=None, chamber_model=None, started_on=None)
    assert live._session_observation(row) == expected
    assert live._project_stop_response(dict(row, unused_seconds=bad, refund=0)) == dict(
        expected, unused_seconds=None, refund=0)
    assert live._project_stop_response(dict(row, unused_seconds=0, refund=bad)) == dict(
        expected, unused_seconds=0, refund=None)
    account = dict(wallet=dict(credits=bad), sessions=[row], experiments=[dict(status="queued", chamber_id=bad)])
    adapter = object.__new__(ADAPTER_CLASS)
    adapter._lab = SimpleNamespace(get_account=lambda: account)
    adapter.call = lambda op, **kwargs: op()
    assert adapter.account_snapshot() == dict(
        wallet_credits=None, active_sessions=[expected],
        active_experiments=[dict(status="queued", chamber_id=None, experiment_id=None)])
    for field in CHARGE:
        charge = dict(CHARGE, **{field: bad})
        invalid = "" if field == "session_id" and bad is not None else None
        assert live._transactions([charge]) == [dict(CHARGE, **{field: invalid})]
        assert not live.reconcile_b1_transactions([], [charge], wallet_after=368, session_id=SID)["matched"]
    # Non-session prior rows (e.g. credit top-ups) with session_id=None remain valid in history.
    topup = dict(TOPUP, session_id=None)
    assert live.reconcile_b1_transactions([topup], [CHARGE, topup], wallet_after=368, session_id=SID)["matched"]


@pytest.mark.parametrize("field", ["started_on", "duration_seconds", "config_version", "session_id"])
@pytest.mark.parametrize("lifetime", [-.25, 39.75])
def test_huge_opening_integer_never_authorizes_recovery(case, sdk_http, sdk_timer, field, lifetime):
    _mock_release_window(case, sdk_http, inferred=True, lifetime=lifetime)
    sdk_http.opening[field] = 10**350
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open"] and record["opening_uncertain"]
    if field == "session_id":
        # The SDK can construct a handle with a numeric ID, then reject
        # that ID locally on its only attempted stop.
        assert record["breach"] == "session_identity" and record["recovery_observation"] is None
        assert record["close_interruption"] is not None and case.fake._cleanup_attempted
    else:
        assert record["recovery_observation"]["release_outcome"] == "not_eligible"
    assert not public["reconciled"] and public["opening_uncertain"]
    assert record["opening_timing"]["expires_on"] == sdk_http.opening["expires_on"]
    assert {**record["opening_timing"], **record["opening_identity"]}[field] is None


@pytest.mark.parametrize("field", ["unused_seconds", "refund", "started_on", "config_version", "session_id"])
def test_huge_stop_integer_cannot_look_like_an_omitted_field(case, sdk_http, sdk_timer, field):
    _mock_unused(case.fake, sdk_http, 0.)
    sdk_http.stopping[field] = 10**350
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert record["stop_response"] == dict(sdk_http.stopping, **{field: None})
    assert record["close_interruption"] is None and not public["reconciled"] and not public["passed"]


@pytest.mark.parametrize("failure", ["decode", "invalid_session", "empty", "projection"])
def test_failed_opening_capture_stays_unresolved(case, sdk_http, sdk_timer, monkeypatch, failure):
    import requests

    if failure in ("invalid_session", "empty"):
        sdk_http.opening = [] if failure == "invalid_session" else {}
    else:
        def interrupt(*args, **kwargs):
            raise ValueError(CANARY)

        if failure == "decode":
            send = requests.adapters.HTTPAdapter.send

            def broken_decoder(*args, **kwargs):
                response = send(*args, **kwargs)
                response.json = interrupt
                return response

            monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", broken_decoder)
        else:
            original = live._session_identity

            def project(row):
                monkeypatch.setattr(live, "_session_identity", original)
                return interrupt()

            monkeypatch.setattr(live, "_session_identity", project)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open"] and record["opening_identity"] == {"session_id": None}
    assert not public["reconciled"] and public["opening_uncertain"] and record["opening_uncertain"]
    if failure == "projection":
        assert record["opening_timing"]["expires_on"] == sdk_http.opening["expires_on"]


@pytest.mark.parametrize("source", ["deadline_remaining_s", "expires_on"])
@pytest.mark.parametrize("mode", ["late", "metadata", "late_invalid", "property"])
@pytest.mark.parametrize("refund", [2, 3])
def test_handle_limits_apply_before_early_exit(case, sdk_http, sdk_timer, monkeypatch, source, mode, refund):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, float(refund))
    create = fake._lab.new_session
    reads = []

    def unavailable(self):
        reads.append("expires_at")
        raise AttributeError(CANARY)

    if mode in ("property", "late_invalid"):
        monkeypatch.setattr(Session, "expires_at", property(unavailable), raising=False)

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        if source == "deadline_remaining_s":
            session.deadline_remaining_s = 2.5
        else:
            session.expires_on = (fake.utc_now() + timedelta(seconds=2.5)).timestamp()
        if mode == "metadata":
            session._codebase_version = "changed"
        if mode.startswith("late"):
            with pytest.raises(TimeoutError):
                signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
        return session

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    evidence = record["provider_deadline"]
    assert sdk_http.calls == ["open", "stop"] and max(sdk_timer.cleanup) == 2.5
    assert record["breach"] == ("admission" if mode == "property" else "session_identity")
    assert record["interruption"]["diagnostic"]["error_class"] == (
        "TimeoutError" if mode.startswith("late") else "ValueError")
    assert evidence["source"] == source and record["cleanup_ts"] == record["t_open"] + 2.5
    assert (record["cleanup_ts"], record["deadline_ts"], record["timing"]["deadline_s"]) == live._session_cutoffs(record)
    assert not public["passed"] and public["reconciled"] is (refund == 2)
    if mode in ("property", "late_invalid"):
        assert reads == evidence["invalid_sources"] == ["expires_at"]
        closed = json.loads((case.out / "events.jsonl").read_bytes().splitlines()[-1])
        assert closed["provider_deadline_sha256"] == bridge.digest(evidence)
        with pytest.raises(ValueError, match="invalid provider deadline"):
            _replay_rehashed_trace(case, dict(record, provider_deadline=dict(evidence, invalid_sources=[])))
    else:
        assert "invalid_sources" not in evidence
        if refund == 2:
            with pytest.raises(ValueError, match="missing authoritative provider deadline"):
                _replay_rehashed_trace(case, dict(record, provider_deadline=None))


@pytest.mark.parametrize("source,opening", [
    ("deadline_remaining_s", False), ("deadline_remaining_s", True),
    ("expires_on", False), ("expires_on", True), ("opening.expires_on", True),
])
@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("refund", [2, 3])
def test_handle_deadlines_survive_boot_utc_fault(case, sdk_http, sdk_timer, source, opening, fault, refund):
    lifetime = 2.5 if source == "opening.expires_on" else 62.
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=lifetime)
    if not opening:
        del sdk_http.opening["expires_on"]
    _mock_unused(fake, sdk_http, float(refund))
    create, now = fake._lab.new_session, fake.utc_now
    opened = fake.start + timedelta(seconds=fake.boot)
    end = opened + timedelta(seconds=2.5)

    def unavailable():
        fake.utc_now = now
        raise ValueError(CANARY)

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        if source == "deadline_remaining_s":
            session.deadline_remaining_s = lambda: 2.5
        elif source == "expires_on":
            session.expires_on = end.timestamp()
        stop = session.stop

        def without_echo():
            stop()

        session.stop = without_echo
        if fault:
            fake.utc_now = unavailable
        return session

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"] and max(sdk_timer.cleanup) == 2.5
    assert not public["passed"] and record["breach"] == "admission"
    assert record["clock_errors"] == (["open_utc"] if fault else [])
    assert record["stop_response"] is None
    assert public["reconciled"] is (refund == 2 and not (fault and opening))
    evidence = record["provider_deadline"]
    assert evidence["source"] == source
    assert evidence["monotonic_cutoff"] == record["cleanup_ts"] == record["t_open"] + 2.5
    assert evidence["observed_utc"] == record["t_open_utc"] == (None if fault else opened.isoformat())
    expected = end.isoformat()
    if fault and source == "deadline_remaining_s":
        expected = (opened + timedelta(seconds=lifetime)).isoformat() if opening else None
    assert evidence["provider_deadline_utc"] == expected
    if fault and opening:
        with pytest.raises(ValueError, match="missing authoritative provider deadline"):
            _replay_rehashed_trace(case, dict(record, provider_deadline=None))


@pytest.mark.parametrize("source", ["deadline_remaining_s", "expires_on"])
@pytest.mark.parametrize("refund", [2, 3])
@pytest.mark.parametrize("opening", [False, True])
def test_handle_deadlines_survive_boot_monotonic_fault(case, sdk_http, sdk_timer, source, refund, opening):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, float(refund))
    if not opening:
        del sdk_http.opening["expires_on"]
    create, clock = fake._lab.new_session, fake.clock
    end = fake.start + timedelta(seconds=fake.boot + 2.5)

    def unavailable():
        fake.clock = clock
        raise ValueError(CANARY)

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        setattr(session, source, 2.5 if source == "deadline_remaining_s" else end.timestamp())
        fake.clock = unavailable
        return session

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    evidence = record["provider_deadline"]
    assert sdk_http.calls == ["open", "stop"] and sdk_timer.cleanup == [2.5]
    assert record["clock_errors"] == ["open"] and record["t_open"] == record["t0"]
    assert record["t_opening_received"] is record["opening_received_utc"] is None
    assert (record["t_open"], record["t_open_utc"]) not in list(live._provider_anchors(record))
    assert not public["passed"] and public["reconciled"] is (refund == 2)
    assert evidence["source"] == source and evidence["provider_deadline_utc"] == end.isoformat()
    assert evidence["monotonic_cutoff"] == record["cleanup_ts"] == record["t0"] + fake.boot + 2.5
    assert live._CleanupWindow.from_record(record, record["t_close_start"]).seconds == Decimal("2.5")
    if opening and refund == 2:
        with pytest.raises(ValueError, match="missing authoritative provider deadline"):
            _replay_rehashed_trace(case, dict(record, provider_deadline=None))


def test_unobserved_boot_retains_relative_timer_without_proving_refund(case, sdk_http, sdk_timer):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 2.)
    del sdk_http.opening["expires_on"]
    create, clock, utc = fake._lab.new_session, fake.clock, fake.utc_now

    def unavailable():
        fake.clock = clock
        raise ValueError(CANARY)

    def unavailable_utc():
        fake.utc_now = utc
        raise ValueError(CANARY)

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        handle.deadline_remaining_s = 2.5
        stop = handle.stop

        def without_echo():
            stop()

        handle.stop = without_echo
        fake.clock, fake.utc_now = unavailable, unavailable_utc
        return handle

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    evidence = record["provider_deadline"]
    assert sdk_http.calls == ["open", "stop"] and sdk_timer.cleanup == [1.]
    assert record["clock_errors"] == ["open", "open_utc"] and record["stop_response"] is None
    assert evidence["sources"] == {"deadline_remaining_s": 2.5}
    assert evidence["observed_utc"] is evidence["provider_deadline_utc"] is None
    assert evidence["monotonic_cutoff"] == record["cleanup_ts"] == record["t0"] + 2.5
    assert not public["passed"] and not public["reconciled"]


@pytest.mark.parametrize("mode", ["valid", "short", "error"])
def test_deadline_uses_custom_getattribute_once(case, sdk_http, sdk_timer, monkeypatch, mode):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    create, lookup = fake._lab.new_session, Session.__getattribute__
    reads = []

    def access(self, field):
        if field == "expires_on":
            reads.append(field)
            if mode == "error":
                raise ValueError(CANARY)
            if mode == "short":
                return (fake.utc_now() + timedelta(seconds=2.5)).timestamp()
        return lookup(self, field)

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        session.expires_on = (fake.utc_now() + timedelta(seconds=58.5)).timestamp()
        monkeypatch.setattr(Session, "__getattribute__", access)
        return session

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    assert reads == ["expires_on"]
    assert public["passed"] is ("batch" in sdk_http.calls) is (mode == "valid")
    assert sdk_http.calls.count("stop") == 1
    if mode == "error":
        assert record["provider_deadline"]["invalid_sources"] == ["expires_on"]
    elif mode == "short":
        assert sdk_timer.cleanup == [2.5]


def test_absolute_deadline_requires_a_surviving_clock_pair():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    sources = {"expires_at": (base + timedelta(seconds=27)).isoformat()}
    with pytest.raises(ValueError, match="invalid provider deadline"):
        live._deadline_evidence(sources, None, 125.)
    evidence = live._deadline_evidence(sources, None, 125., open_invoke=100., open_checked_utc=base,
                                       open_anchors=[(100., base + timedelta(seconds=1))])
    assert evidence["observed_utc"] is None and evidence["monotonic_cutoff"] == 126.


@pytest.mark.parametrize("lookup", ["dynamic", "declared", "broken"])
def test_declared_deadline_failure_cannot_be_masked_by_dynamic_fallback(
        case, sdk_http, sdk_timer, monkeypatch, lookup):
    history = []
    end = case.fake.start + timedelta(seconds=85)

    def dynamic(self, field):
        if field != "expires_at":
            raise AttributeError(field)
        history.append("dynamic")
        return end

    def declared(self):
        history.append("declared")
        if lookup == "broken":
            raise AttributeError(CANARY)
        return end

    monkeypatch.setattr(Session, "__getattr__", dynamic, raising=False)
    if lookup != "dynamic":
        monkeypatch.setattr(Session, "expires_at", property(declared), raising=False)
    public, record = checked_sdk(case)
    assert history == ["dynamic" if lookup == "dynamic" else "declared"]
    evidence = record["provider_deadline"]
    assert public["passed"] is (lookup != "broken")
    if lookup == "broken":
        assert sdk_http.calls == ["open", "stop"] and record["breach"] == "admission"
        assert evidence["invalid_sources"] == ["expires_at"] and evidence["source"] == "opening.expires_on"
    else:
        assert sdk_http.calls == ["open", "batch", "stop"]
        assert "invalid_sources" not in evidence and evidence["sources"]["expires_at"] == end.isoformat()


def test_dynamic_deadline_source_still_supported():
    class Dynamic:
        def __getattr__(self, field):
            if field == "deadline_remaining_s":
                return lambda: 2.5
            raise AttributeError(field)

    evidence = live._provider_deadline(Dynamic(), None, 125., observed_utc=datetime(2026, 1, 1, tzinfo=UTC))
    assert evidence["sources"] == {"deadline_remaining_s": 2.5}
    assert evidence["monotonic_cutoff"] == 127.5 and "invalid_sources" not in evidence


@pytest.mark.parametrize("outcome", ["late", "metadata", "admission"])
def test_no_valid_deadline_preserves_first_refusal(case, sdk_http, sdk_timer, outcome):
    fake = case.fake
    create = fake._lab.new_session
    del sdk_http.opening["expires_on"]
    reads = []

    def invalid():
        reads.append(1)
        return 10**350

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        session.deadline_remaining_s = invalid
        if outcome == "late":
            with pytest.raises(TimeoutError):
                signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
        if outcome == "metadata":
            session._codebase_version = "changed"
        return session

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    assert reads == [1] and sdk_http.calls == ["open", "stop"]
    assert record["provider_deadline"] is None and not public["passed"]
    assert record["breach"] == ("admission" if outcome == "admission" else "session_identity")
    assert record["interruption"]["diagnostic"]["error_class"] == ("TimeoutError" if outcome == "late" else "ValueError")


@pytest.mark.parametrize("stage", ["postarm", "second_clock", "entry", "send"])
@pytest.mark.parametrize("change", ["clean", "expired", "reversed", "slow_read"])
def test_inferred_release_requires_fresh_utc_at_each_boundary(
        case, sdk_http, sdk_timer, monkeypatch, stage, change):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.25)
    clock, utc, countdown = fake.clock, fake.utc_now, signal.getitimer
    guard, stop = live._guard_cleanup, fake._lab.stop_session
    injected, entries = [], []
    samples = 0

    def inject(point):
        if point != stage or injected:
            return
        injected.append(point)
        if change == "slow_read":
            def delayed():
                fake.utc_now = utc
                stamp = utc()
                fake.now += .32
                return stamp

            fake.utc_now = delayed
        elif change != "clean":
            fake.start += timedelta(seconds=.32 if change == "expired" else -.001)

    def sample():
        nonlocal samples
        if fake._cleanup_attempted:
            samples += 1
            if samples == 2 and stage == "second_clock":
                inject(stage)
                raise ValueError(CANARY)
        return clock()

    def inspect(which):
        if fake._cleanup_attempted and sdk_timer.expiry:
            inject("postarm")
        return countdown(which)

    def guarded(*args):
        result = guard(*args)
        inject("entry")
        return result

    def enter(*args, **kwargs):
        entries.append(fake.now)
        inject("send")
        return stop(*args, **kwargs)

    fake.clock, fake._lab.stop_session = sample, enter
    monkeypatch.setattr(signal, "getitimer", inspect)
    monkeypatch.setattr(live, "_guard_cleanup", guarded)
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert injected == [stage] and not public["passed"]
    assert sdk_http.calls == (["open", "stop"] if change == "clean" else ["open"])
    if change == "clean" or stage == "send":
        assert len(entries) == 1 and record["cleanup_session_id"] == SID
        assert recovery["release_outcome"] == "authorized"
        if change == "clean":
            assert recovery["stopped_session_id"] == SID
        else:
            assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    else:
        assert not entries and "cleanup_session_id" not in record
        assert recovery["release_outcome"] == "withdrawn"
        assert recovery["release_reason"] == ("clock_error" if change == "reversed" else "expired")
        assert public["opening_uncertain"] and not public["reconciled"]


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("stalled", [False, True])
@pytest.mark.parametrize("pause", ["idle", "send"])
def test_inferred_release_projects_start_from_host_bracket_and_replays(
        case, sdk_http, sdk_timer, monkeypatch, fallback, stalled, pause):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.75)
    sample, clock, countdown, stop = live._sample, fake.clock, signal.getitimer, fake._lab.stop_session
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=fake.boot - .03125)).timestamp()
    # The two monotonic clocks have different origins but advance together.
    monkeypatch.setattr(live.time, "monotonic", lambda: 1_000_000. + fake.now)
    faults = []

    def decision(adapter, record, phase, **kwargs):
        # Charging this delay twice would put a valid start after the snapshot.
        if phase == "recovery_release":
            fake.now += .0625
        return sample(adapter, record, phase, **kwargs)

    def first_sample():
        if fake._cleanup_attempted and fallback:
            fake.clock = clock
            faults.append(fake.now)
            raise ValueError(CANARY)
        return clock()

    def delay(stage):
        if stage == pause:
            fake.now += .125
            if stalled:
                fake.start -= timedelta(seconds=.125)

    def idle(which):
        if fake._cleanup_attempted:
            monkeypatch.setattr(signal, "getitimer", countdown)
            delay("idle")
        return countdown(which)

    def enter(*args, **kwargs):
        delay("send")
        return stop(*args, **kwargs)

    fake.clock, fake._lab.stop_session = first_sample, enter
    monkeypatch.setattr(live, "_sample", decision)
    monkeypatch.setattr(signal, "getitimer", idle)
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    wrapper, candidate = recovery["release_checks"][0], recovery["release_checks"][-1]
    assert bool(faults) is fallback and not public["passed"]
    assert wrapper["at"] == wrapper["anchor"] + .0625
    # Only a pre-entry delay belongs to the sealed SDK invocation.
    elapsed = .125 if pause == "idle" else 0.
    assert candidate["anchor"] == candidate["at"] == wrapper["at"] + elapsed
    assert datetime.fromisoformat(candidate["utc"]) - datetime.fromisoformat(wrapper["utc"]) == timedelta(
        seconds=.0625 if stalled else .0625 + elapsed)
    assert sdk_http.calls == (["open"] if stalled else ["open", "stop"])
    assert public["reconciled"] is (not stalled and not fallback)
    if stalled and pause == "idle":
        assert public["opening_uncertain"]
        assert recovery["release_outcome"] == "withdrawn" and recovery["release_reason"] == "chronology"
        assert recovery["release_decision_at"] is None and "cleanup_session_id" not in record
    else:
        assert recovery["release_outcome"] == "authorized" and recovery["release_reason"] is None
        assert recovery["release_decision_at"] == candidate["at"] == record["t_close_invoke"]
        assert candidate["at"] <= record["t_close_end"]
        if stalled:
            assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"
        else:
            assert recovery["stopped_session_id"] == SID
    # The wrapper alone cannot justify the same recorded decision on replay.
    forged = dict(recovery, release_checks=[wrapper])
    with pytest.raises(ValueError):
        _replay_rehashed_trace(case, dict(record, recovery_observation=forged))


@pytest.mark.parametrize("sample", [2, 3, 4, 5])
def test_inferred_bracket_reversal_is_terminal(case, sdk_http, sdk_timer, sample):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.75)
    clock, reads = fake.clock, []

    def reverse_once():
        if fake._cleanup_attempted:
            reads.append(clock())
            if len(reads) == sample:
                fake.clock = clock
                return clock() - .001
        return clock()

    fake.clock = reverse_once
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert len(reads) == sample and sdk_http.calls == ["open"]
    assert not public["reconciled"] and "cleanup_session_id" not in record
    assert recovery["release_outcome"] == "withdrawn" and recovery["release_reason"] == "clock_error"


def test_inferred_start_needs_comparable_host_clock(case, sdk_http, sdk_timer, monkeypatch):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=.75)
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=25.)).timestamp()
    host, clock = SimpleNamespace(now=1_000_000.), fake.clock
    monkeypatch.setattr(live.time, "monotonic", lambda: host.now)

    def fail_first():
        if fake._cleanup_attempted:
            fake.clock = clock
            host.now += .125  # Adapter time cannot corroborate this elapsed interval.
            raise ValueError(CANARY)
        return clock()

    fake.clock = fail_first
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert sdk_http.calls == ["open"] and "cleanup_session_id" not in record
    assert recovery["release_outcome"] == "withdrawn" and recovery["release_reason"] == "clock_error"
    assert recovery["release_checks"][-1]["at"] == recovery["release_checks"][0]["at"] + .125
    assert not public["reconciled"] and public["opening_uncertain"]


def test_open_session_accepts_class_level_json_method_without_local_bytes():
    class ClassJsonResponse:
        def json(self):
            return {"session": {"session_id": SID, "chamber_id": live.CHAMBER_ID, "duration_seconds": 90}}

    adapter = object.__new__(live.LiveB1ChamberAdapter)
    adapter._opened = adapter._cleanup_attempted = False
    adapter.deadline_ts = 100.

    def new_session(*args, **kwargs):
        adapter._lab._API.make_request("POST", "sessions")
        return SimpleNamespace(session_id=SID)

    adapter._lab = SimpleNamespace(
        _API=SimpleNamespace(make_request=lambda *a, **kw: ClassJsonResponse()),
        new_session=new_session,
    )
    adapter.call = lambda fn, *args, **kwargs: fn(*args)
    session = adapter.open_session(live.CHAMBER_ID, live.CONFIG, live.B1_GROSS_CAP)
    assert session.opening_identity == {"session_id": SID, "chamber_id": live.CHAMBER_ID}
    assert session.opening_timing == {"duration_seconds": 90}


@pytest.mark.parametrize("source", [live._DURATION_END, live._BOOKED_END])
@pytest.mark.parametrize("bad", ["not-a-number", "NaN", "Infinity", "-10", "0"])
def test_string_derived_deadlines_reject_invalid_or_nonpositive_decimals(source, bad):
    opened = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError):
        live._deadline_instant(source, bad, opened)
    evidence = live._deadline_evidence(
        {source: bad, "deadline_remaining_s": 50.}, opened, 100., open_anchors=[(100., opened)])
    assert evidence["source"] == "deadline_remaining_s" and evidence["invalid_sources"] == [source]


def test_finalize_custody_survives_broken_combined_headers_when_raw_headers_exist():
    import urllib3

    csv_text = "a,b\n1,2\n"
    body = ("--B1\r\nContent-Type: text/csv\r\n\r\n" + csv_text + "\r\n--B1--\r\n").encode()

    class BrokenCombinedResponse:
        status_code = 200
        _content_consumed = True
        _content = body
        encoding = "utf-8"
        raw = SimpleNamespace(headers=urllib3.HTTPHeaderDict({"Content-Type": "multipart/mixed; boundary=B1"}))

        @property
        def headers(self):
            raise ValueError("combined headers unavailable")

    reader = live._SdkCsvReader()
    reader.observe_response(BrokenCombinedResponse())
    reader.finalize_custody()
    assert len(reader.parts) == 1 and reader.parts[0]["raw_csv_utf8"] == csv_text
    assert reader.parts[0]["status"] == "inspection_failed" and reader._observed_response is None


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("stalled", [False, True])
@pytest.mark.parametrize("phase", ["recovery_release", "http"])
def test_recovered_clock_brackets_fresh_utc_after_pause(
        case, sdk_http, sdk_timer, monkeypatch, fallback, stalled, phase):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=25.225)).timestamp()
    sample, clock, stop = live._sample, fake.clock, fake._lab.stop_session
    entries, faults = [], []

    def pause():
        fake.now += .080
        if stalled:
            fake.start -= timedelta(milliseconds=80)

    def decision(adapter, record, stage, **kwargs):
        at = sample(adapter, record, stage, **kwargs)
        if stage == phase:
            # The sample is already fixed when the host decision bracket widens.
            pause()
        return at

    def first_clock():
        if fallback and fake._cleanup_attempted:
            fake.clock = clock
            faults.append(clock())
            raise ValueError(CANARY)
        return clock()

    def enter(*args, **kwargs):
        entries.append(clock())
        if phase == "http":
            pause()
        return stop(*args, **kwargs)

    # At HTTP the host clock stays still so only the recovered adapter can
    # establish that the projected start is 55 ms after the snapshot.
    if phase == "recovery_release":
        monkeypatch.setattr(live.time, "monotonic", lambda: 1_000_000. + fake.now)
    monkeypatch.setattr(live, "_sample", decision)
    fake.clock, fake._lab.stop_session = first_clock, enter
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert bool(faults) is fallback and not public["passed"]
    assert recovery["snapshot_at"] == recovery["release_checks"][0]["at"] == 125.25
    assert sdk_http.calls == (["open"] if stalled else ["open", "stop"])
    checks = recovery["release_checks"] if phase == "recovery_release" else record["close_http_samples"]
    expected = recovery["snapshot_utc"] if stalled else (fake.start + timedelta(seconds=25.33)).isoformat()
    assert any(c["anchor"] == 125.33 and c["utc"] == expected for c in checks)
    if stalled and phase == "recovery_release":
        assert not entries and recovery["release_outcome"] == "withdrawn"
        assert recovery["release_reason"] == "chronology" and recovery["release_decision_at"] is None
        assert public["opening_uncertain"] and not public["reconciled"]
        assert record["close_http_samples"] == [] and "cleanup_session_id" not in record
        assert not live._consistent_clock(dict(record, close_http_samples=checks[-1:]))
        forged = dict(recovery, release_checks=recovery["release_checks"][:-1])
        with pytest.raises(ValueError, match="release expiry"):
            _replay_rehashed_trace(case, dict(record, recovery_observation=forged))
    else:
        assert entries == [125.33 if phase == "recovery_release" else 125.25]
        assert recovery["release_outcome"] == "authorized"
        assert recovery["release_decision_at"] == record["t_close_invoke"] == entries[0]
        if stalled:
            assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"


@pytest.mark.parametrize("fault", ["leading", "utc", "trailing", "reverse"])
def test_inferred_start_cannot_outlive_a_failed_recovered_bracket(case, sdk_http, sdk_timer, fault):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    sdk_http.opening["started_on"] = (fake.start + timedelta(seconds=25.)).timestamp()
    clock, utc = fake.clock, fake.utc_now
    reads = []

    def sample():
        if fake._cleanup_attempted:
            reads.append("mono")
            if len(reads) == 1 or (len(reads) == 2 and fault == "leading"):
                raise ValueError(CANARY)
            if len(reads) == 3:
                if fault == "trailing":
                    raise TimeoutError(CANARY)
                if fault == "reverse":
                    return clock() - .001
        return clock()

    def stamp():
        if fault == "utc" and len(reads) == 2:
            raise ValueError(CANARY)
        return utc()

    fake.clock, fake.utc_now = sample, stamp
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert sdk_http.calls == ["open"] and "cleanup_session_id" not in record
    assert recovery["release_outcome"] == "withdrawn" and recovery["release_reason"] == "clock_error"
    assert not public["reconciled"] and public["opening_uncertain"]


@pytest.mark.parametrize("skew_us,refund,read_time", [
    (0, 15, 0.), (1, 14, 0.), (1, 15, 0.), (125_000, 15, 0.), (125_000, 15, .03125),
])
def test_close_http_samples_tighten_refund_on_replay(case, sdk_http, sdk_timer, skew_us, refund, read_time):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=15.)
    _mock_unused(fake, sdk_http, float(refund))
    fake.close = .25 - read_time
    stop, utc = fake._lab.stop_session, fake.utc_now
    observed = fake.start + timedelta(seconds=25.375, microseconds=skew_us)

    def read_utc():
        if "stop" in sdk_http.calls:
            return utc()
        if fake.now == 125.375:
            fake.now += read_time
        return observed

    def enter(*args, **kwargs):
        fake.now += .125
        fake.utc_now = read_utc
        try:
            return stop(*args, **kwargs)
        finally:
            fake.utc_now = utc

    fake._lab.stop_session = enter
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert sdk_http.calls == ["open", "stop"] and not public["passed"]
    assert record["t_close_invoke"] == recovery["release_decision_at"] == 125.25
    assert recovery["release_checks"][-1]["at"] == 125.25 and record["t_close_end"] == 125.625
    check = dict(anchor=125.375, at=125.375 + read_time, utc=observed.isoformat())
    assert record["close_http_samples"].count(check) == 1
    if read_time:
        assert dict(check, at=check["anchor"]) not in record["close_http_samples"]
    _, end = live._session_interval(record, discovery=False)
    maximum = Decimal(15) - Decimal(skew_us) / 1_000_000
    assert live._settlement_remaining(
        record, end, record["t_close_invoke"], datetime.fromisoformat(record["t_close_invoke_utc"])) == maximum
    billing = read(case.out / live._BILLING)
    assert live._billing(record) == billing
    assert billing["matched"] is public["reconciled"] is (refund <= maximum)
    assert billing["opening_uncertain"] is public["opening_uncertain"] is (refund > maximum)

    if skew_us == 0:
        # Even a removed observation that leaves the refund unchanged must
        # disagree with the closed event after the outer hashes are rebuilt.
        with pytest.raises(ValueError, match="invalid event sequence"):
            _replay_rehashed_trace(case, dict(record, close_http_samples=[]))
    if skew_us == 1 and refund == 15:
        events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
        for invalid in (
            {}, [dict(check, extra=True)], [dict(check, anchor=float("nan"))],
            [dict(check, anchor=125.)], [dict(check, at=125.75)], [dict(check, at=125.25)],
            [dict(check, utc=record["open_checked_utc"])], [dict(check, utc=case.grant["expires_utc"])],
            [dict(check, utc=check["utc"].replace("+00:00", "Z"))],
            [check, dict(check, anchor=125.25)], [check, dict(check, utc=record["t_close_invoke_utc"])],
        ):
            with pytest.raises(ValueError, match="invalid B1 clock"):
                live._verify_trace(dict(record, close_http_samples=invalid), events, case.grant, [])
        # Removing the tighter observation contradicts the sealed billing result.
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, close_http_samples=[]))


@pytest.mark.parametrize("source,rollback,refund", [
    ("deadline_remaining_s", 0., 3), ("deadline_remaining_s", .7, 3), ("deadline_remaining_s", .7, 2),
    ("expires_on", 0., 2), ("expires_on", 3., 2),
])
@pytest.mark.parametrize("missing_mono", [False, True])
@pytest.mark.parametrize("echo", [False, True])
def test_surviving_boot_utc_limits_release_after_rollback(
        case, sdk_http, sdk_timer, source, rollback, refund, missing_mono, echo):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, float(refund))
    create, clock, utc = fake._lab.new_session, fake.clock, fake.utc_now
    opened = fake.start + timedelta(seconds=fake.boot)
    windows = []

    def fail_boot():
        fake.clock = clock
        raise ValueError(CANARY)

    def boot_utc():
        fake.utc_now = utc
        return opened + timedelta(seconds=rollback)

    def attach(*args, **kwargs):
        handle = create(*args, **kwargs)
        expiry = (opened + timedelta(seconds=2.5)).timestamp()
        setattr(handle, source, 2.5 if source == "deadline_remaining_s" else expiry)
        stop = handle.stop

        def release():
            windows.append(fake._cleanup_window.seconds)
            result = stop()
            return result if echo else None

        handle.stop = release
        if missing_mono:
            fake.clock = fail_boot
        fake.utc_now = boot_utc
        return handle

    fake._lab.new_session = attach
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"] and not public["passed"]
    assert (record["stop_response"] is not None) is echo
    assert ("open" in record["clock_errors"]) is missing_mono
    assert record["t_open_utc"] == (opened + timedelta(seconds=rollback)).isoformat()
    assert record["provider_deadline"]["observed_utc"] == record["t_open_utc"]
    assert len(windows) == 1 and windows[0] <= Decimal("2.5")
    if rollback:
        assert "close_start_utc" in record["local_errors"] and record["t_close_start_utc"] is None
        assert live._settlement_remaining(record, None, record["t_close_start"], opened) is None
        if source == "expires_on":
            assert windows[0] <= Decimal("-0.5")
    else:
        assert windows[0] == Decimal("2.5")
    assert live._billing(record)["matched"] is public["reconciled"] is (not rollback and refund <= 2)
    if missing_mono and not rollback and refund == 2:
        for key in ("t_close_start_utc", "t_close_invoke_utc", "t_close_end_utc", "postflight_utc"):
            reversed_utc = dict(record, **{key: (opened - timedelta(microseconds=1)).isoformat()})
            assert not live._consistent_clock(reversed_utc) and not live._billing(reversed_utc)["matched"]


@pytest.mark.parametrize("field", ["expires_at", "deadline_remaining_s"])
@pytest.mark.parametrize("converted", [False, True])
def test_handle_receives_exact_opening_token(case, sdk_http, sdk_timer, monkeypatch, field, converted):
    import requests

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14.)
    edge = fake.start.timestamp() + 83.75 if field == "expires_at" else 58.5
    exact = Decimal(str(edge)) - Decimal("1e-15")
    send, create = requests.adapters.HTTPAdapter.send, fake._lab.new_session
    replies = []

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open"]:
            token = f'"{field}":{exact},'.encode()
            response._content = response._content.replace(b'"session_id":', token + b'"session_id":')
            response._content = response._content.replace(b'"config_version": "1.1"', b'"config_version": 1.10')
            replies.append(response)
        return response

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        value = replies[0].json()["session"][field]
        setattr(session, field, float(value) if converted else value)
        return session

    fake._lab.new_session = attach
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"]
    assert replies[0].json()["session"][field] == exact
    assert record["opening_identity"]["config_version"] == 1.1
    sources = record["provider_deadline"]["sources"]
    assert sources[field] == (edge if converted else str(exact))
    assert sources["opening." + field] == record["opening_timing"][field] == str(exact)
    assert not public["reconciled"] and not public["passed"]
    if not converted:
        # Removing a duplicate source would leave the selected bound unchanged.
        del record["opening_timing"][field], sources["opening." + field]
        with pytest.raises(ValueError, match="invalid event sequence"):
            _replay_rehashed_trace(case, record)


@pytest.mark.parametrize("extra,encoding", [
    (b'NaN', None), (b'Infinity', "utf-8"), (b'-Infinity', "utf-8"), (b'"ok"', "iso-8859-1"),
])
def test_invalid_json_dialect_preserves_only_handle_release(case, sdk_http, sdk_timer, monkeypatch, extra, encoding):
    import requests

    send = requests.adapters.HTTPAdapter.send

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open"]:
            response.encoding = encoding
            response._content = b'{"ignored":[' + extra + b'],' + response._content[1:]
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"] and record["opening_identity"] == {"session_id": None}
    assert not public["reconciled"] and not public["passed"]


@pytest.mark.parametrize("body", [
    b'{}', b'[]', b'null', b'false', b'{"session":null}', b'{"session":[]}', b'{"session":123}',
    b'{"session":{"meta":NaN}}', b'{"session":{"meta":Infinity}}', b'{"session":{"meta":-Infinity}}',
    pytest.param(b'[' * 2000 + b']' * 2000, id="nested-array"),
])
def test_malformed_stop_is_never_an_absent_echo(case, sdk_http, sdk_timer, monkeypatch, body):
    import requests

    send = requests.adapters.HTTPAdapter.send

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls[-1] == "stop":
            response._content = body
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop"] and record["stop_response"] == {"session_id": None}
    assert record["http_stop_response"] == record["stop_response"]
    assert not public["reconciled"] and not public["conditioning_screen_passed"]


@pytest.mark.parametrize("inferred", [False, True], ids=["handle", "by-id"])
@pytest.mark.parametrize("mode", ["good", "omitted", "rounded", "identity", "timing", "excess", "timeout", "caught"])
def test_http_stop_constrains_sdk_echo_and_replay(case, sdk_http, sdk_timer, monkeypatch, inferred, mode):
    from causalchamber.lab import api
    import requests

    # At invocation exactly 14 seconds remain. A sub-credit overrun and
    # a rounded echo can each contradict the receipt even with refund=14.
    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=14. if inferred else 58.5)
    _mock_unused(fake, sdk_http, 14)
    observed = dict(sdk_http.stopping)
    if mode == "identity":
        observed["session_id"] = "other"
    if mode == "timing":
        observed["expires_on"] = sdk_http.opening["expires_on"] + 1
    if mode in ("omitted", "rounded", "excess"):
        observed["unused_seconds"] = "14.0000000000000001" if mode == "excess" else "13.9999999999999999"
    body = json.dumps({"session": dict(observed, notes=CANARY)}).encode()
    if type(observed["unused_seconds"]) is str:
        token = observed["unused_seconds"].encode()
        body = body.replace(b'"' + token + b'"', token)
    send = requests.adapters.HTTPAdapter.send

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls[-1] == "stop":
            response._content = b"{}" if mode in ("timeout", "caught") else body
        return response

    def stop(sid, **kwargs):
        response = api.requests.request("POST", f"https://offline.invalid/sessions/{sid}/stop")
        if mode == "caught":
            with pytest.raises(TimeoutError):
                _fire_sdk_alarm()
            return {"session_id": sid, "refund": 14}
        if mode == "timeout":
            _fire_sdk_alarm()
        row = response.json()["session"]
        if mode == "rounded":
            return {"unused_seconds": float(row["unused_seconds"])}
        return None

    fake._lab.stop_session = stop
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert sdk_http.calls == (["open", "stop"] if inferred else ["open", "batch", "stop"])
    if mode in ("timeout", "caught"):
        observed = {"session_id": None}
        assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"
        assert record["stop_response"] == observed
    else:
        assert record["stop_response"] == ({"unused_seconds": 14.} if mode == "rounded" else None)
    assert record["http_stop_response"] == fake._last_http_stop_response == observed
    audit = live._billing(record)
    assert (audit["charge"], audit["refund"], audit["net_debit"]) == (90, 14, 76)
    assert public["reconciled"] is audit["matched"] is (mode == "good")
    assert public["passed"] is (mode == "good" and not inferred)
    if mode == "good":
        with pytest.raises(ValueError, match="unbound stop"):
            _replay_rehashed_trace(case, dict(record, http_stop_response=None))


@pytest.mark.parametrize("inferred", [False, True])
@pytest.mark.parametrize("accessor", ["iter_content", "raw"])
@pytest.mark.parametrize("mode", ["valid", "empty", "low", "late", "sdk_empty", "sdk_none"])
def test_streamed_stop_without_requests_cache(case, sdk_http, sdk_timer, monkeypatch, inferred, accessor, mode):
    from io import BytesIO
    from causalchamber.lab import api
    import requests
    import urllib3

    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=14. if inferred else 58.5)
    _mock_unused(fake, sdk_http, 14)
    send, reads = requests.adapters.HTTPAdapter.send, []
    body = json.dumps({"session": sdk_http.stopping}).encode()
    if mode == "empty":
        body = b"{}"
    if mode in ("low", "late"):
        body = body.replace(b'"unused_seconds": 14', b'"unused_seconds": 13.9999999999999999')

    def reply(adapter, request, **kwargs):
        response = send(adapter, request, **kwargs)
        if sdk_http.calls[-1] != "stop":
            return response
        raw = urllib3.response.HTTPResponse(body=BytesIO(body), status=200, preload_content=False,
                                            headers={"Content-Length": str(len(body))})
        return adapter.build_response(request, raw)

    def stop(sid, **kwargs):
        r = api.requests.request("POST", f"https://offline.invalid/sessions/{sid}/stop", stream=True)
        data = b"".join(r.iter_content(7)) if accessor == "iter_content" else r.raw.read()
        assert data == body and r._content is False and live._watchdog_active()
        reads.append(r.raw.tell())
        if mode == "late":
            _fire_sdk_alarm()
        if mode in ("sdk_none", "sdk_empty"):
            return None if mode == "sdk_none" else {}
        return json.loads(data).get("session", {})

    fake._lab.stop_session = stop
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert reads == [len(body)] and sdk_http.calls.count("stop") == 1
    matched = mode in ("valid", "sdk_none", "sdk_empty")
    assert public["reconciled"] is matched and public["passed"] is (matched and not inferred)
    if matched:
        assert record["http_stop_response"] == sdk_http.stopping
        assert record["stop_response"] == (sdk_http.stopping if mode == "valid" else None)
    elif mode == "empty":
        assert record["http_stop_response"] == record["stop_response"] == {"session_id": None}
    else:
        assert record["http_stop_response"]["unused_seconds"] == "13.9999999999999999"
        assert bool(record["close_interruption"]) is (mode == "late")


def test_stop_echoes_must_agree_even_within_one_refund_credit():
    http = dict(session_id=SID, refund=14, unused_seconds=14.25)
    assert live._stop_agrees({"refund": 14}, SID, 14, {}, http)
    assert not live._stop_agrees({"unused_seconds": 14.5}, SID, 14, {}, http)
    assert not live._stop_agrees(None, SID, 14, {}, dict(http, refund=13))


@pytest.mark.parametrize("stage", ["buffered", "decoded", "malformed"])
def test_streamed_stop_preserves_local_evidence_on_alarm(case, sdk_http, sdk_timer, monkeypatch, stage):
    from causalchamber.lab import api
    import requests

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14.)
    send, reads = requests.adapters.HTTPAdapter.send, []
    body = (b'{"session":null}' if stage == "malformed" else
            b'{"session":{"refund":14,"unused_seconds":13.9999999999999999}}')

    def stream(*args, **kwargs):
        reads.append(live._watchdog_active())
        yield body

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls[-1] == "stop":
            response._content, response._content_consumed = False, False
            response.raw = SimpleNamespace(stream=stream)
        return response

    def stop(sid, **kwargs):
        response = api.requests.request("POST", f"https://offline.invalid/sessions/{sid}/stop", stream=True)
        if stage == "decoded":
            response.json()
            response._content = b""  # The completed projection must already be independent.
        else:
            _ = response.content
        _fire_sdk_alarm()

    fake._lab.stop_session = stop
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert reads == [True] and sdk_http.calls == ["open", "batch", "stop"]
    assert record["close_interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert record["stop_response"] == ({"session_id": None} if stage == "malformed" else
                                       {"refund": 14, "unused_seconds": "13.9999999999999999"})
    assert record["http_stop_response"] == record["stop_response"]
    assert not public["reconciled"] and not public["passed"]


def test_strict_json_intake_for_stop_account_transactions_and_chamber():
    from unittest.mock import patch
    import requests
    from causalchamber.lab import api

    adapter = object.__new__(live.LiveB1ChamberAdapter)
    adapter._opened, adapter._submitted, adapter._cleanup_attempted = True, False, False
    adapter.clock = lambda: 100.
    adapter.utc_now = lambda: datetime(2026, 1, 1, tzinfo=UTC)
    adapter.deadline_ts, adapter.cleanup_ts = 150., 160.
    payload = [b"{}"]

    def reply(self, request, **kwargs):
        response = requests.Response()
        response.status_code, response.encoding = 200, "utf-8"
        response._content, response._content_consumed = payload[0], True
        response.headers["Content-Type"] = "application/json"
        response.request, response.url = request, request.url
        return response

    def fetch(url):
        return api.requests.request("GET", url).json()

    adapter._lab = SimpleNamespace(
        get_account=lambda: fetch("https://offline.invalid/account")["account"],
        get_transactions=lambda **kw: fetch("https://offline.invalid/transactions")["transactions"],
        get_chamber=lambda cid, **kw: fetch(f"https://offline.invalid/chambers/{cid}")["chamber"],
        stop_session=lambda sid, **kw: fetch(f"https://offline.invalid/sessions/{sid}/stop")["session"],
    )

    with patch.object(requests.adapters.HTTPAdapter, "send", reply):
        # 1. GET account preserves sub-ULP Decimal timestamps and rejects duplicate keys.
        payload[0] = (
            b'{"account":{"wallet":{"wallet_id":"w","credits":368},'
            b'"sessions":[{"session_id":"ses-subulp","chamber_id":"lt-aeon-dlpv","duration_seconds":90,'
            b'"started_on":1767225599.9999999,"expires_on":1767225683.7499999}],"experiments":[]}}'
        )
        snap = adapter.account_snapshot()
        assert snap["active_sessions"][0]["started_on"] == "1767225599.9999999"
        assert snap["active_sessions"][0]["expires_on"] == "1767225683.7499999"
        payload[0] = b'{"account":{"wallet":{"credits":458,"credits":368},"sessions":[],"experiments":[]}}'
        with pytest.raises(live._ProviderFailure):
            adapter.account_snapshot()

        # 2. GET transactions rejects duplicate JSON keys.
        payload[0] = b'{"transactions":[{"kind":"charge","amount":-90,"amount":-1,"balance_after":368}]}'
        with pytest.raises(live._ProviderFailure):
            adapter.transactions()

        # 3. GET chamber accepts exact 1.1 / 1.10 config_version and rejects sub-ULP 1.10000000000000009.
        base_chamber = (
            '{"chamber":{"chamber_id":"lt-aeon-dlpv","chamber_model":"Light Tunnel Mk2","mode":"interactive",'
            '"chamber_state":"ready","session":null,"codebase_version":"' + live.CODEBASE_VERSION + '",'
            '"configs":[{"chamber_config":"standard","config_version":VER}]}}'
        )
        for ok_ver in ("1.1", "1.10", '"1.1"'):
            payload[0] = base_chamber.replace("VER", ok_ver).encode()
            assert adapter.inspect_chamber(live.CHAMBER_ID, live.CONFIG)["config_version"] == "1.1"
        payload[0] = base_chamber.replace("VER", "1.10000000000000009").encode()
        with pytest.raises(ValueError, match="missing B1 configuration"):
            live._project_chamber_inspection(live._decode_opening_json(payload[0], "utf-8")["chamber"])
        with pytest.raises(live._ProviderFailure) as failure:
            adapter.inspect_chamber(live.CHAMBER_ID, live.CONFIG)
        assert failure.value.fields["error_class"] == "ValueError"

        # 4. POST stop preserves sub-ULP unused_seconds & expires_on; _stop_agrees rejects 14-credit refund.
        payload[0] = (
            b'{"session":{"session_id":"ses-subulp","chamber_id":"lt-aeon-dlpv","duration_seconds":90,'
            b'"expires_on":1767225683.7499999,"unused_seconds":13.9999999999999999,"refund":14}}'
        )
        stop = adapter.stop_session("ses-subulp")
        assert stop["unused_seconds"] == "13.9999999999999999"
        assert stop["expires_on"] == "1767225683.7499999"
        assert not live._stop_agrees(stop, "ses-subulp", 14, {})

        # 4b. Direct handle _LiveSession.stop uses the same strict JSON path.
        adapter._cleanup_attempted = False
        handle = live._LiveSession(adapter, SimpleNamespace(
            stop=lambda: fetch("https://offline.invalid/sessions/ses-subulp/stop")["session"]))
        handle_stop = handle.stop()
        assert handle_stop["unused_seconds"] == "13.9999999999999999"
        assert handle_stop["expires_on"] == "1767225683.7499999"
        assert not live._stop_agrees(handle_stop, "ses-subulp", 14, {})

        # 5. Malformed duplicate-key 200 stop JSON marks an explicit unresolved stop_response.
        adapter._cleanup_attempted = False
        payload[0] = b'{"session":{"session_id":"ses-subulp","refund":0,"refund":14}}'
        with pytest.raises(live._ProviderFailure) as info:
            adapter.stop_session("ses-subulp")
        assert info.value.stop_response == {"session_id": None}
        assert not live._stop_agrees(info.value.stop_response, "ses-subulp", 14, {})

        # 6. Late failure after 200 stop bytes were buffered still recovers exact stop_response.
        adapter._cleanup_attempted = False
        payload[0] = (
            b'{"session":{"session_id":"ses-subulp","unused_seconds":13.9999999999999999,"refund":14}}'
        )

        def fail_after_http(sid, **kw):
            api.requests.request("POST", f"https://offline.invalid/sessions/{sid}/stop")
            raise TimeoutError("late alarm after body")

        adapter._lab.stop_session = fail_after_http
        with pytest.raises(live._ProviderFailure) as late:
            adapter.stop_session("ses-subulp")
        assert late.value.stop_response["unused_seconds"] == "13.9999999999999999"
        assert not live._stop_agrees(late.value.stop_response, "ses-subulp", 14, {})


@pytest.mark.parametrize("kind", ["dict", "readonly", "slotted", "hybrid"])
@pytest.mark.parametrize("alarm", [None, "undo", "call", "line"])
def test_chunked_trailer_restores_stream_even_if_undo_interrupted(kind, alarm):
    from io import BytesIO
    import sys
    import urllib3

    data = BytesIO(b"0\r\nFinal: yes\r\n\r\n")

    class Lines:
        def readline(self, *args):
            return data.readline(*args)

    class Slotted:
        __slots__ = ()
        readline = Lines.readline

    class ReadOnly:
        @property
        def readline(self):
            return data.readline

    class Hybrid:
        __slots__ = ("__dict__", "readline")

        def __init__(self):
            self.readline = data.readline

    body = BytesIO()
    original = body.fp = {"dict": Lines, "readonly": ReadOnly, "slotted": Slotted, "hybrid": Hybrid}[kind]()
    readline = original.readline
    raw = urllib3.response.HTTPResponse(body=body, status=200, preload_content=False,
                                        headers={"Transfer-Encoding": "chunked"})
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 2.
    hit = []

    def interrupt(frame, event, arg):
        if (frame.f_globals is live.__dict__
                and (frame.f_code.co_name, event) == (("undo", "line") if alarm == "undo" else ("restore_binding", alarm))
                and (body.fp is not original or original.readline != readline)):
            hit.append(live._watchdog_active())
            _fire_sdk_alarm()
        return interrupt

    previous = sys.gettrace()
    try:
        if alarm:
            sys.settrace(interrupt)
            with pytest.raises(live._ProviderFailure) as error:
                adapter.call(lambda: b"".join(raw.read_chunked()))
            assert error.value.fields["error_class"] == "TimeoutError"
        else:
            assert adapter.call(lambda: b"".join(raw.read_chunked())) == b""
    finally:
        sys.settrace(previous)
        raw.close()
    assert hit == ([True] if alarm else [])
    assert body.fp is original and original.readline == readline and "readline" not in getattr(original, "__dict__", {})


def test_chunked_trailer_guard_supports_slotted_stream():
    import io
    import signal
    import time
    from unittest.mock import patch
    import requests
    import urllib3
    from causalchamber.lab import api

    adapter = object.__new__(live.LiveB1ChamberAdapter)
    reads, caught = [], []

    class SlottedLines:
        __slots__ = ("_buf",)

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def readline(self, *args):
            reads.append(live._watchdog_fired())
            line = self._buf.readline(*args)
            if len(reads) == 1:
                try:
                    signal.setitimer(signal.ITIMER_REAL, .005)
                    time.sleep(.08)
                except OSError:
                    caught.append(True)
            return line

        def close(self):
            self._buf.close()

    class Body(io.BytesIO):
        def __init__(self):
            super().__init__()
            self.fp = SlottedLines(b"0\r\nFinal: yes\r\n\r\n")

    def reply(self, request, **kwargs):
        raw = urllib3.response.HTTPResponse(
            body=Body(), headers={"Transfer-Encoding": "chunked"}, status=200, preload_content=False)
        return self.build_response(request, raw)

    with patch.object(requests.adapters.HTTPAdapter, "send", reply):
        adapter.deadline_ts = adapter.clock() + 1.
        with pytest.raises(live._ProviderFailure) as info:
            adapter.call(lambda: api.requests.request("POST", "https://offline.invalid/mock").content)
    assert info.value.fields["error_class"] == "TimeoutError"
    assert caught and reads == [False]


@pytest.mark.parametrize("stamp", ["9999-12-31T23:59:59-01:00", "0001-01-01T00:00:00+01:00"])
def test_out_of_range_iso_offset_raises_value_error(grant, stamp):
    with pytest.raises(ValueError, match="out-of-range"):
        live.validate_b1_grant(signed(**dict(grant, expires_utc=stamp)))
    with pytest.raises(ValueError, match="invalid provider deadline"):
        live._provider_deadline(SimpleNamespace(expires_at=stamp), None, 100., observed_utc=datetime.now(UTC))


def test_rfc3339_lowercase_t_separator_accepted():
    assert live._utc("2026-01-01t00:00:00z") == datetime(2026, 1, 1, tzinfo=UTC)


def test_stop_evidence_rejects_conflicting_second_http_200():
    ev = live._StopEvidence()
    ev.decoded({"session": {"session_id": SID, "refund": 14, "unused_seconds": 14}})
    ev.decoded({"session": {"session_id": SID, "refund": 14, "unused_seconds": 14}})
    assert not ev.invalid and ev.projected == {"session_id": SID, "refund": 14, "unused_seconds": 14}
    ev.decoded({"session": {"session_id": "other", "refund": 14, "unused_seconds": 14}})
    assert ev.invalid and ev.resolve(None, returned=True) == {"session_id": None}


@pytest.mark.parametrize("mode", ["loads", "status", "echo", "first", "last", "alarm", "same"])
def test_stop_checks_each_completed_body_without_another_read(monkeypatch, mode):
    from causalchamber.lab import api
    import requests

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._opened, adapter._cleanup_attempted = True, False
    adapter.cleanup_ts = adapter.clock() + 2.
    good = dict(session_id=SID, refund=14)
    clean = json.dumps({"session": good}).encode()
    conflict = b'{"session":{"session_id":"other","refund":14}}'
    bodies = {"first": [conflict, clean], "last": [clean, conflict],
              "alarm": [clean, conflict], "same": [clean, clean]}.get(mode, [b"{}"])
    reads = []

    def stream(*args, **kwargs):
        assert live._watchdog_active()
        reads.append(True)
        yield bodies[len(reads) - 1]

    def reply(adapter, request, **kwargs):
        response = requests.Response()
        response.status_code, response.raw = 200, SimpleNamespace(stream=stream)
        return response

    def stop(sid, **kwargs):
        for body in bodies:
            response = api.requests.request("POST", "https://offline.invalid/stop")
            if mode == "loads":
                return json.loads(response.content)
            if mode in ("status", "echo"):
                return {} if mode == "status" else good
            if body == clean:
                result = response.json()["session"]
            elif mode == "alarm":
                _fire_sdk_alarm()
        return result

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    adapter._lab = SimpleNamespace(stop_session=stop)
    if mode == "alarm":
        with pytest.raises(live._ProviderFailure) as error:
            adapter.stop_session(SID)
        assert error.value.fields["error_class"] == "TimeoutError"
        result = error.value.stop_response
    else:
        result = adapter.stop_session(SID)
    assert len(reads) == len(bodies)
    assert result == adapter._last_http_stop_response == (good if mode == "same" else {"session_id": None})


@pytest.mark.parametrize("route", ["handle", "id"])
@pytest.mark.parametrize("accessor", ["iter_content", "iter_lines", "stream", "read", "read1", "read_chunked"])
@pytest.mark.parametrize("order", ["first", "last", "same"])
def test_streamed_stop_captures_each_distinct_reply_once(monkeypatch, route, accessor, order):
    from causalchamber.lab import api
    from io import BytesIO
    import requests
    import urllib3

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._opened, adapter._cleanup_attempted = True, False
    adapter.cleanup_ts = adapter.clock() + 2.
    good = dict(session_id=SID, refund=14)
    body = json.dumps({"session": good}).encode()
    conflict = body.replace(SID.encode(), b"other")
    bodies = {"first": [conflict, body], "last": [body, conflict], "same": [body, body]}[order]
    replies = []

    def reply(sender, request, **kwargs):
        data = bodies[len(replies)]
        if accessor == "read_chunked":
            source = BytesIO()
            source.fp = BytesIO(b"%x\r\n" % len(data) + data + b"\r\n0\r\n\r\n")
            source._safe_read = source.fp.read
            headers = {"Transfer-Encoding": "chunked"}
        else:
            source = BytesIO(data)
            headers = {"Content-Length": str(len(data))}
        raw = urllib3.response.HTTPResponse(body=source, status=200, headers=headers, preload_content=False)
        r = sender.build_response(request, raw)
        replies.append(r)
        return r

    def stop(*args, **kwargs):
        for data in bodies:
            r = api.requests.request("POST", "https://offline.invalid/stop", stream=True)
            if accessor.startswith("iter_"):
                received = b"".join(getattr(r, accessor)(7))
            elif accessor in ("read", "read1"):
                received = b"".join(iter(lambda: getattr(r.raw, accessor)(7), b""))
            else:
                received = b"".join(getattr(r.raw, accessor)(7))
            assert received == data and live._watchdog_active()
            if data == body and accessor == "read":
                assert r.json()["session"] == good  # A drained raw stream must not replace complete evidence.
        return good

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    adapter._lab = SimpleNamespace(stop_session=stop)
    result = adapter.stop_session(SID) if route == "id" else live._LiveSession(adapter, SimpleNamespace(stop=stop)).stop()
    assert len(replies) == 2 and all("iter_content" not in vars(r) and "json" not in vars(r) for r in replies)
    assert result == adapter._last_http_stop_response == (good if order == "same" else {"session_id": None})


@pytest.mark.parametrize("mode", ["nested", "corrupt", "overflow", "incomplete", "tell", "consumed", "unread"])
def test_custom_stop_stream_restored_and_missing_bytes_fail_closed(monkeypatch, mode):
    from causalchamber.lab import api
    from io import BytesIO
    import requests

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._opened, adapter._cleanup_attempted = True, False
    adapter.cleanup_ts = adapter.clock() + 2.
    good = dict(session_id=SID, refund=14)
    data = json.dumps({"session": good}).encode()
    raw = BytesIO(data)
    read = raw.read
    r = requests.Response()
    r.status_code, r.raw = 200, raw

    def stream():
        yield raw.read(7)
        yield raw.read()
        if mode == "corrupt":
            raise OSError(CANARY)

    def content():
        return raw.stream()

    raw.stream, r.iter_content = stream, content
    if mode == "overflow":
        monkeypatch.setattr(live, "_JSON_CAPTURE_LIMIT", len(data) - 1)
    if mode == "incomplete":
        raw.length_remaining = 1  # A complete JSON prefix is not necessarily a complete reply.

    def stop(sid, **kwargs):
        response = api.requests.request("POST", "https://offline.invalid/stop", stream=True)
        if mode == "tell":
            assert read() == data  # A read through the original, unwrapped method.
        elif mode == "consumed":
            response._content_consumed = True
        elif mode == "corrupt":
            with pytest.raises(OSError):
                list(response.iter_content())
        elif mode != "unread":
            assert b"".join(response.iter_content()) == data
        return good

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", lambda *a, **kw: r)
    adapter._lab = SimpleNamespace(stop_session=stop)
    result = adapter.stop_session(SID)
    assert r.iter_content is content and raw.stream is stream and raw.read == read
    assert raw.tell() == (0 if mode in ("consumed", "unread") else len(data))
    assert result == (good if mode in ("nested", "unread") else {"session_id": None})
    assert adapter._last_http_stop_response == (None if mode == "unread" else result)


def test_getlist_return_boundary_alarm_preserves_httpheaderdict_without_retry(frame):
    import sys
    import urllib3

    reader = live._SdkCsvReader()
    fields = urllib3._collections.HTTPHeaderDict()
    fields.add("Content-Type", 'text/plain; junk="a')
    fields.add("Content-Type", "multipart/mixed; boundary=B1")
    payload = frame.to_csv(index=False)
    body = f"--B1\r\nContent-Type: text/csv\r\n\r\n{payload}\r\n--B1--\r\n".encode()
    calls = []
    original_getlist = fields.getlist

    def gl(name):
        calls.append(name)
        return original_getlist(name)

    fields.getlist = gl
    response = SimpleNamespace(
        headers={"Content-Type": ", ".join(original_getlist("Content-Type"))},
        _content_consumed=True, _content=body, raw=SimpleNamespace(headers=fields),
    )
    fired = []

    def watch(cur, event, arg):
        if event == "return" and cur.f_code is gl.__code__ and not fired:
            fired.append(True)
            raise TimeoutError("return-boundary alarm")

    prev = sys.getprofile()
    with live._watchdog_scope(), pytest.raises(TimeoutError):
        try:
            sys.setprofile(watch)
            reader.capture_response(response)
        finally:
            sys.setprofile(prev)
    reader.finalize_custody()
    assert fired == [True] and calls == ["Content-Type"] and not reader.envelope_complete
    assert "DuplicateContentTypeDefect" in reader.envelope_defects
    part, = reader.parts
    assert part["raw_csv_utf8"] == payload and part["status"] == "inspection_failed"


@pytest.mark.parametrize("field", ["expires_at", "deadline_remaining_s"])
@pytest.mark.parametrize("offset_us", [0, 100_000, 125_000])
def test_active_deadline_limits_inferred_stop_and_completion(case, sdk_http, sdk_timer, field, offset_us):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    sdk_http.opening["deadline_remaining_s"] = 60
    account = fake.account_snapshot
    end = fake.start + timedelta(seconds=fake.boot, microseconds=offset_us)
    value = end.isoformat() if field == "expires_at" else offset_us / 1_000_000

    def snapshot():
        data = account()
        for row in data["active_sessions"]:
            row[field] = value
        return data

    fake.account_snapshot = snapshot
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    active, = recovery["active_sessions"]
    assert active[field] == value and sdk_http.calls.count("stop") == int(offset_us > 0)
    assert public["reconciled"] is (offset_us == 125_000)
    if offset_us == 125_000:
        if field == "deadline_remaining_s":
            missing = dict(record, recovery_observation=dict(recovery, snapshot_utc=None))
            assert live._session_interval(missing, discovery=True) is None
        del active[field]
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, record)


@pytest.mark.parametrize("field,value,matched", [
    ("expires_at", "1767225683.749999999", False), ("expires_at", 1767225683.75, True),
    ("expires_at", None, False), ("deadline_remaining_s", 13.999999999, False),
    ("deadline_remaining_s", 14, True), ("deadline_remaining_s", 0, False),
])
def test_stop_deadlines_bound_both_echoes_and_refund(case, sdk_http, sdk_timer, field, value, matched):
    case.fake.start = datetime(2026, 1, 1, tzinfo=UTC)
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14)
    sdk_http.opening["deadline_remaining_s"] = 60
    sdk_http.stopping[field] = value
    public, record = checked_sdk(case)
    assert record["stop_response"][field] == record["http_stop_response"][field] == value
    assert public["reconciled"] is public["conditioning_screen_passed"] is matched
    assert live._billing(record)["net_debit"] == 76
    if matched:
        changed = dict(record["stop_response"], **{field: value + 1})
        assert not live._stop_agrees(changed, SID, 14, record["opening_timing"], record["http_stop_response"])
        for key in ("stop_response", "http_stop_response"):
            del record[key][field]
            with pytest.raises(ValueError):
                _replay_rehashed_trace(case, record)
            record[key][field] = value


@pytest.mark.parametrize("field", ["expires_at", "deadline_remaining_s"])
@pytest.mark.parametrize("offset_us", [-1, 0, 1])
def test_automatic_settlement_requires_positive_interval(case, sdk_http, sdk_timer, field, offset_us):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    start = fake.start + timedelta(seconds=25.24)
    end = start + timedelta(microseconds=offset_us)
    sdk_http.opening.update(started_on=start.timestamp())
    sdk_http.opening[field] = end.isoformat() if field == "expires_at" else (end - fake.start).total_seconds()
    account = fake.account_snapshot

    def settled():
        fake.active.clear()
        return account()

    fake.account_snapshot = settled
    public, record = checked_sdk(case)
    billing = live._billing(record)
    assert sdk_http.calls == ["open"] and public["reconciled"] is (offset_us > 0)
    assert billing["opening_uncertain"] is (offset_us <= 0)
    assert (billing["charge"], billing["refund"], billing["net_debit"]) == (90, 0, 90)


@pytest.mark.parametrize("duration", [55.5, 58.5])
@pytest.mark.parametrize("delay,size", [(0., None), (.5, None), (.5, 2**20), (.5, 2**20 + 1)])
@pytest.mark.parametrize("stream", [False, True])
def test_opening_ttl_precedes_handle_construction(
        case, sdk_http, sdk_timer, monkeypatch, duration, delay, size, stream):
    import requests

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14 if duration == 58.5 else 10)
    fake.boot -= delay
    sdk_http.opening["deadline_remaining_s"] = duration
    create = fake._lab.new_session

    send, request = requests.adapters.HTTPAdapter.send, requests.Session.request
    reads = []

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls == ["open"]:
            if duration == 55.5:
                response._content = response._content.replace(b"deadline_remaining_s", br"\u0064eadline_remaining_s")
            if size:
                response._content = response._content.rjust(size)
            if stream:
                data = response._content

                def chunks(*args, **kwargs):
                    reads.append(fake.now)
                    if size:
                        # Split the literal field name or the JSON escape across the last two chunks.
                        split = data.index(br"\u0064" if duration == 55.5 else b'"deadline_remaining_s"') + 1
                        yield data[:split]
                        yield data[split:]
                    else:
                        yield data

                response.raw = SimpleNamespace(stream=chunks)
                response._content, response._content_consumed = False, False
        return response

    def decode_before_return(*args, **kwargs):
        if not stream or sdk_http.calls:
            return request(*args, **kwargs)
        response = request(*args, **{**kwargs, "stream": True})
        assert not response._content_consumed
        assert response.json()["session"] == sdk_http.opening and response._content_consumed
        if size:
            assert len(response.content) == size
        fake.now += delay
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    monkeypatch.setattr(requests.Session, "request", decode_before_return)

    def delayed(*args, **kwargs):
        handle = create(*args, **kwargs)
        if not stream:
            fake.now += delay
        handle.deadline_remaining_s = duration
        return handle

    fake._lab.new_session = delayed
    public, record = checked_sdk(case)
    assert reads == ([125.25 - delay] if stream else [])
    assert record["t_open"] == 125.25 and record["t_opening_received"] == 125.25 - delay
    assert record["opening_received_utc"] == (fake.start + timedelta(seconds=fake.boot)).isoformat()
    assert record["provider_deadline"]["monotonic_cutoff"] == 125.25 - delay + duration
    assert ("batch" in sdk_http.calls) is (duration - delay >= 55.5)
    assert sdk_http.calls.count("stop") == 1 and public["passed"] is (delay == 0.)
    if duration == 58.5:
        assert public["reconciled"] is (delay == 0.)
    for changed in (dict(t_opening_received=126.), dict(opening_received_utc=record["preflight_utc"]),
                    dict(t_opening_received=None, opening_received_utc=None)):
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, **changed))


def _fixed_json_response(sender, request, data):
    from io import BytesIO
    import urllib3

    headers = {"Content-Type": "application/json", "Content-Length": str(len(data))}
    raw = urllib3.response.HTTPResponse(body=BytesIO(data), status=200, preload_content=False, headers=headers)
    return sender.build_response(request, raw)


def _decode_fixed_before_teardown(response, accessor, fake, delay):
    """Charge wrapper work after the final declared byte and before requesting StopIteration."""
    raw = response.raw
    size = raw.length_remaining
    assert size > 0 and not response._content_consumed
    if accessor == "read":
        data = raw.read(size)
    else:
        chunks = response.iter_content(size) if accessor == "iter" else raw.stream(size)
        data = next(chunks)
    assert raw.length_remaining == 0 and raw.tell() == len(data) == size and live._watchdog_active()
    result = json.loads(data)
    fake.now += delay
    if accessor != "read":
        assert list(chunks) == []
    return result


@pytest.mark.parametrize("accessor", ["iter", "stream", "read"])
@pytest.mark.parametrize("decision", ["grant_valid", "grant_expired", "admission", "refund"])
def test_fixed_opening_receipt_precedes_iterator_teardown(
        case, sdk_http, sdk_timer, monkeypatch, accessor, decision):
    from causalchamber.lab import api
    import requests

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    fake.boot -= .5
    _mock_unused(fake, sdk_http, 14 if decision == "refund" else 10)
    sdk_http.opening["deadline_remaining_s"] = {"admission": 55.5, "refund": 58.5}.get(decision, 62.)
    if decision.startswith("grant"):
        _expire_mock_after(case, 25.5)
    shift = .5 if decision == "grant_expired" else 0.
    now, send = fake.utc_now, requests.adapters.HTTPAdapter.send
    fake.utc_now = lambda: now() + timedelta(seconds=shift if fake.now == 124.75 else 0.)

    def reply(adapter, request, **kwargs):
        response = send(adapter, request, **kwargs)
        if sdk_http.calls != ["open"]:
            return response
        return _fixed_json_response(adapter, request, response.content)

    make_request = fake._lab._API.make_request

    def request(method, path, *args, **kwargs):
        if (method, path) != ("POST", "sessions"):
            return make_request(method, path, *args, **kwargs)
        response = api.requests.request(method, "https://offline.invalid/sessions", stream=True, json=args[0])
        assert fake.now == 124.75
        assert _decode_fixed_before_teardown(response, accessor, fake, .5)["session"] == sdk_http.opening
        return response

    with monkeypatch.context() as patch:
        patch.setattr(requests.adapters.HTTPAdapter, "send", reply)
        patch.setattr(fake._lab._API, "make_request", request)
        public, record = checked_sdk(case)
    assert (record["t_opening_received"], record["t_open"]) == (124.75, 125.25)
    assert record["opening_received_utc"] == (fake.start + timedelta(seconds=24.75 + shift)).isoformat()
    assert sdk_http.calls.count("stop") == 1
    assert ("batch" in sdk_http.calls) is (decision in ("grant_valid", "refund"))
    assert public["passed"] is (decision == "grant_valid")
    if decision == "refund":
        assert not public["reconciled"]
    with pytest.raises(ValueError):
        _replay_rehashed_trace(case, dict(record, t_opening_received=record["t_open"]))


@pytest.mark.parametrize("lost", [False, True])
def test_failed_opening_receipt_clock_preserves_cleanup_diagnostic(case, sdk_http, sdk_timer, lost):
    fake = _mock_release_window(case, sdk_http, inferred=lost, lifetime=62.)
    sdk_http.opening["deadline_remaining_s"] = 60
    utc = fake.utc_now

    def once():
        if sdk_http.calls == ["open"]:
            fake.utc_now = utc
            raise ValueError(CANARY)
        return utc()

    fake.utc_now = once
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "stop"] and record["clock_errors"] == ["opening_received"]
    assert (record["t_open"] is None) is lost
    assert record["local_errors"]["opening_received"]["error_class"] == "ValueError"
    assert "receipt_reversals" not in record
    assert record["t_opening_received"] == 125.25 and record["opening_received_utc"] is None
    assert not public["reconciled"] and not public["passed"]


def test_session_interval_handles_relative_opening_without_open_checked_utc():
    base_ts = datetime(2026, 1, 1, tzinfo=UTC).timestamp()
    record = dict(
        t_open=None, open_checked_utc=None, recovery_observation=None,
        opening_timing=dict(expires_on=base_ts + 60., deadline_remaining_s=30.),
        stop_response=None, http_stop_response=None,
    )
    start, end = live._session_interval(record, discovery=True)
    assert start is None and end == live._utc_epoch(base_ts + 60.)


def test_non_multipart_capture_never_repeats_getlist_on_finalize():
    calls = []

    def getlist(name):
        calls.append(name)
        return ["text/plain"]

    response = SimpleNamespace(
        status_code=200, headers={"Content-Type": "text/plain"},
        _content=b"ok", _content_consumed=True,
        raw=SimpleNamespace(headers=SimpleNamespace(getlist=getlist)),
    )
    reader = live._SdkCsvReader()
    reader.capture_response(response)
    reader.finalize_custody()
    assert calls == ["Content-Type"] and not reader.parts


def test_dispatch_replay_rejects_opening_received_clock_error(case, sdk_http, sdk_timer):
    public, record = checked_sdk(case)
    assert public["passed"] and record["t_dispatch_logged"] is not None
    events = [json.loads(line) for line in (case.out / "events.jsonl").read_text().splitlines()]
    events[-1]["reconciled"] = False
    grant = read(case.out / live._GRANT)
    tampered = dict(record, clock_errors=["opening_received"],
                    local_errors=dict(record["local_errors"],
                                      opening_received=live._event(ValueError("tampered"), "close", None)["diagnostic"]))
    with pytest.raises(ValueError, match="inconsistent B1 provider clock"):
        live._verify_trace(tampered, events, grant, events[1]["instructions"], passed=False)


def _delayed_handle(case, sdk_http, *, shift_us=0, lifetime=62., relative=62.):
    """Complete the opening body half a second before the SDK returns its handle."""
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=lifetime)
    fake.boot -= .5
    sdk_http.opening["deadline_remaining_s"] = relative
    create, now = fake._lab.new_session, fake.utc_now

    def delayed(*args, **kwargs):
        handle = create(*args, **kwargs)
        fake.now += .5
        return handle

    fake._lab.new_session = delayed
    fake.utc_now = lambda: now() + timedelta(microseconds=shift_us if fake.now == 124.75 else 0)
    return fake


@pytest.mark.parametrize("shift_us", [0, 248_999, 249_000, 250_000, 250_001, 500_000])
def test_receipt_charges_grant_before_dispatch_and_sdk_entry(case, sdk_http, sdk_timer, shift_us):
    fake = _delayed_handle(case, sdk_http, shift_us=shift_us)
    _expire_mock_after(case, 25.5)
    public, record = checked_sdk(case)
    assert (record["t_opening_received"], record["t_open"]) == (124.75, 125.25)
    receipt = fake.start + timedelta(seconds=24.75, microseconds=shift_us)
    assert record["opening_received_utc"] == receipt.isoformat()
    assert ("batch" in sdk_http.calls) is public["passed"] is (shift_us < 249_000)
    assert (record["t_submit_invoke"] is not None) is (shift_us < 250_000)
    if public["passed"] and shift_us:
        events = [json.loads(row) for row in (case.out / "events.jsonl").read_bytes().splitlines()]
        # UTC alone still permits dispatch at both shortened expiries.
        for early_us in (0, 1):
            at_limit = receipt + timedelta(microseconds=500_000 - early_us)
            grant = dict(read(case.out / live._GRANT), expires_utc=at_limit.isoformat())
            with pytest.raises(ValueError, match="unauthorized B1 dispatch"):
                live._verify_trace(record, events, grant, events[1]["instructions"], passed=True)


def test_booking_replay_excludes_later_opening_receipt(case, sdk_http, sdk_timer):
    _delayed_handle(case, sdk_http, shift_us=500_000)
    _expire_mock_after(case, .25)
    public, record = checked_sdk(case)
    assert not public["passed"] and sdk_http.calls == ["open", "stop"]
    expiry = read(case.out / live._GRANT)["expires_utc"]
    assert live._project(expiry, record["t_opening_received"], record["opening_received_utc"]) < record["t0"]


@pytest.mark.parametrize("lifetime,refund", [(55.5, 10), (58.5, 14)])
@pytest.mark.parametrize("shift_us", [0, 1, 500_000])
def test_receipt_projects_absolute_admission_and_refund(case, sdk_http, sdk_timer, lifetime, refund, shift_us):
    fake = _delayed_handle(case, sdk_http, shift_us=shift_us, lifetime=lifetime)
    _mock_unused(fake, sdk_http, refund)
    public, record = checked_sdk(case)
    left = Decimal(str(lifetime)) - Decimal(shift_us) / 1_000_000
    assert record["provider_deadline"]["monotonic_cutoff"] == float(Decimal("125.25") + left)
    assert ("batch" in sdk_http.calls) is (left >= Decimal("55.084545"))
    if refund == 14:
        assert public["reconciled"] is (shift_us == 0)
    assert public["passed"] is (left >= Decimal("55.084545") and left - Decimal("44.5") >= refund)


@pytest.mark.parametrize("skew_us", [499_999, 500_000, 500_001, 600_000])
def test_opening_receipt_limits_latest_start(case, sdk_http, sdk_timer, skew_us):
    fake = _delayed_handle(case, sdk_http, shift_us=-skew_us)
    sdk_http.opening["started_on"] = fake.start.timestamp() + 24.75
    public, record = checked_sdk(case)
    assert record["t_open"] == 125.25 and record["t_opening_received"] == 124.75
    assert ("batch" in sdk_http.calls) is public["passed"] is public["reconciled"] is (skew_us <= 500_000)


@pytest.mark.parametrize("lost", [False, True])
def test_receipt_cannot_rescue_start_before_booking(lost):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    stamp, active = base.isoformat(), (base + timedelta(seconds=25.25)).isoformat()
    record = dict(t_preflight=100., preflight_utc=stamp, t_open_invoke=100.5, open_checked_utc=stamp,
                  open_clock_samples=[dict(mono=100., after=100.5, utc=stamp)],
                  t_opening_received=124.75, opening_received_utc=(base + timedelta(seconds=24)).isoformat(),
                  t_open=None if lost else 125.25, t_open_utc=None if lost else active,
                  recovery_observation=dict(snapshot_at=125.25, snapshot_utc=active) if lost else None)
    # The receipt alone projects to 101. Both valid lower-bound witnesses project to 100.25.
    start = base + timedelta(seconds=.25)
    assert not live._start_fits_booking(record, start, 125.25, through="settlement")


def _mock_lost_receipt(case, sdk_http, settled, skew_us=None):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    sdk_http.opening["deadline_remaining_s"] = 60
    now, account = fake.utc_now, fake.account_snapshot

    def wall():
        if sdk_http.calls == ["open"]:
            fake.utc_now = now
            return now() + timedelta(microseconds=skew_us)
        return now()

    def snapshot():
        if settled:
            fake.active.clear()
        return account()

    if skew_us is not None:
        fake.utc_now = wall
    fake.account_snapshot = snapshot
    return fake


@pytest.mark.parametrize("settled", [False, True])
@pytest.mark.parametrize("skew_us", [-1, 0, 1, 500_000])
def test_lost_handle_keeps_receipt_utc_floor(case, sdk_http, sdk_timer, settled, skew_us):
    fake = _mock_lost_receipt(case, sdk_http, settled, skew_us)
    public, record = checked_sdk(case)
    assert record["t_open"] is None and record["t_opening_received"] == 125.25
    peak = fake.start + timedelta(seconds=25.25, microseconds=skew_us)
    assert record["opening_received_utc"] == peak.isoformat()
    assert sdk_http.calls.count("stop") == int(skew_us <= 0 and not settled)
    assert public["reconciled"] is (skew_us <= 0)
    if skew_us > 0:
        assert record["recovery_observation"]["snapshot_utc"] is record["postflight_utc"] is None
        assert {"recovery_snapshot_utc", "postflight_utc"} <= set(record["clock_errors"])
        assert datetime.fromisoformat(record["postflight_reversal_utc"]) < peak
    else:
        for edits in (dict(t_opening_received=125.249999),
                      dict(opening_received_utc=(peak - timedelta(microseconds=1)).isoformat())):
            with pytest.raises(ValueError, match="invalid event sequence"):
                _replay_rehashed_trace(case, dict(record, **edits))


def _interrupt_receipt(case, kind, stage, skew_us):
    """Fire the real watchdog once and count the readings returned before interruption."""
    import linecache
    import sys

    fake, fired, readings = case.fake, [], []
    targets = {
        "before_delivery": "self.delivered = True",
        "after_delivery": "if self.on_complete is not None:",
        "early": 'setattr(adapter, f"_{kind}_receipt_state", state)',
        "after": "mono = stamp = None",
        "mono": "state[0] = mono = value",
        "utc": "return stamp.astimezone(UTC)",
        "publish": 'setattr(adapter, f"_last_{kind}_received", (mono, stamp))',
    }

    def interrupt():
        fired.append(live._watchdog_active())
        signal.setitimer(signal.ITIMER_REAL, .005)
        time.sleep(.1)
        pytest.fail("watchdog did not interrupt receipt")

    def trace(frame, event, arg):
        receipt = frame.f_back if stage == "utc" else frame
        delivery = stage in ("before_delivery", "after_delivery")
        if delivery:
            if frame.f_code is not live._BodyCapture.notify_delivered.__code__:
                return None
        elif ((stage == "utc" and frame.f_code is not live._utc.__code__)
              or receipt.f_code is not live._stamp_receipt.__code__ or receipt.f_locals["kind"] != kind):
            return None
        if (event == "line" and not fired
                and linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip() == targets[stage]):
            if delivery:
                capture = frame.f_locals["self"]
                assert capture.complete and capture.may_have_relative
                assert capture.delivered is (stage == "after_delivery")
            interrupt()
        return trace

    def watch(name, sample):
        def read():
            caller = sys._getframe(1)
            if (caller.f_code not in (live._stamp_receipt.__code__, live._finalize_receipt.__code__)
                    or caller.f_locals["kind"] != kind):
                return sample()
            if stage == name and not fired:
                interrupt()
            value = sample()
            if name == "clock" and stage == "mono":
                value += skew_us / 1_000_000
            if name == "utc_now":
                value += timedelta(microseconds=skew_us)
            readings.append(value)
            return value
        return read

    fake.clock, fake.utc_now = watch("clock", fake.clock), watch("utc_now", fake.utc_now)
    previous = sys.gettrace()
    try:
        if stage in targets:
            sys.settrace(trace)
        public, record = checked_sdk(case)
    finally:
        sys.settrace(previous)
    assert fired == [True] and signal.getitimer(signal.ITIMER_REAL) == (0., 0.)
    assert getattr(fake, f"_{kind}_receipt_state") is None and not getattr(fake, f"_{kind}_receipt_needed")
    assert not public["passed"] and not public["reconciled"]
    mono = 125.25 + (skew_us / 1_000_000 if stage == "mono" else 0)
    peak = fake.start + timedelta(seconds=25.25, microseconds=skew_us)
    count = 2 if stage in ("publish", "utc") else int(stage in ("mono", "utc_now"))
    assert readings == [mono, peak][:count]
    expected = (mono if count else None, peak.isoformat() if count == 2 else None)
    assert getattr(fake, f"_last_{kind}_received") == expected
    phase = "opening_received" if kind == "opening" else "recovery_snapshot_received"
    if stage == "publish":
        assert phase not in record["clock_errors"]
    else:
        assert phase in record["clock_errors"] and record["local_errors"][phase]["error_class"] == "TimeoutError"
    if stage == "utc":
        forged = dict(record["local_errors"])
        forged[phase] = live._event(ValueError("tampered"), "close", None)["diagnostic"]
        with pytest.raises(ValueError, match="invalid B1 clock|unbound B1 snapshot receipt"):
            _replay_rehashed_trace(case, dict(record, local_errors=forged))
    return record


def _stream_opening(sdk_http, monkeypatch):
    import requests

    send = requests.adapters.HTTPAdapter.send

    def reply(sender, request, **kwargs):
        response = send(sender, request, **kwargs)
        if sdk_http.calls == ["open"]:
            return _fixed_json_response(sender, request, response.content)
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)


@pytest.mark.parametrize("settled", [False, True])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("stage,skew_us", [
    ("early", 0), ("after", 0), ("clock", 0), ("utc_now", 0),
    ("mono", 1), ("mono", 500_000), ("utc", 1), ("utc", 500_000), ("publish", 1), ("publish", 500_000),
])
def test_real_watchdog_preserves_opening_receipt(case, sdk_http, monkeypatch, settled, streamed, stage, skew_us):
    fake = _mock_lost_receipt(case, sdk_http, settled)
    if streamed:
        _stream_opening(sdk_http, monkeypatch)
    record = _interrupt_receipt(case, "opening", stage, skew_us)
    assert record["interruption"]["diagnostic"]["error_class"] == "TimeoutError"
    assert (record["t_opening_received"], record["opening_received_utc"]) == fake._last_opening_received
    if stage in ("publish", "utc", "mono"):
        assert sdk_http.calls == ["open"]
        assert ("recovery" if stage == "mono" else "recovery_snapshot_utc") in record["clock_errors"]
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, t_opening_received=None, opening_received_utc=None))
    else:
        assert sdk_http.calls.count("stop") <= int(not settled)


@pytest.mark.parametrize("stage", ["before_delivery", "after_delivery"])
def test_alarm_at_opening_delivery_keeps_timeout_without_resampling(case, sdk_http, monkeypatch, stage):
    _mock_lost_receipt(case, sdk_http, settled=False)
    _stream_opening(sdk_http, monkeypatch)
    record = _interrupt_receipt(case, "opening", stage, 0)
    assert record["t_opening_received"] is record["opening_received_utc"] is None
    assert sdk_http.calls == ["open"] and record["recovery_observation"]["release_outcome"] != "authorized"


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("skew_us,advance_us,expiry_us,eligible", [
    (-1_001, 1_000, 35_250_000, False),  # Projected start is one tick after first activity.
    (-1_000, 1_000, 35_250_000, True),
    (250_000, 500_000, 25_999_999, False),
    (250_000, 500_000, 26_000_000, False),  # Projected expiry equals discovery.
    (250_000, 500_000, 26_250_000, True),
])
def test_recovered_opening_receipt_limits_inferred_stop(
        case, sdk_http, monkeypatch, streamed, skew_us, advance_us, expiry_us, eligible):
    fake = _mock_lost_receipt(case, sdk_http, settled=False)
    if streamed:
        _stream_opening(sdk_http, monkeypatch)
    del sdk_http.opening["expires_on"]
    sdk_http.opening["started_on"] = fake.start.timestamp() + 25.25
    account = fake.account_snapshot

    def snapshot():
        if sdk_http.calls == ["open"]:
            fake.account_snapshot = account
            fake.now += advance_us / 1_000_000
            fake.active[0]["expires_on"] = (fake.start + timedelta(microseconds=expiry_us)).timestamp()
        return account()

    fake.account_snapshot = snapshot
    record = _interrupt_receipt(case, "opening", "utc", skew_us)
    recovery = record["recovery_observation"]
    assert (record["t_opening_received"], record["opening_received_utc"]) == fake._last_opening_received
    assert fake._last_opening_received in live._provider_anchors(record, include_close_start=True)
    assert "receipt_reversals" not in record
    assert recovery["snapshot_at"] == 125.25 + advance_us / 1_000_000
    assert (recovery["release_outcome"] == "authorized") is eligible
    assert sdk_http.calls == (["open", "stop"] if eligible else ["open"])


def _mock_recovery_account(fake, sdk_http, monkeypatch, body, *, accessor="json", delay=0.):
    """Route only the first active snapshot through Requests and the SDK reader."""
    from causalchamber.lab import api
    import requests

    url = "https://offline.invalid/account"
    send, snapshot = requests.adapters.HTTPAdapter.send, fake.account_snapshot

    def reply(sender, request, **kwargs):
        if request.method != "GET":
            return send(sender, request, **kwargs)
        assert request.url == url and sdk_http.calls == ["open"]
        sdk_http.calls.append("account")
        return _fixed_json_response(sender, request, body)

    def get_account():
        response = api.requests.request("GET", url)
        envelope = response.json() if accessor == "json" else json.loads(response.content)
        fake.now += delay
        return envelope["account"]

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    fake._lab.get_account = get_account
    fake.account_snapshot = lambda: ADAPTER_CLASS.account_snapshot(fake) if sdk_http.calls == ["open"] else snapshot()


@pytest.mark.parametrize("route", ["handle", "opening", "account"])
@pytest.mark.parametrize("clock", ["mono", "utc", "both"])
def test_witnessed_receipt_reversal_blocks_only_inferred_release(
        case, sdk_http, sdk_timer, monkeypatch, route, clock):
    fake = _mock_release_window(case, sdk_http, inferred=route != "handle", lifetime=62.)
    if route == "account":
        phase, prior = "recovery_snapshot_received", 125.25
        row = dict(sdk_http.opening, session_id=SID, deadline_remaining_s=60)
        body = json.dumps(dict(account=dict(wallet=dict(credits=368), sessions=[row], experiments=[]))).encode()
        _mock_recovery_account(fake, sdk_http, monkeypatch, body)
    else:
        phase, prior = "opening_received", 100.
        sdk_http.opening["deadline_remaining_s"] = 60
    bad_mono, bad_utc = prior - .000001, fake.start - timedelta(microseconds=1)
    expected = {}
    stamp = live._stamp_receipt

    def reverse(adapter, kind):
        assert kind == ("account" if route == "account" else "opening")
        with monkeypatch.context() as patch:
            if clock in ("mono", "both"):
                patch.setattr(fake, "clock", lambda: bad_mono)
                expected["mono"] = bad_mono
            if clock in ("utc", "both"):
                patch.setattr(fake, "utc_now", lambda: bad_utc)
                expected["utc"] = bad_utc.isoformat()
            stamp(adapter, kind)

    monkeypatch.setattr(live, "_stamp_receipt", reverse)
    public, record = checked_sdk(case)
    assert not public["passed"] and not public["reconciled"]
    assert sdk_http.calls.count("stop") == int(route == "handle")
    assert record["receipt_reversals"] == {phase: expected}
    assert record["local_errors"][phase]["error_class"] == "ValueError"
    assert not live._session_covers_activity(record, discovery=True)
    if route != "handle":
        assert record["recovery_observation"]["release_outcome"] == "not_eligible"
    # Even with the event changed to agree, an equal or missing reading cannot prove reversal.
    events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
    grant = read(case.out / live._GRANT)
    with pytest.raises(ValueError, match="receipt reversal"):
        live._verify_trace({k: v for k, v in record.items() if k != "receipt_reversals"}, events, grant, [])
    for invalid in ({}, {phase: {}}, {"other": expected}, {phase: {"invalid": 0}},
                    {phase: {"mono": prior}}, {phase: {"utc": fake.start.isoformat()}}):
        events[-1]["receipt_reversals"] = invalid
        with pytest.raises(ValueError, match="receipt reversal"):
            live._verify_trace(dict(record, receipt_reversals=invalid), events, grant, [])


@pytest.mark.parametrize("accessor", ["json", "content"])
@pytest.mark.parametrize("delay", [0., .25])
@pytest.mark.parametrize("offset_us", [-1, 0, 1])
def test_active_body_receipt_limits_start_before_account_return(
        case, sdk_http, sdk_timer, monkeypatch, accessor, delay, offset_us):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    received = fake.start + timedelta(seconds=25.25)
    started = received + timedelta(microseconds=offset_us)
    row = dict(sdk_http.opening, session_id=SID, started_on=started.timestamp(), deadline_remaining_s=60)
    body = json.dumps(dict(account=dict(wallet=dict(credits=368), sessions=[row], experiments=[]))).encode()
    _mock_recovery_account(fake, sdk_http, monkeypatch, body, accessor=accessor, delay=delay)
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert recovery["snapshot_received_utc"] == received.isoformat()
    assert recovery["snapshot_received_at"] == 125.25 and recovery["snapshot_at"] == 125.25 + delay
    assert sdk_http.calls.count("stop") == int(offset_us <= 0)
    assert public["reconciled"] is (offset_us <= 0)
    if delay and offset_us == 1:
        # Either genuine clock alone suffices, including after an interrupted conversion.
        phase = "recovery_snapshot_received"
        active, = recovery["active_sessions"]
        absolute = {k: v for k, v in active.items() if k != "deadline_remaining_s"}
        partial = dict(recovery, active_sessions=[absolute])
        del partial["snapshot_received_at"], partial["snapshot_received_utc"]
        assert live._session_covers_activity(dict(record, recovery_observation=partial), discovery=True)
        for field in ("snapshot_received_at", "snapshot_received_utc"):
            one_clock = dict(partial, **{field: recovery[field]})
            timed_out = dict(record, recovery_observation=one_clock, clock_errors=[phase],
                             local_errors={phase: {"error_class": "TimeoutError"}})
            assert not live._session_covers_activity(timed_out, discovery=True)


def test_inferred_entry_rechecks_start_against_body_receipt(case, sdk_http, sdk_timer, monkeypatch):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    row = dict(sdk_http.opening, session_id=SID, started_on=fake.start.timestamp() + 25.25, deadline_remaining_s=60)
    body = json.dumps(dict(account=dict(wallet=dict(credits=368), sessions=[row], experiments=[]))).encode()
    _mock_recovery_account(fake, sdk_http, monkeypatch, body, delay=.25)

    def stall():
        # This new projection falls between body delivery and wrapper return.
        if sdk_http.calls != ["open", "account"]:
            return
        sdk_timer.on_cleanup = lambda: None
        fake.now += .125
        fake.start -= timedelta(seconds=.125)

    sdk_timer.on_cleanup = stall
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert recovery["release_outcome"] == "withdrawn" and recovery["release_reason"] == "chronology"
    assert sdk_http.calls == ["open", "account"] and not public["reconciled"]


@pytest.mark.parametrize("stage", ["before_delivery", "after_delivery", "early", "after", "mono", "utc", "publish"])
def test_real_watchdog_preserves_recovery_receipt(case, sdk_http, monkeypatch, stage):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    row = dict(sdk_http.opening, session_id=SID, deadline_remaining_s=60)
    data = json.dumps(dict(account=dict(wallet=dict(credits=368), sessions=[row], experiments=[]))).encode()
    _mock_recovery_account(fake, sdk_http, monkeypatch, data)
    record = _interrupt_receipt(case, "account", stage, 1)
    recovery = record["recovery_observation"]
    assert sdk_http.calls == ["open", "account"] and recovery["errors"]["account_snapshot"] == "TimeoutError"
    assert (recovery.get("snapshot_received_at"), recovery.get("snapshot_received_utc")) == fake._last_account_received
    if stage == "utc":
        assert fake._last_account_received in live._provider_anchors(record, include_close_start=True)


@pytest.mark.parametrize("faults", [(), ("mono",), ("utc",), ("mono", "utc")])
def test_partial_opening_receipt_never_restarts_cleanup_timer(case, sdk_http, sdk_timer, faults):
    fake = _delayed_handle(case, sdk_http, relative=2.)
    triggered = []

    def sample(name, read):
        if fake.now == 124.75 and name in faults and name not in triggered:
            triggered.append(name)
            raise ValueError(CANARY)
        return read()

    clock, now = fake.clock, fake.utc_now
    fake.clock = lambda: sample("mono", clock)
    fake.utc_now = lambda: sample("utc", now)
    public, record = checked_sdk(case)
    assert tuple(triggered) == faults and record["t_open"] == 125.25
    assert record["t_opening_received"] == (None if "mono" in faults else 124.75)
    stamp = (fake.start + timedelta(seconds=24.75)).isoformat()
    assert record["opening_received_utc"] == (None if "utc" in faults else stamp)
    assert ("opening_received" in record["clock_errors"]) is bool(faults)
    assert not public["passed"] and "batch" not in sdk_http.calls and fake._cleanup_attempted
    origin = record["t0"] if len(faults) == 2 else 124.75
    assert record["provider_deadline"]["monotonic_cutoff"] == origin + 2.
    assert max(sdk_timer.cleanup) <= (1. if len(faults) == 2 else 1.5)
    if faults:
        assert not public["reconciled"]
    if len(faults) == 1:
        assert not live._consistent_clock(dict(record, clock_errors=[]))
        with pytest.raises(ValueError):
            _replay_rehashed_trace(case, dict(record, t_opening_received=None, opening_received_utc=None))


@pytest.mark.parametrize("receipt", ["absent", "complete", "mono_reversed", "utc_reversed", "both_invalid"])
def test_direct_handle_receipt_preserves_only_valid_components(case, receipt):
    fake = case.fake
    fake.boot = 25.25
    stamp = (fake.start + timedelta(seconds=24.75)).isoformat()
    pairs = {"absent": None, "complete": (124.75, stamp), "mono_reversed": (99., stamp),
             "utc_reversed": (124.75, (fake.start - timedelta(microseconds=1)).isoformat()),
             "both_invalid": (float("nan"), "invalid")}
    adapter = SimpleNamespace(call=lambda op, **kw: op())
    fake.session = live._LiveSession(adapter, fake.session, dict(deadline_remaining_s=58.5),
                                     opening_received=pairs[receipt])
    valid = receipt in ("absent", "complete")
    record = sealed(case, passed=valid, matched=valid).private
    assert ("opening_received" in record["clock_errors"]) is not valid
    assert record["t_opening_received"] == (124.75 if receipt in ("complete", "utc_reversed") else None)
    assert record["opening_received_utc"] == (stamp if receipt in ("complete", "mono_reversed") else None)
    origin = {"absent": 125.25, "both_invalid": record["t0"]}.get(receipt, 124.75)
    assert record["provider_deadline"]["monotonic_cutoff"] == origin + 58.5


@pytest.mark.parametrize("source", ["opening", "handle", "stop"])
@pytest.mark.parametrize("skew_us", [-1, 0, 1, 500_000])
def test_relative_lifetimes_ignore_drift_before_origin(case, sdk_http, sdk_timer, source, skew_us):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 14)
    sdk_http.opening["deadline_remaining_s"] = 58.5 if source == "opening" else 62.
    if source == "stop":
        sdk_http.stopping["deadline_remaining_s"] = 14
    delay = .5 if source == "handle" else 0.
    fake.boot -= delay
    now, create = fake.utc_now, fake._lab.new_session

    def attach(*args, **kwargs):
        session = create(*args, **kwargs)
        fake.now += delay
        session.deadline_remaining_s = 58.5
        return session

    fake._lab.new_session = attach
    fake.utc_now = lambda: now() - timedelta(microseconds=skew_us if fake.now >= 125.25 else 0)
    public, record = checked_sdk(case)
    assert public["passed"] and public["reconciled"] and record["t_close_invoke"] == 169.75
    _, end = live._session_interval(record, discovery=False)
    for supplied in (None, end):
        assert live._settlement_remaining(record, supplied, 169.75, record["t_close_invoke_utc"]) == 14


def test_four_phase_deadlines_keep_nanosecond_precision():
    from itertools import product

    base = datetime(2026, 1, 1, tzinfo=UTC)
    epoch = int(base.timestamp())
    snapshot, invoke = [(base + timedelta(seconds=sec)).isoformat() for sec in (25, 26)]
    for relative in product((False, True), repeat=4):
        for ticks in product((-1, 0, 1), repeat=4):
            offsets = [Decimal(tick).scaleb(-9) for tick in ticks]
            rows = []
            for is_relative, offset, origin in zip(relative, offsets, (0, 25, 26, 26)):
                fields = (dict(deadline_remaining_s=40 - origin + offset) if is_relative
                          else dict(expires_at=epoch + 40 + offset))
                rows.append(live._session_timing(fields))
            recovery = dict(active_sessions=[rows[1]], snapshot_utc=snapshot)
            record = dict(t_open=None, open_checked_utc=base.isoformat(), opening_timing=rows[0],
                          recovery_observation=recovery, t_close_invoke_utc=invoke, stop_response=rows[2],
                          http_stop_response=rows[3])
            for discovery, count in ((True, 2), (False, 4)):
                expected = epoch + 40 + min(offsets[:count])
                assert live._session_interval(record, discovery=discovery) == (None, expected)


@pytest.mark.parametrize("field,accessor", [
    ("expires_on", "eager"), ("expires_at", "eager"), ("deadline_remaining_s", "eager"),
    ("deadline_remaining_s", "json"), ("deadline_remaining_s", "iter"),
    ("deadline_remaining_s", "stream"), ("deadline_remaining_s", "read"),
])
@pytest.mark.parametrize("offset_us", [200_000, 250_000, 350_000, 375_000, 500_000])
def test_snapshot_receipt_charges_account_wrapper_delay(
        case, sdk_http, sdk_timer, monkeypatch, field, accessor, offset_us):
    from causalchamber.lab import api
    import requests

    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    del sdk_http.opening["expires_on"]
    sdk_http.opening["started_on"] = fake.start.timestamp() + 25.24
    received = fake.start + timedelta(seconds=25.25)
    end = received + timedelta(microseconds=offset_us)
    value = {"expires_at": end.isoformat(), "expires_on": end.timestamp(),
             "deadline_remaining_s": offset_us / 1_000_000}[field]
    row = dict(sdk_http.opening, session_id=SID, **{field: value})
    body = json.dumps(dict(account=dict(wallet=dict(credits=368), sessions=[row], experiments=[]))).encode()
    stream = accessor != "eager"
    if stream:
        body = body.replace(b"deadline_remaining_s", br"\u0064eadline_remaining_s")
    url = "https://offline.invalid/account"
    send, snapshot = requests.adapters.HTTPAdapter.send, fake.account_snapshot

    def reply(adapter, request, **kwargs):
        if request.method != "GET":
            return send(adapter, request, **kwargs)
        assert request.url == url and sdk_http.calls == ["open"]
        sdk_http.calls.append("account")
        return _fixed_json_response(adapter, request, body)

    def get_account():
        response = api.requests.request("GET", url, stream=stream)
        assert response._content_consumed is (not stream)
        if accessor in ("iter", "stream", "read"):
            assert fake.now == 125.25
            return _decode_fixed_before_teardown(response, accessor, fake, .25)["account"]
        result = response.json()["account"]
        assert response.raw.tell() == len(body) and fake.now == 125.25
        fake.now += .25
        return result

    fake._lab.get_account = get_account
    fake.account_snapshot = lambda: ADAPTER_CLASS.account_snapshot(fake) if sdk_http.calls == ["open"] else snapshot()
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    recovery = record["recovery_observation"]
    assert recovery["snapshot_at"] == 125.5
    assert recovery["snapshot_utc"] == (received + timedelta(seconds=.25)).isoformat()
    assert sdk_http.calls.count("stop") == int(offset_us > 250_000)
    assert public["reconciled"] is (offset_us >= 375_000)
    if field == "deadline_remaining_s":
        assert recovery["snapshot_received_at"] == 125.25
        assert recovery["snapshot_received_utc"] == received.isoformat()
        assert (125.25, received.isoformat()) in live._provider_anchors(record, include_close_start=True)
        if offset_us == 500_000:
            changed = dict(recovery, snapshot_received_at=125.26)
            with pytest.raises(ValueError, match="invalid event sequence"):
                _replay_rehashed_trace(case, dict(record, recovery_observation=changed))
            events = [json.loads(line) for line in (case.out / "events.jsonl").read_bytes().splitlines()]
            for edits in (dict(snapshot_received_at=125.500001),
                          dict(snapshot_received_utc=(received + timedelta(microseconds=250_001)).isoformat())):
                changed = dict(recovery, **edits)
                events[-1]["recovery_sha256"] = bridge.digest(changed)
                with pytest.raises(ValueError):
                    live._verify_trace(dict(record, recovery_observation=changed), events,
                                       read(case.out / live._GRANT), [], passed=False)
    else:
        assert recovery.get("snapshot_received_at") is recovery.get("snapshot_received_utc") is None


@pytest.mark.parametrize("accessor", ["json", "content"])
@pytest.mark.parametrize("field", ["started_on", "expires_on"])
@pytest.mark.parametrize("offset_ns", [-1, 0, 1])
def test_account_wire_timestamp_controls_release_and_settlement(
        case, sdk_http, sdk_timer, monkeypatch, accessor, field, offset_ns):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    del sdk_http.opening["expires_on"]
    epoch = int(fake.start.timestamp())
    # First activity is at 25.25 s. Cleanup returns 125 ms later.
    boundary = epoch + Decimal("25.25" if field == "started_on" else "25.375")
    exact = boundary + Decimal(offset_ns) / 10**9
    assert float(exact) == float(boundary)
    row = dict(session_id=SID, chamber_id=live.CHAMBER_ID, duration_seconds=90,
               started_on=epoch + 25.24, expires_on=epoch + 35.25)
    row[field] = "TIMESTAMP"
    account = dict(wallet=dict(credits=368), sessions=[row], experiments=[])
    body = json.dumps({"account": account}).replace('"TIMESTAMP"', str(exact)).encode()
    _mock_recovery_account(fake, sdk_http, monkeypatch, body, accessor=accessor)
    public, record = checked_sdk(case)
    observed, = record["recovery_observation"]["active_sessions"]
    assert observed[field] == (str(exact) if offset_ns else float(boundary))
    assert sdk_http.calls.count("stop") == int(field == "expires_on" or exact <= boundary)
    matched = exact <= boundary if field == "started_on" else exact >= boundary
    assert live._billing(record)["matched"] is public["reconciled"] is matched
    assert not public["passed"]


@pytest.mark.parametrize("mode", [
    "same", "ambiguous", "credits", "experiment", "count", "keys", "identity", "time",
])
def test_account_snapshot_requires_agreeing_wire_and_sdk_views(monkeypatch, mode):
    from causalchamber.lab import api
    import requests

    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 4.
    url = "https://offline.invalid/account"
    account = (b'{"wallet":{"credits":368},"sessions":[{"session_id":"SID",'
               b'"started_on":1767225625.250000001}],"experiments":[]}')
    replies = [account]
    if mode in ("same", "ambiguous"):
        # Both wire values have the very same SDK float.
        second = account if mode == "same" else account.replace(b"250000001", b"250000002")
        replies.append(b'{"account":' + second + b"}")

    def reply(sender, request, **kwargs):
        assert request.url == url
        return _fixed_json_response(sender, request, replies.pop(0))

    def get_account():
        result = json.loads(api.requests.request("GET", url).content)
        if replies:
            result = json.loads(api.requests.request("GET", url).content)["account"]
        if mode == "credits":
            result["wallet"]["credits"] += 1
        elif mode == "experiment":
            result["experiments"].append({"status": "queued"})
        elif mode == "count":
            result["sessions"].clear()
        elif mode == "keys":
            del result["sessions"][0]["started_on"]
        elif mode == "identity":
            result["sessions"][0]["session_id"] = "other"
        elif mode == "time":
            result["sessions"][0]["started_on"] += .25
        return result

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    adapter._lab = SimpleNamespace(get_account=get_account)
    if mode == "same":
        assert adapter.account_snapshot()["active_sessions"][0]["started_on"] == "1767225625.250000001"
    elif mode == "ambiguous":
        with pytest.raises(live._ProviderFailure) as failure:
            adapter.account_snapshot()
        assert failure.value.fields["error_class"] == "ValueError"
    else:
        with pytest.raises(ValueError, match="conflicting B1 account response"):
            adapter.account_snapshot()
    assert not replies


@pytest.mark.parametrize("endpoint", ["chamber", "transactions"])
@pytest.mark.parametrize("reader", ["json", "content"])
@pytest.mark.parametrize("mode", [
    "valid", "same", "ambiguous", "sdk", "duplicate", "precision", "NaN", "Infinity", "utf16",
    "suffix", "incomplete", "unsupported-content", "unsupported-transfer", "placeholder",
])
def test_chamber_and_transactions_bind_whole_wire_view(monkeypatch, endpoint, reader, mode):
    from causalchamber.lab import api
    import requests

    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 4.
    url = "https://offline.invalid/" + endpoint
    if endpoint == "chamber":
        payload = dict(chamber_id=live.CHAMBER_ID, chamber_model=live.CHAMBER_MODEL, mode=live.CHAMBER_MODE,
                       chamber_state="ready", session=None, codebase_version=live.CODEBASE_VERSION,
                       configs=[dict(chamber_config=live.CONFIG, config_version=1.1)], positions_verified=True)
        changed = dict(payload, positions_verified=False)
        expected = dict(DEVICE, mode=live.CHAMBER_MODE, chamber_state="ready", idle=True, positions_verified=True)
        member, conflict = b'"session": null', b'"session": {"session_id":"busy"}'
    else:
        payload, changed, expected = [dict(CHARGE, note=CANARY)], [dict(CHARGE, amount=-3)], [CHARGE]
        member, conflict = b'"amount": -90', b'"amount": -3'

    body = json.dumps({endpoint: payload}).encode()
    if mode == "duplicate":
        body = body.replace(member, conflict + b", " + member)
    elif mode == "precision":
        # Ordinary binary64 decoding hides both differences.
        if endpoint == "chamber":
            body = body.replace(b'1.1', b'1.10000000000000009')
        else:
            body = body.replace(b'-90', b'-90.00000000000000009')
    elif mode in ("NaN", "Infinity"):
        body = b'{"extra":' + mode.encode() + b',' + body[1:]
    elif mode == "utf16":
        body = body.decode().encode("utf-16")
    elif mode == "suffix":
        body = b"{}" + body
    replies = [body]
    if mode in ("same", "ambiguous"):
        replies.insert(0, json.dumps(payload if mode == "same" else changed).encode())

    def reply(sender, request, **kwargs):
        assert request.url == url
        data = replies.pop(0)
        if mode == "placeholder":
            response = requests.Response()
            response.status_code, response.request, response.url = 200, request, url
            response._content, response._content_consumed = b"{}", True
            return response
        response = _fixed_json_response(sender, request, data)
        if mode == "unsupported-content":
            response.raw.headers["Content-Encoding"] = "unknown"
        elif mode == "unsupported-transfer":
            response.headers["Transfer-Encoding"] = "gzip"
        return response

    def fetch(*args, **kwargs):
        while replies:
            response = api.requests.request("GET", url, stream=True)
            if mode == "suffix":
                assert response.raw.read(2) == b"{}"
            if mode == "incomplete":
                assert response.raw.read(2) == body[:2]
                return payload
            value = response.json() if reader == "json" else json.loads(response.content)
        if mode == "placeholder":
            assert value == {}
            return payload
        if mode == "sdk":
            return changed
        if mode == "precision" and endpoint == "transactions":
            # The SDK coerces the fractional charge to an integer.
            value[endpoint][0]["amount"] = int(value[endpoint][0]["amount"])
        return value[endpoint]

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    adapter._lab = SimpleNamespace(get_chamber=fetch, get_transactions=fetch)

    def invoke():
        if endpoint == "transactions":
            return adapter.transactions()
        return adapter.inspect_chamber(live.CHAMBER_ID, live.CONFIG)

    if mode in ("valid", "same", "placeholder"):
        assert invoke() == expected
    elif mode == "sdk" or (mode == "precision" and endpoint == "transactions"):
        with pytest.raises(ValueError, match=f"conflicting B1 {endpoint} response"):
            invoke()
    else:
        with pytest.raises(live._ProviderFailure):
            invoke()
    assert not replies


@pytest.mark.parametrize("padding", [0, 1 << 20])
@pytest.mark.parametrize("mode", ["valid", "duplicate", "suffix", "partial", "NaN", "Infinity"])
def test_postflight_binds_whole_account_body_without_response_json(
        case, sdk_http, sdk_timer, monkeypatch, mode, padding):
    from causalchamber.lab import api
    import requests

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=58.5)
    _mock_unused(fake, sdk_http, 14)
    good = b'{"account":{"wallet":{"credits":408},"sessions":[],"experiments":[]}}'
    bad = b'{"account":{"wallet":{"credits":91},"sessions":[{"session_id":"other"}],"experiments":[]}}'
    if mode in ("NaN", "Infinity"):
        body = b'{"extra":' + mode.encode() + b"," + good[1:]
    else:
        body = {"valid": good, "duplicate": bad[:-1] + b"," + good[1:], "suffix": bad + good,
                "partial": good + bad}[mode]
    body += b" " * padding
    url = "https://offline.invalid/account"
    send, snapshot = requests.adapters.HTTPAdapter.send, fake.account_snapshot
    reads = []

    def reply(sender, request, **kwargs):
        if request.method != "GET":
            return send(sender, request, **kwargs)
        assert request.url == url
        sdk_http.calls.append("account")
        return _fixed_json_response(sender, request, body)

    def get_account():
        response = api.requests.request("GET", url, stream=True)
        if mode == "suffix":
            assert response.raw.read(len(bad)) == bad
        data = response.raw.read(len(good)) if mode == "partial" else response.content
        account = json.loads(data)["account"]
        assert account == json.loads(good)["account"]
        reads.append(response.raw)
        return account

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    fake._lab.get_account = get_account
    fake.account_snapshot = lambda: ADAPTER_CLASS.account_snapshot(fake) if "stop" in sdk_http.calls else snapshot()
    public, record = checked_sdk(case)
    assert sdk_http.calls == ["open", "batch", "stop", "account"]
    assert [raw.tell() for raw in reads] == [len(good) if mode == "partial" else len(body)]
    valid = mode == "valid"
    assert set(record["postflight_errors"]) == (set() if valid else {"account_snapshot"})
    assert record["wallet_after"] == (408 if valid else None)
    assert live._billing(record)["matched"] is public["reconciled"] is public["passed"] is valid


def test_abandoned_chunked_stop_stream_marks_response_unresolved(monkeypatch):
    from causalchamber.lab import api
    from io import BytesIO
    import requests
    import urllib3

    chunk1 = json.dumps({"session": dict(session_id=SID, refund=14)}).encode()
    chunk2 = b"trailing-garbage"
    wire = b"%x\r\n" % len(chunk1) + chunk1 + b"\r\n%x\r\n" % len(chunk2) + chunk2 + b"\r\n0\r\n\r\n"

    def reply(sender, request, **kwargs):
        raw = urllib3.response.HTTPResponse(body=BytesIO(), status=200, preload_content=False,
                                            headers={"Transfer-Encoding": "chunked"})
        raw._fp.fp = BytesIO(wire)
        raw._fp._safe_read = raw._fp.fp.read
        return sender.build_response(request, raw)

    def stop(sid, **kwargs):
        r = api.requests.request("POST", "https://offline.invalid/stop", stream=True)
        got = next(r.raw.read_chunked())
        assert got == chunk1
        return json.loads(got)["session"]

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._opened, adapter._cleanup_attempted = True, False
    adapter.cleanup_ts = adapter.clock() + 2.
    adapter._lab = SimpleNamespace(stop_session=stop)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    result = adapter.stop_session(SID)
    assert result == adapter._last_http_stop_response == {"session_id": None}


def test_stop_relative_deadline_still_enforces_receipt_cleanup_reserve(case, sdk_http, sdk_timer):
    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    _mock_unused(fake, sdk_http, 0)
    sdk_http.stopping["deadline_remaining_s"] = 2.
    public, record = checked_sdk(case)
    assert record["t_recv"] == record["t_close_invoke"] == 169.75
    assert not public["reconciled"] and not public["passed"]


def test_later_error_status_never_clears_earlier_unresolved_opening(case, sdk_http, sdk_timer, monkeypatch):
    from http.client import HTTPResponse
    from io import BytesIO
    import requests

    send = requests.adapters.HTTPAdapter.send

    def reply(*args, **kwargs):
        response = send(*args, **kwargs)
        if sdk_http.calls != ["open"]:
            return response
        for wire in (b"HTTP/1.1 102 Processing\r\n\r\nHTTP/1.1 200 OK\r\n\r\n",
                     b"HTTP/1.1 503 Unavailable\r\n\r\n"):
            stream = BytesIO(wire)
            with HTTPResponse(SimpleNamespace(makefile=lambda _: stream)) as parser:
                parser.begin()
        raise TimeoutError(CANARY)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert record["opening_identity"] == {"session_id": None}
    assert sdk_http.calls == ["open"] and not public["reconciled"] and not public["passed"]


def test_watchdog_timeout_during_opening_receipt_records_timeout_diagnostic(case, sdk_http, sdk_timer):
    fake = _mock_release_window(case, sdk_http, inferred=True, lifetime=62.)
    sdk_http.opening["deadline_remaining_s"] = 60.
    utc = fake.utc_now
    fired = []

    def slow_utc():
        if sdk_http.calls == ["open"] and not fired:
            fired.append(True)
            _fire_sdk_alarm()
        return utc()

    fake.utc_now = slow_utc
    public, record = checked_sdk(case)
    assert fired == [True] and record["t_opening_received"] == 125.25 and record["opening_received_utc"] is None
    assert record["local_errors"]["opening_received"]["error_class"] == "TimeoutError"
    assert not public["reconciled"] and not public["passed"]


@pytest.mark.parametrize("inferred", [False, True], ids=["handle", "by-id"])
@pytest.mark.parametrize("framing,accessor", [
    (framing, accessor)
    for framing in ("abandon", "post-close", "closed-iterator", "zero-read", "zero-stream", "length",
                    "partial-chunked", "eof", "chunked")
    for accessor in ("read", "read1")
] + [("chunked", "iter_content"), ("chunked", "read_chunked")] + [
    (framing, accessor) for framing in ("iterator-eof", "iterator-close") for accessor in ("iter_content", "stream")
])
def test_http_client_stop_requires_complete_delivery(case, sdk_http, sdk_timer, monkeypatch, inferred,
                                                     framing, accessor):
    from causalchamber.lab import api
    from http.client import HTTPResponse
    from io import BytesIO
    import requests
    import urllib3

    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=14. if inferred else 58.5)
    _mock_unused(fake, sdk_http, 14)
    good = json.dumps({"session": sdk_http.stopping}).encode()
    complete = framing in ("eof", "iterator-eof", "chunked")
    tail = b"" if complete else b"NOT-JSON"
    header = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
    data = good + tail
    if framing == "length":
        header += b"Content-Length: %d\r\n" % len(data)
    if framing in ("partial-chunked", "chunked"):
        header += b"Transfer-Encoding: chunked\r\n"
        data = b"".join(b"%x\r\n" % len(part) + part + b"\r\n" for part in (good, tail) if part)
        data += b"0\r\nX-Done: 1\r\n\r\n"
    wire = header + b"\r\n" + data
    send, ends, reads = requests.adapters.HTTPAdapter.send, [], []

    class Source(BytesIO):
        def close(self):
            if not self.closed:
                ends.append(self.tell())
            super().close()

    def reply(sender, request, **kwargs):
        response = send(sender, request, **kwargs)
        if sdk_http.calls[-1] != "stop":
            return response
        parser = HTTPResponse(SimpleNamespace(makefile=lambda _: Source(wire)), method="POST")
        parser.begin()
        raw = urllib3.response.HTTPResponse(body=parser, original_response=parser, status=200,
                                            preload_content=False, headers=dict(parser.getheaders()))
        return sender.build_response(request, raw)

    def stop(sid, **kwargs):
        with api.requests.request("POST", f"https://offline.invalid/sessions/{sid}/stop", stream=True) as r:
            if framing == "chunked":
                if accessor == "read":
                    body = r.raw.read()
                elif accessor == "read1":
                    body = b"".join(iter(lambda: r.raw.read1(7), b""))
                elif accessor == "iter_content":
                    body = b"".join(r.iter_content(7))
                else:
                    body = b"".join(r.raw.read_chunked(7))
            elif framing.startswith("iterator-"):
                size = len(good) + int(complete)
                chunks = r.iter_content(size) if accessor == "iter_content" else r.raw.stream(size)
                body = next(chunks)
                assert r.raw.closed is complete
                if not complete:
                    r.close()
                assert list(chunks) == []
            else:
                consume = getattr(r.raw, accessor)
                body = consume(len(good))
                if framing in ("post-close", "closed-iterator"):
                    r.close()
                    assert r.raw.closed
                if framing == "closed-iterator":
                    assert list(r.iter_content(7)) == []
                if framing == "zero-stream":
                    assert list(r.raw.stream(amt=0)) == []
                if framing in ("eof", "post-close", "zero-read"):
                    assert consume(0 if framing == "zero-read" else 1) == b""
            assert body == good and live._watchdog_active()
            reads.append(body)
            return json.loads(body)["session"]

    fake._lab.stop_session = stop
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert reads == [good] and sdk_http.calls.count("stop") == 1
    assert len(ends) == 1 and (ends[0] == len(wire)) is complete
    expected = sdk_http.stopping if complete else {"session_id": None}
    assert record["stop_response"] == record["http_stop_response"] == expected
    assert live._billing(record)["matched"] is public["reconciled"] is complete
    assert public["passed"] is (complete and not inferred)
    if framing in ("post-close", "chunked"):
        # Keep the billing decision unchanged to exercise the wire digest itself.
        forged = None if complete else sdk_http.stopping
        with pytest.raises(ValueError, match="unbound stop"):
            _replay_rehashed_trace(case, dict(record, http_stop_response=forged))


@pytest.mark.parametrize("accessor", ["read", "read1", "stream"])
@pytest.mark.parametrize("drain", [False, True])
def test_fixed_length_waits_for_compressed_tail(accessor, drain):
    import gzip
    from io import BytesIO
    import urllib3

    prefix = b'{"session":{"deadline_remaining_s":59}}'.ljust(128)
    data = prefix + b" " * 8000
    wire = gzip.compress(data)
    assert len(wire) < len(prefix)
    headers = {"Content-Length": str(len(wire)), "Content-Encoding": "gzip"}
    raw = urllib3.response.HTTPResponse(body=BytesIO(wire), status=200, headers=headers, preload_content=False)
    response = SimpleNamespace(raw=raw)
    deliveries = []
    capture = live._BodyCapture(response, on_complete=lambda *args: deliveries.append(args))

    def consume():
        return capture.access(accessor, getattr(raw, accessor), (len(prefix),), {"decode_content": True})

    chunks = consume() if accessor == "stream" else iter(consume, b"")
    assert next(chunks) == prefix and raw.length_remaining == 0
    assert not deliveries and not capture.complete
    if drain:
        assert prefix + b"".join(chunks) == data
        assert deliveries == [(response, (data, None), True)]
    raw.close()
    assert live._complete_local_body(response, capture) == ((data, None) if drain else None)


@pytest.mark.parametrize("fault", ["none", "truncated_cache", "read_error", "bypass"])
def test_overflow_requires_whole_cache_and_clean_reads(monkeypatch, fault):
    monkeypatch.setattr(live, "_JSON_CAPTURE_LIMIT", 8)
    data = b'{"session":{"deadline_remaining_s":59}}'
    raw = SimpleNamespace(length_remaining=len(data), _decoded_buffer=b"")
    response = SimpleNamespace(raw=raw, encoding="utf-8", _content_consumed=False)
    deliveries = []
    capture = live._BodyCapture(response, on_complete=lambda *args: deliveries.append(args))

    def stream():
        raw.length_remaining = 0
        raw._decoded_buffer = data[19:]
        yield data[:19]
        if fault == "read_error":
            raise OSError(CANARY)
        raw._decoded_buffer = b""
        yield data[19:]

    chunks = capture.access("stream" if fault == "bypass" else "iter_content", stream, (), {})
    assert next(chunks) == data[:19]
    assert not deliveries and not capture.complete and capture.capture_overflow
    if fault == "read_error":
        with pytest.raises(OSError):
            next(chunks)
        assert capture.read_error and not deliveries
    else:
        assert next(chunks) == data[19:]
        assert deliveries == [(response, None, True)] and capture.complete
        assert list(chunks) == [] and len(deliveries) == 1
    assert capture.total_bytes == (19 if fault == "read_error" else len(data))
    response._content_consumed = True
    response._content = data[:capture.total_bytes] if fault != "truncated_cache" else data[1:]
    expected = (data, "utf-8") if fault in ("none", "bypass") else None
    assert live._complete_local_body(response, capture) == expected
    capture.clear()
    assert not capture.captured and not capture._scan_tail and capture.response is None


def _prepend_json_object(monkeypatch, sdk_http, operation, padding):
    """Present two JSON objects in one fixed-length HTTP body."""
    import requests

    prefix = b"{}" + b" " * padding
    send = requests.adapters.HTTPAdapter.send

    def reply(sender, request, **kwargs):
        response = send(sender, request, **kwargs)
        if sdk_http.calls[-1] != operation:
            return response
        return _fixed_json_response(sender, request, prefix + response._content)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    return prefix


@pytest.mark.parametrize("inferred", [False, True], ids=["handle", "by-id"])
@pytest.mark.parametrize("accessor", ["read", "read1", "stream", "replay"])
@pytest.mark.parametrize("coding", [None, "gzip", "deflate"])
def test_large_stop_cache_survives_empty_reads_and_replay(
        case, sdk_http, sdk_timer, monkeypatch, inferred, accessor, coding):
    from causalchamber.lab import api

    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=14. if inferred else 58.5)
    _mock_unused(fake, sdk_http, 14)
    data = json.dumps({"session": sdk_http.stopping}).encode() + b" " * (1 << 20)
    wire = _framed_json(data, "fixed", coding, "complete")
    _serve_framed_json(monkeypatch, sdk_http, "stop", wire)
    size, reads = len(wire.partition(b"\r\n\r\n")[2]), []

    def stop(sid, **kwargs):
        response = api.requests.request("POST", f"https://offline.invalid/sessions/{sid}/stop", stream=True)
        if accessor == "replay":
            assert response.content == data and response.raw.tell() == size
            assert b"".join(response.iter_content(16384)) == data
        elif accessor == "stream":
            assert list(response.raw.stream(0)) == []
        else:
            assert getattr(response.raw, accessor)(0) == b""
        assert response.raw.tell() == (size if accessor == "replay" else 0)
        result = response.json()["session"]
        reads.append(response.raw.tell())
        return result

    fake._lab.stop_session = stop
    public, record = checked_sdk(case)
    assert sdk_http.calls.count("stop") == 1 and reads == [size]
    assert record["stop_response"] == record["http_stop_response"] == sdk_http.stopping
    assert public["reconciled"] and public["passed"] is (not inferred)


@pytest.mark.parametrize("inferred", [False, True], ids=["handle", "by-id"])
@pytest.mark.parametrize("accessor", ["content", "json"])
@pytest.mark.parametrize("padding", [0, 1 << 20])
def test_stop_rejects_cached_suffix(case, sdk_http, sdk_timer, monkeypatch, inferred, accessor, padding):
    from causalchamber.lab import api

    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=14. if inferred else 58.5)
    _mock_unused(fake, sdk_http, 14)
    prefix = _prepend_json_object(monkeypatch, sdk_http, "stop", padding)
    suffix = json.dumps({"session": sdk_http.stopping}).encode()
    consumed = []

    def stop(sid, **kwargs):
        response = api.requests.request("POST", f"https://offline.invalid/sessions/{sid}/stop", stream=True)
        assert response.raw.read(len(prefix)) == prefix
        if accessor == "json":
            with pytest.raises(ValueError):
                response.json()
        assert response.content == suffix
        consumed.append(response.raw.tell())
        return json.loads(response.content)["session"]

    fake._lab.stop_session = stop
    public, record = checked_sdk(case)
    assert consumed == [len(prefix) + len(suffix)] and sdk_http.calls.count("stop") == 1
    assert record["stop_response"] == record["http_stop_response"] == {"session_id": None}
    assert not live._billing(record)["matched"] and not public["reconciled"] and not public["passed"]
    forged = dict(record, stop_response=sdk_http.stopping, http_stop_response=sdk_http.stopping)
    with pytest.raises(ValueError, match="reconciliation"):
        _replay_rehashed_trace(case, forged)


@pytest.mark.parametrize("padding", [0, 1 << 20])
@pytest.mark.parametrize("interrupted", [False, True])
def test_opening_rejects_cached_suffix(case, sdk_http, sdk_timer, monkeypatch, padding, interrupted):
    from causalchamber.lab import api

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    prefix = _prepend_json_object(monkeypatch, sdk_http, "open", padding)
    suffix = json.dumps({"session": sdk_http.opening}).encode()
    request, consumed = fake._lab._API.make_request, []

    def receive(method, path, *args, **kwargs):
        if path != "sessions":
            return request(method, path, *args, **kwargs)
        booking = dict(chamber_id=live.CHAMBER_ID, chamber_config=live.CONFIG, duration_seconds=90)
        response = api.requests.request(method, "https://offline.invalid/sessions", json=booking, stream=True)
        assert response.raw.read(len(prefix)) == prefix and response.content == suffix
        consumed.append(response.raw.tell())
        if interrupted:
            _fire_sdk_alarm()
        return response

    def opening(*args, **kwargs):
        fake._lab._API.make_request("POST", "sessions")
        return SimpleNamespace(**DEVICE, session_id=SID, new_batch=FakeBatch,
                               expires_on=sdk_http.opening["expires_on"],
                               stop=lambda: fake._lab.stop_session(SID, verbose=False))

    with monkeypatch.context() as patch:
        patch.setattr(fake._lab._API, "make_request", receive)
        patch.setattr(fake._lab, "new_session", opening)
        public, record = checked_sdk(case)
    assert consumed == [len(prefix) + len(suffix)]
    assert record["opening_identity"] == {"session_id": None} and record["opening_timing"] == {}
    assert sdk_http.calls == (["open"] if interrupted else ["open", "stop"])
    assert (record["t_open"] is None) is interrupted
    assert not live._billing(record)["matched"] and not public["reconciled"] and not public["passed"]


@pytest.mark.parametrize("inferred", [False, True], ids=["handle", "by-id"])
@pytest.mark.parametrize("framing", ["close-delimited", "chunked"])
@pytest.mark.parametrize("accessor", ["read", "read1"])
def test_bounded_read_loop_accepts_short_complete_stop(
        case, sdk_http, sdk_timer, monkeypatch, inferred, framing, accessor):
    from causalchamber.lab import api
    from http.client import HTTPResponse
    from io import BytesIO
    import requests
    import urllib3

    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=14. if inferred else 58.5)
    _mock_unused(fake, sdk_http, 14)
    good = json.dumps({"session": sdk_http.stopping}).encode()
    if framing == "chunked":
        wire = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
                + (b"%x\r\n" % len(good)) + good + b"\r\n0\r\nX-Done: 1\r\n\r\n")
    else:
        wire = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n" + good
    send = requests.adapters.HTTPAdapter.send

    def reply(sender, request, **kwargs):
        response = send(sender, request, **kwargs)
        if sdk_http.calls[-1] != "stop":
            return response
        parser = HTTPResponse(SimpleNamespace(makefile=lambda _: BytesIO(wire)), method="POST")
        parser.begin()
        raw = urllib3.response.HTTPResponse(body=parser, original_response=parser, status=200,
                                            preload_content=False, headers=dict(parser.getheaders()))
        return sender.build_response(request, raw)

    def stop(sid, **kwargs):
        with api.requests.request("POST", f"https://offline.invalid/sessions/{sid}/stop", stream=True) as r:
            body = b"".join(iter(lambda: getattr(r.raw, accessor)(1024), b""))
            assert body == good and r.raw.closed and live._watchdog_active()
            return json.loads(body)["session"]

    fake._lab.stop_session = stop
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    public, record = checked_sdk(case)
    assert record["stop_response"] == record["http_stop_response"] == sdk_http.stopping
    assert live._billing(record)["matched"] and public["reconciled"]
    assert public["passed"] is (not inferred)


@pytest.mark.parametrize("framing", ["close-delimited", "chunked"])
@pytest.mark.parametrize("accessor", ["read", "read1", "stream"])
@pytest.mark.parametrize("drain", [False, True])
def test_parser_closed_compressed_stream_waits_for_decoder_drain(framing, accessor, drain):
    import gzip
    from http.client import HTTPResponse
    from io import BytesIO
    import urllib3

    prefix = b'{"session":{"deadline_remaining_s":59}}'.ljust(128)
    data = prefix + b" " * 8000
    compressed = gzip.compress(data)
    assert len(compressed) < len(prefix)
    if framing == "chunked":
        wire = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                + (b"%x\r\n" % len(compressed)) + compressed + b"\r\n0\r\n\r\n")
    else:
        wire = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\n"
                b"Connection: close\r\n\r\n" + compressed)
    parser = HTTPResponse(SimpleNamespace(makefile=lambda _: BytesIO(wire)), method="POST")
    parser.begin()
    raw = urllib3.response.HTTPResponse(body=parser, original_response=parser, status=200,
                                        preload_content=False, headers=dict(parser.getheaders()))
    response = SimpleNamespace(raw=raw, encoding=None)
    deliveries = []
    with live._sdk_http(send_budget=lambda: 1.) as chunk_complete, live._watchdog_scope():
        capture = live._BodyCapture(response, chunk_complete=chunk_complete,
                                    on_complete=lambda *args: deliveries.append(args))
        if accessor == "stream":
            chunks = capture.access("stream", raw.stream, (len(prefix),), {"decode_content": True})
            assert next(chunks) == prefix and not deliveries and not capture.complete
            if drain:
                assert prefix + b"".join(chunks) == data
                assert deliveries == [(response, (data, None), True)]
        else:
            first = capture.access(accessor, getattr(raw, accessor), (len(prefix),), {"decode_content": True})
            assert first == prefix and not deliveries and not capture.complete
            if drain:
                rest = b"".join(iter(lambda: capture.access(
                    accessor, getattr(raw, accessor), (4096,), {"decode_content": True}), b""))
                assert first + rest == data
                assert deliveries == [(response, (data, None), True)]
        raw.close()
        assert live._complete_local_body(response, capture) == ((data, None) if drain else None)
    assert not chunk_complete


@pytest.mark.parametrize("accessor", ["iter", "stream", "read"])
def test_close_delimited_opening_receipt_precedes_iterator_teardown(case, sdk_http, sdk_timer, monkeypatch, accessor):
    from causalchamber.lab import api
    from http.client import HTTPResponse
    from io import BytesIO
    import requests
    import urllib3

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=62.)
    fake.boot -= .5
    _mock_unused(fake, sdk_http, 10)
    sdk_http.opening["deadline_remaining_s"] = 55.5
    send = requests.adapters.HTTPAdapter.send

    def reply(sender, request, **kwargs):
        response = send(sender, request, **kwargs)
        if sdk_http.calls != ["open"]:
            return response
        wire = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n" + response.content
        parser = HTTPResponse(SimpleNamespace(makefile=lambda _: BytesIO(wire)), method="POST")
        parser.begin()
        raw = urllib3.response.HTTPResponse(body=parser, original_response=parser, status=200,
                                            preload_content=False, headers=dict(parser.getheaders()))
        return sender.build_response(request, raw)

    make_request = fake._lab._API.make_request

    def request(method, path, *args, **kwargs):
        if (method, path) != ("POST", "sessions"):
            return make_request(method, path, *args, **kwargs)
        response = api.requests.request(method, "https://offline.invalid/sessions", stream=True, json=args[0])
        assert fake.now == 124.75
        size = 1024
        if accessor == "read":
            data = response.raw.read(size)
        else:
            chunks = response.iter_content(size) if accessor == "iter" else response.raw.stream(size)
            data = next(chunks)
        assert response.raw.closed and live._watchdog_active()
        assert json.loads(data)["session"] == sdk_http.opening
        fake.now += .5
        if accessor != "read":
            assert list(chunks) == []
        return response

    with monkeypatch.context() as patch:
        patch.setattr(requests.adapters.HTTPAdapter, "send", reply)
        patch.setattr(fake._lab._API, "make_request", request)
        public, record = checked_sdk(case)
    assert (record["t_opening_received"], record["t_open"]) == (124.75, 125.25)
    assert "batch" not in sdk_http.calls and sdk_http.calls.count("stop") == 1
    assert not public["passed"]
    with pytest.raises(ValueError):
        _replay_rehashed_trace(case, dict(record, t_opening_received=record["t_open"]))


def _parsed_http_response(source):
    from http.client import HTTPResponse
    import urllib3

    parser = HTTPResponse(SimpleNamespace(makefile=lambda _: source), method="POST")
    parser.begin()
    return urllib3.response.HTTPResponse(body=parser, original_response=parser, status=200,
                                         preload_content=False, decode_content=False, headers=dict(parser.getheaders()))


@pytest.mark.parametrize("line", [b"0", b"0\n", b"0;ext", b"0;ext=ok\r\n", b"00 \t;ext=ok\r\n"])
def test_direct_chunk_length_requires_crlf(line):
    from io import BytesIO
    import urllib3

    source = BytesIO(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + line)
    with _parsed_http_response(source) as raw:
        with live._sdk_http(send_budget=lambda: 1.) as completed, live._watchdog_scope():
            if line.endswith(b"\r\n"):
                raw._update_chunk_length()
                assert raw.chunk_left == 0
            else:
                with pytest.raises(urllib3.exceptions.ProtocolError, match="Response ended prematurely"):
                    raw._update_chunk_length()
                assert source.closed
            assert not completed  # Even a complete zero line still needs a trailer terminator.


@pytest.mark.parametrize("delimiter", [b"\r\n", b"\n", b"  "])
def test_chunked_readinto_consumes_each_delimiter_once(delimiter):
    from http.client import HTTPResponse, IncompleteRead
    from io import BytesIO

    reads = []

    class Source(BytesIO):
        def read(self, size):
            data = super().read(size)
            reads.append(data)
            return data

    source = Source(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                    b"1 \t;ext=ok\r\n{\r\n1\r\n}" + delimiter + b"00\r\n\r\n")
    with live._sdk_http(send_budget=lambda: 1.) as completed, live._watchdog_scope():
        with HTTPResponse(SimpleNamespace(makefile=lambda _: source)) as parser:
            parser.begin()
            target = bytearray(3)
            if delimiter == b"\r\n":
                assert parser.readinto(target) == 2 and target[:2] == b"{}" and id(parser) in completed
            else:
                with pytest.raises(IncompleteRead):
                    parser.readinto(target)
                assert not completed
            assert reads == [b"\r\n", (delimiter + b"0")[:2]] and source.closed


@pytest.mark.parametrize("size", [b"+0", b"-0", b"0x0", b"0_0", b" 0", b"0\v", b"", b"\xff"])
def test_direct_chunk_length_rejects_non_hex_before_urllib3(monkeypatch, size):
    from io import BytesIO
    import urllib3

    def permissive_length(raw):
        # Stand in for older urllib3, even on installations with strict parsing.
        line = raw._fp.fp.readline()
        raw.chunk_left = int(line.partition(b";")[0], 16)

    monkeypatch.setattr(urllib3.response.HTTPResponse, "_update_chunk_length", permissive_length)
    source = BytesIO(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + size + b";ext=ok\r\n\r\n")
    with _parsed_http_response(source) as raw:
        with live._sdk_http(send_budget=lambda: 1.) as completed, live._watchdog_scope():
            with pytest.raises(urllib3.exceptions.ProtocolError, match="Invalid chunk length"):
                raw._update_chunk_length()
            assert source.closed and raw.chunk_left is None and not completed


def _framed_json(body, framing, coding, ending):
    """An HTTP reply whose decoded prefix always contains the entire expected object."""
    from io import BytesIO
    import zlib

    header = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
    data = body
    if coding:
        header += b"Content-Encoding: " + coding.encode() + b"\r\n"
        bits = {"gzip": 31, "deflate": 15}[coding]
        encoder = zlib.compressobj(wbits=bits)
        data = encoder.compress(body)
        if ending == "sync":
            data += encoder.flush(zlib.Z_SYNC_FLUSH)
            rest = encoder.compress(b"NOT-JSON") + encoder.flush()
            assert zlib.decompress(data + rest, bits) == body + b"NOT-JSON"
        else:
            data += encoder.flush()
            if ending == "short":
                data = data[:-1]
        decoder = zlib.decompressobj(bits)
        assert decoder.decompress(data) == body and decoder.eof is (ending == "complete")
    if framing == "fixed":
        header += b"Content-Length: %d\r\n" % len(data)
    elif framing == "chunked":
        header += b"Transfer-Encoding: chunked\r\n"
        # Two chunks exercise both an ordinary boundary and the final data
        # delimiter. A blind two-byte discard of LF + 0 leaves a valid zero.
        first, rest = data[:2], data[2:]
        data = b"2;ext=ok\r\n" + first + b"\r\n%x\r\n" % len(rest) + rest
        data += {"delimiter-lf": b"\n", "delimiter-wrong": b"  "}.get(ending, b"\r\n")
        data += {"size-cut": b"0", "size-sign": b"+0", "size-prefix": b"0x0", "size-space": b" 0"}.get(ending, b"00")
        if ending == "size-cut":
            # The first digit of "08" is not a terminal chunk.
            full = header + b"\r\n" + data + b"8\r\nNOT-JSON\r\n0\r\n\r\n"
            with _parsed_http_response(BytesIO(full)) as reference:
                assert reference.read() == body + b"NOT-JSON"
        elif ending == "trailer-cut":
            data += b"\r\n"
        elif ending == "trailer-lf":
            data += b"\r\nDone: yes\n\r\n"
        else:
            data += b"\r\nDone: yes\r\n\r\n"
    return header + b"\r\n" + data


@pytest.mark.parametrize("route", ["open", "account", "handle", "id", "batch"])
@pytest.mark.parametrize("coding,mode,padding", [
    (None, mode, padding) for mode in ("control", "suffix", "raw-prefix") for padding in (0, 1 << 20)
] + [
    (coding, mode, 0) for coding in ("gzip", "deflate")
    for mode in ("observed", "observed-suffix", "control", "suffix", "raw-prefix")
] + [("chunked", mode, 0) for mode in ("fresh", "raw-prefix")])
def test_http_handoff_requires_byte_zero(case, sdk_http, sdk_timer, monkeypatch, route, coding, mode, padding):
    from causalchamber.lab import api
    from io import BytesIO
    import requests

    inferred = route == "id"
    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=14. if inferred else 58.5)
    _mock_unused(fake, sdk_http, 14)
    operation = "stop" if route in ("handle", "id") else route
    if route == "account":
        url = "https://offline.invalid/account"
        snapshot = fake.account_snapshot
        fake._lab.get_account = lambda: api.requests.request("GET", url).json()["account"]
        fake.account_snapshot = lambda: ADAPTER_CLASS.account_snapshot(fake) if "stop" in sdk_http.calls else snapshot()
        envelope = dict(account=dict(wallet=dict(credits=408), sessions=[], experiments=[]))
    else:
        envelope = dict(session=sdk_http.opening if route == "open" else sdk_http.stopping)
    valid = mode in ("observed", "fresh") or (mode == "control" and coding is None)
    prefix = b"{}" if mode in ("raw-prefix", "suffix", "observed-suffix") else b""
    if route == "batch":
        suffix = f"--B1\r\nContent-Type: text/csv\r\n\r\n{sdk_http.parts[0]}\r\n--B1--\r\n".encode() + b" " * padding
        if prefix and coding != "chunked":
            prefix = b"--B1\r\nContent-Type: text/csv\r\n\r\nx\n1\n\r\n"
    else:
        suffix = b" " * padding + json.dumps(envelope).encode()
    chunked = coding == "chunked"
    wire = _framed_json(prefix + suffix, "chunked" if chunked else "fixed", None if chunked else coding, "complete")
    if route == "batch":
        wire = wire.replace(b"application/json", sdk_http.content_type.encode(), 1)
    raw = _parsed_http_response(BytesIO(wire))

    def preload():
        if prefix:
            assert raw.read(len(prefix), decode_content=True) == prefix
        cached = requests.Response()
        cached.status_code, cached.encoding, cached.raw = 200, "utf-8", raw
        cached.headers.update(raw.headers)
        assert cached.content == suffix and raw.length_remaining == 0
        return cached

    partial = None
    if mode == "raw-prefix":
        if chunked:
            partial = raw.read_chunked()
            assert next(partial) == prefix and raw.tell() == 0
        else:
            assert raw.read(len(prefix), decode_content=True) == prefix
    elif mode in ("control", "suffix"):
        external = preload()
    send = requests.adapters.HTTPAdapter.send

    def reply(sender, request, **kwargs):
        if request.method == "GET":
            assert route == "account" and request.url == url
            sdk_http.calls.append("account")
        else:
            response = send(sender, request, **kwargs)
            if sdk_http.calls[-1] != operation:
                return response
        if mode in ("raw-prefix", "fresh"):
            if coding is None:
                assert raw.tell() == len(prefix) and raw.length_remaining == len(suffix)
            return sender.build_response(request, raw)
        cached = preload() if mode.startswith("observed") else external
        cached.request, cached.url = request, request.url
        return cached

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    try:
        public, record = checked_sdk(case)
    finally:
        if partial is not None:
            partial.close()
    assert sdk_http.calls.count(operation) == 1
    assert raw.tell() == (0 if chunked else int(raw.headers["Content-Length"]))
    assert not getattr(live._watchdog, "raw_ledgers", None)
    if route == "open":
        assert ("batch" in sdk_http.calls) is valid
    elif route == "account":
        assert record["wallet_after"] == (408 if valid else None)
    elif route == "batch":
        assert record["schema"]["envelope_complete"] is valid
    else:
        assert record["http_stop_response"] == (sdk_http.stopping if valid else {"session_id": None})
    assert live._billing(record)["matched"] is public["reconciled"] is (valid or route == "batch")
    assert public["passed"] is (valid and not inferred)


@pytest.mark.parametrize("raw_fields,combined,chunked,invalid", [
    ([], None, False, False), ([], "chunked", True, False), (["ChUnKeD"], None, True, False),
    (["chunked"], " CHUNKED\t", True, False), (["chunked"], "chunked", False, True),
    (["gzip"], None, False, True), ([], "identity", False, True), ([""], "", False, True),
    (["chunked"], "gzip, chunked", True, True), (["chunked, chunked"], None, True, True),
    (["deflate", "chunked"], "chunked", True, True), (["chunked", "chunked"], "chunked", True, True),
    (["chunked"], ",chunked", True, True), (["chunked, "], "chunked", True, True),
])
def test_transfer_layers_must_agree_with_parser(raw_fields, combined, chunked, invalid):
    import urllib3

    fields = urllib3.HTTPHeaderDict()
    for value in raw_fields:
        fields.add("Transfer-Encoding", value)
    headers = {} if combined is None else {"transfer-encoding": combined}
    raw = SimpleNamespace(headers=fields, chunked=chunked, chunk_left=None)
    response = SimpleNamespace(headers=headers, raw=raw, _content=b"{}", _content_consumed=True)
    assert live._invalid_transfer_encoding(response, raw) is invalid
    assert live._invalid_stream_origin(response) is invalid
    capture = live._BodyCapture(response, stream_eof=True)
    assert capture.unfinished() is invalid
    # A preloaded chunked cache lacks the parser's terminal trailer witness.
    assert (live._complete_local_body(response, None) is None) is (invalid or chunked)
    if not invalid and chunked:
        fields["Content-Length"] = "2"
        assert live._invalid_transfer_encoding(response, raw) and capture.unfinished()


def test_csv_lazy_transfer_header_checked_before_accepting_cache():
    class Body:
        @property
        def headers(self):
            assert response._content_consumed
            return {"Transfer-Encoding": "gzip"}

    response = SimpleNamespace(raw=Body(), _content_consumed=False)
    assert not live._invalid_stream_origin(response, cache_only=True)
    capture = live._BodyCapture(response, cache_only=True)
    capture.append(b"csv")
    response._content, response._content_consumed = b"csv", True
    capture.finish()
    assert capture.unfinished() and not capture.complete
    assert live._complete_local_body(response, capture) is None


@pytest.mark.parametrize("state", [
    {"_uncached_read_occurred": True}, {"_has_decoded_content": True}, {"_decoder": object()},
    {"chunk_left": 0}, {"chunk_left": 1}, {"_fp": SimpleNamespace(chunk_left=0)},
])
def test_zero_wire_count_does_not_prove_fresh_chunked_stream(state):
    raw = SimpleNamespace(chunked=True, tell=lambda: 0, **state)
    assert live._invalid_stream_origin(SimpleNamespace(raw=raw))


@pytest.mark.parametrize("mode", ["mixed", "suffix", "tamper", "caught", "advanced"])
def test_encoded_cache_binds_first_guarded_read_through_last_byte(mode):
    from io import BytesIO

    body = b'{"session":{"session_id":"SID"}}'
    with _parsed_http_response(BytesIO(_framed_json(body, "fixed", "gzip", "complete"))) as raw:
        if mode == "advanced":
            assert raw.read(2, decode_content=True) == body[:2]
        with live._sdk_http(send_budget=lambda: 1.), live._watchdog_scope():
            prefix = raw.read1(2, decode_content=True) if mode != "advanced" else b""
            rest = b"".join(raw.stream(3, decode_content=True))
            assert rest == body[2:]
            if mode == "caught":
                with pytest.raises(RuntimeError):
                    raw.read(decode_content=False)
            cached = prefix + rest
            if mode == "suffix":
                cached = rest
            if mode == "tamper":
                cached = cached.replace(b"SID", b"BAD")
            response = SimpleNamespace(raw=raw, _content_consumed=True, _content=cached)
            local = live._complete_local_body(response, None, allow_unobserved_encoded=False)
            assert local == ((body, None) if mode == "mixed" else None)
        assert live._complete_local_body(response, None, allow_unobserved_encoded=False) is None


@pytest.mark.parametrize("coding", [None, "gzip"])
def test_close_delimited_cache_needs_stream_end(coding):
    from io import BytesIO

    wire = _framed_json(b"{}", "close", coding, "complete")
    with _parsed_http_response(BytesIO(wire)) as raw:
        with live._sdk_http(send_budget=lambda: 1.), live._watchdog_scope():
            data = raw.read1(len(wire), decode_content=True)
            assert data == b"{}" and not live._decoder_incomplete(raw)
            response = SimpleNamespace(raw=raw, _content_consumed=True, _content=data)
            assert live._complete_local_body(response, None, allow_unobserved_encoded=False) is None
            assert raw.read(decode_content=True) == b""
            assert live._complete_local_body(response, None, allow_unobserved_encoded=False) == (data, None)

    # A local close after a valid prefix also leaves matching byte counts.
    with _parsed_http_response(BytesIO(wire + b"extra")) as raw:
        with live._sdk_http(send_budget=lambda: 1.), live._watchdog_scope():
            data = raw.read1(len(wire.split(b"\r\n\r\n", 1)[1]), decode_content=True)
            assert data == b"{}"
            raw.close()
            response = SimpleNamespace(raw=raw, _content_consumed=True, _content=data)
            assert live._complete_local_body(response, None, allow_unobserved_encoded=False) is None
        assert live._complete_local_body(response, None, allow_unobserved_encoded=False) is None


@pytest.mark.parametrize("length,expected", [
    ("2", 2), ("02, 2", 2), ("", -1), ("+2", -1), ("２", -1), ("2,3", -1), ("2.0", -1), ("3", -1),
])
def test_preloaded_identity_reconciles_both_length_headers(length, expected):
    raw = SimpleNamespace(headers={"Content-Length": "2"}, length_remaining=0)
    response = SimpleNamespace(raw=raw, headers={"content-length": length}, _content=b"{}", _content_consumed=True)
    assert live._declared_content_length(response, raw) == expected
    assert live._complete_local_body(response, None) == ((b"{}", None) if expected == 2 else None)


@pytest.mark.parametrize("evidence", ["counter", "remaining", "decoded"])
def test_unbuffered_stop_rejects_prior_consumption_without_tell(evidence):
    def tell():
        raise NotImplementedError

    raw = SimpleNamespace(tell=tell, headers={"Content-Length": "4"}, length_remaining=4)
    if evidence == "counter":
        raw._fp_bytes_read = 2
    elif evidence == "remaining":
        raw.length_remaining = 2
    else:
        raw._decoded_buffer = b"{}"
    response = SimpleNamespace(raw=raw)
    reply = live._StopEvidence().observe(response)
    assert reply.origin_invalid and reply.read_started
    raw.length_remaining, raw._decoded_buffer = 0, b""
    reply.append(b"{}")
    reply.finish()
    assert not reply.complete and live._complete_local_body(response, reply) is None


@pytest.mark.parametrize("coding", [None, "gzip"])
def test_preloaded_cache_checks_wire_counts_independently(coding):
    from io import BytesIO

    data = b"{}"
    with _parsed_http_response(BytesIO(_framed_json(data, "fixed", coding, "complete"))) as raw:
        response = SimpleNamespace(raw=raw, _content=raw.read(decode_content=True), _content_consumed=True)
        assert live._complete_local_body(response, None) == (data, None)
        raw.headers["Content-Length"] = str(raw.tell() + 1)
        assert live._complete_local_body(response, None) is None
        if coding is None:
            del raw.headers["Content-Length"]
            response._content = data[1:]
            assert live._complete_local_body(response, None) is None


def _serve_framed_json(monkeypatch, sdk_http, operation, wire, *, preloaded_body=None):
    from io import BytesIO
    import requests

    send = requests.adapters.HTTPAdapter.send
    if preloaded_body is not None:
        # The SDK guards never observed these reads, only the resulting Requests cache.
        cached = requests.Response()
        cached.status_code, cached.encoding = 200, "utf-8"
        cached.raw = _parsed_http_response(BytesIO(wire))
        cached.headers.update(cached.raw.headers)
        assert cached.content == preloaded_body

    def reply(sender, request, **kwargs):
        response = send(sender, request, **kwargs)
        if sdk_http.calls[-1] == operation:
            if preloaded_body is not None:
                cached.request, cached.url = request, request.url
                return cached
            return sender.build_response(request, _parsed_http_response(BytesIO(wire)))
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)


_CHUNK_ENDINGS = ("size-cut", "trailer-cut", "trailer-lf", "delimiter-lf", "delimiter-wrong",
                  "size-sign", "size-prefix", "size-space", "complete")
_CHUNK_ACCESSORS = ("eager", "read", "read1", "iter", "read_chunked")
_ENCODED_ENDINGS = [(coding, ending) for coding in ("gzip", "deflate") for ending in ("short", "sync", "complete")]


def _read_framed_body(response, accessor):
    if accessor == "read":
        return response.raw.read()
    if accessor == "read1":
        return b"".join(iter(lambda: response.raw.read1(7), b""))
    if accessor == "iter":
        return b"".join(response.iter_content(7))
    assert accessor == "read_chunked"
    return b"".join(response.raw.read_chunked(7))


@pytest.mark.parametrize("coding,ending,preloaded,accessor,padding", [
    (None, ending, False, accessor, padding) for ending in _CHUNK_ENDINGS for accessor in _CHUNK_ACCESSORS
    for padding in ((0, 1 << 20) if accessor == "eager" else (0,))
] + [(None, "trailer-cut", True, "eager", padding) for padding in (0, 1 << 20)] + [
    (coding, ending, preloaded, "eager", padding) for coding, ending in _ENCODED_ENDINGS
    for preloaded in (False, True) for padding in (0, 1 << 20)
])
def test_opening_requires_framing_and_decoder_end(
        case, sdk_http, sdk_timer, monkeypatch, padding, coding, ending, preloaded, accessor):
    from causalchamber.lab import api

    fake = _mock_release_window(case, sdk_http, inferred=False, lifetime=58.5)
    _mock_unused(fake, sdk_http, 14)
    body = b" " * padding + json.dumps({"session": sdk_http.opening}).encode()
    wire = _framed_json(body, "fixed" if coding else "chunked", coding, ending)
    _serve_framed_json(monkeypatch, sdk_http, "open", wire, preloaded_body=body if preloaded else None)
    make_request = fake._lab._API.make_request

    def receive(method, path, *args, **kwargs):
        if path != "sessions":
            return make_request(method, path, *args, **kwargs)
        response = api.requests.request(method, "https://offline.invalid/sessions", stream=True, json=args[0])
        assert _read_framed_body(response, accessor) == body
        return response

    with monkeypatch.context() as patch:
        if accessor != "eager":
            patch.setattr(fake._lab._API, "make_request", receive)
        public, record = checked_sdk(case)
    # These preloaded encodings were drained before the guarded call.
    complete = ending == "complete" and not preloaded
    assert live._billing(record)["matched"] is public["reconciled"] is public["passed"] is complete
    if complete:
        assert sdk_http.calls == ["open", "batch", "stop"]
    else:
        assert record["opening_identity"] == {"session_id": None}
        # A decoder or cache can return JSON and the SDK can still construct a handle.
        assert sdk_http.calls == (["open", "stop"] if coding or preloaded else ["open"])


@pytest.mark.parametrize("inferred", [False, True], ids=["handle", "by-id"])
@pytest.mark.parametrize("framing,coding,ending,accessor", [
    ("chunked", None, ending, accessor)
    for ending in _CHUNK_ENDINGS for accessor in _CHUNK_ACCESSORS
] + [
    (framing, coding, ending, "eager")
    for framing in ("fixed", "close", "chunked") for coding, ending in _ENCODED_ENDINGS
])
def test_stop_requires_framing_and_decoder_end(
        case, sdk_http, sdk_timer, monkeypatch, inferred, framing, coding, ending, accessor):
    from causalchamber.lab import api

    fake = _mock_release_window(case, sdk_http, inferred=inferred, lifetime=14. if inferred else 58.5)
    _mock_unused(fake, sdk_http, 14)
    body = json.dumps({"session": sdk_http.stopping}).encode()
    _serve_framed_json(monkeypatch, sdk_http, "stop", _framed_json(body, framing, coding, ending))

    def stop(sid, **kwargs):
        url = f"https://offline.invalid/sessions/{sid}/stop"
        with api.requests.request("POST", url, stream=accessor != "eager") as response:
            if accessor == "eager":
                return response.json()["session"]
            data = _read_framed_body(response, accessor)
            assert data == body
            return json.loads(data)["session"]

    fake._lab.stop_session = stop
    public, record = checked_sdk(case)
    complete = ending == "complete"
    assert sdk_http.calls == (["open", "stop"] if inferred else ["open", "batch", "stop"])
    assert record["http_stop_response"] == (sdk_http.stopping if complete else {"session_id": None})
    assert live._billing(record)["matched"] is public["reconciled"] is complete
    assert public["passed"] is (complete and not inferred)


@pytest.mark.parametrize("case_name,complete", [
    ("members", True), ("member-cut", False), ("garbage", False), ("deflate-tail", False),
    ("chain", True), ("inner-cut", False), ("outer-cut", False), ("empty-chain", False),
    ("partial", False), ("missing-layer", False), ("wrong-layer", False),
    ("unknown", False), ("skipped", False), ("unknown-decoder", False),
])
def test_preloaded_body_requires_every_decoder_end(case_name, complete):
    import gzip
    from io import BytesIO
    import urllib3
    import zlib

    body = b'{"session":{}}'
    header, data = "gzip", gzip.compress(body)
    if case_name in ("members", "member-cut"):
        data = gzip.compress(body[:5]) + gzip.compress(body[5:])
        if case_name == "member-cut":
            data = data[:-1]
    elif case_name == "garbage":
        data += b"NOT-GZIP"
    elif case_name == "deflate-tail":
        header, data = "deflate", zlib.compress(body) + b"NOT-DEFLATE"
    elif case_name in ("chain", "inner-cut", "outer-cut", "empty-chain"):
        header = "GZip, Deflate"
        data = zlib.compress(data[:-1] if case_name == "inner-cut" else data)
        if case_name == "outer-cut":
            data = data[:-1]
    elif case_name in ("unknown", "skipped"):
        header, data = ("unknown" if case_name == "unknown" else "gzip"), body
    headers = {"Content-Encoding": header, "Content-Length": str(len(data))}
    with urllib3.response.HTTPResponse(body=BytesIO(data), headers=headers, preload_content=False) as raw:
        decoded = raw.read(decode_content=case_name != "skipped")
        assert decoded == body and raw.length_remaining == 0
        # Simulate a preloading reader that skipped a coding or used the wrong decoder.
        if case_name in ("partial", "missing-layer", "wrong-layer"):
            raw.headers["Content-Encoding"] = {
                "partial": "gzip, unknown", "missing-layer": "gzip, deflate", "wrong-layer": "deflate",
            }[case_name]
        if case_name == "empty-chain":
            raw._decoder._decoders = []
        if case_name == "unknown-decoder":
            raw._decoder = SimpleNamespace(has_unconsumed_tail=False)
        response = SimpleNamespace(raw=raw, _content=decoded, _content_consumed=True)
        assert live._complete_local_body(response, None) == ((body, None) if complete else None)


@pytest.mark.parametrize("interim,step", [
    (interim, step) for interim in (False, True) for step in range(5 + 2 * int(interim))
])
def test_getresponse_stops_at_caught_status_or_header_alarm(interim, step):
    from http.client import HTTPResponse
    from io import BytesIO
    import urllib3

    lines = [b"HTTP/1.1 100 Continue\r\n", b"\r\n"] if interim else []
    lines += [b"HTTP/1.1 200 OK\r\n", b"Content-Type: application/json\r\n", b"Content-Length: 2\r\n", b"\r\n"]
    reads = []

    class Source(BytesIO):
        def readline(self, *args):
            data = super().readline(*args)
            reads.append((data, live._watchdog_fired()))
            if len(reads) == step:
                with pytest.raises(OSError):
                    signal.setitimer(signal.ITIMER_REAL, .005)
                    time.sleep(.1)
                assert live._watchdog_fired()
            return data

    source = Source(b"".join(lines) + b"{}")
    conn = urllib3.connection.HTTPConnection("offline.invalid")
    conn.sock = SimpleNamespace(settimeout=lambda *_: None, sendall=lambda *_: None,
                                makefile=lambda *_: source, close=lambda: None)
    begin = HTTPResponse.begin

    def receive():
        conn.request("GET", "/fixture", preload_content=False, decode_content=False)
        return conn.getresponse()

    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 2.
    try:
        if step:
            with pytest.raises(live._ProviderFailure) as error:
                adapter.call(receive)
            assert error.value.fields["error_class"] == "TimeoutError"
        else:
            with adapter.call(receive) as raw:
                # The original stream must be restored even while still open.
                assert raw._fp.fp is source and raw.read() == b"{}"
    finally:
        conn.close()
    assert reads == [(line, False) for line in lines[:step or None]]
    assert HTTPResponse.begin is begin and source.closed and "readline" not in vars(source)
    assert not live._watchdog_active() and not any(signal.getitimer(signal.ITIMER_REAL))


@pytest.mark.parametrize("opening", [False, True])
@pytest.mark.parametrize("step", range(5))
def test_connect_status_and_headers_stop_after_caught_alarm(opening, step):
    from http.client import HTTPResponse
    from io import BytesIO
    import urllib3

    lines = [b"HTTP/1.1 200 Connection Established\r\n", b"Proxy: one\r\n", b"Proxy: two\r\n", b"\r\n"]
    reads, events, parsers = [], [], []

    class Source(BytesIO):
        def readline(self, *args):
            line = super().readline(*args)
            reads.append((line, live._watchdog_fired()))
            if len(reads) == step:
                with pytest.raises(OSError):
                    _fire_sdk_alarm()
                assert live._watchdog_fired()
            return line

    class Parser(HTTPResponse):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            parsers.append(self)

    source = Source(b"".join(lines))
    conn = urllib3.connection.HTTPSConnection("proxy.invalid")
    conn.response_class = Parser
    conn.set_tunnel("offline.invalid", 443)
    conn.sock = SimpleNamespace(settimeout=lambda *_: None, sendall=lambda *_: None,
                                makefile=lambda *_: source, close=lambda: None)
    read_status = HTTPResponse._read_status
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 2.
    hooks = dict(on_opening=events.append if opening else None, on_pending=events.append)
    try:
        if step:
            with pytest.raises(live._ProviderFailure) as error:
                adapter.call(lambda: conn._tunnel(), **hooks)
            assert error.value.fields["error_class"] == "TimeoutError"
        else:
            adapter.call(lambda: conn._tunnel(), **hooks)
    finally:
        conn.close()
    parser, = parsers
    assert source.closed and parser.fp is None and HTTPResponse._read_status is read_status
    assert not events and reads == [(line, False) for line in lines[:step or None]]
    assert not live._watchdog_active() and not any(signal.getitimer(signal.ITIMER_REAL))


@pytest.mark.parametrize("accessor", ["eager", "read", "read1"])
@pytest.mark.parametrize("step", range(7))
def test_parser_stops_after_caught_alarm(monkeypatch, accessor, step):
    from causalchamber.lab import api
    from http.client import HTTPResponse
    from io import BytesIO
    import requests
    import urllib3

    reads = []

    class Source(BytesIO):
        active = False

        def after(self, data):
            if self.active:
                reads.append((data, live._watchdog_fired()))
                if len(reads) == step:
                    with pytest.raises(OSError):
                        signal.setitimer(signal.ITIMER_REAL, .005)
                        time.sleep(.1)
                    assert live._watchdog_fired()
            return data

        def read(self, *args):
            return self.after(super().read(*args))

        def read1(self, *args):
            return self.after(super().read1(*args))

        def readline(self, *args):
            return self.after(super().readline(*args))

    parts = [b"2\r\n", b"{}", b"\r\n", b"0\r\n", b"Done: 1\r\n", b"\r\n"]
    source = Source(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + b"".join(parts))
    raw = _parsed_http_response(source)
    parser = raw._fp
    source.active = True
    methods = [(HTTPResponse, "_get_chunk_left"), (HTTPResponse, "_read_next_chunk_size"),
               (HTTPResponse, "_read_and_discard_trailer"), (urllib3.response.HTTPResponse, "_handle_chunk"),
               (urllib3.response.HTTPResponse, "_update_chunk_length"), (urllib3.response.HTTPResponse, "read_chunked")]
    original = [getattr(cls, name) for cls, name in methods]

    def reply(sender, request, **kwargs):
        return sender.build_response(request, raw)

    def consume():
        with api.requests.request("POST", "https://offline.invalid/body", stream=accessor != "eager") as response:
            if accessor == "read":
                return response.raw.read()
            if accessor == "read1":
                return b"".join(iter(lambda: response.raw.read1(7), b""))
            return response.content

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("NETRC", os.devnull)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    adapter = object.__new__(ADAPTER_CLASS)
    adapter.deadline_ts = adapter.clock() + 2.
    if step:
        with pytest.raises(live._ProviderFailure) as error:
            adapter.call(consume)
        assert error.value.fields["error_class"] == "TimeoutError"
    else:
        assert adapter.call(consume) == b"{}"
    assert reads == [(data, False) for data in parts[:step or None]]
    assert [getattr(cls, name) for cls, name in methods] == original
    assert parser.fp is None and source.closed and "readline" not in vars(source)
    assert not live._watchdog_active() and not any(signal.getitimer(signal.ITIMER_REAL))


@pytest.mark.parametrize("parsed", [False, True])
def test_underlying_read_guard_restores_open_stream(parsed):
    from io import BufferedReader, BytesIO
    import urllib3

    header = b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n" if parsed else b""
    source = BufferedReader(BytesIO(header + b"abc"))
    raw = (_parsed_http_response(source) if parsed else
           urllib3.response.HTTPResponse(body=source, headers={"Content-Length": "3"}, preload_content=False))
    with raw:
        with live._sdk_http(send_budget=lambda: 1.), live._watchdog_scope() as alarm:
            assert raw.read(1) == b"a"
            guarded = raw._fp.fp if parsed else raw._fp
            assert not hasattr(guarded, "fp") and not hasattr(guarded, "isclosed")
            alarm[0] = True
            for method, arg in (("read", 1), ("read1", 1), ("readline", 1), ("readlines", 1),
                                ("readinto", bytearray(1)), ("readinto1", bytearray(1)), ("peek", 1)):
                with pytest.raises(live._WatchdogTimeout):
                    getattr(guarded, method)(arg)
        assert (raw._fp.fp if parsed else raw._fp) is source
        assert raw.read() == b"bc"


@pytest.mark.parametrize("mode", ["valid", "short", "sync", "multi-header"])
def test_raw_deflate_and_multi_header_coding_completion(mode):
    import gzip
    from io import BytesIO
    import urllib3
    import zlib

    body = b'{"session":{"session_id":"sid-1"}}'
    headers = urllib3.HTTPHeaderDict()
    if mode == "multi-header":
        headers.add("Content-Encoding", "x-gzip")
        headers.add("Content-Encoding", "deflate")
        wire = zlib.compress(gzip.compress(body))
    else:
        headers.add("Content-Encoding", "deflate")
        enc = zlib.compressobj(wbits=-15)
        wire = enc.compress(body) + (enc.flush(zlib.Z_SYNC_FLUSH) if mode == "sync" else enc.flush())
        if mode == "short":
            wire = wire[:-1]
    headers["Content-Length"] = str(len(wire))
    with urllib3.response.HTTPResponse(body=BytesIO(wire), headers=headers, preload_content=False) as raw:
        decoded = raw.read(decode_content=True)
        assert decoded == (body[:-1] if mode == "short" else body)
        assert live._decoder_incomplete(raw) is (mode in ("short", "sync"))


@pytest.mark.parametrize("streamed", [False, True])
def test_alarm_before_stamp_body_flag_still_records_receipt_timeout(case, sdk_http, monkeypatch, streamed):
    import linecache
    import sys

    _mock_lost_receipt(case, sdk_http, settled=False)
    if streamed:
        _stream_opening(sdk_http, monkeypatch)
    fired = []

    def trace(frame, event, arg):
        if frame.f_code.co_name != "stamp_body":
            return None
        if (event == "line" and not fired
                and "self._opening_receipt_needed = True" in linecache.getline(frame.f_code.co_filename, frame.f_lineno)):
            fired.append(live._watchdog_active())
            signal.setitimer(signal.ITIMER_REAL, .005)
            time.sleep(.1)
            pytest.fail("watchdog did not interrupt before receipt flag")
        return trace

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        public, record = checked_sdk(case)
    finally:
        sys.settrace(previous)
    assert fired == [True] and signal.getitimer(signal.ITIMER_REAL) == (0., 0.)
    assert "opening_received" in record["clock_errors"]
    assert record["local_errors"]["opening_received"]["error_class"] == "TimeoutError"
    assert not public["reconciled"] and not public["passed"]


@pytest.mark.parametrize("mode", ["stream_bad_gzip", "raw_read_valid"])
def test_streamed_csv_transport_defect_immediate_and_raw_read_accepted(monkeypatch, mode):
    from email import policy
    from email.parser import BytesParser
    from http.client import HTTPResponse
    from io import BytesIO, StringIO
    import importlib
    import zlib
    import pandas as pd
    import requests
    import urllib3
    from causalchamber.lab import api, lab

    chamber = importlib.import_module("causalchamber.lab.chamber")
    steps, = live.plans()["B1"]
    wire_ops = [f"SET,{k},{float(v)}" if op == "SET" else f"MSR,{k},0" for op, k, v in steps]
    body = b"--B1\r\nContent-Type: text/csv\r\n\r\n" + pd.DataFrame([{"counter": 0}]).to_csv(index=False).encode() + b"\r\n--B1--\r\n"
    if mode == "stream_bad_gzip":
        enc = zlib.compressobj(wbits=31)
        payload = (enc.compress(body) + enc.flush())[:-1]
        wire = (b"HTTP/1.1 200 OK\r\nContent-Type: multipart/mixed; boundary=B1\r\n"
                b"Content-Encoding: gzip\r\nContent-Length: %d\r\n\r\n" % len(payload)) + payload
    else:
        wire = (b"HTTP/1.1 200 OK\r\nContent-Type: multipart/mixed; boundary=B1\r\n"
                b"Content-Length: %d\r\n\r\n" % len(body)) + body

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._opened, adapter._submitted = True, False
    adapter.deadline_ts = adapter.clock() + 5.0

    def reply(sender, request, **kwargs):
        parser = HTTPResponse(SimpleNamespace(makefile=lambda _: BytesIO(wire)), method="POST")
        parser.begin()
        raw = urllib3.response.HTTPResponse(
            body=parser, original_response=parser, headers=dict(parser.getheaders()),
            status=200, preload_content=False, decode_content=False,
        )
        resp = sender.build_response(request, raw)
        if mode == "raw_read_valid":
            data = resp.raw.read(decode_content=True)
            resp._content, resp._content_consumed = data, True
        return resp

    def submit():
        resp = api.requests.request("POST", "https://offline.invalid/batch", stream=True)
        msg = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + resp.headers["Content-Type"].encode() + b"\r\n\r\n" + resp.content
        )
        csv_part, = msg.iter_parts()
        return chamber.pd.read_csv(StringIO(csv_part.get_payload(decode=True).decode()))

    monkeypatch.setattr(chamber, "pd", pd, raising=False)
    monkeypatch.setattr(lab, "chamber", chamber, raising=False)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    adapter.submit_batch(SimpleNamespace(instructions=wire_ops, submit=submit))
    reader = adapter._last_csv_reader
    if mode == "stream_bad_gzip":
        assert reader.transport_complete is False
        assert reader.envelope_complete is False
        assert "IncompleteHttpResponseDefect" in reader.envelope_defects
    else:
        reader.finalize_custody()
        assert reader.transport_complete is True
        assert reader.envelope_complete is True
        assert reader.envelope_defects == []


@pytest.mark.parametrize("variant", ["bare_cr_ext", "bare_cr_trailer", "valid_ext"])
@pytest.mark.parametrize("accessor", ["iter", "read"])
def test_chunked_bare_cr_rejected_in_extension_and_trailer(monkeypatch, variant, accessor):
    from http.client import HTTPResponse
    from io import BytesIO
    import requests
    import urllib3
    from causalchamber.lab import api

    body = b'{"session":{"session_id":"SID","refund":14,"unused_seconds":14}}'
    a, b = body[:4], body[4:]
    if variant == "bare_cr_ext":
        chunked = b"4;a=1\r2\r\n" + a + b"\r\n" + b"%x\r\n" % len(b) + b + b"\r\n0\r\n\r\n"
    elif variant == "bare_cr_trailer":
        chunked = b"4\r\n" + a + b"\r\n" + b"%x\r\n" % len(b) + b + b"\r\n0\r\nX-A: 1\r2\r\n\r\n"
    else:
        chunked = b"4;a=1\r\n" + a + b"\r\n" + b"%x\r\n" % len(b) + b + b"\r\n0\r\nX-A: 1\r\n\r\n"
    wire = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n" + chunked)

    adapter = object.__new__(ADAPTER_CLASS)
    adapter._opened, adapter._cleanup_attempted = True, False
    adapter.cleanup_ts = adapter.clock() + 4.0

    def reply(sender, request, **kwargs):
        parser = HTTPResponse(SimpleNamespace(makefile=lambda _: BytesIO(wire)), method="POST")
        parser.begin()
        raw = urllib3.response.HTTPResponse(
            body=parser, original_response=parser, headers=dict(parser.getheaders()),
            status=200, preload_content=False, decode_content=False,
        )
        return sender.build_response(request, raw)

    def stop(*args, **kwargs):
        resp = api.requests.request("POST", "https://offline.invalid/stop", stream=True)
        data = b"".join(resp.iter_content(7)) if accessor == "iter" else resp.raw.read()
        return json.loads(data)["session"]

    adapter._lab = SimpleNamespace(stop_session=stop)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", reply)
    if variant == "valid_ext":
        res = adapter.stop_session("SID")
        assert res == adapter._last_http_stop_response == {"session_id": "SID", "refund": 14, "unused_seconds": 14}
    else:
        with pytest.raises(live._ProviderFailure):
            adapter.stop_session("SID")
        assert adapter._last_http_stop_response == {"session_id": None}


def test_preloaded_encoded_response_with_zero_wire_bytes_rejected():
    from io import BytesIO
    import gzip
    import urllib3

    body = b'{"session":{"session_id":"SID"}}'
    compressed = gzip.compress(body)
    raw = urllib3.response.HTTPResponse(
        body=BytesIO(compressed), status=200, preload_content=False, decode_content=False,
        headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
    )
    raw._init_decoder()
    raw._decoder.decompress(compressed)
    raw._has_decoded_content = True
    local = SimpleNamespace(raw=raw, _content=body, _content_consumed=True)
    assert live._complete_local_body(local, None) is None


@pytest.mark.parametrize("bad_skew", [-0.1, 3.01, True, False, float("nan"), float("inf"), "1.0"])
def test_b1_r2_invalid_cross_host_skew_rejected(grant, bad_skew):
    now = datetime.now(UTC)
    candidate = dict(grant, cross_host_skew_s=bad_skew, grant_sha256="0" * 64)
    with pytest.raises(ValueError, match="invalid cross-host clock skew"):
        live.validate_b1_grant(candidate, now_utc=now)


@pytest.mark.parametrize("skew,offset,expect_pass", [
    (0.0, -1.088, False),
    (3.0, -1.088, True),
    (3.0, -3.5, False),
    (3.0, 1.5, True),
])
def test_b1_r2_cross_host_skew_tolerance_and_bound(case, sdk_http, skew, offset, expect_pass):
    case.path.write_bytes(bridge.canonical(signed(**dict(case.grant, cross_host_skew_s=skew))))
    start = (case.fake.start + timedelta(seconds=offset)).timestamp()
    sdk_http.opening.update(started_on=start, expires_on=start + 90.0, duration_seconds=90)
    sdk_http.stopping.update(
        started_on=start, expires_on=start + 90.0, duration_seconds=90,
        refund=case.fake.stop_refund, unused_seconds=case.fake.stop_refund + 0.45,
    )
    public, record = checked_sdk(case)
    assert public["passed"] is public["reconciled"] is expect_pass
    assert record["cross_host_skew_s"] == skew
    if expect_pass:
        assert sdk_http.calls == ["open", "batch", "stop"] and record["response_received"]
    else:
        assert sdk_http.calls == ["open", "stop"] and not record["response_received"]


def test_b1_r2_live_adapter_utc_now_is_monotonic_steered(monkeypatch):
    adapter = object.__new__(ADAPTER_CLASS)
    base_utc = datetime(2026, 12, 24, 6, 0, 0, tzinfo=UTC)
    adapter._mono_origin = 1000.0
    adapter._utc_origin = base_utc
    mono = iter([1005.25, 1030.75])
    monkeypatch.setattr(live.time, "monotonic", lambda: next(mono))
    first = adapter.utc_now()
    second = adapter.utc_now()
    assert first == base_utc + timedelta(seconds=5.25)
    assert second == base_utc + timedelta(seconds=30.75)
    assert second > first
