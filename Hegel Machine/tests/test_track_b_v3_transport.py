"""Offline Stage 1 acceptance, using stock SDK calls against an in-memory HTTP peer."""

import builtins
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from http.client import HTTPResponse
from importlib.metadata import version
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path
import runpy
import signal
import socket
from stat import S_IMODE
import subprocess
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo
import zlib

from causalchamber import lab
from causalchamber.lab import api, chamber
from causalchamber.lab.lab import Lab
import pytest
import requests
import urllib3

from hegel_machine.track_b import bridge_b255 as b, bridge_replay, bridge_timing as timing
from hegel_machine.track_b import live_b1_transport as b1
from hegel_machine.track_b.p0_closure import ARCHIVE_DIR, C3_V5_ARCHIVE_DIR, PILOT_DIR
from hegel_machine.track_b_v3 import spec, transport as live
import test_track_b_live_b2 as peer

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/track_b_v3/run_v3_live.py"
HOLD = "HEGEL-TRACKB-MK2-V3 live transport is on HOLD (no action taken; authorized=false, permitted_gross=0)."
L1, L2 = "V3-L1", "V3-L2-LOCK"
OPEN = datetime(2026, 12, 26, 8, tzinfo=UTC)
LEAVES = list(product((-1, 1), (False, True), (-332, 0, 332)))
REFUSED = (ValueError, PermissionError)
PIN = "cf5b4d234172512de2e4d2524e165a0e2ade0042d378cc37cecbeb945b993546"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    attempts = []

    def block(*args, **kwargs):
        attempts.append(True)
        pytest.fail("Unexpected socket or login")

    for obj, names in ((socket.socket, ("connect", "connect_ex", "sendto")),
                       (socket, ("create_connection", "getaddrinfo", "gethostbyname")), (lab, ("login",))):
        for name in names:
            monkeypatch.setattr(obj, name, block)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("NETRC", os.devnull)
    previous = signal.getsignal(signal.SIGALRM)
    reader = chamber.pd
    yield
    assert not attempts and chamber.pd is reader
    assert signal.getsignal(signal.SIGALRM) == previous and signal.getitimer(signal.ITIMER_REAL) == (0., 0.)


@pytest.fixture
def guarded_cli(monkeypatch, tmp_path):
    original = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        for item in [name, *(f"{name}.{member}" for member in fromlist or ())]:
            assert item.split(".")[0] not in {"causalchamber", "pandas", "requests", "urllib3"}
            assert not any(key in item for key in ("live_b1_transport", "live_b2_transport", "track_b_v3.transport"))
        return original(name, globals, locals, fromlist, level)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "__import__", guarded)
    yield runpy.run_path(str(CLI))["main"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("argv", [
    [], ["--grant", "absent"], ["--execute-v3-live"],
    ["--block", L2, "--execute-v3-live", "--campaign-dir", "no-write"],
])
def test_default_hold_before_transport_imports(argv, guarded_cli, capsys):
    assert guarded_cli(argv) == 0
    assert capsys.readouterr().out == HOLD + "\n"


@pytest.mark.parametrize("flag", ["--verify-bundle", "--verify-grant-only"])
def test_explicit_verification_requires_grant_before_imports(flag, guarded_cli, capsys):
    with pytest.raises(SystemExit) as error:
        guarded_cli([flag])
    assert error.value.code == 2
    assert "--grant is required for verification" in capsys.readouterr().err


@pytest.mark.parametrize("block,version_name", [(L1, "v3_l1_live_grant_v1"), (L2, "v3_l2_lock_live_grant_v1")])
def test_template_is_inert_and_pinned(block, version_name, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    main = runpy.run_path(str(CLI))["main"]
    assert main(["--block", block, "--print-grant-template"]) == 0
    grant = json.loads(capsys.readouterr().out)
    assert grant == peer.signed(grant) == live.build_v3_grant_template(block)
    assert grant["version"] == version_name and grant["authorized"] is False
    assert grant["block"] == block and spec.PROTOCOL_V3 in grant.values()
    assert grant["permitted_gross"] == 120 and grant["max_bookings"] == 1 and grant["max_retries"] == 0
    assert grant["stage1_floor_wallet"] == 97 and grant["reserve_policy"] == spec.V3_RESERVE_POLICY
    for key in ("purchases", "reserve", "transfers", "refund_reuse", "successors"):
        assert grant["allow_" + key] is False
    encoded = b.canonical(grant)
    assert grant["approved_transport_commit"] == "" and len(grant["v3_code_sha256"]) == 5
    for path in [CLI, *(Path(spec.__file__).parent / f"{name}.py"
                       for name in ("__init__", "spec", "evaluator", "transport"))]:
        assert sha256(path.read_bytes()).hexdigest().encode() in encoded
    for value in (spec.CALIBRATION_SHA256, spec.C3_L2_CSV_SHA256, spec.TURN60_ARCHIVE_SHA256,
                  *spec.V1_PINNED_MODULES.values(), "lt-aeon-dlpv", "1.1", "standard", "interactive", "1.0.0",
                  "Light Tunnel Mk2", "181cb9027176ae615ad878ac1578ea156609f927"):
        assert value.encode() in encoded
    with pytest.raises(REFUSED):
        live.validate_v3_grant(grant)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("argv", [["--execute-v3"], ["--purchase"], ["--block", "B2"],
                                  ["--print-grant-template", "--execute-v3-live"]])
def test_no_abbreviations_or_scope_expansion(argv):
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(CLI))["main"](argv)
    assert error.value.code == 2


def test_closure_and_namespace(tmp_path):
    assert live.V3_AUTHORITY_DIR == PILOT_DIR.parent / "03_trackb_v3"
    assert live.V3_L1_CAMPAIGN_DIR == live.V3_AUTHORITY_DIR / "v3_l1"
    assert live.V3_L2_LOCK_CAMPAIGN_DIR == live.V3_AUTHORITY_DIR / "v3_l2_lock"
    directory = tmp_path / "linked"
    directory.symlink_to(tmp_path, target_is_directory=True)
    for path in (PILOT_DIR, PILOT_DIR / "bridge_b255_live_b2_r2", ARCHIVE_DIR / "entry", C3_V5_ARCHIVE_DIR,
                 directory, directory / "child", tmp_path / "a/../b"):
        with pytest.raises(REFUSED):
            live.V3AuthorityJournal(path)
    archive = (ROOT / spec.TURN60_ARCHIVE_FILE).read_bytes()
    assert live.verify_v3_lineage() == json.loads(archive)
    assert len(archive) == 17364
    assert sha256(archive).hexdigest() == "d61135f228cd093e32cf000541b5c4d12b61dabcf2cc76db3bb6091b783ebbad"
    assert live._initial_ids_sha256() == spec.TURN60_POSTFLIGHT_IDS_SHA256 == PIN
    frozen = peer.read(ROOT / "docs/track_b/TRACKB_TURN52_B1_PREDECESSOR.json")["turn26_file_sha256"]
    assert len(frozen) == 45 and len(spec.V1_PINNED_MODULES) == 5
    for relative, digest in frozen.items():
        assert sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    for name, pin in spec.V1_PINNED_MODULES.items():
        assert sha256((Path(b.__file__).parent / name).read_bytes()).hexdigest() == pin


@pytest.mark.parametrize("arm,vis,ticks", [("align", None, 0), ("probe", 407., -332),
                                         ("probe", 140., 0), ("probe", 12., 332)])
def test_controller_only_sees_frozen_public_projection(arm, vis, ticks):
    assert spec.PublicInput is bridge_replay.PublicInput
    expected = bridge_replay.PublicInput(arm, 181., vis)
    decision = bridge_replay.decide(expected)
    assert decision["ticks"] == ticks
    fields = ("vis_1", "ir_1", "ir_3", "vis_2", "ir_2", "angle_1_digital", "angle_2_digital", "pol_1", "pol_2",
              "diode_vis_3", "t_vis_3", "current_ls", "timestamp", "counter", "fault_sign", "sign", "context",
              "previous_arm_private_state", "wall_s", "branch", "evaluator_score")
    for change in (-1, 1):
        private = {key: change * i for i, key in enumerate(fields, 1)}
        prefix = dict(private, vis_3=181.)
        diagnostic = None if vis is None else dict(private, vis_3=vis)
        public = spec.project_public(arm, prefix, diagnostic)
        assert type(public) is bridge_replay.PublicInput and not hasattr(public, "__dict__")
        assert b.canonical(asdict(public)) == b.canonical(asdict(expected))
        assert spec.decide_public(public) == decision
        trace = spec.public_trace_v3(arm, prefix, diagnostic)
        assert b.canonical(trace) == b.canonical(dict(public=asdict(expected), decision=decision))
    with pytest.raises(ValueError):
        spec.decide_public(prefix)


def prices(schedule, model=timing.STRESS):
    positions = dict(pol_1=0., pol_2=0.)
    return [timing._price(request, positions, model) for request in schedule]


@pytest.mark.parametrize("direction", [-1, 1])
def test_l1_wire_and_stress(direction):
    schedule = spec.v3_l1_plan(direction)
    assert schedule == b.sweeps(direction)
    parts = prices(schedule)
    assert [(x["ops"], x["frames"]) for _, x in parts] == [(93, 176), (91, 160)]
    total = sum(t for t, _ in parts)
    assert round(total, 6) == 70.353072 and round(120 - 1 - 6 - total, 6) == 42.646928
    assert len(spec.v3_frame_map(L1, schedule)) == 336
    assert spec.v3_boundary(schedule, 0, elapsed=0., deadline_remaining=120., boot_complete=False)["branches"] == 1


def test_all_l2_prices_and_independent_wire_identifiers():
    # Turn-61 rehearsal() on LEAVES in product order, independently of the V3 planner.
    assert b.digest([spec.v3_l2_plan(*leaf) for leaf in LEAVES]) == (
        "be16472a019c892acd14503247254a8b19115d5d7966832cf9e4782106dc5218")
    totals = []
    for sign, first, action in LEAVES:
        schedule = spec.v3_l2_plan(sign, first, action)
        assert len(schedule) == 6
        parts = prices(schedule)
        assert [sum(stats[k] for _, stats in parts) for k in ("ops", "msr_groups", "frames")] == [103, 38, 101]
        assert all(0 < t < 54 for t, _ in parts)
        totals.append(sum(t for t, _ in parts))
        frames = spec.v3_frame_map(L2, schedule)
        assert len(frames) == 101
        groups = b.groups(frames)
        assert len(groups["blank"]) == 4 and len(groups["open"]) == 16
        for tag in ("align", "probe", "final"):
            assert len(groups[f"{tag}/return"]) == 16
        assert groups["probe/diagnostic"][0]["request"] == (2 if first else 4)
        assert groups["probe/diagnostic"][0]["pol_2"] == 30.0375
        assert groups["align/prefix"][0]["request"] == (4 if first else 1)
        assert groups["probe/prefix"][0]["request"] == (1 if first else 3)
        for label in ("align", "probe"):
            for j in range(1, 13):
                row, = groups[f"{label}/service{j}"]
                assert row["pol_1"] == b.deg(b.C + sign * b.D + (action if label == "probe" else 0))
    assert abs(max(totals) - 55.5835491) < 1.e-6
    assert round(120 - 42 - 2 - 6 - max(totals), 6) == 14.416451


@pytest.mark.parametrize("args", [(0, False, 0), (True, False, 0), (-1, 1, 0), (-1, True, 12), (1, True, False)])
def test_invalid_l2_schedule(args):
    with pytest.raises(ValueError):
        spec.v3_l2_plan(*args)
    with pytest.raises(ValueError):
        spec.v3_l2_plan(1, False, 0, reset_rows=4)


@pytest.mark.parametrize("sign,first", list(product((-1, 1), (False, True))))
def test_worst_continuation_at_budget_deadline_and_host_boundaries(sign, first):
    diag = 2 if first else 4
    for done in range(diag + 2):
        leaves = spec.v3_l2_compatible_plans(sign, first, done, None)
        assert len(leaves) == 3 and all(plan[:done] == leaves[0][:done] for plan in leaves)
        if done <= diag:
            assert spec.v3_l2_compatible_plans(sign, first, done, 0) == leaves
            with pytest.raises(ValueError):
                spec.v3_boundary(leaves[1], done, elapsed=42., deadline_remaining=120., host_limit=2.)
        tails = [math.fsum(t for t, _ in prices(plan)[done:]) for plan in leaves]
        worst = max(tails)
        assert min(tails) < worst
        options = dict(host_spent=.25, host_bound=2., host_limit=2.)
        required = worst + 1.75 + 6.
        result = spec.v3_boundary(leaves, done, elapsed=42., deadline_remaining=required, **options)
        assert result["branches"] == 3 and result["remaining_s"] == required and result["margin_s"] == 0.
        with pytest.raises(ValueError):
            spec.v3_boundary(leaves, done, elapsed=42., deadline_remaining=required - .000001, **options)
        with pytest.raises(ValueError):
            spec.v3_boundary(leaves, done, elapsed=120 - required + .000001, deadline_remaining=120., **options)
        under = math.nextafter(120 - required, 0.)
        spec.v3_boundary(leaves, done, elapsed=under, deadline_remaining=120., **options)
    committed = spec.v3_l2_compatible_plans(sign, first, diag + 1, 0)
    assert committed == [spec.v3_l2_plan(sign, first, 0)]
    admission = dict(elapsed=42., deadline_remaining=120., host_bound=2., host_limit=2.)
    assert spec.v3_boundary(committed, diag + 1, host_spent=2., **admission)["host_left_s"] == 0.
    for change in (dict(host_spent=2.000001), dict(host_bound=2.000001), dict(positions_verified=False),
                   dict(fresh=False), dict(ambiguous=True), dict(observed=timing.STRESS.observe(overhead=54.))):
        with pytest.raises(ValueError):
            spec.v3_boundary(leaves, diag + 1, **{**admission, **change})
    with pytest.raises(ValueError):
        spec.v3_boundary(leaves, diag + 2, **admission)


def test_measured_rates_only_raise_stress_floors():
    plans = spec.v3_l2_compatible_plans(-1, True, 1, None)
    kwargs = dict(elapsed=42., deadline_remaining=120., host_limit=2.)
    base = spec.v3_boundary(plans, 1, observed=timing.BASE, **kwargs)
    assert base["floors"] == asdict(timing.STRESS)
    slower = spec.v3_boundary(plans, 1, observed=timing.BASE.observe(overhead=7.), **kwargs)
    assert slower["remaining_s"] == pytest.approx(base["remaining_s"] + 5.)
    assert slower["floors"] == dict(base["floors"], overhead=7.)


def test_real_exclusive_journal_lock(tmp_path):
    path = tmp_path / "locked"
    with live.V3AuthorityJournal(path).locked() as held:
        held.check_unused("run")
        with pytest.raises(BlockingIOError), live.V3AuthorityJournal(path).locked():
            pytest.fail("Concurrent lock acquired")
    (path / "prior").write_bytes(b"occupied")
    with live.V3AuthorityJournal(path).locked() as held, pytest.raises(REFUSED):
        held.check_unused("run")


def test_adapter_refuses_bad_cap_index_and_wire_before_any_http():
    adapter = object.__new__(live.LiveV3ChamberAdapter)
    adapter._opened = adapter._cleanup_attempted = False
    adapter._submitted = 0
    with pytest.raises(ValueError):
        adapter.open_session("lt-aeon-dlpv", "standard", 121)
    adapter._opened = True
    batch = SimpleNamespace(instructions=["MSR,1,0"])
    for index, maximum, pin in ((0, 6, "0" * 64), (1, 6, b.digest(batch.instructions)),
                                (0, 7, b.digest(batch.instructions))):
        with pytest.raises(ValueError):
            adapter.submit_batch(batch, request_index=index, max_requests=maximum, expected_wire_sha256=pin)
    assert adapter._submitted == 0


def synthetic_page():
    # Keep all four public transaction pairs. Never publish private older IDs.
    evidence = peer.read(ROOT / spec.TURN60_ARCHIVE_FILE)["b2_r2_evidence"]
    return evidence["transactions"] + peer.attempt_1_page()[:18]


def ids_pin(rows):
    return b.digest(b1._transaction_ids(rows))


def test_real_pin_rejects_the_public_fixture():
    assert ids_pin(synthetic_page()) != PIN
    with pytest.raises(REFUSED):
        live._prior(dict(block=L1), synthetic_page())


def test_private_turn60_page():
    private = PILOT_DIR / "bridge_b255_live_b2_r2/b2/b2_private.json"
    if not private.exists() and not private.is_symlink():
        pytest.skip("Private Turn-60 page absent")
    evidence = peer.read(ROOT / spec.TURN60_ARCHIVE_FILE)["b2_r2_evidence"]
    assert not private.is_symlink() and sha256(private.read_bytes()).hexdigest() == evidence["private_sha256"]
    rows = peer.read(private)["postflight_transactions"]
    assert len(rows) == 20 and ids_pin(rows) == PIN
    live._prior(dict(block=L1), rows)


def install_offline(monkeypatch, tmp_path):
    """Isolate synthetic evidence and authority from both Git and the operator campaigns."""
    def synthetic_revision(grant):
        assert grant["approved_transport_commit"] == "a" * 40

    monkeypatch.setattr(live, "_verify_transport_commit", synthetic_revision)
    expected = ids_pin(synthetic_page())
    monkeypatch.setattr(live, "_initial_ids_sha256", lambda: expected)
    monkeypatch.setattr(live, "_load_knots", spec.synthetic_knots)
    roots = {L1: tmp_path / "v3_l1", L2: tmp_path / "v3_l2_lock"}
    monkeypatch.setattr(live, "_authority_dir", roots.__getitem__)


def fixture_grant(block, start, **draw):
    draw.setdefault("paired_context_draw", dict(l1_stratum="stratum_a", l2_stratum="stratum_b"))
    template = live.build_v3_grant_template(block, campaign_dir=live._authority_dir(block), **draw)
    end = (start + timedelta(days=1)).isoformat()
    ntp = dict(source="mock", host="offline", observed_utc=start.isoformat(), offset_s=-.1, rtt_s=.2)
    policy = dict(qualifying_windows=["stratum_a", "stratum_b"], ambiguous_context_precedence="stratum_a",
                  calendar_stop_utc=(OPEN + timedelta(days=7)).isoformat())
    if block == L2:
        template["pre_access_context"]["context_stratum"] = "stratum_b"
    return peer.signed(template, authorized=True, operator_authorization_ref="disconnected-fixture",
                       approved_transport_commit="a" * 40,
                       readback_and_start_positions_confirmed=True, readback_and_start_positions_evidence=peer.START,
                       provider_limits_confirmed=True, host_ntp_sync_confirmed=True, host_ntp_sync_evidence=ntp,
                       calendar_policy=policy, expires_utc=end)


class Provider(peer.LocalProvider):
    """Reuse the frozen HTTP simulator. The two bookings have distinct IDs and one rolling page."""

    def __init__(self, tmp_path, *, start=OPEN, direction=1, prior=None, sign=1, first=False, action=-332):
        self.block = block = L1 if prior is None else L2
        knots = spec.synthetic_knots()
        if block == L1:
            grant = fixture_grant(L1, start, opening_direction=direction)
            schedule = spec.v3_l1_plan(direction)
            self.rows = spec.simulate_v3_l1_rows(direction, knots, s1_vis_scale=.97, s1_ir_scale=.98,
                                                full_standard_columns=True)
        else:
            ref = live.l1_reference(prior.out, prior.root)
            grant = fixture_grant(L2, start, predecessor=ref, fault_sign=sign, probe_first=first)
            schedule = spec.v3_l2_plan(sign, first, action)
            self.rows = spec.simulate_v3_l2_rows(
                sign, first, action, knots, diagnostic_vis3_override={-332: 407., 0: 140., 332: 12.}[action],
                s1_vis_scale=1.02, s1_ir_scale=1.02, full_standard_columns=True)
        self.schedule = schedule
        super().__init__(tmp_path, grant, [self.csv(q) for q in range(len(schedule))])
        self.path = tmp_path / f"{block}.json"
        self.start = start
        self.opening["session_id"] = f"mock-{block}"
        self.wallet = 337 if prior is None else prior.wallet
        self.balance_after_charge = self.wallet - 120
        self.history = synthetic_page() if prior is None else [dict(row) for row in prior.history[:20]]
        self.timeout_open = self.alarm_fired = False
        self.batch_logs, self.dispatch_logs = [], []
        self.chunk_end = [None] * len(schedule)
        if prior is not None:
            self.wall = [float(math.ceil(price)) for price, _ in prices(schedule, timing.BASE)]

    def csv(self, q):
        return spec.rows_to_standard_csv([row for row in self.rows if row["request"] == q])

    def events(self):
        return [json.loads(line) for line in (self.out / "events.jsonl").read_bytes().splitlines()]

    def reply(self, sender, request):
        if request.url.endswith("/instructions"):
            # Observe the on-disk log at HTTP send time, before any response.
            self.dispatch_logs.append(self.events())
        try:
            response = super().reply(sender, request)
            op = self.calls[-1]
            if op == "open" or op == "stop" and self.refund:
                self.history[0]["transaction_id"] += "-" + self.block
            if op == "open" and self.timeout_open:
                assert signal.getitimer(signal.ITIMER_REAL)[0] > 0.
                signal.setitimer(signal.ITIMER_REAL, .01)
                time.sleep(.15)
                pytest.fail("Opening watchdog did not fire")
            return response
        except TimeoutError:
            self.alarm_fired = True
            raise

    def run(self, patch, **updates):
        peer_clock = self

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return peer_clock.utc_now().astimezone(tz)

        class Disconnected(live.LiveV3ChamberAdapter):
            def __init__(self):
                self._opened = self._cleanup_attempted = False
                self._submitted = 0
                self._lab = object.__new__(Lab)
                client = self._lab._API = SimpleNamespace(
                    _endpoint=peer.ORIGIN, endpoint=peer.ORIGIN, _stats_timing={}, _api_user="", _api_password="")
                client.make_request = api.API.make_request.__get__(client)
                peer_clock.adapter = self
                peer_clock.adapters.append(self)

            def clock(self):
                return peer_clock.clock()

            def utc_now(self):
                return peer_clock.utc_now()

        def send(sender, request, **kwargs):
            assert sender.max_retries.total == 0
            return self.reply(sender, request)

        new_batch = b1._LiveSession.new_batch

        def observe_batch(session):
            self.batch_logs.append(self.events())
            return new_batch(session)

        self.grant = peer.signed(self.grant, **updates)
        self.path.write_bytes(b.canonical(self.grant))
        self.path.chmod(0o600)
        with patch.context() as isolated:
            isolated.setattr(live, "datetime", Clock)
            isolated.setattr(live, "_elapsed_clock", self.clock)
            isolated.setattr(requests.adapters.HTTPAdapter, "send", send)
            isolated.setattr(b1._LiveSession, "new_batch", observe_batch)
            self.public = live.execute_v3_live(self.path, campaign_dir=self.root, adapter_factory=Disconnected)
        return self.public


def sealed(case, patch, *, dispatches, stops=1, reconciled=True, **updates):
    public = case.run(patch, **updates)
    assert public == peer.read(case.out / "v3_public.json") == live.verify_v3_sealed_bundle(case.out, case.root)
    case.private = peer.read(case.out / "v3_private.json")
    case.billing = peer.read(case.out / "v3_billing_reconciliation.json")
    assert public["reconciled"] is reconciled
    assert case.calls.count("open") == 1 and case.calls.count("stop") == stops
    assert case.calls.count("submit") == len(case.wires) == dispatches
    assert case.wires == [timing.serialize(steps) for steps in case.schedule[:dispatches]]
    assert case.booking == dict(chamber_id="lt-aeon-dlpv", chamber_config="standard", duration_seconds=120)
    assert case.billing["postflight_transaction_ids_sha256"] == (
        ids_pin(case.private["postflight_transactions"]) if reconciled else None)
    assert peer.read(case.out / "v3_grant_copy.json") == case.grant
    for op, armed in case.alarms:
        assert 0 < armed <= (6. if op == "stop" else 54.)
    for path in [case.root, *case.root.rglob("*")]:
        assert S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)
        if path.is_file():
            assert peer.CANARY.encode() not in path.read_bytes()
    return case


def run_l1(tmp_path, monkeypatch, *, direction=1, start=OPEN, refund=8):
    install_offline(monkeypatch, tmp_path)
    case = Provider(tmp_path, direction=direction, start=start)
    case.refund, case.unused = refund, float(refund)
    sealed(case, monkeypatch, dispatches=2)
    assert case.public["passed"] and case.public["reconciled"] and case.public["replay_passed"]
    return case


def run_chain(tmp_path, monkeypatch, *, sign=1, first=False, action=-332, direction=1):
    """Generate a cross-reader fixture in pytest's private temporary directory."""
    l1 = run_l1(tmp_path, monkeypatch, direction=direction)
    l2 = Provider(tmp_path, prior=l1, start=OPEN + timedelta(days=2), sign=sign, first=first, action=action)
    return l1, sealed(l2, monkeypatch, dispatches=6)


@pytest.fixture
def case(tmp_path, monkeypatch):
    install_offline(monkeypatch, tmp_path)
    return Provider(tmp_path)


@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    return Provider(tmp_path, prior=run_l1(tmp_path, monkeypatch), start=OPEN + timedelta(days=2))


@pytest.mark.parametrize("sign,first,action", LEAVES)
def test_stock_http_all_leaves_and_sealed_order(tmp_path, monkeypatch, sign, first, action):
    assert version("causalchamber") == "1.0.0" and version("requests") == "2.34.2"
    assert version("urllib3").startswith(("2.7.", "2.8."))
    l1, l2 = run_chain(tmp_path, monkeypatch, sign=sign, first=first, action=action, direction=-sign)
    correct = action == -sign * 332
    assert l2.public["technical_passed"] and l2.public["rehearsal_gates_passed"] and l2.public["replay_passed"]
    assert l2.public["diagnostic_correct"] is correct and l2.public["escalation_ready"] is correct
    assert l2.public["committed_action"] == action
    assert all(req["audit"]["individual_failures"] == [] for req in l2.private["requests"])
    assert l2.billing["wallet_before"] == l1.billing["wallet_after"] == 225
    assert l2.billing["wallet_after"] == 113
    assert l2.private["preflight_transactions"] == l1.private["postflight_transactions"]
    assert ids_pin(l2.private["preflight_transactions"]) == live.l1_reference(l1.out, l1.root)["l1_postflight_ids_sha256"]
    for provider in (l1, l2):
        manifest = peer.read(provider.out / "v3_custody_manifest.json")
        assert manifest["thresholds"]["encoder_consistency_deg"] == 1.5
        assert len(provider.private["postflight_transactions"]) == 20
        assert provider.private["postflight_transactions"][2:] == provider.private["preflight_transactions"][:18]
        for q, csv in enumerate(provider.parts):
            assert (provider.out / f"raw_sdk_response_req{q}.csv").read_bytes() == csv.encode()
    diag = 2 if first else 4
    for q, log in enumerate(l2.dispatch_logs):
        assert l2.batch_logs[q] == log[:-1]
        assert log[-1]["event"] == "dispatch" and log[-1]["request"] == q
        assert log[-1]["plan_digest"] == b.digest(l2.wires[q])
        assert log[-1]["admission"]["branches"] == (3 if q <= diag else 1)
    names = [e["event"] for e in l2.events()]
    assert names[-1] == "closed" and names.count("raw_sealed") == names.count("dispatch") == 6
    assert names.count("action_committed") == 1 and names.count("public_release") == 2
    assert [e["event"] for e in l2.dispatch_logs[1][-3:]] == ["raw_sealed", "q0_gate", "dispatch"]
    assert [e["event"] for e in l2.dispatch_logs[diag + 1][-4:]] == [
        "raw_sealed", "public_release", "action_committed", "dispatch"]
    align_service = 5 if first else 2
    assert [e["event"] for e in l2.dispatch_logs[align_service][-4:]] == [
        "raw_sealed", "return_validated", "public_release", "dispatch"]
    assert [e["event"] for e in l2.dispatch_logs[diag][-3:]] == ["raw_sealed", "return_validated", "dispatch"]


@pytest.mark.parametrize("key,value,allowed", [
    ("offset_s", -.15, True), ("offset_s", .15, True), ("offset_s", -.150001, False), ("offset_s", .150001, False),
    ("rtt_s", 0., False), ("rtt_s", .000001, True), ("rtt_s", 1., True), ("rtt_s", 1.000001, False),
    ("age", -5.000001, False), ("age", -5., True), ("age", 900., True), ("age", 900.000001, False),
])
def test_ntp_closed_and_open_endpoints(key, value, allowed):
    base = fixture_grant(L1, OPEN)
    if key == "age":
        key, value = "observed_utc", (OPEN - timedelta(seconds=value)).isoformat()
    grant = peer.signed(base, host_ntp_sync_evidence=dict(base["host_ntp_sync_evidence"], **{key: value}))
    if allowed:
        assert live.validate_v3_grant(grant, now_utc=OPEN) == grant
    else:
        with pytest.raises(REFUSED):
            live.validate_v3_grant(grant, now_utc=OPEN)


@pytest.mark.parametrize("calendar", [False, True])
def test_calendar_and_grant_expiry_are_strict(calendar):
    base = fixture_grant(L1, OPEN)

    def with_stop(increment):
        stop = (OPEN + timedelta(microseconds=increment)).isoformat()
        if calendar:
            return peer.signed(base, calendar_policy=dict(base["calendar_policy"], calendar_stop_utc=stop))
        return peer.signed(base, expires_utc=stop)

    live.validate_v3_grant(with_stop(1), now_utc=OPEN)
    for offset in (-1, 0):
        with pytest.raises(REFUSED):
            live.validate_v3_grant(with_stop(offset), now_utc=OPEN)


@pytest.mark.parametrize("field,value", [
    ("authorized", False), ("authorized", 1), ("max_bookings", 2), ("permitted_gross", 121),
    ("max_retries", 1), ("allow_successors", True), ("allow_refund_reuse", True), ("settlement_skew_s", .001),
    ("host_allowance_s", .999), ("host_allowance_s", 1.001), ("cross_host_skew_s", -.001),
    ("cross_host_skew_s", 1.001), ("host_ntp_sync_confirmed", False), ("provider_limits_confirmed", False),
    ("readback_and_start_positions_confirmed", False), ("stage1_floor_wallet", 96), ("operator_authorization_ref", ""),
    ("output_dir", "../V1"), ("v3_code_sha256", {}), ("pre_access_context", {}), ("plans_sha256", "0" * 64),
])
def test_resigning_does_not_expand_authority(field, value):
    grant = peer.signed(fixture_grant(L1, OPEN), **{field: value})
    with pytest.raises(REFUSED):
        live.validate_v3_grant(grant, now_utc=OPEN)


def test_context_and_commitment_bindings():
    base = fixture_grant(L1, OPEN)
    policy = base["calendar_policy"]
    for changes in (
        dict(calendar_policy=dict(policy, qualifying_windows=[])),
        dict(calendar_policy=dict(policy, ambiguous_context_precedence="different")),
        dict(pre_access_context=dict(base["pre_access_context"], context_stratum="other")),
        dict(randomization_commitment=dict(base["randomization_commitment"], opening_direction=-1)),
    ):
        with pytest.raises(REFUSED):
            live.validate_v3_grant(peer.signed(base, **changes), now_utc=OPEN)
    with pytest.raises(REFUSED):
        live.validate_v3_grant(dict(base, grant_sha256="f" * 64), now_utc=OPEN)


def test_cross_day_requires_both_elapsed_day_and_zurich_rollover():
    zurich = ZoneInfo("Europe/Zurich")
    for close, elapsed in ((OPEN, 86399), (OPEN.replace(hour=22, minute=59), 60),
                           (datetime(2027, 10, 30, 22, 10, tzinfo=UTC), 86400)):
        then = close + timedelta(seconds=elapsed)
        same_day = close.astimezone(zurich).date() == then.astimezone(zurich).date()
        assert same_day == (elapsed == 86400)
        with pytest.raises(REFUSED):
            live._check_cross_day(then, close, close.astimezone(zurich).date().isoformat())
    live._check_cross_day(OPEN + timedelta(days=1), OPEN, OPEN.astimezone(zurich).date().isoformat())


@pytest.mark.parametrize("change", ["age", "calendar", "expiry"])
def test_expiry_during_inspection_blocks_booking(case, monkeypatch, change):
    stop = (case.start + timedelta(seconds=case.preopen)).isoformat()
    if change == "age":
        stamp = (case.start - timedelta(seconds=899)).isoformat()
        updates = dict(host_ntp_sync_evidence=dict(case.grant["host_ntp_sync_evidence"], observed_utc=stamp))
    elif change == "calendar":
        updates = dict(calendar_policy=dict(case.grant["calendar_policy"], calendar_stop_utc=stop))
    else:
        updates = dict(expires_utc=stop)
    with pytest.raises(REFUSED):
        case.run(monkeypatch, **updates)
    assert "open" not in case.calls and not (case.root / "transition-0.json").exists()


@pytest.mark.parametrize("calendar", [False, True])
@pytest.mark.parametrize("seconds", [6, 64])
def test_short_horizon_refused_before_booking(case, monkeypatch, calendar, seconds):
    # Both stops are still in the future after inspection. Neither can fund the whole sweep.
    stop = (case.start + timedelta(seconds=seconds)).isoformat()
    updates = (dict(calendar_policy=dict(case.grant["calendar_policy"], calendar_stop_utc=stop))
               if calendar else dict(expires_utc=stop))
    with pytest.raises(REFUSED):
        case.run(monkeypatch, **updates)
    assert not case.adapters and not case.calls
    assert not case.wires and not (case.root / "transition-0.json").exists()


@pytest.mark.parametrize("limit", ["calendar", "grant", "session"])
def test_updated_q1_price_must_fit_earliest_deadline(case, monkeypatch, limit):
    # Initially 109.353 s of work fit in the 110 s left at booking. The new
    # overhead after Q0 makes Q1 fit only when the full session is available.
    case.boot, case.wall[0] = 27., 39.
    stop = (case.start + timedelta(seconds=115)).isoformat()
    updates = {}
    if limit == "calendar":
        updates["calendar_policy"] = dict(case.grant["calendar_policy"], calendar_stop_utc=stop)
    elif limit == "grant":
        updates["expires_utc"] = stop
    complete = limit == "session"
    sealed(case, monkeypatch, dispatches=2 if complete else 1, **updates)
    assert case.public["passed"] is complete
    if not complete:
        assert case.private["breach"] == "admission"
        assert case.private["requests"][0]["audit"]["passed"]
        assert "continuation" not in case.private["requests"][0]


def delay_repricing(case, monkeypatch, *, request, verify_delay, host=0., before_delay=0.):
    """Delay only the post-clock price inside each selected watchdog callback."""
    gate = live._Run._gate
    windows = []

    def watched(run, req=None, min_work=0.):
        before = gate(run, req, min_work)
        if (None if req is None else req["request"]) != request:
            return before
        case.now += host
        target, name = (live, "_admit_open") if req is None else (run, "_admit")

        def delayed(callback, delay, *args):
            admit = getattr(target, name)
            calls = 0

            def price(*args, **kwargs):
                nonlocal calls
                result = admit(*args, **kwargs)
                calls += 1
                if calls == 2:
                    case.now += delay
                return result

            with monkeypatch.context() as patch:
                patch.setattr(target, name, price)
                return callback(*args)

        def before_at(at):
            mark, window, work, verify = delayed(before, 0. if windows else before_delay, at)
            windows.append((case.now, window))
            return mark, window, work, lambda *args: delayed(verify, verify_delay, *args)

        return before_at

    monkeypatch.setattr(live._Run, "_gate", watched)
    return windows


@pytest.mark.parametrize("margin", [.010, 5.])
def test_final_booking_repricing_uses_terminal_clock(case, monkeypatch, margin):
    work = live._admit_open(case.grant, case.preopen, case.start)["remaining_s"]
    expiry = case.start + timedelta(seconds=case.preopen + work + margin)
    delay_repricing(case, monkeypatch, request=None, verify_delay=.020)
    public = case.run(monkeypatch, expires_utc=expiry.isoformat())
    record = peer.read(case.out / "v3_private.json")
    assert public == live.verify_v3_sealed_bundle(case.out, case.root)
    if margin < .020:
        assert public["opening_refused"] and public["reconciled"] and "open" not in case.calls
    else:
        assert public["passed"] and record["t_open_invoke"] == record["open_clock_samples"][-1]["after"]
        assert record["t_open_invoke"] - record["t_start"] == pytest.approx(case.preopen + .020)


@pytest.mark.parametrize("calendar", [False, True])
def test_final_q1_repricing_exhausts_host_and_horizon(case, monkeypatch, calendar):
    case.preopen, case.boot, case.wall = 5., 27., [39., 31.]
    stop = (case.start + timedelta(seconds=116.900)).isoformat()
    updates = (dict(calendar_policy=dict(case.grant["calendar_policy"], calendar_stop_utc=stop))
               if calendar else dict(expires_utc=stop))
    delay_repricing(case, monkeypatch, request=1, host=.990, verify_delay=.020)
    sealed(case, monkeypatch, dispatches=1, **updates)
    assert case.release_at - case.private["t_start"] == pytest.approx(72.010)
    assert len(case.private["dispatches"]) == 2 and case.private["breach"] == "admission"
    assert not case.public["passed"]


def test_q1_posix_watchdog_uses_terminal_window(case, monkeypatch):
    case.preopen, case.boot, case.wall = 5., 27., [39., 31.]
    windows = delay_repricing(case, monkeypatch, request=1, before_delay=.020, verify_delay=.010)
    sealed(case, monkeypatch, dispatches=2, expires_utc=(case.start + timedelta(seconds=117.900)).isoformat())
    start = case.private["t_start"]
    cutoff = start + 117.900 - timing.CLEANUP
    terminal, window = windows[0]
    assert terminal - start == pytest.approx(71.020) and window == pytest.approx(cutoff - terminal)
    req = case.private["requests"][1]
    assert req["t_send"] == case.private["submit_clock_samples"][req["sample_count"] - 1]["after"]
    assert req["t_send"] - start == pytest.approx(71.030)
    armed = [seconds for op, seconds in case.alarms if op == "submit"][1]
    assert 0 < armed <= cutoff - req["t_send"] < window and case.public["passed"]


def test_watchdog_reserves_cleanup_and_stop_survives_grant_expiry(case, monkeypatch):
    expiry = case.start + timedelta(seconds=115)
    observe = live._Protocol.observe

    def late_evaluation(protocol, q, rows):
        result = observe(protocol, q, rows)
        if q == 1 and "stop" not in case.calls:
            case.now += 21.25
        return result

    monkeypatch.setattr(live._Protocol, "observe", late_evaluation)
    sealed(case, monkeypatch, dispatches=2, expires_utc=expiry.isoformat())
    second = case.private["requests"][1]
    remaining = (expiry - datetime.fromisoformat(second["t_send_utc"])).total_seconds()
    assert remaining == 52.
    assert [armed for op, armed in case.alarms if op == "submit"][1] <= remaining - timing.CLEANUP
    assert datetime.fromisoformat(case.private["t_close_invoke_utc"]) > expiry
    assert not case.public["passed"] and case.public["reconciled"]


def test_completed_l1_sweep_survives_late_overhead_increase(case, monkeypatch):
    case.wall = [29., 51.]
    sealed(case, monkeypatch, dispatches=2)
    final = case.private["requests"][1]["continuation"]
    assert final["floors"]["overhead"] == pytest.approx(24.553024)
    assert final["remaining_s"] == 7. and final["margin_s"] == 1.
    assert case.public["passed"]


@pytest.mark.parametrize("problem", ["wallet", "sessions", "experiments", "positions", "codebase", "short",
                                     "swapped", "oldest", "charge", "refund", "session_id"])
def test_unverified_preflight_never_books(case, monkeypatch, problem):
    if problem == "wallet":
        case.wallet -= 1
    elif problem == "sessions":
        case.active.append(case.opening)
    elif problem == "experiments":
        case.experiments.append(dict(experiment_id="busy"))
    elif problem == "positions":
        case.chamber["positions_verified"] = False
    elif problem == "codebase":
        case.chamber["codebase_version"] = "f" * 40
    elif problem == "short":
        case.history.pop()
    elif problem == "swapped":
        case.history[-2:] = reversed(case.history[-2:])
    elif problem == "oldest":
        case.history[-1]["transaction_id"] = "fabricated"
    elif problem == "session_id":
        case.history[0]["session_id"] = "other"
    else:
        case.history[int(problem == "charge")]["amount"] += 1
    with pytest.raises(REFUSED):
        case.run(monkeypatch)
    assert "open" not in case.calls and not (case.root / "transition-0.json").exists()


@pytest.mark.parametrize("problem", ["wallet", "charge", "refund", "session", "experiment", "retained", "substitute"])
def test_finance_independent_of_optics(case, monkeypatch, problem):
    if problem == "wallet":
        case.wallet_error = 1
    elif problem == "charge":
        case.charge = -119
    elif problem == "refund":
        case.echo_error = 1
    elif problem in ("session", "experiment"):
        case.postflight_activity = problem
    else:
        send = case.reply

        def discontinuous(sender, request):
            if "stop" in case.calls and request.url.startswith(peer.ORIGIN + "transactions"):
                if problem == "retained":
                    case.history[19]["amount"] += 1
                else:
                    case.history[19]["transaction_id"] = "other-id"
            return send(sender, request)

        monkeypatch.setattr(case, "reply", discontinuous)
    result = sealed(case, monkeypatch, dispatches=2, reconciled=False)
    assert not result.public["passed"]
    assert result.public["technical_passed"] and result.public["received"] == 2
    with pytest.raises(REFUSED):
        live.l1_reference(result.out, result.root)


@pytest.mark.parametrize("refund,unused,allowed", [(31, 31., True), (31, 31.000001, False), (32, 32., False)])
def test_no_execution_skew_added_to_refund_ceiling(case, monkeypatch, refund, unused, allowed):
    assert case.lifetime - case.boot - sum(case.wall) == 31.
    case.refund, case.unused = refund, unused
    sealed(case, monkeypatch, dispatches=2, reconciled=allowed, cross_host_skew_s=1.)
    assert case.public["passed"] is allowed


@pytest.mark.parametrize("late", [False, True], ids=["before-invocation", "after-open"])
def test_opening_skew_preserved_at_settlement(case, monkeypatch, late):
    case.offset = case.boot + .05 if late else -.05
    sealed(case, monkeypatch, dispatches=2, cross_host_skew_s=.1)
    anchor = case.private["t_open_utc" if late else "open_checked_utc"]
    delta = case.opening["started_on"] - datetime.fromisoformat(anchor).timestamp()
    assert delta == pytest.approx(.05 if late else -.05, abs=1e-6)
    assert case.public["passed"] and case.billing["matched"]


def test_zero_refund_preserves_stage1_floor(tmp_path, monkeypatch):
    day = run_l1(tmp_path, monkeypatch, refund=0)
    second = Provider(tmp_path, prior=day, start=OPEN + timedelta(days=2))
    assert second.grant["expected_initial_wallet"] == 217 and second.grant["min_wallet_after"] == 97
    second.refund, second.unused = 0, 0.
    sealed(second, monkeypatch, dispatches=6)
    assert second.public["escalation_ready"] and second.billing["wallet_after"] == 97
    for provider in (day, second):
        assert provider.private["postflight_transactions"][1:] == provider.private["preflight_transactions"][:19]


@pytest.mark.parametrize("alarm", [True, False])
@pytest.mark.parametrize("identified", [True, False])
def test_lost_open_handle_stops_once_only_if_proven(case, monkeypatch, alarm, identified):
    case.timeout_open = alarm
    case.lose_handle = not alarm
    if not identified:
        case.charge = -119
    # The missing-handle reply carries timing, so independent recovery is
    # available only for the interruption before that reply was projected.
    proven = alarm and identified
    sealed(case, monkeypatch, dispatches=0, stops=int(proven), reconciled=proven)
    assert case.alarm_fired is alarm and not case.public["passed"]
    assert case.private["recovery_observation"] is not None
    assert bool(case.private["opening_timing"]) is not alarm


@pytest.mark.parametrize("failure,complete", [
    (requests.exceptions.ConnectionError, False), (requests.exceptions.ReadTimeout, False),
    (502, False), (504, False), (requests.exceptions.ConnectionError, True),
])
def test_empty_open_identity_requires_complete_active_session(case, monkeypatch, failure, complete):
    response = peer.http_response

    def lost_opening(sender, request, body, *args, **kwargs):
        if not request.url.endswith("/sessions"):
            return response(sender, request, body, *args, **kwargs)
        # The simulator has booked and charged, but no success headers have been read.
        if not complete:
            case.active = [{k: case.opening[k] for k in ("session_id", "chamber_id")}]
        if not isinstance(failure, int):
            raise failure(peer.CANARY)
        reply = requests.Response()
        reply.status_code, reply.request, reply.url = failure, request, request.url
        reply._content, reply._content_consumed = b'{"message":"gateway error"}', True
        return reply

    monkeypatch.setattr(peer, "http_response", lost_opening)
    sealed(case, monkeypatch, dispatches=0, stops=int(complete), reconciled=complete)
    assert case.private["opening_identity"] == {} and not case.private["opening_timing"]
    assert case.public["opening_uncertain"] and not case.public["passed"]
    assert case.private.get("cleanup_session_id") == (case.opening["session_id"] if complete else None)
    observed = case.private["recovery_observation"]
    assert not observed["errors"] and len(observed["fresh_transactions"]) == 1
    assert observed["fresh_transactions"][0]["session_id"] == case.opening["session_id"]
    if not complete:
        assert observed["active_sessions"] == case.active


def test_missing_open_id_and_start_cannot_infer_ownership(case, monkeypatch):
    case.lose_handle = case.omit_start = True
    sealed(case, monkeypatch, dispatches=0, stops=0, reconciled=False)
    identity = case.private["opening_identity"]
    assert identity and "session_id" not in identity
    assert "started_on" not in case.private["recovery_observation"]["active_sessions"][0]
    assert case.public["opening_uncertain"] and not case.public["passed"]


@pytest.mark.parametrize("config,matched", [("standard", True), ("other", False)])
def test_partial_open_identity_must_agree_with_active_session(case, monkeypatch, config, matched):
    response = peer.http_response
    identity = dict(chamber_config=config, config_version=1.1)

    def partial(sender, request, body, *args, **kwargs):
        if request.url.endswith("/sessions"):
            body = json.dumps(dict(session=identity)).encode()
        return response(sender, request, body, *args, **kwargs)

    monkeypatch.setattr(peer, "http_response", partial)
    sealed(case, monkeypatch, dispatches=0, stops=int(matched), reconciled=matched)
    assert case.private["opening_identity"] == identity and not case.private["opening_timing"]


@pytest.mark.parametrize("error", ["LabError", "TimeoutError"])
def test_lost_open_recovery_with_wrapped_timeout_or_numeric_version(case, monkeypatch, error):
    if error == "TimeoutError":
        case.opening["config_version"] = 1.1
        case.timeout_open = True
    else:
        reply = case.reply

        def lost_response(sender, request):
            response = reply(sender, request)
            if case.calls[-1] == "open":
                response.close()
                # Let the stock SDK wrap the Requests exception after session creation.
                raise requests.exceptions.ReadTimeout(peer.CANARY)
            return response

        monkeypatch.setattr(case, "reply", lost_response)
    sealed(case, monkeypatch, dispatches=0, stops=1)
    assert case.alarm_fired is (error == "TimeoutError")
    assert case.private["interruption"]["diagnostic"]["error_class"] == error
    assert case.private["opening_identity"] == {"session_id": None} and not case.private["opening_timing"]
    assert case.private["cleanup_session_id"] == case.opening["session_id"]
    assert case.billing["matched"] and not case.public["passed"]


@pytest.mark.parametrize("q", [0, 1])
def test_sigalrm_interrupts_each_l1_request(case, monkeypatch, q):
    case.timeout = q
    sealed(case, monkeypatch, dispatches=q + 1)
    assert case.alarm_fired and case.public["received"] == q and not case.public["passed"]
    assert case.calls[-3:] == ["stop", "account", "history"]


@pytest.mark.parametrize("failure", ["chunk", "fixed", "gzip", "malformed_chunk"])
def test_partial_http_bytes_quarantined_without_retry(case, monkeypatch, failure):
    if failure in ("chunk", "malformed_chunk"):
        case.chunk_end[0] = b"\r" if failure == "chunk" else b"XX"
    else:
        case.cut, case.gzip = 0, failure == "gzip"
    sealed(case, monkeypatch, dispatches=1)
    assert not case.public["passed"] and not (case.out / "raw_sdk_response_req0.csv").exists()
    part, = peer.read(case.out / "raw_sdk_response_req0_quarantine.json")["csv_parts"]
    assert part["raw_csv_utf8"] == case.parts[0]
    assert part["raw_csv_sha256"] == sha256(case.parts[0].encode()).hexdigest()
    assert not case.private["requests"][0]["schema"]["envelope_complete"]


@pytest.mark.parametrize("received", [1024, 12500, 45000, "header", "row", "last", "fixed"])
def test_mid_chunk_truncation_retains_exact_csv_prefix(case, monkeypatch, received):
    response = peer.http_response
    fixed = received == "fixed"
    if isinstance(received, str):
        lines = case.parts[0].encode().splitlines(keepends=True)
        count = {"header": 1, "row": 41, "last": len(lines), "fixed": 41}[received]
        prefix = b"".join(lines[:count])
        assert prefix.endswith(b"\n")
        received = len(prefix)

    def truncated(sender, request, body, *args, **kwargs):
        if not request.url.endswith("/instructions"):
            return response(sender, request, body, *args, **kwargs)
        # Use the stock HTTP parser and replace only its unread body.
        end = body.index(case.parts[0].encode()) + received
        if fixed:
            reply = response(sender, request, body, *args, **kwargs)
            stream = reply.raw._fp.fp
            stream.truncate(stream.tell() + end)
            return reply
        reply = response(sender, request, body, *args, **dict(kwargs, chunk_end=b""))
        stream = reply.raw._fp.fp
        start = stream.tell()
        size = len(body) if received == 1024 else 10240
        for pos in range(0, end, size):
            chunk = body[pos:pos + size]
            stream.write(f"{len(chunk):x}\r\n".encode())
            stream.write(chunk[:end - pos])
            if pos + size < end:
                stream.write(b"\r\n")
        stream.truncate()
        stream.seek(start)
        return reply

    monkeypatch.setattr(peer, "http_response", truncated)
    sealed(case, monkeypatch, dispatches=1)
    assert not case.public["passed"]
    part, = peer.read(case.out / "raw_sdk_response_req0_quarantine.json")["csv_parts"]
    prefix = case.parts[0].encode()[:received]
    assert len(prefix) == received and part["raw_csv_utf8"].encode() == prefix
    assert part["raw_csv_byte_length"] == received
    assert part["raw_csv_sha256"] == sha256(prefix).hexdigest()


@pytest.mark.parametrize("coding,wbits", [("gzip", 31), ("x-gzip", 31),
                                          ("deflate", zlib.MAX_WBITS), ("deflate", -zlib.MAX_WBITS)])
@pytest.mark.parametrize("cut", ["first-kib", "last-byte", "multi"])
def test_compressed_chunk_truncation_retains_decoded_csv_prefix(case, monkeypatch, coding, wbits, cut):
    response = peer.http_response
    expected = None

    def truncated(sender, request, body, content_type="application/json", **kwargs):
        nonlocal expected
        if not request.url.endswith("/instructions"):
            return response(sender, request, body, content_type, **kwargs)
        encoded = zlib.compress(body, wbits=wbits)
        end = {"first-kib": 1024, "last-byte": len(encoded) - 1, "multi": len(encoded) - 3}[cut]
        csv = case.parts[0].encode()
        start = body.index(csv)
        recovered = zlib.decompressobj(wbits).decompress(encoded[:end])
        expected = recovered[start:start + len(csv)]
        assert expected and csv.startswith(expected)
        head = (f"HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Encoding: {coding}\r\n"
                "Connection: close\r\nTransfer-Encoding: chunked\r\n\r\n")
        stream = BytesIO()
        stream.write(head.encode())
        pos = 0
        # Split the decoder header and deliver a decoded prefix before the failing chunk.
        if cut == "multi":
            for stop in (1, 1024, 2048):
                assert stop < end
                stream.write(f"{stop - pos:x}\r\n".encode() + encoded[pos:stop] + b"\r\n")
                pos = stop
        stream.write(f"{len(encoded) - pos:x}\r\n".encode() + encoded[pos:end])
        stream.seek(0)
        parser = HTTPResponse(SimpleNamespace(makefile=lambda _: stream), method=request.method)
        parser.begin()
        raw = urllib3.response.HTTPResponse(
            body=parser, original_response=parser, status=200, preload_content=False,
            decode_content=False, headers=dict(parser.getheaders()))
        return sender.build_response(request, raw)

    monkeypatch.setattr(peer, "http_response", truncated)
    sealed(case, monkeypatch, dispatches=1)
    assert not case.public["passed"] and not case.private["requests"][0]["schema"]["envelope_complete"]
    part, = peer.read(case.out / "raw_sdk_response_req0_quarantine.json")["csv_parts"]
    assert part["raw_csv_utf8"].encode() == expected
    assert part["raw_csv_byte_length"] == len(expected)
    assert part["raw_csv_sha256"] == sha256(expected).hexdigest()


def test_intact_chunked_gzip_round_trip(case, monkeypatch):
    case.gzip = True
    case.chunk_end = [b"\r\n0\r\n\r\n"] * 2
    sealed(case, monkeypatch, dispatches=2)
    assert case.public["passed"] and case.public["replay_passed"]
    for q, csv in enumerate(case.parts):
        assert (case.out / f"raw_sdk_response_req{q}.csv").read_bytes() == csv.encode()


@pytest.mark.parametrize("coding,wbits,count", [
    (None, None, 1), (None, None, 41), (None, None, None),
    ("gzip", 31, 111), ("deflate", zlib.MAX_WBITS, 111),
])
def test_close_delimited_eof_retains_trailing_csv_newline(case, monkeypatch, coding, wbits, count):
    response = peer.http_response
    lines = case.parts[0].encode().splitlines(keepends=True)
    prefix = b"".join(lines[:count])
    assert prefix.endswith(b"\n")

    def close_delimited(sender, request, body, content_type="application/json", **kwargs):
        if not request.url.endswith("/instructions"):
            return response(sender, request, body, content_type, **kwargs)
        end = body.index(case.parts[0].encode()) + len(prefix)
        partial = body[:end]
        payload = zlib.compress(partial, wbits=wbits) if coding else partial
        extra = f"Content-Encoding: {coding}\r\n" if coding else ""
        head = f"HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n{extra}Connection: close\r\n\r\n"
        stream = BytesIO(head.encode() + payload)
        parser = HTTPResponse(SimpleNamespace(makefile=lambda _: stream), method=request.method)
        parser.begin()
        raw = urllib3.response.HTTPResponse(
            body=parser, original_response=parser, status=200, preload_content=False,
            decode_content=False, headers=dict(parser.getheaders()))
        return sender.build_response(request, raw)

    monkeypatch.setattr(peer, "http_response", close_delimited)
    sealed(case, monkeypatch, dispatches=1)
    assert not case.public["passed"] and case.billing["matched"]
    part, = peer.read(case.out / "raw_sdk_response_req0_quarantine.json")["csv_parts"]
    assert part["raw_csv_utf8"].encode() == prefix
    assert part["raw_csv_byte_length"] == len(prefix)
    assert part["raw_csv_sha256"] == sha256(prefix).hexdigest()


@pytest.mark.parametrize("operation", ["write", "partial_write", "readback"])
def test_capture_io_failure_seals_reconciled_failure(case, monkeypatch, operation, capsys):
    name = "raw_sdk_response_req0.csv"
    hook = "_read_at" if operation == "readback" else "_write_at"
    original = getattr(live, hook)
    fired = False

    def fail_once(fd, filename, *args, **kwargs):
        nonlocal fired
        if filename == name and not fired:
            fired = True
            if operation == "partial_write":
                original(fd, filename, args[0][:1024])
            raise OSError(peer.CANARY)
        return original(fd, filename, *args, **kwargs)

    monkeypatch.setattr(live, hook, fail_once)
    sealed(case, monkeypatch, dispatches=1)
    assert fired and case.calls[-3:] == ["stop", "account", "history"]
    req, = case.private["requests"]
    assert req["response_received"] and not req["capture_persisted"] and not req["csv_roundtrip_verified"]
    assert req["capture_io_error"] == case.private["local_errors"]["capture_req0"] == "OSError"
    assert all(case.public[field] is False for field in
               ("technical_passed", "rehearsal_gates_passed", "replay_passed", "passed"))
    assert case.billing["matched"] and [e["event"] for e in case.events()[-2:]] == ["capture_failed", "closed"]
    assert not peer.read(case.out / "v3_evaluation.json")["passed"]
    assert all((case.root / path).is_file() for path in ("transition-1.json", "transition-1.committed"))
    manifest = peer.read(case.out / "v3_custody_manifest.json")
    assert req["raw_filename"] is req["raw_sdk_sha256"] is None
    if operation == "write":
        assert name not in manifest["sha256"] and not (case.out / name).exists()
        main = runpy.run_path(str(CLI))["main"]
        assert main(["--verify-bundle", "--grant", str(case.path)]) == 0
        assert json.loads(capsys.readouterr().out) == case.public
    else:
        expected = case.parts[0].encode()
        if operation == "partial_write":
            expected = expected[:1024]
        assert (case.out / name).read_bytes() == expected
        assert manifest["sha256"][name] == sha256(expected).hexdigest()
    path = case.out / ("v3_billing_reconciliation.json" if operation == "write" else name)
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(REFUSED):
        live.verify_v3_sealed_bundle(case.out, case.root)
    path.write_bytes(raw)
    assert live.verify_v3_sealed_bundle(case.out, case.root) == case.public


@pytest.mark.parametrize("fault", ["counter", "lossy", "duplicate", "motor", "missing"])
def test_lossless_csv_required_before_continuation(case, monkeypatch, fault):
    lines = case.parts[0].splitlines()
    names, values = lines[0].split(","), lines[2].split(",")
    if fault == "counter":
        values[names.index("counter")] = "1.00000000000000000001"
    elif fault == "lossy":
        values[names.index("current_led_2_ir")] = "-0.0148561000823974611"
    elif fault == "duplicate":
        names[0] = names[1]
    elif fault == "motor":
        values[names.index("pol_1")] = "-1.912399"
    else:
        lines.pop()
    lines[0], lines[2] = ",".join(names), ",".join(values)
    case.parts[0] = "\n".join(lines) + "\n"
    sealed(case, monkeypatch, dispatches=1)
    assert not case.public["passed"]
    part, = peer.read(case.out / "raw_sdk_response_req0_quarantine.json")["csv_parts"]
    assert part["raw_csv_utf8"] == case.parts[0]


def test_strict_observed_request_limit(case, monkeypatch):
    case.wall[0] = 54.
    sealed(case, monkeypatch, dispatches=1)
    assert not case.public["passed"]


@pytest.mark.parametrize("q,label", [(0, "open"), (1, "align/return"), (3, "probe/return"), (4, "probe/diagnostic")])
def test_gate_failure_interdicts_next_dispatch(rehearsal, monkeypatch, q, label):
    for row in rehearsal.rows:
        if row["label"] == label:
            # Keep raw center health intact. Select a tail residual above .010.
            row["vis_3"] = 0. if q == 4 else row["vis_3"] + 10.
    rehearsal.parts[q] = rehearsal.csv(q)
    sealed(rehearsal, monkeypatch, dispatches=q + 1)
    assert len(rehearsal.batch_logs) == q + 1
    assert not rehearsal.public["passed"] and not rehearsal.public["escalation_ready"]
    names = [e["event"] for e in rehearsal.events()]
    assert "action_committed" not in names and names.count("public_release") == int(q > 1)
    if q == 0:
        assert "q0_gate" in names


@pytest.mark.parametrize("q,label", [
    (0, "open"), (1, "align/return"), (1, "align/prefix_anchor"), (1, "align/prefix"),
    (2, "align/service_anchor"), (2, "align/service1"), (2, "align/service12"),
    (3, "probe/prefix"), (4, "probe/macro_anchor"), (4, "probe/diagnostic"), (4, "probe/restore"),
    (5, "probe/service12"), (5, "final/return"),
])
def test_individual_residual_blocks_publication_and_continuation(rehearsal, monkeypatch, q, label):
    row = next(r for r in rehearsal.rows if r["label"] == label)
    # Corrupt one illuminated row, outside the final four in each neutral burst.
    row["vis_3"] -= 40.
    if label == "probe/diagnostic":
        assert row["vis_3"] == 367.
    rehearsal.parts[q] = rehearsal.csv(q)
    sealed(rehearsal, monkeypatch, dispatches=q + 1)
    req = rehearsal.private["requests"][-1]
    assert not req["audit"]["passed"] and "continuation" not in req
    assert req["audit"]["individual_failures"] == [f"{q}/{label}/0: individual count error"]
    names = [e["event"] for e in rehearsal.events()]
    assert names.count("public_release") == int(q > 1) + int(q > 4)
    assert names.count("action_committed") == int(q > 4)
    assert not rehearsal.public["passed"] and not rehearsal.public["technical_passed"]


@pytest.mark.parametrize("q", [0, 2, 4, 5])
def test_interrupted_lock_never_retries(rehearsal, monkeypatch, q):
    rehearsal.timeout = q
    sealed(rehearsal, monkeypatch, dispatches=q + 1)
    assert rehearsal.alarm_fired and not rehearsal.public["escalation_ready"]
    assert sum(e["event"] == "action_committed" for e in rehearsal.events()) == int(q == 5)


@pytest.mark.parametrize("action,predicted", [(-332, "A+"), (332, "A-")])
def test_q5_timeout_preserves_committed_diagnosis(tmp_path, monkeypatch, action, predicted):
    prior = run_l1(tmp_path, monkeypatch)
    lock = Provider(tmp_path, prior=prior, start=OPEN + timedelta(days=2), action=action)
    lock.timeout = 5
    sealed(lock, monkeypatch, dispatches=6)
    assert lock.alarm_fired and not lock.public["passed"] and lock.public["committed_action"] == action
    assert [e["request"] for e in lock.events() if e["event"] == "action_committed"] == [4]
    evaluation = peer.read(lock.out / "v3_evaluation.json")
    assert not evaluation["complete"]
    for report in (lock.public, evaluation):
        assert report["predicted_state"] == predicted and report["expected_state"] == "A+"
        assert report["diagnostic_correct"] is (predicted == "A+")


def test_verified_l1_reference_and_new_page_required(rehearsal, monkeypatch):
    for key in ("l1_receipt_sha256", "l1_postflight_ids_sha256", "l1_close_utc",
                "l1_open_last4_mean_e", "l1_wallet_after"):
        grant = rehearsal.grant.copy()
        bad = {"l1_close_utc": OPEN.isoformat(), "l1_open_last4_mean_e": .005, "l1_wallet_after": 224}
        grant[key] = bad.get(key, "0" * 64)
        if key == "l1_wallet_after":
            grant.update(expected_initial_wallet=224, min_wallet_after=104)
        original = rehearsal.grant
        with pytest.raises(REFUSED):
            rehearsal.run(monkeypatch, **grant)
        rehearsal.grant = original
        assert not rehearsal.adapters
    rehearsal.history[-1]["transaction_id"] = "fabricated"
    with pytest.raises(REFUSED):
        rehearsal.run(monkeypatch)
    assert "open" not in rehearsal.calls


def test_l2_rejects_retained_amount_change_at_fixed_page_ids(rehearsal, monkeypatch):
    rehearsal.history[-1]["amount"] += 1
    assert ids_pin(rehearsal.history) == rehearsal.grant["l1_postflight_ids_sha256"]
    with pytest.raises(REFUSED):
        rehearsal.run(monkeypatch)
    assert "open" not in rehearsal.calls and not (rehearsal.root / "transition-0.json").exists()


def test_host_limits_and_sealed_l1_close(rehearsal):
    base = rehearsal.grant
    close = datetime.fromisoformat(base["l1_close_utc"])
    for host in (1., 2.):
        live.validate_v3_grant(peer.signed(base, host_allowance_s=host), now_utc=rehearsal.start)
    for host in (.999999, 2.000001):
        with pytest.raises(REFUSED):
            live.validate_v3_grant(peer.signed(base, host_allowance_s=host), now_utc=rehearsal.start)
    for seconds in (86399, 86400):
        now = close + timedelta(seconds=seconds)
        grant = peer.signed(base, host_ntp_sync_evidence=dict(base["host_ntp_sync_evidence"], observed_utc=now.isoformat()))
        if seconds == 86400:
            live.validate_v3_grant(grant, now_utc=now)
        else:
            with pytest.raises(REFUSED):
                live.validate_v3_grant(grant, now_utc=now)


@pytest.mark.parametrize("event,dispatches", [
    ("dispatch", 0), ("raw_sealed", 1), ("q0_gate", 1), ("return_validated", 2),
    ("public_release", 2), ("action_committed", 5), ("closed", 6),
])
def test_event_append_failure_seals_exact_prefix(rehearsal, monkeypatch, event, dispatches):
    append = live.b2._write_event
    log = rehearsal.out / "events.jsonl"
    prefix = None

    def fail_once(fd, item):
        nonlocal prefix
        assert prefix is None, "No appends may follow the failed event"
        if item["event"] == event:
            prefix = log.read_bytes()
            raise OSError(peer.CANARY)
        append(fd, item)

    monkeypatch.setattr(live.b2, "_write_event", fail_once)
    sealed(rehearsal, monkeypatch, dispatches=dispatches)
    record = rehearsal.private
    assert record["event_log_truncated"] is True
    assert record["local_errors"] == {f"event_append_{event}": "OSError"}
    assert record["breach"] == (None if event == "closed" else "event_log")
    assert log.read_bytes() == prefix and prefix.endswith(b"\n")
    assert rehearsal.calls[-3:] == ["stop", "account", "history"] and rehearsal.billing["matched"]
    assert all(rehearsal.public[field] is False for field in
               ("technical_passed", "replay_passed", "escalation_ready", "passed"))
    assert (rehearsal.root / "transition-1.committed").is_file()
    if event == "action_committed":
        manifest = peer.read(rehearsal.out / "v3_custody_manifest.json")
        assert all(data["committed_action"] is None for data in (record, rehearsal.public, manifest))
        assert len(rehearsal.batch_logs) == spec.v3_l2_probe_service_index(False)
        assert rehearsal.events()[-1]["event"] == "public_release"
        assert len(manifest["compatible_plans"]) == 3
    if event == "public_release":
        assert not record["public_trace"]
    if event == "closed":
        assert record["committed_action"] == -332
        # Even a shorter whole-line prefix cannot impersonate the failed close.
        log.write_bytes(b"".join(prefix.splitlines(keepends=True)[:-1]))
        with pytest.raises(ValueError, match="changed V3 event log"):
            live.verify_v3_sealed_bundle(rehearsal.out, rehearsal.root)
        log.write_bytes(prefix)


@pytest.mark.parametrize("partial", [True, False])
def test_failed_event_flush_preserves_previous_lines(case, monkeypatch, partial):
    append = live.b2._write_event

    def fail_flush(fd, item):
        if item["event"] == "raw_sealed":
            line = b.canonical(item) + b"\n"
            b1._write_at(fd, "events.jsonl", line[:17] if partial else line, append=True)
            raise OSError(peer.CANARY)
        append(fd, item)

    monkeypatch.setattr(live.b2, "_write_event", fail_flush)
    sealed(case, monkeypatch, dispatches=1)
    assert [item["event"] for item in case.events()] == ["intent", "dispatch"]
    assert case.billing["matched"] and not case.public["passed"]


@pytest.mark.parametrize("file", ["events.jsonl", "v3_custody_manifest.json", "transition-1.json", "v3_public.json"])
def test_inconsistent_readback_prevents_acknowledgment(case, monkeypatch, file):
    write = live._write_at
    marker = case.root / "transition-1.committed"

    def corrupt_after_transition(fd, name, data):
        assert name != marker.name, "A failed readback must never publish the acknowledgment"
        write(fd, name, data)
        if name == "transition-1.json":
            path = (case.root if file == name else case.out) / file
            path.write_bytes(path.read_bytes() + b" ")

    monkeypatch.setattr(live, "_write_at", corrupt_after_transition)
    with pytest.raises(ValueError, match="changed V3|changed pending V3|V3 result"):
        case.run(monkeypatch)
    assert (case.root / "transition-1.json").is_file() and not marker.exists()
    assert case.calls.count("stop") == 1 and peer.read(case.out / "v3_billing_reconciliation.json")["matched"]
    with pytest.raises(ValueError, match="changed authority"):
        live.verify_v3_sealed_bundle(case.out, case.root)


def test_tamper_checks_and_no_second_booking(tmp_path, monkeypatch, capsys):
    l1, l2 = run_chain(tmp_path, monkeypatch)
    verify = live.verify_v3_sealed_bundle
    args = ["--verify-bundle", "--grant", str(l2.path), "--campaign-dir", str(l2.root),
            "--output-dir", str(l2.out), "--block", L2]
    main = runpy.run_path(str(CLI))["main"]
    assert main(args) == 0 and json.loads(capsys.readouterr().out) == l2.public
    calls = list(l2.calls)
    with pytest.raises(REFUSED):
        l2.run(monkeypatch)
    assert l2.calls == calls
    capture = l2.out / "raw_sdk_response_req4.csv"
    moved = capture.rename(tmp_path / capture.name)
    with pytest.raises(ValueError, match="file inventory"):
        verify(l2.out, l2.root)
    moved.rename(capture)
    for path in [l2.out / name for name in (
        "v3_grant_copy.json", "v3_private.json", "v3_public.json", "events.jsonl", "raw_sdk_response_req4.csv",
        "v3_custody_manifest.json", "v3_evaluation.json", "v3_billing_reconciliation.json"
    )] + [l2.root / name for name in peer.TRANSITIONS] + [l1.out / "raw_sdk_response_req0.csv"]:
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(REFUSED):
            verify(l2.out, l2.root)
        path.write_bytes(original)
    for path in (l2.root, l2.out, l2.root / peer.TRANSITIONS[0], l2.out / "v3_public.json"):
        mode = S_IMODE(path.stat().st_mode)
        path.chmod(mode | 0o040)
        with pytest.raises(REFUSED):
            verify(l2.out, l2.root)
        path.chmod(mode)
    assert verify(l2.out, l2.root) == l2.public


@pytest.mark.parametrize("q", [0, 1])
def test_l1_partial_failure_never_becomes_passing_day(case, monkeypatch, q):
    for row in case.rows:
        if row["request"] == q and row["label"].endswith("/-50.7375/N/cell"):
            row["vis_3"] += 10.
    case.parts[q] = case.csv(q)
    sealed(case, monkeypatch, dispatches=q + 1)
    assert not case.public["passed"] and not case.public["escalation_ready"]
    with pytest.raises(REFUSED):
        live.l1_reference(case.out, case.root)


def test_l2_reference_reverified_after_custody_change(rehearsal, monkeypatch):
    path = Path(rehearsal.grant["l1_output_dir"]) / "v3_public.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(REFUSED):
        rehearsal.run(monkeypatch)
    assert not rehearsal.adapters


def test_actual_clock_tightens_cumulative_host_allowance(case, monkeypatch):
    observe = live._Protocol.observe

    def delayed(protocol, q, rows):
        result = observe(protocol, q, rows)
        if q == 0:
            case.now += 1.001
        return result

    monkeypatch.setattr(live._Protocol, "observe", delayed)
    sealed(case, monkeypatch, dispatches=1)
    assert not case.public["technical_passed"]


def test_timing_floor_blocks_expensive_continuation(case, monkeypatch):
    # Request zero consumes less than 54 seconds. Its overhead estimate alone now precludes request one.
    case.wall[0] = 43.
    sealed(case, monkeypatch, dispatches=1)
    assert not case.public["technical_passed"]


def test_session_deadline_can_be_tighter_than_the_planning_cap(case, monkeypatch):
    case.lifetime = 90.
    sealed(case, monkeypatch, dispatches=0)
    assert not case.public["technical_passed"]


def test_l2_finance_independent_of_valid_rehearsal(rehearsal, monkeypatch):
    rehearsal.wallet_error = 1
    sealed(rehearsal, monkeypatch, dispatches=6, reconciled=False)
    public = rehearsal.public
    assert public["technical_passed"] and public["rehearsal_gates_passed"] and public["diagnostic_correct"]
    assert public["replay_passed"] and not public["escalation_ready"]


@pytest.mark.parametrize("field", ["codebase_version", "config_version", "duration_seconds", "started_on", "expires_on"])
def test_open_timeout_without_full_recovery_evidence_cannot_stop(case, monkeypatch, field):
    case.timeout_open = True
    reply = case.reply

    def incomplete(sender, request):
        if "open" in case.calls and request.url.endswith("/account"):
            case.active[0].pop(field, None)
        return reply(sender, request)

    monkeypatch.setattr(case, "reply", incomplete)
    sealed(case, monkeypatch, dispatches=0, stops=0, reconciled=False)
    assert case.alarm_fired and case.public["opening_uncertain"] and not case.public["passed"]


def test_final_optical_failure_is_replayed_independently_of_finance(rehearsal, monkeypatch):
    for row in rehearsal.rows:
        # Keep each error below .040 while shifting the aggregate K=12 contrast.
        if row["label"].startswith("probe/service") and row["label"] != "probe/service_anchor":
            row["vis_3"] += 20.
    rehearsal.parts[5] = rehearsal.csv(5)
    sealed(rehearsal, monkeypatch, dispatches=6)
    result = rehearsal.public
    assert result["technical_passed"] and result["diagnostic_correct"] and result["replay_passed"]
    assert not result["rehearsal_gates_passed"] and not result["escalation_ready"]
    assert "K=12: locked contrast audit" in peer.read(rehearsal.out / "v3_evaluation.json")["failures"]


@pytest.mark.parametrize("commit", [
    "", "a" * 39, "a" * 41, "A" * 40, "g" * 40, None,
    b1.REVIEWED_OFFLINE_COMMIT, live.b2.ACCEPTED_B1_R2_COMMIT, live.b2.B2_ATTEMPT_1_COMMIT,
    live.b2.TURN57_B2_R2_110S_COMMIT, "beacff2c2152bff266bb3ddc2a53f03cba78fc3c",
    "34780a1d8898c9e86b739539129ca29c8fc67fbc",
])
def test_grant_rejects_missing_invalid_and_historical_commits(commit):
    grant = peer.signed(fixture_grant(L1, OPEN), approved_transport_commit=commit)
    with pytest.raises(ValueError, match="unapproved V3 revision"):
        live.validate_v3_grant(grant, now_utc=OPEN)


def test_transport_commit_binds_head_and_all_five_blobs(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Offline", "-c", "user.email=test@example.invalid",
                                        "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null", *args],
                                       cwd=tmp_path, stderr=subprocess.DEVNULL).decode().strip()

    root = tmp_path / "Hegel Machine"
    for name in live._CODE:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes((ROOT / name).read_bytes())
    monkeypatch.setattr(live, "ROOT", root)
    git("init", "-q")
    git("commit", "--allow-empty", "-qm", "Empty baseline")
    grant = peer.signed(fixture_grant(L1, OPEN), approved_transport_commit=git("rev-parse", "HEAD"))
    with pytest.raises(ValueError, match="cannot verify"):
        live._verify_transport_commit(grant)
    git("add", "Hegel Machine")
    git("commit", "-qm", "Reviewed offline fixture")
    assert git("status", "--porcelain") == ""
    with pytest.raises(ValueError, match="unapproved V3 checkout"):
        live._verify_transport_commit(grant)
    grant = peer.signed(grant, approved_transport_commit=git("rev-parse", "HEAD"))
    live.validate_v3_grant(grant, now_utc=OPEN)
    live._verify_transport_commit(grant)
    for name in live._CODE:
        path = root / name
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        changed = peer.signed(grant, v3_code_sha256=live.compute_v3_code_hashes())
        with pytest.raises(ValueError, match="differs from approved"):
            live._verify_transport_commit(changed)
        path.write_bytes(original)
        with pytest.raises(ValueError, match="differs from approved"):
            live._verify_transport_commit(changed)
    live._verify_transport_commit(grant)


def test_checkout_required_before_provider_but_not_historical_readback(case, monkeypatch):
    def reject(grant):
        raise ValueError("unapproved V3 checkout")

    with monkeypatch.context() as patch:
        patch.setattr(live, "_verify_transport_commit", reject)
        with pytest.raises(ValueError, match="unapproved V3 checkout"):
            case.run(patch)
        assert not case.adapters and not case.calls
    sealed(case, monkeypatch, dispatches=2)
    monkeypatch.setattr(live, "_verify_transport_commit", reject)
    assert live.verify_v3_sealed_bundle(case.out, case.root) == case.public


@pytest.mark.parametrize("second", ["", "unknown", "stratum_a"])
def test_l1_requires_concrete_distinct_contexts(second):
    grant = fixture_grant(L1, OPEN, paired_context_draw=dict(l1_stratum="stratum_a", l2_stratum=second))
    with pytest.raises(ValueError, match="paired V3 context"):
        live.validate_v3_grant(grant, now_utc=OPEN)


def test_l2_binds_complementary_context_and_common_calendar(rehearsal):
    grant = rehearsal.grant
    l1 = peer.read(Path(grant["l1_output_dir"]) / "v3_grant_copy.json")
    assert set(l1["pre_access_context"].values()) == {"unknown"}
    pair = l1["randomization_commitment"]["paired_context_draw"]
    assert pair == grant["l1_paired_context_draw"] == grant["randomization_commitment"]["paired_context_draw"]
    assert grant["l1_calendar_policy_sha256"] == b.digest(l1["calendar_policy"])
    repeated = fixture_grant(L2, rehearsal.start, predecessor=grant, target_context_stratum=pair["l1_stratum"])
    with pytest.raises(ValueError, match="paired V3 context"):
        live.validate_v3_grant(repeated, now_utc=rehearsal.start)
    swapped = dict(l1_stratum="stratum_b", l2_stratum="stratum_a")
    forged = fixture_grant(L2, rehearsal.start, predecessor=grant, paired_context_draw=swapped)
    forged = peer.signed(forged, l1_paired_context_draw=swapped,
                         pre_access_context=dict(forged["pre_access_context"], context_stratum="stratum_a"))
    live.validate_v3_grant(forged, now_utc=rehearsal.start)
    with pytest.raises(ValueError, match="changed L1 receipt"):
        live._predecessor(forged)
    for changes in (dict(qualifying_windows=["stratum_b"]), dict(ambiguous_context_precedence="stratum_b"),
                    dict(calendar_stop_utc=grant["expires_utc"])):
        policy = dict(grant["calendar_policy"], **changes)
        altered = peer.signed(grant, calendar_policy=policy)
        with pytest.raises(ValueError, match="calendar policy"):
            live.validate_v3_grant(altered, now_utc=rehearsal.start)
        # Even rewriting both fields cannot change the predecessor receipt.
        forged = peer.signed(altered, l1_calendar_policy_sha256=b.digest(policy))
        live.validate_v3_grant(forged, now_utc=rehearsal.start)
        with pytest.raises(ValueError, match="changed L1 receipt"):
            live._predecessor(forged)


def test_l1_reference_binds_each_methods_opening_tail(rehearsal):
    grant = rehearsal.grant
    day = peer.read(Path(grant["l1_output_dir"]) / "v3_evaluation.json")
    tails = grant["l1_open_last4_mean_e_by_method"]
    assert tails == day["open_last4_mean_e_by_method"] and tails["M2_roll16"] == grant["l1_open_last4_mean_e"]
    for method in tails:
        altered = peer.signed(grant, l1_open_last4_mean_e_by_method=dict(tails, **{method: .005}))
        if method == "M2_roll16":
            with pytest.raises(ValueError, match="invalid L1 opening tails"):
                live.validate_v3_grant(altered, now_utc=rehearsal.start)
        else:
            live.validate_v3_grant(altered, now_utc=rehearsal.start)
            with pytest.raises(ValueError, match="changed L1 receipt"):
                live._predecessor(altered)


def test_turn61_k7_planning_precision():
    # The archived checker uses the unrounded macro durations and device motion.
    benefit = .5 * (math.sin(math.radians(b.deg(b.D)))**2 - math.sin(math.radians(b.deg(b.D-b.B)))**2)
    motion = .5 * b.deg(b.B) * timing.BASE.motion
    short, long = [(7 * benefit - b.GAMMA * (duration + motion)) / 16
                   for duration in (.8439178155022091, 1.563023772501765)]
    assert (f"{short:+.4f}", f"{short:+.6f}", f"{long:+.4f}") == ("+0.0291", "+0.029148", "-0.0340")
    note = (ROOT / "docs/track_b/PREREGISTRATION_TRACKB_MK2_V3.md").read_text(encoding="utf-8")
    assert all(value in note.replace("−", "-") for value in ("+0.0291", "+0.029148", "-0.0340", "+0.0292"))
