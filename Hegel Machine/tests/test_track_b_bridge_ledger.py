"""Offline bridge custody, ordering, day separation and synthetic gross debits."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from hegel_machine.track_b import bridge_b255 as bridge, bridge_ledger as book
from hegel_machine.track_b.bridge_eval import evaluate_day, evaluate_days, load_knots
from hegel_machine.track_b.bridge_replay import fixture_timing, interruption_event, replay, request_envelopes

DAY = datetime(2026, 12, 20, 10, tzinfo=UTC)
CAPS = (90, 110, 110, 90)


@pytest.fixture
def ledger():
    if not (book.PILOT_DIR / "closures/p0_optical_closure_v1.json").exists():
        pytest.skip("Requires private P0 closure and mirrors")
    return book.build_ledger()


@pytest.fixture
def directory():
    parent = book.PILOT_DIR / "bridge_b255"
    assert parent.resolve() == parent
    parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=parent) as path:
        yield Path(path)


@pytest.fixture
def journal(directory, ledger):
    return book.DryRunJournal(directory, ledger, book.order_commitment(ledger, 20261220))


def test_ledger_pins_sources_and_preserves_all_holds(ledger):
    assert ledger["bridge_protocol"] == "TRACKB-BRIDGE-B255-v1"
    assert ledger["status"] == "inactive" and ledger["authorized"] is False
    for key in ("permitted_gross", "gross_reserved", "attempts", "retries", "purchases"):
        assert type(ledger[key]) is int and ledger[key] == 0
    assert [ledger[k] for k in ("max_bookable_gross", "funded_envelope", "contingency_credits",
                                "outside_envelope_credits", "expected_initial_wallet")] == [400, 471, 71, 13, 484]
    assert ledger["blocks"] == {
        f"B{i}": dict(cap=cap, cumulative_cap=sum(CAPS[:i]), wallet_floor=484 - sum(CAPS[:i]))
        for i, cap in enumerate(CAPS, 1)
    }
    for key in ("replenishment", "cross_block_transfer", "auto_chaining", "p0_reset_exemption", "p1_transfer"):
        assert ledger[f"allow_{key}"] is False
    assert ledger["chamber_id"] == "lt-aeon-dlpv" and ledger["sdk_version"] == "1.0.0"
    assert ledger["config"] == "standard" and ledger["config_version"] == "1.1"
    assert ledger["codebase_version"] == "181cb9027176ae615ad878ac1578ea156609f927"
    assert ledger["p0_closure_sha256"] == "67a156f1edb27abd9ee2c9b9dd0cd3342c6a32c12fbbe01d9df42e83e4d8eff3"
    assert ledger["p1_inactive_sha256"] == "1f43a927236fcc50790456e94f8a501c989d09c67e0b4e6a783f0689ce1793d9"
    assert set(ledger["parent_certificates"]) == {"l1", "l2", "transfer"}
    for cert in ledger["parent_certificates"].values():
        content = (book.PILOT_DIR / "certificates" / cert["file"]).read_bytes()
        data = json.loads(content)
        assert cert["file_sha256"] == sha256(content).hexdigest()
        assert cert["certificate_sha256"] == data.pop("certificate_sha256") == bridge.digest(data)
    assert ledger["plan_sha256"] == {name: bridge.digest(plan) for name, plan in bridge.plans().items()}
    assert ledger["source_sha256"]["tests/test_track_b_bridge_ledger.py"] == sha256(Path(__file__).read_bytes()).hexdigest()
    assert ledger == book.build_ledger()
    for value in (False, True, 1, None):
        with pytest.raises(PermissionError):
            book.refuse_live(dict(ledger, authorized=value))


def test_executable_commit_is_a_separate_binding_to_the_actual_bundle(ledger):
    assert ledger["parent_commit"] == "0bcaa7c41de9f480e4ea59ece454966495176613"
    assert "source_commit" not in ledger and "reviewed_commit" not in ledger
    assert ledger["reviewed_commit_bound_externally"] is True
    sources = ledger["source_sha256"]
    assert "src/hegel_machine/track_b/p1_planning.py" in sources
    for relative, key in sources.items():
        assert sha256((book._ROOT / relative).read_bytes()).hexdigest() == key
    assert ledger["executable_bundle_sha256"] == bridge.digest(sources)
    commit = "ab09" * 10
    original = bridge.digest(ledger)
    expected = dict(ledger_sha256=original, parent_commit=ledger["parent_commit"],
                    executable_bundle_sha256=bridge.digest(sources), source_sha256=sources.copy(),
                    reviewed_commit=commit)
    manifest = book.bind_executable_commit(ledger, commit)
    assert manifest == expected == book.bind_executable_commit(ledger, commit)
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert bridge.canonical(manifest) == encoded
    source_key = "src/hegel_machine/track_b/p1_planning.py"
    for proxy, key, value in ((manifest, "reviewed_commit", "0" * 40), (manifest["source_sha256"], source_key, "0" * 64)):
        assert type(proxy) is MappingProxyType
        with pytest.raises(TypeError):
            proxy[key] = value
        with pytest.raises(TypeError):
            dict.__setitem__(proxy, key, value)
        with pytest.raises(AttributeError):
            proxy.update({key: value})
        with pytest.raises(AttributeError):
            proxy.clear()
    # On CPython 3.12 mappingproxy inherits object.__init__, which ignores these arguments.
    manifest.__init__(reviewed_commit="b" * 40)
    manifest["source_sha256"].__init__({source_key: "0" * 64})
    assert bridge.canonical(manifest) == encoded
    assert bridge.digest(manifest) == sha256(encoded).hexdigest()
    with pytest.raises(TypeError):
        bridge.canonical(MappingProxyType({"other": object()}))
    assert bridge.digest(ledger) == original
    for bad in (None, True, commit.upper(), commit[:-1], commit + "0", "g" * 40, commit + "\n"):
        with pytest.raises(ValueError, match="commit"):
            book.bind_executable_commit(ledger, bad)
    sources.clear()
    assert manifest == expected
    with pytest.raises(ValueError, match="binding"):
        book.bind_executable_commit(ledger, commit)


def test_changed_funding_order_and_custody_refused(ledger, directory, monkeypatch):
    damaged = deepcopy(ledger)
    damaged["blocks"]["B1"]["cap"] += 1
    for changed in (damaged, dict(ledger, funded_envelope=472), dict(ledger, authorized=True),
                    dict(ledger, purchases=False), dict(ledger, allow_replenishment=True)):
        with pytest.raises(ValueError, match="ledger"):
            book.DryRunJournal(directory, changed, book.order_commitment(changed, 1))
    order = book.order_commitment(ledger, 0)
    assert order["ledger_sha256"] == bridge.digest(ledger)
    assert order == book.order_commitment(ledger, 0)
    assert {book.order_commitment(ledger, s)["probe_first"] for s in range(32)} == {False, True}
    with pytest.raises(ValueError, match="order"):
        book.DryRunJournal(directory, ledger, dict(order, probe_first=not order["probe_first"]))
    with pytest.raises(ValueError):
        book.order_commitment(ledger, True)
    monkeypatch.setattr(book, "build_p0_closure", lambda: {"archive_custody_verified": False})
    with pytest.raises(ValueError, match="custody"):
        book.build_ledger()
    assert not list(directory.iterdir())


def test_day_guard_uses_elapsed_time_and_distinct_local_dates():
    book.check_day_separation(DAY, DAY + timedelta(hours=24))
    book.check_day_separation("2026-03-28T00:00:00+01:00", "2026-03-29T01:00:00+01:00")
    with pytest.raises(ValueError, match="timezone"):
        book.check_day_separation(DAY, datetime(2026, 12, 22))
    # The fall-back Sunday is 25 hours long in Zurich, both UTC instants fall on Sunday.
    with pytest.raises(ValueError, match="Zurich"):
        book.check_day_separation("2026-10-24T22:30:00Z", "2026-10-25T22:30:00Z")
    with pytest.raises(ValueError, match="Zurich"):
        book.check_day_separation(DAY, DAY + timedelta(days=1, microseconds=-1))


def test_invalid_preflight_does_not_charge(journal, ledger):
    for block, wallet, fresh in (("B2", 484, True), ("B1", 485, True), ("B1", 483, True),
                                 ("B1", 484., True), ("B1", 484, False), ("B1", 484, 1)):
        with pytest.raises(ValueError):
            journal.begin(block, wallet=wallet, when=DAY, fresh=fresh)
    assert journal.snapshot()["gross_reserved"] == 0
    ledger["allow_p1_transfer"] = True
    with pytest.raises(ValueError, match="changed"):
        journal.begin("B1", wallet=484, when=DAY, fresh=True)


def test_concurrent_intents_and_interrupted_booking(journal, ledger, directory):
    sibling = book.DryRunJournal(directory, ledger, journal.order)

    def attempt(target):
        try:
            return target.begin("B1", wallet=484, when=DAY, fresh=True)["cap"]
        except ValueError:
            return 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, (journal, sibling))) == [0, 90]
    # Simulate interruption immediately after intent. Reopening never restores the slot.
    reopened = book.DryRunJournal(directory, ledger, journal.order)
    for block in ("B1", "B2"):
        with pytest.raises(ValueError):
            reopened.begin(block, wallet=484, when=DAY + timedelta(days=1), fresh=True)
    state = reopened.snapshot()
    assert state["frozen"] and state["attempts"] == 1 and state["gross_reserved"] == 90
    assert ledger["attempts"] == ledger["gross_reserved"] == 0
    alternative = book.DryRunJournal(directory, ledger, book.order_commitment(ledger, 7))
    with pytest.raises(ValueError, match="journal"):
        alternative.snapshot()
    path = directory / "transition-0.json"
    path.write_bytes(path.read_bytes().replace(b'"gross_reserved":90', b'"gross_reserved":0'))
    with pytest.raises(ValueError, match="journal"):
        journal.snapshot()


def test_failed_or_unreconciled_intent_never_advances(journal):
    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    for after, charge, refund in ((400, 90, 5), (404, 80, 0), (394, 90, False), (485, 90, 91)):
        with pytest.raises(ValueError, match="transactions"):
            journal.reconcile("B1", wallet_after=after, charge=charge, refund=refund,
                              passed=False, rows=[], plan_name="B1")
    assert journal.snapshot()["frozen"]
    timing = fixture_timing("B1")
    journal.reconcile("B1", wallet_after=484, charge=90, refund=90, passed=False, rows=[], plan_name="B1",
                      timing=timing, screen=replay("B1", [], load_knots(book._CALIBRATION), timing=timing))
    with pytest.raises(ValueError):
        journal.reconcile("B1", wallet_after=484, charge=90, refund=90, passed=False, rows=[], plan_name="B1")
    with pytest.raises(ValueError):
        journal.begin("B2", wallet=484, when=DAY + timedelta(days=1), fresh=True)
    assert journal.snapshot()["gross_reserved"] == 90


@pytest.mark.parametrize("case,attempted,counts", [
    ("no_response", 1, []), ("empty_response", 1, [0]), ("missing_clock", 1, [228]),
    ("malformed_row", 1, [228]), ("boot_conflict", 1, [228]),
    ("open", 0, []), ("request", 1, []), ("close", 1, [228]),
])
def test_failed_b1_reconciles_exact_seals_and_stays_frozen_after_restart(journal, case, attempted, counts):
    knots = load_knots(book._CALIBRATION)
    parts = request_envelopes("B1", bridge.simulate_rows("B1", knots))
    timing = fixture_timing("B1")
    event = None
    if case == "empty_response":
        parts = [[]]
    elif case == "missing_clock":
        timing["requests"] = []
    elif case == "malformed_row":
        del parts[0][17]["vis_3"]
    elif case == "boot_conflict":
        timing["requests"][0]["observed"]["boot"] = 40.
    elif case in ("open", "request", "close"):
        event = interruption_event("B1", TimeoutError("unsealed text"), phase=case,
                                   request=0 if case == "request" else None, elapsed_s=1.25)
    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    screen = replay("B1", [] if case == "no_response" else parts, knots, timing=timing, interruption=event)
    assert not screen["passed"] and screen["stopped"] and screen["loss_interval"] == [0., 1.]
    assert not screen.get("conditioning_screen_passed")
    assert (screen["planned"], screen["attempted"], screen["received"]) == (1, attempted, len(counts))
    assert [len(p["rows"]) for p in screen["private"]["raw"]] == counts
    args = dict(wallet_after=394, charge=90, refund=0, rows=parts[:len(counts)], plan_name="B1",
                timing=timing, screen=json.loads(bridge.canonical(screen)))
    with pytest.raises(ValueError, match="screen"):
        journal.reconcile("B1", **args, passed=True, interruption=event)
    if event:
        with pytest.raises(ValueError, match="screen"):
            journal.reconcile("B1", **args, passed=False)
    receipt = journal.reconcile("B1", **args, passed=False, interruption=event)
    assert receipt["request_counts"] == counts and receipt["screen_sha256"] == bridge.digest(screen)
    assert receipt["request_sha256"] == [bridge.digest(p) for p in args["rows"]]
    assert receipt["reconciled"] and not receipt["passed"] and not receipt["conditioning_screen_passed"]
    assert (receipt["charge"], receipt["refund"], receipt["wallet_after"]) == (90, 0, 394)
    if event:
        assert receipt["interruption"] == screen["private"]["interruption"]
        assert receipt["transport_diagnostic"] == event.diagnostic
        assert "unsealed text" not in json.dumps(receipt)
    else:
        assert "interruption" not in receipt and "transport_diagnostic" not in receipt
    reopened = book.DryRunJournal(journal.directory, journal.ledger, journal.order)
    state = reopened.snapshot()
    assert state["frozen"] and state["wallet"] == 394 and state["records"] == {"B1": receipt}
    assert state["gross_reserved"] == 90
    with pytest.raises(ValueError):
        reopened.begin("B2", wallet=394, when=DAY + timedelta(days=1), fresh=True)
    with pytest.raises(ValueError):
        reopened.reconcile("B1", **args, passed=False, interruption=event)


@pytest.mark.parametrize("key,kind", [
    ("block", str), ("block", np.str_), ("label", np.str_), ("steps_sha256", np.str_),
])
def test_b1_identity_reconciles_identically_from_original_and_sealed_evidence(directory, ledger, key, kind):
    knots = load_knots(book._CALIBRATION)
    parts = request_envelopes("B1", bridge.simulate_rows("B1", knots))
    timing = fixture_timing("B1")
    target = timing["requests"][0] if key == "steps_sha256" else parts[0][-1]
    original = target[key]
    target[key] = kind(original)
    screen = replay("B1", parts, knots, timing=timing)
    passed = kind is str
    assert screen["passed"] is passed
    stored = json.loads(bridge.canonical(screen))
    sealed = [p["rows"] for p in stored["private"]["raw"]]
    clock = stored["private"]["timing"]
    value = clock["requests"][0][key] if key == "steps_sha256" else sealed[0][-1][key]
    payload = dict(text=original, raw_hex=np.str_(original).tobytes().hex())
    assert value == (original if passed else {"__custody_type__": "numpy.str_", "value": payload})
    repeated = replay("B1", sealed, knots, timing=clock)
    assert repeated == screen and bridge.digest(repeated) == bridge.digest(screen)

    order = book.order_commitment(ledger, 1)
    states = []
    for source, rows, trace in (("original", parts, timing), ("sealed", sealed, clock)):
        path = directory / source
        path.mkdir()
        journal = book.DryRunJournal(path, ledger, order)
        journal.begin("B1", wallet=484, when=DAY, fresh=True)
        journal.reconcile("B1", wallet_after=394, charge=90, refund=0, passed=passed,
                          rows=rows, plan_name="B1", timing=trace, screen=stored)
        states.append(book.DryRunJournal(path, ledger, order).snapshot())
    assert states[0] == states[1]
    receipt = states[0]["records"]["B1"]
    assert receipt["timing"] == clock
    assert receipt["screen_sha256"] == bridge.digest(screen)
    assert (receipt["reconciled"], receipt["passed"], states[0]["frozen"]) == (True, passed, not passed)


@pytest.mark.parametrize("kind,second", [
    (str, "456"), (bytes, b"456"), (np.str_, "456"), (np.bytes_, b"456"),
    (np.str_, "123\x00"), (np.bytes_, b"123\x00"),
])
def test_b1_failed_close_distinguishes_malformed_text_readings(journal, kind, second):
    knots = load_knots(book._CALIBRATION)
    parts = request_envelopes("B1", bridge.simulate_rows("B1", knots))
    timing = fixture_timing("B1")
    event = interruption_event("B1", TimeoutError(), phase="close")
    parts[0][-1]["angle_1"] = kind(b"123" if issubclass(kind, bytes) else "123")
    screen = replay("B1", parts, knots, timing=timing, interruption=event)
    stored = json.loads(bridge.canonical(screen))
    sealed = [p["rows"] for p in stored["private"]["raw"]]
    parts[0][-1]["angle_1"] = kind(second)
    changed = replay("B1", parts, knots, timing=timing, interruption=event)
    assert screen["passed"] is changed["passed"] is False
    assert screen["private"]["raw"] != changed["private"]["raw"]
    assert bridge.digest(screen) != bridge.digest(changed)

    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    args = dict(wallet_after=394, charge=90, refund=0, passed=False, plan_name="B1",
                timing=timing, screen=stored, interruption=event)
    with pytest.raises(ValueError, match="screen does not match received evidence"):
        journal.reconcile("B1", rows=parts, **args)
    reopened = book.DryRunJournal(journal.directory, journal.ledger, journal.order)
    state = reopened.snapshot()
    assert state["frozen"] and not state["records"]["B1"]["reconciled"]
    receipt = reopened.reconcile("B1", rows=sealed, **args)
    assert receipt["reconciled"] and not receipt["passed"] and journal.snapshot()["frozen"]
    assert receipt["screen_sha256"] == bridge.digest(screen)


@pytest.mark.parametrize("field", ["block", "steps_sha256"])
@pytest.mark.parametrize("passed", [True, False])
def test_b1_reconciliation_requires_reproduction_from_json_even_for_a_failed_close(journal, passed, field):
    knots = load_knots(book._CALIBRATION)
    rows = bridge.simulate_rows("B1", knots)
    timing = fixture_timing("B1")
    entries = rows if field == "block" else timing["requests"]
    original = entries[-1][field]

    class InconsistentEntry(dict):
        # Indexing returns the opposite decision from the persisted dictionary.
        def __getitem__(self, key):
            if key == field:
                return original if passed else "invalid"
            return super().__getitem__(key)

    entries[-1] = InconsistentEntry(entries[-1], **{field: "invalid" if passed else original})
    event = None if passed else interruption_event("B1", TimeoutError(), phase="close")
    screen = replay("B1", rows, knots, timing=timing, interruption=event)
    assert screen["passed"] is passed
    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    with pytest.raises(ValueError, match="does not reproduce from sealed evidence"):
        journal.reconcile("B1", wallet_after=394, charge=90, refund=0, passed=passed,
                          rows=rows, plan_name="B1", timing=timing, screen=screen, interruption=event)
    state = journal.snapshot()
    assert state["frozen"] and not state["records"]["B1"]["reconciled"]


def test_b1_ambiguous_flat_failure_reconciles_from_unpartitioned_payload(journal):
    knots = load_knots(book._CALIBRATION)
    rows = bridge.simulate_rows("B1", knots)[:-1]
    timing = fixture_timing("B1")
    stored = json.loads(bridge.canonical(replay("B1", rows, knots, timing=timing)))
    assert not stored["passed"] and stored["private"]["unpartitioned_payload"] == rows
    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    receipt = journal.reconcile("B1", wallet_after=394, charge=90, refund=0, passed=False,
                                rows=rows, plan_name="B1", timing=timing, screen=stored)
    assert receipt["screen_sha256"] == bridge.digest(stored)
    assert receipt["reconciled"] and not receipt["passed"] and journal.snapshot()["frozen"]


def test_interrupted_reconciliation_refuses_unknown_transactions_and_unverified_events(journal):
    knots = load_knots(book._CALIBRATION)
    timing = fixture_timing("B1")
    screen = replay("B1", [], knots, timing=timing, interruption=(0, TimeoutError()))
    event = screen["private"]["interruption"]
    args = dict(wallet_after=394, charge=90, refund=0, passed=False, rows=[], plan_name="B1",
                timing=timing, screen=screen, interruption=event)
    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    initial = journal.snapshot()
    assert initial["frozen"] and not initial["records"]["B1"]["reconciled"]
    altered = deepcopy(event)
    altered["diagnostic"]["private"]["body"] = "unsealed"
    for bad in (TimeoutError(), (0, TimeoutError()), altered, dict(event, request=1)):
        with pytest.raises(ValueError):
            journal.reconcile("B1", **dict(args, interruption=bad))
    for key in ("charge", "refund", "wallet_after"):
        for value in (None, False, float(args[key]), args[key]+1):
            with pytest.raises(ValueError, match="transactions"):
                journal.reconcile("B1", **dict(args, **{key: value}))
        with pytest.raises(ValueError, match="transactions"):
            journal.reconcile("B1", **{k: v for k, v in args.items() if k != key})
    with pytest.raises(ValueError, match="opening"):
        journal.reconcile("B1", **args, opening_uncertain=True)
    assert book.DryRunJournal(journal.directory, journal.ledger, journal.order).snapshot() == initial
    receipt = journal.reconcile("B1", **args)
    assert receipt["interruption"] == event and receipt["transport_diagnostic"] == event["diagnostic"]


def test_false_pass_cannot_release_a_successor(journal):
    knots = load_knots(book.PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json")
    rows = bridge.simulate_rows("B1", knots)
    next(row for row in rows if row["label"].endswith("challenge/witness"))["vis_3"] += 20
    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    with pytest.raises(ValueError, match="screen"):
        journal.reconcile("B1", wallet_after=394, charge=90, refund=0, passed=True, rows=rows, plan_name="B1",
                          timing=fixture_timing("B1"), screen=replay("B1", rows, knots))
    with pytest.raises(ValueError):
        journal.begin("B2", wallet=394, when=DAY + timedelta(days=1), fresh=True)
    assert journal.snapshot()["gross_reserved"] == 90 and journal.snapshot()["frozen"]


def test_journal_uses_exact_wallet_and_full_cap_after_refund(journal, ledger):
    knots = load_knots(book.PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json")
    wallet = 484
    for i, cap in enumerate(CAPS, 1):
        block = f"B{i}"
        when = DAY + timedelta(days=i - 1)
        if i > 1:
            with pytest.raises(ValueError, match="wallet"):
                journal.begin(block, wallet=wallet - 1, when=when, fresh=True)
        if i == 3:
            with pytest.raises(ValueError, match="Zurich"):
                journal.begin(block, wallet=wallet, when=when - timedelta(seconds=1), fresh=True)
        journal.begin(block, wallet=wallet, when=when, fresh=True)
        assert journal.snapshot()["gross_reserved"] == sum(CAPS[:i])
        name = block
        if i == 4:
            first = journal.order["probe_first"]
            name = bridge.pair_name(first, bridge.B)
            for wrong in (bridge.pair_name(not first, bridge.B), bridge.pair_name(first, bridge.B, shadow=True)):
                with pytest.raises(ValueError, match="order"):
                    journal.reconcile(block, wallet_after=wallet-cap, charge=cap, refund=0,
                                      passed=True, rows=[], plan_name=wrong)
        rows = bridge.simulate_rows(name, knots)
        timing = fixture_timing(name)
        screen = replay(name, rows, knots, timing=timing)
        wallet -= cap - 3
        receipt = journal.reconcile(block, wallet_after=wallet, charge=cap, refund=3,
                                    passed=True, rows=rows, plan_name=name, timing=timing, screen=screen)
        assert receipt["screen_sha256"] == bridge.digest(screen)
        assert receipt["boundaries"] == screen["private"]["boundaries"]
        assert receipt["timing"] == timing and receipt["timing_sha256"] == bridge.digest(timing)
        assert receipt["raw_sha256"] == bridge.digest(rows)
        assert receipt["plan_sha256"] == ledger["plan_sha256"][name]
        assert receipt["net_debit"] == cap - 3
        with pytest.raises(ValueError):
            journal.begin(block, wallet=wallet, when=when, fresh=True)
    state = journal.snapshot()
    assert state["wallet"] == 96 and state["gross_reserved"] == 400
    assert state["attempts"] == 4 and state["retries"] == state["purchases"] == 0
    assert ledger["gross_reserved"] == 0 and state["authorized"] is False


def test_p1_09_reconciliation_cannot_replace_a_failed_clock_with_fixture_timing(journal):
    knots = load_knots(book._CALIBRATION)
    rows = bridge.simulate_rows("B1", knots)
    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    timing = fixture_timing("B1")
    timing["requests"][0]["wall_s"] = 53
    screen = replay("B1", rows, knots, timing=timing)
    assert not screen["passed"] and screen["received"] == 1
    kwargs = dict(wallet_after=394, charge=90, refund=0, rows=rows, plan_name="B1")
    for evidence in ({}, dict(timing=timing), dict(screen=screen),
                     dict(timing=timing, screen=screen), dict(timing=fixture_timing("B1"), screen=screen),
                     dict(timing=timing, screen=replay("B1", rows, knots))):
        with pytest.raises(ValueError, match="screen"):
            journal.reconcile("B1", **kwargs, passed=True, **evidence)
        assert journal.snapshot()["frozen"] and not journal.snapshot()["records"]["B1"]["reconciled"]
        with pytest.raises(ValueError):
            journal.begin("B2", wallet=394, when=DAY + timedelta(days=1), fresh=True)
    receipt = journal.reconcile("B1", **kwargs, timing=timing, screen=screen, passed=False)
    assert receipt["timing"]["requests"][0]["wall_s"] == 53
    assert receipt["request_counts"] == [228] and not receipt["passed"] and journal.snapshot()["frozen"]


@pytest.mark.parametrize("wall_s", [float("nan"), float("inf"), float("-inf"),
                                   np.float64("nan"), np.float64("inf"), np.float64("-inf")])
def test_p1_b_nonfinite_wall_time_reconciles_as_failed_without_losing_custody(journal, wall_s):
    knots = load_knots(book._CALIBRATION)
    rows = bridge.simulate_rows("B1", knots)
    envelopes = request_envelopes("B1", rows)
    journal.begin("B1", wallet=484, when=DAY, fresh=True)
    timing = fixture_timing("B1")
    timing["requests"][0]["wall_s"] = wall_s
    screen = replay("B1", envelopes, knots, timing=timing)
    assert not screen["passed"] and screen["received"] == 1
    assert timing["requests"][0]["wall_s"] is wall_s
    assert screen["private"]["raw"][0]["rows"] == rows
    stored = json.loads(json.dumps(screen, allow_nan=False))
    assert stored["private"]["timing"]["requests"][0]["wall_s"] == str(wall_s)
    receipt = journal.reconcile("B1", wallet_after=394, charge=90, refund=0, passed=False,
                                rows=envelopes, plan_name="B1", timing=timing, screen=screen)
    state = journal.snapshot()
    assert state["frozen"] and state["records"]["B1"] == receipt
    assert receipt["reconciled"] and not receipt["passed"] and not receipt["conditioning_screen_passed"]
    assert receipt["timing"] == screen["private"]["timing"]
    assert receipt["timing_sha256"] == bridge.digest(receipt["timing"])
    assert receipt["screen_sha256"] == bridge.digest(screen)
    assert receipt["request_counts"] == [228] and receipt["raw_sha256"] == bridge.digest(rows)
    with pytest.raises(ValueError):
        journal.begin("B2", wallet=394, when=DAY + timedelta(days=1), fresh=True)


def _reconciled_prefix(journal, blocks):
    knots = load_knots(book._CALIBRATION)
    days, replays = [], []
    wallet = 484
    for i, block in enumerate(blocks):
        journal.begin(block, wallet=wallet, when=DAY + timedelta(days=i), fresh=True)
        rows = bridge.simulate_rows(block, knots)
        envelopes = request_envelopes(block, rows)
        timing = fixture_timing(block)
        trial = replay(block, envelopes, knots, timing=timing)
        wallet -= CAPS[i]
        journal.reconcile(block, wallet_after=wallet, charge=CAPS[i], refund=0, passed=True,
                          rows=envelopes, plan_name=block, timing=timing, screen=trial)
        if i:
            days.append(evaluate_day(block, rows, knots))
            replays.append(trial)
    return days, replays, journal.snapshot()["records"]


@pytest.fixture
def reconciled_days(journal):
    return _reconciled_prefix(journal, ("B1", "B2", "B3"))


@pytest.mark.parametrize("block,counts", [
    ("B1", [228]), ("B2", [176, 160]), ("B3", [176, 160]), ("B4", [6, 3, 13, 6, 17]),
])
@pytest.mark.parametrize("fault", ["missing_final_timing", "malformed_final_row"])
def test_close_interruption_and_final_validation_failure_reconcile_together(journal, block, counts, fault):
    i = tuple(bridge.CAPS).index(block)
    _, _, prior = _reconciled_prefix(journal, tuple(bridge.CAPS)[:i])
    wallet = 484 - sum(CAPS[:i])
    journal.begin(block, wallet=wallet, when=DAY + timedelta(days=i), fresh=True)
    knots = load_knots(book._CALIBRATION)
    name = bridge.pair_name(journal.order["probe_first"], bridge.B) if block == "B4" else block
    parts = request_envelopes(name, bridge.simulate_rows(name, knots))
    timing = fixture_timing(name)
    if fault == "missing_final_timing":
        timing["requests"].pop()
    else:
        del parts[-1][-1]["vis_3"]
    validation = replay(name, parts, knots, timing=timing)
    assert validation["stopped"] and not validation["passed"]
    event = interruption_event(name, TimeoutError(), phase="close", elapsed_s=2.5)
    screen = replay(name, parts, knots, timing=timing, interruption=event)
    assert screen["stopped"] and not screen["passed"] and screen["loss_interval"] == [0., 1.]
    assert screen["planned"] == screen["attempted"] == screen["received"] == len(counts)
    private = screen["private"]
    assert private["raw"] == validation["private"]["raw"]
    assert [record["rows"] for record in private["raw"]] == parts
    assert private["interruption"] == dict(phase="close", request=None, diagnostic=event.diagnostic)
    assert private["transport_diagnostic"] == event.diagnostic
    args = dict(wallet_after=wallet-CAPS[i], charge=CAPS[i], refund=0, passed=False, rows=parts,
                plan_name=name, timing=timing, screen=json.loads(bridge.canonical(screen)))
    with pytest.raises(ValueError, match="screen"):
        journal.reconcile(block, **args)
    receipt = journal.reconcile(block, **args, interruption=event)
    assert receipt["reconciled"] and not receipt["passed"]
    assert receipt["request_counts"] == counts and receipt["screen_sha256"] == bridge.digest(screen)
    assert receipt["request_sha256"] == [bridge.digest(part) for part in parts]
    assert receipt["interruption"] == private["interruption"] and receipt["transport_diagnostic"] == event.diagnostic
    if block == "B1":
        assert screen["conditioning_screen_passed"] is receipt["conditioning_screen_passed"] is False
    assert (receipt["charge"], receipt["refund"], receipt["wallet_after"]) == (CAPS[i], 0, wallet-CAPS[i])
    state = book.DryRunJournal(journal.directory, journal.ledger, journal.order).snapshot()
    assert state["frozen"] and state["wallet"] == wallet-CAPS[i] and state["records"] == prior | {block: receipt}


@pytest.mark.parametrize("block,seed,counts", [
    ("B1", 1, [228]), ("B2", 1, [176, 160]), ("B3", 1, [176, 160]),
    ("B4", 1, [6, 3, 13, 6, 17]), ("B4", 0, [6, 13, 6, 3, 17]),
])
@pytest.mark.parametrize("reading", [
    np.int64(42), np.float32(12.5), pd.NA, np.ma.masked, Decimal("12.500"), b"\x00\xff", np.array([2, 3]),
], ids=["int64", "float32", "NA", "masked", "decimal", "bytes", "array"])
def test_malformed_final_reading_reconciles_from_sealed_json(directory, ledger, block, seed, counts, reading):
    order = book.order_commitment(ledger, seed)
    journal = book.DryRunJournal(directory, ledger, order)
    i = tuple(bridge.CAPS).index(block)
    _reconciled_prefix(journal, tuple(bridge.CAPS)[:i])
    wallet = 484 - sum(CAPS[:i])
    journal.begin(block, wallet=wallet, when=DAY + timedelta(days=i), fresh=True)
    name = bridge.pair_name(order["probe_first"], bridge.B) if block == "B4" else block
    knots = load_knots(book._CALIBRATION)
    parts = request_envelopes(name, bridge.simulate_rows(name, knots))
    parts[-1][-1]["angle_1"] = reading
    event = interruption_event(name, TimeoutError(), phase="close")
    timing = fixture_timing(name)
    screen = replay(name, parts, knots, timing=timing, interruption=event)
    assert screen["stopped"] and not screen["passed"]
    assert screen["received"] == len(screen["private"]["raw"]) == len(counts)
    assert screen["private"]["transport_diagnostic"] == event.diagnostic
    stored = json.loads(bridge.canonical(screen))
    sealed = [entry["rows"] for entry in stored["private"]["raw"]]
    assert list(map(len, sealed)) == counts
    restored = replay(name, sealed, knots, timing=timing, interruption=event)
    assert restored == screen and bridge.digest(restored) == bridge.digest(screen)

    args = dict(wallet_after=wallet-CAPS[i], charge=CAPS[i], refund=0, passed=False,
                plan_name=name, timing=timing, screen=stored, interruption=event)
    parts[-1][0]["vis_3"] = 123456
    with pytest.raises(ValueError, match="screen does not match received evidence"):
        journal.reconcile(block, **args, rows=parts)
    assert not journal.snapshot()["records"][block]["reconciled"]
    receipt = journal.reconcile(block, **args, rows=sealed)
    assert receipt["screen_sha256"] == bridge.digest(screen)
    assert receipt["request_counts"] == counts and receipt["row_count"] == sum(counts)
    assert receipt["request_sha256"] == [bridge.digest(part) for part in sealed]
    assert receipt["interruption"] == screen["private"]["interruption"]
    state = book.DryRunJournal(directory, ledger, order).snapshot()
    assert state["frozen"] and state["records"][block] == receipt


def test_receipt_refuses_missing_sealed_envelope():
    screen = replay("B1", [[]], {})
    assert screen["received"] == 1
    screen["private"]["raw"].clear()
    with pytest.raises(ValueError, match="missing sealed request envelope"):
        book._screen_evidence(screen)


@pytest.mark.parametrize("opening_failure", [True, False])
def test_close_event_unreached_after_a_failed_open_or_earlier_request(journal, opening_failure):
    _reconciled_prefix(journal, ("B1",))
    journal.begin("B2", wallet=394, when=DAY + timedelta(days=1), fresh=True)
    knots = load_knots(book._CALIBRATION)
    parts = request_envelopes("B2", bridge.simulate_rows("B2", knots))
    timing = fixture_timing("B2")
    if opening_failure:
        timing["fresh"] = False
    else:
        del parts[0][-1]["vis_3"]
    event = interruption_event("B2", TimeoutError(), phase="close")
    screen = replay("B2", parts, knots, timing=timing, interruption=event)
    assert screen["stopped"] and screen["received"] == (0 if opening_failure else 1)
    assert not screen["private"].keys() & {"interruption", "transport_diagnostic"}
    with pytest.raises(ValueError, match="interruption was not reached"):
        journal.reconcile("B2", wallet_after=284, charge=110, refund=0, passed=False,
                          rows=parts[:screen["received"]], plan_name="B2", timing=timing,
                          screen=screen, interruption=event)
    state = journal.snapshot()
    assert state["frozen"] and not state["records"]["B2"]["reconciled"]


def test_late_b4_interruption_reconciles_only_received_prefix_across_restart(journal, reconciled_days):
    knots = load_knots(book._CALIBRATION)
    name = bridge.pair_name(journal.order["probe_first"], bridge.B)
    parts = request_envelopes(name, bridge.simulate_rows(name, knots))
    timing = fixture_timing(name)
    timing["requests"] = timing["requests"][:3]
    journal.begin("B4", wallet=174, when=DAY + timedelta(days=3), fresh=True)
    screen = replay(name, parts, knots, timing=timing, interruption=(2, TimeoutError()))
    assert (screen["planned"], screen["attempted"], screen["received"]) == (5, 3, 2)
    assert screen["stopped"] and not screen["passed"]
    event = json.loads(bridge.canonical(screen["private"]["interruption"]))
    reopened = book.DryRunJournal(journal.directory, journal.ledger, journal.order)
    args = dict(wallet_after=87, charge=90, refund=3, passed=False, rows=parts[:2], plan_name=name,
                timing=timing, screen=screen)
    with pytest.raises(ValueError, match="screen"):
        reopened.reconcile("B4", **args, interruption=interruption_event(name, TimeoutError(), request=1))
    receipt = reopened.reconcile("B4", **args, interruption=event)
    assert receipt["request_counts"] == [6, 3] and receipt["raw_sha256"] == bridge.digest(parts[0]+parts[1])
    assert receipt["screen_sha256"] == bridge.digest(screen)
    assert receipt["interruption"] == event and receipt["transport_diagnostic"] == event["diagnostic"]
    state = book.DryRunJournal(journal.directory, journal.ledger, journal.order).snapshot()
    assert state["wallet"] == 87 and state["gross_reserved"] == 400 and state["frozen"]
    assert state["records"] == dict(reconciled_days[2], B4=receipt)


def test_reduced_days_reject_partial_or_unknown_replay_metadata(reconciled_days):
    days, replays, records = reconciled_days
    for i, day in enumerate(days):
        projected = {k: v for k, v in replays[i].items() if k not in ("private", "public")}
        pair = list(days)
        pair[i] = dict(projected, stopped=False, missing_sweeps=[])
        assert evaluate_days(*pair, receipts=records)["b255_evaluator_screen_passed"]
        changes = [dict(received=0, stopped=True), dict(stopped=True), dict(stopped=0), dict(received=1),
                   dict(attempted=1), dict(planned=3), dict(retries=False), dict(retries=1), dict(name="B1"),
                   dict(failed_sweep=None), dict(D_lock_partial={}), dict(loss_interval=[]),
                   dict(missing_sweeps=["+1"]), dict(unknown=False), dict(diagnostic_reached=True),
                   dict(prefix_decision_required=True), dict(private={}), dict(public={})]
        changes.extend({key: 0} for key in bridge.HOLDS)
        for changed in changes:
            pair[i] = dict(day, **changed)
            result = evaluate_days(*pair, receipts=records)
            assert not result["passed"] and "provenance" in result["failures"], changed
            assert "b255_evaluator_screen_passed" not in result


@pytest.mark.parametrize("reading", [np.float64("nan"), np.float64("inf"), np.int64(42)])
def test_p1_b_failed_prefix_reconciles_with_the_original_numpy_reading(journal, reconciled_days, reading):
    knots = load_knots(book._CALIBRATION)
    name = bridge.pair_name(True, 332)
    rows = bridge.simulate_rows(name, knots)
    rows[5]["angle_1"] = reading
    envelopes = request_envelopes(name, rows)
    timing = fixture_timing(name)
    journal.begin("B4", wallet=174, when=DAY + timedelta(days=3), fresh=True)
    screen = replay(name, envelopes, knots, timing=timing)
    assert screen["received"] == 1 and not screen["diagnostic_reached"]
    receipt = journal.reconcile("B4", wallet_after=84, charge=90, refund=0, passed=False,
                                rows=envelopes[:1], plan_name=name, timing=timing, screen=screen)
    assert receipt["request_counts"] == [6]
    assert receipt["raw_sha256"] == screen["private"]["raw"][0]["sha256"]
    assert receipt["screen_sha256"] == bridge.digest(screen)
    assert journal.snapshot()["frozen"]


def test_p2_a_full_days_reject_swapped_or_missing_private_raw(reconciled_days):
    days, (a, c), receipts = reconciled_days
    assert evaluate_days(a, c, receipts=receipts)["b255_evaluator_screen_passed"]
    assert evaluate_days(days[0], c, receipts=receipts)["b255_evaluator_screen_passed"]
    empty = deepcopy(c)
    empty["private"]["raw"] = []
    for first, second in ((a, dict(c, private=a["private"])), (a, empty), (dict(a, private=c["private"]), c)):
        result = evaluate_days(first, second, receipts=receipts)
        assert not result["passed"] and "provenance" in result["failures"]
        assert not result.get("b255_evaluator_screen_passed", False)


def test_p2_a_check_each_request_and_whole_screen_against_receipt(reconciled_days):
    days, (a, c), receipts = reconciled_days
    for key in ("request_sha256", "screen_sha256"):
        invalid = deepcopy(receipts)
        last = invalid["B3"]
        last[key] = invalid["B2"][key]
        del last["receipt_sha256"]
        last["receipt_sha256"] = bridge.digest(last)
        assert not evaluate_days(a, c, receipts=invalid)["passed"]
    for changed in (dict(c, received=1), dict(c, public={"unverified": True}),
                    dict(days[1], raw=[]), dict(days[1], requests=[]), dict(days[1], screen={})):
        assert not evaluate_days(a, changed, receipts=receipts)["passed"]

    # Even a re-sealed screen and request cannot override the day-wide raw digest.
    changed = deepcopy(c)
    part = changed["private"]["raw"][0]
    part["rows"][0]["vis_3"] += 1
    part["sha256"] = bridge.digest(part["rows"])
    last = receipts["B3"]
    last["request_sha256"][0] = part["sha256"]
    last["screen_sha256"] = bridge.digest(changed)
    del last["receipt_sha256"]
    last["receipt_sha256"] = bridge.digest(last)
    assert not evaluate_days(a, changed, receipts=receipts)["passed"]


def test_p2_01_two_days_require_distinct_matching_receipts_and_conditioning(reconciled_days):
    days, _, records = reconciled_days
    result = evaluate_days(*days, receipts=records)
    assert result["b255_evaluator_screen_passed"] and result["B3_minus_B2"]
    assert not result["reference_population_qualified"] and not result["qualified_for_p1"]
    assert not evaluate_days(days[0], dict(days[0], block="B3"), receipts=records)["passed"]
    for block, key, value in (("B1", "conditioning_screen_passed", False), ("B2", "passed", False),
                              ("B3", "when", (DAY + timedelta(hours=47)).isoformat()),
                              ("B3", "plan_sha256", records["B2"]["plan_sha256"]),
                              ("B3", "raw_sha256", records["B2"]["raw_sha256"]),
                              ("B3", "block", "B2"), ("B2", "request_counts", [175, 161])):
        invalid = deepcopy(records)
        invalid[block][key] = value
        # Rehash the edited chain so these exercise semantic validation.
        for name, prior in (("B1", None), ("B2", "B1"), ("B3", "B2")):
            entry = invalid[name]
            if prior:
                entry["prior_receipt_sha256"] = invalid[prior]["receipt_sha256"]
            del entry["receipt_sha256"]
            entry["receipt_sha256"] = bridge.digest(entry)
        assert not evaluate_days(*days, receipts=invalid)["passed"]
    days[1]["rows"][0]["V"] += 1
    assert not evaluate_days(*days, receipts=records)["passed"]
