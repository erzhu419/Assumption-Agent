"""Offline bridge custody, ordering, day separation and synthetic gross debits."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from hegel_machine.track_b import bridge_b255 as bridge, bridge_ledger as book
from hegel_machine.track_b.bridge_eval import evaluate_day, evaluate_days, load_knots
from hegel_machine.track_b.bridge_replay import fixture_timing, replay, request_envelopes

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


@pytest.fixture
def reconciled_days(journal):
    knots = load_knots(book._CALIBRATION)
    days, replays = [], []
    wallet = 484
    for i, block in enumerate(("B1", "B2", "B3")):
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
