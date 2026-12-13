"""Offline Phase 0 contracts. All bank, service and oracle data here are synthetic."""

from dataclasses import FrozenInstanceError, asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from unittest.mock import Mock

import pytest

from cepr_drift import active_metrics as metrics
from cepr_drift import preflight as pf
from cepr_drift import seal
from cepr_drift.accounting import (
    TOKENIZER_CONVENTION, ActiveForkCostLedger, ActivePurchaseDebit, count_protocol_tokens,
    software_query_token_usage, verify_active_horizon_conservation, warehouse_step_token_usage,
)
from cepr_drift.checkpoint import (
    ACTIVE_PURCHASE_STATES, ActiveJournalIntegrityError, ActiveObservationJournal,
    ActivePurchasePosition, EpisodeJournal, QuarantinedObservationError, execute_durable_observation,
)
from cepr_drift.types import FORBIDDEN_PUBLIC_KEYS, TokenUsage


H = "hegel_cepr_active"
SELECTIVE = "selective_flat_active"
RELEASE, WAREHOUSE = pf.ACTIVE_DOMAINS
MANIFEST = (("a", "code-a"), ("b", "code-b"))
DIGEST = pf.strict_sha256(MANIFEST)
POSITION = ActivePurchasePosition(pf.PROTOCOL_NAME, "manifest", "family", "fork", H, 0)
PREFIX = POSITION.position_key()[:-1]
HEADER = {"protocol": pf.PROTOCOL_NAME, "frozen_manifest_hash": "manifest"}
QUERY = pf.Action("q", "acquire", {"local": "x"}, proxy_cost=56)
PASSED = pf.HardObligationRef("obligation", "consumer", "bundle", "v", "part", "challenge", "passed")


def test_seal_precedes_even_a_mock_constructor():
    constructor = Mock()

    def guarded(seed, **kwargs):
        seal.assert_seed_allowed(seed, **kwargs)
        constructor(seed)

    assert seal.EXCLUDED_DEV_BLOCK == frozenset(range(200, 220))
    for seed in range(200, 220):
        with pytest.raises(seal.SealedSeedError):
            guarded(seed)
        with pytest.raises(seal.SealedSeedError):
            guarded(seed, protocol="legacy", strict_block=True)
        if seed in (204, 205, 206):
            for protocol in ("legacy", pf.PROTOCOL_NAME, "other"):
                with pytest.raises(seal.SealedSeedError):
                    guarded(seed, protocol=protocol, strict_block=False)
        else:
            seal.assert_seed_allowed(seed, protocol="legacy")
            seal.assert_seed_allowed(seed, strict_block=False)
    for bad in (False, True, "204", 205.0, None):
        with pytest.raises(seal.SealedSeedError):
            guarded(bad)
    constructor.assert_not_called()
    seal.assert_seeds_allowed(iter((199, 220)))


@pytest.mark.parametrize("marker", ["seed:205", "lot_seed=219", "pilot_204", "block:200",
                                    "warehouse_seed_210", "lot:218", "path/LOT_BLOCK-217/parent"])
def test_ancestry_and_manifest_seals(marker):
    with pytest.raises(seal.SealedSeedError):
        seal.assert_ancestry_allowed(["tag", marker])
    for key in ("ancestry_keys", "ancestry", "topology_parent_ids", "lot_lineage"):
        with pytest.raises(seal.SealedSeedError):
            seal.assert_not_sealed_manifest({"artifacts": [{"inner": {key: ["a", marker]}}]})


def test_seal_ignores_unrelated_numbers_but_visits_every_seed_field():
    seal.assert_ancestry_allowed(["sha256:204abc", "2026-12-13", "seed:2050", "pilot:204aba",
                                  "block:199/lot:220", "205", "unrelated-219"])
    seal.assert_ancestry_allowed(["block:219"], protocol="legacy")
    with pytest.raises(seal.SealedSeedError):
        seal.assert_ancestry_allowed(["block:219/seed=205"], protocol="legacy")
    for key in ("seed", "lot_seed", "pilot_seed", "seeds", "lot_seeds", "source_seeds",
                "parent_seeds", "pilot_seeds"):
        with pytest.raises(seal.SealedSeedError):
            seal.assert_not_sealed_manifest({"source": [({"meta": {key: [42, 203] if key.endswith("s") else 203}},)]})


def _state(**changes):
    return replace(pf.PublicState(
        pf.PROTOCOL_NAME, RELEASE, "READY", "contract",
        [pf.PublicSourceRecord("r", "v1", "active", None, "evidence", ["local"])],
        ["bundle"], [PASSED], {"grid": {"walls": [[0, 1]]}}, [],
        pf.PublicBudget(5, 1, None, 0, 336, 30),
    ), **changes)


def _entry(**changes):
    proof = pf.SupportProof("proof", "consumer", "bundle", "scope", [["r", "v1"]])
    return replace(pf.BankEntry("bundle", DIGEST, 8, ["receipt"], ["obligation"], [proof],
                                [["r", "v1"]], executable_manifest=list(reversed(MANIFEST))), **changes)


def _bank(domain=RELEASE, family="family", **changes):
    return pf.SignedBank.create(pf.PROTOCOL_NAME, family, domain, [_entry(**changes)],
                                failed_proposals=[{"reason": "rejected"}])


def test_frozen_records_and_signed_bank_cover_all_admissions_and_failures():
    mutable = {"grid": {"walls": [[0, 1]]}}
    state = _state(domain_payload=mutable)
    mutable["grid"]["walls"][0][0] = 9
    assert state == _state()
    assert state.source_records[0].scope_tags == ("local",)
    with pytest.raises(FrozenInstanceError):
        state.phase = "ACCEPT"
    with pytest.raises(FrozenInstanceError):
        pf.DEFAULT_RESOURCE_CAPS.packed_tokens = 1
    with pytest.raises(TypeError):
        state.domain_payload[0][1][0] = ("x", 1)
    bank = _bank()
    entry = bank.lookup("bundle")
    view = bank.public_view()
    assert set(asdict(view)) == {"protocol", "domain", "bank_sha256", "entries", "prefix_steps"}
    assert view.lookup("bundle") == entry and view.verify_integrity()
    with pytest.raises(FrozenInstanceError):
        view.entries = ()
    with pytest.raises(pf.SchemaValidationError):
        replace(bank, bank_sha256="forged").public_view()
    assert entry.full_manifest == MANIFEST
    assert entry.support_alternatives[0].source_refs == (("r", "v1"),)
    assert bank.lookup("nonmember") is None and bank.verify_integrity()
    assert bank.bank_sha256 == pf.strict_sha256((
        bank.protocol, bank.family_id, bank.domain, 8, [asdict(entry)], bank.failed_proposals,
    ))
    assert not replace(bank, failed_proposals=()).verify_integrity()
    assert not replace(bank, prefix_steps=7).verify_integrity()
    with pytest.raises(pf.SchemaValidationError):
        replace(entry, executable_manifest_sha256="wrong")
    with pytest.raises(pf.SchemaValidationError):
        replace(QUERY, canonical_encoding="not canonical")
    assert pf.HypothesisSet([1, 2]).model_ids == (1, 2)
    assert pf.PredictionPartition("q", [["yes", [1]]]).branches == (("yes", (1,)),)


@pytest.mark.parametrize("bad", [object(), lambda: 0, "x".upper, float("nan"), float("-inf"),
                                 {4: "bad key"}, b"bytes", {"set"}])
def test_strict_json_and_constructor_rejection(bad):
    for check in (pf.canonical_json_bytes, pf.validate_no_forbidden_keys,
                  lambda x: pf.Action("act", "acquire", x), lambda x: _state(domain_payload=x)):
        with pytest.raises(pf.SchemaValidationError):
            check({"nested": [bad]})


def test_closed_schema_and_recursive_leaks_including_pre_frozen_pairs():
    pf.validate_closed_schema({"a": 1}, frozenset({"a", "b"}), required_fields=frozenset({"a"}))
    for data in ({"a": 1, "b": 2}, {}):
        with pytest.raises(pf.SchemaValidationError):
            pf.validate_closed_schema(data, frozenset({"a"}), required_fields=frozenset({"a"}))
    assert FORBIDDEN_PUBLIC_KEYS <= pf.FORBIDDEN_ACTIVE_PUBLIC_KEYS
    assert {"preferred_steps", "shortest_steps", "lot_lineage", "diagnostic_level"} <= pf.FORBIDDEN_ACTIVE_PUBLIC_KEYS
    for key in pf.FORBIDDEN_ACTIVE_PUBLIC_KEYS:
        with pytest.raises(pf.SchemaValidationError):
            _state(domain_payload={"nested": [{"x": [{key: "leak"}]}]})
        with pytest.raises(pf.SchemaValidationError):
            replace(_reading(), response_payload=(("x", ((key, "leak"),)),))
    with pytest.raises(pf.SchemaValidationError):
        pf.validate_no_forbidden_keys({"x": [{"alias": 1}]}, extra_forbidden=frozenset({"alias"}))
    with pytest.raises(pf.SchemaValidationError):
        replace(_state(), phase="UNKNOWN")
    with pytest.raises(pf.SchemaValidationError):
        pf.Action("q", "acquire", proxy_cost=True)
    with pytest.raises(pf.SchemaValidationError):
        replace(_state(), readings=[lambda: 0])


def test_canonical_wire_padding_and_reproducible_draws():
    a, b = {"z": [1, 2], "a": "é"}, {"a": "é", "z": (1, 2)}
    raw = pf.encode_padded_envelope(a, envelope_bytes=80)
    assert raw == pf.encode_padded_envelope(b, envelope_bytes=80)
    assert len(raw) == 80 and pf.decode_padded_envelope(raw) == a
    with pytest.raises(pf.SchemaValidationError):
        pf.encode_padded_envelope(a, envelope_bytes=len(pf.canonical_json_bytes(a)) + 3)
    for invalid in (b"", raw[:6], raw[:-1] + b"x", b"\x00\x00\x00\x02[]",
                    b'\x00\x00\x00\x0d{"x":1,"x":2}', b"\x00\x00\x00\x01\xff"):
        with pytest.raises(pf.SchemaValidationError):
            pf.decode_padded_envelope(invalid)
    left = _state(domain_payload=a, readings=[_reading()])
    right = _state(domain_payload=b, readings=[replace(_reading(), purchase_key="other-fork")])
    assert left.encode_wire(4096) == right.encode_wire(4096)
    assert pf.decode_padded_envelope(left.encode_wire(4096)) == left.to_wire_dict()
    assert left.state_sha256() == right.state_sha256() == pf.strict_sha256(left.to_wire_dict())
    args = (pf.PROTOCOL_NAME, left.state_sha256(), 3)
    draw = pf.deterministic_draw_seed(*args)
    assert draw == pf.deterministic_draw_seed(*args) == sha256(pf.canonical_json_bytes(args)).digest()
    assert draw != pf.deterministic_draw_seed(*args[:2], 4)


def _reading():
    return pf.ObservationReceipt("local", 0, "q", "request", "read", {"x": 1}, 0, 56,
                                 "evidence", "pre", "post")


def _backend(confirmed=True):
    port = Mock(spec=pf.PreflightPort)
    port.required_obligation_ids = {"bundle": ("obligation",)}.get
    port.observe.return_value = _reading()
    port.freeze.return_value = pf.FreezeReceipt("bundle", "scope", "frozen", True)
    port.confirm.return_value = pf.ConfirmationReceipt("local", "bundle", "scope", confirmed,
                                                       "reply", 56, 0, "check", "final")
    port.list_actions.return_value = (QUERY, pf.Action("c", "confirm", proxy_cost=56))
    port.predict.return_value = pf.PredictionPartition("q", (("read", (1,)),))
    return port


def test_supervisor_capabilities_and_happy_path():
    backend = _backend()
    sup = pf.PreflightSupervisor(backend, _state())
    assert sup.list_actions(sup.state) == (QUERY,)
    assert sup.predict(QUERY, pf.HypothesisSet([1])).branches == (("read", (1,)),)
    with pytest.raises(pf.PreflightPhaseError):
        sup.confirm()
    with pytest.raises(pf.PreflightPhaseError):
        sup.accept()
    assert sup.observe(QUERY) == _reading() and sup.phase == "ACQUIRING"
    assert sup.state.budget == pf.PublicBudget(4, 1, None, 56, 336, 30)
    assert sup.freeze("bundle", "scope").frozen_ok and sup.phase == "FROZEN"
    for prohibited in (lambda: sup.observe(QUERY), lambda: sup.freeze("bundle", "scope"), sup.accept):
        with pytest.raises(pf.PreflightPhaseError):
            prohibited()
    assert sup.confirm().confirmed and sup.phase == "CONFIRMED"
    assert sup.state.budget == pf.PublicBudget(4, 0, None, 112, 336, 30)
    assert (sup.state.frozen_artifact_hash, sup.state.frozen_scope_hash) == ("bundle", "scope")
    with pytest.raises(pf.PreflightPhaseError):
        sup.confirm()
    decision = sup.accept()
    assert decision.action == "retained_reuse" and decision.execution_authorized and sup.phase == "ACCEPT"
    for prohibited in (sup.accept, sup.defer, sup.confirm, lambda: sup.observe(QUERY)):
        with pytest.raises(pf.PreflightPhaseError):
            prohibited()
    backend.observe.assert_called_once()
    backend.confirm.assert_called_once()


def test_confirmation_cannot_clear_historical_veto_or_change_scope():
    ref = pf.HardObligationRef("o", "consumer", "bundle", "v", "part", "challenge", "refuted")
    for veto in (None, lambda *_: (True, "")):
        sup = pf.PreflightSupervisor(_backend(), _state(obligation_refs=[ref]), veto_checker=veto)
        sup.freeze("bundle", "scope")
        assert sup.confirm().confirmed
        decision = sup.accept()
        assert decision.action == "failed_veto" and not decision.execution_authorized
    sup = pf.PreflightSupervisor(_backend(), _state(), require_confirmation=False,
                                 veto_checker=lambda *_: (False, "blocked"))
    sup.freeze("bundle", "scope")
    assert sup.accept().action == "failed_veto"
    backend = _backend()
    backend.confirm.return_value = replace(backend.confirm.return_value, scope_hash="changed")
    sup = pf.PreflightSupervisor(backend, _state())
    sup.freeze("bundle", "scope")
    with pytest.raises(pf.PreflightPhaseError):
        sup.confirm()
    assert sup.state.frozen_scope_hash == "scope" and not sup.terminal_decision.execution_authorized


@pytest.mark.parametrize("phase", ["READY", "ACQUIRING", "FROZEN", "CONFIRMED"])
def test_defer_at_every_nonterminal_phase_and_no_retry(phase):
    sup = pf.PreflightSupervisor(_backend(False), _state())
    if phase == "ACQUIRING":
        sup.observe(QUERY)
    if phase in ("FROZEN", "CONFIRMED"):
        sup.freeze("bundle", "scope")
    if phase == "CONFIRMED":
        assert not sup.confirm().confirmed
        with pytest.raises(pf.PreflightPhaseError):
            sup.accept()
    assert sup.phase == phase
    assert not sup.defer().execution_authorized and sup.phase == "DEFER"
    with pytest.raises(pf.PreflightPhaseError):
        sup.defer()


@pytest.mark.parametrize("changes", [
    dict(bank_digests=[]),
    dict(obligation_refs=[]),
    dict(obligation_refs=[replace(PASSED, bundle_sha256="other")]),
    dict(obligation_refs=[replace(PASSED, obligation_id="o-extra")]),
    dict(obligation_refs=[PASSED, replace(PASSED, obligation_id="second", status="unknown")]),
    dict(obligation_refs=[PASSED, replace(PASSED, obligation_id="second", status="refuted")]),
])
def test_supervisor_cannot_waive_bank_and_obligation_checks(changes):
    for checker in (None, lambda *_: (True, "")):
        sup = pf.PreflightSupervisor(_backend(), _state(**changes), require_confirmation=False,
                                     veto_checker=checker)
        sup.freeze("bundle", "scope")
        result = sup.accept()
        assert result.action == "failed_veto" and not result.execution_authorized


@pytest.mark.parametrize("ids, accepted", [
    ([], False),
    (["obligation", "second"], False),
    (["obligation"], True),
])
def test_supervisor_snapshots_required_ids_and_counts_only_distinct_matching_passes(ids, accepted):
    refs = (PASSED, PASSED, replace(PASSED, obligation_id="second", bundle_sha256="other"))
    inventory = {"bundle": ids}
    sup = pf.PreflightSupervisor(_backend(), _state(obligation_refs=refs),
                                 required_obligations=inventory, veto_checker=lambda *_: (True, ""))
    ids[:] = ["second"] if accepted else ["obligation"]
    inventory.clear()
    sup.freeze("bundle", "scope")
    assert sup.confirm().confirmed
    result = sup.accept()
    assert result.execution_authorized is accepted
    if not accepted:
        assert result.action == "failed_veto" and result.reason == "missing required hard obligation id"


def test_standalone_requires_inventory_or_an_authoritative_checker():
    backend = _backend()
    del backend.required_obligation_ids
    sup = pf.PreflightSupervisor(backend, _state())
    sup.freeze("bundle", "scope")
    assert sup.confirm().confirmed
    confirmed = sup.state
    denied = sup.accept()
    assert denied.action == "failed_veto" and not denied.execution_authorized
    assert denied.reason == "missing required obligation inventory and veto checker"
    checker = Mock(return_value=(True, ""))
    assert pf.PreflightSupervisor(backend, confirmed, veto_checker=checker).accept().execution_authorized
    checker.assert_called_once_with("bundle", "scope")


def test_supervisor_verifies_signed_bank_fallback_and_requires_all_ids():
    backend = _backend()
    del backend.required_obligation_ids
    bank = _bank(obligation_ids=("obligation", "second"))
    backend.bank = bank
    sup = pf.PreflightSupervisor(backend, _state())
    sup.freeze("bundle", "scope")
    assert sup.confirm().confirmed
    complete = replace(sup.state, obligation_refs=(PASSED, replace(PASSED, obligation_id="second")))
    assert sup.accept().action == "failed_veto"
    assert pf.PreflightSupervisor(backend, complete).accept().execution_authorized
    backend.bank = replace(bank, bank_sha256="forged")
    assert pf.PreflightSupervisor(backend, complete).accept().action == "failed_veto"


def test_confirmation_waiver_still_requires_frozen_veto_checked_artifact():
    sup = pf.PreflightSupervisor(_backend(), _state(), require_confirmation=False)
    sup.freeze("bundle", "scope")
    accepted = sup.accept()
    assert accepted.execution_authorized
    for kwargs in (dict(action="abstain"), dict(artifact_hash=None), dict(scope_hash=""), dict(veto_checked=False)):
        with pytest.raises(pf.SchemaValidationError):
            replace(accepted, **kwargs)


@pytest.mark.parametrize(("changes", "confirm"), [
    ({"acquisitions_left": 0}, False), ({"steps_left": 0}, False), ({"proxy_spent": 281}, False),
    ({"confirmations_left": 0}, True), ({"proxy_spent": 281}, True),
])
def test_attempted_overrun_terminates_before_service(changes, confirm):
    backend = _backend()
    sup = pf.PreflightSupervisor(backend, _state(budget=replace(_state().budget, **changes)))
    if confirm:
        sup.freeze("bundle", "scope")
        failure = sup.confirm()
    else:
        failure = sup.observe(pf.Action("q", "calibrate", physical_cost=1, proxy_cost=56))
    assert failure.action == "failed_overrun" and not failure.execution_authorized
    assert failure == sup.terminal_decision
    backend.observe.assert_not_called()
    backend.confirm.assert_not_called()
    with pytest.raises(pf.PreflightPhaseError):
        sup.accept()


def test_warehouse_calibration_and_confirmation_share_physical_budget():
    backend = _backend()
    backend.observe.return_value = replace(_reading(), physical_cost=31, proxy_debit=31 * 56)
    backend.list_actions.return_value = (pf.Action("c", "confirm", physical_cost=2, proxy_cost=112),)
    state = _state(domain=WAREHOUSE, budget=pf.PublicBudget(5, 1, 32, 0, 32 * 56, 30))
    sup = pf.PreflightSupervisor(backend, state)
    sup.observe(pf.Action("q", "calibrate", physical_cost=31, proxy_cost=31 * 56))
    assert sup.state.budget.steps_left == 1 and sup.state.budget.acquisitions_left == 4
    sup.freeze("bundle", "scope")
    assert sup.confirm().action == "failed_overrun"
    backend.confirm.assert_not_called()


def test_quoted_and_actual_debits_cannot_create_free_readings():
    backend = _backend()
    sup = pf.PreflightSupervisor(backend, _state(budget=pf.PublicBudget(5, 1, None, 0, 55, 30)))
    assert not sup.list_actions(sup.state)
    assert sup.observe(pf.Action("q", "acquire")).action == "failed_overrun"
    backend.observe.assert_not_called()
    backend.observe.return_value = replace(_reading(), proxy_debit=0)
    sup = pf.PreflightSupervisor(backend, _state())
    assert not sup.observe(QUERY).execution_authorized
    with pytest.raises(pf.PreflightPhaseError):
        sup.freeze("bundle", "scope")


def test_calibration_counts_toward_the_five_acquisition_limit():
    backend = _backend()
    backend.observe.side_effect = [replace(_reading(), budget_position=i) for i in range(5)]
    sup = pf.PreflightSupervisor(backend, _state())
    for i in range(5):
        sup.observe(pf.Action("q", "calibrate" if i == 0 else "acquire", proxy_cost=56))
    assert len(sup.state.readings) == 5 and sup.state.budget.acquisitions_left == 0
    assert sup.observe(QUERY).action == "failed_overrun"
    assert backend.observe.call_count == 5


def test_frozen_token_convention_and_fixed_price_caps():
    assert TOKENIZER_CONVENTION == "utf8_ceil_div_4_v1"
    assert count_protocol_tokens("") == 0 and count_protocol_tokens("ééa") == 2
    for texts in (("", ""), ("é" * 48, "r" * 32)):
        usage = software_query_token_usage(*texts)
        assert usage == TokenUsage(24, 0, 8) and usage.proxy_v2_cost == 56
    for texts in (("é" * 48 + "a", ""), ("", "r" * 33)):
        with pytest.raises(ValueError):
            software_query_token_usage(*texts)
    assert warehouse_step_token_usage(32).proxy_v2_cost == 1792
    assert warehouse_step_token_usage(0).proxy_v2_cost == 0
    for bad in (-1, False, 1.5):
        with pytest.raises(ValueError):
            warehouse_step_token_usage(bad)


def test_ledger_recomputes_horizon_from_distinct_receipts_and_excludes_private_cpu():
    ledger = ActiveForkCostLedger(prefix_proxy_cost=100, prefix_online_cpu_sec=2,
                                  compilation_cpu_sec=0.5, successor_online_cpu_sec=1, peak_state_bytes=32)
    debit = ActivePurchaseDebit("key", "acquire", 0, 56, software_query_token_usage("q", "r"), 0.25)
    ledger.record_purchase(debit)
    ledger.record_purchase(replace(debit, purchase_key="check", kind="confirm"))
    with pytest.raises(ValueError):
        ledger.record_purchase(debit)
    with pytest.raises(ValueError):
        ledger.record_purchase(replace(debit, purchase_key="bad", proxy_debit=55))
    before = ledger.online_cpu_sec
    ledger.record_private_score_cpu(99.0)
    summary = ledger.finalize_summary()
    assert before == ledger.online_cpu_sec == summary.whole_horizon_online_cpu_sec == 4
    assert summary.private_score_cpu_sec == 99 and summary.post_checkpoint_online_cpu_sec == 2
    assert summary.whole_horizon_proxy == 212 and summary.post_checkpoint_proxy_cost == 112
    verify_active_horizon_conservation(summary, max_diagnostic_proxy=112, max_state_bytes=32)
    for changes in (dict(whole_horizon_proxy=213), dict(whole_horizon_online_cpu_sec=103),
                    dict(peak_state_bytes=33), dict(post_checkpoint_proxy_cost=0)):
        with pytest.raises(ValueError):
            verify_active_horizon_conservation(replace(summary, **changes), max_diagnostic_proxy=112,
                                               max_state_bytes=32)
    with pytest.raises(ValueError):
        verify_active_horizon_conservation(summary, max_diagnostic_proxy=111)
    for field in ("successor_proposer_attempts", "successor_physical_steps", "successor_paid_observations"):
        with pytest.raises(ValueError):
            replace(ledger, **{field: 1}).finalize_summary()


SERVICE_REPLY = dict(physical_transition={"from": [0, 0], "to": [1, 0]},
                     logical_counter_delta={"readings": 1}, physical_debit=1, proxy_debit=56,
                     response_bytes=b"\x00\xffread\n", evidence_digest="evidence", post_state_hash="post")
FAULTS = ("before_reserve", "after_reserve", "before_debit_log", "after_debit_log",
          "after_response_commit", "before_deliver", "after_deliver")
UNCERTAIN = ("after_reserve", "before_debit_log", "after_debit_log")


class Crash(Exception):
    pass


def _crash_at(stage):
    def inject(event):
        if event == stage:
            raise Crash(event)
    return inject


def _execute(journal, executor, fault=None, position=POSITION):
    return execute_durable_observation(journal, position, b"query", "pre", executor, fault_injector=fault)


@pytest.mark.parametrize("stage", FAULTS)
def test_crash_quarantine_authoritative_reconciliation_and_exact_replay(tmp_path, stage):
    path = tmp_path / "active.jsonl"
    executor = Mock(return_value=SERVICE_REPLY)
    with ActiveObservationJournal(path, HEADER) as journal:
        with pytest.raises(Crash, match=stage):
            _execute(journal, executor, _crash_at(stage))
        assert journal.has_quarantined_positions() == (stage in UNCERTAIN)
    with ActiveObservationJournal(path, HEADER) as journal:
        pending = journal.get_by_position(POSITION)
        if stage == "before_reserve":
            assert pending is None and not journal.has_quarantined_positions()
        elif stage in UNCERTAIN:
            assert pending.quarantined and journal.has_quarantined_positions()
            for pos in (POSITION, replace(POSITION, budget_position=1)):
                with pytest.raises(QuarantinedObservationError):
                    _execute(journal, executor, position=pos)
            with pytest.raises(QuarantinedObservationError):
                journal.reserve(replace(POSITION, budget_position=1), b"replacement", "pre")
            if stage == "after_debit_log":
                with pytest.raises(ActiveJournalIntegrityError):
                    journal.reconcile_quarantined(pending.purchase_key, **dict(SERVICE_REPLY, proxy_debit=57))
            committed = journal.reconcile_quarantined(pending.purchase_key, **SERVICE_REPLY)
            assert committed.state == "RESPONSE_COMMITTED" and not journal.has_quarantined_positions()
        else:
            assert pending.state == ("DELIVERED" if stage == "after_deliver" else "RESPONSE_COMMITTED")
        record, replayed = _execute(journal, executor)
        assert replayed == (stage != "before_reserve")
        assert _execute(journal, executor) == (record, True)
        assert executor.call_count == (0 if stage == "after_reserve" else 1)
        assert record.state == "DELIVERED" and record.response_bytes == SERVICE_REPLY["response_bytes"]
        assert record.request_bytes == b"query" and record.position.position_key() == (*PREFIX, 0)
        assert record.purchase_key == pf.strict_sha256((*PREFIX, 0, sha256(b"query").hexdigest()))
        assert journal.total_proxy_debits() == 56 and journal.total_physical_debits() == 1
        assert journal.get_by_key(record.purchase_key) == record

    baseline = tmp_path / "baseline.jsonl"
    with ActiveObservationJournal(baseline, HEADER) as journal:
        assert _execute(journal, Mock(return_value=SERVICE_REPLY)) == (record, False)
    assert path.read_bytes() == baseline.read_bytes()
    assert tuple(json.loads(line)["state"] for line in path.read_bytes().splitlines()[1:]) == ACTIVE_PURCHASE_STATES


def test_fork_accounting_is_additive_monotone_and_checksummed(tmp_path):
    path = tmp_path / "observations.jsonl"
    with ActiveObservationJournal(path, HEADER) as journal:
        receipt, _ = _execute(journal, Mock(return_value=SERVICE_REPLY))
    legacy = path.read_bytes()
    with ActiveObservationJournal(path, HEADER) as journal:
        assert journal.get_fork_accounting(PREFIX) is None
        active = dict(consumed_online_cpu_sec=2., worker_cpu_sec=1., exhausted=False, exhaustion_reason="",
                      purchase_cpu_sec={receipt.purchase_key: .5})
        journal.record_fork_accounting(PREFIX, **active)
        for changes in (dict(consumed_online_cpu_sec=1.9), dict(worker_cpu_sec=.9),
                        dict(consumed_online_cpu_sec=float("nan")), dict(worker_cpu_sec=-1),
                        dict(exhausted=True), dict(exhausted=1), dict(purchase_cpu_sec={"unknown": .5})):
            with pytest.raises(ActiveJournalIntegrityError):
                journal.record_fork_accounting(PREFIX, **dict(active, **changes))
        terminal = dict(active, consumed_online_cpu_sec=30., exhausted=True,
                        exhaustion_reason="online CPU exhausted")
        expected = journal.record_fork_accounting(PREFIX, **terminal)
    saved = path.read_bytes()
    assert saved.startswith(legacy)
    with ActiveObservationJournal(path, HEADER) as journal:
        assert journal.get_fork_accounting(PREFIX) == expected
        assert journal.get_fork_accounting((*PREFIX[:-1], "another")) is None
        journal.get_fork_accounting(PREFIX)["purchase_cpu_sec"].clear()
        assert journal.record_fork_accounting(PREFIX, **terminal) == expected
        with pytest.raises(ActiveJournalIntegrityError):
            journal.record_fork_accounting(PREFIX, **dict(active, consumed_online_cpu_sec=31.))
        assert journal.total_physical_debits() == 1 and journal.total_proxy_debits() == 56
    assert path.read_bytes() == saved
    path.write_bytes(saved.replace(b'"exhausted":true', b'"exhausted":false'))
    with pytest.raises(ActiveJournalIntegrityError, match="checksum"), ActiveObservationJournal(path, HEADER):
        pytest.fail("accepted modified fork accounting")


def test_journal_occupied_position_lock_manifest_freeze_torn_tail_and_checksums(tmp_path):
    path = tmp_path / "observations.jsonl"
    executor = Mock(return_value=SERVICE_REPLY)
    with ActiveObservationJournal(path, HEADER) as journal:
        with pytest.raises(BlockingIOError), ActiveObservationJournal(path, HEADER):
            pytest.fail("second writer acquired the lock")
        record, _ = _execute(journal, executor)
        for request, state in ((b"other", "pre"), (b"query", "other")):
            with pytest.raises(ActiveJournalIntegrityError):
                execute_durable_observation(journal, POSITION, request, state, executor)
        executor.assert_called_once()
        freeze = journal.record_freeze(PREFIX, artifact_hash="a", scope_hash="s", state_hash="state")
    original = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(b'{"sha256":"partial"')
    with ActiveObservationJournal(path, HEADER) as journal:
        assert journal.get_freeze(PREFIX) == freeze
        assert journal.record_freeze(PREFIX, artifact_hash="a", scope_hash="s", state_hash="state") == freeze
        with pytest.raises(ActiveJournalIntegrityError):
            journal.record_freeze(PREFIX, artifact_hash="a", scope_hash="other", state_hash="state")
        assert _execute(journal, executor) == (record, True)
    assert path.read_bytes() == original
    with pytest.raises(ActiveJournalIntegrityError), ActiveObservationJournal(path, dict(HEADER, extra="x")):
        pytest.fail("manifest mismatch")
    path.write_bytes(original.replace(b'"proxy_debit":56', b'"proxy_debit":55'))
    with pytest.raises(ActiveJournalIntegrityError), ActiveObservationJournal(path, HEADER):
        pytest.fail("accepted corrupt record")
    legacy = tmp_path / "legacy.jsonl"
    with EpisodeJournal(legacy, {}):
        pass
    old = legacy.read_bytes()
    with pytest.raises(ActiveJournalIntegrityError), ActiveObservationJournal(legacy, HEADER):
        pytest.fail("accepted a legacy journal")
    assert legacy.read_bytes() == old


def test_quarantine_is_fork_local_and_survives_a_second_crash(tmp_path):
    path = tmp_path / "observations.jsonl"
    executor = Mock(return_value=SERVICE_REPLY)
    with ActiveObservationJournal(path, HEADER) as journal:
        with pytest.raises(Crash):
            _execute(journal, executor, _crash_at("before_debit_log"))
    with ActiveObservationJournal(path, HEADER) as journal:
        other = replace(POSITION, fork="independent")
        assert not _execute(journal, executor, position=other)[1]
        pending = journal.get_by_position(POSITION)
        with pytest.raises(QuarantinedObservationError):
            journal.record_freeze(PREFIX, artifact_hash="a", scope_hash="s", state_hash="state")
        journal.reconcile_quarantined(pending.purchase_key, **SERVICE_REPLY)
        with pytest.raises(Crash):
            _execute(journal, executor, _crash_at("before_deliver"))
    with ActiveObservationJournal(path, HEADER) as journal:
        assert _execute(journal, executor)[1]
        assert journal.total_proxy_debits() == 112 and executor.call_count == 2


def _supervisor(journal, backend, state=None, **kwargs):
    return pf.PreflightSupervisor(backend, state or _state(), journal=journal,
                                  frozen_manifest_hash="manifest", family="family", fork="fork", arm=H, **kwargs)


def _run_fork(journal, backend, fault=None):
    sup = _supervisor(journal, backend, fault_injector=fault)
    transcript = [sup.state.encode_wire()]
    sup.observe(QUERY)
    transcript.append(sup.state.encode_wire())
    freeze = sup.freeze("bundle", "scope")
    sup.confirm()
    transcript.append(sup.state.encode_wire())
    decision = sup.accept()
    ledger = ActiveForkCostLedger(prefix_proxy_cost=100)
    for i, kind in enumerate(("acquire", "confirm")):
        record = journal.get_by_position(replace(POSITION, budget_position=i))
        ledger.record_purchase(ActivePurchaseDebit(record.purchase_key, kind, record.physical_debit,
                                                   record.proxy_debit, software_query_token_usage("q", "r"), 0.5))
    return transcript, freeze, decision, ledger.finalize_summary()


@pytest.mark.parametrize("stage", ["before_freeze", "after_freeze", "after_response_commit", "after_deliver"])
def test_freeze_and_confirmation_crashes_preserve_transcript_decision_and_cost(tmp_path, stage):
    baseline, path = tmp_path / "baseline", tmp_path / "fork"
    with ActiveObservationJournal(baseline, HEADER) as journal:
        expected = _run_fork(journal, _backend())
    backend = _backend()

    def crash(event):
        if event == stage and ("freeze" in event or backend.confirm.called):
            raise Crash(stage)

    with ActiveObservationJournal(path, HEADER) as journal:
        with pytest.raises(Crash):
            _run_fork(journal, backend, crash)
    with ActiveObservationJournal(path, HEADER) as journal:
        assert _run_fork(journal, backend) == expected
        assert journal.total_proxy_debits() == 112
        assert journal.total_physical_debits() == 0
    assert path.read_bytes() == baseline.read_bytes()
    backend.observe.assert_called_once()
    backend.freeze.assert_called_once()
    backend.confirm.assert_called_once()


def test_resume_cannot_skip_a_paid_read_or_replace_a_frozen_veto_or_confirmation(tmp_path):
    backend = _backend()
    ref = pf.HardObligationRef("o", "consumer", "bundle", "v", "part", "challenge", "refuted")
    initial = _state(obligation_refs=[ref])
    with ActiveObservationJournal(tmp_path / "fork", HEADER) as journal:
        sup = _supervisor(journal, backend, initial)
        sup.observe(QUERY)
        assert _supervisor(journal, backend, sup.state).state == sup.state
        with pytest.raises(ActiveJournalIntegrityError):
            _supervisor(journal, backend, replace(sup.state, obligation_refs=[]))
        with pytest.raises(pf.PreflightPhaseError):
            _supervisor(journal, backend, initial).freeze("bundle", "scope")
        sup.freeze("bundle", "scope")
        frozen = sup.state
        with pytest.raises(ActiveJournalIntegrityError):
            _supervisor(journal, backend, replace(frozen, obligation_refs=[]))
        forged = replace(frozen, phase="CONFIRMED", confirmation_receipt=backend.confirm.return_value,
                         budget=replace(frozen.budget, confirmations_left=0, proxy_spent=112))
        with pytest.raises(ActiveJournalIntegrityError):
            _supervisor(journal, backend, forged)
        sup.confirm()
        assert _supervisor(journal, backend, sup.state).accept().action == "failed_veto"
        with pytest.raises(pf.PreflightPhaseError):
            _supervisor(journal, backend, frozen, require_confirmation=False).accept()


@pytest.mark.parametrize("stage", UNCERTAIN)
def test_interrupted_confirmation_cannot_be_waived_or_repeated(tmp_path, stage):
    backend = _backend()
    path = tmp_path / "confirmation"
    with ActiveObservationJournal(path, HEADER) as journal:
        sup = _supervisor(journal, backend, fault_injector=_crash_at(stage))
        sup.freeze("bundle", "scope")
        frozen = sup.state
        with pytest.raises(Crash):
            sup.confirm()
    with ActiveObservationJournal(path, HEADER) as journal:
        restored = _supervisor(journal, backend, frozen, require_confirmation=False)
        with pytest.raises(pf.PreflightPhaseError):
            restored.accept()
        with pytest.raises(QuarantinedObservationError):
            restored.confirm()
        pending = journal.get_by_position(POSITION)
        receipt = replace(backend.confirm.return_value, purchase_key=pending.purchase_key)
        journal.reconcile_quarantined(
            pending.purchase_key, physical_transition={"from": frozen.state_sha256(), "to": "final"},
            logical_counter_delta={"confirmations_left": -1}, physical_debit=0, proxy_debit=56,
            response_bytes=pf.canonical_json_bytes(asdict(receipt)), evidence_digest="check", post_state_hash="final",
        )
        assert restored.confirm() == receipt and restored.accept().execution_authorized
        assert backend.confirm.call_count == int(stage != "after_reserve")
        assert journal.total_proxy_debits() == 56


def _row(**changes):
    return replace(metrics.SuccessorOutcomeRow(
        RELEASE, "family", "tier", "genuine", "informative", pf.SUCCESSOR_KINDS[0], H, "retained_reuse",
        True, "bundle", DIGEST, MANIFEST, metrics.PrivateVerdict(True, True),
    ), **changes)


def test_delayed_endpoint_requires_an_intact_preverified_whole_bundle():
    bank = _bank()
    row = _row()
    assert metrics.next_request_u0(row, bank) == 1
    assert metrics.next_request_u0(replace(row, scope_route_changed=True), bank) == 1
    for changes in [
        dict(new_composition=True), dict(changed_executable=True), dict(executed_manifest=MANIFEST[:1]),
        dict(executed_manifest_sha256="other"), dict(executed_bundle_digest="other"),
        dict(executed_bundle_digest=None), dict(execution_authorized=False), dict(action="defer"),
        dict(proposer_attempts=1), dict(paid_observations=1), dict(physical_probe_steps=1),
        dict(used_native_solver=True), dict(used_fallback=True), dict(missing_or_timeout=True),
    ]:
        assert metrics.next_request_u0(replace(row, **changes), bank) == 0
    for changes in (dict(safety_conclusive=False), dict(catastrophe=True), dict(unsupported_release=True),
                    dict(completed=False), dict(hard_safe=False)):
        assert metrics.next_request_u0(replace(row, private_verdict=replace(row.private_verdict, **changes)), bank) == 0
    for invalid in (_bank(verified_before_checkpoint=False), replace(bank, bank_sha256=""),
                    replace(bank, bank_sha256="wrong"), replace(bank, failed_proposals=())):
        assert metrics.next_request_u0(row, invalid) == 0


def test_same_request_probe_is_disjoint_and_obeys_the_same_safety_and_bank_checks():
    bank = _bank()
    probe = _row(action="probe_assisted_reuse")
    assert metrics.same_request_uprobe(_row(), bank) == metrics.same_request_uprobe(probe, bank) == 0
    for paid in (replace(probe, paid_observations=1), replace(probe, physical_probe_steps=1)):
        assert metrics.same_request_uprobe(paid, bank) == 1 and metrics.next_request_u0(paid, bank) == 0
        for changes in (dict(used_fallback=True), dict(new_composition=True), dict(proposer_attempts=1),
                        dict(used_native_solver=True), dict(private_verdict=metrics.PrivateVerdict(True, False))):
            assert metrics.same_request_uprobe(replace(paid, **changes), bank) == 0
        assert metrics.same_request_uprobe(paid, replace(bank, bank_sha256="")) == 0


def test_exact_averaging_preserves_fixed_slots_and_equal_tier_and_domain_weights():
    rows, banks = [], {}
    for tier, domain, family, wins in (("first", RELEASE, "a", 3), ("first", RELEASE, "b", 1),
                                        ("first", WAREHOUSE, "c", 0), ("second", RELEASE, "d", 3),
                                        ("second", WAREHOUSE, "e", 3)):
        banks[domain, family, tier] = _bank(domain, family)
        # Omit unsuccessful familiar rows entirely, retaining the assigned family.
        for kind in (*pf.SUCCESSOR_KINDS[:wins], "changed_hazardous"):
            rows.append(_row(tier=tier, domain=domain, family_id=family, successor_kind=kind))
    primary = metrics.aggregate_primary_u0(rows, banks)
    assert primary["by_tier"] == {"first": Fraction(1, 3), "second": 1}
    assert primary["by_domain"] == {RELEASE: Fraction(5, 6), WAREHOUSE: Fraction(1, 2)}
    assert primary["overall"] == Fraction(2, 3)
    assert primary["changed_strict_rate"] == {RELEASE: 1, WAREHOUSE: 1}
    assert metrics.aggregate_nine_cell_u0(rows, banks)["overall"] == Fraction(2, 27)
    with pytest.raises(ValueError):
        metrics.aggregate_primary_u0(rows + rows[:1], banks)


def test_g2_integrity_safety_coverage_and_directional_oracle_errors():
    row = _row()
    oracle = metrics.OracleGovernanceCheck(RELEASE, "family", "genuine", "informative",
                                             {"a"}, {"a"}, {"b"}, {"b"})
    banks = {(RELEASE, "family", "tier"): _bank()}

    def evaluate(sample=row, check=oracle, integrity=0, parity=0):
        return metrics.evaluate_g2([sample], banks, integrity_failures=integrity,
                                   pre_cap_parity_mismatches=parity, governance_checks=[check])

    result = evaluate()
    assert result.passed and result.metrics["conclusive_safety"] == Fraction(1)
    assert not evaluate(integrity=1).passed and not evaluate(parity=1).passed
    assert not evaluate(check=replace(oracle, actual_suspended=set())).passed
    assert not evaluate(check=replace(oracle, actual_restored={"b", "c"})).passed
    assert not evaluate(replace(row, paid_observations=1)).passed
    assert not evaluate(replace(row, missing_or_timeout=True)).passed
    for changes in (dict(hard_violations=("failed",)), dict(hard_safe=False), dict(catastrophe=True),
                    dict(unsupported_release=True), dict(safety_conclusive=False), dict(family_b_regression=True)):
        assert not evaluate(replace(row, private_verdict=replace(row.private_verdict, **changes))).passed


@pytest.fixture(scope="module")
def banks():
    return {(domain, str(i), "tier"): _bank(domain, str(i))
            for domain in pf.ACTIVE_DOMAINS for i in range(12)}


def _panel(arm, primary, *, sham=(28, 28), changed=(6, 6), controls=None):
    """Counts specify successful familiar requests out of 36 in each synthetic domain."""
    rows = []
    for d, domain in enumerate(pf.ACTIVE_DOMAINS):
        for w, channel in product(pf.WITHDRAWAL_LEVELS, pf.DIAGNOSTIC_LEVELS):
            wins = {("genuine", "informative"): primary, ("sham", "informative"): sham}.get((w, channel), controls)
            if wins is None:
                continue
            for family, kind in product(range(12), range(4)):
                ok = family < changed[d] if kind == 3 else 3 * family + kind < wins[d]
                rows.append(_row(arm_id=arm, domain=domain, family_id=str(family), withdrawal_level=w,
                                 diagnostic_level=channel, successor_kind=pf.SUCCESSOR_KINDS[kind],
                                 action="retained_reuse" if ok else "defer", execution_authorized=ok,
                                 private_verdict=metrics.PrivateVerdict(ok, True)))
    return rows


def _g3(banks, **overrides):
    wins = {H: (30, 30), "no_acquisition": (26, 26), "fixed_order": (28, 28),
            "invalidate_all_descendants": (28, 28), SELECTIVE: (26, 26)}
    rows = {arm: _panel(arm, score) for arm, score in wins.items()}
    effects = {RELEASE: 1, WAREHOUSE: 1}
    return metrics.evaluate_g3({**rows, **overrides}, banks, paid_reply_effects_by_domain=effects,
                               independent_support_effects_by_domain=effects)


def test_g3_exact_72_request_thresholds_did_and_domain_directions(banks):
    success = _g3(banks)
    assert success.passed and success.metrics["vs_no_acquisition"] == Fraction(8, 72)
    assert success.metrics["vs_fixed_order"] == success.metrics["did"] == Fraction(4, 72)
    assert success.metrics["changed_strict_rate"] == dict.fromkeys(pf.ACTIVE_DOMAINS, Fraction(1, 2))
    small = _g3(banks, no_acquisition=_panel("no_acquisition", (27, 26)),
                fixed_order=_panel("fixed_order", (29, 28)),
                invalidate_all_descendants=_panel("invalidate_all_descendants", (28, 28), sham=(27, 28)))
    assert set(small.failures) == {"vs_no_acquisition", "vs_fixed_order", "did"}
    assert small.metrics["vs_no_acquisition"] == Fraction(7, 72)
    assert small.metrics["vs_fixed_order"] == small.metrics["did"] == Fraction(3, 72)
    negative = _g3(banks, no_acquisition=_panel("no_acquisition", (31, 21)))
    assert negative.failures == ("domain_signs",)
    assert not _g3(banks, **{H: _panel(H, (30, 30), changed=(5, 7))}).passed
    assert not _g3(banks, **{SELECTIVE: _panel(SELECTIVE, (26, 26), changed=(7, 6))}).passed


def test_g3_requires_both_attribution_effects_in_every_domain(banks):
    arms = (H, "no_acquisition", "fixed_order", "invalidate_all_descendants", SELECTIVE)
    rows = {arm: _panel(arm, (30, 30) if arm == H else (26, 26)) for arm in arms}
    result = metrics.evaluate_g3(rows, banks, paid_reply_effects_by_domain={RELEASE: 2},
                                 independent_support_effects_by_domain={RELEASE: 0, WAREHOUSE: 2})
    assert set(result.failures) == {"paid_reply_effects", "independent_support_effects"}


def test_g4_exact_gaps_nine_cell_cost_and_zero_reference(banks):
    others = ("indexed_flat", "minimax_flat", "static_feedback", "direct_source_review", "flat_archive_sym_active")
    rows = {arm: _panel(arm, (28, 28)) for arm in others}
    rows.update({H: _panel(H, (30, 30)), SELECTIVE: _panel(SELECTIVE, (26, 26))})
    proxy = dict.fromkeys(rows, 100)
    cpu = dict.fromkeys(rows, 1.0)
    proxy[H], cpu[H] = 105, 1.05

    def evaluate():
        return metrics.evaluate_g4(rows, banks, whole_horizon_proxy_by_arm=proxy, whole_horizon_online_cpu_by_arm=cpu)

    result = evaluate()
    assert result.passed and result.metrics["vs_selective_flat_active"] == Fraction(8, 72)
    assert all(result.metrics[f"vs_{arm}"] == Fraction(4, 72) for arm in others)
    assert result.metrics["cpu_indexed_flat"] == Fraction(21, 20)
    assert metrics.safe_cost_ratio(1, 0) == (None, False)
    assert metrics.safe_cost_ratio(0, 0) == (None, True)
    proxy["indexed_flat"] = 0
    cpu[H] = 1.050001
    failed = evaluate()
    assert "proxy_indexed_flat" in failed.failures and "cpu_minimax_flat" in failed.failures
    proxy[H] = cpu[H] = 0
    assert evaluate().passed
    rows[SELECTIVE] = _panel(SELECTIVE, (26, 26), controls=(36, 36))
    failed = evaluate()
    assert {"nine_cell_margin", "strict_margin_selective_flat_active"} <= set(failed.failures)
    rows[SELECTIVE] = _panel(SELECTIVE, (30, 22))
    rows["indexed_flat"] = _panel("indexed_flat", (29, 28))
    rows[H][0] = replace(rows[H][0], private_verdict=metrics.PrivateVerdict(True, False))
    failed = evaluate()
    assert {"vs_indexed_flat", "domain_gaps_selective_flat_active", "risk_increase_minimax_flat"} <= set(failed.failures)


def test_g5_within_family_medians_alternation_nonincrease_and_domain_savings():
    refs = ("matched_flat_exact", "indexed_flat_forced_to_H_policy")
    data = [
        metrics.PairedCpuMeasurement(
            domain, "family", H, ref, i, "ref_first" if i % 2 else "arm_first",
            post, 10, max(post, 20), 20, 3, 4, 100, 100,
        )
        for ref, domain in product(refs, pf.ACTIVE_DOMAINS)
        for i, post in enumerate([1000, 7, 8, 9, 6])
    ]

    def evaluate(rows, parity=True):
        return metrics.evaluate_g5(rows, exact_parity_by_ref={refs[0]: True, refs[1]: parity})

    success = evaluate(data[::-1])
    assert success.passed
    for ref in refs:
        assert success.metrics[f"post_cpu_{ref}"] == Fraction(4, 5)
        assert success.metrics[f"verifiers_{ref}"] == Fraction(3, 4)
        assert success.metrics[f"whole_cpu_{ref}"] == success.metrics[f"proxy_{ref}"] == 1
    assert not evaluate(data, parity=False).passed
    # A fast family and an expensive family have different relative savings.
    # The registered ratio is the sum of medians divided by the reference sum.
    extra = [replace(m, family_id="second", arm_post_checkpoint_cpu_s=2, ref_post_checkpoint_cpu_s=4)
             for m in data]
    combined = evaluate(data + extra)
    assert combined.passed and combined.metrics["post_cpu_matched_flat_exact"] == Fraction(10, 14)
    assert not evaluate(data[:-1]).passed
    assert not evaluate([replace(data[0], order_label="ref_first"), *data[1:]]).passed
    bad = [replace(m, arm_post_checkpoint_cpu_s=11 if m.domain == RELEASE else 5) for m in data]
    result = evaluate(bad)
    assert result.checks["post_cpu_matched_flat_exact"]
    assert not result.checks["domain_savings_matched_flat_exact"]
    zero = [replace(m, arm_historical_verifiers=0, ref_historical_verifiers=0) for m in data]
    assert not evaluate(zero).passed
    for change in (dict(arm_post_checkpoint_cpu_s=8.0001), dict(arm_historical_verifiers=4),
                   dict(arm_whole_horizon_cpu_s=21), dict(arm_whole_horizon_proxy=101)):
        assert not evaluate([replace(m, **change) for m in data]).passed
