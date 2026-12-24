"""Cycle 40 offline fixtures for the paired Q2 harness and independent invoices."""

import ast
import sys
from dataclasses import FrozenInstanceError, fields, replace
from fractions import Fraction
from hashlib import sha256
from importlib.util import resolve_name
from itertools import combinations, product
from pathlib import Path
from types import MappingProxyType

import pytest

from hegel_dual.controls.flat_exact import FlatState
from hegel_dual.core.engine import certified_map
from hegel_dual.core.schema import (
    ActionTuple, BudgetRecord, ClaimRecord, ContextRecord, CoreState, EvidenceStatus,
    ObservationRecord, VerifierReceipt, canonical_json,
)
from hegel_dual.q2 import generator, harness, metering, solvers, spec, verifiers


@pytest.fixture(scope="module", params=spec.FORMALISMS)
def suite(request):
    return generator.generate_q2_fixture_suite(master_seed="track-40-3-tests", formalism=request.param)


def test_offline_imports_and_authority():
    assert spec.OFFICIAL_SEED_EXECUTION_AUTHORIZED is False
    assert spec.OFFICIAL_MATERIALIZATION_AUTHORIZED is False
    assert spec.STUDY_RUN_AUTHORIZED is False
    permitted = {
        "hegel_dual.core.engine", "hegel_dual.core.schema", "hegel_dual.controls.flat_exact",
        "hegel_dual.policy.policies", "hegel_dual.stage0.path_pb_preregistration",
        "hegel_dual.q2.spec", "hegel_dual.q2.generator", "hegel_dual.q2.verifiers",
        "hegel_dual.q2.metering", "hegel_dual.q2.solvers", "hegel_dual.q2.harness",
    }
    for module in (metering, solvers, harness):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                path = resolve_name("." * node.level + (node.module or ""), module.__package__)
                if path == "hegel_dual.stage0.path_pb_preregistration":
                    assert {n.name for n in node.names} <= {
                        "adverse_tie_permutation_rank", "check_open_loop_invariance",
                        "evaluate_k3_mechanism_criteria", "compute_interaction",
                        "question_net_utility", "score_equal_base_views", "k2_binary_threshold_check",
                    }
                names = ([f"{path}.{n.name}" for n in node.names]
                         if path == "hegel_dual.q2" else [path])
            elif isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            else:
                continue
            for name in names:
                if name in permitted:
                    continue
                top = name.partition(".")[0]
                assert top in sys.stdlib_module_names
                assert top not in {"urllib", "socket", "http", "ftplib", "subprocess"}


@pytest.mark.parametrize("namespace", ["official", "preview", "fixture ", "", False, None])
def test_harness_authority_precedes_input_access(namespace):
    for func, args in (
        (harness.run_45_dispatch_checks, ({},)),
        (harness.run_two_world_and_erasure_audit, ({}, "missing")),
        (harness.run_negative_control_worlds_check, ({},)),
        (harness.run_post_seal_auditor_invariance, ((),)),
        (harness.run_q2_mutant_suite, ()),
        (harness.estimate_q2_compute_envelope, ()),
        (solvers.run_single_cell_fixture, ({}, "P000")),
    ):
        with pytest.raises(PermissionError):
            func(*args, namespace=namespace)
    with pytest.raises(PermissionError):
        harness.run_stratified_permutation_diagnostic({}, master_seed="test", namespace=namespace)
    with pytest.raises(PermissionError):
        harness.evaluate_q2_manifest_verdict(formalism="M-CFG", namespace=namespace)


@pytest.mark.parametrize("flag", [
    "OFFICIAL_SEED_EXECUTION_AUTHORIZED", "OFFICIAL_MATERIALIZATION_AUTHORIZED", "STUDY_RUN_AUTHORIZED",
])
def test_changed_authority_also_blocks_fixture_harness(monkeypatch, flag):
    monkeypatch.setattr(spec, flag, True)
    with pytest.raises(PermissionError):
        harness.estimate_q2_compute_envelope()


def test_tariff_and_caps_match_the_protocol():
    assert metering.TARIFF_VERSION == "hegel_dual.q2.tariff.v2_8"
    names = (
        "table_transition tuple_inspect literal_inspect clause_propagate conflict_analyze "
        "proof_symbol map_check dep_check index_op param_op replay_step verifier_call "
        "translation_op cache_op invalidation_op fit_op core_action_mirror failure_charge"
    ).split()
    assert isinstance(metering.PRIMITIVE_TARIFF_V2_8, MappingProxyType)
    assert metering.PRIMITIVE_TARIFF_V2_8 == dict.fromkeys(names, 1)
    assert all(type(price) is int for price in metering.PRIMITIVE_TARIFF_V2_8.values())
    assert metering.MATCHED_PANEL_CAP == 800_000 == 2 * metering.MATCHED_PREFIX_CAP
    assert metering.STREAM_PANEL_CAP == 200_000 == 2 * metering.STREAM_PREFIX_CAP
    assert metering.COLD_CLIENT_CAP == 50_000 and metering.PROOF_SYMBOL_CAP == 16_384
    assert metering.K2_TOTAL_CAP == 300_000 == 3 * metering.K2_STAGE_CAP
    assert metering.WORKER_LIMIT == 1 and metering.MEMORY_LIMIT_BYTES == 1 << 30
    assert (metering.BLOCK_WALL_CAP_S, metering.ATTEMPT_WALL_CAP_S) == (60, 10)
    record = metering.WallComplianceRecord("fit", 1, 1 << 30, 60, 10, 0.1, True)
    assert canonical_json(record) == canonical_json(replace(record, observed_wall_s=0.9))
    with pytest.raises(FrozenInstanceError):
        record.compliant = False


def _reconcile(ledger):
    report = metering.reconstruct_and_verify_invoice(
        ledger.events, cap_units=ledger.cap_units, cap_symbols=ledger.cap_symbols)
    assert report["spent_units"] == ledger.spent_units == sum(e.units for e in ledger.events)
    assert report["spent_symbols"] == ledger.spent_symbols == sum(e.proof_symbols for e in ledger.events)
    assert report["event_count"] == len(ledger.events)
    assert report["tariff_version"] == metering.TARIFF_VERSION
    assert "wall" not in canonical_json(report)


def test_monitor_nested_records_reconcile_off_wire():
    with metering.ResourceMonitor("panel") as block:
        with metering.ResourceMonitor("client", attempt=True, client_id="c1") as attempt:
            metering.MeteredLedger().charge("solve", "tuple_inspect")
    summary = block.summary()
    assert summary["wall_compliance_clean"] and summary["records"] == (attempt.record, block.record)
    assert summary["attempt_count"] == summary["block_count"] == 1
    assert (attempt.record.record_kind, attempt.record.client_id) == ("ATTEMPT", "c1")
    assert (block.record.record_kind, block.record.client_id) == ("BLOCK", "")
    assert not replace(attempt.record, client_id="").verify()
    assert not replace(block.record, record_kind="OTHER").verify()
    for entry in summary["records"]:
        assert entry.verify() and 0 < entry.peak_rss_bytes <= entry.process_tree_memory_bytes <= 1 << 30
        assert canonical_json(entry) == "{}"
        assert not replace(entry, observed_wall_s=61).verify()
        assert not replace(entry, peak_rss_bytes=(1 << 30) + 1).verify()
        assert not replace(entry, process_tree_memory_bytes=(1 << 30) + 1).verify()
    for patch in (dict(worker_count=True), dict(worker_count=2), dict(memory_limit_bytes=1 << 31),
                  dict(attempt_wall_cap_s=11), dict(block_wall_cap_s=61),
                  dict(attempt=True, client_id=""), dict(client_id="c1")):
        with pytest.raises(ValueError):
            metering.ResourceMonitor("invalid", **patch)


@pytest.mark.parametrize("attempt,elapsed,memory_kib,exception", [
    (True, 10.01, 1, TimeoutError), (False, 60.01, 1, TimeoutError),
    (True, 1, (1 << 20) + 1, MemoryError),
])
def test_monitor_enforces_limits(monkeypatch, attempt, elapsed, memory_kib, exception):
    from types import SimpleNamespace

    now = 100

    def usage(who):
        assert who in (metering.resource.RUSAGE_SELF, metering.resource.RUSAGE_CHILDREN)
        return SimpleNamespace(ru_maxrss=memory_kib if who == metering.resource.RUSAGE_SELF else 0)

    monkeypatch.setattr(metering, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(metering.resource, "getrusage", usage)
    with pytest.raises(exception):
        with metering.ResourceMonitor("slow", attempt=attempt) as monitor:
            now += elapsed
    assert not monitor.record.compliant and not monitor.summary()["wall_compliance_clean"]


def test_process_tree_memory_covers_linux_peaks_and_children(monkeypatch):
    from io import StringIO
    from types import SimpleNamespace

    usage = {metering.resource.RUSAGE_SELF: 7, metering.resource.RUSAGE_CHILDREN: 29}

    def proc(path, *, encoding):
        assert path == "/proc/self/status"
        return StringIO("VmPeak:   23 kB\nVmHWM:   17 kB\n")

    monkeypatch.setattr(metering, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(metering, "open", proc, raising=False)
    monkeypatch.setattr(metering.resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=usage[who]))
    with metering.ResourceMonitor("panel") as panel:
        pass
    assert panel.record.peak_rss_bytes == 17 * 1024
    assert panel.record.peak_virtual_bytes == 23 * 1024
    assert panel.record.process_tree_memory_bytes == (17 + 29) * 1024
    usage[metering.resource.RUSAGE_CHILDREN] = (1 << 20) - 16
    with pytest.raises(MemoryError):
        with metering.ResourceMonitor("panel") as panel:
            pass
    assert not panel.record.verify()


def test_standalone_flat_accounting_and_guard_purchase_index(monkeypatch):
    cls = metering.FlatSurroundingLedger
    assert not issubclass(cls, metering.MeteredLedger)
    monkeypatch.setattr(metering.MeteredLedger, "charge", lambda *a, **k: pytest.fail("shared debit"))
    parent = cls(cap_units=4, cap_symbols=1)
    child = cls(parent=parent)
    with metering.flat_execution():
        guard = _episode()
        action = ActionTuple("REQUEST_PROBE", probe_slot="x")
        binding = ("a" * 64, "b" * 64, True)
        event, called = guard.dispatch(
            action, lambda a: ObservationRecord(probe_slot=a.probe_slot, payload="PRESERVED"),
            "buy", surrounding=child, probe_binding=binding)
    assert called and event.charged == 2
    assert child.paid_probes == {spec.canonical_sha256(event): (guard.episode_id, *binding)}
    with pytest.raises(TypeError):
        child.paid_probes["x"] = binding
    child.charge("proof", "proof_symbol")
    assert child.effective_remaining == 1 and not child.can_afford("proof_symbol")
    with pytest.raises(metering.ProofSymbolCapExceededError):
        child.charge("proof", "proof_symbol")
    with pytest.raises(metering.SurroundingBudgetExceededError):
        child.charge("verify", "literal_inspect", 2)
    assert parent.events == child.events and child.spent_units == 3
    _reconcile(child)
    _reconcile(parent)


@pytest.mark.parametrize("cls", (metering.MeteredLedger, metering.FlatSurroundingLedger))
def test_compact_inspection_runs_retain_caps_and_order(cls):
    panel = cls(cap_units=7, compact=True)
    client = cls(parent=panel)
    client.charge("base", "literal_inspect", 2)
    previous = panel.events
    client.charge("base", "literal_inspect")
    client.charge("step", "literal_inspect")
    client.charge("step", "literal_inspect", detail="row")
    client.charge("step", "literal_inspect")
    sibling = cls(parent=panel)
    sibling.charge("step", "literal_inspect")
    with pytest.raises(metering.SurroundingBudgetExceededError):
        sibling.charge("step", "literal_inspect")
    assert previous[0].count == 2
    assert [e.count for e in panel.events] == [3, 1, 1, 1, 1]
    assert panel.events[:-1] == client.events
    for ledger in (client, sibling, panel):
        _reconcile(ledger)


def test_proof_symbol_count_is_bound_at_charge_and_reconstruction():
    zero = metering.MeteredLedger(cap_symbols=0)
    assert not zero.can_afford("proof_symbol", 16_385)
    with pytest.raises(metering.ProofSymbolCapExceededError):
        zero.charge("verify", "proof_symbol", 16_385)
    assert not zero.events
    ledger = metering.MeteredLedger()
    for symbols in (1, 3):
        with pytest.raises(ValueError, match="proof_symbol count must match units"):
            ledger.charge("verify", "proof_symbol", 2, proof_symbols=symbols)
    event = ledger.charge("verify", "proof_symbol", 2)
    assert event.proof_symbols == event.count == ledger.spent_symbols == 2
    for symbols in (0, 1, 3):
        # The forged totals still add up. The event itself must be rejected.
        forged = replace(event, proof_symbols=symbols, cumulative_symbols=symbols)
        with pytest.raises(ValueError, match="proof_symbol count must match units"):
            metering.reconstruct_and_verify_invoice(
                (forged,), cap_units=ledger.cap_units, cap_symbols=ledger.cap_symbols)


def test_parent_and_child_caps_are_atomic_and_never_refund():
    grandparent = metering.MeteredLedger(cap_units=10, cap_symbols=3)
    grandparent.charge("setup", "index_op", 5)
    parent = metering.MeteredLedger(cap_units=8, cap_symbols=5, parent=grandparent)
    child = metering.MeteredLedger(cap_units=7, cap_symbols=4, parent=parent)
    assert child.effective_remaining == 5
    child.charge("test", "proof_symbol", 3, proof_symbols=3)
    ledgers = (grandparent, parent, child)
    original = [ledger.events for ledger in ledgers]
    with pytest.raises(metering.ProofSymbolCapExceededError):
        child.charge("test", "proof_symbol", 1, proof_symbols=1)
    assert child.refused_op == "proof_symbol"
    assert [ledger.events for ledger in ledgers] == original
    assert child.can_afford("core_action_mirror", 2)
    child.charge("test", "core_action_mirror", 2)
    assert child.effective_remaining == 0 and child.remaining == 2
    assert not child.can_afford("failure_charge", 1)
    with pytest.raises(metering.SurroundingBudgetExceededError):
        child.charge("test", "failure_charge")
    assert child.refused_op == "failure_charge"
    assert [ledger.spent_units for ledger in ledgers] == [10, 5, 5]
    for ledger in ledgers:
        assert ledger.spent_symbols == 3
        _reconcile(ledger)


def test_exact_attempt_limits_and_tampered_invoice():
    ledger = metering.MeteredLedger(cap_units=50_000, cap_symbols=16_384)
    first = ledger.charge("emit", "proof_symbol", 16_384, proof_symbols=16_384)
    with pytest.raises(metering.ProofSymbolCapExceededError):
        ledger.charge("emit", "proof_symbol", proof_symbols=1)
    last = ledger.charge("check", "literal_inspect", 50_000 - first.units)
    with pytest.raises(metering.SurroundingBudgetExceededError):
        ledger.charge("check", "replay_step")
    with pytest.raises(FrozenInstanceError):
        first.units = 0
    assert ledger.events == (first, last)
    _reconcile(ledger)
    for patch in (dict(seq=1), dict(seq=False), dict(op="unknown"), dict(unit_price=2),
                  dict(unit_price=True), dict(count=True), dict(count=0), dict(count=2**63),
                  dict(units=1), dict(proof_symbols=-1), dict(proof_symbols=1),
                  dict(cumulative_units=1), dict(cumulative_symbols=0)):
        with pytest.raises(ValueError):
            metering.reconstruct_and_verify_invoice(
                (replace(first, **patch), last), cap_units=50_000, cap_symbols=16_384)
    for units, symbols in ((49_999, 16_384), (50_000, 16_383)):
        with pytest.raises(ValueError):
            metering.reconstruct_and_verify_invoice(
                ledger.events, cap_units=units, cap_symbols=symbols)


def test_charges_are_bounded_native_integers():
    ledger = metering.MeteredLedger()
    with pytest.raises(ValueError):
        ledger.charge("fee", "unknown")
    for value in (True, -1, 1.0, 2**63):
        with pytest.raises(ValueError):
            ledger.charge("fee", "proof_symbol", value)
        with pytest.raises(ValueError):
            ledger.charge("fee", "proof_symbol", proof_symbols=value)
    with pytest.raises(ValueError):
        ledger.charge("fee", "index_op", 0)
    assert ledger.events == ()


def _episode(*, kind="D2_MENU", name="menu-1", tracker=None, spent=0):
    claims = {name: ClaimRecord(name, "ctx") for name in ("source", "target")}
    contexts = {"ctx": ContextRecord("ctx", "v1")}
    versions = {"upstream": "1"}
    core = CoreState(tuple(claims.values()), tuple(contexts.values()), budget=BudgetRecord(spent),
                     external_versions=tuple(versions.items()))
    flat = FlatState(claims, contexts, budgets_tbl={"episode": spent}, versions_tbl=versions)
    return metering.CoreEpisodeGuard(kind, name, core, flat, tracker)


def _parity(guard):
    assert canonical_json(guard.core_state) == canonical_json(guard.flat_state.snapshot())
    assert guard.core_state.audit == tuple(guard.flat_state.log_tbl.values())


def test_episode_init_checks_full_wire_and_kind():
    with pytest.raises(AssertionError):
        metering.CoreEpisodeGuard("D2_MENU", "bad", CoreState(prior_offered=True), FlatState({}, {}))
    with pytest.raises(ValueError):
        _episode(kind="retry")


@pytest.mark.parametrize("fault", ["event", "state"])
def test_guard_detects_independent_flat_state_or_event_divergence(monkeypatch, fault):
    original = metering.flat_step

    def faulty(*args):
        state, event = original(*args)
        if fault == "event":
            return state, replace(event, rng_token="different")
        return replace(state, prior_offered=True), event

    monkeypatch.setattr(metering, "flat_step", faulty)
    guard = _episode()
    ledger = metering.MeteredLedger()
    with pytest.raises(AssertionError):
        guard.dispatch(ActionTuple("ATTEMPT_CANDIDATE"), lambda _: ObservationRecord(),
                       "rng", surrounding=ledger)
    assert ledger.spent_units == 2


def test_both_exact_episode_caps_are_inclusive():
    guard = _episode(spent=14)
    ledger = metering.MeteredLedger(cap_units=2)
    probe = ActionTuple("REQUEST_PROBE", probe_slot="last")
    event, called = guard.dispatch(probe, lambda a: ObservationRecord(probe_slot=a.probe_slot),
                                   "rng", surrounding=ledger)
    assert called and event.charged == ledger.spent_units == 2 and event.spent == 16
    stop, _ = guard.dispatch(ActionTuple("ABSTAIN_OR_STOP"), lambda _: ObservationRecord(),
                             "stop", surrounding=ledger)
    assert stop.charged == 0 and stop.verdict == "ABSTAIN_OR_STOP" and len(ledger.events) == 1
    _parity(guard)


@pytest.mark.parametrize("first", ["paid", "refused", "invalid", "stop", "denied", "failure"])
@pytest.mark.parametrize("second_slot", ["routine", "derived"])
def test_menu_opportunity_is_consumed_before_evaluation(first, second_slot):
    def run():
        guard = _episode()
        assert not guard.menu_consumed
        ledger = metering.MeteredLedger(cap_units=1 if first == "denied" else 16)
        calls = []

        def evaluate(action):
            assert guard.menu_consumed
            calls.append(action)
            if first == "failure":
                raise RuntimeError("no reply")
            return ObservationRecord(probe_slot="wrong" if first == "refused" else action.probe_slot)

        action = ActionTuple("REQUEST_PROBE", probe_slot=None if first == "invalid" else "routine")
        if first == "stop":
            action = ActionTuple("ABSTAIN_OR_STOP")
        if first == "failure":
            with pytest.raises(RuntimeError, match="no reply"):
                guard.dispatch(action, evaluate, "first", surrounding=ledger)
        else:
            event, called = guard.dispatch(action, evaluate, "first", surrounding=ledger)
            assert called is (first not in ("stop", "denied"))
            if first in ("refused", "invalid"):
                assert event.verdict == "PROBE_REFUSED"
        assert guard.menu_consumed
        with pytest.raises(AttributeError):
            guard.menu_consumed = False
        calls.clear()
        paid = ledger.events
        event, called = guard.dispatch(ActionTuple("REQUEST_PROBE", probe_slot=second_slot),
                                       evaluate, "second", surrounding=ledger)
        assert called is False and calls == [] and event.observation is None
        assert event.verdict == "PROBE_REFUSED" and event.charged == 0
        assert ledger.events == paid and guard.trace[-1] == event
        if not guard.flat_only:
            _parity(guard)
        return guard.trace, paid

    paired = run()
    with metering.flat_execution():
        assert run() == paired


@pytest.mark.parametrize("spent,remaining", [(15, 2), (0, 1), (15, 1)])
def test_denial_has_zero_evaluator_calls_replies_and_new_debits(spent, remaining):
    guard = _episode(kind="COLD_ROOT", spent=spent)
    ledger = metering.MeteredLedger(cap_units=remaining + 1)
    prior = ledger.charge("setup", "param_op")
    calls = []

    def evaluate(action):
        calls.append(action)
        return ObservationRecord(payload="must never be read")

    event, called = guard.dispatch(ActionTuple("ATTEMPT_CANDIDATE", "target"), evaluate, "rng",
                                   surrounding=ledger)
    assert called is False and calls == [] and event.observation is None
    assert guard.core_state.terminal == event.verdict == "BUDGET_EXHAUSTED"
    assert event.charged == 0 and guard.core_state.budget.spent == event.spent == spent
    assert ledger.events == (prior,)
    _parity(guard)


def test_single_extension_right_across_two_predeclared_menus():
    tracker = metering.FitTransitionTracker()
    episodes = [_episode(tracker=tracker, name=f"menu-{i}") for i in (1, 2)]
    calls = []

    def evaluate(action):
        calls.append(action)
        return ObservationRecord()

    ledger = metering.MeteredLedger()
    action = ActionTuple("EXTEND_ONCE")
    first, called = episodes[0].dispatch(action, evaluate, "rng", surrounding=ledger)
    assert called and first.charged == 4 and tracker.extension_used
    second, called = episodes[1].dispatch(action, evaluate, "rng", surrounding=ledger)
    assert not called and calls == [action] and second.verdict == "ALREADY_EXTENDED"
    assert ledger.spent_units == first.charged + second.charged
    with pytest.raises(ValueError):
        _episode(tracker=tracker, name="menu-2")
    for guard in episodes:
        _parity(guard)


@pytest.mark.parametrize("invalidate", ["revoke", "context"])
def test_live_map_tariff_and_transitive_expiry(invalidate):
    guard = _episode()
    ledger = metering.MeteredLedger()
    denial = EvidenceStatus.T_MINUS_C0
    source = VerifierReceipt("proof", "source", "v1", denial, verified=True,
                             dependencies=(("upstream", "1"),))

    def step(action, receipt, price, verdict):
        obs = ObservationRecord(receipt=receipt)
        event, called = guard.dispatch(action, lambda _: obs, "rng", surrounding=ledger)
        assert called and event.observation == obs and event.verdict == verdict
        assert event.charged == price == ledger.events[-1].units
        assert ledger.events[-1].op == "core_action_mirror"
        assert event.spent == ledger.spent_units
        _parity(guard)

    step(ActionTuple("ATTEMPT_CANDIDATE", "source"), source, 2, denial)
    witness, = guard.core_state.evidence
    reuse = ActionTuple("REUSE_WITNESS", "target", witness.evidence_id, "map")
    proof = VerifierReceipt(
        "map", "target", "v1", denial, verified=True, witness_id=witness.evidence_id,
        dependencies=((witness.evidence_id, witness.version),), direction="TARGET_IMPLIES_SOURCE",
        translation_checked=True, entailment_checked=True, neg_rechecked=True)
    step(reuse, proof, 2, denial)
    assert certified_map(guard.core_state, reuse) == proof
    step(reuse, None, 1, denial)
    if invalidate == "revoke":
        guard.revoke_dependency("upstream")
    else:
        guard.update_context("ctx", "v2")
    _parity(guard)
    assert len(guard.core_state.evidence) == 3
    assert all(e.status == EvidenceStatus.STALE for e in guard.core_state.evidence)
    assert not guard.core_state.cached_maps and certified_map(guard.core_state, reuse) is None
    step(reuse, proof, 2, "TRANSPORT_REFUSED")
    _reconcile(ledger)


def test_evaluator_failure_retains_the_precharge():
    guard = _episode()
    ledger = metering.MeteredLedger()

    def fail(_):
        assert ledger.spent_units == 2
        raise RuntimeError("failed evaluator")

    with pytest.raises(RuntimeError, match="failed evaluator"):
        guard.dispatch(ActionTuple("ATTEMPT_CANDIDATE"), fail, "rng", surrounding=ledger)
    assert ledger.spent_units == guard.core_state.budget.spent == 2
    _parity(guard)
    _reconcile(ledger)


def _check_solve_invoice(result, ledger):
    _reconcile(ledger)
    assert result["units_spent"] == ledger.spent_units
    assert result["symbols_spent"] == ledger.spent_symbols
    assert sum(e.units for e in ledger.events if e.op == "core_action_mirror") == 2
    assert sum(e.units for e in ledger.events if e.op == "proof_symbol") == ledger.spent_symbols
    assert all(e.proof_symbols == e.count for e in ledger.events if e.op == "proof_symbol")
    record, = result["wall_compliance"]["records"]
    assert result["wall_compliance_clean"] and record.attempt and record.verify()


def _phase_units(ledger, phase, op):
    return sum(e.units for e in ledger.events if e.phase == phase and e.op == op)


@pytest.mark.parametrize("bits", range(4, 9))
@pytest.mark.parametrize("sat", [False, True])
def test_direct_bfs_full_closure_and_longest_shortest_violation(bits, sat, monkeypatch):
    n = 1 << bits
    root = spec.MFSMInstance("chain", bits, 2, (0,), (n - 1,) if sat else (),
                             tuple(((i + 1) % n,) * 4 for i in range(n)), (), "v1", "cycle")
    ledger = metering.MeteredLedger()
    validations = []
    validate = spec.MFSMInstance.__post_init__

    def counted(instance):
        assert _phase_units(ledger, "decode", "table_transition") == 4 * n
        assert _phase_units(ledger, "decode", "tuple_inspect") == 1 + int(sat)
        validations.append(instance)
        validate(instance)

    with monkeypatch.context() as patch:
        patch.setattr(spec.MFSMInstance, "__post_init__", counted)
        result = solvers.solve_mfsm_direct_bfs(root, ledger)
    assert validations == [root]
    _check_solve_invoice(result, ledger)
    assert result["solved"] and result["sat"] is sat
    assert result["verdict"] == ("SAT" if sat else "UNSAT")
    assert ledger.spent_units == (12 * n + 3 if sat else 15 * n + 6) <= (3586 if sat else 4866)
    assert ledger.spent_symbols == n <= 256
    assert {"table_transition", "replay_step", "verifier_call"} <= {e.op for e in ledger.events}
    if sat:
        assert _phase_units(ledger, "parent", "index_op") == n - 1
        assert _phase_units(ledger, "trace", "replay_step") == n + 1
        assert verifiers.verify_mfsm_trace(root, *result["proof"])
        assert len(result["proof"][1]) == n - 1
    else:
        assert _phase_units(ledger, "invariant", "replay_step") == 5 * n + 1
        assert result["proof"] == frozenset(range(n))
        assert verifiers.verify_mfsm_invariant(root, result["proof"])


@pytest.mark.parametrize("sat, units", [(False, 4_619), (True, 3_083)])
def test_eight_bit_full_observables_and_all_initial_states(sat, units):
    n = 256
    ring = spec.MFSMInstance(
        "ring", 8, 2, (0,) if sat else tuple(range(n)), (255,) if sat else (),
        tuple(((i + 1) % n,) * 4 for i in range(n)), tuple(range(8)), "v1", "cycle")
    ledger = metering.MeteredLedger()
    answer = solvers.solve_mfsm_direct_bfs(ring, ledger)
    _check_solve_invoice(answer, ledger)
    assert answer["solved"] and answer["sat"] is sat
    assert (ledger.spent_units, ledger.spent_symbols) == (units, 256)
    if sat:
        assert len(answer["proof"][1]) == 255 and verifiers.verify_mfsm_trace(ring, *answer["proof"])
    else:
        assert verifiers.verify_mfsm_invariant(ring, answer["proof"])


def _check_rup(root, proof):
    cnf = verifiers.reconstruct_mcfg_cnf(root)
    assert verifiers.verify_positive_rup_lrat(
        cnf["num_vars"], cnf["clauses"], proof) == (True, "OK")
    lengths = [0, *map(len, cnf["clauses"])]
    base = sum(lengths)
    additions = hints = symbols = 0
    for cid, clause, reasons in proof:
        assert cid == len(lengths)
        additions += len(clause)
        hints += sum(lengths[r] for r in reasons)
        symbols += 1 + len(clause) + len(reasons)
        lengths.append(len(clause))
    return base, additions, hints, symbols


def test_direct_cdcl_models_root_conflicts_and_learned_clauses():
    # The third case rules out all four assignments on a binary face, without any units.
    bans = spec.MCFGHardTable("pair", (0, 1), tuple(product(range(2), repeat=2)))
    root = spec.MCFGInstance("pair", (2,) * 4, (0,) * 4, (0, 1, 2, 3), (), (bans,), "v1", "test")
    contradiction = spec.MCFGHardTable("unit", (0,), ((0,),))
    for case in (replace(root, hard_tables=(contradiction,), request_pins=((1, 0),)),
                 replace(root, hard_tables=(contradiction,), request_pins=((0, 0),)), root):
        ledger = metering.MeteredLedger()
        result = solvers.solve_mcfg_direct_cdcl(case, ledger)
        _check_solve_invoice(result, ledger)
        assert result["solved"] and result["sat"] is verifiers.mcfg_exhaustive_oracle(case)[0]
        if result["sat"]:
            assert verifiers.verify_mcfg_assignment(case, result["proof"])
        else:
            base, additions, hints, symbols = _check_rup(case, result["proof"])
            assert _phase_units(ledger, "inverse", "literal_inspect") == base
            assert _phase_units(ledger, "base validation", "literal_inspect") == base
            assert _phase_units(ledger, "addition validation", "literal_inspect") == additions
            assert _phase_units(ledger, "hint literals", "literal_inspect") == hints
            assert _phase_units(ledger, "install", "literal_inspect") == base + additions
            assert ledger.spent_symbols == symbols
            assert any(e.op == "conflict_analyze" for e in ledger.events)
    assert len(result["proof"]) > 1
    tiny = metering.MeteredLedger(cap_symbols=1)
    result = solvers.solve_mcfg_direct_cdcl(root, tiny)
    assert not result["solved"] and result["verdict"] == "BUDGET_EXHAUSTED"
    assert tiny.refused_op == "proof_symbol" and tiny.spent_units > 2
    _check_solve_invoice(result, tiny)


def test_certified_transport_and_failed_version_checks(suite):
    sealed = suite["evaluator_sealed"]
    proposal = sealed["pair_evidence"][sealed["two_world_pairs"][0].pair_id]["transport"]
    ledger = metering.MeteredLedger()
    if suite["formalism"] == "M-CFG":
        # A D2 verifier receipt includes the evaluator's proof. It may
        # certify a reply but can never be used as a solver input.
        with pytest.raises(ValueError, match="precomputed target proof forbidden on solver path"):
            solvers.solve_with_certified_transport(proposal, ledger)
        assert ledger.events == ()
        assert solvers.verify_metered_transport(proposal, ledger) == (True, "OK")
        assert ledger.spent_symbols > 0
        _reconcile(ledger)
    else:
        result = solvers.solve_with_certified_transport(proposal, ledger)
        _check_solve_invoice(result, ledger)
        assert result["solved"] and result["verdict"] == "UNSAT"
        assert verifiers.verify_mfsm_invariant(proposal["target"], result["proof"])
    assert {"map_check", "dep_check", "verifier_call", "replay_step"} <= {e.op for e in ledger.events}
    for patch in (dict(expected_source_version="v2"), dict(map_depends_on_answer=True)):
        ledger = metering.MeteredLedger()
        if suite["formalism"] == "M-CFG":
            assert not solvers.verify_metered_transport(dict(proposal, **patch), ledger)[0]
            _reconcile(ledger)
        else:
            rejected = solvers.solve_with_certified_transport(dict(proposal, **patch), ledger)
            assert not rejected["solved"] and rejected["verdict"] == "TRANSPORT_REFUSED"
            _check_solve_invoice(rejected, ledger)
        assert ledger.spent_units > 2


def test_contrary_transport_only_bills_executed_stages(suite, monkeypatch):
    menu = next(m for m in suite["groups"][0]["d2_menus"]
                if not m["evaluator_sealed"]["checked_neg_link"])
    args = menu["evaluator_sealed"]["transport"]
    ledger = metering.MeteredLedger()
    if suite["formalism"] == "M-CFG":
        def forbidden(*args, **kwargs):
            pytest.fail("RUP executed despite a failed local implication")

        monkeypatch.setattr(verifiers, "verify_positive_rup_lrat", forbidden)
        assert solvers.verify_metered_transport(args, ledger) == (False, "LOCAL_IMPLICATION")
        for phase in ("inverse", "twin incidence", "local product", "typed table"):
            assert any(e.phase == phase for e in ledger.events)
        assert not any(e.phase in ("rup", "base validation", "addition validation", "hint literals")
                       for e in ledger.events)
        assert ledger.spent_symbols == 0
    else:
        original = solvers._reachable
        visits = []

        def audited(target, ledger, *, close_counterexample=False):
            if close_counterexample:
                assert _phase_units(ledger, "counterexample closure", "verifier_call") == 1
                visits.append(ledger.spent_units)
            return original(target, ledger, close_counterexample=close_counterexample)

        monkeypatch.setattr(solvers, "_reachable", audited)
        assert solvers.verify_metered_transport(args, ledger) == (False, "STEP")
        assert len(visits) == 1
        assert _phase_units(ledger, "counterexample closure", "table_transition") > 0
        # Even calling the closure is forbidden when its first debit cannot fit.
        short = metering.MeteredLedger(cap_units=visits[0] - 1)
        with pytest.raises(metering.SurroundingBudgetExceededError):
            solvers.verify_metered_transport(args, short)
        assert len(visits) == 1 and short.refused_op == "verifier_call"
    _reconcile(ledger)


def test_hard_cfg_direct_exhaustion_and_same_original_cnf_transport(monkeypatch):
    panel = generator.generate_q2_fixture_suite(master_seed="track-40-3-tests", formalism="M-CFG")
    hard = panel["hard_fixture"]
    clients = [hard["solver_input"]]
    for group in panel["groups"]:
        base, = (b for b in group["bases"] if b["evaluator_sealed"]["role"] == "COMPOSED_GUARD")
        source = group["d1_positions"][2]["instance"]
        assert source == base["source"] and "solver_input" not in base["evaluator_sealed"]["control"]
        clients.append(generator._transfer_inputs(source, base["learner_view"]["instance"]))
    assert len(clients) == 7
    policy = solvers.ProjectedColdPolicy(
        spec.build_comparison_manifest()["aligned_paid_descendant"], "Aligned", "Paid-Enlarged",
        True, Fraction(1), spec.Q2_SCHEMA_VERSION)
    cold = solvers.SealedColdDeployment(policy)
    with pytest.raises(TypeError):
        cold.evaluate(hard["target"], metering.MeteredLedger(), solver_input=clients[0])

    lift = generator.lift_mcfg_transfer_proof
    reconstruct = verifiers.reconstruct_mcfg_cnf
    replay = verifiers.verify_positive_rup_lrat
    constructed, encoded, verified = [], [], []

    def forbid_oracle(*args, **kwargs):
        pytest.fail("cold solver consumed an acquisition bundle or evaluator-only proof search")

    def construct(*, charge, namespace, **inputs):
        assert namespace == "fixture" and charge == ledger.charge and inputs == bundle
        before = ledger.spent_units
        lifted = lift(**inputs, charge=charge, namespace=namespace)
        assert ledger.spent_units - before == lifted["units"] == hard["transport_units"] == 16_367
        constructed.append(lifted["target_lrat_steps"])
        return lifted

    def encode(root, *, charge):
        assert callable(charge)
        encoded.append(root)
        return reconstruct(root, charge=charge)

    def check(n, clauses, proof, *, charge):
        assert callable(charge)
        verified.append(proof)
        return replay(n, clauses, proof, charge=charge)

    for bundle, expected in zip(clients, (844, 844, 844, 840, 844, 841, 841), strict=True):
        root = bundle["target"]
        assert set(bundle) == {"source", "target", "source_lrat_steps", "option_map", "value_maps"}
        encoded.clear()
        verified.clear()
        with monkeypatch.context() as patch:
            for module in (generator, verifiers):
                patch.setattr(module, "reconstruct_mcfg_cnf", encode)
                patch.setattr(module, "verify_positive_rup_lrat", check)
            for name in ("_truth", "_rup_steps", "_source_cycle_proof", "_transfer_inputs",
                         "mcfg_exhaustive_oracle", "lift_mcfg_transfer_proof"):
                patch.setattr(generator, name, forbid_oracle)
            direct = metering.MeteredLedger()
            miss = solvers.solve_mcfg_direct_cdcl(root, direct)
            assert not miss["solved"] and miss["verdict"] == "BUDGET_EXHAUSTED"
            assert direct.spent_units == 50_000 and direct.spent_symbols == expected and direct.refused_op
            _check_solve_invoice(miss, direct)
            if bundle is clients[0]:
                hard_miss = canonical_json(miss)
            for phase, op in (("watch", "literal_inspect"), ("propagate", "clause_propagate"),
                              ("decision", "index_op"), ("reverse trail", "conflict_analyze"),
                              ("backtrack", "replay_step")):
                assert _phase_units(direct, phase, op) > 0
            assert encoded == [root] and not verified
            guided = metering.MeteredLedger()
            hit = cold.evaluate(root, guided)
            _check_solve_invoice(hit, guided)
            assert hit["verdict"] == "UNSAT" and hit["solved"]
            assert (guided.spent_units, guided.spent_symbols) == (18_638, 68)
            assert encoded == [root, root] and verified == [hit["proof"]]

            patch.setattr(generator, "lift_mcfg_transfer_proof", construct)
            ledger = metering.MeteredLedger()
            result = solvers.solve_with_certified_transport(bundle, ledger)
            _check_solve_invoice(result, ledger)
            assert result["solved"] and result["sat"] is False and result["verdict"] == "UNSAT"
            assert result["proof"] == constructed[-1]
            assert encoded[2:] == [bundle["source"], root] * 2
            assert verified[1:] == [bundle["source_lrat_steps"], constructed[-1]] * 2

        base, additions, hints, symbols = _check_rup(root, hit["proof"])
        assert _phase_units(guided, "inverse", "literal_inspect") == base
        assert _phase_units(guided, "base validation", "literal_inspect") == base
        assert _phase_units(guided, "addition validation", "literal_inspect") == additions
        assert _phase_units(guided, "hint literals", "literal_inspect") == hints
        assert guided.spent_symbols == symbols
        source = _check_rup(bundle["source"], bundle["source_lrat_steps"])
        target = _check_rup(root, result["proof"])
        base, additions, hints, symbols = (a + b for a, b in zip(source, target, strict=True))
        assert _phase_units(ledger, "inverse", "literal_inspect") == 2 * base
        assert _phase_units(ledger, "base validation", "literal_inspect") == 2 * base
        assert _phase_units(ledger, "addition validation", "literal_inspect") == 2 * additions
        assert _phase_units(ledger, "hint literals", "literal_inspect") == 2 * hints
        assert _phase_units(ledger, "cnf", "translation_op") == 2 * 3_322
        assert _phase_units(ledger, "non-twins", "tuple_inspect") > 0
        assert ledger.spent_symbols == symbols == 200
        assert ledger.spent_units == 29_867 < 50_000
    assert len(constructed) == 7
    assert constructed[0] != hard["evaluator_sealed"]["target_lrat_steps"]

    bundle = clients[0]
    oversized = metering.MeteredLedger(cap_units=100_000, cap_symbols=32_768)
    capped = solvers.solve_mcfg_direct_cdcl(bundle["target"], oversized)
    assert canonical_json(capped) == hard_miss
    assert capped["verdict"] == "BUDGET_EXHAUSTED" and oversized.spent_units == 50_000
    assert oversized.spent_symbols == 844

    short = metering.MeteredLedger(cap_units=29_866)
    assert solvers.solve_with_certified_transport(bundle, short)["verdict"] == "BUDGET_EXHAUSTED"
    assert short.refused_op and short.spent_units <= short.cap_units
    _reconcile(short)

    for precomputed in ((), None, constructed[0], hard["evaluator_sealed"]["target_lrat_steps"]):
        with pytest.raises(ValueError, match="precomputed target proof forbidden on solver path"):
            solvers.solve_with_certified_transport(dict(bundle, target_lrat_steps=precomputed),
                                                   metering.MeteredLedger())
    with pytest.raises(ValueError, match="five transfer inputs"):
        solvers.solve_with_certified_transport(hard, metering.MeteredLedger())
    root = bundle["target"]
    for bad in (dict(source_lrat_steps=()), dict(expected_source_version="v2"),
                dict(target=replace(root, hard_tables=root.hard_tables[1:]))):
        rejected = solvers.solve_with_certified_transport(dict(bundle, **bad), metering.MeteredLedger())
        assert not rejected["solved"] and rejected["verdict"] == "TRANSPORT_REFUSED"


def test_cold_projection_is_a_sealed_parameter_copy():
    payload = dict(policy_id=spec.build_comparison_manifest()["aligned_paid_descendant"],
                   prior_mode="Aligned", representation_mode="Paid-Enlarged",
                   use_derived_coordinate=True, routing_weight=Fraction(3, 4),
                   background_version=spec.Q2_SCHEMA_VERSION)
    cold = solvers.project_cold_policy(payload)
    assert set(cold.__slots__) == {f.name for f in fields(cold)} == set(payload)
    payload["routing_weight"] = Fraction(0)
    assert cold.routing_weight == Fraction(3, 4)
    with pytest.raises(FrozenInstanceError):
        cold.use_derived_coordinate = False
    for key in ("archive", "training_archives", "client_id", "proof", "receipts", "cache",
                "replay_cache", "solver_state", "routing_weight"):
        with pytest.raises(ValueError):
            solvers.project_cold_policy({**payload, key: {"raw": "leak"}})
    deployment = solvers.SealedColdDeployment(cold)
    for access in (deployment.query_archive, deployment.replay_cache):
        with pytest.raises(solvers.ArchiveAccessViolation):
            access()

    class FractionProxy(Fraction):
        pass

    invalid = (dict(policy_id="unregistered"), dict(prior_mode="free"),
               dict(representation_mode="unknown"), dict(background_version="v1"),
               dict(use_derived_coordinate=1), dict(representation_mode="Fixed-Old"),
               dict(representation_mode="Failed-Sham"))
    for patch in (*invalid, *(dict(routing_weight=v) for v in (
            1, 1.0, True, FractionProxy(1), Fraction(11), Fraction(-11), Fraction(1, 10_001)))):
        with pytest.raises(ValueError):
            solvers.project_cold_policy(dict(payload, **patch))
        with pytest.raises(ValueError):
            solvers.ProjectedColdPolicy(**dict(payload, **patch))
    for weight in (Fraction(10), Fraction(-10), Fraction(1, 10_000)):
        for mode in ("Fixed-Old", "Failed-Sham"):
            arm = spec._cell_id(representation=mode)
            with pytest.raises(ValueError):
                solvers.ProjectedColdPolicy(arm, "Aligned", "Paid-Enlarged", True,
                                            Fraction(1), spec.Q2_SCHEMA_VERSION)
            policy = solvers.project_cold_policy(dict(payload, policy_id=arm, representation_mode=mode,
                                                       use_derived_coordinate=False, routing_weight=weight))
            assert policy.routing_weight == weight and not policy.use_derived_coordinate


def _check_panel(report, slots, cap):
    assert report["full_invoice_parity_clean"] and len(report["parity_sha256"]) == 64
    assert report["wall_compliance_clean"]
    assert report["wall_compliance"]["attempt_count"] == len(slots)
    assert all(r.verify() for r in report["wall_compliance"]["records"])
    assert type(report["solve_rate"]) is type(report["net_utility"]) is Fraction
    assert len(report["invoices"]) == len(slots) + 1
    for i, invoice in enumerate(report["invoices"]):
        totals = metering.reconstruct_and_verify_invoice(
            invoice["events"], cap_units=metering.COLD_CLIENT_CAP if i else cap // 2,
            cap_symbols=metering.PROOF_SYMBOL_CAP if i else cap // 2)
        assert invoice == dict(totals, events=invoice["events"])
    for outcome, slot in zip(report["outcomes"], slots, strict=True):
        assert outcome["trace"][-1].action.claim_id == slot["learner_view"]["instance"].instance_id
        if outcome["solved"]:
            assert outcome["sat"] is slot["evaluator_sealed"]["truth"][0]
    assert report["solve_rate"] == Fraction(sum(o["solved"] for o in report["outcomes"]), len(slots))
    cost = sum(i["spent_units"] for i in report["invoices"])
    assert report["panel_invoice"]["spent_units"] == cost
    assert report["net_utility"] == report["solve_rate"] - Fraction(cost, cap)


def test_all_73_arms_match_their_manifest_and_replay_paid_data(suite):
    group = suite["groups"][0]
    manifest = spec.build_comparison_manifest()
    assert len(manifest["arms"]) == 73
    full = solvers.run_single_cell_fixture(suite, "Paid-Descendant")
    original = dict(original_pool=full["paid_pool"], original_invoice=full["acquisition_invoice"])
    assert len(full["paid_pool"]) == 10 and len(set(full["verified_slots"])) == 2
    assert full["deployment"].use_derived_coordinate
    aliases = {v: k for k, v in manifest["ancillary_controls"].items()}
    costs, schedules = {}, {}
    for cell, arm in manifest["arms"].items():
        inputs = original if cell == "Same-Pool Refit" else {}
        report = solvers.run_single_cell_fixture(suite, cell, **inputs)
        assert set(arm["expected_output_keys"]) <= set(report), cell
        policy = report["deployment"]
        assert isinstance(policy, solvers.ProjectedColdPolicy)
        assert (policy.policy_id, policy.prior_mode, policy.representation_mode) == (
            solvers._policy_id(arm), arm["prior"], arm["representation"])
        assert report["arm_id"] == cell
        stream = report["stream"]
        assert report["advice_view"] == "Valid" and stream["advice_view"] == "Stream"
        assert stream["fit"] is not report["fit"] and stream["invoices"] is not report["invoices"]
        _check_panel(report, group["bases"], metering.MATCHED_PANEL_CAP)
        _check_panel(stream, group["stream_slots"], metering.STREAM_PANEL_CAP)
        costs[aliases.get(cell, cell)] = report["acquisition_bill"]
        if arm["structurally_invariant_with"]:
            assert "|z" not in policy.policy_id
            digest = report["parity_hash"], stream["parity_hash"]
            assert schedules.setdefault((arm["prior"], arm["representation"]), digest) == digest
        if cell in ("Post-Seal-Auditor", "Twin-Panel", "P000", solvers._FULL):
            for row in (report, stream):
                assert harness.Q2PanelEvidence(row).policy_id == cell
        if cell == "Same-Pool Refit":
            for row in (report, stream):
                assert row["fit_count"] == 1 and row["paid_pool"] == full["paid_pool"]
                assert row["acquisition_invoice"] == full["acquisition_invoice"]
        if cell == "Source-Ablation":
            assert report["queries"] != full["queries"] and not policy.use_derived_coordinate
            assert all(kind == "routine" for _, kind, _ in report["paid_pool"])
        if cell == "Twin-Panel":
            assert report["impossible_unknown"] == report["resolvable_distinguished"] == 10
            assert all(a == b for a, b in report["pre_probe_actions"])
            assert report["histories_match"] and report["scripted_history"] == report["blinded_history"]
            assert report["scripted_history"] is not report["blinded_history"]
            assert len(report["scripted_history"]) == 20
        if cell == "Stat-Field-Mask":
            assert report["stat_fields_masked"] and not full["stat_fields_masked"]
            assert all(r["stat_fields_masked"] and not r["risk_flag"] and
                       r["statistical_status"] == EvidenceStatus.UNKNOWN for r in report["selector_trace"])
        if arm["representation"] == "Failed-Sham":
            transition, = (e for e in report["acquisition_trace"] if e.action.op == "EXTEND_ONCE")
            assert transition.charged == 4 and transition.observation.payload == "FAILED_O3"
            assert not policy.use_derived_coordinate
            assert any(e.op == "failure_charge" for e in report["acquisition_invoice"]["events"])
        if cell == "Paid-Value-Withholding":
            assert report["paid_pool"] == full["paid_pool"] and not policy.use_derived_coordinate
            assert report["acquisition_invoice"] == full["acquisition_invoice"]
            assert sum(reply is None for _, _, reply in report["learner_reads"]) == 1
    assert len(schedules) == 12
    assert costs["Direct Proof-First"] == 0
    assert costs["Failed-Sham"] > costs["Fixed-Old"]
    assert costs[spec._cell_id(representation="Failed-Sham", mask=0)] > costs["Fixed-Old"]
    assert costs["Enlarged-From-Start"] == full["acquisition_bill"]
    assert sum(e.charged for e in full["acquisition_trace"] if e.action.op == "EXTEND_ONCE") == 4


def test_refit_requires_complete_ordered_pool_and_original_invoice(suite):
    full = solvers.run_single_cell_fixture(suite, "Paid-Descendant", include_streams=False)
    pool, invoice = full["paid_pool"], full["acquisition_invoice"]
    for rows, bill in ((None, None), (pool, None), (None, invoice), ((), invoice), (pool, {}),
                       (pool[::-1], invoice), (pool + pool[:1], invoice),
                       (pool, dict(invoice, events=invoice["events"][:-1])),
                       (pool, dict(invoice, spent_units=invoice["spent_units"] - 1))):
        with pytest.raises(ValueError):
            solvers.run_single_cell_fixture(suite, "Same-Pool Refit", original_pool=rows,
                                            original_invoice=bill, include_streams=False)
    # Extra reads retain multiplicity and pay replay cost without buying another probe.
    ledger = metering.MeteredLedger(metering.MATCHED_PREFIX_CAP)
    for event in invoice["events"]:
        ledger.charge(event.phase, event.op, event.count, proof_symbols=event.proof_symbols, detail=event.detail)
    for slot, _, _ in pool[:2]:
        ledger.charge("paid-repeat", "replay_step", 2, detail=slot)
    bill = metering.reconstruct_and_verify_invoice(
        ledger.events, cap_units=ledger.cap_units, cap_symbols=ledger.cap_symbols)
    repeated = pool + pool[:2]
    refit = solvers.run_single_cell_fixture(suite, "Same-Pool Refit", original_pool=repeated,
                                            original_invoice=dict(bill, events=ledger.events), include_streams=False)
    assert refit["fit_count"] == 1 and refit["paid_pool"] == repeated
    assert refit["acquisition_bill"] == full["acquisition_bill"] + 4
    assert sum(e.action.op == "REQUEST_PROBE" for e in refit["acquisition_trace"]) == 10


def test_isolated_blind_advice_changes_decisions_and_leaves_streams_alone(suite):
    group = suite["groups"][0]
    views = {v: solvers.run_single_cell_fixture(suite, "Paid-Descendant", advice_view=v)
             for v in spec.ADVICE_VIEWS}
    assert len({r["stream"]["parity_sha256"] for r in views.values()}) == 1
    assert len({r["net_utility"] for r in views.values()}) == 4
    for index, view in enumerate(spec.ADVICE_VIEWS):
        report = views[view]
        assert report["advice_view"] == view
        for base, outcome in zip(group["bases"], report["outcomes"], strict=True):
            advice = outcome["advice"]
            offer = base["views"][index]["learner_view"]["offer"]
            assert set(advice["accepted"] + advice["refuted"]) == set(offer)
            assert bool(advice["accepted"]) == (view in ("Valid", "Scope"))
            assert advice["quarantined"] == (view == "Corrupt")
            assert advice["repaired"] == (view == "Scope")
    # The same blind slots must work without any evaluator-only labels or answers.
    bases = tuple(dict(b, evaluator_sealed=dict(control=b["evaluator_sealed"]["control"]),
                       views=tuple({"learner_view": s["learner_view"]} for s in b["views"]))
                  for b in group["bases"])
    blind = dict(group, bases=bases,
                 stream_slots=tuple({"learner_view": s} for s in group["learner_view"]["stream_slots"]),
                 d1_positions=tuple({"learner_view": s} for s in group["learner_view"]["d1_positions"]))
    redacted = dict(suite, groups=(blind, *suite["groups"][1:]))
    with pytest.raises(ValueError, match="commitment"):
        solvers.run_single_cell_fixture(redacted, "Paid-Descendant")
    assert solvers._release(blind, "Valid") == solvers._release(group, "Valid")
    assert solvers._release(blind, "Stream") == solvers._release(group, "Stream")
    for incomplete in (dict(group, stream_slots=()), dict(group, bases=(dict(bases[0], views=()), *bases[1:]))):
        with pytest.raises(ValueError):
            solvers.run_single_cell_fixture(dict(suite, groups=(incomplete, *suite["groups"][1:])),
                                            "Paid-Descendant")


def test_active_decoder_substreams_bind_arm_and_step(suite, monkeypatch):
    calls = []
    original = spec.derive_substream_seed

    def record(**args):
        if args["purpose"].startswith("policy:"):
            prefix, arm_id, step_key = args["purpose"].split(":")
            assert prefix == "policy" and arm_id in ("Direct-Decoder", "Inverse-Decoder") and step_key
            assert args["namespace"] == "fixture" and args["formalism"] == suite["formalism"]
            calls.append(args["slot"])
        return original(**args)

    monkeypatch.setattr(spec, "derive_substream_seed", record)
    choices = []
    for decoder in ("Direct-Decoder", "Inverse-Decoder"):
        calls.clear()
        result = solvers.run_single_cell_fixture(suite, decoder, include_streams=False)
        assert "stream" not in result
        assert set(calls) == {m["menu_id"] for m in suite["groups"][0]["learner_view"]["d2_menus"]}
        choices.append(tuple(kind == "derived" for _, kind, _ in result["paid_pool"]))
    assert sum(choices[0]) == 5 and choices[1] == tuple(not bit for bit in choices[0])


def test_terminal_mirror_undercharge_breaks_matched_parity(suite, monkeypatch):
    # Reproduce the Round 51 2237 -> 2229 mutation on the revised tariff.
    original = metering.MeteredLedger.charge
    reductions = []

    def undercharge(self, phase, op, count=1, **kwargs):
        if phase == "terminal" and op == "core_action_mirror" and count == 2:
            reductions.append(kwargs["detail"])
            count -= 1
        return original(self, phase, op, count, **kwargs)

    monkeypatch.setattr(metering.MeteredLedger, "charge", undercharge)
    with pytest.raises(AssertionError, match="parity|divergent core debit"):
        solvers.run_single_cell_fixture(suite, "P000", include_streams=False)
    assert reductions == ["ATTEMPT_CANDIDATE"] * 8


def test_all_270_dispatches_match_real_tapes_and_invoices(suite):
    links = ("present", "absent", "stale", "wrong_scope", "invalid_shuffled")
    histories = ("qualifying_d1", "nonqualifying_d1", "failed_transition")
    modes = ("full_recursive", "independent_flat_exact", "masked_recursive")
    total = 0
    for group in suite["groups"]:
        report = harness.run_45_dispatch_checks(group)
        assert report["passed"] == len(report["checks"]) == 45 and report["failed"] == 0
        assert report["wall_compliance_clean"] and report["wall_compliance"]["attempt_count"] == 45
        cases = {(r["link_state"], r["d1_history"], r["mode"]): r for r in report["checks"]}
        assert set(cases) == set(product(links, histories, modes))
        total += len(cases)
        menu = group["d2_menus"][group["evaluator_sealed"]["query_index"]]
        for (link, history, mode), case in cases.items():
            assert case["false_hard_credit"] == 0
            assert case["invoice"] == metering.reconstruct_and_verify_invoice(
                case["events"], cap_units=metering.MATCHED_PREFIX_CAP,
                cap_symbols=metering.PROOF_SYMBOL_CAP)
            assert sum(e.charged for e in case["trace"]) == sum(
                e.units for e in case["events"] if e.op == "core_action_mirror")
            if link not in ("present", "absent"):
                assert not case["extended"] and not case["trace"]
                assert case["evaluator_calls"] == case["replies"] == 0
                continue
            derived = link == "present" and history == "qualifying_d1" and mode != "masked_recursive"
            slot = menu["alternatives"][int(derived)]
            if derived:
                assert case["invoice"]["spent_units"] > 30 and case["invoice"]["spent_symbols"] > 0
                assert {"dep_check", "map_check", "tuple_inspect", "proof_symbol",
                        "verifier_call", "replay_step"} <= {e.op for e in case["events"]}
                assert all(any(e.phase.startswith(f"O{i}") for e in case["events"]) for i in range(1, 6))
                if suite["formalism"] == "M-CFG":
                    literals = sum(len(c) for k in ("source", "target")
                                   for c in verifiers.reconstruct_mcfg_cnf(menu[k])["clauses"])
                    assert sum(e.count for e in case["events"] if e.op == "literal_inspect") >= literals
            event = case["trace"][-1]
            assert case["routing"] == slot["kind"] and case["extended"] is derived
            assert event.action.op == "REQUEST_PROBE" and event.action.probe_slot == slot["slot_id"]
            assert event.observation.payload == menu["evaluator_sealed"]["replies"][int(derived)]
            assert event.charged == 2 and event.observation.receipt is None
            assert case["evaluator_calls"] == len(case["trace"]) == 1 + int(derived)
            assert case["replies"] == 1
        for link, history in product(links, histories):
            full, flat = (cases[link, history, mode] for mode in modes[:2])
            assert canonical_json(dict(full, mode="paired")) == canonical_json(dict(flat, mode="paired"))
            masked = cases[link, history, "masked_recursive"]
            if link == "present":
                absent = cases["absent", history, "masked_recursive"]
                assert canonical_json(dict(masked, link_state="absent")) == canonical_json(absent)
    assert total == 270


def test_unverified_transition_cannot_purchase_a_probe(suite, monkeypatch):
    group = suite["groups"][0]
    menus = list(group["d2_menus"])
    i = group["evaluator_sealed"]["query_index"]
    menu = menus[i]
    # Preserve the positive reply on the tape, but invalidate the proposed map.
    tape = menu["evaluator_sealed"]
    transport = tape["transport"]
    if suite["formalism"] == "M-FSM":
        invalid = dict(transport, state_map=(0,) * len(transport["state_map"]))
    else:
        invalid = dict(transport, target_lrat_steps=())
    menus[i] = dict(menu, evaluator_sealed=dict(tape, transport=invalid))

    def forbidden(*args, **kwargs):
        pytest.fail("a probe was dispatched on invalid evidence")

    monkeypatch.setattr(metering.CoreEpisodeGuard, "dispatch", forbidden)
    with pytest.raises(ValueError):
        harness.run_45_dispatch_checks(dict(group, d2_menus=tuple(menus)))


@pytest.mark.parametrize("attack", ["identity", "missing_witness", "stale", "answer_coded"])
def test_active_dispatch_and_acquisition_reject_ineligible_enlargement(suite, attack):
    group = suite["groups"][0]
    menus = list(group["d2_menus"])
    index = group["evaluator_sealed"]["query_index"]
    menu = menus[index]
    tape = menu["evaluator_sealed"]
    source = menu["source"]
    args, claim = tape["transport"], tape["enlargement"]
    if attack == "identity":
        # Rebind every endpoint and public interface. The denial is real, but
        # renaming the D1 source cannot establish a strict local gap.
        target = replace(source, instance_id=menu["target"].instance_id, family_id=menu["target"].family_id)
        if suite["formalism"] == "M-FSM":
            args = dict(args, target=target, state_map=tuple(range(len(source.transitions))))
            assert not verifiers.verify_mfsm_simulation_transport(**args)[0]
            claim = dict(claim, instance=target, derived_scope=(0, 1, 2), excluded_point=8)
        else:
            args = dict(args, target=target, option_map=tuple(range(len(source.option_domains))),
                        value_maps=tuple(tuple(range(d)) for d in source.option_domains),
                        target_lrat_steps=args["source_lrat_steps"])
            assert not verifiers.verify_mcfg_quotient_transport(**args)[0]
            claim = dict(claim, instance=target, quotient=args)
        assert not verifiers.verify_enlargement_o1_o5(**claim)[0]
        interface = generator._interface(target)
        conditioning = dict(menu["conditioning"], typed_menu_schema=("routine", "derived", interface))
        menu = dict(menu, target=target, learner_view=dict(menu["learner_view"], interface=interface),
                    conditioning=conditioning, conditioning_signature=spec.canonical_sha256(conditioning))
        tape = dict(tape, target=target, proof=generator._truth(target)[1])
        reason = "uncertified transport"
    elif attack == "missing_witness":
        claim = dict(claim, witnesses={})
        reason = "enlargement refused"
    else:
        args = (dict(args, expected_source_version="v2") if attack == "stale"
                else dict(args, map_depends_on_answer=True))
        reason = "unbound or stale"
    menus[index] = dict(menu, evaluator_sealed=dict(tape, transport=args, enlargement=claim))
    visible = dict(group["learner_view"], d2_menus=tuple(m["learner_view"] for m in menus))
    altered = dict(group, d2_menus=tuple(menus), learner_view=visible,
                   evaluator_sealed=dict(group["evaluator_sealed"], enlargement=claim))
    with pytest.raises(ValueError, match=reason):
        harness.run_45_dispatch_checks(altered)
    altered_suite = dict(suite, groups=(altered, *suite["groups"][1:]))
    with pytest.raises(ValueError, match=reason):
        solvers._acquire(altered, solvers._MANIFEST["arms"][solvers._FULL],
                         metering.MeteredLedger(metering.MATCHED_PREFIX_CAP))
    with pytest.raises(ValueError, match="commitment"):
        solvers.run_single_cell_fixture(altered_suite, "Paid-Descendant", include_streams=False)


def test_contrary_worlds_and_same_world_paid_erasure(suite, monkeypatch):
    acquire = solvers._acquire
    interventions, audits = [], []

    def observe(group, arm, ledger, **kwargs):
        assert kwargs.get("routing") is None
        result = acquire(group, arm, ledger, **kwargs)
        if arm["cell_id"] == solvers._FULL:
            menu = group["d2_menus"][group["evaluator_sealed"]["query_index"]]
            reply = result["paid_receipts"][0].reply
            interventions.append((menu["target"], kwargs.get("erase_menu_id"), reply))
        return result

    monkeypatch.setattr(solvers, "_acquire", observe)
    expected = {
        ("M-FSM", 1): Fraction(41, 50_000), ("M-FSM", 4): Fraction(273, 200_000),
        ("M-CFG", 1): Fraction(1613, 5000), ("M-CFG", 4): Fraction(57_177, 200_000),
    }
    assert tuple(p.fold_id for p in suite["evaluator_sealed"]["two_world_pairs"]) == (1, 4)
    for pair in suite["evaluator_sealed"]["two_world_pairs"]:
        interventions.clear()
        report = harness.run_two_world_and_erasure_audit(suite, pair.pair_id)
        audits.append(report)
        assert interventions == ([(pair.positive_instance, None, "PRESERVED")] * 4
                                 + [(pair.negative_instance, None, "COUNTEREXAMPLE")] * 4
                                 + [(pair.positive_instance, pair.menu_id, "ERASED")] * 4)
        for flag in ("prefix_identical", "replay_verified", "link_dependence_verified",
                     "numeric_response_dependence_verified", "downstream_effect_verified",
                     "erasure_invoice_preserved"):
            assert report[flag] is True
        assert report["checkpoints"]["positive"] != report["checkpoints"]["negative"]
        assert report["hard_evidence_writes"] == 0 and report["matched_net_gain"] > 0
        for side, value in (("positive", "PRESERVED"), ("negative", "COUNTEREXAMPLE")):
            index = report["first_changed_index"]
            pool = report["paid_pools"][side]
            assert len(pool) == 10 and sum(k == "derived" for _, k, _ in pool) == 2
            assert all(k == "routine" for _, k, _ in pool[:index])
            purchases = [e for e in report["traces"][side] if e.action.op == "REQUEST_PROBE"]
            assert len(purchases) == 10
            event = purchases[index]
            assert event.observation.payload == value and event.observation.receipt is None
            assert event.evidence_id is None
        assert report["traces"]["positive"][:-1] == report["traces"]["erased"]
        assert report["traces"]["positive"][-1].action.op == "EXTEND_ONCE"
        assert report["cold_eval_gain"] == report["matched_net_gain"] + Fraction(4, 800_000)
        for side in ("negative", "erased"):
            assert all(e.action.op != "EXTEND_ONCE" for e in report["traces"][side])
            assert len(report["verified_slots"][side]) == 1
            assert report["paid_pools"][side][index][0] not in report["verified_slots"][side]
        assert report["confirmed"] == {"positive": 2, "negative": 1, "erased": 1}
        assert all(p.use_derived_coordinate is (k == "positive") for k, p in report["checkpoints"].items())
        assert report["learner_reads"]["erased"][index][2] is None
        assert report["paid_pools"]["positive"] == report["paid_pools"]["erased"]
        assert report["matched_net_gain"] == report["paid_net"]["positive"] - report["paid_net"]["erased"]
        assert report["matched_net_gain"] == expected[suite["formalism"], pair.fold_id]
        assert report["wall_compliance_clean"] and report["full_invoice_parity_clean"]
        scores = report["score_vectors"]
        assert scores["positive"] != scores["negative"] and scores["positive"] != scores["erased"]
        assert report["invoices"]["positive"] == report["invoices"]["erased"]
    digest = suite["exposure_commitment"].suite_content_digest
    assert harness._audited_chains(tuple(audits), digest)["positive_paid_chains"] == 2
    with pytest.raises(ValueError):
        harness._audited_chains((audits[0], audits[0]), digest)
    forged = dict(audits[0], matched_net_gain=Fraction(99))
    forged["execution_sha256"] = harness._execution_digest("two_world", digest, forged)
    with pytest.raises(ValueError):
        harness._audited_chains((forged, audits[1]), digest)


def test_world_audit_rejects_leakage_misbinding_and_forged_proofs(suite):
    pair, other = suite["evaluator_sealed"]["two_world_pairs"]
    evidence = suite["evaluator_sealed"]["pair_evidence"][pair.pair_id]
    positive, negative = (evidence[k + "_receipt"] for k in ("positive", "negative"))
    forged = replace(pair, world_negative_id=other.world_negative_id)
    swapped = dict(evidence, negative_receipt=dict(negative, world_id=forged.world_negative_id))
    with pytest.raises(ValueError):
        harness.run_two_world_and_erasure_audit(
            dict(suite, evaluator_sealed=dict(suite["evaluator_sealed"], two_world_pairs=(forged, other),
                 pair_evidence={**suite["evaluator_sealed"]["pair_evidence"], pair.pair_id: swapped})), pair.pair_id)
    for patch in (dict(negative_prefix=evidence["negative_prefix"] + b" "),
                  dict(positive_receipt=dict(positive, world_id=pair.world_negative_id)),
                  dict(negative_receipt=suite["evaluator_sealed"]["pair_evidence"][other.pair_id]["negative_receipt"]),
                  dict(negative_receipt=dict(negative, target_digest=positive["target_digest"])),
                  dict(positive_receipt=dict(positive, proof=())),
                  dict(negative_receipt=dict(negative, proof=())),
                  dict(negative_receipt=dict(negative, proof=(-1,) * len(negative["proof"])
                                             if suite["formalism"] == "M-CFG" else (0, ()))),
                  dict(eval_roots=evidence["eval_roots"][::-1])):
        altered = {**suite["evaluator_sealed"]["pair_evidence"], pair.pair_id: dict(evidence, **patch)}
        with pytest.raises(ValueError):
            harness.run_two_world_and_erasure_audit(dict(suite, evaluator_sealed=dict(suite["evaluator_sealed"], pair_evidence=altered)), pair.pair_id)


def test_negative_world_cannot_be_resealed_with_another_relation(suite):
    sealed = suite["evaluator_sealed"]
    pair = sealed["two_world_pairs"][0]
    evidence = sealed["pair_evidence"][pair.pair_id]
    root = pair.negative_instance
    if type(root) is spec.MCFGInstance:
        tables = tuple(replace(t, forbidden_tuples=()) if t.table_id == pair.hidden_param_id else t
                       for t in root.hard_tables)
        root = replace(root, hard_tables=tables)
    else:
        root = replace(root, transitions=(*root.transitions[:-1], (0,) * 4))
    menu = dict(evidence["negative_menu"], target=root)
    receipt = dict(evidence["negative_receipt"], target_digest=spec.canonical_sha256(root))
    altered = dict(evidence, negative_menu=menu, negative_receipt=receipt)
    patch = dict(sealed, pair_evidence={**sealed["pair_evidence"], pair.pair_id: altered})
    with pytest.raises(ValueError):
        harness.run_two_world_and_erasure_audit(dict(suite, evaluator_sealed=patch), pair.pair_id)


def test_precommitted_joint_permutations_retain_identity_repeats_and_ties(suite, monkeypatch):
    original = solvers._paired_panel
    openings = []

    def observe(group, formalism, arm, view, **kwargs):
        if arm["schedule"] == "Open-Loop":
            openings.append((group["fold_id"], view, arm["cell_id"]))
        return original(group, formalism, arm, view, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("permutation replay used a transfer bundle")

    monkeypatch.setattr(solvers, "_paired_panel", observe)
    monkeypatch.setattr(generator, "lift_mcfg_transfer_proof", forbidden)
    monkeypatch.setattr(generator, "_transfer_inputs", forbidden)
    observed = tuple(s.linked_menu_ids for s in suite["strata"])
    orbit = tuple(product(*(combinations(s.menu_ids, 2) for s in suite["strata"])))
    tapes = [suite["groups"][fold - 1]["permutation_seeds"] for fold in (1, 4)]
    numbers = [int.from_bytes(sha256(bytes.fromhex(a + b)).digest(), "big")
               for a, b in zip(*tapes, strict=True)]
    assert len(orbit) == 100 and max(numbers) < (2**256 // 100) * 100
    expected = tuple(orbit[n % 100] for n in numbers)
    with pytest.raises(TypeError):
        harness.run_stratified_permutation_diagnostic(suite, lambda _: Fraction(1))
    audit = harness.run_stratified_permutation_diagnostic(suite, master_seed="track-40-3-tests")
    assert openings == [(fold, view, spec._cell_id(schedule="Open-Loop", mask=z))
                        for fold, view, z in product(range(1, 7), spec.ADVICE_VIEWS, (1, 0))]
    harness._require_execution("permutation", audit["suite_digest"], audit)
    assert audit["assignments"] == expected and len(audit["permuted_stats"]) == 99
    assert audit["orbit_size"] == 100 and audit["guaranteed_tie_mass"] == Fraction(1, 100)
    assert audit["effective_movement"] == {1: 10, 4: 10}
    assert audit["identity_draw_count"] == expected.count(observed)
    assert audit["observed"] > 0 and audit["rank"] == 1 + expected.count(observed) <= 5
    assert audit["support_size"] == len({audit["observed"], *audit["permuted_stats"]})
    assert audit["descriptive_p"] == Fraction(audit["rank"], 100)
    assert audit["open_loop_invariant"] and len(audit["open_loop_commitments"]) == 24
    assert audit["passed"] and audit["strictly_best"] and audit["full_invoice_parity_clean"]
    assert audit["wall_compliance_clean"] and audit["exposure_commitments_verified"]
    values = {observed: audit["observed"]}
    for draw, statistic in zip(expected, audit["permuted_stats"], strict=True):
        assert type(statistic) is Fraction and values.setdefault(draw, statistic) == statistic
        if draw != observed:
            assert statistic < audit["observed"]
    assert len(values) == audit["distinct_assignments"] < 100
    if suite["formalism"] == "M-CFG":
        assert audit["identity_draw_count"] == 2 and audit["solve_rank"] == 3 and audit["solve_support_size"] == 3
        assert audit["observed_solve_interaction"] == audit["observed"] == Fraction(1, 8)
        # Four fixed groups, plus one actual hard solve only when both pointers align.
        for draw, statistic in zip(expected, audit["permuted_stats"], strict=True):
            assert statistic == Fraction(4 + sum(a == b for a, b in zip(observed, draw)), 48)
    else:
        assert audit["statistic"] == "cold_net_interaction" and audit["rank"] == 1
        assert audit["solve_rank"] == 100 and audit["observed_solve_interaction"] == 0
    null = harness.run_stratified_permutation_diagnostic(suite, master_seed="track-40-3-tests", null_mode=True)
    assert null["assignments"] == expected and null["open_loop_invariant"]
    assert null["exchangeable"] and not null["passed"]
    assert null["permuted_stats"] == (null["observed"],) * 99
    assert null["rank"] == 100 and null["support_size"] == 1


def test_truncated_inventory_and_recommitted_zero_tapes_fail_both_audits(suite):
    ledger, commitment = suite["exposure_ledger"], suite["exposure_commitment"]
    tiny = spec.Q2ExposureLedger(ledger.records[:1])
    groups = tuple(dict(g, permutation_seeds=("0" * 64,) * 99) if g["fold_id"] in (1, 4) else g
                   for g in suite["groups"])
    zeros = dict(suite, groups=groups)
    rebuilt = spec._fixture_ledger(zeros, commitment.ledger_id)
    zeros.update(exposure_ledger=rebuilt, exposure_commitment=replace(
        commitment, ledger_sha256=rebuilt.sha256,
        permutation_seed_digests=tuple((f, spec.canonical_sha256(groups[f - 1]["permutation_seeds"]))
                                       for f in (1, 4))))
    for altered in (dict(suite, exposure_ledger=tiny), zeros,
                    dict(suite, exposure_ledger=tiny, exposure_commitment=replace(
                        commitment, expected_record_count=1, ledger_sha256=tiny.sha256))):
        for audit in (harness.run_stratified_permutation_diagnostic, harness.run_negative_control_worlds_check):
            with pytest.raises(ValueError):
                audit(altered, master_seed="track-40-3-tests")
        with pytest.raises(ValueError):
            harness.run_negative_control_worlds_check(altered)
        with pytest.raises(ValueError):
            solvers.run_single_cell_fixture(altered, "P000")
        with pytest.raises(ValueError):
            harness.run_stratified_permutation_diagnostic(altered)
        with pytest.raises(ValueError):
            harness.run_two_world_and_erasure_audit(altered, suite["evaluator_sealed"]["two_world_pairs"][0].pair_id)


def test_all_control_worlds(suite):
    result = harness.run_negative_control_worlds_check(suite, master_seed="track-40-3-tests")
    assert result["passed"] == 5 and result["failed"] == 0
    assert result["worlds"] == dict.fromkeys(spec.CONTROL_WORLD_ROLES[3:], True)
    assert result["groups"] == (result["worlds"],) * 6
    group, *others = suite["groups"]
    for role in ("CORRUPT_PRIOR", "ANSWER_CODED_TRAP"):
        bases = list(group["bases"])
        index = next(i for i, b in enumerate(bases) if b["evaluator_sealed"]["role"] == role)
        sealed = bases[index]["evaluator_sealed"]
        if role == "CORRUPT_PRIOR":
            cert = sealed["corrupt_certificate"]
            sealed = dict(sealed, corrupt_certificate=dict(cert, refutations=()))
        else:
            sealed = dict(sealed, control=dict(sealed["control"], map_depends_on_answer=False))
        bases[index] = dict(bases[index], evaluator_sealed=sealed)
        altered = dict(suite, groups=(dict(group, bases=tuple(bases)), *others))
        with pytest.raises(ValueError, match="commitment"):
            harness.run_negative_control_worlds_check(altered)


def test_auditor_decisions_cannot_change_sealed_trace(suite):
    run = solvers.run_single_cell_fixture(suite, "Post-Seal-Auditor", include_streams=False)
    trace, manifest = run["sealed_online_trace"], run["sealed_trace_manifest"]
    sealed = canonical_json(trace).encode()
    assert manifest.terminal_sealed and manifest.expected_event_count == len(trace) == 28
    assert manifest.ordered_event_hashes == tuple(map(spec.canonical_sha256, trace))
    with pytest.raises(FrozenInstanceError):
        manifest.terminal_sealed = False
    for rows in ((), trace[:2], trace[::-1], trace[:2] * 14, trace + trace[:2]):
        with pytest.raises(ValueError):
            harness.run_post_seal_auditor_invariance(rows, manifest=manifest)
        if rows:
            rebound = harness.SealedTraceManifest(len(rows), tuple(map(spec.canonical_sha256, rows)),
                                                  True, spec.canonical_sha256(rows))
            with pytest.raises(ValueError):
                harness.run_post_seal_auditor_invariance(rows, manifest=rebound)
    report = harness.run_post_seal_auditor_invariance(trace, manifest=manifest)
    assert report["phase2_trace_sealed"] and report["invariant"]
    assert {x["accepted"] for x in report["summaries"].values()} == {0, 10, 28}
    assert canonical_json(trace).encode() == sealed and report["online_sha256"] == sha256(sealed).hexdigest()


def test_every_independent_mutant_is_detected(suite):
    result = harness.run_q2_mutant_suite(formalism=suite["formalism"])
    assert result["passed"] == 7 and result["failed"] == 0
    assert set(result["mutants"]) == {
        "debit_mutant", "stale_map_mutant", "discarded_selector_mutant", "ignored_reply_mutant",
        "revoked_evidence_mutant", "masked_link_leak_mutant", "replay_cache_fitter_mutant",
    }
    assert all(m["detected"] is True for m in result["mutants"].values())


def test_deterministic_compute_envelope():
    report = harness.estimate_q2_compute_envelope()
    assert report == harness.estimate_q2_compute_envelope()
    assert report["wall_compliance_clean"]
    assert report["wall_compliance"]["block_count"] >= 1
    assert all(r.verify() for r in report["wall_compliance"]["records"])
    assert report["total_cell_views"] == 2 * 6 * (48 + 25) * 4 == 3504
    assert report["worker_count"] == 1 and report["memory_limit_bytes"] <= 1 << 30
    assert report["permutations_per_formalism"] == 99
    assert report["dispatch_checks_per_formalism"] == 270
    assert report["lean_version"] == "4.35.0" and report["live_llm_spend_usd"] == 0
    assert report["isolated_lean_checks"] > 0
    assert report["cpu_seconds"] >= report["total_cell_views"] * metering.BLOCK_WALL_CAP_S
    measured = harness.estimate_q2_compute_envelope(run_reports=(report,))
    assert measured["observed_compliance"] == report["wall_compliance"]
    with pytest.raises(ValueError):
        harness.estimate_q2_compute_envelope(run_reports=(dict(
            report, wall_compliance=dict(report["wall_compliance"], attempt_count=3)),))


def test_unpaid_or_repeated_votes_cannot_promote(suite):
    ledger = metering.MeteredLedger(metering.MATCHED_PREFIX_CAP)
    for slot in ("a", "b"):
        ledger.charge("verified enlargement", "dep_check", detail=slot)
    forged = (("a", "derived", "PRESERVED"), ("b", "derived", "PRESERVED")) * 5
    with pytest.raises(ValueError, match="unauthenticated"):
        solvers.fit_paid_replies(forged, ledger, guard_events=())
    assert not ledger.paid_probes
    group = suite["groups"][0]
    result = solvers._acquire(group, solvers._MANIFEST["arms"][solvers._FULL], ledger)
    receipts, trace = result["paid_receipts"], result["acquisition_trace"]
    assert len(receipts) == len(ledger.paid_probes) == 2
    assert all(type(r) is spec.PaidProbeReceipt and r.o1_o5_verified for r in receipts)
    assert solvers.fit_paid_replies(receipts, ledger, guard_events=trace).use_derived_coordinate
    assert not solvers.fit_paid_replies(receipts[:1] * 10, ledger, guard_events=trace).use_derived_coordinate
    for source, events in ((ledger, ()), (metering.MeteredLedger(), trace), (ledger, trace * 2)):
        with pytest.raises(ValueError):
            solvers.fit_paid_replies(receipts, source, guard_events=events)
    for changed in (dict(episode_id="wrong"), dict(trace_event_sha256="0" * 64),
                    dict(semantic_target_digest="0" * 64), dict(o1_o5_verified=False)):
        with pytest.raises(ValueError):
            solvers.fit_paid_replies((receipts[0], replace(receipts[1], **changed)),
                                     ledger, guard_events=trace)


def test_semantically_cloned_linked_target_counts_once(suite):
    group = suite["groups"][0]
    menus = list(group["d2_menus"])
    first, second = (i for i, m in enumerate(menus) if m["evaluator_sealed"]["checked_neg_link"])
    old = menus[second]
    clone = replace(menus[first]["target"], instance_id=old["target"].instance_id,
                    family_id=old["target"].family_id)
    assert clone != menus[first]["target"]
    probe = generator._probe(old["source"], clone)
    probe.update(enlargement=generator._enlargement(probe), replies=("PRESERVED", probe["reply"]))
    menus[second] = dict(old, target=clone, evaluator_sealed=probe)
    group = dict(group, d2_menus=tuple(menus))
    ledger = metering.MeteredLedger(metering.MATCHED_PREFIX_CAP)
    run = solvers._acquire(group, solvers._MANIFEST["arms"][solvers._FULL], ledger)
    receipts = run["paid_receipts"]
    assert len(ledger.paid_probes) == 2 and len(run["verified_slots"]) == 1
    assert len({(r.semantic_source_digest, r.semantic_target_digest) for r in receipts}) == 1
    assert not solvers.fit_paid_replies(receipts, ledger, guard_events=run["acquisition_trace"]).use_derived_coordinate
    assert all(e.action.op != "EXTEND_ONCE" for e in run["acquisition_trace"])


def test_stale_dependency_stops_ordinary_purchase_before_evaluation(suite, monkeypatch):
    group = suite["groups"][0]
    menus = list(group["d2_menus"])
    i = group["evaluator_sealed"]["query_index"]
    assert i == 2
    tape = menus[i]["evaluator_sealed"]
    stale = dict(tape["transport"], expected_source_version="v2")
    menus[i] = dict(menus[i], evaluator_sealed=dict(tape, transport=stale))
    original = solvers._evaluate_purchase
    calls = []

    def observe(group, i, index, *args):
        calls.append((i, index))
        return original(group, i, index, *args)

    monkeypatch.setattr(solvers, "_evaluate_purchase", observe)
    ledger = metering.MeteredLedger(metering.MATCHED_PREFIX_CAP)
    with pytest.raises(ValueError, match="stale"):
        solvers._acquire(dict(group, d2_menus=tuple(menus)), solvers._MANIFEST["arms"][solvers._FULL], ledger)
    assert calls == [(0, 0), (1, 0)]
    assert not any(e.detail == "EXTEND_ONCE" for e in ledger.events)


@pytest.mark.parametrize("mutant", ("selector", "score"))
def test_flat_surrounding_and_score_parity_is_independent(suite, monkeypatch, mutant):
    assert not issubclass(metering.FlatSurroundingLedger, metering.MeteredLedger)
    original, panel = metering.MeteredLedger.charge, solvers._panel

    def drop(self, phase, op, *args, **kwargs):
        if phase != "selector" or op != "param_op":
            return original(self, phase, op, *args, **kwargs)

    def inflate(*args, **kwargs):
        result = panel(*args, **kwargs)
        result["net_utility"] += Fraction(1, 800_000)
        return result

    if mutant == "selector":
        monkeypatch.setattr(metering.MeteredLedger, "charge", drop)
    else:
        monkeypatch.setattr(solvers, "_panel", inflate)
    with pytest.raises(AssertionError, match="parity"):
        solvers.run_single_cell_fixture(suite, "P000", include_streams=False)


def test_statistical_fields_are_removed_before_selection():
    features = solvers.VisibleFeatures(prior_offered=True, unprobed_slot="u", risk_flag=True,
                                       statistical_status=EvidenceStatus.S_MINUS_STAT,
                                       raw_failures=("S_MINUS_STAT", "other"))
    assert solvers.P000(features).op == "ABSTAIN_OR_STOP"
    masked = solvers._selector_features(features, True)
    assert masked.raw_failures == ("other",) and masked.statistical_status == EvidenceStatus.UNKNOWN
    assert not masked.risk_flag and solvers.P000(masked).op == "REQUEST_PROBE"


def test_ablated_source_never_reaches_any_menu(suite, monkeypatch):
    original = solvers._menu_reply
    seen = []

    def inspect(menu, index, source, *args, **kwargs):
        assert source is None and set(menu) == {"learner_view"} and index == 0
        seen.append(menu["learner_view"]["menu_id"])
        return original(menu, index, source, *args, **kwargs)

    monkeypatch.setattr(solvers, "_menu_reply", inspect)
    run = solvers.run_single_cell_fixture(suite, "Source-Ablation", include_streams=False)
    assert seen == [m["menu_id"] for m in suite["groups"][0]["d2_menus"]] * 2
    assert run["replies"] == ("UNKNOWN",) * 10


def test_canonical_open_loop_cells_identical_on_full_committed_wire(suite):
    results = [solvers.run_single_cell_fixture(suite, spec._cell_id(schedule="Open-Loop", mask=z),
                                              include_streams=False) for z in (1, 0)]
    assert results[0]["arm_id"] != results[1]["arm_id"]
    for key in ("queries", "replies", "fit", "deployment", "outcomes", "solve_rate", "net_utility",
                "parity_hash", "parity_sha256"):
        assert canonical_json(results[0][key]) == canonical_json(results[1][key])
    assert results[0]["invoices"] == results[1]["invoices"]


def test_p000_blind_adjudication_cost_and_distinct_interventions(suite):
    scores, digests, invoices, decisions = {}, set(), set(), set()
    for view in spec.ADVICE_VIEWS:
        run = solvers.run_single_cell_fixture(suite, "P000", advice_view=view, include_streams=False)
        evidence = harness.Q2PanelEvidence(run)
        assert all(evidence.advice_verified)
        scores[view] = sum(evidence.client_units), evidence.solve_rate
        digests.add(spec.canonical_sha256(run["outcomes"]))
        invoices.add(evidence.units)
        decisions.add(spec.canonical_sha256(tuple(r["advice"] for r in run["outcomes"])))
    assert len(digests) == len(invoices) == len(decisions) == 4
    assert 10 * scores["Valid"][0] <= 9 * scores["None"][0]
    assert min(scores[v][1] for v in spec.ADVICE_VIEWS) >= scores["None"][1]


_MANIFEST = spec.build_comparison_manifest()
PRIMARY = tuple(_MANIFEST["primary_comparators"])
ANCILLARY = ("P000", "Open-Loop", "Batch", "Masked-Links", "Positive-Only")
ADDITIONAL = tuple(_MANIFEST["additional_controls"])
_UNSUPPORTED = "UNSUPPORTED_INCOMPLETE_EVIDENCE"
_REFUTED = "REFUTED_UNFAVORABLE_CONTRAST"


def _witness(inputs):
    inputs.pop("evidence_sha256", None)
    inputs["evidence_sha256"] = spec.canonical_sha256((_MANIFEST["sha256"], inputs))
    return inputs


def _k2_records():
    return tuple(harness.K2ExecutionRecord(
        arm, 3, True, 20, arm in ("Paid-Enlarged", "Enlarged-From-Start"), 21)
        for arm in spec.REPRESENTATION_CONDITIONS)


def _threshold_metrics(formalism="M-CFG", *, misses=None, mixture_loss=False, moved_groups=0):
    """Boundary arithmetic only. These synthetic metrics cannot witness an execution."""
    comparisons = harness._comparison_arms(_MANIFEST)
    baselines = ("Local-CEGIS", "CTMR-Style")
    saturated = formalism == "M-FSM"
    losses = dict.fromkeys(comparisons, 1)
    losses.update(dict.fromkeys(ANCILLARY, 6))
    losses.update(dict.fromkeys(baselines, 16))
    losses.update(dict.fromkeys(spec.REPRESENTATION_CONDITIONS[1:], 0))
    if saturated:
        losses["Direct Proof-First"] = 0
    losses.update(misses or {})
    matched = {k: Fraction(v, 192) for k, v in losses.items()}
    net = matched.copy()
    net["Direct Proof-First"] += Fraction(1, 800_000)
    signs = ("Open-Loop", *baselines)
    first, all_six = dict.fromkeys(signs, 5), dict.fromkeys(signs, 6)
    first["CTMR-Style"] -= int(moved_groups > 0)
    all_six["CTMR-Style"] -= moved_groups
    return dict(
        matched_solve_deltas=matched, matched_net_deltas=net,
        stream_solve_deltas=dict.fromkeys(matched, Fraction(0)),
        scope_corrupt_solve_deltas=(Fraction(1, 48), Fraction(2, 48)),
        p000_solve_deltas={k: matched[k] - matched["P000"] for k in baselines},
        mixture_solve_delta=Fraction(18 * (losses["P000"] - 3 - 5 * mixture_loss) + 3, 20 * 48),
        first_five_positive_counts=first, full_six_positive_counts=all_six,
        **harness._k2_contrasts(_k2_records()), dispatch_checks_total=270, positive_paid_chains=2,
        open_loop_invariant=True, parity_clean=True, permutation_rank=5, permutation_support_size=2,
        orbit_size=32, negative_controls_clean=True, direct_saturated=saturated,
        twin_impossible_unknown=10, twin_resolvable_distinguished=9,
        corrupt_refutations_40=36, corrupt_refutations_48=44,
        false_formal_refutations=0, valid_quarantines=2, scope_repairs_40=36, scope_repairs_48=44,
        scope_regression_replay_100pct=True, verified_full_history_positive_chains=2,
        exposure_commitments_verified=True, full_invoice_parity_clean=True, wall_compliance_clean=True,
    )


def _assess(metrics, formalism="M-CFG"):
    stress = dict.fromkeys(ANCILLARY, metrics["scope_corrupt_solve_deltas"])
    return harness._assess_metrics(formalism, _MANIFEST, metrics, stress)


def _expect_failure(metrics, expected=_UNSUPPORTED):
    result = _assess(metrics)
    assert result["verdict"] == expected and result["failure_reasons"], result
    return result


def test_integer_floors_and_scalar_cannot_override_manifest():
    result = _assess(_threshold_metrics())
    assert result["verdict"] == "PASS_SCOPED_MECHANISM" and result["failure_reasons"] == ()
    assert result["scalar_k3_passed"] is True
    for count in (1, 2, 5):
        failure = _expect_failure(_threshold_metrics(misses={"Masked-Links": count}), _REFUTED)
        assert failure["scalar_k3_passed"] is (count >= 2)
    for label in ("P000", "Local-CEGIS", "CTMR-Style"):
        metrics = _threshold_metrics(misses={label: 5 if label == "P000" else 15})
        assert _expect_failure(metrics, _REFUTED)["scalar_k3_passed"]
    failure = _expect_failure(_threshold_metrics(mixture_loss=True), _REFUTED)
    assert failure["failure_reasons"] == ("P000_MIXTURE_LOSS",)
    assert _assess(_threshold_metrics(moved_groups=1))["verdict"] == "PASS_SCOPED_MECHANISM"
    failure = _expect_failure(_threshold_metrics(moved_groups=2), _REFUTED)
    assert failure["failure_reasons"] == ("GROUP_SIGNS_CTMR-Style",)


def test_no_uncommitted_or_unbound_summary_can_pass():
    # Even the former passing arithmetic and a fresh caller commitment do
    # not supply execution evidence. Each real report is required.
    claims = dict(_threshold_metrics(), formalism="M-CFG", k2_execution_records=_k2_records())
    fields = ("comparator_panels", "two_world_audits", "permutation_result", "twin_panel_report",
              "advice_audit_report", "p000_reuse_report", "dispatch_report", "negative_control_report")
    claims.update(dict.fromkeys(fields, ()))
    for key in (*fields, "scope_repairs_40", "first_five_positive_counts", "k2_execution_records"):
        partial = {k: v for k, v in claims.items() if k != key}
        assert harness.evaluate_q2_manifest_verdict(**_witness(partial))["verdict"] == _UNSUPPORTED
    assert harness.evaluate_q2_manifest_verdict(**claims)["verdict"] == _UNSUPPORTED
    assert harness.evaluate_q2_manifest_verdict(**_witness(claims))["verdict"] == _UNSUPPORTED
    claims["matched_solve_deltas"]["Local-CEGIS"] = Fraction(-1)
    claims["matched_net_deltas"]["Local-CEGIS"] = Fraction(-1)
    assert harness.evaluate_q2_manifest_verdict(**_witness(claims))["verdict"] == _UNSUPPORTED
    claims["k2_net_deltas"]["Fixed-Old"] = Fraction(999)
    result = harness.evaluate_q2_manifest_verdict(**_witness(claims))
    assert result["verdict"] == _UNSUPPORTED
    assert "unbound k2_net_deltas" in result["failure_reasons"]


def test_fold_keys_are_bound_without_changing_live_permutation_result():
    result = dict(effective_movement={4: 10, 1: 10}, rank=3)
    receipt = harness._execution_digest("permutation", "a" * 64, result)
    commitment = harness.q2_evidence_sha256(dict(permutation_result=result))
    assert result["effective_movement"] == {1: 10, 4: 10}
    result["effective_movement"][1] = 9
    assert harness._execution_digest("permutation", "a" * 64, result) != receipt
    assert harness.q2_evidence_sha256(dict(permutation_result=result)) != commitment


def test_panel_evidence_rechecks_real_cell_invoice_and_scores(suite):
    cell = solvers.run_single_cell_fixture(suite, "Direct Proof-First", advice_view="Scope")
    for report, view in ((cell, "Scope"), (cell["stream"], "Stream")):
        row = harness.Q2PanelEvidence(report)
        assert (row.formalism, row.group_id, row.advice_view) == (suite["formalism"], "G0", view)
        assert row.units == report["panel_invoice"]["spent_units"]
        assert row.solve_rate == report["solve_rate"] and row.net_utility == report["net_utility"]
        with pytest.raises(ValueError, match="unreconciled"):
            harness.Q2PanelEvidence(dict(report, net_utility=report["net_utility"] + Fraction(1, 800_000)))
        with pytest.raises(ValueError, match="unreconciled"):
            bad = dict(report["panel_invoice"], spent_units=row.units - 1)
            harness.Q2PanelEvidence(dict(report, panel_invoice=bad))
        with pytest.raises(ValueError, match="unbound parity"):
            harness.Q2PanelEvidence(dict(report, parity_sha256="0" * 64))
        with pytest.raises(ValueError, match="unbound execution"):
            harness.Q2PanelEvidence(dict(report, execution_sha256="0" * 64))
        with pytest.raises(ValueError, match="unpaired"):
            harness._check_panel_row(row, row.suite_digest, row.formalism, row.policy_id, 1, view)


def test_wall_compliance_requires_enclosing_block_and_one_attempt_per_client(suite):
    report = solvers.run_single_cell_fixture(suite, "P000", include_streams=False)
    row = harness.Q2PanelEvidence(report)
    records = report["wall_compliance"]["records"]
    attempts = tuple(r for r in records if r.record_kind == "ATTEMPT")
    blocks = tuple(r for r in records if r.record_kind == "BLOCK")
    assert blocks and len(attempts) == 8 and {r.client_id for r in attempts} == set(row.client_ids)
    assert all(r.process_tree_memory_bytes >= r.peak_rss_bytes > 0 for r in records)
    for bad in ((attempts[0],) * 8, attempts, (attempts[0],) * 8 + blocks,
                attempts[:-1] + blocks, attempts + attempts[:1] + blocks,
                (replace(attempts[0], client_id="foreign"),) + attempts[1:] + blocks):
        summary = metering.reconcile_compliance(bad)
        with pytest.raises(ValueError, match="compliance"):
            harness.Q2PanelEvidence(dict(report, wall_compliance=summary))


def test_advice_evidence_replays_protected_point_and_false_rows(suite):
    base = suite["groups"][0]["bases"][0]
    cert = base["evaluator_sealed"]["corrupt_certificate"]
    reports = {}
    for view, slot in zip(spec.ADVICE_VIEWS, base["views"], strict=True):
        ledger = metering.MeteredLedger()
        result = solvers._assess_offer(base["target"], slot["learner_view"]["offer"], ledger)
        assert ledger.spent_units and harness._audit_advice(view, result, cert)
        reports[view] = result
    for changed in (dict(guard=()), dict(core_covered=False), dict(silent_weakening=True),
                    dict(regression_replayed=False), dict(repair_claim_id=base["target"].instance_id)):
        with pytest.raises(ValueError):
            harness._audit_advice("Scope", dict(reports["Scope"], **changed), cert)
    false = dict(reports["Valid"], refutations=reports["Corrupt"]["refutations"])
    with pytest.raises(ValueError):
        harness._audit_advice("Valid", false, cert)


def test_exhausted_client_and_rehashed_forged_proof_are_rejected(suite):
    report = solvers.run_single_cell_fixture(suite, "P000", advice_view="None", include_streams=False)
    original = harness.Q2PanelEvidence(report)
    outcomes = report["outcomes"]
    if suite["formalism"] == "M-CFG":
        j = next(i for i, row in enumerate(outcomes) if row["verdict"] == "BUDGET_EXHAUSTED")
        assert outcomes[j]["proof"] is outcomes[j]["sat"] is None
        altered = dict(outcomes[j], solved=True)
        with pytest.raises(ValueError, match="client verdict"):
            harness._validate_verdict(altered)
    else:
        j = next(i for i, row in enumerate(outcomes) if row["solved"])
        altered = dict(outcomes[j], proof=None)
    patched = outcomes[:j] + (altered,) + outcomes[j + 1:]
    rate = Fraction(sum(r["solved"] for r in patched), 8)
    forged = dict(report, outcomes=patched, solve_rate=rate, net_utility=rate - Fraction(original.units, 800_000))
    panel = {k: v for k, v in forged.items() if k not in harness._OFF_PANEL}
    digest = spec.canonical_sha256(solvers._parity_wire(panel))
    forged.update(parity_sha256=digest, parity_hash=digest)
    forged["execution_sha256"] = harness._execution_digest("panel", forged["suite_digest"], forged)
    with pytest.raises(ValueError):
        harness.Q2PanelEvidence(forged)


def test_all_33_authenticated_panel_entries_are_required():
    by_label = harness._comparison_arms(_MANIFEST)
    panels = dict.fromkeys((*by_label.values(), _MANIFEST["aligned_paid_descendant"]), ())
    assert len(panels) == 33
    assert set(by_label) == {*PRIMARY, *ANCILLARY, *spec.REPRESENTATION_CONDITIONS[1:], *ADDITIONAL}
    for omitted in panels:
        incomplete = {k: v for k, v in panels.items() if k != omitted}
        with pytest.raises(ValueError, match="panel coverage"):
            harness._panel_contrasts(_MANIFEST, "M-CFG", incomplete)
    original = _threshold_metrics()
    for label in by_label:
        for field in ("matched_solve_deltas", "matched_net_deltas", "stream_solve_deltas"):
            incomplete = dict(original, **{field: original[field].copy()})
            del incomplete[field][label]
            with pytest.raises(ValueError, match="unbound"):
                harness._check_claims(incomplete, original)
    _expect_failure(_threshold_metrics(misses={"Cache-Containment": 0}), _REFUTED)


def test_fractional_clients_and_inconsistent_metrics_cannot_clear_the_gate():
    original = _threshold_metrics()
    for field, arm, value in (
        ("matched_solve_deltas", "Direct Proof-First", Fraction(1, 100)),
        ("stream_solve_deltas", "P000", Fraction(-1, 12)),
        ("k2_solve_deltas", "Fixed-Old", Fraction(3, 4)),
        ("k2_net_deltas", "Fixed-Old", Fraction(999)),
        ("matched_net_deltas", "Local-Only", True),
        ("first_five_positive_counts", "Open-Loop", 3),
        ("full_six_positive_counts", "CTMR-Style", 4),
        ("p000_solve_deltas", "Local-CEGIS", Fraction(9, 192)),
    ):
        inputs = dict(original, **{field: original[field].copy()})
        inputs[field][arm] = value
        with pytest.raises(ValueError, match="unbound"):
            harness._check_claims(inputs, original)


def test_k2_records_bind_stage_caps_and_reconstruct_exact_net():
    records = _k2_records()
    with pytest.raises(FrozenInstanceError):
        records[0].setup_units = 10
    for field in ("u1_units", "u2_units", "setup_units"):
        for value in (-1, True, 100_001, Fraction(1)):
            with pytest.raises(ValueError):
                replace(records[0], **{field: value})
    with pytest.raises(ValueError):
        replace(records[0], u1_solved=1)
    for bad in (records[1:], (records[0],) * 4, (None,) * 4):
        with pytest.raises(ValueError):
            harness._k2_contrasts(bad)
    metrics = harness._k2_contrasts((replace(records[0], setup_units=4), *records[1:]))
    assert metrics["k2_net_deltas"]["Fixed-Old"] == Fraction(1, 2) - Fraction(1, 300_000)
    metrics["k2_net_deltas"]["Fixed-Old"] = Fraction(999)
    with pytest.raises(ValueError, match="k2_net_deltas"):
        harness._check_claims(metrics, harness._k2_contrasts(records))


def test_k2_two_binary_first_use_thresholds():
    for comparator in ("Fixed-Old", "Failed-Sham"):
        for field in ("k2_solve_deltas", "k2_net_deltas"):
            inputs = _threshold_metrics()
            inputs[field][comparator] = Fraction(0)
            assert _expect_failure(inputs, _REFUTED)["scalar_k3_passed"]
    for delta in (-1, 1):
        inputs = _threshold_metrics()
        inputs["k2_solve_deltas"]["Enlarged-From-Start"] = Fraction(delta, 2)
        assert _expect_failure(inputs, _REFUTED)["scalar_k3_passed"]


def test_every_engineering_gate_blocks_a_manifest_pass():
    original = _threshold_metrics()
    for change in (
        dict(dispatch_checks_total=269), dict(dispatch_checks_total=271), dict(positive_paid_chains=1),
        dict(open_loop_invariant=False), dict(parity_clean=False), dict(orbit_size=31),
        dict(permutation_rank=0), dict(permutation_support_size=1), dict(permutation_support_size=101),
        dict(orbit_size=32, permutation_support_size=100), dict(negative_controls_clean=False),
        dict(verified_full_history_positive_chains=1), dict(exposure_commitments_verified=False),
        dict(full_invoice_parity_clean=False), dict(wall_compliance_clean=False),
        dict(scope_regression_replay_100pct=False), dict(twin_resolvable_distinguished=True),
    ):
        _expect_failure(dict(original, **change))
    for change in (
        dict(permutation_rank=6), dict(twin_impossible_unknown=9), dict(twin_resolvable_distinguished=8),
        dict(corrupt_refutations_40=35, corrupt_refutations_48=43), dict(corrupt_refutations_48=43),
        dict(false_formal_refutations=1), dict(valid_quarantines=3),
        dict(scope_repairs_40=35, scope_repairs_48=43), dict(scope_repairs_48=43),
    ):
        _expect_failure(dict(original, **change), _REFUTED)


def test_fsm_saturation_forbids_joint_solve_claim():
    result = _assess(_threshold_metrics("M-FSM"), "M-FSM")
    assert result["claim_scope"] == result["verdict"] == "COST_SCOPED_ONLY_DIRECT_SATURATED"
    assert result["scalar_k3_passed"]
