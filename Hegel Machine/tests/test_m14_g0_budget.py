"""Public reservation accounting under private timeouts and reservation faults."""

from dataclasses import asdict, replace
import json
import shutil

import pytest

from m14_run_g0_manifest import evidence, observe
from hegel_machine.cognition import m14_journal, m14_lean_kernel as lean, m14_tx_manager as transactions
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m14_admission import Resources, ValidationPlan
from hegel_machine.cognition.m14_contracts import (
    AttemptStatus, CandidateStatement, DeclKind, DomainContractMode, GuardVocabEntry,
    JournalConflictError, LevelScope, PremiseStatus, RefutationRecord, SemanticDomainContract, TxState,
)
from hegel_machine.cognition.m14_evsi_policy import G_11_formal, RepairAction, select_action
from hegel_machine.cognition.m14_journal import Journal
from hegel_machine.cognition.m14_privacy_ledger import Tariff
from hegel_machine.cognition.m14_spec_revision import (
    CriticalClient, GuardChoice, RevisionSession, RevisionTask,
)


PRICE = Tariff(1, 0.25, 0.01)
BUDGET = Resources(12, 0, 0, 30)
NEXT = ValidationPlan((4,), (), 0, 0, 6)
CHOICE = GuardChoice("nonunit", ("m",))


def manager(path, budget=BUDGET):
    journal = Journal(path / "worktree", mirror=path / "archive")
    return transactions.TransactionManager(journal, Hegel2DHybridEngine(), budget, PRICE)


def revision_task():
    """Two private positives and one adapter give exactly twelve reserved probes."""
    prefix, conclusion = "∀ {m n : Nat}, m ∣ n → m ≠ n →", "¬ Nat.Prime n"
    old = CandidateStatement("candidate", "world", "notPrime", "v0", "",
                             prefix + " " + conclusion, "boundary", prefix, conclusion)
    ref = RefutationRecord("ref", "world", "notPrime", "v0", "target",
                           LevelScope.MONOMORPHIC, (), None, "checked")
    domain = SemanticDomainContract(
        "D", DomainContractMode.EXACT_RECOVERY, "m ∣ n ∧ m ≠ 1 ∧ m ≠ n",
        guard_vocabulary=(GuardVocabEntry("nonunit", "ne_one", ("Nat",), ("m",)),))
    client = CriticalClient("composite4", "¬ Nat.Prime 4", "2 4 (by decide)", "(by decide)",
                            "by decide", "v1", "query", "route")
    return RevisionTask(old, ref, PremiseStatus.INHABITED_CERT, domain, ("m", "n"), "m ∣ n",
                        "m ≠ n", "v1", "assumption", "assumption", "assumption",
                        ((2, 0), (2, 4)), (1, 2), (client,), "assumption", timeout=2)


def telemetry(tx):
    primary, mirror = (next((path / "private-audit").glob("*.json")).read_bytes()
                       for path in (tx.journal.primary, tx.journal.mirror))
    assert primary == mirror
    return json.loads(primary)["record"]


@evidence(9, fault=True)
def test_f12_public_submission_wall_overrun_before_private_evaluation(tmp_path, monkeypatch):
    task = revision_task()
    assert task.plan.caps == Resources(12, 0, 0, 24)
    tx = manager(tmp_path, task.plan.caps)
    now = 0
    submit = RevisionSession.submit

    def slow_submission(session, choice):
        nonlocal now
        submit(session, choice)
        now += 50

    monkeypatch.setattr(transactions, "monotonic", lambda: now)
    monkeypatch.setattr(RevisionSession, "submit", slow_submission)
    monkeypatch.setattr(RevisionSession, "evaluate", lambda *a, **kw: pytest.fail("Unexpected probe"))
    with pytest.raises(ValueError, match="Reservation exhausted"):
        tx.revise(task, CHOICE, 0, 1)
    record, = tx.admission.records
    outcome = tx.journal.recover().outcomes[record.attempt_id]
    assert record.status == AttemptStatus.REJECTED_WITH_EVIDENCE
    assert outcome["evidence"]["reservation_overrun"]
    assert outcome["work"] == asdict(Resources(0, 0, 0, 50))
    restart = manager(tmp_path, task.plan.caps)
    assert restart.current_manifest().epoch == 0
    assert restart.admission.available == tx.admission.available == Resources(12, 0, 0, 0)
    assert restart.admission.records == tx.admission.records


@evidence(8, fault=True)
def test_f14_private_positive_timeout_preserves_sequential_decisions(tmp_path, monkeypatch):
    task = revision_task()
    public, physical = [], []
    for latency in (1, 20):
        now, probes, positives = 0, 0, 0

        def kernel_result(source, timeout):
            nonlocal now, probes, positives
            probes += 1
            assert timeout == 2
            if "bprrVacuityTarget%" in source:
                return dict(ok=False, boundary_is_prop=True, timed_out=False, reason="lean_rejected")
            if "#bprrFresh positiveBoundary" in source:
                positives += 1
                delay = latency if positives == 1 else 3
                now += delay
                if delay > timeout:
                    return lean._rejected("timeout")
            return dict(ok=True, reason="kernel_certified", timed_out=False, is_prop=True,
                        decl_kind=DeclKind.THEOREM_PROP, level_scope=LevelScope.MONOMORPHIC,
                        level_params=(), target_digest="target", dependencies=(), axioms=(),
                        checked_term_digest="checked", body_digest="body")

        monkeypatch.setattr(transactions, "monotonic", lambda: now)
        monkeypatch.setattr(lean, "_check", kernel_result)
        path = tmp_path / str(latency)
        tx = manager(path)
        record = tx.revise(task, CHOICE, 0, 100)
        assert record.status == AttemptStatus.REJECTED_WITH_EVIDENCE
        outcome = tx.journal.recover().outcomes[record.attempt_id]
        assert outcome["evidence"]["semantic_verdict"]["layer"] == "L4.positive"
        audit = telemetry(tx)
        assert audit["evaluator_wall_seconds"] == now and audit["evaluator_lean_ops"] == probes
        physical.append((now, probes))
        assert outcome["work"] == asdict(task.plan.caps)
        available = tx.admission.available
        restart = manager(path)
        assert restart.current_manifest().epoch == 0 and restart.admission.available == available
        action = RepairAction("next", 100, NEXT, NEXT.caps, NEXT.caps)
        selected = select_action(G_11_formal, [action], PRICE, available)
        reservation = tx.admission.reserve("next", "next", NEXT, 100)
        public.append((available.lean_ops, available.wall_seconds, selected, reservation.status))
    assert physical == [(4, 9), (20, 8)]
    assert public[0] == public[1] == (0, 6, "stop", AttemptStatus.DEFERRED_BUDGET)
    observe("private_evaluation", next_decisions=public)


@evidence(8, fault=True)
def test_f14_public_work_and_fixed_fee_with_strict_private_cap(tmp_path, monkeypatch):
    tx = manager(tmp_path)
    now = 0
    plan = ValidationPlan((4,), (), 0, 0, 6, private_fee_ops=2)
    monkeypatch.setattr(transactions, "monotonic", lambda: now)

    def propose(stage):
        nonlocal now
        stage.charge(Resources(1, 0, 0, 0))
        now += 2

    def validate(stage, _):
        nonlocal now
        for _ in range(4):
            stage.charge(Resources(1, 0, 0, 0))
            now += 1

    with pytest.raises(ValueError, match="Private evaluation reservation exhausted"):
        tx.execute("event", "candidate", 0, plan, 1, propose, validate, private_evaluator=True)
    assert now == 5
    assert telemetry(tx)["evaluator_lean_ops"] == telemetry(tx)["evaluator_wall_seconds"] == 3
    assert tx.admission.available == BUDGET - Resources(3, 0, 0, 6)
    assert tx.journal.recover().outcomes["event"]["work"] == asdict(Resources(3, 0, 0, 6))


@evidence(8)
def test_f14_padded_private_proof_preserves_public_submission_and_restart(tmp_path):
    original = revision_task()
    choice = GuardChoice("invalid", ())
    budget = Resources(16, 0, 0, 30)
    plan = ValidationPlan((4,), (), 0, 0, 29.995)
    action = RepairAction("next", 100, plan, plan.caps, plan.caps)
    public, private = [], []
    for padding in (0, 4_000_000):
        task = replace(original, domain_proof=original.domain_proof + " " * padding)
        session = RevisionSession(task)
        session.submit(choice)
        path = tmp_path / str(padding)
        tx = manager(path, budget)
        event = tx.revise(task, choice, 0, 1).attempt_id
        assert telemetry(tx)["evaluator_lean_ops"] == 0
        shutil.copytree(tx.journal.mirror, path / "loss/archive")
        for owner in (tx, manager(path / "loss", budget)):
            assert owner.current_manifest().epoch == 0
            outcome = owner.journal.recover().outcomes[event]
            verdict = outcome["evidence"]["semantic_verdict"]
            assert verdict["layer"] == "L1"
            private.append(verdict["submission_digest"])
            assert outcome["work"] == asdict(task.plan.caps)
            work = json.dumps(outcome["work"], sort_keys=True).encode()
            available = owner.admission.available
            selected = select_action(G_11_formal, [action], PRICE, available)
            status = owner.admission.reserve("next", "next", plan, 100).status
            assert (available, selected, status) == (
                Resources(4, 0, 0, 6), "stop", AttemptStatus.DEFERRED_BUDGET)
            public.append((session._digest, work, available, selected, status))
    assert len(set(public)) == 1
    assert private[0] == private[1] != private[2] == private[3]
    observe("private_evaluation", padded_proof_next_decision=[asdict(available), selected, status])


@evidence(7)
def test_f14_wall_budget_blocks_second_private_evaluation(tmp_path, monkeypatch):
    plan = revision_task().plan
    assert plan.caps == Resources(12, 0, 0, 24)
    tx = manager(tmp_path, Resources(24, 0, 0, 30))
    now = 0
    monkeypatch.setattr(transactions, "monotonic", lambda: now)

    def evaluate(stage, _):
        nonlocal now
        stage.charge(Resources(1, 0, 0, 0))
        now += 20

    def attempt(event):
        return tx.execute(event, "candidate", 0, plan, 1, lambda _: None, evaluate,
                          private_evaluator=True).status

    assert attempt("first") == AttemptStatus.REJECTED_WITH_EVIDENCE
    assert tx.admission.available == Resources(12, 0, 0, 6)
    assert attempt("second") == AttemptStatus.DEFERRED_BUDGET
    assert now == 20 and set(tx.journal.recover().reservations) == {"first"}


@evidence(8, fault=True)
def test_f14_insufficient_private_fee_still_charges_reserved_wall(tmp_path, monkeypatch):
    tx = manager(tmp_path)
    monkeypatch.setattr(transactions, "monotonic", lambda: 0)
    with pytest.raises(ValueError, match="Reservation exhausted"):
        tx.execute("event", "candidate", 0, NEXT, 1, lambda stage: stage.charge(Resources(4, 0, 0, 0)),
                   lambda *_: pytest.fail("Unexpected private probe"), private_evaluator=True)
    assert tx.journal.recover().outcomes["event"]["work"] == asdict(NEXT.caps)
    assert tx.admission.available == BUDGET - NEXT.caps


@evidence(8, fault=True)
def test_f14_fractional_private_wall_charge_is_exact(tmp_path, monkeypatch):
    tx = manager(tmp_path)
    plan = ValidationPlan((1,), (), 0, 0, 1.07)
    now = 0
    monkeypatch.setattr(transactions, "monotonic", lambda: now)

    def propose(stage):
        nonlocal now
        # Adding this elapsed time to its remainder rounds above the cap.
        now = 0.03536766017326343

    tx.execute("event", "candidate", 0, plan, 1, propose, lambda *_: None, private_evaluator=True)
    assert tx.journal.recover().outcomes["event"]["work"] == asdict(plan.caps)


@pytest.mark.parametrize("exception", [OSError, JournalConflictError])
@evidence(9, fault=True)
def test_n08_first_mirror_private_audit_failure_holds_reservation(tmp_path, monkeypatch, exception):
    tx = manager(tmp_path)
    persist = m14_journal._persist
    probes = []

    def fail_first_audit(path, data, **kwargs):
        if path.parent == tx.journal.mirror / "private-audit":
            assert json.loads(data)["record"]["evaluator_lean_ops"] == len(probes) == 3
            raise exception("First mirror audit failed")
        persist(path, data, **kwargs)

    def validate(stage, _):
        for i in range(3):
            stage.charge(Resources(1, 0, 0, 0))
            probes.append(i)

    with monkeypatch.context() as patch:
        patch.setattr(m14_journal, "_persist", fail_first_audit)
        with pytest.raises(exception, match="First mirror audit failed"):
            tx.execute("event", "candidate", 0, NEXT, 1, lambda _: None, validate, private_evaluator=True)
    assert tx.admission.available == BUDGET - NEXT.caps
    for directory in (tx.journal.primary, tx.journal.mirror):
        assert not list(directory.glob("private-audit/*.json"))
        assert not list(directory.glob("*.outcome"))
    shutil.copytree(tx.journal.mirror, tmp_path / "loss/archive")
    for owner in (tx, manager(tmp_path), manager(tmp_path / "loss")):
        state = owner.journal.recover()
        assert state.states == {"event": TxState.UNRESOLVED} and not state.outcomes
        with pytest.raises(JournalConflictError, match="Explicit reconciliation required"):
            owner.current_manifest()
        assert owner.admission.available == BUDGET - NEXT.caps
        assert owner.admission.dispatched("event").status == AttemptStatus.UNRESOLVED


@pytest.mark.parametrize("boundary", ["before_reservation", "reserved.primary", "reserved.mirror"])
@evidence(9, fault=True)
def test_n06_rollback_only_before_first_durable_reservation(tmp_path, monkeypatch, boundary):
    tx = manager(tmp_path)
    monkeypatch.setattr(transactions, "monotonic", lambda: 0)

    def fail(point):
        if point == boundary:
            raise OSError("reservation failure")

    def attempt(owner):
        return owner.execute("event", "candidate", 0, NEXT, 1, lambda _: None, lambda *_: None)

    tx.journal.hook = fail
    with pytest.raises(OSError, match="reservation failure"):
        attempt(tx)
    tx.journal.hook = lambda _: None
    restart = manager(tmp_path)
    if boundary == "before_reservation":
        assert not tx.journal.recover().reservations
        assert tx.admission.available == restart.admission.available == BUDGET
        assert tx.admission.records == () and tx.admission.dispatched("event") is None
        assert "event" not in tx.admission._held
        assert attempt(tx) == attempt(manager(tmp_path / "clean"))
        assert restart.current_manifest().epoch == 0
        assert tx.admission.records == restart.admission.records
    else:
        for owner in (tx, restart):
            with pytest.raises(JournalConflictError, match="Explicit reconciliation"):
                attempt(owner)
            assert owner.admission.available == BUDGET - NEXT.caps
            assert owner.admission.dispatched("event").status == AttemptStatus.UNRESOLVED
