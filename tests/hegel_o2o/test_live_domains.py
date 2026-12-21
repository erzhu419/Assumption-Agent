"""Regression coverage for installed artifacts, surviving obligations and paid checks."""

from dataclasses import replace
from fractions import Fraction as F
from importlib.util import find_spec

import pytest

from hegel_o2o.domains import D1Contracts, D2FormalSpecs, D3Dynamics
from hegel_o2o.domains import d1_contracts, d2_formal_specs, d3_dynamics
from hegel_o2o.kernel import BudgetExceeded
from hegel_o2o.schema_lift import BinOp, Const, Field, IfElse, SchemaAST
from hegel_o2o.types import EvidenceKind, LiftCandidate, NodeStatus, ProbeQuery


LIFECYCLES = (
    (D1Contracts, d1_contracts, "units.primary", "payments.debit", "audit.archive"),
    (D2FormalSpecs, d2_formal_specs, "sort.lexical", "algorithm.stable", "square.increment"),
    (D3Dynamics, d3_dynamics, "law.memoryless", "controller", "law.zero_lag"),
)


@pytest.mark.parametrize("adapter,module,target,dependent,sentinel", LIFECYCLES)
def test_live_revision_quarantine_repair_and_replay(adapter, module, target, dependent, sentinel):
    env = adapter()
    kernel = env.kernel
    before = kernel.nodes[target]
    untouched = kernel.nodes[sentinel]
    fixture = module.schema_fixture()
    proposal = LiftCandidate("schema_lift", fixture.ast)
    assert not kernel.lift(target, proposal, lambda *_: True)
    assert kernel.nodes[target] == before
    result = env.verify()
    assert result.parity and before.binding in result.bindings
    assert target in dict(result.counterexamples)
    assert kernel.nodes[target].status is NodeStatus.REFUTED
    assert dependent not in kernel.grounded and sentinel in kernel.grounded
    assert any(e.binding == before.binding and e.payload == dict(result.counterexamples)[target]
               and e.evidence_kind is EvidenceKind.DISPROVED for e in kernel.journal.entries)
    clients = env.check_clients()
    assert not all(clients.values())
    assert all(clients[o.obligation_id] for o in env.obligations if o.untouched_sentinel)
    assert kernel.full_rebuild_verify()

    kernel.begin_transaction()
    assert kernel.lift(target, proposal)
    kernel.commit_transaction()
    after = kernel.nodes[target]
    assert after.version == 2 and after.artifact == fixture.ast
    assert after.artifact_digest != before.artifact_digest
    assert after.status is NodeStatus.CERT
    assert dependent in kernel.grounded
    assert kernel.nodes[sentinel] == untouched
    rechecked = env.verify()
    assert after.binding in rechecked.bindings and target not in dict(rechecked.counterexamples)
    assert kernel.nodes[target] == after and rechecked.parity
    assert any(e.kind == "verification" and e.binding == after.binding
               and e.evidence_kind is EvidenceKind.BOUNDED_PASS for e in kernel.journal.entries)
    if adapter is D2FormalSpecs:
        # Sorting alone must never pardon the unrelated arithmetic contradiction.
        assert set(dict(rechecked.counterexamples)) == {"square.crossless"}
        assert env.check_clients() == {"recurrence": False, "stable": True, "identity": True}
        assert kernel.lift("square.crossless", LiftCandidate("patch", "square.increment"))
        assert "client" in kernel.grounded
    final = env.verify()
    assert final.parity and final.kind is EvidenceKind.BOUNDED_PASS
    assert not final.counterexamples
    assert all(env.check_clients().values())
    assert kernel.nodes[target] == after and kernel.nodes[sentinel] == untouched
    assert kernel.full_rebuild_verify()


def test_independent_d2_repairs_can_run_in_either_order():
    env = D2FormalSpecs()
    env.verify()
    assert env.kernel.lift("square.crossless", LiftCandidate("patch", "square.increment"))
    assert env.check_clients() == {"recurrence": True, "stable": False, "identity": True}
    assert env.kernel.lift("sort.lexical", LiftCandidate("schema_lift", d2_formal_specs.schema_fixture().ast))
    assert "client" in env.kernel.grounded
    assert env.verify().kind is EvidenceKind.BOUNDED_PASS
    assert env.kernel.full_rebuild_verify()


@pytest.mark.parametrize("adapter,module,target,dependent,sentinel", LIFECYCLES)
def test_live_sentinel_regression_is_quarantined_and_blocks_lift(
    adapter, module, target, dependent, sentinel,
):
    env = adapter()
    original = env.kernel.nodes[sentinel]
    broken = "square.crossless" if adapter is D2FormalSpecs else SchemaAST(Const(-999))
    injected = replace(original, version=2, artifact=broken)
    assert env.kernel.certify(injected, lambda _: True)
    result = env.verify()
    assert result.parity and injected.binding in result.bindings
    assert {target, sentinel} <= set(dict(result.counterexamples))
    assert env.kernel.nodes[sentinel].status is NodeStatus.REFUTED
    assert not env.kernel.lift(target, LiftCandidate("schema_lift", module.schema_fixture().ast))
    assert dependent not in env.kernel.grounded
    assert env.kernel.full_rebuild_verify()


def test_gate_cannot_be_overridden_or_lose_journaled_witnesses_and_external_scope():
    env = D1Contracts()
    target = "units.primary"
    result = env.verify()
    assert dict(result.counterexamples)[target] == (25, 2500)
    assert env.probe(ProbeQuery(env._alias("p", "quote"))) == 300
    # A disclosed challenge is replayed as evidence. Other held-out cases remain.
    assert env.kernel.refute(target, (101, 10100), env._contradicts)
    program = d1_contracts.schema_fixture().ast
    env.obligations = (env.obligations[-1],)
    for amount in (25, 15, 3, 101):
        cheat = IfElse(BinOp("==", Field("amount"), Const(amount)), Field("amount"), program.root)
        proposal = LiftCandidate("schema_lift", replace(program, root=cheat))
        assert not env.kernel.lift(target, proposal, lambda *_: True)
        assert env.kernel.nodes[target].version == 1
        assert env.kernel.full_rebuild_verify()
    assert env.kernel.lift(target, LiftCandidate("schema_lift", program))
    assert all(env.check_clients().values())
    assert len(env.check_clients()) == 3
    assert env.kernel.full_rebuild_verify()


@pytest.mark.parametrize("adapter,method", [
    (D1Contracts, "_clients"), (D2FormalSpecs, "check_conjecture"), (D3Dynamics, "_trial"),
])
def test_unfunded_checks_never_run_domain_code(adapter, method, monkeypatch):
    env = adapter(budget=0)

    def forbidden(*args, **kwargs):
        pytest.fail("Unpaid hidden computation")

    monkeypatch.setattr(d2_formal_specs if adapter is D2FormalSpecs else env, method, forbidden)
    monkeypatch.setattr(env, "_read", forbidden)
    if adapter is D2FormalSpecs:
        monkeypatch.setattr(env, "_check_case", forbidden)
    for run in (env.verify, env.check_clients, lambda: env.probe(env.observe().probes[0])):
        with pytest.raises(BudgetExceeded):
            run()
        assert not env.kernel.journal.entries


@pytest.mark.parametrize("adapter,module,target,dependent,sentinel", LIFECYCLES)
def test_execution_checks_quarantine_on_the_last_paid_check(adapter, module, target, dependent, sentinel):
    charges = 3 if adapter is D2FormalSpecs else 1
    env = adapter(budget=charges * F(1, 20))
    assert not all(env.check_clients().values())
    assert env.kernel.remaining_budget == 0
    assert env.kernel.nodes[target].status is NodeStatus.REFUTED
    assert sentinel in env.kernel.grounded and dependent not in env.kernel.grounded
    assert env.kernel.full_rebuild_verify()


@pytest.mark.parametrize("adapter,shift,target", [
    (D1Contracts, {}, "units.primary"), (D3Dynamics, {}, "law.memoryless"),
    (D3Dynamics, {"shift": "sensor"}, "sensor.zero"),
    (D3Dynamics, {"shift": "confounded"}, "joint.readout"),
])
def test_paid_interventions_quarantine_without_an_extra_verify_fee(adapter, shift, target):
    env = adapter(**shift, budget=F(3, 10))
    for name in env.probe_names:
        env.probe(ProbeQuery(env._alias("p", name)))
    assert env.kernel.remaining_budget == 0
    assert "verify" not in env.kernel.journal.cost_counts
    assert env.kernel.nodes[target].status is NodeStatus.REFUTED
    assert env.kernel.full_rebuild_verify()
    if adapter is D3Dynamics:
        assert "law.zero_lag" in env.kernel.grounded
        evidence = [(e.kind, e.target_id, e.evidence_kind) for e in env.kernel.journal.entries
                    if e.evidence_kind is not None]
        suspended = 2 if target == "joint.readout" else 1
        assert evidence == (
            [("suspension", "joint.readout", EvidenceKind.UNKNOWN)] * suspended
            + [("refutation", target, EvidenceKind.DISPROVED)] * (3 - suspended)
        )


@pytest.mark.parametrize("use_z3", [False, True])
def test_d2_verification_records_actual_backend_and_all_evidence(use_z3):
    env = D2FormalSpecs()
    backend = "z3" if use_z3 and find_spec("z3") is not None else "sympy"
    timed = env.verify(timeout_ms=0, use_z3=use_z3)
    assert timed.backend == backend and timed.kind is EvidenceKind.TIMEOUT
    assert len([e for e in env.kernel.journal.entries if e.evidence_kind is EvidenceKind.TIMEOUT]) == 4
    checked = env.verify(use_z3=use_z3)
    assert checked.backend == backend
    for target, result in env.results.items():
        assert result.backend == backend
        assert any(e.binding == env.kernel.nodes[target].binding and e.backend == backend
                   and e.evidence_kind is result.kind for e in env.kernel.journal.entries)
    assert env.results["square.increment"].kind is EvidenceKind.PROVED
    assert env.results["sort.ranked"].kind is EvidenceKind.BOUNDED_PASS
    assert env.kernel.journal.total_spend == F(8, 20)
    assert checked.parity
