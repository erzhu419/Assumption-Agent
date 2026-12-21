"""Live counterexamples, paid inputs and schema identity survive arbitrary revisions."""

from dataclasses import replace

import pytest

from hegel_o2o import (
    ActionVerb, EvidenceKind, LiftCandidate, NodeStatus, ProbeQuery, WireAction,
    format_wire_action, parse_wire_actions,
)
from hegel_o2o.domains import D1Contracts, D2FormalSpecs, D3Dynamics
from hegel_o2o.domains import d1_contracts
from hegel_o2o.scheduler_baseline import FlatNoBlanketControl
from hegel_o2o.schema_lift import (
    BinOp, Const, Field, IfElse, SchemaError, d1_schema_fixture, d2_schema_fixture,
    d3_schema_fixture,
)


PRIMARY = "units.primary"
PRICE = d1_schema_fixture().ast
ZERO_DIVISOR = BinOp("/", Const(1), Const(0))


def _wire(kernel, action):
    parsed, = parse_wire_actions(format_wire_action(action))
    assert parsed == action
    return kernel.execute(parsed)


def _revise(kernel, key, mode, program):
    kernel.route_tree(key)
    handle = kernel.lookup(key).split()[0]
    return _wire(kernel, WireAction(ActionVerb.AUFHEBUNG_LIFT, handle, LiftCandidate(mode, program)))


def _refute(kernel, amount):
    kernel.route_tree(PRIMARY)
    handle = kernel.lookup(PRIMARY).split()[0]
    witness = {"version": kernel.nodes[PRIMARY].version, "amount": amount, "observed": amount * 100}
    assert _wire(kernel, WireAction(ActionVerb.REFUTE, handle, witness))
    assert kernel.nodes[PRIMARY].status is NodeStatus.REFUTED
    assert "payments.debit" not in kernel.grounded and kernel.full_rebuild_verify()


def _except_dollars(amount, wrong=Field("amount")):
    condition = BinOp("and", BinOp("==", Field("amount"), Const(amount)),
                      BinOp("==", Field("unit", "text"), Const("dollar")))
    return replace(PRICE, root=IfElse(condition, wrong, PRICE.root))


def _probe(env, name):
    return _wire(env.kernel, WireAction(ActionVerb.PROBE, payload=ProbeQuery(env._alias("p", name))))


def test_wire_revisions_retain_all_earlier_counterexamples_and_charge_only_for_schema_changes():
    env = D1Contracts()
    kernel = env.kernel
    _refute(kernel, 3)
    assert not _revise(kernel, PRIMARY, "patch", PRICE)
    assert _revise(kernel, PRIMARY, "schema_lift", _except_dollars(4))
    enriched = kernel.nodes[PRIMARY]
    assert enriched.version == 2 and env.verify().kind is EvidenceKind.BOUNDED_PASS
    _refute(kernel, 4)
    # Even a correct program cannot establish another amount-only impossibility.
    assert not _revise(kernel, PRIMARY, "schema_lift", PRICE)
    assert not _revise(kernel, PRIMARY, "schema_lift", _except_dollars(3))
    assert not _revise(kernel, PRIMARY, "patch", _except_dollars(3))
    assert kernel.nodes[PRIMARY].version == 2 and "payments.debit" not in kernel.grounded
    charges = kernel.journal.cost_counts["schema_lift"]
    assert _revise(kernel, PRIMARY, "patch", _except_dollars(5))
    assert kernel.nodes[PRIMARY].schema_id == enriched.schema_id
    _refute(kernel, 5)
    for old in (3, 4, 5):
        assert not _revise(kernel, PRIMARY, "patch", _except_dollars(old))
        assert kernel.nodes[PRIMARY].version == 3
    explicit = replace(PRICE, old_fields=("amount", "unit"))
    assert _revise(kernel, PRIMARY, "patch", explicit.to_dict())
    assert kernel.nodes[PRIMARY].version == 4 and kernel.nodes[PRIMARY].schema_id == enriched.schema_id
    assert kernel.journal.cost_counts["schema_lift"] == charges
    assert env.verify().kind is EvidenceKind.BOUNDED_PASS
    assert "payments.debit" in kernel.grounded and kernel.full_rebuild_verify()


@pytest.mark.parametrize("wrong", (ZERO_DIVISOR, Const(91)))
def test_paid_zero_is_preserved_before_and_after_the_schema_change(wrong):
    env = D1Contracts()
    kernel = env.kernel
    assert _probe(env, "zero") == 0
    _refute(kernel, 3)
    bad = _except_dollars(0, wrong)
    assert not _revise(kernel, PRIMARY, "schema_lift", bad)
    assert _revise(kernel, PRIMARY, "schema_lift", _except_dollars(4))
    _refute(kernel, 4)
    assert not _revise(kernel, PRIMARY, "patch", bad)
    assert _revise(kernel, PRIMARY, "patch", PRICE)
    assert kernel.journal.cost_counts["probe"] == 1
    assert _probe(env, "zero") == 0 and kernel.full_rebuild_verify()


def test_paid_quote_that_never_failed_cannot_regress_on_a_later_patch():
    env = D1Contracts()
    kernel = env.kernel
    _refute(kernel, 8)
    assert _revise(kernel, PRIMARY, "schema_lift", _except_dollars(4))
    assert _probe(env, "quote") == 300
    _refute(kernel, 4)
    assert _revise(kernel, PRIMARY, "patch", _except_dollars(5))
    _refute(kernel, 5)
    assert not _revise(kernel, PRIMARY, "patch", _except_dollars(3))
    assert _revise(kernel, PRIMARY, "patch", PRICE)
    assert _probe(env, "quote") == 300 and kernel.full_rebuild_verify()


def test_flat_check_retains_its_actual_input_even_outside_the_default_client_cases():
    env = D1Contracts()
    kernel = env.kernel

    def check(amount):
        def fails(node):
            return node.node_id == PRIMARY and env._contradicts(PRIMARY, (amount, amount * 100))

        report = FlatNoBlanketControl(kernel).run(fails)
        assert report.contradicted == {PRIMARY} and report.spend == len(kernel.nodes) * kernel.tariffs.verify
        entries = [e for e in kernel.journal.entries if e.kind == "refutation"
                   and e.binding == kernel.nodes[PRIMARY].binding]
        assert [e.payload for e in entries] == [(amount, amount * 100)]

    check(3)
    assert not _revise(kernel, PRIMARY, "schema_lift", _except_dollars(3))
    assert _revise(kernel, PRIMARY, "schema_lift", _except_dollars(4))
    check(4)
    assert not _revise(kernel, PRIMARY, "patch", _except_dollars(3))
    assert _revise(kernel, PRIMARY, "patch", PRICE)
    assert kernel.full_rebuild_verify()


def test_replay_keeps_the_unit_of_a_verified_case_after_the_upstream_unit_changes():
    env = D1Contracts()
    kernel = env.kernel
    _refute(kernel, 3)
    assert _probe(env, "zero") == 0
    env.mutate_upstream("cent")
    assert not _revise(kernel, PRIMARY, "schema_lift", _except_dollars(3))
    assert not _revise(kernel, PRIMARY, "schema_lift", _except_dollars(0, ZERO_DIVISOR))
    assert _revise(kernel, PRIMARY, "schema_lift", PRICE)
    assert _probe(env, "quote") == 3
    env.mutate_upstream("dollar")
    assert _probe(env, "quote") == 300 and kernel.full_rebuild_verify()


def test_zero_wire_counterexample_still_covers_dollars_after_switching_to_cents():
    env = D1Contracts()
    kernel = env.kernel
    _refute(kernel, 3)
    broken = _except_dollars(0, ZERO_DIVISOR)
    assert _revise(kernel, PRIMARY, "schema_lift", broken)
    _refute(kernel, 0)
    env.mutate_upstream("cent")
    assert not _revise(kernel, PRIMARY, "patch", broken)
    assert _revise(kernel, PRIMARY, "patch", PRICE)
    env.mutate_upstream("dollar")
    assert _probe(env, "zero") == 0 and kernel.full_rebuild_verify()


def test_transient_failure_on_a_grounded_lift_revokes_its_dependents_and_survives_rollback(monkeypatch):
    env = D1Contracts()
    kernel = env.kernel
    assert _probe(env, "zero") == 0
    _refute(kernel, 3)
    assert _revise(kernel, PRIMARY, "schema_lift", PRICE)
    installed = kernel.nodes[PRIMARY]
    assert installed.status is NodeStatus.CERT and "payments.debit" in kernel.grounded
    evaluate = d1_contracts.eval_ast

    def fail_zero(program, inputs):
        if program is installed.artifact and inputs == {"amount": 0, "unit": "dollar"}:
            raise SchemaError("Zero divisor")
        return evaluate(program, inputs)

    kernel.begin_transaction()
    with monkeypatch.context() as patch:
        patch.setattr(d1_contracts, "eval_ast", fail_zero)
        with pytest.raises(SchemaError, match="Zero divisor"):
            _probe(env, "zero")
        assert "payments.debit" not in kernel.grounded
        verdict = kernel.journal.entries[-1]
        assert verdict.binding == installed.binding and verdict.payload == (0, 0)
    kernel.rollback_transaction()
    assert kernel.journal.cost_counts["probe"] == 2
    assert kernel.nodes[PRIMARY].status is NodeStatus.REFUTED and kernel.full_rebuild_verify()
    assert not _revise(kernel, PRIMARY, "patch", _except_dollars(0, ZERO_DIVISOR))
    assert _revise(kernel, PRIMARY, "patch", PRICE)
    assert _probe(env, "zero") == 0 and "payments.debit" in kernel.grounded
    assert kernel.full_rebuild_verify()


@pytest.mark.parametrize("adapter,target,dependent,probe,fixture", (
    (D1Contracts, PRIMARY, "payments.debit", "zero", d1_schema_fixture),
    (D2FormalSpecs, "sort.lexical", "algorithm.stable", "ties", d2_schema_fixture),
    (D3Dynamics, "law.memoryless", "controller", "minus", d3_schema_fixture),
))
def test_repeated_probe_runtime_failure_quarantines_installed_version_and_permits_patch(
    adapter, target, dependent, probe, fixture,
):
    env = adapter()
    kernel = env.kernel
    env.verify()
    program = fixture().ast
    assert _revise(kernel, target, "schema_lift", program)
    expected = _probe(env, probe)
    # Inject a faulty installation directly to exercise the runtime path independently of admission.
    if adapter is D1Contracts:
        broken = _except_dollars(0, ZERO_DIVISOR)
    elif adapter is D2FormalSpecs:
        broken = replace(program, root=IfElse(BinOp("==", ZERO_DIVISOR, Const(0)),
                                               program.root, program.root))
    else:
        broken = replace(program, root=BinOp("+", program.root, ZERO_DIVISOR))
    injected = replace(kernel.nodes[target], version=3, artifact=broken)
    assert kernel.certify(injected, lambda _: True)
    assert kernel.nodes[target].status is NodeStatus.CERT
    before = kernel.journal.spent
    with pytest.raises(SchemaError, match="Zero divisor"):
        _probe(env, probe)
    assert kernel.journal.spent == before + kernel.tariffs.probe
    verdict = kernel.journal.entries[-1]
    assert verdict.binding == injected.binding and verdict.kind == "refutation" and verdict.verified
    assert verdict.evidence_kind is EvidenceKind.DISPROVED and verdict.payload is not None
    assert kernel.nodes[target].status is NodeStatus.REFUTED
    assert dependent not in kernel.grounded and kernel.full_rebuild_verify()
    assert not _revise(kernel, target, "schema_lift", program)
    assert _revise(kernel, target, "patch", program)
    assert _probe(env, probe) == expected and kernel.full_rebuild_verify()
