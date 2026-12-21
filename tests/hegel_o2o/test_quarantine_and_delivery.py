"""Wire, lift and flat-control regressions for independently verified contradictions."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from hegel_o2o import (
    ActionVerb, CommitVector, EpisodeState, EvidenceKind, LiftCandidate, NodeStatus,
    ProbeQuery, TaskDelivery, WireAction, format_wire_action, parse_wire_actions,
)
from hegel_o2o.domains import D1Contracts, D2FormalSpecs, D3Dynamics
from hegel_o2o.domains.d3_dynamics import Experiment
from hegel_o2o.kernel import BudgetExceeded
from hegel_o2o.scheduler_baseline import FlatNoBlanketControl
from hegel_o2o.schema_lift import (
    BinOp, Const, SchemaAST, d1_schema_fixture, d2_schema_fixture, d3_schema_fixture,
)


DOMAINS = (
    (D1Contracts, d1_schema_fixture, "units.primary", "audit.archive"),
    (D2FormalSpecs, d2_schema_fixture, "sort.lexical", "square.increment"),
    (D3Dynamics, d3_schema_fixture, "law.memoryless", "law.zero_lag"),
)
MECHANISM = ((F(1, 2), 1, 0, F(11, 8)), (F(3, 2), 1, 0, F(5, 8)), (1, 1, 0, 1))


def _handle(kernel, name):
    kernel.route_tree(name)
    return kernel.lookup(name).split()[0]


def _wire(kernel, action):
    parsed, = parse_wire_actions(format_wire_action(action))
    return kernel.execute(parsed)


def _refutations(kernel, name):
    return [e for e in kernel.journal.entries if e.kind == "refutation" and e.verified
            and e.binding == kernel.nodes[name].binding and e.evidence_kind is EvidenceKind.DISPROVED]


@pytest.mark.parametrize("shift,nominated,actual,trials", (
    ("mechanism", "sensor.zero", "law.memoryless", MECHANISM),
    ("sensor", "law.memoryless", "sensor.zero", tuple((*row[:3], F(11, 8)) for row in MECHANISM)),
))
def test_misdirected_wire_witness_quarantines_the_actual_failure(shift, nominated, actual, trials):
    env = D3Dynamics(shift=shift)
    kernel = env.kernel
    handle = _handle(kernel, nominated)
    _wire(kernel, WireAction(ActionVerb.REFUTE, handle, {"version": 1, "trials": trials}))
    assert kernel.nodes[actual].status is NodeStatus.REFUTED
    assert kernel.nodes[nominated].status is NodeStatus.CERT
    assert "controller" not in kernel.grounded and "law.zero_lag" in kernel.grounded
    assert not _refutations(kernel, nominated)
    assert _refutations(kernel, actual)[0].payload == tuple(Experiment(*row) for row in trials)
    assert kernel.journal.cost_counts["verify"] == 1 and kernel.full_rebuild_verify()


def test_misdirected_fabricated_reading_cannot_quarantine_either_node():
    kernel = D3Dynamics().kernel
    handle = _handle(kernel, "sensor.zero")
    forged = (*MECHANISM[:2], (1, 1, 0, 7))
    assert not _wire(kernel, WireAction(ActionVerb.REFUTE, handle, {"version": 1, "trials": forged}))
    assert {"sensor.zero", "law.memoryless", "controller"} <= kernel.grounded
    assert kernel.full_rebuild_verify()


@pytest.mark.parametrize("order", (("minus", "plus"), ("plus", "minus")))
def test_last_two_paid_interventions_prove_law_failure_without_baseline(order, monkeypatch):
    env = D3Dynamics(budget=F(1, 5))
    kernel = env.kernel
    original = env._trial

    def paid_only(name):
        assert name in order, "The verifier must not consult the unpaid baseline"
        return original(name)

    monkeypatch.setattr(env, "_trial", paid_only)
    readings = []
    for name in order:
        assert "law.memoryless" in kernel.grounded
        query = ProbeQuery(env._alias("p", name))
        readings.append(_wire(kernel, WireAction(ActionVerb.PROBE, payload=query)))
    assert abs(readings[0] - readings[1]) > 2 * d3_schema_fixture().tau
    assert kernel.remaining_budget == 0 and kernel.journal.cost_counts == {"probe": 2}
    assert kernel.nodes["law.memoryless"].status is NodeStatus.REFUTED
    assert "controller" not in kernel.grounded and "sensor.zero" in kernel.grounded
    witness = _refutations(kernel, "law.memoryless")[0].payload
    assert len(witness) == 2 and set(witness) == {Experiment(*row) for row in MECHANISM[:2]}
    with pytest.raises(BudgetExceeded):
        env.probe(ProbeQuery(env._alias("p", "baseline")))
    assert kernel.full_rebuild_verify()


def test_two_trial_witness_allows_repair_and_does_not_refute_the_stateful_law():
    env = D3Dynamics()
    kernel = env.kernel
    pair = tuple(ProbeQuery(env._alias("p", name)) for name in ("minus", "plus"))
    expected = (F(11, 8), F(5, 8))
    assert tuple(map(env.probe, pair)) == expected
    assert kernel.lift("law.memoryless", LiftCandidate("schema_lift", d3_schema_fixture().ast))
    assert tuple(map(env.probe, pair)) == expected
    assert kernel.nodes["law.memoryless"].status is NodeStatus.CERT
    assert "controller" in kernel.grounded and kernel.full_rebuild_verify()


@pytest.mark.parametrize("adapter,fixture,target,sentinel", DOMAINS)
@pytest.mark.parametrize("runtime_error", (False, True))
def test_failed_lift_quarantines_a_newly_broken_sentinel_even_after_rollback(
    adapter, fixture, target, sentinel, runtime_error,
):
    env = adapter()
    kernel = env.kernel
    env.verify()
    assert kernel.nodes[target].status is NodeStatus.REFUTED and sentinel in kernel.grounded
    broken = "square.crossless" if adapter is D2FormalSpecs else SchemaAST(Const(-999))
    if runtime_error:
        broken = "invalid" if adapter is D2FormalSpecs else SchemaAST(BinOp("/", Const(1), Const(0)))
    injected = replace(kernel.nodes[sentinel], version=2, artifact=broken)
    assert kernel.certify(injected, lambda _: True)
    assert kernel.nodes[sentinel].status is NodeStatus.CERT
    kernel.begin_transaction()
    assert not kernel.lift(target, LiftCandidate("schema_lift", fixture().ast))
    assert kernel.nodes[sentinel].status is NodeStatus.REFUTED
    assert _refutations(kernel, sentinel)[0].payload is not None
    kernel.rollback_transaction()
    assert kernel.nodes[sentinel].binding == injected.binding
    assert kernel.nodes[sentinel].status is NodeStatus.REFUTED
    assert sentinel not in kernel.grounded and kernel.nodes[target].version == 1
    assert kernel.full_rebuild_verify()


@pytest.mark.parametrize("answer", (
    ((True, "b"), (True, "a")),
    ((1, "b"), (True, "a")),
    ((F(1), "b"), (1, "a")),
    (("1", "b"), (1, "a")),
    ((1, False), (1, "a")),
    ((1, "b", 0), (1, "a")),
    ((1, "a"), (1, "b")),
    ((2, "b"), (2, "a")),
))
def test_complete_wire_commit_rejects_malformed_or_out_of_scope_sorting_records(answer):
    env = D2FormalSpecs()
    kernel = env.kernel
    env.verify()
    assert kernel.lift("sort.lexical", LiftCandidate("schema_lift", d2_schema_fixture().ast))
    assert kernel.lift("square.crossless", LiftCandidate("patch", "square.increment"))
    entries = tuple((_handle(kernel, name), TaskDelivery(obligation, value))
                    for name, obligation, value in (
                        ("square.crossless", "recurrence", 9),
                        ("sort.lexical", "stable", answer),
                        ("square.increment", "identity", 36),
                    ))
    assert not _wire(kernel, WireAction(ActionVerb.COMMIT, payload=CommitVector(entries)))
    assert kernel.state is EpisodeState.SEALED_COMMITTED
    assert kernel.deployed == {"recurrence": 9, "identity": 36}
    assert kernel.nodes["sort.lexical"].status is NodeStatus.CERT
    assert kernel.full_rebuild_verify()


@pytest.mark.parametrize("adapter,fixture,target,sentinel", DOMAINS)
def test_boolean_flat_control_supplies_real_witnesses_for_immediate_repair(
    adapter, fixture, target, sentinel,
):
    env = adapter()
    kernel = env.kernel
    failures = {target, "square.crossless"} if adapter is D2FormalSpecs else {target}
    report = FlatNoBlanketControl(kernel).run(lambda node: node.node_id in failures)
    assert report.contradicted == failures and sentinel in report.passed
    assert report.spend == kernel.journal.spent == len(kernel.nodes) * kernel.tariffs.verify
    independent = adapter()
    for name in failures:
        records = _refutations(kernel, name)
        assert records and all(e.payload is not None for e in records)
        assert all(independent._contradicts(name, e.payload) for e in records)
    assert kernel.lift(target, LiftCandidate("schema_lift", fixture().ast))
    if adapter is D2FormalSpecs:
        assert kernel.lift("square.crossless", LiftCandidate("patch", "square.increment"))
    assert kernel.nodes[target].version == 2 and target in kernel.grounded
    assert kernel.full_rebuild_verify()
