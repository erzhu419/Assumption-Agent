"""Wire, lift and flat-control regressions for independently verified contradictions."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from hegel_o2o import (
    ActionVerb, CommitVector, EpisodeState, EvidenceKind, LiftCandidate, NodeStatus,
    ProbeQuery, TariffTable, TaskDelivery, WireAction, format_wire_action, parse_wire_actions,
)
from hegel_o2o.domains import D1Contracts, D2FormalSpecs, D3Dynamics
from hegel_o2o.domains.d3_dynamics import Experiment
from hegel_o2o.kernel import BudgetExceeded
from hegel_o2o.scheduler_baseline import FlatNoBlanketControl
from hegel_o2o.schema_lift import (
    BinOp, Const, Field, IfElse, SchemaAST, StateField, d1_schema_fixture, d2_schema_fixture,
    d3_schema_fixture,
)


DOMAINS = (
    (D1Contracts, d1_schema_fixture, "units.primary", "audit.archive"),
    (D2FormalSpecs, d2_schema_fixture, "sort.lexical", "square.increment"),
    (D3Dynamics, d3_schema_fixture, "law.memoryless", "law.zero_lag"),
)
MECHANISM = ((F(1, 2), 1, 0, F(11, 8)), (F(3, 2), 1, 0, F(5, 8)), (1, 1, 0, 1))
READOUT_CHAIN = {"joint.readout", "forecast", "controller"}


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


def test_refutation_scope_and_wrong_readings_have_identical_paid_transcripts():
    trials = tuple((*row[:3], 0) for row in MECHANISM)
    transcripts = []
    for shift in ("mechanism", "confounded"):
        env = D3Dynamics(shift=shift)
        kernel = env.kernel
        handle = _handle(kernel, "law.memoryless")
        before, start = kernel.journal.spent, len(kernel.journal.entries)
        action = WireAction(ActionVerb.REFUTE, handle, {"version": 1, "trials": trials})
        assert _wire(kernel, action) is False
        assert kernel.journal.spent - before == F(1, 20)
        assert kernel.journal.cost_counts["verify"] == 1
        assert kernel.grounded == kernel.nodes.keys() and kernel.full_rebuild_verify()
        # Paging can differ across episodes. Compare only the refutation receipts.
        transcripts.append(tuple(replace(e, step=i, entry_id=i)
                                 for i, e in enumerate(kernel.journal.entries[start:])))
    assert transcripts[0] == transcripts[1]


@pytest.mark.parametrize("trials", (
    MECHANISM[:2], (*MECHANISM[:2], (1, 1, 0)), (*MECHANISM[:2], (1, 1, 0, True)),
    (*MECHANISM[:2], (1, 1, 0, 2**64)), (*MECHANISM[:2], (1, 1, 0, F(1, 2**64))),
))
def test_malformed_d3_witness_is_rejected_before_billing(trials):
    kernel = D3Dynamics(shift="confounded").kernel
    handle = _handle(kernel, "law.memoryless")
    before = kernel.journal.entries
    with pytest.raises(ValueError, match="Invalid intervention sequence"):
        _wire(kernel, WireAction(ActionVerb.REFUTE, handle, {"version": 1, "trials": trials}))
    assert kernel.journal.entries == before


def test_unfunded_refutation_cannot_consult_hidden_interventions(monkeypatch):
    env = D3Dynamics(shift="confounded", budget=0, tariffs=TariffTable(tree_miss=0))
    handle = _handle(env.kernel, "law.memoryless")
    monkeypatch.setattr(env, "_intervention", lambda _: pytest.fail("Unpaid scope check"))
    with pytest.raises(BudgetExceeded):
        _wire(env.kernel, WireAction(ActionVerb.REFUTE, handle, {"version": 1, "trials": MECHANISM}))
    assert "verify" not in env.kernel.journal.cost_counts


def test_d3_refutation_requires_each_intervention_once_in_any_order():
    kernel = D3Dynamics().kernel
    handle = _handle(kernel, "law.memoryless")
    duplicate = (*MECHANISM[:2], MECHANISM[0])
    for trials, valid in ((duplicate, False), (MECHANISM[::-1], True)):
        before = kernel.journal.spent
        action = WireAction(ActionVerb.REFUTE, handle, {"version": 1, "trials": trials})
        assert _wire(kernel, action) is valid
        assert kernel.journal.spent - before == F(1, 20)
        assert ("controller" not in kernel.grounded) is valid
        assert kernel.full_rebuild_verify()


@pytest.mark.parametrize("shift,name", (
    ("sensor", "minus"), ("sensor", "plus"), ("sensor", "baseline"),
    ("mechanism", "minus"), ("mechanism", "plus"),
))
def test_last_paid_contradiction_suspends_only_the_joint_readout_chain(shift, name):
    env = D3Dynamics(shift=shift, budget=F(1, 10))
    kernel = env.kernel
    original = kernel.nodes["joint.readout"].binding
    reading = env.probe(ProbeQuery(env._alias("p", name)))
    assert reading != 1 and kernel.remaining_budget == 0
    assert kernel.journal.cost_counts == {"probe": 1}
    assert kernel.nodes.keys() - kernel.grounded == READOUT_CHAIN
    assert all(kernel.nodes[key].status is NodeStatus.SUSPECT for key in READOUT_CHAIN)
    for key in ("sensor.zero", "law.memoryless", "law.zero_lag", "fallback", "fallback.client"):
        assert kernel.nodes[key].status is NodeStatus.CERT and key in kernel.grounded
    verdict, = (e for e in kernel.journal.entries if e.evidence_kind is not None)
    assert verdict.kind == "suspension" and verdict.verified and verdict.binding == original
    assert verdict.evidence_kind is EvidenceKind.UNKNOWN and verdict.payload.observed == reading
    assert kernel.full_rebuild_verify()


def test_matching_d3_probes_keep_certificates_grounded():
    env = D3Dynamics(shift="stationary")
    kernel = env.kernel
    for name in env.probe_names:
        assert env.probe(ProbeQuery(env._alias("p", name))) == 1
        assert kernel.grounded == kernel.nodes.keys() and kernel.full_rebuild_verify()
    assert [(e.target_id, e.evidence_kind) for e in kernel.journal.entries if e.evidence_kind] == [
        ("joint.readout", EvidenceKind.FINITE_WITNESS),
        ("law.memoryless", EvidenceKind.FINITE_WITNESS),
        ("law.memoryless", EvidenceKind.BOUNDED_PASS),
    ]


def test_confounded_probes_upgrade_the_same_suspended_binding_on_completion():
    env = D3Dynamics(shift="confounded")
    kernel = env.kernel
    original = kernel.nodes["joint.readout"].binding
    for name in ("plus", "minus", "baseline"):
        env.probe(ProbeQuery(env._alias("p", name)))
        joint = kernel.nodes["joint.readout"]
        assert joint.binding == original
        assert joint.status is (NodeStatus.REFUTED if name == "baseline" else NodeStatus.SUSPECT)
        assert kernel.nodes.keys() - kernel.grounded == READOUT_CHAIN
        assert kernel.full_rebuild_verify()
    assert len(_refutations(kernel, "joint.readout")[0].payload) == 3
    assert not env._paid_trials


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
    assert abs(readings[0] - readings[1]) > 2 * d3_schema_fixture(tau=F(1, 4)).tau
    assert kernel.remaining_budget == 0 and kernel.journal.cost_counts == {"probe": 2}
    assert kernel.nodes["law.memoryless"].status is NodeStatus.REFUTED
    assert "controller" not in kernel.grounded and "sensor.zero" in kernel.grounded
    witness = _refutations(kernel, "law.memoryless")[0].payload
    assert len(witness) == 2 and set(witness) == {Experiment(*row) for row in MECHANISM[:2]}
    with pytest.raises(BudgetExceeded):
        env.probe(ProbeQuery(env._alias("p", "baseline")))
    assert kernel.full_rebuild_verify()


@pytest.mark.parametrize("order", (("minus", "plus"), ("plus", "minus")))
def test_two_trial_lift_checks_zero_lag_and_renews_suspended_dependents(order):
    env = D3Dynamics()
    kernel = env.kernel
    pair = tuple(ProbeQuery(env._alias("p", name)) for name in order)
    readings = {"minus": F(11, 8), "plus": F(5, 8)}
    expected = tuple(readings[name] for name in order)
    assert tuple(map(env.probe, pair)) == expected
    program = d3_schema_fixture().ast
    bump = IfElse(BinOp("==", Field("x"), StateField("prev_x")), Const(F(1, 8)), Const(0))
    biased = replace(program, root=BinOp("+", program.root, bump))
    assert not kernel.lift("law.memoryless", LiftCandidate("schema_lift", biased))
    assert kernel.nodes["law.memoryless"].status is NodeStatus.REFUTED
    assert all(kernel.nodes[k].version == 1 for k in READOUT_CHAIN | {"law.memoryless"})
    assert READOUT_CHAIN.isdisjoint(kernel.grounded) and kernel.full_rebuild_verify()

    assert kernel.lift("law.memoryless", LiftCandidate("schema_lift", program))
    for name in READOUT_CHAIN | {"law.memoryless"}:
        assert kernel.nodes[name].version == 2 and kernel.nodes[name].status is NodeStatus.CERT
        assert name in kernel.grounded
    assert kernel.proof_bindings["joint.readout"] == {"law.memoryless": 2, "sensor.zero": 1}
    assert kernel.proof_bindings["forecast"] == {"joint.readout": 2}
    assert kernel.proof_bindings["controller"] == {"forecast": 2}
    assert env.verify().kind is EvidenceKind.BOUNDED_PASS and kernel.full_rebuild_verify()
    assert tuple(map(env.probe, pair)) == expected
    assert kernel.nodes["law.memoryless"].status is NodeStatus.CERT
    assert "controller" in kernel.grounded and kernel.full_rebuild_verify()


def test_lift_requires_exact_live_baseline_even_if_schema_and_rollouts_agree(monkeypatch):
    env = D3Dynamics()
    for name in ("minus", "plus"):
        env.probe(ProbeQuery(env._alias("p", name)))
    trial = env._trial

    def shifted_baseline(name):
        t = trial(name)
        return replace(t, observed=t.observed + F(1, 8)) if name == "baseline" else t

    monkeypatch.setattr(env, "_trial", shifted_baseline)
    candidate = LiftCandidate("schema_lift", d3_schema_fixture().ast)
    assert not env.kernel.lift("law.memoryless", candidate)
    assert "controller" not in env.kernel.grounded and env.kernel.full_rebuild_verify()


def test_unprobed_baseline_must_also_pass_multistep_rollout():
    env = D3Dynamics()
    for name in ("minus", "plus"):
        env.probe(ProbeQuery(env._alias("p", name)))
    # Only the baseline rollout reaches (previous=1, x=2) after actions 0, 1.
    condition = BinOp("and", BinOp("==", StateField("prev_x"), Const(1)),
                      BinOp("==", Field("x"), Const(2)))
    fixture = d3_schema_fixture()
    program = replace(fixture.ast, root=IfElse(condition, Const(0), fixture.ast.root))
    assert fixture.verify(program)
    assert not env.kernel.lift("law.memoryless", LiftCandidate("schema_lift", program))
    assert "controller" not in env.kernel.grounded and env.kernel.full_rebuild_verify()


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


def test_d3_stale_joint_binding_is_not_suspended_across_transaction_rollback():
    env = D3Dynamics(shift="stationary")
    kernel = env.kernel
    kernel.begin_transaction()
    stateful = replace(kernel.nodes["law.memoryless"], version=2, artifact=d3_schema_fixture().ast)
    assert kernel.certify(stateful, lambda _: True)
    assert "joint.readout" not in kernel.grounded
    env.probe(ProbeQuery(env._alias("p", "minus")))
    kernel.rollback_transaction()
    assert env.verify().kind is EvidenceKind.BOUNDED_PASS
    assert {"joint.readout", "forecast", "controller"} <= kernel.grounded
    assert kernel.full_rebuild_verify()
