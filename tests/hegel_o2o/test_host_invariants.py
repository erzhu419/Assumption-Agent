"""Production wire integration with paid verification and sealed episodes."""

from fractions import Fraction as F
import re

import pytest

from hegel_o2o import (
    ActionVerb as V, CommitVector, EpisodeState, EvidenceKind, NodeStatus, ProbeQuery,
    TaskDelivery, WireAction, format_wire_action, parse_wire_actions,
)
from hegel_o2o.domains import D1Contracts, D2FormalSpecs, D3Dynamics
from hegel_o2o.kernel import BudgetExceeded


def fetch(kernel, key):
    kernel.route_tree(key)
    return kernel.lookup(key).split()[0]


def wire(kernel, action, **hooks):
    (parsed,) = parse_wire_actions(format_wire_action(action))
    return kernel.execute(parsed, **hooks)


@pytest.mark.parametrize("adapter, target, witness, bad", [
    (D1Contracts, "units.primary", {"amount": 25, "observed": 2500}, {"amount": True, "observed": 100}),
    (D2FormalSpecs, "sort.lexical", {"records": [[1, "b"], [1, "a"]]}, {"records": [[0, "b"]]}),
    (D2FormalSpecs, "square.crossless", {"n": 2}, {"n": False}),
    (D3Dynamics, "law.memoryless",
     {"trials": [[F(1, 2), 1, 0, F(11, 8)], [F(3, 2), 1, 0, F(5, 8)], [1, 1, 0, 1]]},
     {"trials": [[True, 1, 0, 1]] * 3}),
])
def test_domain_wire_requires_scope_schema_and_live_version(adapter, target, witness, bad):
    env = adapter()
    kernel = env.kernel
    other = fetch(kernel, "fallback")
    with pytest.raises(ValueError):
        wire(kernel, WireAction(V.REFUTE, other, dict(witness, version=1)), verify_refutation=lambda *_: True)
    handle = fetch(kernel, target)
    before = kernel.journal.entries
    for forged in ({}, {"version": 1}, witness, dict(witness, version=2), dict(witness, version=True),
                   dict(witness, version=1, extra=0), dict(bad, version=1)):
        with pytest.raises(ValueError):
            wire(kernel, WireAction(V.REFUTE, handle, forged), verify_refutation=lambda *_: True)
    assert kernel.journal.entries == before and target in kernel.grounded
    checked = kernel.nodes[target]
    assert wire(kernel, WireAction(V.REFUTE, handle, dict(witness, version=1)),
                verify_refutation=lambda *_: False)
    assert kernel.nodes[target].status is NodeStatus.REFUTED
    assert kernel.journal.entries[-1].binding == checked.binding
    assert kernel.full_rebuild_verify()


def test_probe_reservation_and_exact_budget_quarantine_all_d2_contradictions(monkeypatch):
    env = D2FormalSpecs(budget=F(3, 10))
    kernel = env.kernel
    for query in env.observe().probes:
        wire(kernel, WireAction(V.PROBE, payload=query), run_probe=lambda _: 9)
    assert kernel.remaining_budget == 0 and kernel.journal.cost_counts == {"probe": 3}
    assert not kernel.grounded.intersection({
        "sort.lexical", "square.crossless", "algorithm.step", "algorithm.stable", "client",
    })
    verdicts = [e for e in kernel.journal.entries if e.evidence_kind]
    assert [e.evidence_kind for e in verdicts].count(EvidenceKind.DISPROVED) == 2
    assert [e.evidence_kind for e in verdicts].count(EvidenceKind.FINITE_WITNESS) == 1
    assert all(e.binding == kernel.nodes[e.target_id].binding for e in verdicts)
    monkeypatch.setattr(env, "_read", lambda *_: pytest.fail("Executed an unpaid probe"))
    with pytest.raises(BudgetExceeded):
        env.run_probe(env.observe().probes[0])
    assert kernel.full_rebuild_verify()


def _d3_commit(env, wrong=False):
    kernel = env.kernel
    forecast = fetch(kernel, "forecast")
    reset = fetch(kernel, "law.zero_lag")
    return WireAction(V.COMMIT, payload=CommitVector((
        (forecast, TaskDelivery("left", 0 if wrong else 1)),
        (forecast, TaskDelivery("right", 1)),
        (reset, TaskDelivery("reset", 1)),
    )))


@pytest.mark.parametrize("wrong", [False, True])
def test_commit_validates_the_entire_vector_before_feedback_and_seals(wrong):
    env = D3Dynamics(shift="stationary")
    kernel = env.kernel
    vector = _d3_commit(env, wrong)
    handle, first = vector.payload.entries[0]
    before = kernel.journal.entries
    with pytest.raises(ValueError, match="complete"):
        wire(kernel, WireAction(V.COMMIT, handle, first))
    assert kernel.state is EpisodeState.ACTIVE and kernel.journal.entries == before
    assert not kernel.deployed
    assert wire(kernel, vector, verify_delivery=lambda *_: False) is (not wrong)
    assert kernel.state is EpisodeState.SEALED_COMMITTED
    assert kernel.terminal_decisions == vector.payload.entries
    assert dict(kernel.deployed) == ({"right": 1, "reset": 1} if wrong else {"left": 1, "right": 1, "reset": 1})
    assert kernel.full_rebuild_verify()
    assert_sealed(env, vector)


def assert_sealed(env, vector):
    kernel = env.kernel
    history = kernel.journal.entries
    for action in (vector, WireAction(V.ABSTAIN), WireAction(V.ASSUME, "x", "test"),
                   WireAction(V.ROUTE_TREE, "unknown"),
                   WireAction(V.PROBE, payload=ProbeQuery("invalid"))):
        with pytest.raises(RuntimeError, match="sealed"):
            wire(kernel, action)
    with pytest.raises(RuntimeError, match="sealed"):
        env.verify()
    assert kernel.journal.entries == history


def test_abstention_seals_and_no_partial_budget_is_spent_on_an_unaffordable_commit():
    env = D3Dynamics(shift="stationary")
    kernel = env.kernel
    vector = _d3_commit(env)
    kernel._budget = kernel.journal.spent + F(1, 10)
    before = kernel.journal.entries
    with pytest.raises(BudgetExceeded):
        wire(kernel, vector)
    assert not kernel.deployed and kernel.journal.entries == before
    wire(kernel, WireAction(V.ABSTAIN))
    assert kernel.state is EpisodeState.SEALED_ABSTAINED
    assert kernel.full_rebuild_verify()
    assert_sealed(env, vector)


def test_terminal_delivery_check_quarantines_before_sealing():
    env = D3Dynamics()
    kernel = env.kernel
    vector = _d3_commit(env)
    kernel._budget = kernel.journal.spent + F(3, 20)
    assert not wire(kernel, vector)
    assert kernel.remaining_budget == 0 and kernel.deployed == {"reset": 1}
    assert kernel.nodes["law.memoryless"].status is NodeStatus.REFUTED
    assert "controller" not in kernel.grounded and kernel.full_rebuild_verify()


@pytest.mark.parametrize("factory", [D1Contracts, D2FormalSpecs, D3Dynamics])
def test_episode_specific_handles_and_closed_serialized_projection(factory):
    env, twin = factory("private-regime", world=0), factory("private-regime", world=3)
    assert env.observe() == twin.observe()
    seen = set()
    for instance in (env, twin):
        kernel = instance.kernel
        for before_verify in (True, False):
            if not before_verify:
                instance.verify()
            page = kernel.frontier()
            assert not any(name in str(page) for name in (*kernel.nodes, "private-regime", "culprit", "prevalence"))
            assert all(re.fullmatch(r"h_[0-9a-f]{10} v[0-9]+ node p=-", row) for row in page.records)
            if before_verify:
                assert seen.isdisjoint(kernel._handles)
                seen.update(kernel._handles)


def test_d3_complete_frontier_does_not_encode_shift_after_verification():
    projections = set()
    for shift in ("mechanism", "stationary", "sensor", "confounded"):
        env = D3Dynamics("shared", shift=shift)
        env.verify()
        page = str(env.kernel.frontier())
        projections.add((env.observe(), re.sub(r"h_[0-9a-f]{10}", "handle", page)))
    assert len(projections) == 1


@pytest.mark.parametrize("adapter", [D1Contracts, D2FormalSpecs, D3Dynamics])
def test_unpaid_delivery_cannot_reach_a_registered_domain(adapter):
    env = adapter(budget=0)
    assert not hasattr(env, "verify_delivery")
    target = next(iter(env.kernel.grounded))
    with pytest.raises(ValueError, match="complete"):
        env.kernel.deploy(target, TaskDelivery("partial", 1), lambda *_: True)
    assert not env.kernel.journal.entries and env.kernel.state is EpisodeState.ACTIVE


def test_bound_probe_callback_cannot_be_replaced_or_double_billed():
    env = D2FormalSpecs(budget=F(1, 5))
    key = env._alias("p", "ties")
    assert env.kernel.probe(ProbeQuery(key), lambda *_: 0) == 1
    assert env.kernel.nodes["sort.lexical"].status is NodeStatus.REFUTED
    assert env.kernel.probe(ProbeQuery(key), env.run_probe) == 1
    assert env.kernel.journal.cost_counts == {"probe": 2}
    assert env.kernel.full_rebuild_verify()


@pytest.mark.parametrize("adapter,target,answers", [
    (D1Contracts, "units.primary", (
        ("payments.debit", "checkout", 2565), ("payments.refund", "return", -1539),
        ("audit.archive", "audit", 4),
    )),
    (D2FormalSpecs, "sort.lexical", (
        ("square.crossless", "recurrence", 9), ("sort.lexical", "stable", ((1, "b"), (1, "a"))),
        ("square.increment", "identity", 36),
    )),
    (D3Dynamics, "law.memoryless", (
        ("forecast", "left", F(11, 8)), ("forecast", "right", F(5, 8)), ("law.zero_lag", "reset", 1),
    )),
])
def test_paid_wire_revision_rejects_stale_evidence_and_commits_live_outputs(adapter, target, answers):
    from hegel_o2o import LiftCandidate
    from hegel_o2o.schema_lift import d1_schema_fixture, d2_schema_fixture, d3_schema_fixture

    env = adapter()
    kernel = env.kernel
    fixtures = {D1Contracts: d1_schema_fixture, D2FormalSpecs: d2_schema_fixture, D3Dynamics: d3_schema_fixture}
    witnesses = {
        D1Contracts: {"version": 1, "amount": 3, "observed": 300},
        D2FormalSpecs: {"version": 1, "records": ((0, "b"), (0, "a"))},
        D3Dynamics: {"version": 1, "trials": ((F(1, 2), 1, 0, F(11, 8)),
                                               (F(3, 2), 1, 0, F(5, 8)), (1, 1, 0, 1))},
    }
    for name in env.probe_names:
        wire(kernel, WireAction(V.PROBE, payload=ProbeQuery(env._alias("p", name))))
    assert kernel.nodes[target].status is NodeStatus.REFUTED
    handle = fetch(kernel, target)
    stale = WireAction(V.REFUTE, handle, witnesses[adapter])
    assert wire(kernel, stale)
    candidate = LiftCandidate("schema_lift", fixtures[adapter]().ast)
    assert wire(kernel, WireAction(V.AUFHEBUNG_LIFT, handle, candidate))
    assert kernel.nodes[target].version == 2 and kernel.nodes[target].status is NodeStatus.CERT
    before = kernel.journal.entries
    with pytest.raises(ValueError, match="stale"):
        wire(kernel, stale)
    assert kernel.journal.entries == before
    if adapter is D2FormalSpecs:
        recurrence = fetch(kernel, "square.crossless")
        patch = LiftCandidate("patch", "square.increment")
        assert wire(kernel, WireAction(V.AUFHEBUNG_LIFT, recurrence, patch))
    assert env.verify().kind is EvidenceKind.BOUNDED_PASS
    entries = tuple((fetch(kernel, key), TaskDelivery(client, value)) for key, client, value in answers)
    assert wire(kernel, WireAction(V.COMMIT, payload=CommitVector(entries)))
    assert kernel.deployed == {client: value for _, client, value in answers}
    assert kernel.full_rebuild_verify()
    assert kernel.state is EpisodeState.SEALED_COMMITTED
