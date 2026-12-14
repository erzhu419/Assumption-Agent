"""Phase 1A invariants for execution, proof, transfer and local revision."""

from dataclasses import FrozenInstanceError, replace

import pytest

from rht_2d.blanket import (
    BayesianDiagnosisEngine,
    InterfaceProjection,
    RevisionBlanket2D,
    interface_projection_equivalent,
)
from rht_2d.contracts import (
    ClaimContract,
    ClaimKind,
    CommutativityStatus,
    CounterexampleRecord,
    EvidenceStatus,
    ExecutionReceipt,
    GuardClause,
    KleeneGuard,
    PermissionTier,
    ProbeResult,
    ReplicaSandbox,
    WithdrawalReceipt,
    WormholeKind,
)
from rht_2d.sandbox import ReceiptLedger, SafeCodeSandbox
from rht_2d.state import EpistemicNode, UnifiedEventGraph
from rht_2d.wormholes import (
    DiagonalInquiryTemplate,
    HorizontalBridge,
    VerticalLens,
    compose_non_transitive_error,
    compose_postconditions,
    effective_chain_permission,
    evaluate_commuting_square,
)


HIGH = PermissionTier.VALIDATED_PRUNING
LOW = PermissionTier.BOUNDED_TRIAL


def receipt(key, error="none"):
    return ExecutionReceipt(
        receipt_id=key, kind="replay", episode_id="e1", input_digest="x", code_digest="h",
        passed=error == "none", utility=0.0, cost=0.0, output={"rows": [1]}, error_kind=error,
    )


def add(graph, key, *groups, kind=ClaimKind.LAW, tier=HIGH, error=0.0, tolerance=1.0, claim_id=None):
    claim = ClaimContract(claim_id or key, kind, f"claim {key}", permission_tier=tier, tolerance=tolerance)
    node = EpistemicNode(key, claim, error_bound=error, justifications=[frozenset(g) for g in groups])
    graph.add_node(node)
    return node


class Replica(ReplicaSandbox):
    def __init__(self):
        self.calls = []

    @property
    def spent_cost(self):
        return len(self.calls) * 0.25

    @property
    def remaining_budget(self):
        return 1 - self.spent_cost

    def reset(self):
        return {"reset": True}

    def inspect_state(self):
        return {"count": len(self.calls)}

    def step_batch(self, actions):
        self.calls.append(tuple(actions))
        return ProbeResult(True, 0.25, {"unlocked": len(actions)})

    def read_channel(self, channel_id):
        self.calls.append(channel_id)
        return ProbeResult(channel_id != "broken", 0.25, {"value": 2})


def test_ledger_detaches_nested_outputs_checks_both_indices_and_rejects_replacement():
    ledger = ReceiptLedger()
    original = receipt("r")
    ledger.append(original)
    with pytest.raises(FrozenInstanceError):
        original.passed = False
    original.output["rows"].append(2)
    ledger.get("r").output.clear()
    assert ledger.get("r") == ledger.get(original.sha256) == receipt("r")
    assert ledger.get("unknown") is None
    assert ledger.verify("r") and ledger.verify(original.sha256)
    for invalid in (receipt("r"), replace(receipt("copy"), sha256="bad"), receipt(original.sha256)):
        with pytest.raises(ValueError):
            ledger.append(invalid)
    assert len(ledger) == 1
    # Simulate corruption in storage to distinguish integrity on read from validation on append.
    ledger._by_id["r"].output.clear()
    for key in ("r", original.sha256):
        assert not ledger.verify(key)
        with pytest.raises(ValueError):
            ledger.get(key)


@pytest.mark.parametrize("statement", [
    "import os", "import sys as system", "import subprocess", "import socket", "from pathlib import Path",
    "import shutil", "import ctypes", "import importlib", "import builtins", "import pickle",
    "import math, os", "from collections import sys", "open('file')", "eval('1')", "exec('pass')",
    "__import__('os')", "compile('1', 'x', 'eval')", "x.__subclasses__()", "fn.__globals__",
])
def test_ast_rejects_unsafe_code(statement):
    with pytest.raises(ValueError):
        SafeCodeSandbox.validate(statement)


def test_pure_execution_is_detached_and_records_repeatable_inputs_and_separate_events():
    graph = UnifiedEventGraph()
    sandbox = SafeCodeSandbox(graph.ledger)
    code = """
from collections import Counter
from itertools import combinations
import math, statistics, functools, copy, heapq
def extract_features(raw_obs):
    xs = raw_obs["xs"]
    xs.append(4)
    counts = Counter(copy.copy(xs))
    return {"pairs": len(list(combinations(xs, 2))), "value": math.sqrt(heapq.nlargest(1, xs)[0]),
            "count": functools.reduce(lambda a, b: a + b, counts.values()), "avg": statistics.mean(xs)}
"""
    raw = {"xs": [1, 1]}
    first, result = sandbox.execute(code, "extract_features", raw, episode_id="e1")
    second, _ = sandbox.execute(code, "extract_features", raw, episode_id="e1")
    assert raw == {"xs": [1, 1]}
    assert result == {"pairs": 3, "value": 2, "count": 3, "avg": 2}
    assert first.passed and first.kind == "predicate" and first.episode_id == "e1"
    assert first.input_digest == second.input_digest and first.code_digest == second.code_digest
    assert first.receipt_id != second.receipt_id and first.sha256 != second.sha256
    result.clear()
    assert graph.ledger.get(first.sha256).output == second.output
    solver = "def solve(features, probe_results, raw_obs): return raw_obs['actions'][:features['count']]"
    solved, answer = sandbox.execute(solver, "solve", second.output, {}, {"actions": ["x"]}, expected=["y"])
    assert answer == ["x"] and not solved.passed and solved.error_kind == "scientific_mismatch"
    assert len(graph.ledger) == 3 and graph.ledger.get(solved.receipt_id) == solved


@pytest.mark.parametrize(("code", "error"), [
    ("import os", "execution_error"),
    ("def extract_features(x): return eval('1')", "execution_error"),
    ("def extract_features(x): return 1 / 0", "execution_error"),
    ("def extract_features(x): return [1]", "schema_error"),
    ("def extract_features(x, y): return {}", "schema_error"),
    ("def extract_features(x): return {'nan': float('nan')}", "schema_error"),
    ("def other(x): return {}", "schema_error"),
])
def test_invalid_calls_are_receipted_and_never_count_as_counterevidence(code, error):
    sandbox = SafeCodeSandbox()
    event, answer = sandbox.execute(code, "extract_features", {}, expected={})
    assert answer is None and not event.passed and event.error_kind == error
    assert sandbox.ledger.get(event.receipt_id) == event


def test_hard_deadline_kills_pure_worker_and_next_call_succeeds():
    sandbox = SafeCodeSandbox(timeout_s=0.2)
    event, answer = sandbox.execute("def extract_features(x):\n    while True: pass", "extract_features", {})
    assert event.error_kind == "timeout" and answer is None
    assert sandbox.ledger.get(event.sha256) == event
    sandbox.timeout_s = 2
    event, answer = sandbox.execute("def solve(f, p, r): return ('a', 'b')", "solve", {}, {}, {})
    assert event.passed and answer == ["a", "b"]


def test_live_replica_keeps_cost_across_calls_and_separates_mismatch_from_probe_error():
    sandbox, replica = SafeCodeSandbox(), Replica()
    code = """
def run_probe(replica, history_context):
    replica.reset()
    n = replica.step_batch(history_context["pair"]).payload["unlocked"]
    return {"n": n, "seen": replica.inspect_state()["count"], "left": replica.remaining_budget}
"""
    event, answer = sandbox.execute(code, "run_probe", replica, {"pair": ["a", "b"]})
    assert event.passed and event.cost == 0.25 and answer == {"n": 2, "seen": 1, "left": 0.75}
    check = "def check_bridge(r, prod): return r.read_channel(prod['ch']).payload['value'] == prod['v']"
    for channel, value, expected in [("x", 2, "none"), ("x", 1, "scientific_mismatch"),
                                     ("broken", 1, "execution_error")]:
        event, _ = sandbox.execute(check, "check_bridge", replica, {"ch": channel, "v": value})
        assert event.error_kind == expected and event.cost == 0.25
        assert sandbox.ledger.get(event.receipt_id) == event
    assert replica.calls == [("a", "b"), "x", "x", "broken"]
    assert len(sandbox.ledger) == 4


def test_live_execution_restricts_replica_and_bounds_work_even_on_a_single_line():
    replica = Replica()
    sandbox = SafeCodeSandbox(max_operations=500)
    event, _ = sandbox.execute("def run_probe(r, h): return {'private': r.calls}", "run_probe", replica, {})
    assert event.error_kind == "execution_error"
    loop = "def run_probe(r, h):\n    r.read_channel('x')\n    while True: pass"
    event, result = sandbox.execute(loop, "run_probe", replica, {})
    assert event.error_kind == "timeout" and event.cost == 0.25 and result is None
    assert sandbox.ledger.get(event.sha256) == event
    ok, result = sandbox.execute("def run_probe(r, h): return r.step_batch(['a'])", "run_probe", replica, {})
    assert ok.passed and isinstance(result, ProbeResult) and result.payload == {"unlocked": 1}


def test_malformed_measurements_cannot_be_reported_as_scientific_mismatches():
    sandbox = SafeCodeSandbox()
    probe = """
def check_bridge(replica, prod):
    try:
        replica.read_channel(None)
    except ValueError:
        return False
"""
    event, _ = sandbox.execute(probe, "check_bridge", Replica(), {})
    assert event.error_kind == "execution_error" and not event.passed
    event, _ = sandbox.execute("def check_bridge(r, p): return 0", "check_bridge", Replica(), {})
    assert event.error_kind == "schema_error" and not event.passed
    assert len(sandbox.ledger) == 2


def test_least_fixed_point_breaks_self_certification_even_with_inquiry_and_causal_links():
    graph = UnifiedEventGraph()
    h = add(graph, "H", {"gamma"}, set())
    gamma = add(graph, "gamma", {"H"}, kind=ClaimKind.PREMISE)
    h.status = gamma.status = EvidenceStatus.SUPPORTED_IN_SCOPE
    graph.causal.add_link("gamma", "H")
    inquiry = graph.inquiry
    obligation = {"check": "gamma", "context": {"depth": 1}}
    assert inquiry.enqueue(obligation, {"H", "prior"})
    assert inquiry.enqueue({"revise": "H"}, {"gamma"})
    assert inquiry.pop().payload == obligation
    assert not inquiry.enqueue(obligation, ["prior", "H"])
    assert inquiry.enqueue(obligation, {"H", "new_evidence"})
    assert len(inquiry.pending) == 2
    assert not graph.proof.grounded()

    h.justifications.append(frozenset({"root", "observation"}))
    graph.add_axiom("root")
    assert not graph.proof.is_valid("H")
    graph.ledger.append(receipt("observation"))
    proofs = graph.proof.grounded()
    assert len(proofs["H"]) == len(proofs["gamma"]) == 1
    assert next(iter(proofs["gamma"])).assumptions == {"root", "observation", "H", "gamma"}
    h.justifications.pop()
    assert not graph.proof.is_valid("gamma")  # Old labels cannot seed a later evaluation.


@pytest.mark.parametrize("error", ["execution_error", "timeout", "schema_error", "scientific_mismatch"])
def test_negative_receipts_do_not_ground_claims(error):
    graph = UnifiedEventGraph()
    graph.ledger.append(receipt("bad", error))
    add(graph, "claim", {"bad"})
    assert not graph.proof.is_valid("claim")


def test_only_one_and_proof_can_supply_both_permission_and_error_at_every_depth():
    graph = UnifiedEventGraph()
    graph.add_axiom("noisy", HIGH, 0.3)
    graph.add_axiom("weak", LOW, 0.01)
    graph.add_axiom("extra", HIGH, 0.02)
    add(graph, "choice", {"noisy"}, {"weak"})
    add(graph, "parent", {"choice", "extra"}, error=0.01, tolerance=0.1)
    valid = graph.proof.is_valid
    assert valid("choice", {}, HIGH, 0.31)
    assert valid("choice", {}, LOW, 0.01)
    assert not valid("choice", {}, HIGH, 0.1)
    assert valid("parent", {}, LOW, 0.04)
    assert not valid("parent", {}, LOW, 0.035)
    assert not valid("parent", {}, HIGH, 1.0)  # The local tolerance still binds.
    assert not valid("parent", {}, PermissionTier.LOCAL_SOLVER_GUIDANCE)


def test_reverse_order_grounding_combines_all_independent_alternatives():
    graph = UnifiedEventGraph()
    add(graph, "conclusion", {"left", "right"})
    add(graph, "left", {"a"}, {"b"})
    add(graph, "right", {"c"}, {"d"})
    for root in ("a", "b", "c", "d"):
        graph.add_axiom(root)
    graph.add_counterexample(CounterexampleRecord("ce", {}, frozenset({"b", "c"})))
    proofs = graph.proof.grounded()["conclusion"]
    pairs = {p.assumptions.intersection(graph.axioms) for p in proofs}
    assert pairs == {frozenset("ac"), frozenset("ad"), frozenset("bd")}


def test_nogoods_are_scoped_transitive_subsets_and_preserve_nonconflicting_derivations():
    graph = UnifiedEventGraph()
    for root in ("a", "b", "c"):
        graph.add_axiom(root)
    add(graph, "x", {"a"}, {"b"})
    add(graph, "y", {"c"}, claim_id="claim-y")
    add(graph, "z", {"x", "claim-y"})
    scoped = KleeneGuard([GuardClause("bus", "==", "shared")])
    ce = CounterexampleRecord("ce", {"observed": [1]}, frozenset({"a", "claim-y"}), scope_guard=scoped)
    graph.add_counterexample(ce)
    ce.witness["observed"].append(2)
    graph.counterexamples["ce"].witness.clear()
    assert graph.counterexamples["ce"].witness == {"observed": [1]}
    shared = {"bus": "shared"}
    labels = graph.proof.grounded(shared)
    assert len(labels["x"]) == 2
    assert len(labels["z"]) == 1 and "b" in next(iter(labels["z"])).assumptions
    graph.revise_interpretation("ce", frozenset({"x", "y"}), "failure needs both parents")
    assert not graph.proof.is_valid("z", shared)
    assert graph.proof.is_valid("x", shared) and graph.proof.is_valid("y", shared)
    assert graph.proof.is_valid("z", {"bus": "private"}) and graph.proof.is_valid("z", {})
    assert graph.counterexamples["ce"].witness == {"observed": [1]}


def test_context_support_gray_zone_three_versions_and_typed_node_views():
    graph = UnifiedEventGraph()
    graph.add_axiom("root")
    node = add(graph, "feature", {"root"}, kind=ClaimKind.PREDICATE)
    node.guard = KleeneGuard([GuardClause("family", "==", "A")])
    node.support.record_positive({"scale": 2}, "positive")
    node.support.record_negative({"scale": 4}, "negative")
    node.claim.preconditions.append({"field_name": "ready", "op": "==", "value": True})
    option = add(graph, "q", {"feature"}, kind=ClaimKind.OPTION)
    assert graph.nodes_of_kind(ClaimKind.OPTION, ClaimKind.PROBE) == {"q": option}
    assert graph.nodes_of_kind(ClaimKind.PREDICATE) == {"feature": node}
    features = {"family": "A", "scale": 2, "ready": True}
    assert graph.proof.is_valid("q", features)
    for bad in ({"family": None}, {"family": "B"}, {"scale": None}, {"scale": 3}, {"scale": 4},
                {"scale": 0}, {"ready": False}):
        assert not graph.proof.is_valid("q", features | bad)
    graph.add_counterexample(CounterexampleRecord("ce", {}, frozenset({"q"})))
    assert not graph.proof.is_valid("q", features)
    graph.representation_version += 1
    assert graph.observation_protocol_version == graph.evaluation_epoch == 1
    assert not graph.proof.active_nogoods(features) and not graph.proof.is_valid("q", features)
    for n in graph.nodes.values():
        n.scale_map = replace(n.scale_map, representation_version=2)
    assert graph.proof.is_valid("q", features)
    graph.observation_protocol_version += 1
    assert not graph.proof.is_valid("q", features) and graph.representation_version == 2
    for n in graph.nodes.values():
        n.observation_map = replace(n.observation_map, protocol_version=2)
    assert graph.proof.is_valid("q", features)
    with pytest.raises(AttributeError):
        graph.evaluation_epoch = 2


def withdrawal_graph():
    graph = UnifiedEventGraph()
    for name in ("prior", "pres", "new", "other"):
        graph.ledger.append(receipt(name))
    graph.ledger.append(receipt("fail", "scientific_mismatch"))
    graph.ledger.append(receipt("infra", "execution_error"))
    add(graph, "old", {"prior"})
    add(graph, "consumer", {"old"})
    ticket = WithdrawalReceipt("w", "old", "prior", "pres", "fail", "new")
    return graph, ticket


def test_immediate_suspension_and_four_distinct_receipts_to_complete_withdrawal():
    graph, ticket = withdrawal_graph()
    proof = graph.proof
    assert proof.is_valid("consumer", {}, HIGH)
    with pytest.raises(ValueError):
        proof.suspend("old", "infra")
    assert proof.is_valid("consumer", {}, HIGH)
    assert proof.suspend("old", "fail") == EvidenceStatus.SUSPENDED
    assert not proof.is_valid("consumer")
    partial = replace(ticket, rho_new=None, rho_pres=None)
    assert not proof.verify_withdrawal(partial)
    assert proof.apply_withdrawal(partial) == EvidenceStatus.SUSPENDED
    assert not proof.verify_withdrawal(replace(ticket, rho_prior="other"))
    assert proof.verify_withdrawal(ticket)
    assert proof.apply_withdrawal(ticket) == EvidenceStatus.REFUTED_IN_SCOPE
    assert graph.nodes["old"].claim.evidence_status == EvidenceStatus.REFUTED_IN_SCOPE
    assert graph.withdrawals["w"] == ticket
    with pytest.raises(ValueError):
        proof.apply_withdrawal(partial)


@pytest.mark.parametrize("changes", [
    {"rho_prior": "fail"}, {"rho_prior": "infra"}, {"rho_pres": "prior"}, {"rho_pres": None},
    {"rho_pres": "fail"}, {"rho_new": "pres"}, {"rho_new": "prior"}, {"rho_new": "infra"},
    {"rho_fail": "infra"}, {"rho_fail": "other"}, {"rho_fail": "missing"}, {"target_node_id": "unknown"},
])
def test_invalid_withdrawal_cannot_alter_graph(changes):
    graph, ticket = withdrawal_graph()
    bad = replace(ticket, **changes)
    assert not graph.proof.verify_withdrawal(bad)
    with pytest.raises(ValueError):
        graph.proof.apply_withdrawal(bad)
    assert not graph.withdrawals and graph.proof.is_valid("consumer")


def test_three_counterexample_layers_and_suspension_from_verified_failure():
    graph, ticket = withdrawal_graph()
    conflict = CounterexampleRecord("ce", {"receipt_id": "fail"}, frozenset({"old"}))
    with pytest.raises(ValueError):
        graph.add_counterexample(replace(conflict, witness={"receipt_id": "infra"}), suspend_node_id="old")
    assert not graph.counterexamples and graph.proof.is_valid("old")
    graph.add_counterexample(conflict, suspend_node_id="old")
    assert graph.nodes["old"].status == EvidenceStatus.SUSPENDED
    assert graph.proof.active_nogoods({}) == (frozenset({"old"}),)
    with pytest.raises(ValueError):
        graph.withdraw_counterexample("ce", replace(ticket, rho_new=None))
    graph.withdraw_counterexample("ce", ticket)
    assert not graph.proof.active_nogoods({})
    record = graph.counterexamples["ce"]
    assert record.witness == conflict.witness and record.withdrawal_receipt_id == "w" and not record.active
    assert not graph.proof.is_valid("old")


def test_three_modes_compose_amplified_initial_error_and_discrete_postconditions_in_path_order():
    bridges = [
        HorizontalBridge("h", "a", "b", "ch", hop_error=0.05, lipschitz_amp=2, permission_tier=HIGH),
        VerticalLens("v", "b", "c", "cv", hop_error=0.02, lipschitz_amp=0.1, permission_tier=HIGH),
        DiagonalInquiryTemplate("d", "c", "d", "cd", hop_error=0.01, lipschitz_amp=3, permission_tier=LOW),
    ]
    assert [w.kind for w in bridges] == list(WormholeKind)
    hops = [(w.hop_error, w.lipschitz_amp) for w in bridges]
    assert compose_non_transitive_error(0.1, []) == 0.1
    assert compose_non_transitive_error(0.1, hops) == pytest.approx(6 * 0.1 + 3 * 0.05 + 3 * 0.02 + 0.01)
    assert effective_chain_permission(HIGH, bridges, 0.1, 0.83) == LOW
    assert effective_chain_permission(HIGH, bridges, 0.1, 0.81) == PermissionTier.RETRIEVE_CANDIDATE
    assert effective_chain_permission(HIGH, bridges[:1], 0.1, 0.25) == HIGH
    bridges[0].active = False
    assert effective_chain_permission(HIGH, bridges, 0.1, 1.0) == PermissionTier.RETRIEVE_CANDIDATE
    for w in bridges:
        w.postcondition_contract = {"append": w.bridge_id}
    assert compose_postconditions(bridges, initial="x", apply=lambda x, p: x + p["append"]) == "xhvd"
    for invalid in (float("inf"), float("nan"), -0.1):
        with pytest.raises(ValueError):
            compose_non_transitive_error(0.0, [(invalid, 1)])


def test_transfer_requires_source_falsifiable_bridge_claim_guard_and_support():
    graph = UnifiedEventGraph()
    graph.add_axiom("root")
    add(graph, "src", {"root"}, error=0.1)
    # Even explicitly listing the premises must not create an unguarded free transfer.
    target = add(graph, "target", {"src", "B"}, tolerance=0.25)
    w = HorizontalBridge(
        "w", "src", "target", "B", role_mapping={"lab": "production"},
        guard=KleeneGuard([GuardClause("bus", "==", "private")]),
        permission_tier=HIGH, hop_error=0.05, lipschitz_amp=2,
    )
    w.support.record_positive({"size": 2}, "observed")
    graph.add_bridge(w)
    context = {"bus": "private", "size": 2}
    valid = graph.proof.is_valid
    assert not valid("target", context)
    claim = add(graph, "claim_node", {"root"}, kind=ClaimKind.BRIDGE, claim_id="B")
    assert valid("target", context, HIGH)
    assert not valid("target", context, HIGH, 0.24)
    assert not valid("target", {"bus": "shared", "size": 2})
    assert not valid("target", {"size": 2})
    assert not valid("target", {"bus": "private", "size": 3})
    target.claim.tolerance = 0.24
    assert not valid("target", context)
    target.claim.tolerance = 0.25
    w.active = False
    assert not valid("target", context)
    w.active = True
    graph.add_counterexample(CounterexampleRecord("no-transfer", {}, frozenset({"w", "B", "src"})))
    assert not valid("target", context) and valid("src") and valid("B")
    graph.revise_interpretation("no-transfer", frozenset({"unrelated"}), "ruled out")
    assert valid("target", context)
    failure, _ = SafeCodeSandbox(graph.ledger).execute(
        "def check_bridge(r, prod): return r.read_channel('c').payload == prod",
        "check_bridge", Replica(), {"value": 3},
    )
    graph.proof.suspend(w.bridge_claim_id, failure.receipt_id)
    assert claim.status == EvidenceStatus.SUSPENDED
    assert not valid("target", context) and valid("src") and not valid("B")
    target.justifications.append(frozenset({"root"}))
    assert valid("target", context)  # Independent direct evidence survives bridge failure.


def test_explicit_bridge_premises_and_automatic_transfers_compose_in_one_proof():
    graph = UnifiedEventGraph()
    graph.add_axiom("root")
    add(graph, "src", {"root"}, error=0.05)
    add(graph, "B", {"root"}, kind=ClaimKind.BRIDGE)
    add(graph, "middle", {"src", "B", "calibrated"})
    add(graph, "out")
    graph.add_bridge(VerticalLens("v", "src", "middle", "B", hop_error=0.05,
                                  lipschitz_amp=2, permission_tier=HIGH))
    graph.add_bridge(HorizontalBridge("h", "middle", "out", "B", hop_error=0.05,
                                      lipschitz_amp=3, permission_tier=HIGH))
    assert not graph.proof.is_valid("out")
    graph.add_axiom("calibrated", LOW, error_bound=0.01)
    proof, = graph.proof.grounded()["out"]
    assert proof.permission_tier == LOW
    assert proof.error_bound == pytest.approx(((0.05 * 2 + 0.05) + 0.01) * 3 + 0.05)
    assert {"v", "h", "calibrated", "B"} <= proof.assumptions


@pytest.mark.parametrize(("comparable", "enough", "right", "expected"), [
    (False, False, 8, CommutativityStatus.INCOMPARABLE),
    (True, False, 8, CommutativityStatus.UNRESOLVED),
    (True, True, None, CommutativityStatus.UNRESOLVED),
    (True, True, 3, CommutativityStatus.COMMUTES),
    (True, True, 8, CommutativityStatus.VIOLATED),
])
def test_square_states_and_discovery_obligation(comparable, enough, right, expected):
    status, details = evaluate_commuting_square(2, right, 1, comparable, enough)
    assert status == expected
    if status == CommutativityStatus.VIOLATED:
        obligation = details["obligation"]
        assert obligation["kind"] == "discover_cross_layer_predicate"
        assert obligation["path_outputs"] == [2, 8]
        assert obligation["distance"] == 6 and obligation["tolerance"] == 1
        assert UnifiedEventGraph().inquiry.enqueue(obligation, {"path1", "path2"})
    else:
        assert "obligation" not in details


def test_interface_projection_checks_every_consumer_relevant_field():
    old = InterfaceProjection("hash", True, "IN_SUPPORT", HIGH, 0.01, 1)
    assert interface_projection_equivalent(old, replace(old))
    for new in (
        replace(old, behavior_hash="changed"), replace(old, guard_active=False),
        replace(old, support_class="UNKNOWN_GRAY_ZONE"), replace(old, permission_tier=LOW),
        replace(old, error_bound=0.02), replace(old, version=2), None,
    ):
        assert not interface_projection_equivalent(old, new)


def alternative_graph(other_tier):
    graph = UnifiedEventGraph()
    graph.add_axiom("root")
    add(graph, "a", {"root"})
    add(graph, "b", {"root"}, tier=other_tier)
    add(graph, "u", {"a"}, {"b"})
    add(graph, "prune", {"u"})
    add(graph, "trial", {"u"}, tier=LOW)
    add(graph, "downstream", {"prune"})
    graph.causal.add_link("a", "failure")
    graph.causal.add_link("sensor", "failure")
    graph.ledger.append(receipt("mismatch", "scientific_mismatch"))
    return graph


def test_blanket_propagates_permission_loss_to_strict_consumers_and_keeps_causal_boundary_separate():
    graph = alternative_graph(LOW)
    blanket = RevisionBlanket2D(graph)
    before = blanket.snapshot()
    assert before["u", "prune"].permission_tier == HIGH
    graph.proof.suspend("a", "mismatch")
    assert graph.proof.is_valid("u", {}, LOW) and not graph.proof.is_valid("u", {}, HIGH)
    assert blanket.snapshot()["u", "prune"].permission_tier == LOW
    sets = blanket.compute({"a"}, before)
    assert sets.edit == {"a"} and sets.edit <= sets.verify <= sets.inspect
    assert sets.verify == {"a", "u", "prune", "downstream"}
    assert {"b", "trial"} <= sets.inspect
    assert sets.causal == {"a", "failure", "sensor"}
    assert not {"sensor", "failure"} & sets.inspect


def test_equivalent_alternative_stops_propagation_and_non_behavioral_credit_is_ignored():
    graph = alternative_graph(HIGH)
    blanket = RevisionBlanket2D(graph)
    before = blanket.snapshot()
    graph.nodes["a"].credit["score"] = 1.0
    assert blanket.compute({"a"}, before).verify == {"a"}
    graph.proof.suspend("a", "mismatch")
    assert blanket.compute({"a"}, before).verify == {"a", "u"}
    graph.nodes["u"].claim.artifact_code = "def solve(f, p, r): return []"
    assert blanket.compute({"a"}, before).verify == {"a", "u", "prune", "trial"}


def test_same_strength_substitution_propagates_if_it_completes_a_downstream_nogood():
    graph = alternative_graph(HIGH)
    graph.add_axiom("aux")
    graph.nodes["downstream"].justifications = [frozenset({"prune", "aux"})]
    graph.add_counterexample(CounterexampleRecord("ce", {}, frozenset({"b", "aux"})))
    blanket = RevisionBlanket2D(graph)
    before = blanket.snapshot()
    assert graph.proof.is_valid("downstream")
    graph.proof.suspend("a", "mismatch")
    assert not graph.proof.is_valid("downstream")
    assert blanket.compute({"a"}, before).verify == {"a", "u", "prune", "downstream"}


def test_bayesian_explaining_away_reranks_without_eliminating_a_possible_spouse():
    model = BayesianDiagnosisEngine({"A": 0.1, "B": 0.1})
    assert model.posterior()["B"] == pytest.approx(10 / 19)
    assert model.posterior({"A": True}) == {"A": 1, "B": 0.1}
    assert model.posterior({"A": False})["B"] == pytest.approx(1.0)
    assert model.posterior(failed=False) == {"A": 0, "B": 0}
    with pytest.raises(ValueError):
        model.posterior({"A": False, "B": False})


def test_fault_evidence_is_distinct_from_effect_and_minimum_joint_repair():
    model = BayesianDiagnosisEngine({"A": 0.2, "B": 0.1, "C": 0.1})
    measured = {"A": True, "B": True, "C": False}
    single = model.diagnose(measured, lambda repaired: "A" in repaired)
    assert single.faults == {"A", "B"}
    assert single.minimal_repair == {"A"}
    assert single.deltas == {frozenset(): 0.0, frozenset({"A"}): 1.0}
    joint = model.diagnose(measured, lambda repaired: {"A", "B"} <= repaired)
    assert joint.faults == joint.minimal_repair == {"A", "B"}
    assert joint.deltas[frozenset({"A"})] == joint.deltas[frozenset({"B"})] == 0
    assert joint.deltas[joint.minimal_repair] == 1
    partial = model.diagnose(measured, lambda repaired: 0.2 + len(repaired) * 0.4)
    assert partial.deltas[frozenset({"A"})] == pytest.approx(0.4)
    assert partial.deltas[partial.minimal_repair] == pytest.approx(0.8)


def test_unsuccessful_local_repair_expands_only_the_causal_model():
    graph = UnifiedEventGraph()
    graph.causal.add_link("A", "F")
    graph.causal.add_link("B", "F")
    assert graph.causal.parents("F") == {"A", "B"}
    assert graph.causal.children("A") == {"F"} and graph.causal.spouses("A") == {"B"}
    model = BayesianDiagnosisEngine({"A": 0.1, "B": 0.1})
    diagnosis = model.diagnose({"A": True, "B": True}, lambda repaired: False,
                               causal=graph.causal, symptom="F")
    assert diagnosis.minimal_repair is None
    assert diagnosis.latent_cause in graph.latent_causes
    assert graph.causal.spouses("A") == {"B", diagnosis.latent_cause}
    assert not graph.proof.grounded() and not graph.inquiry.pending
