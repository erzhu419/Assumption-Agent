"""Fault injection against the host, including failures the actor never reports."""

from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from itertools import combinations
from random import Random

import pytest

from hegel_o2o import (
    ActionVerb as V, EpistemicNode as Node, EvidenceKind, LiftCandidate, NodeStatus as Status,
    ProbeQuery, TariffTable, TaskDelivery, WireAction, format_wire_action, parse_wire_actions,
)
from hegel_o2o.kernel import BudgetExceeded, DomainVerifiers, HegelKernel, token_count
from hegel_o2o.schema_lift import d3_schema_fixture


def accept(*_):
    return True


def graph():
    return (
        Node("a"), Node("b"), Node("c"),
        Node("x", support_clauses=(("a", "b"), ("c",))),
        Node("y", support_clauses=(("x",),)),
        Node("only", support_clauses=(("a",),)),
        Node("i", support_clauses=(("j",),)),
        Node("j", support_clauses=(("i",),)),
    )


def test_missing_index_edge_does_not_hide_proof_dependency():
    kernel = HegelKernel(graph(), edges={("a", "only")})
    kernel.set_edges(set())
    assert kernel.deploy("only", TaskDelivery("invoice", 1), accept)
    assert kernel.deploy("y", TaskDelivery("other", 2), accept)
    assert kernel.refute("a", {"measured": 17}, accept)
    assert kernel.nodes["only"].status == Status.SUSPECT
    assert kernel.nodes["a"].status == Status.REFUTED
    assert kernel.deployed == {"other": 2}
    assert not kernel.deploy("only", TaskDelivery("invoice", 2), accept)
    assert kernel.active_supports["x"] == (("c",),)
    assert kernel.grounded == {"b", "c", "x", "y"}
    assert kernel.full_rebuild_verify()


def test_simultaneous_roots_and_independent_proofs():
    for size in range(4):
        for keys in combinations("abc", size):
            kernel = HegelKernel(graph())
            assert kernel.refute_many(dict.fromkeys(keys, 7), accept) == set(keys)
            supported = "c" not in keys or not set(keys) & {"a", "b"}
            for dependent in ("x", "y"):
                assert (dependent in kernel.grounded) == supported
            assert not kernel.grounded.intersection({"i", "j"})
            assert kernel.full_rebuild_verify()


def test_cycle_cannot_keep_itself_alive_after_root_is_lost():
    kernel = HegelKernel([Node("a"), Node("x", support_clauses=(("a",), ("y",))),
                          Node("y", support_clauses=(("x",),))])
    assert len(kernel.grounded) == 3
    kernel.revoke("a")
    assert not kernel.grounded
    assert kernel.full_rebuild_verify()


def test_suspension_withdraws_delivery_at_zero_budget_and_survives_rollback():
    kernel = HegelKernel(graph(), budget=F(1, 20))
    assert kernel.deploy("only", TaskDelivery("invoice", 1), accept)
    assert kernel.remaining_budget == 0
    kernel.begin_transaction()
    kernel.suspend("a", (7, F(1, 3)))
    entry, withdrawal = kernel.journal.entries[-2:]
    assert entry.kind == "suspension" and entry.verified
    assert entry.binding == kernel.nodes["a"].binding and entry.payload == (7, F(1, 3))
    assert entry.evidence_kind is EvidenceKind.UNKNOWN
    assert entry.cost_key is None and entry.cost_amount == 0 and kernel.remaining_budget == 0
    assert withdrawal.kind == "withdraw" and not kernel.deployed
    assert kernel.full_rebuild_verify()
    kernel._negative.clear()
    assert not kernel.full_rebuild_verify()
    kernel.rollback_transaction()
    assert kernel.nodes["a"].status is kernel.nodes["only"].status is Status.SUSPECT
    assert kernel.grounded == {"b", "c", "x", "y"}
    assert kernel.active_supports["x"] == (("c",),)
    assert not kernel.deployed and kernel.full_rebuild_verify()


def test_repair_renews_only_suspended_dependents_without_stronger_negative_evidence():
    registry = DomainVerifiers("test", (), accept, accept, accept, accept, accept, accept)
    kernel = HegelKernel([
        Node("root"), Node("unrelated"),
        Node("temp", support_clauses=(("root",),)),
        Node("client", support_clauses=(("temp",),)),
        Node("expired", support_clauses=(("root",),)),
        Node("wrong", support_clauses=(("root",),)),
    ], domain="test", registry=registry)
    for name in ("temp", "expired", "wrong", "unrelated"):
        kernel.suspend(name)
    kernel.revoke("expired")
    kernel.suspend("expired")
    assert kernel.refute("wrong", "witness", accept)
    kernel.revoke("wrong")
    kernel.suspend("wrong")
    assert kernel.refute("root", "witness", accept)
    negative = kernel.full_rebuild().history.negative
    assert negative["temp", 1] == "suspension"
    assert negative["expired", 1] == "revocation"
    assert negative["wrong", 1] == "refutation"
    assert kernel.full_rebuild_verify()

    candidate = LiftCandidate("patch", "fixed")
    assert not kernel.lift("root", candidate, lambda *_: False)
    assert kernel.nodes["temp"].version == 1 and not kernel.grounded
    assert kernel.lift("root", candidate)
    assert kernel.grounded == {"root", "temp", "client"}
    assert all(kernel.nodes[name].version == 2 for name in kernel.grounded)
    assert kernel.proof_bindings["temp"] == {"root": 2}
    assert kernel.proof_bindings["client"] == {"temp": 2}
    for name in ("unrelated", "expired", "wrong"):
        assert kernel.nodes[name].version == 1
    assert kernel.nodes["wrong"].status is Status.REFUTED
    assert kernel.full_rebuild().history.negative == negative
    assert kernel.full_rebuild_verify()


def test_deleted_edges_and_new_namespace_membership_are_both_inspected():
    kernel = HegelKernel([Node("a"), Node("x", namespace_tags=("dispatch",)),
                          Node("y", namespace_tags=("dispatch",)), Node("z")],
                         edges={("a", "x")})
    kernel.set_edges({("y", "z")})
    assert kernel.last_impact == {"a", "x", "y", "z", "dispatch"}
    assert len(kernel.grounded) == 4
    assert kernel.full_rebuild_verify()


def test_changed_default_route_and_missing_guard_require_explicit_recertification():
    kernel = HegelKernel([Node("default"), Node("client", scope_guard_id="default"),
                          Node("dangling", scope_guard_id="absent")])
    assert kernel.grounded == {"default", "client"}
    assert kernel.certify(Node("default", version=2, artifact="next"), accept)
    assert kernel.grounded == {"default"}
    assert kernel.nodes["client"].status == Status.SUSPECT
    assert kernel.certify(Node("client", version=2, scope_guard_id="default"), accept)
    assert "client" in kernel.grounded
    assert kernel.full_rebuild_verify()


def test_actor_omission_failed_witness_and_audit_only_preview():
    kernel = HegelKernel([Node("a"), Node("b", support_clauses=(("a",),))])
    a, b = (kernel.lookup(name).split()[0] for name in "ab")
    refute = WireAction(V.REFUTE, a, {"witness": 9})
    assert not kernel.execute(refute)
    assert not kernel.execute(refute, verify_refutation=lambda *_: False)
    assert not kernel.execute(refute, verify_refutation=lambda *_: EvidenceKind.UNKNOWN)
    assert not any(e.verified for e in kernel.journal.entries)
    before = kernel.journal.entries
    assert kernel.execute(WireAction(V.INVALIDATE_BLANKET, a)) == (a, b)
    assert kernel.journal.entries == before
    assert kernel.grounded == {"a", "b"}
    assert kernel.execute(refute, verify_refutation=accept)
    assert not kernel.grounded
    assert kernel.nodes["b"].status == Status.SUSPECT
    assert kernel.full_rebuild_verify()


def test_assumption_and_timeout_are_never_trusted_roots():
    kernel = HegelKernel([Node("timed", evidence_kind=EvidenceKind.TIMEOUT)])
    kernel.assume("maybe", "a proposition")
    assert not kernel.grounded
    assert kernel.nodes["maybe"].status == Status.PROVISIONAL
    assert not kernel.certify(Node("maybe", version=2), lambda _: False)
    assert not kernel.grounded
    assert kernel.certify(Node("maybe", version=2), accept)
    assert kernel.grounded == {"maybe"}
    assert kernel.full_rebuild_verify()


def test_transaction_restores_graph_and_keeps_all_negative_facts_and_costs():
    kernel = HegelKernel(graph(), budget=3)
    kernel.deploy("y", TaskDelivery("old", 42), accept)
    kernel.deploy("only", TaskDelivery("unsafe", 33), accept)
    original = kernel.edges
    kernel.begin_transaction()
    kernel.set_edges({("b", "new")})
    kernel.probe(ProbeQuery("meter"), lambda _: {"v": [3]})
    kernel.assume("new", "temporary")
    kernel.refute("a", 7, accept)
    kernel.revoke("b", "expired")
    kernel.certify(Node("c", version=2), accept)
    kernel.deploy("c", TaskDelivery("new", 1), accept)
    assert "y" not in kernel.grounded
    history = kernel.journal.entries
    remaining = kernel.remaining_budget
    kernel.rollback_transaction()
    assert kernel.journal.entries[:len(history)] == history
    assert any(e.kind == "observation" and e.outcome == {"v": (3,)} for e in history)
    assert kernel.edges == original and "new" not in kernel.nodes
    assert kernel.nodes["c"].version == 1
    assert kernel.nodes["a"].status == Status.REFUTED
    assert kernel.nodes["b"].status == Status.SUSPECT
    assert kernel.grounded == {"c", "x", "y"}
    assert kernel.deployed == {"old": 42}
    assert kernel.remaining_budget == remaining == 3 - 5 * F(1, 20) - F(1, 10)
    assert kernel.full_rebuild_verify()
    with pytest.raises(ValueError):
        kernel.certify(Node("c", version=2), accept)


def test_failed_commit_catches_an_independently_corrupted_state():
    kernel = HegelKernel(graph())
    kernel.begin_transaction()
    kernel._active.add("i")
    assert "i" not in kernel.full_rebuild().grounded
    with pytest.raises(RuntimeError, match="disagrees"):
        kernel.commit_transaction()
    assert kernel.full_rebuild_verify()
    kernel.begin_transaction()
    kernel.revoke("a")
    kernel.commit_transaction()
    assert kernel.full_rebuild_verify() and "a" not in kernel.grounded
    with pytest.raises(RuntimeError):
        kernel.rollback_transaction()


def test_off_frontier_misses_are_paid_and_public_handles_hide_private_data():
    kernel = HegelKernel([Node(f"culprit{i:02d}", claim="R2 " * 100, artifact={"prevalence": 42})
                          for i in range(28)], budget=F(6, 100))
    page = kernel.frontier()
    assert len(page.records) == 6 and page.tokens <= 384
    assert token_count(page.summary) <= 96
    assert all(token_count(r) <= 48 for r in page.records)
    assert all(s not in str(page) for s in ("culprit", "R2", "prevalence"))
    next_handle = page.summary.split("next=")[1].split()[0]
    next_id = kernel._handles[next_handle]
    with pytest.raises(PermissionError):
        kernel.lookup(next_id)
    with pytest.raises(PermissionError):
        kernel.execute(WireAction(V.REFUTE, next_handle, {}), verify_refutation=accept)
    assert kernel.execute(WireAction(V.ROUTE_TREE, page.records[-1].split()[0])) == page
    assert not kernel.journal.spent
    second = kernel.execute(WireAction(V.ROUTE_TREE, next_handle))
    assert kernel.lookup(next_id) in second.records
    assert kernel.journal.cost_counts == {"tree_miss": F(6)}
    assert kernel.remaining_budget == 0
    with pytest.raises(BudgetExceeded):
        kernel.execute(WireAction(V.ROUTE_TREE, second.summary.split("next=")[1].split()[0]))
    assert kernel.full_rebuild_verify()


def test_immutable_records_tariffs_and_wire_grammar():
    args = {"numbers": [2, 5]}
    query = ProbeQuery("test", args)
    args["numbers"].clear()
    assert query.arguments["numbers"] == (2, 5)
    with pytest.raises(TypeError):
        query.arguments["numbers"][0] = 4
    with pytest.raises(FrozenInstanceError):
        query.name = "changed"
    rates = TariffTable(overrides={"D1.probe.test": F(5, 9), "D1.probe": F(2, 9)})
    assert rates.digest() == replace(rates, overrides=dict(reversed(list(rates.overrides.items())))).digest()
    assert rates.digest() != replace(rates, probe=3).digest()
    assert rates.price("probe.test", "D1") == F(5, 9)
    assert rates.price("probe.other", "D1") == F(2, 9)
    actions = (
        WireAction(V.ROUTE_TREE, "n0"), WireAction(V.ASSUME, "x", "text </assume>"),
        WireAction(V.PROBE, payload=query), WireAction(V.REFUTE, "n0", {"case": 4}),
        WireAction(V.INVALIDATE_BLANKET, "n0"),
        WireAction(V.AUFHEBUNG_LIFT, "n0", LiftCandidate("schema_lift", d3_schema_fixture().ast)),
        WireAction(V.AUFHEBUNG_LIFT, "n0", LiftCandidate("specialize", {"scope": 1})),
        WireAction(V.COMMIT, "n0", TaskDelivery("job", [2, 3])), WireAction(V.ABSTAIN),
    )
    text = "\n".join(map(format_wire_action, actions))
    assert parse_wire_actions(text) == actions
    assert "\n".join(map(format_wire_action, parse_wire_actions(text))) == text


@pytest.mark.parametrize("text", [
    "", "<commit>{}</commit>", "<abstain>{}</assume>", "<abstain>{}</abstain> trailing",
    '<abstain>{"extra":1}</abstain>', '<probe>{"query":{"name":"x","name":"y"}}</probe>',
    '<refute>{"target_id":"z","witness":{"x":NaN}}</refute>',
    '<probe>{"query":{"name":1}}</probe>', '<ask>{}</ask>',
    '<aufhebung_lift>{"target_id":"n1","mode":"patch","artifact":null}</aufhebung_lift>',
    '<aufhebung_lift>{"target_id":"n1","mode":"schema_lift","artifact":{"op":"run"}}</aufhebung_lift>',
])
def test_noncanonical_or_malformed_actions_fail_closed(text):
    with pytest.raises(ValueError):
        parse_wire_actions(text)


def test_wire_execution_patch_and_deployment():
    kernel = HegelKernel([Node("a"), Node("b", support_clauses=(("a",),))])
    assert kernel.execute(WireAction(V.PROBE, payload=ProbeQuery("q")), run_probe=lambda _: 4) == 4
    handle = kernel.lookup("a").split()[0]
    candidate = WireAction(V.AUFHEBUNG_LIFT, handle, LiftCandidate("patch", {"v": 2}))
    assert not kernel.execute(candidate)
    assert kernel.execute(candidate, verify_lift=accept)
    assert kernel.nodes["a"].version == 2 and "b" not in kernel.grounded
    assert kernel.execute(WireAction(V.COMMIT, handle, TaskDelivery("id", 3)), verify_delivery=accept)
    with pytest.raises(RuntimeError, match="sealed"):
        kernel.execute(WireAction(V.ABSTAIN))
    assert kernel.deployed == {"id": 3}
    assert kernel.full_rebuild_verify()


def test_random_cyclic_hypergraphs_rebuild_after_each_fault():
    rng = Random(18)
    keys = [str(i) for i in range(14)]
    for _ in range(20):
        nodes = [Node(k) for k in keys[:4]]
        for key in keys[4:]:
            clauses = tuple(tuple(rng.sample(keys, rng.randint(1, 3))) for _ in range(3))
            nodes.append(Node(key, support_clauses=clauses))
        kernel = HegelKernel(nodes)
        for key in rng.sample(keys, 6):
            kernel.refute(key, (4, 3), accept)
            assert kernel.full_rebuild_verify()


def test_audit_uses_recently_removed_edges_even_after_refutation():
    kernel = HegelKernel([Node("root"), Node("independent")], edges={("root", "independent")})
    kernel.set_edges(set())
    assert kernel.refute("root", 0, lambda *_: EvidenceKind.DISPROVED)
    assert set(kernel.invalidate_blanket("root")) == {"root", "independent"}
    assert kernel.grounded == {"independent"}
    assert kernel.full_rebuild_verify()


def test_malformed_proofs_and_unrecordable_witnesses_are_rejected_before_trust():
    with pytest.raises(TypeError):
        Node("malformed", support_clauses=("ab",))
    kernel = HegelKernel([Node("x")])

    def should_never_run(*_):
        pytest.fail("A witness must be recordable before verification")

    with pytest.raises(TypeError):
        kernel.refute("x", object(), should_never_run)
    assert kernel.grounded == {"x"} and not kernel.journal.entries


def test_version_archive_and_non_resurrection_after_tentative_repair():
    kernel = HegelKernel([Node("x", artifact="original")])
    kernel.begin_transaction()
    kernel.refute("x", 5, accept)
    kernel.certify(Node("x", version=2, artifact="replacement"), accept)
    assert kernel.grounded == {"x"}
    kernel.rollback_transaction()
    assert not kernel.grounded
    assert kernel.nodes["x"].status == Status.REFUTED
    assert kernel.archive["x", 1].artifact == "original"
    assert kernel.archive["x", 2].artifact == "replacement"
    assert kernel.full_rebuild_verify()


def test_exact_measurements_round_trip_without_binary_floats():
    action = WireAction(V.PROBE, payload=ProbeQuery("intervene", {"lag": F(-1, 3)}))
    answer = WireAction(V.COMMIT, "n0", TaskDelivery("forecast", F(2, 3)))
    assert parse_wire_actions(format_wire_action(action) + format_wire_action(answer)) == (action, answer)
    with pytest.raises(ValueError):
        parse_wire_actions('<probe>{"query":{"name":"q","arguments":{"$fraction":[1,0]}}}</probe>')


@pytest.mark.parametrize("fault", ["live", "definition", "evidence", "delivery", "version", "archive"])
def test_rebuild_compares_whole_certificates_and_deployment_provenance(fault):
    kernel = HegelKernel([Node("a", artifact={"a": 1}), Node("b")])
    kernel.deploy("a", TaskDelivery("answer", 3), accept)
    kernel.begin_transaction()
    kernel.assume("temporary", "pending")
    a = kernel.nodes["a"]
    forged = replace(a, version=7, artifact={"b": 2})
    if fault == "live":
        kernel._nodes["a"] = forged
    elif fault == "definition":
        kernel._definitions["a"] = kernel._nodes["a"] = forged
    elif fault == "evidence":
        kernel._nodes["a"] = replace(a, evidence_kind=EvidenceKind.BOUNDED_PASS)
    elif fault == "delivery":
        kernel._deliveries["answer"] = ("b", 1, 3)
    elif fault == "archive":
        kernel._archive["a", 1] = forged
    else:
        kernel._versions["a"] = 7
    assert not kernel.full_rebuild_verify()
    with pytest.raises(RuntimeError, match="disagrees"):
        kernel.commit_transaction()
    assert kernel._transaction is None and "temporary" not in kernel.nodes
    assert kernel.full_rebuild_verify() and kernel.nodes["a"].binding == a.binding


def test_rollback_reconstructs_cleared_negatives_costs_and_withdrawals():
    kernel = HegelKernel(graph(), budget=1)
    kernel.deploy("only", TaskDelivery("invoice", 9), accept)
    kernel.begin_transaction()
    kernel.refute("a", "counterexample", accept)
    kernel._negative.clear()
    assert not kernel.full_rebuild_verify()
    kernel.journal._counts.clear()
    kernel.journal._spent = F()
    kernel.rollback_transaction()
    assert "only" not in kernel.grounded and "a" not in kernel.grounded
    assert kernel.nodes["a"].status is Status.REFUTED and not kernel.deployed
    assert kernel.journal.cost_counts == {"verify": 2}
    assert kernel.remaining_budget == F(9, 10)
    assert kernel.journal.total_spend == kernel.journal.reconstructed_tariff_spend(kernel.tariffs)
    assert kernel.full_rebuild_verify()


def test_rebuild_rejects_rebinding_an_old_proof_to_a_new_premise():
    kernel = HegelKernel(graph())
    kernel.certify(Node("a", version=2), accept)
    assert "only" not in kernel.grounded
    kernel.begin_transaction()
    kernel._bindings["only"] = {"a": 2}
    kernel._refresh({"only"}, kernel.edges)
    assert "only" in kernel.grounded and "only" not in kernel.full_rebuild().grounded
    with pytest.raises(RuntimeError, match="disagrees"):
        kernel.commit_transaction()
    assert kernel.proof_bindings["only"] == {"a": 1}
    assert kernel.full_rebuild_verify()


@pytest.mark.parametrize("raise_error", [False, True])
def test_missing_proof_or_exception_during_commit_always_rolls_back(monkeypatch, raise_error):
    kernel = HegelKernel(graph())
    kernel.begin_transaction()
    kernel.assume("draft", "pending")
    del kernel._bindings["only"]
    assert not kernel.full_rebuild_verify()
    if raise_error:
        monkeypatch.setattr(kernel, "full_rebuild_verify", lambda: kernel._bindings["only"])
    with pytest.raises(KeyError if raise_error else RuntimeError):
        kernel.commit_transaction()
    assert kernel._transaction is None and "draft" not in kernel.nodes
    assert HegelKernel.full_rebuild_verify(kernel)


def test_late_evidence_is_bound_to_the_evaluated_version():
    kernel = HegelKernel([Node("root", artifact="old")])
    evaluated = kernel.nodes["root"]
    kernel.charge("verify", "root")
    assert kernel.certify(Node("root", version=2, artifact="fixed"), accept)
    kernel.record_verified_contradiction(evaluated, 42)
    entry = kernel.journal.entries[-1]
    assert entry.binding == evaluated.binding and entry.evidence_kind is EvidenceKind.DISPROVED
    assert "root" in kernel.grounded and kernel.full_rebuild_verify()


def test_rebuilt_spine_never_reveals_an_unpaid_record():
    nodes = [Node(str(i), parent_id="assumption:p" if i == 0 else None) for i in range(7)]
    kernel = HegelKernel(nodes, budget=0)
    handles = {r.split()[0] for r in kernel.frontier().records}
    kernel.execute(WireAction(V.ASSUME, "p", "missing parent"))
    kernel.rebuild_index()
    for handle in handles:
        page = kernel.execute(WireAction(V.ROUTE_TREE, handle))
        assert {r.split()[0] for r in page.records} == handles
    assert kernel.frontier() == page and not kernel.journal.total_spend
    with pytest.raises(BudgetExceeded):
        kernel.execute(WireAction(V.ROUTE_TREE, page.summary.split("next=")[1].split()[0]))
    assert kernel.frontier() == page


def test_numeric_bounds_and_byte_bpe_frontier_budget():
    with pytest.raises(ValueError):
        Node("overflow", version=10**400)
    nodes = [Node(str(i), version=999999, parent_id=str(i-1) if i else None,
                  status=Status.PROVISIONAL) for i in range(7)]
    kernel = HegelKernel(nodes, budget=F(10**400, 3))
    page = kernel.frontier()
    assert len(str(page).encode()) <= 384 and len(page.summary.encode()) <= 96
    assert all(len(r.encode()) <= 48 for r in page.records)
    assert token_count("12345?! \n") >= 9
    assert token_count("123 " * 200) >= 600
    # Exercise the real optional tokenizer offline with a worst-case byte
    # vocabulary and no merges. The byte bound above always runs.
    from importlib.util import find_spec
    if find_spec("transformers") and find_spec("tokenizers"):
        from tokenizers.pre_tokenizers import ByteLevel
        from transformers import Qwen2Tokenizer

        vocab = {symbol: i for i, symbol in enumerate(ByteLevel.alphabet())}
        tokenizer = Qwen2Tokenizer(vocab=vocab, merges=[])
        checked = HegelKernel(nodes, tokenizer=tokenizer).frontier()
        actual = tokenizer.encode(str(checked), add_special_tokens=False)
        assert len(actual) <= checked.tokens <= 384


@pytest.mark.parametrize("fault", ("archive", "definition", "delivery"))
def test_rebuild_checks_exact_payload_types_even_if_values_compare_equal(fault):
    kernel = HegelKernel([Node("a", artifact=1)])
    kernel.deploy("a", TaskDelivery("answer", 1), accept)
    kernel.begin_transaction()
    forged = replace(kernel.nodes["a"], artifact=True)
    assert forged.artifact_digest != kernel.nodes["a"].artifact_digest
    if fault == "archive":
        kernel._archive["a", 1] = forged
    elif fault == "definition":
        kernel._definitions["a"] = forged
    else:
        kernel._deliveries["answer"] = ("a", 1, True)
    assert not kernel.full_rebuild_verify()
    kernel.rollback_transaction()
    assert kernel.full_rebuild_verify()
    assert type(kernel.deployed["answer"]) is int


def test_tentative_bad_pin_does_not_poison_future_replay():
    kernel = HegelKernel([Node("root")])
    kernel.begin_transaction()
    kernel._definitions["root"] = replace(kernel.nodes["root"], version=7)
    kernel.certify(Node("tentative", support_clauses=(("root",),)), accept)
    with pytest.raises(RuntimeError, match="disagrees"):
        kernel.commit_transaction()
    assert set(kernel.nodes) == {"root"} and kernel._transaction is None
    assert kernel.nodes["root"].version == 1 and kernel.full_rebuild_verify()
    assert kernel.journal.total_spend == kernel.tariffs.verify


def test_rollback_survives_verifier_exception_without_calling_it_again(monkeypatch):
    kernel = HegelKernel(graph())
    kernel.begin_transaction()
    kernel.assume("draft", "temporary")
    kernel.refute("a", 1, accept)
    kernel._negative.clear()

    def broken_rebuild():
        raise KeyError("injected verifier failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(kernel, "full_rebuild", broken_rebuild)
        with pytest.raises(KeyError, match="injected"):
            kernel.commit_transaction()
    assert kernel._transaction is None and "draft" not in kernel.nodes
    assert not kernel.grounded.intersection(("a", "only")) and kernel.full_rebuild_verify()


def test_terminal_vector_sealed_before_any_callback_even_on_verifier_failure():
    from hegel_o2o import CommitVector, EpisodeState

    kernel = HegelKernel([Node("a"), Node("b")])
    entries = tuple((kernel.lookup(k).split()[0], TaskDelivery(k, 1)) for k in "ab")
    action = WireAction(V.COMMIT, payload=CommitVector(entries))

    def check(node, delivery):
        assert kernel.state is EpisodeState.SEALED_COMMITTED
        assert kernel.terminal_decisions == entries
        assert not kernel.deployed and kernel.journal.total_spend == 2 * kernel.tariffs.verify
        with pytest.raises(RuntimeError, match="sealed"):
            kernel.execute(WireAction(V.ABSTAIN))
        if node.node_id == "b":
            raise RuntimeError("interrupted delivery")
        return True

    with pytest.raises(RuntimeError, match="interrupted"):
        kernel.execute(action, verify_delivery=check)
    assert not kernel.deployed and kernel.full_rebuild_verify()
    with pytest.raises(RuntimeError, match="sealed"):
        kernel.execute(action, verify_delivery=accept)
