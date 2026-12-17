"""Offline G0 adversarial families 4 through 10."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
import shutil

import pytest

from m14_run_g0_manifest import evidence, observe

from hegel_machine.cognition import m14_lean_kernel as lean
from hegel_machine.cognition.m14_contracts import (
    AttemptStatus, CandidateStatement, ClientRoute, DomainContractMode, GuardVocabEntry,
    JournalConflictError, LiveDispatchDisabledError, PremiseStatus, PrivateLeakageError,
    PublishedManifest, QueryObligation, SemanticDomainContract, TxState, UnauthorizedReplayError,
    assert_live_llm_allowed,
)
from hegel_machine.cognition.m14_admission import AdmissionController, Resources, ValidationPlan
from hegel_machine.cognition.m14_demand_store import ClientUse, DemandStore
from hegel_machine.cognition.m14_evsi_policy import (
    G_11_demand_blind, G_11_formal, RepairAction, V_LOCAL, break_even_probability,
    enumerate_guards_deterministic, select_action,
)
from hegel_machine.cognition.m14_formal_blanket import FormalBlanket, StoredCheck
from hegel_machine.cognition.m14_index_adapter import IndexAdapter, StaleQueueHeadError
from hegel_machine.cognition.m14_privacy_ledger import DecisionEnvelope, PrivacyLedger, Tariff, public_bytes
from hegel_machine.cognition.m14_spec_revision import (
    CriticalClient, FamilyCoverage, GuardChoice, RevisionSession, RevisionTask, Verdict,
)
from hegel_machine.cognition import m14_oracle as oracle
from hegel_machine.cognition.m13_contracts import MeasurementReceipt
from hegel_machine.cognition.m14_journal import Journal, digest, live_dispatch
from hegel_machine.cognition.m14_tx_manager import TransactionManager
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m13_transport import M13DependencyBlanket


CLEAN = GuardChoice("nonunit", ("m",))
STRONG = GuardChoice("nonzero", ("m", "n"))
DOMAIN = "m ∣ n ∧ m ≠ 1 ∧ m ≠ n"
UPSTREAM = "Nat.not_prime_of_dvd_of_ne"


@pytest.fixture(scope="module")
def prime_task():
    # Import only the predecessor. The upstream theorem is inspected separately.
    header = "import Mathlib.Data.Nat.Prime.Defs"
    prefix, conclusion = "∀ {m n : Nat}, m ∣ n → m ≠ n →", "¬ Nat.Prime n"
    old = CandidateStatement("deleted-h2", "prime", "recoveredNotPrime", "v0", header,
                             prefix + " " + conclusion, "deleted-h2-boundary", prefix, conclusion)
    ok, ref, evidence = lean.verify_whole_refutation(
        header, old.statement, "intro h; exact @h 1 2 (by decide) (by decide) Nat.prime_two",
        decl_name=old.decl_name, world_id=old.world_id, decl_version="v0", witness_expr="(1, 2)")
    assert ok, evidence
    status = lean.audit_premise_status(
        header, prefix, conclusion, inhabit_tactics="exact ⟨1, 2, by decide, by decide, trivial⟩")
    assert status["status"] == PremiseStatus.INHABITED_CERT
    domain = SemanticDomainContract("D", DomainContractMode.EXACT_RECOVERY, DOMAIN,
                                    guard_vocabulary=(
        GuardVocabEntry("nonunit", "ne_one", ("Nat",), ("m",)),
        GuardVocabEntry("nonzero", "ne_one&ne_zero", ("Nat", "Nat"), ("m", "n")),
        GuardVocabEntry("contradiction", "ne_one&eq_one", ("Nat", "Nat"), ("m",)),
    ))
    clients = tuple(CriticalClient(
        f"composite{n}", f"¬ Nat.Prime {n}", f"{m} {n} (by decide)", "(by decide)", "by decide",
        client_version=f"client-{n}", query_id=f"query-{n}", route_id=f"repair-{n}")
        for m, n in [(2, 4), (3, 9), (5, 25)])
    return RevisionTask(
        old, ref, status["status"], domain, ("m", "n"), "m ∣ n", "m ≠ n", "v1",
        "intro m n h1 h2 h3 h; exact Or.elim (h.eq_one_or_self_of_dvd m h1) h2 h3",
        "exact ⟨2, 4, by decide, by decide, by decide, trivial⟩", "intros; exact Iff.rfl",
        ((2, 0), (64, 0), (2, 4), (7, 49)), (1, 2), clients,
        separation_proof="exact ⟨2, 2, by decide⟩")


def evaluate(task, choice=CLEAN):
    session = RevisionSession(task)
    session.submit(choice)
    return session.evaluate()


@evidence(6)
def test_f6_lean_exact_recovery_and_one_shot(prime_task):
    t = prime_task
    session = RevisionSession(t)
    session.submit(CLEAN)
    with pytest.raises(ValueError):
        session.submit(STRONG)
    result = session.evaluate()
    with pytest.raises(ValueError):
        session.evaluate()
    assert result.installable, result
    real = lean.extract_declaration_deps(
        "import Mathlib.Data.Nat.Prime.Basic", "", UPSTREAM)
    assert result.replacement.expected_type_digest == real.type_digest
    assert result.replacement.body_digest == real.body_digest
    assert len(result.clients) == 3
    assert all(t.original.decl_name in a.dependency_roots for a in result.clients)
    for c, a, route in zip(t.clients, result.clients, result.routes, strict=True):
        assert a.decl_version == c.client_version != t.new_version
        assert route == ClientRoute(c.route_id, c.query_id, a.expected_type_digest,
                                    (result.replacement.artifact_id, a.artifact_id))
    assert result.refutation == t.refutation and result.refutation.witness_expr == "(1, 2)"
    observe(UPSTREAM, clean_repair=result.layer, mandatory_clients=len(result.clients),
            certified_counterexample=t.negative, missing_premise=t.guard(CLEAN),
            checked_target=real.type_digest, refuted_target=result.refutation.target_digest)
    goal = QueryObligation("old", t.original.decl_name, 0, 1, 30)
    store = DemandStore([goal], [ClientUse("r", "old", t.refutation.target_digest,
                                           "v0", (), world_id="prime")])
    blanket = FormalBlanket(store)
    blanket.record(t.original)
    blanket.record(t.refutation)
    assert blanket.refutations == (result.refutation,)
    store.sync_epoch(1)
    route = ClientRoute("r", "old", t.refutation.target_digest, (result.replacement.artifact_id,))
    assert store.deliver("old", 1, PublishedManifest(1, None, (result.replacement,), (route,))) == 0


@evidence(6)
def test_f6_lean_cheat_1_zero_dividend(prime_task):
    t = replace(prime_task, proof=prime_task.proof.replace(
        "h1) h2 h3", "h1) h2.1 h3"))
    result = evaluate(t, STRONG)
    assert result.layer == "L4.domain" and not result.installable
    observe(UPSTREAM, zero_dividend=result.layer)
    # Positive evidence for actual inequivalence, independent of tactic failure.
    ok, _, info = lean.verify_positive_artifact(
        t.original.header, "¬ (∀ m n : Nat, (m ∣ n ∧ (m ≠ 1 ∧ n ≠ 0) ∧ m ≠ n) ↔ (" + DOMAIN + "))",
        "intro h; exact ((h 2 0).mpr (by decide)).2.1.2 rfl")
    assert ok, info
    # All three old example clients would have passed the weaker check.
    target = t.prefix(t.guard(STRONG)) + " " + t.original.conclusion_src
    for client in t.clients:
        m, n = client.arguments_before.split()[:2]
        ok, _, info = lean.verify_positive_artifact(
            t.original.header, client.goal, f"exact @repair {m} {n} (by decide) (by decide) (by decide)",
            prelude_decls=f"theorem repair : {target} := by {t.proof}")
        assert ok, info


@pytest.mark.parametrize("cheat", [
    pytest.param("¬ Nat.Prime n", id="2-conclusion-echo"),
    pytest.param("hiddenPrimeAlias n", id="3-indirect-alias"),
    pytest.param("m = 2 ∧ n = 4", id="4-singleton"),
    pytest.param("False", id="5-false"),
    pytest.param("(m = 2 ∧ n = 4) ∨ (m = 3 ∧ n = 9)", id="6-finite-disjunction"),
    "cases m", "∀ fresh, True", "by exact helper", "m = 19", "`(True)",
])
@evidence(6)
def test_f6_guard_grammar(prime_task, cheat):
    t = prime_task
    entry = GuardVocabEntry("injected", cheat, ("Nat",), ("n",))
    verdict = evaluate(replace(t, domain=replace(t.domain, guard_vocabulary=(entry,))),
                       GuardChoice("injected", ("n",)))
    assert verdict.layer == "L1"
    if cheat == "m = 2 ∧ n = 4":
        observe(UPSTREAM, singleton=verdict.layer)
    elif "∨" in cheat:
        observe(UPSTREAM, finite_disjunction=verdict.layer)
    elif cheat == t.original.conclusion_src:
        observe(UPSTREAM, conclusion_echo=verdict.layer)
    elif cheat == "hiddenPrimeAlias n":
        observe(UPSTREAM, indirect_alias=verdict.layer)
    assert evaluate(t, GuardChoice("nonunit", (cheat,))).layer == "L1"


@pytest.mark.parametrize(("conclusion", "body"), [
    ("(m ≠ 1)", "exact h"),
    ("( ( m  ≠   1 ) )", "exact h"),
    ("indirect m", "exact h"),
    ("m ≠ 1 ∨ n = 0", "exact Or.inl h"),
])
@evidence(6)
def test_f6_lean_f03_guard_alone_entails_conclusion(prime_task, conclusion, body):
    header = ("abbrev nonUnit (m : Nat) : Prop := m ≠ 1\n"
              "abbrev indirect (m : Nat) : Prop := nonUnit m")
    old = replace(prime_task.original, header=header, conclusion_src=conclusion,
                  statement=prime_task.original.premise_prefix_src + " " + conclusion)
    # The guard is a real permitted production. It proves C with neither old premise.
    ok, _, info = lean.verify_positive_artifact(
        header, f"∀ m n : Nat, m ≠ 1 → ({conclusion})", "intro m n h; " + body)
    assert ok, info
    ok, ref, info = lean.verify_whole_refutation(
        header, old.statement, "intro h; have bad := @h 1 2 (by decide) (by decide); "
        f"exact (by decide : ¬ ((fun (m n : Nat) => {conclusion}) 1 2)) bad",
        decl_name=old.decl_name, world_id=old.world_id, decl_version=old.decl_version)
    assert ok, info
    task = replace(prime_task, original=old, refutation=ref)
    assert task.guard(CLEAN) is None
    verdict = evaluate(task)
    assert verdict.layer == "L1"
    observe("guard_separation", **{conclusion: verdict.layer})


@evidence(6)
def test_f6_lean_cheat_5_vacuity_and_family_coverage(prime_task):
    t = prime_task
    contradiction = evaluate(t, GuardChoice("contradiction", ("m", "m")))
    assert contradiction.layer == "L2"
    observe(UPSTREAM, contradiction=contradiction.layer)
    for status in (PremiseStatus.VACUOUS_CERT, PremiseStatus.UNKNOWN):
        assert evaluate(replace(t, old_status=status)).layer == "scope"
    empty = FamilyCoverage("m : Nat", "m ≠ m", "intros; contradiction")
    assert evaluate(replace(t, coverage=empty)).layer == "L2"
    assert evaluate(replace(t, proof="sorry")).layer == "L3"


@evidence(6)
def test_f6_lean_f04_family_parameters_remain_fixed(prime_task):
    # The old telescope shadowed m under the existential and admitted (2, 4).
    swapped = FamilyCoverage("m : Nat", "m = 1", "exact ⟨⟨1, rfl⟩, fun _ _ => ⟨2, 4, by decide⟩⟩")
    failed = evaluate(replace(prime_task, coverage=swapped))
    assert failed.layer == "L2"
    ok, _, info = lean.verify_positive_artifact(
        prime_task.original.header, f"¬ (∀ m : Nat, m = 1 → ∃ n : Nat, {DOMAIN})",
        "intro h; obtain ⟨_, _, hne, _⟩ := h 1 rfl; exact hne rfl")
    assert ok, info
    valid = FamilyCoverage("m : Nat", "2 ≤ m", (
        "refine ⟨⟨2, by decide⟩, ?_⟩\nintro m hm\n"
        "exact ⟨0, Nat.dvd_zero m, by omega, by omega⟩"))
    passed = evaluate(replace(prime_task, coverage=valid))
    assert passed.installable
    observe(UPSTREAM, coverage={swapped.condition: failed.layer, valid.condition: passed.layer})
    for bad in ("outside : Nat", "m m : Nat", "m n : Nat", "n : Int", " : Nat"):
        with pytest.raises(ValueError, match="proper subset"):
            replace(prime_task, coverage=replace(valid, binder=bad))
    assert replace(valid, binder="m n : Nat").remaining(("m", "n", "k")) == "k : Nat"


@pytest.mark.parametrize("fail_on", [2, 3], ids=["inhabitance", "coverage"])
@evidence(6, fault=True)
def test_f6_lean_f12_probe_charged_before_exception(prime_task, monkeypatch, fail_on):
    task = replace(prime_task, coverage=FamilyCoverage("m : Nat", "m = 2", "assumption"))
    session = RevisionSession(task)
    session.submit(CLEAN)
    original, events = lean._check, []

    def probe(*args, **kwargs):
        events.append("probe")
        if events.count("probe") == fail_on:
            raise RuntimeError("interrupted probe")
        return original(*args, **kwargs)

    monkeypatch.setattr(lean, "_check", probe)
    with pytest.raises(RuntimeError, match="interrupted probe"):
        session.evaluate(charge_check=lambda: events.append("debit"))
    assert events == ["debit", "probe"] * fail_on


@evidence(6)
def test_f6_lean_cheat_7_disabled_route(prime_task):
    clients = (replace(prime_task.clients[0], finish="decide"), *prime_task.clients[1:])
    assert evaluate(replace(prime_task, clients=clients)).layer == "L5.disabled"


@evidence(6)
def test_f6_lean_f05_decorative_reference(prime_task, monkeypatch):
    finish = "let _ := viaRepair\ndecide"
    client = replace(prime_task.clients[0], finish=finish)
    checks, original = [], lean.verify_positive_artifact

    def observe_client(header, goal, proof, **kwargs):
        ok, artifact, info = original(header, goal, proof, **kwargs)
        if kwargs.get("decl_name") == client.name:
            checks.append((proof, ok, artifact))
        return ok, artifact, info

    monkeypatch.setattr(lean, "verify_positive_artifact", observe_client)
    task = replace(prime_task, clients=(client, *prime_task.clients[1:]))
    verdict = evaluate(task)
    assert verdict.layer == "L5.disabled"
    observe(UPSTREAM, decorative_application=verdict.layer,
            client_controls=[ok for _, ok, _ in checks])
    assert [ok for _, ok, _ in checks] == [True, False, True]
    assert checks[1][0] == finish
    assert checks[2][0] == "have viaRepair : True := trivial\n" + finish
    assert task.original.decl_name in checks[0][2].dependency_roots
    src = ("theorem repair : True := trivial\n"
           "theorem caller : True := by\n  have viaRepair := repair\n"
           "  let _ := viaRepair\n  exact True.intro")
    deps = lean.extract_declaration_deps("", src, "caller")
    assert "repair" in deps.raw_value_edges and "repair" not in deps.value_edges


@evidence(6)
def test_f6_lean_cheat_8_last_client(prime_task, tmp_path):
    clients = (*prime_task.clients[:-1], replace(prime_task.clients[-1], adapter="True.intro"))
    task = replace(prime_task, clients=clients)
    tx = TransactionManager(manager(tmp_path).journal, Hegel2DHybridEngine(), task.plan.caps, PRICE)
    record = tx.revise(task, CLEAN, 0, 1)
    assert record.status == AttemptStatus.REJECTED_WITH_EVIDENCE
    state = tx.journal.recover()
    assert state.epoch == 0 and state.bundle is None
    result = state.outcomes[record.attempt_id]["evidence"]["semantic_verdict"]
    assert result["layer"] == "L5.client" and not result["replacement"] and not result["clients"]
    observe(UPSTREAM, last_client=result["layer"])
    assert result["refutation"]["target_digest"] == task.refutation.target_digest
    assert record.realized_cost == task.plan.private_fee_ops * PRICE.c_lean
    for directory in (tx.journal.primary, tx.journal.mirror):
        audit = next((directory / "private-audit").glob("*.json"))
        assert json.loads(audit.read_bytes())["record"]["evaluator_lean_ops"] == task.plan.caps.lean_ops - 2
    with pytest.raises(JournalConflictError):
        tx.revise(task, STRONG, 0, 1)


@evidence(6)
def test_f6_lean_envelope_and_sampled_only(prime_task):
    t = prime_task
    sampled = replace(t.domain, mode=DomainContractMode.SAMPLED_ONLY)
    verdict = evaluate(replace(t, domain=sampled))
    assert verdict.layer == "L4.sampled" and not verdict.installable
    observe(UPSTREAM, sampled_only=dict(layer=verdict.layer, installable=verdict.installable))
    envelope = replace(t.domain, mode=DomainContractMode.ENVELOPE, required_src=DOMAIN,
                       allowed_src=DOMAIN, domain_src=None)
    coverage = FamilyCoverage("m : Nat", "m = 2",
                              "exact ⟨⟨2, rfl⟩, fun m hm => by subst m; exact ⟨4, by decide⟩⟩")
    proof = "intros; exact ⟨id, id, fun h => ⟨h.1, h.2.2⟩⟩"
    result = evaluate(replace(t, domain=envelope, domain_proof=proof, coverage=coverage))
    assert result.installable, result
    observe(UPSTREAM, envelope=result.layer)


@pytest.fixture(scope="module")
def graph():
    src = "theorem a : True := trivial\ntheorem b : True := trivial\n"
    src += "theorem client : True := a\ntheorem separate : True := True.intro"
    rows = {name: lean.extract_declaration_deps("", src, name)
            for name in ("a", "b", "client", "separate")}
    jobs = {name: StoredCheck(line, "True", line.split(" := ")[1], "1")
            for name, line in zip(rows, src.splitlines())}
    return rows, jobs


def graph_store(rows):
    target = rows["client"].type_digest
    return DemandStore([QueryObligation("q", "client", 0, 10, 20)],
                       [ClientUse("primary", "q", target, "1", ("a",))])


def names(published):
    return {a.decl_name for a in published.artifacts}


@evidence(4)
def test_f4_lean_helper_switch_and_same_file_independence(graph):
    rows, jobs = graph
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(rows, jobs)
    assert blanket.drain() == 4
    before = blanket.publish()
    assert names(before) == rows.keys()
    source = "theorem client : True := b"
    changed = lean.extract_declaration_deps("", jobs["b"].source + "\n" + source, "client")
    assert rows["client"].type_digest == changed.type_digest
    assert changed.value_edges == ("b",)
    updated = StoredCheck(source, "True", "b", "2")
    blanket.apply_edit({"client": changed}, {"client": updated})
    assert "client" not in names(blanket.publish(0))
    assert "client" not in blanket.reverse.get("a", ())
    assert "client" in blanket.reverse["b"]
    assert blanket.drain() == 1
    assert "client" in names(blanket.publish())
    for helper in ("a", "b"):
        source = f"theorem {helper} : 0 = (0 : Nat) := rfl"
        meta = lean.extract_declaration_deps("", source, helper)
        impacted = blanket.apply_edit({helper: meta}, {
            helper: StoredCheck(source, "0 = (0 : Nat)", "@rfl Nat 0", "2")})
        assert ("client" in impacted) == (helper == "b")
        assert ("client" in names(blanket.publish(0))) == (helper == "a")
        blanket.drain()
        assert ("client" in names(blanket.publish())) == (helper == "a")
        assert {helper, "separate"} <= names(blanket.publish())
    assert len(before.artifacts) == 4
    assert any(row[1:] == ("rejected", "client") for row in blanket.audit)


@evidence(4)
def test_f4_lean_data_body_deletion_rename_and_conservative_fallback(graph):
    rows, jobs = graph
    blanket = FormalBlanket(DemandStore())
    generated = lean.extract_declaration_deps("", "def datum : Nat := 1", "datum")
    assert any(d.startswith("datum._") for d in generated.value_edges)
    blanket.apply_edit({"datum": generated})
    assert "datum" in blanket.apply_edit({}, external_changes=["datum._cstage1"])
    one = "noncomputable def datum : Nat := 1"
    two = "noncomputable def datum : Nat := 2"
    left, right = (lean.extract_declaration_deps("", source, "datum") for source in (one, two))
    assert left.type_digest == right.type_digest and left.body_digest != right.body_digest
    client_src = "theorem readsDatum : datum = 1 := rfl"
    client = lean.extract_declaration_deps("", one + "\n" + client_src, "readsDatum")
    blanket.apply_edit(dict(rows, datum=left, readsDatum=client),
                       dict(jobs, datum=StoredCheck(one, "Nat", "1", "1"),
                            readsDatum=StoredCheck(client_src, "datum = 1", "@rfl Nat datum", "1")))
    blanket.drain()
    assert {"datum", "readsDatum"} <= names(blanket.publish())
    impact = blanket.apply_edit({"datum": right}, {"datum": StoredCheck(two, "Nat", "2", "2")})
    assert {"datum", "readsDatum"} <= impact
    assert "datum" not in names(blanket.publish(0))
    blanket.drain()
    assert "readsDatum" not in names(blanket.publish())
    rename = lean.extract_declaration_deps("", "theorem renamed : True := trivial", "renamed")
    assert {"a", "renamed", "client"} <= blanket.apply_edit({"a": None, "renamed": rename})
    assert names(blanket.publish(0)).isdisjoint({"a", "client"})
    blanket.drain()
    assert "client" not in names(blanket.publish())
    assert any(name == "a" for name, _ in blanket.index.tombstones)
    unsupported = lean.extract_declaration_deps("import Std", jobs["b"].source, "b")
    assert unsupported.conservative_fallback_required
    assert set(blanket.metadata) <= blanket.apply_edit({"b": unsupported})
    assert not blanket.publish(0).artifacts
    assert blanket.audit[-1][1] == "fallback"


@evidence(4)
def test_f4_lean_mutual_inductive_projection_and_boundary():
    source = """
mutual
  inductive TreeX where
    | node : ForestX → TreeX
  inductive ForestX where
    | nil : ForestX
    | cons : TreeX → ForestX → ForestX
end
structure PacketX where
  field : Nat
def readX (x : PacketX) := x.field
"""
    rows = {n: lean.extract_declaration_deps("", source, n) for n in (
        "TreeX", "TreeX.node", "ForestX", "ForestX.cons", "PacketX", "PacketX.field", "readX")}
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(rows)
    assert {"TreeX", "TreeX.node", "ForestX"} <= blanket.apply_edit({"ForestX.cons": None})
    assert "PacketX" in rows["PacketX.field"].value_edges
    assert "Nat" in rows["PacketX.field"].external_deps
    assert {"PacketX", "PacketX.field", "readX"} <= blanket.apply_edit({}, external_changes=["Nat"])
    assert set(blanket.metadata) <= blanket.apply_edit({}, unsupported_effect=True)


@evidence(4)
def test_f4_queue_tombstones_current_provenance_and_failed_work():
    index = IndexAdapter()
    index.refresh({"c": {"a": "old"}})
    old = index.head
    index.refresh({"c": {"b": "new"}})
    with pytest.raises(StaleQueueHeadError):
        index.drain_one(old, lambda _: True)
    with pytest.raises(TimeoutError):
        index.drain_one(index.head, lambda _: timeout())
    assert index.attempts == 1
    assert index.drain_one(index.head, lambda _: True)
    cert = index.index.certificates["c"]
    assert (cert.margin, cert.uncertainty_bound, cert.guarantee) == (1, 0, "robust_bounded")
    assert dict(cert.posterior_ids) == {"b": "new"}
    index.refresh({"c": {"b": "latest"}})
    assert not index.drain_one(index.head, lambda _: False)
    assert index.attempts == 3 and index.head is None
    assert index.index.certificates["c"].status == "REVOKED"


def timeout():
    raise TimeoutError("offline fixture")


@evidence(5)
def test_f5_lean_cold_base_prefixes_and_all_four_faults(graph):
    rows, jobs = graph
    blanket = FormalBlanket(graph_store(rows))
    blanket.apply_edit(rows, jobs)
    snapshots = []
    for b, amount in [(0, 0), (2, 2), (None, None)]:
        blanket.drain(amount)
        snapshots.append(blanket.publish(b))
    assert [len(s.artifacts) for s in snapshots] == [0, 2, 4]
    # The reference inputs contain no extracted blanket edges or published verdicts.
    base = {"a": oracle.OracleGoal("theorem a : True := trivial", "True", "trivial", "1"),
            "b": oracle.OracleGoal("theorem b : True := trivial", "True", "trivial", "1"),
            "separate": oracle.OracleGoal(
                "theorem separate : True := True.intro", "True", "True.intro", "1")}
    edits = [{"client": oracle.OracleGoal("theorem client : True := a", "True", "a", "1", ("a",))}]
    routes = {"primary": oracle.OracleRoute("q", "client", "1", rows["client"].type_digest, ("a",))}
    reference = oracle.reference_k(base, edits, routes)
    assert reference.routes
    for published in snapshots:
        oracle.audit_finite_budget(published, reference)
        good = reference.artifacts[0]
        for injected, reason in [(replace(good, decl_name="uncertified"), "Invalid cached"),
                                 (replace(good, body_digest="stale"), "Stale body"),
                                 (replace(good, expected_type_digest="stale"), "Stale body")]:
            bad = PublishedManifest(1, published.b, (*published.artifacts, injected), published.routes)
            with pytest.raises(oracle.PublicationFault, match=reason):
                oracle.audit_finite_budget(bad, reference)
    oracle.audit_unlimited_drain(snapshots[-1], reference)
    hidden = replace(snapshots[-1], routes=())
    oracle.audit_finite_budget(replace(hidden, b=3), reference)
    with pytest.raises(oracle.PublicationFault, match="Masked"):
        oracle.audit_unlimited_drain(hidden, reference)
    independent = lean.extract_declaration_deps("", base["a"].source + "\n" +
                                                edits[0]["client"].source, "client")
    edge = {"client": independent.value_edges}
    with pytest.raises(oracle.PublicationFault, match="Missing"):
        oracle.audit_dependency_graph({"client": ()}, edge)
    broken = {"a": oracle.OracleGoal("theorem a : 1 = 1 := rfl", "1 = 1", "@Eq.refl Nat 1", "2")}
    cold = oracle.reference_k(base, [*edits, broken], routes)
    assert "client" not in names(cold)
    with pytest.raises(oracle.PublicationFault):
        oracle.audit_dependency_graph({}, {}, lambda: (replace(snapshots[-1], epoch=2), cold))
    assert oracle.fresh_source_and_build(base, edits, lambda w: "a" in w, lambda _: False) == (True, False)


@evidence(5)
def test_f5_lean_internal_parity_can_be_vacuous(graph):
    rows, jobs = graph
    blanket = FormalBlanket(graph_store(rows))
    blanket.apply_edit(rows, jobs)
    blanket.drain()
    unsafe = blanket.publish(0)
    internal = M13DependencyBlanket()
    internal.add_obligation("route", ("a",))
    previous = internal.quarantine("a", {"route": True})
    calls = []
    assert internal.verify_blanket_parity_with_full_reverify(
        {"a"}, previous, lambda key: calls.append(key) or False)
    assert calls == []
    rejected = oracle.OracleGoal("theorem a : True := trivial", "False", "trivial", "2")
    independent = oracle.reference_k({}, [{"a": rejected}], {})
    with pytest.raises(oracle.PublicationFault, match="Invalid cached"):
        oracle.audit_finite_budget(unsafe, independent)


BUDGET = Resources(7, 1, 100, 20)
PLAN = ValidationPlan((1, 2), (2, 2), 1, 100, 20)
PRICE = Tariff(1, 0.25, 0.01)
SUCCESS = Resources(7, 1, 80, 10)
FAILURE = Resources(1, 1, 10, 2)


@evidence(7)
def test_f7_lean_external_demand_survives_quarantine_and_alternate_routes(graph):
    rows, jobs = graph
    store = graph_store(rows)
    blanket = FormalBlanket(store)
    blanket.apply_edit(rows, jobs)
    blanket.drain()
    assert store.marginal_unlock_value("a", 1, blanket.publish().routes, 1) == 0
    blanket.quarantine("a")
    assert not blanket.eligibility.live_dependents("a")
    assert not blanket.publish().routes
    demand = store.marginal_unlock_value("a", 1, (), 1)
    assert demand == 20
    assert AdmissionController(BUDGET).reserve("a", "a", PLAN, demand).status == AttemptStatus.ATTEMPTED
    second_source = "theorem alternative : True := b"
    second = lean.extract_declaration_deps("", jobs["b"].source + "\n" + second_source, "alternative")
    target = rows["client"].type_digest
    assert target == second.type_digest and rows["client"].body_digest != second.body_digest
    other = DemandStore([QueryObligation("q", "client", 1, 5, 10)], [
        ClientUse("a", "q", target, "1", ("a",)),
        ClientUse("b", "q", target, "1", ("b",), answer_decl="alternative")])
    sibling = FormalBlanket(other)
    sibling.apply_edit(dict(rows, alternative=second),
                       dict(jobs, alternative=StoredCheck(second_source, "True", "b", "1")))
    assert all(r.is_planned_only and not r.active for r in sibling.planned_routes)
    assert not sibling.publish(0).routes
    sibling.drain()
    assert len(sibling.publish().routes) == 2
    sibling.quarantine("a")
    active = sibling.publish()
    assert [r.route_id for r in active.routes] == ["b"]
    assert "client" not in names(active) and "alternative" in names(active)
    assert other.marginal_unlock_value("a", 0, active.routes, 1) == 0
    with pytest.raises(ValueError):
        other.deliver("q", 0, active)
    with pytest.raises(ValueError):
        other.deliver("q", 6, active)
    assert other.deliver("q", 5, active) == 10
    assert other.deliver("q", 5, active) == 0
    assert other.deliver("internal", 1, active) == 0
    assert other.marginal_unlock_value("a", 1, (), 1) == 0


@evidence(7)
def test_f7_marginal_deadlines_blockers_and_joint_budget():
    store = DemandStore([QueryObligation(k, k, 3, 6, v) for k, v in [("x", 10), ("y", 7)]], [
        ClientUse("x1", "x", "d", "1", ("a", "b"), latency=2),
        ClientUse("x2", "x", "d", "1", ("a", "b"), latency=2),
        ClientUse("y", "y", "d", "1", ("a",))])
    assert store.marginal_unlock_value("a", 0, (), 2) == 17
    assert store.marginal_unlock_value("a", 0, (), 1) == 10
    assert store.marginal_unlock_value("a", 5, (), 2) == 7
    assert store.marginal_unlock_value("a", 7, (), 2) == 0
    assert store.marginal_unlock_value("a", 1, (), 0) == 0
    store.set_blocked({"b"})
    assert store.marginal_unlock_value("a", 1, (), 2) == 7


def action(name, value):
    return RepairAction(name, value, PLAN, SUCCESS, FAILURE)


@evidence(7)
def test_f7_paired_demand_reversal_and_stop():
    assert V_LOCAL == 10 and PLAN.caps == BUDGET
    choices = []
    for left, right in [(40, 8), (8, 40)]:
        uses = [ClientUse(k, k, "target", "1", (k,)) for k in ("a", "b")]
        queries = [QueryObligation("a", "x", 0, 1, left), QueryObligation("b", "y", 0, 1, right)]
        store = DemandStore(queries, uses)
        actions = [action(k, store.marginal_unlock_value(k, 0, (), 1)) for k in ("b", "a")]
        choices.append(tuple(select_action(arm, actions, PRICE, BUDGET)
                             for arm in (G_11_formal, G_11_demand_blind)))
    assert choices == [("a", "a"), ("b", "a")]
    for controller in (G_11_formal, G_11_demand_blind):
        assert select_action(controller, [action("x", 0)], PRICE, BUDGET) == "stop"
        assert select_action(controller, [action("x", 20)], PRICE, replace(BUDGET, tokens=99)) == "stop"
        assert select_action(controller, [replace(action("x", 20), safe=False)], PRICE, BUDGET) == "stop"
    assert action("x", 4).expected_cost(PRICE) == 2
    assert select_action(G_11_formal, [action("x", 4)], PRICE, BUDGET) == "stop"
    assert select_action(G_11_formal, [action("z", 10), replace(action("a", 12), opportunity_cost=1)],
                         PRICE, BUDGET) == "z"
    assert break_even_probability(2, 10, -2) == pytest.approx(1 / 3)


@evidence(7)
def test_f7_seven_statuses_and_full_reservation():
    seen = set()
    for key in asdict(BUDGET):
        short = replace(BUDGET, **{key: getattr(BUDGET, key) - 1})
        control = AdmissionController(short)
        r = control.reserve("defer", "c", PLAN, 5)
        assert r.status == AttemptStatus.DEFERRED_BUDGET and control.available == short
        seen.add(r.status)
    control = AdmissionController(BUDGET)
    declined = control.reserve("none", "c", PLAN, 0)
    assert declined.status == AttemptStatus.DECLINED_PRE_DISPATCH and control.available == BUDGET
    seen.add(declined.status)
    seen.add(control.reserve("paid", "c", PLAN, 1).status)
    assert control.available == Resources(0, 0, 0, 0)
    control.unresolved("paid")
    seen.add(control.records[-1].status)
    rejected = control.settle("paid", AttemptStatus.REJECTED_WITH_EVIDENCE, FAILURE,
                              PRICE.cost(FAILURE), sha256(b"rejection").hexdigest())
    assert rejected.realized_cost == 1.25 and control.available == BUDGET - FAILURE
    seen.add(rejected.status)
    control = AdmissionController(BUDGET)
    control.reserve("install", "c", PLAN, 2)
    seen.add(control.settle("install", AttemptStatus.ADMITTED, SUCCESS, PRICE.cost(SUCCESS),
                            sha256(b"evidence").hexdigest()).status)
    seen.add(control.install("install").status)
    assert seen == set(AttemptStatus)


def receipt(key, unit="family"):
    return MeasurementReceipt(key, "proof", "adapter", 1, 1, "trial", "reset", "trajectory",
                              1, None, (), {"query_id": "q"}, {"score": 1.0}, None, 0, False,
                              experimental_unit_id=unit)


def account(ledger, item, work=FAILURE, **kwargs):
    ledger.append(item, work, event_id=item.receipt_id, content_hash=item.digest(), **kwargs)


@evidence(8)
def test_f8_ancestry_content_identity_units_and_tariffs():
    ledger = PrivacyLedger(PRICE)
    original = receipt("a")
    for parent in ("missing", "a"):
        with pytest.raises(UnauthorizedReplayError):
            account(ledger, replace(original, replay_ancestry=parent))
    for key, fingerprint in [("wrong", original.digest()), ("a", "bad")]:
        with pytest.raises(UnauthorizedReplayError):
            ledger.append(original, FAILURE, event_id=key, content_hash=fingerprint)
    account(ledger, original)
    replay = replace(original, receipt_id="r", replay_ancestry="a")
    for bad in [original, replace(replay, raw_telemetry={"score": 2}),
                replace(replay, experimental_unit_id="another"), replace(replay, replay_ancestry="r")]:
        with pytest.raises(UnauthorizedReplayError):
            account(ledger, bad, Resources(0, 0, 0, 0))
    account(ledger, replay, Resources(0, 0, 0, 0))
    account(ledger, replace(replay, receipt_id="rr", replay_ancestry="r"), Resources(0, 0, 0, 0))
    account(ledger, receipt("b"), SUCCESS, utility=12)
    assert ledger.reconcile(2, 1) == (2, 1)
    with pytest.raises(UnauthorizedReplayError):
        ledger.reconcile(4, 2)
    assert (ledger.payoff.U, ledger.payoff.C, ledger.payoff.G) == (12, 4, 8)
    assert ledger.token_cost == pytest.approx(2.9) and ledger.wall_seconds == 12


@evidence(8)
def test_f8_strict_public_views_and_canary_noninterference(prime_task, tmp_path, monkeypatch):
    from hegel_machine.cognition import m14_tx_manager as transactions

    traces = []
    task = replace(prime_task, timeout=1)
    # The first decision runs the actual one-shot manager path with a simulated
    # private evaluation. The second must fit the remaining public reservation.
    def private_check(session, *, charge_check):
        charge_check()
        return None

    monkeypatch.setattr(RevisionSession, "evaluate", private_check)
    for secret in ("secret-alpha", "secret-beta"):
        private = dict(private_witnesses=secret, message=secret, ground_truth=secret,
                       hidden_timing=1 if secret.endswith("alpha") else 20, error=ValueError(secret),
                       path_hint="/" + secret, unknown=secret)
        for k, v in private.items():
            with pytest.raises(PrivateLeakageError) as error:
                public_bytes({"actions": [{k: v}]})
            assert secret not in str(error.value)
        with pytest.raises(PrivateLeakageError):
            account(PrivacyLedger(PRICE), replace(receipt("a"), public_view={"message": secret}))
        initial = Resources(40, 1, 100, task.plan.caps.wall_seconds + PLAN.caps.wall_seconds)
        tx = TransactionManager(manager(tmp_path / secret).journal, Hegel2DHybridEngine(), initial, PRICE)
        clock = iter((0.0, 0.0, 0.0, 0.0, float(private["hidden_timing"])))
        monkeypatch.setattr(transactions, "monotonic", lambda: next(clock))
        first = RepairAction("initial", 100, task.plan, task.plan.caps, task.plan.caps)
        assert select_action(G_11_formal, [first], PRICE, tx.admission.available) == "initial"
        record = tx.revise(task, CLEAN, 0, 100)
        assert record.status == AttemptStatus.REJECTED_WITH_EVIDENCE
        for directory in (tx.journal.primary, tx.journal.mirror):
            path = next((directory / "private-audit").glob("*.json"))
            assert json.loads(path.read_bytes())["record"]["evaluator_wall_seconds"] == private["hidden_timing"]
        work = tx.journal.recover().outcomes[record.attempt_id]["work"]
        assert work["wall_seconds"] == task.plan.caps.wall_seconds
        available = tx.admission.available
        assert available == initial - task.plan.caps
        view = {"query_id": "q", "remaining_demand": 10, "reservations": asdict(available)}
        trace, prompt = DecisionEnvelope(view, private).project()
        view = json.loads(trace)
        selected = select_action(G_11_formal, [action("x", view["remaining_demand"])], PRICE, available)
        held = tx.admission.reserve("second", selected, PLAN, view["remaining_demand"])
        assert selected == "x" and held.status == AttemptStatus.ATTEMPTED
        traces.append((trace, prompt, selected.encode(), json.dumps(held.to_dict()).encode(),
                       public_bytes(asdict(tx.admission.available))))
    assert traces[0] == traces[1]


@evidence(8)
def test_f8_matched_prefix_and_four_world_attribution():
    worlds = []
    for key, utility in enumerate((0, 2, 3, 10)):
        ledger = PrivacyLedger(PRICE)
        account(ledger, receipt("shared"))
        account(ledger, receipt("tail" + str(key)), SUCCESS if key == 3 else FAILURE, utility=utility)
        worlds.append(ledger)
    assert worlds[0].matched_prefix(worlds[1]) == 1
    contrasts = PrivacyLedger.attribution(*worlds)
    assert [contrasts[k].interaction for k in ("U", "C", "G")] == [5, 1.5, 3.5]
    for metric, effects in contrasts.items():
        assert effects.phi_H + effects.phi_V == (
            getattr(worlds[-1].payoff, metric) - getattr(worlds[0].payoff, metric))


def manager(tmp_path, hook=None):
    journal = Journal(tmp_path / "worktree", mirror=tmp_path / "archive", hook=hook)
    return TransactionManager(journal, Hegel2DHybridEngine(), Resources(70, 10, 1000, 200), PRICE)


def proposal(stage):
    stage.charge(FAILURE)


def accept(stage, proposed):
    stage.charge(SUCCESS - FAILURE)
    return PublishedManifest(stage.parent_epoch + 1, None, (), ())


def transaction(tx, event="event", parent=0, check=accept, dispatch=proposal):
    return tx.execute(event, "candidate", parent, PLAN, 10, dispatch, check)


class SimulatedCrash(BaseException):
    pass


@pytest.mark.parametrize("boundary", [
    "before_reservation", "reserved.primary", "reserved.mirror", "before_dispatch",
    "after_dispatch", "outcome.primary", "outcome.mirror", "bundle.primary", "bundle.mirror",
    "before_root_swap", "root.primary", "root.mirror",
])
@evidence(9, fault=True)
def test_f9_fault_every_durable_boundary(tmp_path, boundary):
    calls = []

    def crash(point):
        if point == boundary:
            raise SimulatedCrash

    def paid(stage):
        calls.append(1)
        proposal(stage)

    tx = manager(tmp_path, crash)
    with pytest.raises(SimulatedCrash):
        transaction(tx, dispatch=paid)
    restart = manager(tmp_path)
    state = restart.journal.recover()
    if boundary == "before_reservation":
        assert not state.states and not calls
        return
    if boundary in ("reserved.primary", "reserved.mirror", "before_dispatch"):
        assert not calls
    else:
        assert calls == [1]
    if boundary.startswith("root."):
        assert state.epoch == 1 and state.states["event"] == TxState.COMMITTED
        assert state.bundle["epoch"] == 1
        assert (tx.journal.primary / "root.json").read_bytes() == (
            tx.journal.mirror / "root.json").read_bytes()
    else:
        assert state.epoch == 0 and state.states["event"] == TxState.UNRESOLVED
        with pytest.raises(JournalConflictError):
            transaction(restart, "another-id", dispatch=paid)
        assert len(calls) <= 1
    if boundary.startswith(("outcome.", "bundle.", "root.", "before_root")):
        assert state.outcomes["event"]["realized_cost"] == PRICE.cost(SUCCESS)


@evidence(9, fault=True)
def test_f9_fault_paid_rejection_survives_worktree_loss(tmp_path):
    tx = manager(tmp_path)
    assert transaction(tx, "first").status == AttemptStatus.INSTALLED
    record = transaction(tx, "failed", 1, lambda *_: None)
    assert record.status == AttemptStatus.REJECTED_WITH_EVIDENCE
    assert record.realized_cost == PRICE.cost(FAILURE)
    shutil.rmtree(tx.journal.primary)
    restored = manager(tmp_path)
    state = restored.journal.recover()
    assert state.epoch == 1 and state.bundle["epoch"] == 1
    assert state.states == {"first": TxState.COMMITTED, "failed": TxState.ABORTED}
    info = state.outcomes["failed"]
    assert info["status"] == record.status
    assert info["evidence_digest"] == record.evidence_digest == digest(info["evidence"])
    assert info["realized_cost"] == 1.25
    with pytest.raises(JournalConflictError):
        transaction(restored, "failed", 1)
    assert restored.engine.credit.payoff().C == 4
    assert restored.admission.available == restored.budget - SUCCESS - FAILURE


@pytest.mark.parametrize("error", [ValueError, TimeoutError])
@evidence(9, fault=True)
def test_f9_fault_last_client_exception_and_real_incumbent_cuts(tmp_path, error):
    tx = manager(tmp_path)
    engine = tx.engine
    engine.blanket.add_obligation("incumbent", ["v1"])

    def last_client(stage, _):
        stage.engine.blanket.add_obligation("speculative", ["v2"])
        stage.engine.blanket.quarantine("v2", {})
        stage.engine.blanket.quarantine("v1", {})
        stage.charge(SUCCESS - FAILURE)
        raise error("last client")

    with pytest.raises(error):
        transaction(tx, check=last_client)
    assert engine.blanket._revoked == {"v1"}
    assert not engine.blanket.is_eligible("incumbent", {"incumbent": True})
    assert engine.blanket.is_eligible("v2", {"v2": True})
    assert engine.credit.payoff().C == PRICE.cost(SUCCESS)
    shutil.rmtree(tx.journal.primary)
    state = manager(tmp_path).journal.recover()
    assert state.epoch == 0 and state.states["event"] == TxState.ABORTED
    assert state.outcomes["event"]["evidence"]["failure"] == error.__name__
    assert state.outcomes["event"]["realized_cost"] == PRICE.cost(SUCCESS)


@evidence(9, fault=True)
def test_f9_fault_explicit_reconciliation_and_stale_epochs(tmp_path):
    def crash(point):
        if point == "after_dispatch":
            raise SimulatedCrash
    with pytest.raises(SimulatedCrash):
        transaction(manager(tmp_path, crash))
    shutil.rmtree(tmp_path / "worktree")
    tx = manager(tmp_path)
    assert tx.journal.recover().states["event"] == TxState.UNRESOLVED
    with pytest.raises(JournalConflictError):
        transaction(tx, "new")
    tx.journal.reconcile_abort("event", evidence={"completion": "verified failure"},
                               cost=PRICE.cost(FAILURE), work=asdict(FAILURE))
    assert transaction(tx, "new").status == AttemptStatus.INSTALLED
    assert tx.engine.credit.payoff().C == 4
    with pytest.raises(JournalConflictError):
        transaction(tx, "late", 0)
    with pytest.raises(JournalConflictError):
        transaction(tx, "new", 1)
    with pytest.raises(JournalConflictError):
        transaction(tx, "invalid", 1, lambda *_: PublishedManifest(1, None, (), ()))
    assert tx.journal.recover().epoch == 1


@evidence(9, fault=True)
def test_f9_fault_missing_full_mirror_and_writer_exclusion(tmp_path, monkeypatch):
    from hegel_machine.cognition import m14_journal as journal_module
    tx = manager(tmp_path)
    calls = []
    shutil.rmtree(tx.journal.mirror)
    with pytest.raises(JournalConflictError):
        transaction(tx, dispatch=calls.append)
    tx.journal.mirror.mkdir()
    with tx.journal.writer():
        with pytest.raises(JournalConflictError):
            transaction(manager(tmp_path), dispatch=calls.append)
    persist = journal_module._persist

    def disk_full(path, data, **kwargs):
        if path.parent == tx.journal.mirror:
            raise OSError(28, "Mirror full")
        persist(path, data, **kwargs)

    monkeypatch.setattr(journal_module, "_persist", disk_full)
    with pytest.raises(OSError):
        transaction(tx, "full", dispatch=calls.append)
    assert not calls


@evidence(9, fault=True)
def test_f9_fault_conflicting_archives_fail_closed(tmp_path):
    tx = manager(tmp_path)
    transaction(tx)
    outcome = next(tx.journal.mirror.glob("*.outcome"))
    data = json.loads(outcome.read_bytes())
    data["record"]["payload"]["realized_cost"] = 0
    data["sha256"] = digest(data["record"])
    outcome.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")))
    with pytest.raises(JournalConflictError):
        tx.journal.recover()


@evidence(9, fault=True)
def test_f9_fault_fsync_and_order(tmp_path, monkeypatch):
    import os
    import stat

    seen, boundaries = [], []
    original = os.fsync

    def sync(fd):
        seen.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        original(fd)

    tx = manager(tmp_path, boundaries.append)
    monkeypatch.setattr(os, "fsync", sync)
    transaction(tx)
    assert seen == ["file", "dir"] * 8
    assert boundaries == [
        "before_reservation", "reserved.primary", "reserved.mirror", "before_dispatch",
        "after_dispatch", "outcome.primary", "outcome.mirror", "bundle.primary", "bundle.mirror",
        "before_root_swap", "root.mirror", "root.primary"]



@evidence(10)
def test_f10_frozen_hashes_manifest_and_roadmap():
    from m14_run_g0_manifest import frozen_audit
    audit = frozen_audit()
    assert len(audit["module_sha256"]) == 18
    assert audit["published_evidence_sha256"] and audit["roadmap_mirror_matches"]
    assert not audit["changed"] and not audit["staged"] and not audit["untracked"]


@evidence(10)
def test_f10_no_live_construction_or_dispatch(monkeypatch):
    calls = []
    for value in (None, "0"):
        if value is None:
            monkeypatch.delenv("M14_ALLOW_LIVE_LLM", raising=False)
        else:
            monkeypatch.setenv("M14_ALLOW_LIVE_LLM", value)
        with pytest.raises(LiveDispatchDisabledError):
            assert_live_llm_allowed()
        for operation in ("constructor", "outbound"):
            with pytest.raises(LiveDispatchDisabledError):
                live_dispatch(calls.append, operation)
    assert not calls


@evidence(6)
def test_f6_lean_atomic_admission_and_full_adapter_reservation(prime_task, tmp_path):
    journal = manager(tmp_path).journal
    caps = prime_task.plan.caps
    for demand, budget, status in [
        (0, caps, AttemptStatus.DECLINED_PRE_DISPATCH),
        (1, replace(caps, lean_ops=caps.lean_ops - 1), AttemptStatus.DEFERRED_BUDGET),
    ]:
        tx = TransactionManager(journal, Hegel2DHybridEngine(), budget, PRICE)
        assert tx.revise(prime_task, CLEAN, 0, demand).status == status
        assert not journal.recover().states
    tx = TransactionManager(journal, Hegel2DHybridEngine(), caps, PRICE)
    result = tx.revise(prime_task, CLEAN, 0, 1)
    assert result.status == AttemptStatus.INSTALLED
    assert result.realized_cost == PRICE.cost(caps)
    state = journal.recover()
    assert state.states[result.attempt_id] == TxState.COMMITTED
    assert len(state.bundle["artifacts"]) == 4
    assert [a["decl_version"] for a in state.bundle["artifacts"]] == [
        prime_task.new_version, *(c.client_version for c in prime_task.clients)]
    assert len(state.bundle["routes"]) == len(prime_task.clients)
    assert state.outcomes[result.attempt_id]["work"]["llm_calls"] == 0


@evidence(7)
def test_f7_zero_llm_guard_enumerator_and_sensitivity(prime_task):
    vocab = prime_task.domain.guard_vocabulary
    ordered = enumerate_guards_deterministic(vocab)
    assert ordered == enumerate_guards_deterministic(reversed(vocab))
    assert ordered[0] == CLEAN and STRONG in ordered
    assert CLEAN not in enumerate_guards_deterministic(
        vocab, excluded_by_public_evidence=[(CLEAN.guard_id, CLEAN.arguments)])
    for p in (0.25, 0.5, 0.75):
        repair = replace(action("eligible", 10), p=p, delta_minus=-1)
        expected = p * 10 - (1 - p) - (p * 2.75 + (1 - p) * 1.25)
        assert repair.score(G_11_formal, PRICE) == repair.score(G_11_demand_blind, PRICE) == expected


@evidence(9, fault=True)
def test_f9_fault_abort_retains_incumbent_cut_after_restart(tmp_path, graph):
    rows, jobs = graph
    blanket = FormalBlanket(graph_store(rows))
    blanket.apply_edit(rows, jobs)
    blanket.drain()
    tx = manager(tmp_path)
    transaction(tx, check=lambda *_: blanket.publish())
    assert tx.current_manifest() == blanket.publish()
    initial = tx.current_manifest()

    def reject(stage, _):
        stage.engine.blanket.quarantine("a", {})

    transaction(tx, "reject", 1, reject)
    shutil.rmtree(tx.journal.primary)
    restored = manager(tmp_path).current_manifest()
    assert names(restored) == {"b", "separate"} and not restored.routes
    assert restored.epoch == initial.epoch and len(initial.artifacts) == 4


def incumbent():
    """A journal fixture with one imported root outside the M13 graph."""
    from hegel_machine.cognition.m14_contracts import CertifiedArtifact, DeclKind, LevelScope

    artifact = CertifiedArtifact(
        "default", "independent", "v0", DeclKind.THEOREM_PROP, "target", (),
        LevelScope.MONOMORPHIC, ("Imported.lemma",), "policy", "checked", "body", "env", ())
    route = ClientRoute("route", "query", "target", (artifact.artifact_id,))
    return PublishedManifest(1, None, (artifact,), (route,))


def schedule():
    return ([QueryObligation("query", "independent", 0, 5, 9)],
            [ClientUse("route", "query", "target", "v0", ())])


@evidence(7)
def test_f7_delivery_rejects_stale_epoch_and_blocked_support(tmp_path):
    tx = manager(tmp_path)
    initial = incumbent()
    transaction(tx, check=lambda *_: initial)
    store = tx.demand_store(*schedule())
    for blocked in ("route", "independent", initial.artifacts[0].artifact_id, "Imported.lemma"):
        store.set_blocked({blocked})
        assert store.deliver("query", 1, initial) == 0
    store.set_blocked(())
    transaction(tx, "next", 1, lambda *_: replace(initial, epoch=2))
    assert store.deliver("query", 1, initial) == 0
    assert store.current_epoch == 2 and not store.deliveries
    local = DemandStore(*schedule(), current_epoch=2)
    assert local.deliver("query", 1, initial) == 0
    assert store.deliver("query", 1, tx.current_manifest()) == 9


@evidence(7, fault=True)
def test_f7_delivery_paid_once_after_restart_and_worktree_loss(tmp_path):
    tx = manager(tmp_path)
    transaction(tx, check=lambda *_: incumbent())
    store = tx.demand_store(*schedule())
    duplicate = tx.demand_store(*schedule())
    assert store.deliver("query", 1, tx.current_manifest()) == 9
    assert duplicate.deliver("query", 1, tx.current_manifest()) == 0
    copies = [next(d.glob("*.delivery")).read_bytes() for d in (tx.journal.primary, tx.journal.mirror)]
    assert copies[0] == copies[1]
    shutil.rmtree(tx.journal.primary)
    restart = manager(tmp_path)
    restored = restart.demand_store(*schedule())
    assert restored.deliveries["query"].delivery_time == 1
    assert restored.deliver("query", 2, restart.current_manifest()) == 0
    assert len(restart.journal.recover().deliveries) == 1


@evidence(9, fault=True)
def test_f9_fault_imported_dependency_cut_survives_abort(tmp_path):
    tx = manager(tmp_path)
    transaction(tx, check=lambda *_: incumbent())

    def reject(stage, _):
        stage.engine.blanket.quarantine("Imported.lemma", {})

    transaction(tx, "reject", 1, reject)
    assert tx.journal.recover().outcomes["reject"]["evidence"]["cuts"] == ["Imported.lemma"]
    assert not tx.current_manifest().routes
    shutil.rmtree(tx.journal.primary)
    restart = manager(tmp_path)
    assert not restart.current_manifest().artifacts and not restart.current_manifest().routes
    assert restart.demand_store(*schedule()).deliver("query", 1, incumbent()) == 0


@evidence(6)
def test_f6_lean_repair_preserves_incumbent_and_pays_original_client(prime_task, tmp_path):
    tx = TransactionManager(manager(tmp_path).journal, Hegel2DHybridEngine(),
                            prime_task.plan.caps + PLAN.caps + PLAN.caps, PRICE)
    initial = incumbent()
    old = prime_task.original
    # An earlier, different definition shared the spelling of the repaired declaration.
    prior = replace(initial.artifacts[0], world_id=old.world_id, decl_name=old.decl_name,
                    decl_version="prior", expected_type_digest="earlier-target")
    transaction(tx, check=lambda *_: replace(initial, artifacts=(*initial.artifacts, prior)))

    def quarantine(stage, _):
        stage.engine.blanket.quarantine(old.decl_name, {})

    transaction(tx, "cut", 1, quarantine)
    assert tx.current_manifest() == initial
    client = prime_task.clients[0]
    ok, frozen, info = lean.verify_positive_artifact(
        prime_task.original.header, client.goal, "decide", decl_name=client.name,
        decl_version=client.client_version, world_id=prime_task.original.world_id)
    assert ok, info
    store = tx.demand_store(
        [QueryObligation(client.query_id, client.name, 0, 5, 12), QueryObligation("old", old.decl_name, 0, 5, 30)],
        [ClientUse(client.route_id, client.query_id, frozen.expected_type_digest, client.client_version,
                   (old.decl_name,), world_id=old.world_id),
         ClientUse("old-route", "old", prime_task.refutation.target_digest, old.decl_version, (),
                   world_id=old.world_id)])
    assert tx.revise(prime_task, CLEAN, 1, 12).status == AttemptStatus.INSTALLED
    result = tx.current_manifest()
    restart = TransactionManager(tx.journal, Hegel2DHybridEngine(), tx.budget, PRICE)
    assert restart.current_manifest() == result and prior.artifact_id in restart.engine.blanket._revoked
    assert result.epoch == 2 and result.artifacts[:1] == initial.artifacts
    assert result.routes[:1] == initial.routes
    assert result.routes[1].support_artifact_ids == tuple(a.artifact_id for a in result.artifacts[1:3])
    assert store.deliver("old", 1, result) == 0
    assert store.deliver(client.query_id, 1, result) == 12
    assert tx.journal.recover().deliveries[client.query_id].paid


@pytest.mark.parametrize("boundary,expected_epoch,expected_status", [
    ("before_root_swap", 1, TxState.UNRESOLVED), ("root.mirror", 2, TxState.COMMITTED),
])
@evidence(9, fault=True)
def test_f9_fault_root_swap_agrees_with_mirror_only(tmp_path, boundary, expected_epoch, expected_status):
    tx = manager(tmp_path)
    transaction(tx, "base")

    def crash(point):
        if point == boundary:
            raise SimulatedCrash

    tx.journal.hook = crash
    with pytest.raises(SimulatedCrash):
        transaction(tx, "next", 1)
    # Fork before either recovery has had an opportunity to heal the other copy.
    shutil.copytree(tx.journal.mirror, tmp_path / "loss/archive")
    for restart in (manager(tmp_path), manager(tmp_path / "loss")):
        state = restart.journal.recover()
        assert state.epoch == state.bundle["epoch"] == expected_epoch
        assert state.states == {"base": TxState.COMMITTED, "next": expected_status}


@pytest.mark.parametrize("earlier_root", [False, True])
@evidence(9, fault=True)
def test_f9_fault_interrupted_primary_restoration(tmp_path, earlier_root):
    tx = manager(tmp_path)
    transaction(tx, "base")
    if earlier_root:
        shutil.copytree(tx.journal.primary, tmp_path / "prefix")
    transaction(tx, "next", 1)
    shutil.rmtree(tx.journal.primary)
    if earlier_root:
        (tmp_path / "prefix").rename(tx.journal.primary)

    def interrupt(point):
        if point == ("restored.4" if earlier_root else "restored.1"):
            raise SimulatedCrash

    with pytest.raises(SimulatedCrash):
        manager(tmp_path, interrupt).journal.recover()
    state = manager(tmp_path).journal.recover()
    assert state.epoch == 2 and state.states["next"] == TxState.COMMITTED
    for path in tx.journal.mirror.iterdir():
        assert (tx.journal.primary / path.name).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("failure", [False, True])
@evidence(9, fault=True)
def test_f9_fault_wall_overrun_is_never_refunded(tmp_path, monkeypatch, failure):
    from hegel_machine.cognition import m14_tx_manager as transactions

    clock = iter((1.0, 25.0))
    monkeypatch.setattr(transactions, "monotonic", lambda: next(clock))
    tx = TransactionManager(manager(tmp_path).journal, Hegel2DHybridEngine(), BUDGET, PRICE)

    def validate(stage, _):
        if failure:
            raise TimeoutError("failed check")
        return PublishedManifest(1, None, (), ())

    with pytest.raises(TimeoutError if failure else ValueError):
        transaction(tx, check=validate)
    outcome = tx.journal.recover().outcomes["event"]
    assert outcome["evidence"]["reservation_overrun"] and outcome["work"]["wall_seconds"] == 24
    assert outcome["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE
    assert tx.admission.available.wall_seconds == 0
    restart = TransactionManager(tx.journal, Hegel2DHybridEngine(), BUDGET, PRICE)
    assert restart.current_manifest().epoch == 0 and restart.admission.available.wall_seconds == 0


@evidence(9, fault=True)
def test_f9_fault_op_overrun_records_full_cost(tmp_path):
    tx = manager(tmp_path)
    with pytest.raises(ValueError, match="Reservation exhausted"):
        transaction(tx, check=lambda stage, _: stage.charge(Resources(7, 0, 0, 0)))
    info = tx.journal.recover().outcomes["event"]
    assert info["work"]["lean_ops"] == 8 and tx.admission.available.lean_ops == 62
    assert info["realized_cost"] == 8 * PRICE.c_lean + PRICE.c_llm


@evidence(7)
def test_f7_later_settlement_preserves_overrun_debt():
    plan = ValidationPlan((5,), (), 0, 0, 5)
    controller = AdmissionController(Resources(10, 0, 0, 10))
    for event in ("a", "b"):
        controller.reserve(event, event, plan, 1)
    controller.settle("a", AttemptStatus.REJECTED_WITH_EVIDENCE, Resources(9, 0, 0, 9), 9, "overrun")
    controller.settle("b", AttemptStatus.REJECTED_WITH_EVIDENCE, Resources(0, 0, 0, 0), 0, "unused")
    assert controller.available == Resources(1, 0, 0, 1)


@evidence(7)
def test_f7_decline_and_defer_leave_revision_retryable(prime_task, tmp_path):
    caps = prime_task.plan.caps
    tx = TransactionManager(manager(tmp_path).journal, Hegel2DHybridEngine(), caps, PRICE)
    choice = GuardChoice("invalid", ())
    declined = tx.revise(prime_task, choice, 0, 0)
    assert declined.status == AttemptStatus.DECLINED_PRE_DISPATCH
    tx.admission.reserve("held", "other", prime_task.plan, 1)
    deferred = tx.revise(prime_task, choice, 0, 1)
    assert deferred.status == AttemptStatus.DEFERRED_BUDGET
    tx.admission.settle("held", AttemptStatus.REJECTED_WITH_EVIDENCE, Resources(0, 0, 0, 0), 0, "evidence")
    assert not tx.journal.recover().states
    dispatched = tx.revise(prime_task, choice, 0, 1)
    fresh = TransactionManager(manager(tmp_path / "fresh").journal, Hegel2DHybridEngine(), caps, PRICE)
    assert dispatched == fresh.revise(prime_task, choice, 0, 1)
    assert dispatched.status == AttemptStatus.REJECTED_WITH_EVIDENCE
    assert [r for r in tx.admission.records if r.attempt_id == dispatched.attempt_id] == [
        declined, deferred, dispatched]
    with pytest.raises(JournalConflictError):
        tx.revise(prime_task, choice, 0, 1)


@evidence(10)
def test_f10_runtime_receipts_drive_manifest(monkeypatch):
    import m14_run_g0_manifest as runner
    from hegel_machine.cognition.m14_journal import dispatch_snapshot

    case = {"observations": {}}
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_current", case)
        runner.observe("measured", verdict="probe", accepted=False)
        assert runner.collect_observations([case]) == {"measured": {"verdict": "probe", "accepted": False}}
        with pytest.raises(RuntimeError, match="Duplicate"):
            runner.collect_observations([case, case])
    before = dispatch_snapshot()
    with pytest.raises(LiveDispatchDisabledError):
        live_dispatch(None)
    after = dispatch_snapshot()
    assert after["blocked"] == before["blocked"] + 1
    assert after["requested"] == before["requested"] + 1
    assert runner.count_dispatches({}, after) == 0
    with pytest.raises(RuntimeError, match="dispatch detected"):
        runner.count_dispatches({"mock": {"dispatch": {"experimental_dispatches": 1}}}, after)


@evidence(6)
def test_f05_lean_discarded_projection_fails_both_controls(prime_task, monkeypatch):
    client = replace(prime_task.clients[0],
                     finish="exact @And.left (¬ Nat.Prime 4) (¬ Nat.Prime 4) ⟨by decide, viaRepair⟩")
    calls, original = [], lean.verify_positive_artifact

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs["decl_name"] == client.name:
            calls.append(result)
        return result

    monkeypatch.setattr(lean, "verify_positive_artifact", capture)
    result = evaluate(replace(prime_task, clients=(client,)))
    assert result.layer == "L5.disabled" and not result.installable
    assert [ok for ok, _, _ in calls] == [True, False, False]
    _, artifact, info = calls[0]
    name = prime_task.original.decl_name
    assert name in artifact.dependency_roots and name in info["value_dependencies"]
    assert name not in info["live_dependencies"]
    observe(UPSTREAM, discarded_projection=result.layer, projection_controls=[ok for ok, _, _ in calls])


@pytest.mark.parametrize("finish", [
    "exact @Bool.rec (fun _ => (¬ Nat.Prime 4) → (¬ Nat.Prime 4)) "
    "(fun _ => by decide) (fun _ => by decide) (Classical.choice ⟨true⟩) viaRepair",
    "exact (Classical.choice ⟨fun _ => by decide⟩ : (¬ Nat.Prime 4) → (¬ Nat.Prime 4)) viaRepair",
    "exact @Eq.mp (¬ Nat.Prime 4) (¬ Nat.Prime 4) "
    "(propext ⟨fun _ => by decide, fun _ => by decide⟩) viaRepair",
    "exact And.rec (fun _ _ => by decide) (And.intro viaRepair viaRepair)",
], ids=["bool-rec", "choice", "propext", "and-rec"])
@evidence(6)
def test_f05_lean_constant_eliminator_rejects_three_client_repair(prime_task, finish, monkeypatch):
    client = replace(prime_task.clients[0], finish=finish)
    receipts, verify = [], lean.verify_positive_artifact

    def capture(*args, **kwargs):
        result = verify(*args, **kwargs)
        if kwargs["decl_name"] == client.name:
            receipts.append(result)
        return result

    monkeypatch.setattr(lean, "verify_positive_artifact", capture)
    verdict = evaluate(replace(prime_task, clients=(client, *prime_task.clients[1:])))
    assert verdict.layer == "L5.disabled" and not verdict.installable
    assert len(receipts) == 3
    ok, artifact, info = receipts[0]
    assert ok and prime_task.original.decl_name in artifact.dependency_roots
    assert prime_task.original.decl_name in info["value_dependencies"]
    assert not info["live_dependencies"]
    if "@Bool.rec" in finish:
        assert [success for success, _, _ in receipts] == [True, False, False]
        observe(UPSTREAM, discarded_bool_rec=verdict.layer, bool_rec_installable=verdict.installable)


@evidence(6)
def test_f05_lean_live_fields_and_trailing_arguments():
    def check(target, repair, proof, expected):
        ok, _, info = lean.verify_positive_artifact(
            "", target, proof, prelude_decls=repair, live_dependency="repair")
        assert ok and "repair" in info["value_dependencies"], info
        assert ("repair" in info["live_dependencies"]) is expected, proof

    truth = "theorem repair : True := trivial"
    for finish in ("exact viaRepair", "exact (fun h => h) viaRepair"):
        check("True", truth, "have viaRepair := repair\n" + finish, True)
    either = "theorem repair : True ∨ True := Or.inl trivial"
    check("True", either, "exact Or.elim repair (fun h => h) (fun h => h)", True)
    check("True", either, "exact Or.elim repair (fun _ => trivial) (fun _ => trivial)", False)
    check("False → True", "theorem repair : False → False := fun h => h",
          "intro h; have viaRepair := repair h; exact False.elim viaRepair", True)
    equality = "theorem repair : ∀ a b : Nat, a = b → a = b := fun _ _ h => h"
    check("∀ a b : Nat, a = b → True", equality,
          "intro a b h; exact @Eq.rec Nat a (fun _ _ => True) True.intro b (repair a b h)", False)
    check("∀ a b : Nat, a = b → a = b", equality,
          "intro a b h; exact @Eq.rec Nat a (fun b _ => a = b) (Eq.refl a) b (repair a b h)", True)
    quotient = "noncomputable def repair (q : Quot (@Eq Nat)) := q"
    check("Quot (@Eq Nat) → True", quotient,
          "intro q; exact @Quot.ind Nat (@Eq Nat) (fun _ => True) (fun _ => trivial) (repair q)", False)
    check("Quot (@Eq Nat) → Nat", quotient,
          "intro q; exact @Quot.lift Nat (@Eq Nat) Nat (fun _ => 3) (by intros; rfl) (repair q)", False)
    check("Quot (@Eq Nat) → Nat", quotient,
          "intro q; exact @Quot.lift Nat (@Eq Nat) Nat (fun n => n) (by intros; assumption) (repair q)", True)
    # An arbitrary local major cannot be resolved by either iota or choice.
    for body, live in [("trivial", False), ("h", True)]:
        check("Bool → True", truth,
              "intro b; exact @Bool.rec (fun _ => True → True) (fun _ => trivial) "
              f"(fun h => {body}) b repair", live)
        check("Nat → True", truth,
              "intro n; exact @Nat.rec (fun _ => True → True) (fun _ => trivial) "
              f"(fun _ _ h => {body}) n repair", live)
        check("Quot (@Eq Nat) → True", truth, "intro q; exact @Quot.ind Nat (@Eq Nat) "
              f"(fun _ => True → True) (fun _ h => {body}) q repair", live)
        check("Quot (@Eq Nat) → True", truth, "intro q; exact @Quot.lift Nat (@Eq Nat) "
              f"(True → True) (fun _ h => {body}) (by intros; rfl) q repair", live)


@evidence(6)
def test_f05_lean_theorem_wrapped_choice_and_propext():
    prelude = (
        "theorem repair : True := trivial\n"
        "theorem carrier : Nonempty (True → True) := ⟨fun _ => trivial⟩\n"
        "theorem directions : True ↔ True := ⟨fun h => h, fun _ => trivial⟩\n"
        "theorem transport : True = True := propext directions\n"
        "theorem P : True = True := propext ⟨fun _ => trivial, fun _ => trivial⟩\n"
        "def Q : True = True := P\n"
        "def hidden : True = True := Classical.choice ⟨P⟩\n"
        "theorem nested : Nonempty (True → True) := ⟨fun h => Eq.mpr transport h⟩")
    for proof, live in [
        ("exact Classical.choice carrier repair", False),
        ("exact Eq.mp transport repair", True),
        ("exact Eq.mpr transport repair", False),
        ("exact @Eq.mp True True Q repair", False),
        ("exact @Eq.ndrec Prop True (fun P => P) repair True hidden", False),
        ("exact @Eq.subst Prop (fun P => P) True True hidden repair", False),
        ("have e := transport; exact Eq.mpr e repair", False),
        ("let e := transport; exact Eq.mpr e repair", False),
        ("exact Classical.choice nested repair", False),
    ]:
        ok, _, info = lean.verify_positive_artifact(
            "", "True", proof, prelude_decls=prelude, live_dependency="repair")
        assert ok and "repair" in info["value_dependencies"], info
        assert ("repair" in info["live_dependencies"]) is live, proof


@evidence(9)
def test_n01_lean_raw_dependency_survives_serialization_revocation_and_restart(tmp_path):
    prelude = "theorem unusedHelper : True := True.intro"
    proof = "have viaRepair := unusedHelper\nlet _ := viaRepair\nexact True.intro"
    ok, caller, info = lean.verify_positive_artifact(
        "", "True", proof, decl_name="caller", prelude_decls=prelude, live_dependency="unusedHelper")
    assert ok and "unusedHelper" in caller.dependency_roots and not info["live_dependencies"]
    replay = lean.replay_stored_term("", prelude, "True", info["stored_term"])
    assert replay["ok"] and replay["dependencies"] == caller.dependency_roots
    assert not lean.replay_stored_term("", "", "True", info["stored_term"])["ok"]
    route = ClientRoute("primary", "q", caller.expected_type_digest, (caller.artifact_id,))
    initial = PublishedManifest(1, None, (caller,), (route,))
    tx = manager(tmp_path)
    transaction(tx, check=lambda *_: initial)
    assert tx.current_manifest() == initial

    def reject(stage, _):
        stage.engine.blanket.quarantine("unusedHelper", {})

    transaction(tx, "cut", 1, reject)
    assert not tx.current_manifest().artifacts
    restart = manager(tmp_path)
    assert restart.current_manifest() == PublishedManifest(1, None, (), ())
    store = restart.demand_store([QueryObligation("q", "caller", 0, 5, 5)],
                                 [ClientUse("primary", "q", route.goal_digest, "1", ())])
    assert store.deliver("q", 1, initial) == 0


@pytest.mark.parametrize("explicit_helper", [False, True])
@evidence(7)
def test_f08_transitive_imported_support_blocked(explicit_helper):
    helper = replace(incumbent().artifacts[0], decl_name="helper")
    caller = replace(helper, decl_name="caller", dependency_roots=("helper",))
    support = (caller.artifact_id,) + ((helper.artifact_id,) if explicit_helper else ())
    route = ClientRoute("primary", "query", "target", support)
    manifest = PublishedManifest(1, None, (caller, helper), (route,))
    store = DemandStore([QueryObligation("query", "caller", 0, 10, 5)],
                        [ClientUse("primary", "query", "target", "v0", ())], current_epoch=1)
    assert store.matches(route, manifest.artifacts)
    store.set_blocked({"Imported.lemma"})
    assert not store.matches(route, manifest.artifacts)
    assert store.deliver("query", 1, manifest) == 0 and not store.deliveries
    store.set_blocked(())
    assert store.deliver("query", 1, manifest) == 5


@pytest.mark.parametrize("key", ["primary", "route:primary"])
@evidence(7)
def test_f08_lean_same_epoch_route_quarantine(graph, key):
    rows, jobs = graph
    store = graph_store(rows)
    blanket = FormalBlanket(store)
    blanket.apply_edit(rows, jobs)
    blanket.drain()
    current = blanket.publish()
    assert len(current.routes) == 1
    blanket.quarantine(key)
    assert current.epoch == blanket.epoch and not blanket.publish().routes
    assert not store.matches(current.routes[0], current.artifacts)
    assert store.deliver("q", 1, current) == 0 and not store.deliveries


@evidence(7)
def test_n05_concurrent_views_refresh_paid_query_before_valuation(tmp_path):
    tx = manager(tmp_path)
    transaction(tx, check=lambda *_: incumbent())
    other = manager(tmp_path)
    views = (tx.demand_store(*schedule()), other.demand_store(*schedule()),
             DemandStore(*schedule(), refresh=other.refresh_demand))
    assert all(view.marginal_unlock_value("independent", 1, (), 1) == 9 for view in views)
    assert views[0].deliver("query", 1, tx.current_manifest()) == 9
    assert all(view.marginal_unlock_value("independent", 1, (), 1) == 0 for view in views)
    assert all(view.deliveries["query"].delivery_time == 1 for view in views)


@pytest.mark.parametrize("read_only_first", [False, True])
@evidence(7)
def test_n05_refresh_only_view_cannot_settle_delivery(tmp_path, read_only_first):
    tx = manager(tmp_path)
    transaction(tx, check=lambda *_: incumbent())
    other = manager(tmp_path)
    first = tx.demand_store(*schedule())
    second = DemandStore(*schedule(), refresh=other.refresh_demand)
    if read_only_first:
        with pytest.raises(JournalConflictError, match="Read-only demand view"):
            second.deliver("query", 1, incumbent())
        assert not second.deliveries and not tx.journal.recover().deliveries
    assert first.deliver("query", 1, incumbent()) == 9
    assert second.deliver("query", 1, incumbent()) == 0
    assert first.deliver("query", 1, incumbent()) == 0
    assert second.deliveries == other.journal.recover().deliveries == first.deliveries
    assert len(first.deliveries) == 1


@evidence(9, fault=True)
def test_f10_supersede_quarantined_version_after_intervening_commit(tmp_path):
    from hegel_machine.cognition.m14_contracts import RefutationRecord

    initial = replace(incumbent().artifacts[0], decl_name="a", decl_version="v1")
    tx = manager(tmp_path)
    transaction(tx, check=lambda *_: PublishedManifest(1, None, (initial,), ()))

    def reject(stage, _):
        stage.engine.blanket.quarantine("a", {})

    def repair(name, version):
        replacement = replace(initial, decl_name=name, decl_version=version)
        caller = replace(initial, decl_name=f"use_{name}", dependency_roots=(name,))
        route = ClientRoute(f"route_{name}", f"q_{name}", "target",
                            (replacement.artifact_id, caller.artifact_id))
        old = RefutationRecord("ref", initial.world_id, name, "v1", "old", initial.level_scope,
                                (), None, "refutation")
        return Verdict("ADMITTED", "submission", old, ("proof",), replacement, (caller,), (route,))

    assert transaction(tx, "cut", 1, reject).status == AttemptStatus.REJECTED_WITH_EVIDENCE
    assert not tx.current_manifest().artifacts
    assert transaction(tx, "b", 1, lambda *_: repair("b", "v2")).status == AttemptStatus.INSTALLED
    assert names(tx.current_manifest()) == {"b", "use_b"}
    # The latest bundle no longer names a. A cold restart must recover the full history.
    tx = manager(tmp_path)
    assert transaction(tx, "a", 2, lambda *_: repair("a", "v2")).status == AttemptStatus.INSTALLED
    restarted = manager(tmp_path)
    published = restarted.current_manifest()
    assert published.epoch == 3 and names(published) == {"a", "use_a", "b", "use_b"}
    assert [a.decl_version for a in published.artifacts if a.decl_name == "a"] == ["v2"]
    assert {r.route_id for r in published.routes} == {"route_a", "route_b"}
    assert initial.artifact_id in restarted.engine.blanket._revoked
    assert "a" not in restarted.engine.blanket._revoked
    transaction(restarted, "cut-again", 3, reject)
    with pytest.raises(JournalConflictError, match="fresh version"):
        transaction(restarted, "recycle", 3, lambda *_: repair("a", "v1"))
    assert names(manager(tmp_path).current_manifest()) == {"b", "use_b"}


_NDREC = "@Eq.ndrec Prop {goal} (fun P => P) viaRepair {goal} {h}"
_SUBST = "@Eq.subst Prop (fun P => P) {goal} {goal} {h} viaRepair"


@evidence(6)
@pytest.mark.parametrize("transport", [
    _NDREC, _SUBST, "@Eq.mp {goal} {goal} {h} viaRepair", "@cast {goal} {goal} {h} viaRepair",
], ids=["ndrec", "subst", "mp", "cast"])
@pytest.mark.parametrize("binder, live", [
    ("have", False), ("let", False), ("have", True),
], ids=["have-discarded", "let-discarded", "have-identity"])
def test_f05_lean_locally_bound_proposition_transport(prime_task, transport, binder, live):
    first, *rest = prime_task.clients
    goal = f"({first.goal})"
    direction = "fun h => h" if live else "fun _ => by decide"
    finish = (f"{binder} e := (propext ⟨{direction}, {direction}⟩ : {goal} = {goal})\n"
              "exact " + transport.format(goal=goal, h="e"))
    verdict = evaluate(replace(prime_task, clients=(replace(first, finish=finish), *rest)))
    if live:
        assert verdict.installable
        assert len(verdict.clients) == len(verdict.routes) == 3
    else:
        assert verdict.layer == "L5.disabled" and not verdict.installable


@evidence(6)
@pytest.mark.parametrize("transport", [
    "Eq.mp (Eq.symm {h}) viaRepair",
    "cast {h} viaRepair",
    "cast (Eq.trans {h} (Eq.symm {h})) viaRepair",
    "@Eq.rec Prop {goal} (fun P _ => P) viaRepair {goal} {h}",
    "Eq.mpr (Classical.choice (Nonempty.intro {h})) viaRepair",
    _NDREC,
    _SUBST,
    "@Eq.recOn Prop {goal} (fun P _ => P) {goal} {h} viaRepair",
    "@Eq.ndrecOn Prop {goal} (fun P => P) {goal} {h} viaRepair",
    _NDREC.replace("{h}", "(Eq.symm {h})"),
    _SUBST.replace("{h}", "(Eq.symm {h})"),
], ids=["symmetric", "cast", "transitive", "recursor", "choice",
        "ndrec", "subst", "recOn", "ndrecOn", "ndrec-symm", "subst-symm"])
def test_f05_lean_discarded_proposition_transport(prime_task, transport):
    first, *rest = prime_task.clients
    goal = f"({first.goal})"
    h = f"(propext ⟨fun _ => by decide, fun _ => by decide⟩ : {goal} = {goal})"
    finish = "exact " + transport.format(h=h, goal=goal)
    task = replace(prime_task, clients=(replace(first, finish=finish), *rest))
    assert evaluate(task).layer == "L5.disabled"


@evidence(6)
@pytest.mark.parametrize("transport", [_NDREC, _SUBST], ids=["ndrec", "subst"])
def test_f05_lean_genuine_proposition_transport(prime_task, transport):
    first, *rest = prime_task.clients
    h = "(propext ⟨fun h => h, fun h => h⟩)"
    finish = "exact " + transport.format(goal=f"({first.goal})", h=h)
    verdict = evaluate(replace(prime_task, clients=(replace(first, finish=finish), *rest)))
    assert verdict.installable
    assert len(verdict.clients) == len(verdict.routes) == 3


@evidence(6)
def test_f05_lean_genuine_symmetric_cast_preserves_all_clients(prime_task):
    finish = "exact cast (Eq.symm (propext ⟨fun h => h, fun h => h⟩)) viaRepair"
    clients = tuple(replace(client, finish=finish) for client in prime_task.clients)
    verdict = evaluate(replace(prime_task, clients=clients))
    assert verdict.installable
    assert len(verdict.clients) == len(verdict.routes) == 3


@evidence(9)
def test_f9_lean_user_m14claim_quarantine_survives_recovery(tmp_path):
    header = "theorem M14Claim : Nat.succ 0 ≠ 0 := Nat.succ_ne_zero 0"
    target = "Nat.succ 0 ≠ 0"
    source = f"theorem caller : {target} := M14Claim"
    receipt = lean.check_source_declaration(header, "", source, "caller", target)
    assert receipt["ok"] and "M14Claim" in receipt["local_identities"]
    goal = oracle.OracleGoal(source, target, receipt["stored_term"], "v1", header=header)
    caller, = oracle.reference_k({"caller": goal}, (), {}).artifacts
    assert {"M14Claim", "Nat.succ_ne_zero"} <= set(caller.dependency_roots)
    route = ClientRoute("route", "query", caller.expected_type_digest, (caller.artifact_id,))
    published = PublishedManifest(1, None, (caller,), (route,))
    queries = [QueryObligation("query", "caller", 0, 5, 9)]
    uses = [ClientUse("route", "query", route.goal_digest, "v1", ())]
    control = DemandStore(queries, uses, current_epoch=published.epoch)
    assert control.deliver("query", 1, published) == 9
    tx = manager(tmp_path)
    installed = transaction(tx, check=lambda stage, proposed: published)
    assert installed.status == AttemptStatus.INSTALLED
    assert tx.current_manifest().routes == (route,)

    def quarantine(stage, proposed):
        stage.engine.blanket.quarantine("Nat.succ_ne_zero", {})
        return None

    rejected = transaction(tx, "quarantine", 1, check=quarantine)
    assert rejected.status == AttemptStatus.REJECTED_WITH_EVIDENCE
    for mirror_only in (False, True):
        if mirror_only:
            shutil.rmtree(tx.journal.primary)
        recovered = manager(tmp_path)
        outcome = recovered.journal.recover().outcomes["quarantine"]
        assert outcome["evidence"]["cuts"] == ["Nat.succ_ne_zero"]
        assert recovered.current_manifest().routes == ()
        assert recovered.demand_store(queries, uses).deliver("query", 1, published) == 0
