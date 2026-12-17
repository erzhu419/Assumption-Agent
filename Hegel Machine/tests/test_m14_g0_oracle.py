"""Independent regression probes for certificate identity and publication order."""

from dataclasses import replace

import pytest

from m14_run_g0_manifest import evidence

from hegel_machine.cognition import m14_lean_kernel as lean, m14_oracle as oracle
from hegel_machine.cognition.m13_contracts import MeasurementReceipt
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m14_admission import Resources, ValidationPlan
from hegel_machine.cognition.m14_contracts import (
    CertifiedArtifact, ClientRoute, DeclKind, LevelScope, PublishedManifest, QueryObligation,
    RefutationRecord, SoundnessContradictionError, TxState, UnauthorizedReplayError,
)
from hegel_machine.cognition.m14_demand_store import ClientUse, DemandStore
from hegel_machine.cognition.m14_formal_blanket import FormalBlanket, StoredCheck
from hegel_machine.cognition.m14_index_adapter import StaleQueueHeadError
from hegel_machine.cognition.m14_journal import Journal
from hegel_machine.cognition.m14_privacy_ledger import PrivacyLedger, Tariff
from hegel_machine.cognition.m14_tx_manager import TransactionManager


@evidence(2)
def test_f2_lean_contradiction_before_and_after_publication():
    """F02. Inject a contradictory receipt under another name and version."""
    jobs = {n: StoredCheck(f"theorem {n} : True := trivial", "True", "trivial", "v1")
            for n in ("firstProof", "anotherProof")}
    metadata = {n: lean.extract_declaration_deps("", job.source, n) for n, job in jobs.items()}
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(metadata, jobs)
    assert blanket.drain() == 2
    artifacts = blanket.publish().artifacts
    assert len(artifacts) == 2
    positive = artifacts[0]
    conflict = RefutationRecord("ref", positive.world_id, "oldConjecture", "v0",
                                positive.expected_type_digest, positive.level_scope, (), None, "neg")
    blanket.record(replace(conflict, refutation_id="different-world", world_id="elsewhere"))
    blanket.record(replace(conflict, refutation_id="different-digest", decl_name=positive.decl_name,
                           decl_version=positive.decl_version, target_digest="prior-definition"))
    assert blanket.publish().artifacts == artifacts
    with pytest.raises(SoundnessContradictionError):
        blanket.record(conflict)
    assert not blanket.publish().artifacts
    assert conflict in blanket.refutations

    other = FormalBlanket(DemandStore())
    other.record(conflict)
    other.apply_edit(metadata, jobs)
    with pytest.raises(SoundnessContradictionError):
        other.drain()
    assert not other.publish().artifacts


@evidence(4)
def test_f4_lean_pending_parent_before_new_dependent():
    """F06. The lexicographically first job depends on an older pending job."""
    z, a = "theorem z : True := trivial", "theorem a : True := z"
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit({"z": lean.extract_declaration_deps("", z, "z")},
                       {"z": StoredCheck(z, "True", "trivial", "1")})
    old = blanket.index.head
    blanket.apply_edit({"a": lean.extract_declaration_deps("", z + "\n" + a, "a")},
                       {"a": StoredCheck(a, "True", "z", "1")})
    assert blanket.index.head.name == "z"
    assert blanket.index.head.priority > old.priority
    with pytest.raises(StaleQueueHeadError):
        blanket.index.drain_one(old, lambda _: True)
    assert blanket.drain() == 2
    assert blanket.index.head is None
    reference = oracle.reference_k({}, [{"z": oracle.OracleGoal(z, "True", "trivial", "1")},
                                        {"a": oracle.OracleGoal(a, "True", "z", "1", ("z",))}], {})
    assert {a.decl_name for a in reference.artifacts} == {"a", "z"}
    oracle.audit_unlimited_drain(blanket.publish(), reference)


@evidence(5)
def test_f5_lean_parent_source_must_match_stored_term():
    """F07. A source claiming one cannot supply children of a certified two."""
    x = oracle.OracleGoal("noncomputable def x : Nat := 1", "Nat", "2", "1")
    child = oracle.OracleGoal("theorem child : x = 1 := rfl", "x = 1", "@rfl Nat x", "1", ("x",))
    descendant = oracle.OracleGoal("theorem descendant : x = 1 := child", "x = 1",
                                   "child", "1", ("x", "child"))
    base = {"x": x, "child": child, "descendant": descendant}
    assert lean.replay_stored_term("", "", x.target, x.term)["ok"]
    coherent = oracle.reference_k(base, [{"x": replace(x, term="1")}], {})
    assert {a.decl_name for a in coherent.artifacts} == set(base)
    assert not oracle.reference_k(base, [], {}).artifacts


@evidence(5)
def test_f5_oracle_rejects_bool_integer_aliases():
    """F13. Constructor validation and cold comparison are independent defenses."""
    artifact = CertifiedArtifact("world", "p", "v1", DeclKind.THEOREM_PROP, "target", (),
                                 LevelScope.MONOMORPHIC, (), "trust", "proof", "body", "env", ())
    route = ClientRoute("route", "query", "target", (artifact.artifact_id,))
    for value in (1, True):
        with pytest.raises(TypeError):
            replace(artifact, decl_version=value)
        with pytest.raises(TypeError):
            replace(artifact, dependency_roots=(value,))
    with pytest.raises(TypeError):
        replace(route, active=1)
    with pytest.raises(TypeError):
        PublishedManifest(True, None, (), ())
    with pytest.raises(TypeError):
        PublishedManifest(1, False, (), ())
    with pytest.raises(TypeError):
        QueryObligation("q", "target", 0, 1, True)

    # Deliberately corrupt frozen records as if received from an obsolete decoder.
    first, second = replace(artifact), replace(artifact)
    object.__setattr__(first, "decl_version", 1)
    object.__setattr__(second, "decl_version", True)
    assert first == second and first.artifact_id != second.artifact_id
    authorized = PublishedManifest(1, None, (first,), ())
    forged = PublishedManifest(1, None, (second,), ())
    original = PublishedManifest(1, None, (artifact,), (route,))
    swapped = replace(original, routes=(replace(route),))
    object.__setattr__(swapped.routes[0], "active", 1)
    assert swapped.routes == original.routes
    for audit in (oracle.audit_finite_budget, oracle.audit_unlimited_drain):
        with pytest.raises(oracle.PublicationFault, match="Stale body"):
            audit(forged, authorized)
        with pytest.raises(oracle.PublicationFault, match="Unauthorized active route"):
            audit(swapped, original)


@evidence(8)
def test_f8_replay_rejects_bool_integer_aliases():
    """F13. A replay must preserve canonical public bytes at every depth."""
    ledger = PrivacyLedger(Tariff(1, 1, 1))
    physical = MeasurementReceipt("first", "protocol", "sensor", 1, 1, "trial", "reset", "path",
                                  0, None, (), {"actions": [{"value": 1}]}, {}, None, 0, False)
    ledger.append(physical, Resources(0, 1, 0, 0), event_id="first", content_hash=physical.digest())
    replay = replace(physical, receipt_id="second", replay_ancestry="first",
                     public_view={"actions": [{"value": True}]})
    assert physical.public_view == replay.public_view
    with pytest.raises(UnauthorizedReplayError, match="Conflicting"):
        ledger.append(replay, Resources(0, 0, 0, 0), event_id="second", content_hash=replay.digest())
    assert ledger.reconcile(1, 1) == (1, 1)


def blanket_inputs(goals):
    """Give extraction the authorized source without supplying cuts to the scheduler."""
    metadata, jobs = {}, {}
    for name, g in goals.items():
        if g is None:
            metadata[name] = None
            continue
        source = "\n".join([*(goals[p].source for p in g.cut), g.source])
        metadata[name] = lean.extract_declaration_deps(g.header, source, name)
        jobs[name] = StoredCheck(g.source, g.target, g.term, g.version, g.header, g.world_id)
    return metadata, jobs


def compare_publications(goals):
    """Build the blanket from extracted source and the oracle from authorized goals."""
    metadata, jobs = blanket_inputs(goals)
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(metadata, jobs)
    assert blanket.drain() == len(goals)
    published = blanket.publish()
    reference = oracle.reference_k({}, [goals], {})
    oracle.audit_unlimited_drain(published, reference)
    return metadata, published, reference


@pytest.mark.parametrize("change", ["local-definition", "higher-instance"])
@evidence(5)
def test_f07_n02_parent_identity_in_exact_child_environment(change):
    if change == "local-definition":
        before = "noncomputable def k : Nat := 1"
        after = "noncomputable def k : Nat := 2"
        rhs, term = "k", "k"
    else:
        before = "noncomputable instance (priority := 2000) first : Inhabited Nat := ⟨1⟩"
        after = before + "\nnoncomputable instance (priority := 3000) higher : Inhabited Nat := ⟨2⟩"
        rhs, term = "default", "(default : Nat)"
    parent = oracle.OracleGoal(f"noncomputable def x : Nat := {rhs}", "Nat", term, "1", header=before)
    child = oracle.OracleGoal("theorem child : x = 2 := @Eq.refl Nat x", "x = 2",
                              "@Eq.refl Nat x", "1", ("x",), after)
    # Both declarations are checkable. Only the changed header enables this child.
    prior = lean.replay_stored_term(before, parent.source, child.target, child.term)
    assert not prior["ok"] and prior["reason"] == "lean_rejected"
    replay = lean.replay_stored_term(after, parent.source, child.target, child.term, predecessors=("x",))
    assert replay["ok"], replay
    _, published, reference = compare_publications({"x": parent, "child": child})
    for result in (published, reference):
        assert [a.decl_name for a in result.artifacts] == ["x"]
        original, observed = result.artifacts[0], replay["predecessors"]["x"]
        assert original.expected_type_digest == observed["target_digest"]
        assert original.checked_term_digest != observed["checked_term_digest"]
        assert (original.body_digest == observed["body_digest"]) == (change == "local-definition")
    if change == "local-definition":
        assert {"x", "k"} <= replay["body_context"].keys()


@evidence(5)
def test_n03_canonical_parent_order_and_unlimited_parity():
    goals = {n: oracle.OracleGoal(f"theorem {n} : True := True.intro", "True", "True.intro", "1")
             for n in ("z", "a")}
    goals["child"] = oracle.OracleGoal("theorem child : True ∧ True := And.intro z a",
                                       "True ∧ True", "And.intro z a", "1", ("z", "a"))
    _, published, reference = compare_publications(goals)
    assert [a.decl_name for a in published.artifacts] == ["a", "child", "z"]
    left, right = published.artifacts[1], reference.artifacts[1]
    expected = lean._environment_digest("", goals["a"].source + "\n" + goals["z"].source)
    assert left.env_digest == right.env_digest == expected
    assert left.artifact_id == right.artifact_id
    assert published.digest == reference.digest


@evidence(4)
def test_n03_least_ready_parent_and_cycle_rejection():
    from graphlib import CycleError
    from hegel_machine.cognition.m14_contracts import canonical_topo_order

    deps = {"z": (), "a": ("b",), "b": ("Imported.name",)}
    assert canonical_topo_order(deps, deps) == ("b", "a", "z")
    with pytest.raises(CycleError):
        canonical_topo_order(deps, dict(deps, b=("a",)))


@evidence(2)
def test_n07_proof_valued_def_has_same_kind_in_extraction_replay_and_publication():
    goal = oracle.OracleGoal("def p : True := True.intro", "True", "True.intro", "1")
    metadata, published, reference = compare_publications({"p": goal})
    replay = lean.replay_stored_term("", "", goal.target, goal.term, decl_kind=metadata["p"].decl_kind)
    assert replay["ok"] and replay["is_prop"]
    assert metadata["p"].decl_kind == replay["decl_kind"] == DeclKind.DEF_PROP
    assert published.artifacts[0].decl_kind == reference.artifacts[0].decl_kind == DeclKind.DEF_PROP
    assert published.artifacts[0].checked_term_digest == replay["checked_term_digest"]


def serialized_goal(name, source, target, *, version="v1", header="", parents=None):
    parents = parents or {}
    prelude = "\n".join(g.source for g in parents.values())
    checked = lean.check_source_declaration(header, prelude, source, name, target)
    assert checked["ok"], checked
    goal = oracle.OracleGoal(source, target, checked["stored_term"], version, tuple(parents), header)
    return goal, checked["target_digest"]


@pytest.mark.parametrize(("k", "x"), [("k", "x"), ("z_k", "a_x")])
@evidence(5)
def test_p0_2_transitive_workspace_header_identity_after_edit(k, x):
    first, _ = serialized_goal(k, f"noncomputable def {k} : Nat := 1", "Nat")
    header = first.source + f"\nnoncomputable def helper : Nat := {k}"
    parent, _ = serialized_goal(x, f"noncomputable def {x} : Nat := helper", "Nat", header=header)
    child, digest = serialized_goal("child", f"theorem child : {x} = 1 := @Eq.refl Nat {x}",
                                    f"{x} = 1", header=header, parents={x: parent})
    goals = {k: first, x: parent, "child": child}
    routes = {"primary": oracle.OracleRoute("q", "child", "v1", digest)}
    store = DemandStore([QueryObligation("q", "child", 0, 10, 5)],
                        [ClientUse("primary", "q", digest, "v1", ())])
    blanket = FormalBlanket(store)
    metadata, jobs = blanket_inputs(goals)
    assert all({k, "helper"} <= set(metadata[n].header_deps) for n in (x, "child"))
    blanket.apply_edit(metadata, jobs)
    assert blanket.index.head.name == k
    assert blanket.drain() == 3
    initial = blanket.publish()
    assert {a.decl_name for a in initial.artifacts} == goals.keys()
    assert len(initial.routes) == 1 and store.matches(initial.routes[0], initial.artifacts)
    reference = oracle.reference_k({}, [goals], routes)
    oracle.audit_unlimited_drain(initial, reference)
    assert initial.digest == reference.digest

    second, _ = serialized_goal(k, f"noncomputable def {k} : Nat := 2", "Nat", version="v2")
    edit = {k: second}
    assert blanket.apply_edit(*blanket_inputs(edit)) == goals.keys()
    assert not blanket.publish(0).artifacts
    assert blanket.drain() == 3
    current = blanket.publish()
    reference = oracle.reference_k({}, [goals, edit], routes)
    oracle.audit_unlimited_drain(current, reference)
    assert current.digest == reference.digest
    assert [(a.decl_name, a.decl_version) for a in current.artifacts] == [(k, "v2")]
    assert not current.routes and store.deliver("q", 1, current) == 0
    assert store.deliver("q", 1, initial) == 0 and not store.deliveries


@evidence(5)
def test_p0_2_header_deletion_and_readdition_cascade_through_explicit_cut():
    root = oracle.OracleGoal("theorem z : True := True.intro", "True", "True.intro", "1")
    goals = {
        "z": root,
        "middle": oracle.OracleGoal("theorem middle : True := z", "True", "z", "1", header=root.source),
        # The authorized source cut is required even though this term omits the middle declaration.
        "child": oracle.OracleGoal("theorem child : True := trivial", "True", "trivial", "1",
                                   ("middle",), root.source),
    }
    rows, jobs = blanket_inputs(goals)
    jobs["child"] = replace(jobs["child"], cut=("middle",))
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(rows, jobs)
    assert "middle" in blanket.forward["child"]
    blanket.drain()
    assert len(blanket.publish().artifacts) == 3
    log = [goals]
    for replacement, expected in [(None, set()), (replace(root, world_id="other"), {"z"}),
                                  (root, set(goals))]:
        edit = {"z": replacement}
        log.append(edit)
        blanket.apply_edit(*blanket_inputs(edit))
        blanket.drain()
        published = blanket.publish()
        reference = oracle.reference_k({}, log, {})
        assert {a.decl_name for a in published.artifacts} == expected
        oracle.audit_unlimited_drain(published, reference)
        assert published.digest == reference.digest


@evidence(9)
def test_p0_3_imported_support_behind_header_is_a_durable_cut(tmp_path):
    imported = "Nat.succ_ne_zero"
    header = "theorem helper : Nat.succ 0 ≠ 0 := Nat.succ_ne_zero 0"
    goal, digest = serialized_goal("caller", "theorem caller : Nat.succ 0 ≠ 0 := helper",
                                   "Nat.succ 0 ≠ 0", header=header)
    schedule = ([QueryObligation("q", "caller", 0, 10, 7)],
                [ClientUse("primary", "q", digest, "v1", ())])
    store = DemandStore(*schedule)
    blanket = FormalBlanket(store)
    metadata, jobs = blanket_inputs({"caller": goal})
    assert "helper" in metadata["caller"].header_deps
    assert imported in metadata["caller"].external_deps
    blanket.apply_edit(metadata, jobs)
    assert blanket.drain() == 1
    initial = blanket.publish()
    assert len(initial.routes) == len(initial.artifacts) == 1
    assert {"helper", imported} <= set(initial.artifacts[0].dependency_roots)
    assert store.matches(initial.routes[0], initial.artifacts)
    blanket.quarantine(imported)
    assert not blanket.publish().routes
    assert not store.matches(initial.routes[0], initial.artifacts)
    assert store.deliver("q", 1, initial) == 0

    plan = ValidationPlan((1,), (), 0, 0, 20)

    def manager():
        journal = Journal(tmp_path / "worktree", mirror=tmp_path / "archive")
        return TransactionManager(journal, Hegel2DHybridEngine(), plan.caps + plan.caps, Tariff(1, 1, 1))

    def reject(stage, _):
        stage.engine.blanket.quarantine(imported, {})

    tx = manager()
    tx.execute("publish", "caller", 0, plan, 7, lambda _: None, lambda *_: initial)
    assert tx.current_manifest() == initial
    tx.execute("reject", "caller", 1, plan, 7, lambda _: None, reject)
    assert not tx.current_manifest().routes
    for mirror_only in (False, True):
        if mirror_only:
            tx.journal.primary.rename(tmp_path / "lost")
        restart = manager()
        state = restart.journal.recover()
        assert state.states["reject"] == TxState.ABORTED
        assert state.outcomes["reject"]["evidence"]["cuts"] == [imported]
        current = restart.current_manifest()
        assert not current.artifacts and not current.routes
        recovered = restart.demand_store(*schedule)
        assert recovered.deliver("q", 1, initial) == recovered.deliver("q", 1, current) == 0
        assert not restart.journal.recover().deliveries


@evidence(5)
def test_transitive_replay_follows_current_parent_after_helper_switch():
    helpers = {n: oracle.OracleGoal(f"theorem {n} : True := True.intro", "True", "True.intro", "1")
               for n in ("a", "b")}
    parent = oracle.OracleGoal("theorem parent : True := a", "True", "a", "1", ("a",))
    child = oracle.OracleGoal("theorem child : True := parent", "True", "parent", "1", ("parent",))
    goals = dict(helpers, parent=parent, child=child)
    rows, jobs = blanket_inputs(dict(helpers, parent=parent))
    source = "\n".join(g.source for g in goals.values())
    rows["child"] = lean.extract_declaration_deps("", source, "child")
    jobs["child"] = StoredCheck(child.source, child.target, child.term, child.version)
    assert {"a", "parent"} <= set(rows["child"].raw_value_edges)
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(rows, jobs)
    blanket.drain()
    assert blanket.publish().digest == oracle.reference_k({}, [goals], {}).digest

    edit = {"parent": oracle.OracleGoal("theorem parent : True := b", "True", "b", "2", ("b",))}
    updated, work = blanket_inputs(dict(helpers, **edit))
    impacted = blanket.apply_edit({"parent": updated["parent"]}, {"parent": work["parent"]})
    assert impacted == {"parent", "child"} and blanket.drain() == 2
    actual, reference = blanket.publish(), oracle.reference_k({}, [goals, edit], {})
    oracle.audit_unlimited_drain(actual, reference)
    assert actual.digest == reference.digest
    roots = next(a.dependency_roots for a in actual.artifacts if a.decl_name == "child")
    assert {"parent", "b"} <= set(roots) and "a" not in roots
    assert "child" not in blanket.apply_edit({"a": None})


@evidence(5)
def test_p0_4_source_only_ascription_preserves_automatic_cut():
    goals = {
        "z": oracle.OracleGoal("def z : Prop := True", "Prop", "True", "1"),
        "a": oracle.OracleGoal("theorem a : True := True.intro", "True", "True.intro", "1"),
        "child": oracle.OracleGoal("theorem child : True := (a : z)", "True", "a", "1", ("z", "a")),
    }
    rows, published, reference = compare_publications(goals)
    assert "z" in rows["child"].source_edges and "z" not in rows["child"].raw_value_edges
    assert [a.decl_name for a in published.artifacts] == ["a", "child", "z"]
    assert published.digest == reference.digest


@evidence(4)
def test_p0_4_source_edges_are_scoped_to_resolved_command():
    source = """def z : Prop := True
theorem usesZ : True := (True.intro : z)
theorem y : True := trivial
theorem shadow (z : Nat) : z = z := rfl"""
    for name in ("y", "shadow"):
        row = lean.extract_declaration_deps("", source, name)
        assert not row.source_edges
    row = lean.extract_declaration_deps("def z : Prop := True", "theorem y : True := (True.intro : z)", "y")
    assert "z" in row.header_deps and "z" not in row.source_edges


@pytest.mark.parametrize("alias", ["z", "helper", "nested"])
@evidence(5)
def test_p0_4_erased_ascription_checks_workspace_identity_of_header(alias):
    z = oracle.OracleGoal("def z : Prop := True", "Prop", "True", "1")
    header = z.source + ("\ndef helper : Prop := z" if alias == "helper" else "")
    if alias == "nested":
        header += "\ntheorem helper : True := (True.intro : z)"
        child = oracle.OracleGoal("theorem y : True := helper", "True", "helper", "1", header=header)
    else:
        child = oracle.OracleGoal(f"theorem y : True := (True.intro : {alias})", "True", "True.intro", "1",
                                  header=header)
    changed = oracle.OracleGoal("def z : Prop := False", "Prop", "False", "2")
    blanket = FormalBlanket(DemandStore())
    log = []
    for edit, expected in [({"z": z, "y": child}, {"z", "y"}),
                           ({"z": changed}, {"z"}), ({"z": None}, set())]:
        log.append(edit)
        blanket.apply_edit(*blanket_inputs(edit))
        blanket.drain()
        published = blanket.publish()
        reference = oracle.reference_k({}, log, {})
        oracle.audit_unlimited_drain(published, reference)
        assert published.digest == reference.digest
        assert {a.decl_name for a in published.artifacts} == expected
        for artifact in published.artifacts:
            if artifact.decl_name == "y":
                assert "z" not in artifact.dependency_roots
                assert ("helper" in artifact.dependency_roots) == (alias == "nested")


@evidence(5)
def test_p0_7_universe_parameter_renaming_matches_oracle():
    goal = oracle.OracleGoal("theorem x : ∀ α : Type u, True := fun _ => True.intro",
                             "∀ α : Type v, True", "fun (_ : Type v) => True.intro", "1",
                             header="universe u v")
    metadata, published, reference = compare_publications({"x": goal})
    assert metadata["x"].level_params == ("u",)
    assert len(published.artifacts) == len(reference.artifacts) == 1
    assert published.artifacts[0].level_params == ("v",)
    assert published.artifacts[0].artifact_id == reference.artifacts[0].artifact_id
    assert published.digest == reference.digest


@pytest.mark.parametrize("second_type", ["Type u", "Type"])
@evidence(5)
def test_p0_7_universe_merge_and_specialization_still_rejected(second_type):
    goal = oracle.OracleGoal("theorem x : ∀ (A : Type u) (B : Type v), True := fun _ _ => True.intro",
                             f"∀ (A : Type u) (B : {second_type}), True",
                             f"fun (_ : Type u) (_ : {second_type}) => True.intro", "1",
                             header="universe u v")
    _, published, reference = compare_publications({"x": goal})
    assert not published.artifacts and not reference.artifacts


@evidence(2)
def test_custom_boundary_wrappers_preserve_user_m14tagged():
    source = lean._world("theorem M14Tagged : True := True.intro", "")
    source += """def d := BprrV2.Expected (BprrV2.ConclTag True)
def p := BprrV2.Expected False
def c := BprrV2.Expected True
#bprrCheckBoundary d p c
"""
    source += lean._expected("M14Goal", "True")
    # Request all three wrappers so their exclusion requires harness registration.
    source += "#bprrReplayStoredTerm M14Goal [d, p, c] theorem_prop M14Tagged\n"
    receipt = lean._check(source, 35)
    assert receipt["ok"], receipt
    assert receipt["decl_kind"] == DeclKind.THEOREM_PROP
    for field in ("value_dependencies", "dependencies", "local_identities"):
        assert "M14Tagged" in receipt[field]
        assert {"d", "p", "c"}.isdisjoint(receipt[field])
    assert not receipt["predecessors"]


@evidence(5)
def test_user_m14claim_keeps_transitive_roots_and_local_identity():
    header = "theorem M14Claim : Nat.succ 0 ≠ 0 := Nat.succ_ne_zero 0"
    target = "Nat.succ 0 ≠ 0"
    source = lean.check_source_declaration(
        header, "", "theorem caller : Nat.succ 0 ≠ 0 := M14Claim", "caller", target)
    assert source["ok"]
    replay = lean.replay_stored_term(header, "", target, source["stored_term"])
    assert replay["ok"]
    for receipt in (source, replay):
        assert {"M14Claim", "Nat.succ_ne_zero"} <= set(receipt["dependencies"])
        assert "M14Claim" in receipt["local_identities"]
    assert source["local_identities"]["M14Claim"] == replay["local_identities"]["M14Claim"]


def _assert_drain_parity(blanket, edits, names):
    blanket.drain()
    published = blanket.publish()
    reference = oracle.reference_k({}, edits, {})
    oracle.audit_unlimited_drain(published, reference)
    assert [a.decl_name for a in published.artifacts] == names
    assert [a.env_digest for a in published.artifacts] == [a.env_digest for a in reference.artifacts]
    assert published.digest == reference.digest


@evidence(5)
def test_user_m14claim_workspace_edit_rejects_stale_header():
    claim, _ = serialized_goal("M14Claim", "noncomputable def M14Claim : Nat := 1", "Nat")
    x, _ = serialized_goal("x", "noncomputable def x : Nat := M14Claim", "Nat", header=claim.source)
    goals = {"M14Claim": claim, "x": x}
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(*blanket_inputs(goals))
    _assert_drain_parity(blanket, [goals], ["M14Claim", "x"])

    changed, _ = serialized_goal("M14Claim", "noncomputable def M14Claim : Nat := 2", "Nat",
                                 version="v2")
    edit = {"M14Claim": changed}
    blanket.apply_edit(*blanket_inputs(edit))
    _assert_drain_parity(blanket, [goals, edit], ["M14Claim"])


@evidence(4)
@pytest.mark.parametrize("proof", ["True.intro", "foo"])
def test_dotted_theorem_is_not_an_auxiliary(proof):
    foo, _ = serialized_goal("foo", "theorem foo : True := True.intro", "True")
    parents = {"foo": foo} if proof == "foo" else {}
    bar, _ = serialized_goal("foo.bar", f"theorem foo.bar : True := {proof}", "True", parents=parents)
    goals = {"foo": foo, "foo.bar": bar}
    file_source = f"{foo.source}\n{bar.source}"
    metadata = {n: lean.extract_declaration_deps("", file_source, n) for n in goals}
    assert "foo.bar" not in metadata["foo"].value_edges
    assert ("foo" in metadata["foo.bar"].value_edges) == (proof == "foo")
    jobs = {n: StoredCheck(g.source, g.target, g.term, g.version, cut=g.cut) for n, g in goals.items()}
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(metadata, jobs)
    _assert_drain_parity(blanket, [goals], ["foo", "foo.bar"])


@evidence(4)
def test_internal_looking_user_theorems_do_not_create_reverse_edges():
    goals = {"foo": oracle.OracleGoal("theorem foo : True := True.intro", "True", "True.intro", "1")}
    children = ("foo.proof_1", "foo.match_1", "foo._helper")
    for name in children:
        goals[name] = oracle.OracleGoal(f"theorem {name} : True := foo", "True", "foo", "1", ("foo",))
    source = "\n".join(goal.source for goal in goals.values())
    metadata = {n: lean.extract_declaration_deps("", source, n) for n in goals}
    assert set(children).isdisjoint(metadata["foo"].value_edges)
    assert all("foo" in metadata[n].value_edges for n in children)
    jobs = {n: StoredCheck(g.source, g.target, g.term, g.version, cut=g.cut) for n, g in goals.items()}
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(metadata, jobs)
    _assert_drain_parity(blanket, [goals], sorted(goals))


@evidence(4)
def test_compilation_stage_edges_require_generated_definitions():
    stages = {"datum._cstage1", "datum._cstage2"}
    compiled = lean.extract_declaration_deps("", "def datum : Nat := 1", "datum")
    assert stages <= set(compiled.value_edges)
    source = """noncomputable def datum : Nat := 1
unsafe def datum._cstage1 : Nat := 0
theorem datum._cstage2 : datum = 1 := rfl"""
    assert stages.isdisjoint(lean.extract_declaration_deps("", source, "datum").value_edges)


@evidence(4)
def test_equation_suffixes_do_not_make_user_theorems_auxiliaries():
    goals = {"foo": oracle.OracleGoal("theorem foo : True := True.intro", "True", "True.intro", "1")}
    suffixes = ("eq_def", "eq_unfold", "eq_1")
    for suffix in suffixes:
        name = f"foo.{suffix}"
        goals[name] = oracle.OracleGoal(f"theorem {name} : True := foo", "True", "foo", "1", ("foo",))
    source = "\n".join(goal.source for goal in goals.values())
    # Lean 4.15 reserves these names for safe definitions. Install kernel-checked
    # copies in the extraction environment and replay the independent sources separately.
    source += """
def bar : Nat := 1
theorem unrelated : 1 = 1 := rfl
run_meta do
  for (name, src) in [(`bar.eq_def, `foo), (`bar.eq_1, `foo), (`bar.eq_unfold, `unrelated)] do
    let .thmInfo t ← Lean.getConstInfo src | throwError "expected a theorem"
    Lean.addDecl (.thmDecl { t with name, all := [name] })"""
    # Avoid compiler-generated unsafe helpers during kernel replay.
    goals["bar"] = oracle.OracleGoal("noncomputable def bar : Nat := 1", "Nat", "1", "1")
    goals["bar.eq_def"] = oracle.OracleGoal("theorem bar.eq_def : True := True.intro",
                                            "True", "True.intro", "1")
    metadata = {n: lean.extract_declaration_deps("", source, n) for n in goals}
    for root in ("foo", "bar"):
        assert {f"{root}.{s}" for s in suffixes}.isdisjoint(metadata[root].value_edges)
    assert all("foo" in metadata[f"foo.{s}"].value_edges for s in suffixes)
    jobs = {n: StoredCheck(g.source, g.target, g.term, g.version, cut=g.cut) for n, g in goals.items()}
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(metadata, jobs)
    _assert_drain_parity(blanket, [goals], sorted(goals))


@evidence(4)
def test_recursive_definition_retains_generated_equations():
    source = """def repeatNat : Nat → Nat
  | 0 => 0
  | n + 1 => repeatNat n
def useDef := repeatNat.eq_def
def useUnfold := repeatNat.eq_unfold
def useEq := repeatNat.eq_1"""
    row = lean.extract_declaration_deps("", source, "repeatNat")
    expected = {"repeatNat.eq_def", "repeatNat.eq_unfold", "repeatNat.eq_1", "repeatNat.eq_2"}
    assert expected <= set(row.value_edges)


@evidence(5)
@pytest.mark.parametrize("erased", [False, True], ids=["direct", "erased-ascription"])
def test_transitive_cut_already_declared_in_child_header(erased):
    if erased:
        z, _ = serialized_goal("z", "def z : Prop := True", "Prop")
        parent_source = "theorem parent : True := (True.intro : z)"
        child_source = "theorem child : True := parent"
        target = "True"
    else:
        z, _ = serialized_goal("z", "noncomputable def z : Nat := 1", "Nat")
        parent_source = "noncomputable def parent : Nat := z"
        child_source = "noncomputable def child : Nat := parent"
        target = "Nat"
    parent, _ = serialized_goal("parent", parent_source, target, parents={"z": z})
    child, _ = serialized_goal("child", child_source, target, parents={"parent": parent}, header=z.source)
    goals = {"z": z, "parent": parent, "child": child}
    metadata, jobs = blanket_inputs(goals)
    assert metadata["child"].header_decls == ("z",)
    assert lean.extract_header_decls(child.header) == {"z"}
    if erased:
        assert "z" not in metadata["child"].header_deps
    blanket = FormalBlanket(DemandStore())
    blanket.apply_edit(metadata, jobs)
    _assert_drain_parity(blanket, [goals], ["child", "parent", "z"])

    if not erased:
        changed, _ = serialized_goal("z", "noncomputable def z : Nat := 2", "Nat", version="v2")
        edit = {"z": changed}
        blanket.apply_edit(*blanket_inputs(edit))
        _assert_drain_parity(blanket, [goals, edit], ["parent", "z"])
