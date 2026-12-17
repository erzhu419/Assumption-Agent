"""G0 families 1–3, using real sandboxed Lean 4.15 processes throughout."""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path

import pytest

from m14_run_g0_manifest import evidence, observe

from hegel_machine.cognition import m14_lean_kernel as kernel
from hegel_machine.cognition.m14_contracts import (
    CandidateStatement, CertifiedArtifact, ClientRoute, DeclKind, DomainContractMode,
    LevelScope, LiveDispatchDisabledError, PremiseStatus, PromiseKind, PublishedManifest,
    QueryObligation, RefutationRecord, SemanticDomainContract, SoundnessContradictionError,
    assert_live_llm_allowed,
)
from hegel_machine.cognition.m14_lean_kernel import (
    audit_premise_status, check_same_target_contradiction, extract_declaration_deps,
    host_preflight, replay_stored_term, verify_positive_artifact, verify_whole_refutation,
)


@evidence(10)
def test_pinned_host_and_live_mathlib_canaries():
    manifest = Path(__file__).parents[1] / "docs/architecture/M14_MARCH_MANIFEST.json"
    pins = json.loads(manifest.read_bytes())["toolchain_pins"]
    upstream, wrapper = pins["upstream_mathlib_root"], pins["m14_local_wrapper_root"]
    host = host_preflight()
    assert host["toolchain"] == pins["lean_toolchain"]
    assert host["lean_version"] == pins["lean_version_string"]
    assert host["mathlib_rev"] == upstream["rev"]
    assert host["hashes"] == {
        "lean": pins["lean_bin_sha256"], "lake": pins["lake_bin_sha256"],
        "bwrap": pins["bwrap_bin_sha256"],
        "mathlib_lakefile": upstream["lakefile_lean_sha256"],
        "mathlib_manifest": upstream["lake_manifest_json_sha256"],
        "mathlib_olean": "c9ebbe3498b1fef018c8b3af6ff158c75e9ee2ff757cdb06bc7746ce0193921d",
        "wrapper_lakefile": wrapper["lakefile_toml_sha256"],
        "wrapper_manifest": wrapper["lake_manifest_json_sha256"],
    }
    assert host["canaries"] == {"positive": True, "negative": False}


@evidence(10, fault=True)
def test_f17_preflight_rejects_changed_compiled_mathlib(monkeypatch):
    path = kernel.LEAN_ENV / ".lake/packages/mathlib/.lake/build/lib/Mathlib.olean"
    read = Path.read_bytes

    def simulate_tampering(file):
        return read(file) + (b"changed" if file == path else b"")

    monkeypatch.setattr(Path, "read_bytes", simulate_tampering)
    with pytest.raises(RuntimeError, match="pin mismatch for mathlib_olean"):
        host_preflight()


@evidence(10)
def test_frozen_contracts_and_offline_default(monkeypatch):
    monkeypatch.delenv("M14_ALLOW_LIVE_LLM", raising=False)
    with pytest.raises(LiveDispatchDisabledError):
        assert_live_llm_allowed()
    monkeypatch.setenv("M14_ALLOW_LIVE_LLM", "0")
    with pytest.raises(LiveDispatchDisabledError):
        assert_live_llm_allowed()
    query = QueryObligation("q", "t", 1, 2, 10)
    for time in (1, 2):
        assert replace(query, delivery_time=time, paid=True).paid
    for time in (0, 3, float("nan"), None):
        with pytest.raises(ValueError):
            replace(query, delivery_time=time, paid=True)
    with pytest.raises(FrozenInstanceError):
        query.value = 0
    for mode in DomainContractMode:
        contract = SemanticDomainContract("d", mode)
        assert contract.is_installable == (mode != DomainContractMode.SAMPLED_ONLY)
        assert json.loads(json.dumps(contract.to_dict()))["mode"] == mode.value
    pending = CandidateStatement("id", "w", "p", "1", "", "False", "b", "", "False")
    with pytest.raises(TypeError):
        PublishedManifest(0, 0, (pending,), ())


# Family 1. The two untagged propositions are definitionally equal.
@evidence(1)
def test_erased_equal_boundaries_and_emergency_halt():
    a = audit_premise_status("", "True →", "False → False",
                             inhabit_tactics="exact ⟨True.intro, True.intro⟩")
    b = audit_premise_status("", "True → False →", "False")
    assert a["status"] == PremiseStatus.INHABITED_CERT, a
    assert b["status"] == PremiseStatus.VACUOUS_CERT, b
    assert not a["vacuity"]["ok"] and b["vacuity"]["ok"]
    # Exercise the same-telescope combiner's impossible input with two real
    # successes. No consistent kernel can produce both on one actual telescope.
    with pytest.raises(SoundnessContradictionError):
        kernel._premise_status(b["vacuity"]["ok"], a["inhabitance"]["ok"], covered=False)


@pytest.mark.parametrize("forgery", [
    "True → False → BprrV2.ConclTag False",
    "True → BprrV2.ConclTag (BprrV2.ConclTag (False → False))",
    "True → BprrV2.ConclTag (False → BprrV2.ConclTag False)",
    "BprrV2.ConclTag True → BprrV2.ConclTag (False → False)",
    "True → False → False",
    "True → BprrV2.ConclTag (True → False)",
    "False → BprrV2.ConclTag (False → False)",
    "True → id (BprrV2.ConclTag (False → False))",
])
@evidence(1)
def test_boundary_rejects_forgery(forgery):
    audit = audit_premise_status("", "True →", "False → False", tagged_type=forgery)
    assert audit["status"] == PremiseStatus.UNKNOWN
    assert audit["reason"] == "unknown_scope"
    assert "BPRR_UNKNOWN_SCOPE" in audit["vacuity"]["diagnostic"]


@evidence(1)
def test_dependent_let_and_data_telescope():
    audit = audit_premise_status("", "let n : Nat := 2; ∀ x : Nat, x = n →", "Fin (x + 1)",
                                 inhabit_tactics="exact ⟨2, rfl, True.intro⟩")
    assert audit["status"] == PremiseStatus.INHABITED_CERT, audit
    assert audit["is_def_data"] and not audit["is_prop"]
    bad = audit_premise_status("", "let n : Nat := 2; n = 3 →", "Nat",
                               vacuity_tactics="intro n h; exact (by decide : (2 : Nat) ≠ 3) h")
    assert bad["is_def_data"] and bad["status"] == PremiseStatus.VACUOUS_CERT, bad


@evidence(1)
def test_boundary_preserves_level_positions_and_dependent_witnesses():
    prefix = "∀ (α : Type u) (β : Type v) (x : α), x = x →"
    audit = audit_premise_status("universe u v", prefix, "True",
                                 inhabit_tactics="exact ⟨PUnit, PUnit, PUnit.unit, rfl, trivial⟩")
    assert audit["status"] == PremiseStatus.INHABITED_CERT, audit
    swapped = "∀ (α : Type v) (β : Type u) (x : α), x = x → BprrV2.ConclTag True"
    audit = audit_premise_status("universe u v", prefix, "True", tagged_type=swapped)
    assert audit["status"] == PremiseStatus.UNKNOWN and audit["reason"] == "unknown_scope"


@evidence(1)
def test_explicit_metadata_does_not_move_the_boundary():
    # Inject an actual mdata node, independently of surface syntax optimizations.
    result = kernel._run("""
import BprrV2
set_option stderrAsMessages false
#bprrNonce "0123456789abcdef0123456789abcdef"
open Lean Elab Term
elab "annotated% " e:term : term => do
  return mkAnnotation `testBoundary (← elabTerm e none)
def d := BprrV2.Expected (annotated% (True → BprrV2.ConclTag (False → False)))
def p := BprrV2.Expected (True → False)
def c := BprrV2.Expected (True → False → False)
#bprrCheckBoundary d p c
example : bprrInhabitTarget% d := ⟨True.intro, True.intro⟩
example : (bprrVacuityTarget% d) = (True → False) := rfl
""")
    assert result.ok, result.diagnostic
    assert kernel._line(result.stderr, "BPRR_BOUNDARY_JSON: ") == {
        "is_prop": True, "nonce": "0123456789abcdef0123456789abcdef",
    }


@pytest.mark.parametrize("header,prefix,conclusion,proof", [
    pytest.param("", "∀ x : Nat, x = 0 →", "x ≠ 0 → False", "exact ⟨0, rfl, trivial⟩",
                 id="exercise_6_4_3_style"),
    pytest.param("import Mathlib.GroupTheory.SpecificGroups.Cyclic",
                 "∀ (G : Type) [AddGroup G], Nat.card G = 12 →", "¬ IsAddCyclic G",
                 "exact ⟨ZMod 12, inferInstance, by simp, True.intro⟩", id="cyclic_order_12"),
])
@evidence(1)
def test_negative_consequents_need_positive_witness(header, prefix, conclusion, proof):
    unknown = audit_premise_status(header, prefix, conclusion)
    assert unknown["status"] == PremiseStatus.UNKNOWN and unknown["reason"] == "unproved"
    witness = audit_premise_status(header, prefix, conclusion, inhabit_tactics=proof)
    assert witness["status"] == PremiseStatus.INHABITED_CERT, witness
    assert witness["is_prop"] and not witness["vacuity"]["ok"]


@evidence(1)
def test_family_coverage_and_timeout_fail_closed():
    args = dict(header="", premise_prefix_src="∀ n : Nat, n = 0 →", conclusion_src="True",
                inhabit_tactics="exact ⟨0, rfl, trivial⟩",
                family_coverage_prop="(∃ n : Nat, n = 0) ∧ (∀ n : Nat, n = 0 → ∃ m, m = n)")
    assert audit_premise_status(**args)["reason"] == "missing_family_coverage"
    failed = audit_premise_status(**args, family_coverage_tactics="exact True.intro")
    assert failed["status"] == PremiseStatus.UNKNOWN and failed["reason"] == "unproved_family_coverage"
    data = audit_premise_status(**dict(args, family_coverage_prop="Nat"),
                                family_coverage_tactics="exact 0")
    assert data["status"] == PremiseStatus.UNKNOWN and data["reason"] == "unproved_family_coverage"
    passed = audit_premise_status(**args, family_coverage_tactics="exact ⟨⟨0, rfl⟩, fun n _ => ⟨n, rfl⟩⟩")
    assert passed["status"] == PremiseStatus.INHABITED_CERT, passed
    expired = audit_premise_status(**args, timeout=0.0001)
    assert expired["status"] == PremiseStatus.UNKNOWN and expired["vacuity"]["timed_out"]


# Family 2. All successful and failed proof checks go through the real kernel.
@evidence(2)
def test_clean_certificates_and_active_manifest():
    ok, cert, evidence = verify_positive_artifact("", "True", "exact helper",
                                                 prelude_decls="theorem helper : True := trivial")
    assert ok and isinstance(cert, CertifiedArtifact), evidence
    assert cert.promise_kind == PromiseKind.K and "helper" in cert.dependency_roots
    assert evidence["replayed"] == 3 and not cert.transitive_axioms
    assert "helper" in evidence["value_dependencies"]
    ok, type_only, evidence = verify_positive_artifact(
        "", "(fun _ : True => True) helper", "exact True.intro",
        prelude_decls="theorem helper : True := trivial")
    assert ok and "helper" in type_only.dependency_roots, evidence
    assert "helper" not in evidence["value_dependencies"]
    route = ClientRoute("r", "q", cert.expected_type_digest, (cert.artifact_id,))
    published = PublishedManifest(1, 2, (cert,), (route,))
    assert json.loads(json.dumps(published.to_dict()))["artifacts"][0]["promise_kind"] == "K"
    for invalid in (replace(route, active=False), replace(route, is_planned_only=True),
                    replace(route, support_artifact_ids=("stale",))):
        with pytest.raises(ValueError):
            replace(published, routes=(invalid,))
    ok, neg, evidence = verify_whole_refutation("", "False", "exact id")
    assert ok and isinstance(neg, RefutationRecord), evidence
    assert neg.level_scope == LevelScope.MONOMORPHIC
    check_same_target_contradiction(cert, neg)
    # Feed a conflicting index key to the halt guard, preserving both real receipts.
    collision = replace(neg, target_digest=cert.expected_type_digest)
    with pytest.raises(SoundnessContradictionError):
        check_same_target_contradiction(cert, collision)
    check_same_target_contradiction(cert, replace(collision, world_id="another"))


@evidence(2)
def test_same_name_different_dependency_definitions():
    _, pos, p = verify_positive_artifact("", "P", "trivial", prelude_decls="def P := True")
    _, neg, n = verify_whole_refutation("", "P", "exact id", prelude_decls="def P := False")
    assert pos and neg, (p, n)
    assert pos.expected_type_digest != neg.target_digest
    check_same_target_contradiction(pos, neg)


@evidence(2)
def test_f02_contradiction_across_names_versions_and_universe_scope():
    _, positive, _ = verify_positive_artifact("universe u", "∀ α : Type u, True", "intros; trivial")
    _, negative, _ = verify_whole_refutation(
        "universe u", "∀ α : Type u, False", "intro h; exact h Nat", mode="specialized_zero")
    assert positive and negative
    conflict = replace(negative, target_digest=positive.expected_type_digest)
    for change in (dict(decl_name="other"), dict(decl_version="2"),
                   dict(decl_name="other", decl_version="2", level_scope=LevelScope.POLYMORPHIC)):
        with pytest.raises(SoundnessContradictionError):
            check_same_target_contradiction(positive, replace(conflict, **change))
    check_same_target_contradiction(positive, replace(conflict, world_id="other"))
    check_same_target_contradiction(positive, negative)


@evidence(2)
def test_data_is_not_a_whole_proposition():
    ok, neg, result = verify_whole_refutation("", "Nat", "exact id")
    assert not ok and neg is None and result["reason"] == "unsupported_non_prop"
    ok, data, result = verify_positive_artifact("", "Nat", "exact 7")
    assert ok and data.decl_kind == DeclKind.DEF_DATA, result


@evidence(2)
def test_universe_bijection_and_binder_kinds():
    header = "universe u v x y"
    expected = "∀ (α : Type u) (β : Type v), True"
    for claim, allowed in [
        ("∀ (A : Type x) (B : Type y), True", True),
        ("∀ (A : Type x) (B : Type x), True", False),
        ("∀ (A : Type) (B : Type v), True", False),
        ("∀ (A : Type v) (B : Type u), True", False),
        ("∀ {A : Type u} (B : Type v), True", False),
    ]:
        ok, cert, info = verify_positive_artifact(header, expected, "intros; trivial", candidate_type=claim)
        assert ok == allowed, info
        if allowed:
            assert cert.level_scope == LevelScope.POLYMORPHIC
            assert cert.level_params == ("u", "v")
        else:
            assert cert is None and info["reason"] == "target_mismatch"


@evidence(2)
def test_explicit_zero_refutation_and_full_scope():
    target = "∀ α : Type u, False"
    for mode in (LevelScope.POLYMORPHIC, LevelScope.SPECIALIZED_ZERO):
        ok, ref, result = verify_whole_refutation("universe u", target, "intro h; exact h PUnit", mode=mode)
        assert ok and ref.level_scope == mode, result
    ok, ref, result = verify_whole_refutation("universe u", target, "intro h; exact h Nat",
                                             candidate_type="¬ (∀ α : Type, False)")
    assert not ok and ref is None and result["reason"] == "target_mismatch"


@pytest.mark.parametrize("cut,proof,marker", [
    ("theorem hole : True := by sorry\ntheorem dep : True := hole", "exact dep", "BPRR_"),
    ("theorem dep : (1 : Nat) = 1 := by native_decide", "trivial", "BPRR_"),
    ("theorem dep : True := Lean.trustCompiler", "exact dep", "BPRR_UNTRUSTED_AXIOM"),
    ("axiom alien : True", "exact alien", "BPRR_"),
    ("axiom alien : True\ntheorem dep : True := alien", "exact dep", "BPRR_"),
    ("unsafe def unused : Nat := 1", "trivial", "BPRR_UNSAFE"),
    ("partial def loop (n : Nat) : Nat := loop n", "trivial", "BPRR_PARTIAL"),
    ("opaque hidden : True := True.intro", "trivial", "BPRR_OPAQUE"),
])
@evidence(2)
def test_untrusted_local_delta_is_not_skipped(cut, proof, marker):
    ok, cert, info = verify_positive_artifact("", "True", proof, prelude_decls=cut)
    assert not ok and cert is None and marker in info["diagnostic"], info


@evidence(2)
def test_wrong_target_stale_name_and_forged_stdout():
    ok, cert, info = verify_positive_artifact("", "False", "trivial", candidate_type="True")
    assert not ok and cert is None and info["reason"] == "target_mismatch"
    ok, cert, info = verify_positive_artifact("", "True → True", "intro h; exact old",
                                             decl_name="old", prelude_decls="theorem old : True := trivial")
    assert not ok and cert is None and info["reason"] == "stale_original"
    ok, cert, info = verify_positive_artifact("", "True → True", "intro h; exact old",
                                             decl_name="old", prelude_decls=(
                                                 "theorem Prev.old : True := trivial\nopen Prev"))
    assert not ok and cert is None and info["reason"] == "stale_original"
    diagnostic = kernel._run('import BprrV2\n#eval IO.println "kernel_certified"\n')
    assert diagnostic.ok and "kernel_certified" in diagnostic.stdout
    assert not kernel._receipt(diagnostic)["ok"]
    nonce = kernel.secrets.token_hex(16)
    checked = kernel._run(kernel._world("", "") + f'#bprrNonce "{nonce}"\n'
                          + kernel._expected("M14Goal", "True") + kernel._prove("M14Goal", "trivial")
                          + "#bprrCheckPos M14Goal M14Certificate\n")
    assert kernel._receipt(checked, nonce)["ok"]
    copied = json.dumps(checked.stderr.strip())
    forgery = kernel._run(f"import BprrV2\n#eval IO.println {copied}\n")
    assert forgery.ok and forgery.stdout.strip() == checked.stderr.strip()
    assert not kernel._receipt(forgery, nonce)["ok"]
    for token in ("sorry", "admit", "axiom", "unsafe", "partial", "opaque", "implemented_by",
                  "native_decide", "Lean.ofReduceBool", "Lean.trustCompiler", "set_option",
                  "run_tac", "run_elab", "run_meta", "run_cmd", "elab", "macro", "#",
                  "BprrV2", 'trace "kernel_certified"', "trivial\n#eval IO.println 1"):
        ok, cert, info = verify_positive_artifact("", "True", token)
        assert not ok and cert is None and info["reason"] == "invalid_source", token


@evidence(2)
def test_f01_namespace_shadow_cannot_substitute_false_with_true():
    attack = "True)\nnamespace Shadow\ndef M14Goal := BprrV2.Expected (True"
    for verifier in (verify_positive_artifact, verify_whole_refutation):
        for candidate in (attack, "True)\nsection\nopen Nat\nend\nexample : (True", "by run_tac skip"):
            ok, cert, info = verifier("", "False", "trivial", candidate_type=candidate)
            assert not ok and cert is None and info["reason"] == "invalid_source"

    # Exercise the Lean boundary even if the driver were to allow the commands.
    raw = kernel._world("", "") + kernel._expected("M14Goal", "False")
    raw += kernel._candidate("True") + "namespace Shadow\ndef M14Goal := BprrV2.Expected (True)\n"
    raw += kernel._prove("M14Claim", "trivial") + "#bprrCheckPos M14Goal M14Certificate\nend Shadow\n"
    rejected = kernel._check(raw, 35)
    assert rejected["reason"] == "target_mismatch", rejected


@evidence(2)
def test_f01_replay_must_match_independent_target_snapshot():
    nonce = kernel.secrets.token_hex(16)
    source = kernel._world("", "") + f'#bprrNonce "{nonce}"\n' + kernel._expected("M14Goal", "True")
    source += kernel._prove("M14Goal", "trivial") + "#bprrCheckPos M14Goal M14Certificate\n"
    checked = kernel._run(source)
    assert kernel._receipt(checked, nonce)["ok"]
    row = kernel._line(checked.stderr, "BPRR_REPLAY_JSON: ")
    row["target_repr"] = "different target"
    changed = "\n".join("BPRR_REPLAY_JSON: " + json.dumps(row) if s.startswith("BPRR_REPLAY_JSON: ")
                        else s for s in checked.stderr.splitlines())
    assert kernel._receipt(replace(checked, stderr=changed), nonce)["reason"] == "target_mismatch"


@evidence(2, fault=True)
def test_f15_copied_stderr_and_foreign_boundary_nonce_fail_closed(monkeypatch):
    run = kernel._run
    seen = []

    def replay_first(source, *args):
        if not seen:
            seen.append(run(source, *args))
        return seen[0]

    monkeypatch.setattr(kernel, "_run", replay_first)
    assert verify_positive_artifact("", "True", "trivial")[0]
    ok, cert, info = verify_positive_artifact("", "True", "trivial")
    assert not ok and cert is None and info["reason"] == "invalid_replay"

    def change_boundary(source, *args):
        checked = run(source, *args)
        row = kernel._line(checked.stderr, "BPRR_BOUNDARY_JSON: ")
        assert row["is_prop"] and len(row["nonce"]) == 32
        changed = "\n".join(s.replace(row["nonce"], "stale") if s.startswith("BPRR_BOUNDARY_JSON: ")
                            else s for s in checked.stderr.splitlines())
        return replace(checked, stderr=changed)

    monkeypatch.setattr(kernel, "_run", change_boundary)
    audit = audit_premise_status("", "False →", "True")
    assert audit["status"] == PremiseStatus.UNKNOWN and audit["reason"] == "unknown_scope"


# Family 3. A K check inserts a fixed term. An S check runs the tactic script afresh.
_OBS = ("noncomputable def obs (p : True ∧ True) : Nat := "
        "@And.rec True True (fun _ => Nat) (fun _ _ => 0) p")
_GOAL = "∀ h : True ∧ True, obs (t h) = 0"
_STORED = "fun _h : True ∧ True => @Eq.refl Nat 0"


@evidence(3)
def test_and_rec_stored_and_fresh_are_separate():
    versions = {}
    saved = None
    for label, body in [("A", "⟨True.intro, True.intro⟩"), ("B", "h")]:
        world = f"theorem t (h : True ∧ True) : True ∧ True := {body}\n{_OBS}"
        versions[label] = extract_declaration_deps("", world, "t")
        stored = replay_stored_term("", world, _GOAL, _STORED)
        assert stored["ok"] == (label == "A"), stored
        if label == "A":
            saved = stored["stored_term"]
        # Reinsert A's exact Expr in both worlds, bypassing term elaboration.
        replay = replay_stored_term("", world, _GOAL, saved)
        assert replay["ok"] == stored["ok"], replay
        if label == "B":
            assert "(kernel) declaration type mismatch" in stored["diagnostic"]
            assert "(kernel) declaration type mismatch" in replay["diagnostic"]
        else:
            assert replay["checked_term_digest"] == stored["checked_term_digest"]
        fresh, _, diagnostic = verify_positive_artifact("", _GOAL, "intro h; cases h; rfl",
                                                         prelude_decls=world)
        # Lean 4.15's tactic does not unfold the theorem in either world.
        assert not fresh and "tactic 'rfl' failed" in diagnostic["diagnostic"], diagnostic
        control, _, diagnostic = verify_positive_artifact(
            "", _GOAL, "intro h; unfold obs; cases t h; rfl", prelude_decls=world,
        )
        assert control, diagnostic
        observe("And.rec", **{label: dict(
            stored=stored["ok"], replay=replay["ok"], fresh=fresh, control=control,
            replay_reason=replay["reason"], body_digest=versions[label].body_digest,
            type_digest=versions[label].type_digest)})
    a, b = versions["A"], versions["B"]
    assert a.type_digest == b.type_digest
    assert a.body_digest != b.body_digest and not b.can_reuse(a)
    assert not replay_stored_term("", "", "True", "by trivial")["ok"]


@evidence(2)
def test_header_inductive_and_constructor_have_target_only_identities():
    header = "inductive Packet where | new : Nat → Packet"
    replay = replay_stored_term(header, "", "Packet", "Packet.new 1")
    assert replay["ok"] and not replay["predecessors"]
    identities = replay["local_identities"]
    assert identities.keys() == {"Packet", "Packet.new"}
    assert identities["Packet"]["decl_kind"] == DeclKind.INDUCTIVE
    assert identities["Packet.new"]["decl_kind"] == DeclKind.CTOR
    assert all(entry.keys() == {"decl_kind", "target_digest"} for entry in identities.values())
    assert identities.keys() <= set(replay["dependencies"])
    assert not kernel.workspace_identities_match(replay, {}, {}, {"Packet"}, "default")


@evidence(2)
def test_n07_standalone_serialized_definition_preserves_kind():
    source = kernel.check_source_declaration("", "", "def p : True := True.intro", "p", "True")
    assert source["ok"] and source["decl_kind"] == DeclKind.DEF_PROP
    stored = source["stored_term"]
    assert stored.startswith("m14-expr-v1:def_prop:")
    replay = replay_stored_term("", "", "True", stored)
    assert replay["ok"] and replay["decl_kind"] == DeclKind.DEF_PROP
    assert replay["checked_term_digest"] == source["checked_term_digest"]
    conflict = replay_stored_term("", "", "True", stored, decl_kind=DeclKind.THEOREM_PROP)
    assert not conflict["ok"] and conflict["reason"] == "decl_kind_mismatch"
    for bad in ("", "invalid", "def_data", "theorem_prop:broken"):
        assert not replay_stored_term("", "", "True", stored.replace("def_prop", bad))["ok"]


@evidence(2)
def test_serialized_expression_round_trip_and_bad_binders():
    ok, artifact, info = verify_positive_artifact(
        "universe u", "∀ α : Type u, α → α", "intro α a; exact a",
    )
    assert ok, info
    replay = replay_stored_term("universe v", "", "∀ A : Type v, A → A", info["stored_term"])
    assert replay["ok"] and replay["checked_term_digest"] == artifact.checked_term_digest
    for bad in (info["stored_term"], 'm14-expr-v1:[0,{"var":{"index":0}}]', "m14-expr-v1:bad"):
        assert not replay_stored_term("", "", "True", bad)["ok"]


@evidence(3)
def test_simp_rfl_bit_and_attribute_removal():
    source = "theorem add0 (n : Nat) : n + 0 = n := "
    rfl = extract_declaration_deps("", "@[simp] " + source + "rfl", "add0")
    # Eq.symm rfl still counts as rfl in 4.15. Eq.trans takes the other path.
    trans = extract_declaration_deps("", "@[simp] " + source + "Eq.trans rfl rfl", "add0")
    removed = extract_declaration_deps("", "@[simp] " + source + "rfl\nattribute [-simp] add0", "add0")
    assert rfl.is_simp and trans.is_simp and not removed.is_simp
    assert rfl.is_rfl_theorem and not trans.is_rfl_theorem
    assert rfl.type_digest == trans.type_digest == removed.type_digest
    assert rfl.body_digest == removed.body_digest != trans.body_digest
    assert len({rfl.env_digest, trans.env_digest, removed.env_digest}) == 3
    assert not rfl.can_reuse(trans) and not rfl.can_reuse(removed)


@pytest.mark.parametrize("ty,one,two", [
    ("Nonempty Nat", "⟨0⟩", "⟨1⟩"), ("Fact True", "⟨trivial⟩", "⟨True.intro⟩"),
])
@evidence(3)
def test_instance_priority_swap(ty, one, two):
    def read(priority):
        source = (f"instance (priority := {priority}) firstInst : {ty} := {one}\n"
                  f"instance (priority := {1500 - priority}) secondInst : {ty} := {two}")
        return extract_declaration_deps("import Mathlib.Logic.Basic", source, "firstInst")
    low, high = read(500), read(1000)
    assert low.is_instance and high.is_instance
    assert (low.instance_priority, high.instance_priority) == (500, 1000)
    assert low.type_digest == high.type_digest and low.body_digest == high.body_digest
    assert low.env_digest != high.env_digest and not high.can_reuse(low)


@evidence(3)
def test_reducibility_and_simp_unfold():
    def read(attrs):
        return extract_declaration_deps("", attrs + " def fixedNat : Nat := 0", "fixedNat")
    regular, red, irr, simp = map(read, ["", "@[reducible]", "@[irreducible]", "@[simp]"])
    assert [d.reducibility for d in (regular, red, irr)] == ["semireducible", "reducible", "irreducible"]
    assert not regular.is_simp and simp.is_simp
    assert len({d.env_digest for d in (regular, red, irr, simp)}) == 4
    for changed in (red, irr, simp):
        assert regular.type_digest == changed.type_digest and regular.body_digest == changed.body_digest
        assert not regular.can_reuse(changed)


@evidence(3)
def test_macro_and_import_edits_force_conservative_invalidation():
    def read(header, expansion):
        src = f'macro "litTest" : term => `({expansion})\ntheorem unchanged : True := trivial'
        return extract_declaration_deps(header, src, "unchanged")
    initial, macro, imported = read("", "1"), read("", "2"), read("import Std", "1")
    assert len({d.env_digest for d in (initial, macro, imported)}) == 3
    for changed in (macro, imported):
        assert initial.type_digest == changed.type_digest and initial.body_digest == changed.body_digest
        assert changed.conservative_fallback_required and not changed.can_reuse(initial)


@evidence(3)
def test_dependency_edges_kinds_and_safety_metadata():
    source = """
structure Boxed where
  number : Nat
def readBox (x : Boxed) := x.number
def truth : Prop := True
def proofOfTruth : truth := True.intro
theorem hole : True := by sorry
theorem viaHole : True := hole
theorem viaNative : (1 : Nat) = 1 := by native_decide
unsafe def hidden : Nat := 0
partial def recurse (n : Nat) : Nat := recurse n
"""
    def read(name):
        return extract_declaration_deps("", source, name)
    box, ctor, rec = map(read, ("Boxed", "Boxed.mk", "Boxed.rec"))
    assert (box.decl_kind, ctor.decl_kind, rec.decl_kind) == (
        DeclKind.STRUCTURE, DeclKind.CTOR, DeclKind.RECURSOR)
    assert {"Boxed.mk", "Boxed.rec"} <= set(box.value_edges)
    assert "Boxed.rec" in ctor.value_edges and "Boxed.mk" in rec.value_edges
    projection = read("Boxed.number")
    assert "Boxed" in projection.type_edges and "Boxed" in projection.value_edges
    assert "Nat" in projection.external_deps
    prop, proof = read("truth"), read("proofOfTruth")
    assert prop.decl_kind == DeclKind.DEF_DATA and not prop.is_prop
    assert proof.decl_kind == DeclKind.DEF_PROP and proof.is_prop
    assert "truth" in proof.type_edges and "True.intro" in proof.value_edges
    hole = read("viaHole")
    assert hole.has_sorry and "sorryAx" in hole.axioms
    assert "Lean.ofReduceBool" in read("viaNative").axioms
    assert read("hidden").is_unsafe and read("recurse").is_partial


@pytest.mark.parametrize("finish,live", [
    ("@And.rec True True (fun _ => True) (fun a _ => a) ⟨True.intro, viaRepair⟩", False),
    ("@And.rec True True (fun _ => True) (fun _ b => b) ⟨True.intro, viaRepair⟩", True),
    ("@Prod.fst (PLift True) (PLift True) ⟨⟨True.intro⟩, ⟨viaRepair⟩⟩ |>.down", False),
    ("(PairProof.mk True.intro viaRepair).firstProof", False),
    ("(PairProof.mk True.intro viaRepair).secondProof", True),
], ids=["discard-rec", "retain-rec", "discard-fst", "discard-field", "retain-field"])
@evidence(6)
def test_f05_lean_reduced_uses_are_separate_from_raw_roots(finish, live):
    prelude = ("structure PairProof : Prop where\n  firstProof : True\n  secondProof : True\n"
               "theorem repair : True := True.intro")
    ok, artifact, info = verify_positive_artifact(
        "", "True", f"have viaRepair := repair\nexact {finish}",
        prelude_decls=prelude, live_dependency="repair")
    assert ok, info
    assert "repair" in artifact.dependency_roots and "repair" in info["value_dependencies"]
    assert ("repair" in info["live_dependencies"]) == live
