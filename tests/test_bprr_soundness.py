"""Real Lean 4.15 controls for whole, premise and contextual interventions."""

import pytest

from ha_hegel_b2 import lean_verifier as lean
from ha_hegel_b2.bprr import refute, scope


HEADER = """import Mathlib.Tactic.Linarith
import Mathlib.Tactic.PushNeg
import Mathlib.Tactic.Use
import Aesop
import Plausible"""
POSITIVE = "theorem positive (n : Nat) : n > 0 := by sorry"
ZERO = "intro all_pos\nexact Nat.lt_irrefl 0 (all_pos 0)"
WITH_HYP = "theorem with_hyp (n : Nat) (h : n > 0) : n > 0 := sorry"
MAIN = "theorem main_true (n : Nat) (h : n ≥ 0) : n ≥ 0 := by sorry"
PREFIX = "let k := n + 1\nhave hp : k > n := by omega"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def checked(result):
    assert 1 <= result.checks == len(result.ledger) <= 2
    assert result.elapsed_sec == sum(c["elapsed_sec"] for c in result.ledger) > 0
    assert result.status != "timeout"


def rejected(result):
    checked(result)
    assert not result.certified and result.kind == "NONE" and result.action == "NONE", result
    assert result.certificate_source == ""


def accepted(result, kind, action):
    checked(result)
    assert result.certified and result.kind == kind and result.action == action, result
    assert result.status == result.certificate_source == "kernel_certified"
    assert set(result.axioms) <= ALLOWED


def test_control_1_missing_hypothesis():
    rejected(scope.verify_whole_refutation(HEADER, WITH_HYP, ZERO))


def test_control_2_substituted_instance():
    statement = "theorem fixed : @default Nat ⟨0⟩ = 0 := sorry"
    proof = "exact (show ¬ (@default Nat ⟨1⟩ = 0) from by decide)"
    accepted(scope.verify_whole_refutation(HEADER, statement.replace("⟨0⟩", "⟨1⟩"), proof),
             "WHOLE_THEOREM_REFUTED", "TERMINATE_THEOREM_REFUTED")
    rejected(scope.verify_whole_refutation(HEADER, statement, proof))


def test_control_3_neighboring_proposition():
    accepted(scope.verify_whole_refutation(HEADER, POSITIVE, ZERO),
             "WHOLE_THEOREM_REFUTED", "TERMINATE_THEOREM_REFUTED")
    rejected(scope.verify_whole_refutation(HEADER, POSITIVE.replace("> 0", "≥ 0"), ZERO))


def test_control_4_actual_order_six_data_valued_def_only_vacuous():
    header = "import Mathlib\nopen Fintype Set Real Ideal Polynomial\nopen scoped BigOperators"
    statement = """def exercise_2_5_37 (G : Type*) [Group G] [Fintype G]
  (hG : card G = 6) (hG' : IsEmpty (CommGroup G)) :
  G ≃* Equiv.Perm (Fin 3):= sorry"""
    replay = """let e : G ≃ Multiplicative (Fin 6) := Fintype.equivFinOfCardEq hG
exact False.elim (hG'.false e.commGroup)"""
    accepted(scope.audit_premise_vacuity(header, statement, verified_proof_body=replay, timeout=120),
             "PREMISE_VACUOUS", "SIDECAR_FLAG_VACUOUS")
    whole = scope.verify_whole_refutation(header, statement, replay, timeout=120)
    rejected(whole)
    assert whole.status == "unsupported_non_prop"


def test_control_5_false_have_does_not_terminate_true_main():
    proof = "intro H\nexact Nat.one_ne_zero (H 0 (by decide) (by decide))"
    result = scope.verify_subgoal_refutation(HEADER, MAIN, PREFIX, "h_bad", "k = 0",
                                             refutation_tactics=proof, use_plausible=False)
    accepted(result, "SUBGOAL_REFUTED", "PRUNE_SUBGOAL_CONTINUE_MAIN")
    rejected(scope.verify_whole_refutation(HEADER, MAIN, proof))


def test_plausible_witness_retains_let_and_both_hypotheses():
    result = scope.verify_subgoal_refutation(HEADER, MAIN, PREFIX, "h_bad", "k = 0", max_checks=1)
    rejected(result)
    assert result.status == "plausible_witness" and "uncertified" in result.reason
    n = int(result.witness.splitlines()[0].removeprefix("n := "))
    assert result.witness.count("guard:") == 2
    assert f"guard: 0 ≤ {n}" in result.witness and f"guard: {n} < {n + 1}" in result.witness
    assert f"issue: {n + 1} = 0" in result.witness


def test_failed_upgrade_keeps_witness_without_pruning_or_feedback(monkeypatch):
    body = PREFIX + "\nhave h_bad : k = 0 := by\n  omega\nexact h"
    original = lean.verify_proof(HEADER, MAIN, body)
    assert not original.proved
    # Keep both real Lean checks, but make the second proof fail deterministically.
    monkeypatch.setattr(scope, "_deduction", lambda witness: "exact True.intro")
    result = refute.attempt_subgoal_refutation(HEADER, MAIN, body, original)
    assert not result.certified and result.kind == result.action == "NONE"
    assert result.feedback == result.certificate_source == ""
    cert = result.ledger[0]["certificate"]
    assert cert["status"] == "plausible_witness" and not cert["certified"]
    assert result.witness and result.witness == cert["witness"]
    assert result.checks == cert["checks"] == 2
    assert [(r["mode"], r["status"]) for r in cert["ledger"]] == [
        ("probe", "plausible_witness"), ("sub", "failed")]
    assert result.elapsed_sec == cert["elapsed_sec"] == sum(r["elapsed_sec"] for r in cert["ledger"])


def test_upgrade_numeric_witness_to_kernel_proof():
    result = scope.verify_subgoal_refutation(HEADER, MAIN, "", "h_bad", "n + 1 = 0")
    accepted(result, "SUBGOAL_REFUTED", "PRUNE_SUBGOAL_CONTINUE_MAIN")
    assert result.witness and result.checks == 2 and result.ledger[0]["status"] == "plausible_witness"


def test_true_local_goal_keeps_outer_hypothesis_and_local_definition():
    result = scope.verify_subgoal_refutation(HEADER, WITH_HYP, "let k := n", "good", "k > 0")
    rejected(result)
    assert result.checks == 2 and not result.witness


def test_implementation_detail_section_hypothesis_is_a_real_premise():
    header = HEADER + "\nvariable (n : Nat) (__h : n > 0)"
    statement = "theorem t : __h = __h := by sorry"
    body = "have ok : n > 0 := by\n  exact True.intro\nrfl"
    original = lean.verify_proof(header, statement, body)
    assert not original.proved and original.errors[0]["category"] == "type_mismatch"
    result = refute.attempt_subgoal_refutation(header, statement, body, original)
    assert result.subgoal_name == "ok" and result.checks == 2
    assert not result.certified and result.action == "NONE" and not result.witness


def test_multiline_literal_cannot_change_length_during_replay():
    statement = "theorem t : True := by sorry"
    body = 'let s := "a\nb"\nhave ok : s.length = 5 := by\n  exact True.intro\ntrivial'
    original = lean.verify_proof(HEADER, statement, body)
    assert not original.proved and original.errors[0]["category"] == "type_mismatch"
    assert lean.verify_proof(HEADER, statement, body.replace("exact True.intro", "decide")).proved
    result = refute.attempt_subgoal_refutation(HEADER, statement, body, original)
    assert not result.certified and not result.checks and result.action == "NONE"


@pytest.mark.parametrize("prefix,prop", [
    ('let s := "a\nb"', "s.length = 5"),
    ("", '"a\nb".length = 5'),
    ("let «a\nb» := 0", "False"),
    ("", "«a\nb» = 0"),
])
def test_multiline_quoted_text_rejected_before_replay(prefix, prop):
    result = scope.verify_subgoal_refutation(HEADER, MAIN, prefix, "ok", prop)
    assert not result.certified and result.status == "invalid_input" and not result.checks


def test_intro_site_and_dependent_let_replay():
    statement = "theorem intro_site : ∀ n : Nat, n = n := sorry"
    result = scope.verify_subgoal_refutation(
        HEADER, statement, "intro n\nlet k := n + 1", "h", "k = n",
        refutation_tactics="intro H\nexact Nat.one_ne_zero (H 0)", use_plausible=False)
    accepted(result, "SUBGOAL_REFUTED", "PRUNE_SUBGOAL_CONTINUE_MAIN")


def test_replay_must_verify_before_any_witness_is_used():
    result = scope.verify_subgoal_refutation(
        HEADER, MAIN, "have hp : True := by plausible", "bad", "n + 1 = 0")
    rejected(result)


def test_universe_instance_implicit_and_dependent_binders():
    header = """import Mathlib
open scoped BigOperators
open Fintype
set_option autoImplicit false
universe u v
variable {G : Type u} [Inhabited G]"""
    statement = """theorem universe_case ⦃H : Type v⦄ (g : G) (h : H)
  (f : H → G) (e : f h = g) : g ≠ g := sorry"""
    proof = "intro H\nexact @H Nat inferInstance Bool 0 true (fun _ => 0) rfl rfl"
    accepted(scope.verify_whole_refutation(header, statement, proof, timeout=120),
             "WHOLE_THEOREM_REFUTED", "TERMINATE_THEOREM_REFUTED")


def test_def_with_propositional_codomain():
    statement = POSITIVE.replace("theorem positive", "def positive?")
    accepted(scope.verify_whole_refutation(HEADER, statement, ZERO),
             "WHOLE_THEOREM_REFUTED", "TERMINATE_THEOREM_REFUTED")


def test_whole_type_must_be_propositional_before_specialization():
    result = scope.verify_whole_refutation(
        HEADER + "\nuniverse u", "def badSort (α : Sort u) : α := sorry", "intro h\nexact @h False")
    rejected(result)
    assert result.status == "unsupported_non_prop"


def test_subgoal_preserves_independent_universes():
    header = HEADER + "\nuniverse u v"
    statement = "theorem t (α : Type v) (β : Type u) (f : α → β) : True := by sorry"

    def check(witness):
        return scope.verify_subgoal_refutation(
            header, statement, "", "bad", "False", use_plausible=False,
            refutation_tactics=f"intro H\nexact H PUnit PUnit {witness}")

    accepted(check("(fun _ => PUnit.unit)"), "SUBGOAL_REFUTED", "PRUNE_SUBGOAL_CONTINUE_MAIN")
    # id would work if the two levels were merged (including both specialized to zero).
    merged = check("id")
    rejected(merged)
    assert "type mismatch" in merged.reason


def test_prefix_cannot_clear_the_hypothesis_that_protects_the_goal():
    result = scope.verify_subgoal_refutation(
        HEADER, WITH_HYP, "clear h", "local_goal", "n > 0",
        refutation_tactics=ZERO, use_plausible=False)
    rejected(result)
    assert "lost a premise" in result.reason


@pytest.mark.parametrize("prefix,reason", [
    ("rcases h with ⟨n, hn⟩", "lost a premise"),
    ("obtain ⟨n, hn⟩ := h", "lost a premise"),
    ("constructor", "ambiguous replay"),
])
def test_replay_rejects_destructive_or_branching_tactics(prefix, reason):
    statement = "theorem t (h : ∃ n : Nat, n = 0) : True ∧ True := by sorry"
    result = scope.verify_subgoal_refutation(
        HEADER, statement, prefix, "bad", "False",
        refutation_tactics="intro H\nexact H 0 rfl", use_plausible=False)
    rejected(result)
    assert reason in result.reason


@pytest.mark.parametrize("goal,prefix", [
    ("(∃ n : Nat, n = 0) → True", "intro h\nrcases h with ⟨n, hn⟩"),
    ("True", "have h : ∃ n : Nat, n = 0 := ⟨0, rfl⟩\nobtain ⟨n, hn⟩ := h"),
])
def test_replay_also_protects_hypotheses_introduced_by_the_prefix(goal, prefix):
    result = scope.verify_subgoal_refutation(
        HEADER, f"theorem t : {goal} := by sorry", prefix, "bad", "False",
        refutation_tactics="intro H\nexact H 0 rfl", use_plausible=False)
    rejected(result)
    assert "lost a premise" in result.reason


@pytest.mark.parametrize("statement", [
    "theorem t (x : Nat) : let y := x; y < 0 → True := sorry",
    "theorem t (α : Type v) (β : Type u) (h : False) : True := sorry",
    "theorem t (α : Type v) (h : False) : Nonempty (Type u) := sorry",
])
def test_vacuity_keeps_lets_and_only_surviving_universes(statement):
    result = scope.audit_premise_vacuity(HEADER + "\nuniverse u v", statement)
    accepted(result, "PREMISE_VACUOUS", "SIDECAR_FLAG_VACUOUS")


def test_vacuity_strips_arrows_and_never_authorizes_a_negative_stop():
    statement = "theorem vac : ∀ n : ℕ, n < 0 → n ≠ n := by sorry"
    accepted(scope.audit_premise_vacuity(HEADER, statement), "PREMISE_VACUOUS", "SIDECAR_FLAG_VACUOUS")
    rejected(scope.verify_whole_refutation(HEADER, statement, "intro H\nexact H 0 (by decide) rfl"))
    rejected(scope.audit_premise_vacuity(HEADER, WITH_HYP))


@pytest.mark.parametrize("header,proof", [
    (HEADER, "intro _\nexact circular"),
    (HEADER + "\naxiom extra : False", "intro _\nexact extra"),
    (HEADER, "plausible"),
])
def test_transitive_axiom_gate(header, proof):
    result = scope.verify_whole_refutation(header, "theorem circular : False := sorry", proof)
    rejected(result)
    assert result.status == "unexpected_axiom"
    assert set(result.axioms) - ALLOWED


@pytest.mark.parametrize("proof", [
    "sorry", "admit", "axiom fake : False", "set_option pp.all true", "#check False",
    "theorem fake : False := by trivial", "exact sorryAx _ false", "run_tac trace_state",
])
def test_invalid_tactics_rejected_before_lean(proof):
    result = scope.verify_whole_refutation(HEADER, POSITIVE, proof)
    assert not result.certified and result.action == "NONE" and result.checks == 0
    assert result.status == "invalid_input"


def test_char_quote_before_multiline_string_rejected_before_lean():
    prefix = "let s := ('\"', \"a\n b\").2"
    result = scope.verify_subgoal_refutation(
        HEADER, "theorem main_true : True := by sorry", prefix, "ok", "s.length = 6"
    )
    assert not result.certified and result.action == "NONE" and result.checks == 0
    assert result.status == "invalid_input"


def test_nested_clear_inside_classical_block_rejected():
    from ha_hegel_b2.bprr import refute
    stmt = "theorem main_true (n : ℕ) (h : n > 0) : n > 0 := by sorry"
    body = "classical\n  clear h\nhave bad : n > 0 := by\n  omega\nexact bad"
    orig = lean.verify_proof(HEADER, stmt, body)
    iv = refute.attempt_subgoal_refutation(HEADER, stmt, body, orig)
    assert not iv.certified and iv.action == "NONE" and iv.checks == 0


def test_interpolated_multiline_string_and_char_quote_compound_clear_rejected():
    from ha_hegel_b2.bprr import refute
    # P0-3: nested interpolated multiline string s!"{"a\n b"}" rejected before Lean.
    interp = 'let s := s!"{"a\n b"}"'
    res = scope.verify_subgoal_refutation(
        HEADER, "theorem main_true : True := by sorry", interp, "ok", "s.length = 6"
    )
    assert not res.certified and res.action == "NONE" and res.checks == 0 and res.status == "invalid_input"
    # P1-2: char-quote masked compound clear and nested branching classical block rejected.
    stmt1 = "theorem main_true : ∀ n : ℕ, n > 0 → True := by sorry"
    body1 = "let c := '\"'\nintro n h <;> clear h\nlet d := '\"'\nhave bad : n > 0 := by\n  exact True.intro\ntrivial"
    orig1 = lean.verify_proof(HEADER, stmt1, body1)
    iv1 = refute.attempt_subgoal_refutation(HEADER, stmt1, body1, orig1)
    assert not iv1.certified and iv1.checks == 0
    stmt2 = "theorem main_true : True ∧ True := by sorry"
    body2 = "classical\n  constructor\n  · trivial\nhave bad : False := by\n  exact True.intro\ntrivial"
    orig2 = lean.verify_proof(HEADER, stmt2, body2)
    iv2 = refute.attempt_subgoal_refutation(HEADER, stmt2, body2, orig2)
    assert not iv2.certified and iv2.checks == 0
