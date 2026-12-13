"""Real Lean 4.15 controls for whole, premise and contextual interventions."""

import pytest

from ha_hegel_b2.bprr import scope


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


def accepted(result, kind, action, source="kernel_certified"):
    checked(result)
    assert result.certified and result.kind == kind and result.action == action, result
    assert result.certificate_source == source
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
    accepted(result, "SUBGOAL_REFUTED", "PRUNE_SUBGOAL_CONTINUE_MAIN", "plausible_witness")
    assert "n :=" in result.witness and result.witness.count("guard:") == 2
    assert "issue:" in result.witness


def test_upgrade_numeric_witness_to_kernel_proof():
    result = scope.verify_subgoal_refutation(HEADER, MAIN, "", "h_bad", "n + 1 = 0")
    accepted(result, "SUBGOAL_REFUTED", "PRUNE_SUBGOAL_CONTINUE_MAIN")
    assert result.witness and result.checks == 2 and result.ledger[0]["status"] == "plausible_witness"


def test_true_local_goal_keeps_outer_hypothesis_and_local_definition():
    result = scope.verify_subgoal_refutation(HEADER, WITH_HYP, "let k := n", "good", "k > 0")
    rejected(result)
    assert result.checks == 2 and not result.witness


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


def test_prefix_cannot_clear_the_hypothesis_that_protects_the_goal():
    result = scope.verify_subgoal_refutation(
        HEADER, WITH_HYP, "clear h", "local_goal", "n > 0",
        refutation_tactics=ZERO, use_plausible=False)
    rejected(result)
    assert "lost a premise" in result.reason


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
