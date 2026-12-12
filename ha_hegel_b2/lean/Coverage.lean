import Mathlib

namespace Coverage

variable {A B : Type*} [DecidableEq A] [DecidableEq B]

/-- Each failure has a finite set of inputs that expose it. -/
def Covers (support : B → Finset A) (failures : Finset B) (kept : Finset A) : Prop :=
  ∀ b ∈ failures, ∃ a ∈ support b, a ∈ kept

def misses (support : B → Finset A) (failures : Finset B) (kept : Finset A) : Finset B :=
  failures.filter fun b => ¬ ∃ a ∈ support b, a ∈ kept

/-- Count distinct inputs, even if several failures have the same sole witness. -/
def mandatory (support : B → Finset A) (failures : Finset B) : Finset A :=
  (failures.biUnion support).filter fun a => ∃ b ∈ failures, support b = {a}

omit [DecidableEq B] in
theorem covers_iff_empty (s : B → Finset A) (f : Finset B) (k : Finset A) :
    Covers s f k ↔ misses s f k = ∅ := by
  constructor
  · intro h
    apply Finset.eq_empty_of_forall_not_mem
    intro b hb
    obtain ⟨hbf, hno⟩ := Finset.mem_filter.mp hb
    exact hno (h b hbf)
  · intro h b hb
    by_contra hno
    have hm : b ∈ misses s f k := Finset.mem_filter.mpr ⟨hb, hno⟩
    rw [h] at hm
    exact Finset.not_mem_empty b hm

omit [DecidableEq A] [DecidableEq B] in
theorem sole_witness_forced {s : B → Finset A} {f : Finset B} {k : Finset A}
    (h : Covers s f k) {b : B} (hb : b ∈ f) {a : A} (ha : s b = {a}) :
    a ∈ k := by
  obtain ⟨x, hx, hxk⟩ := h b hb
  rw [ha, Finset.mem_singleton] at hx
  exact hx ▸ hxk

omit [DecidableEq B] in
theorem mandatory_subset {s : B → Finset A} {f : Finset B} {k : Finset A}
    (h : Covers s f k) : mandatory s f ⊆ k := by
  intro a ha
  obtain ⟨_, b, hb, hba⟩ := Finset.mem_filter.mp ha
  exact sole_witness_forced h hb hba

omit [DecidableEq B] in
theorem impossible_over_budget {s : B → Finset A} {f : Finset B} {k : Finset A}
    {budget : ℕ} (large : budget < (mandatory s f).card) (cap : k.card ≤ budget) :
    ¬ Covers s f k := by
  intro h
  exact (Nat.not_le_of_gt large) ((Finset.card_le_card (mandatory_subset h)).trans cap)

/-- The choice reads calibration failures only. -/
def certifiedOverride (s : B → Finset A) (f : Finset B) (greedy rare : Finset A) : Finset A :=
  if misses s f rare = ∅ ∧ misses s f greedy ≠ ∅ then rare else greedy

theorem override_rule (s : B → Finset A) (f : Finset B) (g r : Finset A) :
    (Covers s f r ∧ ¬ Covers s f g → certifiedOverride s f g r = r) ∧
    (¬ (Covers s f r ∧ ¬ Covers s f g) → certifiedOverride s f g r = g) := by
  simp only [covers_iff_empty, certifiedOverride]
  exact ⟨fun h => if_pos h, fun h => if_neg h⟩

theorem override_misses_subset (s : B → Finset A) (f : Finset B) (g r : Finset A) :
    misses s f (certifiedOverride s f g r) ⊆ misses s f g := by
  unfold certifiedOverride
  split
  · next h => rw [h.1]; exact Finset.empty_subset _
  · exact Finset.Subset.refl _

theorem override_guarantee (s : B → Finset A) (f : Finset B) {g r : Finset A} {budget : ℕ}
    (hg : g.card ≤ budget) (hr : r.card ≤ budget) :
    (misses s f (certifiedOverride s f g r)).card ≤ (misses s f g).card ∧
    (certifiedOverride s f g r).card ≤ budget := by
  refine ⟨Finset.card_le_card (override_misses_subset s f g r), ?_⟩
  unfold certifiedOverride
  split <;> assumption

namespace Reversal

def support (b : Fin 7) : Finset (Fin 4) :=
  if b = 0 then {0, 1} else if b = 1 then {0, 1, 3}
  else if b = 2 then {0, 2} else if b = 3 then {0, 2, 3}
  else if b = 4 then {1} else if b = 5 then {2} else {0}

def calibration : Finset (Fin 7) := {0, 1, 2, 3, 4, 5}
def holdout : Finset (Fin 7) := {6}
def greedy : Finset (Fin 4) := {0, 1}
def rare : Finset (Fin 4) := {1, 2}

/-- Input 0 maximizes first-step coverage. Inputs 1 and 2 are tied for best second step. -/
theorem greedy_steps :
    (misses support calibration {0}).card = 2 ∧
    (misses support calibration {1}).card = 3 ∧
    (misses support calibration {2}).card = 3 ∧
    (misses support calibration {3}).card = 4 ∧
    (misses support calibration {0, 3}).card = 2 ∧
    (misses support calibration {0, 1}).card = 1 ∧
    (misses support calibration {0, 2}).card = 1 := by decide

theorem strict_reversal :
    (∀ i j : Fin 7, support i = support j → i = j) ∧
    calibration ∩ holdout = ∅ ∧
    (∀ b : Fin 7, (support b).Nonempty) ∧
    greedy.card = 2 ∧ rare.card = 2 ∧
    mandatory support calibration = rare ∧
    certifiedOverride support calibration greedy rare = rare ∧
    misses support calibration rare = ∅ ∧
    misses support calibration greedy = {5} ∧
    misses support holdout rare = {6} ∧
    misses support holdout greedy = ∅ := by decide

end Reversal

#print axioms covers_iff_empty
#print axioms sole_witness_forced
#print axioms mandatory_subset
#print axioms impossible_over_budget
#print axioms override_rule
#print axioms override_misses_subset
#print axioms override_guarantee
#print axioms Reversal.greedy_steps
#print axioms Reversal.strict_reversal

end Coverage
