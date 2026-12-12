import Mathlib

/- A sufficient transport rule. It does not assert minimality among all rings. -/
theorem power_transport {R : Type*} [Monoid R] {d : ℕ}
    (h : ∀ x : R, x^(1+d) = x) (k : ℕ) :
    ∀ x : R, x^(1+k*d) = x := by
  intro x
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Nat.succ_mul, ← Nat.add_assoc, pow_add, ih]
    simpa only [pow_add, pow_one] using h x

theorem reverse_guard_fails :
    (∀ x : ZMod 3, x^3 = x) ∧ ¬ (∀ x : ZMod 3, x^2 = x) := by
  decide

def direct_square {R : Type*} [Ring R] (h : ∀ a : R, a^2 = a) : CommRing R := by
  letI : BooleanRing R := { ‹Ring R› with
    mul_self := fun a => by simpa only [pow_two] using h a }
  exact BooleanRing.toCommRing

theorem direct_keeps_ring {R : Type*} [Ring R] (h : ∀ a : R, a^2 = a) :
    (direct_square h).toRing = ‹Ring R› := rfl

#print axioms power_transport
#print axioms reverse_guard_fails
#print axioms direct_keeps_ring
#print axioms direct_square
