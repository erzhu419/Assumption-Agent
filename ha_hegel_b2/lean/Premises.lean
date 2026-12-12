import Mathlib

section
open Real
open scoped BigOperators

theorem incompatible {l : ℕ → ℝ}
    (hl : ∀ p n : ℕ, p.Prime → l (p^n) = log p) : False := by
  have h2 := hl 2 0 (by decide)
  have h3 := hl 3 0 (by decide)
  simp only [pow_zero] at h2 h3
  have he := Real.log_injOn_pos (x₁ := ((2 : ℕ) : ℝ)) (x₂ := ((3 : ℕ) : ℝ))
    (by norm_num) (by norm_num) (h2.symm.trans h3)
  norm_num at he

theorem exercise_2_21 {l : ℕ → ℝ}
  (hl : ∀ p n : ℕ, p.Prime → l (p^n) = log p )
  (hl1 : ∀ m : ℕ, ¬ IsPrimePow m → l m = 0) :
  l = λ n => ∑ d : Nat.divisors n, ArithmeticFunction.moebius (n/d) * log d:= by
  exact (incompatible hl).elim
end

section
open Filter Set TopologicalSpace
open scoped Topology

theorem no_antipodal_equality :
    ¬ (∀ {f : (Metric.sphere 0 1 : Set ℝ) → ℝ}
      (hf : Continuous f), ∃ x, f x = f (-x)) := by
  intro claim
  obtain ⟨x, hx⟩ := claim (f := fun x => x.1) continuous_subtype_val
  change (x : ℝ) = -(x : ℝ) at hx
  have hz : (x : ℝ) = 0 := by linarith
  have hh := Metric.mem_sphere.mp x.property
  norm_num [hz] at hh
end

#print axioms incompatible
#print axioms exercise_2_21
#print axioms no_antipodal_equality
