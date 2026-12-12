import Mathlib

open Real
open scoped BigOperators

theorem mangoldt_exists :
    ∃ l : ℕ → ℝ, (∀ p n : ℕ, p.Prime → 0 < n → l (p^n) = log p) ∧
      (∀ m : ℕ, ¬ IsPrimePow m → l m = 0) := by
  refine ⟨ArithmeticFunction.vonMangoldt, ?_, ?_⟩
  · intro p n hp hn
    rw [ArithmeticFunction.vonMangoldt_apply_pow hn.ne',
        ArithmeticFunction.vonMangoldt_apply_prime hp]
  · intro m hm
    exact ArithmeticFunction.vonMangoldt_eq_zero_iff.mpr hm

theorem corrected_2_21 {l : ℕ → ℝ}
    (hl : ∀ p n : ℕ, p.Prime → 0 < n → l (p^n) = log p)
    (hl1 : ∀ m : ℕ, ¬ IsPrimePow m → l m = 0) :
    l = λ n => ∑ d : Nat.divisors n, ArithmeticFunction.moebius (n/d) * log d := by
  funext n
  have h : l n = ArithmeticFunction.vonMangoldt n := by
    by_cases hp : IsPrimePow n
    · obtain ⟨p, k, hprime, hk, rfl⟩ := (isPrimePow_nat_iff n).mp hp
      rw [hl p k hprime hk, ArithmeticFunction.vonMangoldt_apply_pow hk.ne',
          ArithmeticFunction.vonMangoldt_apply_prime hprime]
    · rw [hl1 n hp, ArithmeticFunction.vonMangoldt_eq_zero_iff.mpr hp]
  rw [h, ← ArithmeticFunction.log_mul_moebius_eq_vonMangoldt, ArithmeticFunction.mul_apply]
  simp only [ArithmeticFunction.log_apply, ArithmeticFunction.intCoe_apply]
  rw [Nat.sum_divisorsAntidiagonal (fun i j => log i * (ArithmeticFunction.moebius j : ℝ))]
  rw [← Finset.sum_attach]
  exact Finset.sum_congr rfl (fun d _ => mul_comm _ _)

#print axioms mangoldt_exists
#print axioms corrected_2_21
