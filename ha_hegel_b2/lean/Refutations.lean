import Mathlib

/- Manually formalized development witnesses. The replay checks the five
   binder lists and conclusions against the pinned validation declarations. -/
open Filter
open scoped Topology

-- The same sequence has *two* different boundaries depending on the observation.
theorem reciprocal_boundary :
    Tendsto (fun n : ℕ => 1 / (n : ℝ)) atTop (𝓝 0) ∧
    Tendsto (fun n => ∑ i ∈ Finset.range n, 1 / (i : ℝ)) atTop atTop := by
  exact ⟨tendsto_one_div_atTop_nhds_zero_nat,
    (not_summable_iff_tendsto_nat_atTop_of_nonneg (fun n => by positivity)).mp
      Real.not_summable_one_div_natCast⟩

section
open Complex Filter Function Metric Finset
open scoped BigOperators Topology

theorem refute_exercise_1_19b : ¬ (∀ (z : ℂ) (hz : abs z = 1) (s : ℕ → ℂ)
    (h : s = (λ n => ∑ i in (range n), i * z / i ^ 2)),
    ∃ y, Tendsto s atTop (𝓝 y)) := by
  intro claim
  obtain ⟨y, hy⟩ := claim 1 (by simp) _ rfl
  have hr : Tendsto (fun n => ∑ i ∈ range n, 1 / (i : ℝ)) atTop (𝓝 y.re) := by
    refine (Complex.continuous_re.continuousAt.tendsto.comp hy).congr ?_
    intro n
    simp only [Function.comp_apply, Complex.re_sum]
    apply Finset.sum_congr rfl
    intro i _
    have heq : (i : ℂ) * 1 / (i : ℂ) ^ 2 = ↑(1 / (i : ℝ)) := by
      push_cast
      by_cases h : (i : ℂ) = 0
      · simp [h]
      · field_simp; ring
    rw [heq, Complex.ofReal_re]
  exact not_tendsto_nhds_of_tendsto_atTop reciprocal_boundary.2 _ hr

-- A near neighbour. Changing multiplication to exponentiation changes the answer.
theorem powers_converge (z : ℂ) (hz : abs z = 1) :
    ∃ y, Tendsto (fun n => ∑ i ∈ range n, z ^ i / (i : ℂ) ^ 2) atTop (𝓝 y) := by
  have h : Summable (fun i : ℕ => z ^ i / (i : ℂ) ^ 2) := by
    apply Summable.of_norm
    have hz' : ‖z‖ = 1 := by rwa [Complex.norm_eq_abs]
    simp [norm_div, norm_pow, hz']
  exact ⟨_, h.hasSum.tendsto_sum_nat⟩
end

section
open Filter Real Function
open scoped Topology

theorem refute_exercise_3_63b : ¬ (∀ (p : ℝ) (f : ℕ → ℝ) (hp : p ≤ 1)
  (h : f = λ (k : ℕ) => (1 : ℝ) / (k * (log k) ^ p)),
  ¬ ∃ l, Tendsto f atTop (𝓝 l)) := by
  intro claim
  apply claim 0 _ (by norm_num) rfl
  exact ⟨0, by simpa using reciprocal_boundary.1⟩

-- Repair only the witness slice p = 0. Do not claim the whole log series.
theorem partial_sums_at_zero (f : ℕ → ℝ)
    (h : f = fun k : ℕ => (1 : ℝ) / (k * (log k) ^ (0 : ℝ))) :
    ¬ ∃ l, Tendsto (fun n => ∑ k ∈ Finset.range n, f k) atTop (𝓝 l) := by
  rintro ⟨l, hl⟩
  apply not_tendsto_nhds_of_tendsto_atTop reciprocal_boundary.2 l
  simpa [h] using hl
end

section
open Fintype Subgroup Set Polynomial Ideal
open scoped BigOperators

theorem refute_exercise_8_3_6a : ¬ (∀ {R : Type} [Ring R]
  (hR : R = (GaussianInt ⧸ span ({⟨0, 1⟩} : Set GaussianInt))),
  IsField R ∧ ∃ finR : Fintype R, @card R finR = 2) := by
  intro claim
  let J := Ideal.span ({⟨0, 1⟩} : Set GaussianInt)
  have ht : J = ⊤ := by
    apply Ideal.span_singleton_eq_top.mpr
    exact isUnit_iff_exists_inv.mpr ⟨⟨0, -1⟩, by decide⟩
  haveI : Subsingleton (GaussianInt ⧸ J) := Ideal.Quotient.subsingleton_iff.mpr ht
  obtain ⟨x, y, hne⟩ := (claim (R := GaussianInt ⧸ J) rfl).1.exists_pair_ne
  exact hne (Subsingleton.elim x y)
end

section
open Topology Filter Real Complex TopologicalSpace Finset
open scoped BigOperators

theorem refute_exercise_1_19 : ¬ (∀ (n : ℕ)
  (a b c x : EuclideanSpace ℝ (Fin n))
  (r : ℝ)
  (h₁ : r > 0)
  (h₂ : 3 • c = 4 • b - a)
  (h₃ : 3 * r = 2 * ‖x - b‖),
  ‖x - a‖ = 2 * ‖x - b‖ ↔ ‖x - c‖ = r) := by
  intro claim
  let v : ℝ → EuclideanSpace ℝ (Fin 1) := fun r => (fun _ => r)
  have dist (a b : ℝ) : ‖v a - v b‖ = |a - b| := by
    simp [EuclideanSpace.norm_eq, PiLp.sub_apply, v, Real.norm_eq_abs, Real.sqrt_sq_eq_abs]
  have h := claim 1 (v 0) (v 9) (v 12) (v 6) 2 (by norm_num)
    (by ext i; norm_num [v, PiLp.smul_apply, PiLp.sub_apply])
    (by norm_num [dist])
  norm_num [dist] at h
end

section
open Complex Filter Function Metric Finset
open scoped BigOperators Topology

theorem refute_exercise_1_13a : ¬ (∀ {f : ℂ → ℂ} (Ω : Set ℂ) (a b : Ω) (h : IsOpen Ω)
  (hf : DifferentiableOn ℂ f Ω) (hc : ∃ (c : ℝ), ∀ z ∈ Ω, (f z).re = c),
  f a = f b) := by
  intro claim
  let Ω := {z : ℂ | z.re ≠ 0}
  let g : ℂ → ℂ := fun z => if z.re < 0 then 0 else I
  have hd : DifferentiableOn ℂ g Ω := by
    intro z hz
    rcases lt_or_gt_of_ne (show z.re ≠ 0 from hz) with hn | hp
    · apply DifferentiableAt.differentiableWithinAt
      apply (differentiableAt_const (c := (0 : ℂ)) (x := z)).congr_of_eventuallyEq
      filter_upwards [(isOpen_lt continuous_re (continuous_const (y := (0 : ℝ)))).mem_nhds hn]
        with w hw using if_pos hw
    · apply DifferentiableAt.differentiableWithinAt
      apply (differentiableAt_const (c := I) (x := z)).congr_of_eventuallyEq
      filter_upwards [(isOpen_lt (continuous_const (y := (0 : ℝ))) continuous_re).mem_nhds hp]
        with w hw using if_neg (not_lt.mpr (le_of_lt hw))
  have h := claim (f := g) Ω ⟨-1, by simp [Ω]⟩ ⟨1, by simp [Ω]⟩
    (isOpen_ne_fun continuous_re continuous_const) hd
    ⟨0, fun z _ => by simp only [g]; split <;> simp⟩
  norm_num [g, Complex.I_ne_zero.symm] at h
end

#print axioms reciprocal_boundary
#print axioms refute_exercise_1_19b
#print axioms powers_converge
#print axioms refute_exercise_3_63b
#print axioms partial_sums_at_zero
#print axioms refute_exercise_8_3_6a
#print axioms refute_exercise_1_19
#print axioms refute_exercise_1_13a
