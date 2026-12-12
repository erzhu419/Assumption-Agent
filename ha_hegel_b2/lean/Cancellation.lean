import Mathlib

open Filter MeasureTheory
open scoped Topology

theorem cancel_bound (a b x : ℝ) :
    ‖(1 - Real.cos (b*x)) / (x^2+a^2)‖ ≤ (2+b^2) / (x^2+1) := by
  have hden : 0 ≤ x^2 + a^2 := by positivity
  rcases eq_or_lt_of_le hden with heq | hpos
  · rw [← heq, div_zero, norm_zero]
    positivity
  have hnonneg : 0 ≤ 1 - Real.cos (b*x) := sub_nonneg.mpr (Real.cos_le_one _)
  have hlarge : 1 - Real.cos (b*x) ≤ 2 := by linarith [Real.neg_one_le_cos (b*x)]
  have hsmall : 1 - Real.cos (b*x) ≤ b^2 * x^2 := by
    rw [← mul_pow]
    linarith [Real.one_sub_sq_div_two_le_cos (x := b*x), sq_nonneg (b*x)]
  rw [Real.norm_eq_abs, abs_of_nonneg (div_nonneg hnonneg hden),
      div_le_div_iff₀ hpos (by positivity)]
  calc
    (1 - Real.cos (b*x)) * (x^2+1) =
        (1 - Real.cos (b*x)) * x^2 + (1 - Real.cos (b*x)) := by ring
    _ ≤ 2 * x^2 + b^2 * x^2 :=
        add_le_add (mul_le_mul_of_nonneg_right hlarge (sq_nonneg _)) hsmall
    _ = (2+b^2) * x^2 := by ring
    _ ≤ (2+b^2) * (x^2+a^2) :=
        mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (sq_nonneg _)) (by positivity)

theorem cancel_scalar_limit (b : ℝ) :
    Tendsto (fun a : ℝ => Real.pi * (1 / a) - Real.pi * (Real.exp (-(a * |b|)) / a))
      (𝓝[>] 0) (𝓝 (Real.pi * |b|)) := by
  have hd : HasDerivAt (fun a : ℝ => 1 - Real.exp (-(a * |b|))) |b| 0 := by
    simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const |b|).neg.exp.const_sub (1 : ℝ))
  apply (hd.tendsto_slope_zero_right.const_mul Real.pi).congr'
  filter_upwards with a
  simp only [smul_eq_mul, zero_add, zero_mul, neg_zero, Real.exp_zero, sub_self,
    sub_zero, div_eq_mul_inv]
  ring

/-- New target. The only integral identity needed here is the positive-scale transform. -/
theorem transfer_cancellation
    (regular : ∀ (a b : ℝ), 0 < a →
      Integrable (fun x : ℝ => Real.cos (b*x) / (x^2+a^2)) ∧
      (∫ x : ℝ, Real.cos (b*x) / (x^2+a^2)) = Real.pi * (Real.exp (-(a*|b|)) / a))
    (b : ℝ) :
    Integrable (fun x : ℝ => (1 - Real.cos (b*x)) / x^2) ∧
    (∫ x : ℝ, (1 - Real.cos (b*x)) / x^2) = Real.pi * |b| := by
  let G : ℝ → ℝ → ℝ := fun a x => (1 - Real.cos (b*x)) / (x^2+a^2)
  let g : ℝ → ℝ := fun x => (1 - Real.cos (b*x)) / x^2
  let bound : ℝ → ℝ := fun x => (2+b^2) / (x^2+1)
  have majorant : Integrable bound := by
    have h := (regular 1 0 (by norm_num)).1.const_mul (2+b^2)
    simpa [bound, mul_div_assoc'] using h
  have gm (a : ℝ) : Measurable (G a) := by
    dsimp [G]
    fun_prop
  have gi : Integrable g := by
    apply majorant.mono'
    · have : Measurable g := by dsimp [g]; fun_prop
      exact this.aestronglyMeasurable
    · exact ae_of_all _ fun x => by simpa [g, bound] using cancel_bound 0 b x
  have point (x : ℝ) : Tendsto (fun a => G a x) (𝓝[>] 0) (𝓝 (g x)) := by
    by_cases hx : x = 0
    · subst x
      simp [g, G, tendsto_const_nhds]
    have hc : ContinuousAt (fun a : ℝ => G a x) 0 := by
      apply continuousAt_const.div (by fun_prop)
      simpa using pow_ne_zero 2 hx
    simpa [ContinuousWithinAt, G, g] using hc.continuousWithinAt (s := Set.Ioi 0)
  have limit : Tendsto (fun a => ∫ x : ℝ, G a x) (𝓝[>] 0) (𝓝 (∫ x : ℝ, g x)) := by
    apply tendsto_integral_filter_of_dominated_convergence bound
    · exact Eventually.of_forall (fun a => (gm a).aestronglyMeasurable)
    · exact Eventually.of_forall (fun a => ae_of_all _ (fun x => cancel_bound a b x))
    · exact majorant
    · exact ae_of_all _ point
  have eval : Tendsto (fun a => ∫ x : ℝ, G a x) (𝓝[>] 0) (𝓝 (Real.pi * |b|)) := by
    refine Tendsto.congr' ?_ (cancel_scalar_limit b)
    filter_upwards [self_mem_nhdsWithin] with a ha
    have ha' : 0 < a := ha
    obtain ⟨hi, hv⟩ := regular a b ha'
    obtain ⟨hz, he⟩ := regular a 0 ha'
    simp only [zero_mul, Real.cos_zero, abs_zero, mul_zero, neg_zero, Real.exp_zero] at hz he
    dsimp only [G]
    simp_rw [sub_div]
    rw [integral_sub hz hi, he, hv]
  exact ⟨gi, tendsto_nhds_unique limit eval⟩

theorem singular_default
    (singular : ∀ b y : ℝ, 0 < y →
      ¬ IntervalIntegrable (fun x : ℝ => Real.cos (b*x) / (x^2+(0:ℝ)^2)) volume (-y) y)
    (b : ℝ) : (∫ x : ℝ, Real.cos (b*x) / x^2) = 0 := by
  apply integral_undef
  intro h
  apply singular b 1 (by norm_num)
  simpa only [zero_pow (by decide : 2 ≠ 0), add_zero] using
    (h.intervalIntegrable : IntervalIntegrable _ volume (-1 : ℝ) 1)

theorem derive_sinc
    (h : ∀ b : ℝ, Integrable (fun x : ℝ => (1 - Real.cos (b*x)) / x^2) ∧
      (∫ x : ℝ, (1 - Real.cos (b*x)) / x^2) = Real.pi * |b|) :
    Integrable (fun x : ℝ => (Real.sin x / x)^2) ∧
      (∫ x : ℝ, (Real.sin x / x)^2) = Real.pi := by
  have eq : (fun x : ℝ => (Real.sin x / x)^2) =
      fun x : ℝ => ((1 - Real.cos (2*x)) / x^2) / 2 := by
    funext x
    have trig : 1 - Real.cos (2*x) = 2 * Real.sin x ^ 2 := by
      rw [Real.cos_two_mul]
      linarith [Real.sin_sq_add_cos_sq x]
    rw [div_pow, trig, div_eq_mul_inv, div_eq_mul_inv, div_eq_mul_inv]
    ring
  rw [eq]
  refine ⟨(h 2).1.div_const 2, ?_⟩
  rw [integral_div, (h 2).2, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  ring

/-- Separate subtraction of the default integrals gives the right number
only at the trivial frequency. -/
theorem subtraction_criterion
    (value : ∀ b : ℝ, (∫ x : ℝ, (1 - Real.cos (b*x)) / x^2) = Real.pi * |b|)
    (zero : ∀ b : ℝ, (∫ x : ℝ, Real.cos (b*x) / x^2) = 0) (b : ℝ) :
    ((∫ x : ℝ, (1 - Real.cos (b*x)) / x^2) =
      (∫ x : ℝ, 1 / x^2) - (∫ x : ℝ, Real.cos (b*x) / x^2)) ↔ b = 0 := by
  have one : (∫ x : ℝ, 1 / x^2) = 0 := by simpa using zero 0
  rw [value b, one, zero b, sub_zero]
  simp [Real.pi_ne_zero]
