import Mathlib

open Complex Filter Function Metric Finset
open scoped BigOperators Topology



theorem exercise_3_3 (a : ℝ) (ha : 0 < a) :
    Tendsto (λ y => ∫ x in -y..y, Real.cos x / (x ^ 2 + a ^ 2))
    atTop (𝓝 (Real.pi * (Real.exp (-a) / a))):= by
  let F : (ℝ → ℂ) → ℝ → ℂ := Real.fourierIntegral
  have hFourier (u : ℝ → ℂ) (s : ℝ) :
      F u s = ∫ x : ℝ, Complex.exp (-(2 : ℂ) * ↑Real.pi * ↑x * ↑s * I) * u x := by
    dsimp only [F]
    rw [Real.fourierIntegral_eq]
    apply MeasureTheory.integral_congr_ae
    filter_upwards [] with x
    have hxs : inner x s = x * s := by
      rfl
    rw [hxs]
    change (Real.fourierChar (-(x * s)) : ℂ) * u x = _
    congr 1
    change Complex.exp (↑(2 * Real.pi * (-(x * s))) * I) = _
    congr 1
    push_cast
    ring
  have hlim {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
      [CompleteSpace E] {u : ℝ → E} (hu : MeasureTheory.Integrable u) :
      Tendsto (fun y : ℝ => ∫ x in -y..y, u x) atTop (𝓝 (∫ x, u x)) := by
    exact MeasureTheory.intervalIntegral_tendsto_integral hu tendsto_neg_atTop_atBot tendsto_id
  have hneg : MeasureTheory.MeasurePreserving (fun x : ℝ => -x)
      MeasureTheory.volume MeasureTheory.volume := by
    exact MeasureTheory.Measure.measurePreserving_neg _
  have hpow : MeasureTheory.IntegrableOn (fun x : ℝ => x ^ (-2 : ℝ)) (Set.Ioi 1) := by
    apply integrableOn_Ioi_rpow_of_lt <;> norm_num
  have hIntegrable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
      {u : ℝ → E} (hu : Continuous u) (C : ℝ)
      (hb : ∀ x : ℝ, ‖u x‖ * x ^ 2 ≤ C) : MeasureTheory.Integrable u := by
    have half (v : ℝ → E) (hv : Continuous v)
        (hvB : ∀ x : ℝ, ‖v x‖ * x ^ 2 ≤ C) :
        MeasureTheory.IntegrableOn v (Set.Ici 0) := by
      have hc : MeasureTheory.IntegrableOn v (Set.Icc 0 1) := hv.integrableOn_Icc
      have ht : MeasureTheory.IntegrableOn v (Set.Ioi 1) := by
        apply (hpow.const_mul C).mono' hv.aestronglyMeasurable
        filter_upwards [MeasureTheory.ae_restrict_mem
          (μ := MeasureTheory.volume) (measurableSet_Ioi (a := (1 : ℝ)))] with x hx
        have hx0 : 0 < x := lt_trans zero_lt_one hx
        change ‖v x‖ ≤ C * x ^ (-2 : ℝ)
        rw [show (-2 : ℝ) = -(↑(2 : ℕ) : ℝ) by norm_num,
          Real.rpow_neg hx0.le, Real.rpow_natCast, ← div_eq_mul_inv]
        exact (le_div_iff₀ (by positivity)).2 (hvB x)
      have hs : Set.Icc (0 : ℝ) 1 ∪ Set.Ioi 1 = Set.Ici 0 := by
        ext x
        simp only [Set.mem_Ici, Set.mem_union, Set.mem_Icc, Set.mem_Ioi]
        constructor
        · rintro (h | h)
          · exact h.1
          · linarith
        · intro h
          rcases le_or_gt x 1 with hx | hx
          · exact Or.inl ⟨h, hx⟩
          · exact Or.inr hx
      rw [← hs]
      exact hc.union ht
    have hp := half u hu hb
    have hm := half (fun x => u (-x)) (hu.comp continuous_neg) (fun x => by
      simpa only [neg_sq] using hb (-x))
    have hpre : (fun x : ℝ => -x) ⁻¹' Set.Iic 0 = Set.Ici 0 := by
      ext x
      simp
    have hmp : MeasureTheory.MeasurePreserving (fun x : ℝ => -x)
        (MeasureTheory.volume.restrict (Set.Ici 0))
        (MeasureTheory.volume.restrict (Set.Iic 0)) := by
      simpa only [hpre] using hneg.restrict_preimage
        (measurableSet_Iic (a := (0 : ℝ)))
    have hm' : MeasureTheory.Integrable (u ∘ fun x : ℝ => -x)
        (MeasureTheory.volume.restrict (Set.Ici 0)) := hm
    have hn : MeasureTheory.IntegrableOn u (Set.Iic 0) := by
      change MeasureTheory.Integrable u (MeasureTheory.volume.restrict (Set.Iic 0))
      rw [← hmp.map_eq]
      exact (MeasureTheory.integrable_map_measure
          hu.aestronglyMeasurable hmp.measurable.aemeasurable).2 hm'
    have hall : Set.Iic (0 : ℝ) ∪ Set.Ici 0 = Set.univ := by
      ext x
      simp [le_total x 0]
    simpa [hall] using hn.union hp
  have hnorm (b : ℂ) : ‖Complex.exp b‖ = Real.exp b.re := by
    rw [Complex.norm_eq_abs, Complex.abs_exp]
  let k : ℝ := 2 * Real.pi * a
  have hk : 0 < k := by dsimp [k]; positivity
  let f : ℝ → ℂ := fun x => Complex.exp (-(k : ℂ) * ↑|x|)
  have hfC : Continuous f := by dsimp [f]; fun_prop
  have hf : MeasureTheory.Integrable f := by
    apply hIntegrable hfC ((2 / k) ^ 2)
    intro x
    change ‖Complex.exp (-(k : ℂ) * ↑|x|)‖ * x ^ 2 ≤ (2 / k) ^ 2
    rw [hnorm, show (-(k : ℂ) * ↑|x|).re = -(k * |x|) by
      simp [Complex.mul_re, neg_mul], Real.exp_neg, inv_mul_eq_div]
    apply (div_le_iff₀ (Real.exp_pos _)).2
    let t := k * |x| / 2
    have ht : 0 ≤ t := by dsimp [t]; positivity
    have hte : t ≤ Real.exp t := by linarith [Real.add_one_le_exp t]
    have hs := mul_le_mul hte hte ht (Real.exp_pos t).le
    rw [← Real.exp_add, show t + t = k * |x| by dsimp [t]; ring] at hs
    have hscale : (2 / k) * t = |x| := by
      dsimp only [t]
      field_simp [hk.ne']; ring
    calc
      x ^ 2 = |x| ^ 2 := (_root_.sq_abs x).symm
      _ = (2 / k) ^ 2 * (t * t) := by rw [← hscale]; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hs (sq_nonneg _)
  let z : ℝ → ℂ := fun s => -(k : ℂ) - 2 * ↑Real.pi * ↑s * I
  have hzRe (s : ℝ) : (z s).re = -k := by
    simp [z, Complex.mul_re, Complex.mul_im]
  have hz (s : ℝ) : z s ≠ 0 := by
    intro h
    have hh := hzRe s
    rw [h, Complex.zero_re] at hh
    linarith
  have hprimitive (b : ℂ) (hb : b ≠ 0) (l r : ℝ) :
      (∫ x in l..r, Complex.exp (b * ↑x)) =
        Complex.exp (b * ↑r) / b - Complex.exp (b * ↑l) / b := by
    have hd (x : ℝ) : HasDerivAt (fun t : ℝ => Complex.exp (b * ↑t) / b)
        (Complex.exp (b * ↑x)) x := by
      have hc : HasDerivAt (fun t : ℝ => (t : ℂ)) 1 x := by
        simpa using (Complex.ofRealCLM.hasFDerivAt (x := x)).hasDerivAt
      convert ((hc.const_mul b).cexp.div_const b) using 1
      simp [hb, mul_comm]
    exact intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun x _ => hd x) (by apply Continuous.intervalIntegrable; fun_prop)
  have hexp (s : ℝ) :
      Tendsto (fun y : ℝ => Complex.exp (z s * ↑y)) atTop (𝓝 0) := by
    rw [tendsto_zero_iff_norm_tendsto_zero]
    simp only [hnorm, Complex.mul_re, Complex.ofReal_re,
      Complex.ofReal_im, mul_zero, sub_zero, hzRe]
    apply Real.tendsto_exp_atBot.comp
    have hh : -k < 0 := neg_lt_zero.mpr hk
    exact tendsto_id.const_mul_atTop_of_neg hh
  let q : ℝ → ℝ := fun x => (a / Real.pi) / (x ^ 2 + a ^ 2)
  have hden (x : ℝ) : 0 < x ^ 2 + a ^ 2 := by positivity
  have hphase (s x : ℝ) :
      ‖Complex.exp (-(2 : ℂ) * ↑Real.pi * ↑x * ↑s * I)‖ = 1 := by
    rw [hnorm]
    simp [Complex.mul_re, Complex.mul_im]
  have hF (s : ℝ) : F f s = (q s : ℂ) := by
    let u : ℝ → ℂ := fun x =>
      Complex.exp (-(2 : ℂ) * ↑Real.pi * ↑x * ↑s * I) * f x
    have huC : Continuous u := by dsimp [u, f]; fun_prop
    have hu : MeasureTheory.Integrable u := by
      apply hf.norm.mono' huC.aestronglyMeasurable
      filter_upwards [] with x
      change ‖Complex.exp (-(2 : ℂ) * ↑Real.pi * ↑x * ↑s * I) * f x‖ ≤ ‖f x‖
      rw [norm_mul, hphase, one_mul]
    have hpos (x : ℝ) (hx : 0 ≤ x) : u x = Complex.exp (z s * ↑x) := by
      dsimp [u, f, z]
      rw [_root_.abs_of_nonneg hx, ← Complex.exp_add]
      congr 1
      ring
    have hnegative (x : ℝ) (hx : x ≤ 0) : u x = Complex.exp (-z (-s) * ↑x) := by
      dsimp [u, f, z]
      rw [_root_.abs_of_nonpos hx, ← Complex.exp_add]
      push_cast
      congr 1
      ring
    have he : (fun y : ℝ => ∫ x in -y..y, u x) =ᶠ[atTop]
        fun y => (Complex.exp (z (-s) * ↑y) - 1) / z (-s) +
          (Complex.exp (z s * ↑y) - 1) / z s := by
      filter_upwards [eventually_ge_atTop (0 : ℝ)] with y hy
      have hleft :
          (∫ x in -y..(0 : ℝ), u x) =
            (Complex.exp (z (-s) * ↑y) - 1) / z (-s) := by
        calc
          (∫ x in -y..(0 : ℝ), u x) =
              ∫ x in -y..(0 : ℝ), Complex.exp (-z (-s) * ↑x) := by
            apply intervalIntegral.integral_congr
            intro x hx
            rw [Set.uIcc_of_le (neg_nonpos.mpr hy)] at hx
            exact hnegative x hx.2
          _ = _ := by
            rw [hprimitive _ (neg_ne_zero.mpr (hz (-s)))]
            simp only [Complex.ofReal_zero, Complex.ofReal_neg, mul_zero, Complex.exp_zero, neg_mul_neg, div_neg, sub_div]; ring
      have hright :
          (∫ x in (0 : ℝ)..y, u x) =
            (Complex.exp (z s * ↑y) - 1) / z s := by
        calc
          (∫ x in (0 : ℝ)..y, u x) =
              ∫ x in (0 : ℝ)..y, Complex.exp (z s * ↑x) := by
            apply intervalIntegral.integral_congr
            intro x hx
            rw [Set.uIcc_of_le hy] at hx
            exact hpos x hx.1
          _ = _ := by rw [hprimitive _ (hz s)]; simp [sub_div]
      change (∫ x in -y..y, u x) = _
      rw [← intervalIntegral.integral_add_adjacent_intervals
        (huC.intervalIntegrable (-y) 0) (huC.intervalIntegrable 0 y), hleft, hright]
    have hone : Tendsto (fun _ : ℝ => (1 : ℂ)) atTop (𝓝 1) := tendsto_const_nhds
    have hl := (((hexp (-s)).sub hone).div_const (z (-s))).add
      (((hexp s).sub hone).div_const (z s))
    have hEq : (∫ x, u x) = (-1 : ℂ) / z (-s) + (-1 : ℂ) / z s := by
      apply tendsto_nhds_unique (hlim hu)
      apply Tendsto.congr' he.symm
      simpa only [zero_sub] using hl
    calc
      F f s = ∫ x, u x := hFourier f s
      _ = (-1 : ℂ) / z (-s) + (-1 : ℂ) / z s := hEq
      _ = (q s : ℂ) := by
        have hpC : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_pos.ne'
        have hdC : (s : ℂ) ^ 2 + (a : ℂ) ^ 2 ≠ 0 := by
          exact_mod_cast (hden s).ne'
        have hI : I ^ 2 = -(1 : ℂ) := Complex.I_sq
        have hz' (t : ℝ) : z t = -(2 : ℂ) * ↑Real.pi * ((a : ℂ) + ↑t * I) := by
          dsimp [z, k]
          push_cast
          ring
        have hprod : z (-s) * z s =
            (2 * (Real.pi : ℂ)) ^ 2 * ((s ^ 2 + a ^ 2 : ℝ) : ℂ) := by
          rw [hz' (-s), hz' s]
          push_cast
          linear_combination (-4 * (Real.pi : ℂ) ^ 2 * (s : ℂ) ^ 2) * hI
        calc
          (-1 : ℂ) / z (-s) + (-1 : ℂ) / z s =
              (-z s - z (-s)) / (z (-s) * z s) := by
            field_simp [hz]; ring
          _ = (q s : ℂ) := by
            rw [hprod, hz' s, hz' (-s)]
            dsimp [q]
            push_cast
            field_simp [hpC, hdC]; ring
  have hqC : Continuous q := by
    exact continuous_const.div (by fun_prop) (fun x => (hden x).ne')
  have hq (x : ℝ) : 0 ≤ q x := by dsimp [q]; positivity
  have hqB (x : ℝ) : q x * x ^ 2 ≤ a / Real.pi := by
    dsimp [q]
    rw [div_mul_eq_mul_div]
    apply (div_le_iff₀ (hden x)).2
    exact mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg a]) (by positivity)
  have hFf : MeasureTheory.Integrable (F f) := by
    rw [show F f = fun x => (q x : ℂ) from funext hF]
    apply hIntegrable (Complex.continuous_ofReal.comp hqC) (a / Real.pi)
    intro x
    simpa [Complex.norm_real, Real.norm_eq_abs, _root_.abs_of_nonneg (hq x)] using hqB x
  let w : ℝ := 1 / (2 * Real.pi)
  have hi : F (F f) (-w) = f w := by
    have hc : ContinuousAt f w := hfC.continuousAt
    dsimp only [F] at hFf ⊢
    rw [← Real.fourierIntegralInv_eq_fourierIntegral_neg]
    exact hf.fourier_inversion hFf hc
  let g : ℝ → ℂ := fun x =>
    Complex.exp (-(2 : ℂ) * ↑Real.pi * ↑x * ↑(-w) * I) * F f x
  have hg : MeasureTheory.Integrable g := by
    have hgC : Continuous g := by
      dsimp only [g]
      simp_rw [hF]
      exact (by fun_prop : Continuous (fun x : ℝ =>
        Complex.exp (-(2 : ℂ) * ↑Real.pi * ↑x * ↑(-w) * I))).mul
        (Complex.continuous_ofReal.comp hqC)
    apply hFf.norm.mono' hgC.aestronglyMeasurable
    filter_upwards [] with x
    change ‖Complex.exp (-(2 : ℂ) * ↑Real.pi * ↑x * ↑(-w) * I) * F f x‖ ≤ ‖F f x‖
    rw [norm_mul, hphase, one_mul]
  have hgi : (∫ x, g x) = f w := (hFourier (F f) (-w)).symm.trans hi
  have hw : 0 < w := by dsimp [w]; positivity
  have hkw : k * w = a := by
    dsimp [k, w]
    field_simp [Real.pi_pos.ne']
  have hfw : (f w).re = Real.exp (-a) := by
    dsimp only [f]
    rw [_root_.abs_of_pos hw, show -(k : ℂ) * ↑w = ((-a : ℝ) : ℂ) by
      rw [← Complex.ofReal_neg, ← Complex.ofReal_mul, neg_mul, hkw]]
    rw [← Complex.ofReal_exp, Complex.ofReal_re]
  let r : ℝ → ℝ := fun x => Real.cos x / (x ^ 2 + a ^ 2)
  have hgre (x : ℝ) : (g x).re = (a / Real.pi) * r x := by
    dsimp only [g]
    rw [hF, show -(2 : ℂ) * ↑Real.pi * ↑x * ↑(-w) * I = (x : ℂ) * I by
      have hp : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_pos.ne'
      dsimp only [w]
      push_cast
      field_simp [hp]]
    rw [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, mul_zero, sub_zero,
        Complex.exp_re]
    simp only [Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
      Complex.I_re, Complex.I_im, mul_zero, zero_mul, mul_one, zero_sub, sub_zero,
      add_zero, Real.exp_zero, one_mul]
    dsimp only [q, r]
    ring
  have hr : MeasureTheory.Integrable r := by
    apply hIntegrable (Real.continuous_cos.div (by fun_prop) (fun x => (hden x).ne')) 1
    intro x
    change ‖Real.cos x / (x ^ 2 + a ^ 2)‖ * x ^ 2 ≤ 1
    rw [Real.norm_eq_abs, _root_.abs_div, _root_.abs_of_pos (hden x), div_mul_eq_mul_div]
    apply (div_le_iff₀ (hden x)).2
    calc
      |Real.cos x| * x ^ 2 ≤ 1 * x ^ 2 :=
        mul_le_mul_of_nonneg_right (_root_.abs_le.mpr ⟨Real.neg_one_le_cos x, Real.cos_le_one x⟩)
          (sq_nonneg x)
      _ ≤ _ := by nlinarith [sq_nonneg a]
  have hre : (∫ x, (g x).re) = (∫ x, g x).re := by
    exact Complex.reCLM.integral_comp_comm hg
  simp_rw [hgre] at hre
  rw [MeasureTheory.integral_mul_left, hgi, hfw] at hre
  have hrval : (∫ x, r x) = Real.pi * (Real.exp (-a) / a) := by
    apply mul_left_cancel₀ (show a / Real.pi ≠ 0 from div_ne_zero ha.ne' Real.pi_pos.ne')
    rw [hre]
    field_simp [ha.ne', Real.pi_pos.ne']; ring
  have ht := hlim hr
  rw [hrval] at ht
  exact ht
#print axioms exercise_3_3
