import Mathlib

def radiusLaw (p q : ℝ) : Prop :=
  ∀ (n : ℕ) (a b c x : EuclideanSpace ℝ (Fin n)) (r : ℝ),
    r > 0 → 3 • c = 4 • b - a →
    3 * r = 2 * ‖p • (x - b) + q • (b - a)‖ →
    (‖x - a‖ = 2 * ‖x - b‖ ↔ ‖x - c‖ = r)

def probe (p q t d : ℝ) : Prop :=
  p*t+q*d ≠ 0 → (|t+d| = 2*|t| ↔ |3*t-d| = 2*|p*t+q*d|)

theorem specialize_law (p q : ℝ) (h : radiusLaw p q) (t d : ℝ) : probe p q t d := by
  intro hne
  let v : ℝ → EuclideanSpace ℝ (Fin 1) := fun r => fun _ => r
  have nr (u : EuclideanSpace ℝ (Fin 1)) : ‖u‖ = |u 0| := by
    simp [EuclideanSpace.norm_eq, Real.norm_eq_abs, Real.sqrt_sq_eq_abs]
  have hc : 3 • v (4*d) = 4 • v (3*d) - v 0 := by
    ext i
    simp [v, nsmul_eq_mul]
    ring
  have hr : 3 * (2 * |p*t+q*d|) =
      2 * ‖p • (v (3*(t+d)) - v (3*d)) + q • (v (3*d) - v 0)‖ := by
    rw [nr]
    simp [v, smul_eq_mul]
    rw [show p * (3*(t+d) - 3*d) + q * (3*d) = 3*(p*t+q*d) by ring, abs_mul]
    norm_num
    ring
  have H := h 1 (v 0) (v (3*d)) (v (4*d)) (v (3*(t+d))) (2*|p*t+q*d|)
    (mul_pos (by norm_num) (abs_pos.mpr hne)) hc hr
  simp only [nr, PiLp.sub_apply, v, sub_zero] at H
  rw [show 3*(t+d)-3*d = 3*t by ring, show 3*(t+d)-4*d = 3*t-d by ring,
    abs_mul, abs_mul] at H
  norm_num at H
  rw [← H]
  constructor <;> intro heq <;> linarith

theorem necessary (p q : ℝ) (h1 : probe p q (-1) 3) (h2 : probe p q 1 1)
    (h3 : probe p q 1 9) (h4 : probe p q 5 9) :
    p = 0 ∧ (q = 0 ∨ q = 1 ∨ q = -1) := by
  have a : p*(-1)+q*3 = 0 ∨ |p*(-1)+q*3| = 3 := by
    by_cases e : p*(-1)+q*3 = 0
    · exact Or.inl e
    right
    have eq := (h1 e).mp (by norm_num)
    norm_num at eq ⊢
    linarith
  have b : p*1+q*1 = 0 ∨ |p*1+q*1| = 1 := by
    by_cases e : p*1+q*1 = 0
    · exact Or.inl e
    right
    have eq := (h2 e).mp (by norm_num)
    norm_num at eq ⊢
    linarith
  have c : p*1+q*9 ≠ 3 ∧ p*1+q*9 ≠ -3 := by
    constructor <;> intro e
    all_goals
      have eq := h3 (by intro f; linarith)
      rw [e] at eq
      norm_num at eq
  have d : p*5+q*9 ≠ 3 ∧ p*5+q*9 ≠ -3 := by
    constructor <;> intro e
    all_goals
      have eq := h4 (by intro f; linarith)
      rw [e] at eq
      norm_num at eq
  rw [abs_eq (by norm_num : (0 : ℝ) ≤ 3)] at a
  rw [abs_eq (by norm_num : (0 : ℝ) ≤ 1)] at b
  rcases a with a | a | a <;> rcases b with b | b | b
  · exact ⟨by linarith, Or.inl (by linarith)⟩
  · exact (c.1 (by linarith)).elim
  · exact (c.2 (by linarith)).elim
  · exact (d.1 (by linarith)).elim
  · exact ⟨by linarith, Or.inr (Or.inl (by linarith))⟩
  · exact (c.1 (by linarith)).elim
  · exact (d.2 (by linarith)).elim
  · exact (c.2 (by linarith)).elim
  · exact ⟨by linarith, Or.inr (Or.inr (by linarith))⟩


theorem radius_identity {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (t d : E) :
    ‖(3:ℝ) • t - d‖^2 - (2 * ‖d‖)^2 =
      -3 * (‖t+d‖^2 - (2 * ‖t‖)^2) := by
  rw [norm_sub_sq_real, norm_add_sq_real, real_inner_smul_left, norm_smul,
      Real.norm_of_nonneg (by norm_num : (3:ℝ) ≥ 0)]
  ring

theorem radius_correct {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a b c x : E) (r : ℝ) (hr : r > 0)
    (hc : 3 • c = 4 • b - a) (hd : 3 * r = 2 * ‖b - a‖) :
    ‖x - a‖ = 2 * ‖x - b‖ ↔ ‖x - c‖ = r := by
  have h3 (v : E) : (3:ℝ) • v = 3 • v := by
    exact_mod_cast (Nat.cast_smul_eq_nsmul ℝ 3 v)
  have link : (3:ℝ) • (x-c) = (3:ℝ) • (x-b) - (b-a) := by
    rw [h3, smul_sub, hc, h3, smul_sub]
    simp only [show (4:ℕ) = 3+1 by decide, add_smul, one_smul]
    abel
  have formula := radius_identity (x-b) (b-a)
  rw [← link, norm_smul, Real.norm_of_nonneg (by norm_num : (3:ℝ) ≥ 0),
      show x-b+(b-a) = x-a by abel, ← hd] at formula
  rw [← sq_eq_sq₀ (norm_nonneg (x-a)) (by positivity : 0 ≤ 2 * ‖x-b‖),
      ← sq_eq_sq₀ (norm_nonneg (x-c)) hr.le]
  constructor <;> intro eq <;> nlinarith

/-- The four directions retained from the finite search. The driver proves
that these are exactly the directions selected by the recorded algorithm. -/
def passes (p q : ℝ) : Prop :=
  probe p q (-1) 3 ∧ probe p q 1 1 ∧ probe p q 1 9 ∧ probe p q 5 9

theorem classification (p q : ℝ) :
    radiusLaw p q ↔ p = 0 ∧ (q = 0 ∨ q = 1 ∨ q = -1) := by
  constructor
  · intro h
    apply necessary <;> apply specialize_law p q h
  · rintro ⟨rfl, h⟩ n a b c x r hr hc hd
    rcases h with rfl | rfl | rfl
    · simp at hd
      linarith
    · apply radius_correct a b c x r hr hc
      simpa using hd
    · apply radius_correct a b c x r hr hc
      simpa only [zero_smul, zero_add, neg_smul, one_smul, norm_neg] using hd

theorem exact_basis (p q : ℝ) : passes p q ↔ radiusLaw p q := by
  constructor
  · rintro ⟨a, b, c, e⟩
    exact (classification p q).mpr (necessary p q a b c e)
  · intro h
    unfold passes
    exact ⟨specialize_law p q h _ _, specialize_law p q h _ _,
           specialize_law p q h _ _, specialize_law p q h _ _⟩

theorem nonzero_classification (p q : ℝ) (hn : p ≠ 0 ∨ q ≠ 0) :
    radiusLaw p q ↔ p = 0 ∧ (q = 1 ∨ q = -1) := by
  rw [classification]
  tauto

theorem source_fails : ¬ radiusLaw 1 0 := by
  rw [classification]
  norm_num

theorem failA (t d : ℝ) (h : ¬ probe (3/2) (1/2) t d) :
    (t ≠ 0 ∨ d ≠ 0) ∧ (d = t ∨ d = 0 ∨ t = 0) := by
  constructor
  · by_contra hx
    push_neg at hx
    exact h (by intro hn; exact (hn (by simp [hx.1, hx.2])).elim)
  · by_contra hx
    push_neg at hx
    apply h
    intro hn
    have twice (a : ℝ) : 2 * |a| = |2 * a| := by rw [abs_mul]; norm_num
    rw [twice, twice, abs_eq_abs, abs_eq_abs]
    constructor
    · rintro (e | e)
      · exact (hx.1 (by linarith)).elim
      · exact (hn (by linarith)).elim
    · rintro (e | e)
      · exact (hx.2.1 (by linarith)).elim
      · exact (hx.2.2 (by linarith)).elim

theorem failB (t d : ℝ) (h : ¬ probe 2 (-2) t d) :
    (t ≠ 0 ∨ d ≠ 0) ∧ (d = -3*t ∨ 3*d = t ∨ 5*d = 7*t) := by
  constructor
  · by_contra hx
    push_neg at hx
    exact h (by intro hn; exact (hn (by simp [hx.1, hx.2])).elim)
  · by_contra hx
    push_neg at hx
    apply h
    intro hn
    have twice (a : ℝ) : 2 * |a| = |2 * a| := by rw [abs_mul]; norm_num
    rw [twice, twice, abs_eq_abs, abs_eq_abs]
    constructor
    · rintro (e | e)
      · exact (hn (by linarith)).elim
      · exact (hx.1 (by linarith)).elim
    · rintro (e | e)
      · exact (hx.2.1 (by linarith)).elim
      · exact (hx.2.2 (by linarith)).elim

theorem failC (t d : ℝ) (h : ¬ probe (3/4) (1/4) t d) : t ≠ 0 ∧ d = 9*t := by
  by_contra bad
  apply h
  intro hn
  have twice (z : ℝ) : 2*|z| = |2*z| := by rw [abs_mul]; norm_num
  rw [twice, twice, abs_eq_abs, abs_eq_abs]
  constructor
  · rintro (e | e)
    · left; linarith
    · exact (hn (by linarith)).elim
  · rintro (e | e)
    · left; linarith
    · exfalso
      apply bad
      refine ⟨?_, by linarith⟩
      intro z
      apply hn
      linarith

theorem failD (t d : ℝ) (h : ¬ probe (3/4) (-3/4) t d) : t ≠ 0 ∧ 5*d = 9*t := by
  by_contra bad
  apply h
  intro hn
  have twice (z : ℝ) : 2*|z| = |2*z| := by rw [abs_mul]; norm_num
  rw [twice, twice, abs_eq_abs, abs_eq_abs]
  constructor
  · rintro (e | e)
    · exact (hn (by linarith)).elim
    · left; linarith
  · rintro (e | e)
    · right; linarith
    · exfalso
      apply bad
      refine ⟨?_, by linarith⟩
      intro z
      apply hn
      linarith

/-- Any finite set of scalar directions detecting every invalid real pair
must include a separate failure for each of four disjoint error sets. -/
theorem minimum_size (S : Finset (ℝ × ℝ))
    (complete : ∀ p q : ℝ, (∀ u ∈ S, probe p q u.1 u.2) → radiusLaw p q) :
    4 ≤ S.card := by
  classical
  have witness (p q : ℝ) (hp : p ≠ 0) : ∃ u ∈ S, ¬ probe p q u.1 u.2 := by
    by_contra! hall
    exact hp ((classification p q).mp (complete p q hall)).1
  obtain ⟨a, ma, na⟩ := witness (3/2) (1/2) (by norm_num)
  obtain ⟨b, mb, nb⟩ := witness 2 (-2) (by norm_num)
  obtain ⟨c, mc, nc⟩ := witness (3/4) (1/4) (by norm_num)
  obtain ⟨d, md, nd⟩ := witness (3/4) (-3/4) (by norm_num)
  obtain ⟨a0, ha⟩ := failA _ _ na
  obtain ⟨b0, hb⟩ := failB _ _ nb
  obtain ⟨c0, hc⟩ := failC _ _ nc
  obtain ⟨d0, hd⟩ := failD _ _ nd
  have ab : a ≠ b := by
    rintro rfl
    rcases a0 with n | n <;> rcases ha with h | h | h <;>
      rcases hb with g | g | g <;> apply n <;> linarith
  have ac : a ≠ c := by
    rintro rfl
    rcases ha with h | h | h <;> apply c0 <;> linarith
  have ad : a ≠ d := by
    rintro rfl
    rcases ha with h | h | h <;> apply d0 <;> linarith
  have bc : b ≠ c := by
    rintro rfl
    rcases hb with h | h | h <;> apply c0 <;> linarith
  have bd : b ≠ d := by
    rintro rfl
    rcases hb with h | h | h <;> apply d0 <;> linarith
  have cd : c ≠ d := by
    rintro rfl
    apply d0
    linarith
  have sub : ({a, b, c, d} : Finset (ℝ × ℝ)) ⊆ S := by
    intro u hu
    simp only [Finset.mem_insert, Finset.mem_singleton] at hu
    rcases hu with rfl | rfl | rfl | rfl <;> assumption
  have size : ({a, b, c, d} : Finset (ℝ × ℝ)).card = 4 := by
    simp [ab, ac, ad, bc, bd, cd]
  exact size ▸ Finset.card_le_card sub
