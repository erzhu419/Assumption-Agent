import RelayFourier
open MeasureTheory
noncomputable section
namespace Spectrum

abbrev Terms := List (ℝ × ℝ)
def wave (s : Terms) (x : ℝ) := (s.map (fun p => p.1 * Real.cos (p.2*x))).sum
def mass (s : Terms) := (s.map Prod.fst).sum
def signal (s : Terms) (a x : ℝ) := wave s x / (x^2 + a^2)
def unitValue (a b : ℝ) :=
  if a = 0 then -(Real.pi * |b|) else Real.pi * (Real.exp (-(|a| * |b|)) / |a|)
def answer (s : Terms) (a : ℝ) := (s.map (fun p => p.1 * unitValue a p.2)).sum
def atom (a b x : ℝ) :=
  (Real.cos (b*x) - (if a = 0 then 1 else 0)) / (x^2 + a^2)
def remainder (s : Terms) (a x : ℝ) :=
  (wave s x - (if a = 0 then mass s else 0)) / (x^2 + a^2)

theorem assemble
    (h : ∀ a b : ℝ, Integrable (atom a b) ∧ (∫ x : ℝ, atom a b x) = unitValue a b)
    (s : Terms) (a : ℝ) :
    Integrable (remainder s a) ∧ (∫ x : ℝ, remainder s a x) = answer s a := by
  induction s with
  | nil =>
    have hz : remainder [] a = fun _ => 0 := by
      funext x
      simp [remainder, wave, mass]
    rw [hz]
    exact ⟨integrable_zero _ _ _, by simp [answer]⟩
  | cons p s ih =>
    rcases p with ⟨c, b⟩
    have he : remainder ((c, b) :: s) a =
        fun x => c * atom a b x + remainder s a x := by
      funext x
      by_cases ha : a = 0 <;> simp [remainder, atom, wave, mass, ha] <;> ring
    rw [he]
    have hc := (h a b).1.const_mul c
    refine ⟨hc.add ih.1, ?_⟩
    have hci : (∫ x : ℝ, c * atom a b x) = c * ∫ x : ℝ, atom a b x :=
      integral_smul c (atom a b)
    rw [integral_add hc ih.1, hci, (h a b).2, ih.2]
    simp [answer]
theorem obstruction (bad : ¬ Integrable (fun x : ℝ => 1 / x^2)) (s : Terms)
    (h : Integrable (remainder s 0)) (hs : Integrable (signal s 0)) : mass s = 0 := by
  by_contra hm
  apply bad
  have he : (fun x : ℝ => (signal s 0 x - remainder s 0 x) / mass s) =
      (fun x : ℝ => 1 / x^2) := by
    funext x
    simp only [signal, remainder, if_true, zero_pow (by decide : 2 ≠ 0),
      add_zero, ← sub_div, sub_sub_cancel]
    rw [div_right_comm, div_self hm]
  rw [← he]
  exact (hs.sub h).div_const (mass s)

theorem atom_ok (a b : ℝ) :
    Integrable (atom a b) ∧ (∫ x : ℝ, atom a b x) = unitValue a b := by
  by_cases ha : a = 0
  · subst a
    have h := cancellation_checked b
    have eq : atom 0 b = fun x : ℝ => -((1 - Real.cos (b*x)) / x^2) := by
      funext x
      simp [atom, ← neg_div]
    rw [eq, integral_neg, h.2]
    exact ⟨h.1.neg, by simp [unitValue]⟩
  · unfold atom
    simpa [unitValue, ha] using cosine_transform a b ha

theorem bad : ¬ Integrable (fun x : ℝ => 1 / x^2) := by
  intro h
  apply singular_not_integrable 0 1 (by norm_num)
  simpa using (h.intervalIntegrable :
    IntervalIntegrable (fun x : ℝ => 1 / x^2) volume (-1 : ℝ) 1)

theorem eq_of_guard (s : Terms) (a : ℝ) (h : a ≠ 0 ∨ mass s = 0) :
    signal s a = remainder s a := by
  funext x
  rcases h with h|h <;> simp [signal, remainder, h]

theorem criterion (s : Terms) (a : ℝ) :
    Integrable (signal s a) ↔ a ≠ 0 ∨ mass s = 0 := by
  constructor
  · intro hs
    by_cases ha : a = 0
    · subst a
      exact Or.inr (obstruction bad s (assemble atom_ok s 0).1 hs)
    exact Or.inl ha
  · intro h
    rw [eq_of_guard s a h]
    exact (assemble atom_ok s a).1

theorem value (s : Terms) (a : ℝ) (h : Integrable (signal s a)) :
    (∫ x : ℝ, signal s a x) = answer s a := by
  rw [eq_of_guard s a ((criterion s a).mp h)]
  exact (assemble atom_ok s a).2

def moment (s : Terms) := (s.map (fun p => p.1 * |p.2|)).sum

theorem zeroAnswer (s : Terms) : answer s 0 = Real.pi * (-(moment s)) := by
  induction s with
  | nil => simp [answer, moment]
  | cons p s ih =>
    change p.1 * unitValue 0 p.2 + answer s 0 =
      Real.pi * (-(p.1 * |p.2| + moment s))
    rw [ih]
    simp only [unitValue, if_true]
    ring

theorem zero_value_iff (s : Terms) (q : ℝ) :
    (Integrable (signal s 0) ∧ (∫ x : ℝ, signal s 0 x) = Real.pi*q) ↔
    (mass s = 0 ∧ -moment s = q) := by
  constructor
  · rintro ⟨hi, hv⟩
    rw [value s 0 hi, zeroAnswer] at hv
    exact ⟨by simpa using (criterion s 0).mp hi, mul_left_cancel₀ Real.pi_ne_zero hv⟩
  · rintro ⟨hm, hv⟩
    have hi := (criterion s 0).mpr (Or.inr hm)
    exact ⟨hi, by rw [value s 0 hi, zeroAnswer, hv]⟩

theorem empty : Integrable (signal [] 0) := by
  rw [criterion]
  norm_num [mass]

theorem signed : Integrable (signal [(1,2),(-2,2)] (-3)) := by
  rw [criterion]
  norm_num [mass]

theorem singular : ¬ Integrable (signal [(1,2),(-2,2)] 0) := by
  rw [criterion]
  norm_num [mass]

theorem cancelled :
    Integrable (signal [(3,0),(-1,2),(-2,-2)] 0) ∧
    (∫ x : ℝ, signal [(3,0),(-1,2),(-2,-2)] 0 x) = Real.pi*6 := by
  rw [zero_value_iff]
  norm_num [mass, moment]

end Spectrum
end

#print axioms Spectrum.criterion
#print axioms Spectrum.value
#print axioms Spectrum.zero_value_iff
#print axioms Spectrum.empty
#print axioms Spectrum.signed
#print axioms Spectrum.singular
#print axioms Spectrum.cancelled
