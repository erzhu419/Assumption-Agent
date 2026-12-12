import Mathlib

open Fintype Set Real Ideal Polynomial
open scoped BigOperators

theorem tripotent_central {R : Type*} [Ring R] (h : ∀ x : R, x ^ 3 = x)
    (x : R) : x ∈ Subring.center R := by
  have vanish (u y v : R) (hv : v * u = 0) : u * y * v = 0 := by
    have hz : (u * y * v)^2 = 0 := by
      calc
        _ = u * y * (v * u) * y * v := by noncomm_ring
        _ = 0 := by simp [hv]
    calc
      _ = (u * y * v)^3 := (h _).symm
      _ = 0 := by rw [pow_succ, hz, zero_mul]
  have central_sq (z : R) : z^2 ∈ Subring.center R := by
    have he : z^2 * z^2 = z^2 := by
      calc
        _ = z^3 * z := by noncomm_ring
        _ = z^2 := by rw [h z, pow_two]
    apply Subring.mem_center_iff.mpr
    intro y
    have hl := vanish (1 - z^2) y (z^2) (by rw [mul_sub, mul_one, he, sub_self])
    have hr := vanish (z^2) y (1 - z^2) (by rw [sub_mul, one_mul, he, sub_self])
    rw [sub_mul, one_mul, sub_mul] at hl
    rw [mul_sub, mul_one] at hr
    exact (sub_eq_zero.mp hl).trans (sub_eq_zero.mp hr).symm
  have hx : x = 4*x^2 - (x+1)^2 + 1 := by
    calc
      _ = 4*x^2 - (x+1)^2 + 1 + ((x-1)^3-(x-1)) - (x^3-x) := by noncomm_ring
      _ = _ := by rw [h (x-1), h x, sub_self, sub_self, add_zero, sub_zero]
  have hfour : (4 : R) ∈ Subring.center R :=
    Subring.mem_center_iff.mpr fun g => by noncomm_ring
  rw [hx]
  exact (Subring.center R).add_mem
    ((Subring.center R).sub_mem
      ((Subring.center R).mul_mem hfour (central_sq x))
      (central_sq (x+1))) (Subring.center R).one_mem

def exercise_4_2_5 {R : Type*} [Ring R] (h : ∀ x : R, x ^ 3 = x) : CommRing R :=
  { ‹Ring R› with
    mul_comm := fun x y => Subring.mem_center_iff.mp (tripotent_central h y) x }

theorem exercise_4_2_5_preserves {R : Type*} [Ring R] (h : ∀ x : R, x ^ 3 = x) :
    (exercise_4_2_5 h).toRing = ‹Ring R› := rfl

#print axioms tripotent_central
#print axioms exercise_4_2_5
#print axioms exercise_4_2_5_preserves
