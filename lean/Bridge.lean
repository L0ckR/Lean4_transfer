import Lean

namespace RuArithmetic

/-- A missing operand or a zero denominator makes the whole expression undefined. -/
def plus (x y : Option Rat) : Option Rat := do
  return (← x) + (← y)

def minus (x y : Option Rat) : Option Rat := do
  return (← x) - (← y)

def times (x y : Option Rat) : Option Rat := do
  return (← x) * (← y)

def divide (x y : Option Rat) : Option Rat := do
  let a ← x
  let b ← y
  if b == 0 then none else some (a / b)

theorem plus_comm (x y : Option Rat) : plus x y = plus y x := by
  cases x <;> cases y <;> simp [plus, Rat.add_comm]

theorem times_comm (x y : Option Rat) : times x y = times y x := by
  cases x <;> cases y <;> simp [times, Rat.mul_comm]

end RuArithmetic
namespace Checked
open RuArithmetic

/-- The extra factor in the rule for division retains the domain of the divisor. -/
def frac (a b : Rat) : Option Rat := if b = 0 then none else some (a / b)

theorem literal (a : Rat) : some (a / 1) = frac a 1 := by
  have h : (1:Rat) ≠ 0 := by decide
  simp [frac, h]

def n (v : Option Rat) : Rat := v.getD 0
def d (v : Option Rat) : Rat := if v.isSome then 1 else 0

theorem restore (v : Option Rat) : v = frac (n v) (d v) := by
  cases v with
  | none => simp [frac,d]
  | some a =>
    have h : (1:Rat) ≠ 0 := by decide
    have e : a / (1:Rat) = a := by
      simpa using (Rat.div_mul_cancel (a:=a) h)
    simp [frac,n,d,h,e]

private theorem rhs (x a b : Rat) (hb : b ≠ 0) (h : x*b=a) : x = a/b := by
  rw [← h, Rat.mul_div_cancel hb]

theorem same {a b c d : Rat} (domain : b = 0 ↔ d = 0)
    (cross : a*d = c*b) : frac a b = frac c d := by
  by_cases hb : b = 0
  · simp [frac,hb,domain.mp hb]
  have hd := mt domain.mpr hb
  simp only [frac, if_neg hb, if_neg hd]
  apply congrArg some
  apply rhs _ _ _ hd
  calc
    a / b * d = a * d / b := by
      apply rhs _ _ _ hb
      rw [Rat.mul_assoc, Rat.mul_comm d, ← Rat.mul_assoc, Rat.div_mul_cancel hb]
    _ = c := by rw [cross, Rat.mul_div_cancel hb]

private theorem nz {x y : Rat} (hx : x ≠ 0) (hy : y ≠ 0) : x*y ≠ 0 := by
  exact fun h => (Rat.mul_eq_zero.mp h).elim hx hy

theorem add (a b c d : Rat) :
    plus (frac a b) (frac c d) = frac (a*d+c*b) (b*d) := by
  by_cases hb : b = 0
  · simp [hb, frac, plus]
  by_cases hd : d = 0
  · simp [hd, frac, plus]
  have h := nz hb hd
  simp [frac, hb, hd, h, plus]
  apply rhs _ _ _ h
  rw [Rat.add_mul, ← Rat.mul_assoc, Rat.div_mul_cancel hb, Rat.mul_comm b d,
      ← Rat.mul_assoc, Rat.div_mul_cancel hd]

theorem sub (a b c d : Rat) :
    minus (frac a b) (frac c d) = frac (a*d-c*b) (b*d) := by
  by_cases hb : b = 0
  · simp [hb, frac, minus]
  by_cases hd : d = 0
  · simp [hd, frac, minus]
  have h := nz hb hd
  simp [frac, hb, hd, h, minus]
  apply rhs _ _ _ h
  rw [Rat.sub_eq_add_neg, Rat.add_mul, ← Rat.mul_assoc, Rat.div_mul_cancel hb, Rat.neg_mul,
      Rat.mul_comm b d, ← Rat.mul_assoc, Rat.div_mul_cancel hd, Rat.sub_eq_add_neg]

theorem mul (a b c d : Rat) :
    times (frac a b) (frac c d) = frac (a*c) (b*d) := by
  by_cases hb : b = 0
  · simp [hb, frac, times]
  by_cases hd : d = 0
  · simp [hd, frac, times]
  have h := nz hb hd
  simp [frac, hb, hd, h, times]
  apply rhs _ _ _ h
  rw [Rat.mul_assoc, ← Rat.mul_assoc (c/d), Rat.mul_comm (c/d) b,
      Rat.mul_assoc b, Rat.div_mul_cancel hd, ← Rat.mul_assoc, Rat.div_mul_cancel hb]

theorem div (a b c d : Rat) :
    divide (frac a b) (frac c d) = frac (a*d*d) (b*c*d) := by
  by_cases hb : b = 0
  · simp [hb, frac, divide]
  by_cases hd : d = 0
  · simp [hd, frac, divide]
  by_cases hc : c = 0
  · simp [hc,hb,hd,frac,divide,Rat.div_def]
  have h := nz (nz hb hc) hd
  have e : c/d ≠ 0 := by
    intro z
    have hh := Rat.div_mul_cancel (a:=c) hd
    rw [z, Rat.zero_mul] at hh
    exact hc hh.symm
  simp [frac,hb,hd,h,divide,e]
  apply rhs _ _ _ h
  have r : b*c*d = c/d*(b*d*d) := by
    calc
      b*c*d = b*(c/d*d)*d := by rw [Rat.div_mul_cancel hd]
      _ = c/d*(b*d*d) := by grind
  rw [r, ← Rat.mul_assoc, Rat.div_mul_cancel e, ← Rat.mul_assoc, ← Rat.mul_assoc,
      Rat.div_mul_cancel hb]

end Checked
