import Batch
/- Store a signed numerator as the difference of two natural numbers.
   This avoids calls to gcd during rejection checks, and all per-node
   arithmetic can use the kernel's reductions on natural literals. -/
namespace RCheck
open RuArithmetic Checked

structure T where
  p : Nat
  n : Nat
  d : Nat

def T.num (t : T) : Rat := (t.p:Rat) - (t.n:Rat)
def T.see (t : T) : Option Rat := frac t.num t.d

def T.fromInt (z : Int) (d : Nat) : T := ⟨z.toNat, (-z).toNat, d⟩
theorem cast_diff (z : Int) :
    (z.toNat:Rat) - ((-z).toNat:Rat) = (z:Rat) := by
  have eq : ((z.toNat:Int) - ((-z).toNat:Int)) = z := by omega
  have h := congrArg (fun x : Int => (x:Rat)) eq
  simpa only [Rat.intCast_sub,Rat.intCast_natCast] using h

def T.load (v : ZPair) : T :=
  if v.2 < 0 then T.fromInt (-v.1) (-v.2).toNat else T.fromInt v.1 v.2.toNat

theorem T.load_ok (z : ZPair) : view z = (T.load z).see := by
  simp only [view,T.load]
  split
  · next h =>
      have k : (((-z.2).toNat) : Rat) = -(z.2:Rat) := by
        have hn : ((-z.2).toNat:Int) = -z.2 := by omega
        simpa only [Rat.intCast_natCast,Rat.intCast_neg] using congrArg (fun a : Int => (a:Rat)) hn
      simp only [T.see,T.fromInt,T.num,cast_diff,k,Rat.intCast_neg]
      apply Checked.same
      · grind
      · grind
  · next h =>
      have hn : (z.2.toNat:Int) = z.2 := by omega
      have k : (z.2.toNat:Rat) = (z.2:Rat) := by
        simpa only [Rat.intCast_natCast,Rat.intCast_neg] using congrArg (fun a : Int => (a:Rat)) hn
      simp only [T.see,T.fromInt,T.num,cast_diff,k]

def T.add (l r : T) : T := ⟨l.p*r.d+r.p*l.d, l.n*r.d+r.n*l.d, l.d*r.d⟩
def T.sub (l r : T) : T := ⟨l.p*r.d+r.n*l.d, l.n*r.d+r.p*l.d, l.d*r.d⟩
def T.mul (l r : T) : T := ⟨l.p*r.p+l.n*r.n, l.p*r.n+l.n*r.p, l.d*r.d⟩
def T.div (l r : T) : T :=
  if r.d = 0 then ⟨0,0,0⟩
  else if r.n ≤ r.p then ⟨l.p*r.d,l.n*r.d,l.d*(r.p-r.n)⟩
  else ⟨l.n*r.d,l.p*r.d,l.d*(r.n-r.p)⟩

theorem T.add_ok (l r : T) : plus l.see r.see = (l.add r).see := by
  simp only [T.see,T.num,T.add,Checked.add,Rat.natCast_add,Rat.natCast_mul]
  congr 1
  grind
theorem T.sub_ok (l r : T) : minus l.see r.see = (l.sub r).see := by
  simp only [T.see,T.num,T.sub,Checked.sub,Rat.natCast_add,Rat.natCast_mul]
  congr 1
  grind
theorem T.mul_ok (l r : T) : times l.see r.see = (l.mul r).see := by
  simp only [T.see,T.num,T.mul,Checked.mul,Rat.natCast_add,Rat.natCast_mul]
  congr 1
  grind

theorem cast_sub (p n : Nat) (h : n ≤ p) : ((p-n:Nat):Rat) = (p:Rat)-(n:Rat) := by
  have q : ((p-n:Nat):Int) = (p:Int)-(n:Int) := by omega
  simpa using congrArg (fun a : Int => (a:Rat)) q

theorem T.div_ok (l r : T) : divide l.see r.see = (l.div r).see := by
  unfold T.div
  by_cases hd : r.d = 0
  · simp [hd,T.see,divide,frac]
  have hc : (r.d:Rat) ≠ 0 := by simpa
  rw [if_neg hd]
  unfold T.see
  rw [divide_short _ _ _ _ hc]
  split
  · next h =>
      simp only [T.num,Rat.natCast_mul,cast_sub _ _ h]
      congr 1
      grind
  · next h =>
      have hh : r.p ≤ r.n := by omega
      simp only [T.num,Rat.natCast_mul,cast_sub _ _ hh]
      apply Checked.same
      · have e : (l.d:Rat) * ((r.n:Rat)-r.p) = -((l.d:Rat)*((r.p:Rat)-r.n)) := by grind
        rw [e]
        grind
      · grind

end RCheck
namespace RCheck
open RuArithmetic Checked
def E.evalT (v : Point) : E → T
  | .x i => T.load (v[i]?.getD (0,0))
  | .k z => T.fromInt z 1
  | .a l r => (l.evalT v).add (r.evalT v)
  | .s l r => (l.evalT v).sub (r.evalT v)
  | .m l r => (l.evalT v).mul (r.evalT v)
  | .q l r => (l.evalT v).div (r.evalT v)

theorem evalT_ok (v : Point) (e : E) : e.val (input v) = (e.evalT v).see := by
  induction e with
  | x i => exact T.load_ok _
  | k z =>
      simp only [E.val,E.evalT,T.see,T.fromInt,T.num,cast_diff]
      have h : (1:Rat) ≠ 0 := by decide
      have aux : (z:Rat) / 1 = (z:Rat) := by
        simpa using (Rat.div_mul_cancel (a:=(z:Rat)) h)
      simp [frac,h,aux]
  | a _ _ ih ik => simp only [E.val, E.evalT, ih, ik, T.add_ok]
  | s _ _ ih ik => simp only [E.val, E.evalT, ih, ik, T.sub_ok]
  | m _ _ ih ik => simp only [E.val, E.evalT, ih, ik, T.mul_ok]
  | q _ _ ih ik => simp only [E.val, E.evalT, ih, ik, T.div_ok]

def T.agree (l r : T) : Bool :=
  if l.d = 0 then decide (r.d = 0) else
  if r.d = 0 then false else
  decide (l.p * r.d + r.n * l.d = r.p * l.d + l.n * r.d)

theorem T.same (l r : T) : l.agree r = true ↔ l.see = r.see := by
  by_cases hp : l.d = 0
  · by_cases hr : r.d = 0 <;> simp [T.agree,T.see,frac,hp,hr]
  by_cases hr : r.d = 0
  · simp [T.agree,T.see,frac,hp,hr]
  have hp' : (l.d:Rat) ≠ 0 := by simpa
  have hr' : (r.d:Rat) ≠ 0 := by simpa
  simp only [T.agree, if_neg hp, if_neg hr, decide_eq_true_eq,T.see]
  constructor
  · intro h
    apply Checked.same
    · simp [hp',hr']
    · have he := congrArg (fun z : Nat => (z:Rat)) h
      simp only [Rat.natCast_add,Rat.natCast_mul] at he
      simp only [T.num]
      grind
  · simp only [frac,if_neg hp',if_neg hr',Option.some.injEq]
    intro h
    have e : l.num*r.d = r.num*l.d := by
      conv => lhs; lhs; rw [← Rat.div_mul_cancel (a:=l.num) hp']
      conv => rhs; lhs; rw [← Rat.div_mul_cancel (a:=r.num) hr']
      rw [h, Rat.mul_assoc, Rat.mul_comm (l.d:Rat), ← Rat.mul_assoc]
    simp only [T.num] at e
    apply Rat.natCast_inj.mp
    simp only [Rat.natCast_add,Rat.natCast_mul]
    grind

def natTest (r : Row) : Bool :=
  let v := r.ref.evalT r.pt
  r.negatives.all fun c => !(c.evalT r.pt).agree v

theorem natural (ts : List Task)
    (h : ts.all (assess natTest) = true) : Done ts := by
  apply all_sound natTest _ ts h
  intro r hr c hc
  have h := List.all_eq_true.mp hr c hc
  have d : ¬ (c.evalT r.pt).agree (r.ref.evalT r.pt) = true := by
    intro e
    simp [e] at h
  rw [evalT_ok,evalT_ok,Ne,← T.same]
  exact d
end RCheck
