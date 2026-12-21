import Bridge

/- Strict, partial rational arithmetic. The only job of the untrusted generator
   is to propose an expression pair and (for rejections) a concrete witness. -/
namespace RCheck
open RuArithmetic Checked

inductive E where
  | x (i : Nat)
  | k (z : Int)
  | a (l r : E)
  | s (l r : E)
  | m (l r : E)
  | q (l r : E)
  deriving DecidableEq, Repr

abbrev Env := Nat → Option Rat
def E.val (x : Env) : E → Option Rat
  | .x i => x i
  | .k z => some (z : Rat)
  | .a l r => plus (l.val x) (r.val x)
  | .s l r => minus (l.val x) (r.val x)
  | .m l r => times (l.val x) (r.val x)
  | .q l r => divide (l.val x) (r.val x)

abbrev ZPair := Int × Int
abbrev Point := List ZPair

def view (p : ZPair) : Option Rat := frac p.1 p.2
def input (v : Point) : Env := fun i => view (v[i]?.getD (0,0))

def addZ (p r : ZPair) : ZPair := (p.1*r.2 + r.1*p.2, p.2*r.2)
def subZ (p r : ZPair) : ZPair := (p.1*r.2 - r.1*p.2, p.2*r.2)
def mulZ (p r : ZPair) : ZPair := (p.1*r.1, p.2*r.2)
/-- The denominator of the divisor must be tested before inverting it. -/
def divZ (p r : ZPair) : ZPair := if r.2 = 0 then (0,0) else (p.1*r.2, p.2*r.1)

theorem divide_short (a b c d : Rat) (hd : d ≠ 0) :
    divide (frac a b) (frac c d) = frac (a*d) (b*c) := by
  rw [Checked.div]
  apply Checked.same
  · simp [Rat.mul_eq_zero, hd]
  · grind

theorem addZ_ok (p r : ZPair) : plus (view p) (view r) = view (addZ p r) := by
  simp only [view, Checked.add, addZ, Rat.intCast_add, Rat.intCast_mul]
theorem subZ_ok (p r : ZPair) : minus (view p) (view r) = view (subZ p r) := by
  simp only [view, Checked.sub, subZ, Rat.intCast_sub, Rat.intCast_mul]
theorem mulZ_ok (p r : ZPair) : times (view p) (view r) = view (mulZ p r) := by
  simp only [view, Checked.mul, mulZ, Rat.intCast_mul]
theorem divZ_ok (p r : ZPair) : divide (view p) (view r) = view (divZ p r) := by
  by_cases h : r.2 = 0
  · simp [divZ,h,view,frac,divide]
  · have hh : (r.2 : Rat) ≠ 0 := by simpa
    simp only [view, divide_short _ _ _ _ hh, divZ, if_neg h, Rat.intCast_mul]

def E.evalZ (v : Point) : E → ZPair
  | .x i => v[i]?.getD (0,0)
  | .k z => (z,1)
  | .a l r => addZ (l.evalZ v) (r.evalZ v)
  | .s l r => subZ (l.evalZ v) (r.evalZ v)
  | .m l r => mulZ (l.evalZ v) (r.evalZ v)
  | .q l r => divZ (l.evalZ v) (r.evalZ v)

theorem evalZ_ok (v : Point) (e : E) : e.val (input v) = view (e.evalZ v) := by
  induction e with
  | x => rfl
  | k z =>
    simp only [E.val, E.evalZ, view, Rat.intCast_one, ← Checked.literal]
    have h : (1:Rat) ≠ 0 := by decide
    congr 1
    simpa using (Rat.div_mul_cancel (a:=(z:Rat)) h).symm
  | a _ _ ih ik => simp only [E.val, E.evalZ, ih, ik, addZ_ok]
  | s _ _ ih ik => simp only [E.val, E.evalZ, ih, ik, subZ_ok]
  | m _ _ ih ik => simp only [E.val, E.evalZ, ih, ik, mulZ_ok]
  | q _ _ ih ik => simp only [E.val, E.evalZ, ih, ik, divZ_ok]

def agrees (p r : ZPair) : Bool :=
  if p.2 = 0 then decide (r.2 = 0) else
  if r.2 = 0 then false else decide (p.1*r.2 = r.1*p.2)

theorem agrees_iff (p r : ZPair) : agrees p r = true ↔ view p = view r := by
  by_cases hp : p.2 = 0
  · by_cases hr : r.2 = 0 <;> simp [agrees,view,frac,hp,hr]
  by_cases hr : r.2 = 0
  · simp [agrees,view,frac,hp,hr]
  have hp' : (p.2:Rat) ≠ 0 := by simpa
  have hr' : (r.2:Rat) ≠ 0 := by simpa
  simp only [agrees, if_neg hp, if_neg hr, decide_eq_true_eq, view]
  constructor
  · intro h
    apply Checked.same
    · simp [hp',hr']
    · exact_mod_cast h
  · simp only [frac, if_neg hp', if_neg hr', Option.some.injEq]
    intro h
    have e : (p.1:Rat)*r.2 = (r.1:Rat)*p.2 := by
      conv => lhs; lhs; rw [← Rat.div_mul_cancel (a:=(p.1:Rat)) hp']
      conv => rhs; lhs; rw [← Rat.div_mul_cancel (a:=(r.1:Rat)) hr']
      rw [h, Rat.mul_assoc, Rat.mul_comm (p.2:Rat), ← Rat.mul_assoc]
    exact_mod_cast e

def different (v : Point) (a b : E) : Bool := !agrees (a.evalZ v) (b.evalZ v)

theorem different_iff (v : Point) (a b : E) :
    different v a b = true ↔ a.val (input v) ≠ b.val (input v) := by
  rw [evalZ_ok,evalZ_ok,Ne,← agrees_iff]
  simp [different]

def universal (a b : E) : Prop := ∀ u : Env, a.val u = b.val u

theorem refute {v : Point} {a b : E} (h : different v a b = true) :
    a.val (input v) ≠ b.val (input v) := (different_iff ..).mp h

theorem not_universal {v : Point} {a b : E} (h : different v a b = true) :
    ¬universal a b := fun he => refute h (he (input v))

end RCheck
namespace RCheck
structure Row where
  pt : Point
  ref : E
  negatives : List E
  deriving Repr

def Row.rejects (r : Row) : Prop :=
  ∀ c ∈ r.negatives, c.val (input r.pt) ≠ r.ref.val (input r.pt)

def directTest (r : Row) : Bool :=
  let v := r.ref.val (input r.pt)
  r.negatives.all fun c => decide (c.val (input r.pt) ≠ v)

def fastTest (r : Row) : Bool :=
  let v := r.ref.evalZ r.pt
  r.negatives.all fun c => !agrees (c.evalZ r.pt) v

theorem batch_direct {rs : List Row} (h : rs.all directTest = true) :
    ∀ r ∈ rs, r.rejects := by
  intro r hr c hc
  have item := List.all_eq_true.mp h r hr
  apply of_decide_eq_true
  exact List.all_eq_true.mp item c hc

theorem batch_reflect {rs : List Row} (h : rs.all fastTest = true) :
    ∀ r ∈ rs, r.rejects := by
  intro r hr c hc
  apply refute
  exact List.all_eq_true.mp (List.all_eq_true.mp h r hr) c hc

end RCheck
