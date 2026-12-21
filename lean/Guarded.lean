import Polynomial
namespace RCheck
open RuArithmetic Checked

def nonzero (x : Env) (gs : List Poly) := ∀ p ∈ gs, P x p ≠ 0
def present (x : Env) (is : List Nat) := ∀ i ∈ is, x i ≠ none

/-- A nonzero scalar times a monomial is nonzero exactly when each variable is. -/
def guard (p : Poly) : List Poly :=
  match p with
  | [(m,c)] => if c = 0 then [p] else m.map px
  | _ => [p]

theorem nonzero_cons (x : Env) (s t : List Poly) :
    nonzero x (s ++ t) ↔ nonzero x s ∧ nonzero x t := by
  simp [nonzero]
  grind
theorem present_cons (x : Env) (s t : List Nat) :
    present x (s ++ t) ↔ present x s ∧ present x t := by
  simp [present]
  grind

theorem nonzero_m (x : Env) (m : Mon) :
    nonzero x (m.map px) ↔ M x m ≠ 0 := by
  induction m with
  | nil => simp [nonzero,M]
  | cons i m ih =>
    rw [List.map_cons,← List.singleton_append,nonzero_cons,ih]
    simp [nonzero,M,P_px,Rat.mul_eq_zero]

theorem nonzero_guard (x : Env) (p : Poly) : nonzero x (guard p) ↔ P x p ≠ 0 := by
  unfold guard
  split
  · next m c =>
      split
      · simp [nonzero]
      · next h =>
          rw [nonzero_m]
          simp [P,Rat.add_zero,Rat.mul_eq_zero,h]
  · simp [nonzero]

structure N where
  vars : List Nat
  gs : List Poly
  top : Poly
  bot : Poly
  deriving Repr

def N.good (n : N) (x : Env) : Prop := present x n.vars ∧ nonzero x n.gs

def N.rep (n : N) (x : Env) (v : Option Rat) : Prop :=
  (n.good x → P x n.bot ≠ 0 ∧ v = frac (P x n.top) (P x n.bot)) ∧
  (¬n.good x → v = none)

def N.add (l r : N) : N :=
  ⟨l.vars ++ r.vars, l.gs ++ r.gs,
   pa (pm l.top r.bot) (pm r.top l.bot), pm l.bot r.bot⟩
def N.sub (l r : N) : N :=
  ⟨l.vars ++ r.vars, l.gs ++ r.gs,
   pa (pm l.top r.bot) (pn (pm r.top l.bot)), pm l.bot r.bot⟩
def N.mul (l r : N) : N :=
  ⟨l.vars ++ r.vars, l.gs ++ r.gs, pm l.top r.top, pm l.bot r.bot⟩
def N.div (l r : N) : N :=
  ⟨l.vars ++ r.vars, (l.gs ++ r.gs) ++ guard r.top, pm l.top r.bot, pm l.bot r.top⟩

def E.norm : E → N
  | .k z => ⟨[],[],pc z,pc 1⟩
  | .x i => ⟨[i],[],px i,pc 1⟩
  | .a l r => l.norm.add r.norm
  | .s l r => l.norm.sub r.norm
  | .m l r => l.norm.mul r.norm
  | .q l r => l.norm.div r.norm

variable {x : Env} {l r : N} {a b : Option Rat}

theorem rep_add (hl : l.rep x a) (hr : r.rep x b) :
    (l.add r).rep x (plus a b) := by
  have g : (l.add r).good x ↔ l.good x ∧ r.good x := by
    simp only [N.good,N.add,present_cons,nonzero_cons]
    grind
  unfold N.rep
  rw [g]
  constructor
  · rintro ⟨gl,gr⟩
    obtain ⟨nl,vl⟩ := hl.1 gl
    obtain ⟨nr,vr⟩ := hr.1 gr
    simp [N.add,vl,vr,Checked.add,P_pa,P_pm,Rat.mul_eq_zero,nl,nr]
  · intro hn
    by_cases gl : l.good x
    · have h := hr.2 (fun gr => hn ⟨gl,gr⟩)
      cases a <;> simp [h,plus]
    · simp [hl.2 gl,plus]

theorem rep_sub (hl : l.rep x a) (hr : r.rep x b) :
    (l.sub r).rep x (minus a b) := by
  have g : (l.sub r).good x ↔ l.good x ∧ r.good x := by
    simp only [N.good,N.sub,present_cons,nonzero_cons]
    grind
  unfold N.rep
  rw [g]
  constructor
  · rintro ⟨gl,gr⟩
    obtain ⟨nl,vl⟩ := hl.1 gl
    obtain ⟨nr,vr⟩ := hr.1 gr
    simp [N.sub,vl,vr,Checked.sub,P_pa,P_pm,P_pn,Rat.sub_eq_add_neg,Rat.mul_eq_zero,nl,nr]
  · intro hn
    by_cases gl : l.good x
    · have h := hr.2 (fun gr => hn ⟨gl,gr⟩)
      cases a <;> simp [h,minus]
    · simp [hl.2 gl,minus]

theorem rep_mul (hl : l.rep x a) (hr : r.rep x b) :
    (l.mul r).rep x (times a b) := by
  have g : (l.mul r).good x ↔ l.good x ∧ r.good x := by
    simp only [N.good,N.mul,present_cons,nonzero_cons]
    grind
  unfold N.rep
  rw [g]
  constructor
  · rintro ⟨gl,gr⟩
    obtain ⟨nl,vl⟩ := hl.1 gl
    obtain ⟨nr,vr⟩ := hr.1 gr
    simp [N.mul,vl,vr,Checked.mul,P_pm,Rat.mul_eq_zero,nl,nr]
  · intro hn
    by_cases gl : l.good x
    · have h := hr.2 (fun gr => hn ⟨gl,gr⟩)
      cases a <;> simp [h,times]
    · simp [hl.2 gl,times]
theorem rep_div (hl : l.rep x a) (hr : r.rep x b) :
    (l.div r).rep x (divide a b) := by
  have g : (l.div r).good x ↔ l.good x ∧ r.good x ∧ P x r.top ≠ 0 := by
    simp only [N.good,N.div,present_cons,nonzero_cons,nonzero_guard]
    grind
  unfold N.rep
  rw [g]
  constructor
  · rintro ⟨gl,gr,n⟩
    obtain ⟨nl,vl⟩ := hl.1 gl
    obtain ⟨nr,vr⟩ := hr.1 gr
    rw [vl,vr,divide_short _ _ _ _ nr]
    simp [N.div,P_pm,Rat.mul_eq_zero,nl,n]
  · intro hn
    by_cases gl : l.good x
    · by_cases gr : r.good x
      · obtain ⟨nl,vl⟩ := hl.1 gl
        obtain ⟨nr,vr⟩ := hr.1 gr
        have h : P x r.top = 0 := by
          exact Classical.byContradiction fun ne => hn ⟨gl,gr,ne⟩
        rw [vl,vr,divide_short _ _ _ _ nr]
        simp [h,frac]
      · cases a <;> simp [hr.2 gr,divide]
    · simp [hl.2 gl,divide]

theorem norm_ok (x : Env) (e : E) : e.norm.rep x (e.val x) := by
  induction e with
  | k z =>
      simp only [N.rep,E.norm,N.good,present,nonzero,E.val,P_pc,Rat.intCast_one]
      have h : (1:Rat) ≠ 0 := by decide
      have aux : (z:Rat) / 1 = (z:Rat) := by
        simpa using (Rat.div_mul_cancel (a:=(z:Rat)) h)
      simp [frac,h,aux]
  | x i =>
      have h : (1:Rat) ≠ 0 := by decide
      have aux (a : Rat) : a / 1 = a := by
        simpa using (Rat.div_mul_cancel (a:=a) h)
      cases eq : x i <;>
        simp [N.rep,E.norm,N.good,present,nonzero,E.val,P_px,P_pc,frac,h,aux,eq]
  | a _ _ ih ik => exact rep_add ih ik
  | s _ _ ih ik => exact rep_sub ih ik
  | m _ _ ih ik => exact rep_mul ih ik
  | q _ _ ih ik => exact rep_div ih ik

def subset {α : Type} [DecidableEq α] (s t : List α) : Bool :=
    s.all fun a => decide (a ∈ t)

def sameSet {α : Type} [DecidableEq α] (s t : List α) := subset s t && subset t s

theorem same_holds {α : Type} [DecidableEq α] {s t : List α}
    (h : sameSet s t = true) (p : α → Prop) :
    (∀ i ∈ s, p i) ↔ (∀ i ∈ t, p i) := by
  simp only [sameSet,subset,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq] at h
  exact ⟨fun hs i hi => hs i (h.2 i hi), fun ht i hi => ht i (h.1 i hi)⟩

def sameDomain (s t : N) : Bool := sameSet s.vars t.vars && sameSet s.gs t.gs
def certify (l r : E) : Bool :=
  let a := l.norm
  let b := r.norm
  sameDomain a b && decide (pm a.top b.bot = pm b.top a.bot)

theorem domain_ok {s t : N} (h : sameDomain s t = true) (x : Env) :
    s.good x ↔ t.good x := by
  have hp := Bool.and_eq_true _ _ |>.mp h
  exact and_congr (same_holds hp.1 (fun i => x i ≠ none)) (same_holds hp.2 (fun p => P x p ≠ 0))

theorem certify_sound {l r : E} (h : certify l r = true) : universal l r := by
  intro u
  simp only [certify,Bool.and_eq_true,decide_eq_true_eq] at h
  have g := domain_ok h.1 u
  have hl := norm_ok u l
  have hr := norm_ok u r
  by_cases e : l.norm.good u
  · obtain ⟨nl,vl⟩ := hl.1 e
    obtain ⟨nr,vr⟩ := hr.1 (g.mp e)
    rw [vl,vr]
    apply Checked.same
    · simp [nl,nr]
    · rw [← P_pm, ← P_pm, h.2]
  · exact (hl.2 e).trans (hr.2 (mt g.mpr e)).symm

end RCheck
