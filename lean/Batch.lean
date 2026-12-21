import Guarded
namespace RCheck
open E

def accept (l r : E) : Bool := if l = r then true else certify l r

theorem accept_sound {l r : E} (h : accept l r = true) : universal l r := by
  unfold accept at h
  split at h
  · next e => subst r; exact fun _ => rfl
  · exact certify_sound h

abbrev Neg := Point × List E

/-- All proposals for one reference in one block. Group negatives by their witness. -/
structure Task where
  ref : E
  yes : List E
  no : List Neg

def Task.claim (t : Task) : Prop :=
  (∀ a ∈ t.yes, universal a t.ref) ∧
  ∀ g ∈ t.no, Row.rejects ⟨g.1,t.ref,g.2⟩

def assess (reject : Row → Bool) (t : Task) : Bool :=
  t.yes.all (fun e => accept e t.ref) &&
  t.no.all (fun g => reject ⟨g.1,t.ref,g.2⟩)

def Done (ts : List Task) : Prop := ∀ t ∈ ts, t.claim

theorem all_sound (reject : Row → Bool)
    (ok : ∀ r, reject r = true → r.rejects) (ts : List Task)
    (h : ts.all (assess reject) = true) : Done ts := by
  intro t ht
  have hh := List.all_eq_true.mp h t ht
  unfold assess at hh
  have p := Bool.and_eq_true _ _ |>.mp hh
  exact ⟨fun _ ha => accept_sound (List.all_eq_true.mp p.1 _ ha),
         fun _ hb => ok _ (List.all_eq_true.mp p.2 _ hb)⟩

theorem checked (ts : List Task)
    (h : ts.all (assess fastTest) = true) : Done ts := by
  apply all_sound fastTest _ ts h
  intro r hr
  have one : [r].all fastTest = true := by simp [hr]
  exact batch_reflect one r (by simp)

theorem direct (ts : List Task)
    (h : ts.all (assess directTest) = true) : Done ts := by
  apply all_sound directTest _ ts h
  intro r hr
  have one : [r].all directTest = true := by simp [hr]
  exact batch_direct one r (by simp)

theorem exact_result {ts : List Task} (h : Done ts) (t : Task) (ht : t ∈ ts) :
    (∀ a ∈ t.yes, universal a t.ref) ∧
    ∀ g ∈ t.no, ∀ b ∈ g.2, ¬universal b t.ref := by
  obtain ⟨good,bad⟩ := h t ht
  exact ⟨good,fun g hg b hb he => bad g hg b hb (he (input g.1))⟩

run_cmd do
  for decl in [`evalZ_ok, `different_iff, `norm_ok, `certify_sound, `checked, `direct, `exact_result] do
    let bad := (← Lean.collectAxioms decl).filter fun a =>
      !([`propext, `Quot.sound, `Classical.choice].contains a)
    unless bad.isEmpty do
      throwError "Unexpected axioms in {decl}: {bad}"
end RCheck
