import Natural
/- Reject equality under arbitrary changes of input names by disagreement on a diagonal.
   A separate, weaker check retains the original ordering of the input slots. -/
namespace RCheck.Separation

def rename (f : Nat → Nat) : E → E
  | .x i => .x (f i)
  | .k z => .k z
  | .a l r => .a (rename f l) (rename f r)
  | .s l r => .s (rename f l) (rename f r)
  | .m l r => .m (rename f l) (rename f r)
  | .q l r => .q (rename f l) (rename f r)

theorem pullback (e : E) (f : Nat → Nat) (u : Env) :
    (rename f e).val u = e.val (fun i => u (f i)) := by
  induction e <;> simp_all only [rename, E.val]

theorem diagonal (e : E) (f : Nat → Nat) (z : Option Rat) :
    (rename f e).val (fun _ => z) = e.val (fun _ => z) := by
  rw [pullback]

def primes : Point :=
  [(2,1),(3,1),(5,1),(7,1),(11,1),(13,1),(17,1),(19,1),(23,1),(29,1),
   (31,1),(37,1),(41,1),(43,1),(47,1),(53,1),(59,1),(61,1),(67,1),(71,1),
   (73,1),(79,1),(83,1),(89,1),(97,1),(101,1)]

structure Sig where
  two : ZPair
  seventeen : ZPair
  ordered : ZPair

def holds (s : Sig) (e : E) : Prop :=
  e.val (fun _ => view (2,1)) = view s.two ∧
  e.val (fun _ => view (17,1)) = view s.seventeen ∧
  e.val (input primes) = view s.ordered

def test (s : Sig) (e : E) : Bool :=
  let c := rename (fun _ => 0) e
  (c.evalT [(2,1)]).agree (T.load s.two) &&
  (c.evalT [(17,1)]).agree (T.load s.seventeen) &&
  (e.evalT primes).agree (T.load s.ordered)

theorem test_ok {s : Sig} {e : E} (h : test s e = true) : holds s e := by
  simp only [test, Bool.and_eq_true, T.same, ← evalT_ok, ← T.load_ok, pullback] at h
  exact ⟨h.1.1,h.1.2,h.2⟩

def good (p : Sig × List E) : Bool := p.2.all (test p.1)

theorem checked (batch : List (Sig × List E)) (h : batch.all good = true) :
    ∀ p ∈ batch, ∀ e ∈ p.2, holds p.1 e := by
  intro p hp e he
  have v := List.all_eq_true.mp h p hp
  exact test_ok (List.all_eq_true.mp v e he)

def same (diagonalOnly : Bool) (x y : Sig) : Bool :=
  (T.load x.two).agree (T.load y.two) &&
  (T.load x.seventeen).agree (T.load y.seventeen) &&
  (diagonalOnly || (T.load x.ordered).agree (T.load y.ordered))

def apart (diagonalOnly : Bool) (p q : E) : Prop :=
  if diagonalOnly then ∀ f g, ¬ universal (rename f p) (rename g q)
  else ¬ universal p q

theorem separate {d : Bool} {s t : Sig} {p q : E}
    (a : holds s p) (b : holds t q) (h : same d s t ≠ true) : apart d p q := by
  simp only [Ne, same, Bool.and_eq_true, Bool.or_eq_true, T.same, ← T.load_ok] at h
  cases d
  · intro eq
    exact h ⟨⟨a.1.symm.trans ((eq _).trans b.1),
      a.2.1.symm.trans ((eq _).trans b.2.1)⟩,
      Or.inr (a.2.2.symm.trans ((eq _).trans b.2.2))⟩
  · intro f g eq
    have eq' (z : Option Rat) : p.val (fun _ => z) = q.val (fun _ => z) := by
      simpa only [diagonal] using (eq (fun _ => z))
    exact h ⟨⟨a.1.symm.trans ((eq' _).trans b.1),
      a.2.1.symm.trans ((eq' _).trans b.2.1)⟩, Or.inl rfl⟩

def disjoint (d : Bool) (qs ts : List Sig) :=
  qs.all fun s => ts.all fun t => !(same d s t)

theorem transfer (d : Bool) (qs ts : List Sig) (h : disjoint d qs ts = true) :
    ∀ s ∈ qs, ∀ t ∈ ts, ∀ p q : E, holds s p → holds t q → apart d p q := by
  intro s hs t ht p q a b
  have k := List.all_eq_true.mp (List.all_eq_true.mp h s hs) t ht
  exact separate a b (by intro he; simp [he] at k)

/-- Matching all three checks is insufficient. Here A is 2, 17, 2 in order. -/
def zeroSig : Sig := ⟨(0,1),(0,1),(0,1)⟩
def testPoly : E := .m (.s (.x 0) (.k 2)) (.s (.x 0) (.k 17))
theorem incomplete :
    holds zeroSig testPoly ∧ holds zeroSig (.k 0) ∧ ¬ universal testPoly (.k 0) := by
  refine ⟨test_ok (by decide +kernel),test_ok (by decide +kernel),?_⟩
  intro eq
  have h := eq (input [(3,1)])
  rw [evalT_ok,evalT_ok,← T.same] at h
  have bad : (testPoly.evalT [(3,1)]).agree ((E.k 0).evalT [(3,1)]) ≠ true :=
    by decide +kernel
  exact bad h

#print axioms incomplete
#print axioms checked
#print axioms transfer

end RCheck.Separation
