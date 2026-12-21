import Reflect
/- Normalization of polynomials in a sparse list. The checker only needs the
   soundness of every operation, not a quoted external algebra system. -/
namespace RCheck
abbrev Mon := List Nat
abbrev Poly := List (Mon × Int)

def M (x : Env) : Mon → Rat
  | [] => 1
  | i :: is => (x i).getD 0 * M x is

def P (x : Env) : Poly → Rat
  | [] => 0
  | (u,c)::ps => (c:Rat) * M x u + P x ps

def putVar (i : Nat) : Mon → Mon
  | [] => [i]
  | j::js => if i ≤ j then i::j::js else j::putVar i js

def mm : Mon → Mon → Mon
  | [], t => t
  | i::s,t => putVar i (mm s t)

theorem M_put (x : Env) (i : Nat) (m : Mon) :
    M x (putVar i m) = (x i).getD 0 * M x m := by
  induction m with
  | nil => rfl
  | cons j js ih =>
    simp only [putVar]
    split
    · rfl
    · simp only [M,ih]
      grind

theorem M_prod (x : Env) (m n : Mon) :
    M x (mm m n) = M x m * M x n := by
  induction m with
  | nil => simp [mm,M]
  | cons i l ih => simp only [mm,M_put,ih,M,Rat.mul_assoc]

def consNZ (u : Mon) (c : Int) (s : Poly) : Poly :=
  if c = 0 then s else (u,c) :: s

def put (u : Mon) (c : Int) : Poly → Poly
  | [] => consNZ u c []
  | (v,d)::s =>
    if u = v then consNZ u (c+d) s
    else if u < v then consNZ u c ((v,d)::s)
    else (v,d)::put u c s

theorem P_cons (x : Env) (u : Mon) (c : Int) (s : Poly) :
    P x (consNZ u c s) = (c:Rat) * M x u + P x s := by
  by_cases h : c = 0 <;> simp [consNZ,h,P] <;> grind

theorem P_put (x : Env) (u : Mon) (c : Int) (s : Poly) :
    P x (put u c s) = (c:Rat) * M x u + P x s := by
  induction s with
  | nil => simp only [put,P_cons]
  | cons t ts ih =>
    rcases t with ⟨v,d⟩
    simp only [put]
    split
    · subst v
      simp only [P_cons,P,Rat.intCast_add]
      grind
    · split
      · simp only [P_cons]
      · simp only [P,ih]
        grind

def pa : Poly → Poly → Poly
  | [], t => t
  | (u,c)::s, t => put u c (pa s t)
def pn : Poly → Poly
  | [] => []
  | (u,c)::s => (u,-c)::pn s
def scaleP (u : Mon) (c : Int) : Poly → Poly
  | [] => []
  | (v,d)::s => put (mm u v) (c*d) (scaleP u c s)
def pm : Poly → Poly → Poly
  | [], _ => []
  | (u,c)::s,t => pa (scaleP u c t) (pm s t)

theorem P_pa (x : Env) (s t : Poly) : P x (pa s t) = P x s + P x t := by
  induction s with
  | nil => simp [pa,P] <;> grind
  | cons a s ih =>
    rcases a with ⟨u,c⟩
    simp only [pa,P_put,P,ih,Rat.add_assoc]

theorem P_pn (x : Env) (s : Poly) : P x (pn s) = -P x s := by
  induction s with
  | nil => simp [pn,P] <;> grind
  | cons a s ih =>
    rcases a with ⟨u,c⟩
    simp only [pn,P,ih,Rat.intCast_neg]
    grind

theorem P_scale (x : Env) (u : Mon) (c : Int) (s : Poly) :
    P x (scaleP u c s) = (c:Rat)*M x u * P x s := by
  induction s with
  | nil => simp [scaleP,P]
  | cons a s ih =>
    rcases a with ⟨v,d⟩
    simp only [scaleP,P_put,P,ih,M_prod,Rat.intCast_mul]
    grind

theorem P_pm (x : Env) (s t : Poly) : P x (pm s t) = P x s * P x t := by
  induction s with
  | nil => simp [pm,P]
  | cons a s ih =>
    rcases a with ⟨u,c⟩
    simp only [pm,P_pa,P_scale,ih,P,Rat.add_mul]

def pc (z : Int) : Poly := consNZ [] z []
def px (i : Nat) : Poly := [([i],1)]

theorem P_pc (x : Env) (z : Int) : P x (pc z) = (z:Rat) := by
  simp [pc,P_cons,M,P] <;> grind
theorem P_px (x : Env) (i : Nat) : P x (px i) = (x i).getD 0 := by
  simp [px,P,M] <;> grind

end RCheck
