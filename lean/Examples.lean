import Std

/- Two exact calculations from the APSDA paper and the scope check from the demo.
   The only division in the first example is division by the constant 100.
   These lemmas use the kernel's reduction on rational numbers. -/
namespace APSDA

def before (a b c d : Rat) : Rat := a*b*(1+c/100) - d*b
def after (a b c d : Rat) : Rat := a*b*(1+c/100)*(1-d/100)

theorem purchase :
    before 8 8 50 25 = -104 ∧ after 8 8 50 25 = 72 := by decide +kernel

theorem signs :
    after 2 2 2 2 = 2499/625 ∧ after 17 17 17 17 = 2806479/10000 ∧
    after 2 3 5 7 = 5859/1000 := by decide +kernel

-- Row 464 and training row 1310. A match on all three probes says too little.
def reference (a _b c _d : Rat) : Rat := a*c
def training (a b c d : Rat) : Rat := a+b*c-d

theorem same_probes :
    reference 2 2 2 2 = training 2 2 2 2 ∧
    reference 17 17 17 17 = training 17 17 17 17 ∧
    reference 2 3 5 7 = training 2 3 5 7 := by decide +kernel

theorem change_one :
    reference 2 3 5 11 = 10 ∧ training 2 3 5 11 = 6 := by decide +kernel

theorem different : reference ≠ training := by
  intro h
  have t := change_one.1
  rw [h, change_one.2] at t
  exact (by decide +kernel : (6:Rat) ≠ 10) t

#print axioms purchase
#print axioms signs
#print axioms same_probes
#print axioms different

end APSDA
