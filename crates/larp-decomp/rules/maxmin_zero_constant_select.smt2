; MM_ZERO_CONST (RuleId 13): lower.rs max_min with a ±0 constant operand == one ordered
; compare + select, for every x that is not a denormal (side condition: under a flushing
; target a denormal x makes the reference's FMax/FMin see (−0, +0), which DXIL leaves
; undefined, and a raw select would pass the denormal bits through).
; fp.max/fp.min stand for DXIL
; FMax/FMin, which are IEEE maxNum/minNum wherever lower.rs's fixup does not fire.
(declare-const x Float32)
(assert (not (fp.isSubnormal x)))
(define-fun nz () Float32 (_ -zero 8 24))
(define-fun lmax ((p Float32) (q Float32)) Float32
  (ite (and (fp.isZero p) (fp.isZero q)) (ite (and (fp.isNegative p) (fp.isNegative q)) nz pz) (fp.max p q)))
(define-fun lmin ((p Float32) (q Float32)) Float32
  (ite (and (fp.isZero p) (fp.isZero q)) (ite (or (fp.isNegative p) (fp.isNegative q)) nz pz) (fp.min p q)))
(assert (not (and
  (= (lmax x pz) (ite (fp.gt x pz) x pz)) (= (lmax pz x) (ite (fp.gt x pz) x pz))
  (= (lmax x nz) (ite (fp.geq x pz) x nz)) (= (lmax nz x) (ite (fp.geq x pz) x nz))
  (= (lmin x pz) (ite (fp.leq x pz) x pz)) (= (lmin pz x) (ite (fp.leq x pz) x pz))
  (= (lmin x nz) (ite (fp.lt x pz) x nz)) (= (lmin nz x) (ite (fp.lt x pz) x nz)))))
(check-sat)
