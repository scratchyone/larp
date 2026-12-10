; LM_DROP_SINK_A (RuleId 17; B is symmetric): (MulLegacy a b) -> select(b == 0, +0, a*b) when
; zero(a) -> finite(b) and every reader ignores the sign of a zero: the two differ at most in
; the sign of a zero (a NaN is a NaN on both sides).
(define-fun x () Float32 (legacy a b))
(define-fun y () Float32 (ite (fp.isZero (fl b)) pz (native a b)))
(assert (not (=> (=> (zeroish a) (finite b))
  (or (= x y) (and (fp.isZero x) (fp.isZero y)) (and (fp.isNaN x) (fp.isNaN y))))))
(check-sat)
