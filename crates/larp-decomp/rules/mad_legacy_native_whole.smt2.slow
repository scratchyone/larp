; LMAD_NATIVE (RuleId 5) and LM_SIGN_SINK (4) through an fadd user:
; legacy(a,b) + c -> a*b + c  if (zeroish(a) -> finite(b)) && (zeroish(b) -> finite(a)) && c never acts as -0
(define-fun nonan_zero_case () Bool (and (=> (zeroish a) (finite b)) (=> (zeroish b) (finite a))))
(define-fun c_not_neg_zero () Bool (not (and (zeroish c) (fp.isNegative c))))
(assert (not (=> (and nonan_zero_case c_not_neg_zero) (= (fadd (legacy a b) c) (fadd (native a b) c)))))
(check-sat)
