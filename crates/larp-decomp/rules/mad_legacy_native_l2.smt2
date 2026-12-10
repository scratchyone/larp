; LMAD_NATIVE / LM_SIGN_SINK via an fadd user, lemma 2 of 2: +0 + c and z + c agree for
; every zero z when c never acts as -0 (flushed).
(declare-const z Float32)
(define-fun c_not_neg_zero () Bool (not (and (zeroish c) (fp.isNegative c))))
(assert (not (=> (and (fp.isZero z) c_not_neg_zero) (= (fadd pz c) (fadd z c)))))
(check-sat)
