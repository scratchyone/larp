; LMAD_NATIVE (RuleId 5) / LM_SIGN_SINK (4) via an fadd user, lemma 1 of 2:
; under the side condition, in the legacy zero case the IEEE product is a zero (no NaN).
; Outside the zero case legacy(a,b) and native(a,b) are the same expression (definition), so
; with lemma 2 the sums are bit-equal. (mad_legacy_native_whole.smt2.slow states the
; composed obligation directly; z3 proves it for ftz=true in ~60 s, times out for ftz=false.)
(define-fun nonan_zero_case () Bool (and (=> (zeroish a) (finite b)) (=> (zeroish b) (finite a))))
(assert (not (=> (and nonan_zero_case (or (zeroish a) (zeroish b))) (fp.isZero (native a b)))))
(check-sat)
