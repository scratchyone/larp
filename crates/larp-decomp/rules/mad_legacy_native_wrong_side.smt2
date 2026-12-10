; Negative control: the weaker side condition "c is not exactly -0" (ignores a negative
; denormal c flushed to -0 under ftz). Expected: sat (counterexample) — the rule uses
; the flushed condition above.
(define-fun nonan_zero_case () Bool (and (=> (zeroish a) (finite b)) (=> (zeroish b) (finite a))))
(assert (not (=> (and nonan_zero_case (not (and (fp.isZero c) (fp.isNegative c)))) (= (fadd (legacy a b) c) (fadd (native a b) c)))))
(check-sat)
