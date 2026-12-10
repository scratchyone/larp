; sign_dead propagation (idiom::sign_propagating_use), FAdd/FSub: replacing a zero operand
; by the other zero changes the sum at most in the sign of a zero result.
(declare-const z Float32)
(define-fun zsame ((x Float32) (y Float32)) Bool (or (= x y) (and (fp.isZero x) (fp.isZero y))))
(assert (not (=> (fp.isZero z) (zsame (fadd pz c) (fadd z c)))))
(check-sat)
