; sign_dead propagation, FMul with the other factor finite (also the FMad/Fma factor case,
; whose sum then goes through sign_prop_fadd): ±0 * w is a zero either way.
(declare-const z Float32)
(define-fun zsame ((x Float32) (y Float32)) Bool (or (= x y) (and (fp.isZero x) (fp.isZero y))))
(assert (not (=> (and (fp.isZero z) (finite c)) (zsame (native pz c) (native z c)))))
(check-sat)
