; sign_dead propagation, lower.rs max_min (DXIL FMax/FMin + both-zero sign fixup). DXIL FMax
; is IEEE maxNum except for a (+0,-0) pair, which the fixup covers; fp.max/fp.min stand in
; for maxNum/minNum where defined.
(declare-const z Float32)
(define-fun zsame ((x Float32) (y Float32)) Bool (or (= x y) (and (fp.isZero x) (fp.isZero y))))
(define-fun lmax ((x Float32) (y Float32)) Float32
  (ite (and (fp.isZero x) (fp.isZero y)) (ite (and (fp.isNegative x) (fp.isNegative y)) (_ -zero 8 24) pz) (fp.max x y)))
(define-fun lmin ((x Float32) (y Float32)) Float32
  (ite (and (fp.isZero x) (fp.isZero y)) (ite (or (fp.isNegative x) (fp.isNegative y)) (_ -zero 8 24) pz) (fp.min x y)))
(assert (not (=> (fp.isZero z) (and (zsame (lmax pz c) (lmax z c)) (zsame (lmin pz c) (lmin z c))))))
(check-sat)
