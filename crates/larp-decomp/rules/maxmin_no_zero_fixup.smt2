; MM_NOFIX (RuleId 6): lower.rs max_min = select(bits(a)|bits(b) has no magnitude, sign-fixed
; zero, FMax(a,b)). DXIL FMax is not bit-defined for (+0,-0), so it is uninterpreted except
; FMax(x,x) = x. The rule drops the fixup when the operands are never two exact zeros of
; different signs; then fixup and FMax agree whenever the fixup fires.
(declare-fun fmax (Float32 Float32) Float32)
(define-fun bothzero () Bool (and (fp.isZero a) (fp.isZero b)))
(define-fun fixed () Float32 (ite (and (fp.isNegative a) (fp.isNegative b)) (_ -zero 8 24) (_ +zero 8 24)))
(define-fun side () Bool (not (and bothzero (distinct (fp.isNegative a) (fp.isNegative b)))))
(assert (= (fmax a a) a))
(assert (=> (= a b) (= (fmax a b) a)))
(assert (not (=> side (= (ite bothzero fixed (fmax a b)) (fmax a b)))))
(check-sat)
