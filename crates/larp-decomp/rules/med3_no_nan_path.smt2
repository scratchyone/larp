; MED3_NONAN (RuleId 14): lower.rs med3 = select(isnan(a)|isnan(b)|isnan(c), least, median);
; with no NaN operand the select picks the median. FMin/FMax are uninterpreted (the
; reference and the replacement apply the same ones to the same operands).
(declare-fun fmin (Float32 Float32) Float32)
(declare-fun fmax (Float32 Float32) Float32)
(define-fun median () Float32 (fmax (fmin a b) (fmin (fmax a b) c)))
(define-fun least () Float32 (fmin (fmin a b) c))
(assert (not (=> (not (or (fp.isNaN a) (fp.isNaN b) (fp.isNaN c)))
  (= (ite (or (fp.isNaN a) (fp.isNaN b) (fp.isNaN c)) least median) median))))
(check-sat)
