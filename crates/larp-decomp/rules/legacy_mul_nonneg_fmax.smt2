; LM_NONNEG (RuleId 15) / LMAD_NONNEG (16, the same product under an unfused add):
; (MulLegacy a b) -> dx.op FMax(+0, a*b) when a and b are sign-bit-clear and not NaN (±Inf
; allowed). The product's sign bit is clear, so FMax never sees a ±0 pair; 0×Inf's NaN gives
; the other operand, +0. (HOME-3010 proved the same rule in its 8 FP environments.)
(define-fun nonneg ((x Float32)) Bool (and (not (fp.isNaN x)) (not (fp.isNegative x))))
(define-fun p () Float32 (native a b))
(assert (not (=> (and (nonneg a) (nonneg b))
  (and (not (and (fp.isZero p) (fp.isNegative p)))
       (= (legacy a b) (ite (fp.isNaN p) pz (fp.max pz p)))
       (= (fadd (legacy a b) c) (fadd (ite (fp.isNaN p) pz (fp.max pz p)) c))))))
(check-sat)
