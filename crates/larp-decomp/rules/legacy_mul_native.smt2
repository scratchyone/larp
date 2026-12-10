; LM_NATIVE (RuleId 1): (MulLegacy a b) -> (FMul a b)  if ok(a,b) && ok(b,a)
; Bit equality: in the non-zero case both sides are the same fmul (same NaN payload by
; construction); the obligation shows the zero case gives +0 on both.
(assert (not (=> (and (ok a b) (ok b a)) (= (legacy a b) (native a b)))))
(check-sat)
