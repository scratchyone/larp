; LM_DROP_A (RuleId 2): (MulLegacy a b) -> select(b == 0, +0, a*b)  if ok(a,b)
(assert (not (=> (ok a b) (= (legacy a b) (ite (fp.isZero (fl b)) pz (native a b))))))
(check-sat)
