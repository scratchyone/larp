; LM_DROP_B (RuleId 3): symmetric
(assert (not (=> (ok b a) (= (legacy a b) (ite (fp.isZero (fl a)) pz (native a b))))))
(check-sat)
