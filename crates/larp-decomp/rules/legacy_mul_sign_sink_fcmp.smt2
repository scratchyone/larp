; LM_SIGN_SINK (RuleId 4) through an ordered fcmp user: the products differ at most in the
; sign of zero, which ordered comparisons ignore (on flushed operands).
(define-fun nonan_zero_case () Bool (and (=> (zeroish a) (finite b)) (=> (zeroish b) (finite a))))
(define-fun x () Float32 (legacy a b))
(define-fun y () Float32 (native a b))
(assert (not (=> nonan_zero_case
  (and (= (fp.eq (fl x) (fl c)) (fp.eq (fl y) (fl c)))
       (= (fp.lt (fl x) (fl c)) (fp.lt (fl y) (fl c)))
       (= (fp.gt (fl x) (fl c)) (fp.gt (fl y) (fl c)))
       (= (fp.lt (fl c) (fl x)) (fp.lt (fl c) (fl y)))))))
(check-sat)
