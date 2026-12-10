; sign_insensitive_use, FAbs and float→int (round toward zero, as fptoui/fptosi): ±0 alike.
(declare-const z Float32)
(assert (not (=> (fp.isZero z) (and (= (fp.abs pz) (fp.abs z))
  (= ((_ fp.to_sbv 32) RTZ pz) ((_ fp.to_sbv 32) RTZ z))
  (= ((_ fp.to_ubv 32) RTZ pz) ((_ fp.to_ubv 32) RTZ z))))))
(check-sat)
