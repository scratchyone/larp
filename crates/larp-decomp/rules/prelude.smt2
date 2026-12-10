; T2 (larp-decomp) Layer-A prelude: f32 semantics of the reference lowering (lower.rs).
; ftz: the target flushes f32 denormal inputs and results to a zero of the same sign
; (consistently within a shader); ftz = false: IEEE gradual underflow. Every obligation is
; stated as (assert (not OBLIGATION)) for both modes; `unsat` = proven.
(set-logic QF_FP)
(declare-const ftz Bool)
(define-fun fl ((x Float32)) Float32
  (ite (and ftz (fp.isSubnormal x)) (ite (fp.isNegative x) (_ -zero 8 24) (_ +zero 8 24)) x))
(define-fun pz () Float32 (_ +zero 8 24))
; acts as zero for the legacy test (fcmp oeq x, 0.0 on the flushed value)
(define-fun zeroish ((x Float32)) Bool (fp.isZero (fl x)))
(define-fun finite ((x Float32)) Bool (not (or (fp.isNaN x) (fp.isInfinite x))))
; lower.rs legacy_mul: select(a == 0 || b == 0, +0, a * b)
(define-fun legacy ((a Float32) (b Float32)) Float32
  (ite (or (fp.isZero (fl a)) (fp.isZero (fl b))) pz (fl (fp.mul RNE (fl a) (fl b)))))
(define-fun native ((a Float32) (b Float32)) Float32 (fl (fp.mul RNE (fl a) (fl b))))
(define-fun fadd ((a Float32) (b Float32)) Float32 (fl (fp.add RNE (fl a) (fl b))))
; ok(s,o): whenever s acts as zero, s*o is +0 (o finite, same sign)
(define-fun ok ((s Float32) (o Float32)) Bool
  (=> (zeroish s) (and (finite o) (not (fp.isNaN o)) (= (fp.isNegative s) (fp.isNegative o)))))
(declare-const a Float32)
(declare-const b Float32)
(declare-const c Float32)
