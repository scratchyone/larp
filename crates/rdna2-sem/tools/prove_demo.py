# SPDX-License-Identifier: GPL-3.0-or-later
import sys, time, bitwuzla as bz
text = open(sys.argv[1]).read()
queries = {
 # add commutes unless both operands are NaN (RDNA2's first-NaN rule)
 "add_commutes_unless_two_nans": """
(declare-const m (_ BitVec 32))(declare-const a (_ BitVec 32))(declare-const b (_ BitVec 32))
(define-fun nan ((x (_ BitVec 32))) Bool (and (= ((_ extract 30 23) x) #xff) (not (= ((_ extract 22 0) x) #b00000000000000000000000))))
(assert (not (and (nan a) (nan b))))
(assert (not (= (v_add_f32 m a b) (v_add_f32 m b a))))
(check-sat)""",
 "add_commutes_always": """
(declare-const m (_ BitVec 32))(declare-const a (_ BitVec 32))(declare-const b (_ BitVec 32))
(assert (not (= (v_add_f32 m a b) (v_add_f32 m b a))))
(check-sat)""",
 # fma(a,b,c) with b = 1.0 equals add(a,c) under every MODE
 "fma_b1_is_add": """
(declare-const m (_ BitVec 32))(declare-const a (_ BitVec 32))(declare-const c (_ BitVec 32))
(assert (not (= (v_fma_f32 m a #x3f800000 c) (v_add_f32 m a c))))
(check-sat)""",
 # sub(a,b) == subrev(b,a)
 "subrev_swaps": """
(declare-const m (_ BitVec 32))(declare-const a (_ BitVec 32))(declare-const b (_ BitVec 32))
(assert (not (= (v_sub_f32 m a b) (v_subrev_f32 m b a))))
(check-sat)""",
}
for name, q in queries.items():
    tm = bz.TermManager(); opts = bz.Options(); opts.set(bz.Option.PRODUCE_MODELS, True)
    p = bz.Parser(tm, opts)
    t = time.time()
    p.parse(text + q, True, False)
    print(f"{name}: {p.bitwuzla().check_sat()} ({time.time()-t:.1f}s)  [unsat = proven]", flush=True)
