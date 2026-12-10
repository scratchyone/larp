#!/usr/bin/env python3
"""Differential test: numpy semantics vs SMT semantics on random terms.

For each random term and edge-biased input, the numpy result must be a value the
SMT semantics allows (sat with inputs pinned), and when the term has no
nondeterminism (UFs, fmin/fmax zero ties, saturate's -0), it must be the only one.
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import z3
from terms import random_term, edge_values, sexpr
from sem_z3 import Env, Eval
from sem_np import NpEnv, NpEval
from rules import width


def nondet(n):
    if n.op in ("dx.fmin", "dx.fmax", "dx.saturate", "fptoui", "fptosi"):
        return True
    return any(nondet(a) for a in n.args)


def run(count, seed, per_term=16):
    rng = random.Random(seed)
    vars_by_ty = {"f32": ["?a", "?b"], "f16": ["?h"], "i32": ["?x", "?y"], "i16": ["?s"], "i1": ["?c"]}
    vty = {"?a": "f32", "?b": "f32", "?h": "f16", "?x": "i32", "?y": "i32", "?s": "i16", "?c": "i1"}
    fails = 0
    checked = 0
    for i in range(count):
        ty = rng.choice(["f32", "f16", "i32", "i16", "i1", "f32", "i32"])
        t = random_term(rng, ty, vars_by_ty, rng.randint(1, 3))
        vals = {v: edge_values(vt, rng, per_term) for v, vt in vty.items()}
        for denorm in ("preserve", "ftz", "ftz_post"):
            npenv = NpEnv(denorm, "one")
            try:
                rb, rp = NpEval(npenv, vals).ev(t)
            except Exception as e:
                print("NPERR", sexpr(t), e)
                fails += 1
                continue
            env = Env(denorm, "one")
            vb = {v: z3.BitVec("v" + v[1:], width(vt)) for v, vt in vty.items()}
            zb, zp = Eval(env, vb).ev(t)
            for k in range(per_term):
                s = z3.SolverFor("QF_BVFP")
                s.set("timeout", 20000)
                for v, vt in vty.items():
                    s.add(vb[v] == int(vals[v][k]))
                s.add(*env.side)
                for key, c in env.consts.items():
                    if key.startswith("nan_"):
                        s.add(c == npenv.nanc[key[4:]])
                    if key.startswith("sat_keeps_negzero"):
                        s.add(c == npenv.sat_negzero)
                s.push()
                s.add(zp == bool(rp[k]))
                if not rp[k]:
                    s.add(zb == int(rb[k]))
                r = s.check()
                checked += 1
                if r != z3.sat:
                    fails += 1
                    s.pop()
                    s.check()
                    m = s.model() if s.check() == z3.sat else None
                    zv = m.eval(zb, model_completion=True) if m else None
                    zpv = m.eval(zp, model_completion=True) if m else None
                    print("MISMATCH %s %s inputs=%s np=%s%s z3=%s%s (%s)" % (
                        denorm, sexpr(t), {v: hex(int(vals[v][k])) for v in vty},
                        hex(int(rb[k])), " P" if rp[k] else "", zv, " P" if z3.is_true(zpv) else "", r))
                    break
                s.pop()
                if not nondet(t) and not rp[k]:
                    s.push()
                    s.add(z3.Not(zp), zb != int(rb[k]))
                    if s.check() == z3.sat:
                        print("NONUNIQUE %s %s" % (denorm, sexpr(t)))
                        fails += 1
                    s.pop()
    print("terms=%d checks=%d fails=%d" % (count, checked, fails))
    return fails


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    sys.exit(1 if run(n, seed) else 0)
