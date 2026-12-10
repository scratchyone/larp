#!/usr/bin/env python3
"""SMT-LIB2 on stdin -> Bitwuzla (pip `bitwuzla`): prints sat/unsat and get-value answers.
Use as RDNA2_SEM_SOLVER="python3 tools/solve.py" where no bitwuzla binary is installed."""
import sys, bitwuzla as bz
tm = bz.TermManager(); o = bz.Options(); o.set(bz.Option.PRODUCE_MODELS, True)
p = bz.Parser(tm, o)
p.parse(sys.stdin.read(), False, False)
