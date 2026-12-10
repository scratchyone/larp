#!/bin/sh
# Runs every rule obligation through z3 for both denorm modes. Expect "unsat" for each rule
# and "sat" for files named *_wrong_side.smt2 (negative controls).
Z3=${Z3:-z3}
d=$(dirname "$0")
rc=0
for f in "$d"/*.smt2; do
  case "$f" in *prelude.smt2) continue;; esac
  modes="true false"; case "$f" in *_wrong_side.smt2) modes=true;; esac
  for m in $modes; do
    r=$( (cat "$d/prelude.smt2"; echo "(assert (= ftz $m))"; cat "$f") | $Z3 -in -T:120 | head -1)
    want=unsat; case "$f" in *_wrong_side.smt2) want=sat;; esac
    [ "$r" = "$want" ] && s=ok || { s=FAIL; rc=1; }
    echo "$s $(basename "$f") ftz=$m -> $r"
  done
done
exit $rc
