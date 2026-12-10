#!/usr/bin/env python3
"""T3c: count shrinkable patterns in DXIL (counts only).

shrink_patterns.py <dump-dir> <suffix: ref|cand> [index list file]
Patterns (dxc -dumpbin text, per function):
  guard      select(or(fcmp oeq a 0, fcmp oeq b 0), 0, fmul a b)   (legacy-mul guard, both tests)
  guard1     select(fcmp oeq t 0, 0, fmul a b)                     (one test left)
  guard_eq0  a guard whose every use is `fcmp oeq/une g, 0`
  dupcmp     `fcmp oeq x, 0.0` computed more than once for the same x in one function
  fmax/fmin  dx.op.binary 35/36 calls; minmax_sat: FMin(FMax(x, 0), 1)
"""
import collections, os, re, subprocess, sys

DXC = os.environ.get("DXC", "dxc")
DEF = re.compile(r"^\s+(%[\w.]+) = (.*)$")


def parse(path):
    out = subprocess.run([DXC, "-dumpbin", path], capture_output=True, text=True).stdout
    fns, cur = [], None
    for line in out.splitlines():
        if line.startswith("define "):
            cur = []
            continue
        if cur is not None and line.startswith("}"):
            fns.append(cur)
            cur = None
            continue
        if cur is None:
            continue
        m = DEF.match(line)
        if m:
            cur.append((m.group(1), m.group(2).split(";")[0].strip()))
        elif line.strip() and not line.strip().endswith(":") and not line.strip().startswith(";"):
            cur.append((None, line.split(";")[0].strip()))
    return fns


ZERO = {"0.000000e+00", "0.0"}


def count(fns):
    c = collections.Counter()
    for body in fns:
        defs = {n: t for n, t in body if n}
        uses = collections.defaultdict(list)
        for n, t in body:
            for u in re.findall(r"%[\w.]+", t):
                uses[u].append(t)
        cmp0 = collections.Counter()
        iszero = {}
        for n, t in body:
            m = re.match(r"fcmp (\w+) float (%[\w.]+|[-\w.+]+), (\S+)$", t)
            if m and m.group(3) in ZERO:
                cmp0[(m.group(1), m.group(2))] += 1
                if m.group(1) == "oeq":
                    iszero[n] = m.group(2)
        c["dupcmp"] += sum(k - 1 for k in cmp0.values() if k > 1)
        for n, t in body:
            m = re.match(r"select i1 (%[\w.]+), float (\S+), float (%[\w.]+)$", t)
            if not m or m.group(2) not in ZERO:
                continue
            cond, prod = m.group(1), m.group(3)
            pt = defs.get(prod, "")
            pm = re.match(r"fmul (?:\w+ )*float (\S+), (\S+)$", pt)
            if not pm:
                continue
            ct = defs.get(cond, "")
            om = re.match(r"or i1 (%[\w.]+), (%[\w.]+)$", ct)
            if om and om.group(1) in iszero and om.group(2) in iszero:
                c["guard"] += 1
            elif cond in iszero:
                c["guard1"] += 1
            else:
                continue
            us = uses.get(n, [])
            if us and all(re.match(r"fcmp (oeq|une|one|ueq) float " + re.escape(n) + r", 0", u) for u in us):
                c["guard_eq0"] += 1
        for n, t in body:
            m = re.search(r"dx\.op\.binary\.f32\(i32 (35|36), float (\S+), float (\S+)\)", t)
            if not m:
                continue
            c["fmax" if m.group(1) == "35" else "fmin"] += 1
            if m.group(1) == "36" and m.group(3) == "1.000000e+00":
                inner = defs.get(m.group(2), "")
                if re.search(r"dx\.op\.binary\.f32\(i32 35, float \S+, float 0\.000000e\+00\)", inner):
                    c["minmax_sat"] += 1
        c["insts"] += len(body)
    return c


def main():
    d, suf = sys.argv[1], sys.argv[2]
    idx = None
    if len(sys.argv) > 3:
        idx = {l.strip() for l in open(sys.argv[3]) if l.strip()}
    tot = collections.Counter()
    for f in sorted(os.listdir(d)):
        if not f.endswith(f".{suf}.dxil"):
            continue
        i = f.split(".")[0]
        if idx is not None and i not in idx:
            continue
        tot += count(parse(f"{d}/{f}"))
        tot["shaders"] += 1
    for k, v in sorted(tot.items()):
        print(k, v)


if __name__ == "__main__":
    main()
