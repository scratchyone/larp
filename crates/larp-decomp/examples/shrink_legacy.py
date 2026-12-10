#!/usr/bin/env python3
"""T3c: which legacy-mul guards survive in DXIL (after bitcode::opt's FINITE_MUL), and how
many HOME-3010's exact forms could take (counts only).

shrink_legacy.py <dir> <suffix> [index file]     (DXC = path to dxc)

A guard is select(or(fcmp oeq a 0, fcmp oeq b 0), 0, fmul a b) (both tests) or
select(fcmp oeq t 0, 0, fmul a b) (one test left). Per guard:
  nonneg   both a and b provably sign-clear and not NaN   -> fmax(+0, a*b): 5 -> 2 DXIL
  eq0      every use is fcmp oeq/une g, 0 and a, b finite  -> fcmp oeq a*b, 0: 6 -> 2
  shared   an operand's zero compare also feeds another guard (already one compare in DXIL)
Facts are syntactic and sound (saturate, fabs/sqrt/exp2/rsqrt of facts, FMin/FMax with a
constant, int->float, constants, x*x, sums/products of facts, selects/phis of facts,
guards of facts); anything read from memory, inputs or samples is unknown.
"""
import collections, math, os, re, struct, subprocess, sys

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
    return fns


def fconst(t):
    t = t.strip()
    try:
        if t.startswith("0x") and len(t) == 18:
            return struct.unpack(">d", bytes.fromhex(t[2:]))[0]
        if re.match(r"^-?[\d.]+e[+-]\d+$", t):
            return float(t)
    except Exception:
        return None
    return None


class Facts:
    def __init__(self, defs):
        self.defs = defs
        self.memo = {}

    def get(self, v, depth=0):
        """(notnan, nonneg, finite) for value text v."""
        v = v.strip()
        c = fconst(v)
        if c is not None:
            neg_zero = c == 0.0 and math.copysign(1, c) < 0
            return (not math.isnan(c), (not math.isnan(c)) and c >= 0 and not neg_zero, math.isfinite(c))
        if v in self.memo:
            return self.memo[v]
        if depth > 16 or v not in self.defs:
            return (False, False, False)
        self.memo[v] = (False, False, False)  # cycles: unknown
        r = self.compute(self.defs[v], depth + 1)
        self.memo[v] = r
        return r

    def compute(self, t, d):
        g = lambda x: self.get(x, d)
        m = re.match(r"call float @dx\.op\.unary\.f32\(i32 (\d+), float (\S+)\)", t)
        if m:
            op, x = int(m.group(1)), m.group(2)
            nn, ng, fi = g(x)
            if op == 7:  # saturate
                return (True, True, True)
            if op == 6:  # fabs
                return (nn, nn, fi)
            if op == 24:  # sqrt
                return (ng, ng, ng and fi)
            if op == 21:  # exp2
                return (nn, nn, False)
            if op == 25:  # rsqrt
                return (ng, ng, False)
            if op in (13, 12):  # sin, cos
                return (nn and fi, False, nn and fi)
            return (False, False, False)
        m = re.match(r"call float @dx\.op\.binary\.f32\(i32 (35|36), float (\S+), float (\S+)\)", t)
        if m:
            op, x, y = int(m.group(1)), m.group(2), m.group(3)
            fx, fy = g(x), g(y)
            nn = fx[0] or fy[0]
            if op == 35:  # max: NaN operand gives the other
                ng = (fx[1] and fy[0]) or (fy[1] and fx[0]) or (fx[1] and fy[1])
                cy, cx = fconst(y), fconst(x)
                if (cy is not None and cy > 0) or (cx is not None and cx > 0):
                    ng = True
                return (nn, ng, fx[2] and fy[2])
            ng = fx[1] and fy[1]
            return (nn, ng, fx[2] and fy[2])
        m = re.match(r"(fmul|fadd)(?: \w+)* float (\S+), (\S+)$", t)
        if m:
            op, x, y = m.group(1), m.group(2).rstrip(","), m.group(3)
            fx, fy = g(x), g(y)
            if op == "fmul":
                if x == y:
                    return (fx[0], fx[0], False)
                fin = fx[2] and fy[2]
                return (fin, fx[1] and fy[1] and fin, False)
            ng = fx[1] and fy[1]
            return (ng or (fx[2] and fy[2]), ng, False)
        m = re.match(r"(uitofp|sitofp) i\d+ \S+ to float", t)
        if m:
            return (True, m.group(1) == "uitofp", True)
        m = re.match(r"select i1 (\S+), float (\S+), float (\S+)$", t)
        if m:
            c, x, y = m.group(1).rstrip(","), m.group(2).rstrip(","), m.group(3)
            fx, fy = g(x), g(y)
            if fconst(x) == 0.0 and self.is_guard_cond(c, y):
                p = self.defs.get(y, "")
                pm = re.match(r"fmul(?: \w+)* float (\S+), (\S+)$", p)
                fa, fb = g(pm.group(1).rstrip(",")), g(pm.group(2))
                return (fa[0] and fb[0], fa[1] and fb[1], False)
            return (fx[0] and fy[0], fx[1] and fy[1], fx[2] and fy[2])
        m = re.match(r"phi float (.*)$", t)
        if m:
            vals = re.findall(r"\[ ([^,]+), %[\w.]+ \]", m.group(1))
            fs = [g(x) for x in vals]
            return tuple(all(f[k] for f in fs) for k in range(3)) if fs else (False, False, False)
        return (False, False, False)

    def is_guard_cond(self, c, prod):
        p = self.defs.get(prod, "")
        if not re.match(r"fmul(?: \w+)* float", p):
            return False
        ct = self.defs.get(c, "")
        if re.match(r"fcmp oeq float \S+, 0\.000000e\+00$", ct):
            return True
        om = re.match(r"or i1 (\S+), (\S+)$", ct)
        return bool(om) and all(re.match(r"fcmp oeq float \S+, 0\.000000e\+00$", self.defs.get(x.rstrip(","), "")) for x in om.groups())


def count(fns, c):
    for body in fns:
        defs = {n: t for n, t in body}
        uses = collections.defaultdict(list)
        for n, t in body:
            for u in re.findall(r"%[\w.]+", t):
                uses[u].append(t)
        f = Facts(defs)
        zero_uses = collections.Counter()
        guards = []
        for n, t in body:
            m = re.match(r"select i1 (%[\w.]+), float 0\.000000e\+00, float (%[\w.]+)$", t)
            if not m or not f.is_guard_cond(m.group(1), m.group(2)):
                continue
            guards.append((n, m.group(1), m.group(2)))
            ct = defs[m.group(1)]
            om = re.match(r"or i1 (\S+), (\S+)$", ct)
            for z in (om.groups() if om else (m.group(1),)):
                zero_uses[z.rstrip(",")] += 1
        cmp0 = collections.Counter()
        for n, t in body:
            m = re.match(r"fcmp oeq float (\S+), 0\.000000e\+00$", t)
            if m:
                cmp0[m.group(1).rstrip(",")] += 1
        c["dup_zero_compares"] += sum(k - 1 for k in cmp0.values() if k > 1)
        for n, cond, prod in guards:
            pm = re.match(r"fmul(?: \w+)* float (\S+), (\S+)$", defs[prod])
            a, b = pm.group(1).rstrip(","), pm.group(2)
            fa, fb = f.get(a), f.get(b)
            two = defs[cond].startswith("or ")
            c["guard2" if two else "guard1"] += 1
            if fa[1] and fb[1]:
                c["nonneg_fmax"] += 1
            us = uses.get(n, [])
            if us and all(re.match(r"fcmp (oeq|une) float " + re.escape(n) + r", 0\.000000e\+00$", u) for u in us):
                c["used_only_by_eq0"] += 1
                if fa[2] and fb[2]:
                    c["eq0_finite"] += 1
            if two:
                om = re.match(r"or i1 (\S+), (\S+)$", defs[cond])
                if any(zero_uses[z.rstrip(",")] > 1 for z in om.groups()):
                    c["guard_shares_a_compare"] += 1
            c["operand_nonneg_a_or_b"] += fa[1] or fb[1]
            c["operand_finite_both"] += fa[2] and fb[2]
            c["operand_notnan_both"] += fa[0] and fb[0]
        c["insts"] += len(body)


def main():
    d, suf = sys.argv[1], sys.argv[2]
    idx = None
    if len(sys.argv) > 3:
        idx = {l.split()[0] for l in open(sys.argv[3]) if l.strip()}
    tot = collections.Counter()
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(f".{suf}.dxil"):
            continue
        if idx is not None and fn.split(".")[0] not in idx:
            continue
        count(parse(f"{d}/{fn}"), tot)
        tot["shaders"] += 1
    for k, v in sorted(tot.items()):
        print(k, v)


if __name__ == "__main__":
    main()
