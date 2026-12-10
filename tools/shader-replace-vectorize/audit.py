#!/usr/bin/env python3
"""Independent audit of a vectorized file against its P1-only form.

1. Canonical equality: replace every Load call in the reference by <recv|kind|base|k>, every `_vlN.c` in the
   candidate by the same tuple built from _vlN's declaration, drop the declarations: the texts must be equal.
2. Placement: each declaration sits at the depth of all its uses, before them; no line from the
   declaration up to its last use (exclusive) assigns an identifier of its view/address or stores, and
   no use is under a ?: branch or a right operand of &&/||.
Exit 1 with a message on the first failure."""
import re, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from hl import find_loads, strip, split_top, match_paren
from vectorize import canon, guarded, ids_of, code_of, HAZARD, ASSIGN, KW

def canon_line(l):
    out, last = [], 0
    for L in sorted(find_loads(l), key=lambda x: x["r0"]):
        if L["r0"] < last:
            continue
        c = canon(L)
        if c is None:
            continue
        out.append(l[last:L["r0"]])
        out.append(f"<{L['recv']}|{c[0]}|{c[1]}|{c[2]}>")
        last = L["end"]
    out.append(l[last:])
    return "".join(out)

CHK = re.compile(r"^(\s*)uint([234]) (_vl\d+); \[branch\] if \((.*)\) \{ \3 = (.*)\.Load([234])\((.*)\); \} else \{ \3 = uint\2\((.*)\); \}\s*$")
DECL = re.compile(r"^(\s*)uint([234]) (_vl\d+) = (.*)\.Load([234])\((.*)\);\s*$")

def parse_addr(a):
    a = strip(a)
    p = split_top(a, "<<")
    assert len(p) == 2 and p[1] == "2u", a
    idx = strip(p[0])
    j = 0
    q = split_top(idx, "+")
    if len(q) == 2 and re.fullmatch(r"\d+u", q[1]):
        j = int(q[1][:-1]); idx = strip(q[0])
    r = split_top(idx, ">>")
    if len(r) == 2 and r[1] == "2u":
        return "sh", strip(r[0]), j
    return "dw", idx, j

def main(ref_path, cand_path):
    ref = open(ref_path).read().split("\n")
    cand = open(cand_path).read().split("\n")
    decls = {}
    keep = []
    for i, l in enumerate(cand):
        m = CHK.match(l)
        if m:
            name, n, recv = m.group(3), int(m.group(2)), m.group(5)
            lanes = split_top(m.group(8), ",")
            a0 = strip(m.group(7))
            if len(lanes) != n:
                return f"{name}: lane count"
            conds = set(c.strip() for c in split_top(re.match(r".*?\[branch\] if \((.*)\) \{ ", l).group(1), "&&"))
            lane_addr = {}
            for j, t in enumerate(lanes):
                if t == "0u":
                    continue
                lm = re.fullmatch(re.escape(recv) + r"\.Load(?:<uint>)?\((.*)\)", t.strip(), re.S)
                if not lm:
                    return f"{name}: lane {j} is not a read of {recv}"
                lane_addr[j] = strip(lm.group(1))
            if lane_addr.get(0) != a0:
                return f"{name}: fast read address differs from lane 0"
            for j, a in lane_addr.items():
                if j and f"({a}) == (({a0}) + {4 * j}u)" not in conds:
                    return f"{name}: lane {j} not compared"
            decls[name] = dict(line=len(keep), recv=recv, checked=lanes, ids=ids_of(recv) | ids_of(m.group(8)), raw=i)
            continue
        m = DECL.match(l)
        if m:
            kind, base, j = parse_addr(m.group(6))
            decls[m.group(3)] = dict(line=len(keep), recv=m.group(4), kind=kind, base=base, j=j, n=int(m.group(2)), raw=i)
            continue
        keep.append((i, l))
    if len(keep) != len(ref):
        return f"line count {len(keep)} vs {len(ref)}"
    uses = {}
    depth, d = [], 0
    for _, l in keep:
        depth.append(d)
        c = code_of(l)
        d += c.count("{") - c.count("}")
    for li, ((ci, l), r) in enumerate(zip(keep, ref)):
        def sub(m):
            dd = decls[m.group(1)]
            if "checked" in dd:
                uses.setdefault(m.group(1), []).append(li)
                if guarded(l, m.start()):
                    raise SystemExit(f"FAIL guarded use {m.group(0)} at line {ci+1}")
                return dd["checked"]["xyzw".index(m.group(2))].strip()
            k = dd["j"] + "xyzw".index(m.group(2))
            uses.setdefault(m.group(1), []).append(li)
            if guarded(l, m.start()):
                raise SystemExit(f"FAIL guarded use {m.group(0)} at line {ci+1}")
            return f"<{dd['recv']}|{dd['kind']}|{dd['base']}|{k}>"
        lc = re.sub(r"(_vl\d+)\.([xyzw])\b", sub, l)
        if canon_line(lc) != canon_line(r):
            return f"mismatch at line {ci+1}:\n  ref : {canon_line(r)[:300]}\n  cand: {canon_line(lc)[:300]}"
    for name, dd in decls.items():
        us = uses.get(name)
        if not us:
            return f"{name} unused"
        first, last = dd["line"], max(us)
        if min(us) < first:
            return f"{name} used before its declaration"
        D = depth[first] if first < len(depth) else None
        if any(depth[u] != D for u in us):
            return f"{name} used at another depth"
        ids = dd["ids"] if "checked" in dd else ids_of(dd["recv"]) | ids_of(dd["base"])
        for p in range(first, last):
            c = code_of(keep[p][1])
            if depth[p] < D:
                return f"{name}: block closes between declaration and use"
            asg = {m.group(1) or m.group(2) or m.group(3) for m in ASSIGN.finditer(c)}
            dm = re.match(r"\s*(?:[A-Za-z_]\w*\s+)+([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*=", c)
            if dm:
                asg.add(dm.group(1))
            if ids & asg:
                return f"{name}: {ids & asg} assigned at line {keep[p][0]+1}"
            if HAZARD.search(c):
                return f"{name}: hazard at line {keep[p][0]+1}: {c.strip()[:120]}"
            if re.match(r"\s*(case\b|default\s*:)", c):
                return f"{name}: case label at line {keep[p][0]+1}"
    return None

if __name__ == "__main__":
    err = main(sys.argv[1], sys.argv[2])
    if err:
        print("FAIL", sys.argv[2], err)
        sys.exit(1)
    print("OK", sys.argv[2])
