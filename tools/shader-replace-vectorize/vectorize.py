#!/usr/bin/env python3
"""Source-to-source pass over shaders/replace HLSL.

P1  redundant-clamp removal (exact): `min(X, 2147483584u)` -> `X` where an interval bound proves
    X <= 0x7fffffc0 (e.g. `min(v, 2097151u) << 2u`, `((v + 224u) >> 5u) << 2u`).
P2  load vectorization (exact addresses): unguarded single-dword ByteAddressBuffer loads in one
    straight-line run of a block, through the same view text and the same base expression text,
    whose dword offsets fall within a 4-dword window, become one Load2/Load3/Load4 hoisted to just
    before the first of them; each original call becomes a lane of it. A run ends at any store,
    atomic, barrier, return/break/continue/discard, case label, or block end, and a group ends where
    an identifier of its view or base is assigned. Lanes not read by the original (gaps) are only
    allowed when the base is clamped (min(.., 0x7fffffc0)), where every address stays below 2^31.

Usage: vectorize.py <in.hlsl> <out.hlsl> [--maxdist N] [--no-p1] [--no-p2]  (prints JSON stats)
"""
import json, re, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from hl import match_paren, strip, split_top, find_loads

CLAMP = 2147483584
CL = "2147483584u"
FULL = 0xFFFFFFFF
TRUST_SHIFTS = True
CARRY = True
CHECKED = False
KW = {"min", "max", "uint", "int", "float", "asuint", "asfloat", "asint", "bool", "uint2", "uint3", "uint4"}

# ---------------------------------------------------------------- P1: interval upper bounds
def num(t):
    t = t.strip()
    m = re.fullmatch(r"(0x[0-9a-fA-F]+|\d+)[uU]?", t)
    return int(m.group(1), 0) if m else None

class Bounds:
    def __init__(self, src):
        self.defs = {}
        assigned = {}
        for m in re.finditer(r"(?m)^\s*(?:static\s+)?(?:const\s+)?(uint|int|bool)\s+([A-Za-z_]\w*)\s*=\s*(.*);\s*$", src):
            ty, name, ex = m.groups()
            if ty == "uint":
                self.defs.setdefault(name, []).append(ex)
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)", src):
            assigned[m.group(1)] = assigned.get(m.group(1), 0) + 1
        for m in re.finditer(r"(?:\+\+|--)\s*([A-Za-z_]\w*)|([A-Za-z_]\w*)\s*(?:\+\+|--)", src):
            n = m.group(1) or m.group(2)
            assigned[n] = assigned.get(n, 0) + 99
        # a name is trusted only when declared uint once and assigned only by that declaration
        self.defs = {k: v[0] for k, v in self.defs.items() if len(v) == 1 and assigned.get(k, 0) == 1}
        self.memo = {}

    def ub(self, e, depth=0):
        e = strip(e)
        if depth > 12:
            return FULL
        n = num(e)
        if n is not None:
            return n if n <= FULL else FULL
        # Host contract (larp-shader opt.rs max_u32_bound_with, shader.rs SLOT_SHIFTS): a view shift is
        # 0, 4, 8 or 12 (SHIFT_STRUCTURE 0x80 marks a structure slot); 0x80 bounds both.
        if TRUST_SHIFTS and re.fullmatch(r"view_shifts\.Load(<uint>)?\(.*\)", e, re.S) and match_paren(e, e.index("(")) == len(e) - 1:
            return 0x80
        m = re.fullmatch(r"asuint\(asfloat\((.*)\)\)", e, re.S)
        if m and match_paren(e, 6) == len(e) - 1 and match_paren(e, 13) == len(e) - 2:
            return self.ub(m.group(1), depth + 1)
        if re.fullmatch(r"[A-Za-z_]\w*", e):
            if e in self.memo:
                return self.memo[e]
            self.memo[e] = FULL
            r = self.ub(self.defs[e], depth + 1) if e in self.defs else FULL
            self.memo[e] = r
            return r
        # ternary (lowest precedence we see inside these expressions)
        q = split_top(e, "?")
        if len(q) >= 2:
            rest = "?".join(q[1:])
            br = split_top(rest, ":")
            if len(br) == 2 and len(q) == 2:
                return max(self.ub(br[0], depth + 1), self.ub(br[1], depth + 1))
            return FULL
        for op in ("||", "&&"):
            if len(split_top(e, op)) > 1:
                return 1
        p = split_top(e, "|")
        p = [x for x in p]
        if len(p) > 1 and all(p):
            m = max(self.ub(x, depth + 1) for x in p)
            return (1 << m.bit_length()) - 1 if m < FULL else FULL
        p = split_top(e, "^")
        if len(p) > 1:
            m = max(self.ub(x, depth + 1) for x in p)
            return (1 << m.bit_length()) - 1 if m < FULL else FULL
        p = split_top(e, "&")
        if len(p) > 1 and all(p):
            return min(self.ub(x, depth + 1) for x in p)
        for op in ("==", "!=", "<=", ">=", " < ", " > "):
            if len(split_top(e, op)) > 1:
                return 1
        for op in ("<<", ">>"):
            p = split_top(e, op)
            if len(p) == 2:
                a = self.ub(p[0], depth + 1)
                s = num(p[1])
                if s is None:
                    return FULL if op == "<<" else a
                s &= 31
                if op == ">>":
                    return a >> s
                v = a << s
                return v if v <= FULL else FULL
        p = split_top(e, "+")
        if len(p) > 1 and all(p):
            v = sum(self.ub(x, depth + 1) for x in p)
            return v if v <= FULL else FULL
        p = split_top(e, "*")
        if len(p) == 2:
            v = self.ub(p[0], depth + 1) * self.ub(p[1], depth + 1)
            return v if v <= FULL else FULL
        m = re.fullmatch(r"(min|max|uint)\((.*)\)", e, re.S)
        if m and match_paren(e, len(m.group(1))) == len(e) - 1:
            args = split_top(m.group(2), ",")
            if m.group(1) == "uint" and len(args) == 1:
                return self.ub(args[0], depth + 1)
            if m.group(1) in ("min", "max") and len(args) == 2:
                a, b = (self.ub(x, depth + 1) for x in args)
                return min(a, b) if m.group(1) == "min" else max(a, b)
        return FULL

def p1(src, stats):
    b = Bounds(src)
    out, i, n = [], 0, 0
    pat = re.compile(r"\bmin\(")
    while True:
        m = pat.search(src, i)
        if not m:
            out.append(src[i:])
            break
        a0 = m.end() - 1
        a1 = match_paren(src, a0)
        if a1 < 0:
            out.append(src[i:])
            break
        args = split_top(src[a0 + 1:a1], ",")
        if len(args) == 2 and args[1] == CL and "\n" not in src[a0:a1]:
            x = args[0]
            if b.ub(x) <= CLAMP:
                out.append(src[i:m.start()])
                inner = p1(x, {})  # nested clamps inside x
                out.append("(" + strip(inner) + ")")
                i = a1 + 1
                n += 1
                continue
        out.append(src[i:m.end()])
        i = m.end()
    stats["p1_clamps_removed"] = stats.get("p1_clamps_removed", 0) + n
    return "".join(out)

# ---------------------------------------------------------------- P2: vectorization
HEADER = re.compile(r"^\s*(if|else|for|while|do|switch)\b")
LABEL = re.compile(r"^\s*(case\b.*:|default\s*:)\s*$")
HAZARD = re.compile(r"\b(return|break|continue|discard|clip|abort)\b|\.Store\w*\s*\(|Interlocked\w*\s*\(|Barrier\w*\s*\(|\]\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|\.Append\s*\(|\.Consume\s*\(|\.IncrementCounter|\.DecrementCounter")
ASSIGN = re.compile(r"\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|(?:\+\+|--)\s*([A-Za-z_]\w*)|([A-Za-z_]\w*)\s*(?:\+\+|--)")
SW = "xyzw"

def code_of(line):
    i = line.find("//")
    return line if i < 0 else line[:i]

def guarded(s, pos):
    """True if the call at pos sits in a ?: branch or a right operand of &&/|| (at any paren level)."""
    stack = [[]]  # tokens seen at each open level: list of (kind)
    i = 0
    while i < pos:
        c = s[i]
        if c in "([":
            stack.append([])
        elif c in ")]":
            if len(stack) > 1:
                stack.pop()
        elif c == ",":
            stack[-1] = []
        elif c == "?":
            stack[-1].append("?")
        elif s.startswith("&&", i) or s.startswith("||", i):
            stack[-1].append("&")
            i += 1
        elif c == "=" and i + 1 < len(s) and s[i + 1] != "=" and (i == 0 or s[i - 1] not in "=!<>"):
            stack[-1] = []  # an assignment's right-hand side starts fresh
        i += 1
    return any(level for level in stack)

def ids_of(t):
    out = set()
    for m in re.finditer(r"[A-Za-z_]\w*", t):
        nxt = t[m.end():m.end() + 1]
        if nxt == "(" or m.group(0) in KW or re.fullmatch(r"\d", m.group(0)[0]):
            continue
        out.add(m.group(0))
    return out

def canon(L):
    a = L["arg"]
    m = re.fullmatch(r"(shifted|shifted_by)\((.*)\)", strip(a), re.S)
    if m and match_paren(strip(a), len(m.group(1))) == len(strip(a)) - 1:
        parts = split_top(m.group(2), ",")
        if len(parts) == 2:
            inner = canon(dict(L, arg=parts[1]))
            if inner and inner[0] in ("sh", "dw"):
                return ("wrap:" + m.group(1) + ":" + parts[0] + ":" + inner[0], inner[1], inner[2], False)
        return None
    if L["tmpl"]:
        p = split_top(a, "+")
        if len(p) != 2 or p[1] != "0":
            return None
        q = split_top(p[0], "*")
        if len(q) != 2 or q[1] != "4":
            return None
        idx = strip(q[0])
    else:
        q = split_top(strip(a), "<<")
        if len(q) != 2 or q[1] != "2u":
            return None
        idx = strip(q[0])
    k = 0
    p = split_top(idx, "+")
    if len(p) >= 2 and re.fullmatch(r"\d+u", p[-1]):
        k = int(p[-1][:-1])
        idx = strip(" + ".join(p[:-1]))
    q = split_top(idx, ">>")
    if len(q) == 2 and q[1] == "2u":
        base = strip(q[0])
        clamped = bool(re.fullmatch(r"min\(.*, 2147483584u\)", base, re.S)) and match_paren(base, 3) == len(base) - 1
        return ("sh", base, k, clamped)
    if "(" in idx and not re.fullmatch(r"[\w.\[\]]+", idx):
        # a computed dword index: still exact, its text is the key
        pass
    return ("dw", idx, k, False)

def addr(kind, base, j):
    if kind == "sh":
        e = f"(({base}) >> 2u)"
    else:
        e = f"({base})"
    if j:
        e = f"({e} + {j}u)"
    return f"({e} << 2u)"

def p2(src, stats, maxdist):
    bab = set(re.findall(r"(?<!RW)ByteAddressBuffer\s+([A-Za-z_]\w*)", src))
    rw = set(re.findall(r"RWByteAddressBuffer\s+([A-Za-z_]\w*)", src))
    lines = src.split("\n")
    depth = []
    d = 0
    for l in lines:
        depth.append(d)
        c = code_of(l)
        d += c.count("{") - c.count("}")
    nlines = len(lines)
    # classify lines
    def simple(i):
        c = code_of(lines[i]).strip()
        if not c.endswith(";") or c.count(";") != 1:
            return False
        if HEADER.match(c) or LABEL.match(c) or "{" in c or "}" in c:
            return False
        if depth[i] == 0 or c.startswith(("static ", "groupshared", "#", "return", "cbuffer", "struct")):
            return False
        # a statement under a brace-less header is conditional
        j = i - 1
        while j >= 0 and (not code_of(lines[j]).strip()):
            j -= 1
        if j >= 0:
            pc = code_of(lines[j]).strip()
            if HEADER.match(pc) and not pc.endswith(("{", ";", "}")):
                return False
            if pc.endswith(("&&", "||", "?", ":", ",", "(", "+", "-", "*", "=")):
                return False
        return True
    is_simple = [simple(i) for i in range(nlines)]
    hoists = {}  # line -> [decl]
    repl = {}  # line -> [(start, end, text)]
    vid = [0]
    # runs: for each depth level, consecutive region until depth drops below
    visited = [False] * nlines
    for start in range(nlines):
        if visited[start] or not is_simple[start]:
            continue
        D = depth[start]
        # build run: items are ("stmt", line) or ("other", line)
        items = []
        i = start
        while i < nlines and depth[i] >= D:
            c = code_of(lines[i])
            if depth[i] == D and is_simple[i]:
                visited[i] = True
                items.append(("stmt", i))
            elif depth[i] == D and LABEL.match(c.strip() or "x"):
                items.append(("cut", i))
            else:
                items.append(("other", i))
            # a closing brace that returns to below D ends the run
            if depth[i] == D and code_of(lines[i]).count("}") > code_of(lines[i]).count("{"):
                break
            i += 1
        process_run(items, lines, bab, rw, hoists, repl, stats, maxdist, vid)
    out = []
    for i, l in enumerate(lines):
        for h in hoists.get(i, []):
            ind = re.match(r"\s*", l).group(0)
            out.append(ind + h)
        if i in repl:
            for s0, s1, t in sorted(repl[i], key=lambda r: -r[0]):
                l = l[:s0] + t + l[s1:]
        out.append(l)
    return "\n".join(out)

def process_run(items, lines, bab, rw, hoists, repl, stats, maxdist, vid):
    # segment by hazards / cuts; position index per statement
    seg = []
    segs = [seg]
    for kind, i in items:
        c = code_of(lines[i])
        if kind == "cut" or HAZARD.search(c):
            if kind == "stmt" and not re.search(r"\b(return|break|continue|discard)\b", c):
                # the statement's own loads happen before its store: keep it as the last of this segment
                seg.append((kind, i))
            seg = []
            segs.append(seg)
            continue
        seg.append((kind, i))
    for seg in segs:
        do_segment(seg, lines, bab, rw, hoists, repl, stats, maxdist, vid)

def do_segment(seg, lines, bab, rw, hoists, repl, stats, maxdist, vid):
    members = {}  # key -> list of (pos, line, load, k)
    assigned_at = []  # pos -> set of assigned ids
    pos_line = []
    for kind, i in seg:
        c = code_of(lines[i])
        asg = set()
        for m in ASSIGN.finditer(c):
            asg.add(m.group(1) or m.group(2) or m.group(3))
        decl = re.match(r"\s*(?:[A-Za-z_]\w*\s+)+([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*=", c)
        if decl:
            asg.add(decl.group(1))
        pos = len(pos_line)
        pos_line.append(i)
        assigned_at.append(asg)
        if kind != "stmt":
            continue
        loads = find_loads(c)
        spans = [(L["r0"], L["end"]) for L in loads]
        for L in loads:
            stats["loads_seen"] = stats.get("loads_seen", 0) + 1
            recv = L["recv"]
            rname = re.match(r"[A-Za-z_]\w*", recv).group(0) if re.match(r"[A-Za-z_]\w*", recv) else ""
            if rname in rw or rname not in bab:
                continue
            if any(a <= L["r0"] and L["end"] <= b and (a, b) != (L["r0"], L["end"]) for a, b in spans):
                # nested inside another load's text: left to the outer one
                pass
            if guarded(c, L["r0"]):
                stats["loads_guarded"] = stats.get("loads_guarded", 0) + 1
                continue
            cn = canon(L)
            if cn is None:
                continue
            kindk, base, k, clamped = cn
            key = (recv, kindk, base)
            mem = dict(pos=pos, line=i, L=L, k=k, clamped=clamped, base=base, kk=k)
            if kindk.startswith("wrap:"):
                if not CHECKED:
                    continue
                key = (recv, "checked", kindk, base, 0)
            cy = carry_key(base) if CARRY and kindk == "sh" else None
            if cy:
                root, B, off, proven = cy
                tot = off + 4 * k
                key = (recv, "carry" if proven else "checked", root, B, tot % 4)
                mem["k"] = tot // 4
            members.setdefault(key, []).append(mem)
    taken = {}  # line -> list of spans already replaced
    # outer (longer) loads first so a load nested in another's text is not split
    keys = sorted(members, key=lambda kk: -max(len(m["L"]["recv"]) + len(m["L"]["arg"]) for m in members[kk]))
    for key in keys:
        ms = members[key]
        recv, kindk = key[0], key[1]
        base = key[2]
        kids = ids_of(recv) | ids_of(ms[0]["base"])
        # clusters: consecutive members with no assignment of kids in [first.pos, m.pos)
        clusters, cur = [], []
        cur_ids = set()
        for m in ms:
            m_ids = ids_of(recv) | ids_of(m["base"])
            if cur:
                first = cur[0]["pos"]
                bad = any((kids | cur_ids | m_ids) & assigned_at[p] for p in range(first, m["pos"]))
                if bad or (maxdist is not None and m["pos"] - first > maxdist):
                    clusters.append(cur)
                    cur = []
                    cur_ids = set()
            cur.append(m)
            cur_ids |= m_ids
        if cur:
            clusters.append(cur)
        for cl in clusters:
            offs = sorted({m["k"] for m in cl})
            if len(offs) < 2:
                continue
            clamped = cl[0]["clamped"]
            used = set()
            idx = 0
            while idx < len(offs):
                s = offs[idx]
                win = [o for o in offs if s <= o <= s + 3]
                if not clamped:
                    # contiguous only
                    c2 = [s]
                    while c2[-1] + 1 in win:
                        c2.append(c2[-1] + 1)
                    win = c2
                idx += len(win)
                if len(win) < 2:
                    continue
                wm = [m for m in cl if m["k"] in win]
                # drop members whose span overlaps one already replaced
                ok = []
                for m in wm:
                    L = m["L"]
                    if any(not (L["end"] <= a or b <= L["r0"]) for a, b in taken.get(m["line"], [])):
                        continue
                    ok.append(m)
                if len({m["k"] for m in ok}) < 2:
                    continue
                lo, hi = min(m["k"] for m in ok), max(m["k"] for m in ok)
                n = hi - lo + 1
                first = min(ok, key=lambda m: m["pos"])
                if kindk == "checked":
                    # the lowest member must be first met (its address names the read); every member's own
                    # address is compared at run time, and the scalar reads stay as the other branch
                    anc = [m for m in ok if m["k"] == lo and m["pos"] == first["pos"]]
                    if not anc:
                        continue
                    a0 = anc[0]
                    lanes = {}
                    for m in ok:
                        lanes.setdefault(m["k"] - lo, m)
                    def ba(m):
                        return "(" + strip(m["L"]["arg"]) + ")"
                    conds = [f"{ba(m)} == ({ba(a0)} + {4 * j}u)" for j, m in sorted(lanes.items()) if j]
                    fb = ", ".join((recv + (".Load<uint>(" if lanes[j]["L"]["tmpl"] else ".Load(") + lanes[j]["L"]["arg"] + ")") if j in lanes else "0u" for j in range(n))
                    vid[0] += 1
                    name = f"_vl{vid[0]}"
                    hoists.setdefault(first["line"], []).append(
                        f"uint{n} {name}; [branch] if ({' && '.join(conds)}) {{ {name} = {recv}.Load{n}({ba(a0)}); }} "
                        f"else {{ {name} = uint{n}({fb}); }}")
                    for m in ok:
                        L = m["L"]
                        repl.setdefault(m["line"], []).append((L["r0"], L["end"], f"{name}.{SW[m['k'] - lo]}"))
                        taken.setdefault(m["line"], []).append((L["r0"], L["end"]))
                    stats["checked_vec"] = stats.get("checked_vec", 0) + 1
                    stats["checked_members"] = stats.get("checked_members", 0) + len(ok)
                    continue
                if kindk == "carry":
                    # the hoisted read is the lowest member's own address: it must be the first one met
                    anc = [m for m in ok if m["k"] == lo and m["pos"] == first["pos"]]
                    if not anc or any(kids_assigned(assigned_at, ids_of(anc[0]["base"]), first["pos"], m["pos"]) for m in ok):
                        continue
                    a_text = addr("sh", anc[0]["base"], anc[0]["kk"])
                    stats["carry_vec"] = stats.get("carry_vec", 0) + 1
                else:
                    a_text = addr(kindk, base, lo)
                vid[0] += 1
                name = f"_vl{vid[0]}"
                hoists.setdefault(first["line"], []).append(
                    f"uint{n} {name} = {recv}.Load{n}({a_text});")
                for m in ok:
                    L = m["L"]
                    repl.setdefault(m["line"], []).append((L["r0"], L["end"], f"{name}.{SW[m['k'] - lo]}"))
                    taken.setdefault(m["line"], []).append((L["r0"], L["end"]))
                stats["vec_loads"] = stats.get("vec_loads", 0) + 1
                stats["vec_members"] = stats.get("vec_members", 0) + len(ok)
                stats[f"vec_x{n}"] = stats.get(f"vec_x{n}", 0) + 1

def kids_assigned(assigned_at, ids, a, b):
    return any(ids & assigned_at[p] for p in range(a, b))

BOUNDS = [None]

def carry_key(base):
    """`min(((S < B) ? X : S), C)` with S = X + B, X = root + const: (root, B, const) when the merged
    read is provably the same as each original (B <= 2^31 by the host contract, root + const + 64 < 2^32)."""
    b = BOUNDS[0]
    m = re.fullmatch(r"min\((.*), 2147483584u\)", base, re.S)
    clamped = bool(m) and match_paren(base, 3) == len(base) - 1
    inner = m.group(1) if clamped else base
    m = re.fullmatch(r"\((\w+) < (\w+)\) \? (\w+) : (\w+)", strip(inner))
    if not m or m.group(1) != m.group(4):
        return None
    S, B, X = m.group(1), m.group(2), m.group(3)
    if S not in b.defs:
        return None
    sp = sorted(strip(t) for t in split_top(strip(b.defs[S]), "+"))
    if sp != sorted([X, B]):
        return None
    root, off = X, 0
    for _ in range(8):
        if root in b.defs:
            p = split_top(strip(b.defs[root]), "+")
            if len(p) == 2 and num(p[1]) is not None:
                off += num(p[1]); root = strip(p[0]); continue
            if len(p) == 2 and num(p[0]) is not None:
                off += num(p[0]); root = strip(p[1]); continue
        break
    if num(root) is not None:
        off += num(root); root = "0u"
    proven = clamped and b.ub(B) <= 2**31 and b.ub(root) + off + 64 < 2**32
    if not proven and not CHECKED:
        return None
    return (root, B, off, proven)

def run(src, do_p1=True, do_p2=True, maxdist=None):
    stats = {}
    if do_p1:
        src = p1(src, stats)
    if do_p2:
        BOUNDS[0] = Bounds(src)
        src = p2(src, stats, maxdist)
    return src, stats

if __name__ == "__main__":
    a = sys.argv[1:]
    md = None
    if "--maxdist" in a:
        md = int(a[a.index("--maxdist") + 1])
    src = open(a[0]).read()
    if "--checked" in a:
        CHECKED = True
    if "--no-carry" in a:
        CARRY = False
    out, st = run(src, "--no-p1" not in a, "--no-p2" not in a, md)
    open(a[1], "w").write(out)
    print(json.dumps(st))
