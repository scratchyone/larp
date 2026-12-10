#!/usr/bin/env python3
"""Static metrics of a DXIL container: instruction count, raw-load count by lane mask,
clamp count (UMin against 0x7fffffc0), and a live-register proxy (the maximum number of
32-bit SSA values live at once in main, from a backward liveness pass over the IR)."""
import json, os, re, subprocess, sys
from collections import Counter, defaultdict

DXC = os.environ.get("DXC", "dxc")

def disasm(path):
    env = dict(os.environ)
    return subprocess.run([DXC, "-dumpbin", path], capture_output=True, text=True, env=env, check=True).stdout

VAL = re.compile(r"%([\w.]+)")
LABEL = re.compile(r"^(?:; <label>:(\d+)|([\w.]+):)")

def width(ty):
    ty = ty.strip()
    if ty == "i1" or ty.startswith("%dx.types.ResRet") or ty.startswith("%dx.types.CBufRet") or ty == "void":
        return 0
    if ty in ("i64", "double"):
        return 2
    if ty == "half" or ty == "i16":
        return 1
    return 1

def parse_main(text):
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("define void @main"))
    blocks, order, cur = {}, [], "entry"
    blocks[cur] = []
    order.append(cur)
    for l in lines[start + 1:]:
        if l.startswith("}"):
            break
        m = LABEL.match(l)
        if m:
            cur = m.group(1) or m.group(2)
            blocks[cur] = []
            order.append(cur)
            continue
        s = l.split(";", 1)[0].rstrip() if not l.strip().startswith("%") or '";' not in l else l.rstrip()
        s = re.sub(r"\s*;.*$", "", l).rstrip()
        if s.strip():
            blocks[cur].append(s.strip())
    return blocks, order

def analyse(text):
    blocks, order = parse_main(text)
    defs_w = {}
    succ = defaultdict(list)
    phis = defaultdict(list)  # block -> [(def, [(val, pred)])]
    body = {}
    inst = 0
    for b in order:
        items = []
        for s in blocks[b]:
            inst += 1
            d = None
            m = re.match(r"%([\w.]+) = (.*)$", s)
            rhs = s
            if m:
                d, rhs = m.group(1), m.group(2)
                ty = None
                mm = re.match(r"(?:call|phi|load|alloca|select|extractvalue|bitcast|zext|sext|trunc|fptoui|fptosi|uitofp|sitofp|fpext|fptrunc|getelementptr|icmp|fcmp|insertelement|extractelement|shufflevector)\b", rhs)
                if rhs.startswith("phi "):
                    ty = rhs.split()[1]
                elif rhs.startswith("call "):
                    ty = rhs.split()[1]
                elif rhs.startswith(("icmp", "fcmp")):
                    ty = "i1"
                elif rhs.startswith("extractvalue"):
                    tm = re.match(r"extractvalue (%[\w.]+|\{[^}]*\}) ", rhs)
                    ty = "i32"
                    if tm and "f16" in tm.group(1) or "half" in rhs.split(",")[0]:
                        ty = "half"
                elif rhs.startswith(("select",)):
                    ty = rhs.split()[2] if rhs.split()[1] == "i1" else rhs.split()[1]
                    parts = rhs.split(",")
                    ty = parts[1].strip().split()[0]
                elif rhs.startswith(("bitcast", "zext", "sext", "trunc", "fptoui", "fptosi", "uitofp", "sitofp", "fpext", "fptrunc")):
                    ty = rhs.split(" to ")[-1].strip().split()[0]
                elif rhs.startswith(("alloca", "getelementptr")):
                    ty = "void"
                elif rhs.startswith("load"):
                    ty = rhs.split()[1].rstrip(",")
                else:
                    toks = rhs.split()
                    k = 1
                    while k < len(toks) and toks[k] in ("nuw", "nsw", "exact", "fast", "nnan", "ninf", "nsz", "arcp"):
                        k += 1
                    ty = toks[k] if k < len(toks) else "i32"
                defs_w[d] = width(ty)
            if rhs.startswith("phi "):
                inc = re.findall(r"\[\s*([^,\]]+),\s*%([\w.]+)\s*\]", rhs)
                phis[b].append((d, [(v.strip().lstrip("%") if v.strip().startswith("%") else None, p) for v, p in inc]))
                continue
            if s.startswith("br ") or s.startswith("switch "):
                for t in re.findall(r"label %([\w.]+)", s):
                    succ[b].append(t)
            uses = [u for u in VAL.findall(rhs) if not u.startswith("dx.") and u not in ("dx",)]
            uses = [u for u in uses if not re.match(r"^dx\.types", u)]
            items.append((d, uses))
        body[b] = items
    alln = set(defs_w)
    for b in body:
        body[b] = [(d, [u for u in us if u in alln]) for d, us in body[b]]
    phi_uses_from = defaultdict(set)  # pred -> values used by phis in successors
    for b, plist in phis.items():
        for d, inc in plist:
            for v, p in inc:
                if v and v in alln:
                    phi_uses_from[p].add(v)
    gen, kill = {}, {}
    for b in order:
        g, k = set(), set()
        for d, us in body[b]:
            for u in us:
                if u not in k:
                    g.add(u)
            if d:
                k.add(d)
        for d, _ in phis[b]:
            k.add(d)
        gen[b], kill[b] = g, k
    live_in = {b: set() for b in order}
    live_out = {b: set() for b in order}
    changed = True
    while changed:
        changed = False
        for b in reversed(order):
            out = set(phi_uses_from[b])
            for s in succ[b]:
                out |= live_in[s] - {d for d, _ in phis[s]}
            inn = gen[b] | (out - kill[b])
            inn |= {d for d, _ in phis[b]}
            if out != live_out[b] or inn != live_in[b]:
                live_out[b], live_in[b] = out, inn
                changed = True
    w = lambda S: sum(defs_w.get(v, 1) for v in S)
    peak = 0
    for b in order:
        live = set(live_out[b])
        peak = max(peak, w(live))
        for d, us in reversed(body[b]):
            if d:
                live.discard(d)
            live |= set(us)
            peak = max(peak, w(live))
    return inst, peak

def metrics(path):
    text = disasm(path)
    raw = Counter()
    for m in re.finditer(r"@dx\.op\.rawBufferLoad\.\w+\(i32 139, [^)]*?, i8 (\d+), i32 (\d+)\)", text):
        raw[int(m.group(1))] += 1
    rawst = len(re.findall(r"@dx\.op\.rawBufferStore\.\w+\(i32 140", text))
    umin = len(re.findall(r"@dx\.op\.binary\.i32\(i32 40,", text))
    clamps = len(re.findall(r"@dx\.op\.binary\.i32\(i32 40, i32 %?[\w.]+, i32 2147483584\)", text))
    inst, peak = analyse(text)
    dw = sum(bin(k).count("1") * v for k, v in raw.items())
    return {
        "inst": inst,
        "raw_loads": sum(raw.values()),
        "raw_load_dwords": dw,
        "raw_x1": raw.get(1, 0),
        "raw_vec": sum(v for k, v in raw.items() if k != 1),
        "raw_stores": rawst,
        "umin": umin,
        "clamps": clamps,
        "live_peak": peak,
        "bytes": os.path.getsize(path),
    }

if __name__ == "__main__":
    out = {}
    for p in sys.argv[1:]:
        out[os.path.basename(p)] = metrics(p)
    json.dump(out, sys.stdout, indent=1)
