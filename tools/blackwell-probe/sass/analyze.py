#!/usr/bin/env python3
"""SASS facts per program from blackwell-probe --cache-dir blobs + probe JSON.
usage: analyze.py NVDISASM OUT_CSV SET=CACHE_DIR[:JSON_FILE_OR_DIR] ...
Writes one row per (set, file). Listings stay in ./sass/<set>/ (game-derived: never to Drive)."""
import collections, glob, json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import programs

NV, OUT = sys.argv[1], sys.argv[2]
STAGE = {"Cs": "MEDIA", "Ms": "MESH", "Ps": "PIXEL", "Vs": "VERTEX"}
CLS = [
    ("spill", r"LDL|STL"),
    ("const_load", r"LDC|LDCU|ULDC"),
    ("uniform", r"U[A-Z0-9]+|R2UR|S2UR|VOTEU|UBLKCP|UTMALDG"),
    ("global_load", r"LDG|LD|ATOMG|ATOM|RED|REDG|LDGSTS|CCTL"),
    ("texture", r"TEX|TLD|TLD4|TXQ|TMML|TXD|SULD|SUST|SUATOM|SURED"),
    ("shared", r"LDS|STS|ATOMS|LDSM"),
    ("store", r"STG|ST"),
    ("io", r"ALD|AST|IPA|OUT|ISBERD|ISBEWR|PIXLD|AL2P|ATTR|LDTRAM|S2RFI"),
    ("fp32", r"FFMA|FMUL|FADD|FMNMX|FSEL|FSET|FSETP|FCHK|FSWZADD|FRND|MUFU|F2F|FFMA32I|FMUL32I|FADD32I|F2FP|FMNMX3|FADD2|FFMA2|FMUL2|FHADD|FHFMA"),
    ("fp16", r"HFMA2|HADD2|HMUL2|HMNMX2|HSET2|HSETP2"),
    ("int_addr", r"IMAD|IADD3|IADD|LEA|SHF|SHL|SHR|LOP3|LOP|ISETP|IABS|IMNMX|VIMNMX|VIMNMX3|SEL|PRMT|BFE|BFI|BMSK|BREV|POPC|FLO|IMUL|ISCADD|I2F|F2I|I2I|I2FP|F2IP|IDP|IDP4A|VIADD|VIADDMNMX|IADD32I|IMAD32I|LOP32I|BITEXTRACT"),
    ("branch_pred", r"BRA|BRX|JMP|JMX|BSSY|BSYNC|WARPSYNC|EXIT|CALL|RET|BREAK|BMOV|PLOP3|P2R|R2P|PSETP|KILL|BPT|NANOSLEEP|YIELD|ELECT|ACQBULK"),
    ("cross_lane", r"SHFL|MATCH|REDUX|VOTE|BAR|MEMBAR|FENCE|ERRBAR|DEPBAR"),
    ("move", r"MOV|MOV32I|S2R|CS2R|S2UR_|CS2UR"),
]
CRE = [(n, re.compile(rf"^(?:{p})$")) for n, p in CLS]
LINE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_]*)([^;]*);")


def cls(op):
    for n, r in CRE:
        if r.match(op):
            return n
    return "other"


def disasm(prog):
    import struct
    p = "/tmp/_an.bin"
    c = prog[8:]
    open(p, "wb").write(c)
    r = subprocess.run([NV, "-b", "SM120", p], capture_output=True, text=True)
    if r.returncode == 0:
        return r.stdout
    # nvdisasm refuses some newer section types: disassemble the code section (type 1) raw
    head = r.stdout.splitlines()[0] if r.stdout else ""
    nsec = struct.unpack_from("<H", c, 8)[0]
    code, regs = None, None
    for i in range(nsec):
        t, size, off = struct.unpack_from("<3I", c, 0x20 + 0x20 * i)
        if t == 1:
            code = c[off:off + size]
        elif t == 3 and size >= 4:
            regs = struct.unpack_from("<I", c, off)[0]
    if code is None:
        return ""
    open(p, "wb").write(code)
    raw = subprocess.run([NV, "-b", "SM120", p], capture_output=True, text=True).stdout
    return f"{head}\n\tRegister count={regs}\n(raw code section)\n{raw}"


def parse(text):
    hdr = text.splitlines()[0] if text else ""
    regs = re.search(r"Register count=(\d+)", text)
    ins = []
    for m in LINE.finditer(text):
        a, pred, op, rest = int(m.group(1), 16), m.group(2) or "", m.group(3), m.group(4)
        ins.append((a, pred.strip(), op, rest))
    # drop trailing NOP padding and the self-loop after the last EXIT
    while ins and ins[-1][2] == "NOP":
        ins.pop()
    if ins and ins[-1][2] == "BRA" and re.search(r"0x([0-9a-f]+)", ins[-1][3]) and int(re.search(r"0x([0-9a-f]+)", ins[-1][3]).group(1), 16) == ins[-1][0]:
        ins.pop()
    return hdr, int(regs.group(1)) if regs else None, ins


def loops(ins):
    rs = []
    for a, _, op, rest in ins:
        if op in ("BRA", "JMP"):
            t = re.search(r"0x([0-9a-f]+)", rest)
            if t and int(t.group(1), 16) < a:
                rs.append((int(t.group(1), 16), a))
    return rs


def load_json(path):
    rows = {}
    files = [path] if os.path.isfile(path) else glob.glob(os.path.join(path, "*.json"))
    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for r in d.get("rows", []):
            k = os.path.basename(r["file"])
            if r.get("regs") is not None or k not in rows:
                rows[k] = r
    return rows


out = []
for spec in sys.argv[3:]:
    name, rest = spec.split("=", 1)
    cdir, _, jpath = rest.partition(":")
    J = load_json(jpath) if jpath else {}
    os.makedirs(f"sass/{name}", exist_ok=True)
    keys = sorted(set([f[: -len(".vkcache")] for f in os.listdir(cdir) if f.endswith(".vkcache")]) | set(J))
    for key in keys:
        st = key.split(".")[1] if key.count(".") >= 2 else ""
        want = STAGE.get(st)
        row = dict(set=name, file=key, cidx=key.split(".")[0], stage=st)
        j = J.get(key, {})
        for k in ("regs", "spill_bytes", "binary_bytes", "warps_per_sm", "occupancy_pct", "limiter", "threads", "groupshared_bytes", "error"):
            v = j.get(k)
            row["probe_" + k] = "x".join(map(str, v)) if isinstance(v, list) else v
        st_ = j.get("stats", {})
        lm = st_.get("Local Memory Size")
        row["probe_local_mem_low"] = (lm - (1 << 36)) if isinstance(lm, int) and lm >= (1 << 36) else lm
        cp = os.path.join(cdir, key + ".vkcache")
        text = ""
        if os.path.exists(cp):
            for p in programs(open(cp, "rb").read()):
                t = disasm(p)
                if want and f" {want} " in (t.splitlines()[0] + " " if t else ""):
                    text = t
                    break
        hdr, regs, ins = parse(text) if text else ("", None, [])
        if text:
            open(f"sass/{name}/{key}.sass", "w").write(text)
        lp = loops(ins)
        inloop = [i for i in ins if any(s <= i[0] <= e for s, e in lp)]
        c = collections.Counter(cls(op) for _, _, op, _ in ins)
        cl = collections.Counter(cls(op) for _, _, op, _ in inloop)
        row.update(sass_found=bool(ins), sass_regs=regs, sass_insts=len(ins),
                   predicated=sum(1 for i in ins if i[1]), loops=len(lp), insts_in_loops=len(inloop))
        for n, _ in CLS:
            row[n] = c.get(n, 0)
        row["other"] = c.get("other", 0)
        for n in ("global_load", "texture", "const_load", "uniform", "int_addr", "fp32", "spill"):
            row["loop_" + n] = cl.get(n, 0)
        sv = 0
        for _, pred, op, rest in ins:
            k = cls(op)
            if k in ("uniform", "const_load", "branch_pred", "global_load", "texture", "shared", "store", "io", "spill", "cross_lane") or op in ("S2R", "CS2R", "NOP"):
                continue
            parts = [x.strip() for x in rest.split(",")]
            if len(parts) < 2 or not re.match(r"^R\d+", parts[0]):
                continue
            src = ",".join(parts[1:])
            if re.search(r"(?<![U\w])R\d+", src) or "SR_" in src:
                continue
            if re.search(r"\bUR\d+|c\[", src):
                sv += 1
        row["scalar_in_vector"] = sv
        row["ldg_strong"] = sum(1 for _, _, op, r in ins if op == "LDG" and ".STRONG" in r)
        row["r2ur"] = sum(1 for _, _, op, _ in ins if op == "R2UR")
        row["top_other"] = " ".join(f"{k}:{v}" for k, v in collections.Counter(op for _, _, op, _ in ins if cls(op) == "other").most_common(6))
        out.append(row)
        print(name, key, row["sass_insts"], regs, file=sys.stderr)

import csv
cols = list(out[0].keys())
for r in out:
    for k in r:
        if k not in cols:
            cols.append(k)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(out)
