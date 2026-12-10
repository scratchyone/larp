#!/usr/bin/env python3
"""T3c: instruction-kind diff of candidate vs reference DXIL.

shrink_diff.py <probe.tsv> <dump-dir> [kinds]   (DXC=path to dxc)
Disassembles <i>.ref.dxil / <i>.cand.dxil with dxc -dumpbin, counts the instructions of
every function body by kind (llvm opcode, dx.op name, cast/cmp predicate), and prints the
totals, Σins^1.12 and the per-kind delta (candidate - reference) over the emitted set,
optionally restricted to the rows whose kind column is in [kinds] (comma list).
Counts only; nothing from the shaders is printed.
"""
import collections, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

DXC = os.environ.get("DXC", "dxc")
INST = re.compile(r"^\s+(?:%[\w.]+ = )?(\w+)(.*)$")
CALL = re.compile(r"@(dx\.op\.\w+)")


def hist(path):
    out = subprocess.run([DXC, "-dumpbin", path], capture_output=True, text=True).stdout
    h = collections.Counter()
    infn = False
    for line in out.splitlines():
        if line.startswith("define "):
            infn = True
            continue
        if infn and line.startswith("}"):
            infn = False
            continue
        if not infn:
            continue
        m = INST.match(line)
        if not m or line.strip().endswith(":") or line.strip().startswith(";"):
            continue
        op, rest = m.group(1), m.group(2)
        if op == "call":
            c = CALL.search(rest)
            op = c.group(1) if c else "call"
            if op.startswith("dx.op."):
                k = re.search(r"i32 (\d+),", rest)
                op = f"{op}({k.group(1)})" if k else op
        elif op in ("fcmp", "icmp"):
            op = op + " " + rest.split()[0]
        elif op in ("bitcast", "zext", "sext", "trunc", "fptoui", "fptosi", "uitofp", "sitofp", "fpext", "fptrunc"):
            t = re.search(r"^\s*(\S+) .* to (\S+)", rest)
            op = f"{op} {t.group(1)}->{t.group(2)}" if t else op
        elif op in ("fadd", "fsub", "fmul", "fdiv", "add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "select", "phi", "extractvalue"):
            pass
        h[op] += 1
    return h


def main():
    tsv, d = sys.argv[1], sys.argv[2]
    kinds = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    rows = []
    for line in open(tsv):
        f = line.rstrip("\n").split("\t")
        if f[0] == "i" or len(f) < 3:
            continue
        if kinds and f[2] not in kinds:
            continue
        i = f[0]
        if os.path.exists(f"{d}/{i}.cand.dxil"):
            rows.append((i, f[1], f[2]))

    def one(r):
        i = r[0]
        return r, hist(f"{d}/{i}.ref.dxil"), hist(f"{d}/{i}.cand.dxil")

    with ThreadPoolExecutor(int(os.environ.get("J", "4"))) as ex:
        res = list(ex.map(one, rows))
    tot_r = collections.Counter()
    tot_c = collections.Counter()
    by_stage = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, 0, 0, 0])
    per = []
    for (i, st, kind), hr, hc in res:
        nr, nc = sum(hr.values()), sum(hc.values())
        tot_r += hr
        tot_c += hc
        s = by_stage[st]
        s[0] += nr; s[1] += nc; s[2] += nr ** 1.12; s[3] += nc ** 1.12
        s[4] += 1; s[5] += nc < nr; s[6] += nc > nr
        per.append((nc - nr, i, st, nr, nc))
    print("stage n ref cand ratio cost_ratio smaller bigger")
    allv = [0, 0, 0.0, 0.0, 0, 0, 0]
    for st, s in sorted(by_stage.items()):
        allv = [a + b for a, b in zip(allv, s)]
        print(st, s[4], s[0], s[1], f"{s[1]/max(s[0],1):.4f}", f"{s[3]/max(s[2],1):.4f}", s[5], s[6])
    s = allv
    print("all", s[4], s[0], s[1], f"{s[1]/max(s[0],1):.4f}", f"{s[3]/max(s[2],1):.4f}", s[5], s[6])
    print("\nkind delta(cand-ref) ref cand")
    keys = set(tot_r) | set(tot_c)
    for k in sorted(keys, key=lambda k: -abs(tot_c[k] - tot_r[k]))[:40]:
        if tot_c[k] != tot_r[k]:
            print(f"{k}\t{tot_c[k]-tot_r[k]:+d}\t{tot_r[k]}\t{tot_c[k]}")
    print("\nworst per shader (delta i stage ref cand)")
    for p in sorted(per, reverse=True)[:15]:
        print(*p)
    print("best")
    for p in sorted(per)[:10]:
        print(*p)


if __name__ == "__main__":
    main()
