#!/usr/bin/env python3
"""Cross-check encode-llvm-check output with LLVM's AMDGPU disassembler.

usage: encode_llvm_check.py <dir from encode-llvm-check> [llvm bin suffix, e.g. -18] [mcpu]

Assembles <dir>/llvm.s (every case's dwords under its own label) with
llvm-mc, disassembles the object with llvm-objdump --mcpu=gfx1030, and
checks per case that LLVM decodes exactly the case's dwords as ONE
instruction (same length) with the same opcode name as larp (LLVM's
_e32/_e64/_sdwa/_dpp/_dpp8 suffixes stripped). Writes <dir>/mismatches.tsv
and prints counts by kind, encoding and form.
"""
import collections, re, subprocess, sys

d = sys.argv[1]
sfx = sys.argv[2] if len(sys.argv) > 2 else ""
cpu = sys.argv[3] if len(sys.argv) > 3 else "gfx1030"

cases = {}
order = []
for line in open(f"{d}/cases.tsv"):
    cid, enc, form, name, w64, words, text = line.rstrip("\n").split("\t", 6)
    cases[cid] = (enc, form, name, [int(w, 16) for w in words.split()], text)
    order.append(cid)

subprocess.run([f"llvm-mc{sfx}", "-triple=amdgcn-amd-amdhsa", f"-mcpu={cpu}", "-filetype=obj",
                f"{d}/llvm.s", "-o", f"{d}/llvm.o"], check=True)
p = subprocess.run([f"llvm-objdump{sfx}", "-d", f"--mcpu={cpu}", f"{d}/llvm.o"],
                   capture_output=True, text=True, check=True)
got = collections.defaultdict(list)
cur = None
for line in p.stdout.splitlines():
    m = re.match(r"[0-9a-f]+ <case_(\d+)>:", line)
    if m:
        cur = m.group(1)
        continue
    m = re.match(r"\s+(.*?)\s*// [0-9A-F]+: ([0-9A-F ]+)$", line)
    if m and cur is not None:
        got[cur].append((m.group(1), [int(w, 16) for w in m.group(2).split()]))

def base(n):
    return re.sub(r"_(e32|e64|sdwa|dpp8|dpp)$", "", n)

kinds = collections.Counter()
by = collections.Counter()
ops_total, ops_bad, ops_name = set(), set(), collections.defaultdict(set)
mism = []
for cid in order:
    enc, form, name, words, text = cases[cid]
    ops_total.add((enc, name))
    g = got.get(cid, [])
    first = g[0][0].split()[0] if g else ""
    if not g or first == ".long" or "<unknown>" in first:
        kind = "llvm_invalid"
    elif len(g) != 1 and sum(len(x[1]) for x in g) == len(words):
        kind = "llvm_shorter"
    elif g[0][1] != words:
        kind = "llvm_longer" if len(g[0][1]) > len(words) else "llvm_shorter"
    elif base(first) != name:
        kind = "name"
        ops_name[(enc, name)].add(base(first))
    else:
        kind = "ok"
    kinds[kind] += 1
    if kind != "ok":
        by[(kind, enc, form)] += 1
        ops_bad.add((enc, name))
        mism.append("\t".join([kind, cid, enc, form, name, " ".join(f"{w:08x}" for w in words), text,
                               " | ".join(x[0] for x in g)]))

with open(f"{d}/mismatches.tsv", "w") as f:
    f.write("kind\tid\tencoding\tform\tlarp_name\twords\tlarp_text\tllvm_text\n")
    f.write("\n".join(mism) + "\n")
with open(f"{d}/name_mismatches.tsv", "w") as f:
    for (e, n), s in sorted(ops_name.items(), key=lambda x: (x[0][0], x[0][1])):
        f.write(f"{e}\t{n}\t{','.join(sorted(s))}\n")
print(f"cases {len(order)}  ok {kinds['ok']}  " + "  ".join(f"{k} {v}" for k, v in sorted(kinds.items()) if k != "ok"))
print(f"opcodes {len(ops_total)}  clean {len(ops_total - ops_bad)}  with any mismatch {len(ops_bad)}  name mismatch {len(ops_name)}")
for (k, e, f), n in sorted(by.items(), key=lambda x: -x[1]):
    print(f"  {k:13s} {e:8s} {f:6s} {n}")
