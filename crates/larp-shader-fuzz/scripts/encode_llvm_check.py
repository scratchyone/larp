#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-check encode-llvm-check output with LLVM's AMDGPU disassembler.

usage: encode_llvm_check.py <dir from encode-llvm-check> [llvm bin suffix, e.g. -18, or - for none] [mcpu] [skip list]

Assembles <dir>/llvm-w32.s and llvm-w64.s (wave32/wave64 cases, with the
matching -mattr=+wavefrontsize32/64) (every case's dwords under its own label) with
llvm-mc, disassembles the object with llvm-objdump --mcpu=gfx1030, and
checks per case that LLVM decodes exactly the case's dwords as ONE
instruction (same length) with the same opcode name as larp (LLVM's
_e32/_e64/_sdwa/_dpp/_dpp8 suffixes stripped). Writes <dir>/mismatches.tsv
and prints counts by kind, encoding and form.
"""
import collections, re, subprocess, sys

d = sys.argv[1]
sfx = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else ""
cpu = sys.argv[3] if len(sys.argv) > 3 else "gfx1030"

cases = {}
order = []
for line in open(f"{d}/cases.tsv"):
    cid, enc, form, name, w64, words, text = line.rstrip("\n").split("\t", 6)
    cases[cid] = (enc, form, name, [int(w, 16) for w in words.split()], text)
    order.append(cid)

outs = []
for wave, attr in (("w32", "+wavefrontsize32"), ("w64", "+wavefrontsize64")):
    subprocess.run([f"llvm-mc{sfx}", "-triple=amdgcn-amd-amdhsa", f"-mcpu={cpu}", f"-mattr={attr}",
                    "-filetype=obj", f"{d}/llvm-{wave}.s", "-o", f"{d}/llvm-{wave}.o"], check=True)
    outs.append(subprocess.run([f"llvm-objdump{sfx}", "-d", f"--mcpu={cpu}", f"--mattr={attr}",
                                f"{d}/llvm-{wave}.o"], capture_output=True, text=True, check=True).stdout)
got = collections.defaultdict(list)
cur = None
for line in "\n".join(outs).splitlines():
    m = re.match(r"[0-9a-f]+ <case_(\d+)>:", line)
    if m:
        cur = m.group(1)
        continue
    m = re.match(r"\s+(.*?)\s*// [0-9A-F]+: ([0-9A-F]+(?: [0-9A-F]{8})*)", line)
    if m and cur is not None:
        got[cur].append((m.group(1), [int(w, 16) for w in m.group(2).split()]))

# Opcodes GFX10.3 renamed (the legacy MAD/MAC became fused): LLVM's gfx1030
# name for larp's. Counted as "renamed", not as a mismatch.
RENAMED = {"v_mac_legacy_f32": "v_fmac_legacy_f32", "v_mad_legacy_f32": "v_fma_legacy_f32"}

def base(n):
    return re.sub(r"_(e32|e64|sdwa|dpp8|dpp)$", "", n)

kinds = collections.Counter()
by = collections.Counter()
ops_total, ops_bad, ops_name = set(), set(), collections.defaultdict(set)
mism = []
per_op = collections.defaultdict(lambda: [0, 0])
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
    elif cpu == "gfx1030" and RENAMED.get(name) == base(first):
        kind = "renamed"
    elif base(first) != name:
        kind = "name"
        ops_name[(enc, name)].add(base(first))
    else:
        kind = "ok"
    kinds[kind] += 1
    per_op[(enc, name)][0] += 1
    per_op[(enc, name)][1] += kind == "ok"
    if kind not in ("ok", "renamed"):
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
with open(f"{d}/per_opcode_{cpu}.tsv", "w") as f:
    for (e, n), (c, ok) in sorted(per_op.items()):
        f.write(f"{e}\t{n}\t{c}\t{ok}\n")
unknown = [k for k, (c, ok) in per_op.items() if ok == 0 and k[1] not in RENAMED]
print(f"opcodes LLVM {cpu} never accepts: {len(unknown)}")
print(f"cases {len(order)}  ok {kinds['ok']}  " + "  ".join(f"{k} {v}" for k, v in sorted(kinds.items()) if k != "ok"))
if len(sys.argv) > 4:
    # Optional: a file of "<encoding>\t<name>" lines to leave out (opcodes
    # known not to exist on this target); report the rest.
    skip = {tuple(l.rstrip("\n").split("\t")) for l in open(sys.argv[4]) if l.strip()}
    rest = collections.Counter(m.split("\t")[0] for m in mism if (m.split("\t")[2], m.split("\t")[4]) not in skip)
    print(f"excluding {len(skip)} listed opcodes: mismatches " + "  ".join(f"{k} {v}" for k, v in sorted(rest.items())))
print(f"opcodes {len(ops_total)}  clean {len(ops_total - ops_bad)}  with any mismatch {len(ops_bad)}  name mismatch {len(ops_name)}")
for (k, e, f), n in sorted(by.items(), key=lambda x: -x[1]):
    print(f"  {k:13s} {e:8s} {f:6s} {n}")
