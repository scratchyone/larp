#!/usr/bin/env python3
"""collapse.py <pipelines.csv> <dxil sha256 list> <count.csv>

How many pipeline compiles disappear if pipelines are keyed by the bytes of their stages'
translations (DXIL) instead of by their containers: the same state with byte-identical
DXIL per stage is the same host pipeline. Compile cost proxy: sum over stages of
DXIL instructions ^ 1.12 (HOME-2559's fit)."""
import csv, sys
from collections import defaultdict

sha = {}
for line in open(sys.argv[2]):
    h, f = line.split()
    sha[int(f.split('/')[-1].split('.')[0])] = h
ins = {int(r['i']): int(r['ins']) for r in csv.DictReader(open(sys.argv[3])) if r['ins'].isdigit()}
by_kind = defaultdict(lambda: [set(), set(), 0.0, {}, 0])
for r in csv.DictReader(open(sys.argv[1])):
    sh = r['shaders'].split()
    kind = 'compute' if any(s.startswith('compute:') for s in sh) else 'mesh' if any(s.startswith('mesh:') for s in sh) else 'vertex' if any(s.startswith('vertex:') for s in sh) else 'other'
    idx = [s.split(':') for s in sh]
    if any(i == '?' or int(i) not in sha for _, i in idx):
        by_kind[kind][4] += 1
        continue
    a = (tuple((st, int(i)) for st, i in idx), r['state'])
    b = (tuple((st, sha[int(i)]) for st, i in idx), r['state'])
    k = by_kind[kind]
    c = sum(ins.get(int(i), 0) ** 1.12 for _, i in idx)
    if a not in k[0]:
        k[0].add(a)
        k[2] += c
    if b not in k[3]:
        k[3][b] = c
    k[1].add(b)
tot = [0, 0, 0.0, 0.0]
for kind, (a, b, ca, cb, skipped) in sorted(by_kind.items()):
    cbs = sum(cb.values())
    print(f"{kind}: {len(a)} distinct by container -> {len(b)} by DXIL bytes ({100*(1-len(b)/max(len(a),1)):.1f}% fewer compiles); cost proxy -{100*(1-cbs/max(ca,1e-9)):.1f}%; unpaired records skipped {skipped}")
    tot[0] += len(a); tot[1] += len(b); tot[2] += ca; tot[3] += cbs
print(f"all: {tot[0]} -> {tot[1]} ({100*(1-tot[1]/max(tot[0],1)):.1f}% fewer); cost proxy -{100*(1-tot[3]/max(tot[2],1e-9)):.1f}%")
