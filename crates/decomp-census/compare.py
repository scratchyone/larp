#!/usr/bin/env python3
"""compare.py <base shaders.csv> <new shaders.csv>: per-stage DXIL instructions, Σ ins^1.12
and translation CPU, base vs new, over shaders both translated. Counts only."""
import csv, sys, collections
A = {r['i']: r for r in csv.DictReader(open(sys.argv[1])) if not r['error']}
B = {r['i']: r for r in csv.DictReader(open(sys.argv[2])) if not r['error']}
t = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0])
for i, a in A.items():
    b = B.get(i)
    if not b: continue
    for k in (a['stage'], 'all'):
        x = t[k]; ia, ib = int(a['dxil_ins']), int(b['dxil_ins'])
        x[0] += 1; x[1] += ia; x[2] += ib; x[3] += ia ** 1.12; x[4] += ib ** 1.12
        x[5] += float(a['translate_ms']); x[6] += float(b['translate_ms']); x[7] += int(a['machine_ins'])
print(f"only in base: {len(set(A)-set(B))}, only in new: {len(set(B)-set(A))}")
print('| stage | n | DXIL base | DXIL new | cut | DXIL/machine new | Σins^1.12 cut | CPU s base | CPU s new |')
print('|---|---|---|---|---|---|---|---|---|')
for k, x in sorted(t.items(), key=lambda kv: kv[0] == 'all'):
    print(f"| {k} | {x[0]} | {x[1]} | {x[2]} | {x[1]/max(x[2],1):.2f}× | {x[2]/max(x[7],1):.2f} | {x[3]/max(x[4],1):.2f}× | {x[5]/1e3:.1f} | {x[6]/1e3:.1f} |")
