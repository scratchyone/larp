#!/usr/bin/env python3
"""summarise.py <shaders.csv> [count.csv]: per-stage totals of xshader's opportunity census.

count.csv (optional): census DXIL instruction counts (i,stage,bytes,ins,...) to convert
machine-instruction shares into DXIL instructions and the compile-cost proxy sum(ins^1.12)."""
import csv, sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
dxil = {}
if len(sys.argv) > 2:
    for r in csv.DictReader(open(sys.argv[2])):
        try:
            dxil[int(r['i'])] = int(r['ins'])
        except (ValueError, KeyError):
            pass

def f(r, k):
    v = r.get(k, '')
    return int(v) if v not in ('', None) else 0

ok = [r for r in rows if not r['err']]
print(f"programs {len(rows)}, analysed {len(ok)}, errors {len(rows) - len(ok)}")
by = defaultdict(list)
for r in ok:
    by[r['stage']].append(r)
    by['all'].append(r)

def share(rs, num, den='ins'):
    d = sum(f(r, den) for r in rs)
    return 100.0 * sum(f(r, num) for r in rs) / d if d else 0.0

def cost(n):
    return n ** 1.12

for st in ['all', 'cs', 'ms', 'vs', 'ps']:
    rs = by.get(st, [])
    if not rs:
        continue
    ins = sum(f(r, 'ins') for r in rs)
    print(f"\n== {st}: {len(rs)} programs, {ins} machine instructions")
    print(f"  uniform VALU results (per-wave work done per lane): {share(rs, 'valu_uniform', 'valu'):.1f}% of VALU; non-move {share(rs, 'valu_uniform_arith', 'valu'):.1f}% of VALU; = {share(rs, 'valu_uniform_arith'):.1f}% of all instructions")
    print(f"  under a uniform (non-entry) EXEC mask: {share(rs, 'guarded_uniform'):.1f}% of instructions; under a divergent mask: {share(rs, 'guarded_divergent'):.1f}%")
    loops = sum(f(r, 'loops') for r in rs)
    print(f"  loops {loops}: scalar exit {sum(f(r,'loops_scalar_exit') for r in rs)}, uniform mask exit {sum(f(r,'loops_uniform_mask_exit') for r in rs)}, divergent {sum(f(r,'loops_divergent') for r in rs)}, constant trip {sum(f(r,'loops_const_trip') for r in rs)}; instructions in loops {share(rs,'ins_in_loops'):.1f}%, in uniform loops {share(rs,'ins_in_uniform_loops'):.1f}%, in constant-trip loops {share(rs,'ins_in_const_loops'):.1f}%")
    print(f"  branches {sum(f(r,'cond_branches') for r in rs)}, on constants-only conditions {sum(f(r,'spec_branches') for r in rs)} in {sum(1 for r in rs if f(r,'spec_branches'))} programs; dead if specialised: min side {share(rs,'spec_min'):.1f}%, max side {share(rs,'spec_max'):.1f}%; guarded by constants-only masks {share(rs,'spec_guarded'):.1f}%")
    dup = [r for r in rs if r['dup_exact_of']]
    uniq = [r for r in rs if not r['dup_exact_of']]
    print(f"  exact duplicate programs: {len(dup)} ({100.0*len(dup)/len(rs):.1f}%), {100.0*sum(f(r,'ins') for r in dup)/ins:.1f}% of instructions")
    print(f"  in distinct programs: instructions in a 16-window shared with another program {share(uniq,'win_shared'):.1f}% exact, {share(uniq,'win_shared_opcode'):.1f}% by opcode")
    paired = [r for r in rs if f(r, 'pairs')]
    if paired:
        la = sum(f(r, 'live_all') for r in paired)
        du = sum(f(r, 'dead_ins_union') for r in paired)
        pairs = sum(f(r, 'pairs') for r in paired)
        dps = sum(f(r, 'dead_ins_pairs_sum') for r in paired)
        lap = sum(f(r, 'live_all') * f(r, 'pairs') for r in paired)
        depth = sum(f(r, 'depth_only_pairs') for r in paired)
        print(f"  interface: {len(paired)} first stages paired in {pairs} pipelines ({depth} without pixel stage); in pipelines at all: {sum(1 for r in rs if r['in_pipelines']=='1')}")
        print(f"    dead param channels (union over pixel stages): {sum(f(r,'dead_channels_union') for r in paired)} of {sum(f(r,'param_channels') for r in paired)}")
        lah = sum(f(r, 'live_all_hi') for r in paired)
        duh = sum(f(r, 'dead_ins_union_hi') for r in paired)
        print(f"    instructions only feeding unread outputs: union {100.0*du/la if la else 0:.1f}% of live (old-value reads ignored: {100.0*duh/lah if lah else 0:.1f}%); per pipeline {100.0*dps/lap if lap else 0:.1f}% (pipeline-weighted)")
        nps = [r for r in paired if f(r, 'depth_only_pairs')]
        print(f"    first stages used in a pipeline without pixel stage: {len(nps)}, {sum(f(r,'ins') for r in nps)} instructions")
        if dxil:
            dd = sum(dxil.get(int(r['i']), 0) * f(r, 'dead_ins_union') / max(f(r, 'live_all'), 1) for r in paired)
            dt = sum(dxil.get(int(r['i']), 0) for r in paired)
            cc = sum(cost(dxil.get(int(r['i']), 0)) - cost(dxil.get(int(r['i']), 0) * (1 - f(r, 'dead_ins_union') / max(f(r, 'live_all'), 1))) for r in paired)
            ct = sum(cost(dxil.get(int(r['i']), 0)) for r in paired)
            print(f"    DXIL estimate (machine share x today's DXIL): union {100.0*dd/dt if dt else 0:.1f}% of these programs' DXIL; compile-cost proxy -{100.0*cc/ct if ct else 0:.1f}%")
    if dxil:
        def dx(key):
            n = sum(dxil.get(int(r['i']), 0) * f(r, key) / max(f(r, 'ins'), 1) for r in rs)
            d = sum(dxil.get(int(r['i']), 0) for r in rs)
            return 100.0 * n / d if d else 0.0
        print(f"  DXIL-weighted (machine share per program x its DXIL): uniform VALU {dx('valu_uniform_arith'):.1f}%, uniform-mask guarded {dx('guarded_uniform'):.1f}%, spec min {dx('spec_min'):.1f}% max {dx('spec_max'):.1f}%, exact-dup programs {100.0*sum(dxil.get(int(r['i']),0) for r in dup)/max(sum(dxil.get(int(r['i']),0) for r in rs),1):.1f}%")
