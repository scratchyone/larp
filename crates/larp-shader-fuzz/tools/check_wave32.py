#!/usr/bin/env python3
"""Known-answer check of the executor's wave semantics on tools/demo/wave.s.

check_wave32.py <world dir: fuzz-diff world .../wave> <dump dir: fuzz-diff exec --dump .../wave> [lanes]

Recomputes, from the world's input bytes, what RDNA2 gives for each op of wave.s in waves of
`lanes` (32) and compares with what the translation produced on the executor. A mismatch is a
wrong executor (or translation); agreement shows the executor runs full waves with real
cross-lane semantics."""
import os, struct, sys

def words(b): return list(struct.unpack('<%dI' % (len(b) // 4), b))

world, dump = sys.argv[1], sys.argv[2]
W = int(sys.argv[3]) if len(sys.argv) > 3 else 32
bad = checked = 0
per = {}
for sd in sorted(os.listdir(world)):
    wt = open(os.path.join(world, sd, 'world.txt')).read().split('\n')
    groups = int(wt[0].split()[1]); threads = int(wt[1].split()[1])
    srv = words(open(os.path.join(world, sd, 'table1[0].in'), 'rb').read())
    out = words(open(os.path.join(dump, f'{sd}.table0[0].old'), 'rb').read())
    for g in range(groups):
        base = g * 2048
        v2 = [srv[base + t] for t in range(threads)]
        v3 = [srv[base + 64 + t] for t in range(threads)]
        v8 = [srv[base + 128 + t] for t in range(threads)]
        for w0 in range(0, threads, W):
            lanes = range(w0, w0 + W)
            vcc = [v2[i] > v3[i] for i in lanes]
            for li, t in enumerate(lanes):
                o = lambda k: out[base + t + k * 64]
                want = {
                    'readfirstlane': (0, v2[w0]),
                    'ballot popcount': (1, sum(vcc)),
                    'quad_perm[3,2,1,0]': (3, v3[w0 + (li & ~3) + 3 - (li & 3)]),
                    'ds_swizzle SWAP16': (4, v2[w0 + (li ^ 16)]),
                    'mbcnt_lo': (5, sum(vcc[:li])),
                    'readlane 5': (6, v8[w0 + 5]),
                }
                if li % 16:
                    want['row_shr:1'] = (2, v2[t - 1])
                for name, (k, v) in want.items():
                    checked += 1
                    per.setdefault(name, [0, 0])[0] += 1
                    if o(k) != v:
                        per[name][1] += 1
                        bad += 1
                        if bad <= 10:
                            print(f'{sd} group {g} thread {t}: {name}: got {o(k):08x} want {v:08x}')
for n, (c, b) in per.items():
    print(f'  {n}: {c - b}/{c} right')
print(f'{checked} lane results checked, {bad} wrong')
sys.exit(1 if bad else 0)
