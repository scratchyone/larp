#!/usr/bin/env python3
"""Known-answer check of typed buffer and 2D image views on tools/demo/typed_image.s.
check_typed_image.py <world dir> <dump dir>"""
import os, struct, sys
def words(b): return list(struct.unpack('<%dI' % (len(b) // 4), b))
world, dump = sys.argv[1], sys.argv[2]
bad = checked = 0
for sd in sorted(os.listdir(world)):
    groups = int(open(os.path.join(world, sd, 'world.txt')).read().split()[1])
    typed = words(open(os.path.join(world, sd, 'table1[1].in'), 'rb').read())
    image = words(open(os.path.join(world, sd, 'table1[2].in'), 'rb').read())
    out = words(open(os.path.join(dump, f'{sd}.table0[0].old'), 'rb').read())
    for g in range(groups):
        for t in range(64):
            base = g * 2048 + t
            texel = (g * 64 + t) * 4
            for name, k, want in [('typed load', 0, typed[base]), ('image load .x', 1, image[texel]), ('image load .z', 2, image[texel + 2])]:
                checked += 1
                if out[base + k * 64] != want:
                    bad += 1
                    if bad < 8: print(f'{sd} g{g} t{t} {name}: got {out[base + k*64]:08x} want {want:08x}')
print(f'{checked} results checked, {bad} wrong')
sys.exit(1 if bad else 0)
