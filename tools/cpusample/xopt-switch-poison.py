#!/usr/bin/env python3
"""Overwrite the original switch tables (from `xopt scan --switches` of the ORIGINAL image) with int3 bytes.
usage: xopt-switch-poison.py <in.exe> <out.exe> [switches.txt]
A rewritten image must still run identically (its moved functions use their fresh tables); the original must not."""
import sys, struct, re
src, dst = sys.argv[1], sys.argv[2]
d = bytearray(open(src,'rb').read())
pe = struct.unpack_from('<I', d, 0x3c)[0]
nsec = struct.unpack_from('<H', d, pe+6)[0]; opt = pe+24; optsz = struct.unpack_from('<H', d, pe+20)[0]
base = struct.unpack_from('<Q', d, opt+24)[0]
secs = []
for i in range(nsec):
    o = opt+optsz+i*40
    vs, va, rs, raw = struct.unpack_from('<IIII', d, o+8)
    secs.append((va, rs, raw))
def off(rva):
    for va, rs, raw in secs:
        if va <= rva < va+rs: return raw + rva - va
n = 0
for line in open(sys.argv[3] if len(sys.argv) > 3 else 'switches.txt'):
    m = re.search(r'table (0x[0-9a-f]+) entries (\d+)', line)
    t, e = int(m[1], 16) - base, int(m[2])
    o = off(t); d[o:o+4*e] = b'\xcc' * (4*e); n += 1
open(dst,'wb').write(d); print('poisoned', n, 'tables')
