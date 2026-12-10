#!/usr/bin/env python3
"""Corrupt one new switch table entry and one switch bound in a rewritten image.
usage: neg.py <rewritten.exe> <switches-of-rewritten.txt> <out-entry.exe> <out-bound.exe>"""
import re, struct, sys

src, sw, out_entry, out_bound = sys.argv[1:5]
d = bytes(open(src, 'rb').read())
pe = struct.unpack_from('<I', d, 0x3c)[0]
nsec = struct.unpack_from('<H', d, pe + 6)[0]
opt = pe + 24
optsz = struct.unpack_from('<H', d, pe + 20)[0]
base = struct.unpack_from('<Q', d, opt + 24)[0]
secs = []
for i in range(nsec):
    o = opt + optsz + i * 40
    name = d[o:o + 8].rstrip(b'\0').decode()
    vs, va, rs, raw = struct.unpack_from('<IIII', d, o + 8)
    secs.append((name, va, rs, raw))
xtext = next(s for s in secs if s[0] == '.xtext')

def off(rva):
    for _, va, rs, raw in secs:
        if va <= rva < va + rs:
            return raw + rva - va

# A rel (LLVM) switch whose function and new table live in .xtext.
for line in open(sw):
    m = re.search(r'jmp (0x[0-9a-f]+) table (0x[0-9a-f]+) entries (\d+) rel lea guards \[([0-9a-f]+)', line)
    if m and xtext[1] <= int(m[2], 16) - base < xtext[1] + xtext[2]:
        jmp, table, n, guard = int(m[1], 16), int(m[2], 16), int(m[3]), int(m[4], 16)
        break
print(f'switch jmp {jmp:#x} new table {table:#x} entries {n} guard {guard:#x}')
a = bytearray(d)
o = off(table - base) + 4
e = struct.unpack_from('<i', a, o)[0]
struct.pack_into('<i', a, o, e + 1)
open(out_entry, 'wb').write(a)
print(f'entry 1: {e:#x} -> {e + 1:#x}')
b = bytearray(d)
g = off(guard - base)
ins = b[g:g + 8]
# cmp r/m, imm8 (0x83 /7): the immediate is the last byte of the instruction.
k = ins.index(0x83)
imm_at = g + k + 2
print(f'bound: cmp bytes {ins.hex()} imm {b[imm_at]:#x} -> {b[imm_at] + 1:#x}')
b[imm_at] += 1
open(out_bound, 'wb').write(b)
