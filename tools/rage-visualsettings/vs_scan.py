#!/usr/bin/env python3
"""Map a RAGE title's visual settings table to the code that reads it (generic).

Inputs are the user's own files: the title exe and its visual settings text
table (`key value # comment` lines). Each key is looked up in code as the
lower-case one-at-a-time hash passed in ecx to one getter (value default in
xmm1, result in xmm0). This finds every `mov ecx, <hash>` of a table key,
the getter they call (the most common target), the default the code passes,
and the global the result is stored to.

Usage: vs_scan.py <exe> <visualsettings.txt> <out.csv>
Output contains game data: keep it private.
"""
import collections, csv, re, struct, sys
import capstone, pefile

def joaat(s):
    h = 0
    for c in s.lower().encode():
        h = (h + c) & 0xFFFFFFFF; h = (h + (h << 10)) & 0xFFFFFFFF; h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF; h ^= h >> 11; return (h + (h << 15)) & 0xFFFFFFFF

def table(path):
    rows = {}
    for n, line in enumerate(open(path, encoding='latin1'), 1):
        s = line.split('#', 1)[0].strip()
        if not s: continue
        p = s.split()
        if len(p) >= 2 and re.match(r'^[A-Za-z_][\w.]*$', p[0]): rows.setdefault(p[0], (n, p[1]))
    return rows

def main(exe, vs, out):
    pe = pefile.PE(exe, fast_load=True); data = open(exe, 'rb').read(); base = pe.OPTIONAL_HEADER.ImageBase
    text = next(s for s in pe.sections if s.Name.startswith(b'.text'))
    t0, t1 = text.PointerToRawData, text.PointerToRawData + text.SizeOfRawData
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64); md.detail = True
    rows = table(vs); byhash = {joaat(k): k for k in rows}
    def rva(off): return off - text.PointerToRawData + text.VirtualAddress
    def f32(a):
        o = pe.get_offset_from_rva(a); return struct.unpack_from('<f', data, o)[0]
    sites = []
    for h, k in byhash.items():
        pat = b'\xb9' + struct.pack('<I', h); p = data.find(pat, t0)
        while 0 <= p < t1:
            sites.append((k, rva(p))); p = data.find(pat, p + 1)
    calls = collections.Counter(); found = []
    for k, a in sites:
        o = pe.get_offset_from_rva(a); ins = list(md.disasm(data[o:o + 64], base + a))
        tgt = None; store = None; xmm1 = None
        # the default: the last write of xmm1 before the call, searched back a little
        back = list(md.disasm(data[o - 24:o], base + a - 24))
        for i in back + ins:
            if i.mnemonic == 'call':
                if i.address > base + a and i.operands and i.operands[0].type == capstone.x86.X86_OP_IMM:
                    tgt = i.operands[0].imm - base
                    j = ins.index(i)
                    for n in ins[j + 1:j + 6]:
                        if n.mnemonic in ('vmovss', 'movss', 'vcvttss2si') or n.mnemonic.startswith('mov'):
                            if 'rip' in n.op_str and n.op_str.startswith(('dword ptr', 'qword ptr')):
                                store = n.address + n.size + n.disp - base; break
                    break
            if 'xmm1' in i.op_str.split(',')[0] and i.mnemonic in ('vmovss', 'movss', 'vmovaps', 'vcvtsi2ss'):
                if 'rip' in i.op_str: xmm1 = ('mem', i.address + i.size + i.disp - base)
                else: xmm1 = ('reg', i.op_str)
        if tgt is not None: calls[tgt] += 1
        found.append((k, a, tgt, store, xmm1))
    getter = calls.most_common(1)[0][0]
    w = csv.writer(open(out, 'w', newline=''))
    w.writerow(['key', 'table_line', 'table_value', 'site_rva', 'getter_rva', 'dest_global_rva', 'default_src', 'default_value'])
    keys_seen = set()
    for k, a, tgt, store, xmm1 in sorted(found):
        if tgt != getter: continue
        keys_seen.add(k)
        dv = ''
        if xmm1 and xmm1[0] == 'mem':
            try: dv = '%g' % f32(xmm1[1])
            except Exception: pass
        w.writerow([k, rows[k][0], rows[k][1], hex(a), hex(getter), hex(store) if store else '',
                    (hex(xmm1[1]) if xmm1 and xmm1[0] == 'mem' else (xmm1[1] if xmm1 else '')), dv])
    for k in sorted(set(rows) - keys_seen):
        w.writerow([k, rows[k][0], rows[k][1], '', '', '', '', ''])
    print('keys', len(rows), 'read in code', len(keys_seen), 'sites', sum(1 for f in found if f[2] == getter), 'getter', hex(getter))

if __name__ == '__main__':
    main(*sys.argv[1:4])
