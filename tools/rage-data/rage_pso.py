# SPDX-License-Identifier: GPL-3.0-or-later
"""Decoder for RAGE 'new-style' PSO files (PSIN + LSCH/LENM/LSNS/LGID/LRSC/CHKS).

Layout notes (derived from files, little-endian unless stated):
  section: tag[4] + u32be size (incl. 8-byte header)
  PSIN: block table of {u32 typeHash, u32 size, u64 runtimePtr(0xaa..)} terminated by 'pppppppp',
        then block data, each block 16-aligned. Block 1 is the root object.
  pointers: u64 v, block = v & 0xfffff (1-based, 0 = null), byteOffset = v >> 20
  LSCH: struct headers (0x20: hash, sig, u8 flags, u8 log2align, u16, u32, u64 0xaa.., u32 size, u16, u16 nrec)
        followed by member records (16: hash, u32 offset, u8 type, u8 sub, u16 ref, u32 ext) for each struct in order
  LENM: enum headers (0x18: hash, sig, u64 0xee.., u32 count, u32) then entries (16: i64 value, u32 hash, u32)
  LRSC: 'PRD0' header; u64 at +0x18 is a pointer to the root block.
  LSNS: string table; high-entropy in the files seen, left alone (not needed for decoding).
  Names are case-sensitive Jenkins one-at-a-time hashes; nothing here ships names, see hashnames.py.
"""
import struct

ANON = 0x100

PRIM = {
    0x01: ('bool', '<?', 1),
    0x10: ('s8', '<b', 1), 0x11: ('u8', '<B', 1), 0x12: ('s16', '<h', 2), 0x13: ('u16', '<H', 2),
    0x14: ('s32', '<i', 4), 0x15: ('u32', '<I', 4), 0x16: ('s64', '<q', 8), 0x17: ('u64', '<Q', 8),
    0x20: ('f16', '<e', 2), 0x21: ('f32', '<f', 4),
    0x30: ('vec2', '<2f', 8), 0x31: ('vec3', '<3f', 16), 0x32: ('vec3p', '<3f', 12),
    0x33: ('vec3v', '<3f', 16), 0x34: ('vec4v', '<4f', 16), 0x35: ('mat33v', '<12f', 48), 0x36: ('mat44', '<16f', 64),
    0x4a: ('hash', '<I', 4), 0x4b: ('hash2', '<I', 4), 0x4d: ('nshash', '<I', 4),
    0x4f: ('hash64', '<Q', 8), 0x08: ('hash64b', '<Q', 8), 0x0c: ('hash_p', '<I', 8),
}
ENUMS = {0x60: ('<b', 1), 0x61: ('<h', 2), 0x62: ('<i', 4), 0x63: ('<B', 1), 0x64: ('<H', 2)}
TYPE_NAMES = {0x05: 'struct', 0x07: 'ptr', 0x40: 'char[]', 0x42: 'char*', 0x44: 'atString',
              0x50: 'array[N]', 0x52: 'atArray', 0x53: 'array53', 0x5c: 'atArray32',
              0x65: 'bitset', 0x68: 'bitset64', 0x71: 'binmap', 0x73: 'map73', 0x75: 'map75',
              0x76: 'map76', 0x77: 'map77', 0x0d: 'raw16'}
for k, v in PRIM.items():
    TYPE_NAMES[k] = v[0]
for k in ENUMS:
    TYPE_NAMES[k] = 'enum%d' % (ENUMS[k][1] * 8)


def sections(d):
    p, r = 0, {}
    while p + 8 <= len(d):
        t = d[p:p + 4].decode('latin1')
        s = struct.unpack('>I', d[p + 4:p + 8])[0]
        if s < 8 or p + s > len(d):
            break
        r[t] = (p, s)
        p += s
    return r


class PsoError(Exception):
    pass


class Pso:
    def __init__(self, data):
        self.d = d = data
        if d[:4] != b'PSIN':
            raise PsoError('not PSIN')
        self.s = s = sections(d)
        if 'LSCH' not in s:
            raise PsoError('no LSCH (old-style or truncated): %s' % sorted(s))
        self.structs = self._lsch(*s['LSCH'])
        self.enums = self._lenm(*s['LENM']) if 'LENM' in s else {}
        self.blocks = self._psin(*s['PSIN'])
        self.issues = []

    def _lsch(self, p, n):
        d = self.d
        q, end, hdrs = p + 8, p + n, []
        while q + 0x20 <= end and d[q + 0x10:q + 0x18] == b'\xaa' * 8:
            h, sig, fl, al, w2, z, size, w5, cnt = struct.unpack_from('<IIBBHI8xIHH', d, q)
            hdrs.append(dict(hash=h, sig=sig, flags=fl, align=1 << al, size=size, nrec=cnt))
            q += 0x20
        for S in hdrs:
            recs = []
            for _ in range(S['nrec']):
                h, off, t, st, ref, ext = struct.unpack_from('<IIBBHI', d, q)
                q += 16
                recs.append(dict(hash=h, off=off, type=t, sub=st, ref=ref, ext=ext))
            S['recs'] = recs
            S['members'] = [r for r in recs if r['hash'] != ANON]
        if q != end:
            raise PsoError('LSCH size mismatch')
        return {S['hash']: S for S in hdrs}

    def _lenm(self, p, n):
        d = self.d
        q, end, hdrs = p + 8, p + n, []
        while q + 0x18 <= end and d[q + 8:q + 16] == b'\xee' * 8:
            h, sig, cnt = struct.unpack_from('<II8xI', d, q)
            hdrs.append(dict(hash=h, sig=sig, n=cnt))
            q += 0x18
        for E in hdrs:
            E['values'] = {}
            for _ in range(E['n']):
                v, h = struct.unpack_from('<qI', d, q)
                q += 16
                E['values'][v] = h
        if q != end:
            raise PsoError('LENM size mismatch')
        return {E['hash']: E for E in hdrs}

    def _psin(self, p, n):
        d = self.d
        q, tab = p + 8, []
        while d[q:q + 8] != b'pppppppp':
            tab.append(struct.unpack_from('<II', d, q))
            q += 16
        q += 8
        out = []
        for h, sz in tab:
            q = (q + 15) & ~15
            out.append((h, q, sz))
            q += sz
        if q > p + n:
            raise PsoError('PSIN blocks overflow')
        return out

    # ---- value decoding ----
    def ptr(self, v):
        if v == 0:
            return None
        b, off = v & 0xfffff, v >> 20
        if not 1 <= b <= len(self.blocks):
            self.issues.append('bad block %x' % v)
            return None
        h, pos, sz = self.blocks[b - 1]
        if off > sz:
            self.issues.append('bad offset %x' % v)
            return None
        return h, pos + off, sz - off

    def esize(self, rec):
        t = rec['type']
        if t in PRIM:
            return PRIM[t][2]
        if t in ENUMS:
            return ENUMS[t][1]
        if t == 0x05:
            return self.structs[rec['ext']]['size']
        if t in (0x07, 0x42):
            return 8
        if t == 0x44:
            return 16
        if t == 0x40:
            return rec['ext']
        return None

    def value(self, S, rec, pos, depth=0):
        d, t = self.d, rec['type']
        if t in PRIM:
            fmt = PRIM[t][1]
            v = struct.unpack_from(fmt, d, pos)
            v = v[0] if len(v) == 1 else list(v)
            if t in (0x4a, 0x4b, 0x4d, 0x0c):
                return ('#', v)
            if t in (0x4f, 0x08):
                return ('#64', v)
            return v
        if t in ENUMS:
            v = struct.unpack_from(ENUMS[t][0], d, pos)[0]
            return ('enum', rec['ext'], v)
        if t == 0x05:
            return self.struct(rec['ext'], pos, depth + 1)
        if t == 0x07:
            p = self.ptr(struct.unpack_from('<Q', d, pos)[0])
            if p is None:
                return None
            h, ppos, _ = p
            if h not in self.structs:
                self.issues.append('ptr to non-struct block %x' % h)
                return ('ptr?', h)
            return self.struct(h, ppos, depth + 1)
        if t == 0x40:
            return d[pos:pos + rec['ext']].split(b'\0')[0].decode('latin1')
        if t == 0x42:
            p = self.ptr(struct.unpack_from('<Q', d, pos)[0])
            if p is None:
                return None
            return d[p[1]:p[1] + p[2]].split(b'\0')[0].decode('latin1')
        if t == 0x44:
            v, ln = struct.unpack_from('<QH', d, pos)
            p = self.ptr(v)
            if p is None:
                return None
            return d[p[1]:p[1] + ln].split(b'\0')[0].decode('latin1')
        if t in (0x50, 0x53):
            el = S['recs'][rec['ref']]
            es = self.esize(el)
            return [self.value(S, el, pos + i * es, depth) for i in range(rec['ext'])]
        if t in (0x52, 0x5c):
            if t == 0x52:
                v, cnt = struct.unpack_from('<QH', d, pos)
            else:
                cnt, _cap, v = struct.unpack_from('<IIQ', d, pos)
            if cnt == 0:
                return []
            p = self.ptr(v)
            if p is None:
                return None
            el = S['recs'][rec['ref']]
            es = self.esize(el)
            if es is None:
                return ('array-of-%x' % el['type'], cnt)
            if cnt * es > p[2]:
                self.issues.append('array overflow %d*%d>%d' % (cnt, es, p[2]))
                return None
            return [self.value(S, el, p[1] + i * es, depth) for i in range(cnt)]
        if t in (0x65, 0x68):
            nbits, wb = rec['ref'], (32 if t == 0x65 else 64)
            words = struct.unpack_from('<%d%s' % ((nbits + wb - 1) // wb, 'I' if wb == 32 else 'Q'), d, pos)
            bits = [i for i in range(nbits) if words[i // wb] >> (i % wb) & 1]
            return ('flags', rec['ext'], bits)
        if t == 0x71:
            v, cnt = struct.unpack_from('<QH', d, pos + 8)
            return self.block_items(v, cnt, depth)
        if t in (0x73, 0x75, 0x76, 0x77):
            ngroups, nitems, v = struct.unpack_from('<IIQ', d, pos)
            return self.hash_table(v, ngroups, nitems, depth)
        return ('raw', TYPE_NAMES.get(t, hex(t)), d[pos:pos + 16].hex())

    def block_items(self, v, cnt, depth):
        """Pairs of a sorted binary map: block typed by a synthetic pair struct."""
        if cnt == 0:
            return []
        p = self.ptr(v)
        if p is None:
            return None
        h, ppos, room = p
        S = self.structs.get(h)
        if S is None or cnt * S['size'] > room:
            self.issues.append('binmap block %x' % h)
            return None
        return [self.pair(self.struct(h, ppos + i * S['size'], depth + 1)) for i in range(cnt)]

    @staticmethod
    def pair(o):
        ks = [k for k in o if k != '@type']
        if len(ks) == 2:
            return {'@key': o[ks[0]], '@value': o[ks[1]]}
        return o

    def hash_table(self, v, ngroups, nitems, depth):
        """Swiss-table style map/set: groups of 16 control bytes (0x80 = empty) + 16 slots."""
        if ngroups == 0 or nitems == 0:
            return []
        p = self.ptr(v)
        if p is None:
            return None
        h, ppos, room = p
        G = self.structs.get(h)
        if G is not None and G['size']:
            ngroups = min(ngroups, room // G['size']) if ngroups * G['size'] <= room else room // G['size']
        if G is None:
            rec = dict(hash=ANON, off=0, type=h, sub=0, ref=0, ext=0)
            es = self.esize(rec)
            if es is None:
                self.issues.append('hashtable block %x' % h)
                return None
            out = [self.value(None, rec, ppos + i * es, depth + 1)
                   for i in range(min(ngroups, room // es)) if any(self.d[ppos + i * es:ppos + (i + 1) * es])]
            if len(out) != nitems:
                self.issues.append('hashtable count %d!=%d' % (len(out), nitems))
            return out
        ms = sorted(G['members'], key=lambda m: m['off'])
        grouped = (len(ms) == 2 and ms[0]['type'] == 0x50 and ms[0]['ext'] == 16
                   and G['recs'][ms[0]['ref']]['type'] == 0x11)
        if not grouped:
            out = []
            for i in range(min(ngroups, room // G['size'])):
                q = ppos + i * G['size']
                if any(self.d[q:q + G['size']]):
                    out.append(self.pair(self.struct(h, q, depth + 1)))
            if len(out) != nitems:
                self.issues.append('hashtable count %d!=%d' % (len(out), nitems))
            return out
        ctrl_m, slot_m = ms
        el = G['recs'][slot_m['ref']]
        es = self.esize(el)
        out = []
        for g in range(ngroups):
            base = ppos + g * G['size']
            ctrl = self.d[base + ctrl_m['off']:base + ctrl_m['off'] + 16]
            for i, c in enumerate(ctrl):
                if c & 0x80 == 0:
                    val = self.value(G, el, base + slot_m['off'] + i * es, depth + 1)
                    out.append(self.pair(val) if isinstance(val, dict) else val)
        if len(out) != nitems:
            self.issues.append('hashtable count %d!=%d' % (len(out), nitems))
        return out

    def struct(self, h, pos, depth=0):
        if depth > 64:
            raise PsoError('too deep')
        S = self.structs[h]
        out = {'@type': h}
        for m in S['members']:
            out[m['hash']] = self.value(S, m, pos + m['off'], depth)
        return out

    def root_block(self):
        """1-based index of the root block (LRSC holds a pointer to it; fall back to block 1)."""
        if 'LRSC' in self.s:
            p, _ = self.s['LRSC']
            b = struct.unpack_from('<Q', self.d, p + 0x18)[0] & 0xfffff
            if 1 <= b <= len(self.blocks):
                return b
        return 1

    def root(self):
        h, pos, sz = self.blocks[self.root_block() - 1]
        if h in self.structs:
            return self.struct(h, pos)
        rec = dict(hash=ANON, off=0, type=h, sub=0, ref=0, ext=0)
        es = self.esize(rec)
        if es is None:
            return ('raw-root', h, self.d[pos:pos + sz].hex())
        vals = [self.value(None, rec, pos + i * es) for i in range(sz // es)]
        return vals[0] if len(vals) == 1 else vals

    def root_type(self):
        h, pos, _ = self.blocks[self.root_block() - 1]
        if h in self.structs:
            return h
        if h == 0x07:
            p = self.ptr(struct.unpack_from('<Q', self.d, pos)[0])
            if p:
                return p[0]
        return h


# ---------------------------------------------------------------------------
# output

def joaat(s):
    h = 0
    for c in s.encode('latin1') if isinstance(s, str) else s:
        h = (h + c) & 0xffffffff
        h = (h + (h << 10)) & 0xffffffff
        h ^= h >> 6
    h = (h + (h << 3)) & 0xffffffff
    h ^= h >> 11
    return (h + (h << 15)) & 0xffffffff


def load_names(paths):
    """Name files: one name per line, or 'hexhash<TAB>name'."""
    names = {}
    for p in paths or []:
        with open(p, encoding='latin1') as f:
            for line in f:
                line = line.rstrip('\r\n')
                if not line:
                    continue
                if '\t' in line:
                    h, n = line.split('\t', 1)
                    try:
                        names.setdefault(int(h, 16), n)
                        continue
                    except ValueError:
                        pass
                names.setdefault(joaat(line), line)
    return names


class Namer:
    def __init__(self, names, enums):
        self.names, self.enums = names, enums

    def __call__(self, h):
        return self.names.get(h, 'hash_%08X' % h)

    def enum(self, eh, v):
        E = self.enums.get(eh)
        if E and v in E['values']:
            return self(E['values'][v])
        return str(v)


def to_plain(v, nm):
    """Decoded tree -> JSON-friendly structure with names applied."""
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if k == '@type':
                out['@type'] = nm(x)
            else:
                out[k if isinstance(k, str) else nm(k)] = to_plain(x, nm)
        return out
    if isinstance(v, list):
        return [to_plain(x, nm) for x in v]
    if isinstance(v, tuple) and v:
        tag = v[0]
        if tag == '#':
            return nm(v[1]) if v[1] else ''
        if tag == '#64':
            return '0x%016X' % v[1]
        if tag == 'enum':
            return nm.enum(v[1], v[2])
        if tag == 'flags':
            return [nm.enum(v[1], b) for b in v[2]]
        return {'@raw': [str(x) for x in v]}
    return v


def xml_lines(name, v, ind=0):
    from xml.sax.saxutils import escape, quoteattr
    sp = '  ' * ind
    if isinstance(v, dict):
        t = v.get('@type')
        attr = ' type=%s' % quoteattr(t) if t else ''
        kids = [(k, x) for k, x in v.items() if k != '@type']
        if not kids:
            return [sp + '<%s%s />' % (name, attr)]
        out = [sp + '<%s%s>' % (name, attr)]
        for k, x in kids:
            out += xml_lines(k.lstrip('@'), x, ind + 1)
        return out + [sp + '</%s>' % name]
    if isinstance(v, list):
        if not v:
            return [sp + '<%s />' % name]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v) and len(v) <= 16:
            return [sp + '<%s content="vector">%s</%s>' % (name, ' '.join('%g' % x for x in v), name)]
        out = [sp + '<%s>' % name]
        for x in v:
            out += xml_lines('Item', x, ind + 1)
        return out + [sp + '</%s>' % name]
    if isinstance(v, bool):
        return [sp + '<%s value="%s" />' % (name, str(v).lower())]
    if isinstance(v, (int, float)):
        return [sp + '<%s value="%s" />' % (name, ('%.9g' % v) if isinstance(v, float) else v)]
    if v is None:
        return [sp + '<%s />' % name]
    return [sp + '<%s>%s</%s>' % (name, escape(str(v)), name)]


def schema_rows(p, nm):
    for S in p.structs.values():
        for m in sorted(S['members'], key=lambda m: m['off']):
            el = S['recs'][m['ref']] if m['type'] in (0x50, 0x52, 0x53, 0x5c) and m['ref'] < len(S['recs']) else None
            yield dict(struct=nm(S['hash']), struct_size=S['size'], member=nm(m['hash']), offset=m['off'],
                       type=TYPE_NAMES.get(m['type'], '0x%02x' % m['type']),
                       element=(TYPE_NAMES.get(el['type'], '0x%02x' % el['type']) +
                                ('<%s>' % nm(el['ext']) if el['type'] == 0x05 else '')) if el else '',
                       ref=nm(m['ext']) if m['type'] in (0x05, 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x68) else
                       (m['ext'] if m['type'] in (0x50, 0x53, 0x40) else ''))


def main(argv=None):
    import argparse
    import csv
    import json
    import sys
    ap = argparse.ArgumentParser(description='Decode RAGE new-style PSO (PSIN/LSCH) files.')
    ap.add_argument('--names', action='append', help='name list file(s) (see hashnames.py)')
    sp = ap.add_subparsers(dest='cmd', required=True)
    for c in ('xml', 'json', 'schema'):
        x = sp.add_parser(c)
        x.add_argument('file')
    sc = sp.add_parser('scan', help='one CSV row per file: root type, sizes, decode status')
    sc.add_argument('files', nargs='+')
    a = ap.parse_args(argv)
    names = load_names(a.names)
    if a.cmd == 'scan':
        w = csv.writer(sys.stdout)
        w.writerow(['file', 'bytes', 'root_type', 'structs', 'blocks', 'status'])
        for f in a.files:
            try:
                p = Pso(open(f, 'rb').read())
                p.root()
                st = 'ok' if not p.issues else 'issues:%d' % len(p.issues)
                w.writerow([f, len(p.d), Namer(names, {})(p.root_type()), len(p.structs), len(p.blocks), st])
            except Exception as e:
                w.writerow([f, '', '', '', '', 'error:%s' % e])
        return 0
    p = Pso(open(a.file, 'rb').read())
    nm = Namer(names, p.enums)
    if a.cmd == 'schema':
        rows = list(schema_rows(p, nm))
        w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]) if rows else ['struct'])
        w.writeheader()
        w.writerows(rows)
        return 0
    tree = to_plain(p.root(), nm)
    if a.cmd == 'json':
        json.dump(tree, sys.stdout, indent=1)
        print()
    else:
        root = tree.pop('@type', 'root') if isinstance(tree, dict) else 'root'
        print('<?xml version="1.0" encoding="UTF-8"?>')
        print('\n'.join(xml_lines(root, tree)))
    for i in p.issues:
        print('warning: ' + i, file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
