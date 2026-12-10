"""Per-field summary of a settings trace (private output: game data)."""
import pickle, json, sys, collections, struct
sys.path.insert(0, '.')
from exe import Img, BASE
I = Img(sys.argv[2] if len(sys.argv) > 2 else None)
d = pickle.load(open(sys.argv[1], 'rb'))
fields = {o: (k, kind, w) for k, o, kind, w in json.load(open('fields.json'))}
acc, uses = d['access'], d['uses']
blocks, tags = d['blocks'], d['tags']
def fkey_off(fk):
    if fk[0] in ('cur', 'new', 'old') or fk[0].startswith('blk'): return fk[1]
    return None
readers = collections.defaultdict(set)
for f, at, root, off, size, rw, txt in acc:
    if root == 'MGR':
        for b in blocks:
            if b < off < b + 0x6F8: readers[off - b].add((tags[b], rw, f, at))
    elif root in ('NEW', 'OLD'):
        readers[off].add((root.lower(), rw, f, at))
U = collections.defaultdict(list)
for fk, f, at, kind, det, txt, ops in uses:
    U[fk].append((kind, det, f, at, txt))
def tab(X, sc, size, n=6):
    vals = []
    for k in range(n):
        a = X + k * sc
        if size == 4 or sc == 4:
            u = struct.unpack_from('<I', I.mem, a)[0]; fl = struct.unpack_from('<f', I.mem, a)[0]
            vals.append('%d/%g' % (u, fl) if abs(fl) > 1e-6 and abs(fl) < 1e7 else '%d' % u)
        elif sc == 8:
            vals.append('%#x' % struct.unpack_from('<Q', I.mem, a)[0])
        else:
            vals.append('%d' % I.mem[a])
    return '[' + ', '.join(vals) + ']'
def desc(fk, depth=0, seen=None):
    seen = seen or set()
    out = []
    for kind, det, f, at, txt in U.get(fk, []):
        if (kind, at) in seen: continue
        seen.add((kind, at))
        if kind in ('table', 'table-addr'):
            X, sc = det[0], det[1]
            out.append('  table@%x f%x %s: %s' % (at, f, txt, tab(X, sc, det[2] if len(det) > 2 else 4)))
        elif kind == 'cmp' and det:
            out.append('  cmp@%x f%x %s' % (at, f, txt))
        elif kind in ('clamp', 'cmov'):
            out.append('  %s@%x f%x %s' % (kind, at, f, txt))
        elif kind == 'store-global':
            g = det
            gr = sorted(set(x[2] for x in U.get(('G', g), [])))
            out.append('  ->global %x @%x f%x (%d uses in %s)' % (g, at, f, len(U.get(('G', g), [])), ' '.join('%x' % x for x in gr[:6])))
            if depth < 1:
                out += ['    ' + l for l in desc(('G', g), depth + 1, seen)]
        elif kind == 'arg':
            out.append('  arg %s -> %s @%x f%x' % (det[0], ('%x' % det[1]) if det[1] else '?', at, f))
        elif kind == 'store-obj':
            out.append('  ->obj %s @%x f%x' % (det, at, f))
        elif kind == 'arith' and det and det[1]:
            out.append('  arith@%x %s' % (at, txt))
    return out
for o in sorted(set(fields) | set(readers)):
    if o < 0x450: continue
    name = fields.get(o, ('?', '', ''))
    r = readers.get(o, set())
    rr = sorted(set((t, f) for t, rw, f, at in r if rw != 'W'))
    print('== %#05x %s (%s, larp:%s) readers: %s' % (o, name[0], name[1], name[2], ' '.join('%s:%x' % x for x in rr[:10])))
    for t in ('cur', 'new', 'old'):
        lines = desc((t, o, 4)) + desc((t, o, 1)) + desc((t, o, 2)) + desc((t, o, 8)) + desc((t, o, 16)) + desc((t, o, 32))
        for l in lines[:40]: print('  [%s]' % t + l)
