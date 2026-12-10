"""Readers of the settings block through the manager's block getters.
Finds the getters generically: the manager vtable's block getter (a slot whose
body is `lea rax,[rcx+<current>]; ret`), and every small function that loads
the holder, compares a vtable slot against that getter and calls it
(devirtualized getters), noting the offset each adds to the result."""
import sys, struct, json, pickle, argparse, collections
from exe import Img, BASE
from flow import Flow
ap = argparse.ArgumentParser()
ap.add_argument('--exe', required=True)
ap.add_argument('--trace', default='trace.pkl', help='output of settings_trace.py (manager layout)')
ap.add_argument('--out', default='getters.pkl')
ap.add_argument('--limit', type=int, default=20000)
a = ap.parse_args()
I = Img(a.exe)
T = pickle.load(open(a.trace, 'rb'))
vt_mgr, holder, blocks = T['vt_mgr'], T['holder'], T['blocks']
cur = [b for b, t in T['tags'].items() if t == 'cur'][0]
getter = None
for k in range(64):
    m = struct.unpack_from('<Q', I.mem, vt_mgr + 8 * k)[0] - BASE
    if not (I.text[0] <= m < I.text[1]): break
    ins = I.dis(m, m + 16)
    if len(ins) >= 2 and ins[0].mnemonic == 'lea' and ins[0].op_str == 'rax, [rcx + %#x]' % cur and ins[1].mnemonic == 'ret':
        getter = m; slot = 8 * k
print('block getter %#x (slot %#x)' % (getter, slot))
# devirtualized wrappers: functions calling/jumping to the getter directly
wr = {}
c, j = I.calls_to(getter)
for site in c + j:
    f = I.root_func(site) or site
    # find function start for leaf chunks without unwind info: walk back over int3 padding
    if I.func_at(site) is None:
        p = site
        while I.mem[p - 1] != 0xCC: p -= 1
        f = p
    ins = I.dis(site, site + 24)
    add = 0
    if ins[0].mnemonic == 'call' and len(ins) > 1 and ins[1].mnemonic == 'add' and ins[1].op_str.startswith('rax, 0x'):
        add = int(ins[1].op_str.split(',')[1], 16)
    if site - f > 0x40 or (not any(i.mnemonic == 'ret' for i in ins[:4]) and ins[0].mnemonic != 'jmp'):
        continue
    wr[f] = add
for w, add in list(wr.items()):
    for s2 in I.calls_to(w)[1]:
        if I.mem[s2 - 1] == 0xCC and I.func_at(s2) is None:
            wr[s2] = add
print('getter wrappers', {hex(k): hex(v) for k, v in wr.items()})
fields_ok = lambda root, off, size: None
def classify(root, off, size):
    if root == 'HOLDER' and off == 8: return ('ptr', 'MGR')
    if root == 'MGR':
        for b in blocks:
            if b <= off < b + 0x6F8 and off != b:
                return (T['tags'][b], off - b, size)
    return None
F = Flow(I, BASE, I.root_func, classify, vtables={('MGR', 0): vt_mgr})
F.globals_sym[holder] = ('P', 'HOLDER', 0)
F.max_depth = 1
F.ret[getter].add(('P', 'MGR', cur))
for w, add in wr.items():
    F.ret[w].add(('P', 'MGR', cur + add))
callers = set()
for w in list(wr) + [getter]:
    cc, jj = I.calls_to(w)
    for s in cc + jj:
        rf = I.root_func(s)
        if rf: callers.add(rf)
print('callers of the getters', len(callers))
for f in sorted(callers): F.enqueue(f, {})
n = F.run(a.limit)
print('analyses', n, 'accesses', len(F.access), 'uses', len(F.uses))
pickle.dump(dict(access=F.access, uses=F.uses, blocks=blocks, tags=T['tags'], wrappers=wr, getter=getter,
                 store_globals={k: list(v) for k, v in F.store_globals.items()}, ret={k: list(v) for k, v in F.ret.items()}),
            open(a.out, 'wb'))
