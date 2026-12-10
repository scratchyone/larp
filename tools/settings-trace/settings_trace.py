"""Trace what reads each field of the title's settings block.
Seeds: the settings manager's apply and update entry points (RVAs larp's
hooks already carry). Everything else (manager vtable, holder global, block
copies in the manager, sub-object vtables) is derived from the exe."""
import sys, struct, json, collections, argparse, pickle
from exe import Img, BASE
from flow import Flow

ap = argparse.ArgumentParser()
ap.add_argument('--exe', required=True)
ap.add_argument('--apply', type=lambda x: int(x, 0), default=0x1D70C40)
ap.add_argument('--update', type=lambda x: int(x, 0), default=0xCAB420)
ap.add_argument('--update-slot', type=lambda x: int(x, 0), default=0x18)
ap.add_argument('--current', type=lambda x: int(x, 0), default=0x848)
ap.add_argument('--block-size', type=lambda x: int(x, 0), default=0x6F8)
ap.add_argument("--out", default="trace.pkl")
ap.add_argument('--focused', action='store_true')
ap.add_argument("--limit", type=int, default=400000)
a = ap.parse_args()
I = Img(a.exe)
import numpy as np
q = np.frombuffer(bytes(I.mem[:len(I.mem) // 8 * 8]), dtype='<u8')
def ptrs_to(rva):
    return [int(x) * 8 for x in np.nonzero(q == BASE + rva)[0]]
rd0 = I.secs['.rdata'][0]; rd1 = rd0 + I.secs['.rdata'][1]
vt_mgr = [p for p in ptrs_to(a.update) if rd0 <= p < rd1][0] - a.update_slot
print('manager vtable %#x' % vt_mgr)
def vt_len(vt):
    n = 0
    while True:
        v = struct.unpack_from('<Q', I.mem, vt + 8 * n)[0] - BASE
        if not (I.text[0] <= v < I.text[1]): return n
        n += 1
ctor_refs = I.rip_refs(vt_mgr)
ctors = sorted(set(I.root_func(x) for x, _ in ctor_refs))
print('manager ctors', [hex(c) for c in ctors])
# holder global: stores to rip globals in ctor callers after the ctor call
cands = collections.Counter()
for c in ctors:
    for site in I.calls_to(c)[0]:
        rf = I.root_func(site); b, e = I.func_at(site)
        for ins in I.dis(site, min(e, site + 0x80)):
            if ins.mnemonic == 'mov' and ins.op_str.startswith('qword ptr [rip'):
                g = ins.address - BASE + ins.size + ins.operands[0].mem.disp
                cands[g] += len(I.rip_refs(g))
holder = cands.most_common(1)[0][0]
print('holder global %#x (%d refs)' % (holder, cands[holder]))

# pass 1: manager ctor, to learn vtables of the manager's blocks and sub-objects
def classify0(root, off, size): return None
F0 = Flow(I, BASE, I.root_func, classify0)
for c in ctors: F0.enqueue(c, {'rcx': ('P', 'MGR', 0)})
F0.run(2000)
def is_vt(x):
    try: v = struct.unpack_from('<Q', I.mem, x)[0] - BASE
    except struct.error: return False
    return rd0 <= x < rd1 and I.text[0] <= v < I.text[1]
vts = {}
for root, off, X, f, at in F0.ptr_stores:
    if root == 'MGR' and is_vt(X): vts[('MGR', off)] = X
blk_vt = vts[('MGR', a.current)]
blocks = sorted(off for (r, off), X in vts.items() if X == blk_vt)
print('block vtable %#x; blocks in manager at' % blk_vt, [hex(b) for b in blocks])
tags = {}
for k, b in enumerate(blocks):
    tags[b] = 'cur' if b == a.current else 'blk%d' % k
def classify(root, off, size):
    if root == 'HOLDER' and off == 8: return ('ptr', 'MGR')
    if root in ('NEW', 'OLD') and 0 < off < a.block_size: return (root.lower(), off, size)
    if root == 'MGR':
        for b in blocks:
            if b <= off < b + a.block_size and off != b and (('MGR', off) not in vts):
                return (tags[b], off - b, size)
    return None
vts[('MGR', 0)] = vt_mgr
F = Flow(I, BASE, I.root_func, classify, vtables=vts)
F.globals_sym[holder] = ('P', 'HOLDER', 0)
seeds = sorted(set(I.root_func(x) or x for x, _ in I.rip_refs(holder)))
print('functions loading the holder', len(seeds))
import json as _j
resetcbs = _j.load(open('resetcbs.json'))['callbacks']
if a.focused:
    F.enqueue(a.apply, {'rcx': ('P', 'MGR', 0)})
    for cb in resetcbs: F.enqueue(cb, {})
else:
  for s in seeds: F.enqueue(s, {})
for (r, off), vt in ([] if a.focused else vts.items()):
    for k in range(vt_len(vt)):
        m = struct.unpack_from('<Q', I.mem, vt + 8 * k)[0] - BASE
        F.enqueue(m, {'rcx': ('P', 'MGR', off)})
F.log=None
# change listeners: the manager's apply hands (old, new) blocks to a listener
# list; listeners are registered through a manager vtable slot whose code
# links a node {obj, fn} into that list.  Find the slot (the vtable method
# that writes a node into the list the apply walks), then every call through
# that slot, then the code addresses set up just before each call.
def slot_of_list_add():
    for k in range(vt_len(vt_mgr)):
        m = struct.unpack_from('<Q', I.mem, vt_mgr + 8 * k)[0] - BASE
        ins = I.dis(m, m + 0x40)
        if any(i.mnemonic == 'lock cmpxchg' or (i.mnemonic == 'cmpxchg') for i in ins[:6]) and \
                any(i.mnemonic == 'add' and i.op_str.startswith('rcx, 0x') for i in ins[:3]):
            return 8 * k
slot = slot_of_list_add()
print('listener add slot %#x' % slot)
listeners = set()
for f in seeds:
    r = I.func_at(f)
    if not r: continue
    ins = I.dis(*r)
    for k, i in enumerate(ins):
        if i.mnemonic == 'call' and i.op_str.endswith('+ %#x]' % slot):
            for j in ins[max(0, k - 16):k]:
                if j.mnemonic == 'lea' and 'rip' in j.op_str:
                    t = j.address + j.size + j.disp - BASE
                    if I.text[0] <= t < I.text[1]: listeners.add(t)
print('listeners', len(listeners), [hex(x) for x in sorted(listeners)])
for l in listeners:
    F.enqueue(l, {'rdx': ('P', 'OLD', 0), 'r8': ('P', 'NEW', 0)})
    F.enqueue(l, {'rcx': ('P', 'OLD', 0), 'rdx': ('P', 'NEW', 0)})
n = F.run(a.limit)
print('analyses', n, 'accesses', len(F.access), 'uses', len(F.uses))
# second round: readers of globals that got a field stored
for g in list(F.store_globals):
    for x, _ in I.rip_refs(g):
        rf = I.root_func(x)
        if rf: F.reanalyze_all(rf)
F.log=None
n = F.run(a.limit)
print('round2 analyses', n, 'accesses', len(F.access), 'uses', len(F.uses))
pickle.dump(dict(listeners=sorted(listeners), access=F.access, uses=F.uses, ret={k: list(v) for k, v in F.ret.items()}, vts=vts, blocks=blocks,
                 tags=tags, holder=holder, vt_mgr=vt_mgr, store_globals={k: list(v) for k, v in F.store_globals.items()}),
            open(a.out, 'wb'))
