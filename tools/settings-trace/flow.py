"""Register-level forward dataflow over x64 functions, seeded with symbolic
pointers.  Generic: knows nothing about any particular title; the caller
supplies seeds (functions, registers, symbols) and gets back every memory
access through a seeded pointer and every use of a value loaded through one.
"""
import struct, collections
import capstone
from capstone import x86

GP = {}
for fam in ['ax', 'bx', 'cx', 'dx', 'si', 'di', 'bp', 'sp']:
    for n in ['r' + fam, 'e' + fam, fam, fam[0] + 'l' if fam[1] == 'x' else fam + 'l', fam[0] + 'h' if fam[1] == 'x' else None]:
        if n: GP[n] = 'r' + fam
for k in range(8, 16):
    for suf in ['', 'd', 'w', 'b']:
        GP['r%d%s' % (k, suf)] = 'r%d' % k
for k in range(32):
    for p in ['xmm', 'ymm', 'zmm']:
        GP['%s%d' % (p, k)] = 'xmm%d' % k

ARGS = ['rcx', 'rdx', 'r8', 'r9']
FARGS = ['xmm0', 'xmm1', 'xmm2', 'xmm3']
VOLATILE = ['rax', 'rcx', 'rdx', 'r8', 'r9', 'r10', 'r11'] + ['xmm%d' % k for k in range(6)]
MOVS = {'mov', 'movzx', 'movsx', 'movsxd', 'movss', 'vmovss', 'movsd', 'vmovsd', 'movd', 'vmovd', 'movq', 'vmovq',
        'movaps', 'vmovaps', 'movups', 'vmovups', 'movdqa', 'vmovdqa', 'movdqu', 'vmovdqu', 'vmovdqu8', 'vmovdqu32',
        'vmovdqa32', 'vmovdqa64', 'vmovdqu64', 'movapd', 'vmovapd', 'vbroadcastss', 'vpbroadcastd', 'vpbroadcastb'}
CONV = {'cvtsi2ss', 'vcvtsi2ss', 'cvtsi2sd', 'vcvtsi2sd', 'cvttss2si', 'vcvttss2si', 'cvtss2si', 'vcvtss2si',
        'vcvtusi2ss', 'cvtss2sd', 'vcvtss2sd', 'cvtsd2ss', 'vcvtsd2ss', 'vcvttsd2si', 'cvttsd2si', 'vcvtdq2ps', 'cvtdq2ps'}
CMOV = lambda m: m.startswith('cmov')
CLAMP = {'minss', 'maxss', 'vminss', 'vmaxss', 'minps', 'maxps', 'vminps', 'vmaxps', 'pminsd', 'pmaxsd', 'vpminsd',
         'vpmaxsd', 'pminud', 'pmaxud', 'vpminud', 'vpmaxud'}
ARITH = {'add', 'sub', 'imul', 'shl', 'sal', 'shr', 'sar', 'and', 'or', 'xor', 'inc', 'dec', 'neg', 'not', 'lea',
         'mulss', 'vmulss', 'divss', 'vdivss', 'addss', 'vaddss', 'subss', 'vsubss', 'sqrtss', 'vsqrtss',
         'vfmadd213ss', 'vfmadd231ss', 'vfmadd132ss', 'mul', 'div', 'idiv', 'rol', 'ror', 'bt', 'popcnt', 'lzcnt', 'tzcnt',
         'vroundss', 'roundss', 'andps', 'vandps', 'orps', 'vorps', 'xorps', 'vxorps', 'vmulps', 'vaddps', 'vpaddd', 'vpmulld', 'vshufps', 'vinsertps',
         'vunpcklps', 'vpinsrd', 'vmovlhps', 'vblendps', 'vpermilps', 'vpshufd'}


class Flow:
    def __init__(s, img, base, root_of, classify, vtables=None, max_vdepth=3, log=None):
        """root_of(rva) -> function start; classify(sym, off, size) -> field key or None
        for an access through a pointer symbol at offset off."""
        s.I = img
        s.BASE = base
        s.root_of = root_of
        s.classify = classify
        s.vtables = vtables or {}       # pointer-root key -> vtable rva (object's vtable at +0 of that root+off)
        s.globals_sym = {}              # rva of qword global -> sym loaded from it
        s.ret = collections.defaultdict(set)
        s.access = []                   # (func, at, ptrsym, off, size, rw, text)
        s.uses = []                     # (fieldkey, func, at, kind, detail, text)
        s.done = set()
        s.work = collections.deque()
        s.max_vdepth = max_vdepth
        s.calls_cache = {}
        s.func_cache = {}
        s.store_globals = collections.defaultdict(set)  # global rva -> field keys stored there
        s.log = log
        s.ptr_stores = []
        s.per_func = collections.Counter()
        s.depth = {}
        s.max_depth = 1
        s.cur_depth = 0
        s.reran = collections.Counter()

    # ---- helpers
    def enqueue(s, f, seeds, depth=0):
        if depth > s.max_depth:
            return
        key = (f, tuple(sorted(seeds.items())))
        if key in s.done:
            return
        s.per_func[f] += 1
        if s.per_func[f] > 24:
            return
        s.done.add(key)
        s.depth[key] = depth
        s.work.append((f, dict(seeds)))

    def run(s, limit=200000):
        n = 0
        while s.work and n < limit:
            f, seeds = s.work.popleft()
            s.cur_depth = s.depth.get((f, tuple(sorted(seeds.items()))), 0)
            n += 1
            s.analyze(f, seeds)
            if n % 2000 == 0:
                print('  work', n, 'queued', len(s.work), 'acc', len(s.access), flush=True)
        return n

    def disasm(s, f):
        if f in s.func_cache:
            return s.func_cache[f]
        r = s.I.func_at(f)
        if not r:
            # leaf without unwind info: decode until ret / int3 run
            b, e = f, f + 0x400
        else:
            b, e = r
            # include chained chunks? keep primary chunk only
        ins = []
        for i in s.I.md.disasm(bytes(s.I.mem[b:e]), s.BASE + b):
            ins.append(i)
            if not r and i.mnemonic in ('ret', 'int3', 'jmp'):
                if i.mnemonic != 'jmp' or True:
                    break
        s.func_cache[f] = ins
        if len(s.func_cache) > 400:
            s.func_cache.pop(next(iter(s.func_cache)))
        return ins

    @staticmethod
    def is_ptr(sym):
        return sym is not None and sym[0] in ('P', 'VT', 'TA', 'COPY')

    @staticmethod
    def is_val(sym):
        return sym is not None and sym[0] == 'V'

    def vdepth(s, sym):
        return sym[3] if sym and sym[0] == 'V' else 0

    def regname(s, i, r):
        return GP.get(i.reg_name(r))

    # ---- core
    def mem_eval(s, i, o, st, f):
        """returns (kind, info): ('ptr', sym, off) through seeded pointer; ('glob', rva);
        ('tab', X, vsym, scale); ('stk', off); None"""
        m = o.mem
        base = i.reg_name(m.base) if m.base else None
        idx = i.reg_name(m.index) if m.index else None
        if base == 'rip':
            return ('glob', i.address - s.BASE + i.size + m.disp)
        bs = st.get(GP.get(base)) if base else None
        xs = st.get(GP.get(idx)) if idx else None
        if base in ('rsp', 'rbp') and idx is None and not s.is_ptr(bs):
            return ('stk', base, m.disp)
        if bs and bs[0] == 'P' and idx is None:
            return ('ptr', bs, bs[2] + m.disp)
        if bs and bs[0] == 'P' and xs is not None and s.is_val(xs):
            return ('ptrix', bs, bs[2] + m.disp, xs, m.scale)
        if bs and bs[0] == 'A' and xs is not None and s.is_val(xs):
            return ('tab', bs[1] + m.disp, xs, m.scale)
        if xs and xs[0] == 'A' and bs is not None and s.is_val(bs):
            return ('tab', xs[1] + m.disp, bs, m.scale)
        if bs and bs[0] == 'A' and idx is None:
            return ('glob', bs[1] + m.disp)
        if bs and bs[0] == 'TA' and idx is None:
            return ('tab', bs[1] + m.disp, bs[2], bs[3])
        if bs and s.is_val(bs):
            return ('valptr', bs, m.disp)
        return None

    def use(s, sym, f, i, kind, detail):
        s.uses.append((sym[1], f, i.address - s.BASE, kind, detail, i.mnemonic + ' ' + i.op_str, sym[2]))

    def load(s, i, o, st, f, size):
        me = s.mem_eval(i, o, st, f)
        if me is None:
            return None
        k = me[0]
        if k == 'glob':
            g = me[1]
            if g in s.globals_sym:
                return s.globals_sym[g]
            if g in s.store_globals:
                return ('V', ('G', g), (), 1)
            return ('C', g, size)
        if k == 'stk':
            return st.get(('stk', me[1], me[2]))
        if k == 'ptr':
            sym, off = me[1], me[2]
            s.access.append((f, i.address - s.BASE, sym[1], off, size, 'R', i.mnemonic + ' ' + i.op_str))
            fk = s.classify(sym[1], off, size)
            if fk is not None:
                if fk[0] == 'ptr':
                    return ('P', fk[1], 0)
                return ('V', fk, (), 1)
            if (sym[1], off) in s.vtables:
                return ('VT', (sym[1], off))
            return ('P', ('L', sym[1], off), 0)
        if k == 'ptrix':
            sym, off, xs = me[1], me[2], me[3]
            s.access.append((f, i.address - s.BASE, sym[1], off, size, 'Rix', i.mnemonic + ' ' + i.op_str))
            s.use(xs, f, i, 'index-into-object', '%s+%#x scale %d' % (sym[1], off, me[4]))
            return ('V', xs[1], xs[2] + ('idx-obj',), xs[3] + 1)
        if k == 'tab':
            X, xs, sc = me[1], me[2], me[3]
            s.use(xs, f, i, 'table', (X, sc, size))
            return ('V', xs[1], xs[2] + (('tab', X, sc),), xs[3] + 1)
        if k == 'valptr':
            xs = me[1]
            return None
        return None

    def analyze(s, f, seeds):
        ins = s.disasm(f)
        st = dict(seeds)
        s.pending = {}
        cleared = False
        for i in ins:
            m = i.mnemonic
            ops = i.operands
            pa = s.pending.pop(i.address, None)
            if pa is not None:
                if cleared:
                    st.clear(); st.update(pa)
                else:
                    for k in list(st):
                        if pa.get(k) != st[k] and k in pa:
                            del st[k]
                    for k, v in pa.items():
                        st.setdefault(k, v)
            cleared = m in ('ret', 'jmp')
            if m.startswith('j') and ops and ops[0].type == x86.X86_OP_IMM and ops[0].imm > i.address:
                t = ops[0].imm
                if t in s.pending:
                    old = s.pending[t]
                    s.pending[t] = {k: v for k, v in old.items() if st.get(k) == v} if False else {**st, **old}
                else:
                    s.pending[t] = dict(st)
            try:
                s.step(f, i, m, ops, st)
            except Exception as e:  # keep going on odd encodings
                if s.log:
                    s.log('err %x %s %s' % (i.address - s.BASE, i.mnemonic, e))
                st.clear()

    def src_sym(s, i, o, st, f, size=None):
        if o.type == x86.X86_OP_REG:
            return st.get(s.regname(i, o.reg))
        if o.type == x86.X86_OP_IMM:
            return ('I', o.imm)
        if o.type == x86.X86_OP_MEM:
            return s.load(i, o, st, f, o.size)
        return None

    def set_dst(s, i, o, st, f, sym):
        if o.type == x86.X86_OP_REG:
            r = s.regname(i, o.reg)
            if r:
                if sym is None:
                    st.pop(r, None)
                else:
                    st[r] = sym
        elif o.type == x86.X86_OP_MEM:
            me = s.mem_eval(i, o, st, f)
            if me is None:
                if sym is not None and s.is_val(sym):
                    s.use(sym, f, i, 'store', 'unknown object')
                return
            if me[0] == 'stk':
                key = ('stk', me[1], me[2])
                if sym is None:
                    st.pop(key, None)
                else:
                    st[key] = sym
            elif me[0] == 'ptr':
                s.access.append((f, i.address - s.BASE, me[1][1], me[2], o.size, 'W', i.mnemonic + ' ' + i.op_str))
                if sym is not None and sym[0] == 'A':
                    s.ptr_stores.append((me[1][1], me[2], sym[1], f, i.address - s.BASE))
                if sym is not None and s.is_val(sym):
                    s.use(sym, f, i, 'store-obj', '%s+%#x' % (me[1][1], me[2]))
            elif me[0] == 'glob':
                if sym is not None and s.is_val(sym):
                    s.use(sym, f, i, 'store-global', me[1])
                    s.store_globals[me[1]].add(sym[1])
            elif sym is not None and s.is_val(sym):
                s.use(sym, f, i, 'store', str(me[0]))

    def call_target(s, i, st):
        o = i.operands[0]
        if o.type == x86.X86_OP_IMM:
            return o.imm - s.BASE
        if o.type == x86.X86_OP_MEM:
            m = o.mem
            base = i.reg_name(m.base) if m.base else None
            if base == 'rip':
                return None
            bs = st.get(GP.get(base)) if base else None
            if bs and bs[0] == 'VT' and not m.index:
                vt = s.vtables[bs[1]]
                try:
                    q = struct.unpack_from('<Q', s.I.mem, vt + m.disp)[0] - s.BASE
                except struct.error:
                    return None
                return q
        return None

    def step(s, f, i, m, ops, st):
        if m in ('ret',):
            r = st.get('rax') or st.get('xmm0')
            if r is not None and s.is_val(r):
                r = ('V', r[1], (), 1)
            if r is not None and ((r[0] == 'P' and isinstance(r[1], str)) or s.is_val(r)) and len(s.ret[f]) < 4:
                if r not in s.ret[f]:
                    s.ret[f].add(r)
                    s.on_ret(f, r)
            st.clear()
            return
        if m == 'jmp':
            o = ops[0]
            if o.type == x86.X86_OP_IMM:
                t = o.imm - s.BASE
                fr = s.I.func_at(f)
                if fr and not (fr[0] <= t < fr[1]):
                    s.on_call(f, i, t, st, tail=True)
            st.clear()
            return
        if m.startswith('j') or m in ('nop', 'int3', 'endbr64', 'push', 'pop', 'vzeroupper', 'prefetcht0', 'prefetchnta'):
            if m == 'pop' and ops:
                st.pop(s.regname(i, ops[0].reg), None)
            return
        if m == 'call':
            t = s.call_target(i, st)
            s.on_call(f, i, t, st)
            for r in VOLATILE:
                st.pop(r, None)
            if t is not None and s.ret.get(t):
                st['rax'] = sorted(s.ret[t], key=str)[0]
                st['xmm0'] = st['rax']
            return
        if not ops:
            return
        d = ops[0]
        # comparisons / tests
        if m in ('cmp', 'test', 'comiss', 'vcomiss', 'ucomiss', 'vucomiss', 'bt'):
            a = s.src_sym(i, ops[0], st, f)
            b = s.src_sym(i, ops[1], st, f) if len(ops) > 1 else None
            for x, y in ((a, b), (b, a)):
                if s.is_val(x):
                    det = None
                    if y and y[0] == 'I':
                        det = ('imm', y[1])
                    elif y and y[0] == 'C':
                        det = ('const', y[1], y[2])
                    elif s.is_val(y):
                        det = ('field', y[1])
                    s.use(x, f, i, 'cmp', det)
            return
        if m == 'lea':
            mo = ops[1].mem
            base = i.reg_name(mo.base) if mo.base else None
            idx = i.reg_name(mo.index) if mo.index else None
            if base == 'rip':
                s.set_dst(i, d, st, f, ('A', i.address - s.BASE + i.size + mo.disp))
                return
            bs = st.get(GP.get(base)) if base else None
            xs = st.get(GP.get(idx)) if idx else None
            if bs and bs[0] == 'P' and not idx:
                s.set_dst(i, d, st, f, ('P', bs[1], bs[2] + mo.disp))
                return
            if bs and bs[0] == 'A' and s.is_val(xs):
                s.use(xs, f, i, 'table-addr', (bs[1] + mo.disp, mo.scale))
                s.set_dst(i, d, st, f, ('TA', bs[1] + mo.disp, xs, mo.scale))
                return
            if base in ('rsp', 'rbp') and not idx:
                s.set_dst(i, d, st, f, ('S', base, mo.disp))
                return
            v = bs if s.is_val(bs) else xs if s.is_val(xs) else None
            if v:
                s.use(v, f, i, 'arith', 'lea')
                s.set_dst(i, d, st, f, ('V', v[1], v[2] + ('lea %s' % ops[1].mem.disp,), v[3]))
            else:
                s.set_dst(i, d, st, f, None)
            return
        if m in MOVS or m in CONV:
            src = ops[-1]
            sym = s.src_sym(i, src, st, f)
            if m in CONV and s.is_val(sym):
                sym = ('V', sym[1], sym[2] + (m,), sym[3])
            s.set_dst(i, d, st, f, sym)
            return
        if CMOV(m) or m in CLAMP:
            a = s.src_sym(i, ops[-2] if len(ops) > 2 else ops[0], st, f)
            b = s.src_sym(i, ops[-1], st, f)
            for x, y in ((a, b), (b, a)):
                if s.is_val(x):
                    det = (y[0], y[1]) if y and y[0] in ('I', 'C') else (('field', y[1]) if s.is_val(y) else None)
                    s.use(x, f, i, 'clamp' if m in CLAMP else 'cmov', (m, det))
            v = a if s.is_val(a) else b if s.is_val(b) else None
            s.set_dst(i, d, st, f, ('V', v[1], v[2] + (m,), v[3]) if v else None)
            return
        if m in ('add', 'sub') and d.type == x86.X86_OP_REG and len(ops) == 2 and ops[1].type == x86.X86_OP_IMM:
            r = s.regname(i, d.reg)
            cur = st.get(r)
            if cur and cur[0] == 'P':
                st[r] = ('P', cur[1], cur[2] + (ops[1].imm if m == 'add' else -ops[1].imm))
                return
        if m in ('xor', 'vxorps', 'xorps', 'pxor', 'vpxor', 'sub') and len(ops) >= 2 and all(
                o.type == x86.X86_OP_REG for o in ops) and len(set(o.reg for o in ops)) == 1:
            s.set_dst(i, d, st, f, None)
            return
        # generic: propagate value derivation, record arithmetic with constants
        syms = [s.src_sym(i, o, st, f) for o in ops] if m not in ('mov',) else []
        vals = [x for x in syms if s.is_val(x)]
        if vals:
            v = vals[0]
            others = [x for x in syms if x is not None and x is not v]
            det = [(x[0], x[1]) for x in others if x[0] in ('I', 'C')]
            s.use(v, f, i, 'arith', (m, det))
            out = ('V', v[1], v[2] + ((m, tuple(det)),), v[3])
        else:
            out = None
        if d.type in (x86.X86_OP_REG, x86.X86_OP_MEM) and m not in ('cmp', 'test'):
            s.set_dst(i, d, st, f, out)
        # implicit writes
        try:
            _, w = i.regs_access()
            for r in w:
                n = GP.get(i.reg_name(r))
                if n and n != (s.regname(i, d.reg) if d.type == x86.X86_OP_REG else None):
                    st.pop(n, None)
        except Exception:
            pass

    def on_call(s, f, i, t, st, tail=False):
        seeds = {}
        for r in ARGS + FARGS:
            v = st.get(r)
            if v is None:
                continue
            if s.is_ptr(v) and v[0] == 'P':
                seeds[r] = v
            elif s.is_val(v):
                s.use(v, f, i, 'arg', (r, t))
                if v[3] < s.max_vdepth:
                    seeds[r] = ('V', v[1], (), v[3] + 1)
            elif v[0] == 'VT':
                pass
        if t is None or not seeds:
            return
        if not (s.I.text[0] <= t < s.I.text[1]):
            return
        s.enqueue(t, seeds, s.cur_depth + 1)

    def on_ret(s, f, r):
        # callers of f get rax; re-run them with no seeds (their own seeds re-enqueued below)
        for key in list(s.done):
            pass
        callers, jumps = s.I.calls_to(f) if f not in s.calls_cache else s.calls_cache[f]
        s.calls_cache[f] = (callers, jumps)
        for c in callers + jumps:
            try:
                ci = next(s.I.md.disasm(bytes(s.I.mem[c:c + 5]), s.BASE + c))
            except StopIteration:
                continue
            if ci.mnemonic not in ('call', 'jmp'):
                continue
            rf = s.root_of(c)
            if rf is None:
                continue
            s.reanalyze_all(rf)

    def reanalyze_all(s, rf):
        s.reran[rf] += 1
        if s.reran[rf] > 6:
            return
        seen = [k for k in s.done if k[0] == rf]
        if not seen:
            s.enqueue(rf, {})
        for k in seen:
            s.work.append((rf, dict(k[1])))
