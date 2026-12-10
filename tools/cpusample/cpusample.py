#!/usr/bin/env python3
"""Reads LARP_CPU_SAMPLE files (larp-loader's sampler.rs) and says where the
process's CPU time went.

  cpusample.py report <file.bin> [--image <title.exe>] [--from S] [--to S] [--out report.md]
  cpusample.py profile <file.bin> --image <title.exe> --out prof.json   (input for xopt)

Generic: it knows nothing about any particular title. With --image it maps
title addresses to functions through the image's own .pdata.
"""
import argparse, bisect, collections, json, statistics, struct, sys


class Trace:
    def __init__(self):
        self.qpc_freq = 1
        self.modules = []          # (base, size, name)
        self.threads = {}          # idx -> dict (tid, start, title, name); latest wins
        self.thread_hist = collections.defaultdict(list)
        self.ticks = []            # (qpc, presents, tframes, stacks_on, [(idx, dcyc)])
        self.samples = []          # (tick_no, idx, dcyc, frames)
        self.ended = []


def read(path):
    t = Trace()
    b = open(path, 'rb').read()
    p = 0
    n = len(b)

    def u(fmt):
        nonlocal p
        v = struct.unpack_from('<' + fmt, b, p)
        p += struct.calcsize('<' + fmt)
        return v

    def s():
        nonlocal p
        (ln,) = u('H')
        v = b[p:p + ln].decode('utf-8', 'replace')
        p += ln
        return v

    gen = 0
    while p < n:
        tag = b[p]
        p += 1
        try:
            if tag == ord('H'):
                magic = b[p:p + 5]; p += 5
                assert magic == b'LCPU1', magic
                t.qpc_freq, t.pid, t.hz, t.unix = u('QIIQ')
            elif tag == ord('M'):
                base, size = u('QI'); t.modules.append((base, size, s()))
            elif tag == ord('T'):
                idx, tid, start, title = u('HIQB'); name = s()
                gen += 1
                key = (idx, gen)
                t.threads[idx] = dict(tid=tid, start=start, title=title, name=name, key=key)
            elif tag == ord('X'):
                (idx,) = u('H'); t.ended.append((len(t.ticks), idx))
                t.threads.pop(idx, None)
            elif tag == ord('K'):
                q, pr, tf, on, cnt = u('QQQBH')
                rows = []
                for _ in range(cnt):
                    i, d = u('HQ')
                    th = t.threads.get(i)
                    rows.append((th['key'] if th else (i, -1), d))
                t.ticks.append((q, pr, tf, on, rows))
            elif tag == ord('S'):
                i, d, waiting, nf = u('HQBB')
                fr = list(u('Q' * nf)) if nf else []
                th = t.threads.get(i)
                t.samples.append((len(t.ticks) - 1, th['key'] if th else (i, -1), d, fr, waiting))
            else:
                print(f'bad tag {tag} at {p-1}; stopping', file=sys.stderr)
                break
        except struct.error:
            break
    # Thread table by key (threads are re-used by index after X).
    t.bykey = {}
    for idx, th in list(t.threads.items()):
        t.bykey[th['key']] = th
    return t


def read_all_threads(path):
    """Second pass that keeps every T record (keyed), since read() only keeps live ones."""
    b = open(path, 'rb').read()
    out = {}
    p = 0; gen = 0
    while p < len(b):
        tag = b[p]; p += 1
        if tag == ord('H'): p += 5 + 24
        elif tag == ord('M'):
            p += 12; ln = struct.unpack_from('<H', b, p)[0]; p += 2 + ln
        elif tag == ord('T'):
            idx, tid, start, title = struct.unpack_from('<HIQB', b, p); p += 15
            ln = struct.unpack_from('<H', b, p)[0]; name = b[p + 2:p + 2 + ln].decode('utf-8', 'replace'); p += 2 + ln
            gen += 1
            out[(idx, gen)] = dict(tid=tid, start=start, title=title, name=name)
        elif tag == ord('X'): p += 2
        elif tag == ord('K'):
            cnt = struct.unpack_from('<H', b, p + 25)[0]; p += 27 + cnt * 10
        elif tag == ord('S'):
            nf = b[p + 11]; p += 12 + nf * 8
        else: break
    return out


class Image:
    """A PE image's sections and .pdata functions (RVA ranges)."""
    def __init__(self, path):
        d = open(path, 'rb').read()
        pe = struct.unpack_from('<I', d, 0x3c)[0]
        nsec = struct.unpack_from('<H', d, pe + 6)[0]
        opt = pe + 24
        osz = struct.unpack_from('<H', d, pe + 20)[0]
        self.image_base = struct.unpack_from('<Q', d, opt + 24)[0]
        self.size = struct.unpack_from('<I', d, opt + 56)[0]
        dd = opt + 112
        exc_rva, exc_size = struct.unpack_from('<II', d, dd + 3 * 8)
        self.sections = []
        for i in range(nsec):
            o = opt + osz + i * 40
            name = d[o:o + 8].rstrip(b'\0').decode()
            vsize, va, rsize, raw = struct.unpack_from('<IIII', d, o + 8)
            self.sections.append((name, va, vsize, raw, rsize))
        self.data = d
        funcs = []
        for k in range(exc_size // 12):
            a, e, ui = struct.unpack_from('<III', d, self.off(exc_rva + 12 * k))
            funcs.append((a, e))
        funcs.sort()
        self.funcs = funcs
        self.starts = [f[0] for f in funcs]

    def off(self, rva):
        for name, va, vs, raw, rs in self.sections:
            if va <= rva < va + max(vs, rs):
                return raw + rva - va
        raise KeyError(hex(rva))

    def func_of(self, rva):
        i = bisect.bisect_right(self.starts, rva) - 1
        if i >= 0 and self.funcs[i][0] <= rva < self.funcs[i][1]:
            return self.funcs[i][0]
        return None


def tsc_hz(t):
    """Cycle counter rate: the most cycles any thread got per second of wall time."""
    best = []
    for k in range(1, len(t.ticks)):
        dt = (t.ticks[k][0] - t.ticks[k - 1][0]) / t.qpc_freq
        if dt <= 0 or dt > 0.05:
            continue
        for key, d in t.ticks[k][4]:
            best.append(d / dt)
    best.sort()
    return best[int(len(best) * 0.999)] if best else 1.0


def locate(t, addr):
    for base, size, name in t.modules:
        if base <= addr < base + size:
            return name, addr - base
    xm = getattr(t, 'xmap', None)
    if xm:
        base, starts, rows, mod = xm
        r = addr - base
        k = bisect.bisect_right(starts, r) - 1
        if k >= 0 and rows[k][1] <= r < rows[k][1] + rows[k][2]:
            return mod, rows[k][0] + (r - rows[k][1])
    return '?', addr


def load_xmap(t, path, img_size):
    """xopt-map-<pid>.txt from a LARP_XOPT run: new code addresses back to the original RVAs."""
    rows = []
    base = None
    for line in open(path):
        if line.startswith('#'):
            base = int(line.split('base ')[1], 16)
            continue
        o, n, l = (int(x, 16) for x in line.split())
        rows.append((o, n, l))
    rows.sort(key=lambda r: r[1])
    mod = next((nm for b, s, nm in t.modules if b == base), None)
    t.xmap = (base, [r[1] for r in rows], rows, mod)


def report(args):
    t = read(args.file)
    if args.xmap:
        load_xmap(t, args.xmap, None)
    allth = read_all_threads(args.file)
    q0 = t.ticks[0][0]
    sec = lambda q: (q - q0) / t.qpc_freq
    lo, hi = args.__dict__.get('from') or 0, args.to or 1e18
    hz = tsc_hz(t)
    out = []
    w = out.append
    dur = sec(t.ticks[-1][0])
    w(f'# CPU sample report: {args.file}\n')
    w(f'- {len(t.ticks)} ticks over {dur:.1f} s ({len(t.ticks)/max(dur,1e-9):.0f}/s asked {t.hz}), {len(t.samples)} stack samples, {len(allth)} threads seen')
    w(f'- cycle rate (calibrated: 99.9th pct per-thread cycles/s): {hz/1e9:.3f} GHz')
    w(f'- window: {lo:.1f}..{min(hi,dur):.1f} s\n')
    ticks = [x for x in t.ticks if lo <= sec(x[0]) <= hi]
    if len(ticks) < 2:
        print('no ticks in window'); return
    wall = sec(ticks[-1][0]) - sec(ticks[0][0])
    busy = collections.Counter()
    for x in ticks[1:]:
        for key, d in x[4]:
            busy[key] += d
    # Frames
    pres = ticks[-1][1] - ticks[0][1]
    tfr = ticks[-1][2] - ticks[0][2]
    w(f'## Frames\n- presents {pres} ({pres/wall:.1f}/s), title frames {tfr} ({tfr/wall:.1f}/s)\n')
    # per-thread table
    w('## Threads by CPU time (share of one core over the window)\n')
    w('| thread | tid | title | start | busy % of a core |')
    w('|---|---|---|---|---|')
    total = 0
    for key, c in busy.most_common(40):
        th = allth.get(key, {})
        frac = c / hz / wall
        total += frac
        mod, rva = locate(t, th.get('start', 0))
        w(f"| {th.get('name') or '-'} | {th.get('tid')} | {th.get('title')} | {mod}+{rva:#x} | {100*frac:.1f} |")
    allbusy = sum(busy.values()) / hz / wall
    w(f'\nAll threads together: {allbusy:.2f} cores busy on average.\n')
    # Per-title-frame busy of the busiest title threads
    w('## Per title frame: busy ms of the top title threads (median / p90), frame ms median / p90\n')
    fr_edges = []
    last = None
    for k, x in enumerate(ticks):
        if last is None or x[2] != last:
            fr_edges.append(k); last = x[2]
    top_title = [k for k, _ in busy.most_common() if allth.get(k, {}).get('title')][:8]
    per = {k: [] for k in top_title}
    fms = []
    for a, b2 in zip(fr_edges[1:], fr_edges[2:]):
        fms.append((sec(ticks[b2][0]) - sec(ticks[a][0])) * 1000)
        acc = collections.Counter()
        for x in ticks[a + 1:b2 + 1]:
            for key, d in x[4]:
                acc[key] += d
        for k in top_title:
            per[k].append(acc[k] / hz * 1000)
    if fms:
        q = lambda v, f: sorted(v)[min(len(v) - 1, int(len(v) * f))]
        w(f'- frame interval ms: median {statistics.median(fms):.2f}, p90 {q(fms,0.9):.2f}, n={len(fms)}')
        for k in top_title:
            th = allth.get(k, {})
            v = per[k]
            w(f"- {th.get('name') or th.get('tid')}: busy ms/frame median {statistics.median(v):.2f}, p90 {q(v,0.9):.2f}; busy share of frame {100*statistics.median(v)/max(statistics.median(fms),1e-9):.0f}%")
    # Overhead A/B
    on = [x for x in ticks if x[3]]
    off = [x for x in ticks if not x[3]]
    if on and off:
        def rate(sel):
            s_ = set(id(x) for x in sel)
            fr = 0; tm = 0.0
            for k in range(1, len(ticks)):
                if id(ticks[k]) in s_ and id(ticks[k - 1]) in s_:
                    fr += ticks[k][2] - ticks[k - 1][2]
                    tm += sec(ticks[k][0]) - sec(ticks[k - 1][0])
            return fr / tm if tm else float('nan')
        w(f'\n## Sampler overhead (A/B in this run)\n- title frames/s with stack samples on {rate(on):.2f}, off {rate(off):.2f}\n')
    # Stack samples: each is one tick of one thread, running (its own code) or waiting (in a system call).
    img = Image(args.image) if args.image else None
    tmod = title_module(t, img) if img else None
    period = 1.0 / t.hz
    samples = [s_ for s_ in t.samples if lo <= sec(t.ticks[s_[0]][0]) <= hi]
    run_by = collections.Counter(); wait_by = collections.Counter()
    for tick, key, d, fr, waiting in samples:
        (wait_by if waiting else run_by)[key] += 1
    w('## Title threads by stack samples (running = not inside a system call)\n')
    w('| thread | tid | running samples | waiting samples | running share of wall time |')
    w('|---|---|---|---|---|')
    span_ticks = max(1, len(ticks))
    for key, c in (run_by + wait_by).most_common(30):
        th = allth.get(key, {})
        w(f"| {th.get('name') or '-'} | {th.get('tid')} | {run_by[key]} | {wait_by[key]} | {100*run_by[key]/span_ticks:.1f}% |")
    # Per frame, from samples: the busiest title thread's running ms per title frame.
    if fr_edges and len(fr_edges) > 2:
        tick_frame = {}
        for n_, (a, b2) in enumerate(zip(fr_edges[1:], fr_edges[2:])):
            for k in range(a + 1, b2 + 1):
                tick_frame[id(ticks[k])] = n_
        tick_index = {id(x): k for k, x in enumerate(t.ticks)}
        per_frame = collections.defaultdict(collections.Counter)
        for tick, key, d, fr, waiting in samples:
            if waiting:
                continue
            fno = tick_frame.get(id(t.ticks[tick]))
            if fno is not None:
                per_frame[key][fno] += 1
        w('\n## Running ms per title frame, from samples (busiest title threads)\n')
        nfr = len(fr_edges) - 2
        for key, _ in run_by.most_common(8):
            v = [per_frame[key][n_] * period * 1000 for n_ in range(nfr)]
            th = allth.get(key, {})
            v.sort()
            w(f"- {th.get('name') or th.get('tid')}: median {v[len(v)//2]:.2f} ms, p90 {v[int(len(v)*0.9)]:.2f} ms, max {v[-1]:.2f} ms (frame median {statistics.median(fms):.2f} ms)")
    flat = collections.Counter(); incl = collections.Counter(); modc = collections.Counter(); waits = collections.Counter()
    tot = 0
    def fname(addr, depth):
        m2, r2 = locate(t, addr if depth == 0 else addr - 1)
        if img and m2 == tmod:
            f = img.func_of(r2)
            if f is not None:
                return (m2, f)
        return (m2, r2 if m2 == '?' else r2 & ~0xfff)
    for tick, key, d, fr, waiting in samples:
        if not fr:
            continue
        if waiting:
            # Where the title waits: the first title frame on the stack.
            for depth, a in enumerate(fr):
                nm = fname(a, depth)
                if nm[0] == tmod:
                    waits[nm] += 1
                    break
            continue
        tot += 1
        modc[locate(t, fr[0])[0]] += 1
        flat[fname(fr[0], 0)] += 1
        seen = set()
        for depth, a in enumerate(fr):
            nm = fname(a, depth)
            if nm not in seen:
                seen.add(nm); incl[nm] += 1
    w(f'\n## Running samples by module of the leaf ({tot} running samples)\n')
    for m, c in modc.most_common(15):
        w(f'- {m}: {100*c/max(tot,1):.1f}%')
    w('\n## Hottest functions, self (running samples; non-title modules by 4 KiB page)\n')
    for (m, f), c in flat.most_common(50):
        w(f'- {m}+{f:#x}: {100*c/max(tot,1):.2f}%')
    w('\n## Hottest functions, inclusive\n')
    for (m, f), c in incl.most_common(50):
        w(f'- {m}+{f:#x}: {100*c/max(tot,1):.2f}%')
    w('\n## Where title threads wait (first title frame of waiting samples)\n')
    for (m, f), c in waits.most_common(20):
        w(f'- {m}+{f:#x}: {c} samples')
    text = '\n'.join(out) + '\n'
    if args.out:
        open(args.out, 'w').write(text)
    print(text)


def title_module(t, img):
    for base, size, name in t.modules:
        if size == img.size:
            return name
    return None


def profile(args):
    """Function hotness, caller->callee edges and leaf-address hits for the title image, in RVAs."""
    t = read(args.file)
    img = Image(args.image)
    tm = title_module(t, img)
    base = next(b for b, s, n in t.modules if n == tm)
    leaf = collections.Counter(); fn = collections.Counter(); edges = collections.Counter()
    for _, key, d, fr, waiting in t.samples:
        if waiting:
            continue
        rvas = []
        for depth, a in enumerate(fr):
            a2 = a if depth == 0 else a - 1
            r = a2 - base
            rvas.append(r if 0 <= r < img.size else None)
        if rvas and rvas[0] is not None:
            leaf[rvas[0]] += 1
            f = img.func_of(rvas[0])
            if f is not None:
                fn[f] += 1
        for callee, caller in zip(rvas, rvas[1:]):
            if callee is None or caller is None:
                continue
            fc, fr_ = img.func_of(callee), img.func_of(caller)
            if fc is not None and fr_ is not None:
                edges[(fr_, caller, fc)] += 1
    with open(args.out, 'w') as o:
        o.write(f'# xopt profile of {tm} from {args.file}\n')
        for k, v in sorted(fn.items()):
            o.write(f'f {k:x} {v}\n')
        per = collections.Counter()
        for (a, _site, c), n in edges.items():
            per[(a, c)] += n
        for (a, c), n in sorted(per.items()):
            o.write(f'e {a:x} {c:x} {n}\n')
        # Block heat: sampled instructions, and call sites on sampled stacks (their blocks ran too).
        heat = collections.Counter(leaf)
        for (_a, site, _c), n in edges.items():
            heat[site] += n
        for k, v in sorted(heat.items()):
            o.write(f'b {k:x} {v}\n')
    print(f'{len(leaf)} leaf addresses, {len(fn)} functions, {len(edges)} call edges -> {args.out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('report'); r.add_argument('file'); r.add_argument('--image'); r.add_argument('--from', type=float, dest='from')
    r.add_argument('--to', type=float); r.add_argument('--out'); r.add_argument('--xmap')
    p = sp.add_parser('profile'); p.add_argument('file'); p.add_argument('--image', required=True); p.add_argument('--out', required=True)
    a = ap.parse_args()
    {'report': report, 'profile': profile}[a.cmd](a)
