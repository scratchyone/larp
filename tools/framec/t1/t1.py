"""T1 (frame-to-frame memoization) analysis over frame tapes.

For each cmd of frame f and each lag k it compares the cmd with its aligned cmd in
frame f-k and answers:
  U  output-redundant: every written span's output hash ("oh") equals the aligned
     cmd's (upper bound: what an oracle could skip). Draw passes hashed only at pass
     end count through their pass.
  P  provably redundant: same kind/programs/shape, same root constants, and every read
     span holds the same bytes, proven without looking at this cmd's outputs:
       - read hashes ("rh") equal, else
       - bytes a card write produced: the producer is the aligned producer and is
         itself the same (mode "key": the producer is P; mode "cutoff": the producer's
         output hash is unchanged, i.e. early cutoff, or it is P), else
       - bytes no captured card write produced: same address and no CPU write
         (dirty journal) in frames f-k+1..f.
     and the read set is known (u = false; mode "cutoff_u" lifts that for cmds U says
     are output-redundant: the "reads resolved" lever).
A lag-k hit means a k-entry memo (keep each cmd's last k results) skips the cmd
exactly; lag 1 is the plain in-place memo.
"""
from collections import Counter, defaultdict

from align import Interner, align, quality
from dataflow import WriteIndex, overlaps_any
from tape import CLEAR_KINDS, COPY_KINDS, DISPATCH_KINDS, DRAW_KINDS

MODES = ("key", "cutoff", "cutoff_u")
CAUSES = ("unaligned", "structure", "root_constants", "cbv_bytes", "cpu_written",
          "cpu_moved", "card_input", "reads_unknown")

DEPTH_FORMATS = {"19", "20", "39", "40", "45", "46", "55"}


def _sz(span):
    return span[1] - span[0]


class Capture:
    def __init__(self, frames, meta=None, screen=None):
        self.frames = frames
        self.meta = meta or {}
        self.windex = WriteIndex(frames)
        self.intern = Interner()
        self._align = {}
        self._quality = {}
        self._src = {}
        self.warnings = [w for fr in frames for w in fr.warnings]
        for a, b in zip(frames, frames[1:]):
            if b.f != a.f + 1:
                self.warnings.append(f"frames {a.f} -> {b.f} are not consecutive; lags count captured frames")
        self.screen = screen or self._screen()
        self.passes = [self._passes(fr) for fr in frames]
        self.cat = {}
        for fi, fr in enumerate(frames):
            for n in fr.nodes:
                self.cat[(fi, n.pos)] = self.category(n)
        self._dirty_prefix = []

    # ---------- structure ----------
    def _screen(self):
        res = self.meta.get("resolution")
        if isinstance(res, str) and "x" in res:
            w, h = res.lower().split("x")[:2]
            return int(w), int(h)
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            return int(res[0]), int(res[1])
        dims = Counter()
        for fr in self.frames:
            for n in fr.nodes:
                for d in n.rtd or ():
                    dims[(d[0], d[1])] += 1
        if dims:
            return max(dims, key=lambda d: (d[0] * d[1], dims[d]))
        return None

    def _passes(self, fr):
        """Pass id per node position: runs of draws into the same targets in one list."""
        pid = []
        cur = -1
        last = None
        for n in fr.nodes:
            key = (n.l, tuple(n.rt), n.ds) if n.k in DRAW_KINDS else None
            if key is None or key != last:
                cur += 1
            pid.append(cur)
            last = key
        return pid

    def category(self, n):
        k = n.k
        if k.startswith("layer:") or n.src == "layer":
            return "larp layer"
        if k in CLEAR_KINDS:
            return "clear"
        if k in COPY_KINDS:
            return "copy/resolve"
        if k == "rt_build":
            return "rt build"
        sw, sh = self.screen or (0, 0)

        def cls(w, h, d=1):
            if d and d > 1:
                return "lut"
            if sw and abs(w - sw) <= 16 and abs(h - sh) <= 16:
                return "full"
            for sh_ in range(1, 6):
                if sw and abs(w - (sw >> sh_)) <= 1 and abs(h - (sh >> sh_)) <= 1:
                    return "sub"
            if max(w, h) <= 256:
                return "lut"
            if w == h:
                return "square"
            return "other"

        if k in DRAW_KINDS:
            if n.rtd is not None or n.dsd is not None:
                rts = [cls(d[0], d[1], d[2] if len(d) > 2 else 1) for d in (n.rtd or ())]
                ds = cls(n.dsd[0], n.dsd[1]) if n.dsd else None
            else:
                rts = [self._cls_bytes(s, 4) for s in n.rt]
                ds = self._cls_bytes(n.ds, 4) if n.ds else None
            if not rts:
                if ds is None:
                    return "draw (no targets)"
                if ds in ("square", "other", "sub") and ds != "full":
                    return "shadow"
                if ds == "full":
                    return "depth prepass"
                return "draw (depth only, small)"
            if all(c == "lut" for c in rts):
                return "lut/sky"
            if rts[0] == "full":
                if len(rts) >= 2:
                    return "g-buffer"
                return "forward (full-res, depth)" if n.ds else "fullscreen (lighting/post)"
            if rts[0] == "sub":
                return "post (downsampled)"
            return "draw (other targets)"
        if k in DISPATCH_KINDS:
            dims = list((n.wd or {}).values())
            if dims:
                c = [cls(d[0], d[1], d[2] if len(d) > 2 else 1) for d in dims]
                if all(x == "lut" for x in c):
                    return "compute: lut/sky"
                if "full" in c or "sub" in c:
                    return "compute: screen"
            return "compute: other"
        return k

    def _cls_bytes(self, span, bpp_guess):
        """Fallback class from bytes only (no dims on the tape)."""
        b = _sz(span)
        if b <= 256 * 256 * 8:
            return "lut"
        if self.screen:
            px = self.screen[0] * self.screen[1]
            for bpp in (1, 2, 4, 8, 16):
                if abs(b - px * bpp) <= 0.1 * px * bpp:
                    return "full"
        return "square"

    # ---------- alignment ----------
    def amap(self, fi, k):
        key = (fi, k)
        if key not in self._align:
            if fi - k < 0:
                self._align[key] = [None] * len(self.frames[fi].nodes)
            else:
                a, b = self.frames[fi - k].nodes, self.frames[fi].nodes
                self._align[key] = align(a, b, self.intern)
                self._quality[key] = quality(a, b, self._align[key])
        return self._align[key]

    def partner(self, fi, pos, k):
        if fi - k < 0:
            return None
        j = self.amap(fi, k)[pos]
        return None if j is None else self.frames[fi - k].nodes[j]

    def sources(self, n, j):
        key = (n.f, n.pos, j)
        if key not in self._src:
            fi = self.fidx[n.f]
            self._src[key] = self.windex.sources(fi, n.pos, n.r[j])
        return self._src[key]

    @property
    def fidx(self):
        if not hasattr(self, "_fidx"):
            self._fidx = {fr.f: i for i, fr in enumerate(self.frames)}
        return self._fidx

    def dirty_between(self, fi_lo, fi_hi, span):
        """CPU wrote any byte of span in frames (fi_lo, fi_hi]."""
        for fi in range(fi_lo + 1, fi_hi + 1):
            if overlaps_any(self.frames[fi].dirty, span[0], span[1]):
                return True
        return False


def oh_complete(n):
    if not n.oh or n.oh_cut:
        return False
    covered = {w for w, _ in n.oh}
    return covered >= set(range(len(n.w)))


def oh_equal(a, b):
    """True/False when both are hashed, None if either is not."""
    if not (oh_complete(a) and oh_complete(b)) or len(a.w) != len(b.w):
        return None
    return sorted(a.oh.items(), key=repr) == sorted(b.oh.items(), key=repr)


def write_hash(n, wi):
    if wi in n.oh_cut:
        return None
    items = sorted(((sub, h) for (w, sub), h in n.oh.items() if w == wi), key=repr)
    return tuple(items) if items else None


class LagResult:
    """Per node key (frame index, pos): U = its pass's outputs equal (None: not hashed),
    Uexec = its own outputs equal (None: cmd not hashed), P[mode] = provably same,
    Ppass[mode] = every cmd of its pass provably same."""

    def __init__(self):
        self.U = {}
        self.Uexec = {}
        self.Upass = {}
        self.Ppass = {m: {} for m in MODES}
        self.P = {m: {} for m in MODES}
        self.cause = {m: {} for m in MODES}


class T1:
    def __init__(self, cap, lags):
        self.cap = cap
        self.lags = sorted(set(k for k in lags if 0 < k < len(cap.frames)))
        self.res = {k: self._run(k) for k in self.lags}

    # ---------- U ----------
    def _pass_outputs(self, fi, pid):
        fr = self.cap.frames[fi]
        nodes = [n for n, p in zip(fr.nodes, self.cap.passes[fi]) if p == pid]
        final = {}
        order = []
        unknown = False
        for n in nodes:
            for wi, sp in enumerate(n.w):
                if sp not in order:
                    order.append(sp)
                if wi in n.oh_cut:
                    unknown = True
                for (w, sub), h in n.oh.items():
                    if w == wi:
                        final[(sp, sub)] = h
        for sp in order:
            if not any(key[0] == sp for key in final):
                unknown = True
        if unknown or not order:
            return None
        return [(_sz(sp), sub, final[(sp, sub)]) for sp in order
                for (s2, sub) in sorted((k for k in final if k[0] == sp), key=repr)]

    def _upass(self, fi, k):
        cap = self.cap
        pids = cap.passes[fi]
        m = cap.amap(fi, k)
        members = defaultdict(list)
        for pos, pid in enumerate(pids):
            members[pid].append(pos)
        out = {}
        for pid, poss in members.items():
            tgt = Counter(cap.passes[fi - k][m[p]] for p in poss if m[p] is not None)
            if not tgt:
                out[pid] = "unaligned"
                continue
            ppid = tgt.most_common(1)[0][0]
            a = self._pass_outputs(fi, pid)
            b = self._pass_outputs(fi - k, ppid)
            out[pid] = None if a is None or b is None else a == b
        return out

    # ---------- P ----------
    def _read_cause(self, n, n2, j, k, mode, lr):
        cap = self.cap
        if j in n.rh and j in n2.rh:
            return None if n.rh[j] == n2.rh[j] else "cbv_bytes"
        s0, s2 = n.r[j][0], n2.r[j][0]
        src, rem = cap.sources(n, j)
        src2, rem2 = cap.sources(n2, j)
        if len(src) != len(src2) or len(rem) != len(rem2):
            return "card_input"
        for (key, wi, a, b), (key2, wi2, a2, b2) in zip(src, src2):
            if a - s0 != a2 - s2 or b - s0 != b2 - s2:
                return "card_input"
            if key == key2 and wi == wi2:
                continue
            fm, pm = key
            if wi != wi2 or fm - k < 0 or key2[0] != fm - k or cap.amap(fm, k)[pm] != key2[1]:
                return "card_input"
            if lr.P[mode].get(key):
                continue
            if mode != "key":
                m1 = cap.frames[fm].nodes[pm]
                m2 = cap.frames[fm - k].nodes[key2[1]]
                h1, h2 = write_hash(m1, wi), write_hash(m2, wi)
                if h1 is not None and h1 == h2:
                    continue
            return "card_input"
        for (a, b), (a2, b2) in zip(rem, rem2):
            if a - s0 != a2 - s2 or b - s0 != b2 - s2:
                return "card_input"
        if rem:
            if n.r[j] != n2.r[j]:
                return "cpu_moved"
            fi = cap.fidx[n.f]
            for a, b in rem:
                if cap.dirty_between(fi - k, fi, (a, b)):
                    return "cpu_written"
        return None

    def _check(self, n, n2, k, mode, lr):
        if n2 is None:
            return ["unaligned"]
        causes = []
        if (n.k != n2.k or n.p != n2.p or n.shape != n2.shape or len(n.r) != len(n2.r)
                or [_sz(s) for s in n.w] != [_sz(s) for s in n2.w]
                or [_sz(s) for s in n.r] != [_sz(s) for s in n2.r]):
            return ["structure"]
        if n.rc != n2.rc:
            causes.append("root_constants")
        for j in range(len(n.r)):
            c = self._read_cause(n, n2, j, k, mode, lr)
            if c and c not in causes:
                causes.append(c)
        if n.u or n2.u:
            if not (mode == "cutoff_u" and lr.U.get((self.cap.fidx[n.f], n.pos))):
                causes.append("reads_unknown")
        return causes

    def _run(self, k):
        cap = self.cap
        lr = LagResult()
        for fi in range(k, len(cap.frames)):
            fr = cap.frames[fi]
            m = cap.amap(fi, k)
            upass = self._upass(fi, k)
            for n in fr.nodes:
                key = (fi, n.pos)
                n2 = None if m[n.pos] is None else cap.frames[fi - k].nodes[m[n.pos]]
                ue = False if n2 is None else oh_equal(n, n2)
                up = upass.get(cap.passes[fi][n.pos])
                up = False if up == "unaligned" else up
                lr.Uexec[key] = ue
                lr.Upass[key] = up
                lr.U[key] = up
                for mode in MODES:
                    causes = self._check(n, n2, k, mode, lr)
                    lr.P[mode][key] = not causes
                    lr.cause[mode][key] = causes
            pids = cap.passes[fi]
            for mode in MODES:
                allp = {}
                for n in fr.nodes:
                    pid = pids[n.pos]
                    allp[pid] = allp.get(pid, True) and lr.P[mode][(fi, n.pos)]
                for n in fr.nodes:
                    lr.Ppass[mode][(fi, n.pos)] = allp[pids[n.pos]]
        return lr
