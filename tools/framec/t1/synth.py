"""Synthetic frame tapes that mimic a deferred game frame, with known answers.

The generator simulates memory: every span holds a content hash, every cmd's outputs
are a hash of its program, its root constants (only when the program uses them) and
the bytes it truly reads. So output hashes are ground truth by construction, and the
generator records per cmd whether its output equals the aligned cmd's of the
previous frame (`truth`).

Frame (one compute list, one direct list):
  compute: transmittance LUT (frame counter in rc, unused), sky-view LUT (camera
           position), probe update (reads only static data but u=true), instance
           culling (reads a 1 MiB CPU-rewritten instance buffer + jittered view CB,
           output depends on camera position only)
  direct:  4 shadow cascades (clear + one draw per object; cascade 0/1 include the
           moving car), depth prepass + G-buffer MRT (jittered), lighting, TAA with
           ping-pong history, bloom downsample chain, tonemap, UI, particles (a
           varying number of draws inserted in the G-buffer pass)
Scenes: still, walk, pan; jitter Halton with a period, or off.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path

W, H = 1920, 1088


def hx(*parts):
    return hashlib.blake2b(repr(parts).encode(), digest_size=16).hexdigest()


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


class Mem:
    def __init__(self):
        self.next = 1 << 32
        self.content = {}

    def alloc(self, size, init=None):
        s = self.next
        self.next += (size + 0xFFFF) & ~0xFFFF
        span = (s, s + size)
        self.content[span] = init or hx("init", s)
        return span


class Scene:
    def __init__(self, scene="still", jitter=True, period=8, objects=24, seed=0,
                 pass_end_hash=True, dims=True, particles=True, car=True):
        self.scene = scene
        self.jitter = jitter
        self.period = period
        self.n_obj = objects
        self.seed = seed
        self.pass_end_hash = pass_end_hash
        self.dims = dims
        self.particles = particles
        self.has_car = car
        m = self.mem = Mem()
        self.cb_view = m.alloc(256)
        self.cb_pos = m.alloc(256)
        self.cb_sun = m.alloc(256)
        self.cb_ui = m.alloc(256)
        self.cb_casc = [m.alloc(256) for _ in range(4)]
        self.cb_obj = [m.alloc(256) for _ in range(objects + 1)]
        self.vb = [m.alloc(256 << 10) for _ in range(objects + 1)]
        self.instances = m.alloc(1 << 20)
        self.static_tex = m.alloc(4 << 20)
        self.trans_lut = m.alloc(256 * 64 * 8)
        self.sky_lut = m.alloc(192 * 108 * 8)
        self.probes = m.alloc(2 << 20)
        self.visible = m.alloc(64 << 10)
        self.shadow = [m.alloc(2048 * 2048 * 4) for _ in range(4)]
        self.depth = m.alloc(W * H * 4)
        self.gb = [m.alloc(W * H * 4) for _ in range(3)]
        self.light = m.alloc(W * H * 8)
        self.hist = [m.alloc(W * H * 8) for _ in range(2)]
        self.bloom = [m.alloc((W >> i) * (H >> i) * 8) for i in (1, 2, 3)]
        self.ldr = m.alloc(W * H * 4)
        self.ui = m.alloc(W * H * 4)
        self.bb = m.alloc(W * H * 4)
        self.fmt = {}

    # ---------- per frame inputs ----------
    def camera(self, f):
        if self.scene == "still":
            return (0.0, 0.0, 0.0), 0.0
        if self.scene == "walk":
            return (round(f * 0.05, 4), 0.0, 0.0), 0.0
        if self.scene == "pan":
            return (0.0, 0.0, 0.0), round(f * 0.5, 4)
        raise ValueError(self.scene)

    def jit(self, f):
        if not self.jitter:
            return (0.0, 0.0)
        i = f % self.period + 1
        return (halton(i, 2) - 0.5, halton(i, 3) - 0.5)

    def car(self, f):
        return (10.0 + f * 0.3, 0.0, 5.0) if self.has_car else (10.0, 0.0, 5.0)

    def frame(self, f):
        """Simulate frame f. Returns (tape lines, truth {(l, i): output signature})."""
        mem = self.mem.content
        lines = [{"t": "frame", "f": f, "cpu_ms": 16.6}]
        dirty = []
        pos, yaw = self.camera(f)
        jx, jy = self.jit(f)

        def cpu(span, value):
            mem[span] = hx("cpu", value)
            dirty.append(list(span))

        cpu(self.cb_view, ("view", pos, yaw, jx, jy))
        cpu(self.cb_pos, ("pos", pos))
        cpu(self.cb_sun, ("sun", 0.3))
        cpu(self.cb_ui, ("ui",))
        for i in range(4):
            g = 2.0 * 4 ** i
            q = tuple(math.floor(c / g) for c in pos)
            qy = math.floor(yaw / (5 * 2 ** i))
            cpu(self.cb_casc[i], ("casc", i, q, qy))
        for o in range(self.n_obj):
            cpu(self.cb_obj[o], ("obj", o))
        cpu(self.cb_obj[self.n_obj], ("car", self.car(f)))
        cpu(self.instances, ("instances",))
        lines.append({"t": "dirty", "spans": dirty})

        cmds = {0: [], 1: []}
        truth = {}

        def cmd(lst, k, prog, reads, writes, ms, rc=None, uses_rc=False, true_reads=None,
                rt=(), ds=None, u=False, rmw=True, pass_end=False, shape=None, wd=None):
            true_reads = reads if true_reads is None else true_reads
            ins = [mem[r] for r in true_reads]
            if rmw:
                ins += [mem[w] for w in writes]
                reads = list(reads) + [w for w in writes if w not in reads]
            out = []
            for wi, w in enumerate(writes):
                mem[w] = hx(prog, rc if uses_rc else None, ins, wi)
                out.append(mem[w])
            i = len(cmds[lst])
            o = {"t": "cmd", "l": 100 + lst, "i": i, "q": "compute" if lst == 0 else "direct",
                 "k": k, "src": "title", "p": list(prog), "r": [list(x) for x in reads],
                 "w": [list(x) for x in writes], "u": u, "rc": rc or "0"}
            if shape is not None:
                o["shape"] = shape
            if rt:
                o["rt"] = [list(x) for x in rt]
            if ds:
                o["ds"] = list(ds)
            rh = [[j, mem[r]] for j, r in enumerate(reads) if r[1] - r[0] <= 65536 and self._cpu(r)]
            if rh:
                o["rh"] = rh
            t0 = int(1e6 * (f * 100 + lst * 50)) + int(sum(c.get("_ms", 0) for c in cmds[lst]) * 1e6)
            o["ts"] = [t0, t0 + int(ms * 1e6)]
            o["_ms"] = ms
            if self.dims:
                if rt:
                    o["rtd"] = [list(self._dim(x)) for x in rt]
                if ds:
                    o["dsd"] = list(self._dim(ds))[:2] + ["40"]
                if wd:
                    o["wd"] = [[wi] + list(self._dim(w)) for wi, w in enumerate(writes) if w in wd]
            o["_hash"] = not pass_end
            o["_out"] = out
            cmds[lst].append(o)
            truth[(100 + lst, i)] = tuple(out)
            return o

        # compute list
        cmd(0, "dispatch", ("cs:trans",), [self.cb_sun], [self.trans_lut], 0.10,
            rc=hx("fc", f), shape=[8, 2, 1], rmw=False, wd=[self.trans_lut])
        cmd(0, "dispatch", ("cs:skyview",), [self.cb_pos, self.trans_lut], [self.sky_lut], 0.20,
            shape=[6, 4, 1], rmw=False, wd=[self.sky_lut])
        cmd(0, "dispatch", ("cs:probes",), [self.static_tex], [self.probes], 0.50, u=True,
            shape=[64, 1, 1], rmw=False)
        cmd(0, "dispatch", ("cs:cull",), [self.instances, self.cb_view], [self.visible], 0.30,
            true_reads=[self.instances, self.cb_pos], shape=[256, 1, 1], rmw=False)
        mem_pos_dep = None  # noqa: F841

        # shadows
        for c in range(4):
            cmd(1, "clear_dsv", (), [], [self.shadow[c]], 0.02, rmw=False, wd=[self.shadow[c]])
            objs = list(range(self.n_obj)) + ([self.n_obj] if c < 2 else [])
            for j, o in enumerate(objs):
                last = j == len(objs) - 1
                cmd(1, "draw_indexed", ("vs:shadow", "ps:none"),
                    [self.cb_casc[c], self.cb_obj[o], self.vb[o], self.visible],
                    [self.shadow[c]], 0.02, ds=self.shadow[c], pass_end=not last,
                    shape={"idx": 3000 + o, "inst": 1, "vtx": 0},
                    true_reads=[self.cb_casc[c], self.cb_obj[o], self.vb[o]])
        # depth prepass + gbuffer
        cmd(1, "clear_dsv", (), [], [self.depth], 0.03, rmw=False, wd=[self.depth])
        for g in self.gb:
            cmd(1, "clear_rtv", (), [], [g], 0.02, rmw=False, wd=[g])
        objs = list(range(self.n_obj + 1))
        n_part = (f * 7) % 3 if self.particles else 0
        draws = [("o", o) for o in objs]
        if n_part:
            at = 1 + (f * 5) % (len(draws) - 1)
            draws[at:at] = [("p", q) for q in range(n_part)]
        for j, (t, o) in enumerate(draws):
            last = j == len(draws) - 1
            if t == "o":
                cmd(1, "draw_indexed", ("vs:gbuf", "ps:gbuf"),
                    [self.cb_view, self.cb_obj[o], self.vb[o], self.static_tex],
                    self.gb + [self.depth], 0.03, rt=self.gb, ds=self.depth, pass_end=not last,
                    shape={"idx": 3000 + o, "inst": 1, "vtx": 0})
            else:
                cmd(1, "draw", ("vs:part", "ps:part"), [self.cb_view], self.gb + [self.depth], 0.01,
                    rt=self.gb, ds=self.depth, pass_end=not last, rc=hx("part", f, o), uses_rc=True,
                    shape={"vtx": 6, "inst": 40, "idx": 0})
        cmd(1, "draw", ("vs:fs", "ps:light"),
            self.gb + [self.depth] + self.shadow + [self.sky_lut, self.cb_view, self.probes],
            [self.light], 1.20, rt=[self.light], rmw=False, shape={"vtx": 3, "inst": 1, "idx": 0})
        src, dst = self.hist[(f + 1) % 2], self.hist[f % 2]
        cmd(1, "dispatch", ("cs:taa",), [self.light, src, self.cb_view], [dst], 0.40,
            shape=[240, 136, 1], rmw=False, wd=[dst])
        prev = dst
        for i, b in enumerate(self.bloom):
            cmd(1, "draw", ("vs:fs", "ps:down"), [prev], [b], 0.08 / (i + 1), rt=[b], rmw=False,
                shape={"vtx": 3, "inst": 1, "idx": 0})
            prev = b
        cmd(1, "draw", ("vs:fs", "ps:tonemap"), [dst] + self.bloom, [self.ldr], 0.25, rt=[self.ldr],
            rmw=False, shape={"vtx": 3, "inst": 1, "idx": 0})
        cmd(1, "clear_rtv", (), [], [self.ui], 0.01, rmw=False, wd=[self.ui])
        cmd(1, "draw", ("vs:ui", "ps:ui"), [self.cb_ui, self.static_tex], [self.ui], 0.05, rt=[self.ui],
            shape={"vtx": 600, "inst": 1, "idx": 0})
        cmd(1, "draw", ("vs:fs", "ps:comp"), [self.ldr, self.ui], [self.bb], 0.10, rt=[self.bb],
            rmw=False, shape={"vtx": 3, "inst": 1, "idx": 0})

        lines.append({"t": "submit", "q": "compute", "lists": [100], "seq": 0})
        lines.append({"t": "submit", "q": "direct", "lists": [101], "seq": 1})
        for lst in (0, 1):
            for o in cmds[lst]:
                out = o.pop("_out")
                hashed = o.pop("_hash")
                o.pop("_ms")
                lines.append(o)
                if hashed:
                    oh = {"t": "oh", "l": o["l"], "i": o["i"], "oh": [[wi, h] for wi, h in enumerate(out)],
                          "oh_at": "cmd" if o["k"] not in ("draw", "draw_indexed") else "pass_end"}
                    lines.append(oh)
        return lines, truth

    def _cpu(self, span):
        return span in ((self.cb_view, self.cb_pos, self.cb_sun, self.cb_ui) + tuple(self.cb_casc)
                        + tuple(self.cb_obj))

    def _dim(self, span):
        if span in self.shadow:
            return (2048, 2048, 1, "40")
        if span == self.trans_lut:
            return (256, 64, 1, "10")
        if span == self.sky_lut:
            return (192, 108, 1, "10")
        for i, b in enumerate(self.bloom):
            if span == b:
                return (W >> (i + 1), H >> (i + 1), 1, "10")
        if span in (self.light,) + tuple(self.hist):
            return (W, H, 1, "10")
        return (W, H, 1, "28")


def write_capture(folder, frames=12, **kw):
    """Write tape-<f>.jsonl.gz + meta.json. Returns the per-frame truth dicts."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sc = Scene(**kw)
    truths = {}
    for f in range(frames):
        lines, truth = sc.frame(f)
        truths[f] = truth
        with gzip.open(folder / f"tape-{f}.jsonl.gz", "wt") as fh:
            for o in lines:
                fh.write(json.dumps(o) + "\n")
    meta = {"synthetic": True, "resolution": f"{W}x{H}", "frames": [0, frames - 1],
            "jitter_period": kw.get("period", 8) if kw.get("jitter", True) else 0,
            "scene": kw.get("scene", "still")}
    (folder / "meta.json").write_text(json.dumps(meta))
    return truths


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--scene", default="still", choices=["still", "walk", "pan"])
    ap.add_argument("--no-jitter", action="store_true")
    ap.add_argument("--period", type=int, default=8)
    ap.add_argument("--objects", type=int, default=24)
    a = ap.parse_args()
    write_capture(a.out, frames=a.frames, scene=a.scene, jitter=not a.no_jitter, period=a.period,
                  objects=a.objects)
