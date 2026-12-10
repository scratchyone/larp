"""Known-answer tests for the T1 analysis on synthetic tapes. Run: python3 -m unittest test_t1"""
import csv
import tempfile
import unittest
from pathlib import Path

import analyze
import synth
from align import align, quality
from t1 import Capture, T1
from tape import load_capture, parse_lines

MB = 1 << 20
CB = (0x1000_0000, 0x1000_0100)      # small CPU constant buffer
CB2 = (0x1000_1000, 0x1000_1100)
BIG = (0x2000_0000, 0x2010_0000)     # 1 MiB CPU buffer, no rh
TEX_A = (0x3000_0000, 0x3040_0000)   # textures
TEX_B = (0x3100_0000, 0x3140_0000)
OUT1 = (0x4000_0000, 0x4040_0000)
OUT2 = (0x4100_0000, 0x4140_0000)
RT = (0x5000_0000, 0x5080_0000)
DS = (0x5100_0000, 0x5180_0000)


def cmd(k="dispatch", p=("cs:a",), r=(), w=(), ms=1.0, rc="0", rh=None, oh=None, u=False, rt=(), ds=None,
        shape=(1, 1, 1), **extra):
    o = {"t": "cmd", "k": k, "p": list(p), "r": [list(x) for x in r], "w": [list(x) for x in w], "u": u,
         "rc": rc, "shape": list(shape) if isinstance(shape, tuple) else shape, "_ms": ms}
    if rt:
        o["rt"] = [list(x) for x in rt]
    if ds:
        o["ds"] = list(ds)
    if rh:
        o["rh"] = [[j, h] for j, h in rh.items()]
    if oh is not None:
        o["oh"] = [[j, h] for j, h in enumerate(oh)] if isinstance(oh, (list, tuple)) else oh
    o.update(extra)
    return o


def frame(f, cmds, dirty=()):
    lines = [{"t": "frame", "f": f}, {"t": "dirty", "spans": [list(d) for d in dirty]},
             {"t": "submit", "q": "direct", "lists": [1], "seq": 0}]
    t = 0
    for i, c in enumerate(cmds):
        c = dict(c)
        ms = c.pop("_ms")
        c.update({"l": 1, "i": i, "ts": [t, t + int(ms * 1e6)]})
        t += int(ms * 1e6)
        lines.append(c)
    return parse_lines(lines)


def run(frames, lags=(1,)):
    cap = Capture(frames)
    return cap, T1(cap, list(lags))


def key(fi, pos):
    return (fi, pos)


class KnownAnswers(unittest.TestCase):
    def test_root_constant_change_is_u_not_p(self):
        fr = [frame(f, [cmd(r=[CB], w=[OUT1], rc=f"fc{f}", rh={0: "cb"}, oh=["lut"])], dirty=[CB]) for f in range(3)]
        cap, t = run(fr)
        lr = t.res[1]
        for fi in (1, 2):
            self.assertTrue(lr.U[key(fi, 0)])
            self.assertFalse(lr.Ppass["cutoff"][key(fi, 0)])
            self.assertEqual(lr.cause["cutoff"][key(fi, 0)], ["root_constants"])

    def test_early_cutoff_makes_consumer_provable(self):
        # producer's input bytes change (rh), its output does not; consumer reads producer's output
        fr = [frame(f, [cmd(p=("cs:prod",), r=[CB], w=[OUT1], rh={0: f"cb{f}"}, oh=["same"]),
                        cmd(p=("cs:cons",), r=[OUT1], w=[OUT2], oh=["out2"], ms=2.0)], dirty=[CB]) for f in range(3)]
        cap, t = run(fr)
        lr = t.res[1]
        self.assertEqual(lr.cause["key"][key(2, 0)], ["cbv_bytes"])
        self.assertEqual(lr.cause["key"][key(2, 1)], ["card_input"])
        self.assertFalse(lr.P["key"][key(2, 1)])
        self.assertTrue(lr.P["cutoff"][key(2, 1)])
        rows = analyze.Census(cap, [1]).lag_rows(1)
        self.assertAlmostEqual(analyze.mean(rows, "U"), 3.0)
        self.assertAlmostEqual(analyze.mean(rows, "P_key"), 0.0)
        self.assertAlmostEqual(analyze.mean(rows, "P_cutoff"), 2.0)
        self.assertAlmostEqual(analyze.mean(rows, "gap_cbv_bytes"), 1.0)

    def test_unknown_reads_resolved_lever(self):
        fr = [frame(f, [cmd(r=[TEX_A], w=[OUT1], u=True, oh=["x"], ms=0.5)]) for f in range(2)]
        cap, t = run(fr)
        lr = t.res[1]
        self.assertTrue(lr.U[key(1, 0)])
        self.assertEqual(lr.cause["cutoff"][key(1, 0)], ["reads_unknown"])
        self.assertTrue(lr.P["cutoff_u"][key(1, 0)])

    def test_unknown_reads_not_resolved_when_output_changed(self):
        fr = [frame(f, [cmd(r=[TEX_A], w=[OUT1], u=True, oh=[f"x{f}"])]) for f in range(2)]
        cap, t = run(fr)
        self.assertFalse(t.res[1].P["cutoff_u"][key(1, 0)])

    def test_inserted_draw_keeps_neighbours_aligned(self):
        def draws(extra):
            ds = [cmd(k="draw", p=("vs:a", "ps:a"), r=[CB], w=[RT], rt=[RT], shape={"vtx": 100 + j}) for j in range(6)]
            if extra:
                ds.insert(3, cmd(k="draw", p=("vs:p", "ps:p"), r=[CB], w=[RT], rt=[RT], shape={"vtx": 6}))
            return ds
        a, b = frame(0, draws(False)), frame(1, draws(True))
        m = align(a.nodes, b.nodes)
        self.assertEqual(m, [0, 1, 2, None, 3, 4, 5])
        q = quality(a.nodes, b.nodes, m)
        self.assertEqual((q["inserted"], q["deleted"], q["unmatched_runs"]), (1, 0, 1))
        c = frame(2, draws(False))
        self.assertEqual(align(b.nodes, c.nodes), [0, 1, 2, 4, 5, 6])

    def test_repeated_identical_tokens_align_by_exact_key_first(self):
        mk = lambda rcs: frame(0, [cmd(rc=rc, w=[OUT1]) for rc in rcs])
        a, b = mk(["a", "b", "c", "d"]), mk(["b", "c", "d"])
        self.assertEqual(align(a.nodes, b.nodes), [1, 2, 3])

    def test_pingpong_texture_provable_at_lag2_only(self):
        # reads a CPU texture whose address alternates A/B with the same bytes and no rh
        fr = [frame(f, [cmd(r=[TEX_A if f % 2 else TEX_B], w=[OUT1], oh=["o"])]) for f in range(4)]
        cap, t = run(fr, lags=(1, 2))
        self.assertEqual(t.res[1].cause["cutoff"][key(3, 0)], ["cpu_moved"])
        self.assertTrue(t.res[2].P["cutoff"][key(3, 0)])
        census = analyze.Census(cap, [1, 2])
        row = census.lagset_row("2", [1, 2])
        self.assertAlmostEqual(row["P_cutoff"], 1.0)
        self.assertAlmostEqual(row["retained_MiB_max"], 2 * (OUT1[1] - OUT1[0]) / MB)

    def test_pingpong_render_target_aligns_by_role(self):
        # TAA-style: read history X, write Y, swap every frame; history content is stable
        def f_(f):
            src, dst = (OUT1, OUT2) if f % 2 else (OUT2, OUT1)
            return frame(f, [cmd(p=("cs:taa",), r=[src], w=[dst], oh=["h"])])
        cap, t = run([f_(f) for f in range(4)], lags=(1, 2))
        self.assertTrue(t.res[1].U[key(2, 0)])
        self.assertTrue(t.res[1].P["cutoff"][key(3, 0)])
        self.assertTrue(t.res[2].P["cutoff"][key(3, 0)])

    def test_dirty_journal_vs_read_hash(self):
        fr = [frame(f, [cmd(p=("cs:big",), r=[BIG], w=[OUT1], oh=["o"]),
                        cmd(p=("cs:cb",), r=[CB], w=[OUT2], rh={0: "same"}, oh=["o2"])], dirty=[BIG, CB])
              for f in range(2)]
        cap, t = run(fr)
        self.assertEqual(t.res[1].cause["cutoff"][key(1, 0)], ["cpu_written"])
        self.assertTrue(t.res[1].P["cutoff"][key(1, 1)])
        fr = [frame(f, [cmd(p=("cs:big",), r=[BIG], w=[OUT1], oh=["o"])]) for f in range(2)]
        cap, t = run(fr)
        self.assertTrue(t.res[1].P["key"][key(1, 0)])

    def test_self_read_write_uav_needs_cutoff(self):
        # a UAV binding counts as read+write of its own range: proof by keys alone never starts
        fr = [frame(f, [cmd(r=[CB, OUT1], w=[OUT1], rh={0: "c"}, oh=["s"])]) for f in range(4)]
        cap, t = run(fr)
        self.assertFalse(any(t.res[1].P["key"][key(fi, 0)] for fi in (1, 2, 3)))
        self.assertFalse(t.res[1].P["cutoff"][key(1, 0)])  # frame 0's own input predates the capture
        self.assertTrue(all(t.res[1].P["cutoff"][key(fi, 0)] for fi in (2, 3)))

    def test_oh_lines_join_and_pass_end_hash(self):
        lines = [{"t": "frame", "f": 0}, {"t": "submit", "lists": [7], "seq": 0}]
        for i in range(3):
            lines.append({"t": "cmd", "l": 7, "i": i, "k": "draw", "p": ["vs", "ps"], "r": [list(CB)],
                          "w": [list(RT)], "rt": [list(RT)], "ts": [0, 1000000]})
        lines.append({"t": "oh", "l": 7, "i": 2, "oh": [[0, "h", [0, 0]]], "oh_at": "pass_end"})
        fr = parse_lines(lines)
        self.assertEqual(fr.nodes[2].oh, {(0, (0, 0)): "h"})
        self.assertEqual(fr.nodes[2].oh_at, "pass_end")
        self.assertEqual(fr.warnings, [])
        fr1 = parse_lines([dict(x, f=1) if x["t"] == "frame" else x for x in lines])
        cap, t = run([fr, fr1])
        self.assertTrue(all(t.res[1].U[key(1, j)] for j in range(3)))
        self.assertIsNone(t.res[1].Uexec[key(1, 0)])

    def test_oh_cut_is_unknown(self):
        fr = [frame(f, [cmd(w=[OUT1], oh=["x"], oh_cut=[0])]) for f in range(2)]
        cap, t = run(fr)
        self.assertIsNone(t.res[1].U[key(1, 0)])

    def test_in_place_vs_restore(self):
        # a provable clear followed by draws that change: skipping only the clear is wrong in place
        def f_(f, draw_same):
            return frame(f, [cmd(k="clear_rtv", p=(), w=[RT], oh=["c"], shape=None),
                             cmd(k="draw", p=("vs", "ps"), r=[CB, RT], w=[RT], rt=[RT], rh={0: "c" if draw_same else f"c{f}"},
                                 oh=["d" if draw_same else f"d{f}"])], dirty=[CB])
        census = analyze.Census(Capture([f_(0, False), f_(1, False)]), [1])
        self.assertEqual(census.in_place(1), {0: False})
        census = analyze.Census(Capture([f_(0, True), f_(1, True)]), [1])
        self.assertEqual(census.in_place(1), {0: True, 1: True})

    def test_tile_lever(self):
        def f_(f):
            return frame(f, [cmd(w=[OUT1], r=[CB], rh={0: f"c{f}"}, oh=[f"x{f}"],
                                 oht=[[0, 64, ["a", "b", "c", f"d{f}"]]], ms=4.0)], dirty=[CB])
        census = analyze.Census(Capture([f_(f) for f in range(3)]), [1])
        row = census.tile_row(1)
        self.assertAlmostEqual(row["U"], 3.0)


class SyntheticGame(unittest.TestCase):
    def capture(self, **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        truth = synth.write_capture(d.name, **kw)
        meta, frames = load_capture(d.name)
        return d.name, truth, Capture(frames, meta)

    def test_jitter_period_memo(self):
        path, _, cap = self.capture(frames=12, period=4, scene="still", particles=False, car=False)
        census = analyze.Census(cap, [1, 2, 3, 4])
        cats1 = {r["category"]: r for r in census.by_category(1, [1])}
        cats4 = {r["category"]: r for r in census.by_category(1, [1, 2, 3, 4])}
        self.assertAlmostEqual(cats1["g-buffer"].get("U", 0), 0.0)
        self.assertAlmostEqual(cats4["g-buffer"]["U_best"], cats4["g-buffer"]["gpu_ms"])
        self.assertAlmostEqual(cats4["g-buffer"]["P_cutoff_best"], cats4["g-buffer"]["gpu_ms"])
        self.assertAlmostEqual(cats1["shadow"]["P_cutoff"], cats1["shadow"]["gpu_ms"])
        self.assertAlmostEqual(cats1["shadow"].get("P_key", 0), 0.0)  # culling output feeds shadows
        self.assertAlmostEqual(census.lagset_row("4", [1, 2, 3, 4])["P_cutoff"] - census.lagset_row("1", [1])["P_cutoff"],
                               0.75 + 1.2, places=6)  # g-buffer draws + lighting come back at lag 4

    def test_jitter_off_capture(self):
        path, _, cap = self.capture(frames=4, jitter=False, scene="still", particles=False, car=False)
        census = analyze.Census(cap, [1])
        cats = {r["category"]: r for r in census.by_category(1, [1])}
        self.assertAlmostEqual(cats["g-buffer"]["U"], cats["g-buffer"]["gpu_ms"])
        self.assertAlmostEqual(cats["compute: screen"].get("U", 0), 0.0)  # TAA accumulates

    def test_u_matches_generator_truth_and_p_is_sound(self):
        for scene in ("still", "walk", "pan"):
            path, truth, cap = self.capture(frames=8, period=4, scene=scene)
            t = T1(cap, [1, 2, 4])
            for k, lr in t.res.items():
                for fi in range(k, len(cap.frames)):
                    m = cap.amap(fi, k)
                    for n in cap.frames[fi].nodes:
                        kk = (fi, n.pos)
                        if lr.P["cutoff_u"][kk] or lr.P["key"][kk]:
                            self.assertTrue(lr.Uexec[kk] is not False, (scene, k, kk, n.p))
                        if n.oh and m[n.pos] is not None:
                            n2 = cap.frames[fi - k].nodes[m[n.pos]]
                            same = truth[n.f][(n.l, n.i)] == truth[n2.f][(n2.l, n2.i)]
                            self.assertEqual(lr.Uexec[kk], same, (scene, k, kk, n.p))
                        if lr.Ppass["cutoff"][kk]:
                            self.assertTrue(lr.U[kk], (scene, k, kk, n.p))

    def test_walk_gap_causes(self):
        path, _, cap = self.capture(frames=6, period=4, scene="walk")
        census = analyze.Census(cap, [1])
        gap = {}
        for fi in range(1, 6):
            for c, v in census.gap(fi, 1).items():
                gap[c] = gap.get(c, 0) + v / 5
        self.assertAlmostEqual(gap["root_constants"], 0.10)   # transmittance LUT: unused frame counter
        self.assertAlmostEqual(gap["reads_unknown"], 0.50)    # probe update
        self.assertAlmostEqual(gap["card_input"], 2 * 24 * 0.02)  # far cascades' draws read the changed culling output

    def test_categories_with_and_without_dims(self):
        for dims in (True, False):
            path, _, cap = self.capture(frames=2, dims=dims)
            got = {}
            for n in cap.frames[0].nodes:
                got.setdefault("|".join(n.p) or n.k, cap.cat[(0, n.pos)])
            self.assertEqual(got["vs:gbuf|ps:gbuf"], "g-buffer", dims)
            self.assertEqual(got["vs:fs|ps:light"], "fullscreen (lighting/post)", dims)
            if dims:  # bytes alone cannot tell a 2048^2 D32 shadow map from a full-res RGBA16F target
                self.assertEqual(got["vs:shadow|ps:none"], "shadow")
                self.assertEqual(got["cs:trans"], "compute: lut/sky")
                self.assertEqual(got["vs:fs|ps:down"], "post (downsampled)")

    def test_cli_writes_outputs(self):
        path, _, _ = self.capture(frames=6, period=4, scene="walk")
        off = tempfile.TemporaryDirectory()
        self.addCleanup(off.cleanup)
        synth.write_capture(off.name, frames=3, jitter=False, scene="walk")
        out = Path(path) / "out"
        analyze.main([path, "--jitter-off", off.name, "--out", str(out), "--lags", "1-5", "--nodes"])
        for name in ("summary.md", "levers.csv", "frames.csv", "categories.csv", "programs.csv", "gap.csv",
                     "alignment.csv", "nodes.csv"):
            self.assertTrue((out / name).stat().st_size > 0, name)
        md = (out / "summary.md").read_text()
        self.assertIn("jitter-off capture: U (lag 1)", md)
        self.assertIn("4-entry (lags 1-4, jitter period)", md)
        with open(out / "levers.csv") as fh:
            levers = list(csv.DictReader(fh))
        self.assertTrue(any(r["lever"].startswith("P + early cutoff") for r in levers))


if __name__ == "__main__":
    unittest.main()
