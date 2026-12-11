#!/usr/bin/env python3
"""Synthetic tests of abverdict.py: python3 tools/replay/test_abverdict.py"""

import json
import os
import random
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abverdict as av  # noqa: E402

HEADER = "frame,repeat,queue,list,pass,name,calls,begin_us,end_us,ms"
PASSES = [("direct", "Frame/GBuffer"), ("direct", "Frame/Shadows, cascades"), ("compute", "Frame/Lighting"), ("direct", "")]


def q(text):
    return '"%s"' % text.replace('"', '""') if any(c in text for c in ',"\n') else text


def write_run(d, frames, cost, repeat=0, golden_state=None, present=None):
    """A replay output: timing.csv with one stretch per pass per frame of
    cost(frame, queue, pass) ms, oracle.tsv and present.tsv."""
    os.makedirs(d, exist_ok=True)
    lines = [HEADER]
    for f in frames:
        t = {"direct": 0.0, "compute": 0.0}
        for queue, p in PASSES:
            ms = cost(f, queue, p)
            b, e = t[queue], t[queue] + ms * 1000.0
            t[queue] = e
            lines.append("%d,%d,%s,title,%s,%s,3,%.3f,%.3f,%.4f" % (f, repeat, queue, q(p), q('ps "x"'), b, e, ms))
    with open(os.path.join(d, "timing.csv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    state = golden_state or (lambda f: "s%d" % f)
    pic = present or (lambda f: "p%d" % f)
    with open(os.path.join(d, "oracle.tsv"), "w") as fh:
        fh.write("frame\tkind\taddress\tsub\tvariant\thash\tmeta_hash\tcheckpoint\n")
        for f in frames:
            fh.write("%d\t3\t0x1000\t0\t0x0\t%s\t-\t\n" % (f, state(f)))
            fh.write("%d\t3\t0x2000\t1\t0x0\th2\t-\t\n" % f)
            fh.write("%d\t65535\t0x0\t0\t0x0\t%s\t-\t\n" % (f, pic(f)))
    with open(os.path.join(d, "present.tsv"), "w") as fh:
        fh.write("frame\trepeat\twidth\theight\tpixels_blake3\n")
        for f in frames:
            fh.write("%d\t%d\t1920\t1080\t%s\n" % (f, repeat, pic(f)))


def write_png(path, rows, filters=None):
    """An 8-bit RGB PNG of `rows` (lists of (r, g, b)), each row with its filter (default None)."""
    import struct
    import zlib

    h, w = len(rows), len(rows[0])
    raw, prev = bytearray(), bytes(w * 3)
    for y, row in enumerate(rows):
        cur = bytes(c for p in row for c in p)
        f = filters[y] if filters else 0
        out = bytearray()
        for x in range(w * 3):
            a = cur[x - 3] if x >= 3 else 0
            b = prev[x]
            c = prev[x - 3] if x >= 3 else 0
            pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
            pred = [0, a, b, (a + b) >> 1, a if pa <= pb and pa <= pc else (b if pb <= pc else c)][f]
            out.append((cur[x] - pred) & 0xFF)
        raw += bytes([f]) + out
        prev = cur

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b""))


class Verdict(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="abverdict-")
        self.rng = random.Random(7)

    def tearDown(self):
        shutil.rmtree(self.root)

    def runs(self, n, cost_a, cost_b, **kw):
        runs = []
        for i in range(n):
            for arm, cost in (("A", cost_a), ("B", cost_b)):
                d = os.path.join(self.root, "runs", "%s-r%02d" % (arm, i + 1))
                write_run(d, range(1, 6), cost, **kw.get(arm, {}))
                runs.append({"id": "%s-r%02d" % (arm, i + 1), "arm": arm, "dir": d, "exit": 0, "wall_s": 10.0})
        return runs

    def noisy(self, extra=None):
        base = {"Frame/GBuffer": 2.0, "Frame/Shadows, cascades": 1.5, "Frame/Lighting": 1.0, "": 0.3}

        def cost(f, queue, p):
            add = extra(f, p) if extra else 0.0
            return base[p] + add + self.rng.uniform(-0.03, 0.03)
        return cost

    def test_a_real_slowdown_in_one_pass_is_called_and_noise_is_not(self):
        runs = self.runs(5, self.noisy(), self.noisy(lambda f, p: 0.4 if p.startswith("Frame/Shadows") else 0.0))
        v = av.verdict([r for r in runs if r["arm"] == "A"], [r for r in runs if r["arm"] == "B"], [], None, 0.05, 0.01, 40, runs)
        self.assertTrue(v["valid"], v["problems"])
        calls = {(c["queue"], c["pass_"]): c for c in v["window"]}
        sh = calls[("direct", "Frame/Shadows, cascades")]
        self.assertEqual(sh["call"], "SLOWER")
        self.assertAlmostEqual(sh["delta_ms"], 0.4, delta=0.05)
        self.assertLess(sh["noise_ms"], 0.06)
        self.assertAlmostEqual(sh["p"], 2.0 / 252.0)
        for k in (("direct", "Frame/GBuffer"), ("compute", "Frame/Lighting"), ("direct", "(none)"), ("compute", "(all)")):
            self.assertEqual(calls[k]["call"], "not significant", k)
        self.assertEqual(calls[("direct", "(all)")]["call"], "SLOWER")
        self.assertEqual(calls[("frame", "span")]["call"], "SLOWER")
        per_frame = [c for c in v["frame_pass"] if c["call"] == "SLOWER"]
        self.assertEqual({c["pass_"] for c in per_frame}, {"Frame/Shadows, cascades"})
        self.assertEqual(len(per_frame), 5)

    def test_the_same_build_twice_is_not_significant_anywhere(self):
        runs = self.runs(6, self.noisy(), self.noisy())
        v = av.verdict([r for r in runs if r["arm"] == "A"], [r for r in runs if r["arm"] == "B"], [], None, 0.05, 0.01, 40, runs)
        self.assertEqual(v["significant_passes"], 0)
        self.assertEqual([c for c in v["frame_pass"] if c["call"] in ("faster", "SLOWER")], [])

    def test_a_shift_inside_the_noise_floor_is_not_significant(self):
        # One outlier repeat in A widens its floor past a 0.1 ms shift.
        def a(f, queue, p, n=[0]):
            n[0] += 1
            return 2.0 + (0.5 if n[0] <= len(PASSES) * 5 and p == "Frame/GBuffer" else 0.0)
        runs = self.runs(5, a, lambda f, queue, p: 2.1)
        v = av.verdict([r for r in runs if r["arm"] == "A"], [r for r in runs if r["arm"] == "B"], [], None, 0.05, 0.01, 40, runs)
        c = {(c["queue"], c["pass_"]): c for c in v["window"]}[("direct", "Frame/GBuffer")]
        self.assertGreater(c["noise_ms"], 0.4)
        self.assertEqual(c["call"], "not significant")

    def test_outputs_compare_per_frame_against_each_other_and_the_golden(self):
        golden = os.path.join(self.root, "cap", "golden")
        write_run(golden, range(1, 6), lambda f, queue, p: 1.0)
        runs = self.runs(2, self.noisy(), self.noisy(), B={"present": lambda f: "p%d" % f if f != 3 else "bad"})
        v = av.verdict([r for r in runs if r["arm"] == "A"], [r for r in runs if r["arm"] == "B"], [], golden, 0.05, 0.01, 40, runs)
        s = v["equality"]["summary"]
        self.assertEqual(s["present_a_eq_b"], {"equal": 4, "different": 1, "frames": 5})
        self.assertEqual(s["state_a_eq_b"]["different"], 0)
        self.assertEqual(s["present_a_eq_golden"]["different"], 0)
        self.assertEqual(s["present_b_eq_golden"]["different"], 1)
        self.assertEqual(s["state_b_eq_golden"], {"equal": 5, "different": 0, "frames": 5})
        self.assertEqual(v["equality"]["nondeterministic_frames"], {"A": 0, "B": 0})

    def test_a_trivial_picture_is_never_equal(self):
        """HOME-3048's rule (larp_gpu::replay::png): black on black is TRIVIAL, not equal."""
        golden = os.path.join(self.root, "golden")
        write_run(golden, range(1, 6), lambda f, q_, p: 1.0)
        runs = self.runs(2, self.noisy(), self.noisy())
        black = [[(0, 0, 0)] * 12 for _ in range(8)]
        real = [[((x * 20) % 256, (y * 30) % 256, 200) for x in range(12)] for y in range(8)]
        for d in [r["dir"] for r in runs] + [golden]:
            write_png(os.path.join(d, "present", "000001.png"), black)
            write_png(os.path.join(d, "present", "000002.png"), real)
        a = [r for r in runs if r["arm"] == "A"]
        b = [r for r in runs if r["arm"] == "B"]
        v = av.verdict(a, b, [], golden, 0.05, 0.01, 40, runs)
        rows = {r["frame"]: r for r in v["equality"]["frames"]}
        self.assertEqual(rows[1]["present_a_eq_b"], "trivial")
        self.assertEqual(rows[1]["state_a_eq_golden"], "trivial")
        self.assertIs(rows[2]["present_a_eq_b"], True)
        self.assertEqual(v["equality"]["summary"]["present_a_eq_b"]["trivial"], 1)
        self.assertEqual(v["equality"]["summary"]["present_a_eq_b"]["equal"], 4)
        self.assertEqual(v["trivial_frames"], 1)
        self.assertIn("TRIVIAL", av.markdown(v, "t", 40))

    def test_the_trivial_thresholds_are_larp_gpus(self):
        path = os.path.join(self.root, "p.png")

        def triv(px):
            write_png(path, [px])
            return av.trivial(path)

        self.assertIsNotNone(triv([(0, 0, 0)] * 100))
        self.assertIsNotNone(triv([(255, 255, 255)] + [(0, 0, 0)] * 99))
        self.assertIsNotNone(triv([(1, 1, 1)] * 100))
        self.assertIsNone(triv([(i, (i * 2) % 256, 200) for i in range(100)]))
        self.assertIsNone(av.trivial(os.path.join(self.root, "missing.png")))

    def test_the_plain_png_reader_undoes_every_filter(self):
        rng = random.Random(3)
        px = [[(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(9)] for _ in range(10)]
        path = os.path.join(self.root, "f.png")
        write_png(path, px, filters=[0, 1, 2, 3, 4, 4, 3, 2, 1, 0])
        real_pil = sys.modules.get("PIL")
        sys.modules["PIL"] = None  # the plain decoder, even where Pillow is installed
        try:
            w, h, ch, data = av.png_rgb(path)
        finally:
            if real_pil is None:
                del sys.modules["PIL"]
            else:
                sys.modules["PIL"] = real_pil
        self.assertEqual((w, h, ch), (9, 10, 3))
        self.assertEqual(data, bytes(c for row in px for p in row for c in p))

    def test_an_arm_that_differs_from_itself_is_not_valid(self):
        runs = self.runs(2, self.noisy(), self.noisy())
        b2 = [r for r in runs if r["id"] == "B-r02"][0]
        write_run(b2["dir"], range(1, 6), self.noisy(), golden_state=lambda f: "other")
        v = av.verdict([r for r in runs if r["arm"] == "A"], [r for r in runs if r["arm"] == "B"], [], None, 0.05, 0.01, 40, runs)
        self.assertFalse(v["valid"])
        self.assertTrue(any("arm B: output differs" in p for p in v["problems"]), v["problems"])

    def test_a_failed_run_or_missing_frames_make_it_not_valid(self):
        runs = self.runs(3, self.noisy(), self.noisy())
        runs[0]["exit"] = 3
        write_run(runs[3]["dir"], range(1, 4), self.noisy())
        v = av.verdict([r for r in runs if r["arm"] == "A"], [r for r in runs if r["arm"] == "B"], [], None, 0.05, 0.01, 40, runs)
        self.assertFalse(v["valid"])
        self.assertTrue(any("exited 3" in p for p in v["problems"]))
        self.assertTrue(any("different frames" in p for p in v["problems"]))

    def test_the_folder_mode_reads_ab_json_and_replay_diff_reports(self):
        out = os.path.join(self.root, "ab")
        os.makedirs(out)
        runs = self.runs(4, self.noisy(), self.noisy(lambda f, p: -0.3 if p == "Frame/Lighting" else 0.0))
        rep = os.path.join(out, "diff-A-vs-B.txt")
        with open(rep, "w") as fh:
            fh.write("A: x (x)\nB: y (y)\n\n== hashes (10 and 10 lines)\nframe     1: equal     2 equal, 0 different, 0 only in A, 0 only in B\n"
                     "frame     2: DIFFERENT 1 equal, 1 different, 0 only in A, 0 only in B\n\n== pictures\nframe     1: equal\n"
                     "frame     2: DIFFERENT  max abs diff 3, 10 of 100 pixels (10.0000%) -> d.png\n\n== work order\n"
                     "the same lists, passes and marks in the same order\n\nDIFFERENT\n")
        with open(os.path.join(out, "ab-runs.json"), "w", encoding="utf-8-sig") as fh:
            json.dump({"name": "async-copy", "runs": runs}, fh)
        with open(os.path.join(out, "ab-diffs.json"), "w") as fh:
            json.dump([{"name": "A-vs-B", "a": "x", "b": "y", "exit": 2, "report": rep}], fh)
        self.assertEqual(av.main([out]), 0)
        with open(os.path.join(out, "summary.md")) as fh:
            md = fh.read()
        with open(os.path.join(out, "summary.json")) as fh:
            js = json.load(fh)
        self.assertIn("# Replay A/B: async-copy", md)
        self.assertIn("| compute | Frame/Lighting |", md)
        self.assertIn("faster", md)
        d = js["replay_diff"][0]
        self.assertEqual((d["same"], d["hash_frames_different"], d["picture_frames_different"]), (False, 1, 1))
        self.assertEqual(d["work_order"], "the same lists, passes and marks in the same order")
        self.assertIn("pass", js["window"][0])
        self.assertTrue(js["valid"])

    def test_cli_with_run_folders(self):
        runs = self.runs(2, self.noisy(), self.noisy())
        md = os.path.join(self.root, "v.md")
        argv = ["--a"] + [r["dir"] for r in runs if r["arm"] == "A"] + ["--b"] + [r["dir"] for r in runs if r["arm"] == "B"] + ["--md", md, "--json", md + ".json"]
        self.assertEqual(av.main(argv), 0)
        with open(md) as fh:
            text = fh.read()
        self.assertIn("Verdict: VALID", text)
        self.assertIn("Too few repeats", text)
        self.assertIn("too few repeats", text)


class Stats(unittest.TestCase):
    def test_mann_whitney_exact_and_approx(self):
        self.assertAlmostEqual(av.mann_whitney_p([1, 2, 3], [4, 5, 6]), 0.1)
        self.assertAlmostEqual(av.mann_whitney_p([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]), 2 / 252.0)
        self.assertEqual(av.mann_whitney_p([1, 3, 5], [2, 4, 6]), 0.7)
        self.assertEqual(av.mann_whitney_p([1, 1, 1], [1, 1, 1]), 1.0)
        self.assertLess(av.mann_whitney_p([1, 1, 2, 2], [3, 3, 4, 4]), 0.05)
        self.assertIsNone(av.mann_whitney_p([], [1]))

    def test_the_csv_reader_takes_quotes_and_refuses_a_bad_header(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "timing.csv")
            with open(p, "w") as fh:
                fh.write(HEADER + "\r\n7,1,direct,title,\"Frame/Shadows, cascades\",\"ps \"\"tex\"\"\",12,0.000,1500.250,1.5003\r\n")
            r = av.read_timing(p)
            self.assertEqual((r[0]["pass"], r[0]["name"], r[0]["ms"]), ("Frame/Shadows, cascades", 'ps "tex"', 1.50025))
            with open(p, "w") as fh:
                fh.write("frame,repeat\n1,2\n")
            self.assertRaises(ValueError, av.read_timing, p)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
