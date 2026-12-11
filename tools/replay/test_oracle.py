#!/usr/bin/env python3
"""Tests of oracle.py on synthetic replay folders (no GPU, no game data).

    python3 tools/replay/test_oracle.py          (picture tests need numpy + flip-evaluator; skipped without)
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402

try:
    import flip_evaluator  # noqa: F401
    import numpy as np

    HAVE_FLIP = True
except ImportError:
    HAVE_FLIP = False

HEADER = "frame\tkind\taddress\tsub\tvariant\thash\tmeta_hash\tcheckpoint\n"
BUF = (8, 0x1000, 0, 0)
RT = (1, 0x20000, 0, 0xAB)
DEPTH = (2, 0x30000, 0, 0xCD)
PIC = (0xFFFF, 0, 0, 0)


def line(frame, key, h, cp=""):
    return f"{frame}\t{key[0]}\t{key[1]:#x}\t{key[2]}\t{key[3]:#x}\t{h}\t-\t{cp}\n"


def make_run(root: Path, name: str, frames: dict, checkpoints: dict | None = None, subs: list | None = None) -> Path:
    """frames: {frame: {key: hash}} at the frame's end; checkpoints: {(frame, cp): {key: hash}}."""
    d = root / name
    (d / "present").mkdir(parents=True, exist_ok=True)
    (d / "oracle.tsv").write_text(HEADER + "".join(line(f, k, h) for f, ks in frames.items() for k, h in ks.items()))
    if checkpoints is not None:
        (d / "checkpoints.tsv").write_text(
            HEADER + "".join(line(f, k, h, cp) for (f, cp), ks in checkpoints.items() for k, h in ks.items()))
    if subs is not None:
        (d / "submissions.tsv").write_text("frame\tindex\tseq\tqueue\tlists\n" + "".join(subs))
    return d


def write_present(run: Path, frame: int, px):
    """An R16G16B16A16_FLOAT scRGB present."""
    h, w, _ = px.shape
    rgba = np.concatenate([px, np.ones((h, w, 1))], -1).astype(np.float16)
    (run / "present" / f"{frame:06}.bin").write_bytes(rgba.tobytes())
    (run / "present" / f"{frame:06}.json").write_text(json.dumps(
        {"format": 10, "width": w, "height": h, "row_pitch": w * 8, "color_space": "scrgb", "frame": frame}))


def write_dump(run: Path, frame: int, key, fmt: int, data: bytes, w=8, h=8, bpp=8):
    name = f"{oracle.KIND[key[0]]}-{key[1]:x}-{key[2]}-{key[3]:016x}"
    d = run / "dump" / str(frame)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.bin").write_bytes(data)
    (d / f"{name}.json").write_text(json.dumps({"format": fmt, "width": w, "height": h, "row_pitch": w * bpp}))


class Args:
    def __init__(self, **kw):
        self.capture, self.base2, self.probe_a, self.probe_b, self.bisect, self.maps = "", None, None, None, None, False
        self.__dict__.update(kw)


class Compare(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name)

    def tearDown(self):
        self.t.cleanup()

    def test_identical_runs_are_exact(self):
        fr = {1: {BUF: "a", RT: "b", PIC: "p"}, 2: {BUF: "c", PIC: "q"}}
        a, b = make_run(self.root, "a", fr), make_run(self.root, "b", fr)
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="exact", out=str(self.root / "v")))
        self.assertEqual(r["verdict"], "EXACT")
        self.assertTrue((self.root / "v" / "verdict.md").is_file())

    def test_exact_tier_fails_on_any_piece_and_writes_the_probe_keys(self):
        a = make_run(self.root, "a", {1: {BUF: "a", RT: "b", PIC: "p"}, 2: {BUF: "c", PIC: "q"}})
        b = make_run(self.root, "b", {1: {BUF: "a", RT: "b", PIC: "p"}, 2: {BUF: "X", PIC: "q"}})
        cmp = oracle.compare_runs(a, b)
        self.assertEqual(oracle.differing_frames(cmp), [2])
        self.assertEqual(oracle.write_keys(cmp, self.root / "k.tsv"), 1)
        self.assertIn("2\t8\t0x1000\t0\t0x0", (self.root / "k.tsv").read_text())
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="exact", out=str(self.root / "v")))
        self.assertEqual((r["verdict"], r["frames"][1]["verdict"], r["frames"][2]["verdict"]), ("FAIL", "EXACT", "FAIL"))

    def test_a_base_that_differs_from_itself_is_inconclusive_not_a_fail(self):
        a = make_run(self.root, "a", {1: {BUF: "a"}})
        a2 = make_run(self.root, "a2", {1: {BUF: "z"}})
        b = make_run(self.root, "b", {1: {BUF: "y"}})
        r = oracle.verdict(Args(base=str(a), base2=str(a2), cand=str(b), tier="exact", out=str(self.root / "v")))
        self.assertEqual(r["frames"][1]["verdict"], "INCONCLUSIVE")
        self.assertFalse(r["base_deterministic"])

    def test_checkpoints_name_the_first_differing_submission(self):
        cps_a = {(3, "s0000"): {BUF: "1"}, (3, "s0001"): {BUF: "2"}, (3, "s0002"): {BUF: "3"}}
        cps_b = {(3, "s0000"): {BUF: "1"}, (3, "s0001"): {BUF: "X"}, (3, "s0002"): {BUF: "Y"}}
        a = make_run(self.root, "a", {3: {BUF: "3"}}, cps_a)
        b = make_run(self.root, "b", {3: {BUF: "Y"}}, cps_b)
        self.assertEqual(oracle.compare_runs(a, b)["frames"][3]["first_checkpoint"], "s0001")

    def test_depth_twins_always_fail_the_perceptual_tier(self):
        a = make_run(self.root, "a", {1: {DEPTH: "a"}})
        b = make_run(self.root, "b", {1: {DEPTH: "b"}})
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="perceptual", out=str(self.root / "v")))
        self.assertEqual(r["verdict"], "FAIL")
        self.assertIn("depth", r["frames"][1]["why"][0])

    def test_a_fix_reports_changes_without_failing(self):
        a = make_run(self.root, "a", {1: {BUF: "a", RT: "b"}})
        b = make_run(self.root, "b", {1: {BUF: "x", RT: "y"}})
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="fix", out=str(self.root / "v")))
        self.assertEqual(r["verdict"], "CHANGED")

    def test_piece_classes(self):
        self.assertEqual(oracle.piece_class(RT, {"format": 10}), "colour")
        self.assertEqual(oracle.piece_class(RT, {"format": 40}), "depth")
        self.assertEqual(oracle.piece_class(RT, {"format": 39}), "exact")  # R32_TYPELESS: could be depth
        self.assertEqual(oracle.piece_class(RT, {"format": 42}), "exact")  # R32_UINT
        self.assertEqual(oracle.piece_class(RT, None), "exact")  # format unknown: exact
        self.assertEqual(oracle.piece_class(BUF, None), "exact")
        self.assertEqual(oracle.piece_class(PIC, None), "picture")

    def test_summary_takes_the_worst_capture(self):
        for name, v in (("cap1", "EXACT"), ("cap2", "REVIEW")):
            d = self.root / name / "verdict"
            d.mkdir(parents=True)
            (d / "verdict.json").write_text(json.dumps({"verdict": v, "frames": {"1": {"verdict": v}}}))
        s = oracle.summary(self.root)
        self.assertEqual(s["verdict"], "REVIEW")
        self.assertIn("cap2", (self.root / "summary.md").read_text())


class Bisect(unittest.TestCase):
    """Two lists in the differing submission (3 then 5 work calls); calls from #6 on differ."""

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name)

    def tearDown(self):
        self.t.cleanup()

    def test_binary_search_finds_the_first_differing_draw(self):
        sub = "4\t1\t500\t0xc0\t0xa0@100:3:Shadows ; 0xb0@200:5:GBuffer|GBuffer/Opaque\n"
        sub0 = "4\t0\t400\t0xc0\t0xd0@50:2:Depth\n"
        cps_a = {(4, "s0000"): {BUF: "1"}, (4, "s0001"): {BUF: "2"}}
        cps_b = {(4, "s0000"): {BUF: "1"}, (4, "s0001"): {BUF: "X"}}
        pa = make_run(self.root, "pa", {4: {BUF: "2"}}, cps_a, [sub0, sub])
        pb = make_run(self.root, "pb", {4: {BUF: "X"}}, cps_b, [sub0, sub])
        state = self.root / "s.json"
        out = oracle.bisect_init(pa, pb, 4, state)
        bad, steps = 6, 0
        while out.startswith("CUT "):
            spec = out[4:]
            parts = [tuple(map(int, p.split(":"))) for p in spec.split(",")]
            self.assertEqual([p[0] for p in parts], [100, 200])
            p = sum(k for _, k in parts)
            ka, kb = parts[0][1], parts[1][1]
            at = "GBuffer/Opaque" if kb >= 2 else ("GBuffer" if kb == 1 else "Shadows")
            line_ = f"4\t1\t500\t0xc0\t0xa0@100:3:Shadows cut {ka} skipped {3 - ka} at Shadows ; 0xb0@200:5:GBuffer cut {kb} skipped {5 - kb} at {at}\n"
            steps += 1
            ca = make_run(self.root, f"ca{steps}", {}, {(4, "cut"): {BUF: "same"}}, [line_])
            cb = make_run(self.root, f"cb{steps}", {}, {(4, "cut"): {BUF: "diff" if p >= bad else "same"}}, [line_])
            out = oracle.bisect_step(state, ca, cb)
        self.assertTrue(out.startswith("DONE "), out)
        res = json.loads(out[5:])
        self.assertEqual((res["work_call_in_submission"], res["list_index"], res["work_call"]), (6, 1, 3))
        self.assertEqual(res["pass"], "GBuffer/Opaque")
        self.assertLessEqual(steps, 3)

    def test_cut_specs_cover_the_whole_submission(self):
        lists = [{"seq": 100, "work": 3}, {"seq": 200, "work": 5}]
        self.assertEqual(oracle.cut_spec(lists, 0), "100:0,200:0")
        self.assertEqual(oracle.cut_spec(lists, 4), "100:3,200:1")
        self.assertEqual(oracle.cut_spec(lists, 8), "100:3,200:5")


@unittest.skipUnless(HAVE_FLIP, "numpy + flip-evaluator")
class Pictures(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name)
        rng = np.random.default_rng(7)
        self.px = rng.uniform(0.05, 4.0, (64, 96, 3))

    def tearDown(self):
        self.t.cleanup()

    def runs(self, px_b, extra_b=None, cps=None):
        fa = {1: {RT: "r", PIC: "p"}}
        fb = {1: {RT: "r2", PIC: "p2", **(extra_b or {})}}
        a = make_run(self.root, "a", fa, cps[0] if cps else None)
        b = make_run(self.root, "b", fb, cps[1] if cps else None)
        write_present(a, 1, self.px)
        write_present(b, 1, px_b)
        data = np.zeros((8, 8, 4), np.float16)
        write_dump(a, 1, RT, 10, data.tobytes())
        data[2, 3] = 1
        write_dump(b, 1, RT, 10, data.tobytes())
        return a, b

    def test_a_ulp_level_colour_change_passes_the_perceptual_tier_with_metrics_and_maps(self):
        px = self.px.copy()
        px[20:30, 20:30] *= 1 + 2 ** -10
        a, b = self.runs(px)
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="perceptual", out=str(self.root / "v"), maps=True))
        f = r["frames"][1]
        self.assertEqual(f["verdict"], "PASS", f.get("why"))
        self.assertIn("flip_mean", f["picture_metrics"])
        self.assertEqual(f["pieces"]["texture:0x20000:0:0xab"]["texels_differing"], 1)
        self.assertTrue(any(Path(m).is_file() for m in f["picture_metrics"]["maps"]))
        self.assertEqual(oracle.verdict(Args(base=str(a), cand=str(b), tier="exact", out=str(self.root / "e")))["verdict"], "FAIL")

    def test_a_visible_change_goes_to_review(self):
        px = self.px.copy()
        px[10:30, 10:40] *= 1.2
        a, b = self.runs(px)
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="perceptual", out=str(self.root / "v")))
        self.assertEqual(r["frames"][1]["verdict"], "REVIEW")

    def test_a_new_nan_fails_even_a_fix(self):
        px = self.px.copy()
        px[5, 5, 0] = np.nan
        a, b = self.runs(px)
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="fix", out=str(self.root / "v")))
        self.assertEqual(r["verdict"], "FAIL")

    def test_an_exact_piece_differing_downstream_of_colour_is_review_and_upstream_is_fail(self):
        down = ({(1, "s0000"): {RT: "r", BUF: "b"}, (1, "s0001"): {RT: "r", BUF: "b"}},
                {(1, "s0000"): {RT: "X", BUF: "b"}, (1, "s0001"): {RT: "X", BUF: "Y"}})
        a, b = self.runs(self.px, {BUF: "Y"}, down)
        (a / "oracle.tsv").write_text((a / "oracle.tsv").read_text() + line(1, BUF, "b"))
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="perceptual", out=str(self.root / "v"),
                                probe_a=str(a), probe_b=str(b)))
        self.assertEqual(r["frames"][1]["verdict"], "REVIEW", r["frames"][1])
        self.assertEqual(r["frames"][1]["propagated_unproven"], ["buffer:0x1000:0:0x0"])
        up = ({(1, "s0000"): {RT: "r", BUF: "b"}}, {(1, "s0000"): {RT: "X", BUF: "Y"}})
        for f in ("checkpoints.tsv",):
            (a / f).unlink()
            (b / f).unlink()
        make_run(self.root, "a", {1: {RT: "r", PIC: "p", BUF: "b"}}, up[0])
        make_run(self.root, "b", {1: {RT: "r2", PIC: "p2", BUF: "Y"}}, up[1])
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="perceptual", out=str(self.root / "v2"),
                                probe_a=str(a), probe_b=str(b)))
        self.assertEqual(r["frames"][1]["verdict"], "FAIL")

    def test_growing_picture_error_over_frames_is_compounding_feedback(self):
        fa, fb = {}, {}
        for f in range(8):
            fa[f] = {PIC: "p%d" % f}
            fb[f] = {PIC: "q%d" % f}
        a, b = make_run(self.root, "a", fa), make_run(self.root, "b", fb)
        for f in range(8):
            px = self.px.copy()
            px[8:40, 8:40] *= 1 + 0.004 * 1.6 ** f
            write_present(a, f, self.px)
            write_present(b, f, px)
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="perceptual", out=str(self.root / "v")))
        self.assertTrue(r["temporal"]["drift"], r["temporal"])
        self.assertEqual(r["verdict"], "FAIL")



@unittest.skipUnless(HAVE_FLIP, "numpy + Pillow")
class Trivial(unittest.TestCase):
    """HOME-3048's rule: black (or nearly black) on black is TRIVIAL, never EXACT."""

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name)

    def tearDown(self):
        self.t.cleanup()

    def test_the_same_cases_as_larp_gpu_png_trivial(self):
        img = lambda px: np.array([px], np.uint8)  # noqa: E731
        self.assertIsNotNone(oracle.trivial_rgb(img([[0, 0, 0]] * 100)))
        mostly = [[0, 0, 0]] * 100
        mostly[0] = [255, 255, 255]
        self.assertIsNotNone(oracle.trivial_rgb(img(mostly)))
        self.assertIsNotNone(oracle.trivial_rgb(img([[1, 1, 1]] * 100)))
        self.assertIsNone(oracle.trivial_rgb(img([[i, (i * 2) % 256, 200] for i in range(100)])))

    def pngs(self, px_a, px_b):
        from PIL import Image as PImage

        fr = {1: {BUF: "a", PIC: "p"}}
        a, b = make_run(self.root, "a", fr), make_run(self.root, "b", fr)
        PImage.fromarray(px_a).save(a / "present" / "000001.png")
        PImage.fromarray(px_b).save(b / "present" / "000001.png")
        return a, b

    def test_black_on_black_is_trivial_not_exact(self):
        black = np.zeros((32, 48, 3), np.uint8)
        a, b = self.pngs(black, black)
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="exact", out=str(self.root / "v")))
        self.assertEqual(r["frames"][1]["verdict"], "TRIVIAL")
        self.assertEqual(r["verdict"], "TRIVIAL")

    def test_a_real_picture_on_both_sides_is_exact(self):
        rng = np.random.default_rng(3)
        px = rng.integers(10, 250, (32, 48, 3), dtype=np.uint8)
        a, b = self.pngs(px, px)
        r = oracle.verdict(Args(base=str(a), cand=str(b), tier="exact", out=str(self.root / "v")))
        self.assertEqual(r["frames"][1]["verdict"], "EXACT")
        self.assertEqual(r["frames"][1]["picture_check"], {"base": "ok", "cand": "ok"})


if __name__ == "__main__":
    unittest.main(verbosity=1)
