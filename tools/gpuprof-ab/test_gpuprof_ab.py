import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import gpuprof_ab as g

WORK = {"dispatches": 0, "groups": 0, "draws": 0}


def stretch(name, start, end, *, kind="compute", category="compute", pas=None, programs=None,
            calls=1, generation="new-gen", fallback=None):
    return {
        "name": name, "kind": kind, "category": category, "pass": pas,
        "programs": programs if programs is not None else [["cs", name]],
        "calls": calls, "start": start, "end": end, "generation": generation,
        "fallback": fallback or [], "work": WORK,
    }


def capture(frame, runs, *, marks_dropped=0, schema=g.SCHEMA):
    return {
        "schema": schema, "frame": frame, "wall_utc": "2026-12-10T00:00:00Z",
        "trigger": {"source": "file", "label": f"run{frame}", "qpc": 0},
        "hz": [1_000_000_000, 1_000_000_000], "calibration": [], "lists_missing": 0,
        "marks_dropped": marks_dropped, "stamps_used": 10, "stamps_cap": 65536,
        "runs": runs,
    }


def frame(frame, heavy_ms, *, light_ms=1.0, **kw):
    ms = 1_000_000
    at = [1_000 * ms]

    def nxt(dur_ms, gap_ms=0.0):
        a = at[0] + int(gap_ms * ms)
        at[0] = a + int(dur_ms * ms)
        return a, at[0]

    draw = dict(kind="mesh", category="mesh", pas="draws 1920x1088, 6 targets and depth",
                programs=[["ms", "aa"], ["ps", "bb"]], calls=10)
    return capture(frame, [
        {"queue": 0, "list": "title", "stretches": [
            stretch("layer: start", *nxt(0.01), kind=None, category="other", programs=[], generation=None, calls=0),
            stretch("d1", *nxt(heavy_ms / 2, 1.0), **draw),
            stretch("d2", *nxt(heavy_ms / 2, 1.0), **draw),
            stretch("compute cc", *nxt(light_ms, 1.0), programs=[["cs", "cc"]]),
            stretch("gpuprof: indirect arguments read back", *nxt(0.5), kind=None, category="copies",
                    programs=[], generation=None, calls=0),
        ]},
    ], **kw)


def text_report(frame, verdict="VALID", created=0, swapped=0):
    return (
        "-- Retrospective --\n"
        f"=== gpu_profile: one-frame GPU timestamp capture (frame {frame}) ===\n"
        f"provenance: new-gen 1/1 calls (100.0%), 1.000/1.000 ms (100.0%); mid-window created={created} "
        f"swapped={swapped} [{verdict}]\n"
    )


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, sub, d, txt=None):
        folder = self.dir / sub
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / f"gpu-profile-{d['frame']}.json"
        p.write_text(json.dumps(d))
        if txt is not None:
            (folder / "gpu-profile-latest.txt").write_text(txt)
        return p


class Provenance(Base):
    def test_clean_json_and_valid_text_is_valid(self):
        c = g.load(self.put("a", frame(1, 4.0), text_report(1)))
        self.assertEqual(c.provenance.verdict, "VALID", c.provenance.reasons)

    def test_without_text_report_it_is_unproven(self):
        c = g.load(self.put("a", frame(1, 4.0)))
        self.assertEqual(c.provenance.verdict, "UNPROVEN")

    def test_text_for_another_frame_is_not_used(self):
        c = g.load(self.put("a", frame(1, 4.0), text_report(2)))
        self.assertEqual(c.provenance.verdict, "UNPROVEN")

    def test_provenance_found_in_a_log_with_several_captures(self):
        p = self.put("a", frame(2, 4.0))
        (p.parent / "larp.log").write_text(text_report(1, "INVALID: x", swapped=2) + "noise\n" + text_report(2))
        self.assertEqual(g.load(p).provenance.verdict, "VALID")

    def test_swapped_mid_window_is_invalid(self):
        c = g.load(self.put("a", frame(1, 4.0), text_report(1, "INVALID: swapped_hashes=cs x", swapped=1)))
        self.assertEqual(c.provenance.verdict, "INVALID")
        self.assertIn("1 pipelines swapped mid-window", c.provenance.reasons)

    def test_fallback_calls_under_a_new_gen_mark_are_invalid(self):
        d = frame(1, 4.0)
        d["runs"][0]["stretches"][3]["fallback"] = [["cs old", 1]]
        c = g.load(self.put("a", d, text_report(1)))
        self.assertEqual(c.provenance.verdict, "INVALID")
        self.assertTrue(any("fallback" in r for r in c.provenance.reasons))
        self.assertIn("text report says VALID but the JSON disagrees", c.provenance.reasons)

    def test_dropped_marks_are_invalid(self):
        c = g.load(self.put("a", frame(1, 4.0, marks_dropped=3), text_report(1)))
        self.assertEqual(c.provenance.verdict, "INVALID")


class Tables(Base):
    def test_pass_and_pipeline_sums_skip_gpuprof_own_work(self):
        c = g.load(self.put("a", frame(1, 4.0)))
        self.assertAlmostEqual(c.passes["[direct] draws 1920x1088, 6 targets and depth"][0], 4.0)
        self.assertEqual(c.passes["[direct] draws 1920x1088, 6 targets and depth"][1:], [20, 1])
        self.assertAlmostEqual(c.pipelines["ms aa + ps bb"][0], 4.0)
        self.assertAlmostEqual(c.own_ms, 0.5)
        self.assertNotIn("[direct] gpuprof: indirect arguments read back", c.passes)
        self.assertAlmostEqual(c.busy_ms[0], 8.51)

    def test_welch_interval_and_verdicts(self):
        r = g.Stat([10.0, 10.2, 9.8], [8.0, 8.1, 7.9]).row()
        self.assertAlmostEqual(r["delta"], -2.0)
        self.assertLess(r["ci"][1], 0)
        self.assertEqual(r["verdict"], "B faster")
        self.assertEqual(g.Stat([10.0, 11.0], [10.5, 10.4]).row()["verdict"], "noise")
        one = g.Stat([10.0], [9.0]).row()
        self.assertIsNone(one["ci"])
        self.assertEqual(one["verdict"], "n/a (n=1)")

    def test_key_missing_in_one_arm_counts_as_zero(self):
        a = g.load(self.put("a", frame(1, 4.0)))
        d = frame(2, 4.0)
        d["runs"][0]["stretches"][3]["programs"] = [["cs", "new"]]
        b = g.load(self.put("b", d))
        rows = {r["key"]: r for r in g.compare([a], [b], "pipelines")}
        self.assertAlmostEqual(rows["cs cc"]["b_mean"], 0.0)
        self.assertEqual((rows["cs new"]["a_seen"], rows["cs new"]["b_seen"]), (0, 1))


class Cli(Base):
    def run_cli(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = g.main([str(a) for a in argv])
        return code, out.getvalue()

    def test_three_by_three_valid_summary(self):
        for i, ms in enumerate([4.0, 4.1, 3.9]):
            self.put(f"a{i}", frame(10 + i, ms), text_report(10 + i))
        for i, ms in enumerate([3.0, 3.1, 2.9]):
            self.put(f"b{i}", frame(20 + i, ms), text_report(20 + i))
        a = [self.dir / f"a{i}" for i in range(3)]
        b = [self.dir / f"b{i}" for i in range(3)]
        out_json = self.dir / "ab.json"
        code, out = self.run_cli("-a", *a, "-b", *b, "--name", "test", "--json", out_json, "--summary-only")
        self.assertEqual(code, 0)
        self.assertIn("Δ -1.00 ms", out)
        self.assertIn("B faster", out)
        self.assertIn("A 3/3 VALID, B 3/3 VALID → **VALID**", out)
        self.assertIn("top pass Δ [direct] draws 1920x1088, 6 targets and depth -1.00 ms", out)
        data = json.loads(out_json.read_text())
        self.assertEqual(data["passes"][0]["verdict"], "B faster")

    def test_pair_without_text_is_unproven_and_says_so(self):
        pa = self.put("a", frame(1, 4.0))
        pb = self.put("b", frame(2, 3.0))
        code, out = self.run_cli(pa, pb)
        self.assertEqual(code, 0)
        self.assertIn("**UNPROVEN** (not Frontier evidence)", out)
        self.assertIn("no noise bound", out)
        self.assertIn("## Pipelines", out)

    def test_wrong_schema_and_same_file_are_refused(self):
        bad = self.put("a", frame(1, 4.0, schema="other"))
        good = self.put("b", frame(2, 4.0))
        self.assertEqual(self.run_cli(bad, good)[0], 2)
        self.assertEqual(self.run_cli(good, good)[0], 2)


if __name__ == "__main__":
    unittest.main()
