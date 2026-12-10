"""Synthetic end-to-end tests: a made-up capture and counter stream with known answers."""

import json
import math
import os
import sqlite3
import tempfile
import unittest

import sol_analyser as sa

HZ = 1_000_000_000  # card ticks per second (1 tick = 1 ns)
QPC_HZ = 10_000_000
STEP = 10_000.0  # counter sample period, ns (100 kHz)

# name, kind, programs, start_us, dur_us, counters (pct), calls
WORK = [
    ("compute a", "compute", [["cs", "aaaaaaaaaaaaaaaa"]], 0, 2000, {"SM Issue Stage Throughput": 80, "SM Throughput": 90, "L1TEX Throughput": 40, "VidL2 Throughput": 20, "Sync CS SM Warps": 60, "CS Register Allocation (Sync)": 60, "GR Engine Active": 100}, 1),
    ("compute b", "compute", [["cs", "bbbbbbbbbbbbbbbb"]], 2600, 1000, {"SM Throughput": 30, "L1TEX Throughput": 50, "VidL2 Throughput": 80, "Sync CS SM Warps": 50, "CS Register Allocation (Sync)": 50, "GR Engine Active": 100}, 2),
    ("draws", "mesh", [["ms", "cccccccccccccccc"], ["ps", "dddddddddddddddd"]], 3600, 500, {"SM Throughput": 10, "L1TEX Throughput": 5, "VidL2 Throughput": 5, "Vertex/Tess/Geometry Warps": 5, "Pixel Warps": 5, "GR Engine Active": 30}, 400),
    ("compute e", "compute", [["cs", "eeeeeeeeeeeeeeee"]], 4500, 1500, {"SM Throughput": 20, "L1TEX Throughput": 25, "VidL2 Throughput": 10, "Sync CS SM Warps": 15, "CS Register Allocation (Sync)": 95, "GR Engine Active": 100}, 1),
    ("compute f", "compute", [["cs", "ffffffffffffffff"]], 6000, 1000, {"SM Throughput": 30, "L1TEX Throughput": 35, "VidL2 Throughput": 20, "Sync CS SM Warps": 70, "CS Register Allocation (Sync)": 50, "GR Engine Active": 100}, 1),
    ("compute a", "compute", [["cs", "aaaaaaaaaaaaaaaa"]], 9000, 3000, {"SM Issue Stage Throughput": 80, "SM Throughput": 90, "L1TEX Throughput": 40, "VidL2 Throughput": 20, "Sync CS SM Warps": 60, "CS Register Allocation (Sync)": 60, "GR Engine Active": 100}, 1),
]
METRICS = ["SM Issue Stage Throughput", "SM Throughput", "L1TEX Throughput", "VidL2 Throughput", "Vertex/Tess/Geometry Warps", "Pixel Warps", "Sync CS SM Warps", "CS Register Allocation (Sync)", "GR Engine Active"]
SUB = {"Vertex/Tess/Geometry Warps": "Occupancy %", "Pixel Warps": "Occupancy %", "Sync CS SM Warps": "Occupancy %", "CS Register Allocation (Sync)": "Occupancy %"}
FRAME_US = 33_333


def make(tmp, true_offset_ns, utc_error_ns, frames=5, capture_frame=2):
    gpu0 = 5_000_000_000  # card ticks at the capture's first stretch
    qpc0 = 123_456_789_000
    utc_qpc = 1_765_000_000_000_000_000  # UTC ns at qpc0
    stretches = []
    for name, kind, progs, s_us, d_us, _, calls in WORK:
        stretches.append({"name": name, "kind": kind, "category": kind, "pass": None, "programs": progs, "calls": calls, "start": gpu0 + s_us * 1000, "end": gpu0 + (s_us + d_us) * 1000, "work": {"dispatches": calls, **({"threads": 1_000_000} if progs[0][1] == "aaaaaaaaaaaaaaaa" else {})}})
    cap = {
        "schema": sa.SCHEMA,
        "frame": 1234,
        "hz": [HZ, HZ],
        "calibration": [{"queue": 0, "gpu_ticks": gpu0, "qpc": qpc0, "qpc_hz": QPC_HZ, "when": "before"}],
        "clock": {"qpc": qpc0, "qpc_hz": QPC_HZ, "utc_ns": utc_qpc},
        "runs": [{"queue": 0, "list": "title", "stretches": stretches}],
    }
    gp = os.path.join(tmp, "gp.json")
    with open(gp, "w") as f:
        json.dump(cap, f)

    # Counter timeline: session zero at UTC z; the captured frame's first
    # stretch lands at counter time true_offset_ns. Neighbouring frames repeat
    # the same work with slightly different values (so the frame must be told
    # apart by the UTC guess, then refined).
    z = utc_qpc - true_offset_ns + utc_error_ns
    n = int(frames * FRAME_US * 1000 / STEP)
    first = true_offset_ns - capture_frame * FRAME_US * 1000
    vals = {m: [0.0] * n for m in METRICS}
    for fr in range(frames):
        base = first + fr * FRAME_US * 1000
        scale = 1.0 if fr == capture_frame else 0.97
        for _, _, _, s_us, d_us, ctr, _ in WORK:
            a, b = base + s_us * 1000, base + (s_us + d_us) * 1000
            for i in range(max(0, int(a // STEP)), min(n, int(b // STEP) + 1)):
                lo, hi = i * STEP, (i + 1) * STEP
                w = max(0.0, min(b, hi) - max(a, lo)) / STEP
                for m, v in ctr.items():
                    vals[m][i] += w * v * scale
    db = os.path.join(tmp, "n.sqlite")
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE TARGET_INFO_GPU_METRICS (typeId INTEGER, sourceId INTEGER, typeName TEXT, metricId INTEGER, metricName TEXT)")
    c.execute("CREATE TABLE GPU_METRICS (rawTimestamp INTEGER, timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)")
    c.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER, utcTime TEXT, localTime TEXT, systemClockNs INTEGER, sessionStartCntVctNs INTEGER)")
    c.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?,?,?,?,?)", (z, "", "", 0, 0))
    for mid, m in enumerate(METRICS):
        c.execute("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (1,1,'gb20x-top',?,?)", (mid, f"{m} [{SUB.get(m, 'Throughput %')}]"))
        # nsys stores integer percentages
        c.executemany(
            "INSERT INTO GPU_METRICS VALUES (?,?,1,?,?)",
            [(int((i + 1) * STEP), int((i + 1) * STEP), mid, float(round(min(100.0, v)))) for i, v in enumerate(vals[m])],
        )
    c.commit()
    c.close()
    return gp, db


class EndToEnd(unittest.TestCase):
    def run_case(self, true_offset_ns, utc_error_ns, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            gp, db = make(tmp, true_offset_ns, utc_error_ns)
            st = os.path.join(tmp, "static.tsv")
            with open(st, "w") as f:
                f.write("hash\tconsole_insts\ttranslated_insts\n")
                f.write("aaaaaaaaaaaaaaaa\t100\t300\n")
            out = os.path.join(tmp, "r")
            res = sa.run(["--gpuprof", gp, "--nsys", db, "--static", st, "--out", out, *extra])
            with open(out + ".md") as f:
                md = f.read()
            return res, md

    def test_alignment_recovers_offset_despite_utc_error(self):
        true = 70_000_000.0
        res, _ = self.run_case(true, utc_error_ns=4_000_000)
        self.assertLess(abs(res["alignment"]["offset_ns"] - true), STEP, res["alignment"])
        self.assertGreater(res["alignment"]["corr"], 0.9)

    def test_limiters_and_gaps(self):
        res, md = self.run_case(70_000_000.0, 1_500_000)
        rows = {r["key"]: r for r in res["rows"]}
        a = rows["cs aaaaaaaaaaaaaaaa"]
        self.assertEqual(a["limiter"], "SM throughput")
        self.assertAlmostEqual(a["ms"], 5.0, places=3)
        self.assertAlmostEqual(a["top_pct"], 90, delta=2)
        # hw SOL = 0.9 * 5 ms; native: SM work / 3 = 1.5 ms vs L1TEX 2.0 ms -> 2.0
        self.assertAlmostEqual(a["hw_sol_ms"], 4.5, delta=0.1)
        self.assertAlmostEqual(a["native_sol_ms"], 2.0, delta=0.1)
        self.assertAlmostEqual(a["gap_ms"], 3.0, delta=0.1)
        self.assertEqual(rows["cs bbbbbbbbbbbbbbbb"]["limiter"], "L2 throughput")
        self.assertTrue(rows["ms cccccccccccccccc + ps dddddddddddddddd"]["limiter"].startswith("underfill"))
        self.assertEqual(rows["cs eeeeeeeeeeeeeeee"]["limiter"], "occupancy: registers")
        self.assertTrue(rows["cs ffffffffffffffff"]["limiter"].startswith("latency"))
        # no ratio -> native == hw
        f = rows["cs ffffffffffffffff"]
        self.assertAlmostEqual(f["native_sol_ms"], f["hw_sol_ms"], places=6)
        # ranked by gap: a first
        self.assertEqual(res["rows"][0]["key"], "cs aaaaaaaaaaaaaaaa")
        self.assertIn("Gap by limiter class", md)

    def test_dynamic_native_issue(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp, db = make(tmp, 70_000_000.0, 0)
            st = os.path.join(tmp, "isa.tsv")
            with open(st, "w") as f:
                f.write("hash\tstage\ttotal\n")  # census layout: total = console instructions
                f.write("aaaaaaaaaaaaaaaa\tCs\t30000\n")
            out = os.path.join(tmp, "r")
            res = sa.run(["--gpuprof", gp, "--nsys", db, "--static", st, "--out", out])
            a = {r["key"]: r for r in res["rows"]}["cs aaaaaaaaaaaaaaaa"]
            native_issue = 2_000_000 / 32 * 30000 / (70 * 4 * 2452e6) * 1e3
            self.assertAlmostEqual(a["native_issue_ms"], native_issue, delta=1e-6)
            self.assertAlmostEqual(a["issue_ms"], 4.0, delta=0.1)
            self.assertAlmostEqual(a["expansion"], 4.0 / native_issue, delta=0.05)
            # SM work scaled by native/measured issue; L1TEX (2.0 ms) kept
            self.assertAlmostEqual(a["native_sol_ms"], max(4.5 * native_issue / 4.0, native_issue, 2.0), delta=0.1)

    def test_inline_range_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp, _ = make(tmp, 70_000_000.0, 0)
            d = json.load(open(gp))
            for st in d["runs"][0]["stretches"]:
                if st["programs"][0][1] == "bbbbbbbbbbbbbbbb":
                    st["counters"] = {"sm__throughput.avg.pct_of_peak_sustained_elapsed": 20.0, "lts__throughput.avg.pct_of_peak_sustained_elapsed": 85.0, "sm__warps_active.avg.pct_of_peak_sustained_active": 40.0, "gr__cycles_active.avg.pct_of_peak_sustained_elapsed": 99.0, "gpu__time_duration.sum": 1_200_000.0}
                elif st["programs"][0][1] == "ffffffffffffffff":
                    st["counters"] = None
                else:
                    st["counters"] = {"sm__throughput.avg.pct_of_peak_sustained_elapsed": 10.0}
            with open(gp, "w") as f:
                json.dump(d, f)
            out = os.path.join(tmp, "r")
            res = sa.run(["--gpuprof", gp, "--out", out])
            self.assertIsNone(res["alignment"])
            b = {r["key"]: r for r in res["rows"]}["cs bbbbbbbbbbbbbbbb"]
            self.assertEqual(b["limiter"], "L2 throughput")
            self.assertAlmostEqual(b["ms"], 1.2, places=6)  # isolated range duration
            self.assertAlmostEqual(b["hw_sol_ms"], 1.02, places=6)

    def test_cause_attribution(self):
        res, _ = self.run_case(70_000_000.0, 0)
        with tempfile.TemporaryDirectory() as tmp:
            gp, db = make(tmp, 70_000_000.0, 0)
            st = os.path.join(tmp, "static.tsv")
            with open(st, "w") as f:
                f.write("hash\tconsole_insts\ttranslated_insts\naaaaaaaaaaaaaaaa\t100\t300\n")
            at = os.path.join(tmp, "attrib.csv")
            with open(at, "w") as f:
                f.write("hash,role_core,role_legacy_mul_guard,role_descriptor_handle,from_salu,from_smem,from_valu,from_vmem,from_ds,from_other\n")
                f.write("aaaaaaaaaaaaaaaa,100,50,50,20,5,70,5,0,0\n")
            out = os.path.join(tmp, "r")
            res = sa.run(["--gpuprof", gp, "--nsys", db, "--static", st, "--attrib", at, "--out", out])
            a = {r["key"]: r for r in res["rows"]}["cs aaaaaaaaaaaaaaaa"]
            c = a["causes"]
            tr = a["gap_translation_ms"]
            # counts: legacy 50, descriptor 50, scalar = 100 * 25/100 = 25 -> 125
            self.assertAlmostEqual(c["legacy-mul guards"], tr * 50 / 125, places=6)
            self.assertAlmostEqual(c["scalar made per-lane"], tr * 25 / 125, places=6)
            self.assertAlmostEqual(sum(c.values()), a["gap_ms"], places=6)
            with open(out + ".md") as f:
                self.assertIn("Gap by cause", f.read())

    def test_rotated_groups_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp, _ = make(tmp, 70_000_000.0, 0)
            d = json.load(open(gp))
            g1, g2 = json.loads(json.dumps(d)), json.loads(json.dumps(d))
            for st in g1["runs"][0]["stretches"]:
                st["counters"] = {"gpu__time_duration.sum": 1e6, "sm__inst_executed.avg.pct_of_peak_sustained_elapsed": 30.0}
            for st in g2["runs"][0]["stretches"]:
                st["counters"] = {"gpu__time_duration.sum": 1e6, "lts__t_sectors.avg.pct_of_peak_sustained_elapsed": 90.0,
                                  "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed": 20.0}
            p1, p2 = os.path.join(tmp, "g1.json"), os.path.join(tmp, "g2.json")
            json.dump(g1, open(p1, "w")); json.dump(g2, open(p2, "w"))
            out = os.path.join(tmp, "r")
            res = sa.run(["--gpuprof", p1, p2, "--out", out])
            b = {r["key"]: r for r in res["rows"]}["cs bbbbbbbbbbbbbbbb"]
            self.assertEqual(b["limiter"], "L2 throughput")
            self.assertAlmostEqual(b["counters"]["unit:SM issue"], 30.0)
            self.assertAlmostEqual(b["counters"]["unit:SM"], 20.0)

    def test_timing_only_without_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp, _ = make(tmp, 70_000_000.0, 0)
            out = os.path.join(tmp, "r")
            res = sa.run(["--gpuprof", gp, "--out", out])
            self.assertEqual(res["rows"][0]["key"], "cs aaaaaaaaaaaaaaaa")
            self.assertEqual(res["rows"][0]["limiter"], "no counters")
            self.assertIsNone(res["rows"][0]["gap_ms"])

    def test_neighbouring_frame_not_chosen_with_large_utc_error(self):
        # 12 ms off: the next frame's identical structure is 21 ms the other way.
        true = 70_000_000.0
        res, _ = self.run_case(true, utc_error_ns=-12_000_000)
        self.assertLess(abs(res["alignment"]["offset_ns"] - true), STEP, res["alignment"])

    def test_split_metric(self):
        self.assertEqual(sa.split_metric("SM Throughput [Throughput %]"), ("SM Throughput", "Throughput %"))
        self.assertEqual(sa.split_metric("SMs Active"), ("SMs Active", ""))


if __name__ == "__main__":
    unittest.main()
