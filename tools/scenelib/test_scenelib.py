"""Tests of scenelib.py on synthetic runs (python3 tools/scenelib/test_scenelib.py)."""

import json
import os
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenelib  # noqa: E402


def png(path, w, h, pixel, filt=0):
    raw = bytearray()
    prev = bytearray(w * 3)
    for y in range(h):
        row = bytearray()
        for x in range(w):
            row.extend(pixel(x, y))
        if filt == 1:
            enc = bytearray(row[i] - (row[i - 3] if i >= 3 else 0) & 255 for i in range(len(row)))
        elif filt == 2:
            enc = bytearray(row[i] - prev[i] & 255 for i in range(len(row)))
        else:
            enc = row
        raw.append(filt)
        raw.extend(enc)
        prev = row

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def stripes(x, y):
    return (x * 2 % 256, y * 3 % 256, 128)


LOG_TS = "2026-12-10T23:00:00.000000Z  INFO larp_hle::benchroute: "


def make_run(root, name="run", frame_ms=lambda i: 10.0, scenes=("city_day", "beach_storm"), shot_pixels=stripes,
             extra_log=(), ended="done", measured=True):
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, "bench"))
    os.makedirs(os.path.join(d, "shots"))
    log = []
    presented = 1000
    for s in scenes:
        log.append(LOG_TS + f"bench route: {s}: start (a path)")
        log.append(LOG_TS + f"benchmark: {s}: shot 1 at 12.01 s of the flight (asked for 12 s) presented_frame={presented}")
        png(os.path.join(d, "shots", f"frame-{presented + 3}.png"), 128, 72, shot_pixels)
        log.append(LOG_TS + f"benchmark: {s}: measuring 30 s from 10.0 s of the flight")
        if measured:
            log.append(LOG_TS + f"benchmark: {s}: measured")
            stem = f"bench-{s}-20261210-230000"
            log.append("2026-12-10T23:00:01Z  INFO larp_gpu::benchrec: bench result: avg 100.0 fps, 1% low 90.0, "
                       f"0.1% low 80.0, frames 3000, 30.0 s, written C:\\larp\\bin\\logs\\benchmarks\\{stem}.json")
            with open(os.path.join(d, "bench", stem + ".json"), "w") as f:
                json.dump({"schema": "larp-bench-1"}, f)
            rows = ["frame,at_ms,frame_ms,cpu_prep_ms,cpu_wait_for_gpu_ms,title_sleep_ms,card_idle_ms,bound,draws,pipelines_compiling"]
            at = 0.0
            for i in range(3000):
                ms = frame_ms(i)
                at += ms
                rows.append(f"{i},{at:.3f},{ms:.3f},1,0,0,{ms * 0.1:.3f},gpu,5000,{1 if i < 3 else 0}")
            with open(os.path.join(d, "bench", stem + ".csv"), "w") as f:
                f.write("\n".join(rows) + "\n")
            log.append(LOG_TS + "benchmark: done; the player and the world are back")
        presented += 5000
    log.extend(extra_log)
    with open(os.path.join(d, "play.log"), "w") as f:
        f.write("\n".join(log) + "\n")
    meta = {"mode": "integration", "scenes": list(scenes), "warmup_s": 10, "measure_s": 30, "shots_s": [12],
            "ended": ended, "log_checks": {"fail": ["\\bERROR\\b", "bench route: stopped"], "warn": ["\\bWARN\\b"]}}
    with open(os.path.join(d, "run.json"), "w") as f:
        json.dump(meta, f)
    return d


class Png(unittest.TestCase):
    def test_filters_decode_to_the_same_pixels(self):
        with tempfile.TemporaryDirectory() as t:
            got = []
            for filt in (0, 1, 2):
                p = os.path.join(t, f"{filt}.png")
                png(p, 17, 5, stripes, filt)
                got.append(scenelib.read_png(p))
            self.assertEqual(got[0], got[1])
            self.assertEqual(got[0], got[2])
            w, h, rows = got[0]
            self.assertEqual((w, h), (17, 5))
            self.assertEqual(rows[2][3 * 4:3 * 5], bytes(stripes(4, 2)))

    def test_black_and_flat_pictures_are_flagged(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "b.png")
            png(p, 128, 72, lambda x, y: (1, 1, 1))
            self.assertEqual(scenelib.picture_sanity(scenelib.thumbnail(p))["flags"], ["black", "flat"])
            png(p, 128, 72, stripes)
            self.assertEqual(scenelib.picture_sanity(scenelib.thumbnail(p))["flags"], [])


class Stats(unittest.TestCase):
    def test_lows_hitches_and_left_out_shot_frames(self):
        rows = [{"at_ms": 10.0 * (i + 1), "frame_ms": 10.0, "card_idle_ms": 1.0, "bound": "gpu",
                 "pipelines_compiling": 0.0} for i in range(1000)]
        rows[500]["frame_ms"] = 100.0  # a hitch
        rows[200]["frame_ms"] = 80.0   # the shot's frame, at 2010 ms
        s = scenelib.frame_stats(rows, skip_at_ms=[2010.0])
        self.assertEqual(s["hitches"], 1)
        self.assertEqual(s["left_out"], 31)  # +-150 ms of 10 ms frames
        self.assertAlmostEqual(s["gpu_busy_p50_ms"], 9.0)
        self.assertEqual(s["max_ms"], 100.0)
        self.assertLess(s["low1_fps"], s["avg_fps"])


class Integration(unittest.TestCase):
    def run_main(self, *args):
        from io import StringIO
        out, old = StringIO(), sys.stdout
        sys.stdout = out
        try:
            code = scenelib.main(list(args))
        finally:
            sys.stdout = old
        return code, out.getvalue().strip().splitlines()[-1]

    def test_a_clean_run_passes_and_writes_its_summary(self):
        with tempfile.TemporaryDirectory() as t:
            d = make_run(t)
            code, last = self.run_main("integration", d)
            self.assertEqual(code, 0, last)
            self.assertTrue(last.startswith("scenelib: PASS pass=2"), last)
            s = json.load(open(os.path.join(d, "summary.json")))
            self.assertEqual([x["name"] for x in s["scenes"]], ["city_day", "beach_storm"])
            self.assertEqual(s["scenes"][0]["stats"]["frames"] + s["scenes"][0]["stats"]["left_out"], 3000)
            self.assertEqual(s["scenes"][0]["shots"][0]["file"], os.path.join("shots", "frame-1003.png"))
            self.assertIn("| city_day | PASS |", open(os.path.join(d, "summary.md")).read())

    def test_an_error_line_or_a_missing_measurement_fails(self):
        with tempfile.TemporaryDirectory() as t:
            d = make_run(t, extra_log=["2026-12-10T23:00:02Z ERROR larp_gpu::host: something"])
            code, last = self.run_main("integration", d)
            self.assertEqual(code, 1)
            self.assertIn("1 log lines match a fail check", last)
            d = make_run(t, name="r2", measured=False, ended="timeout")
            code, last = self.run_main("integration", d)
            self.assertEqual(code, 1)
            self.assertIn("fail=2", last)

    def test_drift_against_the_baseline_is_review(self):
        with tempfile.TemporaryDirectory() as t:
            base = make_run(t, name="base")
            self.assertEqual(self.run_main("integration", base)[0], 0)
            slow = make_run(t, name="slow", frame_ms=lambda i: 12.0,
                            shot_pixels=lambda x, y: (255 - x * 2 % 256, 0, 0))
            code, last = self.run_main("integration", slow, "--baseline", base)
            self.assertEqual(code, 0)
            self.assertTrue(last.startswith("scenelib: REVIEW"), last)
            s = json.load(open(os.path.join(slow, "summary.json")))
            r = s["scenes"][0]
            self.assertTrue(r["perf_vs_baseline"]["avg_fps"]["flag"])
            self.assertTrue(r["shots"][0]["vs_baseline"]["drift"])
            same = make_run(t, name="same")
            self.assertTrue(self.run_main("integration", same, "--baseline", base)[1].startswith("scenelib: PASS"))


class Capture(unittest.TestCase):
    def test_a_verified_capture_passes(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "replay"))
            with open(os.path.join(d, "play.log"), "w") as f:
                f.write(LOG_TS + "replay capture: the window opens frame=9000\n")
                f.write(LOG_TS + "replay capture: done bytes=123456 frames=90 unchanged_pages=1\n")
            with open(os.path.join(d, "replay", "replay.log"), "w") as f:
                f.write("replay verify: seed holds (812 keys)\nreplay verify: frame 0: holds\nreplay verify: frame 1: DIFFERS first x\n")
            json.dump({"mode": "capture", "scenes": ["city_day"], "replay": True, "capture_bytes": 5,
                       "log_checks": {"fail": ["\\bERROR\\b"]}}, open(os.path.join(d, "run.json"), "w"))
            self.assertEqual(scenelib.main(["capture", d]), 1)
            s = json.load(open(os.path.join(d, "summary.json")))
            self.assertEqual(s["seed"], "holds")
            self.assertEqual(s["oracle_differs"], ["1"])
            self.assertEqual(s["logged"], {"bytes": 123456, "frames": 90})


if __name__ == "__main__":
    unittest.main()
