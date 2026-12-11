"""suite.ps1 end to end with a stand-in larp.exe (pwsh on Linux):
    PWSH=/path/to/pwsh python3 tools/scenelib/test_suite.py
The stand-in plays the log lines the benchmark, the capture and the replay
write, so the suite's waits, stops, copies, verdicts and pruning run as on
windy (the game, the GPU and Windows PowerShell 5.1 are what it can't test)."""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PWSH = os.environ.get("PWSH") or shutil.which("pwsh")

STANDIN = r'''#!/usr/bin/env python3
import os, sys, time, json, struct, zlib
def say(s):
    print("2026-12-10T23:00:00Z  INFO larp: " + s, flush=True)
def png(path):
    w, h = 64, 36
    raw = b"".join(b"\x00" + bytes(v for x in range(w) for v in (x * 4 % 256, y * 7 % 256, 99)) for y in range(h))
    def chunk(k, b):
        return struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b))
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
here = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1 and sys.argv[1] == "replay":
    w = os.environ.get("LARP_REPLAY_WINDOW_INDEX", "0")
    assert os.path.exists(os.path.join(sys.argv[2], "card.pack" if w == "0" else f"card-{w}.pack")), "no such window"
    assert os.environ.get("LARP_REPLAY_TRIM") == "1" and "LARP_BENCHMARK" not in os.environ
    print("replay: the window opens (trimmed play)", flush=True)
    print("replay verify: seed holds (10 keys)", file=sys.stderr, flush=True)
    print("replay verify: frame 0: holds", file=sys.stderr, flush=True)
    sys.exit(0)
assert os.environ.get("LARP_BENCH_SEED") == "1", "seed"
assert not any(k.endswith("_API_KEY") for k in os.environ), "a secret reached the run"
assert "LARP_BENCH_ROUTE" not in os.environ
names = os.environ["LARP_BENCHMARK"].split(",")
cap = os.environ.get("LARP_REPLAY_CAPTURE")
shots = os.environ.get("LARP_CAPTURE")
frame = 5000
for i, n in enumerate(names):
    say(f"bench route: {n}: start (a path)")
    if os.environ.get("STANDIN_FAIL") == n:
        say(f"bench route: stopped: a step panicked")
        time.sleep(60)
    if cap:
        windows = int(os.environ.get("LARP_REPLAY_WINDOWS", "1"))
        say(f"replay capture: the window opens frame={frame} index={i}")
        open(os.path.join(cap, "calls.bin"), "ab").write(b"x" * int(os.environ.get("STANDIN_CAPTURE_BYTES", "1000")))
        open(os.path.join(cap, "card.pack" if i == 0 else f"card-{i}.pack"), "wb").write(b"p")
        if i + 1 >= windows:
            time.sleep(float(os.environ.get("STANDIN_DONE_AFTER", "0")))
            say("replay capture: done bytes=1000 frames=90")
            time.sleep(60)
    say(f"benchmark: {n}: shot 1 at 12.00 s of the flight (asked for 12 s) presented_frame={frame}")
    if shots:
        png(os.path.join(shots, f"frame-{frame + 3}.png"))
    say(f"benchmark: {n}: measuring 30 s from 10.0 s of the flight")
    say(f"benchmark: {n}: measured")
    d = os.path.join(here, "logs", "benchmarks")
    os.makedirs(d, exist_ok=True)
    stem = os.path.join(d, f"bench-{n}-20261210-2300{i:02d}")
    json.dump({"schema": "larp-bench-1"}, open(stem + ".json", "w"))
    rows = ["frame,at_ms,frame_ms,cpu_prep_ms,cpu_wait_for_gpu_ms,title_sleep_ms,card_idle_ms,bound,draws,pipelines_compiling"]
    rows += [f"{k},{10.0 * (k + 1):.3f},10.000,1,0,0,1.000,gpu,100,0" for k in range(3000)]
    open(stem + ".csv", "w").write("\n".join(rows) + "\n")
    say(f"bench result: avg 100.0 fps, 1% low 100.0, 0.1% low 100.0, frames 3000, 30.0 s, written {stem}.json")
    say("benchmark: done; the player and the world are back")
    if i + 1 < len(names):
        say(f"benchmark: playlist: {names[i + 1]} next ({i + 2} of {len(names)})")
    frame += 4000
if len(names) > 1:
    say(f"benchmark: playlist done ({len(names)} runs)")
time.sleep(60)
'''


@unittest.skipUnless(PWSH, "pwsh not found (set PWSH)")
class Suite(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp()
        self.bin = os.path.join(self.t, "bin")
        os.makedirs(self.bin)
        exe = os.path.join(self.bin, "larp.exe")
        open(exe, "w").write(STANDIN)
        os.chmod(exe, os.stat(exe).st_mode | stat.S_IEXEC)
        open(os.path.join(self.bin, "larp_engine.dll"), "wb").write(b"dll")
        self.root = os.path.join(self.t, "lib")
        self.boot = os.path.join(self.t, "boot.json")
        json.dump({"exe": exe, "env": {"LARP_GAME_DIR": "/nowhere"}, "root": self.root}, open(self.boot, "w"))
        m = json.load(open(os.path.join(HERE, "scenes.json")))
        m["limits"].update({"boot_to_world_s": 20, "scene_s": 20, "replay_s": 20, "shared_root": "",
                            "capture_bytes": 100000, "library_bytes": 10 ** 9, "drive_free_floor_bytes": 1})
        self.manifest = os.path.join(HERE, "scenes.test-tmp.json")
        json.dump(m, open(self.manifest, "w"))

    def tearDown(self):
        os.remove(self.manifest)
        shutil.rmtree(self.t, ignore_errors=True)

    def suite(self, *args, env=None):
        e = dict(os.environ, SOME_API_KEY="secret", LARP_BENCH_ROUTE="downtown")
        e.update(env or {})
        p = subprocess.run([PWSH, "-NoProfile", "-File", os.path.join(HERE, "suite.ps1"), "-Boot", self.boot,
                            "-Manifest", self.manifest, "-Python", sys.executable, *args],
                           capture_output=True, text=True, env=e, timeout=180)
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        return p.returncode, lines, p.stdout + p.stderr

    def test_integration_runs_the_batch_in_one_boot_and_accepts_a_baseline(self):
        code, lines, out = self.suite("-Mode", "integration", "-Accept")
        self.assertEqual(code, 0, out)
        self.assertTrue(lines[-1].startswith("DONE ") and "PASS pass=5" in lines[-1], out)
        run = lines[-1].split()[1]
        s = json.load(open(os.path.join(run, "summary.json")))
        self.assertEqual(len(s["scenes"]), 5)
        self.assertEqual(len(os.listdir(os.path.join(run, "bench"))), 10)
        meta = json.load(open(os.path.join(run, "run.json"), encoding="utf-8-sig"))
        self.assertEqual(meta["env"]["LARP_BENCHMARK"], "city_day,city_night_rain,marina_water,golf_foliage,beach_storm")
        self.assertEqual(meta["env"]["LARP_BENCHMARK_SHOTS"], "12,30")
        ix = json.load(open(os.path.join(self.root, "index.json"), encoding="utf-8-sig"))
        self.assertEqual(ix["baseline"], run)
        code, lines, out = self.suite("-Mode", "integration", "-Baseline", "last", "-Scenes", "city_day")
        self.assertEqual(code, 0, out)
        self.assertIn("PASS pass=1", lines[-1])
        third_code, third, out = self.suite("-Mode", "integration", "-Baseline", "last", "-Scenes", "city_day")
        self.assertEqual(third_code, 0, out)
        second = lines[-1].split()[1]
        # Older runs keep their summaries only; the baseline keeps its pictures.
        self.assertEqual(os.listdir(os.path.join(second, "shots")), [])
        self.assertTrue(os.path.exists(os.path.join(second, "summary.json")))
        self.assertNotEqual(os.listdir(os.path.join(run, "shots")), [])

    def test_a_stopped_route_stops_the_boot_and_fails(self):
        code, lines, out = self.suite("-Mode", "integration", "-Scenes", "city_day,marina_water",
                                      env={"STANDIN_FAIL": "marina_water"})
        self.assertEqual(code, 1, out)
        self.assertTrue(lines[-1].startswith("FAIL boot ended: stop: "), out)

    def test_capture_verifies_supersedes_and_guards_the_disk(self):
        code, lines, out = self.suite("-Mode", "capture", "-Scenes", "city_day")
        self.assertEqual(code, 0, out)
        self.assertIn("captures=1 all PASS", lines[-1])
        ix = json.load(open(os.path.join(self.root, "index.json"), encoding="utf-8-sig"))
        first = ix["captures"][0]["dir"] if isinstance(ix["captures"], list) else ix["captures"]["dir"]
        self.assertTrue(os.path.exists(os.path.join(first, "calls.bin")))
        meta = json.load(open(os.path.join(first, "run.json"), encoding="utf-8-sig"))
        self.assertEqual(meta["env"]["LARP_REPLAY_WINDOW"], "route:12")
        self.assertEqual(meta["env"]["LARP_REPLAY_LEAN"], "1")
        import time
        time.sleep(1.1)
        code, lines, out = self.suite("-Mode", "capture", "-Scenes", "city_day")
        self.assertEqual(code, 0, out)
        self.assertFalse(os.path.exists(os.path.join(first, "calls.bin")), "superseded capture kept")
        self.assertTrue(os.path.exists(os.path.join(first, "summary.json")))
        code, lines, out = self.suite("-Mode", "capture", "-Scenes", "marina_water",
                                      env={"STANDIN_CAPTURE_BYTES": "200000", "STANDIN_DONE_AFTER": "8"})
        self.assertEqual(code, 1, out)
        self.assertIn("marina_water", lines[-1])
        self.assertIn("stopped: disk: capture", out)

    def test_one_boot_captures_every_scene_as_a_window_and_plays_each(self):
        code, lines, out = self.suite("-Mode", "capture", "-Scenes", "city_day,marina_water,beach_storm", "-OneBoot")
        self.assertEqual(code, 0, out)
        self.assertIn("captures=3 all PASS", lines[-1])
        self.assertEqual(out.count("boot PID"), 2, out)  # one boot: started and stopped
        ix = json.load(open(os.path.join(self.root, "index.json"), encoding="utf-8-sig"))
        caps = ix["captures"]
        self.assertEqual([(c["scene"], c["window"], c["current"]) for c in caps],
                         [("city_day", 0, True), ("marina_water", 1, True), ("beach_storm", 2, True)])
        d = caps[0]["dir"]
        meta = json.load(open(os.path.join(d, "run-marina_water.json"), encoding="utf-8-sig"))
        self.assertEqual(meta["env"]["LARP_REPLAY_WINDOWS"], "3")
        self.assertEqual(meta["replay_ended"], "exit 0")
        for i, n in enumerate(["city_day", "marina_water", "beach_storm"]):
            self.assertEqual(json.load(open(os.path.join(d, f"summary-{n}.json")))["seed"], "holds")
        # A new capture of one scene supersedes it; the batch folder stays while others are current in it.
        import time
        time.sleep(1.1)
        code, lines, out = self.suite("-Mode", "capture", "-Scenes", "city_day")
        self.assertEqual(code, 0, out)
        self.assertTrue(os.path.exists(os.path.join(d, "calls.bin")))
        time.sleep(1.1)
        code, lines, out = self.suite("-Mode", "capture", "-Scenes", "marina_water,beach_storm", "-OneBoot")
        self.assertEqual(code, 0, out)
        self.assertFalse(os.path.exists(os.path.join(d, "calls.bin")), "a folder no scene uses was kept")
        self.assertTrue(os.path.exists(os.path.join(d, "summary-city_day.json")))

    def test_dry_run_boots_nothing(self):
        code, lines, out = self.suite("-Mode", "capture", "-DryRun")
        self.assertEqual(code, 0, out)
        self.assertTrue(any("LARP_REPLAY_ORACLE=window:6" in ln for ln in lines), out)
        self.assertFalse(os.path.exists(os.path.join(self.root, "index.json")))


if __name__ == "__main__":
    unittest.main()
