#!/usr/bin/env python3
"""ab.ps1 end to end with a stand-in larp.exe (a python script writing
synthetic outputs): python3 tools/replay/test_ab.py. Needs pwsh (PATH or
$PWSH); skipped without it. On Linux the runs are not hidden (WindowStyle is
Windows-only); the rest of the script is the same."""

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PWSH = os.environ.get("PWSH") or shutil.which("pwsh")

FAKE = r'''#!/usr/bin/env python3
import os, random, sys, time
sys.path.insert(0, %(here)r)
import test_abverdict as t
args = sys.argv[1:]
opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in args if a.startswith("--") and "=" in a}
dll = open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "larp_engine.dll")).read().strip()
if os.environ.get("FAKE_SLEEP") and args[0] == "replay":
    time.sleep(int(os.environ["FAKE_SLEEP"]))
if args[0] == "replay":
    extra = 0.4 if os.environ.get("FAKE_SLOW") == "1" else 0.0
    rng = random.Random()
    base = {"Frame/GBuffer": 2.0, "Frame/Shadows, cascades": 1.5, "Frame/Lighting": 1.0, "": 0.3}
    t.write_run(opt["--out"], range(1, 6), lambda f, q, p: base[p] + (extra if p.startswith("Frame/Sh") else 0) + rng.uniform(-0.03, 0.03))
    with open(os.path.join(opt["--out"], "seen.txt"), "w") as fh:
        fh.write("%%s|%%s|%%s|%%s" %% (dll, os.environ.get("FAKE_SLOW"), os.environ.get("LEAK_API_KEY"), os.environ.get("LARP_SHADER_REPLACE")))
    sys.exit(0)
if args[0] == "replay-diff":
    os.makedirs(opt["--out"], exist_ok=True)
    with open(os.path.join(opt["--out"], "report.txt"), "w") as fh:
        fh.write("== hashes\nframe     1: equal\n\nSAME: every hash and picture is equal\n")
    sys.exit(0)
sys.exit(9)
'''


@unittest.skipUnless(PWSH, "no pwsh")
class Ab(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="ab-")
        stub_dir = os.path.join(self.root, "stub")
        os.makedirs(os.path.join(stub_dir, "shader-replace"))
        self.stub = os.path.join(stub_dir, "larp.exe")
        with open(self.stub, "w") as fh:
            fh.write(FAKE % {"here": HERE})
        os.chmod(self.stub, 0o755)
        for arm in "AB":
            with open(os.path.join(self.root, "%s.dll" % arm), "w") as fh:
                fh.write(arm)
        sys.path.insert(0, HERE)
        import test_abverdict as t
        t.write_run(os.path.join(self.root, "cap", "golden"), range(1, 6), lambda f, q, p: 1.0)

    def tearDown(self):
        shutil.rmtree(self.root)

    def run_ab(self, **manifest):
        m = {"name": "t", "capture": os.path.join(self.root, "cap"), "stub": self.stub, "repeats": 4,
             "timeout_seconds": 20, "out": os.path.join(self.root, "out"), "env": {"FAKE_SLOW": None},
             "arms": {"A": {"dll": os.path.join(self.root, "A.dll")},
                      "B": {"dll": os.path.join(self.root, "B.dll"), "env": {"FAKE_SLOW": "1"}}}}
        m.update(manifest)
        path = os.path.join(self.root, "ab.json")
        with open(path, "w") as fh:
            json.dump(m, fh)
        env = dict(os.environ, LEAK_API_KEY="secret")
        p = subprocess.run([PWSH, "-NoProfile", "-File", os.path.join(HERE, "ab.ps1"), "-Manifest", path, "-Python", sys.executable],
                           capture_output=True, text=True, env=env, timeout=300)
        outs = sorted(glob.glob(os.path.join(self.root, "out", "t-*")))
        return p, (outs[-1] if outs else None)

    def test_interleaved_runs_with_each_arms_env_and_a_verdict(self):
        p, out = self.run_ab()
        last = p.stdout.strip().splitlines()[-1]
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(last.startswith("DONE ") and "VALID" in last and "NOT VALID" not in last, last)
        self.assertIn("correctness=EXACT", last)  # the fake's arms write equal oracles (HOME-3152)
        with open(os.path.join(out, "ab-runs.json"), encoding="utf-8-sig") as fh:
            meta = json.load(fh)
        self.assertEqual([r["id"] for r in meta["runs"]], ["A-r01", "B-r01", "A-r02", "B-r02", "A-r03", "B-r03", "A-r04", "B-r04"])
        self.assertEqual([r["id"] for r in meta["warmup"]], ["A-warm1", "B-warm1"])
        for r in meta["runs"]:
            with open(os.path.join(r["dir"], "seen.txt")) as fh:
                dll, slow, leak, replace = fh.read().split("|")
            self.assertEqual(dll, r["arm"])
            self.assertEqual(slow, "1" if r["arm"] == "B" else "None")
            self.assertEqual(leak, "None")
            self.assertEqual(replace, os.path.join(os.path.dirname(self.stub), "shader-replace"))
        with open(os.path.join(out, "summary.json")) as fh:
            v = json.load(fh)
        calls = {(c["queue"], c["pass"]): c["call"] for c in v["window"]}
        self.assertEqual(calls[("direct", "Frame/Shadows, cascades")], "SLOWER")
        self.assertEqual(calls[("direct", "Frame/GBuffer")], "not significant")
        self.assertEqual([d["name"] for d in v["replay_diff"]], ["A-vs-B", "A-vs-A", "B-vs-B", "golden-vs-A", "golden-vs-B"])
        self.assertTrue(all(d["same"] for d in v["replay_diff"]))

    def test_a_run_past_its_timeout_is_stopped_and_the_ab_fails(self):
        p, out = self.run_ab(repeats=1, warmup=0, order="ABBA", timeout_seconds=2,
                             arms={"A": {"dll": os.path.join(self.root, "A.dll")},
                                   "B": {"dll": os.path.join(self.root, "B.dll"), "env": {"FAKE_SLEEP": "30"}}})
        last = p.stdout.strip().splitlines()[-1]
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertTrue(last.startswith("FAIL 1 of 2 runs failed"), last)
        self.assertIn("run B-r01: timeout", p.stdout)
        self.assertTrue(os.path.exists(os.path.join(out, "summary.md")))

    def test_a_bad_manifest_fails_before_any_run(self):
        p, out = self.run_ab(arms={"A": {"dll": os.path.join(self.root, "A.dll")}})
        self.assertEqual(p.returncode, 1)
        self.assertEqual(p.stdout.strip().splitlines()[-1], "FAIL manifest needs arms A and B")
        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()
