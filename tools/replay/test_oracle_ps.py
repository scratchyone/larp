#!/usr/bin/env python3
"""oracle.ps1 end to end with a stand-in larp.exe (a python script writing synthetic replay outputs,
probe files included): python3 tools/replay/test_oracle_ps.py. Needs pwsh (PATH or $PWSH); skipped
without it."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PWSH = os.environ.get("PWSH") or shutil.which("pwsh")

# The fake: frames 0..3; the candidate ("cand" DLL) differs from frame 2 on, in the buffer, from the
# 6th work call of submission 1 of frame 2 (lists of 3 and 5 work calls). Base plays are equal.
FAKE = r'''#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
opt = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in args if a.startswith("--") and "=" in a}
here = os.path.dirname(os.path.abspath(sys.argv[0]))
dll = open(os.path.join(here, "larp_engine.dll")).read().strip()
if args[0] != "replay":
    sys.exit(9)
out = opt["--out"]
os.makedirs(out, exist_ok=True)
cand = dll == "cand"
H = "frame\tkind\taddress\tsub\tvariant\thash\tmeta_hash\tcheckpoint\n"
def row(f, k, h, cp=""):
    return "%d\t%d\t%#x\t%d\t%#x\t%s\t-\t%s\n" % (f, k[0], k[1], k[2], k[3], h, cp)
BUF, RT = (8, 0x1000, 0, 0), (1, 0x2000, 0, 0xab)
def buf(f, p=None):
    bad = cand and (f > 2 or (f == 2 and (p is None or p >= 6)))
    return "B%d%s" % (f, "x" if bad else "")
with open(os.path.join(out, "oracle.tsv"), "w") as fh:
    fh.write(H)
    for f in range(4):
        fh.write(row(f, BUF, buf(f)) + row(f, RT, "R%d" % f))
lists = ["0xa0@100:3:Shadows", "0xb0@200:5:GBuffer/Opaque"]
cps = os.environ.get("LARP_REPLAY_CHECKPOINTS")
cut = os.environ.get("LARP_REPLAY_CUT")
if cps or cut:
    with open(os.path.join(out, "checkpoints.tsv"), "w") as ch, open(os.path.join(out, "submissions.tsv"), "w") as sb:
        ch.write(H)
        sb.write("frame\tindex\tseq\tqueue\tlists\n")
        if cps:
            f = int(cps)
            ch.write(row(f, BUF, "s0", "s0000"))
            ch.write(row(f, BUF, buf(f, 8) + "s1", "s0001"))
            sb.write("%d\t0\t50\t0xc0\t0xd0@40:2:Depth\n" % f)
            sb.write("%d\t1\t300\t0xc0\t%s ; %s\n" % (f, lists[0], lists[1]))
        if cut:
            ks = [int(x.split(":")[1]) for x in cut.split(",")]
            p = sum(ks)
            ch.write(row(2, BUF, buf(2, p) + "c", "cut"))
            sb.write("2\t1\t300\t0xc0\t%s cut %d skipped %d at Shadows ; %s cut %d skipped %d at GBuffer/Opaque\n"
                     % (lists[0], ks[0], 3 - ks[0], lists[1], ks[1], 5 - ks[1]))
open(os.path.join(out, "env.txt"), "a").write("%s|%s|%s\n" % (dll, os.environ.get("LEAK_API_KEY"), os.environ.get("LARP_X")))
sys.exit(0)
'''


@unittest.skipUnless(PWSH, "no pwsh")
class OraclePs(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="oracle-")
        stub_dir = os.path.join(self.root, "stub")
        os.makedirs(stub_dir)
        self.stub = os.path.join(stub_dir, "larp.exe")
        with open(self.stub, "w") as fh:
            fh.write(FAKE)
        os.chmod(self.stub, 0o755)
        for b in ("base", "cand"):
            with open(os.path.join(self.root, b + ".dll"), "w") as fh:
                fh.write(b)
        self.lib = os.path.join(self.root, "library")
        for cap in ("capA", "capB"):
            os.makedirs(os.path.join(self.lib, cap))
            open(os.path.join(self.lib, cap, "calls.bin"), "w").close()
        os.makedirs(os.path.join(self.lib, "not-a-capture"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def run_oracle(self, cand="cand", tier="exact", **extra):
        m = {"name": "t", "library": self.lib, "stub": self.stub, "tier": tier, "timeout_seconds": 30,
             "env": {"LARP_X": "common"}, "maps": False,
             "base": {"dll": os.path.join(self.root, "base.dll")},
             "candidate": {"dll": os.path.join(self.root, cand + ".dll")}, **extra}
        mp = os.path.join(self.root, "m.json")
        with open(mp, "w") as fh:
            json.dump(m, fh)
        out = os.path.join(self.root, "out-%d" % len(os.listdir(self.root)))
        env = dict(os.environ, LEAK_API_KEY="secret", PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
        p = subprocess.run([PWSH, "-NoProfile", "-File", os.path.join(HERE, "oracle.ps1"), "-Manifest", mp, "-Out", out,
                            "-Python", sys.executable], capture_output=True, text=True, env=env, timeout=300)
        return p, out

    def test_a_differing_candidate_is_bisected_to_its_draw_and_fails_the_exact_tier(self):
        p, out = self.run_oracle()
        last = p.stdout.strip().splitlines()[-1]
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(last.startswith("DONE ") and "FAIL" in last, last)
        v = json.load(open(os.path.join(out, "capA", "verdict", "verdict.json")))
        self.assertEqual([v["frames"][str(f)]["verdict"] for f in range(4)], ["EXACT", "EXACT", "FAIL", "FAIL"])
        res = v["frames"]["2"]["first_difference"]["result"]
        self.assertEqual((res["work_call_in_submission"], res["list_index"], res["work_call"], res["pass"]),
                         (6, 1, 3, "GBuffer/Opaque"))
        self.assertTrue(v["base_deterministic"])
        md = open(os.path.join(out, "summary.md")).read()
        self.assertIn("capA", md)
        self.assertIn("capB", md)
        self.assertNotIn("not-a-capture", md)
        seen = open(os.path.join(out, "capA", "cand", "env.txt")).read()
        self.assertEqual(seen.strip(), "cand|None|common")
        gold = os.path.join(self.lib, ".golden", "capA")
        self.assertEqual(len(os.listdir(gold)), 1)
        # Second run: the golden is kept, the base does not play again.
        p2, out2 = self.run_oracle(bisect=False)
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
        self.assertIn("golden capA: kept", p2.stdout)
        runs = json.load(open(os.path.join(out2, "oracle-runs.json"), encoding="utf-8-sig"))
        self.assertEqual(sorted({pl["build"] for pl in runs["plays"]}), ["candidate"])

    def test_the_same_build_is_exact(self):
        cap = os.path.join(self.root, "elsewhere", "capC")
        os.makedirs(cap)
        open(os.path.join(cap, "calls.bin"), "w").close()
        gold = os.path.join(self.root, "gold")
        p, out = self.run_oracle(cand="base", captures=[{"path": cap, "frames": "0:3"}], golden=gold)
        self.assertTrue(os.path.isdir(os.path.join(gold, "capC")), p.stdout)
        self.assertIn("capC", open(os.path.join(out, "summary.md")).read())
        last = p.stdout.strip().splitlines()[-1]
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(last.startswith("DONE ") and "EXACT" in last, last)

    def test_a_fix_is_changed_not_failed(self):
        p, out = self.run_oracle(tier="fix", bisect=False)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("CHANGED", p.stdout.strip().splitlines()[-1])

    def test_a_bad_manifest_fails_before_any_play(self):
        p, _ = self.run_oracle(tier="bogus")
        self.assertEqual(p.returncode, 1)
        self.assertTrue(p.stdout.strip().splitlines()[-1].startswith("FAIL tier"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
