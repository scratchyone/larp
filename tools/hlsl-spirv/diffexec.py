#!/usr/bin/env python3
"""Differential execution of larp's compute passes: dxc's SPIR-V against the DXIL.

For each compute program census.py compiled (its out dir), the reference
DXIL goes through dxil-spirv (vkd3d-proton's converter: what the DXIL means
on Vulkan) with raw and structured views as storage buffers. Its resources are
then given the (set, binding) of the same-named resource in dxc's SPIR-V, so
both modules share one interface, and diffexec runs both on the same seeded
inputs on the Vulkan device it finds (lavapipe on a boat) and compares every
writable resource bit for bit.

A program is: same (with how many words the dispatches wrote), differ,
skipped (an interface the runner does not cover, e.g. ray tracing structures),
or unmapped (a resource with no same-named twin).

Usage: diffexec.py --census DIR --dxil-spirv PATH --runner PATH [--only S] [--json F] [-j N]
"""

import argparse
import concurrent.futures as cf
import json
import struct
import subprocess
import sys
from pathlib import Path

OP_NAME, OP_DECORATE, OP_VARIABLE = 5, 71, 59
DEC_BINDING, DEC_SET = 33, 34
UNIFORM_CONSTANT, UNIFORM, STORAGE_BUFFER = 0, 2, 12


def words(b):
    return list(struct.unpack(f"<{len(b) // 4}I", b))


def insts(w):
    i = 5
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xFFFF
        yield i, op, w[i + 1:i + n]
        i += n


def string(ops):
    b = struct.pack(f"<{len(ops)}I", *ops)
    return b[:b.index(0)].decode() if 0 in b else b.decode()


def bound_vars(w):
    """{id: [name, set, binding, (set index, binding index) word positions]} of resource variables."""
    names, sets, binds, decos = {}, {}, {}, {}
    for i, op, ops in insts(w):
        if op == OP_NAME:
            names[ops[0]] = string(ops[1:])
        elif op == OP_DECORATE and ops[1] in (DEC_BINDING, DEC_SET):
            (binds if ops[1] == DEC_BINDING else sets)[ops[0]] = ops[2]
            decos.setdefault(ops[0], {})[ops[1]] = i + 3
    out = {}
    for v in binds:
        out[v] = dict(name=names.get(v, ""), set=sets.get(v, 0), binding=binds[v], at=decos[v])
    return out


def norm(n):
    for p in ("type.", "in.var.", "out.var."):
        n = n.removeprefix(p)
    return n


def rebind(a_spv, b_spv):
    """b's words with each bound variable at the binding of a's same-named one."""
    a, b = words(a_spv), words(b_spv)
    av = {norm(v["name"]): v for v in bound_vars(a).values()}
    bv = bound_vars(b)
    missing = []
    for v in bv.values():
        t = av.get(norm(v["name"]))
        if t is None:
            missing.append(v["name"] or "?")
            continue
        b[v["at"][DEC_BINDING]] = t["binding"]
        if DEC_SET in v["at"]:
            b[v["at"][DEC_SET]] = t["set"]
        else:
            if t["set"] != 0:
                missing.append(f"{v['name']} (no set decoration)")
    unmatched = sorted(set(av) - {norm(v["name"]) for v in bv.values()})
    return struct.pack(f"<{len(b)}I", *b), missing, unmatched


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def one(d, a):
    rec = dict(id=d.name)
    ref, out = d / "ref.dxil", d / "out.spv"
    if not (ref.exists() and out.exists()):
        rec["status"] = "missing inputs"
        return rec
    b = d / "dxilspirv.spv"
    r = run([a.dxil_spirv, str(ref), "--output", str(b), "--ssbo-uav", "--ssbo-srv", "--use-reflection-names"], timeout=600)
    if r.returncode:
        rec["status"] = "dxil-spirv failed: " + (r.stderr.strip().splitlines() or ["?"])[-1][:200]
        return rec
    rb, missing, unmatched = rebind(out.read_bytes(), b.read_bytes())
    if missing:
        rec["status"] = f"unmapped: dxil-spirv resources {missing} have no twin in dxc's"
        return rec
    (d / "dxilspirv.rebound.spv").write_bytes(rb)
    v = run(["spirv-val", "--target-env", "vulkan1.3", "--scalar-block-layout", str(d / "dxilspirv.rebound.spv")])
    if v.returncode:
        rec["status"] = "dxil-spirv output invalid: " + v.stderr.strip()[:200]
        return rec
    refl = d / "out.reflect.json"
    refl.write_text(run(["spirv-cross", str(out), "--reflect"]).stdout)
    r = run([a.runner, str(out), str(d / "dxilspirv.rebound.spv"), str(refl), str(a.seeds)], timeout=1800)
    line = (r.stdout.strip().splitlines() or [f"runner exit {r.returncode} {r.stderr.strip()[-200:]}"])[-1]
    rec["status"] = line if not line.startswith("error") else ("skipped: " + line[6:] if "not covered" in line else line)
    if unmatched:
        rec["dxc_only"] = unmatched
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", required=True)
    ap.add_argument("--dxil-spirv", required=True)
    ap.add_argument("--runner", required=True)
    ap.add_argument("--only")
    ap.add_argument("--json")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("-j", type=int, default=2)
    a = ap.parse_args()
    dirs = []
    for d in sorted(Path(a.census).iterdir()):
        src = d / "src.hlsl"
        if not src.exists() or (a.only and a.only not in d.name):
            continue
        if "[numthreads" not in src.read_text():
            continue  # graphics stages: not run here
        dirs.append(d)
    with cf.ThreadPoolExecutor(a.j) as ex:
        recs = list(ex.map(lambda d: one(d, a), dirs))
    for r in recs:
        print(f"{r['id']:44} {r['status'][:400]}" + (f"  (dxc-only: {r['dxc_only']})" if r.get("dxc_only") else ""))
    summ = {k: sum(1 for r in recs if r["status"].startswith(k)) for k in ("same", "differ", "nondeterministic", "skipped", "unmapped")}
    summ["other"] = len(recs) - sum(summ.values())
    summ["total"] = len(recs)
    print(json.dumps(summ))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(summary=summ, programs=recs), indent=1))


if __name__ == "__main__":
    sys.exit(main())
