#!/usr/bin/env python3
"""Route 1 of larp's HLSL -> SPIR-V helper: the passes D3D12 compiles with FXC.

Every pass larp-gpu compiles at run time through D3DCompile (host::compile,
SM 5.1) is compiled here the same way (HOME-3077's fxcrun: Microsoft's
d3dcompiler_47 under Wine, D3DCompile(src, "larp", entry, target, 0, 0)),
and the DXBC is translated by vkd3d-shader (dxbc2spv) onto larp-rhi's
Bindless layout, as vkd3d-proton would run that DXBC. So Vulkan runs the
same program op for op; dxc on the same HLSL does not (tools/hlsl-spirv
diffexec: 20 of 49 passes differ by ULPs).

The source of each pass and of each define variant is census.py's
`layer_passes()` (the text host::compile gets). The binding counts and the
push size come from the DXBC's own declarations (fxcrun's disassembly), so
the table needs no hand-kept numbers:

  t_k texture  -> set 0 [k]     t_k raw/structured buffer -> set 2 [k]
  u_k texture  -> set 1 [k]     u_k buffer                -> set 2 [k]
  s_k          -> set 3 [k]     cb0 space 0               -> push data at 0

A pass that does not fit is listed, not translated: a second constant
buffer, a register space other than 0, a t and a u buffer at the same k,
or push data over larp-rhi's PUSH_BYTES (248).

Usage: fxc.py --tools DIR --emit OUTDIR [--only S] [-j N]
       fxc.py --check OUTDIR     (sources unchanged since the emit; no tools needed)
DIR is HOME-3077's fxc-vkd3d-tools (fxcrun.exe, d3dcompiler_47.dll, dxbc2spv,
vkd3d-prefix/). Needs wine, spirv-opt, spirv-val.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import census  # noqa: E402

PUSH_BYTES = 248
TARGET = {"cs": "cs_5_1", "vs": "vs_5_1", "ps": "ps_5_1"}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def layout(asm):
    """(srvs, uavs, samplers, push bytes, problems) from FXC's declarations."""
    problems = []
    tex, tbuf, utex, ubuf, smp = set(), set(), set(), set(), set()
    push = 0
    for line in asm.splitlines():
        line = line.strip()
        m = re.match(r"dcl_(\w+)(?:\s*\([^)]*\))*(?:\s*\([^)]*\))?\s+([TUSC]B?)(\d+)\[(\d+):(\d+)\](?:\[(\d+)\])?.*?space=(\d+)", line)
        if not m:
            continue
        kind, cls, _, lo, hi, size, space = m.groups()
        lo, hi, space = int(lo), int(hi), int(space)
        if space != 0:
            problems.append(f"{line[:60]}: register space {space}")
        regs = set(range(lo, hi + 1))
        if cls == "CB":
            if lo != 0 or hi != 0:
                problems.append(f"constant buffer b{lo}..b{hi} (only b0 is push data)")
            push = int(size or 0) * 16
        elif cls == "S":
            smp |= regs
        elif cls == "T":
            (tbuf if kind in ("resource_raw", "resource_structured") or "buffer" in line.split()[0] and kind.startswith("resource_buffer") else tex).update(regs)
            if kind == "resource_buffer":
                problems.append(f"{line[:60]}: typed buffer SRV (no texel buffers in the Bindless layout)")
        elif cls == "U":
            if kind.startswith("uav_raw") or kind.startswith("uav_structured"):
                ubuf |= regs
            elif "buffer" in line:
                problems.append(f"{line[:60]}: typed buffer UAV")
                ubuf |= regs
            else:
                utex |= regs
    if tbuf & ubuf:
        problems.append(f"t and u buffers share slots {sorted(tbuf & ubuf)} in set 2")
    if push > PUSH_BYTES:
        problems.append(f"push data {push} B over {PUSH_BYTES}")
    n = lambda s: max(s) + 1 if s else 0  # noqa: E731
    return n(tex | tbuf), n(utex | ubuf), n(smp), push, problems


def one(p, a, work):
    d = work / p["id"]
    d.mkdir(parents=True, exist_ok=True)
    src = d / "src.hlsl"
    src.write_bytes(p["src"].encode())
    tools = Path(a.tools)
    env = dict(os.environ, WINEDEBUG="-all", LD_LIBRARY_PATH=str(tools / "vkd3d-prefix/lib"))
    rec = dict(id=p["id"], origin=p["origin"], entry=p["entry"], target=TARGET[p["stage"]],
               source_sha256=hashlib.sha256(p["src"].encode()).hexdigest())
    r = run(["wine", str(tools / "fxcrun.exe"), str(tools / "d3dcompiler_47.dll"), str(src), p["entry"], rec["target"],
             str(d / "out.dxbc"), str(d / "out.asm")], env=env, timeout=600)
    if r.returncode or not (d / "out.dxbc").exists():
        rec["status"] = f"fxc failed ({r.returncode}): {r.stderr.strip()[-300:]}"
        return rec
    asm = (d / "out.asm").read_text(errors="replace")
    srvs, uavs, samplers, push, problems = layout(asm)
    rec.update(srvs=srvs, uavs=uavs, samplers=samplers, push=push)
    if problems:
        rec["status"] = "does not fit: " + "; ".join(problems)
        return rec
    r = run([str(tools / "dxbc2spv"), str(d / "out.dxbc"), str(d / "raw.spv"), str(srvs), str(uavs), str(samplers), str(push)],
            env=env)
    if r.returncode:
        rec["status"] = f"vkd3d-shader failed: {r.stderr.strip()[-300:]}"
        return rec
    r = run(["spirv-opt", "--skip-validation", "--remove-duplicates", str(d / "raw.spv"), "-o", str(d / "out.spv")])
    if r.returncode:
        rec["status"] = f"spirv-opt failed: {r.stderr.strip()[-200:]}"
        return rec
    v = run(["spirv-val", "--target-env", "vulkan1.3", str(d / "out.spv")])
    if v.returncode:
        rec["status"] = "spirv-val: " + v.stderr.strip()[:300]
        return rec
    rec["dxbc_sha256"] = hashlib.sha256((d / "out.dxbc").read_bytes()).hexdigest()
    rec["spirv_sha256"] = hashlib.sha256((d / "out.spv").read_bytes()).hexdigest()
    rec["wave32"] = bool(re.search(r"\bWave[A-Z]\w*\(", p["src"]))
    rec["status"] = "ok"
    return rec


def emit(a):
    out = Path(a.emit)
    work = out / ".work"
    progs = [p for p in census.layer_passes() if not a.only or a.only in p["id"]]
    with cf.ThreadPoolExecutor(a.j) as ex:
        recs = list(ex.map(lambda p: one(p, a, work), progs))
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.spv"):
        f.unlink()
    rows = []
    for r in recs:
        if r["status"] == "ok":
            shutil.copy(work / r["id"] / "out.spv", out / f"{r['id']}.spv")
            rows.append(f'    ("{r["id"]}", include_bytes!("{r["id"]}.spv")),')
        print(f"{r['id']:28} {r['status'][:300]}" + (f"  [t{r.get('srvs')} u{r.get('uavs')} s{r.get('samplers')} push {r.get('push')}]" if "srvs" in r else ""))
    ver = run(["sha256sum", str(Path(a.tools) / "d3dcompiler_47.dll")]).stdout.split()[0]
    (out / "manifest.json").write_text(json.dumps(dict(
        route="FXC (d3dcompiler_47 via fxcrun, flags 0) -> DXBC -> vkd3d-shader 1.20 + vkd3d-srv-ssbo.patch (dxbc2spv) -> spirv-opt --remove-duplicates",
        d3dcompiler_47_sha256=ver, layout="larp-rhi Bindless: t tex set0, u tex set1, t/u buffers set2, s set3, cb0 push",
        programs={r["id"]: {k: v for k, v in r.items() if k != "id"} for r in recs}), indent=1) + "\n")
    (out / "table.rs").write_text(
        "// Generated by tools/hlsl-spirv/fxc.py --emit: do not edit.\n"
        "//! larp's own passes as SPIR-V for the Vulkan host (feature `vulkan`): FXC's DXBC, the\n"
        "//! bytes D3D12 runs, translated by vkd3d-shader onto larp-rhi's Bindless layout\n"
        "//! (manifest.json: route, binding counts and push size per pass). Entry points are `main`.\n\n"
        "pub(crate) static PASSES: &[(&str, &[u8])] = &[\n" + "\n".join(rows) + "\n];\n\n"
        "/// The SPIR-V of pass `id` (as manifest.json names it).\n"
        "pub(crate) fn spirv(id: &str) -> Option<&'static [u8]> {\n"
        "    PASSES.iter().find(|p| p.0 == id).map(|p| p.1)\n}\n")
    shutil.rmtree(work)
    ok = sum(r["status"] == "ok" for r in recs)
    print(json.dumps(dict(total=len(recs), translated=ok, not_translated=len(recs) - ok)))


def check(d):
    man = json.loads((Path(d) / "manifest.json").read_text())["programs"]
    now = {p["id"]: hashlib.sha256(p["src"].encode()).hexdigest() for p in census.layer_passes()}
    stale = sorted(k for k in set(man) | set(now) if (man.get(k) or {}).get("source_sha256") != now.get(k))
    for k in stale:
        print(f"stale {k}")
    print("fresh" if not stale else f"{len(stale)} stale: rerun fxc.py --emit {d}")
    return 1 if stale else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools")
    ap.add_argument("--emit")
    ap.add_argument("--check")
    ap.add_argument("--only")
    ap.add_argument("-j", type=int, default=2)
    a = ap.parse_args()
    if a.check:
        return check(a.check)
    if not (a.tools and a.emit):
        ap.error("--tools and --emit, or --check")
    return emit(a)


if __name__ == "__main__":
    sys.exit(main())
