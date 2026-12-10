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

Bindless (larp-rhi's layout today, HOME-3077's dxbc2spv), when it fits:
  t_k texture  -> set 0 [k]     t_k raw/structured buffer -> set 2 [k]
  u_k texture  -> set 1 [k]     u_k buffer                -> set 2 [k]
  s_k          -> set 3 [k]     cb0 space 0               -> push data at 0
Local (PipelineLayout::Local + push_descriptors, dxbc2spv_local) otherwise:
a second constant buffer, b0 over PUSH_BYTES (248), a t and a u buffer at
the same k, or typed buffer SRVs. A register space other than 0 is refused.
P8b's passes (ROOT_SIZES) keep HOME-3077's root-signature sizes. Needs the
tools with vkd3d-srv-ssbo.patch v2 (typed buffer UAVs as storage buffers).

Usage: fxc.py --tools DIR --local-tool PATH --emit OUTDIR [--only S] [-j N]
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


DCL = re.compile(r"^dcl_(\w+)\b.*?\b(CB|T|U|S)(\d+)\[(\d+):(\d+)\](?:\[(\d+)\])?.*?space=(\d+)")


def ranges(asm):
    """FXC's resource declarations: (kind, class, lo, hi, cb vec4s, space)."""
    out = []
    for line in asm.splitlines():
        m = DCL.match(line.strip())
        if m:
            kind, cls, _, lo, hi, size, space = m.groups()
            out.append((kind, cls, int(lo), int(hi), int(size or 0), int(space)))
    return out


# Passes P8b (HOME-3077, crates/larp-present/shaders/gen.sh) binds with the sizes of
# their D3D12 root signatures, not of what each pass declares: the same numbers here,
# so their binaries come out byte-identical. (srvs, uavs, samplers, push bytes)
ROOT_SIZES = {
    "planes.vs": (0, 0, 0, 96), "planes.ps": (2, 0, 1, 96), "uicolour.source": (3, 1, 0, 16),
    "overlay.vs": (2, 0, 0, 48), "overlay.ps": (2, 0, 0, 48),
    "sharpen.nis.hdr0": (1, 1, 1, 112), "sharpen.nis.hdr1": (1, 1, 1, 112),
    **{f"mvfg.pass{k}": (6, 10, 1, 64) for k in range(8)},
}


def plan(decls):
    """How a pass binds on Vulkan: ("bindless", args) when larp-rhi's Bindless
    layout takes it (HOME-3077's dxbc2spv), else ("local", args) for
    dxbc2spv_local, or ("refused", reasons)."""
    if any(d[5] != 0 for d in decls):
        return "refused", [f"register space {d[5]} ({d[1]}{d[2]})" for d in decls if d[5] != 0]
    cbs = [d for d in decls if d[1] == "CB"]
    push = next((d[4] * 16 for d in cbs if d[2] == 0), 0)
    buffer = lambda d: "raw" in d[0] or "structured" in d[0] or d[0].endswith("buffer")  # noqa: E731
    typed_buffer = [d for d in decls if d[0] == "resource_buffer"]
    tb = {r for d in decls if d[1] == "T" and buffer(d) for r in range(d[2], d[3] + 1)}
    ub = {r for d in decls if d[1] == "U" and buffer(d) for r in range(d[2], d[3] + 1)}
    why_local = []
    if any(d[2] != 0 or d[3] != 0 for d in cbs):
        why_local.append("constant buffers past b0")
    if push > 248:
        why_local.append(f"b0 is {push} B, over PUSH_BYTES")
    if tb & ub:
        why_local.append(f"t and u buffers share k {sorted(tb & ub)}")
    if typed_buffer:
        why_local.append("typed buffer SRVs (texel buffers)")
    if not why_local:
        n = lambda cls: max((d[3] + 1 for d in decls if d[1] == cls), default=0)  # noqa: E731
        return "bindless", [n("T"), n("U"), n("S"), push]
    specs = [f"{'C' if d[1] == 'CB' else d[1]}:{d[2]}:{d[3]}" for d in decls]
    return "local", dict(push=push if push <= 248 else 0, ranges=specs, why=why_local)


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
    kind, args = ("bindless", list(ROOT_SIZES[p["id"]])) if p["id"] in ROOT_SIZES else plan(ranges(asm))
    rec["layout"] = kind
    if kind == "refused":
        rec["status"] = "not translated: " + "; ".join(args)
        return rec
    if kind == "bindless":
        rec.update(srvs=args[0], uavs=args[1], samplers=args[2], push=args[3])
        cmd = [str(tools / "dxbc2spv"), str(d / "out.dxbc"), str(d / "raw.spv")] + [str(x) for x in args]
    else:
        rec.update(push=args["push"], ranges=args["ranges"], local_because=args["why"])
        cmd = [a.local_tool, str(d / "out.dxbc"), str(d / "raw.spv"), str(args["push"])] + args["ranges"]
    r = run(cmd, env=env)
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
        lay = f"bindless t{r['srvs']} u{r['uavs']} s{r['samplers']} push {r['push']}" if r.get("layout") == "bindless" else \
            f"local push {r.get('push')} {' '.join(r.get('ranges', []))} ({'; '.join(r.get('local_because', []))})" if r.get("layout") == "local" else ""
        print(f"{r['id']:28} {r['status'][:300]}  [{lay}]")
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
    ap.add_argument("--local-tool", help="dxbc2spv_local built against the tools' vkd3d-prefix")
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
