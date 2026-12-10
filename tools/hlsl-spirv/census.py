#!/usr/bin/env python3
"""larp's own HLSL as SPIR-V: compile, validate, and check against DXIL.

Every HLSL program larp owns (the layer's passes in crates/larp-gpu, inline
or in .hlsl files, and shaders/replace/*) is compiled twice with the same dxc:

- DXIL (the reference): the layer's passes as `<stage>_6_0` (in the shipping
  build they go through D3DCompile `*_5_1` to DXBC, which dxc cannot emit),
  shaders/replace as `<stage>_6_6` with apps/larp/build.rs's flags;
- SPIR-V: `-spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout` with the
  register shifts below (one descriptor set per register space).

Then `spirv-val`, and an interface comparison of the two: every resource the
DXIL binds (class, register, space, count, dimension) must be in the SPIR-V
at its mapped (set, binding) with a matching descriptor kind, every cbuffer
member at the same byte offset, the same thread-group size, and for graphics
stages the same number of input/output signature elements. `--run` adds the
differential execution (diffexec.py): DXIL through dxil-spirv and dxc's
SPIR-V on the same random inputs, outputs compared bit for bit.

Usage: census.py [--out DIR] [--only SUBSTR] [--json FILE]
       census.py --emit DIR   the layer's passes' SPIR-V by dxc, a manifest and a Rust table, into DIR
                              (not what larp-gpu ships: its passes are FXC on D3D12, so spirv/
                              comes from fxc.py, which runs FXC's own DXBC through vkd3d-shader)
       census.py --check DIR  whether DIR's manifest still matches the sources (no compile)
Needs dxc (DXC or PATH), spirv-val and spirv-cross on PATH.
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GPU = ROOT / "crates/larp-gpu/src"
REPLACE = ROOT / "shaders/replace"
DXC = os.environ.get("DXC", "dxc")

# Register class -> binding shift (same for every space). One set per space.
SHIFTS = {"b": 0, "t": 1000, "u": 2000, "s": 3000}
SPV_FLAGS = ["-spirv", "-fspv-target-env=vulkan1.3", "-fvk-use-dx-layout", "-fspv-entrypoint-name=main"] + [
    a for c, n in SHIFTS.items() for a in (f"-fvk-{c}-shift", str(n), "all")
]


def raw_const(rel, name):
    """The text of `const NAME: &str = r#"..."#;` (or r"...") in a Rust file."""
    s = (GPU / rel).read_text()
    m = re.search(r"const " + re.escape(name) + r': &str =\s*r(#*)"(.*?)"\1', s, re.S)
    if not m:
        raise SystemExit(f"{rel}: no raw const {name}")
    return m.group(2)


def layer_passes():
    """(id, source, entry, stage, origin) of every pass the layer compiles."""
    out = []

    def add(id_, src, entry, stage, origin):
        out.append(dict(id=id_, src=src, entry=entry, stage=stage, origin=origin, sm="6_0", hv="2018", inc=None))

    add("host.plane_corners", raw_const("host.rs", "PLANE_CORNERS"), "corner", "vs", "host.rs PLANE_CORNERS")
    for c in ("PLANE_STEPS", "PLANE_FLOATS"):
        add("host." + c.lower(), raw_const("host.rs", c), "plane", "ps", f"host.rs {c}")
    for c in ("CARD_COMPARE_WIDE", "CARD_FETCH"):
        add("host." + c.lower(), raw_const("host.rs", c), "main", "cs", f"host.rs {c}")
    add("indirect.clamp", raw_const("indirect.rs", "SOURCE"), "main", "cs", "indirect.rs SOURCE (draw-argument clamp)")
    add("mips.readback", raw_const("mips/gpu_readback.rs", "SHADER"), "main", "cs", "mips/gpu_readback.rs SHADER")
    ov = raw_const("overlay.rs", "SOURCE")
    add("overlay.vs", ov, "corner", "vs", "overlay.rs SOURCE")
    add("overlay.ps", ov, "shade", "ps", "overlay.rs SOURCE")
    for c in ("SAMPLE_SOURCE", "COMPARE_SOURCE"):
        add("samplers." + c.lower(), raw_const("pipeline/samplers/wine.rs", c), "main", "cs", f"samplers/wine.rs {c}")
    pl = raw_const("planes.rs", "SOURCE")
    add("planes.vs", pl, "corner", "vs", "planes.rs SOURCE")
    add("planes.ps", pl, "texel", "ps", "planes.rs SOURCE")
    rr = raw_const("rr/convert.rs", "SOURCE")
    # Every Kinds the built-in map can give (rr/convert.rs Kinds::of).
    for oct24 in (0, 1):
        for rough in (0, 3):
            for gloss in (0, 1):
                for spec in (0, 1, 2):
                    d = (f"#define OCT24 {oct24}\n#define ROUGH_CHANNEL {rough}\n#define GLOSS {gloss}\n"
                         f"#define SPECULAR {spec}\n#define UNWRITTEN 0.5\n#define HIT_ABS 2\n")
                    add(f"rr.convert.o{oct24}r{rough}g{gloss}s{spec}", d + rr, "main", "cs", "rr/convert.rs SOURCE + Kinds")
    for c in ("DECODE", "POSITIONS", "INSTANCES", "TRIANGLES", "COPY"):
        add("rt." + c.lower(), raw_const("rt.rs", c), "main", "cs", f"rt.rs {c}")
    for c in ("SOURCE", "MERGE_SOURCE"):
        add("uicolour." + c.lower(), raw_const("uicolour.rs", c), "main", "cs", f"uicolour.rs {c}")
    add("vrs.downsample", raw_const("vrs.rs", "DOWNSAMPLE_HLSL"), "main", "cs", "vrs.rs DOWNSAMPLE_HLSL")
    add("gpu_detile", (GPU / "gpu_detile.hlsl").read_text(), "main", "cs", "gpu_detile.hlsl")
    mv = (GPU / "mvfg.hlsl").read_text()
    passes = int(re.search(r"const PASSES: usize = (\d+);", (GPU / "mvfg.rs").read_text()).group(1))
    for p in range(passes):
        add(f"mvfg.pass{p}", f"#define PASS {p}\n" + mv, "main", "cs", "mvfg.hlsl (mvfg.rs compile(pass))")
    nis_main = (GPU / "nis/NIS_Main.hlsl").read_text()
    nis_scaler = (GPU / "nis/NIS_Scaler.h").read_text()
    sh = (GPU / "sharpen.rs").read_text()
    block = re.search(r"const BLOCK: u32 = (\d+);", sh).group(1)
    threads = re.search(r"const THREADS: u32 = (\d+);", sh).group(1)
    for hdr in (0, 1):
        opts = (f"#define NIS_SCALER 0\n#define NIS_HDR_MODE {hdr}\n#define NIS_CLAMP_OUTPUT {1 - hdr}\n"
                f"#define NIS_BLOCK_WIDTH {block}\n#define NIS_BLOCK_HEIGHT {block}\n#define NIS_THREAD_GROUP_SIZE {threads}\n")
        add(f"sharpen.nis.hdr{hdr}", opts + nis_main.replace('#include "NIS_Scaler.h"', nis_scaler, 1), "main", "cs",
            "sharpen.rs source(hdr) (NIS)")
    return out


def replacements():
    stages = {"compute": "cs", "pixel": "ps", "vertex": "vs", "mesh": "ms"}
    out = []
    for f in sorted(REPLACE.glob("*.hlsl")):
        h, st = f.name.split(".")[:2]
        out.append(dict(id=f"replace.{h}.{st}", src=f.read_text(), entry="main", stage=stages[st],
                        origin=f"shaders/replace/{f.name}", sm="6_6", hv="2021", inc=str(REPLACE)))
    return out


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# --- DXIL side: dxc -dumpbin reflection comments --------------------------------------------

DIM_KIND = {"buf": "texel", "2d": "image", "2darray": "image", "3d": "image", "1d": "image", "cube": "image",
            "1darray": "image", "cubearray": "image", "2dMS": "image", "2darrayMS": "image", "r/o": "buffer",
            "r/w": "buffer", "NA": "na", "ras": "accel"}


def dxil_reflect(dump):
    res = []
    sect = re.search(r"; Resource Bindings:\n;\n;.*\n;.*\n((?:; .*\n)*)", dump)
    for line in (sect.group(1).splitlines() if sect else []):
        f = line[1:].split()
        if len(f) < 7:
            continue
        name, typ, fmt, dim, _id, bind, count = f[:7]
        m = re.match(r"(cb|t|u|s)(\d+)(?:,space(\d+))?$", bind)
        if not m:
            continue
        cls = {"cb": "b"}.get(m.group(1), m.group(1))
        res.append(dict(name=name, type=typ, dim=dim, cls=cls, reg=int(m.group(2)), space=int(m.group(3) or 0),
                        count=count))
    cbuf = {}
    for m in re.finditer(r"; cbuffer (\S+)\n;\s*\{\n(.*?)\n;\s*\}\s*\n;\s*\n;\s*\}?", dump, re.S):
        body = m.group(2)
        offs = [int(o) for o in re.findall(r"; Offset:\s+(\d+)\s*$", body, re.M)]
        size = re.search(r"; Offset:\s+0 Size:\s+(\d+)", dump[m.end() - 200:m.end() + 200]) or re.search(
            r"; Offset:\s+0 Size:\s+(\d+)", body)
        cbuf[m.group(1)] = dict(offsets=offs, size=int(size.group(1)) if size else None)
    tg = re.search(r"!\{i32 (\d+), i32 (\d+), i32 (\d+)\}", dump.split("dx.entryPoints")[-1]) if "dx.entryPoints" in dump else None
    numthreads = None
    m = re.search(r"; numthreads\((\d+), (\d+), (\d+)\)", dump) or re.search(r"!dx\.entryPoints.*?\n(?:.*\n)*?!\d+ = !\{i32 4, !(\d+)", dump)
    tgm = re.search(r"[{,] ?i32 4, !(\d+)", dump)
    if tgm:
        node = re.search(r"!" + tgm.group(1) + r" = !\{i32 (\d+), i32 (\d+), i32 (\d+)\}", dump)
        if node:
            numthreads = [int(node.group(i)) for i in (1, 2, 3)]
    sig = {}
    for kind in ("Input", "Output"):
        sm = re.search(r"; " + kind + r" signature:\n;\n;.*\n;.*\n((?:; .*\n)*)", dump)
        rows = [r for r in (l[1:].split() for l in (sm.group(1).splitlines() if sm else [])) if len(r) >= 5 and r[1].isdigit()]
        sig[kind] = sorted(r[0] + r[1] for r in rows if not r[0].upper().startswith("SV_") or r[0].upper() == "SV_TARGET")
    return dict(resources=res, cbuffers=cbuf, numthreads=numthreads, sig=sig)


# --- SPIR-V side: spirv-cross --reflect -----------------------------------------------------

def spv_reflect(path):
    r = run(["spirv-cross", str(path), "--reflect"])
    if r.returncode:
        return None, r.stderr.strip()[:300]
    return json.loads(r.stdout), None


def spv_bindings(refl):
    out = {}
    kinds = {"textures": "image", "separate_images": "image", "images": "image", "ssbos": "buffer",
             "ubos": "cbuffer", "separate_samplers": "sampler", "acceleration_structures": "accel"}
    for key, kind in kinds.items():
        for r in refl.get(key, []):
            t = refl["types"].get(r["type"], {}) if key in ("ubos", "ssbos") else {}
            texel = r.get("type", "").startswith("_") is False and "buffer" in str(refl.get("types", {}).get(r["type"], ""))
            out[(r.get("set", 0), r.get("binding", 0))] = dict(kind=kind, key=key, name=r.get("name"), type=r["type"],
                                                               array=r.get("array", [1]), refl=r)
    return out


def member_offsets(refl, tname):
    t = refl["types"].get(tname)
    return [m.get("offset") for m in t["members"]] if t else None


def compare(dx, refl, stage):
    problems = []
    sb = spv_bindings(refl)
    for r in dx["resources"]:
        key = (r["space"], r["reg"] + SHIFTS[r["cls"]])
        got = sb.get(key)
        where = f"{r['cls']}{r['reg']} space{r['space']} ({r['name']})"
        if got is None:
            problems.append(f"{where} missing at set {key[0]} binding {key[1]}")
            continue
        ok = {
            "cbuffer": {"ubos"},
            "texture": {"separate_images", "textures", "ssbos", "acceleration_structures"},
            "UAV": {"images", "ssbos"},
            "sampler": {"separate_samplers"},
        }.get(r["type"], set())
        if got["key"] not in ok:
            problems.append(f"{where}: DXIL {r['type']}/{r['dim']} vs SPIR-V {got['key']}")
        texel = r["dim"] == "buf"
        if texel != ("Buffer" in str(got["type"])) and got["key"] in ("images", "separate_images"):
            problems.append(f"{where}: DXIL dim {r['dim']} vs SPIR-V {got['type']}")
        n = r["count"]
        arr = got["array"][0] if got["array"] else 1
        if n.isdigit() and int(n) != arr and not (r["count"] == "1" and arr in (0, 1)):
            problems.append(f"{where}: count {n} vs SPIR-V array {arr}")
        if r["type"] == "cbuffer":
            cb = dx["cbuffers"].get(r["name"])
            offs = member_offsets(refl, got["type"])
            bs = got["refl"].get("block_size")
            if cb is None:
                problems.append(f"{where}: no DXIL layout for cbuffer")
            elif offs is not None:
                it = iter(cb["offsets"])
                if not all(o in it for o in offs):
                    problems.append(f"cbuffer {r['name']}: member offsets SPIR-V {offs[:16]} not in DXIL {cb['offsets'][:16]}")
                if cb["size"] and bs and not (cb["size"] - 16 < bs <= cb["size"]):
                    problems.append(f"cbuffer {r['name']}: size DXIL {cb['size']} vs SPIR-V block {bs}")
    ep = (refl.get("entryPoints") or [{}])[0]
    if stage in ("cs", "ms") and list(ep.get("workgroup_size") or []) != (dx["numthreads"] or []):
        problems.append(f"numthreads DXIL {dx['numthreads']} vs SPIR-V {ep.get('workgroup_size')}")
    if stage in ("vs", "ps"):
        for kind, key in (("Input", "inputs"), ("Output", "outputs")):
            want = len(dx["sig"][kind])
            have = len([v for v in refl.get(key, []) if "location" in v])
            if want != have:
                problems.append(f"{kind} signature: DXIL {want} non-SV elements vs SPIR-V {have} locations")
    return problems


def one(p, out):
    d = out / p["id"]
    d.mkdir(parents=True, exist_ok=True)
    src = d / "src.hlsl"
    src.write_text(p["src"])
    prof = f"{p['stage']}_{p['sm']}"
    common = ["-nologo", "-T", prof, "-E", p["entry"], "-HV", p["hv"]] + (["-I", p["inc"]] if p["inc"] else [])
    rec = dict(id=p["id"], origin=p["origin"], profile=prof, entry=p["entry"])
    r = run([DXC] + common + ["-Fo", str(d / "ref.dxil"), str(src)], timeout=600)
    rec["dxil"] = r.returncode == 0
    if r.returncode:
        rec["dxil_err"] = (r.stderr.strip().splitlines() or ["?"])[0][:300]
    r = run([DXC] + common + SPV_FLAGS + ["-Fo", str(d / "out.spv"), str(src)], timeout=600)
    rec["spirv"] = r.returncode == 0
    rec["wave32"] = bool(re.search(r"\[WaveSize\(32\)\]", p["src"])) or bool(re.search(r"\bWave[A-Z]\w*\(", p["src"]))
    if r.returncode:
        err = [l for l in r.stderr.splitlines() if "error" in l] or r.stderr.strip().splitlines() or [f"exit {r.returncode}"]
        rec["spirv_err"] = ("dxc crashed (SIGSEGV)" if r.returncode in (-11, 139) else err[0])[:300]
        return rec
    v = run(["spirv-val", "--target-env", "vulkan1.3", "--scalar-block-layout", str(d / "out.spv")])
    rec["valid"] = v.returncode == 0
    if v.returncode:
        rec["val_err"] = v.stderr.strip()[:300]
    if not rec["dxil"]:
        return rec
    dump = run([DXC, "-dumpbin", str(d / "ref.dxil")]).stdout
    dx = dxil_reflect(dump)
    refl, err = spv_reflect(d / "out.spv")
    if refl is None:
        rec["iface"] = ["spirv-cross: " + err]
        return rec
    rec["iface"] = compare(dx, refl, p["stage"])
    rec["resources"] = len(dx["resources"])
    (d / "iface.json").write_text(json.dumps(dict(dxil=dx, problems=rec["iface"]), indent=1))
    return rec


def sha(b):
    import hashlib
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def manifest_of(progs):
    return {p["id"]: dict(origin=p["origin"], entry=p["entry"], stage=p["stage"], profile=f"{p['stage']}_{p['sm']}",
                          source_sha256=sha(p["src"])) for p in progs}


def emit(d, j):
    """The layer's passes as committed SPIR-V: dxc on the build host need not speak SPIR-V
    (the Windows SDK's does not), and the sources made at run time (defines) are all known."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    progs = layer_passes()
    tmp = d / ".work"
    with cf.ThreadPoolExecutor(j) as ex:
        recs = list(ex.map(lambda p: one(p, tmp), progs))
    bad = [r["id"] for r in recs if not (r.get("spirv") and r.get("valid") and not r.get("iface"))]
    if bad:
        raise SystemExit(f"not emitted, failing: {bad}")
    man = manifest_of(progs)
    ver = run([DXC, "--version"]).stdout.strip()
    rows = []
    for p in progs:
        spv = (tmp / p["id"] / "out.spv").read_bytes()
        (d / f"{p['id']}.spv").write_bytes(spv)
        man[p["id"]]["spirv_sha256"] = sha(spv)
        man[p["id"]]["wave32"] = next(r["wave32"] for r in recs if r["id"] == p["id"])
        rows.append(f'    ("{p["id"]}", include_bytes!("{p["id"]}.spv")),')
    (d / "manifest.json").write_text(json.dumps(dict(dxc=ver, flags=SPV_FLAGS, programs=man), indent=1) + "\n")
    (d / "table.rs").write_text(
        "// Generated by tools/hlsl-spirv/census.py --emit: do not edit.\n"
        "//! larp's own passes as SPIR-V for the Vulkan host (feature `vulkan`): (id, words); every\n"
        "//! entry point is `main` (the HLSL entry is in manifest.json).\n"
        "//! Registers map to one set per space, b+0 t+1000 u+2000 s+3000 (manifest.json).\n\n"
        "pub(crate) static PASSES: &[(&str, &[u8])] = &[\n" + "\n".join(rows) + "\n];\n\n"
        "/// The SPIR-V of pass `id` (as manifest.json names it).\n"
        "pub(crate) fn spirv(id: &str) -> Option<&'static [u8]> {\n"
        "    PASSES.iter().find(|p| p.0 == id).map(|p| p.1)\n}\n")
    import shutil
    shutil.rmtree(tmp)
    print(f"emitted {len(progs)} programs into {d}")


def check(d):
    man = json.loads((Path(d) / "manifest.json").read_text())["programs"]
    now = manifest_of(layer_passes())
    stale = sorted(k for k in set(man) | set(now) if (man.get(k) or {}).get("source_sha256") != (now.get(k) or {}).get("source_sha256"))
    for k in stale:
        print(f"stale {k}: {(now.get(k) or man.get(k))['origin']}")
    print("fresh" if not stale else f"{len(stale)} stale: run census.py --emit {d}")
    return 1 if stale else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit")
    ap.add_argument("--check")
    ap.add_argument("--out", default="target/hlsl-spirv")
    ap.add_argument("--only")
    ap.add_argument("--json")
    ap.add_argument("-j", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.emit:
        return emit(a.emit, a.j)
    if a.check:
        return check(a.check)
    out = Path(a.out)
    progs = layer_passes() + replacements()
    if a.only:
        progs = [p for p in progs if a.only in p["id"]]
    with cf.ThreadPoolExecutor(a.j) as ex:
        recs = list(ex.map(lambda p: one(p, out), progs))
    recs.sort(key=lambda r: r["id"])
    for r in recs:
        status = "ok" if r.get("spirv") and r.get("valid") and not r.get("iface") else "FAIL"
        notes = [r.get("dxil_err"), r.get("spirv_err"), r.get("val_err")] + (r.get("iface") or [])
        print(f"{status:4} {r['id']:44} {r['profile']:6} {'w32 ' if r['wave32'] else ''}" + "; ".join(n for n in notes if n))
    tot = len(recs)
    summ = dict(total=tot, dxil=sum(r["dxil"] for r in recs), spirv=sum(r.get("spirv", False) for r in recs),
                valid=sum(r.get("valid", False) for r in recs),
                iface_ok=sum(1 for r in recs if r.get("valid") and r.get("dxil") and not r.get("iface")))
    print(json.dumps(summ))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(summary=summ, programs=recs), indent=1))
    return 0 if summ["iface_ok"] == tot else 1


if __name__ == "__main__":
    sys.exit(main())
