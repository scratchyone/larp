#!/usr/bin/env python3
"""Turn a cost-probe run into cost.json + a Markdown summary.

  analyze.py GEN_DIR D3D12_OUT_DIR [--vk VK_MEASURE.json] --json cost.json --md summary.md

GEN_DIR is gen.py's output (forms.json, inputs/), D3D12_OUT_DIR is
costprobe_d3d12's (d3d12.tsv, exact/), VK_MEASURE.json blackwell-probe's
`measure --json` over GEN_DIR/dxil.
"""

import argparse
import json
import math
import struct
from pathlib import Path

REPS = 32  # 48 - 16 applications between the two size kernels


def f32(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def is_denorm(u):
    return (u & 0x7F800000) == 0 and (u & 0x007FFFFF) != 0


def is_nan(u):
    return (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0


def mul_rne(a, b, ftz):
    """IEEE f32 product (round to nearest even), optional flush of inputs/outputs."""
    if ftz:
        a = a & 0x80000000 if is_denorm(a) else a
        b = b & 0x80000000 if is_denorm(b) else b
    import numpy as np

    with np.errstate(all="ignore"):
        p = np.float32(f32(a)) * np.float32(f32(b))
        r = int(np.array([p], dtype=np.float32).view(np.uint32)[0])
    if ftz and is_denorm(r):
        r &= 0x80000000
    return r


def legacy_model(a, b, ftz):
    za = (a & 0x7FFFFFFF) == 0 or (ftz and is_denorm(a))
    zb = (b & 0x7FFFFFFF) == 0 or (ftz and is_denorm(b))
    if za or zb:
        return 0
    return mul_rne(a, b, ftz)


def same(x, y, nan_any):
    return x == y or (nan_any and is_nan(x) and is_nan(y))


def load_tsv(path):
    rows = {}
    dev = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("# device"):
            dev = line.split("\t", 1)[1]
            continue
        if line.startswith("name\t") or not line.strip():
            continue
        f = line.split("\t")
        rows[f[0]] = {"mode": f[1], "compile_ms": float(f[2]), "blob": int(f[3]), "status": f[4],
                      "ns_median": float(f[5]), "ns_min": float(f[6]),
                      "ns_all": [int(x) for x in f[7].split(",") if x]}
    return dev, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("d3d")
    ap.add_argument("--vk")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    gen, d3d = Path(a.gen), Path(a.d3d)
    meta = json.loads((gen / "forms.json").read_text())
    forms = meta["forms"]
    dev, d = load_tsv(d3d / "d3d12.tsv")
    vk = {}
    vk_dev = None
    if a.vk:
        vj = json.loads(Path(a.vk).read_text())
        vk_dev = f'{vj["meta"].get("device")} (driver {vj["meta"].get("driver")})'
        for r in vj["rows"]:
            name = r["file"].rsplit(".dxil", 1)[0]
            vk[name] = r
    tm = meta["time"]
    apps = tm["groups"] * tm["threads_per_group"] * tm["iters"] * tm["apps_per_iter"]

    def variants(f):
        return ["o3"] if "atom" in forms[f]["tags"] else ["o3", "od"]

    out = {"device_d3d12": dev, "device_vulkan": vk_dev, "units": {
        "d3d12_bytes_per_app": "GetCachedBlob size slope per application ((ring48-ring16)/32), bytes",
        "sass_est": "bytes/16: Blackwell SASS instructions are 16 bytes (estimate; blob framing assumed constant)",
        "vk_bytes_per_app": "Vulkan 'Binary Size' slope per application, bytes (DXIL->dxil-spirv->SPIR-V front-end)",
        "regs": "Vulkan 'Register Count' of the ring48 / fresh48 kernels",
        "ns_per_kapp": "GPU time per 1000 applications per thread-lane (ns), ring kernel, median of reps",
        "rel_fmul": "time relative to at_fmul (a plain FMUL ring)",
        "dxil_per_app": "DXIL instructions per application after dxc (o3) or as written (od)"},
        "forms": {}, "groups": {}}

    dt = d
    fmul_ns = None
    if "at_fmul.o3.time" in d and d["at_fmul.o3.time"]["ns_median"] > 0:
        fmul_ns = d["at_fmul.o3.time"]["ns_median"]

    for f, m in forms.items():
        rec = {"group": m["group"], "note": m["note"], "control": m["control"], "body": m["body"], "variants": {}}
        for v in variants(f):
            n = f"{f}.{v}"
            r = {}
            for t in ("ring", "fresh"):
                tb = {k: {"blob": dt[f"{n}.{t}{k}"]["blob"]} for k in ("16", "48") if f"{n}.{t}{k}" in dt}
                s = (tb["48"]["blob"] - tb["16"]["blob"]) / REPS if "16" in tb and "48" in tb else None
                r[f"d3d12_bytes_per_app_{t}"] = s
                r[f"sass_est_d3d12_{t}"] = None if s is None else round(s / 16, 2)
                vlo, vhi = vk.get(f"{n}.{t}16"), vk.get(f"{n}.{t}48")
                if vlo and vhi and vlo.get("binary_bytes") and vhi.get("binary_bytes"):
                    vs = (vhi["binary_bytes"] - vlo["binary_bytes"]) / REPS
                    r[f"vk_bytes_per_app_{t}"] = vs
                    r[f"sass_est_vk_{t}"] = round(vs / 16, 2)
                    r[f"regs_vk_{t}48"] = vhi.get("regs")
                    r[f"regs_vk_{t}16"] = vlo.get("regs")
                r[f"dxil_per_app_{t}"] = m.get(f"dxil_per_rep_{v}_{t}")
            tr = d.get(f"{n}.time")
            if tr and tr["ns_median"] > 0:
                r["ns_per_kapp"] = round(tr["ns_median"] * 1000 / apps, 6)
                r["time_ns_median"] = tr["ns_median"]
                r["time_spread"] = round((max(tr["ns_all"]) - min(tr["ns_all"])) / tr["ns_median"], 3) if tr["ns_all"] else None
                if fmul_ns:
                    r["rel_fmul"] = round(tr["ns_median"] / fmul_ns, 3)
            vt = vk.get(f"{n}.time")
            if vt:
                r["regs_vk_time"] = vt.get("regs")
            statuses = {k: d[f"{n}.{k}"]["status"] for k in ("ring16", "ring48", "fresh16", "fresh48", "exact", "time")
                        if f"{n}.{k}" in d}
            bad = {k: s for k, s in statuses.items() if s != "ok"}
            if bad:
                r["d3d12_status"] = bad
            rec["variants"][v] = r
        out["forms"][f] = rec

    # ---------------------------------------------------------------- exactness
    def outwords(name):
        p = d3d / "exact" / f"{name}.out"
        if not p.exists():
            return None
        b = p.read_bytes()
        return list(struct.unpack(f"<{len(b) // 4}I", b))

    inputs = {}

    def rows(cls):
        if cls not in inputs:
            b = (gen / "inputs" / f"{cls}.bin").read_bytes()
            inputs[cls] = [struct.unpack_from("<8I", b, i * 32) for i in range(len(b) // 32)]
        return inputs[cls]

    groups = {}
    for f, m in forms.items():
        if m["group"]:
            groups.setdefault(m["group"], []).append(f)
    for g, fs in groups.items():
        ref = fs[0]
        refw = outwords(f"{ref}.o3.exact")
        cls = forms[ref]["inputs"]
        grec = {"reference": f"{ref}.o3", "forms": {}}
        if refw is None:
            grec["error"] = "reference output missing"
            out["groups"][g] = grec
            continue
        R = rows(cls)
        for f in fs:
            for v in variants(f):
                n = f"{f}.{v}"
                w = outwords(f"{n}.exact")
                if w is None:
                    grec["forms"][n] = {"error": "no output"}
                    continue
                diff = [i for i in range(len(refw)) if w[i] != refw[i]]
                diff_nonnan = [i for i in diff if not (is_nan(w[i]) and is_nan(refw[i]))]
                ex = [{"in": [f"{x:08x}" for x in R[i][: forms[f]["arity"]]], "ref": f"{refw[i]:08x}",
                       "got": f"{w[i]:08x}"} for i in diff[:6]]
                grec["forms"][n] = {"mismatch": len(diff), "mismatch_ignoring_nan_payload": len(diff_nonnan),
                                    "control": forms[f]["control"], "examples": ex}
                if forms[f]["control"]:
                    grec["forms"][n]["control_ok"] = len(diff) > 0
        if g == "contract":
            import numpy as np
            fused = unfused = 0
            for i in range(len(refw)):
                a_, b_, c_ = (np.float32(f32(x)) for x in R[i][:3])
                with np.errstate(all="ignore"):
                    u = np.float32(np.float32(a_ * b_) + c_)
                    fz = np.float32(np.float64(a_) * np.float64(b_) + np.float64(c_))
                ub = int(np.array([u]).view(np.uint32)[0])
                fb_ = int(np.array([fz]).view(np.uint32)[0])
                if ub != fb_ and not (is_nan(ub) and is_nan(fb_)):
                    if refw[i] == ub:
                        unfused += 1
                    elif refw[i] == fb_:
                        fused += 1
            grec["reference_rounding"] = {"inputs_where_fused_differs": None, "matches_unfused": unfused,
                                          "matches_fused": fused,
                                          "note": "fused model = f64 product+sum rounded once (double rounding rare)"}
        if g == "legacy_mul":
            # Which CPU model does today's form match on this GPU?
            for ftz in (False, True):
                mm = [i for i in range(len(refw)) if refw[i] != legacy_model(R[i][0], R[i][1], ftz)]
                mm2 = [i for i in mm if not (is_nan(refw[i]) and is_nan(legacy_model(R[i][0], R[i][1], ftz)))]
                grec[f"cpu_model_{'ftz' if ftz else 'ieee'}"] = {
                    "mismatch": len(mm), "mismatch_ignoring_nan_payload": len(mm2),
                    "examples": [{"in": [f"{R[i][0]:08x}", f"{R[i][1]:08x}"], "gpu": f"{refw[i]:08x}",
                                  "model": f"{legacy_model(R[i][0], R[i][1], ftz):08x}"} for i in mm[:6]]}
            neg0 = sum(1 for x in refw if x == 0x80000000)
            grec["reference_negative_zero_outputs"] = neg0
        out["groups"][g] = grec

    # One-operand rings carry an extra xor per application (gen.py); subtract at_id's ring.
    base = out["forms"].get("at_id", {}).get("variants", {}).get("o3", {})
    for f, rec in out["forms"].items():
        if forms[f]["arity"] != 1 or f == "at_id":
            continue
        for v, r in rec["variants"].items():
            for k in ("d3d12_bytes_per_app_ring", "vk_bytes_per_app_ring"):
                if r.get(k) is not None and base.get(k) is not None:
                    r[k + "_net"] = r[k] - base[k]
                    r[k.replace("bytes_per_app", "sass_est").replace("vk_sass", "sass_est_vk").replace("d3d12_sass", "sass_est_d3d12") + "_net"] = round((r[k] - base[k]) / 16, 2)
            if r.get("ns_per_kapp") is not None and base.get("ns_per_kapp") is not None:
                r["ns_per_kapp_net"] = round(r["ns_per_kapp"] - base["ns_per_kapp"], 6)
    out["units"]["_net"] = "one-operand forms: ring value minus at_id's (the mixing xor)"

    Path(a.json).write_text(json.dumps(out, indent=1))

    # ---------------------------------------------------------------- markdown
    L = [f"# cost probe summary", "", f"- D3D12 device: {dev}", f"- Vulkan device: {vk_dev}",
         f"- time kernels: {tm['groups']} groups x 64 threads x {tm['iters']} iters x {tm['apps_per_iter']} apps",
         "", "| form | var | group | D3D12 B/app ring | ~SASS | fresh | VK B/app ring | VK fresh | regs r48 | DXIL/app ring | rel fmul | exact |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, rec in out["forms"].items():
        for v, r in rec["variants"].items():
            ex = ""
            g = rec["group"]
            if g and g in out["groups"]:
                e = out["groups"][g]["forms"].get(f"{f}.{v}", {})
                if "mismatch" in e:
                    ex = "=" if e["mismatch"] == 0 else f"{e['mismatch']} diff" + (" (ctl)" if rec["control"] else "")

            def fmt(x, nd=2):
                return "–" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))
            L.append(f"| {f} | {v} | {g or ''} | {fmt(r.get('d3d12_bytes_per_app_ring'))} | {fmt(r.get('sass_est_d3d12_ring'))} | "
                     f"{fmt(r.get('d3d12_bytes_per_app_fresh'))} | {fmt(r.get('vk_bytes_per_app_ring'))} | {fmt(r.get('vk_bytes_per_app_fresh'))} | "
                     f"{fmt(r.get('regs_vk_ring48'))} | {fmt(r.get('dxil_per_app_ring'))} | {fmt(r.get('rel_fmul'), 3)} | {ex} |")
    L += ["", "## Exactness groups", ""]
    for g, grec in out["groups"].items():
        L.append(f"### {g} (reference {grec.get('reference')})")
        for n, e in grec.get("forms", {}).items():
            L.append(f"- {n}: {e.get('mismatch', e.get('error'))} mismatches"
                     + (f", control {'OK' if e.get('control_ok') else 'NOT DETECTED'}" if e.get("control") else "")
                     + (f"; e.g. {e['examples'][:2]}" if e.get("examples") else ""))
        for k in ("cpu_model_ieee", "cpu_model_ftz"):
            if k in grec:
                L.append(f"- {k}: {grec[k]['mismatch']} mismatches ({grec[k]['mismatch_ignoring_nan_payload']} ignoring NaN payload); e.g. {grec[k]['examples'][:3]}")
        if "reference_negative_zero_outputs" in grec:
            L.append(f"- -0 outputs of the reference: {grec['reference_negative_zero_outputs']}")
        L.append("")
    Path(a.md).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
