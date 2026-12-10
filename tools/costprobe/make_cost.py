#!/usr/bin/env python3
"""Curated cost table for the e-graph extractor from one probe run.

  make_cost.py GEN_DIR ANALYSIS.json [--radv RADV_measure.json] --out cost.json

ANALYSIS.json is analyze.py's output for the NVIDIA run. Per form it keeps:
sass_est (Vulkan Binary Size slope / 16, one-operand forms minus the mixing
xor), d3d12_blob_B (compressed D3D12 blob slope; relative only), rel_time
(ring throughput vs FMUL), regs, dxil ops, the AMD RDNA3 instruction slope
(null RADV, ACO), the exactness verdict inside its group, and a reliability
flag where the ring folded.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("analysis")
    ap.add_argument("--radv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    forms = json.loads((Path(a.gen) / "forms.json").read_text())["forms"]
    an = json.loads(Path(a.analysis).read_text())
    radv = {}
    if a.radv:
        for r in json.loads(Path(a.radv).read_text())["rows"]:
            radv[r["file"].rsplit(".dxil", 1)[0]] = r["stats"]

    def amd(n, t="ring"):
        lo, hi = radv.get(f"{n}.{t}16"), radv.get(f"{n}.{t}48")
        if not lo or not hi:
            return None
        return round((hi["Instructions"] - lo["Instructions"]) / 32, 2)

    out = {
        "meta": {
            "nvidia_d3d12_device": an["device_d3d12"],
            "nvidia_vulkan_device": an["device_vulkan"],
            "amd_reference": "null-hardware RADV NAVI31 (Mesa 25.2.8, ACO), compile-only",
            "method": "synthetic microkernels (tools/costprobe, scratchyone/larp gtasix/HOME-3011/cost-model); "
                      "per-application slope between 16- and 48-application kernels",
            "fields": {
                "sass": "NVIDIA SASS-equivalent instructions per application = Vulkan 'Binary Size' slope / 16 "
                        "(Blackwell instructions are 16 bytes; plain FMUL measures exactly 16). One-operand forms: "
                        "minus 1 for the ring's mixing xor.",
                "sass_fresh": "same with fresh operands per application (no compare/operand sharing); "
                              "includes ~3-4.5 instrs of load/xor overhead per application, compare forms within a column only",
                "d3d12_blob_B": "D3D12 GetCachedBlob size slope, bytes; the blob is compressed (FMUL = 13 B), "
                                "so use it only relative to at_fmul and to cross-check the Vulkan front-end",
                "rel_time": "ring throughput time per application / plain FMUL ring (D3D12, 286,720 threads, "
                            "median of 7). One-operand forms include the mixing xor.",
                "regs": "Vulkan 'Register Count' of the 48-application ring",
                "dxil": "DXIL instructions per application (o3 = after dxc -O3; od = as written)",
                "amd": "RDNA3 ACO instructions per application (ring)",
                "exact": "bit-identical to the group's reference on 12,288 special/random inputs on the NVIDIA D3D12 "
                         "path ('=' or mismatch count)",
            },
            "driver_facts": {},
        },
        "ops": {},
        "patterns": {},
    }
    groups = an["groups"]
    for f, rec in an["forms"].items():
        m = forms[f]
        for v, r in rec["variants"].items():
            n = f"{f}.{v}"
            vk = r.get("vk_bytes_per_app_ring")
            sass = None if vk is None else vk / 16 - (1 if m["arity"] == 1 else 0)
            vkf = r.get("vk_bytes_per_app_fresh")
            e = {
                "sass": None if sass is None else round(sass, 2),
                "sass_fresh": None if vkf is None else round(vkf / 16, 2),
                "d3d12_blob_B": r.get("d3d12_bytes_per_app_ring"),
                "rel_time": r.get("rel_fmul"),
                "regs": r.get("regs_vk_ring48"),
                "dxil": r.get("dxil_per_app_ring"),
                "amd": amd(n),
                "body": m["body"],
                "note": m["note"],
            }
            g = m["group"]
            if g and g in groups:
                ge = groups[g]["forms"].get(n, {})
                if "mismatch" in ge:
                    e["exact"] = "=" if ge["mismatch"] == 0 else ge["mismatch"]
                    if ge["mismatch"] and ge.get("examples"):
                        e["exact_example"] = ge["examples"][0]
            flags = []
            if sass is not None and sass < 0.5 and f not in ("at_id",):
                flags.append("ring folded (associative/idempotent chain): use sass_fresh or treat as <=1")
            if m["arity"] == 1:
                flags.append("one-operand: rel_time includes the mixing xor; sass_fresh unreliable")
            if flags:
                e["reliability"] = flags
            if m["control"]:
                e["control"] = True
            bucket = out["ops"] if "atom" in m["tags"] or not g else out["patterns"].setdefault(g, {})
            bucket[n if v == "od" or "atom" not in m["tags"] else f] = e
    lm = groups.get("legacy_mul", {})
    out["meta"]["driver_facts"] = {
        "fmz": "No exact legacy-multiply encoding compiles to one instruction: all exact forms are 4 "
               "SASS-equivalent (FMUL + 2 compares + select), 3.3x FMUL throughput. The driver never selects an "
               "FMZ multiply for them, so FMZ's sign-of-zero could not be observed.",
        "fp32_denormals_d3d12": "flushed (FTZ) on the D3D12 path with DXIL's default denorm mode: the legacy "
                                "reference matches a flush-to-zero model on all but %s non-NaN inputs (tininess "
                                "detected before rounding) and differs from an IEEE model on %s" % (
                                    lm.get("cpu_model_ftz", {}).get("mismatch_ignoring_nan_payload"),
                                    lm.get("cpu_model_ieee", {}).get("mismatch_ignoring_nan_payload")),
        "nan": "NaN results are canonicalised to 0x7fffffff",
        "legacy_mul_negative_zero": "today's legacy form returns -0 on %s of 12,288 inputs (product underflow)"
                                    % lm.get("reference_negative_zero_outputs"),
        "contraction": "flag-free fmul+fadd is not contracted (2 instrs, matched the unfused result on all %s inputs "
                       "where fused and unfused differ); with fast flags or dx.op.FMad it is one FFMA"
                       % groups.get("contract", {}).get("reference_rounding", {}).get("matches_unfused"),
        "sass_listing": "driver 621.24 exposes no internal representations; D3D12 blobs and Vulkan pipeline-cache "
                        "data are compressed/encrypted (no zlib/zstd/lz4 stream), so nvdisasm cannot read them",
    }
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
