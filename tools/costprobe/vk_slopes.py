#!/usr/bin/env python3
"""Per-form slopes from a blackwell-probe `measure --json` run over gen.py's kernels
(any Vulkan driver: NVIDIA's "Binary Size"/"Register Count", RADV's
"Instructions"/"Code size"/"VGPRs").

  vk_slopes.py GEN_DIR MEASURE.json [--stat NAME ...] > slopes.tsv
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("measure")
    ap.add_argument("--stat", action="append")
    a = ap.parse_args()
    forms = json.loads((Path(a.gen) / "forms.json").read_text())["forms"]
    rows = {r["file"].rsplit(".dxil", 1)[0]: r for r in json.loads(Path(a.measure).read_text())["rows"]}
    any_row = next(iter(rows.values()))["stats"]
    stats = a.stat or [s for s in ("Instructions", "Code size", "Binary Size") if s in any_row]
    regs = "VGPRs" if "VGPRs" in any_row else "Register Count"
    hdr = ["form", "var", "group", "arity"]
    for s in stats:
        hdr += [f"{s} ring/app", f"{s} fresh/app"]
    hdr += [f"{regs} ring48", f"{regs} fresh48"]
    print("\t".join(hdr))
    for f, m in forms.items():
        for v in (["o3"] if "atom" in m["tags"] else ["o3", "od"]):
            n = f"{f}.{v}"
            out = [f, v, m["group"] or "", str(m["arity"])]
            for s in stats:
                for t in ("ring", "fresh"):
                    lo, hi = rows.get(f"{n}.{t}16"), rows.get(f"{n}.{t}48")
                    ok = lo and hi and s in lo["stats"] and s in hi["stats"]
                    out.append(f"{(hi['stats'][s] - lo['stats'][s]) / 32:.3f}" if ok else "")
            for t in ("ring48", "fresh48"):
                r = rows.get(f"{n}.{t}")
                out.append(str(r["stats"].get(regs, "")) if r else "")
            print("\t".join(out))


if __name__ == "__main__":
    main()
