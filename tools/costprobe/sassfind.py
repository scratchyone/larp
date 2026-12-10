#!/usr/bin/env python3
"""Look for raw SM_120 machine code inside driver blobs (D3D12 GetCachedBlob,
Vulkan pipeline-cache data) and disassemble it with nvdisasm.

  sassfind.py BLOB [--nvdisasm PATH] [--arch SM120] [--align 16] [--out listing.txt]

For every aligned offset, it decodes a short window and counts how many
instructions decode before the first error. The longest clean run is taken
as the code and disassembled in full. Prints the run as offset/length/
instruction count, or "none" (blob compressed, encrypted or not SASS).
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

INSN = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.+?);", re.M)


def decode(nv, arch, data):
    with tempfile.NamedTemporaryFile(suffix=".bin") as t:
        t.write(data)
        t.flush()
        p = subprocess.run([nv, "-b", arch, "-hex", t.name], capture_output=True, text=True)
    insns = INSN.findall(p.stdout)
    bad = "error" in p.stderr.lower() or "illegal" in p.stdout.lower()
    return insns, bad, p.stdout, p.stderr


def clean_run(nv, arch, data, window):
    """Instructions that decode cleanly from the window's start (0 if the first fails)."""
    insns, bad, out, err = decode(nv, arch, data[:window])
    if not bad:
        return len(insns)
    m = re.search(r"at address 0x([0-9a-f]+)", err)
    if not m:
        return 0
    return int(m.group(1), 16) // 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("blob")
    ap.add_argument("--nvdisasm", default="/usr/local/cuda-13.5/bin/nvdisasm")
    ap.add_argument("--arch", default="SM120")
    ap.add_argument("--align", type=int, default=16)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--out")
    a = ap.parse_args()
    data = Path(a.blob).read_bytes()
    best = (0, 0)
    off = 0
    while off + 32 <= len(data):
        n = clean_run(a.nvdisasm, a.arch, data[off:], a.window)
        if n >= 4:
            # extend: decode from here to the end and count the clean prefix
            full = clean_run(a.nvdisasm, a.arch, data[off:], len(data) - off)
            if full > best[1]:
                best = (off, full)
            off += max(full, 1) * 16
            continue
        off += a.align
    if best[1] < 4:
        print(f"{a.blob}: none ({len(data)} bytes)")
        return 1
    off, n = best
    insns, _, out, _ = decode(a.nvdisasm, a.arch, data[off: off + n * 16])
    print(f"{a.blob}: code at 0x{off:x}, {n} instructions ({len(data)} bytes)")
    if a.out:
        Path(a.out).write_text(out)
    ops = {}
    for _, text in insns:
        op = re.sub(r"^@!?U?P\w+\s+", "", text).split()[0]
        ops[op] = ops.get(op, 0) + 1
    print(" ".join(f"{k}:{v}" for k, v in sorted(ops.items(), key=lambda x: -x[1])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
