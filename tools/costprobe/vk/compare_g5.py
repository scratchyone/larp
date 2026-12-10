#!/usr/bin/env python3
"""Gate G5 comparison (HOME-3069): Vulkan exact outputs vs D3D12 exact outputs, word for word.

compare_g5.py VK_OUT D3D12_EXACT_DIR [D3D12_EXACT_DIR2 ...] [--inputs DIR]
For every VK_OUT/exact/NAME.out with a D3D12 twin (NAME.out; for NAME_ftz the twin of NAME)
prints: name, words, diffs, diffs whose inputs hold a denormal, diffs where the output is
a denormal on one side, and the first few differing (inputs, d3d12, vk) triples.
Synthetic data only.
"""
import struct
import sys
from pathlib import Path


def words(p):
    b = p.read_bytes()
    return struct.unpack(f"<{len(b) // 4}I", b)


def is_den(x):
    return (x & 0x7F800000) == 0 and (x & 0x7FFFFF) != 0


def main():
    args = sys.argv[1:]
    inputs = None
    if "--inputs" in args:
        k = args.index("--inputs")
        inputs = Path(args[k + 1])
        del args[k:k + 2]
    vk = Path(args[0]) / "exact"
    refs = [Path(a) for a in args[1:]]
    man = {}
    for line in (Path(args[0]).parent / "vk.tsv").read_text().splitlines() if (Path(args[0]).parent / "vk.tsv").exists() else []:
        f = line.split("\t")
        if f[0] == "exact":
            man[f[1]] = f[3]
    total = 0
    rows = []
    for o in sorted(vk.glob("*.out")):
        name = o.stem
        base = name[:-4] if name.endswith("_ftz") else name
        ref = next((r / f"{base}.out" for r in refs if (r / f"{base}.out").exists()), None)
        if ref is None:
            continue
        a, b = words(ref), words(o)
        n = min(len(a), len(b))
        inp = None
        if inputs and name in man:
            ib = (inputs / Path(man[name]).name).read_bytes()
            inp = [struct.unpack_from("<8I", ib, 32 * t) for t in range(len(ib) // 32)]
        diffs = [t for t in range(n) if a[t] != b[t]]
        den_in = sum(1 for t in diffs if inp and any(is_den(x) for x in inp[t][:3]))
        den_out = sum(1 for t in diffs if is_den(a[t]) or is_den(b[t]))
        ex = "; ".join(
            f"in={'/'.join(f'{x:08x}' for x in inp[t][:3]) if inp else '?'} d3d12={a[t]:08x} vk={b[t]:08x}" for t in diffs[:3])
        rows.append((name, n, len(diffs), den_in, den_out, ex))
        total += 1
    print("name\twords\tdiffs\tdiffs_denorm_input\tdiffs_denorm_output\texamples")
    for r in rows:
        print("\t".join(str(x) for x in r))
    same = sum(1 for r in rows if r[2] == 0)
    print(f"# {total} kernels compared, {same} identical, {total - same} differ", file=sys.stderr)


if __name__ == "__main__":
    main()
