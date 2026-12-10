#!/usr/bin/env python3
"""Read a speccap folder (LARP_SPECCAP, crates/larp-gpu/src/speccap.rs).

    python speccap.py <folder>              # summary and the top programs
    python speccap.py <folder> --check      # every hash in execs.tsv/card.tsv has its bytes

As a module: load(folder) gives execs (dicts) and blob(hash) -> bytes.
"""
import mmap
import os
import sys
from collections import Counter


def blobs(folder):
    index = {}
    with open(os.path.join(folder, "blobs.tsv")) as f:
        for line in f:
            if line.startswith("#"):
                continue
            h, off, n = line.rstrip("\n").split("\t")
            index[h] = (int(off), int(n))
    data = open(os.path.join(folder, "blobs.bin"), "rb")
    m = mmap.mmap(data.fileno(), 0, access=mmap.ACCESS_READ) if os.path.getsize(data.name) else b""

    def get(h):
        off, n = index[h]
        return bytes(m[off:off + n])

    return index, get


def execs(folder):
    with open(os.path.join(folder, "execs.tsv")) as f:
        for line in f:
            if line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            views = []
            if len(c) > 11 and c[11]:
                for v in c[11].split(";"):
                    stage, slot, dword, size, n, end, computed, bind, submit, flags = v.split(",")
                    views.append(dict(stage=stage, slot=int(slot), dword=dword, size=int(size), len=int(n),
                                      end=int(end), computed=int(computed), bind=bind,
                                      submit=bind if submit == "=" else submit, flags=flags))
            yield dict(frame=int(c[0]), submit_frame=int(c[1]), submission=int(c[2]), in_submission=int(c[3]),
                       list=int(c[4]), pos=int(c[5]), id=int(c[6]), sampled=c[7] == "1", program=c[8],
                       what=c[9], roots=c[10], views=views)


def main():
    folder = sys.argv[1]
    print(open(os.path.join(folder, "summary.txt")).read() if os.path.exists(os.path.join(folder, "summary.txt"))
          else "(no summary.txt: not closed)")
    index, get = blobs(folder)
    n = Counter()
    missing = 0
    for e in execs(folder):
        n[e["program"]] += 1
        if "--check" in sys.argv:
            for h in [e["roots"]] + [v["bind"] for v in e["views"]] + [v["submit"] for v in e["views"]]:
                if h != "?" and h not in index:
                    missing += 1
    print("programs", len(n), "executions", sum(n.values()))
    for p, k in n.most_common(15):
        print(k, p)
    if "--check" in sys.argv:
        print("hashes without bytes:", missing)


if __name__ == "__main__":
    main()
