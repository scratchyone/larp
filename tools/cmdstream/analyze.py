#!/usr/bin/env python3
"""Offline analysis of a LARP_CMDSTREAM capture (crates/larp-gpu/src/cmdstream.rs).

How much of the title's command stream recurs from frame to frame, which
parameters vary inside recurring segments, how many title calls are
redundant, and how long segments and pipeline runs are: the numbers a
record-time segment cache (translate once, replay with patched parameters)
lives or dies by.

    analyze.py <cmdstream.bin> [--csv <dir>]

Prints a summary; with --csv also writes per-frame and distribution tables
(numbers only, no addresses or words, safe to share).

Definitions
- A *segment* is a run of a list's calls between cuts: a barrier, copy,
  clear, query, wait or write (Break ops), a change of render targets or
  descriptor heaps, and the list's start and end. Only cuts end a segment, so
  a segment is what one cached replay (bundle or indirect program) could
  cover: none of the things D3D12 forbids in a bundle happen inside it.
- A segment's *shape* is its calls with their kinds and slots (pipeline id,
  root slot and offset and word count, draw kind) but without values; its
  *value key* adds every argument.
- A segment *recurs* when a segment of the same shape occurs in the
  previous frame (as a multiset: each previous segment matches once).
  *Exact* recurrence also needs the same value key (what a bundle could
  replay unchanged).
"""

import argparse
import collections
import hashlib
import os
import sys

MAGIC = b"LARPCS01"

OPS = {
    1: "pipeline", 2: "constants", 3: "view", 4: "table", 5: "heaps", 6: "vertex_buffers",
    7: "index_buffer", 8: "targets", 9: "viewports", 10: "scissors", 11: "topology", 12: "fixed",
    13: "draw", 14: "draw_indexed", 15: "dispatch", 16: "dispatch_mesh", 17: "execute_indirect", 18: "break", 19: "pipeline_info",
}
WORK = {13, 14, 15, 16, 17}
CUTS = {18, 8, 5}


def leb(buf, i):
    v = shift = 0
    while True:
        b = buf[i]
        i += 1
        v |= (b & 0x7F) << shift
        if b < 0x80:
            return v, i
        shift += 7


def take(buf, i, n):
    a = []
    for _ in range(n):
        v, i = leb(buf, i)
        a.append(v)
    return a, i


FIXED_ARGS = {1: 1, 3: 4, 4: 3, 11: 1, 13: 4, 14: 5, 15: 3, 16: 1, 17: 5, 18: 1, 19: 2}


def decode_ops(buf):
    """(op, args) tuples of one list's recording."""
    out = []
    i = 0
    n = len(buf)
    while i < n:
        op = buf[i]
        i += 1
        if op in FIXED_ARGS:
            a, i = take(buf, i, FIXED_ARGS[op])
        elif op == 2:  # constants: compute slot offset n words...
            a, i = take(buf, i, 4)
            w, i = take(buf, i, a[3])
            a += w
        elif op == 5:  # heaps: n ids...
            a, i = take(buf, i, 1)
            w, i = take(buf, i, a[0])
            a += w
        elif op == 6:  # vertex buffers: start count n (addr size stride)*
            a, i = take(buf, i, 3)
            w, i = take(buf, i, a[2] * 3)
            a += w
        elif op == 7:  # index buffer: 0 | 1 addr size format
            a, i = take(buf, i, 1)
            if a[0]:
                w, i = take(buf, i, 3)
                a += w
        elif op == 8:  # targets: n depth handles...
            a, i = take(buf, i, 2)
            w, i = take(buf, i, a[0])
            a += w
        elif op in (9, 10):  # viewports / scissors: n words...
            a, i = take(buf, i, 1)
            w, i = take(buf, i, a[0])
            a += w
        elif op == 12:  # fixed: kind n words...
            a, i = take(buf, i, 2)
            w, i = take(buf, i, a[1])
            a += w
        else:
            raise ValueError(f"unknown op {op} at {i - 1}")
        out.append((op, tuple(a)))
    return out


def read_capture(path):
    data = open(path, "rb").read()
    if data[:8] != MAGIC:
        raise SystemExit(f"{path}: not a cmdstream capture")
    i = 8
    lists = []
    while i < len(data):
        (frame, lst, thread, n), i = take(data, i, 4)
        ops = decode_ops(data[i : i + n])
        info = {a[0]: a[1] for op, a in ops if op == 19}
        lists.append({"frame": frame, "list": lst, "thread": thread, "ops": [o for o in ops if o[0] != 19], "info": info})
        i += n
    return lists


def shape_token(op, a):
    """An op without its values: what the cache keys a segment's shape on."""
    if op == 2:
        return (op, a[0], a[1], a[2], a[3])
    if op in (3, 4):
        return (op, a[0], a[1])
    if op == 6:
        return (op, a[0], a[1], a[2])
    if op in (1, 7, 9, 10, 11, 12):
        return (op, a[0])
    if op == 17:
        return (op, a[0], a[1])
    return (op,)


def param_fields(op, a):
    """(class, values) pairs of an op's parameters."""
    if op == 2:
        return [("root constants", a[4:])]
    if op == 3:
        return [("root view address", (a[2],)), ("root view size", (a[3],))]
    if op == 4:
        return [("descriptor table", (a[2],))]
    if op == 6:
        return [("vertex buffers", a[3:])]
    if op == 7:
        return [("index buffer", a[1:])]
    if op in (9, 10):
        return [("viewports/scissors", a[1:])]
    if op == 12:
        return [("fixed state", a[2:])]
    if op in (13, 14, 15, 16):
        return [("draw/dispatch args", a)]
    if op == 17:
        return [("indirect args", a[2:])]
    return []


def segments(lst):
    """A list cut into segments: lists of (op, args)."""
    segs = []
    cur = []
    for op, a in lst["ops"]:
        if op in CUTS:
            if cur:
                segs.append(cur)
            cur = [] if op == 18 else [(op, a)]
            continue
        cur.append((op, a))
    if cur:
        segs.append(cur)
    return segs


def h(obj):
    return hashlib.blake2b(repr(obj).encode(), digest_size=12).digest()


def work_count(seg):
    return sum(1 for op, _ in seg if op in WORK)


def redundant_calls(lst):
    """Title calls that set what is already set (per list, from its start)."""
    red = collections.Counter()
    tot = collections.Counter()
    pipeline = None
    consts = {}
    views = {}
    tables = {}
    for op, a in lst["ops"]:
        name = OPS[op]
        tot[name] += 1
        if op == 1:
            red[name] += a[0] == pipeline
            pipeline = a[0]
        elif op == 2:
            words = consts.setdefault((a[0], a[1]), {})
            red[name] += all(words.get(a[2] + k) == w for k, w in enumerate(a[4:]))
            for k, w in enumerate(a[4:]):
                words[a[2] + k] = w
        elif op == 3:
            red[name] += views.get((a[0], a[1])) == a[2:]
            views[(a[0], a[1])] = a[2:]
        elif op == 4:
            red[name] += tables.get((a[0], a[1])) == a[2]
            tables[(a[0], a[1])] = a[2]
    return red, tot


def runs(lst):
    """Lengths of runs of work under one pipeline bind, and how many work
    items could join an ExecuteIndirect with the previous one (no pipeline
    bind between, only root constants, root views and vertex/index buffers
    changed since: what a command signature can carry)."""
    lengths = []
    ei_ok = work = cur = 0
    since = set()
    for op, a in lst["ops"]:
        if op == 1:
            if cur:
                lengths.append(cur)
            cur = 0
            since = {"pipeline"}
        elif op in WORK:
            work += 1
            if cur and op != 17 and not (since - {"constants", "view", "vertex_buffers", "index_buffer"}):
                ei_ok += 1
            cur += 1
            since = set()
        else:
            since.add(OPS[op])
    if cur:
        lengths.append(cur)
    return lengths, ei_ok, work


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--csv", help="directory for CSV tables (numbers only)")
    args = ap.parse_args()
    lists = read_capture(args.capture)
    frames = sorted({l["frame"] for l in lists})
    by_frame = collections.defaultdict(list)
    for l in lists:
        by_frame[l["frame"]].append(l)
    nf = len(frames)

    print(f"capture: {len(lists)} lists over {nf} frames ({frames[0]}..{frames[-1]})")
    op_counts = collections.Counter(OPS[op] for l in lists for op, _ in l["ops"])
    total_ops = sum(op_counts.values())
    work_total = sum(op_counts[OPS[o]] for o in WORK)
    print(f"title calls: {total_ops / nf:.0f}/frame, work (draws, dispatches, indirect): {work_total / nf:.0f}/frame, {total_ops / max(work_total, 1):.2f} calls per work item")
    for name, n in op_counts.most_common():
        print(f"  {name:<18} {n / nf:9.0f}/frame  {n / max(work_total, 1):6.3f}/work")

    frame_segs = {}
    seg_work = collections.Counter()
    for f in frames:
        segs = []
        for l in by_frame[f]:
            for s in segments(l):
                w = work_count(s)
                segs.append((h(tuple(shape_token(op, a) for op, a in s)), h(tuple(s)), w, s))
                seg_work[w] += w
        frame_segs[f] = segs

    rec_rows = []
    param_changed = collections.Counter()
    param_total = collections.Counter()
    base_shift = collections.Counter()
    for prev, f in zip(frames, frames[1:]):
        shapes = collections.Counter(s[0] for s in frame_segs[prev])
        values = collections.Counter(s[1] for s in frame_segs[prev])
        prev_by_shape = collections.defaultdict(collections.deque)
        for s in frame_segs[prev]:
            prev_by_shape[s[0]].append(s)
        work = shaped = exact = 0
        for shape, value, w, seg in frame_segs[f]:
            work += w
            if shapes[shape] > 0:
                shapes[shape] -= 1
                shaped += w
                other = prev_by_shape[shape].popleft()
                deltas = set()
                for (op, a), (op2, b) in zip(seg, other[3]):
                    for (cls, va), (_, vb) in zip(param_fields(op, a), param_fields(op2, b)):
                        param_total[cls] += 1
                        if va != vb:
                            param_changed[cls] += 1
                            if cls == "root view address":
                                deltas.add(va[0] - vb[0])
                key = "no root view moved" if not deltas else ("all moved by one offset" if len(deltas) == 1 else "moved by several offsets")
                base_shift[key] += w
            if values[value] > 0:
                values[value] -= 1
                exact += w
        rec_rows.append((f, work, shaped, exact))

    print("\nrecurrence vs the previous frame (work items in recurring segments):")
    for f, work, shaped, exact in rec_rows:
        print(f"  frame {f}: {work} work, same shape {shaped / max(work, 1):.1%}, bit-identical {exact / max(work, 1):.1%}")
    if rec_rows:
        w = sum(r[1] for r in rec_rows)
        print(f"  all: same shape {sum(r[2] for r in rec_rows) / max(w, 1):.1%}, bit-identical {sum(r[3] for r in rec_rows) / max(w, 1):.1%}")

    # A ring of per-frame buffers repeats addresses every few frames: exact
    # recurrence against 2 and 3 frames back too (what bundles kept per
    # frame-in-flight slot could replay).
    for lag in (2, 3):
        if len(frames) <= lag:
            continue
        work = exact = 0
        for i in range(lag, len(frames)):
            values = collections.Counter(s[1] for s in frame_segs[frames[i - lag]])
            for _, value, w, _ in frame_segs[frames[i]]:
                work += w
                if values[value] > 0:
                    values[value] -= 1
                    exact += w
        print(f"  bit-identical to {lag} frames back: {exact / max(work, 1):.1%}")

    print("\nparameters that vary inside same-shape segments (changed / compared):")
    for cls in sorted(param_total, key=lambda c: -param_total[c]):
        print(f"  {cls:<22} {param_changed[cls] / param_total[cls]:6.1%} of {param_total[cls]}")
    if base_shift:
        tot = sum(base_shift.values())
        print("  root view addresses per recurring segment (work-weighted): " + ", ".join(f"{k} {v / tot:.1%}" for k, v in base_shift.items()))

    red = collections.Counter()
    tot = collections.Counter()
    lengths = []
    ei_ok = work = 0
    for l in lists:
        r, t = redundant_calls(l)
        red.update(r)
        tot.update(t)
        ls, e, wk = runs(l)
        lengths += ls
        ei_ok += e
        work += wk
    print("\nredundant title calls (set what the list already has):")
    for name in ("pipeline", "constants", "view", "table"):
        if tot[name]:
            print(f"  {name:<10} {red[name] / tot[name]:6.1%} of {tot[name]}")

    hist = collections.Counter(lengths)
    share = lambda pred: sum(n * c for n, c in hist.items() if pred(n)) / max(work, 1)
    print(f"\npipeline runs: {len(lengths)}, mean {sum(lengths) / max(len(lengths), 1):.2f} work items; work in runs of 1: {share(lambda n: n == 1):.1%}, 2-7: {share(lambda n: 2 <= n <= 7):.1%}, 8+: {share(lambda n: n >= 8):.1%}")
    print(f"work that could join the previous item's ExecuteIndirect (same pipeline bind, only constants/views/VB/IB changed): {ei_ok / max(work, 1):.1%}")
    allw = max(sum(seg_work.values()), 1)
    print("segment sizes (share of work in segments of N work items): " + ", ".join(
        f"{lo}-{hi}: {sum(v for k, v in seg_work.items() if lo <= k <= hi) / allw:.1%}"
        for lo, hi in ((1, 1), (2, 7), (8, 31), (32, 127), (128, 1 << 30))
    ))

    # Draws whose pipeline's bind compiles (LARP_OPT_CMD_JIT), by what
    # keeps the others out (crates/larp-gpu draw::impure bits).
    bits = {1: "table lists", 2: "title memory", 4: "structures", 8: "sampler tables", 16: "root CBVs", 32: "root SRVs",
            64: "root UAVs", 128: "host user words", 256: "structure walks", 512: "rectangles", 1024: "mesh", 2048: "compute", 4096: "quad"}
    pure = described = 0
    why = collections.Counter()
    for l in lists:
        info = l["info"]
        pipe = None
        for op, a in l["ops"]:
            if op == 1:
                pipe = a[0]
            elif op in (13, 14) and pipe in info:
                described += 1
                if info[pipe] == 0:
                    pure += 1
                for b, name in bits.items():
                    if info[pipe] & b:
                        why[name] += 1
    if described:
        print(f"\ndraws whose pipeline was described: {described}; compiled bind possible: {pure / described:.1%}")
        for name, n in why.most_common():
            print(f"  blocked by {name:<16} {n / described:6.1%}")

    if args.csv:
        os.makedirs(args.csv, exist_ok=True)

        def table(name, head, rows):
            with open(os.path.join(args.csv, name), "w") as fh:
                fh.write(head + "\n")
                for r in rows:
                    fh.write(",".join(map(str, r)) + "\n")

        table("recurrence.csv", "frame,work,same_shape,bit_identical", rec_rows)
        table("params.csv", "class,compared,changed", [(c, param_total[c], param_changed[c]) for c in param_total])
        table("runs.csv", "run_length,runs", sorted(hist.items()))
        table("segments.csv", "work_items,work_in_such_segments", sorted(seg_work.items()))
        table("calls.csv", "call,per_frame,redundant", [(n, f"{c / nf:.1f}", red.get(n, 0)) for n, c in op_counts.most_common()])


if __name__ == "__main__":
    sys.exit(main())
