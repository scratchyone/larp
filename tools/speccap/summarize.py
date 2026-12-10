#!/usr/bin/env python3
"""Rebuild a speccap folder's close-time tables from execs.tsv, card.tsv and
blobs.tsv (for a capture whose close never ran: no CLOSED file).

    python summarize.py <folder> [<out folder>]

Writes summary.txt, programs.tsv and variants.tsv (same columns as
speccap.rs writes at its close) into <out folder> (default <folder>).
A cut-off last line of any file is skipped and counted.
"""
import os
import sys
from collections import defaultdict


def lines(path, cut):
    with open(path, "rb") as f:
        data = f.read()
    end_ok = data.endswith(b"\n")
    rows = data.split(b"\n")
    if rows and rows[-1] == b"":
        rows.pop()
    if rows and not end_ok:
        rows.pop()
        cut[os.path.basename(path)] += 1
    for r in rows:
        r = r.decode("utf-8", "replace")
        if not r.startswith("#"):
            yield r


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else src
    os.makedirs(out, exist_ok=True)
    cut = defaultdict(int)
    blob_hashes = set()
    blob_bytes = 0
    for r in lines(os.path.join(src, "blobs.tsv"), cut):
        h, off, n = r.split("\t")
        if int(off) + int(n) <= os.path.getsize(os.path.join(src, "blobs.bin")):
            blob_hashes.add(h)
            blob_bytes += int(n)
        else:
            cut["blobs.bin"] += 1
    keys = ["execs", "views", "unread", "truncated", "bind_submit", "bind_submit_execs", "card", "card_submit",
            "card_bind", "card_lost", "owned", "owned_execs", "in_air"]
    stats = defaultdict(lambda: dict.fromkeys(keys, 0))
    distinct = defaultdict(set)
    variants = defaultdict(int)
    sampled = {}
    frames = set()
    bad = 0
    missing_bytes = 0
    for r in lines(os.path.join(src, "execs.tsv"), cut):
        c = r.split("\t")
        if len(c) != 12:
            bad += 1
            continue
        frame, prog, eid, is_sampled = int(c[0]), c[8], int(c[6]), c[7] == "1"
        frames.add(frame)
        s = stats[prog]
        s["execs"] += 1
        changed = owned_exec = False
        pairs = []
        for v in (c[11].split(";") if c[11] else []):
            f = v.split(",")
            stage, slot, dword, size, n, end, computed, bind, submit, flags = f
            size, n, end = int(size), int(n), int(end)
            want = 4096 if size == 0 else max(size, end)
            unread = bind == "?" or submit == "?"
            differs = submit not in ("=", "?")
            sub = bind if submit == "=" else submit
            owned = "g" in flags or "t" in flags
            s["views"] += 1
            s["unread"] += unread
            s["truncated"] += n < want
            s["bind_submit"] += differs
            s["owned"] += owned
            s["in_air"] += "w" in flags
            changed |= differs
            owned_exec |= owned
            if bind != "?":
                distinct[prog].add(bind)
                missing_bytes += bind not in blob_hashes
            pairs.append((bind, sub))
        s["bind_submit_execs"] += changed
        s["owned_execs"] += owned_exec
        variants[(prog, ",".join(p[0] for p in pairs))] += 1
        if is_sampled:
            sampled[eid] = (prog, pairs)
    card_rows = 0
    for r in lines(os.path.join(src, "card.tsv"), cut):
        c = r.split("\t")
        if len(c) != 5:
            bad += 1
            continue
        eid, view, card, vs_submit, vs_bind = int(c[0]), int(c[1]), c[2], c[3], c[4]
        card_rows += 1
        if eid not in sampled:
            continue
        s = stats[sampled[eid][0]]
        if card == "?":
            s["card_lost"] += 1
        else:
            s["card"] += 1
            s["card_submit"] += vs_submit == "!"
            s["card_bind"] += vs_bind == "!"
    total = dict.fromkeys(keys, 0)
    for s in stats.values():
        for k in keys:
            total[k] += s[k]
    with open(os.path.join(out, "programs.tsv"), "w") as f:
        f.write("# program\texecs\tviews\tdistinct_bind_blobs\tunread\ttruncated\tbind_ne_submit_views\t"
                "bind_ne_submit_execs\tcard_views\tcard_ne_submit\tcard_ne_bind\tcard_lost\tgpu_owned_views\t"
                "gpu_owned_execs\tin_air_views\n")
        for p, s in sorted(stats.items(), key=lambda kv: -kv[1]["execs"]):
            f.write("\t".join([p, str(s["execs"]), str(s["views"]), str(len(distinct[p]))] +
                              [str(s[k]) for k in keys[2:]]) + "\n")
    with open(os.path.join(out, "variants.tsv"), "w") as f:
        f.write("# program\texecs\tbind hashes of its views, in execs.tsv order\n")
        for (p, t), n in sorted(variants.items(), key=lambda kv: -kv[1]):
            f.write(f"{p}\t{n}\t{t}\n")
    progs = len(stats)
    summary = [
        ("frames", len(frames)), ("frame_first", min(frames) if frames else 0),
        ("frame_last", max(frames) if frames else 0), ("executions", total["execs"]), ("programs", progs),
        ("variants", len(variants)), ("views", total["views"]), ("distinct_blobs", len(blob_hashes)),
        ("blob_bytes", blob_bytes), ("unread_views", total["unread"]), ("truncated_views", total["truncated"]),
        ("bind_ne_submit_views", total["bind_submit"]), ("bind_ne_submit_execs", total["bind_submit_execs"]),
        ("programs_with_bind_ne_submit", sum(1 for s in stats.values() if s["bind_submit"])),
        ("sampled_execs", len(sampled)), ("card_rows", card_rows), ("card_sampled_views", total["card"]),
        ("card_ne_submit", total["card_submit"]), ("card_ne_bind", total["card_bind"]),
        ("card_lost", total["card_lost"]),
        ("programs_with_card_ne_submit", sum(1 for s in stats.values() if s["card_submit"])),
        ("gpu_owned_views", total["owned"]), ("gpu_owned_execs", total["owned_execs"]),
        ("in_air_views", total["in_air"]), ("bind_hashes_without_bytes", missing_bytes),
        ("malformed_rows", bad),
    ] + [(f"cut_last_line_{k}", v) for k, v in cut.items()]
    text = "".join(f"{k} {v}\n" for k, v in summary)
    open(os.path.join(out, "summary.txt"), "w").write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
