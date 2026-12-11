#!/usr/bin/env python3
"""Verdict of a replay A/B (HOME-3144, SCR-1658): card time per frame and
per pass for two arms against the same-arm noise floor, and whether the
arms' outputs (oracle.tsv, present.tsv) equal each other and the capture's
golden.

Plain python3, no dependencies: runs on windy or a boat.

  abverdict.py <ab-out-dir> [--golden <capture>/golden] [--alpha 0.05]
               [--min-ms 0.01] [--top 40] [--md summary.md] [--json summary.json]
  abverdict.py --a <run> <run> ... --b <run> <run> ... [same options]

<ab-out-dir> is what tools/replay/ab.ps1 writes: ab-runs.json (the runs, in
the order they ran) and ab-diffs.json (`larp replay-diff` results). With
--a/--b, each run is a `larp replay --out` folder.

Every (run folder, timing.csv `repeat`) pair is one sample. For each frame
and (queue, pass), a sample's value is the sum of its stretches' ms. Per
key and arm: the median over samples; the noise floor is the larger of the
two arms' own spreads (max - min over that arm's samples: the biggest
difference two plays of the same build showed). A delta is significant
when |median B - median A| exceeds the noise floor and min-ms, and a
Mann-Whitney U test separates the samples (two-sided p <= alpha).

The headline table is per pass over the whole window: a sample's value is
its mean over the frames it timed. Per-frame tables follow (frame totals
by queue, and the largest per-frame per-pass changes); the JSON holds
every key.

A trivial picture never counts as equal (HOME-3048's rule, the constants of
larp_gpu::replay::png): a frame's picture (present/<frame>.png) that is at
least ZERO_SHARE black (r=g=b=0) or has a mean Rec.709 luminance under
DARK_MEAN (0..255) on either side of a compare makes that compare TRIVIAL,
not equal; the summary line counts those frames.

Exit status: 0 the verdict was written, 1 bad input.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import statistics
import struct
import sys
import zlib

HEADER = ["frame", "repeat", "queue", "list", "pass", "name", "calls", "begin_us", "end_us", "ms"]
PRESENT_KIND = 0xFFFF
NONE_PASS = "(none)"
ZERO_SHARE = 0.99
DARK_MEAN = 2.0
ALL_PASSES = "(all)"


# ---------------------------------------------------------------------------
# Reading


def read_timing(path):
    """timing.csv rows as dicts; [] when the file is missing."""
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        text = f.read()
    reader = csv.reader(io.StringIO(text))
    rows = []
    header = None
    for line, rec in enumerate(reader, 1):
        if not rec or (len(rec) == 1 and not rec[0].strip()):
            continue
        if header is None:
            header = rec
            if header != HEADER:
                raise ValueError("%s: the first line is not the timing header" % path)
            continue
        if len(rec) != len(HEADER):
            raise ValueError("%s line %d: %d fields, not %d" % (path, line, len(rec), len(HEADER)))
        begin, end = float(rec[7]), float(rec[8])
        rows.append({
            "frame": int(rec[0]),
            "repeat": int(rec[1]),
            "queue": rec[2],
            "list": rec[3],
            "pass": rec[4],
            "name": rec[5],
            "calls": int(rec[6]),
            "begin_us": begin,
            "end_us": end,
            "ms": (end - begin) / 1000.0,
        })
    return rows


def read_tsv(path):
    """A tab-separated file with a header line, as dicts; [] when missing."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\r\n") for l in f]
    lines = [l for l in lines if l.strip()]
    if not lines:
        return []
    head = lines[0].split("\t")
    out = []
    for l in lines[1:]:
        cells = l.split("\t")
        cells += [""] * (len(head) - len(cells))
        out.append(dict(zip(head, cells)))
    return out


def oracle_digests(root):
    """Per frame: one digest of every card-state hash (bytes only, frame's
    end), and the present's hash; from <root>/oracle.tsv."""
    state, present = {}, {}
    per_frame = {}
    for e in read_tsv(os.path.join(root, "oracle.tsv")):
        frame = int(e["frame"])
        kind = int(e["kind"])
        if kind == PRESENT_KIND:
            present[frame] = e["hash"]
            continue
        if e.get("checkpoint", ""):
            continue
        per_frame.setdefault(frame, []).append((kind, e["address"].lower(), e["sub"], e["variant"].lower(), e["hash"]))
    for frame, keys in per_frame.items():
        h = hashlib.blake2b(digest_size=16)
        for k in sorted(keys):
            h.update(("%s\n" % "\t".join(str(x) for x in k)).encode())
        state[frame] = (h.hexdigest(), len(keys))
    return state, present


def png_rgb(path):
    """(width, height, channels, pixel bytes) of an 8-bit RGB/RGBA PNG, as
    larp writes them; Pillow when present, else a plain decoder."""
    try:
        from PIL import Image

        im = Image.open(path).convert("RGB")
        return im.width, im.height, 3, im.tobytes()
    except ImportError:
        pass
    with open(path, "rb") as fh:
        b = fh.read()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("%s: not a PNG" % path)
    at, idat, head = 8, bytearray(), None
    while at < len(b):
        n = struct.unpack_from(">I", b, at)[0]
        kind, data = b[at + 4:at + 8], b[at + 8:at + 8 + n]
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", data)
        elif kind == b"IDAT":
            idat += data
        at += 12 + n
    w, h, depth, ctype, _, _, interlace = head
    if depth != 8 or ctype not in (2, 6) or interlace:
        raise ValueError("%s: only 8-bit RGB/RGBA, not interlaced" % path)
    ch = 3 if ctype == 2 else 4
    stride = w * ch
    raw = zlib.decompress(bytes(idat))
    out = bytearray(stride * h)
    prev = bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if f == 1:
            for x in range(ch, stride):
                line[x] = (line[x] + line[x - ch]) & 0xFF
        elif f == 2:
            line = bytearray((u + p) & 0xFF for u, p in zip(line, prev))
        elif f == 3:
            for x in range(stride):
                a = line[x - ch] if x >= ch else 0
                line[x] = (line[x] + ((a + prev[x]) >> 1)) & 0xFF
        elif f == 4:
            for x in range(stride):
                a = line[x - ch] if x >= ch else 0
                c = prev[x - ch] if x >= ch else 0
                up = prev[x]
                pa, pb, pc = abs(up - c), abs(a - c), abs(a + up - 2 * c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else (up if pb <= pc else c))) & 0xFF
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return w, h, ch, bytes(out)


def trivial(path):
    """Why the picture at `path` is trivial (larp_gpu::replay::png::Image::
    trivial), or None; None too when there is no such file."""
    if not os.path.isfile(path):
        return None
    w, h, ch, px = png_rgb(path)
    n = w * h
    if n == 0:
        return "no pixels"
    zero, luma = 0, 0.0
    r, g, b = px[0::ch], px[1::ch], px[2::ch]
    for x, y, z in zip(r, g, b):
        if not (x or y or z):
            zero += 1
        luma += 0.2126 * x + 0.7152 * y + 0.0722 * z
    share, mean = zero / n, luma / n
    if share >= ZERO_SHARE:
        return "%.2f%% of its pixels black" % (share * 100)
    if mean < DARK_MEAN:
        return "mean luminance %.2f of 255" % mean
    return None


def present_hashes(root):
    """present.tsv: {(frame, repeat): pixels hash}."""
    return {(int(e["frame"]), int(e["repeat"])): e["pixels_blake3"] for e in read_tsv(os.path.join(root, "present.tsv"))}


# ---------------------------------------------------------------------------
# Statistics


_U_COUNTS = {}


def _u_counts(m, n):
    """Number of orderings of m A's and n B's with each U value (no ties)."""
    key = (m, n)
    if key in _U_COUNTS:
        return _U_COUNTS[key]
    if m == 0 or n == 0:
        res = [1]
    else:
        a = _u_counts(m - 1, n)  # largest is a B... shifted by n when it is an A
        b = _u_counts(m, n - 1)
        size = m * n + 1
        res = [0] * size
        for u, c in enumerate(a):
            res[u + n] += c
        for u, c in enumerate(b):
            res[u] += c
    _U_COUNTS[key] = res
    return res


def mann_whitney_p(xs, ys):
    """Two-sided p of a Mann-Whitney U test; exact without ties for small
    samples, else the normal approximation with tie correction. None when
    either side is empty."""
    m, n = len(xs), len(ys)
    if m == 0 or n == 0:
        return None
    allv = sorted([(v, 0) for v in xs] + [(v, 1) for v in ys])
    ranks = [0.0] * len(allv)
    ties = []
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = r
        if j > i:
            ties.append(j - i + 1)
        i = j + 1
    ra = sum(r for r, (_, side) in zip(ranks, allv) if side == 0)
    u = ra - m * (m + 1) / 2.0
    if not ties and m + n <= 40:
        counts = _u_counts(m, n)
        total = float(sum(counts))
        lo = sum(counts[: int(math.floor(min(u, m * n - u))) + 1])
        return min(1.0, 2.0 * lo / total)
    mu = m * n / 2.0
    tie = sum(t ** 3 - t for t in ties)
    var = m * n / 12.0 * ((m + n + 1) - tie / float((m + n) * (m + n - 1)))
    if var <= 0:
        return 1.0
    z = (abs(u - mu) - 0.5) / math.sqrt(var)
    return min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0)))


def min_p(m, n):
    """The smallest two-sided p the exact test can give m and n samples
    (complete separation): 2 / C(m+n, m)."""
    return min(1.0, 2.0 / math.comb(m + n, m))


def spread(xs):
    return (max(xs) - min(xs)) if xs else None


def compare(xs, ys, alpha, min_ms):
    """One key's A/B comparison."""
    out = {
        "n_a": len(xs),
        "n_b": len(ys),
        "a_ms": statistics.median(xs) if xs else None,
        "b_ms": statistics.median(ys) if ys else None,
        "noise_a_ms": spread(xs),
        "noise_b_ms": spread(ys),
    }
    if not xs or not ys:
        out.update(delta_ms=None, pct=None, noise_ms=None, p=None,
                   call="only in A" if xs else "only in B")
        return out
    d = out["b_ms"] - out["a_ms"]
    noise = max(out["noise_a_ms"], out["noise_b_ms"])
    p = mann_whitney_p(xs, ys)
    out.update(delta_ms=d, pct=(d * 100.0 / out["a_ms"]) if out["a_ms"] else None, noise_ms=noise, p=p)
    if len(xs) < 2 or len(ys) < 2 or min_p(len(xs), len(ys)) > alpha:
        out["call"] = "too few repeats"
    elif abs(d) > noise and abs(d) > min_ms and p is not None and p <= alpha:
        out["call"] = "faster" if d < 0 else "SLOWER"
    else:
        out["call"] = "not significant"
    return out


# ---------------------------------------------------------------------------
# The verdict


def samples_of(runs):
    """{sample: rows} where a sample is (run index, repeat)."""
    out = {}
    for i, run in enumerate(runs):
        for r in read_timing(os.path.join(run["dir"], "timing.csv")):
            out.setdefault((i, r["repeat"]), []).append(r)
    return out


def per_frame_values(rows):
    """{(frame, queue, pass): ms} and {(frame, queue): ms} (queue total),
    {frame: span ms} (first begin to last end over both queues), and per
    frame the work's shape (queue, list, pass, name in order)."""
    by_pass, by_queue, bounds, shape = {}, {}, {}, {}
    for r in rows:
        p = r["pass"] or NONE_PASS
        k = (r["frame"], r["queue"], p)
        by_pass[k] = by_pass.get(k, 0.0) + r["ms"]
        q = (r["frame"], r["queue"])
        by_queue[q] = by_queue.get(q, 0.0) + r["ms"]
        b = bounds.get(r["frame"])
        bounds[r["frame"]] = (min(b[0], r["begin_us"]), max(b[1], r["end_us"])) if b else (r["begin_us"], r["end_us"])
        shape.setdefault(r["frame"], []).append((r["queue"], r["list"], r["pass"], r["name"]))
    span = {f: (e - s) / 1000.0 for f, (s, e) in bounds.items()}
    shape = {f: hashlib.blake2b(repr(sorted(v)).encode(), digest_size=8).hexdigest() for f, v in shape.items()}
    return by_pass, by_queue, span, shape


def arm_values(samples):
    """Per arm sample: its per-frame tables, and its window means per pass."""
    out = []
    for key, rows in sorted(samples.items()):
        by_pass, by_queue, span, shape = per_frame_values(rows)
        frames = sorted(span)
        window = {}
        for (f, q, p), v in by_pass.items():
            window[(q, p)] = window.get((q, p), 0.0) + v
        for (f, q), v in by_queue.items():
            window[(q, ALL_PASSES)] = window.get((q, ALL_PASSES), 0.0) + v
        window[("frame", "span")] = sum(span.values())
        nf = float(len(frames)) or 1.0
        window = {k: v / nf for k, v in window.items()}
        out.append({"sample": key, "frames": frames, "by_pass": by_pass, "by_queue": by_queue,
                    "span": span, "shape": shape, "window": window})
    return out


def collect(values, table):
    """{key: [value per sample that has it]} of one table name."""
    out = {}
    for v in values:
        for k, x in v[table].items():
            out.setdefault(k, []).append(x)
    return out


def equality(runs_a, runs_b, golden):
    """Present and oracle hashes: within each arm, A vs B, and each vs the
    golden, per frame."""
    sides = {"A": runs_a, "B": runs_b}
    pres, state, opres = {}, {}, {}
    for arm, runs in sides.items():
        pres[arm], state[arm], opres[arm] = [], [], []
        for run in runs:
            ph = present_hashes(run["dir"])
            st, op = oracle_digests(run["dir"])
            pres[arm].append(ph)
            state[arm].append(st)
            opres[arm].append(op)
    g_state, g_present = ({}, {})
    if golden:
        g_state, g_present = oracle_digests(golden)

    def first_of(arm):
        """Each frame's picture hash from present.tsv's repeat 0 of the arm's
        first run, else the oracle's present line."""
        if not pres[arm]:
            return {}
        out = {f: h for (f, r), h in pres[arm][0].items() if r == 0}
        for f, h in opres[arm][0].items():
            out.setdefault(f, h)
        return out

    frames = set()
    for arm in sides:
        for ph in pres[arm]:
            frames |= {f for f, _ in ph}
        for st in state[arm]:
            frames |= set(st)
    frames |= set(g_state) | set(g_present)
    rows = []

    def pic_path(root, f):
        return os.path.join(root, "present", "%06d.png" % f)

    for f in sorted(frames):
        row = {"frame": f}
        # Pictures are decoded only where a compare would say equal (the plain
        # decoder is slow on 4K frames without Pillow).
        roots = {"a": runs_a[0]["dir"] if runs_a else None, "b": runs_b[0]["dir"] if runs_b else None, "golden": golden}
        seen = {}

        def triv(side):
            if side not in seen:
                seen[side] = trivial(pic_path(roots[side], f)) if roots[side] else None
                row["%s_trivial" % side] = seen[side]
            return seen[side]
        for arm in sides:
            pics = {h for ph in pres[arm] for (fr, _), h in ph.items() if fr == f}
            sts = {st[f][0] for st in state[arm] if f in st}
            row["%s_present_variants" % arm.lower()] = len(pics)
            row["%s_state_variants" % arm.lower()] = len(sts)
        fa, fb = first_of("A").get(f), first_of("B").get(f)
        sa = state["A"][0].get(f, (None, 0))[0] if state["A"] else None
        sb = state["B"][0].get(f, (None, 0))[0] if state["B"] else None
        def eq(x, y, *sides):
            # A compare with a trivial picture on either side is never equal.
            if x is None or y is None:
                return None
            if x != y:
                return False
            return "trivial" if any([triv(s_) for s_ in sides]) else True

        row["present_a_eq_b"] = eq(fa, fb, "a", "b")
        row["state_a_eq_b"] = eq(sa, sb, "a", "b")
        if golden:
            gp, gs = g_present.get(f), g_state.get(f, (None, 0))[0]
            row["present_a_eq_golden"] = eq(fa, gp, "a", "golden")
            row["present_b_eq_golden"] = eq(fb, gp, "b", "golden")
            row["state_a_eq_golden"] = eq(sa, gs, "a", "golden")
            row["state_b_eq_golden"] = eq(sb, gs, "b", "golden")
        rows.append(row)
    return rows


def count(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    out = {"equal": sum(1 for v in vals if v is True), "different": sum(1 for v in vals if v is False), "frames": len(vals)}
    trivial_n = sum(1 for v in vals if v == "trivial")
    if trivial_n:
        out["trivial"] = trivial_n
    return out


def diff_summary(report_path):
    """What a `larp replay-diff` report.txt says: frames equal/different in
    hashes and pictures, and its last verdict line."""
    out = {"hash_frames_different": 0, "hash_frames_equal": 0, "picture_frames_different": 0,
           "picture_frames_equal": 0, "work_order": None, "verdict": None}
    if not report_path or not os.path.exists(report_path):
        return out
    section = None
    with open(report_path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    for i, l in enumerate(lines):
        if l.startswith("== "):
            section = l[3:]
            continue
        m = re.match(r"frame\s+\d+:\s+(equal|DIFFERENT)", l)
        if m and section:
            kind = "hash" if section.startswith("hashes") else "picture" if section.startswith("pictures") else None
            if kind:
                out["%s_frames_%s" % (kind, "equal" if m.group(1) == "equal" else "different")] += 1
        if section and section.startswith("work order") and out["work_order"] is None and l.strip():
            out["work_order"] = l.strip()
        if l.startswith("SAME") or l.strip() == "DIFFERENT":
            out["verdict"] = l.strip()
    return out


def verdict(runs_a, runs_b, diffs, golden, alpha, min_ms, top, runs_in_order=None):
    sa = arm_values(samples_of(runs_a))
    sb = arm_values(samples_of(runs_b))
    problems = []
    failed = [r for r in (runs_in_order or runs_a + runs_b) if r.get("exit", 0) not in (0, None)]
    for r in failed:
        problems.append("run %s exited %s" % (r.get("id", r["dir"]), r.get("exit")))
    if not sa or not sb:
        problems.append("no timing in %s" % ("A" if not sa else "B"))

    window = {}
    wa, wb = collect(sa, "window"), collect(sb, "window")
    for k in sorted(set(wa) | set(wb)):
        window[k] = compare(wa.get(k, []), wb.get(k, []), alpha, min_ms)

    frame_rows = {}
    for name, ta, tb in (("by_queue", collect(sa, "by_queue"), collect(sb, "by_queue")),):
        for k in sorted(set(ta) | set(tb)):
            frame_rows[k] = compare(ta.get(k, []), tb.get(k, []), alpha, min_ms)
    spans = {}
    xa, xb = collect(sa, "span"), collect(sb, "span")
    for f in sorted(set(xa) | set(xb)):
        spans[f] = compare(xa.get(f, []), xb.get(f, []), alpha, min_ms)
    per_pass = {}
    pa, pb = collect(sa, "by_pass"), collect(sb, "by_pass")
    for k in sorted(set(pa) | set(pb)):
        per_pass[k] = compare(pa.get(k, []), pb.get(k, []), alpha, min_ms)

    # Validity: every sample of an arm timed the same frames and did the same
    # work; A and B did the same work (else per-pass numbers compare
    # different things).
    def shapes(vals):
        out = {}
        for v in vals:
            for f, s in v["shape"].items():
                out.setdefault(f, set()).add(s)
        return out
    sha, shb = shapes(sa), shapes(sb)
    unstable = {"A": sorted(f for f, s in sha.items() if len(s) > 1), "B": sorted(f for f, s in shb.items() if len(s) > 1)}
    shape_ab = sorted(f for f in set(sha) & set(shb) if len(sha[f]) == 1 and len(shb[f]) == 1 and sha[f] != shb[f])
    frames_a = {tuple(v["frames"]) for v in sa}
    frames_b = {tuple(v["frames"]) for v in sb}
    for arm, fr in (("A", frames_a), ("B", frames_b)):
        if len(fr) > 1:
            problems.append("arm %s: samples timed different frames (%s)" % (arm, ", ".join(str(len(x)) for x in sorted(fr))))
    for arm in ("A", "B"):
        if unstable[arm]:
            problems.append("arm %s: the work differs between repeats in %d frames (first %d)" % (arm, len(unstable[arm]), unstable[arm][0]))

    eq = equality(runs_a, runs_b, golden)
    eq_summary = {k: count(eq, k) for k in ("present_a_eq_b", "state_a_eq_b", "present_a_eq_golden",
                                            "present_b_eq_golden", "state_a_eq_golden", "state_b_eq_golden")}
    nondet = {arm: sum(1 for r in eq if r["%s_present_variants" % arm.lower()] > 1 or r["%s_state_variants" % arm.lower()] > 1)
              for arm in ("A", "B")}
    for arm, n in nondet.items():
        if n:
            problems.append("arm %s: output differs between its own repeats in %d frames (replay nondeterminism)" % (arm, n))

    diff_results = []
    for d in diffs or []:
        s = diff_summary(d.get("report"))
        s.update(name=d.get("name"), a=d.get("a"), b=d.get("b"), exit=d.get("exit"),
                 same={0: True, 2: False}.get(d.get("exit")))
        if d.get("exit") not in (0, 2):
            problems.append("replay-diff %s failed (exit %s)" % (d.get("name"), d.get("exit")))
        diff_results.append(s)

    # Each run's card time per frame (both queues), for drift across the run.
    per_run = {}
    for arm_runs in (runs_a, runs_b):
        for r in arm_runs:
            rows = read_timing(os.path.join(r["dir"], "timing.csv"))
            frames = {(x["frame"], x["repeat"]) for x in rows}
            per_run[r["dir"]] = (sum(x["ms"] for x in rows) / len(frames)) if frames else None

    sig = [k for k, c in window.items() if c["call"] in ("faster", "SLOWER")]
    return {
        "alpha": alpha,
        "min_ms": min_ms,
        "samples": {"A": len(sa), "B": len(sb)},
        "frames_timed": {"A": sorted({len(x) for x in frames_a}), "B": sorted({len(x) for x in frames_b})},
        "valid": not problems,
        "problems": problems,
        "work_differs_ab_frames": shape_ab,
        "window": [dict(queue=k[0], pass_=k[1], **c) for k, c in window.items()],
        "frame_queue": [dict(frame=k[0], queue=k[1], **c) for k, c in frame_rows.items()],
        "frame_span": [dict(frame=f, **c) for f, c in spans.items()],
        "frame_pass": [dict(frame=k[0], queue=k[1], pass_=k[2], **c) for k, c in per_pass.items()],
        "significant_passes": len(sig),
        "trivial_frames": sum(1 for r in eq if r.get("a_trivial") or r.get("b_trivial") or r.get("golden_trivial")),
        "equality": {"summary": eq_summary, "nondeterministic_frames": nondet, "frames": eq},
        "replay_diff": diff_results,
        "runs": [{"id": r.get("id"), "arm": r.get("arm"), "exit": r.get("exit"), "wall_s": r.get("wall_s"),
                  "card_ms_per_frame": per_run.get(r["dir"]), "dir": r["dir"]} for r in (runs_in_order or runs_a + runs_b)],
    }


# ---------------------------------------------------------------------------
# Output


def fmt(v, digits=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return "%.*f" % (digits, v)
    return str(v)


def fmt_pct(v):
    return "-" if v is None else "%+.1f%%" % v


def fmt_p(v):
    return "-" if v is None else ("%.3f" % v if v >= 0.001 else "<0.001")


def markdown(v, title, top):
    out = []
    w = out.append
    w("# %s" % title)
    w("")
    sig = [c for c in v["window"] if c["call"] in ("faster", "SLOWER")]
    w("**Verdict: %s.** %d of %d (queue, pass) keys changed significantly over the window "
      "(|delta| > same-arm noise floor and > %s ms, Mann-Whitney p <= %s). Samples: A %d, B %d; frames timed per sample: A %s, B %s."
      % ("VALID" if v["valid"] else "NOT VALID", len(sig), len(v["window"]), fmt(v["min_ms"]), v["alpha"],
         v["samples"]["A"], v["samples"]["B"], v["frames_timed"]["A"], v["frames_timed"]["B"]))
    w("")
    m, n = v["samples"]["A"], v["samples"]["B"]
    if m and n and min_p(m, n) > v["alpha"]:
        w("Too few repeats: with %d and %d samples the smallest possible p is %.3f > %s, so nothing can be called significant. Use at least 4 repeats per arm (5+ recommended)." % (m, n, min_p(m, n), v["alpha"]))
        w("")
    if v["problems"]:
        w("Problems:")
        for p in v["problems"]:
            w("- %s" % p)
        w("")
    if v["work_differs_ab_frames"]:
        f = v["work_differs_ab_frames"]
        w("Note: A and B did different work (lists, passes or marks) in %d frames (first %d): per-pass rows there compare different stretches." % (len(f), f[0]))
        w("")

    w("## Card time per frame over the window, by pass (ms, median over samples)")
    w("")
    w("| queue | pass | A | B | B-A | % | noise floor | p | call |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---|")
    order = sorted(v["window"], key=lambda c: (c["queue"] != "frame", c["pass_"] != ALL_PASSES,
                                                -abs(c["delta_ms"] or 0.0)))
    shown = 0
    for c in order:
        head = c["queue"] == "frame" or c["pass_"] == ALL_PASSES
        if not head and shown >= top:
            continue
        shown += 0 if head else 1
        w("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            c["queue"], c["pass_"].replace("|", "\\|"), fmt(c["a_ms"]), fmt(c["b_ms"]), fmt(c["delta_ms"]),
            fmt_pct(c["pct"]), fmt(c["noise_ms"]), fmt_p(c["p"]), c["call"]))
    rest = len([c for c in v["window"] if c["queue"] != "frame" and c["pass_"] != ALL_PASSES]) - shown
    if rest > 0:
        w("")
        w("(%d more passes in the JSON.)" % rest)
    w("")

    w("## Per frame: span and queue totals (ms, median over samples)")
    w("")
    w("| frame | span A | span B | B-A | noise | call | direct B-A | compute B-A |")
    w("|---:|---:|---:|---:|---:|---|---:|---:|")
    fq = {(c["frame"], c["queue"]): c for c in v["frame_queue"]}
    for c in v["frame_span"]:
        d = fq.get((c["frame"], "direct"), {})
        k = fq.get((c["frame"], "compute"), {})
        w("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
            c["frame"], fmt(c["a_ms"]), fmt(c["b_ms"]), fmt(c["delta_ms"]), fmt(c["noise_ms"]), c["call"],
            fmt(d.get("delta_ms")), fmt(k.get("delta_ms"))))
    w("")

    fp = [c for c in v["frame_pass"] if c["call"] in ("faster", "SLOWER")]
    fp.sort(key=lambda c: -abs(c["delta_ms"]))
    w("## Per frame and pass: significant changes (largest %d of %d)" % (min(top, len(fp)), len(fp)))
    w("")
    if fp:
        w("| frame | queue | pass | A | B | B-A | noise | p | call |")
        w("|---:|---|---|---:|---:|---:|---:|---:|---|")
        for c in fp[:top]:
            w("| %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                c["frame"], c["queue"], c["pass_"].replace("|", "\\|"), fmt(c["a_ms"]), fmt(c["b_ms"]),
                fmt(c["delta_ms"]), fmt(c["noise_ms"]), fmt_p(c["p"]), c["call"]))
    else:
        w("None.")
    w("")

    w("## Output equality")
    w("")
    w("| compare | frames equal | frames different | frames TRIVIAL (never equal) | frames compared |")
    w("|---|---:|---:|---:|---:|")
    names = {"present_a_eq_b": "present A vs B", "state_a_eq_b": "card state A vs B",
             "present_a_eq_golden": "present A vs golden", "present_b_eq_golden": "present B vs golden",
             "state_a_eq_golden": "card state A vs golden", "state_b_eq_golden": "card state B vs golden"}
    for k, label in names.items():
        s = v["equality"]["summary"][k]
        if s["frames"]:
            w("| %s | %d | %d | %d | %d |" % (label, s["equal"], s["different"], s.get("trivial", 0), s["frames"]))
    nd = v["equality"]["nondeterministic_frames"]
    w("")
    w("Frames whose output differs between repeats of the same arm: A %d, B %d." % (nd["A"], nd["B"]))
    if v["replay_diff"]:
        w("")
        w("`larp replay-diff`:")
        w("")
        w("| diff | result | hash frames diff/equal | picture frames diff/equal | work order |")
        w("|---|---|---:|---:|---|")
        for d in v["replay_diff"]:
            res = {True: "SAME", False: "DIFFERENT"}.get(d["same"], "error (exit %s)" % d["exit"])
            w("| %s | %s | %d/%d | %d/%d | %s |" % (d["name"], res, d["hash_frames_different"], d["hash_frames_equal"],
                                                   d["picture_frames_different"], d["picture_frames_equal"],
                                                   (d["work_order"] or "-").replace("|", "\\|")))
    w("")
    w("## Runs (in the order they ran)")
    w("")
    w("| run | arm | exit | wall s | card ms per frame (both queues) |")
    w("|---|---|---:|---:|---:|")
    for r in v["runs"]:
        w("| %s | %s | %s | %s | %s |" % (r["id"] or os.path.basename(r["dir"]), r["arm"] or "-", fmt(r["exit"]),
                                         fmt(r["wall_s"], 1), fmt(r["card_ms_per_frame"])))
    w("")
    return "\n".join(out)


def to_json(v):
    def clean(x):
        if isinstance(x, dict):
            return {(k[:-1] if k == "pass_" else k): clean(y) for k, y in x.items()}
        if isinstance(x, list):
            return [clean(y) for y in x]
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        return x
    return json.dumps(clean(v), indent=1, sort_keys=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", nargs="?", help="an ab.ps1 output folder")
    ap.add_argument("--a", nargs="+", default=[], help="arm A's run folders")
    ap.add_argument("--b", nargs="+", default=[], help="arm B's run folders")
    ap.add_argument("--golden", help="the capture's golden/ folder (oracle.tsv, present.tsv)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--min-ms", type=float, default=0.01)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--title", default=None)
    ap.add_argument("--md", help="markdown out (default <dir>/summary.md, else stdout)")
    ap.add_argument("--json", help="JSON out (default <dir>/summary.json)")
    args = ap.parse_args(argv)

    diffs, runs, golden, title = [], [], args.golden, args.title
    if args.dir:
        meta_path = os.path.join(args.dir, "ab-runs.json")
        if not os.path.exists(meta_path):
            print("abverdict: %s has no ab-runs.json" % args.dir, file=sys.stderr)
            return 1
        with open(meta_path, encoding="utf-8-sig") as f:
            meta = json.load(f)
        runs = meta["runs"]
        golden = golden or meta.get("golden") or None
        title = title or "Replay A/B: %s" % meta.get("name", os.path.basename(os.path.abspath(args.dir)))
        dpath = os.path.join(args.dir, "ab-diffs.json")
        if os.path.exists(dpath):
            with open(dpath, encoding="utf-8-sig") as f:
                diffs = json.load(f)
                if isinstance(diffs, dict):
                    diffs = [diffs]
    else:
        runs = [{"id": "A%d" % i, "arm": "A", "dir": d} for i, d in enumerate(args.a, 1)] + \
               [{"id": "B%d" % i, "arm": "B", "dir": d} for i, d in enumerate(args.b, 1)]
        title = title or "Replay A/B"
    if golden and not os.path.exists(os.path.join(golden, "oracle.tsv")) and os.path.exists(os.path.join(golden, "golden", "oracle.tsv")):
        golden = os.path.join(golden, "golden")
    if golden and not os.path.isdir(golden):
        golden = None
    runs_a = [r for r in runs if r.get("arm") == "A"]
    runs_b = [r for r in runs if r.get("arm") == "B"]
    if not runs_a or not runs_b:
        print("abverdict: need runs of both arms", file=sys.stderr)
        return 1
    try:
        v = verdict(runs_a, runs_b, diffs, golden, args.alpha, args.min_ms, args.top, runs)
    except (ValueError, KeyError) as e:
        print("abverdict: %s" % e, file=sys.stderr)
        return 1
    v["golden"] = golden
    md = markdown(v, title, args.top)
    md_path = args.md or (os.path.join(args.dir, "summary.md") if args.dir else None)
    js_path = args.json or (os.path.join(args.dir, "summary.json") if args.dir else None)
    if md_path:
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md)
    else:
        sys.stdout.write(md)
    if js_path:
        with open(js_path, "w", encoding="utf-8") as f:
            f.write(to_json(v))
    sig = v["significant_passes"]
    triv = ", %d TRIVIAL frames" % v["trivial_frames"] if v["trivial_frames"] else ""
    print("abverdict: %s, %d significant pass changes%s; %s" % ("VALID" if v["valid"] else "NOT VALID", sig, triv, md_path or "stdout"),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
