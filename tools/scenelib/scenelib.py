#!/usr/bin/env python3
"""Scene library verdicts (HOME-3153, SCR-1746). Plain python3, no dependencies.

    scenelib.py integration <run_dir> [--baseline <run_dir>]
    scenelib.py capture <run_dir> [--run-json run-<scene>.json --replay-dir replay-<i> --window <i>]

<run_dir> is what tools/scenelib/suite.ps1 wrote: run.json, play.log, bench/
(the benchmark's JSON/CSV), shots/ (LARP_CAPTURE pictures) and, for a capture,
replay/ (a trimmed replay's verify.tsv and its log).

integration: per scene, frame-time stats from the benchmark's CSV (the shot
frames left out), card-busy ms, the log checks, sanity checks of each shot
(not black, not flat) and, with --baseline, perf and picture drift against an
accepted earlier run. Writes summary.json and summary.md into <run_dir>
(metrics only; pictures stay where they are). Last line:
    scenelib: PASS|REVIEW|FAIL <counts>
Exit 0 for PASS and REVIEW, 1 for FAIL, 2 for bad input.
"""

import argparse
import csv
import json
import math
import os
import re
import struct
import sys
import zlib

# One run of each build, so a drift is a flag for a look, not a verdict on its own.
PERF_DRIFT = {"avg_fps": 0.05, "low1_fps": 0.10, "gpu_busy_p50_ms": 0.08}
PICTURE_MEAN_DRIFT = 12.0   # mean absolute difference of 64-wide thumbnails, 0..255
PICTURE_BLOCK_DRIFT = 64.0  # worst block of the thumbnail
BLACK_LUMA = 6.0
FLAT_STD = 3.0
SHOT_GUARD_MS = 150.0       # frames this close to a shot are left out of the stats
HITCH = (2.5, 25.0)         # a hitch: over 2.5x the median and over 25 ms (the benchmark's)


# ---------------------------------------------------------------- the log

MEASURING = re.compile(r"benchmark: (?P<scene>[\w-]+): measuring (?P<m>[\d.]+) s from (?P<e>[\d.]+) s of the flight")
MEASURED = re.compile(r"benchmark: (?P<scene>[\w-]+): measured\b")
RESULT = re.compile(r"bench result: .*written (?P<path>.+?)\s*$")
SHOT = re.compile(r"benchmark: (?P<scene>[\w-]+): shot (?P<i>\d+) at (?P<t>[\d.]+) s of the flight")
FRAME_FIELD = re.compile(r"presented_frame[=:]\s*(?P<f>\d+)")
START = re.compile(r"bench route: (?P<scene>[\w-]+): start \(")
DONE_RUN = re.compile(r"benchmark: done; the player and the world are back")
CAPTURE_DONE = re.compile(r"replay capture: done")
WINDOW_OPENS = re.compile(r"replay capture: the window opens")
VERIFY = re.compile(r"replay verify: (?:(?P<what>seed) (?P<seed_how>holds|fails)|frame (?P<n>\d+): (?P<how>holds|DIFFERS))")
FIELD = re.compile(r"\b(?P<k>bytes|frames)=(?P<v>\d+)")


def load_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    return text.splitlines()


def scan_log(lines):
    """The benchmark's events per scene, in log order."""
    scenes = {}
    order = []
    last_measured = None
    for line in lines:
        m = START.search(line)
        if m:
            s = scenes.setdefault(m["scene"], {"shots": []})
            if m["scene"] not in order:
                order.append(m["scene"])
            s["started"] = True
            continue
        m = MEASURING.search(line)
        if m:
            s = scenes.setdefault(m["scene"], {"shots": []})
            s["measure_s"] = float(m["m"])
            s["measure_from_s"] = float(m["e"])
            continue
        m = SHOT.search(line)
        if m:
            s = scenes.setdefault(m["scene"], {"shots": []})
            f = FRAME_FIELD.search(line)
            s["shots"].append({"i": int(m["i"]), "t": float(m["t"]), "presented": int(f["f"]) if f else None})
            continue
        m = MEASURED.search(line)
        if m:
            last_measured = m["scene"]
            scenes.setdefault(last_measured, {"shots": []})["measured"] = True
            continue
        m = RESULT.search(line)
        if m and last_measured:
            scenes[last_measured]["result_json"] = m["path"].strip()
            last_measured = None
            continue
        if DONE_RUN.search(line):
            # The run before this line put the player back.
            for name in reversed(order):
                if scenes[name].get("measured"):
                    scenes[name]["returned"] = True
                    break
    return scenes


def log_checks(lines, checks):
    out = {}
    for kind in ("fail", "warn"):
        for pattern in checks.get(kind, []):
            rx = re.compile(pattern)
            hits = [ln for ln in lines if rx.search(ln)]
            out.setdefault(kind, []).append({"pattern": pattern, "count": len(hits),
                                             "first": [h[:240] for h in hits[:3]]})
    return out


# ---------------------------------------------------------------- frame stats

def read_csv(path):
    with open(path, newline="") as f:
        return [{k: (v if k == "bound" else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


def percentile(sorted_values, q):
    if not sorted_values:
        return float("nan")
    k = (len(sorted_values) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def low_fps(frame_ms, share):
    """The benchmark's low: the mean frame time of the slowest share, as fps."""
    if not frame_ms:
        return float("nan")
    n = max(1, int(math.ceil(len(frame_ms) * share)))
    worst = sorted(frame_ms, reverse=True)[:n]
    return 1000.0 / (sum(worst) / n)


def frame_stats(rows, skip_at_ms=()):
    kept = [r for r in rows if not any(abs(r["at_ms"] - a) <= SHOT_GUARD_MS for a in skip_at_ms)]
    ms = [r["frame_ms"] for r in kept]
    if not ms:
        return {"frames": 0}
    s = sorted(ms)
    median = percentile(s, 0.5)
    busy = sorted(max(0.0, r["frame_ms"] - r["card_idle_ms"]) for r in kept)
    seconds = sum(ms) / 1000.0
    bounds = {}
    for r in kept:
        bounds[r["bound"]] = bounds.get(r["bound"], 0) + 1
    return {
        "frames": len(ms),
        "left_out": len(rows) - len(kept),
        "seconds": round(seconds, 3),
        "avg_fps": round(len(ms) / seconds, 2) if seconds > 0 else float("nan"),
        "low1_fps": round(low_fps(ms, 0.01), 2),
        "low01_fps": round(low_fps(ms, 0.001), 2),
        "p50_ms": round(median, 3),
        "p95_ms": round(percentile(s, 0.95), 3),
        "p99_ms": round(percentile(s, 0.99), 3),
        "max_ms": round(s[-1], 3),
        "hitches": sum(1 for v in ms if v > HITCH[0] * median and v > HITCH[1]),
        "gpu_busy_p50_ms": round(percentile(busy, 0.5), 3),
        "gpu_busy_p95_ms": round(percentile(busy, 0.95), 3),
        "bound": {k: round(v / len(kept), 3) for k, v in sorted(bounds.items())},
        "compiling_frames": sum(1 for r in kept if r["pipelines_compiling"] > 0),
    }


# ---------------------------------------------------------------- pictures

def read_png(path):
    """8-bit RGB or RGBA, not interlaced: (width, height, rows of RGB bytes)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos, idat, w = 8, [], None
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b"IHDR":
            w, h, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or color not in (2, 6) or interlace:
                raise ValueError(f"{path}: only 8-bit RGB/RGBA, not interlaced")
            bpp = 3 if color == 2 else 4
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    if w is None:
        raise ValueError(f"{path}: no IHDR")
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    rows, prev = [], bytearray(stride)
    for y in range(h):
        ft = raw[y * (stride + 1)]
        cur = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride if ft else 0):
            a = cur[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if ft == 1:
                cur[i] = (cur[i] + a) & 255
            elif ft == 2:
                cur[i] = (cur[i] + b) & 255
            elif ft == 3:
                cur[i] = (cur[i] + ((a + b) >> 1)) & 255
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                cur[i] = (cur[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        if bpp == 3:
            rows.append(bytes(cur))
        else:
            rgb = bytearray(w * 3)
            rgb[0::3], rgb[1::3], rgb[2::3] = cur[0::4], cur[1::4], cur[2::4]
            rows.append(bytes(rgb))
        prev = cur
    return w, h, rows


def thumbnail(path, width=64):
    """Block means: a list of rows of (r, g, b) floats, `width` wide."""
    w, h, rows = read_png(path)
    bw = max(1, w // width)
    tw, th = w // bw, h // bw
    out = []
    n = bw * bw
    for ty in range(th):
        acc = [[0, 0, 0] for _ in range(tw)]
        for y in range(ty * bw, ty * bw + bw):
            row = rows[y]
            for tx in range(tw):
                a = acc[tx]
                lo, hi = 3 * tx * bw, 3 * (tx + 1) * bw
                a[0] += sum(row[lo:hi:3])
                a[1] += sum(row[lo + 1:hi:3])
                a[2] += sum(row[lo + 2:hi:3])
        out.append([(a[0] / n, a[1] / n, a[2] / n) for a in acc])
    return out


def picture_sanity(thumb):
    luma = [0.2126 * r + 0.7152 * g + 0.0722 * b for row in thumb for (r, g, b) in row]
    mean = sum(luma) / len(luma)
    std = math.sqrt(sum((v - mean) ** 2 for v in luma) / len(luma))
    flags = []
    if mean < BLACK_LUMA:
        flags.append("black")
    if std < FLAT_STD:
        flags.append("flat")
    return {"mean_luma": round(mean, 2), "std_luma": round(std, 2), "flags": flags}


def picture_drift(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        return {"comparable": False}
    diffs = [sum(abs(p[i] - q[i]) for i in range(3)) / 3 for ra, rb in zip(a, b) for p, q in zip(ra, rb)]
    mean = sum(diffs) / len(diffs)
    mse = sum(d * d for d in diffs) / len(diffs)
    return {
        "comparable": True,
        "mean_abs": round(mean, 2),
        "worst_block": round(max(diffs), 2),
        "psnr_db": round(10 * math.log10(255 * 255 / mse), 2) if mse > 0 else None,
        "drift": mean > PICTURE_MEAN_DRIFT or max(diffs) > PICTURE_BLOCK_DRIFT,
    }


def shot_picture(shots_dir, presented):
    """The picture of a shot logged at `presented`: the first saved frame
    from it to 8 frames on (the capture key's frame is a few presents on)."""
    if presented is None or not os.path.isdir(shots_dir):
        return None
    for n in range(presented, presented + 9):
        p = os.path.join(shots_dir, f"frame-{n}.png")
        if os.path.exists(p):
            return p
    return None


# ---------------------------------------------------------------- verdicts

def find_result(run_dir, scene, logged):
    """The benchmark's JSON and CSV for `scene`: the copy suite.ps1 made in
    bench/ (by the logged file's name), else the logged path."""
    candidates = []
    if logged:
        base = re.split(r"[\\/]", logged)[-1]
        candidates.append(os.path.join(run_dir, "bench", base))
        candidates.append(logged)
    bench = os.path.join(run_dir, "bench")
    if os.path.isdir(bench):
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", scene)
        for f in sorted(os.listdir(bench)):
            if f.startswith(f"bench-{safe}-") and f.endswith(".json"):
                candidates.append(os.path.join(bench, f))
    for c in candidates:
        if os.path.exists(c):
            return c, c[:-5] + ".csv" if os.path.exists(c[:-5] + ".csv") else None
    return None, None


def integration(run_dir, baseline=None):
    meta = load_json(os.path.join(run_dir, "run.json"))
    lines = read_lines(os.path.join(run_dir, "play.log"))
    events = scan_log(lines)
    checks = log_checks(lines, meta.get("log_checks", {}))
    base = None
    if baseline:
        base = load_json(os.path.join(baseline, "summary.json"))
    shots_dir = os.path.join(run_dir, "shots")
    rows_out = []
    for name in meta["scenes"]:
        ev = events.get(name, {"shots": []})
        problems, review = [], []
        stats = {}
        jpath, cpath = find_result(run_dir, name, ev.get("result_json"))
        if not ev.get("started"):
            problems.append("never started")
        elif not ev.get("measured"):
            problems.append("not measured")
        if cpath:
            measure_from = ev.get("measure_from_s", meta.get("warmup_s", 0))
            skip = [(s["t"] - measure_from) * 1000.0 for s in ev["shots"]]
            stats = frame_stats(read_csv(cpath), skip)
        elif ev.get("measured"):
            problems.append("no results file")
        pictures = []
        for s in ev["shots"]:
            pic = shot_picture(shots_dir, s["presented"])
            entry = {"shot": s["i"], "flight_s": s["t"], "file": os.path.relpath(pic, run_dir) if pic else None}
            if pic:
                thumb = thumbnail(pic)
                entry.update(picture_sanity(thumb))
                if entry["flags"]:
                    review.append(f"shot {s['i']} {','.join(entry['flags'])}")
                if baseline:
                    old = shot_picture(os.path.join(baseline, "shots"), _base_shot(base, name, s["i"]))
                    if old:
                        entry["vs_baseline"] = picture_drift(thumbnail(old), thumb)
                        if entry["vs_baseline"].get("drift"):
                            review.append(f"shot {s['i']} differs from the baseline")
            else:
                review.append(f"shot {s['i']} picture missing")
            pictures.append(entry)
        if not ev["shots"] and meta.get("shots_s"):
            review.append("no shots logged")
        perf = {}
        if base and stats.get("frames"):
            old = next((s for s in base["scenes"] if s["name"] == name), None)
            if old and old.get("stats", {}).get("frames"):
                for k, limit in PERF_DRIFT.items():
                    a, b = old["stats"][k], stats[k]
                    change = (b - a) / a if a else 0.0
                    worse = change < -limit if "fps" in k else change > limit
                    perf[k] = {"baseline": a, "now": b, "change": round(change, 4), "flag": worse}
                    if worse:
                        review.append(f"{k} {change:+.1%} vs baseline")
        verdict = "FAIL" if problems else "REVIEW" if review else "PASS"
        rows_out.append({"name": name, "verdict": verdict, "problems": problems, "review": review,
                         "stats": stats, "shots": pictures, "perf_vs_baseline": perf,
                         "result": os.path.basename(jpath) if jpath else None})
    fail_hits = sum(c["count"] for c in checks.get("fail", []))
    run_problems = []
    if fail_hits:
        run_problems.append(f"{fail_hits} log lines match a fail check")
    if meta.get("ended") not in ("done",):
        run_problems.append(f"run ended: {meta.get('ended')}")
    worst = "FAIL" if run_problems or any(s["verdict"] == "FAIL" for s in rows_out) else \
        "REVIEW" if any(s["verdict"] == "REVIEW" for s in rows_out) else "PASS"
    summary = {"schema": "scenelib-summary-1", "mode": "integration", "verdict": worst,
               "run_problems": run_problems, "dll_sha256": meta.get("dll_sha256"),
               "baseline": os.path.basename(os.path.normpath(baseline)) if baseline else None,
               "wall_s": meta.get("wall_s"), "scenes": rows_out, "log_checks": checks,
               "settings": {k: meta.get(k) for k in ("seed", "warmup_s", "measure_s", "shots_s")}}
    write(run_dir, summary, markdown_integration(summary))
    counts = {v: sum(1 for s in rows_out if s["verdict"] == v) for v in ("PASS", "REVIEW", "FAIL")}
    print(f"scenelib: {worst} pass={counts['PASS']} review={counts['REVIEW']} fail={counts['FAIL']}"
          + (f"; {'; '.join(run_problems)}" if run_problems else ""))
    return 1 if worst == "FAIL" else 0


def _base_shot(base, name, i):
    old = next((s for s in base["scenes"] if s["name"] == name), None) if base else None
    if not old:
        return None
    pic = next((p for p in old["shots"] if p["shot"] == i and p.get("file")), None)
    if not pic:
        return None
    m = re.search(r"frame-(\d+)\.png$", pic["file"])
    return int(m[1]) if m else None


def markdown_integration(s):
    out = [f"# Scene library integration run: {s['verdict']}", ""]
    if s["run_problems"]:
        out += [f"- **{p}**" for p in s["run_problems"]] + [""]
    out += ["| scene | verdict | avg fps | 1% low | 0.1% low | p99 ms | max ms | hitches | GPU busy p50/p95 ms | GPU-bound | compiling frames | notes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["scenes"]:
        st = r["stats"]
        if st.get("frames"):
            cells = [st["avg_fps"], st["low1_fps"], st["low01_fps"], st["p99_ms"], st["max_ms"], st["hitches"],
                     f"{st['gpu_busy_p50_ms']}/{st['gpu_busy_p95_ms']}", f"{st['bound'].get('gpu', 0):.0%}",
                     st["compiling_frames"]]
        else:
            cells = ["-"] * 9
        notes = "; ".join(r["problems"] + r["review"]) or ""
        out.append("| " + " | ".join(str(c) for c in [r["name"], r["verdict"], *cells, notes]) + " |")
    out += ["", "Log checks (count of matching lines):", ""]
    for kind in ("fail", "warn"):
        for c in s["log_checks"].get(kind, []):
            out.append(f"- {kind} `{c['pattern']}`: {c['count']}")
    return "\n".join(out) + "\n"


def capture(run_dir, run_json="run.json", replay_dir="replay", window=None):
    meta = load_json(os.path.join(run_dir, run_json))
    lines = read_lines(os.path.join(run_dir, "play.log"))
    checks = log_checks(lines, meta.get("log_checks", {}))
    done = [ln for ln in lines if CAPTURE_DONE.search(ln)]
    fields = {m["k"]: int(m["v"]) for ln in done[-1:] for m in FIELD.finditer(ln)}
    rlines = read_lines(os.path.join(run_dir, replay_dir, "replay.log")) + \
        read_lines(os.path.join(run_dir, replay_dir, "replay.err.log"))
    verify = [m.groupdict() for ln in rlines for m in [VERIFY.search(ln)] if m]
    seed = next((v["seed_how"] for v in verify if v["what"] == "seed"), None)
    frames = [v for v in verify if v["n"] is not None]
    problems = []
    if not done:
        problems.append("capture not done")
    opened = sum(1 for ln in lines if WINDOW_OPENS.search(ln))
    if opened <= (window or 0):
        problems.append("window never opened" if window is None else f"window {window} never opened ({opened} opened)")
    if sum(c["count"] for c in checks.get("fail", [])):
        problems.append("log lines match a fail check")
    if meta.get("replay") and seed != "holds":
        problems.append(f"seed {seed or 'not checked'}")
    differs = [v["n"] for v in frames if v["how"] == "DIFFERS"]
    if differs:
        problems.append(f"{len(differs)} window frames differ from the oracle")
    verdict = "FAIL" if problems else "PASS"
    scene = (meta.get("scenes") or [None])[0]
    summary = {"schema": "scenelib-capture-1", "mode": "capture", "scene": scene, "window": window,
               "verdict": verdict, "problems": problems, "capture_bytes": meta.get("capture_bytes"),
               "logged": fields, "seed": seed, "oracle_frames": len(frames), "oracle_differs": differs,
               "wall_s": meta.get("wall_s"), "replay_wall_s": meta.get("replay_wall_s"),
               "dll_sha256": meta.get("dll_sha256"), "log_checks": checks}
    md = [f"# Scene capture {scene}{'' if window is None else f' (window {window})'}: {verdict}", ""] + \
        [f"- {p}" for p in problems] + [
        f"- capture bytes: {summary['capture_bytes']}, logged {fields}",
        f"- seed: {seed}; oracle frames checked: {len(frames)}, differing: {differs}"]
    write(run_dir, summary, "\n".join(md) + "\n", "" if run_json == "run.json" else f"-{scene}")
    print(f"scenelib: {verdict} capture {scene}" + (f"; {'; '.join(problems)}" if problems else ""))
    return 1 if verdict == "FAIL" else 0


def write(run_dir, summary, md, suffix=""):
    with open(os.path.join(run_dir, f"summary{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(run_dir, f"summary{suffix}.md"), "w", encoding="utf-8") as f:
        f.write(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["integration", "capture"])
    ap.add_argument("run_dir")
    ap.add_argument("--baseline")
    ap.add_argument("--run-json", default="run.json", help="capture: the run's metadata file (one per window)")
    ap.add_argument("--replay-dir", default="replay", help="capture: the window's replay folder")
    ap.add_argument("--window", type=int, help="capture: the window's index in a several-window capture")
    a = ap.parse_args(argv)
    if not os.path.exists(os.path.join(a.run_dir, a.run_json)):
        print(f"scenelib: FAIL no {a.run_json} in {a.run_dir}")
        return 2
    if a.mode == "integration":
        return integration(a.run_dir, a.baseline)
    return capture(a.run_dir, a.run_json, a.replay_dir, a.window)


if __name__ == "__main__":
    sys.exit(main())
