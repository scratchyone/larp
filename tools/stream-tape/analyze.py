"""Read a stream tape (LARP_STREAM_TAPE folder) and say where long frames go.

    python analyze.py <tape dir> [--from-us N] [--to-us N] [--json out.json]

frames.csv: one row per present; counters are what they gained since the
present before, gauges (g.*) stand as they are. events.csv: storage reads
(S submitted, R run), status entries (W), full-queue waits (Q), title
Sleeps (L), names (N) and files (F).

Prints:
  * the frame-interval distribution and the long frames (over a budget);
  * for long frames against the rest: the mean of every counter, the
    columns that grow most in long frames, and per long frame its top
    columns;
  * storage traffic: reads, bytes, how they were served, latency from the
    title's Submit to the read's end and to its batch's status entry;
  * repetition: how many reads repeat an earlier read of the same file
    range, and, with a route on the tape (g.route_ms), how many reads of a
    lap were read at about the same place of the lap before, and how long
    before the lap's same moment.
"""
import argparse
import bisect
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read_frames(path):
    cols = None
    rows = []
    with open(path, newline="") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#columns,"):
                cols = line[len("#columns,"):].split(",")
                continue
            vals = line.split(",")
            if cols is None or len(vals) != len(cols):
                continue
            row = {}
            for c, v in zip(cols, vals):
                try:
                    row[c] = int(v)
                except ValueError:
                    row[c] = 0
            rows.append(row)
    return rows


def signed(v):
    return v - (1 << 64) if v >= 1 << 63 else v


def read_events(path):
    ev = defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split(",")
            ev[p[0]].append(p[1:])
    return ev


def pct(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[i]


def dist(vals):
    s = sorted(vals)
    return {
        "n": len(s),
        "p50": pct(s, 0.5),
        "p90": pct(s, 0.9),
        "p99": pct(s, 0.99),
        "p99.9": pct(s, 0.999),
        "max": s[-1] if s else 0,
        "mean": statistics.fmean(s) if s else 0,
    }


def frame_report(frames, budget_ms, out):
    iv = [r["interval_us"] / 1000 for r in frames if r["interval_us"] > 0]
    d = dist(iv)
    total_s = sum(iv) / 1000
    over = [x for x in iv if x > budget_ms]
    out["frames"] = d
    out["seconds"] = total_s
    out["over_budget"] = {
        "budget_ms": budget_ms,
        "frames": len(over),
        "excess_ms": sum(x - budget_ms for x in over),
        "share_of_time": sum(over) / 1000 / total_s if total_s else 0,
    }
    buckets = [16.7, 25, 33.4, 40, 50, 66.7, 100, 200, 500, 1e9]
    hist = Counter()
    for x in iv:
        for b in buckets:
            if x <= b:
                hist[b] += 1
                break
    out["hitches"] = {
        "over_50ms": sum(1 for x in iv if x > 50),
        "over_100ms": sum(1 for x in iv if x > 100),
        "over_2x_median": sum(1 for x in iv if x > 2 * d["p50"]),
        "per_minute_over_50ms": sum(1 for x in iv if x > 50) / (total_s / 60) if total_s else 0,
    }
    out["histogram_ms"] = {("<=%g" % b if b < 1e9 else ">500"): hist[b] for b in buckets}


def attribution(frames, budget_ms, out, top=25):
    rows = [r for r in frames if r["interval_us"] > 0]
    if not rows:
        return
    cols = [c for c in rows[0] if c not in ("frame", "us", "interval_us") and not c.startswith("g.")]
    gauges = [c for c in rows[0] if c.startswith("g.pso")]
    # cumulative gauges become per-frame differences
    for g in gauges:
        last = None
        for r in rows:
            v = r.get(g, 0)
            r["d." + g[2:]] = 0 if last is None else v - last
            last = v
    cols += ["d." + g[2:] for g in gauges]
    long_ = [r for r in rows if r["interval_us"] / 1000 > budget_ms]
    rest = [r for r in rows if r["interval_us"] / 1000 <= budget_ms]
    mean = lambda rs, c: statistics.fmean(r.get(c, 0) for r in rs) if rs else 0.0
    table = []
    for c in cols:
        a, b = mean(long_, c), mean(rest, c)
        if a == 0 and b == 0:
            continue
        table.append((c, a, b, (a - b)))
    # time columns (…_us) are comparable to the interval: rank them by excess
    us_cols = sorted([t for t in table if t[0].endswith("_us") or t[0].startswith("stage_us") or t[0].startswith("part_us")], key=lambda t: -t[3])
    other = sorted([t for t in table if t not in us_cols], key=lambda t: -(t[1] + 1) / (t[2] + 1))
    out["long_vs_rest"] = {
        "long_frames": len(long_),
        "rest_frames": len(rest),
        "time_columns_us": [{"col": c, "long": round(a, 1), "rest": round(b, 1), "excess": round(e, 1)} for c, a, b, e in us_cols[:top]],
        "count_columns": [{"col": c, "long": round(a, 2), "rest": round(b, 2), "ratio": round((a + 1) / (b + 1), 2)} for c, a, b, e in other[:top]],
    }
    worst = sorted(rows, key=lambda r: -r["interval_us"])[:40]
    base = {c: mean(rest, c) for c in cols}
    lines = []
    for r in worst:
        ex = sorted(((c, r.get(c, 0) - base[c]) for c in cols if (c.endswith("_us") or c.startswith("stage_us") or c.startswith("part_us"))), key=lambda t: -t[1])[:6]
        cnt = sorted(((c, (r.get(c, 0) + 1) / (base[c] + 1)) for c in cols if not (c.endswith("_us") or c.startswith("stage_us") or c.startswith("part_us"))), key=lambda t: -t[1])[:5]
        lines.append({
            "frame": r["frame"],
            "at_s": round(r["us"] / 1e6, 3),
            "ms": round(r["interval_us"] / 1000, 2),
            "route_ms": signed(r.get("g.route_ms", 0)),
            "time_excess_us": [(c, round(v)) for c, v in ex],
            "count_ratio": [(c, round(v, 1)) for c, v in cnt],
        })
    out["worst_frames"] = lines


def storage_report(ev, out):
    S = {int(p[1]): int(p[0]) for p in ev.get("S", [])}
    R = ev.get("R", [])
    if not R:
        return
    served = Counter()
    bytes_by = Counter()
    lat = []
    run = []
    per_s = defaultdict(lambda: [0, 0])
    for p in R:
        end, seq, _q, start, sv = int(p[0]), int(p[1]), p[2], int(p[3]), int(p[4])
        dst = int(p[9])
        served[sv] += 1
        bytes_by[sv] += dst
        run.append((end - start) / 1000)
        if seq in S:
            lat.append((end - S[seq]) / 1000)
        per_s[end // 1_000_000][0] += 1
        per_s[end // 1_000_000][1] += dst
    names = {0: "plain", 1: "decoded", 2: "stored", 3: "failed"}
    mbps = sorted(v[1] / 1e6 for v in per_s.values())
    W = ev.get("W", [])
    status_lat = sorted((int(p[0]) - int(p[2])) / 1000 for p in W if int(p[2]) > 0)
    out["storage"] = {
        "reads": len(R),
        "served": {names[k]: v for k, v in served.items()},
        "destination_MB": {names[k]: round(v / 1e6, 1) for k, v in bytes_by.items()},
        "submit_to_end_ms": dist(lat),
        "run_ms": dist(run),
        "MB_per_second": {"p50": pct(mbps, 0.5), "p90": pct(mbps, 0.9), "max": mbps[-1] if mbps else 0},
        "batches": len(W),
        "batch_ms": dist(status_lat),
        "room_waits": len(ev.get("Q", [])),
        "room_wait_ms": round(sum(int(p[2]) for p in ev.get("Q", [])) / 1000, 1),
    }


def repetition_report(frames, ev, out, lap_s):
    R = ev.get("R", [])
    if not R:
        return
    key = lambda p: (p[6], int(p[7]), int(p[8]))  # file, offset, source size
    seen = {}
    repeats = 0
    gaps = []
    for p in sorted(R, key=lambda p: int(p[3])):
        k = key(p)
        if p[6] in ("0x0", "0"):
            continue
        t = int(p[3])
        if k in seen:
            repeats += 1
            gaps.append((t - seen[k]) / 1e6)
        seen[k] = t
    out["repetition"] = {
        "file_reads": len([p for p in R if p[6] not in ("0x0", "0")]),
        "repeat_an_earlier_read": repeats,
        "seconds_since_last_read_of_it": dist(gaps),
        "distinct_ranges": len(seen),
    }
    # laps: map each frame's time to route time, then each read's start to
    # (lap, route_ms); a read of lap n "was read in lap n-1" if the same key
    # was read in lap n-1 within +-5 s of route time.
    pts = [(r["us"], signed(r.get("g.route_ms", 0))) for r in frames if "g.route_ms" in r]
    pts = [(u, m) for u, m in pts if m > 0]
    if len(pts) < 100:
        return
    us_list = [u for u, _ in pts]
    lap_ms = int(lap_s * 1000)

    def place(t):
        i = bisect.bisect_right(us_list, t) - 1
        if i < 0:
            return None
        m = pts[i][1]
        return m // lap_ms, m % lap_ms

    by_lap = defaultdict(lambda: defaultdict(list))
    for p in R:
        if p[6] in ("0x0", "0"):
            continue
        pl = place(int(p[3]))
        if pl:
            by_lap[pl[0]][key(p)].append(pl[1])
    laps = sorted(by_lap)
    res = {}
    for a, b in zip(laps, laps[1:]):
        prev = by_lap[a]
        hit = near = 0
        total = 0
        lead = []
        for k, ms in by_lap[b].items():
            for m in ms:
                total += 1
                if k in prev:
                    hit += 1
                    d = min(prev[k], key=lambda x: abs(x - m))
                    if abs(d - m) <= 5000:
                        near += 1
                    lead.append((m - d) / 1000)
        res[f"lap{b}_vs_lap{a}"] = {
            "reads": total,
            "read_in_previous_lap": hit,
            "read_in_previous_lap_within_5s_of_route": near,
            "route_s_offset": dist(lead),
        }
    out["laps"] = res


KEY = [
    "stage_us.texture send", "stage_us.small send", "part_us.mips", "part_us.texture uploads",
    "tex.make_us_drain", "tex.made_drain", "tex.made_thread",
    "mips.reads", "mips.read_bytes", "mips.from_kept", "mips.from_shown", "mips.not_found", "mips.detile_us",
    "mipstream.us", "mipstream.ops",
    "ds.done", "ds.destination_bytes", "ds.busy_us", "ds.unpack_us", "ds.inflate_us", "ds.stored", "ds.decoded",
    "title.sleep_us", "d.pso_blocked_us",
]


def lap_report(frames, out, lap_s, budget_ms):
    """Per lap of the route: frame-time distribution and the means of the key columns."""
    lap_ms = int(lap_s * 1000)
    laps = defaultdict(list)
    last = None
    for r in frames:
        m = signed(r.get("g.route_ms", 0))
        if m <= 0 or r["interval_us"] <= 0:
            continue
        laps[m // lap_ms].append(r)
    res = {}
    for lap, rows in sorted(laps.items()):
        iv = [r["interval_us"] / 1000 for r in rows]
        d = dist(iv)
        d["over_budget"] = sum(1 for x in iv if x > budget_ms)
        d["over_50ms"] = sum(1 for x in iv if x > 50)
        d["over_100ms"] = sum(1 for x in iv if x > 100)
        d["means"] = {k: round(statistics.fmean(r.get(k, 0) for r in rows), 2) for k in KEY if k in rows[0]}
        d["max_of"] = {k: max(r.get(k, 0) for r in rows) for k in KEY if k in rows[0]}
        res[f"lap{lap}"] = d
    out["laps_frames"] = res


def precheck(log_path, want_mb):
    """The anchored gate on a run's log: the bench summary line, and the kept
    mips' cap line saying `want_mb` (None: the line must be absent)."""
    text = Path(log_path).read_text(errors="replace") if log_path else ""
    import re as _re
    bench = _re.findall(r"bench: camera=(\S+) seed=(\S+) hooks=(\d+)", text)
    kept = _re.findall(r"mb=(\d+).{0,40}kept mip levels: no more than this kept|kept mip levels: no more than this kept[^\n]*?mb=(\d+)", text)
    kept_mb = [int(a or b) for a, b in kept]
    ok = bool(bench) and (kept_mb == [] if want_mb is None else kept_mb[:1] == [want_mb])
    return {"ok": ok, "bench": bench[:1], "kept_mb_lines": kept_mb[:3], "want_kept_mb": want_mb}


def abba(runs, budget_ms):
    """Runs given as label:tape:log:kept_mb (kept_mb 'none' for the default).
    Each run's frame-time p50/p99/p99.9 and hitch counts, the precheck, and
    the mean per arm; arms are the labels' first letter."""
    res = {}
    for spec in runs:
        label, tape, log, kept = spec.split(":", 3)
        frames = read_frames(Path(tape) / "frames.csv")
        moving = [r for r in frames if signed(r.get("g.route_ms", 0)) > 0]
        o = {}
        frame_report(moving or frames, budget_ms, o)
        res[label] = {
            "precheck": precheck(log or None, None if kept == "none" else int(kept)),
            "frames": o["frames"],
            "hitches": o["hitches"],
            "over_budget": o["over_budget"],
            "route_frames": len(moving),
        }
    arms = defaultdict(list)
    for label, r in res.items():
        arms[label[0]].append(r)
    summary = {}
    for arm, rs in arms.items():
        summary[arm] = {k: round(statistics.fmean(r["frames"][k] for r in rs), 2) for k in ("p50", "p99", "p99.9", "max")}
        summary[arm].update({k: round(statistics.fmean(r["hitches"][k] for r in rs), 2) for k in ("over_50ms", "over_100ms", "per_minute_over_50ms")})
    return {"runs": res, "arms": summary}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tape")
    ap.add_argument("--budget-ms", type=float, default=33.4)
    ap.add_argument("--from-us", type=int, default=0)
    ap.add_argument("--to-us", type=int, default=1 << 62)
    ap.add_argument("--json")
    ap.add_argument("--lap-s", type=float, default=320.0)
    ap.add_argument("--abba", nargs="+", help="label:tape:log:kept_mb ... (A1 B1 B2 A2)")
    a = ap.parse_args(argv)
    if a.abba:
        print(json.dumps(abba([a.tape] + a.abba, a.budget_ms), indent=1))
        return
    d = Path(a.tape)
    frames = [r for r in read_frames(d / "frames.csv") if a.from_us <= r["us"] < a.to_us]
    ev = read_events(d / "events.csv") if (d / "events.csv").exists() else {}
    for k in list(ev):
        if k in ("S", "R", "W", "Q", "L"):
            ev[k] = [p for p in ev[k] if a.from_us <= int(p[0]) < a.to_us]
    out = {}
    frame_report(frames, a.budget_ms, out)
    attribution(frames, a.budget_ms, out)
    storage_report(ev, out)
    repetition_report(frames, ev, out, a.lap_s)
    lap_report(frames, out, a.lap_s, a.budget_ms)
    text = json.dumps(out, indent=1)
    if a.json:
        Path(a.json).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
