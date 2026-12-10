#!/usr/bin/env python3
"""Per-shader speed-of-light analyser for larp's one-frame GPU profile.

Joins three things that each answer part of "where is the next ms":

* gpuprof's capture (``gpu-profile-*.json``, schema ``larp-gpuprof-1``): every
  stretch of one frame between two card timestamps, with its pipeline's
  programs and the work recorded under it. This is the measured time.
* Nsight Systems GPU Metrics (an ``nsys export -t sqlite`` of a report taken
  with ``--gpu-metrics-set=gb20x-top`` while the capture ran): device-wide
  unit throughputs, occupancy and launch counts sampled every few
  microseconds. Attributed to the stretches they overlap, they give each
  pipeline's limiter.
* Optional static facts per program (``--static`` TSV: console instruction
  count, translated instruction count, registers): the expansion ratio that
  turns "what the card did" into "what the same work should cost natively".

For every pipeline it reports measured ms, the busiest unit and its
utilisation, a limiter class, the hardware speed of light of the translated
work (``hw_sol``: the time if the busiest unit ran at its peak), the native
speed of light (``native_sol``: the same, with the SM's instruction work
divided by the expansion ratio), and the gap ``ms - native_sol``, split into
an efficiency part (``ms - hw_sol``: latency, occupancy, underfill,
barriers) and a translation part (``hw_sol - native_sol``: extra
instructions). Rows are ranked by the gap.

Nothing here is specific to any game: inputs are the layer's own capture,
NVIDIA's counters and per-program statistics, all made on the user's
machine.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import re
import sqlite3
import statistics
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA = "larp-gpuprof-1"

# ---------------------------------------------------------------- counters

# Unit throughputs from gb20x-top (and the gb20x/other sets where present).
# Each is "% of peak sustained over the sample": the limiter is the largest.
UNITS: Dict[str, Tuple[str, ...]] = {
    "SM": ("SM Throughput",),
    "SM issue": ("SM Issue Stage Throughput", "SM Issue"),
    "L1TEX": ("L1TEX Throughput",),
    "L2": ("VidL2 Throughput",),
    "SysL2": ("SysL2 Throughput",),
    "VRAM": ("VRAM Total Bandwidth", "DRAM Read Bandwidth"),
    "Screen pipe": ("Screen Pipe Throughput",),
    "World pipe": ("World Pipe Throughput",),
    "RT core": ("RTCORE Throughput",),
    "PCIe": ("PCIe Throughput",),
}
# Units whose work is the program's instructions (scaled by the expansion
# ratio for the native estimate). Everything else is data movement or fixed
# function and is kept as measured.
INSTRUCTION_UNITS = ("SM", "SM issue")

SUB_PIPES: Dict[str, Tuple[str, ...]] = {
    "FMA": ("SM FMA Pipe Throughput",),
    "ALU": ("SM ALU Pipe Throughput",),
    "FMAHeavy": ("SM FMAHeavy Pipe Throughput",),
    "XU": ("SM XU Pipe Throughput",),
    "Uniform": ("SM Uniform Pipe Active",),
    "LSU": ("L1TEX LSU Data-Stage Throughput",),
    "TEX": ("L1TEX Texture Data-Stage Throughput",),
}

ACTIVITY = {
    "gr_active": ("GR Engine Active", "GR Active"),
    "sync_compute": ("Sync Compute in Flight",),
    "async_compute": ("Async Compute in Flight",),
    "sms_active": ("SMs Active",),
}
CLOCK = ("GPC Frequency", "GPC Clock Frequency")
WARPS = {
    "vtg": ("Vertex/Tess/Geometry Warps", "Vertex/Tess/Geometry Warps in Flight"),
    "ps": ("Pixel Warps", "Pixel Warps in Flight"),
    "cs_sync": ("Sync CS SM Warps", "Compute Warps in Flight"),
    "cs_async": ("Async CS SM Warps",),
}
REGISTERS = {
    "vtg": ("VTG Register Allocation",),
    "ps": ("Pixel Register Allocation",),
    "cs_sync": ("CS Register Allocation (Sync)",),
    "cs_async": ("CS Register Allocation (Async)",),
}
COUNTS = {
    "threads_cs_vtg": ("Threads Launched, CS+VTG",),
    "threads_ps": ("Threads Launched, Pixels with Coverage",),
    "threads_helper": ("Threads Launched, Pixel Helper Threads",),
    "warps_vtg": ("VTG Warps Launched",),
    "warps_ps": ("Pixel Warps Launched",),
    "warps_cs": ("Sync Compute Warps Launched",),
    "warps_cs_async": ("Async Compute Warps Launched",),
    "vram_bytes": ("VRAM Total Bandwidth",),
    "l2_bytes": ("VidL2 Sectors",),
}
PCT_SUBS = ("Throughput %", "Occupancy %", "Ratio %", "")
COUNT_SUBS = ("Threads", "Warps", "Bytes", "Total", "CTAs", "Pixels", "Primitives")


def split_metric(name: str) -> Tuple[str, str]:
    """``"SM Throughput [Throughput %]"`` -> (``SM Throughput``, ``Throughput %``)."""
    m = re.match(r"^(.*?)\s*\[(.*)\]\s*$", name)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return name.strip(), ""


# ------------------------------------------------------------------ inputs


@dataclass
class Stretch:
    queue: int
    list: str
    name: str
    kind: Optional[str]
    category: str
    pass_: Optional[str]
    programs: Tuple[Tuple[str, str], ...]
    calls: int
    start_ns: float  # on the analysis timeline (see Capture.to_ns)
    end_ns: float
    work: Dict[str, float]
    counters: Dict[str, float] = field(default_factory=dict)  # in-process range-profiler metrics

    @property
    def ms(self) -> float:
        return max(0.0, self.end_ns - self.start_ns) / 1e6

    @property
    def key(self) -> str:
        if self.programs:
            return " + ".join(f"{t} {h}" for t, h in self.programs)
        return self.name


@dataclass
class Capture:
    frame: int
    stretches: List[Stretch]
    utc_ns_of_first: Optional[float]  # UTC of t=0 on the stretch timeline
    notes: List[str] = field(default_factory=list)


def load_capture(path: str) -> Capture:
    with open(path) as f:
        d = json.load(f)
    if d.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: schema {d.get('schema')!r}, want {SCHEMA!r}")
    hz = [float(h) if h else 0.0 for h in d["hz"]]
    notes: List[str] = []

    # GPU ticks of each queue -> QPC, from the queue's calibration pairs.
    cal: Dict[int, Tuple[float, float, float]] = {}
    for c in d.get("calibration", []) or []:
        q = int(c["queue"])
        if c.get("when", "before") == "before" or q not in cal:
            cal[q] = (int(c["gpu_ticks"]), int(c["qpc"]), float(c["qpc_hz"]))
    clock = d.get("clock") or {}

    raw = []
    for run in d["runs"]:
        q = int(run["queue"])
        for s in run["stretches"]:
            raw.append((q, run.get("list", ""), s))
    if not raw:
        raise SystemExit(f"{path}: no stretches")

    # Card ticks and QPC values are large integers: keep them integer until
    # they are made relative, so float64 doesn't round them.
    base_tick = {q: min(int(s["start"]) for qq, _, s in raw if qq == q) for q in {q for q, _, _ in raw}}
    qpc_base = min((int(c[1]) for c in cal.values()), default=0)

    def tick_ns(q: int, t: int) -> Tuple[float, Optional[float]]:
        """(ns on the queue's own clock from its first stamp, ns on the QPC clock or None)."""
        h = hz[q] or hz[0]
        own = (t - base_tick[q]) * 1e9 / h
        if q in cal:
            g0, p0, phz = cal[q]
            return own, ((p0 - qpc_base) + (t - g0) * phz / h) * 1e9 / phz
        return own, None

    use_qpc = all(q in cal for q, _, _ in raw)
    if not use_qpc and len({q for q, _, _ in raw}) > 1:
        notes.append("no clock calibration for every queue: queues assumed to share one card clock")
    pts = []
    for q, lst, s in raw:
        a_own, a_qpc = tick_ns(q, int(s["start"]))
        b_own, b_qpc = tick_ns(q, int(s["end"]))
        pts.append((q, lst, s, a_qpc if use_qpc else a_own, b_qpc if use_qpc else b_own))
    t0 = min(p[3] for p in pts)

    utc0 = None
    if use_qpc and clock.get("qpc") is not None and clock.get("utc_ns") is not None:
        qpc_ns = (int(clock["qpc"]) - qpc_base) * 1e9 / float(clock["qpc_hz"])
        utc0 = float(clock["utc_ns"]) + (t0 - qpc_ns)
    elif clock.get("utc_ns") is None:
        notes.append("no QPC/UTC clock pair: frame identity in the counter stream rests on cross-correlation alone")

    out = []
    probe_ms = 0.0
    for q, lst, s, a, b in pts:
        if s.get("name", "").startswith("gpuprof:"):
            # the profiler's own work (e.g. indirect-argument read-back copies)
            probe_ms += (b - a) / 1e6
            continue
        out.append(
            Stretch(
                queue=q,
                list=lst,
                name=s.get("name", ""),
                kind=s.get("kind"),
                category=s.get("category") or "",
                pass_=s.get("pass"),
                programs=tuple((p[0], p[1]) for p in s.get("programs") or []),
                calls=int(s.get("calls") or 0),
                start_ns=a - t0,
                end_ns=b - t0,
                work={k: float(v) for k, v in (s.get("work") or {}).items() if isinstance(v, (int, float))},
                counters={k: float(v) for k, v in (s.get("counters") or {}).items() if isinstance(v, (int, float))},
            )
        )
    if probe_ms:
        notes.append(f"{probe_ms:.3f} ms of the profiler's own stretches (gpuprof: ...) left out of the rows")
    out.sort(key=lambda s: (s.start_ns, s.queue))
    return Capture(frame=int(d.get("frame", 0)), stretches=out, utc_ns_of_first=utc0, notes=notes)


@dataclass
class Series:
    t: List[float]  # sample end times, ns on the counter timeline
    v: List[float]


@dataclass
class Counters:
    series: Dict[Tuple[str, str], Series]
    period_ns: float
    utc_ns_of_zero: Optional[float]
    notes: List[str] = field(default_factory=list)

    def find(self, names: Sequence[str], subs: Sequence[str] = PCT_SUBS) -> Optional[Series]:
        for n in names:
            for sub in subs:
                s = self.series.get((n, sub))
                if s is not None:
                    return s
        return None


def wanted_names() -> set:
    out = set()
    for table in (UNITS, SUB_PIPES, ACTIVITY, WARPS, REGISTERS, COUNTS):
        for names in table.values():
            out.update(names)
    out.update(CLOCK)
    return out


def load_counters(path: str, utc_range: Optional[Tuple[float, float]] = None) -> Counters:
    """Read the counter series the model uses; ``utc_range`` limits the samples
    to a window (UTC ns) when the session's UTC start is known."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    want = wanted_names()
    names = {}
    for mid, name in db.execute("SELECT DISTINCT metricId, metricName FROM TARGET_INFO_GPU_METRICS"):
        k = split_metric(name)
        if k[0] in want:
            names[mid] = k
    utc0 = None
    try:
        r = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()
        if r and r[0]:
            utc0 = float(r[0])
    except sqlite3.Error:
        pass
    q = "SELECT timestamp, metricId, value FROM GPU_METRICS WHERE metricId IN (%s)" % ",".join(str(int(m)) for m in names) if names else "SELECT 0,0,0 WHERE 0"
    params: Tuple = ()
    if utc_range is not None and utc0 is not None and names:
        q += " AND timestamp BETWEEN ? AND ?"
        params = (utc_range[0] - utc0, utc_range[1] - utc0)
    q += " ORDER BY timestamp"
    rows: Dict[Tuple[str, str], Tuple[List[float], List[float]]] = {}
    for ts, mid, val in db.execute(q, params):
        k = names.get(mid)
        if k is None:
            continue
        t, v = rows.setdefault(k, ([], []))
        t.append(float(ts))
        v.append(float(val or 0.0))
    db.close()
    series = {k: Series(t, v) for k, (t, v) in rows.items()}
    notes = []
    period = 0.0
    if series:
        longest = max(series.values(), key=lambda s: len(s.t))
        gaps = [b - a for a, b in zip(longest.t, longest.t[1:]) if b > a]
        period = statistics.median(gaps) if gaps else 0.0
        big = sum(1 for g in gaps if g > 3 * period)
        if big:
            notes.append(f"{big} gaps longer than 3 sample periods in the counter stream (nsys 'Missing Data')")
    else:
        notes.append("no GPU_METRICS rows")
    return Counters(series=series, period_ns=period, utc_ns_of_zero=utc0, notes=notes)


def load_static(path: Optional[str]) -> Dict[str, Dict[str, float]]:
    """TSV keyed by program hash: console_insts, translated_insts, regs, ..."""
    if not path:
        return {}
    out: Dict[str, Dict[str, float]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            h = (row.get("hash") or "").strip().lower()
            if not h:
                continue
            vals = {}
            for k, v in row.items():
                if k == "hash" or v in (None, ""):
                    continue
                try:
                    vals[k] = float(v)
                except ValueError:
                    pass
            if "console_insts" not in vals and "total" in vals:
                vals["console_insts"] = vals["total"]
            out[h] = vals
    return out


def load_probe(path: Optional[str]) -> Dict[str, Dict[str, float]]:
    """blackwell-probe ``measure --json`` rows, keyed by the hash in the file name."""
    if not path:
        return {}
    with open(path) as f:
        d = json.load(f)
    rows = d.get("rows", d) if isinstance(d, dict) else d
    out: Dict[str, Dict[str, float]] = {}
    for r in rows:
        m = re.search(r"([0-9a-f]{16})", os.path.basename(r.get("file", "")))
        if not m:
            continue
        vals = {}
        for k in ("regs", "sass_instructions", "occupancy_pct", "warps_per_sm", "spill_bytes"):
            if r.get(k) is not None:
                vals[k] = float(r[k])
        out[m.group(1)] = vals
    return out


# --------------------------------------------------------------- alignment


def busy_mask(stretches: Sequence[Stretch], step: float, lo_i: int, hi_i: int, offset: float) -> List[float]:
    """Share of each counter sample interval lo_i..hi_i covered by any stretch.

    Sample i covers [i*step, (i+1)*step) on a timeline where a stretch at
    stretch time x sits at x + offset.
    """
    n = hi_i - lo_i
    cover = [0.0] * n
    spans = sorted((s.start_ns + offset, s.end_ns + offset) for s in stretches if s.end_ns > s.start_ns)
    merged: List[Tuple[float, float]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    for a, b in merged:
        i0 = max(lo_i, int(a // step))
        i1 = min(hi_i - 1, int(b // step))
        for i in range(i0, i1 + 1):
            lo, hi = i * step, (i + 1) * step
            cover[i - lo_i] += max(0.0, min(b, hi) - max(a, lo)) / step
    return [min(1.0, c) for c in cover]


def align(cap: Capture, ctr: Counters, window_ns: float = 40e6, guess_ns: Optional[float] = None) -> Dict[str, float]:
    """Offset (ns) to add to stretch times to land on the counter timeline.

    The coarse guess comes from the two UTC anchors (gpuprof's clock pair and
    nsys's session start); the fine offset maximises the correlation between
    the capture's busy mask and the engine-active counter within
    ``window_ns`` of it. Returns the offset and how sharp the peak is.
    """
    act = ctr.find(ACTIVITY["gr_active"]) or ctr.find(ACTIVITY["sms_active"])
    if act is None or not act.t:
        raise SystemExit("counters have no GR Engine Active / SMs Active series to align on")
    step = ctr.period_ns
    span = max(s.end_ns for s in cap.stretches)
    if guess_ns is None:
        if cap.utc_ns_of_first is not None and ctr.utc_ns_of_zero is not None:
            guess_ns = cap.utc_ns_of_first - ctr.utc_ns_of_zero
        else:
            guess_ns = None
    t_first = act.t[0] - step
    sig = [v / 100.0 for v in act.v]
    n = len(sig)
    mean_sig = sum(sig) / n

    def score(off: float) -> float:
        # Stretch time x lands at counter time x + off; sample i covers
        # (t_first + i*step, t_first + (i+1)*step].
        lo = max(0, int((off - t_first) // step) - 2)
        hi = min(n, int((off - t_first + span) // step) + 3)
        if hi - lo < 4:
            return -1.0
        xs = busy_mask(cap.stretches, step, lo, hi, off - t_first)
        ys = sig[lo:hi]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        sxx = math.sqrt(sum((a - mx) ** 2 for a in xs))
        syy = math.sqrt(sum((b - my) ** 2 for b in ys))
        return sxy / (sxx * syy) if sxx > 0 and syy > 0 else -1.0

    if guess_ns is not None:
        lo_off, hi_off = guess_ns - window_ns, guess_ns + window_ns
    else:
        lo_off, hi_off = t_first, act.t[-1] - span
    coarse = max(step, (hi_off - lo_off) / 4000.0)
    scores = []
    off = lo_off
    while off <= hi_off:
        scores.append((score(off), off))
        off += coarse
    # Local maxima. Consecutive frames of a game look alike, so several
    # peaks can score nearly the same: among those within `tie` of the best,
    # take the one nearest the UTC guess (the capture's own frame).
    peaks = [scores[i] for i in range(len(scores)) if scores[i][0] >= scores[max(0, i - 1)][0] and scores[i][0] >= scores[min(len(scores) - 1, i + 1)][0]]
    top = max(p[0] for p in peaks)
    tie = 0.02
    near = [p for p in peaks if p[0] >= top - tie]
    if guess_ns is not None:
        best = min(near, key=lambda p: abs(p[1] - guess_ns))
    else:
        best = max(near)
    ambiguous = guess_ns is None and len([p for p in near if abs(p[1] - best[1]) > 5e6]) > 0
    s0, o0 = best
    fine = step / 10.0
    for k in range(-int(2 * coarse / fine), int(2 * coarse / fine) + 1):
        o = o0 + k * fine
        sc = score(o)
        if sc > best[0]:
            best = (sc, o)
    others = [sc for sc, o in scores if abs(o - best[1]) > 5e6]
    second = max(others) if others else float("nan")
    return {
        "offset_ns": best[1],
        "corr": best[0],
        "second_corr": second,
        "guess_ns": guess_ns if guess_ns is not None else float("nan"),
        "guess_error_ns": (best[1] - guess_ns) if guess_ns is not None else float("nan"),
        "mean_activity": mean_sig,
        "ambiguous": ambiguous,
    }


# ------------------------------------------------------------- attribution


@dataclass
class Attributed:
    """Counter values over one stretch: time-weighted means and apportioned sums."""

    pct: Dict[str, float]
    sums: Dict[str, float]
    samples: float  # sample-equivalents covering the stretch
    overlap: float  # share of the stretch's time other stretches also ran


def overlaps(stretches: Sequence[Stretch]) -> List[float]:
    """For each stretch, the share of its time another queue's stretch overlapped."""
    by_q: Dict[int, List[Stretch]] = {}
    for s in stretches:
        by_q.setdefault(s.queue, []).append(s)
    out = []
    for s in stretches:
        tot = 0.0
        for q, lst in by_q.items():
            if q == s.queue:
                continue
            for o in lst:
                tot += max(0.0, min(s.end_ns, o.end_ns) - max(s.start_ns, o.start_ns))
        d = s.end_ns - s.start_ns
        out.append(min(1.0, tot / d) if d > 0 else 0.0)
    return out


# In-process range-profiler metric bases (Nsight Perf SDK names) -> our keys.
RANGE_PCT = [
    ("sm__throughput", "unit:SM"),
    ("sm__inst_executed_pipe_", "unit:SM"),
    ("sm__pipe_", "unit:SM"),
    ("l1tex__", "unit:L1TEX"),
    ("lts__", "unit:L2"),
    ("sm__inst_executed", "unit:SM issue"),
    ("l1tex__throughput", "unit:L1TEX"),
    ("lts__throughput", "unit:L2"),
    ("dram__throughput", "unit:VRAM"),
    ("rtcore__", "unit:RT core"),
    ("rop__throughput", "unit:Screen pipe"),
    ("crop__throughput", "unit:Screen pipe"),
    ("zrop__throughput", "unit:Screen pipe"),
    ("raster__throughput", "unit:Screen pipe"),
    ("stri__throughput", "unit:Screen pipe"),
    ("prop__throughput", "unit:Screen pipe"),
    ("vaf__throughput", "unit:World pipe"),
    ("pda__throughput", "unit:World pipe"),
    ("pes__throughput", "unit:World pipe"),
    ("vpc__throughput", "unit:World pipe"),
    ("sm__warps_active", "warps:all"),
    ("tpc__warps_active", "warps:all"),
    ("sm__cycles_active", "act:sms_active"),
    ("gr__cycles_active", "act:gr_active"),
]
RANGE_SUM = [
    ("smsp__threads_launched", "threads_cs_vtg"),
    ("sm__threads_launched", "threads_cs_vtg"),
    ("smsp__inst_executed", "inst_executed"),
    ("sm__inst_executed", "inst_executed"),
    ("dram__bytes", "vram_bytes"),
    ("sm__inst_executed_pipe_uniform", "inst_uniform"),
    ("smsp__thread_inst_executed", "thread_inst_executed"),
]


def attribute_inline(cap: Capture) -> Optional[List[Attributed]]:
    """Counters the capture measured per range in-process (no alignment)."""
    if not any(s.counters for s in cap.stretches):
        return None
    out = []
    for s in cap.stretches:
        pct: Dict[str, float] = {}
        sums: Dict[str, float] = {}
        for name, v in s.counters.items():
            base = name.split(".", 1)[0]
            if "pct_of_peak" in name:
                for b, key in RANGE_PCT:
                    if base.startswith(b):
                        pct[key] = max(pct.get(key, 0.0), v)
                        break
            elif name.startswith("smsp__thread_inst_executed_per_inst_executed"):
                pct["lanes:active_per_warp_inst"] = v
            elif name.endswith(".sum"):
                for b, key in RANGE_SUM:
                    if base == b:
                        sums.setdefault(key, v)
                        break
        out.append(Attributed(pct=pct, sums=sums, samples=100.0 if s.counters else 0.0, overlap=0.0))
    return out


def attribute(cap: Capture, ctr: Counters, offset_ns: float) -> List[Attributed]:
    step = ctr.period_ns
    wanted_pct: Dict[str, Series] = {}
    for unit, names in UNITS.items():
        s = ctr.find(names, ("Throughput %", ""))
        if s:
            wanted_pct["unit:" + unit] = s
    for p, names in SUB_PIPES.items():
        s = ctr.find(names, ("Throughput %", ""))
        if s:
            wanted_pct["pipe:" + p] = s
    for a, names in ACTIVITY.items():
        s = ctr.find(names, ("Throughput %", ""))
        if s:
            wanted_pct["act:" + a] = s
    for w, names in WARPS.items():
        s = ctr.find(names, ("Occupancy %",))
        if s:
            wanted_pct["warps:" + w] = s
    for r, names in REGISTERS.items():
        s = ctr.find(names, ("Occupancy %",))
        if s:
            wanted_pct["regs:" + r] = s
    clk = ctr.find(CLOCK, ("MHz",))
    if clk:
        wanted_pct["clock_mhz"] = clk
    wanted_sum: Dict[str, Series] = {}
    for c, names in COUNTS.items():
        s = ctr.find(names, COUNT_SUBS)
        if s:
            wanted_sum[c] = s

    # How many stretches share each sample (to apportion summed counts).
    ov = overlaps(cap.stretches)
    out = []
    for s, o in zip(cap.stretches, ov):
        a, b = s.start_ns + offset_ns, s.end_ns + offset_ns
        pct: Dict[str, float] = {}
        sums: Dict[str, float] = {}
        weight_total = 0.0
        for key, ser in list(wanted_pct.items()) + list(wanted_sum.items()):
            # sample i covers (t[i]-step, t[i]]
            i = bisect.bisect_right(ser.t, a)
            acc = 0.0
            wsum = 0.0
            while i < len(ser.t):
                hi = ser.t[i]
                lo = hi - step
                if lo >= b:
                    break
                w = max(0.0, min(b, hi) - max(a, lo)) / step
                acc += w * ser.v[i]
                wsum += w
                i += 1
            if key in wanted_sum:
                # the sample's count belongs to everything running in it;
                # split by time share when another queue overlapped.
                sums[key] = acc * (1.0 - 0.5 * o)
            elif wsum > 0:
                pct[key] = acc / wsum
            weight_total = max(weight_total, wsum)
        out.append(Attributed(pct=pct, sums=sums, samples=weight_total, overlap=o))
    return out


# ------------------------------------------------------------------- model


@dataclass
class Row:
    key: str
    kind: str
    programs: Tuple[Tuple[str, str], ...]
    calls: int = 0
    stretches: int = 0
    ms: float = 0.0
    samples: float = 0.0
    overlap_ms: float = 0.0
    pct: Dict[str, float] = field(default_factory=dict)  # ms-weighted
    sums: Dict[str, float] = field(default_factory=dict)
    work: Dict[str, float] = field(default_factory=dict)
    # derived
    limiter: str = ""
    top_unit: str = ""
    top_pct: float = float("nan")
    occupancy_pct: float = float("nan")
    expansion: float = float("nan")
    expansion_source: str = ""
    issue_ms: float = float("nan")  # measured: SM issue % x time
    native_issue_ms: float = float("nan")  # estimate: console insts x warps / peak issue
    hw_sol_ms: float = float("nan")
    native_sol_ms: float = float("nan")
    gap_ms: float = float("nan")
    gap_efficiency_ms: float = float("nan")
    gap_translation_ms: float = float("nan")
    confidence: str = ""
    causes: Dict[str, float] = field(default_factory=dict)  # estimate: ms of gap per cause
    notes: List[str] = field(default_factory=list)


def stage_of(kind: Optional[str]) -> str:
    return kind or "other"


def aggregate(cap: Capture, att: Optional[List[Attributed]]) -> List[Row]:
    rows: Dict[str, Row] = {}
    for i, s in enumerate(cap.stretches):
        r = rows.get(s.key)
        if r is None:
            r = rows[s.key] = Row(key=s.key, kind=stage_of(s.kind) if s.programs else (s.category or "other"), programs=s.programs)
        ms = s.ms
        # Under the range profiler each range ran isolated (wait-for-idle);
        # its own duration is the one its percentages are of.
        dur = s.counters.get("gpu__time_duration.sum")
        if dur:
            ms = dur / 1e6
            r.notes.append("ms from gpu__time_duration (isolated range)") if "ms from gpu__time_duration (isolated range)" not in r.notes else None
        r.calls += s.calls
        r.stretches += 1
        r.ms += ms
        for k, v in s.work.items():
            r.work[k] = r.work.get(k, 0.0) + v
        if att is not None:
            a = att[i]
            r.samples += a.samples
            r.overlap_ms += a.overlap * ms
            for k, v in a.pct.items():
                r.pct[k] = r.pct.get(k, 0.0) + v * ms
            for k, v in a.sums.items():
                r.sums[k] = r.sums.get(k, 0.0) + v
    for r in rows.values():
        if r.ms > 0:
            r.pct = {k: v / r.ms for k, v in r.pct.items()}
    return list(rows.values())


def merge_counters(rows: List[Row], others: List[Capture]) -> None:
    """Fill each row's counters from later captures (rotated counter groups),
    weighting each capture's value by that pipeline's ms in it."""
    acc: Dict[str, Dict[str, List[float]]] = {}
    sums: Dict[str, Dict[str, float]] = {}
    for c in others:
        att = attribute_inline(c)
        if att is None:
            continue
        for r in aggregate(c, att):
            for k, v in r.pct.items():
                a = acc.setdefault(r.key, {}).setdefault(k, [0.0, 0.0])
                a[0] += v * r.ms
                a[1] += r.ms
            for k, v in r.sums.items():
                sums.setdefault(r.key, {}).setdefault(k, v)
    for r in rows:
        for k, (num, den) in acc.get(r.key, {}).items():
            if k not in r.pct and den > 0:
                r.pct[k] = num / den
        for k, v in sums.get(r.key, {}).items():
            r.sums.setdefault(k, v)
        if r.key in acc:
            r.samples = max(r.samples, 100.0)


def expansion_for(r: Row, static: Dict[str, Dict[str, float]], probe: Dict[str, Dict[str, float]]) -> Tuple[float, str]:
    """Translated / native instruction ratio of a pipeline's programs, time-agnostic.

    Uses the program the instructions run in (cs, or ms/vs + ps summed).
    """
    num = den = 0.0
    srcs = set()
    for tag, h in r.programs:
        st = static.get(h.lower(), {})
        native = st.get("console_insts")
        trans = st.get("translated_insts")
        if trans is None and h.lower() in probe and "sass_instructions" in probe[h.lower()]:
            trans = probe[h.lower()]["sass_instructions"]
            srcs.add("sass")
        elif trans is not None:
            srcs.add("static")
        if native and trans:
            num += trans
            den += native
    if den > 0:
        return num / den, "+".join(sorted(srcs))
    return float("nan"), ""


STAGE_THREADS = {
    # program tag -> where its launched threads come from: gpuprof work, else counters
    "cs": ("threads", "threads_cs_vtg"),
    "ms": (None, "threads_cs_vtg"),
    "as": (None, "threads_cs_vtg"),
    "vs": (None, "threads_cs_vtg"),
    "ps": (None, "threads_ps"),
}


def native_issue_ms(r: Row, static: Dict[str, Dict[str, float]], args) -> float:
    """Estimated native SM issue time: each program's console instruction
    count, one NVIDIA instruction per console instruction, per warp of the
    threads actually launched, at the card's peak issue rate (4 per SM per
    clock). Static counts: loops make it a lower bound."""
    clock_mhz = r.pct.get("clock_mhz") or args.clock_mhz
    if clock_mhz > 1e5:  # exported in Hz despite the label
        clock_mhz /= 1e6
    peak = args.sms * 4 * clock_mhz * 1e6  # warp-instructions per second
    total = 0.0
    for tag, h in r.programs:
        st = static.get(h.lower())
        if not st or "console_insts" not in st:
            return float("nan")
        own, ctr_key = STAGE_THREADS.get(tag, (None, None))
        threads = None
        if own and r.work.get(own):
            threads = r.work[own]
        elif ctr_key and r.sums.get(ctr_key):
            threads = r.sums[ctr_key]
            if tag in ("ms", "as", "vs") and any(t == "cs" for t, _ in r.programs):
                return float("nan")
        if not threads:
            return float("nan")
        total += threads / 32.0 * st["console_insts"]
    return total / peak * 1e3 if total else float("nan")


def model(rows: List[Row], static, probe, args) -> None:
    for r in rows:
        units = {k[5:]: v for k, v in r.pct.items() if k.startswith("unit:")}
        if units:
            top = max(units, key=units.get)
            r.top_unit, r.top_pct = top, units[top]
        warps = [v for k, v in r.pct.items() if k.startswith("warps:")]
        if warps:
            r.occupancy_pct = sum(warps)
        regs = max((v for k, v in r.pct.items() if k.startswith("regs:")), default=float("nan"))
        act = r.pct.get("act:gr_active", r.pct.get("act:sms_active", float("nan")))

        r.expansion, r.expansion_source = expansion_for(r, static, probe)
        if not math.isnan(r.expansion) and r.expansion <= 0:
            r.expansion = float("nan")

        # Limiter class (heuristic thresholds; see README).
        if not units:
            r.limiter = "no counters"
        elif r.top_pct >= args.bound_pct:
            r.limiter = f"{r.top_unit} throughput"
        elif not math.isnan(act) and act < args.idle_pct:
            r.limiter = "underfill / idle (launch, barriers, sync)"
        elif not math.isnan(r.occupancy_pct) and r.occupancy_pct < args.low_occ_pct:
            r.limiter = "occupancy: registers" if (not math.isnan(regs) and regs >= args.regs_full_pct) else "occupancy: few warps launched"
        else:
            r.limiter = "latency (warps resident, units idle)"

        native_issue = native_issue_ms(r, static, args)
        r.native_issue_ms = native_issue
        if units:
            hw = max(units.values()) / 100.0 * r.ms
            if "SM issue" in units:
                r.issue_ms = units["SM issue"] / 100.0 * r.ms
            parts = {}
            for u, p in units.items():
                w = p / 100.0 * r.ms
                if u in INSTRUCTION_UNITS:
                    if not math.isnan(native_issue):
                        # The native program issues its own instruction count;
                        # SM throughput (pipes) scales with the same ratio.
                        if not math.isnan(r.issue_ms) and r.issue_ms > 0:
                            w *= min(1.0, native_issue / r.issue_ms)
                        elif u == "SM issue":
                            w = native_issue
                    elif not math.isnan(r.expansion):
                        w /= r.expansion
                parts[u] = w
            if not math.isnan(native_issue):
                r.native_issue_ms = native_issue
                clock_mhz = r.pct.get("clock_mhz") or args.clock_mhz
                if clock_mhz > 1e5:
                    clock_mhz /= 1e6
                if r.sums.get("inst_executed"):
                    measured_issue = r.sums["inst_executed"] / (args.sms * 4 * clock_mhz * 1e6) * 1e3
                    r.expansion = measured_issue / native_issue
                    r.expansion_source = "dynamic: sm__inst_executed / (console insts x warps)"
                elif not math.isnan(r.issue_ms) and native_issue > 0:
                    r.expansion = r.issue_ms / native_issue
                    r.expansion_source = "dynamic: measured issue / (console insts x warps)"
            native = max(parts.values())
            if args.launch_floor_us > 0:
                native = max(native, r.calls * args.launch_floor_us / 1000.0)
            r.hw_sol_ms = hw
            r.native_sol_ms = native
            r.gap_ms = r.ms - native
            r.gap_efficiency_ms = r.ms - hw
            r.gap_translation_ms = hw - native
            if math.isnan(r.expansion):
                r.notes.append("no expansion ratio: native = hw speed of light")
            elif r.expansion < 1.0:
                r.notes.append("expansion < 1: console count is static (loops run more), so native issue is a lower bound")
        n = r.samples
        r.confidence = "high" if n >= 20 else "medium" if n >= 4 else "low"
        if r.ms > 0 and r.overlap_ms / r.ms > 0.25:
            r.confidence = "low"
            r.notes.append(f"{100 * r.overlap_ms / r.ms:.0f}% of its time overlapped another queue: counters are shared")


# ------------------------------------------------------------------ output


def fmt(v: float, nd: int = 3) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


CODE_CAUSES = {
    # translation gap -> code causes, by the translator's own instruction roles
    "legacy-mul guards": ("role_legacy_mul_guard",),
    "descriptor chains": ("role_descriptor_handle", "role_table_page_read", "role_address_check"),
    "wave/lane emulation": ("role_exec_guard", "role_lane_pairing_wave64", "role_cross_lane_emulation", "role_old_value_merge"),
    "other scaffolding": ("role_join_phi", "role_format_decode", "role_f16_rounding", "role_exact_semantics_emulation",
                          "role_bitcast", "role_io", "role_spill", "role_control", "role_loop_limit", "role_other", "role_opt_created"),
}


def load_attrib(path: Optional[str]) -> Dict[str, Dict[str, float]]:
    """Per-program translator role counts (decomp-census CSV with a hash column)."""
    if not path:
        return {}
    out: Dict[str, Dict[str, float]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            h = (row.get("hash") or "").strip().lower()
            if not h:
                continue
            vals = {}
            for k, v in row.items():
                try:
                    vals[k] = float(v)
                except (TypeError, ValueError):
                    pass
            out[h] = vals
    return out


def attribute_causes(rows: List[Row], attrib: Dict[str, Dict[str, float]]) -> None:
    """Split each row's gap into causes (ESTIMATE).

    Efficiency part (ms - hw SOL) goes by limiter class. Translation part
    (hw SOL - native SOL) goes by the program's translated-instruction roles:
    the scaffolding roles name their cause, and the core instructions that
    came from scalar (SALU/SMEM) console ops are 'scalar made per-lane'; the
    core instructions from vector/memory ops count as native work and carry
    none of the gap.
    """
    for r in rows:
        if math.isnan(r.gap_ms):
            continue
        eff = max(0.0, r.gap_efficiency_ms)
        lim = r.limiter
        if lim.startswith("occupancy: registers"):
            r.causes["register pressure (occupancy)"] = eff
        elif lim.startswith("occupancy"):
            r.causes["few warps / small launches"] = eff
        elif lim.startswith("underfill"):
            r.causes["tail / barriers / launch overhead"] = eff
        elif lim.startswith("latency"):
            r.causes["latency (memory or dependency stalls)"] = eff
        else:
            r.causes["headroom under the bound unit"] = eff
        tr = max(0.0, r.gap_translation_ms)
        if tr <= 0:
            continue
        counts: Dict[str, float] = {}
        found = False
        for _, h in r.programs:
            a = attrib.get(h.lower())
            if not a:
                continue
            found = True
            for cause, cols in CODE_CAUSES.items():
                counts[cause] = counts.get(cause, 0.0) + sum(a.get(c, 0.0) for c in cols)
            core = a.get("role_core", 0.0)
            tot_from = sum(a.get(k, 0.0) for k in ("from_salu", "from_smem", "from_valu", "from_vmem", "from_ds", "from_other"))
            scalar = (a.get("from_salu", 0.0) + a.get("from_smem", 0.0)) / tot_from if tot_from else 0.0
            counts["scalar made per-lane"] = counts.get("scalar made per-lane", 0.0) + core * scalar
        tot = sum(counts.values())
        if not found or tot <= 0:
            r.causes["translation (unattributed: no role data)"] = tr
            continue
        for cause, n in counts.items():
            if n > 0:
                r.causes[cause] = r.causes.get(cause, 0.0) + tr * n / tot


def render_md(cap: Capture, rows: List[Row], al: Optional[Dict[str, float]], ctr: Optional[Counters], args, top: int) -> str:
    total = sum(r.ms for r in rows)
    o = []
    o.append(f"# Speed-of-light report, frame {cap.frame}\n")
    o.append(f"- Measured: {total:.3f} ms in {len(cap.stretches)} stretches, {len(rows)} pipelines/works.")
    if al:
        o.append(
            f"- Counter alignment: corr {al['corr']:.3f} (next-best peak >5 ms away {fmt(al['second_corr'])}); "
            f"UTC guess off by {fmt(al['guess_error_ns'] / 1e6)} ms; sample period {ctr.period_ns / 1e3:.2f} µs."
        )
    if al and al.get("ambiguous"):
        o.append("- WARNING: several frames match the capture equally and there is no UTC anchor; the counters may come from a neighbouring frame.")
    for n in cap.notes + (ctr.notes if ctr else []):
        o.append(f"- Note: {n}")
    gap_total = sum(r.gap_ms for r in rows if not math.isnan(r.gap_ms))
    if any(not math.isnan(r.gap_ms) for r in rows):
        eff = sum(r.gap_efficiency_ms for r in rows if not math.isnan(r.gap_efficiency_ms))
        tr = sum(r.gap_translation_ms for r in rows if not math.isnan(r.gap_translation_ms))
        o.append(f"- Gap to native speed of light (estimate): {gap_total:.3f} ms = {eff:.3f} efficiency + {tr:.3f} translation.")
    o.append("")
    o.append("Measured: ms, calls, counter %. Estimated: hw SOL, native SOL, gaps, limiter class.\n")
    o.append("| # | pipeline | kind | calls | ms | limiter | top unit % | occ % | expand | nat ALU | hw SOL | native SOL | gap | eff | transl | conf |")
    o.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    ranked = sorted(rows, key=lambda r: (-(r.gap_ms if not math.isnan(r.gap_ms) else r.ms)))
    for i, r in enumerate(ranked[:top], 1):
        tu = f"{r.top_unit} {r.top_pct:.0f}" if r.top_unit else "–"
        o.append(
            f"| {i} | `{r.key}` | {r.kind} | {r.calls} | {r.ms:.3f} | {r.limiter} | {tu} | {fmt(r.occupancy_pct, 0)} | "
            f"{fmt(r.expansion, 2)} | {fmt(r.native_issue_ms)} | {fmt(r.hw_sol_ms)} | {fmt(r.native_sol_ms)} | {fmt(r.gap_ms)} | "
            f"{fmt(r.gap_efficiency_ms)} | {fmt(r.gap_translation_ms)} | {r.confidence} |"
        )
    kinds: Dict[str, List[float]] = {}
    for r in rows:
        k = kinds.setdefault(r.kind, [0.0, 0.0, 0.0, 0])
        k[0] += r.ms
        k[1] += r.hw_sol_ms if not math.isnan(r.hw_sol_ms) else 0.0
        k[2] += r.native_sol_ms if not math.isnan(r.native_sol_ms) else 0.0
        k[3] += r.calls
    o.append("\n## By kind\n")
    o.append("| kind | calls | ms | hw SOL | native SOL |")
    o.append("|---|---|---|---|---|")
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1][0]):
        o.append(f"| {k} | {v[3]} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} |")
    causes: Dict[str, float] = {}
    for r in rows:
        for k, v in r.causes.items():
            causes[k] = causes.get(k, 0.0) + v
    if causes:
        o.append("\n## Gap by cause (ESTIMATE: efficiency part by limiter class, translation part by translator roles)\n")
        o.append("| cause | ms |")
        o.append("|---|---|")
        for k, v in sorted(causes.items(), key=lambda kv: -kv[1]):
            o.append(f"| {k} | {v:.3f} |")
    lim: Dict[str, float] = {}
    for r in rows:
        if r.limiter:
            lim[r.limiter] = lim.get(r.limiter, 0.0) + (r.gap_ms if not math.isnan(r.gap_ms) else 0.0)
    if lim:
        o.append("\n## Gap by limiter class\n")
        o.append("| limiter | gap ms |")
        o.append("|---|---|")
        for k, v in sorted(lim.items(), key=lambda kv: -kv[1]):
            o.append(f"| {k} | {v:.3f} |")
    return "\n".join(o) + "\n"


def row_dict(r: Row) -> dict:
    return {
        "key": r.key,
        "kind": r.kind,
        "programs": [list(p) for p in r.programs],
        "calls": r.calls,
        "stretches": r.stretches,
        "ms": r.ms,
        "limiter": r.limiter,
        "top_unit": r.top_unit,
        "top_pct": None if math.isnan(r.top_pct) else r.top_pct,
        "occupancy_pct": None if math.isnan(r.occupancy_pct) else r.occupancy_pct,
        "expansion": None if math.isnan(r.expansion) else r.expansion,
        "expansion_source": r.expansion_source,
        "issue_ms": None if math.isnan(r.issue_ms) else r.issue_ms,
        "native_issue_ms": None if math.isnan(r.native_issue_ms) else r.native_issue_ms,
        "hw_sol_ms": None if math.isnan(r.hw_sol_ms) else r.hw_sol_ms,
        "native_sol_ms": None if math.isnan(r.native_sol_ms) else r.native_sol_ms,
        "gap_ms": None if math.isnan(r.gap_ms) else r.gap_ms,
        "gap_efficiency_ms": None if math.isnan(r.gap_efficiency_ms) else r.gap_efficiency_ms,
        "gap_translation_ms": None if math.isnan(r.gap_translation_ms) else r.gap_translation_ms,
        "samples": r.samples,
        "confidence": r.confidence,
        "counters": r.pct,
        "counts": r.sums,
        "work": r.work,
        "causes": r.causes,
        "notes": r.notes,
    }


def run(argv: Optional[Sequence[str]] = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gpuprof", required=True, nargs="+", help="gpu-profile-*.json (schema larp-gpuprof-1); several captures with rotated counter groups are merged per pipeline, the first gives the times")
    p.add_argument("--nsys", help="nsys export -t sqlite of the GPU-metrics report taken during the capture")
    p.add_argument("--static", help="TSV: hash, console_insts, translated_insts[, regs]")
    p.add_argument("--probe", help="blackwell-probe measure --json output")
    p.add_argument("--attrib", help="decomp-census per-shader CSV with hash + role_* (+ from_*) columns")
    p.add_argument("--out", default="sol-report", help="output prefix (.md, .json, .csv)")
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--offset-ns", type=float, help="skip alignment and use this offset")
    p.add_argument("--window-ms", type=float, default=40.0, help="alignment search half-window around the UTC guess")
    p.add_argument("--bound-pct", type=float, default=60.0, help="a unit at or above this %% of peak is the limiter")
    p.add_argument("--idle-pct", type=float, default=50.0, help="engine active below this %% => underfill/idle")
    p.add_argument("--low-occ-pct", type=float, default=25.0, help="warp occupancy below this %% => occupancy-bound")
    p.add_argument("--regs-full-pct", type=float, default=70.0, help="register file allocated at or above this %% => register-limited")
    p.add_argument("--sms", type=int, default=70, help="SM count (RTX 5070 Ti: 70)")
    p.add_argument("--clock-mhz", type=float, default=2452.0, help="GPC clock when the counters lack it")
    p.add_argument("--launch-floor-us", type=float, default=0.0, help="per-call floor for the native estimate (0 = none)")
    args = p.parse_args(argv)

    caps = [load_capture(g) for g in args.gpuprof]
    cap = caps[0]
    ctr = None
    if args.nsys:
        rng = None
        if cap.utc_ns_of_first is not None:
            span = max(x.end_ns for x in cap.stretches)
            pad = args.window_ms * 1e6 + 50e6
            rng = (cap.utc_ns_of_first - pad, cap.utc_ns_of_first + span + pad)
        ctr = load_counters(args.nsys, rng)
    al = None
    att = None
    if ctr is not None:
        if args.offset_ns is not None:
            al = {"offset_ns": args.offset_ns, "corr": float("nan"), "second_corr": float("nan"), "guess_ns": float("nan"), "guess_error_ns": float("nan"), "mean_activity": float("nan"), "ambiguous": False}
        else:
            al = align(cap, ctr, window_ns=args.window_ms * 1e6)
        att = attribute(cap, ctr, al["offset_ns"])
    if att is None:
        att = attribute_inline(cap)
        if att is not None:
            al = None
    rows = aggregate(cap, att)
    if len(caps) > 1:
        merge_counters(rows, caps[1:])
        cap.notes.append(f"counters merged per pipeline across {len(caps)} captures (different frames): cross-frame estimate")
    model(rows, load_static(args.static), load_probe(args.probe), args)
    attribute_causes(rows, load_attrib(args.attrib))
    rows.sort(key=lambda r: -(r.gap_ms if not math.isnan(r.gap_ms) else r.ms))

    md = render_md(cap, rows, al, ctr, args, args.top)
    result = {
        "schema": "larp-sol-1",
        "frame": cap.frame,
        "alignment": al,
        "notes": cap.notes + (ctr.notes if ctr else []),
        "rows": [row_dict(r) for r in rows],
    }
    with open(args.out + ".md", "w") as f:
        f.write(md)
    with open(args.out + ".json", "w") as f:
        json.dump(result, f, indent=1, default=lambda x: None)
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["rank", "key", "kind", "calls", "ms", "limiter", "top_unit", "top_pct", "occupancy_pct", "expansion", "hw_sol_ms", "native_sol_ms", "gap_ms", "gap_efficiency_ms", "gap_translation_ms", "confidence"]
        w.writerow(cols)
        for i, r in enumerate(rows, 1):
            d = row_dict(r)
            d["rank"] = i
            w.writerow([d[c] for c in cols])
    return result


if __name__ == "__main__":
    run()
