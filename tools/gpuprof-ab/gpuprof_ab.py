#!/usr/bin/env python3
"""A/B two sets of gpuprof captures (schema larp-gpuprof-1).

Each arm is one or more `gpu-profile-<frame>.json` files (or folders holding
them). Stretch times are summed per capture by pass name and by pipeline key,
then compared arm against arm: mean delta (B - A) with a Welch 95% interval
when both arms have at least two captures. Every capture also gets the
provenance verdict of `gpuprof::provenance::Summary` (HOME-2973): the parts
the JSON carries are recomputed here, and the mid-window part (pipelines
created or swapped in the retrospective window), which the JSON does not
carry, is read from the matching text report beside it.

    python3 gpuprof_ab.py -a A1.json A2.json -b B1.json B2.json --name "C3 mesh->VS"
    python3 gpuprof_ab.py A.json B.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "larp-gpuprof-1"
QUEUES = ("direct", "compute")
# The profiler's own work during a capture, not the title's.
OWN_PREFIX = "gpuprof:"
HEADER = re.compile(r"^=== gpu_profile: one-frame GPU timestamp capture \(frame (\d+)\) ===$")
PROV = re.compile(
    r"^provenance: .*; mid-window created=(\d+) swapped=(\d+) \[(VALID|INVALID(?::.*)?)\]$"
)
# Two-sided 97.5% Student t quantiles, df 1..30.
T975 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]


class CaptureError(Exception):
    pass


@dataclass
class Provenance:
    verdict: str  # VALID, INVALID or UNPROVEN
    reasons: list[str]
    new_calls: int
    total_calls: int
    new_ms: float
    total_ms: float
    text_report: str | None


@dataclass
class Capture:
    path: Path
    frame: int
    label: str | None
    wall_utc: str | None
    busy_ms: list[float]
    measured_ms: float
    own_ms: float
    categories: dict[str, float] = field(default_factory=dict)
    passes: dict[str, list[float]] = field(default_factory=dict)  # name -> [ms, calls, runs]
    pipelines: dict[str, list[float]] = field(default_factory=dict)  # key -> [ms, calls]
    provenance: Provenance | None = None


def programs_text(programs) -> str:
    return " + ".join(f"{tag} {h}" for tag, h in programs)


def union_ticks(spans) -> int:
    total, reach = 0, 0
    for a, b in sorted(s for s in spans if s[1] > s[0]):
        a = max(a, reach)
        if b > a:
            total += b - a
            reach = b
    return total


def find_text_report(path: Path, frame: int) -> tuple[Path, re.Match] | None:
    """The text report beside `path` whose capture header names `frame`."""
    candidates = [path.with_suffix(".txt"), path.parent / f"gpu-profile-{frame}.txt"]
    others = sorted(path.parent.glob("*.txt")) + sorted(path.parent.glob("*.log"))
    candidates += [p for p in others if p not in candidates]
    for txt in candidates:
        if not txt.is_file():
            continue
        in_frame = False
        with txt.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\r\n")
                h = HEADER.match(line)
                if h:
                    in_frame = int(h.group(1)) == frame
                    continue
                if in_frame:
                    m = PROV.match(line)
                    if m:
                        return txt, m
    return None


def provenance(d: dict, path: Path, frame: int, text: bool) -> Provenance:
    """`gpuprof::provenance::Summary::reasons`, from the JSON plus the text report."""
    hz = d["hz"]
    new_calls = total_calls = 0
    new_ms = total_ms = mixed_ms = 0.0
    fallback: dict[str, list[float]] = {}
    for run in d["runs"]:
        q_hz = hz[min(run["queue"], 1)] or 1
        for s in run["stretches"]:
            if s.get("kind") is None:
                continue
            t = (s["end"] - s["start"]) * 1e3 / q_hz if s["end"] > s["start"] else 0.0
            calls = int(s.get("calls") or 0)
            old = min(sum(int(n) for _, n in s.get("fallback") or []), calls)
            total_calls += calls
            new_calls += calls - old
            total_ms += t
            gen = s.get("generation")
            if gen == "new-gen" and old == 0:
                new_ms += t
            elif gen != "fallback-old-gen":
                mixed_ms += t
            if gen == "fallback-old-gen":
                own = programs_text(s["programs"]) if s.get("programs") else s["name"]
                fallback.setdefault(own, [0, 0.0])[1] += t
            for programs, n in s.get("fallback") or []:
                fallback.setdefault(programs, [0, 0.0])[0] += int(n)
    why = []
    if total_calls == 0:
        why.append("no draws or dispatches captured")
    if fallback:
        top = sorted(fallback.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))
        named = ", ".join(f"{k} ({c} calls, {ms:.3f} ms)" for k, (c, ms) in top[:3])
        more = f" (+{len(top) - 3} more)" if len(top) > 3 else ""
        why.append(f"{len(top)} fallback pipelines: {named}{more}")
    elif new_calls != total_calls:
        why.append(f"{total_calls - new_calls} calls not on new-gen")
    if mixed_ms > 0:
        why.append(f"{mixed_ms:.3f} ms in stretches not wholly new-gen")
    if d.get("marks_dropped", 0) or d.get("lists_missing", 0):
        why.append(
            f"incomplete capture (marks dropped {d.get('marks_dropped', 0)}, "
            f"lists not read back {d.get('lists_missing', 0)})"
        )
    found = find_text_report(path, frame) if text else None
    txt_name = None
    if found is None:
        window_known = False
    else:
        txt, m = found
        txt_name = str(txt)
        window_known = True
        created, swapped = int(m.group(1)), int(m.group(2))
        if created:
            why.append(f"{created} pipelines created mid-window")
        if swapped:
            why.append(f"{swapped} pipelines swapped mid-window")
        if m.group(3) != "VALID" and not why:
            # The text gate saw something the JSON cannot (e.g. changes not kept).
            why.append("text report " + m.group(3)[:200])
        if m.group(3) == "VALID" and why:
            why.append("text report says VALID but the JSON disagrees")
    if why:
        verdict = "INVALID"
    elif window_known:
        verdict = "VALID"
    else:
        verdict = "UNPROVEN"
        why.append("no text report for this frame, so mid-window created/swapped is unknown")
    return Provenance(verdict, why, new_calls, total_calls, new_ms, total_ms, txt_name)


def load(path: Path, text: bool = True) -> Capture:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CaptureError(f"{path}: {e}") from e
    if d.get("schema") != SCHEMA:
        raise CaptureError(f"{path}: schema {d.get('schema')!r}, expected {SCHEMA!r}")
    for key in ("frame", "hz", "runs"):
        if key not in d:
            raise CaptureError(f"{path}: missing {key!r}")
    hz = d["hz"]
    frame = int(d["frame"])
    spans: list[list[tuple[int, int]]] = [[], []]
    cap = Capture(
        path=path,
        frame=frame,
        label=(d.get("trigger") or {}).get("label"),
        wall_utc=d.get("wall_utc"),
        busy_ms=[0.0, 0.0],
        measured_ms=0.0,
        own_ms=0.0,
    )
    for run in d["runs"]:
        q = min(int(run["queue"]), 1)
        q_hz = hz[q] or 1
        ss = run["stretches"]
        if ss:
            a, b = min(s["start"] for s in ss), max(s["end"] for s in ss)
            if b > a:
                spans[q].append((a, b))
        i = 0
        while i < len(ss):
            first = ss[i]
            j = i + 1
            if first.get("pass") is not None:
                while j < len(ss) and ss[j].get("pass") == first["pass"]:
                    j += 1
            what = first.get("pass") or first["name"]
            group_ms = group_calls = 0.0
            for s in ss[i:j]:
                t = (s["end"] - s["start"]) * 1e3 / q_hz if s["end"] > s["start"] else 0.0
                cap.measured_ms += t
                if s["name"].startswith(OWN_PREFIX):
                    cap.own_ms += t
                    continue
                cap.categories[s.get("category") or "other"] = (
                    cap.categories.get(s.get("category") or "other", 0.0) + t
                )
                group_ms += t
                group_calls += s.get("calls") or 0
                if s.get("kind") is not None:
                    key = programs_text(s["programs"]) if s.get("programs") else s["name"]
                    row = cap.pipelines.setdefault(key, [0.0, 0])
                    row[0] += t
                    row[1] += s.get("calls") or 0
            if not what.startswith(OWN_PREFIX):
                key = f"[{QUEUES[q]}] {what}"
                row = cap.passes.setdefault(key, [0.0, 0, 0])
                row[0] += group_ms
                row[1] += group_calls
                row[2] += 1
            i = j
    for q in (0, 1):
        cap.busy_ms[q] = union_ticks(spans[q]) * 1e3 / (hz[q] or 1)
    cap.provenance = provenance(d, path, frame, text)
    return cap


def expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(x for x in p.glob("gpu-profile-*.json") if x.stem != "gpu-profile-latest")
            if not found:
                raise CaptureError(f"{p}: no gpu-profile-<frame>.json inside")
            out += found
        else:
            out.append(p)
    return out


@dataclass
class Stat:
    a: list[float]
    b: list[float]

    @staticmethod
    def _mean_var(xs):
        n = len(xs)
        m = sum(xs) / n
        v = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else float("nan")
        return m, v

    def row(self) -> dict:
        ma, va = self._mean_var(self.a)
        mb, vb = self._mean_var(self.b)
        delta = mb - ma
        out = {
            "a_mean": ma,
            "b_mean": mb,
            "a_sd": None if math.isnan(va) else math.sqrt(va),
            "b_sd": None if math.isnan(vb) else math.sqrt(vb),
            "delta": delta,
            "delta_pct": (delta / ma * 100.0) if ma > 0 else None,
            "ci": None,
            "verdict": "n/a (n=1)",
        }
        na, nb = len(self.a), len(self.b)
        if na >= 2 and nb >= 2:
            se2 = va / na + vb / nb
            if se2 == 0:
                lo = hi = delta
            else:
                df = se2**2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
                t = T975[min(max(int(df), 1), 30) - 1] if df < 30 else 1.96
                half = t * math.sqrt(se2)
                lo, hi = delta - half, delta + half
            out["ci"] = [lo, hi]
            if hi < 0:
                out["verdict"] = "B faster"
            elif lo > 0:
                out["verdict"] = "B slower"
            else:
                out["verdict"] = "noise"
        return out


def compare(arm_a: list[Capture], arm_b: list[Capture], table: str) -> list[dict]:
    keys = set()
    for c in arm_a + arm_b:
        keys |= getattr(c, table).keys()
    rows = []
    for k in keys:
        a = [getattr(c, table).get(k, [0.0, 0])[0] for c in arm_a]
        b = [getattr(c, table).get(k, [0.0, 0])[0] for c in arm_b]
        r = Stat(a, b).row()
        r["key"] = k
        r["a_calls"] = sum(getattr(c, table).get(k, [0, 0])[1] for c in arm_a) / len(arm_a)
        r["b_calls"] = sum(getattr(c, table).get(k, [0, 0])[1] for c in arm_b) / len(arm_b)
        r["a_seen"] = sum(k in getattr(c, table) for c in arm_a)
        r["b_seen"] = sum(k in getattr(c, table) for c in arm_b)
        rows.append(r)
    rows.sort(key=lambda r: (-abs(r["delta"]), r["key"]))
    return rows


def totals(arm_a: list[Capture], arm_b: list[Capture]) -> list[dict]:
    rows = []

    def add(key, f):
        r = Stat([f(c) for c in arm_a], [f(c) for c in arm_b]).row()
        r["key"] = key
        rows.append(r)

    add("GPU busy, direct queue", lambda c: c.busy_ms[0])
    add("GPU busy, compute queue", lambda c: c.busy_ms[1])
    add("measured (all stretches)", lambda c: c.measured_ms)
    add("title work (minus gpuprof's own)", lambda c: c.measured_ms - c.own_ms)
    cats = sorted({k for c in arm_a + arm_b for k in c.categories})
    for k in cats:
        add(f"category {k}", lambda c, k=k: c.categories.get(k, 0.0))
    return rows


def arm_provenance(arm: list[Capture]) -> str:
    v = [c.provenance.verdict for c in arm]
    if all(x == "VALID" for x in v):
        return "VALID"
    return "INVALID" if "INVALID" in v else "UNPROVEN"


def fmt_ms(x, sd=None):
    s = f"{x:.3f}"
    return f"{s} ±{sd:.3f}" if sd is not None else s


def fmt_row(r, calls=True) -> str:
    ci = f"{r['ci'][0]:+.3f}..{r['ci'][1]:+.3f}" if r["ci"] else "-"
    pct = f"{r['delta_pct']:+.1f}%" if r["delta_pct"] is not None else ("new" if r["b_mean"] > 0 else "-")
    cells = [
        r["key"].replace("|", "\\|"),
        fmt_ms(r["a_mean"], r["a_sd"]),
        fmt_ms(r["b_mean"], r["b_sd"]),
        f"{r['delta']:+.3f}",
        ci,
        pct,
        r["verdict"],
    ]
    if calls:
        cells.append(f"{r['a_calls']:g} → {r['b_calls']:g}")
        cells.append(f"{r['a_seen']}/{r['b_seen']}")
    return "| " + " | ".join(cells) + " |"


def summary_line(name, arm_a, arm_b, tot, passes, label_a, label_b) -> str:
    busy = tot[0]
    pa, pb = arm_provenance(arm_a), arm_provenance(arm_b)
    gate = "VALID" if pa == pb == "VALID" else ("INVALID" if "INVALID" in (pa, pb) else "UNPROVEN")
    nva = sum(c.provenance.verdict == "VALID" for c in arm_a)
    nvb = sum(c.provenance.verdict == "VALID" for c in arm_b)
    if busy["ci"]:
        bound = f"95% CI {busy['ci'][0]:+.2f}..{busy['ci'][1]:+.2f}, {busy['verdict']}"
    else:
        bound = "no noise bound: needs ≥2 captures per arm"
    movers = [p for p in passes if p["verdict"] in ("B faster", "B slower")] or passes
    top = ""
    if movers:
        m = movers[0]
        top = f"; top pass Δ {m['key']} {m['delta']:+.2f} ms"
    head = f"gpuprof A/B{(' ' + name) if name else ''} ({label_b} vs {label_a})"
    return (
        f"{head}: GPU busy {busy['a_mean']:.2f} → {busy['b_mean']:.2f} ms, "
        f"Δ {busy['delta']:+.2f} ms ({bound}; nA={len(arm_a)} nB={len(arm_b)}){top}; "
        f"provenance A {nva}/{len(arm_a)} VALID, B {nvb}/{len(arm_b)} VALID → **{gate}**"
        + ("" if gate == "VALID" else " (not Frontier evidence)")
    )


def render(name, arm_a, arm_b, label_a, label_b, top, min_ms) -> tuple[str, dict]:
    tot = totals(arm_a, arm_b)
    passes = compare(arm_a, arm_b, "passes")
    pipes = compare(arm_a, arm_b, "pipelines")
    line = summary_line(name, arm_a, arm_b, tot, passes, label_a, label_b)
    o = [f"# gpuprof A/B{(': ' + name) if name else ''}", "", "**Summary:** " + line, ""]
    o += ["## Captures", "", "| arm | file | frame | label | wall UTC | provenance | why |", "|---|---|---|---|---|---|---|"]
    for arm, caps in ((label_a, arm_a), (label_b, arm_b)):
        for c in caps:
            p = c.provenance
            why = "; ".join(p.reasons).replace("|", "\\|") or "-"
            o.append(f"| {arm} | {c.path.name} | {c.frame} | {c.label or '-'} | {c.wall_utc or '-'} | {p.verdict} | {why} |")
    hdr = f"| key | {label_a} ms | {label_b} ms | Δ ms | 95% CI | Δ% | verdict |"
    o += ["", "## Totals", "", hdr, "|---|---|---|---|---|---|---|"]
    o += [fmt_row(r, calls=False) for r in tot]
    for title, rows in (("Passes", passes), ("Pipelines", pipes)):
        shown = [r for r in rows if max(r["a_mean"], r["b_mean"]) >= min_ms][:top]
        rest = [r for r in rows if r not in shown]
        o += ["", f"## {title} (top {len(shown)} of {len(rows)} by |Δ|)", ""]
        o += [hdr + " calls/capture | seen A/B |", "|---|---|---|---|---|---|---|---|---|"]
        o += [fmt_row(r) for r in shown]
        if rest:
            o.append(
                f"| *{len(rest)} more* | {sum(r['a_mean'] for r in rest):.3f} | "
                f"{sum(r['b_mean'] for r in rest):.3f} | {sum(r['delta'] for r in rest):+.3f} | | | | | |"
            )
    o += [
        "",
        (
            "Δ = B − A (negative = B faster). ± is the sample sd across captures of one arm; the CI is Welch's "
        "t interval on the mean delta and needs ≥2 captures per arm. A key missing from a capture counts as 0 ms "
        "there (\"seen\" says in how many captures it appeared). Passes are runs of consecutive stretches with "
        "the same pass name, summed per name and queue, as in the text report's pass table; pipelines are keyed "
        "by title program hashes, so they match across translator builds. gpuprof's own readback stretches are "
            "left out of the pass/pipeline tables and of \"title work\"."
        ),
    ]
    data = {
        "name": name,
        "labels": [label_a, label_b],
        "summary": line,
        "captures": {
            label: [
                {
                    "path": str(c.path),
                    "frame": c.frame,
                    "label": c.label,
                    "wall_utc": c.wall_utc,
                    "provenance": c.provenance.__dict__,
                }
                for c in caps
            ]
            for label, caps in ((label_a, arm_a), (label_b, arm_b))
        },
        "totals": tot,
        "passes": passes,
        "pipelines": pipes,
    }
    return "\n".join(o) + "\n", data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pair", nargs="*", help="A.json B.json (one capture per arm)")
    ap.add_argument("-a", nargs="+", default=[], help="arm A captures (files or folders)")
    ap.add_argument("-b", nargs="+", default=[], help="arm B captures (files or folders)")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--name", default="", help="what the A/B tests, for the summary line")
    ap.add_argument("--top", type=int, default=30, help="rows per table (default 30)")
    ap.add_argument("--min-ms", type=float, default=0.0, help="hide rows under this ms in both arms")
    ap.add_argument("--json", help="also write the full comparison as JSON here")
    ap.add_argument("--no-text", action="store_true", help="don't look for text reports (provenance stays UNPROVEN)")
    ap.add_argument("--summary-only", action="store_true", help="print only the summary line")
    args = ap.parse_args(argv)
    a, b = list(args.a), list(args.b)
    if args.pair:
        if len(args.pair) != 2 or a or b:
            ap.error("give either A.json B.json or -a ... -b ...")
        a, b = [args.pair[0]], [args.pair[1]]
    if not a or not b:
        ap.error("both arms need at least one capture")
    try:
        pa, pb = expand(a), expand(b)
        dup = {p.resolve() for p in pa} & {p.resolve() for p in pb}
        if dup:
            raise CaptureError(f"same capture in both arms: {', '.join(map(str, dup))}")
        arm_a = [load(p, not args.no_text) for p in pa]
        arm_b = [load(p, not args.no_text) for p in pb]
    except CaptureError as e:
        print(f"gpuprof_ab: {e}", file=sys.stderr)
        return 2
    text, data = render(args.name, arm_a, arm_b, args.label_a, args.label_b, args.top, args.min_ms)
    if args.json:
        Path(args.json).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(data["summary"] if args.summary_only else text, end="" if not args.summary_only else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
