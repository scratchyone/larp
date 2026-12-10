"""T1 census analyzer: how much of each frame's GPU time is exactly redundant.

    python3 analyze.py <capture dir> [--jitter-off <capture dir>] [--out <dir>] [--lags 1-64]

Writes summary.md, levers.csv, frames.csv, categories.csv, programs.csv, gap.csv,
alignment.csv (and nodes.csv with --nodes) into --out (default <capture>/t1).
Every number is GPU ms from per-cmd timestamps ("ts"); pass granularity: a run of
draws into the same targets in one list, every other cmd its own pass.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from dataflow import GRANULE
from tape import load_capture
from t1 import CAUSES, MODES, Capture, T1

BANDWIDTH_GBS = 896.0  # RTX 5070 Ti DRAM bandwidth, for restore-copy estimates only


def parse_lags(text, nframes):
    out = set()
    for part in str(text).split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(k for k in out if 0 < k < nframes)


class Census:
    """Aggregates of one capture."""

    def __init__(self, cap, lags, period=None):
        self.cap = cap
        self.t1 = T1(cap, lags)
        self.lags = self.t1.lags
        self.period = period or cap.meta.get("jitter_period") or None
        self.nf = len(cap.frames)

    def nodes(self, fi):
        return self.cap.frames[fi].nodes

    # ---------- one lag ----------
    def frame_row(self, fi, k):
        cap, lr = self.cap, self.t1.res[k]
        tot = cap.frames[fi].gpu_ms
        row = {"frame": cap.frames[fi].f, "lag": k, "gpu_ms": tot, "cmds": len(self.nodes(fi))}
        z = defaultdict(float)
        for n in self.nodes(fi):
            key = (fi, n.pos)
            u = lr.U[key]
            if u:
                z["U"] += n.ms
            elif u is None:
                z["U_unhashed"] += n.ms
            for m in MODES:
                if lr.Ppass[m][key]:
                    z[f"P_{m}"] += n.ms
                elif lr.P[m][key]:
                    z[f"Psub_{m}"] += n.ms
            if lr.Ppass["cutoff"][key] and u is False:
                z["violations_ms"] += n.ms
                z["violations"] += 1
            if lr.P["cutoff"][key] and lr.Uexec[key] is False:
                z["violations_exec"] += 1
        for c, ms in self.gap(fi, k).items():
            z[f"gap_{c}"] += ms
        row.update(z)
        q = cap._quality.get((fi, k), {})
        row["aligned_frac"] = q.get("matched_frac")
        return row

    def gap(self, fi, k, mode="cutoff"):
        """ms of U passes that are not provable, by first cause (P cmds of such a pass take
        the pass's dominant cause)."""
        cap, lr = self.cap, self.t1.res[k]
        pids = cap.passes[fi]
        by_pass = defaultdict(list)
        for n in self.nodes(fi):
            by_pass[pids[n.pos]].append(n)
        out = Counter()
        for pid, nodes in by_pass.items():
            key0 = (fi, nodes[0].pos)
            if not lr.U[key0] or lr.Ppass[mode][key0]:
                continue
            own = Counter()
            for n in nodes:
                cs = lr.cause[mode][(fi, n.pos)]
                if cs:
                    own[cs[0]] += n.ms
            dom = own.most_common(1)[0][0]
            for n in nodes:
                cs = lr.cause[mode][(fi, n.pos)]
                out[cs[0] if cs else dom] += n.ms
        return out

    def gap_any(self, fi, k, mode="cutoff"):
        cap, lr = self.cap, self.t1.res[k]
        out = Counter()
        for n in self.nodes(fi):
            key = (fi, n.pos)
            if lr.U[key] and not lr.Ppass[mode][key]:
                for c in lr.cause[mode][key]:
                    out[c] += n.ms
        return out

    # ---------- best of several lags (multi-entry memo) ----------
    def best(self, fi, lagset):
        """Per node: (U any lag, P any lag per mode, smallest P lag for cutoff)."""
        res = self.t1.res
        out = {}
        for n in self.nodes(fi):
            key = (fi, n.pos)
            ks = [k for k in lagset if k in res and fi >= k]
            u = any(res[k].U[key] for k in ks)
            p = {m: any(res[k].Ppass[m][key] for k in ks) for m in MODES}
            kmin = next((k for k in ks if res[k].Ppass["cutoff"][key]), None)
            out[key] = (u, p, kmin)
        return out

    def lagsets(self):
        sets = [("1-entry memo (lag 1)", [1]), ("2-entry (lags 1-2)", [1, 2])]
        if self.period and self.period > 2:
            sets.append((f"{self.period}-entry (lags 1-{self.period}, jitter period)",
                         list(range(1, self.period + 1))))
        if self.lags and self.lags[-1] > max(2, self.period or 0):
            sets.append((f"{self.lags[-1]}-entry (lags 1-{self.lags[-1]})", list(range(1, self.lags[-1] + 1))))
        return [(name, [k for k in s if k in self.t1.res]) for name, s in sets if all(k in self.t1.res for k in s)]

    def lagset_row(self, name, lagset):
        frames = [fi for fi in range(self.nf) if fi >= max(lagset)]
        if not frames:
            return None
        acc = defaultdict(float)
        retained = []
        for fi in frames:
            b = self.best(fi, lagset)
            tot = self.cap.frames[fi].gpu_ms
            acc["gpu_ms"] += tot
            ret = 0
            restore = 0
            pass_spans = defaultdict(set)
            pids = self.cap.passes[fi]
            for n in self.nodes(fi):
                u, p, kmin = b[(fi, n.pos)]
                if u:
                    acc["U"] += n.ms
                for m in MODES:
                    if p[m]:
                        acc[f"P_{m}"] += n.ms
                if kmin and kmin > 1:
                    pass_spans[(pids[n.pos], kmin)].update(n.w)
            for (_, kmin), spans in pass_spans.items():
                nbytes = sum(e - s for s, e in spans)
                ret += nbytes * kmin
                restore += nbytes
            retained.append(ret)
            acc["restore_bytes"] += restore
        nfr = len(frames)
        row = {"lever": name, "frames": nfr}
        for key, v in acc.items():
            row[key] = v / nfr
        row["retained_MiB_max"] = max(retained) / 2**20
        row["restore_ms_est"] = row["restore_bytes"] * 2 / (BANDWIDTH_GBS * 1e9) * 1e3
        return row

    # ---------- in place vs restore (lag 1) ----------
    def _frame_index(self, fi):
        if not hasattr(self, "_fidx_cache"):
            self._fidx_cache = {}
        if fi not in self._fidx_cache:
            idx = defaultdict(list)
            for n in self.nodes(fi):
                for kind, spans in (("w", n.w), ("r", n.r)):
                    for s, e in spans:
                        g0, g1 = s // GRANULE, (e - 1) // GRANULE
                        for g in range(g0, min(g1, g0 + 4096) + 1):
                            idx[g].append((n.pos, kind, s, e))
            self._fidx_cache[fi] = idx
        return self._fidx_cache[fi]

    def in_place(self, fi, mode="cutoff"):
        """Per pass id of lag-1 provable passes: True if skipping leaves memory right for every
        reader (all writers of its spans in this frame are skipped and no executed cmd reads them
        between the first and last such writer), else False (needs a retained copy)."""
        lr = self.t1.res[1]
        pids = self.cap.passes[fi]
        skip = {n.pos for n in self.nodes(fi) if lr.Ppass[mode][(fi, n.pos)]}
        idx = self._frame_index(fi)
        spans_of = defaultdict(set)
        for pos in skip:
            spans_of[pids[pos]].update(self.nodes(fi)[pos].w)
        out = {}
        for pid, spans in spans_of.items():
            ok = True
            for s, e in spans:
                hits = set()
                for g in range(s // GRANULE, min((e - 1) // GRANULE, s // GRANULE + 4096) + 1):
                    for ent in idx.get(g, ()):
                        if ent[2] < e and s < ent[3]:
                            hits.add(ent[:2])
                writers = [p for p, kind in hits if kind == "w"]
                if any(p not in skip for p in writers):
                    ok = False
                    break
                lo, hi = min(writers), max(writers)
                if any(kind == "r" and p not in skip and lo < p < hi for p, kind in hits):
                    ok = False
                    break
            out[pid] = ok
        return out

    def in_place_row(self, mode="cutoff"):
        if 1 not in self.t1.res:
            return None
        ip = nip = nbytes = 0.0
        frames = range(1, self.nf)
        for fi in frames:
            res = self.in_place(fi, mode)
            pids = self.cap.passes[fi]
            spans = defaultdict(set)
            for n in self.nodes(fi):
                v = res.get(pids[n.pos])
                if v is True:
                    ip += n.ms
                elif v is False:
                    nip += n.ms
                    spans[pids[n.pos]].update(n.w)
            nbytes += sum(e - s for sp in spans.values() for s, e in sp)
        n = max(1, len(frames))
        return {"in_place_ms": ip / n, "restore_ms": nip / n, "restore_bytes": nbytes / n}

    # ---------- tiles ----------
    def tile_row(self, k=1):
        cap, lr = self.cap, self.t1.res.get(k)
        if lr is None:
            return None
        covered = 0.0
        red = 0.0
        tot = 0.0
        frames = 0
        any_tiles = False
        for fi in range(k, self.nf):
            frames += 1
            m = cap.amap(fi, k)
            pids = cap.passes[fi]
            by_pass = defaultdict(list)
            for n in self.nodes(fi):
                by_pass[pids[n.pos]].append(n)
                tot += n.ms
            for pid, nodes in by_pass.items():
                ms = sum(n.ms for n in nodes)
                if lr.U[(fi, nodes[0].pos)]:
                    red += ms
                    covered += ms
                    continue
                fr = []
                for n in nodes:
                    if not n.oht or m[n.pos] is None:
                        continue
                    n2 = cap.frames[fi - k].nodes[m[n.pos]]
                    if not n2.oht:
                        continue
                    for key, (size, tiles) in n.oht.items():
                        other = n2.oht.get(key)
                        if other and other[0] == size and len(other[1]) == len(tiles) and tiles:
                            fr.append(sum(a == b for a, b in zip(tiles, other[1])) / len(tiles))
                if fr:
                    any_tiles = True
                    covered += ms
                    red += ms * sum(fr) / len(fr)
        if not any_tiles or not frames:
            return None
        return {"lever": f"U at 64 px tile granularity (lag {k}, upper bound)", "frames": frames,
                "gpu_ms": tot / frames, "U": red / frames, "tile_coverage_ms": covered / frames}

    # ---------- tables ----------
    def lag_rows(self, k):
        return [self.frame_row(fi, k) for fi in range(k, self.nf)]

    def by_category(self, k, lagset):
        cap, lr = self.cap, self.t1.res[k]
        acc = defaultdict(lambda: defaultdict(float))
        frames = [fi for fi in range(self.nf) if fi >= max(lagset + [k])]
        for fi in frames:
            b = self.best(fi, lagset)
            gaps = defaultdict(Counter)
            pids = cap.passes[fi]
            for n in self.nodes(fi):
                key = (fi, n.pos)
                c = acc[cap.cat[key]]
                c["gpu_ms"] += n.ms
                c["cmds"] += 1
                if lr.U[key]:
                    c["U"] += n.ms
                for m in MODES:
                    if lr.Ppass[m][key]:
                        c[f"P_{m}"] += n.ms
                if lr.P["cutoff"][key] and not lr.Ppass["cutoff"][key]:
                    c["Psub_cutoff"] += n.ms
                u, p, _ = b[key]
                if u:
                    c["U_best"] += n.ms
                if p["cutoff"]:
                    c["P_cutoff_best"] += n.ms
                if lr.U[key] and not lr.Ppass["cutoff"][key]:
                    cs = lr.cause["cutoff"][key]
                    gaps[cap.cat[key]][cs[0] if cs else "pass_member"] += n.ms
            for cat, g in gaps.items():
                for cause, ms in g.items():
                    acc[cat][f"gap_{cause}"] += ms
        nfr = max(1, len(frames))
        rows = []
        for cat, c in acc.items():
            row = {"category": cat}
            row.update({key: v / nfr for key, v in c.items()})
            rows.append(row)
        rows.sort(key=lambda r: -r["gpu_ms"])
        return rows

    def by_program(self, k, lagset, top=30):
        cap, lr = self.cap, self.t1.res[k]
        acc = defaultdict(lambda: defaultdict(float))
        cats = defaultdict(Counter)
        frames = [fi for fi in range(self.nf) if fi >= max(lagset + [k])]
        for fi in frames:
            b = self.best(fi, lagset)
            for n in self.nodes(fi):
                key = (fi, n.pos)
                prog = "|".join(n.p) if n.p else n.k
                c = acc[prog]
                cats[prog][cap.cat[key]] += 1
                c["gpu_ms"] += n.ms
                c["cmds"] += 1
                if lr.U[key]:
                    c["U"] += n.ms
                if lr.Ppass["cutoff"][key]:
                    c["P_cutoff"] += n.ms
                if lr.Ppass["key"][key]:
                    c["P_key"] += n.ms
                u, p, _ = b[key]
                if u:
                    c["U_best"] += n.ms
                if p["cutoff"]:
                    c["P_cutoff_best"] += n.ms
                cs = lr.cause["cutoff"][key]
                if lr.U[key] and cs:
                    c[f"gap_{cs[0]}"] += n.ms
        nfr = max(1, len(frames))
        rows = []
        for prog, c in acc.items():
            row = {"program": prog, "category": cats[prog].most_common(1)[0][0]}
            row.update({key: v / nfr for key, v in c.items()})
            rows.append(row)
        rows.sort(key=lambda r: (-max(r.get("U", 0), r.get("U_best", 0)), -r["gpu_ms"]))
        return rows[:top]

    def alignment_rows(self):
        rows = []
        for (fi, k), q in sorted(self.cap._quality.items()):
            row = {"frame": self.cap.frames[fi].f, "lag": k}
            row.update(q)
            rows.append(row)
        return rows


def mean(rows, key):
    vals = [r.get(key, 0) or 0 for r in rows]
    return sum(vals) / len(vals) if vals else 0.0


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    cols = []
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(v, 6) if isinstance(v, float) else v) for c, v in r.items()})


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def lever_rows(census, off=None):
    rows = []
    if 1 not in census.t1.res:
        return rows
    lag1 = census.lag_rows(1)
    g = mean(lag1, "gpu_ms")

    def add(name, value, note, frames=len(lag1), gpu=g):
        rows.append({"lever": name, "ms": value, "share": value / gpu if gpu else None,
                     "frames": frames, "gpu_ms": gpu, "note": note})

    add("U: output-redundant passes (lag 1, upper bound)", mean(lag1, "U"), "oracle: output hashes equal")
    add("P strict: input keys only (lag 1)", mean(lag1, "P_key"),
        "producers must themselves be provable; no output hashing at runtime")
    ipr = census.in_place_row()
    add("P + early cutoff (lag 1)", mean(lag1, "P_cutoff"),
        "a card-written read is same if its producer's output hash is unchanged; "
        f"in place {ipr['in_place_ms']:.3f} ms, needs a retained copy {ipr['restore_ms']:.3f} ms "
        f"({ipr['restore_bytes'] / 2**20:.1f} MiB/frame)")
    add("P + cutoff + reads_unknown resolved (lag 1)", mean(lag1, "P_cutoff_u"),
        "u=true cmds count when U says outputs equal (span resolution / lifted footprints)")
    add("sub-pass: provable cmds inside non-provable passes (lag 1)", mean(lag1, "Psub_cutoff"),
        "needs order-independent merge (e.g. static shadow draws); not in the rows above")
    for name, ls in census.lagsets():
        if ls == [1]:
            continue
        r = census.lagset_row(name, ls)
        if r is None:
            continue
        note = (f"U {r['U']:.3f} ms; retained outputs up to {r['retained_MiB_max']:.1f} MiB; "
                f"restore copies {r['restore_bytes'] / 2**20:.1f} MiB/frame (~{r['restore_ms_est']:.3f} ms est.)")
        add(f"P + cutoff, {name}", r["P_cutoff"], note, frames=r["frames"], gpu=r["gpu_ms"])
        add(f"P + cutoff + unknown resolved, {name}", r["P_cutoff_u"], f"U {r['U']:.3f} ms",
            frames=r["frames"], gpu=r["gpu_ms"])
    t = census.tile_row(1)
    if t:
        add(t["lever"], t["U"], f"tile hashes cover {t['tile_coverage_ms']:.3f} ms of the frame",
            frames=t["frames"], gpu=t["gpu_ms"])
    else:
        rows.append({"lever": "U at tile granularity", "ms": None, "share": None, "note": "not captured (no oht)"})
    if off is not None and 1 in off.t1.res:
        o1 = off.lag_rows(1)
        go = mean(o1, "gpu_ms")
        for key, label in (("U", "U"), ("P_cutoff", "P + cutoff"), ("P_cutoff_u", "P + cutoff + unknown resolved")):
            add(f"jitter-off capture: {label} (lag 1)", mean(o1, key), "diagnostic capture, not a shipping change",
                frames=len(o1), gpu=go)
    else:
        rows.append({"lever": "jitter-off capture", "ms": None, "share": None, "note": "no --jitter-off capture given"})
    return rows


def summary_md(census, levers, cats, progs, off=None):
    cap = census.cap
    lag1 = census.lag_rows(1) if 1 in census.t1.res else []
    g = mean(lag1, "gpu_ms")
    out = ["# T1 census: exact frame-to-frame redundancy", ""]
    has_ts = all(fr.has_ts for fr in cap.frames)
    hashed = sum(1 for fr in cap.frames for n in fr.nodes if n.oh)
    out.append(f"Capture: {len(cap.frames)} frames ({cap.frames[0].f}..{cap.frames[-1].f}), "
               f"{mean([{'n': len(fr.nodes)} for fr in cap.frames], 'n'):.0f} cmds/frame, "
               f"screen {cap.screen}, lags {census.lags[0]}..{census.lags[-1]}, "
               f"jitter period {census.period or 'unknown'}. Meta: "
               + ", ".join(f"{k}={v}" for k, v in cap.meta.items() if k in ("build", "sha", "scene", "synthetic")))
    if not has_ts:
        out.append("\n**Warning: some frames have no per-cmd timestamps; their ms are 0.**")
    if not hashed:
        out.append("\n**Warning: no output hashes (oh): U is unknown everywhere.**")
    for w in cap.warnings[:10]:
        out.append(f"- warning: {w}")
    out += ["", "## Headline (mean per frame, lag 1 unless stated)", "",
            "| lever | ms | share of GPU ms | note |", "|---|---:|---:|---|"]
    for r in levers:
        ms = "n/a" if r.get("ms") is None else f"{r['ms']:.3f}"
        share = "n/a" if r.get("share") is None else f"{100 * r['share']:.1f}%"
        out.append(f"| {r['lever']} | {ms} | {share} | {r.get('note', '')} |")
    if lag1:
        out += ["", f"Frame GPU ms (sum of cmd ts): {g:.3f}. Unhashed (U unknown): {mean(lag1, 'U_unhashed'):.3f} ms. "
                f"Soundness alarms (provable pass with changed output hash): {sum(r.get('violations', 0) for r in lag1):.0f} "
                f"cmds over {len(lag1)} frames; provable cmds with a changed own hash: "
                f"{sum(r.get('violations_exec', 0) for r in lag1):.0f}."]
        out += ["", "## Gap U − P (cutoff, lag 1) by first cause", "", "| cause | ms | share of gap |", "|---|---:|---:|"]
        gap_total = sum(mean(lag1, f"gap_{c}") for c in CAUSES)
        for c in CAUSES:
            v = mean(lag1, f"gap_{c}")
            if v:
                out.append(f"| {c} | {v:.3f} | {pct(v, gap_total)} |")
        anyc = Counter()
        for fi in range(1, census.nf):
            anyc.update(census.gap_any(fi, 1))
        n = max(1, census.nf - 1)
        out += ["", "Any cause (a cmd can have several): " + ", ".join(f"{c} {v / n:.3f} ms" for c, v in anyc.most_common())]
        aq = [census.cap._quality[(fi, 1)] for fi in range(1, census.nf)]
        out += ["", "## Alignment (lag 1)", "",
                f"matched {mean(aq, 'matched_frac') * 100:.2f}% of cmds (exact key {mean(aq, 'exact_frac') * 100:.2f}%), "
                f"{mean(aq, 'inserted'):.1f} inserted / {mean(aq, 'deleted'):.1f} deleted cmds per frame in "
                f"{mean(aq, 'unmatched_runs'):.1f} runs; worst list {min(q['worst_list_matched_frac'] for q in aq) * 100:.1f}% matched."]
    out += ["", "## By pass category (lag 1; *_best = best lag in the largest memo)", "",
            "| category | GPU ms | U | P key | P cutoff | P cutoff+u | sub-pass P | U best | P best |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in cats:
        out.append(f"| {r['category']} | {r['gpu_ms']:.3f} | {r.get('U', 0):.3f} | {r.get('P_key', 0):.3f} | "
                   f"{r.get('P_cutoff', 0):.3f} | {r.get('P_cutoff_u', 0):.3f} | {r.get('Psub_cutoff', 0):.3f} | "
                   f"{r.get('U_best', 0):.3f} | {r.get('P_cutoff_best', 0):.3f} |")
    out += ["", "## Top programs by redundant ms (lag 1)", "",
            "| program | category | cmds | GPU ms | U | P cutoff | U best | P best | main gap |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in progs:
        gaps = sorted(((k[4:], v) for k, v in r.items() if k.startswith("gap_")), key=lambda x: -x[1])
        gap = f"{gaps[0][0]} {gaps[0][1]:.3f}" if gaps else ""
        out.append(f"| `{r['program']}` | {r['category']} | {r['cmds']:.0f} | {r['gpu_ms']:.3f} | {r.get('U', 0):.3f} | "
                   f"{r.get('P_cutoff', 0):.3f} | {r.get('U_best', 0):.3f} | {r.get('P_cutoff_best', 0):.3f} | {gap} |")
    out += ["", "## Per lag (mean over frames that have that lag)", "", "| lag | frames | U | P key | P cutoff | P cutoff+u |",
            "|---:|---:|---:|---:|---:|---:|"]
    for k in census.lags:
        rows = census.lag_rows(k)
        out.append(f"| {k} | {len(rows)} | {mean(rows, 'U'):.3f} | {mean(rows, 'P_key'):.3f} | "
                   f"{mean(rows, 'P_cutoff'):.3f} | {mean(rows, 'P_cutoff_u'):.3f} |")
    out += ["", "Definitions: U = ms of passes whose every written span hashes equal to the aligned pass's in frame f−k. "
            "P = ms of passes whose every cmd is provably same (kind/programs/shape/root constants equal, every read "
            "byte proven equal by rh, CPU dirty journal or producer chain, u=false). Restore-copy ms are bandwidth "
            "estimates (2×bytes / 896 GB/s), not measured. Determinism of programs is not on the tape yet: P assumes it."]
    return "\n".join(out) + "\n"


def run(capture, out=None, jitter_off=None, lags="1-64", period=None, nodes=False):
    meta, frames = load_capture(capture)
    if len(frames) < 2:
        raise SystemExit(f"{capture}: need at least 2 frames")
    cap = Capture(frames, meta)
    census = Census(cap, parse_lags(lags, len(frames)), period)
    off = None
    if jitter_off:
        m2, f2 = load_capture(jitter_off)
        cap2 = Capture(f2, m2)
        off = Census(cap2, parse_lags("1", len(f2)), period)
    out = Path(out or Path(capture) / "t1")
    out.mkdir(parents=True, exist_ok=True)
    levers = lever_rows(census, off)
    sets = census.lagsets()
    biggest = sets[-1][1] if sets else [1]
    cats = census.by_category(1, biggest)
    progs = census.by_program(1, biggest)
    write_csv(out / "levers.csv", levers)
    write_csv(out / "frames.csv", [r for k in census.lags for r in census.lag_rows(k)])
    write_csv(out / "categories.csv", cats)
    write_csv(out / "programs.csv", progs)
    write_csv(out / "alignment.csv", census.alignment_rows())
    gap_rows = []
    for fi in range(1, census.nf):
        for c, v in census.gap(fi, 1).items():
            gap_rows.append({"frame": cap.frames[fi].f, "cause": c, "ms": v})
    write_csv(out / "gap.csv", gap_rows)
    if nodes:
        rows = []
        lr = census.t1.res[1]
        for fi in range(1, census.nf):
            for n in census.nodes(fi):
                key = (fi, n.pos)
                rows.append({"frame": n.f, "pos": n.pos, "list": n.l, "i": n.i, "kind": n.k,
                             "program": "|".join(n.p), "category": cap.cat[key], "ms": n.ms,
                             "aligned": cap.amap(fi, 1)[n.pos], "U": lr.U[key], "U_exec": lr.Uexec[key],
                             **{f"P_{m}": lr.P[m][key] for m in MODES},
                             **{f"Ppass_{m}": lr.Ppass[m][key] for m in MODES},
                             "causes": " ".join(lr.cause["cutoff"][key])})
        write_csv(out / "nodes.csv", rows)
    md = summary_md(census, levers, cats, progs, off)
    (out / "summary.md").write_text(md)
    return census, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("capture")
    ap.add_argument("--jitter-off", help="a capture of the same scene with jitter off (diagnostic)")
    ap.add_argument("--out")
    ap.add_argument("--lags", default="1-64", help="lags to compare against, e.g. 1-64 or 1,2,32")
    ap.add_argument("--period", type=int, help="jitter period (default: meta.json jitter_period)")
    ap.add_argument("--nodes", action="store_true", help="also write nodes.csv (per cmd, private data)")
    a = ap.parse_args(argv)
    _, out = run(a.capture, a.out, a.jitter_off, a.lags, a.period, a.nodes)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
