#!/usr/bin/env python3
"""Tables from one run-windy.sh output dir: per-step throughput, D3D12 per-stage reuse,
per-draw blocking latency in first-use order (time to first draw), cache behaviour and
fast-link vs optimised vs monolithic executable statistics. Prints Markdown."""
import csv, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])


def items(step, what):
    p = out / f"{step}.items-{what}.csv"
    if not p.exists():
        return None
    return [(int(r["i"]), float(r["ms"]), r["ok"] == "1") for r in csv.DictReader(open(p))]


def q(v, p):
    v = sorted(v)
    return v[round((len(v) - 1) * p)] if v else float("nan")


summ = []
for f in sorted(out.glob("*.csv")):
    if "." in f.stem or f.stem in ("records", "shaders", "subset"):
        continue
    for line in open(f, errors="replace"):
        if line.startswith("summary,"):
            parts = line.strip().split(",")
            d = {"step": f.stem, "what": parts[1]}
            for x in parts[2:]:
                m = re.match(r"([a-z0-9]+) (-?[\d.]+)", x)
                if m:
                    d[m.group(1)] = float(m.group(2))
            m = re.search(r"made (\d+) of (\d+),threads (\d+),wall (\d+) ms,sum (\d+) ms", line)
            if m:
                d.update(ok=float(m.group(1)), failed=float(m.group(2)) - float(m.group(1)), threads=float(m.group(3)), wall=float(m.group(4)), sum=float(m.group(5)))
            m = re.search(r"summary,(noblob|blob),made (\d+) of (\d+),mean ([\d.]+) ms", line)
            if m:
                ok, n, mean = float(m.group(2)), float(m.group(3)), float(m.group(4))
                d.update(ok=ok, failed=n - ok, threads=1, mean=mean, sum=ok * mean, wall=ok * mean)
            summ.append(d)

print("## Per step\n")
print("| step | what | ok | failed | threads | sum ms | wall ms | per s (wall) | mean ms | p50 | p99 | max |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for d in summ:
    ok = d.get("ok", 0)
    wall = d.get("wall", 0)
    print(f"| {d['step']} | {d['what']} | {ok:.0f} | {d.get('failed', 0):.0f} | {d.get('threads', 1):.0f} | {d.get('sum', 0):.0f} | {wall:.0f} | {ok / wall * 1e3 if wall else float('nan'):.1f} | {d.get('mean', float('nan')):.2f} | {d.get('p50', float('nan')):.2f} | {d.get('p99', float('nan')):.2f} | {d.get('max', float('nan')):.1f} |")

# D3D12 noblob per record, in pack order
recs = {}
if (out / "records.csv").exists():
    for r in csv.DictReader(open(out / "records.csv")):
        recs[(r["list"], int(r["i"]))] = r
by_pack = {int(r["pack_i"]): r for r in recs.values()}
d3d = {}
p = out / "d3d-noblob.csv"
if p.exists():
    rows = [l for l in open(p) if re.match(r"^\d+,", l)]
    for r in csv.reader(rows):
        if len(r) >= 6 and r[3] == "1":
            d3d[int(r[0])] = (float(r[5]), r[4] in ("0", "0x00000000"))


def stage_set(r):
    return [s for s in r["stages"].split() if s]


if d3d and by_pack:
    print("\n## Does D3D12 reuse per-stage compiles across PSOs? (cold noblob, pack order)\n")
    seen = set()
    groups = defaultdict(list)
    for i in sorted(d3d):
        if i not in by_pack:
            continue
        r = by_pack[i]
        ss = stage_set(r)
        new = [s for s in ss if s not in seen]
        tag = f"{r['kind']}: " + ("all stages seen before" if not new else ("some new" if len(new) < len(ss) else "all new"))
        groups[tag].append(d3d[i][0])
        seen.update(ss)
    print("| class | n | mean ms | p50 | p90 | sum ms |")
    print("|---|---|---|---|---|---|")
    for k in sorted(groups):
        v = groups[k]
        print(f"| {k} | {len(v)} | {st.mean(v):.1f} | {q(v, .5):.1f} | {q(v, .9):.1f} | {sum(v):.0f} |")


def blocking(step_pipe, shobj_step, gpl_step):
    """Per graphics draw, in first-use order: ms the thread blocks before it can draw."""
    g = [recs[k] for k in sorted(k for k in recs if k[0] == "graphics")]
    res = {}
    pi = items(step_pipe, "pipe-graphics")
    if pi:
        res["monolithic"] = [ms for _, ms, ok in pi if ok]
    so = items(shobj_step, "shobj-create")
    if so and (out / "shaders.csv").exists():
        sh = {r["hash"]: float(so[int(r["i"])][1]) for r in csv.DictReader(open(out / "shaders.csv")) if int(r["i"]) < len(so)}
        done, v = set(), []
        for r in g:
            t = 0.0
            for s in stage_set(r):
                h = s.split(":")[1]
                if h not in done:
                    t += sh.get(h, 0.0)
                    done.add(h)
            v.append(t)
        res["shader objects"] = v
    parts = {n: items(gpl_step, f"gpl-{n}") for n in ("vertex-input", "pre-raster", "fragment-shader", "fragment-output")}
    link = items(gpl_step, "gpl-link")
    if link and all(parts.values()):
        keyf = {"vertex-input": "vi", "pre-raster": "pre", "fragment-shader": "fs", "fragment-output": "fo"}
        first = {}
        cost = {}
        for n, col in keyf.items():
            order = []
            for r in g:
                if n == "vertex-input" and r["kind"] == "mesh":
                    continue
                if r[col] not in first.setdefault(n, {}):
                    first[n][r[col]] = len(order)
                    order.append(r[col])
            cost[n] = {k: parts[n][j][1] for k, j in first[n].items() if j < len(parts[n])}
        done, v = set(), []
        for i, r in enumerate(g):
            t = link[i][1] if i < len(link) else 0.0
            for n, col in keyf.items():
                if n == "vertex-input" and r["kind"] == "mesh":
                    continue
                if (n, r[col]) not in done:
                    t += cost[n].get(r[col], 0.0)
                    done.add((n, r[col]))
            v.append(t)
        res["GPL fast link"] = v
    return res


res = blocking("pipe1", "shobj1", "gpl1")
if d3d and by_pack:
    res["D3D12 PSO"] = [d3d[int(r["pack_i"])][0] for k, r in sorted(recs.items()) if k[0] == "graphics" and int(r["pack_i"]) in d3d]
if res:
    print("\n## Graphics: per-draw blocking ms on first use (cold, 1 thread, pack order)\n")
    print("| form | draws | total ms | mean | p50 | p90 | p99 | max | draws > 16 ms | draws > 1 ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k, v in res.items():
        print(f"| {k} | {len(v)} | {sum(v):.0f} | {st.mean(v):.2f} | {q(v, .5):.2f} | {q(v, .9):.2f} | {q(v, .99):.2f} | {max(v):.1f} | {sum(x > 16 for x in v)} | {sum(x > 1 for x in v)} |")

# executable statistics: monolithic vs fast link vs optimised link
def stats(step, what):
    p = out / f"{step}.stats-{what}.csv"
    if not p.exists():
        return None
    d = defaultdict(dict)
    for r in csv.DictReader(open(p)):
        d[int(r["i"])][(r["executable"], r["stat"])] = float(r["value"])
    return d


mono = stats("pipestats8", "pipe-graphics")
fast = stats("gpllto1", "gpl-link")
opt = stats("gpllto1", "gpl-optimised-link")
if mono and fast:
    print("\n## Executable statistics, same pipelines (sum over executables; pairs where both exist)\n")
    keys = sorted({k[1] for v in mono.values() for k in v})
    print("| stat | monolithic | fast link | optimised link | fast/mono | opt/mono | pipelines differing (fast vs mono) |")
    print("|---|---|---|---|---|---|---|")
    common = [i for i in mono if i in fast and (not opt or i in opt)]
    for s in keys:
        tot = lambda d, i: sum(v for (e, n), v in d[i].items() if n == s)
        m = sum(tot(mono, i) for i in common)
        f = sum(tot(fast, i) for i in common)
        o = sum(tot(opt, i) for i in common) if opt else float("nan")
        diff = sum(tot(mono, i) != tot(fast, i) for i in common)
        print(f"| {s} | {m:.0f} | {f:.0f} | {o:.0f} | {f / m if m else float('nan'):.3f} | {o / m if m else float('nan'):.3f} | {diff} of {len(common)} |")

print("\n## Cache lines\n")
for f in sorted(out.glob("*.csv")):
    for line in open(f, errors="replace"):
        if line.startswith(("cache,", "binaries,", "context,", "note,", "pack,", "parts,", "spirv,", "device,", "gpl,", "error,", "breakdown,", "adapter,")):
            print(f"- {f.stem}: {line.strip()}")
