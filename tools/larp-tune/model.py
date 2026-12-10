#!/usr/bin/env python3
"""larp-tune cost model and round picker (SCR-1651).

  model.py pick   --pack P [--results R ...] --out OUT [--k 6] [--kappa 1.0] [--keep-only]
  model.py eval   --pack P --results R ...          # leave-one-program-out validation
  model.py best   --pack P --results R ... --out tune.json   # proven winners per program
  model.py selftest                                 # synthetic data: does the model learn?

Data:
  P/features.jsonl  one line per distinct variant (tune_gen): program, id, ref, knobs, tier,
                    invariant_slice, f{feature: count}
  R/results.jsonl   the timing lane's runs (handoffs/SCR-1651/PACK.md): program, variant
                    (sha16 | "ref"), ns, same_as_ref

Target: y = log(median ns of the variant / median ns of the reference), per program and
frame, so programs of any size share one model. Model: a bootstrap ensemble of gradient
boosted trees over (feature deltas against the reference, scaled by the reference's
instruction count; knob bits; stage; log reference size). Pick: per program, the k
variants with the lowest mean - kappa * std (exploration), among those the rules allow.
Before any timing exists the pick uses PRIOR (an instruction-cost heuristic), and says so.
"""
import argparse, collections, json, math, os, random, shutil, statistics, sys

KEEP_TIERS = {"Proven"}
KEEP_SLICES = {"none", "identical"}

# Cold-start prior: relative cost of one instruction of each kind (heuristic, labelled as such).
PRIOR = {
    "dxop.68": 6, "dxop.69": 6, "dxop.139": 6, "dxop.140": 6,       # buffer/raw buffer loads/stores
    "dxop.60": 10, "dxop.61": 10, "dxop.62": 10, "dxop.66": 10,     # samples, texture loads
    "dxop.80": 30, "dxop.216": 2, "dxop.217": 2, "dxop.218": 2,     # barrier, handles
    "phi": 0.3, "condbr": 2, "backedge": 4, "select": 1, "extract": 0.2, "cast.Bitcast": 0.1,
}


def load_pack(pack):
    rows = [json.loads(l) for l in open(os.path.join(pack, "features.jsonl"))]
    progs = collections.defaultdict(dict)
    for r in rows:
        progs[r["program"]][r["id"]] = r
    refs = {p: next(i for i, r in vs.items() if r["ref"]) for p, vs in progs.items()}
    return progs, refs


SAME = collections.Counter()


def load_results(dirs):
    """(program, variant) -> list of per-frame ratios to the reference; plus mismatches.
    SAME counts, per (program, variant), the distinct (frame, command) runs whose written
    bytes were identical to the reference's."""
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    bad = collections.Counter()
    same = collections.defaultdict(set)
    for d in dirs or []:
        path = d if d.endswith(".jsonl") else os.path.join(d, "results.jsonl")
        for l in open(path):
            r = json.loads(l)
            if "program" not in r or "ns" not in r:
                continue
            key = (r["program"], tuple(r.get("cmd", [])), r.get("frame"))
            runs[key][r["variant"]].append(r["ns"])
            if r["variant"] != "ref" and r.get("same_as_ref") is False:
                bad[(r["program"], r["variant"])] += 1
            if r["variant"] != "ref" and r.get("same_as_ref") is True and not r.get("warm"):
                same[(r["program"], r["variant"])].add((r.get("frame"), tuple(r.get("cmd", []))))
    ratios = collections.defaultdict(list)
    for (prog, _, _), by in runs.items():
        if "ref" not in by or len(by["ref"]) < 3:
            continue
        ref = statistics.median(by["ref"])
        for v, ns in by.items():
            if v != "ref" and len(ns) >= 3 and ref > 0:
                ratios[(prog, v)].append(math.log(statistics.median(ns) / ref))
    SAME.clear()
    SAME.update({k: len(v) for k, v in same.items()})
    return {k: statistics.median(v) for k, v in ratios.items()}, bad


def vectorize(progs, refs, keys=None):
    names = set()
    for vs in progs.values():
        for r in vs.values():
            names.update(r["f"])
    keys = keys or sorted(names)
    X, index = [], []
    for p, vs in progs.items():
        ref = vs[refs[p]]["f"]
        size = max(ref.get("insts", 1), 1)
        stage = p.split(":")[0]
        for vid, r in vs.items():
            f = r["f"]
            opt = int(r["knobs"]["opt"], 16)
            row = [(f.get(k, 0) - ref.get(k, 0)) / size for k in keys]
            row += [(opt >> b) & 1 for b in range(25)]
            row += [(r["knobs"]["host_float"] >> b) & 1 for b in range(3)]
            row += [float(stage == s) for s in ("cs", "ps", "vs", "ms")]
            row += [math.log(size)]
            X.append(row)
            index.append((p, vid))
    return X, index, keys


def prior_score(progs, refs, p, vid):
    ref = progs[p][refs[p]]["f"]
    f = progs[p][vid]["f"]
    size = max(ref.get("insts", 1), 1)
    w = lambda k: PRIOR.get(k, 1.0 if not k.startswith("dxop.") else 3.0)
    keys = set(f) | set(ref)
    keys.discard("insts"); keys.discard("blocks")
    return sum(w(k) * (f.get(k, 0) - ref.get(k, 0)) for k in keys) / size


class Ensemble:
    def __init__(self, n=8, seed=0):
        self.n, self.seed, self.models = n, seed, []

    def fit(self, X, y):
        import numpy as np, xgboost as xgb
        X, y = np.asarray(X, float), np.asarray(y, float)
        rng = np.random.default_rng(self.seed)
        self.models = []
        for i in range(self.n):
            idx = rng.integers(0, len(y), len(y))
            m = xgb.XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=2, random_state=self.seed + i,
                                 n_jobs=2, verbosity=0)
            m.fit(X[idx], y[idx])
            self.models.append(m)
        return self

    def predict(self, X):
        import numpy as np
        P = np.stack([m.predict(np.asarray(X, float)) for m in self.models])
        return P.mean(0), P.std(0)


def allowed(r, keep_only, real_frames=0):
    """keep_only: may the game use it. Proven (the default ship bar), or with real_frames > 0
    also Tested variants that the lane saw write bytes identical to the reference's on at
    least that many distinct real (frame, command) runs and never differ (Captain's second
    keep path, 2026-12-10). Never a variant that touches the invariant slice."""
    if r["ref"]:
        return False
    if keep_only:
        if r["invariant_slice"] not in KEEP_SLICES:
            return False
        if r["tier"] in KEEP_TIERS:
            return True
        return real_frames > 0 and r["tier"] == "Tested" and SAME[(r["program"], r["id"])] >= real_frames
    return r["tier"] != "Failed"


def cmd_pick(a):
    progs, refs = load_pack(a.pack)
    y, bad = load_results(a.results)
    X, index, _ = vectorize(progs, refs)
    measured = [(i, y[k]) for i, k in enumerate(index) if k in y]
    use_model = len(measured) >= 30 and len({index[i][0] for i, _ in measured}) >= 3
    if use_model:
        ens = Ensemble().fit([X[i] for i, _ in measured], [v for _, v in measured])
        mean, std = ens.predict(X)
        how = f"model: ensemble of {ens.n} on {len(measured)} measured variants"
    else:
        mean = [prior_score(progs, refs, p, v) for p, v in index]
        std = [0.0] * len(index)
        how = f"PRIOR (heuristic, cold start): only {len(measured)} measured variants"
    by = collections.defaultdict(list)
    for i, (p, v) in enumerate(index):
        r = progs[p][v]
        if not allowed(r, a.keep_only) or (p, v) in y or bad[(p, v)]:
            continue
        by[p].append((mean[i] - a.kappa * std[i], v))
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    os.makedirs(os.path.join(a.out, "dxil"))
    manifest = {"format": "larp-tune-pack v0", "picked_by": how, "programs": []}
    pm = json.load(open(os.path.join(a.pack, "manifest.json")))
    meta = {e["program"]: e for e in pm["programs"]}
    n = 0
    for p, cands in sorted(by.items()):
        cands.sort()
        pick = [v for _, v in cands[: a.k]]
        if not pick:
            continue
        e = meta[p]
        ids = [refs[p]] + pick
        for vid in ids:
            shutil.copy(os.path.join(a.pack, "dxil", vid + ".dxil"), os.path.join(a.out, "dxil", vid + ".dxil"))
        manifest["programs"].append({
            "program": p, "interface": e["interface"], "reference": refs[p],
            "variants": [{"id": v, "knobs": progs[p][v]["knobs"], "tier": progs[p][v]["tier"],
                          "invariant_slice": progs[p][v]["invariant_slice"]} for v in pick]})
        n += len(pick)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(f"{how}; picked {n} variants over {len(manifest['programs'])} programs -> {a.out}")


def spearman(a, b):
    import numpy as np
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def lopo(X, index, y, k=3):
    """Leave one program out: rank correlation and top-k regret (log ratio) per program."""
    import numpy as np
    pts = collections.defaultdict(list)
    for i, key in enumerate(index):
        if key in y:
            pts[key[0]].append(i)
    out = []
    for p, idx in pts.items():
        if len(idx) < 4:
            continue
        train = [i for q, js in pts.items() if q != p for i in js]
        if len(train) < 20:
            continue
        ens = Ensemble(n=3).fit([X[i] for i in train], [y[index[i]] for i in train])
        m, _ = ens.predict([X[i] for i in idx])
        truth = [y[index[i]] for i in idx]
        best = min(truth)
        chosen = min(truth[j] for j in np.argsort(m)[:k])
        out.append((p, spearman(list(m), truth), chosen - best, best))
    return out


def cmd_eval(a):
    progs, refs = load_pack(a.pack)
    y, _ = load_results(a.results)
    X, index, _ = vectorize(progs, refs)
    res = lopo(X, index, y)
    for p, rho, regret, best in res:
        print(f"{p}: spearman {rho:+.2f}  top-3 regret {math.expm1(regret)*100:.1f}%  best {math.expm1(best)*100:+.1f}%")
    if res:
        print(f"median spearman {statistics.median(r[1] for r in res):+.2f}, "
              f"median top-3 regret {math.expm1(statistics.median(r[2] for r in res))*100:.1f}% over {len(res)} programs")


def cmd_best(a):
    progs, refs = load_pack(a.pack)
    y, bad = load_results(a.results)
    out = {}
    for (p, v), r in y.items():
        rec = progs.get(p, {}).get(v)
        if not rec or not allowed(rec, True, a.real_frames) or bad[(p, v)]:
            continue
        if r < math.log(1 - a.min_gain) and (p not in out or r < out[p]["log_ratio"]):
            path = "proven" if rec["tier"] in KEEP_TIERS else f"real-frame ({SAME[(p, v)]} identical runs)"
            out[p] = {"variant": v, "knobs": rec["knobs"], "log_ratio": r, "tier": rec["tier"], "keep_path": path}
    json.dump(out, open(a.out, "w"), indent=1)
    with open(os.path.splitext(a.out)[0] + ".table", "w") as t:
        t.write("# larp-tune: this machine's proven winners (LARP_TUNE_TABLE)\n")
        for p, w in sorted(out.items()):
            t.write(f"{p.split(':')[1]} {w['knobs']['opt']} {w['knobs']['host_float']}  # {math.expm1(w['log_ratio'])*100:+.1f}%\n")
    print(f"{len(out)} programs with a kept winner -> {a.out}")


def cmd_mutate(a):
    """Configs for the next round: one and two live-bit flips of each program's best measured
    variants (and of its reference), not already in the pack; model-ranked when a model can be
    trained, else all of them up to --n per program."""
    progs, refs = load_pack(a.pack)
    y, _ = load_results(a.results)
    pm = json.load(open(os.path.join(a.pack, "manifest.json")))
    live = {e["program"]: int(e.get("live_bits", "0x1ffffff"), 16) for e in pm["programs"]}
    lines = []
    for p, vs in progs.items():
        have = {(int(r["knobs"]["opt"], 16), r["knobs"]["host_float"]) for r in vs.values()}
        measured = sorted((y[(p, v)], v) for v in vs if (p, v) in y)
        seeds = [vs[v]["knobs"] for _, v in measured[: a.seeds]] + [vs[refs[p]]["knobs"]]
        bits = [1 << b for b in range(25) if live.get(p, 0) >> b & 1]
        new = []
        for k in seeds:
            o, hf = int(k["opt"], 16), k["host_float"]
            for i, b in enumerate(bits):
                for c in [o ^ b] + [o ^ b ^ b2 for b2 in bits[i + 1:]]:
                    if (c, hf) not in have and (c, hf) not in new:
                        new.append((c, hf))
        random.Random(p).shuffle(new)
        for c, hf in new[: a.n]:
            lines.append(f"{p} 0x{c:x} {hf}")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"{len(lines)} new configs over {len(progs)} programs -> {a.out}")


def cmd_selftest(_):
    """Synthetic programs whose time is a hidden nonlinear function of the features: the
    model must rank variants of a program it has never seen better than chance."""
    rng = random.Random(1)
    progs, refs, y = {}, {}, {}
    keys = [f"k{i}" for i in range(12)]
    hidden = {k: rng.uniform(-1, 3) for k in keys}
    for pi in range(24):
        p = f"cs:{pi:016x}"
        base = {k: rng.randint(10, 500) for k in keys}
        base["insts"] = sum(base.values())
        vs = {}
        for vi in range(30):
            f = dict(base) if vi == 0 else {k: max(0, base[k] + rng.randint(-40, 40)) for k in keys}
            f["insts"] = sum(f[k] for k in keys)
            vid = f"{pi:08x}{vi:08x}"
            vs[vid] = {"program": p, "id": vid, "ref": vi == 0, "knobs": {"opt": hex(rng.getrandbits(25)), "host_float": 0},
                       "tier": "Proven", "invariant_slice": "none", "f": f}
            cost = lambda g: sum(hidden[k] * g[k] for k in keys) + 0.002 * max(0, g["k0"] - 300) ** 2
            if vi:
                y[(p, vid)] = math.log(cost(f) / cost(base)) + rng.gauss(0, 0.005)
        progs[p] = vs
        refs[p] = f"{pi:08x}{0:08x}"
    X, index, _ = vectorize(progs, refs)
    res = lopo(X, index, y)
    rho = statistics.median(r[1] for r in res)
    regret = statistics.median(r[2] for r in res)
    print(f"selftest: median spearman {rho:+.2f}, median top-3 regret {math.expm1(regret)*100:.2f}% over {len(res)} programs")
    assert rho > 0.6, "model does not learn the synthetic cost"


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pick", "eval", "best"):
        s = sp.add_parser(name)
        s.add_argument("--pack", required=True)
        s.add_argument("--results", nargs="*", default=[])
        if name != "eval":
            s.add_argument("--out", required=True)
        if name == "pick":
            s.add_argument("--k", type=int, default=6)
            s.add_argument("--kappa", type=float, default=1.0)
            s.add_argument("--keep-only", action="store_true")
        if name == "best":
            s.add_argument("--min-gain", type=float, default=0.02)
            s.add_argument("--real-frames", type=int, default=0,
                           help="also keep Tested variants bit-identical on this many real runs (0: Proven only)")
    s = sp.add_parser("mutate")
    s.add_argument("--pack", required=True)
    s.add_argument("--results", nargs="*", default=[])
    s.add_argument("--out", required=True)
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--n", type=int, default=40)
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"pick": cmd_pick, "eval": cmd_eval, "best": cmd_best, "mutate": cmd_mutate, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
