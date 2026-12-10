#!/usr/bin/env python3
"""Ruler-style rule synthesis over the DXIL-level op vocabulary.

  synth.py enum   --vars a:f32,b:f32 --ops fmul,fadd,select,fcmp.oeq --size 5 -o out.jsonl
  synth.py target --lhs '(select ...)' --cond '(finite ?a)' --vars a:f32,b:f32 --ops ... --size 5

enum: bottom-up enumeration over e-class representatives (one term per
fingerprint). A term whose fingerprint matches an existing class becomes a
candidate rule term -> representative. Fingerprints are the exact result bits
(and poison mask) on edge-biased input vectors under two concrete
environments (denorm preserve + canonical NaN A, denorm ftz + canonical NaN B,
opposite saturate -0 choices, fixed fmin/fmax tie hash). Candidates are
SMT-proven with prove.py's semantics, deduplicated up to variable renaming,
and minimised: a candidate is dropped when the accepted rules already rewrite
both sides to the same normal form.

target: enumerate cheaper right-hand sides for one given lhs under its
conditions (vectors are drawn from inputs that satisfy the conditions).
"""
import argparse
import itertools
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rules import Node, SIG, CONV, UF_OPS, width, is_float, parse, typed_rule, ALL_TYS
from sem_np import NpEnv, NpEval
from terms import var, lit, app, sexpr, size, edge_values
import prove
from egraph import equivalent, vars_of as vars_in

U64 = np.uint64


def cost(n):
    if n.var is not None or n.lit is not None:
        return 0
    return 1 + sum(cost(a) for a in n.args)


def make_envs():
    return [NpEnv("preserve", "one", nan32=0x7FFFFFFF, nan16=0x7FFF, sat_negzero=False, seed=3),
            NpEnv("ftz", "one", nan32=0x7FC00001, nan16=0x7E01, sat_negzero=True, seed=3)]


class Classes:
    def __init__(self, envs, nvec):
        self.envs = envs
        self.nvec = nvec
        self.by_fp = {}
        self.reps = {}  # ty -> list of (node, vals, pois)
        self.cands = []

    def fp(self, ty, vals, pois):
        h = [ty]
        for v, p in zip(vals, pois):
            h.append(np.where(p, U64(0xDEAD), v).tobytes())
            h.append(p.tobytes())
        return hash(tuple(h))

    def add(self, node, vals, pois, mk_cand=True):
        key = self.fp(node.ty, vals, pois)
        if all(p.all() for p in pois):
            return False  # always poison: useless
        if key in self.by_fp:
            rep = self.by_fp[key]
            if mk_cand:
                self.cands.append((node, rep))
            return False
        self.by_fp[key] = node
        self.reps.setdefault(node.ty, []).append((node, vals, pois))
        return True


def eval_op(env, n, child_vals, nvec):
    ev = NpEval(env, {"_": np.zeros(nvec, U64)})
    ev.n = nvec
    r, extra = ev.op(n, child_vals)
    from sem_np import mask
    r = r & mask(width(n.ty))
    return r, extra


def op_shapes(ops, tys):
    """Concrete (op, result ty, arg tys) instances for the requested ops and types."""
    out = []
    for op in ops:
        if op in CONV:
            for s in tys:
                for d in tys:
                    if s == d:
                        continue
                    ok = {
                        "zext": not is_float(s) and not is_float(d) and width(s) < width(d),
                        "sext": not is_float(s) and not is_float(d) and width(s) < width(d),
                        "trunc": not is_float(s) and not is_float(d) and width(s) > width(d),
                        "fptoui": is_float(s) and not is_float(d) and d != "i1",
                        "fptosi": is_float(s) and not is_float(d) and d != "i1",
                        "uitofp": not is_float(s) and is_float(d) and s != "i1",
                        "sitofp": not is_float(s) and is_float(d) and s != "i1",
                        "fptrunc": s == "f32" and d == "f16",
                        "fpext": s == "f16" and d == "f32",
                        "bitcast": width(s) == width(d) and is_float(s) != is_float(d),
                    }[op]
                    if ok:
                        out.append((op, d, [s]))
            continue
        sig, rs = SIG[op]
        letters = sorted({k for k in sig + [rs] if k in ("I", "F", "X")})
        doms = {"I": [t for t in tys if not is_float(t)], "F": [t for t in tys if is_float(t)],
                "X": list(tys)}
        for combo in itertools.product(*[doms[l] for l in letters]):
            m = dict(zip(letters, combo))
            if "I" in m and m["I"] == "i1" and op not in ("and", "or", "xor", "icmp.eq", "icmp.ne"):
                continue

            def T(k):
                if k in m:
                    return m[k]
                if k == "B":
                    return "i1"
                return k
            args = [T(k) for k in sig]
            res = T(rs)
            if res not in tys or any(a not in tys for a in args):
                continue
            out.append((op, res, args))
    return out


def enumerate_terms(cls, leaves, shapes, max_size, deadline, max_terms):
    """leaves: list of (node, vals, pois). Bottom-up by size over representatives."""
    by_size = {1: []}
    for node, vals, pois in leaves:
        if cls.add(node, vals, pois, mk_cand=False):
            by_size[1].append((node, vals, pois))
    count = 0
    for s in range(2, max_size + 1):
        by_size[s] = []
        for op, res, args in shapes:
            k = len(args)
            # distribute s-1 among k children
            for parts in compositions(s - 1, k):
                pools = []
                for p, aty in zip(parts, args):
                    pools.append([t for t in by_size.get(p, []) if t[0].ty == aty])
                if any(not p for p in pools):
                    continue
                for combo in itertools.product(*pools):
                    if time.time() > deadline or count > max_terms:
                        return count
                    n = app(op, res, *[c[0] for c in combo])
                    vals, pois = [], []
                    try:
                        for ei, env in enumerate(cls.envs):
                            p = np.zeros(cls.nvec, bool)
                            if op != "select":
                                r, extra = eval_op(env, n, [c[1][ei] for c in combo], cls.nvec)
                            if op == "select":
                                c0 = combo[0][1][ei] == 1
                                p = combo[0][2][ei] | np.where(c0, combo[1][2][ei], combo[2][2][ei])
                                r = np.where(c0, combo[1][1][ei], combo[2][1][ei])
                            else:
                                for c in combo:
                                    p = p | c[2][ei]
                                if extra is not None:
                                    p = p | extra
                            vals.append(r)
                            pois.append(p)
                    except Exception as e:  # noqa
                        continue
                    count += 1
                    if cls.add(n, vals, pois):
                        by_size[s].append((n, vals, pois))
    return count


def compositions(n, k):
    if k == 0:
        if n == 0:
            yield ()
        return
    if k == 1:
        if n >= 1:
            yield (n,)
        return
    for i in range(1, n - k + 2):
        for rest in compositions(n - i, k - 1):
            yield (i,) + rest


def canon(lhs_s, rhs_s):
    """Rename variables by first appearance across lhs then rhs."""
    import re
    names = []
    for m in re.finditer(r"\?[A-Za-z0-9_]+", lhs_s + " " + rhs_s):
        if m.group(0) not in names:
            names.append(m.group(0))
    mp = {n: "?v%d" % i for i, n in enumerate(names)}
    f = lambda s: re.sub(r"\?[A-Za-z0-9_]+", lambda m: mp[m.group(0)], s)
    return f(lhs_s), f(rhs_s)


# ---- minimisation: rewrite with accepted rules to normal form ------------------------------

def match(pat, t, b):
    if pat.var is not None:
        if pat.var in b:
            return sexpr(b[pat.var]) == sexpr(t) and b[pat.var].ty == t.ty
        if pat.ty != t.ty:
            return False
        b[pat.var] = t
        return True
    if pat.lit is not None:
        return t.lit == pat.lit and t.ty == pat.ty
    if t.op != pat.op or t.ty != pat.ty or len(t.args) != len(pat.args):
        return False
    return all(match(p, x, b) for p, x in zip(pat.args, t.args))


def subst(pat, b):
    if pat.var is not None:
        return b[pat.var]
    if pat.lit is not None:
        return pat
    return app(pat.op, pat.ty, *[subst(a, b) for a in pat.args])


def rewrite_once(t, rules):
    for l, r in rules:
        b = {}
        if match(l, t, b):
            return subst(r, b), True
    if t.args:
        new = []
        ch = False
        for a in t.args:
            x, c = rewrite_once(a, rules)
            new.append(x)
            ch = ch or c
        if ch:
            return app(t.op, t.ty, *new), True
    return t, False


def normal(t, rules, limit=30):
    for _ in range(limit):
        t, c = rewrite_once(t, rules)
        if not c:
            break
    return sexpr(t)


def orient(a, b):
    """lhs = the costlier side (ties: longer text)."""
    ka, kb = (cost(a), len(sexpr(a))), (cost(b), len(sexpr(b)))
    return (a, b) if ka >= kb else (b, a)


def run_enum(a):
    rng = random.Random(a.seed)
    vars_ = [v.split(":") for v in a.vars.split(",")]
    tys = sorted(set(a.tys.split(",")) | {t for _, t in vars_} | {"i1"})
    ops = [o for o in a.ops.split(",") if o]
    envs = make_envs()
    nvec = a.nvec
    inputs = {"?" + n: edge_values(t, rng, nvec) for n, t in vars_}
    leaves = []
    for n, t in vars_:
        leaves.append((var("?" + n, t), [inputs["?" + n]] * len(envs), [np.zeros(nvec, bool)] * len(envs)))
    consts = a.consts.split(",") if a.consts else []
    for c in consts:
        ctext, cty = c.rsplit(":", 1)
        node = lit(ctext, cty)
        ev = NpEval(envs[0], {"_": np.zeros(nvec, U64)})
        ev.n = nvec
        v, p = ev.ev(node)
        leaves.append((node, [v] * len(envs), [p] * len(envs)))
    cls = Classes(envs, nvec)
    shapes = op_shapes(ops, tys)
    t0 = time.time()
    n = enumerate_terms(cls, leaves, shapes, a.size, t0 + a.budget, a.max_terms)
    print("enumerated %d terms, %d classes, %d candidates in %.1fs" % (
        n, len(cls.by_fp), len(cls.cands), time.time() - t0), file=sys.stderr)
    return verify_and_minimise(cls.cands, a, vars_)


def verify_and_minimise(cands, a, vars_):
    seen = set()
    todo = []
    for x, y in cands:
        l, r = orient(x, y)
        ls, rs = canon(sexpr(l), sexpr(r))
        if (ls, rs) in seen or ls == rs:
            continue
        seen.add((ls, rs))
        todo.append((cost(l) + cost(r), l, r))
    todo.sort(key=lambda t: (t[0], len(sexpr(t[1]))))
    accepted = []
    acc_pairs = []
    acc_all = []
    out = open(a.out, "w") if a.out else sys.stdout
    stats = {"candidates": len(todo), "proven": 0, "proven-required": 0, "refuted": 0, "derivable": 0,
             "timeout": 0}
    t0 = time.time()
    for _, l, r in todo:
        if time.time() - t0 > a.verify_budget:
            break
        if not vars_in(l) and not vars_in(r):
            continue  # constant folding, not a rule
        if equivalent(l, r, acc_pairs, iters=a.egraph_iters):
            stats["derivable"] += 1
            continue
        vt = {}
        collect_vars(l, vt)
        collect_vars(r, vt)
        rule = {"id": "synth.%d" % len(accepted), "ty": l.ty, "lhs": sexpr(l), "rhs": sexpr(r),
                "vars": vt}
        res = prove.prove_rule(rule, prove.ENVS, a.timeout)
        v = res["verdict"]
        if v in ("proven", "proven-required"):
            stats[v] += 1
            rule["verdict"] = v
            rule["proven_envs"] = res["proven_envs"]
            rule["failed_envs"] = res["failed_envs"]
            rule["lhs_may_be_poison"] = res["lhs_may_be_poison"]
            rule["cost"] = [cost(l), cost(r)]
            rule["query_sha256"] = [c["query_sha256"] for c in res["checks"]]
            rule["solver"] = res.get("solver")
            accepted.append(rule)
            usable = v == "proven" or a.use_required
            acc_all.append((l, r, usable))
            if usable:
                acc_pairs.append((l, r))
            out.write(json.dumps(rule) + "\n")
            out.flush()
        elif v == "counterexample":
            stats["refuted"] += 1
        else:
            stats["timeout"] += 1
    # post-pass: drop rules derivable from the others (largest first)
    if a.post_minimise:
        keep = list(zip(accepted, acc_all))
        if keep:
            i = len(keep) - 1
            t1 = time.time()
            while i >= 0 and time.time() - t1 < a.verify_budget:
                rule, (l, r, _u) = keep[i]
                others = [(p[0], p[1]) for j, (_, p) in enumerate(keep) if j != i and p[2]]
                if equivalent(l, r, others, iters=a.egraph_iters):
                    keep.pop(i)
                    stats["post_dropped"] = stats.get("post_dropped", 0) + 1
                i -= 1
            accepted = [k[0] for k in keep]
    if a.out:
        out.close()
        with open(a.out, "w") as f:
            for r in accepted:
                f.write(json.dumps(r) + "\n")
    stats["final"] = len(accepted)
    print(json.dumps(stats), file=sys.stderr)
    return accepted


def collect_vars(n, acc):
    if n.var is not None:
        acc[n.var] = n.ty
    for x in n.args:
        collect_vars(x, acc)


def run_target(a):
    """Find cheaper rhs for a given lhs (+conds)."""
    rng = random.Random(a.seed)
    rule = {"lhs": a.lhs, "rhs": a.lhs, "cond": a.cond or [], "vars": {}}
    vars_ = [v.split(":") for v in a.vars.split(",")]
    rule["vars"] = {"?" + n: t for n, t in vars_}
    vt, lhs, _, conds = typed_rule(rule, None)
    envs = make_envs()
    # sample inputs satisfying the conditions in both envs
    pool = 40 * a.nvec
    ins = {"?" + n: edge_values(t, rng, pool) for n, t in vars_}
    ok = np.ones(pool, bool)
    for env in envs:
        ev = NpEval(env, ins)
        for c in conds:
            cb, cp = ev.ev(c)
            ok &= (cb == 1) & ~cp
    idx = np.nonzero(ok)[0][: a.nvec]
    nvec = len(idx)
    print("vectors satisfying conditions: %d" % nvec, file=sys.stderr)
    inputs = {k: v[idx] for k, v in ins.items()}
    target_vals, target_p = [], []
    for env in envs:
        lb, lp = NpEval(env, inputs).ev(lhs)
        target_vals.append(lb)
        target_p.append(lp)
    tys = sorted(set(a.tys.split(",")) | {t for _, t in vars_} | {"i1", lhs.ty})
    ops = [o for o in a.ops.split(",") if o]
    cls = Classes(envs, nvec)
    tkey = cls.fp(lhs.ty, target_vals, target_p)
    leaves = [(var("?" + n, t), [inputs["?" + n]] * 2, [np.zeros(nvec, bool)] * 2) for n, t in vars_]
    for c in (a.consts.split(",") if a.consts else []):
        ctext, cty = c.rsplit(":", 1)
        node = lit(ctext, cty)
        ev = NpEval(envs[0], {"_": np.zeros(nvec, U64)})
        ev.n = nvec
        v, p = ev.ev(node)
        leaves.append((node, [v] * 2, [p] * 2))
    t0 = time.time()
    n = enumerate_terms(cls, leaves, op_shapes(ops, tys), a.size, t0 + a.budget, a.max_terms)
    hits = []
    if tkey in cls.by_fp:
        hits.append(cls.by_fp[tkey])
    for x, rep in cls.cands:
        if rep is cls.by_fp.get(tkey):
            hits.append(x)
    hits.sort(key=lambda h: (cost(h), len(sexpr(h))))
    print("enumerated %d terms; %d rhs candidates match lhs fingerprint" % (n, len(hits)), file=sys.stderr)
    out = open(a.out, "w") if a.out else sys.stdout
    found = []
    for h in hits[: a.max_verify]:
        if cost(h) >= cost(lhs) and not a.keep_equal_cost:
            continue
        r = dict(id="target.%d" % len(found), ty=lhs.ty, lhs=a.lhs, rhs=sexpr(h), cond=a.cond or [],
                 vars=rule["vars"])
        res = prove.prove_rule(r, prove.ENVS, a.timeout)
        r["verdict"] = res["verdict"]
        r["proven_envs"] = res["proven_envs"]
        r["failed_envs"] = res["failed_envs"]
        r["cost"] = [cost(lhs), cost(h)]
        print("%-16s cost %d->%d  %s" % (res["verdict"], cost(lhs), cost(h), sexpr(h)), file=sys.stderr)
        if res["verdict"] in ("proven", "proven-required"):
            found.append(r)
            out.write(json.dumps(r) + "\n")
            out.flush()
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["enum", "target"])
    ap.add_argument("--vars", required=True, help="a:f32,b:f32")
    ap.add_argument("--tys", default="", help="extra intermediate types")
    ap.add_argument("--ops", required=True)
    ap.add_argument("--consts", default="", help="0.0:f32,-0.0:f32,1:i32")
    ap.add_argument("--size", type=int, default=5)
    ap.add_argument("--nvec", type=int, default=384)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--budget", type=float, default=600, help="enumeration seconds")
    ap.add_argument("--verify-budget", type=float, default=1800)
    ap.add_argument("--max-terms", type=int, default=2_000_000)
    ap.add_argument("--max-verify", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=20000)
    ap.add_argument("--use-required", action="store_true",
                    help="use proven-required rules (not only fully proven) for minimisation")
    ap.add_argument("--egraph-iters", type=int, default=2)
    ap.add_argument("--no-post-minimise", dest="post_minimise", action="store_false")
    ap.add_argument("--keep-equal-cost", action="store_true")
    ap.add_argument("--lhs")
    ap.add_argument("--cond", action="append")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    a.tys = ",".join(t for t in a.tys.split(",") if t) or "i1"
    import warnings
    warnings.filterwarnings("ignore")
    if a.mode == "enum":
        run_enum(a)
    else:
        run_target(a)


if __name__ == "__main__":
    main()
