#!/usr/bin/env python3
"""Bit-exact prover for e-graph rewrite rules (DXIL level).

usage: prove.py rules.jsonl [-o rules-proven.jsonl] [--timeout ms] [--only id,...]
                            [--envs preserve/one,ftz/one,...] [--exhaustive N]

A rule is PROVEN when, for every type it claims and every environment
(denorm preserve|ftz|perop  x  NaN one|payload), z3 shows
    conds hold and are not poison, lhs is not poison
      ==>  rhs is not poison and bits(lhs) == bits(rhs)
is valid (negation unsat). Bits are compared exactly (-0.0 != +0.0, NaN
payloads compared bit for bit; in nan-one mode arithmetic NaNs are one
unknown pattern, in nan-payload mode an unknown function of opcode+inputs).
"""
import argparse
import hashlib
import json
import struct
import sys
import time
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import z3
from rules import load_rules, typed_rule, rule_types, RuleError, width, is_float, instances
from sem_z3 import Env, Eval

ENVS = [("preserve", "one"), ("ftz", "one"), ("ftz_post", "one"), ("perop", "one"),
        ("preserve", "payload"), ("ftz", "payload"), ("ftz_post", "payload"), ("perop", "payload")]
# what T4 (HOME-2994) requires for a Layer-A "proven": both global denorm modes (ftz in
# both tininess flavours), NaN-as-one-value for arithmetic results (payload passthrough is
# exact in both).
REQUIRED = {("preserve", "one"), ("ftz", "one"), ("ftz_post", "one")}
# the measured NVIDIA D3D12 target (HOME-3011, RTX 5070 Ti, driver 621.24): fp32 FTZ with
# tininess before rounding, NaN results canonical (0x7fffffff)
NVIDIA = {("ftz", "one")}


def fmt_val(ty, v):
    if v is None:
        return None
    s = {"bits": "0x%0*x" % ((width(ty) + 3) // 4, v), "ty": ty}
    if ty == "f32":
        s["f"] = repr(struct.unpack("<f", struct.pack("<I", v))[0])
    elif ty == "f16":
        import numpy as np
        s["f"] = repr(float(np.array([v], dtype=np.uint16).view(np.float16)[0]))
    elif width(ty) > 1 and v >= 1 << (width(ty) - 1):
        s["s"] = v - (1 << width(ty))
    return s


def mval(m, e):
    r = m.eval(e, model_completion=True)
    if z3.is_bv_value(r):
        return r.as_long()
    if z3.is_true(r):
        return True
    if z3.is_false(r):
        return False
    return str(r)


def check_one(rule, ty, denorm, nan, timeout_ms, typed=None):
    vt, lhs, rhs, conds = typed if typed is not None else typed_rule(rule, ty)
    env = Env(denorm, nan)
    vb = {v: z3.BitVec("v" + v[1:], width(t)) for v, t in vt.items()}
    ev = Eval(env, vb)
    lb, lp = ev.ev(lhs)
    rb, rp = ev.ev(rhs)
    cs = []
    for c in conds:
        cb, cp = ev.ev(c)
        cs.append(z3.And(cb == 1, z3.Not(cp)))
    pre = z3.And(*(cs + env.side)) if (cs or env.side) else z3.BoolVal(True)
    def has_float(n):
        return is_float(n.ty) or any(has_float(a) for a in n.args)
    flt = any(has_float(x) for x in [lhs, rhs] + conds)
    mk = (lambda: z3.SolverFor("QF_BVFP")) if flt else (lambda: z3.SolverFor("QF_BV"))
    goal = z3.And(pre, z3.Not(lp), z3.Or(rp, lb != rb))
    # case-split i1 variables: after substitution z3's simplifier usually makes the two
    # sides syntactically equal (select hoisting over fp ops is otherwise slow)
    bools = [vb[v] for v, t in vt.items() if t == "i1"][:4]
    goals = []
    for bits in range(1 << len(bools)):
        g = goal
        if bools:
            g = z3.substitute(goal, *[(bv, z3.BitVecVal((bits >> i) & 1, 1)) for i, bv in enumerate(bools)])
        g = z3.simplify(g)
        if not z3.is_false(g):
            goals.append(g)
    t0 = time.time()
    r = z3.unsat
    s = None
    hashes = []
    for g in goals:
        s = mk()
        s.set("timeout", timeout_ms)
        s.add(g)
        hashes.append(hashlib.sha256(s.to_smt2().encode()).hexdigest())
        rr = s.check()
        if rr == z3.sat:
            r = rr
            break
        if rr == z3.unknown:
            r = rr
    if s is None:
        s = mk()
    qhash = hashlib.sha256("".join(hashes).encode()).hexdigest()
    dt = time.time() - t0
    out = {"env": "%s/nan-%s" % (denorm, nan), "secs": round(dt, 3), "query_sha256": qhash,
           "types": vt, "root": lhs.ty}
    if r == z3.unsat:
        out["result"] = "unsat"
        # side info: is the precondition satisfiable, can lhs be poison?
        s2 = mk()
        s2.set("timeout", timeout_ms)
        s2.add(pre)
        v = s2.check()
        out["vacuous"] = (v == z3.unsat)
        s2.add(lp)
        out["lhs_may_be_poison"] = (s2.check() != z3.unsat)
    elif r == z3.sat:
        m = s.model()
        out["result"] = "sat"
        cex = {v: fmt_val(vt[v], mval(m, b)) for v, b in vb.items()}
        out["cex"] = cex
        out["lhs"] = fmt_val(lhs.ty, mval(m, lb))
        out["rhs"] = fmt_val(lhs.ty, mval(m, rb))
        out["rhs_poison"] = mval(m, rp)
        envc = {}
        for k, c in env.consts.items():
            val = mval(m, c)
            envc[k] = val if not isinstance(val, int) or isinstance(val, bool) else hex(val)
        if envc:
            out["env_choice"] = envc
    else:
        out["result"] = "unknown"
        out["reason"] = s.reason_unknown() if r == z3.unknown else "?"
    return out


def contraction_edges(t, acc=None):
    """fmul feeding fadd/fsub (what a driver may fuse into an fma), as text."""
    from rules import unparse
    acc = [] if acc is None else acc
    if isinstance(t, tuple):
        head = t[0].split(":")[0]
        if head in ("fadd", "fsub"):
            for x in t[1:]:
                if isinstance(x, tuple) and x[0].split(":")[0] == "fmul":
                    acc.append(head + "<" + unparse(x))
        for x in t[1:]:
            contraction_edges(x, acc)
    return acc


def prove_rule(rule, envs, timeout_ms):
    res = {"id": rule.get("id"), "num": rule.get("num"), "tier": rule.get("tier"), "lhs": rule["lhs"], "rhs": rule["rhs"],
           "cond": rule.get("cond", []), "ty": rule.get("ty"), "checks": []}
    try:
        ninst = 0
        for ty in rule_types(rule):
            for _vt, typed in instances(rule, ty):
                ninst += 1
                for d, n in envs:
                    c = check_one(rule, ty, d, n, timeout_ms, typed)
                    res["checks"].append(c)
    except (RuleError, z3.Z3Exception) as e:
        res["verdict"] = "error"
        res["error"] = str(e)
        return res
    ok = {tuple(c["env"].split("/nan-")) for c in res["checks"] if c["result"] == "unsat"}
    bad = [c for c in res["checks"] if c["result"] == "sat"]
    unk = [c for c in res["checks"] if c["result"] == "unknown"]
    ntys = ninst
    per_env = {}
    for c in res["checks"]:
        per_env.setdefault(c["env"], []).append(c["result"])
    proven_envs = sorted(e for e, rs in per_env.items() if all(r == "unsat" for r in rs) and len(rs) == ntys)
    res["proven_envs"] = proven_envs
    res["failed_envs"] = sorted({c["env"] for c in bad})
    res["timeout_envs"] = sorted({c["env"] for c in unk})
    need = {"%s/nan-%s" % e for e in REQUIRED if e in envs}
    allenv = {"%s/nan-%s" % e for e in envs}
    if any(c.get("vacuous") for c in res["checks"]):
        res["vacuous"] = True
    if set(proven_envs) >= allenv:
        res["verdict"] = "proven"
    elif need and set(proven_envs) >= need:
        res["verdict"] = "proven-required"  # T4's bar; fails some stricter env
    elif {"%s/nan-%s" % e for e in NVIDIA} <= set(proven_envs):
        res["verdict"] = "proven-nvidia"  # holds on the measured target only
    elif bad:
        res["verdict"] = "counterexample"
    else:
        res["verdict"] = "timeout"
    res["nan_payload_exact"] = all(("%s/nan-payload" % d) in proven_envs for d, n in envs if n == "payload") \
        if any(n == "payload" for _, n in envs) else None
    res["lhs_may_be_poison"] = any(c.get("lhs_may_be_poison") for c in res["checks"])
    res["solver"] = "z3 " + z3.get_version_string()
    from rules import parse
    try:
        res["contraction_sensitive"] = sorted(contraction_edges(parse(rule["lhs"]))) != \
            sorted(contraction_edges(parse(rule["rhs"])))
        rh = lambda s: (parse(s)[0].split(":")[0] if isinstance(parse(s), tuple) else "")
        # a root fmul appearing/disappearing changes whether the CONSUMER fadd can fuse
        res["root_fmul_changes"] = (rh(rule["lhs"]) == "fmul") != (rh(rule["rhs"]) == "fmul")
    except Exception:  # noqa
        res["contraction_sensitive"] = None
    return res


def _job(args):
    r, envs, timeout, exh = args
    t0 = time.time()
    res = prove_rule(r, envs, timeout)
    if exh and res["verdict"] != "error":
        import exhaust
        try:
            res["exhaustive"] = exhaust.check_rule(r, exh)
        except Exception as e:  # noqa
            res["exhaustive"] = {"error": str(e)}
    res["secs"] = round(time.time() - t0, 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rules")
    ap.add_argument("-o", "--out")
    ap.add_argument("--timeout", type=int, default=60000)
    ap.add_argument("--only")
    ap.add_argument("--envs")
    ap.add_argument("--exhaustive", type=int, default=0,
                    help="also check exhaustively (numpy) when total input bits <= N")
    ap.add_argument("-q", action="store_true")
    ap.add_argument("-j", type=int, default=1, help="parallel worker processes")
    a = ap.parse_args()
    envs = ENVS
    if a.envs:
        envs = [tuple(e.split("/")) for e in a.envs.split(",")]
    rules = load_rules(a.rules)
    if a.only:
        keep = set(a.only.split(","))
        rules = [r for r in rules if r.get("id") in keep]
    outf = open(a.out, "w") if a.out else None
    summary = {}
    work = [(r, envs, a.timeout, a.exhaustive) for r in rules]
    if a.j > 1:
        import multiprocessing as mp
        it = mp.Pool(a.j).imap(_job, work)
    else:
        it = map(_job, work)
    for res in it:
        summary[res["verdict"]] = summary.get(res["verdict"], 0) + 1
        line = json.dumps(res)
        if outf:
            outf.write(line + "\n")
            outf.flush()
        if not a.q:
            msg = "%-40s %-16s %5.1fs" % (res["id"], res["verdict"], res["secs"])
            if res["verdict"] not in ("proven", "error"):
                msg += "  failed=" + ",".join(res["failed_envs"]) if res["failed_envs"] else ""
                for c in res["checks"]:
                    if c["result"] == "sat":
                        msg += "\n    %s cex %s lhs=%s rhs=%s" % (
                            c["env"], {k: (v["bits"], v.get("f")) for k, v in c["cex"].items()},
                            c["lhs"]["bits"], c["rhs"]["bits"] + (" (rhs poison)" if c.get("rhs_poison") else ""))
                        break
            if res["verdict"] == "error":
                msg += "  " + res["error"]
            if "exhaustive" in res:
                msg += "  exhaustive=" + json.dumps(res["exhaustive"])
            print(msg, flush=True)
    print(json.dumps(summary), file=sys.stderr)


if __name__ == "__main__":
    main()
