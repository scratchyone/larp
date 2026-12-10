"""Exhaustive concrete check of a rule when its inputs total <= N bits.

Runs every input combination through sem_np for denorm preserve|ftz x NaN
one|payload (two canonical-NaN patterns and two payload-hash seeds), checking
conds & !poison(lhs) => !poison(rhs) & lhs == rhs. A cross-check of the SMT
proof's encoding, not a replacement (UFs are fixed hash instances here).
"""
import numpy as np
from rules import typed_rule, rule_types, width
from sem_np import NpEnv, NpEval

U64 = np.uint64
CHUNK = 1 << 22


def envs():
    return [NpEnv("preserve", "one"), NpEnv("ftz", "one"),
            NpEnv("preserve", "one", nan32=0x7FC00000, nan16=0x7E00, sat_negzero=True),
            NpEnv("ftz", "one", nan32=0xFFC00000, nan16=0xFE00),
            NpEnv("preserve", "payload", seed=1), NpEnv("ftz", "payload", seed=2),
            NpEnv("ftz_post", "one"), NpEnv("ftz", "one", nan32=0x7FFFFFFF)]


def check_rule(rule, maxbits):
    out = {}
    for ty in rule_types(rule):
        vt, lhs, rhs, conds = typed_rule(rule, ty)
        names = list(vt)
        ws = [width(vt[v]) for v in names]
        total = sum(ws)
        key = ty or "any"
        if total > maxbits:
            out[key] = "skipped(%d bits)" % total
            continue
        N = 1 << total
        bad = None
        for env in envs():
            for start in range(0, N, CHUNK):
                idx = np.arange(start, min(N, start + CHUNK), dtype=U64)
                vals = {}
                sh = 0
                for v, w in zip(names, ws):
                    vals[v] = (idx >> U64(sh)) & U64((1 << w) - 1)
                    sh += w
                if not names:
                    vals = {}
                ev = NpEval(env, vals) if vals else NpEval(env, {"_": idx})
                lb, lp = ev.ev(lhs)
                rb, rp = ev.ev(rhs)
                ok = ~lp
                for c in conds:
                    cb, cp = ev.ev(c)
                    ok &= (cb == 1) & ~cp
                badm = ok & (rp | (lb != rb))
                if badm.any():
                    k = int(np.argmax(badm))
                    bad = {"env": env.name(), "inputs": {v: hex(int(vals[v][k])) for v in names},
                           "lhs": hex(int(lb[k])), "rhs": hex(int(rb[k])) + (" poison" if rp[k] else "")}
                    break
            if bad:
                break
        out[key] = {"inputs": N, "result": "mismatch", "first": bad} if bad else {"inputs": N, "result": "equal"}
    return out
