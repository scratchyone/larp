"""Concrete vectorised semantics (numpy), mirroring sem_z3 bit for bit.

Used for exhaustive checks and for synthesis fingerprints. Environments:
denorm preserve|ftz (perop is SMT-only), nan one (fixed canonical pattern,
configurable) | payload (deterministic hash of opcode+input bits). UFs are a
deterministic hash of (name, input bits): one fixed instance of the UF.
"""
import zlib
import numpy as np
from rules import INT_TYS, FLOAT_TYS, width, is_float, UF_OPS, RuleError
from sem_z3 import lit_bits

U64 = np.uint64
M64 = (1 << 64) - 1


def mask(w):
    return U64((1 << w) - 1) if w < 64 else U64(M64)


def mix(h):
    h = h.astype(U64)
    with np.errstate(over="ignore"):
        h ^= h >> U64(30)
        h *= U64(0xBF58476D1CE4E5B9)
        h ^= h >> U64(27)
        h *= U64(0x94D049BB133111EB)
        h ^= h >> U64(31)
    return h


class NpEnv:
    def __init__(self, denorm="preserve", nan="one", nan32=0x7FFFFFFF, nan16=0x7FFF,
                 sat_negzero=False, seed=0):
        self.denorm, self.nan = denorm, nan
        self.nanc = {"f32": nan32, "f16": nan16, "f64": 0x7FF8000000000001 if nan32 & 1 else 0x7FFFFFFFFFFFFFFF}
        self.sat_negzero = sat_negzero
        self.seed = seed

    def name(self):
        return "%s/nan-%s" % (self.denorm, self.nan)

    def uf(self, name, args, w):
        h = np.full(args[0].shape if args else (1,), (zlib.crc32(name.encode()) + self.seed * 0x9E3779B97F4A7C15) & M64, dtype=U64)
        for a in args:
            with np.errstate(over="ignore"):
                h = mix(h ^ a.astype(U64))
        return h & mask(w)

    @property
    def ftz(self):
        return self.denorm in ("ftz", "ftz_post")


def fparts(ty):
    e, s = FLOAT_TYS[ty]
    return e + s, e, s - 1


def fbits(ty, x):
    w, e, m = fparts(ty)
    expo = (x >> U64(m)) & U64((1 << e) - 1)
    mant = x & U64((1 << m) - 1)
    sign = (x >> U64(w - 1)) & U64(1)
    return sign, expo, mant, e, m


def is_nan(ty, x):
    s, ex, ma, e, m = fbits(ty, x)
    return (ex == U64((1 << e) - 1)) & (ma != 0)


def is_inf(ty, x):
    s, ex, ma, e, m = fbits(ty, x)
    return (ex == U64((1 << e) - 1)) & (ma == 0)


def is_denorm(ty, x):
    s, ex, ma, e, m = fbits(ty, x)
    return (ex == 0) & (ma != 0)


def is_zero(ty, x):
    w = fparts(ty)[0]
    return (x & U64((1 << (w - 1)) - 1)) == 0


def flush(ty, x, on):
    if ty != "f32" or not on:
        return x
    w = 32
    return np.where(is_denorm(ty, x), x & U64(1 << 31), x)


def to_f(ty, x):
    if ty == "f64":
        return x.astype(U64).view(np.float64)
    if ty == "f32":
        return x.astype(np.uint32).view(np.float32)
    return x.astype(np.uint16).view(np.float16)


def from_f(ty, f):
    if ty == "f64":
        return f.astype(np.float64).view(U64)
    if ty == "f32":
        return f.astype(np.float32).view(np.uint32).astype(U64)
    return f.astype(np.float16).view(np.uint16).astype(U64)


def to_signed(w, x):
    x = x.astype(U64)
    if w == 64:
        return x.view(np.int64)
    sx = x.astype(np.int64)
    return np.where(sx >= (1 << (w - 1)), sx - (1 << w), sx)


class NpEval:
    def __init__(self, env, varvals):
        self.env = env
        self.v = varvals
        self.n = len(next(iter(varvals.values()))) if varvals else 1

    def nan_result(self, op, ty, args):
        w, e, m = fparts(ty)
        if self.env.nan == "one":
            return np.full(self.n, self.env.nanc[ty], dtype=U64)
        raw = self.env.uf("nan_" + op, args, w)
        expmask = ((1 << e) - 1) << m
        quiet = 1 << (m - 1)
        return (raw & U64(((1 << w) - 1) & ~(expmask | quiet))) | U64(expmask | quiet)

    def arith(self, op, ty, args, fn):
        fl = [flush(ty, a, self.env.ftz) for a in args]
        with np.errstate(all="ignore"):
            r = fn(*[to_f(ty, a) for a in fl])
        rb = from_f(ty, r)
        rb = np.where(is_nan(ty, rb), self.nan_result(op, ty, args), rb)
        if self.env.denorm == "ftz" and ty == "f32" and op in ("fadd", "fsub", "fmul"):
            with np.errstate(all="ignore"):
                ex = fn(*[to_f(ty, a).astype(np.float64) for a in fl])  # exact for f32 +,-,* near tiny
            tiny = (ex != 0) & (np.abs(ex) < 2.0 ** -126)
            rb = np.where(tiny, rb & U64(1 << 31), rb)
        return flush(ty, rb, self.env.ftz)

    def ev(self, n):
        ty = n.ty
        if n.var is not None:
            return self.v[n.var], np.zeros(self.n, bool)
        if n.lit is not None:
            return np.full(self.n, lit_bits(n.lit, ty), dtype=U64), np.zeros(self.n, bool)
        sub = [self.ev(a) for a in n.args]
        b = [s[0] for s in sub]
        p = np.zeros(self.n, bool)
        for s in sub:
            p = p | s[1]
        if n.op == "select":
            c = b[0] == 1
            return np.where(c, b[1], b[2]), sub[0][1] | np.where(c, sub[1][1], sub[2][1])
        r, extra = self.op(n, b)
        r = r & mask(width(ty))
        if extra is not None:
            p = p | extra
        return r, p

    def op(self, n, b):
        op, ty = n.op, n.ty
        env = self.env
        if op.startswith("fact."):
            return self.fact(op[5:], n, b), None
        if op in UF_OPS:
            return env.uf(op, b, width(ty)), None
        aty = n.args[0].ty
        w = width(aty)
        mk = mask(w)
        with np.errstate(over="ignore"):
            if op == "add":
                return (b[0] + b[1]) & mk, None
            if op == "sub":
                return (b[0] - b[1]) & mk, None
            if op == "mul":
                return (b[0] * b[1]) & mk, None
        if op == "and":
            return b[0] & b[1], None
        if op == "or":
            return b[0] | b[1], None
        if op == "xor":
            return b[0] ^ b[1], None
        if op in ("udiv", "urem"):
            z = b[1] == 0
            d = np.where(z, U64(1), b[1])
            return (b[0] // d if op == "udiv" else b[0] % d), z
        if op in ("sdiv", "srem"):
            x, y = to_signed(w, b[0]), to_signed(w, b[1])
            bad = (y == 0) | ((x == -(1 << (w - 1))) & (y == -1))
            yy = np.where(bad, 1, y)
            q = np.trunc(x.astype(np.float64) / 1).astype(np.int64)  # placeholder for type
            q = np.where((x < 0) != (yy < 0), -(np.abs(x) // np.abs(yy)), np.abs(x) // np.abs(yy))
            r = x - q * yy
            res = q if op == "sdiv" else r
            return res.astype(np.int64).view(U64) & mk, bad
        if op in ("shl", "lshr", "ashr"):
            big = b[1] >= U64(w)
            s = np.where(big, U64(0), b[1])
            if op == "shl":
                r = (b[0] << s) & mk
            elif op == "lshr":
                r = b[0] >> s
            else:
                r = (to_signed(w, b[0]) >> s.astype(np.int64)).view(U64) & mk
            return r, big
        if op.startswith("icmp."):
            p = op[5:]
            x, y = b
            if p[0] == "s":
                x, y = to_signed(w, x), to_signed(w, y)
            c = {"eq": x == y, "ne": x != y, "ult": x < y, "ule": x <= y, "ugt": x > y,
                 "uge": x >= y, "slt": x < y, "sle": x <= y, "sgt": x > y, "sge": x >= y}[p]
            return c.astype(U64), None
        if op.startswith("fcmp."):
            p = op[5:]
            x, y = [to_f(aty, flush(aty, v, env.ftz)) for v in b]
            with np.errstate(all="ignore"):
                uno = np.isnan(x) | np.isnan(y)
                eq, lt, gt = x == y, x < y, x > y
            o = lambda c: ~uno & c
            u = lambda c: uno | c
            c = {"false": np.zeros(self.n, bool), "true": np.ones(self.n, bool), "oeq": o(eq),
                 "ogt": o(gt), "oge": o(gt | eq), "olt": o(lt), "ole": o(lt | eq),
                 "one": o(lt | gt), "ord": ~uno, "uno": uno, "ueq": u(eq), "ugt": u(gt),
                 "uge": u(gt | eq), "ult": u(lt), "ule": u(lt | eq), "une": u(lt | gt)}[p]
            return c.astype(U64), None
        if op in ("fadd", "fsub", "fmul"):
            fn = {"fadd": np.add, "fsub": np.subtract, "fmul": np.multiply}[op]
            return self.arith(op, ty, b, fn), None
        if op == "fneg":
            return b[0] ^ U64(1 << (width(ty) - 1)), None
        if op == "dx.fabs":
            return flush(ty, b[0], env.ftz) & U64((1 << (width(ty) - 1)) - 1), None
        if op in ("dx.round_ne", "dx.round_ni", "dx.round_pi", "dx.round_z"):
            fn = {"dx.round_ne": np.rint, "dx.round_ni": np.floor, "dx.round_pi": np.ceil,
                  "dx.round_z": np.trunc}[op]
            return self.arith(op, ty, b, fn), None
        if op == "dx.saturate":
            x = flush(ty, b[0], env.ftz)
            f = to_f(ty, x)
            one = from_f(ty, np.ones(1, np.float32))[0]
            with np.errstate(all="ignore"):
                r = np.where(np.isnan(f), U64(0),
                             np.where(f == 0, x if env.sat_negzero else U64(0),
                                      np.where(f < 0, U64(0), np.where(f > 1, one, x))))
            return flush(ty, r, env.ftz), None
        if op in ("dx.fmin", "dx.fmax"):
            x, y = [flush(ty, v, env.ftz) for v in b]
            fx, fy = to_f(ty, x), to_f(ty, y)
            with np.errstate(all="ignore"):
                nx, ny = np.isnan(fx), np.isnan(fy)
                better = fx < fy if op == "dx.fmin" else fx > fy
                worse = fx > fy if op == "dx.fmin" else fx < fy
            tie = env.uf(op + "_zero_tie", [b[0], b[1]], 1) == 1
            num = np.where(better, x, np.where(worse, y, np.where(x == y, x, np.where(tie, x, y))))
            r = np.where(nx & ny, self.nan_result(op, ty, b), np.where(nx, y, np.where(ny, x, num)))
            return flush(ty, r, env.ftz), None
        if op in ("dx.umin", "dx.umax", "dx.imin", "dx.imax"):
            x, y = b
            if op[3] == "i":
                sx, sy = to_signed(w, x), to_signed(w, y)
            else:
                sx, sy = x, y
            lt = sx < sy if op.endswith("min") else sx > sy
            return np.where(lt, x, y), None
        if op in ("dx.umad", "dx.imad"):
            with np.errstate(over="ignore"):
                return (b[0] * b[1] + b[2]) & mk, None
        if op in ("dx.ubfe", "dx.ibfe"):
            wd, of, v = b[0] & U64(31), b[1] & U64(31), b[2]
            m32 = U64(0xFFFFFFFF)

            def sh(x, s):
                if op == "dx.ubfe":
                    return x >> s
                return (to_signed(32, x) >> s.astype(np.int64)).view(U64) & m32
            inner = sh((v << (U64(32) - wd - of).clip(0, 31)) & m32, (U64(32) - wd).clip(0, 31))
            r = np.where(wd == 0, U64(0), np.where(wd + of < 32, inner, sh(v, of)))
            return r & m32, None
        if op == "dx.bfi":
            wd, of, v, rep = b[0] & U64(31), b[1] & U64(31), b[2], b[3]
            m32 = U64(0xFFFFFFFF)
            msk = (((U64(1) << wd) - U64(1)) << of) & m32
            return (((v << of) & msk) | (rep & ~msk)) & m32, None
        if op == "dx.countbits":
            x = b[0]
            c = np.zeros(self.n, U64)
            for i in range(32):
                c += (x >> U64(i)) & U64(1)
            return c, None
        if op == "dx.bitreverse":
            x = b[0]
            r = np.zeros(self.n, U64)
            for i in range(32):
                r |= ((x >> U64(i)) & U64(1)) << U64(31 - i)
            return r, None
        if op == "dx.firstbitlo":
            x = b[0]
            r = np.full(self.n, 0xFFFFFFFF, U64)
            for i in range(31, -1, -1):
                r = np.where((x >> U64(i)) & U64(1) == 1, U64(i), r)
            return r, None
        if op in ("dx.firstbithi", "dx.firstbitshi"):
            x = b[0]
            if op == "dx.firstbitshi":
                x = np.where(x >> U64(31) == 1, ~x & U64(0xFFFFFFFF), x)
            r = np.full(self.n, 0xFFFFFFFF, U64)
            for i in range(32):
                r = np.where((x >> U64(i)) & U64(1) == 1, U64(31 - i), r)
            return r, None
        if op in ("zext", "sext", "trunc", "bitcast"):
            src = n.args[0].ty
            if op == "sext":
                return to_signed(width(src), b[0]).view(U64) & mask(width(ty)), None
            return b[0] & mask(width(ty)), None
        if op in ("uitofp", "sitofp"):
            src = n.args[0].ty
            x = b[0]
            if op == "uitofp":
                f = exact_int_to_float(x.astype(object) if width(src) > 53 else x.astype(np.float64), ty)
            else:
                f = exact_int_to_float(to_signed(width(src), x).astype(np.float64), ty)
            return flush(ty, f, env.ftz), None
        if op in ("fptoui", "fptosi"):
            src = n.args[0].ty
            wd = width(ty)
            f = to_f(src, b[0]).astype(np.float64)
            if op == "fptoui":
                lo, hi = -1.0, float(2 ** wd)
            else:
                lo, hi = -float(2 ** (wd - 1)) - 1.0, float(2 ** (wd - 1))
            with np.errstate(all="ignore"):
                ok = ~np.isnan(f) & (f > lo) & (f < hi)
                t = np.where(ok, np.trunc(f), 0).astype(np.int64)
            r = t.view(U64) & mask(wd)
            return np.where(ok, r, env.uf(op + "_oor", [b[0]], wd)), None
        if op in ("fptrunc", "fpext"):
            src = n.args[0].ty
            x = flush(src, b[0], env.ftz)
            with np.errstate(all="ignore"):
                r = from_f(ty, to_f(src, x).astype({"f32": np.float32, "f16": np.float16, "f64": np.float64}[ty]))
            r = np.where(is_nan(ty, r), self.nan_result(op, ty, [b[0]]), r)
            return flush(ty, r, env.ftz), None
        raise RuleError("no concrete semantics for %s" % op)

    def fact(self, name, n, b):
        ty = n.args[0].ty
        x = b[0]
        if name == "const":
            return np.ones(self.n, U64)
        if name == "distinct_consts":
            return (x != b[1]).astype(U64)
        fl = is_float(ty)
        if name == "nonzero":
            if fl:
                r = ~is_zero(ty, x)
                if ty == "f32":
                    r &= ~is_denorm(ty, x)
            else:
                r = x != 0
        elif name == "finite":
            r = ~is_nan(ty, x) & ~is_inf(ty, x)
        elif name == "notnan":
            r = ~is_nan(ty, x)
        elif name == "notinf":
            r = ~is_inf(ty, x)
        elif name == "notdenorm":
            r = ~is_denorm(ty, x)
        elif name == "not_negzero":
            sg = (x >> U64(width(ty) - 1)) == 1
            r = ~(sg & (is_zero(ty, x) | is_denorm(ty, x)))
        elif name == "nonneg":
            if fl:
                r = ~is_nan(ty, x) & ((x >> U64(width(ty) - 1)) == 0)
            else:
                r = to_signed(width(ty), x) >= 0
        elif name in ("range", "srange"):
            lo, hi = b[1], b[2]
            if fl:
                fx, flo, fhi = to_f(ty, x), to_f(ty, lo), to_f(ty, hi)
                with np.errstate(all="ignore"):
                    r = ~np.isnan(fx) & (flo <= fx) & (fx <= fhi)
            elif name == "range":
                r = (lo <= x) & (x <= hi)
            else:
                w = width(ty)
                sx = to_signed(w, x)
                r = (to_signed(w, lo) <= sx) & (sx <= to_signed(w, hi))
        elif name == "knownbits":
            r = ((x & b[1]) == 0) & ((x & b[2]) == b[2])
        else:
            raise RuleError(name)
        return r.astype(U64)


def exact_int_to_float(f64, ty):
    """f64 holds the exact integer (|v| < 2^53); round once to ty (RNE)."""
    if ty == "f64":
        return np.asarray(f64, dtype=np.float64).view(U64)
    if ty == "f32":
        return np.asarray(f64, dtype=np.float64).astype(np.float32).view(np.uint32).astype(U64)
    return np.asarray(f64, dtype=np.float64).astype(np.float16).view(np.uint16).astype(U64)
