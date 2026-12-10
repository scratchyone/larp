"""Bit-precise SMT semantics (z3) of the DXIL-level rule ops.

Every value is a bitvector of its type's width plus a poison flag. Floats are
decoded to SMT FP only inside arithmetic and re-encoded to bits, so bit
patterns (NaN payloads, -0.0) are exact everywhere.

Environment (Env):
  denorm: "preserve" | "ftz" | "perop"
     ftz   = every f32 arithmetic op flushes f32 denormal inputs and outputs
             to a zero of the same sign; f16 denormals are never flushed
             (DXIL: fp16 denormals are always preserved).
     perop = each f32 opcode independently may or may not flush its inputs
             and, separately, its outputs (free booleans per opcode, shared by
             lhs and rhs): a driver that treats fsub-as-fneg or fabs as bit ops
             but fmul as an FTZ op is covered.
  nan: "one" | "payload"
     one     = every NaN an arithmetic op creates is the same (unknown) bit
               pattern per type (canonical-NaN hosts, e.g. NVIDIA).
     payload = a NaN result's bits are an unknown function of (opcode, input
               bits) (IEEE propagation, AMD-style payloads, anything).
  Bit-moving ops (select, bitcast, fabs's sign clear, min/max passthrough,
  fpext of a non-NaN) keep payloads exactly in both models.
"""
import struct
import z3
from rules import INT_TYS, FLOAT_TYS, width, is_float, UF_OPS, lit_kind, RuleError

import numpy as np


class Env:
    def __init__(self, denorm="preserve", nan="one"):
        self.denorm, self.nan = denorm, nan
        self.ufs = {}
        self.consts = {}
        self.side = []  # global constraints (e.g. NaN constant is a NaN)

    def name(self):
        return "%s/nan-%s" % (self.denorm, self.nan)

    def flag(self, op, io):
        if self.denorm == "preserve":
            return z3.BoolVal(False)
        if self.denorm in ("ftz", "ftz_post"):
            return z3.BoolVal(True)
        key = "%s_%s" % (io, op)
        if key not in self.consts:
            self.consts[key] = z3.Bool(key)
        return self.consts[key]

    def uf(self, name, args, out_w):
        key = (name, tuple(a.size() for a in args), out_w)
        if key not in self.ufs:
            dom = [z3.BitVecSort(a.size()) for a in args]
            self.ufs[key] = z3.Function("uf_%s_%d_%s" % (name.replace(".", "_"), out_w,
                                                         "_".join(str(a.size()) for a in args)),
                                        *dom, z3.BitVecSort(out_w))
        return self.ufs[key](*args)

    def boolconst(self, name):
        if name not in self.consts:
            self.consts[name] = z3.Bool(name)
        return self.consts[name]


def fsort(ty):
    e, s = FLOAT_TYS[ty]
    return z3.FPSort(e, s)


def fparts(ty):
    e, s = FLOAT_TYS[ty]
    w = e + s
    return w, e, s - 1  # width, exp bits, mantissa bits


def is_nan_bits(ty, x):
    w, e, m = fparts(ty)
    return z3.And(z3.Extract(w - 2, m, x) == (1 << e) - 1, z3.Extract(m - 1, 0, x) != 0)


def is_denorm_bits(ty, x):
    w, e, m = fparts(ty)
    return z3.And(z3.Extract(w - 2, m, x) == 0, z3.Extract(m - 1, 0, x) != 0)


def is_zero_bits(ty, x):
    w = fparts(ty)[0]
    return z3.Extract(w - 2, 0, x) == 0


def is_inf_bits(ty, x):
    w, e, m = fparts(ty)
    return z3.Extract(w - 2, 0, x) == ((1 << e) - 1) << m


def sign_bit(ty, x):
    w = fparts(ty)[0]
    return z3.Extract(w - 1, w - 1, x) == 1


def signed_zero(ty, x):
    w = fparts(ty)[0]
    return x & (1 << (w - 1))


def flush(ty, x, cond):
    if ty != "f32":
        return x
    return z3.If(z3.And(cond, is_denorm_bits(ty, x)), signed_zero(ty, x), x)


def tofp(ty, x):
    return z3.fpBVToFP(x, fsort(ty))


def lit_bits(lit, ty):
    w = width(ty)
    k = lit_kind(lit)
    if lit in ("true", "false"):
        return 1 if lit == "true" else 0
    if lit.startswith("#x") or lit.startswith("#X"):
        return int(lit[2:], 16) & ((1 << w) - 1)
    if lit.startswith("#b"):
        return int(lit[2:], 2) & ((1 << w) - 1)
    if k == "F":
        if not is_float(ty):
            raise RuleError("float literal %s in %s context" % (lit, ty))
        low = lit.lower()
        qn = {"f32": 0x7FC00000, "f16": 0x7E00, "f64": 0x7FF8000000000000}[ty]
        if low in ("nan", "+nan"):
            return qn
        if low == "-nan":
            return qn | (1 << (width(ty) - 1))
        v = float(lit)
        if ty == "f32":
            return struct.unpack("<I", struct.pack("<f", v))[0]
        if ty == "f64":
            return struct.unpack("<Q", struct.pack("<d", v))[0]
        return int(np.array([v], dtype=np.float16).view(np.uint16)[0])
    if k == "I":
        v = int(lit, 0) if not lit.startswith("-") else -int(lit[1:], 0)
        if is_float(ty):
            raise RuleError("int literal %s in float context %s" % (lit, ty))
        return v & ((1 << w) - 1)
    raise RuleError("literal %s" % lit)


class Eval:
    """Evaluate typed rule nodes to (bits, poison)."""

    def __init__(self, env, varbits):
        self.env = env
        self.varbits = varbits

    def nan_result(self, op, ty, args):
        w, e, m = fparts(ty)
        if self.env.nan == "one":
            key = "nan_" + ty
            if key not in self.env.consts:
                c = z3.BitVec(key, w)
                self.env.consts[key] = c
                self.env.side.append(is_nan_bits(ty, c))
            return self.env.consts[key]
        raw = self.env.uf("nan_" + op, args, w)
        expmask = ((1 << e) - 1) << m
        quiet = 1 << (m - 1)
        return (raw & ~(expmask | quiet) & ((1 << w) - 1)) | expmask | quiet

    def arith(self, op, ty, args_bits, fpres_fn, rtz_fn=None):
        """fp arithmetic: flush inputs, compute FP, encode NaN per model, flush output.
        denorm "ftz" detects tininess BEFORE rounding (measured on NVIDIA D3D12, HOME-3011):
        a result whose exact value is below the least normal flushes even when it rounds up
        to it; "ftz_post" flushes only results that are denormal after rounding."""
        daz = self.env.flag(op, "daz")
        ftz = self.env.flag(op, "ftz")
        fl = [flush(ty, a, daz) for a in args_bits]
        xs = [tofp(ty, a) for a in fl]
        r = fpres_fn(*xs)
        bits = z3.If(z3.fpIsNaN(r), self.nan_result(op, ty, args_bits), z3.fpToIEEEBV(r))
        if self.env.denorm == "ftz" and rtz_fn is not None and ty == "f32":
            rz = rtz_fn(*xs)
            bits = z3.If(z3.fpIsSubnormal(rz), signed_zero(ty, bits), bits)
        return flush(ty, bits, ftz)

    def ev(self, n):
        ty = n.ty
        if n.var is not None:
            return self.varbits[n.var], z3.BoolVal(False)
        if n.lit is not None:
            return z3.BitVecVal(lit_bits(n.lit, ty), width(ty)), z3.BoolVal(False)
        op = n.op
        sub = [self.ev(a) for a in n.args]
        bits = [s[0] for s in sub]
        pois = z3.Or(*[s[1] for s in sub]) if sub else z3.BoolVal(False)
        if op == "select":
            c, a, b = sub
            return z3.If(c[0] == 1, a[0], b[0]), z3.Or(c[1], z3.If(c[0] == 1, a[1], b[1]))
        r, extra = self._op(op, n, bits)
        return r, z3.Or(pois, extra) if extra is not None else pois

    def _op(self, op, n, b):
        ty = n.ty
        F = z3.BoolVal(False)
        if op.startswith("fact."):
            return self._fact(op[5:], n, b), None
        if op in UF_OPS:
            return self.env.uf(op, b, width(ty)), None
        aty = n.args[0].ty if n.args else ty
        w = width(aty) if n.args else width(ty)
        if op == "add":
            return b[0] + b[1], None
        if op == "sub":
            return b[0] - b[1], None
        if op == "mul":
            return b[0] * b[1], None
        if op in ("and", "or", "xor"):
            return {"and": b[0] & b[1], "or": b[0] | b[1], "xor": b[0] ^ b[1]}[op], None
        if op in ("udiv", "urem"):
            r = z3.UDiv(b[0], b[1]) if op == "udiv" else z3.URem(b[0], b[1])
            return r, b[1] == 0
        if op in ("sdiv", "srem"):
            r = b[0] / b[1] if op == "sdiv" else z3.SRem(b[0], b[1])
            intmin = 1 << (w - 1)
            return r, z3.Or(b[1] == 0, z3.And(b[0] == intmin, b[1] == (1 << w) - 1))
        if op in ("shl", "lshr", "ashr"):
            r = {"shl": b[0] << b[1], "lshr": z3.LShR(b[0], b[1]), "ashr": b[0] >> b[1]}[op]
            return r, z3.UGE(b[1], w)
        if op.startswith("icmp."):
            p = op[5:]
            x, y = b
            c = {"eq": x == y, "ne": x != y, "ult": z3.ULT(x, y), "ule": z3.ULE(x, y),
                 "ugt": z3.UGT(x, y), "uge": z3.UGE(x, y), "slt": x < y, "sle": x <= y,
                 "sgt": x > y, "sge": x >= y}[p]
            return z3.If(c, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)), None
        if op.startswith("fcmp."):
            return self._fcmp(op, aty, b), None
        if op in ("fadd", "fsub", "fmul"):
            rm = z3.RNE()
            fn = {"fadd": lambda x, y: z3.fpAdd(rm, x, y), "fsub": lambda x, y: z3.fpSub(rm, x, y),
                  "fmul": lambda x, y: z3.fpMul(rm, x, y)}[op]
            rz = z3.RTZ()
            fz = {"fadd": lambda x, y: z3.fpAdd(rz, x, y), "fsub": lambda x, y: z3.fpSub(rz, x, y),
                  "fmul": lambda x, y: z3.fpMul(rz, x, y)}[op]
            return self.arith(op, ty, b, fn, fz), None
        if op == "fneg":
            # bitwise sign flip (LLVM fneg); larp's LLVM 3.7 DXIL has no fneg, so rules
            # should use (fsub -0.0 x), which is arithmetic.
            return b[0] ^ (1 << (width(ty) - 1)), None
        if op == "dx.fabs":
            x = flush(ty, b[0], self.env.flag(op, "daz"))
            return x & ((1 << (width(ty) - 1)) - 1), None
        if op in ("dx.round_ne", "dx.round_ni", "dx.round_pi", "dx.round_z"):
            rm = {"dx.round_ne": z3.RNE(), "dx.round_ni": z3.RTN(), "dx.round_pi": z3.RTP(),
                  "dx.round_z": z3.RTZ()}[op]
            return self.arith(op, ty, b, lambda x: z3.fpRoundToIntegral(rm, x)), None
        if op == "dx.saturate":
            daz = self.env.flag(op, "daz")
            x = flush(ty, b[0], daz)
            fx = tofp(ty, x)
            one = z3.fpToIEEEBV(z3.FPVal(1.0, fsort(ty)))
            negz = self.env.boolconst("sat_keeps_negzero_" + ty)
            wz = width(ty)
            r = z3.If(z3.fpIsNaN(fx), z3.BitVecVal(0, wz),
                      z3.If(z3.fpIsZero(fx), z3.If(negz, x, z3.BitVecVal(0, wz)),
                            z3.If(z3.fpIsNegative(fx), z3.BitVecVal(0, wz),
                                  z3.If(z3.fpGT(fx, z3.FPVal(1.0, fsort(ty))), one, x))))
            return flush(ty, r, self.env.flag(op, "ftz")), None
        if op in ("dx.fmin", "dx.fmax"):
            return self._minmax(op, ty, b), None
        if op in ("dx.umin", "dx.umax", "dx.imin", "dx.imax"):
            x, y = b
            lt = {"dx.umin": z3.ULT(x, y), "dx.umax": z3.UGT(x, y), "dx.imin": x < y,
                  "dx.imax": x > y}[op]
            return z3.If(lt, x, y), None
        if op in ("dx.umad", "dx.imad"):
            return b[0] * b[1] + b[2], None
        if op in ("dx.ubfe", "dx.ibfe"):
            wd, of, v = b[0] & 31, b[1] & 31, b[2]
            sh = lambda x, s: (z3.LShR(x, s) if op == "dx.ubfe" else x >> s)
            r = z3.If(wd == 0, z3.BitVecVal(0, 32),
                      z3.If(z3.ULT(wd + of, 32), sh(v << (32 - wd - of), 32 - wd), sh(v, of)))
            return r, None
        if op == "dx.bfi":
            wd, of, v, rep = b[0] & 31, b[1] & 31, b[2], b[3]
            mask = (((z3.BitVecVal(1, 32) << wd) - 1) << of)
            return ((v << of) & mask) | (rep & ~mask), None
        if op == "dx.countbits":
            x = b[0]
            return sum((z3.ZeroExt(31, z3.Extract(i, i, x)) for i in range(32)), z3.BitVecVal(0, 32)), None
        if op == "dx.bitreverse":
            x = b[0]
            return z3.Concat(*[z3.Extract(i, i, x) for i in range(32)]), None
        if op == "dx.firstbitlo":
            x = b[0]
            r = z3.BitVecVal(0xFFFFFFFF, 32)
            for i in range(31, -1, -1):
                r = z3.If(z3.Extract(i, i, x) == 1, z3.BitVecVal(i, 32), r)
            return r, None
        if op in ("dx.firstbithi", "dx.firstbitshi"):
            # DXIL FirstbitHi/FirstbitSHi count from the MSB (DXBC firstbit_hi);
            # SHi looks for the first bit differing from the sign bit.
            x = b[0]
            if op == "dx.firstbitshi":
                x = z3.If(z3.Extract(31, 31, x) == 1, ~x, x)
            r = z3.BitVecVal(0xFFFFFFFF, 32)
            for i in range(0, 32):
                r = z3.If(z3.Extract(i, i, x) == 1, z3.BitVecVal(31 - i, 32), r)
            return r, None
        if op in ("zext", "sext", "trunc", "bitcast"):
            src, dst = n.args[0].ty, ty
            ws, wd = width(src), width(dst)
            x = b[0]
            if op == "bitcast":
                if ws != wd:
                    raise RuleError("bitcast width mismatch")
                return x, None
            if op == "trunc":
                if wd >= ws:
                    raise RuleError("trunc must narrow")
                return z3.Extract(wd - 1, 0, x), None
            if wd <= ws:
                raise RuleError("%s must widen" % op)
            return (z3.ZeroExt if op == "zext" else z3.SignExt)(wd - ws, x), None
        if op in ("uitofp", "sitofp"):
            src = n.args[0].ty
            x = b[0]
            if op == "uitofp":
                r = z3.fpToFPUnsigned(z3.RNE(), x, fsort(ty))
            else:
                r = z3.fpToFP(z3.RNE(), x, fsort(ty)) if width(src) > 1 else \
                    z3.fpToFP(z3.RNE(), z3.SignExt(1, x), fsort(ty))
            return flush(ty, z3.fpToIEEEBV(r), self.env.flag(op, "ftz")), None
        if op in ("fptoui", "fptosi"):
            src = n.args[0].ty
            wd = width(ty)
            fx = tofp(src, b[0])
            if op == "fptoui":
                cvt = z3.fpToUBV(z3.RTZ(), fx, z3.BitVecSort(wd))
                lo, hi = -1.0, float(2 ** wd)
            else:
                cvt = z3.fpToSBV(z3.RTZ(), fx, z3.BitVecSort(wd))
                lo, hi = -float(2 ** (wd - 1)) - 1.0, float(2 ** (wd - 1))
            fd = z3.fpToFP(z3.RNE(), fx, z3.Float64())
            inrange = z3.And(z3.Not(z3.fpIsNaN(fx)),
                             z3.fpGT(fd, z3.FPVal(lo, z3.Float64())),
                             z3.fpLT(fd, z3.FPVal(hi, z3.Float64())))
            return z3.If(inrange, cvt, self.env.uf(op + "_oor", [b[0]], wd)), None
        if op in ("fptrunc", "fpext"):
            src = n.args[0].ty
            x = flush(src, b[0], self.env.flag(op, "daz"))
            r = z3.fpToFP(z3.RNE(), tofp(src, x), fsort(ty))
            bits = z3.If(z3.fpIsNaN(r), self.nan_result(op, ty, [b[0]]), z3.fpToIEEEBV(r))
            return flush(ty, bits, self.env.flag(op, "ftz")), None
        raise RuleError("no semantics for %s" % op)

    def _fcmp(self, op, aty, b):
        p = op[5:]
        daz = self.env.flag("fcmp", "daz")
        x, y = [tofp(aty, flush(aty, v, daz)) for v in b]
        uno = z3.Or(z3.fpIsNaN(x), z3.fpIsNaN(y))
        eq, lt, gt = z3.fpEQ(x, y), z3.fpLT(x, y), z3.fpGT(x, y)
        o = lambda c: z3.And(z3.Not(uno), c)
        u = lambda c: z3.Or(uno, c)
        c = {"false": z3.BoolVal(False), "true": z3.BoolVal(True), "oeq": o(eq), "ogt": o(gt),
             "oge": o(z3.Or(gt, eq)), "olt": o(lt), "ole": o(z3.Or(lt, eq)),
             "one": o(z3.Or(lt, gt)), "ord": z3.Not(uno), "uno": uno, "ueq": u(eq),
             "ugt": u(gt), "uge": u(z3.Or(gt, eq)), "ult": u(lt), "ule": u(z3.Or(lt, eq)),
             "une": u(z3.Or(lt, gt))}[p]
        return z3.If(c, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))

    def _minmax(self, op, ty, b):
        """IEEE-754-2008 minNum/maxNum as D3D defines them: a NaN operand yields the
        other operand; two NaNs give an arithmetic NaN; -0/+0 order is unspecified
        (an unknown function of the operands picks one)."""
        daz = self.env.flag(op, "daz")
        ftz = self.env.flag(op, "ftz")
        x, y = [flush(ty, v, daz) for v in b]
        fx, fy = tofp(ty, x), tofp(ty, y)
        nx, ny = z3.fpIsNaN(fx), z3.fpIsNaN(fy)
        better = z3.fpLT(fx, fy) if op == "dx.fmin" else z3.fpGT(fx, fy)
        worse = z3.fpGT(fx, fy) if op == "dx.fmin" else z3.fpLT(fx, fy)
        tie = self.env.uf(op + "_zero_tie", [b[0], b[1]], 1) == 1
        num = z3.If(better, x, z3.If(worse, y, z3.If(x == y, x, z3.If(tie, x, y))))
        r = z3.If(z3.And(nx, ny), self.nan_result(op, ty, b), z3.If(nx, y, z3.If(ny, x, num)))
        return flush(ty, r, ftz)

    def _fact(self, name, n, b):
        ty = n.args[0].ty
        x = b[0]
        T = lambda c: z3.If(c, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
        if name == "const":
            return z3.BitVecVal(1, 1)
        if name == "distinct_consts":
            return T(x != b[1])
        fl = is_float(ty)
        if name == "nonzero":
            if fl:  # cannot compare equal to 0.0 under any denormal mode
                return T(z3.And(z3.Not(is_zero_bits(ty, x)),
                                z3.Not(is_denorm_bits(ty, x)) if ty == "f32" else z3.BoolVal(True)))
            return T(x != 0)
        if name == "finite":
            return T(z3.And(z3.Not(is_nan_bits(ty, x)), z3.Not(is_inf_bits(ty, x))))
        if name == "notnan":
            return T(z3.Not(is_nan_bits(ty, x)))
        if name == "notinf":
            return T(z3.Not(is_inf_bits(ty, x)))
        if name == "notdenorm":
            return T(z3.Not(is_denorm_bits(ty, x)))
        if name == "not_negzero":  # not -0.0, and cannot flush to it
            return T(z3.Not(z3.And(sign_bit(ty, x),
                                   z3.Or(is_zero_bits(ty, x), is_denorm_bits(ty, x)))))
        if name == "nonneg":
            if fl:
                return T(z3.And(z3.Not(is_nan_bits(ty, x)), z3.Not(sign_bit(ty, x))))
            return T(x >= 0)
        if name in ("range", "srange"):
            lo, hi = b[1], b[2]
            if fl:
                fx, flo, fhi = tofp(ty, x), tofp(ty, lo), tofp(ty, hi)
                return T(z3.And(z3.Not(z3.fpIsNaN(fx)), z3.fpLEQ(flo, fx), z3.fpLEQ(fx, fhi)))
            if name == "range":
                return T(z3.And(z3.ULE(lo, x), z3.ULE(x, hi)))
            return T(z3.And(lo <= x, x <= hi))
        if name == "knownbits":
            zeros, ones = b[1], b[2]
            return T(z3.And(x & zeros == 0, x & ones == ones))
        raise RuleError("fact %s" % name)
