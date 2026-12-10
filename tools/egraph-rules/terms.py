"""Typed term construction, edge-biased input vectors, and random terms."""
import random
import struct
import numpy as np
from rules import Node, SIG, CONV, ICMP, FCMP, width, is_float, UF_OPS

U64 = np.uint64


def var(name, ty):
    n = Node(var=name)
    n.ty = ty
    return n


def lit(text, ty):
    n = Node(lit=text)
    n.ty = ty
    return n


def app(op, ty, *args):
    n = Node(op=op, args=args)
    n.ty = ty
    return n


def sexpr(n):
    if n.var is not None:
        return n.var
    if n.lit is not None:
        return n.lit
    op = n.op
    if op in CONV:
        op = "%s.%s" % (op, n.ty)
    return "(%s %s)" % (op, " ".join(sexpr(a) for a in n.args))


def size(n):
    return 1 + sum(size(a) for a in n.args)


def f32b(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def edge_values(ty, rng, n):
    """Edge-biased vector of n values of type ty (as uint64 bits)."""
    w = width(ty)
    if ty == "f32":
        edges = [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001,
                 0x7FBFFFFF, 0x7FC00001, 0xFFFFFFFF, 0x00000001, 0x80000001, 0x007FFFFF,
                 0x807FFFFF, 0x00800000, 0x80800000, 0x7F7FFFFF, 0xFF7FFFFF,
                 f32b(1.0), f32b(-1.0), f32b(0.5), f32b(-0.5), f32b(2.0), f32b(1.5),
                 f32b(16777216.0), f32b(16777217.0), f32b(-16777216.0), f32b(8388608.0),
                 f32b(4294967296.0), f32b(2147483648.0), f32b(-2147483648.0), f32b(65504.0),
                 f32b(65520.0), f32b(6.103515625e-05), f32b(5.960464477539063e-08),
                 f32b(0.9999999), f32b(1.0000001), f32b(3.0), f32b(0.1), f32b(-0.1), f32b(1e-30),
                 f32b(-1e-30), f32b(1e30), f32b(-1e30), f32b(1e20), f32b(1e-20), f32b(255.0),
                 f32b(1.0 / 255.0), f32b(0.49999997), f32b(2.5), f32b(-2.5)]
    elif ty == "f16":
        edges = [0, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0x7DFF, 0xFFFF, 1, 0x8001,
                 0x03FF, 0x83FF, 0x0400, 0x8400, 0x7BFF, 0xFBFF, 0x3C00, 0xBC00, 0x3800, 0xB800,
                 0x4000, 0x3E00, 0x3BFF, 0x3C01, 0x5BF8, 0x6800]
    else:
        m = (1 << w) - 1
        edges = [0, 1, 2, 3, m, m - 1, 1 << (w - 1), (1 << (w - 1)) - 1, (1 << (w - 1)) + 1]
        if w >= 8:
            edges += [0xFF & m, 0x80 & m, 0x7F & m]
        if w >= 16:
            edges += [0xFFFF & m, 0x8000 & m, 0x7FFF & m, 0x10000 & m]
        if w >= 32:
            edges += [1 << 24, (1 << 24) - 1, (1 << 24) + 1, 31, 32, 33, 0x3F800000, 0xBF800000,
                      0x7F800000, 0x7FC00000, 0x00FF00FF, 0xFF00FF00, 0x0000FFFF, 0xFFFF0000,
                      16, 15, 8, 24, 5, 4]
        edges = [e & m for e in edges]
    out = []
    for i in range(n):
        r = rng.random()
        if r < 0.55:
            out.append(rng.choice(edges))
        elif r < 0.75 and ty in ("f32", "f16"):
            e = rng.choice(edges)
            out.append((e + rng.choice([-1, 1, 2, -2])) & ((1 << w) - 1))
        elif r < 0.85 and w >= 8:
            out.append(rng.randrange(0, 64) if not is_float(ty) else rng.getrandbits(w))
        else:
            out.append(rng.getrandbits(w))
    return np.array(out, dtype=U64)


def random_term(rng, ty, vars_by_ty, depth, ops=None, uf=False):
    """Random well-typed term of type ty."""
    if depth == 0 or rng.random() < 0.25:
        cands = vars_by_ty.get(ty, [])
        if cands and rng.random() < 0.8:
            return var(rng.choice(cands), ty)
        return random_lit(rng, ty)
    choices = []
    for op, (sig, rs) in SIG.items():
        if not uf and op in UF_OPS:
            continue
        if ops is not None and op not in ops:
            continue
        if rs == "B" and ty == "i1":
            choices.append(op)
        elif rs == "I" and not is_float(ty) and ty != "i1" and all(k in ("I", "B") for k in sig):
            choices.append(op)
        elif rs == "I" and ty == "i1" and op in ("and", "or", "xor"):
            choices.append(op)
        elif rs == "F" and is_float(ty) and all(k == "F" for k in sig):
            choices.append(op)
        elif rs == "X":
            choices.append(op)
        elif rs == ty:
            choices.append(op)
    if not is_float(ty):
        choices += ["zext", "sext", "trunc", "fptoui", "fptosi"]
    else:
        choices += ["uitofp", "sitofp", "fptrunc", "fpext", "bitcast"]
    op = rng.choice(choices)
    ints = [t for t in ("i16", "i32") if t != ty]
    if op in CONV:
        if op in ("zext", "sext"):
            srcs = [t for t in ("i1", "i16", "i32") if width(t) < width(ty)]
        elif op == "trunc":
            srcs = [t for t in ("i32", "i64") if width(t) > width(ty)] if ty != "i64" else []
        elif op in ("fptoui", "fptosi"):
            srcs = ["f32", "f16"] if ty != "i1" else []
        elif op in ("uitofp", "sitofp"):
            srcs = ["i16", "i32"]
        elif op == "fptrunc":
            srcs = ["f32"] if ty == "f16" else []
        elif op == "fpext":
            srcs = ["f16"] if ty == "f32" else []
        else:
            srcs = ["i32"] if ty == "f32" else (["i16"] if ty == "f16" else [])
        if not srcs:
            return random_term(rng, ty, vars_by_ty, depth - 1, ops, uf)
        s = rng.choice(srcs)
        return app(op, ty, random_term(rng, s, vars_by_ty, depth - 1, ops, uf))
    sig, rs = SIG[op]
    local = {}
    if rs in ("I", "F", "X"):
        local[rs] = ty
    args = []
    for k in sig:
        if k in local:
            t = local[k]
        elif k == "B":
            t = "i1"
        elif k in ("i32", "f32"):
            t = k
        elif k == "I":
            t = local.setdefault("I", rng.choice(["i32", "i16", "i32"]))
        elif k == "F":
            t = local.setdefault("F", rng.choice(["f32", "f16", "f32"]))
        else:
            t = local.setdefault(k, "i32")
        args.append(random_term(rng, t, vars_by_ty, depth - 1, ops, uf))
    return app(op, ty, *args)


def random_lit(rng, ty):
    if ty == "i1":
        return lit(rng.choice(["true", "false"]), ty)
    if ty == "f32" or ty == "f16":
        return lit(rng.choice(["0.0", "-0.0", "1.0", "-1.0", "0.5", "2.0", "inf", "-inf", "nan",
                               "#x7fc00001" if ty == "f32" else "#x7e01"]), ty)
    return lit(str(rng.choice([0, 1, 2, 31, 16, 255, -1, 8, 0x7FFF])), ty)
