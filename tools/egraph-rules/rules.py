"""Rule format: parsing, op table and type inference for e-graph rewrite rules.

A rule is one JSON object per line:
  {"id": "...", "ty": "i32" | ["i32","i16"], "lhs": "(op ...)", "rhs": "(op ...)",
   "cond": ["(const ?k)", "(ult ?k 32)", ...], "vars": {"?a": "f32"}}   # vars optional
"""
import json
import re

INT_TYS = {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64}
FLOAT_TYS = {"f16": (5, 11), "f32": (8, 24), "f64": (11, 53)}
ALL_TYS = list(INT_TYS) + list(FLOAT_TYS)


def width(ty):
    if ty in INT_TYS:
        return INT_TYS[ty]
    e, s = FLOAT_TYS[ty]
    return e + s


def is_float(ty):
    return ty in FLOAT_TYS


ICMP = ["eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"]
FCMP = ["oeq", "one", "olt", "ole", "ogt", "oge", "ord", "uno",
        "ueq", "une", "ult", "ule", "ugt", "uge", "false", "true"]

# signature kinds: list of arg type-var names and result; 'I' int tyvar, 'F' float tyvar,
# 'B' = i1, 'X' any. Same letter = same type.
INT_BIN = ["add", "sub", "mul", "udiv", "urem", "sdiv", "srem", "shl", "lshr", "ashr",
           "and", "or", "xor"]
SIG = {}
for o in INT_BIN:
    SIG[o] = (["I", "I"], "I")
for o in ["fadd", "fsub", "fmul", "fdiv", "frem"]:
    SIG[o] = (["F", "F"], "F")
for p in ICMP:
    SIG["icmp." + p] = (["I", "I"], "B")
for p in FCMP:
    SIG["fcmp." + p] = (["F", "F"], "B")
SIG["select"] = (["B", "X", "X"], "X")
for o in ["dx.fabs", "dx.saturate", "dx.frc", "dx.round_ne", "dx.round_ni", "dx.round_pi",
          "dx.round_z", "dx.sqrt", "dx.rsqrt", "dx.exp", "dx.log", "dx.sin", "dx.cos",
          "dx.tan", "fneg"]:
    SIG[o] = (["F"], "F")
for o in ["dx.fmin", "dx.fmax"]:
    SIG[o] = (["F", "F"], "F")
SIG["dx.fmad"] = (["F", "F", "F"], "F")
SIG["dx.dot2"] = (["F"] * 4, "F")
SIG["dx.dot3"] = (["F"] * 6, "F")
SIG["dx.dot4"] = (["F"] * 8, "F")
for o in ["dx.umin", "dx.umax", "dx.imin", "dx.imax"]:
    SIG[o] = (["I", "I"], "I")
for o in ["dx.ubfe", "dx.ibfe"]:
    SIG[o] = (["i32", "i32", "i32"], "i32")
SIG["dx.bfi"] = (["i32"] * 4, "i32")
for o in ["dx.countbits", "dx.firstbitlo", "dx.firstbithi", "dx.firstbitshi", "dx.bitreverse"]:
    SIG[o] = (["i32"], "i32")
SIG["dx.umad"] = (["I", "I", "I"], "I")
SIG["dx.imad"] = (["I", "I", "I"], "I")
SIG["legacyF16ToF32"] = (["i32"], "f32")
SIG["legacyF32ToF16"] = (["f32"], "i32")
# conversions: (src kind, dst kind); dst type from suffix or context
CONV = {"zext": ("I", "I"), "sext": ("I", "I"), "trunc": ("I", "I"),
        "fptoui": ("F", "I"), "fptosi": ("F", "I"), "uitofp": ("I", "F"),
        "sitofp": ("I", "F"), "fptrunc": ("F", "F"), "fpext": ("F", "F"),
        "bitcast": ("X", "X")}

# short aliases usable in conditions
ALIAS = {p: "icmp." + p for p in ICMP}

# ops that are not bit-defined in DXIL: uninterpreted functions
UF_OPS = {"fdiv", "frem", "dx.fmad", "dx.sqrt", "dx.rsqrt", "dx.exp", "dx.log", "dx.sin",
          "dx.cos", "dx.tan", "dx.frc", "dx.dot2", "dx.dot3", "dx.dot4",
          "legacyF16ToF32", "legacyF32ToF16"}

FACTS = {"type": 2, "same_type": 2, "distinct_consts": 2, "nodenorm": 1, "const": 1, "nonzero": 1, "finite": 1, "notnan": 1, "not_negzero": 1,
         "nonneg": 1, "range": 3, "srange": 3, "knownbits": 3, "notdenorm": 1,
         "notinf": 1}


class RuleError(Exception):
    pass


def tokenize(s):
    return re.findall(r"\(|\)|[^\s()]+", s)


def parse(s):
    toks = tokenize(s)
    pos = 0

    def go():
        nonlocal pos
        if pos >= len(toks):
            raise RuleError("unexpected end in %r" % s)
        t = toks[pos]
        pos += 1
        if t == "(":
            lst = []
            while toks[pos] != ")":
                lst.append(go())
            pos += 1
            return tuple(lst)
        if t == ")":
            raise RuleError("unexpected ) in %r" % s)
        return t

    r = go()
    if pos != len(toks):
        raise RuleError("trailing tokens in %r" % s)
    return r


def parse_many(s):
    """A condition string may hold several s-expressions."""
    out, depth, start = [], 0, None
    for i, ch in enumerate(s):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                out.append(parse(s[start:i + 1]))
    if depth != 0 or not out:
        raise RuleError("bad condition %r" % s)
    return out


def unparse(t):
    if isinstance(t, tuple):
        return "(" + " ".join(unparse(x) for x in t) + ")"
    return t


def is_var(t):
    return isinstance(t, str) and t.startswith("?")


FLOAT_LIT = re.compile(r"^[+-]?(\d+\.\d*(e[+-]?\d+)?|\d+e[+-]?\d+|inf|nan)$", re.I)
INT_LIT = re.compile(r"^-?(0x[0-9a-fA-F]+|\d+)$")
BITS_LIT = re.compile(r"^#x[0-9a-fA-F]+$|^#b[01]+$|^#[0-9a-fA-F]+:[a-z0-9]+$")


def lit_kind(t):
    if t in ("true", "false"):
        return "B"
    if BITS_LIT.match(t):
        return "X"
    if FLOAT_LIT.match(t):
        return "F"
    if INT_LIT.match(t):
        return "I"
    raise RuleError("bad literal %r" % t)


def split_op(op):
    """'zext.i32' -> ('zext', 'i32'); 'icmp.eq' -> ('icmp.eq', None)."""
    op = ALIAS.get(op, op)
    if "." in op:
        base, suf = op.rsplit(".", 1)
        if base in CONV and suf in ALL_TYS:
            return base, suf
    return op, None


class TypeInf:
    """Union-find type inference with kind constraints (I/F/X)."""

    def __init__(self):
        self.parent = {}
        self.kind = {}
        self.fixed = {}
        self.n = 0

    def fresh(self, kind="X"):
        self.n += 1
        v = "t%d" % self.n
        self.parent[v] = v
        self.kind[v] = kind
        return v

    def find(self, v):
        while self.parent[v] != v:
            self.parent[v] = self.parent[self.parent[v]]
            v = self.parent[v]
        return v

    def concrete(self, ty):
        v = self.fresh("X")
        self.fix(v, ty)
        return v

    def _kind_ok(self, kind, ty):
        return kind == "X" or (kind == "I" and ty in INT_TYS) or (kind == "F" and ty in FLOAT_TYS) \
            or (kind == "B" and ty == "i1")

    def fix(self, v, ty):
        r = self.find(v)
        if r in self.fixed and self.fixed[r] != ty:
            raise RuleError("type clash %s vs %s" % (self.fixed[r], ty))
        if not self._kind_ok(self.kind[r], ty):
            raise RuleError("type %s not allowed (kind %s)" % (ty, self.kind[r]))
        self.fixed[r] = ty

    def unify(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        ka, kb = self.kind[ra], self.kind[rb]
        if ka == "X":
            k = kb
        elif kb == "X" or ka == kb:
            k = ka
        elif {ka, kb} == {"I", "B"}:
            k = "B"
        else:
            raise RuleError("kind clash %s vs %s" % (ka, kb))
        self.parent[ra] = rb
        self.kind[rb] = k
        if ra in self.fixed:
            self.fix(rb, self.fixed[ra])
        if rb in self.fixed and not self._kind_ok(k, self.fixed[rb]):
            raise RuleError("kind clash")

    def get(self, v):
        r = self.find(v)
        return self.fixed.get(r)


class Node:
    __slots__ = ("op", "args", "tv", "ty", "lit", "var", "src")

    def __init__(self, op=None, args=(), tv=None, lit=None, var=None, src=None):
        self.op, self.args, self.tv, self.lit, self.var, self.src = op, list(args), tv, lit, var, src
        self.ty = None

    def __repr__(self):
        if self.var:
            return "%s:%s" % (self.var, self.ty)
        if self.lit is not None:
            return "%s:%s" % (self.lit, self.ty)
        return "(%s:%s %s)" % (self.op, self.ty, " ".join(map(repr, self.args)))


class Unresolved(RuleError):
    def __init__(self, groups):
        RuleError.__init__(self, "unresolved types: %s" % groups)
        self.groups = groups  # list of (vars, kind)


def infer(terms, var_tys):
    """terms: list of (term, expected type or None, is_fact). Returns (var types, typed roots)."""
    ti = TypeInf()
    varv = {}
    allnodes = []

    def tv_of_var(name):
        if name not in varv:
            varv[name] = ti.fresh("X")
            if name in var_tys:
                ti.fix(varv[name], var_tys[name])
        return varv[name]

    def walk(t):
        if is_var(t):
            n = Node(var=t, tv=tv_of_var(t))
        elif not isinstance(t, tuple):
            k = lit_kind(t)
            v = ti.fresh("I" if k == "B" else k)
            if k == "B":
                ti.fix(v, "i1")
            if t.startswith("#") and ":" in t:
                hx, lty = t[1:].split(":")
                ti.fix(v, lty)
                t = "#x" + hx
            n = Node(lit=t, tv=v)
        else:
            head = t[0]
            rty = None
            if ":" in head:
                head, rty = head.split(":", 1)
            op, suf = split_op(head)
            suf = suf or (rty if op in CONV else None)
            args = t[1:]
            n = walk_app(t, op, suf, args)
            if rty is not None:
                ti.fix(n.tv, rty)
        allnodes.append(n)
        return n

    def walk_app(t, op, suf, args):
        if True:
            if op in CONV:
                sk, dk = CONV[op]
                if len(args) != 1:
                    raise RuleError("%s takes 1 arg" % op)
                a = walk(args[0])
                ra = ti.fresh(sk)
                ti.unify(a.tv, ra)
                res = ti.fresh(dk)
                if suf:
                    ti.fix(res, suf)
                return Node(op=op, args=[a], tv=res, src=t)
            elif op in SIG:
                sig, rs = SIG[op]
                if len(args) != len(sig):
                    raise RuleError("%s takes %d args, got %d" % (op, len(sig), len(args)))
                local = {}

                def slot(k):
                    if k in ALL_TYS:
                        return ti.concrete(k)
                    if k == "B":
                        return ti.concrete("i1")
                    if k not in local:
                        local[k] = ti.fresh(k)
                    return local[k]

                ans = []
                for k, a in zip(sig, args):
                    an = walk(a)
                    ti.unify(an.tv, slot(k))
                    ans.append(an)
                return Node(op=op, args=ans, tv=slot(rs), src=t)
            else:
                raise RuleError("unknown op %r" % t[0])

    def walk_fact(t):
        name = t[0]
        if FACTS[name] != len(t) - 1:
            raise RuleError("fact %s takes %d args" % (name, FACTS[name]))
        if name == "nodenorm":
            name = "notdenorm"
        if name == "type":
            x = walk(t[1])
            ti.fix(x.tv, t[2])
            n = Node(op="fact.const", args=[x], tv=ti.concrete("i1"), src=t)
            allnodes.append(n)
            return n
        if name == "same_type":
            name = "const"
        x = walk(t[1])
        rest = []
        for a in t[2:]:
            an = walk(a)
            ti.unify(an.tv, x.tv)
            rest.append(an)
        n = Node(op="fact." + name, args=[x] + rest, tv=ti.concrete("i1"), src=t)
        allnodes.append(n)
        return n

    roots = []
    for t, exp in terms:
        if isinstance(t, tuple) and t[0] in FACTS:
            r = walk_fact(t)
        else:
            r = walk(t)
        if exp is not None:
            ti.fix(r.tv, exp)
        roots.append(r)
    out_vars = {}
    groups = {}
    for n, v in varv.items():
        ty = ti.get(v)
        if ty is None:
            r = ti.find(v)
            groups.setdefault(r, ([], ti.kind[r]))[0].append(n)
        out_vars[n] = ty
    if groups:
        raise Unresolved(list(groups.values()))
    for n in allnodes:
        n.ty = ti.get(n.tv)
        if n.ty is None:
            if n.lit is not None and lit_kind(n.lit) == "I":
                raise RuleError("cannot infer type of literal %s" % n.lit)
            raise RuleError("cannot infer type of %r" % (n.src or n.lit))
    return out_vars, roots


def typed_rule(rule, ty):
    """Parse + infer one rule at root type ty. Returns (vars, lhs, rhs, conds)."""
    lhs = parse(rule["lhs"])
    rhs = parse(rule["rhs"])
    conds = []
    for c in rule.get("cond", []):
        conds += parse_many(c)
    terms = [(lhs, ty), (rhs, ty)] + [(c, None) for c in conds]
    vt, roots = infer(terms, rule.get("vars", {}))
    for c in roots[2:]:
        if c.ty != "i1":
            raise RuleError("condition is not i1: %r" % c)
    if roots[0].ty != roots[1].ty:
        raise RuleError("lhs/rhs types differ")
    return vt, roots[0], roots[1], roots[2:]


POLY = {"I": ["i8", "i16", "i32", "i64"], "F": ["f16", "f32", "f64"],
        "X": ["i8", "i16", "i32", "i64", "f16", "f32", "f64"], "B": ["i1"]}


def instances(rule, ty):
    """Typed instances of a rule at root type ty; type-polymorphic variables are
    instantiated at every type of their kind (i1 included for plain ints)."""
    import itertools
    try:
        return [(dict(rule.get("vars", {})), typed_rule(rule, ty))]
    except Unresolved as u:
        doms = [POLY[k] + (["i1"] if k in ("I", "X") else []) for _, k in u.groups]
        out = []
        for combo in itertools.product(*doms):
            vt = dict(rule.get("vars", {}))
            for (names, _), t in zip(u.groups, combo):
                for n in names:
                    vt[n] = t
            r2 = dict(rule, vars=vt)
            try:
                out.append((vt, typed_rule(r2, ty)))
            except RuleError:
                continue
        if not out:
            raise RuleError("no well-typed instance")
        return out


def load_rules(path):
    rules = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise RuleError("%s:%d: %s" % (path, ln, e))
            rules.append(r)
    return rules


def rule_types(rule):
    ty = rule.get("ty")
    if ty is None:
        return [None]
    return ty if isinstance(ty, list) else [ty]


def vars_of(t, acc=None):
    acc = [] if acc is None else acc
    if is_var(t):
        if t not in acc:
            acc.append(t)
    elif isinstance(t, tuple):
        for x in t[1:]:
            vars_of(x, acc)
    return acc
