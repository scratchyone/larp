//! Equality-saturation superoptimiser for the pure dataflow of a shader
//! region.
//!
//! The input is an IR-agnostic expression DAG ([`ExprDag`]): typed scalar
//! operations at DXIL/LLVM level (integer and float arithmetic, compares,
//! selects, casts, and pure intrinsic calls kept as uninterpreted functions)
//! over opaque leaves (values the region cannot see into: loads, other
//! regions' values, arguments). [`optimize`] saturates an e-graph with the
//! rule set in [`rules`], every rule of which is meant to be exact for every
//! input bit pattern under every floating-point environment the target may
//! use (rules that need IEEE denormals or canonical NaNs are in separate,
//! opt-in tiers), and extracts the cheapest equivalent DAG under a cost
//! model ([`cost::Cost`]).
//!
//! Facts about leaves ([`Fact`]) come from the caller (a decompiler that
//! knows a value came from an integer conversion, for example); facts about
//! inner nodes are derived by the e-class analysis ([`An`]).

pub mod cost;
pub mod rules;
pub mod smt;

use std::collections::HashMap;
use std::fmt;

pub use egg;
use egg::{Analysis, DidMerge, EGraph, Id, Language, RecExpr, Runner, Symbol};

/// A scalar type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Ty {
    I1,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
}

impl Ty {
    pub fn bits(self) -> u32 {
        match self {
            Ty::I1 => 1,
            Ty::I8 => 8,
            Ty::I16 | Ty::F16 => 16,
            Ty::I32 | Ty::F32 => 32,
            Ty::I64 | Ty::F64 => 64,
        }
    }
    pub fn is_float(self) -> bool {
        matches!(self, Ty::F16 | Ty::F32 | Ty::F64)
    }
    pub fn mask(self) -> u64 {
        let b = self.bits();
        if b >= 64 { u64::MAX } else { (1u64 << b) - 1 }
    }
    pub fn name(self) -> &'static str {
        match self {
            Ty::I1 => "i1",
            Ty::I8 => "i8",
            Ty::I16 => "i16",
            Ty::I32 => "i32",
            Ty::I64 => "i64",
            Ty::F16 => "f16",
            Ty::F32 => "f32",
            Ty::F64 => "f64",
        }
    }
    pub fn parse(s: &str) -> Option<Ty> {
        Some(match s {
            "i1" => Ty::I1,
            "i8" => Ty::I8,
            "i16" => Ty::I16,
            "i32" => Ty::I32,
            "i64" => Ty::I64,
            "f16" => Ty::F16,
            "f32" => Ty::F32,
            "f64" => Ty::F64,
            _ => return None,
        })
    }
    pub const INTS: [Ty; 4] = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];
    pub const FLOATS: [Ty; 3] = [Ty::F16, Ty::F32, Ty::F64];
}

/// What a DAG node computes. Operation names are LLVM's (`add`, `fmul`,
/// `icmp.ult`, `fcmp.oeq`, `select`, `zext`, `bitcast`, ...).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// An opaque value from outside the region, by the caller's number.
    Leaf(u32),
    /// A constant: the value's bits, masked to its width.
    Const(u64),
    /// A pure operation by name.
    Op(String),
    /// A pure intrinsic call: `dx.op` opcode and the caller's callee tag.
    /// Uninterpreted: only equal calls on equal arguments are equal.
    Call(u32, u32),
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct DagNode {
    pub ty: Ty,
    pub kind: Kind,
    /// Operands: indices of earlier nodes.
    pub args: Vec<usize>,
}

/// A region's pure dataflow: nodes in topological order, and the values the
/// rest of the program reads (in a fixed order the output keeps).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ExprDag {
    pub nodes: Vec<DagNode>,
    pub roots: Vec<usize>,
}

impl ExprDag {
    /// Operations (not leaves or constants) reachable from the roots.
    pub fn op_count(&self) -> usize {
        let mut seen = vec![false; self.nodes.len()];
        let mut stack: Vec<usize> = self.roots.clone();
        let mut n = 0;
        while let Some(i) = stack.pop() {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
            if matches!(self.nodes[i].kind, Kind::Op(_) | Kind::Call(..)) {
                n += 1;
            }
            stack.extend(&self.nodes[i].args);
        }
        n
    }
}

/// Facts about a value, as a bit set. Float facts read the value as the
/// target may see it, denormals possibly flushed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Fact(pub u8);

impl Fact {
    /// Float: never ±0 and never a denormal (so never 0 after a flush).
    /// Integer: never 0.
    pub const NONZERO: Fact = Fact(1);
    /// Float: never NaN.
    pub const NOTNAN: Fact = Fact(2);
    /// Float: never ±Inf.
    pub const FINITE: Fact = Fact(4);
    /// Float: never −0.
    pub const NOTNEGZ: Fact = Fact(8);
    /// Float: the sign bit is clear unless the value is NaN.
    pub const NONNEG: Fact = Fact(16);
    /// Float: never a denormal.
    pub const NODENORM: Fact = Fact(32);

    pub fn has(self, f: Fact) -> bool {
        self.0 & f.0 == f.0
    }
    pub fn or(self, f: Fact) -> Fact {
        Fact(self.0 | f.0)
    }
    pub fn and(self, f: Fact) -> Fact {
        Fact(self.0 & f.0)
    }
}

// ---------------------------------------------------------------------------
// The e-graph language: one node shape, an interned operator symbol of the
// form `<op>:<ty>` (`add:i32`, `icmp.ult:i1`, `%12:f32` for leaf 12,
// `#3f800000:f32` for a constant, `dx6.3:f32` for opcode 6, callee 3).

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct L {
    pub op: Symbol,
    pub args: Vec<Id>,
}

impl Language for L {
    type Discriminant = (Symbol, usize);
    fn discriminant(&self) -> Self::Discriminant {
        (self.op, self.args.len())
    }
    fn matches(&self, other: &Self) -> bool {
        self.op == other.op && self.args.len() == other.args.len()
    }
    fn children(&self) -> &[Id] {
        &self.args
    }
    fn children_mut(&mut self) -> &mut [Id] {
        &mut self.args
    }
}

impl fmt::Display for L {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.op)
    }
}

impl egg::FromOp for L {
    type Error = String;
    fn from_op(op: &str, children: Vec<Id>) -> Result<Self, String> {
        parse(op).ok_or_else(|| format!("bad op {op}"))?;
        Ok(L { op: Symbol::from(op), args: children })
    }
}

/// A parsed operator symbol.
#[derive(Clone, Debug, PartialEq)]
pub struct OpInfo {
    pub ty: Ty,
    pub kind: Kind,
}

thread_local! {
    static PARSED: std::cell::RefCell<HashMap<Symbol, Option<OpInfo>>> = std::cell::RefCell::new(HashMap::new());
}

/// Parses `<op>:<ty>`.
pub fn parse(s: &str) -> Option<OpInfo> {
    let sym = Symbol::from(s);
    if let Some(r) = PARSED.with(|p| p.borrow().get(&sym).cloned()) {
        return r;
    }
    let r = (|| {
        let (op, ty) = s.rsplit_once(':')?;
        let ty = Ty::parse(ty)?;
        let kind = if let Some(n) = op.strip_prefix('%') {
            Kind::Leaf(n.parse().ok()?)
        } else if let Some(h) = op.strip_prefix('#') {
            Kind::Const(u64::from_str_radix(h, 16).ok()? & ty.mask())
        } else if let Some(c) = op.strip_prefix("dx") {
            let (o, t) = c.split_once('.')?;
            Kind::Call(o.parse().ok()?, t.parse().ok()?)
        } else {
            Kind::Op(op.to_string())
        };
        Some(OpInfo { ty, kind })
    })();
    PARSED.with(|p| p.borrow_mut().insert(sym, r.clone()));
    r
}

pub fn sym(kind: &Kind, ty: Ty) -> String {
    match kind {
        Kind::Leaf(n) => format!("%{n}:{}", ty.name()),
        Kind::Const(k) => format!("#{:x}:{}", k & ty.mask(), ty.name()),
        Kind::Op(o) => format!("{o}:{}", ty.name()),
        Kind::Call(o, t) => format!("dx{o}.{t}:{}", ty.name()),
    }
}

pub fn konst(ty: Ty, bits: u64) -> L {
    L { op: Symbol::from(sym(&Kind::Const(bits), ty)), args: vec![] }
}

// ---------------------------------------------------------------------------
// The analysis: type, constant value, facts.

#[derive(Clone, Debug, PartialEq)]
pub struct Data {
    pub ty: Ty,
    pub k: Option<u64>,
    pub facts: Fact,
}

#[derive(Default)]
pub struct An {
    /// Facts the caller knows about leaves.
    pub leaf_facts: HashMap<u32, Fact>,
}

pub type EG = EGraph<L, An>;

fn sext(bits: u32, x: u64) -> i64 {
    if bits >= 64 { x as i64 } else { ((x << (64 - bits)) as i64) >> (64 - bits) }
}

/// Facts that a float constant's bits satisfy.
pub fn float_facts(ty: Ty, bits: u64) -> Fact {
    let (ebits, mbits) = match ty {
        Ty::F16 => (5, 10),
        Ty::F32 => (8, 23),
        Ty::F64 => (11, 52),
        _ => return Fact::default(),
    };
    let sign = bits >> (ebits + mbits) & 1;
    let exp = bits >> mbits & ((1 << ebits) - 1);
    let man = bits & ((1 << mbits) - 1);
    let mut f = Fact::default();
    let nan = exp == (1 << ebits) - 1 && man != 0;
    let inf = exp == (1 << ebits) - 1 && man == 0;
    let denorm = exp == 0 && man != 0;
    let zero = exp == 0 && man == 0;
    if !nan {
        f = f.or(Fact::NOTNAN);
    }
    if !inf && !nan {
        f = f.or(Fact::FINITE);
    }
    if !zero && !denorm {
        f = f.or(Fact::NONZERO);
    }
    if !denorm {
        f = f.or(Fact::NODENORM);
    }
    if !(zero && sign == 1) && !(denorm && sign == 1) {
        f = f.or(Fact::NOTNEGZ);
    }
    if sign == 0 {
        f = f.or(Fact::NONNEG);
    }
    f
}

fn is_normal_or_zero_f32(b: u32) -> bool {
    let e = b >> 23 & 0xff;
    let m = b & 0x7f_ffff;
    (e != 0 || m == 0) && e != 0xff
}

impl Analysis<L> for An {
    type Data = Data;

    fn make(egraph: &mut EG, n: &L) -> Data {
        let info = parse(n.op.as_str()).expect("parsed op");
        let ty = info.ty;
        let arg = |i: usize| &egraph[n.args[i]].data;
        let mut facts = Fact::default();
        let mut k = None;
        match &info.kind {
            Kind::Leaf(x) => {
                facts = egraph.analysis.leaf_facts.get(x).copied().unwrap_or_default();
            }
            Kind::Const(b) => {
                k = Some(*b);
                facts = if ty.is_float() { float_facts(ty, *b) } else if *b != 0 { Fact::NONZERO } else { Fact::default() };
            }
            Kind::Call(op, _) => {
                let a0 = n.args.first().map(|&a| egraph[a].data.clone());
                match op {
                    // FAbs: sign cleared (NaN stays NaN)
                    6 => {
                        if let Some(a) = a0 {
                            facts = a.facts.and(Fact::NOTNAN.or(Fact::FINITE).or(Fact::NONZERO).or(Fact::NODENORM)).or(Fact::NONNEG.or(Fact::NOTNEGZ));
                        }
                    }
                    // Saturate: NaN -> 0, clamped to [0, 1]
                    // (not NONNEG: saturate(-0.0) may keep the sign)
                    7 => facts = Fact::NOTNAN.or(Fact::FINITE),
                    _ => {}
                }
            }
            Kind::Op(o) => {
                let o = o.as_str();
                let bits = ty.bits();
                if !ty.is_float() && n.args.len() == 2 && arg(0).ty == ty {
                    if let (Some(a), Some(b)) = (arg(0).k, arg(1).k) {
                        let m = ty.mask();
                        k = match o {
                            "add" => Some(a.wrapping_add(b) & m),
                            "sub" => Some(a.wrapping_sub(b) & m),
                            "mul" => Some(a.wrapping_mul(b) & m),
                            "and" => Some(a & b),
                            "or" => Some(a | b),
                            "xor" => Some(a ^ b),
                            "shl" if b < u64::from(bits) => Some((a << b) & m),
                            "lshr" if b < u64::from(bits) => Some(a >> b),
                            "ashr" if b < u64::from(bits) => Some((sext(bits, a) >> b) as u64 & m),
                            _ => None,
                        };
                    }
                } else if let Some(p) = o.strip_prefix("icmp.") {
                    let at = arg(0).ty;
                    if let (Some(a), Some(b)) = (arg(0).k, arg(1).k) {
                        let (sa, sb) = (sext(at.bits(), a), sext(at.bits(), b));
                        let r = match p {
                            "eq" => a == b,
                            "ne" => a != b,
                            "ugt" => a > b,
                            "uge" => a >= b,
                            "ult" => a < b,
                            "ule" => a <= b,
                            "sgt" => sa > sb,
                            "sge" => sa >= sb,
                            "slt" => sa < sb,
                            "sle" => sa <= sb,
                            _ => return Data { ty, k: None, facts },
                        };
                        k = Some(u64::from(r));
                    }
                } else if let Some(p) = o.strip_prefix("fcmp.") {
                    let at = arg(0).ty;
                    if at == Ty::F32
                        && let (Some(a), Some(b)) = (arg(0).k, arg(1).k)
                    {
                        let (a32, b32) = (a as u32, b as u32);
                        // a denormal may be flushed by the target: don't fold it
                        let denorm = |x: u32| x >> 23 & 0xff == 0 && x & 0x7f_ffff != 0;
                        if !denorm(a32) && !denorm(b32) {
                            let (x, y) = (f32::from_bits(a32), f32::from_bits(b32));
                            let un = x.is_nan() || y.is_nan();
                            let r = match p {
                                "oeq" => !un && x == y,
                                "ogt" => !un && x > y,
                                "oge" => !un && x >= y,
                                "olt" => !un && x < y,
                                "ole" => !un && x <= y,
                                "one" => !un && x != y,
                                "ord" => !un,
                                "uno" => un,
                                "ueq" => un || x == y,
                                "ugt" => un || x > y,
                                "uge" => un || x >= y,
                                "ult" => un || x < y,
                                "ule" => un || x <= y,
                                "une" => un || x != y,
                                _ => return Data { ty, k: None, facts },
                            };
                            k = Some(u64::from(r));
                        }
                    }
                } else if ty == Ty::F32 && matches!(o, "fadd" | "fsub" | "fmul") {
                    let (fa, fb) = (arg(0).facts, arg(1).facts);
                    if let (Some(a), Some(b)) = (arg(0).k, arg(1).k) {
                        let (a32, b32) = (a as u32, b as u32);
                        if is_normal_or_zero_f32(a32) && is_normal_or_zero_f32(b32) {
                            let (x, y) = (f32::from_bits(a32), f32::from_bits(b32));
                            let r = match o {
                                "fadd" => x + y,
                                "fsub" => x - y,
                                _ => x * y,
                            };
                            if is_normal_or_zero_f32(r.to_bits()) && !r.is_nan() {
                                k = Some(u64::from(r.to_bits()));
                            }
                        }
                    }
                    let both = fa.and(fb);
                    if both.has(Fact::NOTNAN.or(Fact::FINITE)) {
                        // no Inf - Inf and no 0 * Inf
                        facts = Fact::NOTNAN;
                    }
                    if o == "fmul" && both.has(Fact::NONNEG.or(Fact::NOTNAN)) {
                        facts = facts.or(Fact::NONNEG);
                    }
                } else if o == "select" {
                    let (a, b) = (arg(1), arg(2));
                    facts = a.facts.and(b.facts);
                    if a.k.is_some() && a.k == b.k {
                        k = a.k;
                    }
                    if let Some(c) = arg(0).k {
                        k = if c != 0 { a.k } else { b.k };
                        facts = if c != 0 { a.facts } else { b.facts };
                    }
                } else if matches!(o, "zext" | "sext" | "trunc" | "bitcast") {
                    let a = arg(0);
                    if let Some(x) = a.k {
                        k = Some(match o {
                            "sext" => sext(a.ty.bits(), x) as u64 & ty.mask(),
                            _ => x & ty.mask(),
                        });
                    }
                    if o == "zext" && a.facts.has(Fact::NONZERO) {
                        facts = Fact::NONZERO;
                    }
                } else if matches!(o, "uitofp" | "sitofp") {
                    let a = arg(0);
                    facts = Fact::NOTNAN.or(Fact::NOTNEGZ).or(Fact::NODENORM);
                    // every integer of up to 16 bits, and every i32/i64 in f32/f64, is finite
                    if ty != Ty::F16 || a.ty.bits() <= 11 {
                        facts = facts.or(Fact::FINITE);
                    }
                    if o == "uitofp" {
                        facts = facts.or(Fact::NONNEG);
                    }
                    if a.facts.has(Fact::NONZERO) {
                        facts = facts.or(Fact::NONZERO);
                    }
                }
                if let Some(v) = k
                    && ty.is_float()
                {
                    facts = facts.or(float_facts(ty, v));
                } else if let Some(v) = k
                    && v != 0
                {
                    facts = facts.or(Fact::NONZERO);
                }
            }
        }
        Data { ty, k, facts }
    }

    fn merge(&mut self, a: &mut Data, b: Data) -> DidMerge {
        let mut changed_a = false;
        if a.k.is_none() && b.k.is_some() {
            a.k = b.k;
            changed_a = true;
        }
        let f = a.facts.or(b.facts);
        if f != a.facts {
            a.facts = f;
            changed_a = true;
        }
        let changed_b = a.k != b.k || a.facts != b.facts;
        DidMerge(changed_a, changed_b)
    }

    fn modify(egraph: &mut EG, id: Id) {
        if let Some(k) = egraph[id].data.k {
            let ty = egraph[id].data.ty;
            let c = egraph.add(konst(ty, k));
            egraph.union(id, c);
        }
    }
}

// ---------------------------------------------------------------------------

/// How hard to try.
#[derive(Clone, Debug)]
pub struct Config {
    pub iter_limit: usize,
    pub node_limit: usize,
    pub time_limit: std::time::Duration,
    pub tiers: rules::Tiers,
    pub cost: cost::Cost,
    /// Check each rewrite with the SMT solver (time limit per query, ms).
    pub validate_ms: Option<u64>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            iter_limit: 12,
            node_limit: 20_000,
            time_limit: std::time::Duration::from_millis(200),
            tiers: rules::Tiers::default(),
            cost: cost::Cost::dxil(),
            validate_ms: None,
        }
    }
}

/// What a run did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub before: f64,
    pub after: f64,
    pub before_ops: usize,
    pub after_ops: usize,
    pub nodes: usize,
    pub classes: usize,
    pub iterations: usize,
    pub stop: String,
    /// Rules that fired during saturation (a superset of those the
    /// extracted DAG depends on).
    pub fired: Vec<String>,
}

/// Saturates and extracts. `None` when the extracted DAG is not cheaper than
/// the input under the cost model.
pub fn optimize(dag: &ExprDag, leaf_facts: &HashMap<u32, Fact>, cfg: &Config) -> (Option<ExprDag>, Report) {
    let an = An { leaf_facts: leaf_facts.clone() };
    let mut eg: EG = EGraph::new(an);
    let mut ids = Vec::with_capacity(dag.nodes.len());
    for n in &dag.nodes {
        let args = n.args.iter().map(|&a| ids[a]).collect();
        let id = eg.add(L { op: Symbol::from(sym(&n.kind, n.ty)), args });
        ids.push(id);
    }
    let roots: Vec<Id> = dag.roots.iter().map(|&r| ids[r]).collect();
    let before = cfg.cost.dag_cost(dag);
    let before_ops = dag.op_count();
    let rw = rules::rules(&cfg.tiers);
    let runner = Runner::default()
        .with_egraph(eg)
        .with_iter_limit(cfg.iter_limit)
        .with_node_limit(cfg.node_limit)
        .with_time_limit(cfg.time_limit)
        .run(&rw);
    let mut fired: HashMap<String, usize> = HashMap::new();
    for it in &runner.iterations {
        for (r, n) in &it.applied {
            *fired.entry(r.to_string()).or_default() += n;
        }
    }
    let mut fired: Vec<String> = fired.into_keys().collect();
    fired.sort();
    let eg = &runner.egraph;
    let out = cost::extract(eg, &roots, &cfg.cost);
    let after = cfg.cost.dag_cost(&out);
    let rep = Report {
        before,
        after,
        before_ops,
        after_ops: out.op_count(),
        nodes: eg.total_number_of_nodes(),
        classes: eg.number_of_classes(),
        iterations: runner.iterations.len(),
        stop: format!("{:?}", runner.stop_reason),
        fired,
    };
    if after + 1e-9 < before { (Some(out), rep) } else { (None, rep) }
}

/// A DAG from s-expression text, for tests: `(add:i32 x0:i32 #1:i32)`.
pub fn dag_from_sexp(s: &str) -> ExprDag {
    let e: RecExpr<L> = s.parse().expect("expression");
    let mut d = ExprDag::default();
    for n in e.as_ref() {
        let info = parse(n.op.as_str()).expect("op");
        d.nodes.push(DagNode { ty: info.ty, kind: info.kind, args: n.args.iter().map(|&a| usize::from(a)).collect() });
    }
    d.roots.push(d.nodes.len() - 1);
    d
}

#[cfg(test)]
mod tests;
