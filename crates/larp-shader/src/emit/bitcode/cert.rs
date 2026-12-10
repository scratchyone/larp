//! Tier B (DESIGN.md 1.2): a candidate module checked against its
//! reference by replay, without a whole-module solver query.
//!
//! Both modules' `main` are evaluated symbolically into one shared,
//! hash-consed value graph, under the same semantics as [`super::smt`]:
//! - Every instruction is a node of its operation and its operands' nodes,
//!   so the same operation on equal operands is the same node on sight.
//!   The only rewrites applied are exact identities: commutative operands
//!   (integer and float `add`/`mul`, bit `and`/`or`/`xor`) are sorted, and
//!   compares are swapped and negated into one canonical predicate.
//! - Every `i1` is a reduced ordered BDD over atoms (the `i1` nodes that are
//!   not boolean connectives: compares, calls, truncations). `and`, `or`,
//!   `xor`, `select` and `icmp eq/ne` of `i1`s are exact BDD operations, so
//!   branch conditions written differently but equal as boolean functions
//!   are one node.
//! - A block runs under the BDD of its in-edges; a phi and a non-`i1`
//!   `select` are a multiplexer: the set of (value, guard) pairs, merged by
//!   value and flattened. Two multiplexers are equal when their sets are.
//!   Values are only observed where their block runs (SSA dominance), and
//!   there exactly one in-edge (or one arm) holds, so equal sets are equal
//!   values wherever either is read.
//! - Calls without effect are functions of their arguments ([`effect`]);
//!   memory reads, and the result of each effect, are functions of their
//!   arguments and of the guards of the effects before them (the "how many
//!   effects so far" of `smt`); wave operations are functions of their
//!   arguments and must be the same sequence, in blocks that always run,
//!   with no discard in the module.
//! - Effects (stores, outputs, atomics, barriers, discards) form the trace:
//!   the two modules must make the same effects, in the same order, with
//!   the same arguments under the same guards.
//!
//! Nothing here depends on how f32 denormals are read (no arithmetic is
//! interpreted), so one replay stands for all three readings of `smt`.
//! Anything outside it (loops, undef operands that differ, a different
//! trace) is `Err`: no proof, and the checker falls through to `smt`.

use std::collections::{BTreeMap, HashMap};

use super::opt::{Effect, effect};
use super::{Const, Module, Op, Term, TypeDef, V};

/// What a successful replay saw.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Replayed {
    pub effects: usize,
    pub nodes: usize,
    pub bdd_nodes: usize,
    /// Effect guards written differently, proven equal by the solver.
    pub guards: usize,
    /// Effect arguments written differently, proven equal as regions.
    pub regions: usize,
    /// Rewrite sites proven equal as regions (the candidate's then stands
    /// for the reference's).
    pub sites: usize,
    /// Solver queries that took.
    pub queries: usize,
}

const F: u32 = 0;
const T: u32 = 1;
const BDD_LIMIT: usize = 1 << 20;
const NODE_LIMIT: usize = 4 << 20;

struct Bdd {
    nodes: Vec<(u32, u32, u32)>,
    uniq: HashMap<(u32, u32, u32), u32>,
    memo: HashMap<(u32, u32, u32), u32>,
}

impl Bdd {
    fn new() -> Bdd {
        Bdd { nodes: vec![(u32::MAX, 0, 0), (u32::MAX, 1, 1)], uniq: HashMap::new(), memo: HashMap::new() }
    }
    fn var(&self, f: u32) -> u32 {
        self.nodes[f as usize].0
    }
    fn mk(&mut self, v: u32, lo: u32, hi: u32) -> Result<u32, String> {
        if lo == hi {
            return Ok(lo);
        }
        if let Some(&n) = self.uniq.get(&(v, lo, hi)) {
            return Ok(n);
        }
        if self.nodes.len() >= BDD_LIMIT {
            return Err("boolean conditions too large".into());
        }
        let n = self.nodes.len() as u32;
        self.nodes.push((v, lo, hi));
        self.uniq.insert((v, lo, hi), n);
        Ok(n)
    }
    fn cof(&self, f: u32, v: u32) -> (u32, u32) {
        let (fv, lo, hi) = self.nodes[f as usize];
        if fv == v { (lo, hi) } else { (f, f) }
    }
    fn ite(&mut self, f: u32, g: u32, h: u32) -> Result<u32, String> {
        if f == T {
            return Ok(g);
        }
        if f == F {
            return Ok(h);
        }
        if g == h {
            return Ok(g);
        }
        if g == T && h == F {
            return Ok(f);
        }
        if let Some(&r) = self.memo.get(&(f, g, h)) {
            return Ok(r);
        }
        let v = self.var(f).min(self.var(g)).min(self.var(h));
        let (f0, f1) = self.cof(f, v);
        let (g0, g1) = self.cof(g, v);
        let (h0, h1) = self.cof(h, v);
        let lo = self.ite(f0, g0, h0)?;
        let hi = self.ite(f1, g1, h1)?;
        let r = self.mk(v, lo, hi)?;
        self.memo.insert((f, g, h), r);
        Ok(r)
    }
    fn and(&mut self, a: u32, b: u32) -> Result<u32, String> {
        self.ite(a, b, F)
    }
    fn or(&mut self, a: u32, b: u32) -> Result<u32, String> {
        self.ite(a, T, b)
    }
    fn not(&mut self, a: u32) -> Result<u32, String> {
        self.ite(a, F, T)
    }
    fn xor(&mut self, a: u32, b: u32) -> Result<u32, String> {
        let nb = self.not(b)?;
        self.ite(a, nb, b)
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Op(String, u32, Vec<u32>),
    Bool(u32),
    /// (value, guard) sorted by value, values distinct, guards nonzero.
    Mux(Vec<(u32, u32)>),
    Fresh(u32),
}

struct Graph {
    keys: HashMap<Key, u32>,
    defs: Vec<Key>,
    bdd: Bdd,
    atoms: HashMap<u32, u32>,
    tys: HashMap<String, u32>,
    fresh: u32,
}

impl Graph {
    fn node(&mut self, k: Key) -> Result<u32, String> {
        if let Some(&n) = self.keys.get(&k) {
            return Ok(n);
        }
        if self.defs.len() >= NODE_LIMIT {
            return Err("value graph too large".into());
        }
        let n = self.defs.len() as u32;
        self.defs.push(k.clone());
        self.keys.insert(k, n);
        Ok(n)
    }
    /// Where two nodes first differ, walking both (for reasons and debugging).
    fn diverge(&self, a: u32, b: u32, depth: u32) -> String {
        let show = |k: &Key| match k {
            Key::Op(o, t, xs) => format!("{o}:{t}/{}", xs.len()),
            Key::Bool(x) => format!("bool{x}"),
            Key::Mux(es) => format!("mux{}", es.len()),
            Key::Fresh(n) => format!("fresh{n}"),
        };
        let (ka, kb) = (&self.defs[a as usize], &self.defs[b as usize]);
        if depth > 0 {
            match (ka, kb) {
                (Key::Op(o, t, xs), Key::Op(p, u, ys)) if o == p && t == u && xs.len() == ys.len() => {
                    if let Some((&x, &y)) = xs.iter().zip(ys).find(|(x, y)| x != y) {
                        return format!(" > {o}{}", self.diverge(x, y, depth - 1));
                    }
                }
                (Key::Mux(xs), Key::Mux(ys)) if xs.len() == ys.len() => {
                    if let Some((&(x, g), &(y, h))) = xs.iter().zip(ys).find(|(x, y)| x.0 != y.0) {
                        let _ = (g, h);
                        return format!(" > mux{}", self.diverge(x, y, depth - 1));
                    }
                    return " > mux guards".into();
                }
                _ => {}
            }
        }
        format!(" : {} vs {}", show(ka), show(kb))
    }
    /// Where two nodes first differ in structure, walking every differing
    /// operand: the rewrite sites (reference node, candidate node).
    fn sites(&self, a: u32, b: u32, out: &mut Vec<(u32, u32)>, seen: &mut std::collections::HashSet<(u32, u32)>, depth: u32) {
        if a == b || !seen.insert((a, b)) {
            return;
        }
        let (ka, kb) = (&self.defs[a as usize], &self.defs[b as usize]);
        if depth > 0 {
            match (ka, kb) {
                (Key::Op(o, t, xs), Key::Op(p, u, ys)) if o == p && t == u && xs.len() == ys.len() => {
                    for (&x, &y) in xs.iter().zip(ys) {
                        self.sites(x, y, out, seen, depth - 1);
                    }
                    return;
                }
                (Key::Mux(xs), Key::Mux(ys)) if xs.len() == ys.len() => {
                    for (x, y) in xs.iter().zip(ys) {
                        self.sites(x.0, y.0, out, seen, depth - 1);
                        if x.1 != y.1 {
                            self.atom_sites(x.1, y.1, out, seen, depth - 1);
                        }
                    }
                    return;
                }
                (Key::Bool(x), Key::Bool(y)) => {
                    let (x, y) = (*x, *y);
                    let before = out.len();
                    self.atom_sites(x, y, out, seen, depth - 1);
                    if out.len() > before {
                        return;
                    }
                }
                _ => {}
            }
        }
        out.push((a, b));
    }

    fn support(&self, f: u32) -> std::collections::BTreeSet<u32> {
        let mut seen = std::collections::HashSet::new();
        let mut st = vec![f];
        let mut vars = std::collections::BTreeSet::new();
        while let Some(x) = st.pop() {
            if x <= T || !seen.insert(x) {
                continue;
            }
            let (v, lo, hi) = self.bdd.nodes[x as usize];
            vars.insert(v);
            st.push(lo);
            st.push(hi);
        }
        vars
    }

    /// Sites under two boolean functions: each atom only one side has is
    /// paired with an atom of the same operation only the other has, the
    /// one sharing most operands.
    fn atom_sites(&self, x: u32, y: u32, out: &mut Vec<(u32, u32)>, seen: &mut std::collections::HashSet<(u32, u32)>, depth: u32) {
        let (sx, sy) = (self.support(x), self.support(y));
        let node_of: HashMap<u32, u32> = self.atoms.iter().map(|(&n, &v)| (v, n)).collect();
        let only_y: Vec<u32> = sy.difference(&sx).filter_map(|v| node_of.get(v).copied()).collect();
        for v in sx.difference(&sy) {
            let Some(&na) = node_of.get(v) else { continue };
            let Key::Op(o, t, xs) = &self.defs[na as usize] else { continue };
            let best = only_y
                .iter()
                .filter_map(|&nb| match &self.defs[nb as usize] {
                    Key::Op(p, u, ys) if p == o && u == t && ys.len() == xs.len() => {
                        Some((xs.iter().zip(ys).filter(|(a, b)| a == b).count(), nb))
                    }
                    _ => None,
                })
                .max();
            if let Some((_, nb)) = best {
                self.sites(na, nb, out, seen, depth);
            }
        }
    }

    /// The atoms one guard depends on and the other does not (for reasons).
    fn support_diff(&self, a: u32, b: u32) -> String {
        let sup = |f: u32| {
            let mut seen = std::collections::BTreeSet::new();
            let mut st = vec![f];
            let mut vars = std::collections::BTreeSet::new();
            while let Some(x) = st.pop() {
                if x <= T || !seen.insert(x) {
                    continue;
                }
                let (v, lo, hi) = self.bdd.nodes[x as usize];
                vars.insert(v);
                st.push(lo);
                st.push(hi);
            }
            vars
        };
        let (sa, sb) = (sup(a), sup(b));
        let name = |v: &u32| {
            let n = self.atoms.iter().find(|(_, x)| *x == v).map(|(n, _)| *n).unwrap_or(0);
            match &self.defs[n as usize] {
                Key::Op(o, _, xs) => format!("{o}/{}", xs.len()),
                _ => "?".into(),
            }
        };
        let only_a: Vec<String> = sa.difference(&sb).map(name).collect();
        let only_b: Vec<String> = sb.difference(&sa).map(name).collect();
        format!(" (vars {} vs {}; only ref [{}] only cand [{}])", sa.len(), sb.len(), only_a.join(" "), only_b.join(" "))
    }
    /// A bitcast to `ty`: of a multiplexer, the multiplexer of the bitcasts;
    /// of a bitcast from `ty`, the value itself (bits kept both ways).
    fn bitcast(&mut self, a: u32, ty: u32) -> Result<u32, String> {
        match self.defs[a as usize].clone() {
            Key::Mux(es) => {
                let mut out = Vec::with_capacity(es.len());
                for (v, gd) in es {
                    out.push((gd, self.bitcast(v, ty)?));
                }
                self.mux(out)
            }
            Key::Op(o, _, xs) if o == "castBitcast" && xs.len() == 1 && self.ty_of(xs[0]) == Some(ty) => Ok(xs[0]),
            _ => self.node(Key::Op("castBitcast".into(), ty, vec![a])),
        }
    }
    fn ty_of(&self, n: u32) -> Option<u32> {
        match &self.defs[n as usize] {
            Key::Op(o, t, _) if !o.starts_with("fn ") && !o.starts_with("global ") => Some(*t),
            _ => None,
        }
    }
    fn fresh(&mut self) -> Result<u32, String> {
        self.fresh += 1;
        self.node(Key::Fresh(self.fresh))
    }
    fn boolean(&mut self, b: u32) -> Result<u32, String> {
        self.node(Key::Bool(b))
    }
    /// The BDD of an `i1` node (an atom unless it is one already).
    fn bdd_of(&mut self, n: u32) -> Result<u32, String> {
        if let Key::Bool(b) = self.defs[n as usize] {
            return Ok(b);
        }
        let next = self.atoms.len() as u32;
        let v = *self.atoms.entry(n).or_insert(next);
        self.bdd.mk(v, F, T)
    }
    fn atom(&mut self, n: u32) -> Result<u32, String> {
        let b = self.bdd_of(n)?;
        self.boolean(b)
    }
    fn mux(&mut self, entries: Vec<(u32, u32)>) -> Result<u32, String> {
        let mut by: BTreeMap<u32, u32> = BTreeMap::new();
        for (g, n) in entries {
            if g == F {
                continue;
            }
            let flat = match &self.defs[n as usize] {
                Key::Mux(es) => es.clone(),
                _ => vec![(n, T)],
            };
            for (v, g2) in flat {
                let g = self.bdd.and(g, g2)?;
                if g == F {
                    continue;
                }
                let acc = by.get(&v).copied().unwrap_or(F);
                let o = self.bdd.or(acc, g)?;
                by.insert(v, o);
            }
        }
        match by.len() {
            0 => self.fresh(),
            1 => Ok(*by.keys().next().unwrap()),
            _ => self.node(Key::Mux(by.into_iter().collect())),
        }
    }
}

impl Graph {
    /// Proves each pair of guards equal as boolean functions of their atoms,
    /// in both f32 input readings (denormals kept, flushed). Atoms that are
    /// compares get IEEE (float) or bit-vector (integer) compare semantics
    /// over their operands; operands that are constants are their bits, any
    /// other operand node is a free value (one per node: equal nodes are
    /// equal values); any other atom is a free boolean. Returns the number of
    /// queries run; `Err` unless every one is `unsat`.
    fn prove_guards(&self, pairs: &[(u32, u32)], timeout_ms: u64) -> Result<usize, String> {
        use std::fmt::Write as _;
        let width = |t: u32| -> Option<u32> {
            let s = self.tys.iter().find(|e| *e.1 == t).map(|e| e.0.as_str())?;
            match s {
                "Float" => Some(32),
                "Half" => Some(16),
                "Double" => Some(64),
                _ => s.strip_prefix("Int(").and_then(|r| r.strip_suffix(')')).and_then(|n| n.parse().ok()),
            }
        };
        let float = |t: u32| matches!(self.tys.iter().find(|e| *e.1 == t).map(|e| e.0.as_str()), Some("Float" | "Half"));
        let atom_of: HashMap<u32, u32> = self.atoms.iter().map(|(&n, &v)| (v, n)).collect();
        // BDD nodes under the pairs, children first
        let mut order = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut st: Vec<(u32, bool)> = pairs.iter().flat_map(|&(a, b)| [(a, false), (b, false)]).collect();
        while let Some((x, done)) = st.pop() {
            if x <= T {
                continue;
            }
            if done {
                order.push(x);
                continue;
            }
            if !seen.insert(x) {
                continue;
            }
            let (_, lo, hi) = self.bdd.nodes[x as usize];
            st.push((x, true));
            st.push((lo, false));
            st.push((hi, false));
        }
        let vars: std::collections::BTreeSet<u32> = order.iter().map(|&x| self.bdd.nodes[x as usize].0).collect();
        let mut any_f32 = false;
        let mut queries = 0;
        for flush in [false, true] {
            if flush && !any_f32 {
                break;
            }
            let mut q = String::from("(set-logic QF_FPBV)\n");
            let mut leaves = std::collections::BTreeSet::new();
            let mut leaf = |q: &mut String, n: u32, w: u32| -> String {
                if let Key::Op(o, _, xs) = &self.defs[n as usize]
                    && xs.is_empty()
                {
                    let bits = if let Some(x) = o.strip_prefix("int") {
                        x.parse::<i64>().ok().map(|x| x as u64)
                    } else if let Some(x) = o.strip_prefix("float") {
                        x.parse::<u32>().ok().map(u64::from)
                    } else if let Some(x) = o.strip_prefix("half") {
                        x.parse::<u16>().ok().map(u64::from)
                    } else {
                        None
                    };
                    if let Some(b) = bits {
                        let b = if w == 64 { b } else { b & ((1u64 << w) - 1) };
                        return format!("(_ bv{b} {w})");
                    }
                }
                if leaves.insert(n) {
                    let _ = writeln!(q, "(declare-const n{n} (_ BitVec {w}))");
                }
                format!("n{n}")
            };
            for &v in &vars {
                let n = atom_of.get(&v).copied();
                let def = match n.map(|n| &self.defs[n as usize]) {
                    Some(Key::Op(o, _, xs)) if o.starts_with("cmp") && xs.len() == 2 => {
                        let p: u8 = o[3..].parse().map_err(|_| "compare predicate")?;
                        let t = match &self.defs[xs[0] as usize] {
                            Key::Op(_, t, _) => Some(*t),
                            _ => None,
                        };
                        match t.and_then(|t| width(t).map(|w| (t, w))) {
                            Some((t, w)) if p >= 32 => {
                                let (a, b) = (leaf(&mut q, xs[0], w), leaf(&mut q, xs[1], w));
                                let _ = float(t);
                                let o = match p {
                                    32 => "=",
                                    34 => "bvugt",
                                    35 => "bvuge",
                                    36 => "bvult",
                                    37 => "bvule",
                                    38 => "bvsgt",
                                    39 => "bvsge",
                                    40 => "bvslt",
                                    41 => "bvsle",
                                    _ => return Err(format!("int predicate {p}")),
                                };
                                Some(format!("({o} {a} {b})"))
                            }
                            Some((t, w)) if float(t) && p < 16 => {
                                any_f32 |= w == 32;
                                let (a, b) = (leaf(&mut q, xs[0], w), leaf(&mut q, xs[1], w));
                                let (e, sg) = if w == 32 { (8, 24) } else { (5, 11) };
                                let fp = |x: &str| {
                                    let x = if w == 32 && flush {
                                        format!("(ite (= ((_ extract 30 23) {x}) #x00) (concat ((_ extract 31 31) {x}) (_ bv0 31)) {x})")
                                    } else {
                                        x.to_string()
                                    };
                                    format!("((_ to_fp {e} {sg}) {x})")
                                };
                                let (x, y) = (fp(&a), fp(&b));
                                let uno = format!("(or (fp.isNaN {x}) (fp.isNaN {y}))");
                                let (lt, gt, eq) = (format!("(fp.lt {x} {y})"), format!("(fp.gt {x} {y})"), format!("(fp.eq {x} {y})"));
                                let base = match p & 7 {
                                    0 => "false".to_string(),
                                    1 => eq,
                                    2 => gt,
                                    3 => format!("(or {gt} {eq})"),
                                    4 => lt,
                                    5 => format!("(or {lt} {eq})"),
                                    6 => format!("(or {lt} {gt})"),
                                    _ => "true".to_string(),
                                };
                                Some(match p {
                                    0 => "false".into(),
                                    15 => "true".into(),
                                    7 => format!("(not {uno})"),
                                    8 => uno,
                                    1..=6 => format!("(and (not {uno}) {base})"),
                                    _ => format!("(or {uno} {base})"),
                                })
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                match def {
                    Some(d) => {
                        let _ = writeln!(q, "(define-fun v{v} () Bool {d})");
                    }
                    None => {
                        let _ = writeln!(q, "(declare-const v{v} Bool)");
                    }
                }
            }
            let name = |x: u32| match x {
                F => "false".to_string(),
                T => "true".to_string(),
                x => format!("b{x}"),
            };
            for &x in &order {
                let (v, lo, hi) = self.bdd.nodes[x as usize];
                let _ = writeln!(q, "(define-fun b{x} () Bool (ite v{v} {} {}))", name(hi), name(lo));
            }
            let eqs: Vec<String> = pairs.iter().map(|&(a, b)| format!("(= {} {})", name(a), name(b))).collect();
            let _ = writeln!(q, "(assert (not (and true {})))\n(check-sat)", eqs.join(" "));
            queries += 1;
            match super::smt::solve(&q, timeout_ms) {
                super::smt::Smt::Equal => {}
                other => return Err(format!("guards written differently not proven equal (flush={flush}): {other:?}")),
            }
        }
        Ok(queries)
    }
}

fn ty_key(m: &Module, t: super::Ty) -> String {
    match &m.types[t.0 as usize] {
        TypeDef::Ptr(p, s) => format!("ptr{s}({})", ty_key(m, *p)),
        TypeDef::Struct(n, f) => {
            format!("{{{}:{}}}", n.as_deref().unwrap_or(""), f.iter().map(|&f| ty_key(m, f)).collect::<Vec<_>>().join(","))
        }
        TypeDef::Array(n, e) => format!("[{n}x{}]", ty_key(m, *e)),
        TypeDef::Func(r, a) => format!("fn({})->{}", a.iter().map(|&a| ty_key(m, a)).collect::<Vec<_>>().join(","), ty_key(m, *r)),
        other => format!("{other:?}"),
    }
}

struct Ev {
    what: String,
    args: Vec<u32>,
    guard: u32,
    /// The operands as written (region roots for arguments that differ).
    ops: Vec<V>,
}

struct Side<'a> {
    m: &'a Module,
    vals: HashMap<u32, u32>,
    tys: HashMap<u32, u32>,
    events: Vec<Ev>,
    lanes: Vec<(String, Vec<u32>)>,
    count: Option<u32>,
    discards: bool,
    undefs: HashMap<u32, u32>,
    /// The reference's trace, when this side is the candidate: an event whose
    /// guard differs from the reference's event at its place takes the
    /// reference's guard, and the two guards are left to prove equal.
    expect: Option<&'a [Ev]>,
    obligations: Vec<(u32, u32)>,
    regions: Vec<(V, V)>,
}

fn is_i1(m: &Module, t: super::Ty) -> bool {
    matches!(m.types[t.0 as usize], TypeDef::Int(1))
}

/// Canonical compare: operands ordered by node, predicate swapped to match,
/// then the smaller of a predicate and its complement (with the negation
/// returned).
fn canon_cmp(p: u8, a: u32, b: u32) -> (u8, u32, u32, bool) {
    use super::pred::*;
    let swap = |p: u8| -> u8 {
        match p {
            OGT => OLT,
            OLT => OGT,
            OGE => OLE,
            OLE => OGE,
            UGT => ULT,
            ULT => UGT,
            UGE => ULE,
            ULE => UGE,
            IUGT => IULT,
            IULT => IUGT,
            IUGE => IULE,
            IULE => IUGE,
            SGT => SLT,
            SLT => SGT,
            SGE => SLE,
            SLE => SGE,
            p => p,
        }
    };
    let (p, a, b) = if a > b { (swap(p), b, a) } else { (p, a, b) };
    let not = |p: u8| -> u8 {
        if p < 16 {
            p ^ 15
        } else {
            match p {
                EQ => NE,
                NE => EQ,
                IUGT => IULE,
                IULE => IUGT,
                IUGE => IULT,
                IULT => IUGE,
                SGT => SLE,
                SLE => SGT,
                SGE => SLT,
                SLT => SGE,
                p => p,
            }
        }
    };
    let q = not(p);
    if q < p { (q, a, b, true) } else { (p, a, b, false) }
}

impl Side<'_> {
    fn ty(&mut self, g: &mut Graph, t: super::Ty) -> u32 {
        if let Some(&k) = self.tys.get(&t.0) {
            return k;
        }
        let s = ty_key(self.m, t);
        let next = g.tys.len() as u32;
        let k = *g.tys.entry(s).or_insert(next);
        self.tys.insert(t.0, k);
        k
    }

    fn constant(&mut self, g: &mut Graph, c: u32) -> Result<u32, String> {
        let (t, k) = self.m.consts[c as usize].clone();
        if is_i1(self.m, t) {
            return match k {
                Const::Int(x) => g.boolean(if x & 1 != 0 { T } else { F }),
                Const::Undef => g.fresh(),
                _ => Err("i1 constant".into()),
            };
        }
        let ty = self.ty(g, t);
        match k {
            Const::Int(x) => g.node(Key::Op(format!("int{x}"), ty, Vec::new())),
            Const::Half(x) => g.node(Key::Op(format!("half{x}"), ty, Vec::new())),
            Const::Float(x) => g.node(Key::Op(format!("float{x}"), ty, Vec::new())),
            Const::Undef => g.fresh(),
            Const::Aggregate(xs) => {
                let mut a = Vec::new();
                for x in xs {
                    a.push(self.constant(g, x)?);
                }
                g.node(Key::Op("agg".into(), ty, a))
            }
        }
    }

    fn get(&mut self, g: &mut Graph, v: V) -> Result<u32, String> {
        match v {
            V::Inst(k) => self.vals.get(&k).copied().ok_or_else(|| format!("%{k} used before it is defined")),
            V::Const(c) => self.constant(g, c),
            V::Func(f) => g.node(Key::Op(format!("fn {}", self.m.funcs[f as usize].name), 0, Vec::new())),
            V::Global(x) => g.node(Key::Op(format!("global {}", self.m.globals[x as usize].name), 0, Vec::new())),
        }
    }

    fn count(&mut self, g: &mut Graph) -> Result<u32, String> {
        if let Some(c) = self.count {
            return Ok(c);
        }
        let mut gs = Vec::with_capacity(self.events.len());
        for e in &self.events {
            gs.push(g.boolean(e.guard)?);
        }
        let c = g.node(Key::Op("count".into(), 0, gs))?;
        self.count = Some(c);
        Ok(c)
    }

    fn effect(&mut self, g: &mut Graph, what: String, args: Vec<u32>, ops: Vec<V>, ty: u32, guard: u32) -> Result<u32, String> {
        let c = self.count(g)?;
        let mut a = args.clone();
        a.push(c);
        let r = g.node(Key::Op(format!("effect {what}"), ty, a))?;
        if guard != F {
            let mut guard = guard;
            if let Some(e) = self.expect.and_then(|x| x.get(self.events.len()))
                && e.what == what
                && e.guard != guard
                && e.guard != F
            {
                self.obligations.push((e.guard, guard));
                guard = e.guard;
            }
            let mut args = args;
            // an argument written differently: the reference's stands for it,
            // and the two are left to prove equal as a region
            if let Some(e) = self.expect.and_then(|x| x.get(self.events.len()))
                && e.what == what
                && e.args.len() == args.len()
                && e.ops.len() == ops.len()
                && e.args != args
            {
                for j in 0..args.len() {
                    if e.args[j] != args[j] {
                        self.regions.push((e.ops[j], ops[j]));
                    }
                }
                args = e.args.clone();
            }
            self.events.push(Ev { what, args, guard, ops });
            self.count = None;
        }
        Ok(r)
    }

    /// Whether `ptr` points into a constant table (read as a value, not memory).
    fn table(&self, ptr: V) -> bool {
        let V::Inst(k) = ptr else { return false };
        match &self.m.insts[k as usize].op {
            Op::Gep(_, V::Global(gl), _) => self.m.globals[*gl as usize].init.is_some(),
            _ => false,
        }
    }

    fn inst(&mut self, g: &mut Graph, i: u32, reach: u32) -> Result<u32, String> {
        let m = self.m;
        let inst = &m.insts[i as usize];
        let i1 = is_i1(m, inst.ty);
        let ty = self.ty(g, inst.ty);
        let n = match &inst.op {
            Op::Bin(op, a, b) => {
                let (a, b) = (self.get(g, *a)?, self.get(g, *b)?);
                if i1 {
                    let (x, y) = (g.bdd_of(a)?, g.bdd_of(b)?);
                    let r = match op {
                        super::Bin::And => g.bdd.and(x, y)?,
                        super::Bin::Or => g.bdd.or(x, y)?,
                        super::Bin::Xor => g.bdd.xor(x, y)?,
                        _ => {
                            let n = g.node(Key::Op(format!("bin{op:?}"), ty, vec![a, b]))?;
                            return g.atom(n);
                        }
                    };
                    return g.boolean(r);
                }
                let (a, b) = match op {
                    super::Bin::Add | super::Bin::Mul | super::Bin::And | super::Bin::Or | super::Bin::Xor if a > b => (b, a),
                    _ => (a, b),
                };
                g.node(Key::Op(format!("bin{op:?}"), ty, vec![a, b]))?
            }
            Op::Cmp(p, a, b) => {
                let opnd_i1 = match a {
                    V::Inst(k) => is_i1(m, m.insts[*k as usize].ty),
                    V::Const(k) => is_i1(m, m.consts[*k as usize].0),
                    _ => false,
                };
                let (a, b) = (self.get(g, *a)?, self.get(g, *b)?);
                if opnd_i1 && (*p == super::pred::EQ || *p == super::pred::NE) {
                    let (x, y) = (g.bdd_of(a)?, g.bdd_of(b)?);
                    let mut r = g.bdd.xor(x, y)?;
                    if *p == super::pred::EQ {
                        r = g.bdd.not(r)?;
                    }
                    return g.boolean(r);
                }
                let (p, a, b, neg) = canon_cmp(*p, a, b);
                let n = g.node(Key::Op(format!("cmp{p}"), ty, vec![a, b]))?;
                let mut r = g.bdd_of(n)?;
                if neg {
                    r = g.bdd.not(r)?;
                }
                return g.boolean(r);
            }
            Op::Select(c, a, b) => {
                let c = self.get(g, *c)?;
                let c = g.bdd_of(c)?;
                let (a, b) = (self.get(g, *a)?, self.get(g, *b)?);
                if i1 {
                    let (x, y) = (g.bdd_of(a)?, g.bdd_of(b)?);
                    let r = g.bdd.ite(c, x, y)?;
                    return g.boolean(r);
                }
                let nc = g.bdd.not(c)?;
                return g.mux(vec![(c, a), (nc, b)]);
            }
            Op::Cast(op, a) => {
                let a = self.get(g, *a)?;
                if *op == super::Cast::Bitcast && !i1 {
                    g.bitcast(a, ty)?
                } else {
                    g.node(Key::Op(format!("cast{op:?}"), ty, vec![a]))?
                }
            }
            Op::Extract(a, k) => {
                let a = self.get(g, *a)?;
                if let Key::Mux(es) = g.defs[a as usize].clone() {
                    let mut out = Vec::new();
                    for (v, gd) in es {
                        let e = g.node(Key::Op(format!("extract{k}"), ty, vec![v]))?;
                        let e = if i1 { g.atom(e)? } else { e };
                        out.push((gd, e));
                    }
                    if i1 {
                        let mut r = F;
                        for (gd, e) in out {
                            let b = g.bdd_of(e)?;
                            let t = g.bdd.and(gd, b)?;
                            r = g.bdd.or(r, t)?;
                        }
                        return g.boolean(r);
                    }
                    return g.mux(out);
                }
                g.node(Key::Op(format!("extract{k}"), ty, vec![a]))?
            }
            Op::Call(f, args) => {
                let func = &m.funcs[*f as usize];
                let short = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                let undef = |x: V| matches!(x, V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef));
                let mut a = Vec::with_capacity(args.len());
                for &x in args {
                    a.push(if undef(x) { u32::MAX } else { self.get(g, x)? });
                }
                // An undef argument is named by where it is used: the callee,
                // the argument and the other arguments, and how many such uses
                // came before. A candidate's uses so named are distinct (each
                // its own free value); a reference may give each of its undefs
                // any value, so it takes the value of the candidate's use of
                // the same name. Equal names are then equal values.
                for j in 0..a.len() {
                    if a[j] == u32::MAX {
                        let ty = self.ty(g, m.consts[match args[j] { V::Const(c) => c as usize, _ => 0 }].0);
                        let mut key: Vec<u32> = a.iter().map(|&x| if x == u32::MAX { u32::MAX - 1 } else { x }).collect();
                        key.push(j as u32);
                        let name = format!("undef {} {ty}", func.name);
                        let base = g.node(Key::Op(name.clone(), ty, key))?;
                        let n = self.undefs.entry(base).or_insert(0);
                        *n += 1;
                        let k = *n;
                        a[j] = g.node(Key::Op(format!("{name}#{k}"), ty, vec![base]))?;
                    }
                }
                let class =
                    if short == "waveGetLaneIndex" || short == "waveGetLaneCount" { Effect::Pure } else { effect(func) };
                // wave operations, and quad reads (implicit derivatives, LOD,
                // derivative opcodes), read other lanes: they must run where
                // every input runs, with no discard, as the same sequence in
                // both modules; each is its own function, named by its place
                // in that sequence (never merged on equal arguments)
                if class == Effect::Lanes || super::smt::quad_dependent(m, *f, args) {
                    if self.discards {
                        return Err(format!("cross-lane {short} in a module that discards"));
                    }
                    if reach != T {
                        return Err(format!("cross-lane {short} in a block not every input runs"));
                    }
                    let k = self.lanes.len() as u32;
                    self.lanes.push((func.name.clone(), a.clone()));
                    a.push(g.node(Key::Op(format!("lane op {k}"), 0, Vec::new()))?);
                }
                match class {
                    Effect::Pure => g.node(Key::Op(format!("call {}", func.name), ty, a))?,
                    Effect::Reads => {
                        a.push(self.count(g)?);
                        g.node(Key::Op(format!("read {}", func.name), ty, a))?
                    }
                    Effect::Lanes => g.node(Key::Op(format!("lanes {}", func.name), ty, a))?,
                    Effect::Writes => self.effect(g, func.name.clone(), a, args.clone(), ty, reach)?,
                }
            }
            Op::Gep(t, base, idx) => {
                let st = self.ty(g, *t);
                let mut a = vec![st, self.get(g, *base)?];
                for &x in idx {
                    a.push(self.get(g, x)?);
                }
                g.node(Key::Op("gep".into(), ty, a))?
            }
            Op::Load(ptr) => {
                let p = self.get(g, *ptr)?;
                if self.table(*ptr) {
                    g.node(Key::Op("table.load".into(), ty, vec![p]))?
                } else {
                    let c = self.count(g)?;
                    g.node(Key::Op("groupshared.load".into(), ty, vec![p, c]))?
                }
            }
            Op::Store(ptr, v) => {
                let a = vec![self.get(g, *ptr)?, self.get(g, *v)?];
                self.effect(g, "groupshared.store".into(), a, vec![*ptr, *v], ty, reach)?
            }
            Op::AtomicRmw(op, ptr, v) => {
                let a = vec![self.get(g, *ptr)?, self.get(g, *v)?];
                self.effect(g, format!("groupshared.atomic.{op:?}"), a, vec![*ptr, *v], ty, reach)?
            }
            Op::CmpXchg(ptr, x, y) => {
                let a = vec![self.get(g, *ptr)?, self.get(g, *x)?, self.get(g, *y)?];
                self.effect(g, "groupshared.cmpxchg".into(), a, vec![*ptr, *x, *y], ty, reach)?
            }
            Op::Phi(_) => return Err("phi in a block body".into()),
        };
        if i1 { g.atom(n) } else { Ok(n) }
    }
}

fn succs(m: &Module, b: usize) -> Vec<usize> {
    match m.blocks[b].term {
        Some(Term::Br(t)) => vec![t],
        Some(Term::CondBr(_, t, f)) => vec![t, f],
        _ => Vec::new(),
    }
}

/// Blocks reachable from the entry in an order where every edge goes
/// forward, or `Err` on a loop.
fn topo(m: &Module) -> Result<Vec<usize>, String> {
    let n = m.blocks.len();
    let mut state = vec![0u8; n];
    let mut post = Vec::new();
    let mut stack = vec![(0usize, false)];
    while let Some((b, done)) = stack.pop() {
        if done {
            state[b] = 2;
            post.push(b);
            continue;
        }
        if state[b] != 0 {
            continue;
        }
        state[b] = 1;
        stack.push((b, true));
        for s in succs(m, b) {
            match state[s] {
                1 => return Err("loop".into()),
                0 => stack.push((s, false)),
                _ => {}
            }
        }
    }
    post.reverse();
    Ok(post)
}

struct Trace {
    events: Vec<Ev>,
    lanes: Vec<(String, Vec<u32>)>,
    guards: Vec<(u32, u32)>,
    regions: Vec<(V, V)>,
    vals: HashMap<u32, u32>,
}

fn run(g: &mut Graph, m: &Module, expect: Option<&[Ev]>, subst: &HashMap<u32, u32>) -> Result<Trace, String> {
    let order = topo(m)?;
    let mut s = Side {
        m,
        vals: HashMap::new(),
        tys: HashMap::new(),
        events: Vec::new(),
        lanes: Vec::new(),
        count: None,
        undefs: HashMap::new(),
        expect,
        obligations: Vec::new(),
        regions: Vec::new(),
        discards: m.funcs.iter().any(|f| f.name.starts_with("dx.op.discard")),
    };
    let mut edge: HashMap<(usize, usize), u32> = HashMap::new();
    let mut into: HashMap<usize, u32> = HashMap::new();
    for &b in &order {
        let reach = if b == 0 { T } else { into.get(&b).copied().unwrap_or(F) };
        let blk = &m.blocks[b];
        for &i in &blk.phis {
            let inst = &m.insts[i as usize];
            let Op::Phi(inc) = &inst.op else { return Err("phi expected".into()) };
            let mut entries = Vec::new();
            for &(v, from) in inc {
                let Some(&gd) = edge.get(&(from, b)) else { continue };
                if gd == F {
                    continue;
                }
                let n = s.get(g, v)?;
                entries.push((gd, n));
            }
            let n = if is_i1(m, inst.ty) {
                let mut r = F;
                for (gd, n) in entries {
                    let x = g.bdd_of(n)?;
                    let t = g.bdd.and(gd, x)?;
                    r = g.bdd.or(r, t)?;
                }
                g.boolean(r)?
            } else {
                g.mux(entries)?
            };
            let n = subst.get(&i).copied().unwrap_or(n);
            s.vals.insert(i, n);
        }
        for &i in &blk.body {
            let n = s.inst(g, i, reach)?;
            let n = subst.get(&i).copied().unwrap_or(n);
            s.vals.insert(i, n);
        }
        let mut add = |to: usize, gd: u32, g: &mut Graph| -> Result<(), String> {
            let e = edge.get(&(b, to)).copied().unwrap_or(F);
            let e = g.bdd.or(e, gd)?;
            edge.insert((b, to), e);
            let r = into.get(&to).copied().unwrap_or(F);
            let r = g.bdd.or(r, gd)?;
            into.insert(to, r);
            Ok(())
        };
        match blk.term {
            Some(Term::Br(t)) => add(t, reach, g)?,
            Some(Term::CondBr(c, t, f)) => {
                let c = s.get(g, c)?;
                let c = g.bdd_of(c)?;
                let gt = g.bdd.and(reach, c)?;
                let nc = g.bdd.not(c)?;
                let gf = g.bdd.and(reach, nc)?;
                add(t, gt, g)?;
                add(f, gf, g)?;
            }
            _ => {}
        }
    }
    Ok(Trace { events: s.events, lanes: s.lanes, guards: s.obligations, regions: s.regions, vals: s.vals })
}

fn operands(m: &Module, i: u32) -> Vec<V> {
    match &m.insts[i as usize].op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => vec![*a, *b],
        Op::Cast(_, a) | Op::Extract(a, _) => vec![*a],
        Op::Select(a, b, c) => vec![*a, *b, *c],
        Op::Call(_, xs) => xs.clone(),
        _ => Vec::new(),
    }
}

/// The regions of arguments written differently: each root pair's
/// instructions down to the first values the replay already showed equal
/// (the same node on both sides), which become the leaves.
fn regions(r: &Module, rt: &Trace, x: &Module, xt: &Trace, roots: &[(V, V)]) -> Result<Vec<super::smt::Region>, String> {
    let rep = |vals: &HashMap<u32, u32>| -> HashMap<u32, u32> {
        let mut out: HashMap<u32, u32> = HashMap::new();
        for (&i, &n) in vals {
            let e = out.entry(n).or_insert(i);
            *e = (*e).min(i);
        }
        out
    };
    let (rep_r, rep_x) = (rep(&rt.vals), rep(&xt.vals));
    let mut out = Vec::new();
    for &(a, b) in roots {
        let (V::Inst(p), V::Inst(q)) = (a, b) else { return Err("an argument written differently is a constant".into()) };
        let mut leaves = std::collections::BTreeSet::new();
        for (m, root, vals, other, side) in [(r, p, &rt.vals, &rep_x, 0), (x, q, &xt.vals, &rep_r, 1)] {
            let mut seen = std::collections::HashSet::new();
            let mut st = vec![root];
            while let Some(i) = st.pop() {
                if !seen.insert(i) {
                    continue;
                }
                if seen.len() > 4096 {
                    return Err("region too large".into());
                }
                for v in operands(m, i) {
                    let V::Inst(k) = v else { continue };
                    match vals.get(&k).and_then(|n| other.get(n)) {
                        Some(&o) => {
                            leaves.insert(if side == 0 { (k, o) } else { (o, k) });
                        }
                        None => st.push(k),
                    }
                }
            }
        }
        out.push(super::smt::Region { roots: vec![(p, q)], leaves: leaves.into_iter().collect() });
    }
    Ok(out)
}

/// Replays `candidate` against `reference` (module notes): `Ok` when both
/// make the same effect trace for every input, `Err` with the first
/// difference or what is outside the replay.
pub(crate) fn replay(reference: &Module, candidate: &Module, timeout_ms: u64) -> Result<Replayed, String> {
    // candidate instruction -> reference instruction, each pair proven equal
    // as a region before it is used
    let mut subst: HashMap<u32, u32> = HashMap::new();
    let mut queries = 0;
    let mut sites_proven = 0;
    for round in 0..=MAX_ROUNDS {
        let mut g = Graph { keys: HashMap::new(), defs: Vec::new(), bdd: Bdd::new(), atoms: HashMap::new(), tys: HashMap::new(), fresh: 0 };
        let rt = run(&mut g, reference, None, &HashMap::new()).map_err(|e| format!("reference: {e}"))?;
        let by_node: HashMap<u32, u32> = subst.iter().filter_map(|(&q, &p)| rt.vals.get(&p).map(|&n| (q, n))).collect();
        let xt = run(&mut g, candidate, Some(&rt.events), &by_node).map_err(|e| format!("candidate: {e}"))?;
        let (re, rl, xe, xl, obligations) = (&rt.events, &rt.lanes, &xt.events, &xt.lanes, &xt.guards);
        if rl != xl {
            let k = rl.iter().zip(xl.iter()).take_while(|(a, b)| a == b).count();
            return Err(format!("wave operations differ at {k} ({} against {})", rl.len(), xl.len()));
        }
        for (k, (a, b)) in re.iter().zip(xe.iter()).enumerate() {
            if a.what != b.what {
                return Err(format!("effect {k}: {} against {}", a.what, b.what));
            }
            if a.guard != b.guard {
                return Err(format!("effect {k} ({}): guards differ{}", a.what, g.support_diff(a.guard, b.guard)));
            }
            if a.args != b.args {
                let j = a.args.iter().zip(&b.args).take_while(|(x, y)| x == y).count();
                return Err(format!("effect {k} ({}): argument {j} differs{}", a.what, g.diverge(a.args[j], b.args[j], 12)));
            }
        }
        if re.len() != xe.len() {
            return Err(format!("{} effects against {}", re.len(), xe.len()));
        }
        let mut out = Replayed {
            effects: re.len(),
            nodes: g.defs.len(),
            bdd_nodes: g.bdd.nodes.len(),
            guards: obligations.len(),
            regions: xt.regions.len(),
            sites: sites_proven,
            queries,
        };
        if obligations.is_empty() && xt.regions.is_empty() {
            return Ok(out);
        }
        // Rewrite sites under what still differs: proven as regions, then the
        // candidate's site stands for the reference's and the replay reruns.
        if round < MAX_ROUNDS {
            let mut found = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for &(gr, gx) in obligations {
                g.atom_sites(gr, gx, &mut found, &mut seen, 64);
            }
            for &(a, b) in &xt.regions {
                let (V::Inst(p), V::Inst(q)) = (a, b) else { continue };
                if let (Some(&na), Some(&nb)) = (rt.vals.get(&p), xt.vals.get(&q)) {
                    g.sites(na, nb, &mut found, &mut seen, 64);
                }
            }
            let rep = |vals: &HashMap<u32, u32>| -> HashMap<u32, u32> {
                let mut out: HashMap<u32, u32> = HashMap::new();
                for (&i, &n) in vals {
                    let e = out.entry(n).or_insert(i);
                    *e = (*e).min(i);
                }
                out
            };
            let (rep_r, rep_x) = (rep(&rt.vals), rep(&xt.vals));
            let roots: Vec<(V, V)> = found
                .iter()
                .filter_map(|&(na, nb)| Some((rep_r.get(&na).copied()?, rep_x.get(&nb).copied()?)))
                .filter(|(_, q)| !subst.contains_key(q))
                .map(|(p, q)| (V::Inst(p), V::Inst(q)))
                .collect();
            let debug = std::env::var("CERT_DEBUG").is_ok();
            if debug {
                for &(na, nb) in &found {
                    eprintln!("round {round} site {} | {} (reps {:?} {:?})", g.diverge(na, na, 0), g.diverge(nb, nb, 0), rep_r.get(&na), rep_x.get(&nb));
                }
                eprintln!("roots {roots:?} regions {:?}", regions(reference, &rt, candidate, &xt, &roots).map(|r| r.len()));
            }
            // each site alone must make a region (pure code down to equal
            // values); those that do are proven together, else one by one
            let roots: Vec<(V, V)> =
                roots.into_iter().filter(|r| {
                    let q = regions(reference, &rt, candidate, &xt, std::slice::from_ref(r))
                        .and_then(|g| super::smt::region_query_aligned(reference, candidate, &g, super::smt::Denorm::Preserve));
                    if debug && let Err(e) = &q {
                        eprintln!("round {round} site {r:?}: {}", e.chars().take(120).collect::<String>());
                    }
                    q.is_ok()
                }).collect();
            let prove = |roots: &[(V, V)], queries: &mut usize| -> bool {
                let Ok(regions) = regions(reference, &rt, candidate, &xt, roots) else { return false };
                for den in super::smt::DENORMS {
                    let Ok(q) = super::smt::region_query_aligned(reference, candidate, &regions, den) else { return false };
                    *queries += 1;
                    let ans = super::smt::solve(&q, timeout_ms);
                    if debug {
                        eprintln!("round {round} {} sites {den:?}: {ans:?}", roots.len());
                    }
                    if ans != super::smt::Smt::Equal {
                        return false;
                    }
                }
                true
            };
            let mut proven: Vec<(V, V)> = Vec::new();
            if !roots.is_empty() {
                if prove(&roots, &mut queries) {
                    proven = roots;
                } else if roots.len() > 1 {
                    for r in roots.into_iter().take(MAX_SITES) {
                        if prove(std::slice::from_ref(&r), &mut queries) {
                            proven.push(r);
                        }
                    }
                }
            }
            if !proven.is_empty() {
                for (p, q) in proven {
                    if let (V::Inst(p), V::Inst(q)) = (p, q) {
                        subst.insert(q, p);
                        sites_proven += 1;
                    }
                }
                continue;
            }
        }
        // no (provable) sites: what differs is proven as it stands
        if !obligations.is_empty() {
            out.queries += g.prove_guards(obligations, timeout_ms)?;
        }
        if !xt.regions.is_empty() {
            let regions = regions(reference, &rt, candidate, &xt, &xt.regions)?;
            for den in super::smt::DENORMS {
                let q = super::smt::region_query_aligned(reference, candidate, &regions, den).map_err(|e| format!("regions: {e}"))?;
                out.queries += 1;
                match super::smt::solve(&q, timeout_ms) {
                    super::smt::Smt::Equal => {}
                    other => return Err(format!("arguments written differently not proven equal ({den:?}): {other:?}")),
                }
            }
        }
        return Ok(out);
    }
    unreachable!()
}

/// Rounds of rewrite sites a replay proves before it gives up on them.
const MAX_ROUNDS: usize = 6;
/// Sites proven one by one in a round when they cannot all be proven together.
const MAX_SITES: usize = 8;

#[cfg(feature = "decomp")]
impl super::check_bridge::Kept {
    /// [`replay`] of `candidate` against this module.
    pub fn replay(&self, candidate: &super::check_bridge::Kept, timeout_ms: u64) -> Result<Replayed, String> {
        replay(self.module(), candidate.module(), timeout_ms)
    }
}
