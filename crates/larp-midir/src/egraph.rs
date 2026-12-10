//! The e-graph superoptimiser (`larp-egraph`) on MidIR's straight-line
//! regions: each region's pure scalar dataflow goes out as an expression DAG
//! over opaque leaves (memory reads, calls with effects, values from other
//! regions), comes back as the cheapest equivalent DAG the exact rule set
//! finds, and is emitted again where it is first needed.
//!
//! Only operations without effects move, and only within their region, so
//! nothing crosses a store, a lane read or a branch. Integer division and
//! float division stay put (leaves): division by zero is not the same on
//! every target.

use std::collections::{HashMap, HashSet};

use larp_egraph::{self as eg, DagNode, ExprDag, Kind};

use crate::bridge::{ConstDef, TyDef};
use crate::ir::{Arg, DxOp, Effect, Func, Node, Op, Ty};

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub regions: usize,
    pub regions_changed: usize,
    pub ops_before: usize,
    pub ops_after: usize,
    pub aborted: usize,
    pub stopped_early: usize,
    /// Rewrites the SMT check refuted, or couldn't settle in time (both dropped).
    pub refuted: usize,
    pub unknown: usize,
    pub proven: usize,
    /// Proven only under facts about leaves from outside the region.
    pub proven_with_facts: usize,
    pub fired: HashMap<String, usize>,
}

fn scalar(f: &Func, t: Ty) -> Option<eg::Ty> {
    if t.lanes != 1 {
        return None;
    }
    Some(match f.types.get(t.base as usize)? {
        TyDef::Int(1) => eg::Ty::I1,
        TyDef::Int(8) => eg::Ty::I8,
        TyDef::Int(16) => eg::Ty::I16,
        TyDef::Int(32) => eg::Ty::I32,
        TyDef::Int(64) => eg::Ty::I64,
        TyDef::Half => eg::Ty::F16,
        TyDef::Float => eg::Ty::F32,
        TyDef::Double => eg::Ty::F64,
        _ => return None,
    })
}

fn tydef(t: eg::Ty) -> TyDef {
    match t {
        eg::Ty::I1 => TyDef::Int(1),
        eg::Ty::I8 => TyDef::Int(8),
        eg::Ty::I16 => TyDef::Int(16),
        eg::Ty::I32 => TyDef::Int(32),
        eg::Ty::I64 => TyDef::Int(64),
        eg::Ty::F16 => TyDef::Half,
        eg::Ty::F32 => TyDef::Float,
        eg::Ty::F64 => TyDef::Double,
    }
}

const FBIN: [(u8, &str); 3] = [(0, "fadd"), (1, "fsub"), (2, "fmul")];
const IBIN: [(u8, &str); 9] = [(0, "add"), (1, "sub"), (2, "mul"), (7, "shl"), (8, "lshr"), (9, "ashr"), (10, "and"), (11, "or"), (12, "xor")];
const CAST: [(u8, &str); 10] =
    [(0, "trunc"), (1, "zext"), (2, "sext"), (3, "fptoui"), (4, "fptosi"), (5, "uitofp"), (6, "sitofp"), (7, "fptrunc"), (8, "fpext"), (11, "bitcast")];
const FCMP: [(u8, &str); 14] = [
    (1, "fcmp.oeq"),
    (2, "fcmp.ogt"),
    (3, "fcmp.oge"),
    (4, "fcmp.olt"),
    (5, "fcmp.ole"),
    (6, "fcmp.one"),
    (7, "fcmp.ord"),
    (8, "fcmp.uno"),
    (9, "fcmp.ueq"),
    (10, "fcmp.ugt"),
    (11, "fcmp.uge"),
    (12, "fcmp.ult"),
    (13, "fcmp.ule"),
    (14, "fcmp.une"),
];
const ICMP: [(u8, &str); 10] = [
    (32, "icmp.eq"),
    (33, "icmp.ne"),
    (34, "icmp.ugt"),
    (35, "icmp.uge"),
    (36, "icmp.ult"),
    (37, "icmp.ule"),
    (38, "icmp.sgt"),
    (39, "icmp.sge"),
    (40, "icmp.slt"),
    (41, "icmp.sle"),
];

fn name_of(table: &[(u8, &'static str)], c: u8) -> Option<&'static str> {
    table.iter().find(|x| x.0 == c).map(|x| x.1)
}
fn code_of(table: &[(u8, &'static str)], n: &str) -> Option<u8> {
    table.iter().find(|x| x.1 == n).map(|x| x.0)
}

/// The DAG operation an instruction is, if the e-graph may own it.
fn kind(f: &Func, i: u32) -> Option<(eg::Ty, Kind)> {
    let inst = &f.insts[i as usize];
    let ty = scalar(f, inst.ty)?;
    if f.effect(i) != Effect::Pure {
        return None;
    }
    let k = match &inst.op {
        Op::Bin(c, ..) => Kind::Op(if ty.is_float() { name_of(&FBIN, *c)? } else { name_of(&IBIN, *c)? }.into()),
        Op::Cmp(p, ..) => Kind::Op(name_of(&FCMP, *p).or_else(|| name_of(&ICMP, *p))?.into()),
        Op::Select(..) => Kind::Op("select".into()),
        Op::Cast(c, _) => Kind::Op(name_of(&CAST, *c)?.into()),
        Op::Call { func, op, .. } => Kind::Call(op.code(), *func),
        _ => return None,
    };
    Some((ty, k))
}

fn arg_ty(f: &Func, a: Arg) -> Option<eg::Ty> {
    match a {
        Arg::I(i) => scalar(f, f.insts[i as usize].ty),
        Arg::C(c) => {
            let t = f.consts[c as usize].0;
            scalar(f, Ty::scalar(t))
        }
        Arg::X(_) => None,
    }
}

fn const_bits(f: &Func, c: u32, t: eg::Ty) -> Option<u64> {
    Some(match &f.consts[c as usize].1 {
        ConstDef::Int(x) => (*x as u64) & t.mask(),
        ConstDef::Half(h) => u64::from(*h),
        ConstDef::Float(b) => u64::from(*b),
        _ => return None,
    })
}

fn sext(bits: u32, x: u64) -> i64 {
    if bits >= 64 { x as i64 } else { ((x << (64 - bits)) as i64) >> (64 - bits) }
}

/// Who reads each instruction's value: (instruction users, read as a branch condition).
fn users(f: &Func) -> HashMap<u32, (Vec<u32>, bool)> {
    let mut u: HashMap<u32, (Vec<u32>, bool)> = HashMap::new();
    for i in f.walk() {
        for a in Func::args(&f.insts[i as usize].op) {
            if let Arg::I(x) = a {
                u.entry(x).or_default().0.push(i);
            }
        }
    }
    fn conds(n: &[Node], u: &mut HashMap<u32, (Vec<u32>, bool)>) {
        for x in n {
            match x {
                Node::If { cond, then, els } => {
                    if let Arg::I(c) = cond {
                        u.entry(*c).or_default().1 = true;
                    }
                    conds(then, u);
                    conds(els, u);
                }
                Node::Loop { body } => conds(body, u),
                _ => {}
            }
        }
    }
    conds(&f.body, &mut u);
    u
}

struct Region<'a> {
    code: &'a [u32],
}

/// Facts about every pure scalar value of `f`, from the e-graph's analysis
/// alone (no rewrites) over the whole function: values from other regions
/// come into a region as leaves, and these are their facts.
fn global_facts(f: &Func) -> HashMap<u32, eg::Fact> {
    let mut g: eg::EG = egg::EGraph::new(eg::An::default());
    let mut id_of: HashMap<u32, egg::Id> = HashMap::new();
    let mut leaf_n = 0u32;
    let mut out = HashMap::new();
    for i in f.walk() {
        let Some((ty, k)) = kind(f, i) else { continue };
        let mut ids = Vec::new();
        let mut ok = true;
        for a in Func::args(&f.insts[i as usize].op) {
            let Some(at) = arg_ty(f, a) else {
                ok = false;
                break;
            };
            let id = match a {
                Arg::I(x) if id_of.contains_key(&x) => id_of[&x],
                Arg::C(c) if const_bits(f, c, at).is_some() => g.add(eg::konst(at, const_bits(f, c, at).unwrap_or(0))),
                _ => {
                    leaf_n += 1;
                    g.add(eg::L { op: egg::Symbol::from(eg::sym(&Kind::Leaf(leaf_n), at)), args: vec![] })
                }
            };
            ids.push(id);
        }
        if !ok {
            continue;
        }
        let id = g.add(eg::L { op: egg::Symbol::from(eg::sym(&k, ty)), args: ids });
        id_of.insert(i, id);
    }
    g.rebuild();
    for (i, id) in id_of {
        let fa = g[id].data.facts;
        if fa != eg::Fact::default() {
            out.insert(i, fa);
        }
    }
    out
}

/// Runs the superoptimiser over every region of `f`.
pub fn run(f: &mut Func, cfg: &eg::Config) -> Stats {
    let mut st = Stats::default();
    let users = users(f);
    let gf = global_facts(f);
    let mut repl: HashMap<u32, Arg> = HashMap::new();
    let mut body = std::mem::take(&mut f.body);
    walk(f, &mut body, cfg, &users, &gf, &mut repl, &mut st);
    f.body = body;
    crate::passes::apply(f, &repl);
    st
}

fn walk(f: &mut Func, nodes: &mut [Node], cfg: &eg::Config, users: &HashMap<u32, (Vec<u32>, bool)>, gf: &HashMap<u32, eg::Fact>, repl: &mut HashMap<u32, Arg>, st: &mut Stats) {
    for n in nodes.iter_mut() {
        match n {
            Node::Code(code) => {
                if let Some(new) = region(f, &Region { code }, cfg, users, gf, repl, st) {
                    *code = new;
                }
            }
            Node::If { then, els, .. } => {
                walk(f, then, cfg, users, gf, repl, st);
                walk(f, els, cfg, users, gf, repl, st);
            }
            Node::Loop { body } => walk(f, body, cfg, users, gf, repl, st),
            _ => {}
        }
    }
}

fn region(f: &mut Func, r: &Region<'_>, cfg: &eg::Config, users: &HashMap<u32, (Vec<u32>, bool)>, gf: &HashMap<u32, eg::Fact>, repl: &mut HashMap<u32, Arg>, st: &mut Stats) -> Option<Vec<u32>> {
    // the region's pure instructions, as DAG nodes
    let mut dag = ExprDag::default();
    let mut node_of: HashMap<u32, usize> = HashMap::new();
    let mut leaf_of: HashMap<Arg, usize> = HashMap::new();
    let mut leaves: Vec<Arg> = Vec::new();
    let mut const_of: HashMap<(u32, eg::Ty), usize> = HashMap::new();
    for &i in r.code {
        let Some((ty, k)) = kind(f, i) else { continue };
        let args = Func::args(&f.insts[i as usize].op);
        let mut ids = Vec::with_capacity(args.len());
        let mut ok = true;
        for a in args {
            let Some(at) = arg_ty(f, a) else {
                ok = false;
                break;
            };
            let id = match a {
                Arg::I(x) if node_of.contains_key(&x) => node_of[&x],
                Arg::C(c) if const_bits(f, c, at).is_some() => *const_of.entry((c, at)).or_insert_with(|| {
                    dag.nodes.push(DagNode { ty: at, kind: Kind::Const(const_bits(f, c, at).unwrap_or(0)), args: vec![] });
                    dag.nodes.len() - 1
                }),
                _ => *leaf_of.entry(a).or_insert_with(|| {
                    leaves.push(a);
                    dag.nodes.push(DagNode { ty: at, kind: Kind::Leaf(leaves.len() as u32 - 1), args: vec![] });
                    dag.nodes.len() - 1
                }),
            };
            ids.push(id);
        }
        if !ok {
            continue;
        }
        dag.nodes.push(DagNode { ty, kind: k, args: ids });
        node_of.insert(i, dag.nodes.len() - 1);
    }
    if node_of.len() < 2 {
        return None;
    }
    st.regions += 1;
    // roots: values read by anything but the region's own pure instructions
    let mut roots: Vec<u32> = Vec::new();
    for &i in r.code {
        if !node_of.contains_key(&i) {
            continue;
        }
        let (us, cond) = users.get(&i).cloned().unwrap_or_default();
        if cond || us.iter().any(|u| !node_of.contains_key(u)) {
            roots.push(i);
        }
    }
    if roots.is_empty() {
        return None;
    }
    dag.roots = roots.iter().map(|i| node_of[i]).collect();
    let before = dag.op_count();
    let mut lf: HashMap<u32, eg::Fact> = HashMap::new();
    for (n, a) in leaves.iter().enumerate() {
        if let Arg::I(x) = a
            && let Some(&fa) = gf.get(x)
        {
            lf.insert(n as u32, fa);
        }
    }
    let (out, rep) = eg::optimize(&dag, &lf, cfg);
    if !rep.stop.contains("Saturated") {
        st.stopped_early += 1;
    }
    for r2 in &rep.fired {
        *st.fired.entry(r2.clone()).or_default() += 1;
    }
    let out = out?;
    if let Some(ms) = cfg.validate_ms {
        let v = match eg::smt::proven(&dag, &out, ms) {
            eg::smt::Verdict::Proven => {
                st.proven += 1;
                eg::smt::Verdict::Proven
            }
            v if lf.is_empty() => v,
            _ => {
                let v = eg::smt::proven_with(&dag, &out, ms, &lf);
                if v == eg::smt::Verdict::Proven {
                    st.proven_with_facts += 1;
                }
                v
            }
        };
        match v {
            eg::smt::Verdict::Proven => {}
            eg::smt::Verdict::Refuted => {
                st.refuted += 1;
                if std::env::var_os("EG_DUMP_REFUTED").is_some() {
                    eprintln!("REFUTED\n{}", eg::smt::query_with(&dag, &out, eg::smt::Mode::Ieee, &lf));
                }
                return None;
            }
            eg::smt::Verdict::Unknown => {
                st.unknown += 1;
                return None;
            }
        }
    }
    // emit: each root's value just before its first reader in the region,
    // or at the end of the region for readers elsewhere
    let mut emitted: HashSet<u32> = HashSet::new();
    let in_region: HashSet<u32> = r.code.iter().copied().collect();
    let mut made: HashMap<usize, Arg> = HashMap::new();
    let mut new_code: Vec<u32> = Vec::new();
    let root_node: HashMap<u32, usize> = roots.iter().zip(&out.roots).map(|(&i, &n)| (i, n)).collect();
    let mut done_roots: HashSet<u32> = HashSet::new();
    let ok = (|| {
        for &i in r.code {
            if node_of.contains_key(&i) {
                continue;
            }
            for a in Func::args(&f.insts[i as usize].op) {
                if let Arg::I(x) = a
                    && let Some(&n) = root_node.get(&x)
                    && done_roots.insert(x)
                {
                    let v = emit(f, &out, n, &leaves, &in_region, &emitted, &mut made, &mut new_code)?;
                    repl.insert(x, v);
                }
            }
            new_code.push(i);
            emitted.insert(i);
        }
        for &x in &roots {
            if done_roots.insert(x) {
                let v = emit(f, &out, root_node[&x], &leaves, &in_region, &emitted, &mut made, &mut new_code)?;
                repl.insert(x, v);
            }
        }
        Some(())
    })();
    if ok.is_none() {
        for x in &roots {
            repl.remove(x);
        }
        st.aborted += 1;
        return None;
    }
    st.regions_changed += 1;
    st.ops_before += before;
    st.ops_after += out.op_count();
    Some(new_code)
}

#[allow(clippy::too_many_arguments)]
fn emit(
    f: &mut Func,
    out: &ExprDag,
    n: usize,
    leaves: &[Arg],
    in_region: &HashSet<u32>,
    emitted: &HashSet<u32>,
    made: &mut HashMap<usize, Arg>,
    code: &mut Vec<u32>,
) -> Option<Arg> {
    if let Some(&a) = made.get(&n) {
        return Some(a);
    }
    let node = out.nodes[n].clone();
    let ty = f.find_type(&tydef(node.ty))?;
    let a = match &node.kind {
        Kind::Leaf(l) => {
            let a = leaves[*l as usize];
            if let Arg::I(x) = a
                && in_region.contains(&x)
                && !emitted.contains(&x)
            {
                return None;
            }
            a
        }
        Kind::Const(b) => {
            let c = match node.ty {
                eg::Ty::F16 => ConstDef::Half(*b as u16),
                eg::Ty::F32 => ConstDef::Float(*b as u32),
                eg::Ty::F64 => return None,
                t => ConstDef::Int(sext(t.bits(), *b)),
            };
            f.konst(ty, c)
        }
        Kind::Op(_) | Kind::Call(..) => {
            let mut args = Vec::with_capacity(node.args.len());
            for &c in &node.args {
                args.push(emit(f, out, c, leaves, in_region, emitted, made, code)?);
            }
            let op = match &node.kind {
                Kind::Call(o, func) => Op::Call { func: *func, op: DxOp::from_opcode(*o), args },
                Kind::Op(name) => {
                    let name = name.as_str();
                    if name == "select" {
                        Op::Select(args[0], args[1], args[2])
                    } else if let Some(c) = code_of(&FBIN, name).filter(|_| node.ty.is_float()) {
                        Op::Bin(c, args[0], args[1])
                    } else if let Some(c) = code_of(&IBIN, name).filter(|_| !node.ty.is_float()) {
                        Op::Bin(c, args[0], args[1])
                    } else if let Some(p) = code_of(&FCMP, name).or_else(|| code_of(&ICMP, name)) {
                        Op::Cmp(p, args[0], args[1])
                    } else if let Some(c) = code_of(&CAST, name) {
                        Op::Cast(c, args[0])
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            let i = f.push(Ty::scalar(ty), op);
            code.push(i);
            Arg::I(i)
        }
    };
    made.insert(n, a);
    Some(a)
}
