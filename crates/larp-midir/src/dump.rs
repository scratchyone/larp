//! LLVM-flavoured text of a bridge [`Snapshot`], for reading what the
//! lowering and the clean-up made.

use std::fmt::Write;

use crate::bridge::{ConstDef, OpDef, Snapshot, TermDef, TyDef, Val};

pub fn ty(s: &Snapshot, t: u32) -> String {
    match &s.types[t as usize] {
        TyDef::Void => "void".into(),
        TyDef::Int(b) => format!("i{b}"),
        TyDef::Half => "half".into(),
        TyDef::Float => "float".into(),
        TyDef::Double => "double".into(),
        TyDef::Ptr(p, sp) => format!("{} addrspace({sp})*", ty(s, *p)),
        TyDef::Struct(Some(n), _) => format!("%{n}"),
        TyDef::Struct(None, f) => format!("{{{}}}", f.iter().map(|&x| ty(s, x)).collect::<Vec<_>>().join(", ")),
        TyDef::Array(n, e) => format!("[{n} x {}]", ty(s, *e)),
        TyDef::Func(..) => "fn".into(),
    }
}

pub fn val(s: &Snapshot, v: Val) -> String {
    match v {
        Val::Inst(i) => format!("%{i}"),
        Val::Global(g) => format!("@{}", s.globals[g as usize].name),
        Val::Func(f) => format!("@{}", s.funcs[f as usize].name),
        Val::Const(c) => match &s.consts[c as usize].1 {
            ConstDef::Int(x) => format!("{x}"),
            ConstDef::Half(h) => format!("h0x{h:04x}"),
            ConstDef::Float(f) => format!("{}", f32::from_bits(*f)),
            ConstDef::Undef => "undef".into(),
            ConstDef::Aggregate(_) => format!("agg#{c}"),
        },
    }
}

const BIN: [&str; 13] = ["add", "sub", "mul", "udiv", "sdiv", "urem", "srem", "shl", "lshr", "ashr", "and", "or", "xor"];

pub fn inst(s: &Snapshot, i: u32) -> String {
    let d = &s.insts[i as usize];
    let v = |x: Val| val(s, x);
    let body = match &d.op {
        OpDef::Bin(c, a, b) => format!("{} {}, {}", BIN[*c as usize], v(*a), v(*b)),
        OpDef::Cast(c, a) => format!("cast{c} {}", v(*a)),
        OpDef::Cmp(p, a, b) => format!("cmp{p} {}, {}", v(*a), v(*b)),
        OpDef::Select(c, a, b) => format!("select {}, {}, {}", v(*c), v(*a), v(*b)),
        OpDef::Extract(a, k) => format!("extract {}, {k}", v(*a)),
        OpDef::Call(f, a) => format!(
            "call {}({})",
            s.funcs[*f as usize].name,
            a.iter().map(|&x| v(x)).collect::<Vec<_>>().join(", ")
        ),
        OpDef::Phi(a) => format!(
            "phi {}",
            a.iter().map(|&(x, b)| format!("[{}, b{b}]", v(x))).collect::<Vec<_>>().join(" ")
        ),
        OpDef::Gep(_, p, a) => format!("gep {}, {}", v(*p), a.iter().map(|&x| v(x)).collect::<Vec<_>>().join(", ")),
        OpDef::Load(p) => format!("load {}", v(*p)),
        OpDef::Store(p, x) => format!("store {}, {}", v(*p), v(*x)),
        OpDef::AtomicRmw(r, p, x) => format!("atomic{r} {}, {}", v(*p), v(*x)),
        OpDef::CmpXchg(p, e, n) => format!("cmpxchg {}, {}, {}", v(*p), v(*e), v(*n)),
    };
    format!("%{i}: {} = {body}", ty(s, d.ty))
}

pub fn module(s: &Snapshot) -> String {
    let mut o = String::new();
    for (b, bl) in s.blocks.iter().enumerate() {
        let Some(t) = bl.term else { continue };
        let _ = writeln!(o, "b{b}:");
        for &i in bl.phis.iter().chain(&bl.body) {
            let _ = writeln!(o, "  {}", inst(s, i));
        }
        let _ = match t {
            TermDef::Br(x) => writeln!(o, "  br b{x}"),
            TermDef::CondBr(c, x, y) => writeln!(o, "  br {}, b{x}, b{y}", val(s, c)),
            TermDef::Ret => writeln!(o, "  ret"),
        };
    }
    o
}

/// The region tree of a mid-level function, one instruction a line.
pub fn tree(f: &crate::ir::Func) -> String {
    use crate::ir::{Node, Op};
    fn go(f: &crate::ir::Func, n: &[Node], d: usize, o: &mut String) {
        let pad = "  ".repeat(d);
        for x in n {
            match x {
                Node::Code(c) => {
                    for &i in c {
                        let op = &f.insts[i as usize].op;
                        let t = match op {
                            Op::VarSet(v, a) => format!("var{v}{} = {a:?}", if f.flag_vars.contains(v) { "(flag)" } else { "" }),
                            Op::VarGet(v) => format!("get var{v}{}", if f.flag_vars.contains(v) { "(flag)" } else { "" }),
                            Op::Call { op, .. } => format!("call {op:?}"),
                            o => format!("{}", format!("{o:?}").chars().take(40).collect::<String>()),
                        };
                        let _ = writeln!(o, "{pad}%{i}: {t}");
                    }
                }
                Node::If { cond, then, els } => {
                    let _ = writeln!(o, "{pad}if {cond:?} {{");
                    go(f, then, d + 1, o);
                    let _ = writeln!(o, "{pad}}} else {{");
                    go(f, els, d + 1, o);
                    let _ = writeln!(o, "{pad}}}");
                }
                Node::Loop { body } => {
                    let _ = writeln!(o, "{pad}loop {{");
                    go(f, body, d + 1, o);
                    let _ = writeln!(o, "{pad}}}");
                }
                Node::Break => {
                    let _ = writeln!(o, "{pad}break");
                }
                Node::Continue => {
                    let _ = writeln!(o, "{pad}continue");
                }
                Node::Return => {
                    let _ = writeln!(o, "{pad}return");
                }
            }
        }
    }
    let mut o = String::new();
    go(f, &f.body, 0, &mut o);
    o
}
