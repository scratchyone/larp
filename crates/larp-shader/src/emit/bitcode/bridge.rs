//! The door a mid-level IR (`larp-midir`) goes through: a plain-data copy of
//! `main` as the lowering made it ([`Snapshot`]), a way to put rewritten code
//! back ([`Bridge::replace_code`]), and the checks a rewrite is held to (the
//! CPU interpreter's record, the structural verifier, peak liveness).
//!
//! Only with the `decomp` (or `midir`) feature, and only while a [`Hook`] is installed on
//! the translating thread ([`with_hook`]): without one, translation is the
//! same code path and the same bytes, and no shader cache key changes.

use std::cell::RefCell;

use super::compiler::analysis::{Cfg, DomTree, Liveness};
use super::{Attr, Block, Cast, Const, Inst, Module, Op, Rmw, Term, Ty, TypeDef, V};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TyDef {
    Void,
    Int(u32),
    Half,
    Float,
    Double,
    Ptr(u32, u32),
    Struct(Option<String>, Vec<u32>),
    Array(u32, u32),
    Func(u32, Vec<u32>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ConstDef {
    Int(i64),
    Half(u16),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Val {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// LLVM's codes: `Bin` as `bitcode::Bin`, casts as `bitcode::Cast`, compare
/// predicates as `bitcode::pred`, atomics as `bitcode::Rmw`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpDef {
    Bin(u8, Val, Val),
    Cast(u8, Val),
    Cmp(u8, Val, Val),
    Select(Val, Val, Val),
    Extract(Val, u32),
    Call(u32, Vec<Val>),
    Phi(Vec<(Val, usize)>),
    Gep(u32, Val, Vec<Val>),
    Load(Val),
    Store(Val, Val),
    AtomicRmw(u8, Val, Val),
    CmpXchg(Val, Val, Val),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstDef {
    pub ty: u32,
    pub op: OpDef,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TermDef {
    Br(usize),
    CondBr(Val, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlockDef {
    pub phis: Vec<u32>,
    pub body: Vec<u32>,
    pub term: Option<TermDef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncDef {
    pub name: String,
    pub ty: u32,
    /// 1 `readnone`, 2 `nounwind`, 3 `readonly`, 4 `noduplicate`.
    pub attr: Option<u8>,
    pub body: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalDef {
    pub name: String,
    pub ty: u32,
    pub space: u32,
    /// A constant table's initialiser (a constant id).
    pub init: Option<u32>,
}

/// `main` and everything it names, as plain data. Blocks that nothing
/// reaches are empty; block 0 is the entry.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub types: Vec<TyDef>,
    pub consts: Vec<(u32, ConstDef)>,
    pub globals: Vec<GlobalDef>,
    pub funcs: Vec<FuncDef>,
    pub insts: Vec<InstDef>,
    pub blocks: Vec<BlockDef>,
    pub preserve_fp_contraction: bool,
    pub is_compute: bool,
}

/// What one interpreted run did (`interp::Record`), comparable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunRecord {
    pub effects: Vec<(u64, Vec<u64>)>,
    pub finished: bool,
    pub lanes: Vec<Vec<u64>>,
    pub zero_divisions: usize,
    pub steps: u64,
}

pub struct Bridge<'a> {
    m: &'a mut Module,
}

fn val(v: V) -> Val {
    match v {
        V::Global(i) => Val::Global(i),
        V::Func(i) => Val::Func(i),
        V::Const(i) => Val::Const(i),
        V::Inst(i) => Val::Inst(i),
    }
}

fn v(x: Val) -> V {
    match x {
        Val::Global(i) => V::Global(i),
        Val::Func(i) => V::Func(i),
        Val::Const(i) => V::Const(i),
        Val::Inst(i) => V::Inst(i),
    }
}

fn ty_def(t: &TypeDef) -> TyDef {
    match t {
        TypeDef::Void => TyDef::Void,
        TypeDef::Int(b) => TyDef::Int(*b),
        TypeDef::Half => TyDef::Half,
        TypeDef::Float => TyDef::Float,
        TypeDef::Double => TyDef::Double,
        TypeDef::Ptr(p, s) => TyDef::Ptr(p.0, *s),
        TypeDef::Struct(n, f) => TyDef::Struct(n.clone(), f.iter().map(|t| t.0).collect()),
        TypeDef::Array(n, t) => TyDef::Array(*n, t.0),
        TypeDef::Func(r, p) => TyDef::Func(r.0, p.iter().map(|t| t.0).collect()),
    }
}

fn type_def(t: &TyDef) -> TypeDef {
    match t {
        TyDef::Void => TypeDef::Void,
        TyDef::Int(b) => TypeDef::Int(*b),
        TyDef::Half => TypeDef::Half,
        TyDef::Float => TypeDef::Float,
        TyDef::Double => TypeDef::Double,
        TyDef::Ptr(p, s) => TypeDef::Ptr(Ty(*p), *s),
        TyDef::Struct(n, f) => TypeDef::Struct(n.clone(), f.iter().map(|&t| Ty(t)).collect()),
        TyDef::Array(n, t) => TypeDef::Array(*n, Ty(*t)),
        TyDef::Func(r, p) => TypeDef::Func(Ty(*r), p.iter().map(|&t| Ty(t)).collect()),
    }
}

fn cast_of(code: u8) -> Cast {
    match code {
        0 => Cast::Trunc,
        1 => Cast::ZExt,
        2 => Cast::SExt,
        3 => Cast::FpToUi,
        4 => Cast::FpToSi,
        5 => Cast::UiToFp,
        6 => Cast::SiToFp,
        7 => Cast::FpTrunc,
        8 => Cast::FpExt,
        11 => Cast::Bitcast,
        _ => panic!("cast code {code}"),
    }
}

fn bin_of(code: u8) -> super::Bin {
    use super::Bin::*;
    match code {
        0 => Add,
        1 => Sub,
        2 => Mul,
        3 => UDiv,
        4 => SDiv,
        5 => URem,
        7 => Shl,
        8 => LShr,
        9 => AShr,
        10 => And,
        11 => Or,
        12 => Xor,
        _ => panic!("binary code {code}"),
    }
}

fn rmw_of(code: u8) -> Rmw {
    match code {
        0 => Rmw::Xchg,
        1 => Rmw::Add,
        2 => Rmw::Sub,
        3 => Rmw::And,
        5 => Rmw::Or,
        6 => Rmw::Xor,
        7 => Rmw::Max,
        8 => Rmw::Min,
        9 => Rmw::UMax,
        10 => Rmw::UMin,
        _ => panic!("rmw code {code}"),
    }
}

fn attr_of(a: u8) -> Attr {
    match a {
        1 => Attr::ReadNone,
        2 => Attr::NoUnwind,
        3 => Attr::ReadOnly,
        _ => Attr::NoDuplicate,
    }
}

impl Bridge<'_> {
    pub fn snapshot(&self) -> Snapshot {
        let m = &*self.m;
        Snapshot {
            types: m.types.iter().map(ty_def).collect(),
            consts: m
                .consts
                .iter()
                .map(|(t, c)| {
                    let c = match c {
                        Const::Int(x) => ConstDef::Int(*x),
                        Const::Half(x) => ConstDef::Half(*x),
                        Const::Float(x) => ConstDef::Float(*x),
                        Const::Undef => ConstDef::Undef,
                        Const::Aggregate(x) => ConstDef::Aggregate(x.clone()),
                    };
                    (t.0, c)
                })
                .collect(),
            globals: m
                .globals
                .iter()
                .map(|g| GlobalDef {
                    name: g.name.clone(),
                    ty: g.ty.0,
                    space: g.space,
                    init: g.init,
                })
                .collect(),
            funcs: m
                .funcs
                .iter()
                .map(|f| FuncDef {
                    name: f.name.clone(),
                    ty: f.ty.0,
                    attr: f.attr.map(|a| a as u8),
                    body: f.body,
                })
                .collect(),
            insts: m
                .insts
                .iter()
                .map(|i| InstDef {
                    ty: i.ty.0,
                    op: match &i.op {
                        Op::Bin(b, x, y) => OpDef::Bin(*b as u8, val(*x), val(*y)),
                        Op::Cast(c, x) => OpDef::Cast(*c as u8, val(*x)),
                        Op::Cmp(p, x, y) => OpDef::Cmp(*p, val(*x), val(*y)),
                        Op::Select(c, x, y) => OpDef::Select(val(*c), val(*x), val(*y)),
                        Op::Extract(x, k) => OpDef::Extract(val(*x), *k),
                        Op::Call(f, a) => OpDef::Call(*f, a.iter().map(|&x| val(x)).collect()),
                        Op::Phi(a) => OpDef::Phi(a.iter().map(|&(x, b)| (val(x), b)).collect()),
                        Op::Gep(t, p, a) => OpDef::Gep(t.0, val(*p), a.iter().map(|&x| val(x)).collect()),
                        Op::Load(p) => OpDef::Load(val(*p)),
                        Op::Store(p, x) => OpDef::Store(val(*p), val(*x)),
                        Op::AtomicRmw(r, p, x) => OpDef::AtomicRmw(*r as u8, val(*p), val(*x)),
                        Op::CmpXchg(p, e, n) => OpDef::CmpXchg(val(*p), val(*e), val(*n)),
                    },
                })
                .collect(),
            blocks: m
                .blocks
                .iter()
                .map(|b| BlockDef {
                    phis: b.phis.clone(),
                    body: b.body.clone(),
                    term: b.term.map(|t| match t {
                        Term::Br(x) => TermDef::Br(x),
                        Term::CondBr(c, x, y) => TermDef::CondBr(val(c), x, y),
                        Term::Ret => TermDef::Ret,
                    }),
                })
                .collect(),
            preserve_fp_contraction: m.preserve_fp_contraction,
            is_compute: m.is_compute,
        }
    }

    /// Which DXIL value the lowering gave each machine SSA value (`ir::Value` index,
    /// value, whether it is a lane bit rather than an i32), as the lowering left the
    /// module: valid in `before_clean_up` (the clean-up renumbers). Taken once.
    pub fn reference_values(&self) -> Vec<(u32, Val, bool)> {
        VALUES.with(|x| std::mem::take(&mut *x.borrow_mut())).into_iter().map(|(i, v, b)| (i, val(v), b)).collect()
    }

    /// The machine program's loops and the iteration limits the lowering put on them
    /// ([`RefLoop`]), and each machine block's place in the lowering's order. Taken once.
    pub fn reference_loops(&self) -> (Vec<RefLoop>, Vec<u32>) {
        LOOPS.with(|x| std::mem::take(&mut *x.borrow_mut()))
    }

    /// The machine instruction (`ir` block, index) each instruction of the lowered module
    /// was made for (`u32::MAX` for none), valid in `before_clean_up`. Taken once.
    pub fn reference_origins(&self) -> Vec<(u32, u32)> {
        let mut o = ORIGINS.with(|x| std::mem::take(&mut *x.borrow_mut()));
        o.resize(self.m.insts.len(), (u32::MAX, u32::MAX));
        o
    }

    /// The module behind the bridge (for the checker's copies, `check_bridge`).
    #[allow(dead_code)]
    pub(crate) fn module(&self) -> &Module {
        self.m
    }

    /// The type id of constant `c`.
    pub fn const_type(&self, c: u32) -> u32 {
        self.m.consts[c as usize].0.0
    }

    /// The integer value of constant `v`, when it is one.
    pub fn const_int(&self, v: Val) -> Option<i64> {
        match v {
            Val::Const(c) => match self.m.consts[c as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The bits of f32 constant `v`, when it is one.
    pub fn const_float(&self, v: Val) -> Option<u32> {
        match v {
            Val::Const(c) => match self.m.consts[c as usize].1 {
                Const::Float(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The type id of global `g` as a value (a pointer to its type in its space).
    pub fn global_ptr_type(&self, g: u32) -> u32 {
        self.m.globals[g as usize].ptr.0
    }

    /// The type id of function `f` as a value (a pointer to its function type).
    pub fn func_type(&mut self, f: u32) -> u32 {
        let ty = self.m.funcs[f as usize].ty;
        self.m.ty(TypeDef::Ptr(ty, 0)).0
    }

    /// The id of a type, declared if it is new.
    pub fn intern_type(&mut self, t: &TyDef) -> u32 {
        self.m.ty(type_def(t)).0
    }

    /// The id of a constant, made if it is new.
    pub fn intern_const(&mut self, ty: u32, c: &ConstDef) -> u32 {
        let c = match c {
            ConstDef::Int(x) => Const::Int(*x),
            ConstDef::Half(x) => Const::Half(*x),
            ConstDef::Float(x) => Const::Float(*x),
            ConstDef::Undef => Const::Undef,
            ConstDef::Aggregate(x) => Const::Aggregate(x.clone()),
        };
        match self.m.constant(Ty(ty), c) {
            V::Const(i) => i,
            _ => unreachable!(),
        }
    }

    /// The id of a function declaration, made if it is new.
    pub fn intern_func(&mut self, name: &str, ty: u32, attr: Option<u8>) -> u32 {
        match self.m.function(name, Ty(ty), attr.map(attr_of), false) {
            V::Func(i) => i,
            _ => unreachable!(),
        }
    }

    /// Puts new code in place of `main`'s: every instruction and block. The
    /// types, constants, functions and globals it names must exist.
    pub fn replace_code(&mut self, insts: Vec<InstDef>, blocks: Vec<BlockDef>) {
        self.m.insts = insts
            .into_iter()
            .map(|i| Inst {
                ty: Ty(i.ty),
                op: match i.op {
                    OpDef::Bin(b, x, y) => Op::Bin(bin_of(b), v(x), v(y)),
                    OpDef::Cast(c, x) => Op::Cast(cast_of(c), v(x)),
                    OpDef::Cmp(p, x, y) => Op::Cmp(p, v(x), v(y)),
                    OpDef::Select(c, x, y) => Op::Select(v(c), v(x), v(y)),
                    OpDef::Extract(x, k) => Op::Extract(v(x), k),
                    OpDef::Call(f, a) => Op::Call(f, a.into_iter().map(v).collect()),
                    OpDef::Phi(a) => Op::Phi(a.into_iter().map(|(x, b)| (v(x), b)).collect()),
                    OpDef::Gep(t, p, a) => Op::Gep(Ty(t), v(p), a.into_iter().map(v).collect()),
                    OpDef::Load(p) => Op::Load(v(p)),
                    OpDef::Store(p, x) => Op::Store(v(p), v(x)),
                    OpDef::AtomicRmw(r, p, x) => Op::AtomicRmw(rmw_of(r), v(p), v(x)),
                    OpDef::CmpXchg(p, e, n) => Op::CmpXchg(v(p), v(e), v(n)),
                },
            })
            .collect();
        self.m.blocks = blocks
            .into_iter()
            .map(|b| Block {
                phis: b.phis,
                body: b.body,
                term: b.term.map(|t| match t {
                    TermDef::Br(x) => Term::Br(x),
                    TermDef::CondBr(c, x, y) => Term::CondBr(v(c), x, y),
                    TermDef::Ret => Term::Ret,
                }),
            })
            .collect();
    }

    /// The structural verifier's faults (`compiler::verify`).
    pub fn verify(&self) -> Result<(), Vec<String>> {
        super::compiler::verify::verify_module(self.m)
    }

    /// The most values and the most 32-bit registers live at once in `main`.
    pub fn peak_live(&self) -> (u32, u32) {
        let cfg = Cfg::compute(self.m);
        let dom = DomTree::compute(self.m);
        let l = Liveness::compute(self.m, &cfg, &dom);
        (l.max_values, l.max_dwords)
    }

    /// Instructions of the blocks the entry reaches (phis included).
    pub fn reached_insts(&self) -> usize {
        let cfg = Cfg::compute(self.m);
        (0..self.m.blocks.len())
            .filter(|&b| cfg.reached[b])
            .map(|b| self.m.blocks[b].phis.len() + self.m.blocks[b].body.len() + 1)
            .sum()
    }

    /// One thread of `main` on the CPU interpreter (`interp`), memory and
    /// inputs made from `seed` cut to the bits of `narrow`.
    pub fn record(&self, seed: u64, limit: usize, narrow: u64) -> RunRecord {
        let r = super::interp::run_narrow(self.m, seed, limit, narrow);
        RunRecord {
            effects: r.effects,
            finished: r.finished,
            lanes: r.lanes.into_iter().map(|(_, a)| a).collect(),
            zero_divisions: r.zero_divisions.len(),
            steps: r.steps,
        }
    }
}

/// What runs on each translated program while installed.
pub trait Hook {
    /// On the module as the lowering made it, before the clean-up.
    fn before_clean_up(&mut self, bridge: &mut Bridge<'_>);
    /// On the module the clean-up made.
    fn after_clean_up(&mut self, bridge: &mut Bridge<'_>);
}

thread_local! {
    static HOOK: RefCell<Option<Box<dyn Hook>>> = const { RefCell::new(None) };
    static VALUES: RefCell<Vec<(u32, V, bool)>> = const { RefCell::new(Vec::new()) };
    static ORIGIN: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((u32::MAX, u32::MAX)) };
    static ORIGINS: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) };
    static LOOPS: RefCell<(Vec<RefLoop>, Vec<u32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// A loop of the machine program as the lowering treated it: its header (`ir` block), the
/// header's place in the lowering's block order, and the iteration limit it put on the
/// loop (`None`: a loop that counts to a literal, left to end by its own count).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefLoop {
    pub header: u32,
    pub rpo: u32,
    pub limit: Option<u32>,
    /// Whether a lane stopped by the limit discards (a pixel program).
    pub discards: bool,
}

/// Records the lowering's loops (see [`RefLoop`]) and every machine block's place in its
/// block order (`u32::MAX`: not lowered), for the hook.
pub(crate) fn set_loops(l: Vec<RefLoop>, order: Vec<u32>) {
    if installed() {
        LOOPS.with(|x| *x.borrow_mut() = (l, order));
    }
}

/// The machine instruction (`ir` block, index) the lowering is on; `u32::MAX` between.
pub(crate) fn set_origin(block: u32, inst: u32) {
    if installed() {
        ORIGIN.with(|o| o.set((block, inst)));
    }
}

/// Records the current origin for instruction `i` of the module being made.
pub(crate) fn note_origin(i: u32) {
    let (b, k) = ORIGIN.with(|o| o.get());
    if b == u32::MAX && i != 0 {
        return;
    }
    ORIGINS.with(|o| {
        let mut o = o.borrow_mut();
        if i == 0 {
            o.clear();
        }
        if o.len() <= i as usize {
            o.resize(i as usize + 1, (u32::MAX, u32::MAX));
        }
        o[i as usize] = (b, k);
    });
}

/// Whether a hook is installed on this thread.
pub(crate) fn installed() -> bool {
    HOOK.with(|h| h.borrow().is_some())
}

/// The lowering's map from machine SSA values to DXIL values, for the hook.
pub(crate) fn set_values(v: Vec<(u32, V, bool)>) {
    VALUES.with(|x| *x.borrow_mut() = v);
}

/// Runs `f` with `hook` installed on this thread; gives the hook back.
pub fn with_hook<R>(hook: Box<dyn Hook>, f: impl FnOnce() -> R) -> (R, Box<dyn Hook>) {
    HOOK.with(|h| *h.borrow_mut() = Some(hook));
    let r = f();
    let hook = HOOK.with(|h| h.borrow_mut().take()).expect("hook still installed");
    (r, hook)
}

/// Runs the installed hook's `before_clean_up`; whether a hook is installed (its code
/// may have replaced the lowering's, so the declared features follow the code).
pub(crate) fn before(m: &mut Module) -> bool {
    HOOK.with(|h| {
        if let Some(hook) = h.borrow_mut().as_mut() {
            hook.before_clean_up(&mut Bridge { m });
            true
        } else {
            false
        }
    })
}

/// [`before`] for `after_clean_up`.
pub(crate) fn after(m: &mut Module) -> bool {
    HOOK.with(|h| {
        if let Some(hook) = h.borrow_mut().as_mut() {
            hook.after_clean_up(&mut Bridge { m });
            true
        } else {
            false
        }
    })
}

/// A pass over the cleaned-up module behind a bridge: whether it changed
/// the module. It leaves the module whole either way.
pub type Pass = fn(&mut Bridge<'_>) -> bool;

static PRESSURE: std::sync::OnceLock<Pass> = std::sync::OnceLock::new();

/// Registers the pass larp-midir's `install` names (kept for its API; nothing in the
/// translation runs it on this branch).
pub fn register_pressure(pass: Pass) {
    let _ = PRESSURE.set(pass);
}
