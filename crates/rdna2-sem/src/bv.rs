// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-vectors, written once and read two ways.
//!
//! Every instruction's meaning is an ordinary Rust function generic over [`Bv`]. Run on
//! [`C`] it computes concrete bits (fast enough for exhaustive tests of 32-bit inputs);
//! run on [`S`] it builds a hash-consed term that [`crate::smt`] prints as SMT-LIB2
//! (QF_BV, plus `declare-fun`s for the uninterpreted operations). There is no second
//! copy of any semantics to drift.
//!
//! Widths are checked at run time on both readings: an operation on operands of
//! different widths panics, as the solver would refuse it.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

/// Operations of two operands of one width whose result has that width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Lshr,
    Ashr,
    Udiv,
    Urem,
}

/// Comparisons: a 1-bit result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cmp {
    Eq,
    Ult,
    Ule,
    Slt,
    Sle,
}

/// A bit-vector value of one of the readings.
///
/// Booleans are 1-bit vectors. Shift amounts are taken modulo nothing: as in SMT-LIB,
/// a shift by the width or more gives 0 (or all sign bits); callers mask the amount
/// the way the hardware does.
pub trait Bv: Clone + fmt::Debug {
    fn lit(w: u32, x: u128) -> Self;
    fn width(&self) -> u32;
    /// The concrete value, when this reading has one.
    fn konst(&self) -> Option<u128>;
    fn bin(&self, op: Bin, b: &Self) -> Self;
    fn cmp(&self, op: Cmp, b: &Self) -> Self;
    fn not(&self) -> Self;
    /// `c` 1 bit: `c ? a : b`.
    fn ite(c: &Self, a: &Self, b: &Self) -> Self;
    fn extract(&self, hi: u32, lo: u32) -> Self;
    /// `self` above `lo`.
    fn concat(&self, lo: &Self) -> Self;
    /// An operation the semantics leaves uninterpreted (an approximation the
    /// hardware does not document bit for bit, a memory read...): the same name
    /// on equal arguments gives equal results, and nothing more is known. The
    /// concrete reading asks [`set_uf_model`] for a value.
    fn uf(name: &'static str, args: &[Self], w: u32) -> Self;

    // Derived helpers.
    fn t() -> Self {
        Self::lit(1, 1)
    }
    fn f() -> Self {
        Self::lit(1, 0)
    }
    fn zero(w: u32) -> Self {
        Self::lit(w, 0)
    }
    fn ones(w: u32) -> Self {
        Self::lit(w, mask(w))
    }
    fn k(&self, x: u128) -> Self {
        Self::lit(self.width(), x & mask(self.width()))
    }
    fn add(&self, b: &Self) -> Self {
        self.bin(Bin::Add, b)
    }
    fn sub(&self, b: &Self) -> Self {
        self.bin(Bin::Sub, b)
    }
    fn mul(&self, b: &Self) -> Self {
        self.bin(Bin::Mul, b)
    }
    fn and(&self, b: &Self) -> Self {
        self.bin(Bin::And, b)
    }
    fn or(&self, b: &Self) -> Self {
        self.bin(Bin::Or, b)
    }
    fn xor(&self, b: &Self) -> Self {
        self.bin(Bin::Xor, b)
    }
    fn shl(&self, b: &Self) -> Self {
        self.bin(Bin::Shl, b)
    }
    fn lshr(&self, b: &Self) -> Self {
        self.bin(Bin::Lshr, b)
    }
    fn ashr(&self, b: &Self) -> Self {
        self.bin(Bin::Ashr, b)
    }
    fn udiv(&self, b: &Self) -> Self {
        self.bin(Bin::Udiv, b)
    }
    fn urem(&self, b: &Self) -> Self {
        self.bin(Bin::Urem, b)
    }
    fn shli(&self, n: u32) -> Self {
        self.shl(&self.k(n as u128))
    }
    fn lshri(&self, n: u32) -> Self {
        self.lshr(&self.k(n as u128))
    }
    fn ashri(&self, n: u32) -> Self {
        self.ashr(&self.k(n as u128))
    }
    fn addi(&self, n: u128) -> Self {
        self.add(&self.k(n))
    }
    fn subi(&self, n: u128) -> Self {
        self.sub(&self.k(n))
    }
    fn andi(&self, n: u128) -> Self {
        self.and(&self.k(n))
    }
    fn ori(&self, n: u128) -> Self {
        self.or(&self.k(n))
    }
    fn neg(&self) -> Self {
        self.zero_like().sub(self)
    }
    fn zero_like(&self) -> Self {
        Self::zero(self.width())
    }
    fn eq(&self, b: &Self) -> Self {
        self.cmp(Cmp::Eq, b)
    }
    fn ne(&self, b: &Self) -> Self {
        self.eq(b).not()
    }
    fn eqi(&self, n: u128) -> Self {
        self.eq(&self.k(n))
    }
    fn ult(&self, b: &Self) -> Self {
        self.cmp(Cmp::Ult, b)
    }
    fn ule(&self, b: &Self) -> Self {
        self.cmp(Cmp::Ule, b)
    }
    fn ugt(&self, b: &Self) -> Self {
        b.ult(self)
    }
    fn uge(&self, b: &Self) -> Self {
        b.ule(self)
    }
    fn slt(&self, b: &Self) -> Self {
        self.cmp(Cmp::Slt, b)
    }
    fn sle(&self, b: &Self) -> Self {
        self.cmp(Cmp::Sle, b)
    }
    fn sgt(&self, b: &Self) -> Self {
        b.slt(self)
    }
    fn sge(&self, b: &Self) -> Self {
        b.sle(self)
    }
    fn is_zero(&self) -> Self {
        self.eq(&self.zero_like())
    }
    fn bit(&self, i: u32) -> Self {
        self.extract(i, i)
    }
    fn msb(&self) -> Self {
        self.bit(self.width() - 1)
    }
    fn zext(&self, w: u32) -> Self {
        let n = self.width();
        assert!(w >= n);
        if w == n {
            self.clone()
        } else {
            Self::zero(w - n).concat(self)
        }
    }
    fn sext(&self, w: u32) -> Self {
        let n = self.width();
        assert!(w >= n);
        if w == n {
            return self.clone();
        }
        let top = Self::ite(&self.msb(), &Self::ones(w - n), &Self::zero(w - n));
        top.concat(self)
    }
    /// Low `w` bits.
    fn trunc(&self, w: u32) -> Self {
        assert!(w <= self.width());
        if w == self.width() {
            self.clone()
        } else {
            self.extract(w - 1, 0)
        }
    }
    fn band(&self, b: &Self) -> Self {
        self.and(b)
    }
    fn bor(&self, b: &Self) -> Self {
        self.or(b)
    }
    fn select(&self, a: &Self, b: &Self) -> Self {
        Self::ite(self, a, b)
    }
    fn umin(&self, b: &Self) -> Self {
        Self::ite(&self.ult(b), self, b)
    }
    fn umax(&self, b: &Self) -> Self {
        Self::ite(&self.ult(b), b, self)
    }
    fn smin(&self, b: &Self) -> Self {
        Self::ite(&self.slt(b), self, b)
    }
    fn smax(&self, b: &Self) -> Self {
        Self::ite(&self.slt(b), b, self)
    }
    /// Count of leading zeros, as a value of the same width (width when zero).
    fn clz(&self) -> Self {
        let w = self.width();
        let mut r = self.k(w as u128);
        for i in 0..w {
            // the highest set bit wins: scan from low to high so the last write is the top
            r = Self::ite(&self.bit(i), &self.k((w - 1 - i) as u128), &r);
        }
        r
    }
    /// Count of trailing zeros (width when zero).
    fn ctz(&self) -> Self {
        let w = self.width();
        let mut r = self.k(w as u128);
        for i in (0..w).rev() {
            r = Self::ite(&self.bit(i), &self.k(i as u128), &r);
        }
        r
    }
    fn popcount(&self) -> Self {
        let w = self.width();
        let mut r = self.zero_like();
        for i in 0..w {
            r = r.add(&self.bit(i).zext(w));
        }
        r
    }
    fn bitrev(&self) -> Self {
        let w = self.width();
        let mut r = self.bit(0);
        for i in 1..w {
            r = r.concat(&self.bit(i));
        }
        r
    }
    /// Zero-extends or truncates to `w` bits.
    fn resize(&self, w: u32) -> Self {
        if w >= self.width() {
            self.zext(w)
        } else {
            self.trunc(w)
        }
    }
    /// Logical or of all bits (1 bit).
    fn any(&self) -> Self {
        self.is_zero().not()
    }
}

pub const fn mask(w: u32) -> u128 {
    if w >= 128 {
        u128::MAX
    } else {
        (1u128 << w) - 1
    }
}

/// Converts a 1-bit vector to bool where concrete.
pub fn truth<B: Bv>(b: &B) -> Option<bool> {
    b.konst().map(|x| x != 0)
}

// ---------------------------------------------------------------------------
// Concrete reading.

/// A concrete bit-vector of up to 128 bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct C {
    pub w: u32,
    pub v: u128,
}

impl fmt::Debug for C {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:#x}:{}", self.v, self.w)
    }
}

impl C {
    pub fn new(w: u32, v: u128) -> C {
        assert!((1..=128).contains(&w), "width {w}");
        C { w, v: v & mask(w) }
    }
    pub fn u32(x: u32) -> C {
        C::new(32, x as u128)
    }
    pub fn u64(x: u64) -> C {
        C::new(64, x as u128)
    }
    pub fn s(&self) -> i128 {
        if self.w < 128 && (self.v >> (self.w - 1)) & 1 != 0 {
            (self.v | !mask(self.w)) as i128
        } else {
            self.v as i128
        }
    }
}

/// The concrete model of an uninterpreted operation: name, argument bits, result width.
pub type UfModel = fn(&str, &[C], u32) -> C;

thread_local! {
    static UF_MODEL: RefCell<Option<UfModel>> = const { RefCell::new(None) };
}

/// Sets the concrete reading's model of uninterpreted operations on this thread
/// (`None`: [`crate::uf::reference`]).
pub fn set_uf_model(m: Option<UfModel>) {
    UF_MODEL.with(|u| *u.borrow_mut() = m);
}

impl Bv for C {
    fn lit(w: u32, x: u128) -> Self {
        C::new(w, x)
    }
    fn width(&self) -> u32 {
        self.w
    }
    fn konst(&self) -> Option<u128> {
        Some(self.v)
    }
    fn bin(&self, op: Bin, b: &Self) -> Self {
        assert_eq!(self.w, b.w, "{op:?} on widths {} and {}", self.w, b.w);
        let (a, bb, w) = (self.v, b.v, self.w);
        let v = match op {
            Bin::Add => a.wrapping_add(bb),
            Bin::Sub => a.wrapping_sub(bb),
            Bin::Mul => a.wrapping_mul(bb),
            Bin::And => a & bb,
            Bin::Or => a | bb,
            Bin::Xor => a ^ bb,
            Bin::Shl => {
                if bb >= w as u128 {
                    0
                } else {
                    a << bb
                }
            }
            Bin::Lshr => {
                if bb >= w as u128 {
                    0
                } else {
                    a >> bb
                }
            }
            Bin::Ashr => {
                let s = self.s();
                let n = if bb >= w as u128 { w - 1 } else { bb as u32 };
                (s >> n.min(127)) as u128
            }
            // SMT-LIB: x udiv 0 = all ones, x urem 0 = x.
            Bin::Udiv => {
                if bb == 0 {
                    mask(w)
                } else {
                    a / bb
                }
            }
            Bin::Urem => {
                if bb == 0 {
                    a
                } else {
                    a % bb
                }
            }
        };
        C::new(w, v)
    }
    fn cmp(&self, op: Cmp, b: &Self) -> Self {
        assert_eq!(self.w, b.w, "{op:?} on widths {} and {}", self.w, b.w);
        let r = match op {
            Cmp::Eq => self.v == b.v,
            Cmp::Ult => self.v < b.v,
            Cmp::Ule => self.v <= b.v,
            Cmp::Slt => self.s() < b.s(),
            Cmp::Sle => self.s() <= b.s(),
        };
        C::new(1, r as u128)
    }
    fn not(&self) -> Self {
        C::new(self.w, !self.v)
    }
    fn ite(c: &Self, a: &Self, b: &Self) -> Self {
        assert_eq!(c.w, 1);
        assert_eq!(a.w, b.w, "ite on widths {} and {}", a.w, b.w);
        if c.v != 0 { *a } else { *b }
    }
    fn extract(&self, hi: u32, lo: u32) -> Self {
        assert!(hi >= lo && hi < self.w, "extract {hi}:{lo} of {}", self.w);
        C::new(hi - lo + 1, self.v >> lo)
    }
    fn concat(&self, lo: &Self) -> Self {
        assert!(self.w + lo.w <= 128, "concat to {}", self.w + lo.w);
        C::new(self.w + lo.w, (self.v << lo.w) | lo.v)
    }
    fn uf(name: &'static str, args: &[Self], w: u32) -> Self {
        let m = UF_MODEL.with(|u| *u.borrow());
        let r = match m {
            Some(f) => f(name, args, w),
            None => crate::uf::reference(name, args, w),
        };
        assert_eq!(r.w, w, "uf {name} model gave width {}", r.w);
        r
    }
}

// ---------------------------------------------------------------------------
// Symbolic reading.

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Node {
    Var(String),
    Lit(u128),
    Bin(Bin, S, S),
    Cmp(Cmp, S, S),
    Not(S),
    Ite(S, S, S),
    Extract(u32, u32, S),
    Concat(S, S),
    Uf(&'static str, Vec<S>),
}

/// A hash-consed term. Equal terms share one allocation, so [`crate::smt`] can name
/// shared subterms once.
#[derive(Clone)]
pub struct S(pub Rc<Term>);

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Term {
    pub w: u32,
    pub node: Node,
}

impl PartialEq for S {
    fn eq(&self, o: &S) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
}
impl Eq for S {}
impl std::hash::Hash for S {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (Rc::as_ptr(&self.0) as usize).hash(h)
    }
}
impl fmt::Debug for S {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match &self.0.node {
            Node::Var(n) => write!(f, "{n}:{}", self.0.w),
            Node::Lit(x) => write!(f, "{x:#x}:{}", self.0.w),
            n => write!(f, "<{:?}..:{}>", std::mem::discriminant(n), self.0.w),
        }
    }
}

thread_local! {
    static CONS: RefCell<HashMap<(u32, Node), S>> = RefCell::new(HashMap::new());
}

/// Drops this thread's hash-consing table (terms already built stay valid).
pub fn reset_terms() {
    CONS.with(|c| c.borrow_mut().clear());
}

impl S {
    fn mk(w: u32, node: Node) -> S {
        CONS.with(|c| {
            let key = (w, node);
            if let Some(s) = c.borrow().get(&key) {
                return s.clone();
            }
            let s = S(Rc::new(Term {
                w: key.0,
                node: key.1.clone(),
            }));
            c.borrow_mut().insert(key, s.clone());
            s
        })
    }
    /// A free variable (an instruction operand, a register...).
    pub fn var(name: &str, w: u32) -> S {
        S::mk(w, Node::Var(name.to_string()))
    }
    pub fn node(&self) -> &Node {
        &self.0.node
    }
}

impl Bv for S {
    fn lit(w: u32, x: u128) -> Self {
        assert!((1..=128).contains(&w));
        S::mk(w, Node::Lit(x & mask(w)))
    }
    fn width(&self) -> u32 {
        self.0.w
    }
    fn konst(&self) -> Option<u128> {
        match self.0.node {
            Node::Lit(x) => Some(x),
            _ => None,
        }
    }
    fn bin(&self, op: Bin, b: &Self) -> Self {
        assert_eq!(
            self.width(),
            b.width(),
            "{op:?} on widths {} and {}",
            self.width(),
            b.width()
        );
        if let (Some(_), Some(_)) = (self.konst(), b.konst()) {
            let r = C::new(self.width(), self.konst().unwrap())
                .bin(op, &C::new(b.width(), b.konst().unwrap()));
            return S::lit(r.w, r.v);
        }
        // Light algebra that keeps printed terms small; every rule is exact.
        let w = self.width();
        match (op, self.konst(), b.konst()) {
            (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return b.clone(),
            (
                Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::Lshr | Bin::Ashr,
                _,
                Some(0),
            ) => {
                return self.clone();
            }
            (Bin::And, Some(0), _) | (Bin::And, _, Some(0)) => return S::zero(w),
            (Bin::And, Some(x), _) if x == mask(w) => return b.clone(),
            (Bin::And, _, Some(x)) if x == mask(w) => return self.clone(),
            _ => {}
        }
        S::mk(w, Node::Bin(op, self.clone(), b.clone()))
    }
    fn cmp(&self, op: Cmp, b: &Self) -> Self {
        assert_eq!(
            self.width(),
            b.width(),
            "{op:?} on widths {} and {}",
            self.width(),
            b.width()
        );
        if let (Some(x), Some(y)) = (self.konst(), b.konst()) {
            let r = C::new(self.width(), x).cmp(op, &C::new(b.width(), y));
            return S::lit(1, r.v);
        }
        if op == Cmp::Eq && self == b {
            return S::t();
        }
        S::mk(1, Node::Cmp(op, self.clone(), b.clone()))
    }
    fn not(&self) -> Self {
        if let Some(x) = self.konst() {
            return S::lit(self.width(), !x);
        }
        if let Node::Not(a) = self.node() {
            return a.clone();
        }
        S::mk(self.width(), Node::Not(self.clone()))
    }
    fn ite(c: &Self, a: &Self, b: &Self) -> Self {
        assert_eq!(c.width(), 1);
        assert_eq!(
            a.width(),
            b.width(),
            "ite on widths {} and {}",
            a.width(),
            b.width()
        );
        if let Some(x) = c.konst() {
            return if x != 0 { a.clone() } else { b.clone() };
        }
        if a == b {
            return a.clone();
        }
        if a.width() == 1 {
            if a.konst() == Some(1) && b.konst() == Some(0) {
                return c.clone();
            }
            if a.konst() == Some(0) && b.konst() == Some(1) {
                return c.not();
            }
        }
        S::mk(a.width(), Node::Ite(c.clone(), a.clone(), b.clone()))
    }
    fn extract(&self, hi: u32, lo: u32) -> Self {
        assert!(
            hi >= lo && hi < self.width(),
            "extract {hi}:{lo} of {}",
            self.width()
        );
        if lo == 0 && hi + 1 == self.width() {
            return self.clone();
        }
        if let Some(x) = self.konst() {
            return S::lit(hi - lo + 1, x >> lo);
        }
        match self.node() {
            Node::Extract(_, l2, a) => return a.extract(hi + l2, lo + l2),
            Node::Concat(h, l) => {
                let lw = l.width();
                if hi < lw {
                    return l.extract(hi, lo);
                }
                if lo >= lw {
                    return h.extract(hi - lw, lo - lw);
                }
            }
            _ => {}
        }
        S::mk(hi - lo + 1, Node::Extract(hi, lo, self.clone()))
    }
    fn concat(&self, lo: &Self) -> Self {
        let w = self.width() + lo.width();
        assert!(w <= 128);
        if let (Some(x), Some(y)) = (self.konst(), lo.konst()) {
            return S::lit(w, (x << lo.width()) | y);
        }
        S::mk(w, Node::Concat(self.clone(), lo.clone()))
    }
    fn uf(name: &'static str, args: &[Self], w: u32) -> Self {
        S::mk(w, Node::Uf(name, args.to_vec()))
    }
}
