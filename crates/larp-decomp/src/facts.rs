//! The fact engine (T2): sound per-value facts over an [`ExprDag`], computed by abstract
//! interpretation to a post-fixpoint (widening at phis), and emitted as a certificate that
//! an independent checker re-validates in one linear pass ([`check`]).
//!
//! Domains:
//! - f32 ([`FFact`]): NaN possible, numeric hull `[lo, hi]` (±Inf as endpoints, both zeros
//!   as 0.0), and whether exact −0 / +0 are possible. Denormals are values inside the hull
//!   with magnitude below `f32::MIN_POSITIVE`: whether one is possible is read from the
//!   hull, so the facts hold whether the target flushes them or not ([`crate::dag::Denorm`]).
//! - i32 ([`IFact`]): known-zero / known-one bits and an unsigned range.
//! - i1 ([`BFact`]): known value.
//!
//! Every transfer function over-approximates the reference semantics (lower.rs's DXIL for
//! the op, IEEE-754 binary32 with round-to-nearest-even; approximate ops `rcp`, `rsq`,
//! `exp2`, `log2`, `sin`, `cos` are bounded with a relative slack, never assumed exact).
//! Facts never come from per-title tables: only from the graph itself (constants,
//! conversions, modifiers, the ops' own ranges).
//!
//! Certificate = the whole table. It is *inductive*: for every node,
//! `transfer(node, table[args]) ⊑ table[node]` (for a phi: every arg ⊑ it), and every input
//! is ⊤. Any table with that property over-approximates every execution, by induction on
//! the execution trace. [`check`] verifies exactly that and nothing else.

use crate::dag::{ExprDag, NodeId, NodeOp};
use crate::ir::{Cc, Op, Scalar};

const MINP: f64 = f32::MIN_POSITIVE as f64;
const FMAX: f64 = f32::MAX as f64;

/// Facts about an f32 value. Bottom (no value yet): `!nan && lo > hi && !nzero && !pzero`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FFact {
    pub nan: bool,
    pub lo: f64,
    pub hi: f64,
    pub nzero: bool,
    pub pzero: bool,
    /// Every nonzero, non-NaN value has magnitude at least this (0: no bound; +Inf: no
    /// nonzero value). Lets integer-valued and constant-derived values rule out denormals.
    pub mag: f64,
}

impl FFact {
    pub const TOP: FFact = FFact { nan: true, lo: f64::NEG_INFINITY, hi: f64::INFINITY, nzero: true, pzero: true, mag: 0.0 };
    pub const BOTTOM: FFact = FFact { nan: false, lo: f64::INFINITY, hi: f64::NEG_INFINITY, nzero: false, pzero: false, mag: f64::INFINITY };

    pub fn konst(bits: u32) -> FFact {
        let f = f32::from_bits(bits);
        if f.is_nan() {
            return FFact { nan: true, ..FFact::BOTTOM };
        }
        let v = f64::from(f);
        FFact { nan: false, lo: v, hi: v, nzero: bits == 0x8000_0000, pzero: bits == 0, mag: if v == 0.0 { f64::INFINITY } else { v.abs() } }
    }

    pub fn range(lo: f64, hi: f64) -> FFact {
        FFact { nan: false, lo, hi, nzero: false, pzero: lo <= 0.0 && hi >= 0.0, mag: 0.0 }
    }

    pub fn numeric(&self) -> bool {
        self.lo <= self.hi
    }

    pub fn is_bottom(&self) -> bool {
        !self.nan && !self.numeric() && !self.nzero && !self.pzero
    }

    /// ±Inf possible.
    pub fn inf(&self) -> bool {
        self.numeric() && (self.lo == f64::NEG_INFINITY || self.hi == f64::INFINITY)
    }

    /// Finite: not NaN, not ±Inf.
    pub fn finite(&self) -> bool {
        !self.nan && !self.inf()
    }

    /// A nonzero denormal possible (negative / positive).
    pub fn neg_denorm(&self) -> bool {
        self.numeric() && self.lo < 0.0 && self.hi > -MINP && self.mag < MINP
    }
    pub fn pos_denorm(&self) -> bool {
        self.numeric() && self.hi > 0.0 && self.lo < MINP && self.mag < MINP
    }

    /// The value may compare equal to 0.0 under some denorm mode (±0 or a denormal).
    pub fn zeroish(&self) -> bool {
        self.nzero || self.pzero || self.neg_denorm() || self.pos_denorm()
    }
    /// A zeroish value with the sign bit set / clear possible.
    pub fn zeroish_neg(&self) -> bool {
        self.nzero || self.neg_denorm()
    }
    pub fn zeroish_pos(&self) -> bool {
        self.pzero || self.pos_denorm()
    }

    /// A non-NaN value with the sign bit set (−0 included) possible.
    pub fn sign_neg(&self) -> bool {
        self.nzero || (self.numeric() && self.lo < 0.0)
    }
    /// A non-NaN value with the sign bit clear (+0 included) possible.
    pub fn sign_pos(&self) -> bool {
        self.pzero || (self.numeric() && self.hi > 0.0)
    }

    pub fn join(&self, o: &FFact) -> FFact {
        FFact {
            nan: self.nan || o.nan,
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
            nzero: self.nzero || o.nzero,
            pzero: self.pzero || o.pzero,
            mag: self.mag.min(o.mag),
        }
    }

    pub fn leq(&self, o: &FFact) -> bool {
        (!self.nan || o.nan)
            && (!self.nzero || o.nzero)
            && (!self.pzero || o.pzero)
            && self.mag >= o.mag
            && (!self.numeric() || (o.lo <= self.lo && self.hi <= o.hi))
    }

    fn widen(&self, new: &FFact) -> FFact {
        let j = self.join(new);
        if !self.numeric() {
            return j;
        }
        FFact {
            lo: if j.lo < self.lo { f64::NEG_INFINITY } else { j.lo },
            hi: if j.hi > self.hi { f64::INFINITY } else { j.hi },
            mag: if j.mag < self.mag { 0.0 } else { j.mag },
            ..j
        }
    }
}

/// Facts about an i32 value: `zeros`/`ones` are the bits known 0 / 1; `lo..=hi` an unsigned
/// range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IFact {
    pub zeros: u32,
    pub ones: u32,
    pub lo: u32,
    pub hi: u32,
    pub bottom: bool,
}

impl IFact {
    pub const TOP: IFact = IFact { zeros: 0, ones: 0, lo: 0, hi: u32::MAX, bottom: false };
    pub const BOTTOM: IFact = IFact { zeros: !0, ones: !0, lo: u32::MAX, hi: 0, bottom: true };

    pub fn konst(x: u32) -> IFact {
        IFact { zeros: !x, ones: x, lo: x, hi: x, bottom: false }
    }

    pub fn bits(zeros: u32, ones: u32) -> IFact {
        IFact { zeros, ones, lo: ones, hi: !zeros, bottom: false }.norm()
    }

    pub fn range(lo: u32, hi: u32) -> IFact {
        let lz = (lo ^ hi).leading_zeros();
        let common = if lz == 32 { !0 } else { !(u32::MAX >> lz) };
        IFact { zeros: !lo & common, ones: lo & common, lo, hi, bottom: false }.norm()
    }

    fn norm(mut self) -> IFact {
        if self.bottom {
            return self;
        }
        self.lo = self.lo.max(self.ones);
        self.hi = self.hi.min(!self.zeros);
        // leading bits common to the range are known
        if self.lo <= self.hi {
            let lz = (self.lo ^ self.hi).leading_zeros();
            let common = if lz == 32 { !0 } else { !(u32::MAX >> lz) };
            self.zeros |= !self.lo & common;
            self.ones |= self.lo & common;
        }
        self
    }

    pub fn known(&self) -> Option<u32> {
        (!self.bottom && self.zeros | self.ones == !0).then_some(self.ones)
    }

    pub fn join(&self, o: &IFact) -> IFact {
        if self.bottom {
            return *o;
        }
        if o.bottom {
            return *self;
        }
        IFact { zeros: self.zeros & o.zeros, ones: self.ones & o.ones, lo: self.lo.min(o.lo), hi: self.hi.max(o.hi), bottom: false }
    }

    pub fn leq(&self, o: &IFact) -> bool {
        self.bottom
            || (!o.bottom && o.zeros & !self.zeros == 0 && o.ones & !self.ones == 0 && o.lo <= self.lo && self.hi <= o.hi)
    }

    fn widen(&self, new: &IFact) -> IFact {
        if self.bottom {
            return *new;
        }
        let j = self.join(new);
        IFact { lo: if j.lo < self.lo { 0 } else { j.lo }, hi: if j.hi > self.hi { u32::MAX } else { j.hi }, ..j }
    }
}

/// An i1 value: `None` = either.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BFact {
    pub can_true: bool,
    pub can_false: bool,
}

impl BFact {
    pub const TOP: BFact = BFact { can_true: true, can_false: true };
    pub const BOTTOM: BFact = BFact { can_true: false, can_false: false };
    pub fn join(&self, o: &BFact) -> BFact {
        BFact { can_true: self.can_true || o.can_true, can_false: self.can_false || o.can_false }
    }
    pub fn leq(&self, o: &BFact) -> bool {
        (!self.can_true || o.can_true) && (!self.can_false || o.can_false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fact {
    F(FFact),
    I(IFact),
    B(BFact),
    /// A type the engine does not model (f16, i64, vectors): no facts.
    Top,
}

impl Fact {
    pub fn top(ty: Scalar) -> Fact {
        match ty {
            Scalar::F32 => Fact::F(FFact::TOP),
            Scalar::I32 => Fact::I(IFact::TOP),
            Scalar::I1 => Fact::B(BFact::TOP),
            _ => Fact::Top,
        }
    }
    pub fn bottom(ty: Scalar) -> Fact {
        match ty {
            Scalar::F32 => Fact::F(FFact::BOTTOM),
            Scalar::I32 => Fact::I(IFact::BOTTOM),
            Scalar::I1 => Fact::B(BFact::BOTTOM),
            _ => Fact::Top,
        }
    }
    pub fn f(&self) -> FFact {
        match self {
            Fact::F(f) => *f,
            _ => FFact::TOP,
        }
    }
    pub fn i(&self) -> IFact {
        match self {
            Fact::I(i) => *i,
            _ => IFact::TOP,
        }
    }
    pub fn b(&self) -> BFact {
        match self {
            Fact::B(b) => *b,
            _ => BFact::TOP,
        }
    }
    pub fn join(&self, o: &Fact) -> Fact {
        match (self, o) {
            (Fact::F(a), Fact::F(b)) => Fact::F(a.join(b)),
            (Fact::I(a), Fact::I(b)) => Fact::I(a.join(b)),
            (Fact::B(a), Fact::B(b)) => Fact::B(a.join(b)),
            _ => Fact::Top,
        }
    }
    pub fn leq(&self, o: &Fact) -> bool {
        match (self, o) {
            (Fact::F(a), Fact::F(b)) => a.leq(b),
            (Fact::I(a), Fact::I(b)) => a.leq(b),
            (Fact::B(a), Fact::B(b)) => a.leq(b),
            (_, Fact::Top) => true,
            _ => false,
        }
    }
    fn widen(&self, new: &Fact) -> Fact {
        match (self, new) {
            (Fact::F(a), Fact::F(b)) => Fact::F(a.widen(b)),
            (Fact::I(a), Fact::I(b)) => Fact::I(a.widen(b)),
            _ => self.join(new),
        }
    }
}

/// Facts for every node of one graph; this table is also the certificate.
#[derive(Debug, Clone, PartialEq)]
pub struct FactTable {
    pub facts: Vec<Fact>,
}

impl FactTable {
    pub fn get(&self, n: NodeId) -> &Fact {
        &self.facts[n.ix()]
    }
}

// ---- f32 helpers ----

fn next_down32(x: f32) -> f32 {
    if x.is_nan() || x == f32::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f32::from_bits(1);
    }
    let b = x.to_bits();
    f32::from_bits(if x > 0.0 { b - 1 } else { b + 1 })
}

/// A lower bound in f32 for a real value `x` approximated in f64 (one ulp of slack).
fn down(x: f64) -> f64 {
    if x.is_nan() || x <= -FMAX {
        return f64::NEG_INFINITY;
    }
    if x >= FMAX {
        return FMAX;
    }
    let mut f = x as f32;
    if f64::from(f) == x {
        return x;
    }
    if f64::from(f) > x {
        f = next_down32(f);
    }
    f64::from(next_down32(f))
}

fn up(x: f64) -> f64 {
    -down(-x)
}

/// Builds a result from a real hull: rounds outward and works out which zeros the band
/// around 0 can produce. `zpos`/`zneg`: a zero (exact or by underflow/flush) of that sign
/// can come out when the hull reaches the band.
fn shape(nan: bool, lo: f64, hi: f64, zpos: bool, zneg: bool) -> FFact {
    if !(lo <= hi) {
        return FFact { nan, ..FFact::BOTTOM };
    }
    let (mut l, mut h) = (down(lo), up(hi));
    if lo == hi && lo.is_finite() && (lo as f32) as f64 == lo {
        (l, h) = (lo, hi);
    }
    if lo == f64::INFINITY {
        l = f64::INFINITY;
    }
    if hi == f64::NEG_INFINITY {
        h = f64::NEG_INFINITY;
    }
    let band = l < 2.0 * MINP && h > -2.0 * MINP;
    if band {
        l = l.min(0.0);
        h = h.max(0.0);
    }
    FFact { nan, lo: l, hi: h, nzero: band && zneg, pzero: band && zpos, mag: 0.0 }
}

/// Relative slack for approximate ops (`rcp`, `rsq`, `exp2`, `log2`, `sin`, `cos`):
/// 2^-10, far above any GPU's documented error.
const APPROX: f64 = 1.0 / 1024.0;

fn approx(nan: bool, lo: f64, hi: f64, zpos: bool, zneg: bool) -> FFact {
    let lo = if lo > 0.0 { lo * (1.0 - APPROX) } else { lo * (1.0 + APPROX) };
    let hi = if hi > 0.0 { hi * (1.0 + APPROX) } else { hi * (1.0 - APPROX) };
    shape(nan, lo, hi, zpos, zneg)
}

fn emul(x: f64, y: f64) -> f64 {
    if x == 0.0 || y == 0.0 { 0.0 } else { x * y }
}

/// The value as an op may see it on a flushing target: a denormal may read as a zero of its
/// sign. Applied to the inputs and results of every arithmetic transfer, so the facts hold
/// whether or not the target flushes.
pub fn flush(mut a: FFact) -> FFact {
    if a.neg_denorm() {
        a.nzero = true;
        a.hi = a.hi.max(0.0);
    }
    if a.pos_denorm() {
        a.pzero = true;
        a.lo = a.lo.min(0.0);
    }
    a
}

pub fn fneg(a: FFact) -> FFact {
    FFact { nan: a.nan, lo: -a.hi, hi: -a.lo, nzero: a.pzero, pzero: a.nzero, mag: a.mag }
}

pub fn fabs(a: FFact) -> FFact {
    if !a.numeric() {
        return FFact { nan: a.nan, ..FFact::BOTTOM };
    }
    let (lo, hi) = if a.lo >= 0.0 {
        (a.lo, a.hi)
    } else if a.hi <= 0.0 {
        (-a.hi, -a.lo)
    } else {
        (0.0, a.hi.max(-a.lo))
    };
    FFact { nan: a.nan, lo, hi, nzero: false, pzero: a.pzero || a.nzero, mag: a.mag }
}

pub fn fmul(a: FFact, b: FFact) -> FFact {
    let nan = a.nan || b.nan || (a.zeroish() && b.inf()) || (a.inf() && b.zeroish());
    if !a.numeric() || !b.numeric() {
        return FFact { nan, ..FFact::BOTTOM };
    }
    let p = [emul(a.lo, b.lo), emul(a.lo, b.hi), emul(a.hi, b.lo), emul(a.hi, b.hi)];
    let lo = p.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    // (0 × ∞ would be NaN: a factor with no bound gives none)
    let mag = if a.mag == 0.0 || b.mag == 0.0 { 0.0 } else { a.mag * b.mag };
    // a zero result: a zero operand, or underflow (or a flush) below the smallest normal
    let zero = a.nzero || a.pzero || b.nzero || b.pzero || mag < 2.0 * MINP;
    let zpos = zero && ((a.sign_pos() && b.sign_pos()) || (a.sign_neg() && b.sign_neg()));
    let zneg = zero && ((a.sign_pos() && b.sign_neg()) || (a.sign_neg() && b.sign_pos()));
    let r = shape(nan, lo, hi, zpos, zneg);
    FFact { mag: if mag.is_finite() { (mag * (1.0 - 1.0 / 4_194_304.0) - f64::from(f32::from_bits(1))).max(0.0) } else { mag }, ..r }
}

pub fn fadd(a: FFact, b: FFact) -> FFact {
    let nan = a.nan
        || b.nan
        || (a.numeric() && b.numeric() && ((a.hi == f64::INFINITY && b.lo == f64::NEG_INFINITY) || (a.lo == f64::NEG_INFINITY && b.hi == f64::INFINITY)));
    if !a.numeric() || !b.numeric() {
        return FFact { nan, ..FFact::BOTTOM };
    }
    let lo = a.lo + b.lo;
    let hi = a.hi + b.hi;
    let lo = if lo.is_nan() { f64::NEG_INFINITY } else { lo };
    let hi = if hi.is_nan() { f64::INFINITY } else { hi };
    // Same-sign operands: no cancellation, the sum's magnitude is at least each one's.
    let same = (!a.sign_neg() && !b.sign_neg()) || (!a.sign_pos() && !b.sign_pos());
    let mag = if same { a.mag.min(b.mag) } else { 0.0 };
    if same && mag >= MINP {
        let r = shape(nan, lo, hi, (a.nzero || a.pzero) && (b.nzero || b.pzero), a.nzero && b.nzero);
        return FFact { mag, ..r };
    }
    // −0 only from (−0) + (−0) exactly, or a negative tiny sum flushed to −0.
    let zneg = (a.sign_neg() && b.sign_neg()) || lo < 0.0;
    shape(nan, lo, hi, true, zneg)
}

/// lower.rs `max_min`: DXIL FMax/FMin (a NaN operand gives the other), with the both-zero
/// fixup. The result is always one of the operands' values.
pub fn fmaxmin(max: bool, a: FFact, b: FFact) -> FFact {
    let nan = a.nan && b.nan;
    let mut r = FFact { nan, ..FFact::BOTTOM };
    if a.numeric() && b.numeric() {
        let (lo, hi) = if max { (a.lo.max(b.lo), a.hi.max(b.hi)) } else { (a.lo.min(b.lo), a.hi.min(b.hi)) };
        r = r.join(&FFact { nan: false, lo, hi, nzero: false, pzero: false, mag: 0.0 });
    }
    if a.nan {
        r = r.join(&FFact { nan: false, ..b });
    }
    if b.nan {
        r = r.join(&FFact { nan: false, ..a });
    }
    let has0 = r.numeric() && r.lo <= 0.0 && r.hi >= 0.0;
    r.nzero = has0 && (a.nzero || b.nzero);
    r.pzero = has0 && (a.pzero || b.pzero);
    r.mag = a.mag.min(b.mag);
    r
}

/// DXIL saturate: NaN → +0; [0, 1]; −0 may stay −0.
pub fn fclamp(a: FFact) -> FFact {
    let mut r = FFact { nan: false, ..FFact::BOTTOM };
    if a.numeric() {
        r = FFact { nan: false, lo: a.lo.clamp(0.0, 1.0), hi: a.hi.clamp(0.0, 1.0), nzero: a.nzero, pzero: a.pzero || a.lo < 0.0, mag: 0.0 };
        if r.lo == 0.0 && (a.lo < MINP) {
            r.pzero = true;
        }
    }
    if a.nan {
        r = r.join(&FFact::konst(0));
    }
    r.mag = a.mag.min(1.0);
    r
}

pub fn fmed3(a: FFact, b: FFact, c: FFact) -> FFact {
    a.join(&b).join(&c)
}

pub fn ffloor_like(a: FFact) -> FFact {
    if !a.numeric() {
        return FFact { nan: a.nan, ..FFact::BOTTOM };
    }
    let lo = a.lo.floor();
    let hi = a.hi.ceil();
    let has0 = lo <= 0.0 && hi >= 0.0;
    FFact { nan: a.nan, lo, hi, nzero: has0 && a.sign_neg(), pzero: has0 && (a.sign_pos() || a.lo < 0.0), mag: 1.0 }
}

pub fn frcp(a: FFact) -> FFact {
    let mut r = FFact { nan: a.nan, ..FFact::BOTTOM };
    if !a.numeric() {
        return r;
    }
    if a.hi > 0.0 || a.pzero || a.pos_denorm() {
        let p = a.lo.max(0.0);
        let lo = if a.hi == f64::INFINITY { 0.0 } else { 1.0 / a.hi };
        let hi = if p < 2.0 * MINP { f64::INFINITY } else { 1.0 / p };
        r = r.join(&approx(false, lo, hi, a.hi == f64::INFINITY || lo < 4.0 * MINP, false));
    }
    if a.lo < 0.0 || a.nzero || a.neg_denorm() {
        let n = a.hi.min(0.0);
        let hi = if a.lo == f64::NEG_INFINITY { 0.0 } else { 1.0 / a.lo };
        let lo = if n > -2.0 * MINP { f64::NEG_INFINITY } else { 1.0 / n };
        r = r.join(&approx(false, lo, hi, false, a.lo == f64::NEG_INFINITY || hi > -4.0 * MINP));
    }
    r
}

pub fn fsqrt(a: FFact, rsq: bool) -> FFact {
    let nan = a.nan || (a.numeric() && a.lo < 0.0);
    let mut r = FFact { nan, ..FFact::BOTTOM };
    if !a.numeric() || a.hi < 0.0 && !a.zeroish() {
        return r;
    }
    let p = a.lo.max(0.0);
    let q = a.hi.max(0.0);
    if rsq {
        let lo = if q == f64::INFINITY { 0.0 } else { 1.0 / q.sqrt() };
        let hi = if p < 2.0 * MINP { f64::INFINITY } else { 1.0 / p.sqrt() };
        r = r.join(&approx(false, lo, hi, q == f64::INFINITY, false));
        if a.zeroish_neg() {
            r = r.join(&FFact { nan: false, lo: f64::NEG_INFINITY, hi: f64::NEG_INFINITY, nzero: false, pzero: false, mag: 0.0 });
        }
    } else {
        r = r.join(&approx(false, p.sqrt(), q.sqrt(), true, a.zeroish_neg()));
    }
    r
}

pub fn fexp2(a: FFact) -> FFact {
    if !a.numeric() {
        return FFact { nan: a.nan, ..FFact::BOTTOM };
    }
    approx(a.nan, a.lo.exp2(), a.hi.exp2(), a.lo < -120.0, false)
}

pub fn flog2(a: FFact) -> FFact {
    let nan = a.nan || (a.numeric() && a.lo < 0.0);
    if !a.numeric() || a.hi < 0.0 && !a.zeroish() {
        return FFact { nan, ..FFact::BOTTOM };
    }
    let p = a.lo.max(0.0);
    let lo = if p < 2.0 * MINP { f64::NEG_INFINITY } else { p.log2() };
    let hi = a.hi.max(0.0).log2();
    let hi = if hi.is_nan() { f64::NEG_INFINITY } else { hi };
    approx(nan, lo, hi, true, false)
}

pub fn fsincos(a: FFact) -> FFact {
    FFact { nan: a.nan || a.inf(), lo: -1.0, hi: 1.0, nzero: true, pzero: true, mag: 0.0 }
}

pub fn ffrac(a: FFact) -> FFact {
    FFact { nan: a.nan || a.inf(), lo: 0.0, hi: 1.0, nzero: a.sign_neg(), pzero: true, mag: 0.0 }
}

/// Unsigned / signed int → f32 (round to nearest).
pub fn itof(a: IFact, signed: bool) -> FFact {
    if a.bottom {
        return FFact::BOTTOM;
    }
    let (lo, hi) = if signed {
        if a.zeros & 0x8000_0000 != 0 {
            (f64::from(a.lo as i32), f64::from(a.hi as i32))
        } else if a.ones & 0x8000_0000 != 0 {
            (f64::from(a.lo as i32), f64::from(a.hi as i32))
        } else {
            (f64::from(i32::MIN), f64::from(i32::MAX))
        }
    } else {
        (f64::from(a.lo), f64::from(a.hi))
    };
    let r = shape(false, lo, hi, true, false);
    FFact { pzero: lo <= 0.0 && hi >= 0.0, nzero: false, mag: 1.0, ..r }
}

/// The f32 values whose bits the int fact allows.
pub fn bits_to_f(a: IFact) -> FFact {
    if a.bottom {
        return FFact::BOTTOM;
    }
    if let Some(k) = a.known() {
        return FFact::konst(k);
    }
    let sign0 = a.zeros & 0x8000_0000 != 0;
    let sign1 = a.ones & 0x8000_0000 != 0;
    let exp = 0x7F80_0000u32;
    let exp_not_all_ones = a.zeros & exp != 0;
    let exp_not_zero = a.ones & exp != 0;
    let nan = !exp_not_all_ones && !(sign0 && a.hi < 0x7F80_0001);
    let mut r = FFact { nan, ..FFact::BOTTOM };
    let mag_hi = if exp_not_all_ones { FMAX } else { f64::INFINITY };
    if !sign1 {
        // patterns 0..=0x7FFFFFFF ordered like their floats
        let (l, h) = if sign0 { (a.lo, a.hi.min(0x7F80_0000)) } else { (0, 0x7F80_0000) };
        let lo = f64::from(f32::from_bits(l.min(0x7F80_0000)));
        let hi = f64::from(f32::from_bits(h)).min(mag_hi);
        let mut p = FFact { nan: false, lo, hi, nzero: false, pzero: l == 0 && !exp_not_zero, mag: if exp_not_zero { MINP } else { 0.0 } };
        if exp_not_zero {
            p.lo = p.lo.max(MINP);
        }
        r = r.join(&p);
    }
    if !sign0 {
        let lo = if exp_not_all_ones { -FMAX } else { f64::NEG_INFINITY };
        let mut n = FFact { nan: false, lo, hi: 0.0, nzero: !exp_not_zero, pzero: false, mag: if exp_not_zero { MINP } else { 0.0 } };
        if exp_not_zero {
            n.hi = -MINP;
        }
        r = r.join(&n);
    }
    r
}

/// The bits of an f32 value with these facts.
pub fn f_to_bits(a: FFact) -> IFact {
    if a.is_bottom() {
        return IFact::BOTTOM;
    }
    if !a.nan && !a.sign_neg() && a.numeric() {
        let lo = (a.lo.max(0.0) as f32).to_bits();
        let hi = if a.hi == f64::INFINITY { 0x7F80_0000 } else { (a.hi as f32).to_bits() };
        return IFact::range(lo, hi);
    }
    if !a.nan && !a.sign_pos() {
        return IFact::bits(0, 0x8000_0000);
    }
    IFact::TOP
}

// ---- integer helpers ----

fn ishl(a: IFact, k: u32) -> IFact {
    let k = k & 31;
    let low = if k == 0 { 0 } else { (1u32 << k) - 1 };
    let mut r = IFact::bits((a.zeros << k) | low, a.ones << k);
    if u64::from(a.hi) << k <= u64::from(u32::MAX) {
        r = IFact { lo: r.lo.max(a.lo << k), hi: r.hi.min(a.hi << k), ..r }.norm();
    }
    r
}

fn ilshr(a: IFact, k: u32) -> IFact {
    let k = k & 31;
    let high = if k == 0 { 0 } else { !(u32::MAX >> k) };
    IFact { zeros: (a.zeros >> k) | high, ones: a.ones >> k, lo: a.lo >> k, hi: a.hi >> k, bottom: false }.norm()
}

fn iand(a: IFact, b: IFact) -> IFact {
    IFact { zeros: a.zeros | b.zeros, ones: a.ones & b.ones, lo: 0, hi: a.hi.min(b.hi), bottom: false }.norm()
}

fn ior(a: IFact, b: IFact) -> IFact {
    IFact { zeros: a.zeros & b.zeros, ones: a.ones | b.ones, lo: a.lo.max(b.lo), hi: u32::MAX, bottom: false }.norm()
}

fn ixor(a: IFact, b: IFact) -> IFact {
    IFact::bits((a.zeros & b.zeros) | (a.ones & b.ones), (a.zeros & b.ones) | (a.ones & b.zeros))
}

fn iadd(a: IFact, b: IFact) -> IFact {
    let tz = (a.zeros.trailing_ones()).min(b.zeros.trailing_ones());
    let low = if tz >= 32 { !0 } else { (1u32 << tz) - 1 };
    let mut r = IFact::bits(low, 0);
    if let (Some(lo), Some(hi)) = (a.lo.checked_add(b.lo), a.hi.checked_add(b.hi)) {
        r = IFact { lo: r.lo.max(lo), hi: r.hi.min(hi), ..r }.norm();
    }
    r
}

fn imul(a: IFact, b: IFact) -> IFact {
    match (a.lo.checked_mul(b.lo), a.hi.checked_mul(b.hi)) {
        (Some(lo), Some(hi)) => IFact::range(lo, hi),
        _ => IFact::TOP,
    }
}

fn u24(a: IFact) -> IFact {
    if a.hi < 1 << 24 { a } else { iand(a, IFact::konst(0x00FF_FFFF)) }
}

/// What the facts may assume about DXIL ops the checker (T4, `smt.rs`) does not define to
/// the bit. Off by default: the checker models them as uninterpreted functions with no
/// constraint, so a fact derived from their results (and every rewrite relying on it)
/// cannot be proven there. `LARP_T2_AXIOMS` (comma list) turns them on for measurement
/// or once the checker asserts the same axioms:
/// - `uf` (any of `sqrt`, `rsq`, `exp`, `trig`, `frc`, `fmad`): class facts of those ops'
///   results as the D3D11.3 / DXIL.rst tables state them ([`uf_class`]); names and
///   citations in `larp_shader::emit::bitcode::smt::axiom`.
/// - `zpair`: DXIL FMax/FMin of a +0/−0 pair returns one of the two zeros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Axioms {
    pub uf: bool,
    pub zpair: bool,
}

thread_local! {
    static NO_AXIOMS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether spec axiom `name` is on (`LARP_T2_AXIOMS`) and not suspended by [`without_axioms`].
pub fn axiom(name: &str) -> bool {
    !NO_AXIOMS.with(|c| c.get()) && larp_shader::emit::bitcode::smt::axiom(name)
}

/// Runs `f` with every spec axiom off on this thread (to tell which rewrites rest on one).
pub fn without_axioms<R>(f: impl FnOnce() -> R) -> R {
    let old = NO_AXIOMS.with(|c| c.replace(true));
    let r = f();
    NO_AXIOMS.with(|c| c.set(old));
    r
}

pub fn axioms() -> Axioms {
    Axioms { uf: ["sqrt", "rsq", "exp", "trig", "frc", "fmad"].iter().any(|a| axiom(a)), zpair: axiom("zpair") }
}

/// Ops whose DXIL form is driver-defined (an unconstrained UF in the checker).
pub fn uf_op(op: &Op, ty: Scalar) -> bool {
    matches!(op, Op::Rcp | Op::Rsq | Op::Sqrt | Op::Exp2 | Op::Log2 | Op::Sin | Op::Cos | Op::Frac | Op::RcpVariant(_))
        || (matches!(op, Op::Fma) && ty == Scalar::F32)
}

/// Facts of a driver-defined op's result from the class axioms alone (the `uf` axioms the
/// checker asserts; DXIL.rst's special-value tables): no magnitude or ulp bounds.
fn uf_class(op: &Op, a: FFact, dag: &ExprDag, node: &crate::dag::Node, f: &dyn Fn(NodeId) -> Fact) -> FFact {
    let nonneg = !a.nan && a.numeric() && a.lo >= 0.0 && !a.nzero;
    let pos_range = |pzero: bool| FFact { nan: false, lo: 0.0, hi: f64::INFINITY, nzero: false, pzero, mag: 0.0 };
    let _ = dag;
    match op {
        // sqrt(x), x in [+0, +inf]: sign bit clear, not NaN
        Op::Sqrt if nonneg && axiom("sqrt") => pos_range(true),
        // rsqrt(x), x in [+0, +inf]: sign bit clear (+0 → +inf), not NaN
        Op::Rsq if nonneg && axiom("rsq") => pos_range(true),
        // exp2(x), x not NaN: sign bit clear, not NaN
        Op::Exp2 if !a.nan && axiom("exp") => pos_range(true),
        // sin/cos of a finite x: [-1, 1]
        Op::Sin | Op::Cos if a.finite() && axiom("trig") => FFact { nan: false, lo: -1.0, hi: 1.0, nzero: true, pzero: true, mag: 0.0 },
        // frc of a finite x: [+0, 1]
        Op::Frac if a.finite() && axiom("frc") => FFact { nan: false, lo: 0.0, hi: 1.0, nzero: false, pzero: true, mag: 0.0 },
        // FMad: fused or not, within the rounded product's ± 1 ulp, plus c
        Op::Fma if axiom("fmad") => {
            let g = |k: usize| flush(f(node.args[k]).f());
            let m = fmul(g(0), g(1));
            let m = FFact { lo: down(m.lo), hi: up(m.hi), ..m };
            fadd(m, g(2))
        }
        _ => FFact::TOP,
    }
}

/// The transfer function: facts of a node from its args' facts. Every arm over-approximates
/// the op's reference semantics.
pub fn transfer(dag: &ExprDag, n: NodeId, f: &dyn Fn(NodeId) -> Fact) -> Fact {
    let node = dag.node(n);
    let ty = node.ty;
    let a = |k: usize| f(node.args[k]);
    let af = |k: usize| Fact::F(flush(f(node.args[k]).f()));
    let kint = |k: usize| a(k).i().known();
    let op = match &node.op {
        NodeOp::Input(_) => return Fact::top(ty),
        NodeOp::Phi => {
            let mut r = Fact::bottom(ty);
            for &x in &node.args {
                r = r.join(&f(x));
            }
            return r;
        }
        NodeOp::Ir(op) => op,
    };
    if uf_op(op, ty) {
        if ty != Scalar::F32 {
            return Fact::top(ty);
        }
        return Fact::F(uf_class(op, flush(f(node.args[0]).f()), dag, node, f));
    }
    let r = match (op, ty) {
        (Op::Const(v), Scalar::F32) if v.len() == 1 => Fact::F(FFact::konst(v[0] as u32)),
        (Op::Const(v), Scalar::I32) if v.len() == 1 => Fact::I(IFact::konst(v[0] as u32)),
        (Op::Const(v), Scalar::I1) if v.len() == 1 => Fact::B(BFact { can_true: v[0] & 1 != 0, can_false: v[0] & 1 == 0 }),
        (Op::FAdd, Scalar::F32) => Fact::F(fadd(af(0).f(), af(1).f())),
        (Op::FSub, Scalar::F32) => Fact::F(fadd(af(0).f(), fneg(af(1).f()))),
        (Op::FMul, Scalar::F32) => Fact::F(square(node, fmul(af(0).f(), af(1).f()))),
        (Op::FMad | Op::Fma, Scalar::F32) => {
            // fused or not: the product's hull is within the rounded product's ± 1 ulp
            let m = fmul(af(0).f(), af(1).f());
            let m = FFact { lo: down(m.lo), hi: up(m.hi), ..m };
            Fact::F(fadd(m, af(2).f()))
        }
        (Op::MulLegacy, Scalar::F32) => Fact::F(square(node, legacy_mul(af(0).f(), af(1).f()))),
        (Op::MadLegacy { .. }, Scalar::F32) => {
            let m = legacy_mul(af(0).f(), af(1).f());
            let m = FFact { lo: down(m.lo), hi: up(m.hi), ..m };
            Fact::F(fadd(m, af(2).f()))
        }
        (Op::FNeg, Scalar::F32) => Fact::F(fneg(af(0).f())),
        (Op::FAbs, Scalar::F32) => Fact::F(fabs(af(0).f())),
        (Op::Clamp, Scalar::F32) => Fact::F(fclamp(af(0).f())),
        (Op::FMax { .. }, Scalar::F32) => Fact::F(fmaxmin(true, af(0).f(), af(1).f())),
        (Op::FMin { .. }, Scalar::F32) => Fact::F(fmaxmin(false, af(0).f(), af(1).f())),
        (Op::FMed3 { .. }, Scalar::F32) => Fact::F(fmed3(af(0).f(), af(1).f(), af(2).f())),
        (Op::FRound(_), Scalar::F32) => Fact::F(ffloor_like(af(0).f())),
        (Op::Rcp, Scalar::F32) => Fact::F(frcp(af(0).f())),
        (Op::Rsq, Scalar::F32) => Fact::F(fsqrt(af(0).f(), true)),
        (Op::Sqrt, Scalar::F32) => Fact::F(fsqrt(af(0).f(), false)),
        (Op::Exp2, Scalar::F32) => Fact::F(fexp2(af(0).f())),
        (Op::Log2, Scalar::F32) => Fact::F(flog2(af(0).f())),
        (Op::Sin | Op::Cos, Scalar::F32) => Fact::F(fsincos(af(0).f())),
        (Op::Frac, Scalar::F32) => Fact::F(ffrac(af(0).f())),
        (Op::IToF { signed }, Scalar::F32) if dag.node(node.args[0]).ty == Scalar::I32 => Fact::F(itof(a(0).i(), *signed)),
        (Op::Bitcast, Scalar::F32) if dag.node(node.args[0]).ty == Scalar::I32 => Fact::F(bits_to_f(a(0).i())),
        (Op::Bitcast, Scalar::I32) if dag.node(node.args[0]).ty == Scalar::F32 => Fact::I(f_to_bits(a(0).f())),
        (Op::Select, _) => {
            let c = a(0).b();
            let mut r = Fact::bottom(ty);
            if c.can_true {
                r = r.join(&a(1));
            }
            if c.can_false {
                r = r.join(&a(2));
            }
            r
        }
        (Op::And, Scalar::I32) => Fact::I(iand(a(0).i(), a(1).i())),
        (Op::Or, Scalar::I32) => Fact::I(ior(a(0).i(), a(1).i())),
        (Op::Xor, Scalar::I32) => Fact::I(ixor(a(0).i(), a(1).i())),
        (Op::Not, Scalar::I32) => {
            let x = a(0).i();
            Fact::I(IFact::bits(x.ones, x.zeros))
        }
        (Op::Shl, Scalar::I32) => match kint(1) {
            Some(k) => Fact::I(ishl(a(0).i(), k)),
            None => Fact::I(IFact::TOP),
        },
        (Op::LShr, Scalar::I32) => match kint(1) {
            Some(k) => Fact::I(ilshr(a(0).i(), k)),
            None => Fact::I(IFact::range(0, a(0).i().hi)),
        },
        (Op::AShr, Scalar::I32) => match kint(1) {
            Some(k) if a(0).i().zeros & 0x8000_0000 != 0 => Fact::I(ilshr(a(0).i(), k)),
            _ => Fact::I(IFact::TOP),
        },
        (Op::IAdd, Scalar::I32) => Fact::I(iadd(a(0).i(), a(1).i())),
        (Op::IMul { hi: false, .. }, Scalar::I32) => Fact::I(imul(a(0).i(), a(1).i())),
        (Op::IMul24 { hi: false, signed: false }, Scalar::I32) => Fact::I(imul(u24(a(0).i()), u24(a(1).i()))),
        (Op::IMad24 { signed: false }, Scalar::I32) => Fact::I(iadd(imul(u24(a(0).i()), u24(a(1).i())), a(2).i())),
        (Op::IMin { signed: false }, Scalar::I32) => {
            let (x, y) = (a(0).i(), a(1).i());
            Fact::I(IFact::range(x.lo.min(y.lo), x.hi.min(y.hi)))
        }
        (Op::IMax { signed: false }, Scalar::I32) => {
            let (x, y) = (a(0).i(), a(1).i());
            Fact::I(IFact::range(x.lo.max(y.lo), x.hi.max(y.hi)))
        }
        (Op::Bfe { signed: false }, Scalar::I32) => match (kint(1), kint(2)) {
            (Some(off), Some(w)) => {
                let (off, w) = (off & 31, w & 31);
                if w == 0 {
                    Fact::I(IFact::konst(0))
                } else {
                    Fact::I(iand(ilshr(a(0).i(), off), IFact::konst(((1u64 << w) - 1) as u32)))
                }
            }
            (_, Some(w)) => Fact::I(IFact::range(0, ((1u64 << (w & 31)) - 1) as u32)),
            _ => Fact::I(IFact::TOP),
        },
        (Op::Bfi, Scalar::I32) => {
            let (m, x, y) = (a(0).i(), a(1).i(), a(2).i());
            Fact::I(ior(iand(m, x), iand(IFact::bits(m.ones, m.zeros), y)))
        }
        (Op::BitCount, Scalar::I32) => Fact::I(IFact::range(0, 32)),
        (Op::ReadFirstLane, _) => a(0),
        (Op::FToI { signed: false }, Scalar::I32) => {
            let x = af(0).f();
            if x.finite() && x.numeric() {
                Fact::I(IFact::range(x.lo.max(0.0) as u32, x.hi.max(0.0).min(4294967295.0).ceil() as u32))
            } else {
                Fact::I(IFact::TOP)
            }
        }
        (Op::FCmp(cc), Scalar::I1) => Fact::B(fcmp(*cc, af(0).f(), af(1).f())),
        _ => Fact::top(ty),
    };
    match (r, op) {
        (_, Op::Select | Op::Bitcast | Op::Const(_) | Op::ReadFirstLane) => r,
        (Fact::F(x), _) => Fact::F(flush(x)),
        _ => r,
    }
}

fn fcmp(cc: Cc, a: FFact, b: FFact) -> BFact {
    let unordered = a.nan || b.nan;
    let both = a.numeric() && b.numeric();
    let may_eq = both && a.lo <= b.hi && b.lo <= a.hi;
    let may_lt = both && a.lo < b.hi;
    let may_gt = both && a.hi > b.lo;
    let (t, fa) = match cc {
        Cc::Eq => (may_eq, may_lt || may_gt || unordered),
        Cc::Ne => (may_lt || may_gt, may_eq || unordered),
        Cc::Lt => (may_lt, may_eq || may_gt || unordered),
        Cc::Gt => (may_gt, may_eq || may_lt || unordered),
        _ => (true, true),
    };
    BFact { can_true: t, can_false: fa }
}

/// `x * x` (one operand twice): the sign bit is clear (or NaN), whatever `x` is.
fn square(node: &crate::dag::Node, r: FFact) -> FFact {
    if node.args.len() != 2 || node.args[0] != node.args[1] || !r.numeric() {
        return r;
    }
    let lo = r.lo.max(0.0);
    let hi = r.hi.max(0.0);
    FFact { lo, hi, nzero: false, pzero: r.pzero || r.nzero || lo == 0.0, ..r }
}

/// lower.rs `legacy_mul`: `select(a == 0 || b == 0, +0, a * b)`.
pub fn legacy_mul(a: FFact, b: FFact) -> FFact {
    let mut r = FFact::BOTTOM;
    let an = FFact { nzero: false, pzero: false, ..a };
    let bn = FFact { nzero: false, pzero: false, ..b };
    // both operands nonzero: the plain product (denormals may count as zero → +0 below)
    if !(an.is_bottom() || bn.is_bottom()) {
        let m = fmul(an, bn);
        r = r.join(&FFact { nan: an.nan || bn.nan, ..m });
    }
    if a.zeroish() || b.zeroish() {
        r = r.join(&FFact::konst(0));
    }
    r
}

const WIDEN_AFTER: u32 = 3;

/// Runs the engine to a post-fixpoint.
pub fn solve(dag: &ExprDag) -> FactTable {
    solve_with(dag, &|_| None)
}

/// [`solve`] under hypotheses: `hyp(n)` replaces node `n`'s transfer. A table solved this
/// way is a certificate only together with the same hypotheses ([`check_with`]), which a
/// runtime guard must establish (speculation tiers; never used for a static rewrite).
pub fn solve_with(dag: &ExprDag, hyp: &dyn Fn(NodeId) -> Option<Fact>) -> FactTable {
    let facts: Vec<Fact> = dag.nodes.iter().map(|x| Fact::bottom(x.ty)).collect();
    let all: Vec<NodeId> = (0..dag.nodes.len() as u32).map(NodeId).collect();
    iterate(dag, facts, &all, &dag.users(), hyp)
}

/// Re-solves `dag` starting from `from`, a table for a graph that differs from `dag` only
/// in the ops of `changed` (same node ids): only `changed` and what depends on them are
/// re-evaluated. Facts only grow from `from`, so the result is a post-fixpoint of `dag`
/// (sound, [`check`]s), at most as precise as a fresh [`solve`].
pub fn solve_from(dag: &ExprDag, from: &FactTable, changed: &[NodeId], users: &[Vec<NodeId>]) -> FactTable {
    iterate(dag, from.facts.clone(), changed, users, &|_| None)
}

/// Round-robin in node order to a post-fixpoint, re-evaluating only nodes whose args
/// changed since they were last evaluated (the same table a full round-robin reaches).
fn iterate(dag: &ExprDag, mut facts: Vec<Fact>, seeds: &[NodeId], users: &[Vec<NodeId>], hyp: &dyn Fn(NodeId) -> Option<Fact>) -> FactTable {
    let n = dag.nodes.len();
    let mut changes = vec![0u32; n];
    let mut frozen = vec![false; n];
    let mut dirty = vec![false; n];
    let mut lo = n;
    for s in seeds {
        dirty[s.ix()] = true;
        lo = lo.min(s.ix());
    }
    while lo < n {
        let start = lo;
        lo = n;
        for i in start..n {
            if !dirty[i] {
                continue;
            }
            dirty[i] = false;
            if frozen[i] {
                continue;
            }
            let id = NodeId(i as u32);
            let new = hyp(id).unwrap_or_else(|| transfer(dag, id, &|x| facts[x.ix()]));
            let old = facts[i];
            if new.leq(&old) {
                continue;
            }
            changes[i] += 1;
            facts[i] = if matches!(dag.nodes[i].op, NodeOp::Phi) && changes[i] > WIDEN_AFTER {
                old.widen(&new)
            } else {
                old.join(&new)
            };
            if changes[i] > 64 {
                facts[i] = Fact::top(dag.nodes[i].ty);
                frozen[i] = true;
            }
            for u in &users[i] {
                let k = u.ix();
                if !dirty[k] {
                    dirty[k] = true;
                    if k <= i {
                        lo = lo.min(k);
                    }
                }
            }
        }
    }
    FactTable { facts }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckError {
    pub node: NodeId,
    pub why: &'static str,
}

/// The certificate check: `table` is an inductive invariant of `dag`. Linear, no fixpoint.
pub fn check(dag: &ExprDag, table: &FactTable) -> Result<(), CheckError> {
    check_with(dag, table, &|_| None)
}

pub fn check_with(dag: &ExprDag, table: &FactTable, hyp: &dyn Fn(NodeId) -> Option<Fact>) -> Result<(), CheckError> {
    if table.facts.len() != dag.nodes.len() {
        return Err(CheckError { node: NodeId(0), why: "table size" });
    }
    for i in 0..dag.nodes.len() {
        let id = NodeId(i as u32);
        let need = hyp(id).unwrap_or_else(|| transfer(dag, id, &|x| table.facts[x.ix()]));
        if !need.leq(&table.facts[i]) {
            return Err(CheckError { node: id, why: "not inductive: transfer exceeds the claimed fact" });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dag::Denorm;

    fn f(x: f32) -> u64 {
        u64::from(x.to_bits())
    }

    #[test]
    fn conversions_and_clamp_are_finite_nonneg() {
        let mut d = ExprDag { denorm: Denorm::Any, ..Default::default() };
        let i = d.input(Scalar::I32, 0, false);
        let cvt = d.push(NodeOp::Ir(Op::IToF { signed: false }), Scalar::F32, vec![i], false);
        let x = d.input(Scalar::F32, 1, false);
        let c = d.push(NodeOp::Ir(Op::Clamp), Scalar::F32, vec![x], false);
        let t = solve(&d);
        let fc = t.get(cvt).f();
        assert!(fc.finite() && !fc.sign_neg() && fc.pzero);
        let cc = t.get(c).f();
        assert!(cc.finite() && cc.lo >= 0.0 && cc.hi <= 1.0);
        check(&d, &t).unwrap();
    }

    #[test]
    fn loop_counter_widens_and_certificate_checks() {
        // i = phi(0, i + 1.0): float counter, must reach +Inf after widening
        let mut d = ExprDag::default();
        let z = d.konst(Scalar::F32, f(0.0));
        let one = d.konst(Scalar::F32, f(1.0));
        let phi = d.push(NodeOp::Phi, Scalar::F32, vec![z, NodeId(4)], false);
        let _pad = d.konst(Scalar::F32, f(2.0));
        let add = d.push(NodeOp::Ir(Op::FAdd), Scalar::F32, vec![phi, one], false);
        assert_eq!(add, NodeId(4));
        let t = solve(&d);
        let p = t.get(phi).f();
        assert!(!p.nan && p.lo == 0.0 && p.hi == f64::INFINITY && !p.nzero);
        check(&d, &t).unwrap();
        // a forged certificate fails
        let mut bad = t.clone();
        bad.facts[phi.ix()] = Fact::F(FFact::range(0.0, 10.0));
        assert!(check(&d, &bad).is_err());
    }

    #[test]
    fn bits_facts() {
        // (x & 0x7FFFFF) | 0x3F800000 as float: [1, 2)
        let mut d = ExprDag::default();
        let x = d.input(Scalar::I32, 0, false);
        let m = d.konst(Scalar::I32, 0x007F_FFFF);
        let o = d.konst(Scalar::I32, 0x3F80_0000);
        let a = d.push(NodeOp::Ir(Op::And), Scalar::I32, vec![x, m], false);
        let b = d.push(NodeOp::Ir(Op::Or), Scalar::I32, vec![a, o], false);
        let c = d.push(NodeOp::Ir(Op::Bitcast), Scalar::F32, vec![b], false);
        let t = solve(&d);
        let fc = t.get(c).f();
        assert!(!fc.nan && fc.lo >= 1.0 && fc.hi < 2.0 && !fc.zeroish(), "{fc:?}");
    }

    /// Soundness spot check of transfers against concrete f32 evaluation over edge values.
    #[test]
    fn transfers_contain_concrete_results() {
        let vals: Vec<f32> = vec![
            0.0, -0.0, 1.0, -1.0, 0.5, 3.0e38, -3.0e38, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
            f32::from_bits(1), -f32::from_bits(1), f32::MIN_POSITIVE, 1.0e-20, -1.0e-20, 7.0, 65504.0,
        ];
        let inside = |fa: &FFact, x: f32| -> bool {
            if x.is_nan() {
                return fa.nan;
            }
            if x == 0.0 {
                return if x.is_sign_negative() { fa.nzero } else { fa.pzero };
            }
            fa.numeric() && fa.lo <= f64::from(x) && f64::from(x) <= fa.hi && f64::from(x).abs() >= fa.mag
        };
        for &x in &vals {
            for &y in &vals {
                let (fx, fy) = (FFact::konst(x.to_bits()), FFact::konst(y.to_bits()));
                let cases: [(FFact, f32); 5] = [
                    (fmul(fx, fy), x * y),
                    (fadd(fx, fy), x + y),
                    (fmaxmin(true, fx, fy), lower_max(x, y)),
                    (legacy_mul(fx, fy), if x == 0.0 || y == 0.0 { 0.0 } else { x * y }),
                    (fadd(fx, fneg(fy)), x - y),
                ];
                for (k, (fa, r)) in cases.iter().enumerate() {
                    assert!(inside(fa, *r), "case {k}: {x:?} {y:?} -> {r:?} not in {fa:?}");
                }
                // and joined hulls
                let j = fx.join(&FFact::konst(1.0f32.to_bits()));
                assert!(inside(&fmul(j, fy), x * y));
                assert!(inside(&fmul(j, fy), 1.0 * y));
                let ix = itof(IFact::range(0, 255), false);
                for k in [0u32, 1, 7, 255] {
                    let kf = k as f32;
                    assert!(inside(&fmul(ix, fy), kf * y), "itof {k} * {y:?}");
                    assert!(inside(&fadd(ix, fy), kf + y), "itof {k} + {y:?}");
                    assert!(inside(&ffloor_like(fy), y.floor()), "floor {y:?}");
                    assert!(inside(&fclamp(fy), if y.is_nan() { 0.0 } else { y.clamp(0.0, 1.0) }), "clamp {y:?}");
                }
            }
        }
    }

    /// Random sets of values (edge-biased), their joined facts, and every op over every
    /// pair of members: each concrete result must lie in the op's fact (both denorm modes).
    #[test]
    fn transfers_sound_on_random_sets() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let edges = [0.0f32, -0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(1), -f32::from_bits(1), f32::MIN_POSITIVE, 65504.0, 3.0e38];
        let mut pick = |r: u64| -> f32 {
            match r % 4 {
                0 => edges[(r >> 8) as usize % edges.len()],
                1 => ((r >> 8) % 512) as f32 - 256.0,
                _ => f32::from_bits((r >> 16) as u32),
            }
        };
        let inside = |fa: &FFact, x: f32| -> bool {
            if x.is_nan() {
                return fa.nan;
            }
            if x == 0.0 {
                return if x.is_sign_negative() { fa.nzero } else { fa.pzero };
            }
            fa.numeric() && fa.lo <= f64::from(x) && f64::from(x) <= fa.hi && f64::from(x).abs() >= fa.mag
        };
        for _ in 0..40_000 {
            let xs: Vec<f32> = (0..3).map(|_| pick(rnd())).collect();
            let ys: Vec<f32> = (0..3).map(|_| pick(rnd())).collect();
            let fx = xs.iter().fold(FFact::BOTTOM, |a, x| a.join(&FFact::konst(x.to_bits())));
            let fy = ys.iter().fold(FFact::BOTTOM, |a, y| a.join(&FFact::konst(y.to_bits())));
            for ftz in [false, true] {
                let fl = |v: f32| if ftz && v != 0.0 && v.abs() < f32::MIN_POSITIVE { f32::from_bits(v.to_bits() & 0x8000_0000) } else { v };
                for &x in &xs {
                    for &y in &ys {
                        let (a, b) = (fl(x), fl(y));
                        let (gx, gy) = (flush(fx), flush(fy));
                        let cases: [(FFact, f32, &str); 6] = [
                            (flush(fmul(gx, gy)), fl(a * b), "mul"),
                            (flush(fadd(gx, gy)), fl(a + b), "add"),
                            (flush(fadd(gx, fneg(gy))), fl(a - b), "sub"),
                            (flush(legacy_mul(gx, gy)), if a == 0.0 || b == 0.0 { 0.0 } else { fl(a * b) }, "legacy"),
                            (flush(fmaxmin(true, gx, gy)), lower_max(a, b), "max"),
                            (flush(fabs(gx)), fl(a.abs()), "abs"),
                        ];
                        for (fa, r, name) in cases {
                            assert!(inside(&fa, r), "{name} ftz={ftz}: {x:?} {y:?} -> {r:?} not in {fa:?} (fx {fx:?} fy {fy:?})");
                        }
                    }
                }
            }
        }
    }

    fn lower_max(a: f32, b: f32) -> f32 {
        if a == 0.0 && b == 0.0 {
            return f32::from_bits(a.to_bits() & b.to_bits());
        }
        a.max(b)
    }
}
