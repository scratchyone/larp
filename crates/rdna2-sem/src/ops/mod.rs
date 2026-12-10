// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-lane meanings of the vector and scalar ALU opcodes, by family.
//!
//! An [`Op`] is one opcode's meaning for one lane: a generic function written once
//! over [`Bv`] and instantiated for both readings. Encoding modifiers (neg, abs,
//! clamp, omod, opsel, SDWA, DPP) are not part of it: `crate::valu` applies them
//! around the call by the operand and result types declared here. Each family
//! module returns its table from `ops()`; [`all`] joins them.

use crate::bv::{Bv, C, S};

pub mod basic;
pub mod conv;
pub mod farith;
pub mod int;
pub mod wave;

/// How an operand or result is typed, for modifiers and for tests' input choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
    F16,
    F32,
    F64,
    /// Packed pair of f16 in 32 bits.
    Pk16,
    B16,
    B32,
    B64,
    /// 1-bit lane mask bit (carry, compare result, VCC of v_cndmask).
    Bit,
}

impl Ty {
    pub fn width(self) -> u32 {
        match self {
            Ty::F16 | Ty::B16 => 16,
            Ty::F32 | Ty::B32 | Ty::Pk16 => 32,
            Ty::F64 | Ty::B64 => 64,
            Ty::Bit => 1,
        }
    }
    pub fn is_float(self) -> bool {
        matches!(self, Ty::F16 | Ty::F32 | Ty::F64 | Ty::Pk16)
    }
}

/// One lane's inputs.
#[derive(Debug, Clone)]
pub struct LaneIn<B: Bv> {
    /// The MODE register (32 bits).
    pub mode: B,
    /// Sources after input modifiers, each of its declared type's width.
    pub src: Vec<B>,
}

/// One lane's results.
#[derive(Debug, Clone)]
pub struct LaneOut<B: Bv> {
    /// The vector (or scalar, for SALU) result; `None` for compares.
    pub d: Option<B>,
    /// The lane's bit of a scalar result: carry-out, compare result.
    pub sd: Option<B>,
}

impl<B: Bv> LaneOut<B> {
    pub fn d(d: B) -> Self {
        LaneOut {
            d: Some(d),
            sd: None,
        }
    }
    pub fn bit(b: B) -> Self {
        LaneOut {
            d: None,
            sd: Some(b),
        }
    }
    pub fn both(d: B, b: B) -> Self {
        LaneOut {
            d: Some(d),
            sd: Some(b),
        }
    }
}

pub type LaneFn<B> = fn(&LaneIn<B>) -> LaneOut<B>;

/// How far a meaning is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Def {
    /// Every bit defined.
    Exact,
    /// Defined around the named uninterpreted operations (special cases exact).
    Uf(&'static [&'static str]),
}

#[derive(Clone)]
pub struct Op {
    pub name: &'static str,
    pub src: &'static [Ty],
    /// Type of `d` (if any).
    pub dst: Option<Ty>,
    /// Whether the op writes a lane bit (`sd`).
    pub sd: bool,
    pub def: Def,
    /// Which modifiers `crate::valu` may apply by type (false: the op's own rules
    /// or modifiers it does not take).
    pub float_mods: bool,
    pub c: LaneFn<C>,
    pub s: LaneFn<S>,
}

impl std::fmt::Debug for Op {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "Op({} {:?} -> {:?}{})",
            self.name,
            self.src,
            self.dst,
            if self.sd { " +sd" } else { "" }
        )
    }
}

/// Registers a generic lane function `$f` as opcode `$name`.
#[macro_export]
macro_rules! op {
    ($name:literal, $f:ident, [$($t:ident),*] -> $d:ident) => {
        $crate::ops::Op {
            name: $name,
            src: &[$($crate::ops::Ty::$t),*],
            dst: Some($crate::ops::Ty::$d),
            sd: false,
            def: $crate::ops::Def::Exact,
            float_mods: true,
            c: $f::<$crate::bv::C>,
            s: $f::<$crate::bv::S>,
        }
    };
}

/// Every lane-op table.
pub fn all() -> Vec<Op> {
    let mut v = Vec::new();
    v.extend(basic::ops());
    v.extend(farith::ops());
    v.extend(wave::ops());
    v.extend(int::ops());
    v.extend(conv::ops());
    v
}

pub fn find(name: &str) -> Option<Op> {
    all().into_iter().find(|o| o.name == name)
}
