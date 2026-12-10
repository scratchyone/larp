// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-precise semantics of the RDNA2 (GFX10) instructions, as one definition with
//! two readings: concrete bits ([`bv::C`]) for reference interpretation and
//! exhaustive tests, and SMT-LIB2 terms ([`bv::S`], [`smt`]) for proofs.
//!
//! Sources of truth, in order: measurements on RDNA2 hardware where recorded, then
//! AMD's "RDNA 2" Instruction Set Architecture Reference Guide (30 November 2020).
//! Where the guide leaves bits open the semantics says so (an uninterpreted
//! operation, or a [`fp::Policy`] knob) instead of guessing.

pub mod bv;
pub mod fp;
pub mod mem;
pub mod memext;
pub mod mode;
pub mod ops;
pub mod prove;
pub mod smt;
pub mod uf;
pub mod valu;
pub mod wave;

pub use bv::{Bv, C, S};
