//! Wave64 → wave32 without split barriers (T5, DESIGN.md 3.5). See docs/wave32.md.
//!
//! [`classify`] finds what each console wave64 program's lanes see of each other, [`plan`]
//! decides per program whether a native wave32 form is exact and with which proof
//! obligations, and [`retarget`] applies it to a DIR [`crate::Function`].

pub mod classify;
pub mod lds;
pub mod plan;
pub mod retarget;
#[cfg(test)]
mod tests;

pub use classify::{Class, Info, Profile, Sink, profile};
pub use plan::{Assumption, Obligation, Verdict, plan};
pub use retarget::{Retargeted, retarget};
