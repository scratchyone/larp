//! larp-decomp: lift a GFX10 program (larp-shader's machine SSA and lane form) into DIR, a
//! typed structured IR of what the shader computes, so it can be optimised and emitted as
//! native DXIL. Design: the crew's DESIGN.md (decompile, don't emulate).
//!
//! Modules by owner: `ir`, `dump`, `lift` (T1). Others add theirs (`facts`, `idiom`,
//! `opt`, `emit_dxil`, `check`, `wave`).

pub mod candidate;
pub mod check;
pub mod dump;
pub mod eval;
pub mod emit_dxil;
pub mod emit_spirv;
pub mod exact_spirv;
pub mod dag;
pub mod dir_dag;
pub mod facts;
pub mod idiom;
pub mod isa_dag;
pub mod ir;
pub mod lift;
pub mod splice;
pub mod structurize;
pub mod wave;
pub mod xshader;

pub use ir::{Function, Inst, Op, Origin, Region, Scalar, Ty, Uniformity, V, Var};
pub use lift::{LiftError, LiftInput, Lifted, lift};
