//! ISA → DIR (T1). Inputs are larp-shader's machine SSA ([`Program`]) and its lane form
//! ([`Structured`]); `io`/`resources`/`native` refine inputs and resource ops when given.

use larp_shader::NativeProgram;
use larp_shader::io::Io;
use larp_shader::ir::Program;
use larp_shader::resource::Resources;
use larp_shader::structure::Structured;

use crate::ir::Function;

pub struct LiftInput<'a> {
    pub program: &'a Program,
    pub structured: &'a Structured,
    pub native: Option<&'a NativeProgram>,
    pub io: Option<&'a Io>,
    pub resources: Option<&'a Resources>,
}

/// Counts of what the lift did, for coverage tables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiftStats {
    pub machine_insts: usize,
    /// ISA instructions lifted semantically.
    pub lifted_insts: usize,
    /// Machine opcode names left as [`crate::ir::Op::Machine`], with counts.
    pub machine_by_name: Vec<(&'static str, usize)>,
    pub ifs: usize,
    pub loops: usize,
    pub flags: usize,
}

pub struct Lifted {
    pub function: Function,
    pub stats: LiftStats,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiftError {
    /// The CFG is irreducible or has an exit the structuriser does not handle.
    Unstructured(String),
}

/// Lifts a program. Total over instructions (unknown ones become `Op::Machine`); fails
/// only on control flow it cannot structure.
pub fn lift(input: &LiftInput<'_>) -> Result<Lifted, LiftError> {
    let _ = input;
    Err(LiftError::Unstructured("lift not implemented yet (skeleton)".into()))
}
