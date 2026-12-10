//! The optimizing compiler's core: the analyses passes share
//! ([`analysis`]), the switches by name ([`registry`]), the pipeline that
//! runs the passes ([`manager`]) and the structural checks of a module
//! ([`verify`]). `docs/optimizing-compiler-architecture.md` describes the
//! design and where it goes next.

pub(crate) mod analysis;
pub(crate) mod manager;
pub(crate) mod registry;
pub(crate) mod verify;

#[cfg(test)]
pub(crate) mod differential;
#[cfg(test)]
mod tests;

pub(crate) use manager::PassManager;
