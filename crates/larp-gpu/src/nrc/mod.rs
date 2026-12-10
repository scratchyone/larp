//! An online neural radiance cache (prototype; `LARP_OPT_NRC=1`, off by
//! default): a multi-resolution hash grid and a small network that learn,
//! while the game runs, the radiance the title's own lighting passes
//! compute, so that most of those queries can be answered by the cache
//! instead.
//!
//! - [`layout`]: the grid (8 levels of 65,536 entries, 2 half features
//!   each, cells from 16 m to 0.125 m), the network (32 inputs, three hidden
//!   layers of 64 with ReLU, RGB out, no biases) and the buffers' layout.
//! - [`model`]: the same on the CPU, with the shaders' precisions; the tests
//!   train it, and it makes the first weights.
//! - [`gpu`]: the three passes (`shaders/`): training (one thread a sample,
//!   relative L2 loss, network gradients summed per group and then over
//!   groups, the grid's as 64-bit fixed point), Adam (float master weights
//!   and moments, half copies), and the query pass.
//! - [`sites`]: the title's programs the cache is aimed at, and what a
//!   dispatch of one would ask ([`sites::plan`]).
//!
//! What is wired: with the switch on, the host device makes the passes'
//! pipelines once ([`gpu::pipelines`]), so a run shows that the driver
//! accepts them. No title dispatch is changed: taking over the irradiance
//! cache's hit shading needs the hit records' layout and the answer
//! buffer's format, which have to be read from a capture first.
//! With the switch off nothing here runs.

pub mod gpu;
pub mod layout;
pub mod model;
pub mod sites;

#[cfg(test)]
mod tests;
