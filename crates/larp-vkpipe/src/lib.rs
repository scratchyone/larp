//! Title pipelines on Vulkan (lane P2/V2 of the Vulkan backend, `handoffs/vulkan/DESIGN.md`).
//!
//! The title's D3D12 pipeline-state stream subobjects, exactly as larp builds them for
//! `CreatePipelineState`, decoded ([`d3d`]) and turned into Vulkan state ([`state`]), then made
//! ([`build`]) as a monolithic pipeline, as graphics pipeline libraries with a fast and an
//! optimised link, or as unlinked shader objects, with the cache ([`cache`]) that keeps them
//! across runs. `tools/vk-pso-bench` times these same calls on real probe packs; `larp-gpu`'s
//! Vulkan path makes its pipelines through them. Nothing in the D3D12 build depends on this crate.

pub mod build;
pub mod cache;
pub mod config;
pub mod d3d;
pub mod dxil;
pub mod map;
pub mod reflect;
pub mod root;
pub mod state;
