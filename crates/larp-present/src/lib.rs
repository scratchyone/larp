//! larp's own present passes on the host-GPU boundary (`larp-rhi`).
//!
//! The PresentX plane composite (`larp-gpu/src/planes.rs`) is the pass that
//! makes the window's HDR10 PQ / scRGB / SDR image out of the title's scene
//! and interface planes. Here it is recorded through [`larp_rhi::Device`], so
//! the Vulkan backend draws it, while D3D12 keeps today's code unchanged.
//!
//! Exactness: the shader is not re-written or re-compiled from HLSL for
//! Vulkan. `shaders/gen.sh` takes the HLSL text out of `planes.rs`, compiles
//! it with Microsoft's `d3dcompiler_47` exactly as `larp-gpu` does at run time
//! (`D3DCompile`, flags 0, `vs_5_1`/`ps_5_1`), and translates that DXBC to
//! SPIR-V with vkd3d-shader. So both APIs run the same FXC program, op for
//! op (FXC's folded constants, `mad`, `dp3`, `log`/`exp` and `_sat` included).
//! [`shaders::source_is_current`] fails when `planes.rs` changes without a
//! regenerate.

pub mod conform;
pub mod conform_mvfg;
pub mod conform_overlay;
pub mod conform_rr;
pub mod conform_sharpen;
pub mod conform_ui;
#[cfg(windows)]
pub mod d3d12_ref;
pub mod input_ring;
pub mod model;
pub mod mvfg;
pub mod overlay;
pub mod planes;
pub mod rr_convert;
pub mod shaders;
pub mod sharpen;
pub mod uicolour;
