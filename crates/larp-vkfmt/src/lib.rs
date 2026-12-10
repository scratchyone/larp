//! The Vulkan side of larp's host textures (lane P6 of the Vulkan backend,
//! `handoffs/vulkan/DESIGN.md`).
//!
//! Pure decisions, no device: each module turns what `larp-gpu` asks of the
//! host (a D3D12 texture description, view, state, footprint, clear or
//! resolve) into what Vulkan needs, keeping the bytes the D3D12 path keeps.
//! The `larp-rhi` vk backend and V1's descriptor writer call these; nothing in
//! the D3D12 build depends on this crate.
//!
//! - [`table`]: every DXGI format as a VkFormat with the same bit layout.
//! - [`image`]: stand-ins, typeless and castable images (MUTABLE_FORMAT,
//!   format lists, EXTENDED_USAGE), depth families.
//! - [`view`]: SRV/UAV/RTV/DSV as image views, planes and swizzles, and the
//!   descriptor-buffer arrays each goes into.
//! - [`footprint`]: GetCopyableFootprints and footprint copies.
//! - [`clear`], [`resolve`]: exact clears and resolves.

pub mod clear;
pub mod footprint;
pub mod image;
pub mod resolve;
pub mod table;
pub mod view;

#[cfg(test)]
mod tests;
