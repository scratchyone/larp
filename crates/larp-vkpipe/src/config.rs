//! The Vulkan pipeline layer's run-time settings (read here, not in larp-gpu, so the D3D12
//! build's switch lists stay untouched).
//!
//! - `LARP_VK_PIPELINE_FORM`: `monolithic`, `fastlink` (the default until G1's windy numbers
//!   say otherwise) or `optimised`.
//! - `LARP_DXIL_SPIRV`: the dxil-spirv C library; by default `dxil-spirv-c-shared.dll` (or
//!   `libdxil-spirv-c-shared.so`) beside the executable.
//! - `LARP_VK_PIPELINE_CACHE`: the folder the driver-keyed pipeline cache lives in; by default
//!   `vkcache` beside the executable.

use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Monolithic,
    FastLink,
    Optimised,
}

pub fn form() -> Form {
    match std::env::var("LARP_VK_PIPELINE_FORM").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "monolithic" => Form::Monolithic,
        "optimised" | "optimized" => Form::Optimised,
        _ => Form::FastLink,
    }
}

fn beside_exe(name: &str) -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join(name))).unwrap_or_else(|| PathBuf::from(name))
}

pub fn dxil_spirv() -> PathBuf {
    match std::env::var_os("LARP_DXIL_SPIRV").filter(|v| !v.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => beside_exe(if cfg!(windows) { "dxil-spirv-c-shared.dll" } else { "libdxil-spirv-c-shared.so" }),
    }
}

pub fn cache_dir() -> PathBuf {
    std::env::var_os("LARP_VK_PIPELINE_CACHE").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| beside_exe("vkcache"))
}
