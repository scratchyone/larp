//! larp's texture passes on the host GPU boundary (lane P6 of the Vulkan
//! backend, `handoffs/vulkan/P6-textures.md`).
//!
//! [`Detiler`] is `larp-gpu`'s `gpu_detile` (LARP_GPU_DETILE=1): the same
//! HLSL, the same 16 constants and dispatch shapes, with the root SRV/UAV
//! addresses passed as buffer device addresses in push data (V1-abi 4b).
//! `shaders/build.sh` makes the SPIR-V from larp-gpu's file; nothing in it is
//! written by hand.
//!
//! [`through`] is `larp-gpu` `texture::alias` and the buffer half of
//! `host::record_twin_copy`: every level and layer of one texture copied as it
//! is into another of the same texel width through a buffer, at D3D12's
//! copy footprints. On Vulkan it is also the only exact route from a depth
//! plane into a colour twin (no depth-to-colour image copies without
//! VK_KHR_maintenance8).

use larp_rhi::{CommandList, ComputeDesc, Device, ShaderCode};

pub mod through;
pub mod tiles;

/// The SPIR-V of `larp-gpu/src/gpu_detile.hlsl` with buffer-address bindings.
pub const DETILE_SPIRV: &[u8] = include_bytes!("../shaders/detile.spv");
/// sha256 of the gpu_detile.hlsl [`DETILE_SPIRV`] was made from.
pub const DETILE_SOURCE_SHA256: &str = include_str!("../shaders/detile.source.sha256");

/// `larp-gpu` `gpu_detile::DetileConstants`, word for word.
pub type Constants = [u32; 16];

/// One dispatch of the detiler (`gpu_detile::Dispatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub constants: Constants,
    pub groups: [u32; 3],
}

/// The detiler's pipeline.
pub struct Detiler<D: Device> {
    pipeline: D::Pipeline,
}

impl<D: Device> Detiler<D> {
    /// Vulkan only: the D3D12 backend keeps larp-gpu's own pipeline (its
    /// root SRV/UAV binding needs no addresses in push data).
    pub fn new(dev: &D) -> anyhow::Result<Self> {
        let pipeline = dev.create_compute_pipeline(&ComputeDesc {
            code: ShaderCode {
                dxil: &[],
                spirv: DETILE_SPIRV,
            },
            subgroup: None,
            label: "gpu_detile",
        })?;
        Ok(Detiler { pipeline })
    }

    /// Records `dispatches` reading tiled bytes at device address `src` and
    /// writing linear footprints at `dst` (`gpu_detile::record`). The caller
    /// orders the buffers as D3D12's caller does: `src` readable, `dst`
    /// writable by compute shaders.
    pub fn record(&self, list: &mut D::List, src: u64, dst: u64, dispatches: &[Dispatch]) {
        list.set_pipeline(&self.pipeline);
        list.push(
            64,
            &[
                src as u32,
                (src >> 32) as u32,
                dst as u32,
                (dst >> 32) as u32,
            ],
        );
        for d in dispatches {
            list.push(0, &d.constants);
            list.dispatch(d.groups[0], d.groups[1], d.groups[2]);
        }
    }
}
