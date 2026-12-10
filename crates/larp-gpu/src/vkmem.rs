//! Host memory on the Vulkan host (lane P5, HOME-3074 / SCR-1678; feature
//! `vulkan`). With the feature off none of this is compiled.
//!
//! - This crate's memory vocabulary (`heaps::Kind`, `sparse::Class`,
//!   `residency::Priority`) mapped onto larp-rhi-mem's. The twin tests at
//!   the end of heaps.rs, sparse.rs and residency.rs check that the ported
//!   decisions match this crate's own, value for value.
//! - [`VkMem`]: the Vulkan device's memory services (pools, reserved
//!   buffers, buffer makers), installed once by whoever makes the Vulkan
//!   device ([`install`]).
//! - Host addresses → Vulkan buffers ([`resolve`], [`view_address`]): P5's
//!   part of the recording seam (HOME-3062, `draw/vk_sink.rs`'s world).
//!   The layer names memory by D3D12 GPU virtual address; each P5 range
//!   that has a Vulkan buffer is registered here ([`register`]). An address
//!   in no registered range is a counted skip ([`skips`]), never a guess.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use larp_rhi::Residency;
use larp_rhi::vk::{Buffer, VkDevice};
use larp_rhi_mem::sparse::{Class as MemClass, SparseSet};
use larp_rhi_mem::va_map::{Token, VaMap};
use larp_rhi_mem::{Kind as MemKind, Memory};

use crate::heaps::Kind;
use crate::residency::Priority;
use crate::sparse::Class;

/// `heaps::Kind` as larp-rhi-mem's (same heaps, same rules).
pub(crate) const fn kind(k: Kind) -> MemKind {
    match k {
        Kind::Card => MemKind::Card,
        Kind::Upload => MemKind::Upload,
        Kind::ReadBack => MemKind::ReadBack,
        Kind::Shared => MemKind::Shared,
        Kind::TexTiles => MemKind::TexTiles,
    }
}

/// `sparse::Class` as larp-rhi-mem's.
pub(crate) const fn class(c: Class) -> MemClass {
    match c {
        Class::Positions => MemClass::Positions,
        Class::Structures => MemClass::Structures,
        Class::Geometry => MemClass::Geometry,
    }
}

/// `residency::Priority` as the RHI's tier (the Vulkan backend sets the
/// same D3D12 values, scaled, through VK_EXT_pageable_device_local_memory).
pub(crate) const fn residency(p: Priority) -> Residency {
    match p {
        Priority::Critical => Residency::Critical,
        Priority::Elevated => Residency::Elevated,
        Priority::Low => Residency::Low,
    }
}

/// The Vulkan device's memory services.
pub(crate) struct VkMem {
    pub(crate) dev: Arc<VkDevice>,
    pub(crate) mem: Memory<VkDevice>,
    pub(crate) sparse: Arc<SparseSet<VkDevice>>,
    /// Host (D3D12) GPU addresses of P5's ranges → their Vulkan buffers.
    pub(crate) va: VaMap<Buffer>,
}

static WORLD: OnceLock<VkMem> = OnceLock::new();
static SKIPS: AtomicU64 = AtomicU64::new(0);

/// Installs the Vulkan device's memory services; the first call wins (a
/// second device is refused: `false`).
pub(crate) fn install(dev: Arc<VkDevice>) -> bool {
    let mem = Memory::new(dev.clone());
    let sparse = SparseSet::new(mem.pools.clone());
    WORLD
        .set(VkMem {
            dev,
            mem,
            sparse,
            va: VaMap::new(),
        })
        .is_ok()
}

pub(crate) fn get() -> Option<&'static VkMem> {
    WORLD.get()
}

/// `len` bytes from host address `va` are `buffer`'s from its start.
pub(crate) fn register(va: u64, len: u64, buffer: Arc<Buffer>) -> Option<Token> {
    use larp_rhi::Device;
    let w = WORLD.get()?;
    let address = w.dev.device_address(&buffer);
    Some(w.va.register(va, len, buffer, address))
}

pub(crate) fn forget(token: Token) {
    if let Some(w) = WORLD.get() {
        w.va.forget(token);
    }
}

/// The Vulkan buffer and offset holding host address `va`; `None` (counted)
/// where no registered range holds it.
pub(crate) fn resolve(va: u64) -> Option<(Arc<Buffer>, u64)> {
    let r = WORLD.get().and_then(|w| w.va.resolve(va));
    if r.is_none() {
        SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// Host address `va` as a Vulkan device address (a root view's push value).
pub(crate) fn view_address(va: u64) -> Option<u64> {
    let r = WORLD.get().and_then(|w| w.va.address(va));
    if r.is_none() {
        SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// Addresses no registered range held, since the start.
pub(crate) fn skips() -> u64 {
    SKIPS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocabulary_maps_one_to_one() {
        let kinds = [
            Kind::Card,
            Kind::Upload,
            Kind::ReadBack,
            Kind::Shared,
            Kind::TexTiles,
        ];
        for k in kinds {
            assert_eq!(
                kind(k) as usize,
                k as usize,
                "kind numbers are the same table index"
            );
        }
        for c in [Class::Positions, Class::Structures, Class::Geometry] {
            assert_eq!(class(c) as usize, c as usize);
        }
        assert!(residency(Priority::Low) < residency(Priority::Elevated));
        assert!(residency(Priority::Elevated) < residency(Priority::Critical));
    }
}
