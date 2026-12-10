//! Host memory on the Vulkan host (lane P5, HOME-3074 / SCR-1678; feature
//! `vulkan`). With the feature off none of this is compiled.
//!
//! One backend per process (`host_handle`, V4-backend.md §6): when it is
//! Vulkan, P5's makers (heaps.rs, sparse.rs, the read-backs) make their
//! memory here, through larp-rhi-mem, and hand the layer a
//! [`HostBuffer`]'s Vulkan arm. No twins.
//!
//! - **Vocabulary:** `heaps::Kind`, `sparse::Class` and
//!   `residency::Priority` mapped onto larp-rhi-mem's. Twin tests at the end
//!   of heaps.rs, sparse.rs and residency.rs check the ported decisions
//!   match this crate's own, value for value.
//! - **World:** [`install`] (once, by whoever makes the Vulkan device)
//!   gives pools, reserved buffers, the buffer makers and a bind timeline.
//! - **Ownership:** a handle's Vulkan arm is an `Arc<vk::Buffer>`. The
//!   memory behind it (a heap piece, a committed buffer, a reserved buffer)
//!   is kept here and given back by [`sweep`] once no handle holds the
//!   buffer any more, which on the layer's side is after its `retire`
//!   (D3D12 gives a piece back through the resource's private data instead).
//! - **Addresses:** on Vulkan a P5 range's host address is its device
//!   address. [`resolve`] / [`view_address`] turn one into `(buffer, offset)`
//!   for P3's recording seam; a miss is a counted skip ([`skips`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use larp_rhi::vk::{Buffer, Timeline, VkDevice};
use larp_rhi::{BufferUsage, Device, QueueKind, Residency};
use larp_rhi_mem::pool::{Pooled, Tiles};
use larp_rhi_mem::sparse::{Class as MemClass, Sent, Span, Sparse, SparseSet};
use larp_rhi_mem::va_map::{Token, VaMap};
use larp_rhi_mem::{HOST_USAGE, HostBuffer as MemBuffer, Kind as MemKind, Memory};

use crate::heaps::Kind;
use crate::host_handle::HostBuffer;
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

/// The memory behind a handle's Vulkan arm.
enum Owned {
    Piece(Pooled<VkDevice>),
    Host(MemBuffer<VkDevice>),
    Reserved(Arc<Sparse<VkDevice>>),
}

struct Kept {
    buffer: Arc<Buffer>,
    token: Token,
    _owned: Owned,
}

impl Kept {
    /// No handle holds the buffer: only the owner of its memory, this entry
    /// and the address map do (and, for a reserved buffer, nobody holds its
    /// `Sparse` but us).
    fn unheld(&self) -> bool {
        let n = Arc::strong_count(&self.buffer);
        match &self._owned {
            // The Sparse and its registry entry hold the buffer too.
            Owned::Reserved(s) => n <= 4 && Arc::strong_count(s) == 1,
            _ => n <= 3,
        }
    }
}

/// The Vulkan device's memory services.
pub(crate) struct VkMem {
    pub(crate) dev: Arc<VkDevice>,
    pub(crate) mem: Memory<VkDevice>,
    pub(crate) sparse: Arc<SparseSet<VkDevice>>,
    /// Device addresses of P5's ranges → their buffers.
    va: VaMap<Buffer>,
    kept: Mutex<Vec<Kept>>,
    /// The timeline sparse sends signal, and its next value.
    binds: (Timeline, Mutex<u64>),
}

static WORLD: OnceLock<VkMem> = OnceLock::new();
static SKIPS: AtomicU64 = AtomicU64::new(0);

/// Installs the Vulkan device's memory services; the first call wins (a
/// second device is refused: `false`).
pub(crate) fn install(dev: Arc<VkDevice>) -> bool {
    let mem = Memory::new(dev.clone());
    let sparse = SparseSet::new(mem.pools.clone());
    let Ok(timeline) = dev.create_timeline(0) else {
        return false;
    };
    WORLD
        .set(VkMem {
            dev,
            mem,
            sparse,
            va: VaMap::new(),
            kept: Mutex::new(Vec::new()),
            binds: (timeline, Mutex::new(1)),
        })
        .is_ok()
}

pub(crate) fn get() -> Option<&'static VkMem> {
    WORLD.get()
}

/// Keeps `owned` while its buffer has holders and registers it at its
/// device address. Returns the handle, its mapping and its address.
fn keep(w: &VkMem, owned: Owned, len: u64) -> (HostBuffer, Option<*mut u8>, u64) {
    let (buffer, mapped) = match &owned {
        Owned::Piece(p) => (p.shared(), p.mapped()),
        Owned::Host(h) => (h.shared(), h.mapped()),
        Owned::Reserved(s) => (s.shared(), None),
    };
    let address = w.dev.device_address(&buffer);
    let token = w.va.register(address, len, buffer.clone(), address);
    w.kept.lock().unwrap_or_else(|e| e.into_inner()).push(Kept {
        buffer: buffer.clone(),
        token,
        _owned: owned,
    });
    (HostBuffer::Vk(buffer), mapped, address)
}

/// Gives back the memory of every kept buffer no handle holds any more
/// (only this table and the address map do). Returns how many went.
pub(crate) fn sweep() -> usize {
    let Some(w) = WORLD.get() else { return 0 };
    let gone: Vec<Kept> = {
        let mut kept = w.kept.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, live): (Vec<Kept>, Vec<Kept>) = std::mem::take(&mut *kept)
            .into_iter()
            .partition(|k| k.unheld());
        *kept = live;
        gone
    };
    let n = gone.len();
    for k in gone {
        w.va.forget(k.token);
    }
    n
}

/// `heaps::buffer` on Vulkan: a piece of a heap of `kind`; `None` where the
/// layer commits instead (too large, no heap).
pub(crate) fn piece(
    k: Kind,
    size: u64,
    usage: BufferUsage,
) -> Option<(HostBuffer, Option<*mut u8>)> {
    let w = WORLD.get()?;
    sweep();
    let p = w.mem.pools.buffer(kind(k), size, usage)?;
    let (h, m, _) = keep(w, Owned::Piece(p), size);
    Some((h, m))
}

/// `heaps::tiles` on Vulkan: memory tiles are bound to.
pub(crate) fn tiles(k: Kind, len: u64) -> Option<Tiles<VkDevice>> {
    WORLD.get()?.mem.pools.tiles(kind(k), len)
}

/// `Host::shared_buffer` (zeroed) / `shared_scratch` (pooled, not zeroed)
/// on Vulkan: the shadows' memory, mapped.
pub(crate) fn shared(size: u64, scratch: bool) -> Option<(HostBuffer, *mut u8)> {
    let w = WORLD.get()?;
    sweep();
    let b = if scratch {
        w.mem.shared_scratch(size)
    } else {
        w.mem.shared_buffer(size)
    }
    .ok()?;
    let (h, m, _) = keep(w, Owned::Host(b), size);
    Some((h, m?))
}

/// `Host::card_mapped_buffer_as` on Vulkan (ReBAR); `None` without it.
pub(crate) fn card_mapped(size: u64, uav: bool) -> Option<(HostBuffer, *mut u8)> {
    let w = WORLD.get()?;
    sweep();
    let b = w.mem.card_mapped_buffer(size, uav)?;
    let (h, m, _) = keep(w, Owned::Host(b), size);
    Some((h, m?))
}

/// A read-back buffer a copy fills (copyback), mapped.
pub(crate) fn readback(size: u64) -> Option<(HostBuffer, *mut u8)> {
    let w = WORLD.get()?;
    sweep();
    let b = w.mem.readback(size).ok()?;
    let (h, m, _) = keep(w, Owned::Host(b), size);
    Some((h, m?))
}

/// An upload buffer the CPU fills, mapped.
pub(crate) fn upload(size: u64) -> Option<(HostBuffer, *mut u8)> {
    let w = WORLD.get()?;
    sweep();
    let b = w.mem.upload(size).ok()?;
    let (h, m, _) = keep(w, Owned::Host(b), size);
    Some((h, m?))
}

/// `sparse::Sparse::new` on Vulkan: a reserved buffer of `class` in
/// `chunk`s, bound by use. The `Sparse` takes spans ([`Sparse::span`]).
pub(crate) fn reserved(
    size: u64,
    chunk: u64,
    c: Class,
) -> Option<(HostBuffer, Arc<Sparse<VkDevice>>)> {
    let w = WORLD.get()?;
    sweep();
    let s = w
        .sparse
        .buffer(class(c), size, chunk, HOST_USAGE | BufferUsage::INDIRECT)?;
    let width = s.width();
    let (h, _, _) = keep(w, Owned::Reserved(s.clone()), width);
    Some((h, s))
}

/// A span of a Vulkan reserved buffer (`Sparse::span`'s Vulkan arm).
pub(crate) fn span(s: &Arc<Sparse<VkDevice>>, at: u64, len: u64) -> Option<Span<VkDevice>> {
    s.span(at, len)
}

/// `sparse::send` on Vulkan: the pending binds, on the graphics queue. The
/// submission being prepared waits on `Sent::value` on [`binds_timeline`];
/// `Sent`'s pieces and buffers go to the layer's retire.
pub(crate) fn send_binds() -> Option<Sent<VkDevice>> {
    let w = WORLD.get()?;
    if !w.sparse.pending() {
        return None;
    }
    let mut next = w.binds.1.lock().unwrap_or_else(|e| e.into_inner());
    w.sparse
        .send(QueueKind::Graphics, &w.binds.0, &mut next, &[])
        .ok()
}

/// The timeline [`send_binds`]' values are on.
pub(crate) fn binds_timeline() -> Option<&'static Timeline> {
    WORLD.get().map(|w| &w.binds.0)
}

/// The Vulkan buffer and offset holding device address `va`; `None`
/// (counted) where no P5 range holds it.
pub(crate) fn resolve(va: u64) -> Option<(Arc<Buffer>, u64)> {
    let r = WORLD.get().and_then(|w| w.va.resolve(va));
    if r.is_none() {
        SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// `va` as a device address a root view pushes (the identity for P5 ranges,
/// checked: `None`, counted, outside them).
pub(crate) fn view_address(va: u64) -> Option<u64> {
    let r = WORLD.get().and_then(|w| w.va.address(va));
    if r.is_none() {
        SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// Addresses no P5 range held, since the start.
pub(crate) fn skips() -> u64 {
    SKIPS.load(Ordering::Relaxed)
}

/// A host buffer's GPU address on either backend (`GetGPUVirtualAddress`,
/// or the Vulkan device address).
pub(crate) fn gpu_va(b: &HostBuffer) -> u64 {
    match b {
        // SAFETY: a live resource.
        HostBuffer::D3d12(r) => unsafe { r.GetGPUVirtualAddress() },
        HostBuffer::Vk(v) => WORLD.get().map_or(0, |w| w.dev.device_address(v)),
    }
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

    /// On a Vulkan device (lavapipe under Wine on the boats): pieces and
    /// reserved buffers come back as Vulkan handles, resolve by address, and
    /// their memory goes back once the handle is dropped.
    #[test]
    fn makers_resolve_and_sweep_on_vulkan() {
        let Ok(dev) = VkDevice::new(&Default::default()) else {
            eprintln!("no Vulkan device: skipped");
            return;
        };
        assert!(install(Arc::new(dev)));
        let (h, mapped) = piece(Kind::Upload, 100_000, BufferUsage::COPY_SRC).expect("piece");
        assert!(mapped.is_some());
        let va = gpu_va(&h);
        let (b, off) = resolve(va + 4096).expect("resolve inside");
        assert_eq!((get().unwrap().dev.device_address(&b), off), (va, 4096));
        drop(b);
        let before = skips();
        assert!(resolve(1).is_none());
        assert_eq!(skips(), before + 1);
        assert_eq!(sweep(), 0, "a held handle is not swept");
        drop(h);
        assert_eq!(sweep(), 1, "a dropped handle's piece goes back");
        assert!(resolve(va).is_none());
        if get().unwrap().dev.caps().sparse_buffers {
            let (rh, s) = reserved(1 << 20, 1 << 16, Class::Structures).expect("reserved");
            let sp = span(&s, 0x1_0000, 16).expect("span");
            let sent = send_binds().expect("binds pending");
            assert_eq!(sent.maps, 1);
            assert!(resolve(gpu_va(&rh) + 0x1_0008).is_some());
            drop(sp);
            drop(rh);
            assert_eq!(sweep(), 0, "the caller still holds the Sparse");
            drop(s);
            assert_eq!(sweep(), 1);
        }
    }
}
