//! larp-gpu's host memory on the RHI (Vulkan lane P5, SCR-1678).
//!
//! The D3D12 path in `larp-gpu` is untouched; this crate holds the same
//! services written against [`larp_rhi::Device`], so the Vulkan backend gets
//! them with the same rules and both backends can be checked against each
//! other (`tests/lavapipe.rs`):
//!
//! - [`pool`]: `heaps.rs` (placed buffers and tile memory cut from 128 MiB
//!   heaps, the fullest heap first, one spare kept);
//! - [`sparse`]: `sparse.rs` (reserved buffers bound chunk by chunk where
//!   they are used; `UpdateTileMappings` → `vkQueueBindSparse`);
//! - [`copy_sender`]: HOME-2977's async copy sender (FIFO thread, values
//!   reserved at hand-over, copy runs joined);
//! - [`Memory`]: the host's buffer makers (`Host::shared_buffer`,
//!   `shared_scratch`, `card_mapped_buffer`, upload and read-back buffers),
//!   including the zeroing D3D12 gives committed memory for free, and the
//!   ReBAR / GPU_UPLOAD buffer;
//! - [`Shadow`]: a host copy of title memory (shadow.rs's buffer: shared
//!   memory, mapped, with its device address) and [`ReadBack`]
//!   (copyback's mapped read of what the card wrote).

pub mod copy_sender;
pub mod pool;
pub mod sparse;

use std::sync::Arc;

use anyhow::{Result, bail};
use larp_rhi::{BufferDesc, BufferUsage, Device, MemKind, Placement};

pub use pool::{Kind, Pooled, Pools};

/// A host buffer: placed in a heap of ours or committed.
pub enum HostBuffer<D: Device> {
    Pooled(Pooled<D>),
    Committed {
        buffer: D::Buffer,
        mapped: Option<*mut u8>,
        size: u64,
    },
}

// SAFETY: as `Pooled`: the mapping lives with the buffer.
unsafe impl<D: Device> Send for HostBuffer<D> {}
// SAFETY: as above.
unsafe impl<D: Device> Sync for HostBuffer<D> {}

impl<D: Device> HostBuffer<D> {
    pub fn buffer(&self) -> &D::Buffer {
        match self {
            HostBuffer::Pooled(p) => p.buffer(),
            HostBuffer::Committed { buffer, .. } => buffer,
        }
    }
    pub fn mapped(&self) -> Option<*mut u8> {
        match self {
            HostBuffer::Pooled(p) => p.mapped(),
            HostBuffer::Committed { mapped, .. } => *mapped,
        }
    }
    pub fn pooled(&self) -> bool {
        matches!(self, HostBuffer::Pooled(_))
    }
}

/// The host's buffer makers, as `Host`'s, on one device.
pub struct Memory<D: Device> {
    pub dev: Arc<D>,
    pub pools: Arc<Pools<D>>,
}

/// Usage every host buffer of ours carries: copies both ways and raw
/// shader access (D3D12's buffers allow all three with
/// ALLOW_UNORDERED_ACCESS).
pub const HOST_USAGE: BufferUsage =
    BufferUsage(BufferUsage::COPY_SRC.0 | BufferUsage::COPY_DST.0 | BufferUsage::STORAGE.0);

impl<D: Device> Memory<D> {
    pub fn new(dev: Arc<D>) -> Self {
        let pools = Pools::new(dev.clone());
        Memory { dev, pools }
    }

    pub fn with_pools(pools: Arc<Pools<D>>) -> Self {
        Memory {
            dev: pools.device().clone(),
            pools,
        }
    }

    fn committed(&self, kind: Kind, size: u64, usage: BufferUsage) -> Result<HostBuffer<D>> {
        let (mem, _) = kind.memory();
        let size = size.max(1);
        let buffer = self
            .dev
            .create_buffer(&BufferDesc { size, usage, mem }, Placement::Committed)?;
        let mapped = if kind.mapped() {
            self.dev.mapped(&buffer)
        } else {
            None
        };
        if kind.mapped() && mapped.is_none() {
            bail!("{kind:?} buffer not mapped");
        }
        Ok(HostBuffer::Committed {
            buffer,
            mapped,
            size,
        })
    }

    /// `Host::shared_buffer`: system memory the CPU maps and shaders read
    /// and write, **zeroed** (D3D12 commits zeroed memory; Vulkan does not
    /// promise it, so the mapping is cleared here: host copies of title
    /// memory are read where nothing was written).
    pub fn shared_buffer(&self, size: u64) -> Result<HostBuffer<D>> {
        let b = self.committed(Kind::Shared, size, HOST_USAGE)?;
        if let Some(p) = b.mapped() {
            // SAFETY: a live mapping of at least `size.max(1)` bytes.
            unsafe { std::ptr::write_bytes(p, 0, size.max(1) as usize) };
        }
        Ok(b)
    }

    /// `Host::shared_scratch`: as [`Memory::shared_buffer`] for a taker
    /// that writes every byte it later reads: a piece of a heap of ours, not
    /// zeroed; committed (zeroed) where none can be placed.
    pub fn shared_scratch(&self, size: u64) -> Result<HostBuffer<D>> {
        match self.pools.buffer(Kind::Shared, size, HOST_USAGE) {
            Some(p) => Ok(HostBuffer::Pooled(p)),
            None => self.shared_buffer(size),
        }
    }

    /// An upload buffer the CPU fills (placed where it fits).
    pub fn upload(&self, size: u64) -> Result<HostBuffer<D>> {
        let usage = BufferUsage::COPY_SRC | BufferUsage::STORAGE;
        match self.pools.buffer(Kind::Upload, size, usage) {
            Some(p) => Ok(HostBuffer::Pooled(p)),
            None => self.committed(Kind::Upload, size, usage),
        }
    }

    /// A read-back buffer a copy fills (placed where it fits).
    pub fn readback(&self, size: u64) -> Result<HostBuffer<D>> {
        let usage = BufferUsage::COPY_DST;
        match self.pools.buffer(Kind::ReadBack, size, usage) {
            Some(p) => Ok(HostBuffer::Pooled(p)),
            None => self.committed(Kind::ReadBack, size, usage),
        }
    }

    /// A card buffer shaders write, placed where it fits (its taker writes
    /// every byte it reads: not zeroed).
    pub fn card_scratch(&self, size: u64, usage: BufferUsage) -> Result<HostBuffer<D>> {
        match self.pools.buffer(Kind::Card, size, usage) {
            Some(p) => Ok(HostBuffer::Pooled(p)),
            None => self.committed(Kind::Card, size, usage),
        }
    }

    /// `Host::card_mapped_buffer(_as)`: card memory the CPU maps
    /// (write-combined: write it, never read it) and shaders read, and with
    /// `uav` also write. `None` where the device has no such memory
    /// ([`larp_rhi::Caps::gpu_upload`]); the layer then uses upload memory,
    /// as on D3D12 without GPU_UPLOAD (the NVAPI CVV path is D3D12-only).
    /// Committed, as today's.
    pub fn card_mapped_buffer(&self, size: u64, uav: bool) -> Option<HostBuffer<D>> {
        if !self.dev.caps().gpu_upload {
            return None;
        }
        let mut usage = BufferUsage::COPY_SRC
            | BufferUsage::COPY_DST
            | BufferUsage::VERTEX
            | BufferUsage::INDEX
            | BufferUsage::UNIFORM;
        if uav {
            usage |= BufferUsage::STORAGE;
        }
        let size = size.max(1);
        let buffer = self
            .dev
            .create_buffer(
                &BufferDesc {
                    size,
                    usage,
                    mem: MemKind::GpuUpload,
                },
                Placement::Committed,
            )
            .ok()?;
        let mapped = Some(self.dev.mapped(&buffer)?);
        Some(HostBuffer::Committed {
            buffer,
            mapped,
            size,
        })
    }
}

/// A host copy of title memory (`shadow.rs`'s buffer): zeroed shared
/// memory, mapped, and its address for root views and the BDA window.
pub struct Shadow<D: Device> {
    pub buffer: HostBuffer<D>,
    pub title_address: u64,
    pub size: u64,
    pub gpu: u64,
}

impl<D: Device> Shadow<D> {
    pub fn new(mem: &Memory<D>, title_address: u64, size: u64) -> Result<Self> {
        let buffer = mem.shared_buffer(size)?;
        let gpu = mem.dev.device_address(buffer.buffer());
        Ok(Shadow {
            buffer,
            title_address,
            size,
            gpu,
        })
    }

    /// Brings `bytes` of title memory at `title_address + at` into the copy
    /// (the CPU side of a shadow refresh).
    pub fn write(&self, at: u64, bytes: &[u8]) {
        assert!(
            at + bytes.len() as u64 <= self.size,
            "shadow write past its end"
        );
        let p = self.buffer.mapped().expect("shadows are mapped");
        // SAFETY: inside the mapping (checked above).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.add(at as usize), bytes.len()) };
    }

    /// What the card wrote into the copy (shadow write-back to title memory).
    pub fn read(&self, at: u64, out: &mut [u8]) {
        assert!(
            at + out.len() as u64 <= self.size,
            "shadow read past its end"
        );
        let p = self.buffer.mapped().expect("shadows are mapped");
        // SAFETY: inside the mapping (checked above).
        unsafe { std::ptr::copy_nonoverlapping(p.add(at as usize), out.as_mut_ptr(), out.len()) };
    }

    /// GPU address of title address `va` (inside the copy).
    pub fn address_of(&self, va: u64) -> Option<u64> {
        (va >= self.title_address && va < self.title_address + self.size)
            .then(|| self.gpu + (va - self.title_address))
    }
}

/// A read-back copy in flight (`copyback/readbacks.rs`): bytes are read
/// once the timeline reaches `value`. The RHI keeps read-back buffers mapped
/// for their life, so `Map`/`Unmap` pairs become plain reads.
pub struct ReadBack<D: Device> {
    pub buffer: HostBuffer<D>,
    pub size: u64,
    pub value: u64,
}

impl<D: Device> ReadBack<D> {
    /// The bytes, if the copy has finished on `timeline`.
    pub fn bytes(&self, dev: &D, timeline: &D::Timeline) -> Option<Vec<u8>> {
        if dev.timeline_value(timeline) < self.value {
            return None;
        }
        let p = self.buffer.mapped()?;
        let mut out = vec![0; self.size as usize];
        // SAFETY: a live mapping of `size` bytes the card no longer writes.
        unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
        Some(out)
    }
}
