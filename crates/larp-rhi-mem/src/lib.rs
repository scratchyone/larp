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
    /// Zeroing of card memory ([`Memory::zero`]): a zeroed source, the
    /// timeline its copies signal and the next value.
    zero: std::sync::Mutex<Option<ZeroState<D>>>,
}

struct ZeroState<D: Device> {
    source: D::Buffer,
    timeline: Arc<D::Timeline>,
    next: u64,
    /// Lists in flight with the value that frees them.
    lists: Vec<(u64, D::List)>,
}

/// Bytes of the zeroed source card memory is cleared from.
const ZERO_SOURCE: u64 = 4 << 20;

/// A card buffer that is zero once `timeline` reaches `value` (D3D12's
/// committed memory is zero at creation; Vulkan's is not, so the first use
/// waits on this).
pub struct Zeroed<D: Device> {
    buffer: Option<D::Buffer>,
    dev: Arc<D>,
    pub timeline: Arc<D::Timeline>,
    pub value: u64,
}

impl<D: Device> Zeroed<D> {
    pub fn buffer(&self) -> &D::Buffer {
        self.buffer.as_ref().expect("live")
    }
    /// The buffer, its timeline and value: the caller now keeps it alive
    /// until the value is reached (the layer's `retire` rule).
    pub fn into_parts(mut self) -> (D::Buffer, Arc<D::Timeline>, u64) {
        let b = self.buffer.take().expect("live");
        (b, self.timeline.clone(), self.value)
    }
}

/// Usage every host buffer of ours carries: copies both ways and raw
/// shader access (D3D12's buffers allow all three with
/// ALLOW_UNORDERED_ACCESS).
pub const HOST_USAGE: BufferUsage =
    BufferUsage(BufferUsage::COPY_SRC.0 | BufferUsage::COPY_DST.0 | BufferUsage::STORAGE.0);

impl<D: Device> Memory<D> {
    pub fn new(dev: Arc<D>) -> Self {
        let pools = Pools::new(dev.clone());
        Memory {
            dev,
            pools,
            zero: std::sync::Mutex::new(None),
        }
    }

    pub fn with_pools(pools: Arc<Pools<D>>) -> Self {
        Memory {
            dev: pools.device().clone(),
            pools,
            zero: std::sync::Mutex::new(None),
        }
    }

    /// Zeroes `size` bytes of `buffer` at `offset` on the card (copies from
    /// a zeroed source, on the copy queue where there is one): returns the
    /// timeline and value after which they are zero. The RHI has no fill
    /// command; copies work on every backend.
    pub fn zero(
        &self,
        buffer: &D::Buffer,
        offset: u64,
        size: u64,
    ) -> Result<(Arc<D::Timeline>, u64)> {
        use larp_rhi::{CommandList, QueueKind};
<<<<<<< HEAD
        let mut z = self.zero.lock().unwrap_or_else(|e| e.into_inner());
        if z.is_none() {
            let source = self.dev.create_buffer(
                &BufferDesc {
                    size: ZERO_SOURCE,
                    usage: BufferUsage::COPY_SRC,
                    mem: MemKind::Upload,
                },
                Placement::Committed,
            )?;
            let p = self
                .dev
                .mapped(&source)
                .ok_or_else(|| anyhow::anyhow!("zero source not mapped"))?;
            // SAFETY: a live mapping of ZERO_SOURCE bytes.
            unsafe { std::ptr::write_bytes(p, 0, ZERO_SOURCE as usize) };
            *z = Some(ZeroState {
                source,
                timeline: Arc::new(self.dev.create_timeline(0)?),
                next: 1,
                lists: Vec::new(),
            });
        }
=======
        self.zero_timeline()?;
        let mut z = self.zero.lock().unwrap_or_else(|e| e.into_inner());
>>>>>>> b8932fa7
        let z = z.as_mut().expect("made above");
        let queue = if self.dev.caps().queues[QueueKind::Copy as usize] {
            QueueKind::Copy
        } else {
            QueueKind::Graphics
        };
        let done = self.dev.timeline_value(&z.timeline);
        let mut list = match z.lists.iter().position(|(v, _)| *v <= done) {
            Some(i) => z.lists.swap_remove(i).1,
            None => self.dev.create_list(queue)?,
        };
        list.begin()?;
        let mut at = 0;
        while at < size {
            let n = (size - at).min(ZERO_SOURCE);
            list.copy_buffer(&z.source, 0, buffer, offset + at, n);
            at += n;
        }
        list.end()?;
        let v = z.next;
        z.next += 1;
        self.dev.submit(queue, &[&list], &[], &[(&z.timeline, v)])?;
        z.lists.push((v, list));
        Ok((z.timeline.clone(), v))
    }

    /// `Host::uav_buffer`: a committed card buffer shaders write and
    /// indirect execution reads, zero once [`Zeroed::value`] is reached.
    pub fn uav_buffer(&self, size: u64) -> Result<Zeroed<D>> {
        let size = size.max(1).next_multiple_of(4);
        let usage = HOST_USAGE | BufferUsage::INDIRECT;
        let buffer = self.dev.create_buffer(
            &BufferDesc {
                size,
                usage,
                mem: MemKind::Device,
            },
            Placement::Committed,
        )?;
        self.dev
            .set_buffer_residency(&buffer, larp_rhi::Residency::Elevated);
<<<<<<< HEAD
        let (timeline, value) = self.zero(&buffer, 0, size)?;
=======
        // The RHI hands out committed device buffers zeroed already (as
        // D3D12 does; larp-rhi a2739bf7), so there is nothing to wait for.
        let timeline = self.zero_timeline()?;
>>>>>>> b8932fa7
        Ok(Zeroed {
            buffer: Some(buffer),
            dev: self.dev.clone(),
            timeline,
<<<<<<< HEAD
            value,
        })
    }

=======
            value: 0,
        })
    }

    /// The timeline [`Memory::zero`] signals, with its zeroed source (made
    /// on first use).
    fn zero_timeline(&self) -> Result<Arc<D::Timeline>> {
        let mut z = self.zero.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(z) = z.as_ref() {
            return Ok(z.timeline.clone());
        }
        let source = self.dev.create_buffer(
            &BufferDesc {
                size: ZERO_SOURCE,
                usage: BufferUsage::COPY_SRC,
                mem: MemKind::Upload,
            },
            Placement::Committed,
        )?;
        let p = self
            .dev
            .mapped(&source)
            .ok_or_else(|| anyhow::anyhow!("zero source not mapped"))?;
        // SAFETY: a live mapping of ZERO_SOURCE bytes.
        unsafe { std::ptr::write_bytes(p, 0, ZERO_SOURCE as usize) };
        let timeline = Arc::new(self.dev.create_timeline(0)?);
        *z = Some(ZeroState {
            source,
            timeline: timeline.clone(),
            next: 1,
            lists: Vec::new(),
        });
        Ok(timeline)
    }

>>>>>>> b8932fa7
    /// `Host::owned_title_buffer`: a card buffer for title memory the GPU
    /// owns, committed (zero) or placed at `placement` (not zeroed, as
    /// D3D12's placed resources are not).
    pub fn owned_title_buffer(
        &self,
        size: u64,
        placement: Option<(&D::Heap, u64)>,
    ) -> Result<HostBufferOrZeroed<D>> {
        let desc = BufferDesc {
            size: size.max(1),
            usage: HOST_USAGE | BufferUsage::INDIRECT,
            mem: MemKind::Device,
        };
        Ok(match placement {
            Some((heap, at)) => HostBufferOrZeroed::Placed(
                self.dev.create_buffer(&desc, Placement::Placed(heap, at))?,
            ),
            None => HostBufferOrZeroed::Zeroed(self.uav_buffer(size)?),
        })
    }

    /// `Host::uav_buffer_in_heap`: a card heap of `lead + size` bytes of
    /// its own, zero, with a buffer over its bytes from `lead` on; further
    /// buffers over the same bytes come from [`Memory::uav_buffer_from`].
    pub fn uav_buffer_in_heap(&self, size: u64, lead: u64) -> Result<(Zeroed<D>, D::Heap)> {
        let heap = self.dev.create_heap(&larp_rhi::HeapDesc {
            size: lead + size,
            mem: MemKind::Device,
            usage: larp_rhi::HeapUse::Buffers,
        })?;
        self.dev
            .set_heap_residency(&heap, larp_rhi::Residency::Elevated);
        let whole = self.uav_buffer_from(&heap, 0, lead + size)?;
        let (timeline, value) = self.zero(&whole, 0, lead + size)?;
        let buffer = self.uav_buffer_from(&heap, lead, size)?;
        // The zeroing copy names `whole`: it lives until the copy has run.
        let _ = self.dev.wait_timeline(&timeline, value, 20_000);
        drop(whole);
        Ok((
            Zeroed {
                buffer: Some(buffer),
                dev: self.dev.clone(),
                timeline,
                value,
            },
            heap,
        ))
    }

    /// `Host::uav_buffer_from`: a buffer of `size` bytes over `heap`'s
    /// bytes from `from` (a multiple of 64 KiB).
    pub fn uav_buffer_from(&self, heap: &D::Heap, from: u64, size: u64) -> Result<D::Buffer> {
        let desc = BufferDesc {
            size: size.max(1),
            usage: HOST_USAGE | BufferUsage::INDIRECT,
            mem: MemKind::Device,
        };
        self.dev.create_buffer(&desc, Placement::Placed(heap, from))
    }

    fn committed(&self, kind: Kind, size: u64, usage: BufferUsage) -> Result<HostBuffer<D>> {
        let (mem, _) = kind.memory();
        let size = size.max(1);
        let buffer = self
            .dev
            .create_buffer(&BufferDesc { size, usage, mem }, Placement::Committed)?;
        // As residency.rs: system-memory buffers Low, card buffers Elevated.
        let residency = if kind.mapped() {
            larp_rhi::Residency::Low
        } else {
            larp_rhi::Residency::Elevated
        };
        self.dev.set_buffer_residency(&buffer, residency);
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
        self.dev
            .set_buffer_residency(&buffer, larp_rhi::Residency::Elevated);
        let mapped = Some(self.dev.mapped(&buffer)?);
        Some(HostBuffer::Committed {
            buffer,
            mapped,
            size,
        })
    }
}

impl<D: Device> Drop for Memory<D> {
    /// Zeroing copies in flight name their lists and the zero source: wait
    /// for the last before they go.
    fn drop(&mut self) {
        if let Some(z) = self
            .zero
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let _ = self.dev.wait_timeline(&z.timeline, z.next - 1, 20_000);
        }
    }
}

impl<D: Device> Drop for Zeroed<D> {
    /// The zeroing copy names the buffer: a buffer dropped before it has run
    /// (an early return) waits for it, never freeing memory under a copy.
    fn drop(&mut self) {
        if self.buffer.is_some() && self.dev.timeline_value(&self.timeline) < self.value {
            let _ = self.dev.wait_timeline(&self.timeline, self.value, 20_000);
        }
    }
}

/// What [`Memory::owned_title_buffer`] makes.
pub enum HostBufferOrZeroed<D: Device> {
    Placed(D::Buffer),
    Zeroed(Zeroed<D>),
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
