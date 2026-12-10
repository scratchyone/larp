//! Timestamps on host lists: gpuprof's capture heap ([`Capture`], [`Slots`])
//! and cardzones' per-list heap ([`ListStamps`]), as `larp-gpu` takes them
//! on D3D12 (`gpuprof::Pool`/`Slots`, `cardzones::Stamps`), over the
//! larp-rhi boundary.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use larp_rhi::{BufferDesc, BufferUsage, CommandList, Device, MemKind, Placement, QueryKind, Result};

/// A query pool of timestamps and a read-back buffer that stays mapped.
struct Heap<D: Device> {
    pool: D::QueryPool,
    back: D::Buffer,
    at: *mut u64,
    /// Values in the read-back buffer.
    len: u32,
}

// SAFETY: `at` points into `back`, which the heap owns; the card writes it
// and the CPU reads it once a list that resolved into it ran.
unsafe impl<D: Device> Send for Heap<D> {}
unsafe impl<D: Device> Sync for Heap<D> {}

impl<D: Device> Heap<D> {
    fn new(dev: &D, queries: u32, values: u32) -> Result<Heap<D>> {
        let pool = dev.create_query_pool(QueryKind::Timestamp, queries)?;
        let back = dev.create_buffer(
            &BufferDesc { size: u64::from(values) * 8, usage: BufferUsage::COPY_DST, mem: MemKind::Readback },
            Placement::Committed,
        )?;
        let at = dev.mapped(&back).ok_or_else(|| anyhow::anyhow!("read-back buffer not mapped"))?;
        // A value of 0 is "not written": start from nothing.
        // SAFETY: `values` u64s, mapped.
        unsafe { std::ptr::write_bytes(at, 0, values as usize * 8) };
        Ok(Heap { pool, back, at: at.cast(), len: values })
    }

    fn value(&self, i: u32) -> u64 {
        assert!(i < self.len);
        // SAFETY: inside the mapped buffer; read once the list that resolved into it ran.
        unsafe { self.at.add(i as usize).read_volatile() }
    }

    fn clear(&self, first: u32, count: u32) {
        assert!(first + count <= self.len);
        // SAFETY: inside the mapped buffer; no list resolving into it is in flight.
        unsafe { std::ptr::write_bytes(self.at.add(first as usize), 0, count as usize) };
    }
}

/// gpuprof's timestamps of a capture: one pool of `stamps` handed to lists
/// `chunk` at a time, so a list's run of them stays whole for its resolve.
/// Made at the first capture and kept.
pub struct Capture<D: Device> {
    heap: Heap<D>,
    chunk: u32,
    /// The next free timestamp.
    next: AtomicU32,
    /// The capture a list's slots were taken for.
    generation: AtomicU64,
    /// Marks no timestamp was left for.
    dropped: AtomicU64,
    /// Valid bits of the graphics queue's values (gpuprof stamps the direct
    /// and compute queues; on Vulkan both report theirs, D3D12 says 64).
    mask: u64,
}

impl<D: Device> Capture<D> {
    pub fn new(dev: &D, stamps: u32, chunk: u32) -> Result<Capture<D>> {
        assert!(chunk > 0 && stamps % chunk == 0);
        let bits = dev.caps().timestamp_bits;
        let valid = bits[0].min(if dev.caps().queues[1] { bits[1] } else { 64 });
        Ok(Capture {
            heap: Heap::new(dev, stamps, stamps)?,
            chunk,
            next: AtomicU32::new(0),
            generation: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            mask: crate::clock::mask(valid),
        })
    }

    /// A new capture: every timestamp free and writable again, every value
    /// unwritten. Call only when no list of an earlier capture is in flight
    /// (gpuprof arms a capture only once the last one was read).
    pub fn begin(&self, dev: &D) -> u64 {
        let n = self.heap.len;
        dev.reset_queries_host(&self.heap.pool, 0, n);
        self.heap.clear(0, n);
        self.next.store(0, Relaxed);
        self.dropped.store(0, Relaxed);
        self.generation.fetch_add(1, Relaxed) + 1
    }

    /// Slots for a list whose first mark comes during the capture.
    pub fn open(&self) -> Slots {
        Slots { generation: self.generation.load(Relaxed), chunks: Vec::new() }
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Relaxed)
    }

    /// Room for timestamp `i` of `slots` (taking chunks of the pool); false
    /// when the pool is used up (the mark is counted as dropped).
    pub fn room(&self, slots: &mut Slots, i: u32) -> bool {
        while slots.chunks.len() as u32 * self.chunk <= i {
            let base = self.next.fetch_add(self.chunk, Relaxed);
            if base.saturating_add(self.chunk) > self.heap.len {
                self.dropped.fetch_add(1, Relaxed);
                return false;
            }
            slots.chunks.push(base);
        }
        true
    }

    fn slot(&self, slots: &Slots, i: u32) -> u32 {
        slots.chunks[(i / self.chunk) as usize] + i % self.chunk
    }

    /// Timestamp `i` of `slots` into the open `list` (after [`Capture::room`]).
    pub fn stamp(&self, list: &mut D::List, slots: &Slots, i: u32) {
        list.timestamp(&self.heap.pool, self.slot(slots, i));
    }

    /// The list's first `count` timestamps into the read-back buffer at their
    /// slots, chunk by chunk. Outside a render pass (Vulkan copies query
    /// results only there): gpuprof resolves at the list's close.
    pub fn resolve(&self, list: &mut D::List, slots: &Slots, count: u32) {
        for (c, &base) in slots.chunks.iter().enumerate() {
            let used = count.saturating_sub(c as u32 * self.chunk).min(self.chunk);
            if used == 0 {
                break;
            }
            list.resolve_queries(&self.heap.pool, base, used, &self.heap.back, u64::from(base) * 8);
        }
    }

    /// The first `count` values (masked to the valid bits) once the list ran;
    /// None if one was not written, or the slots are of an earlier capture.
    pub fn read(&self, slots: &Slots, count: u32) -> Option<Vec<u64>> {
        if slots.generation != self.generation.load(Relaxed) || slots.chunks.len() as u32 * self.chunk < count {
            return None;
        }
        let t: Vec<u64> = (0..count).map(|i| self.heap.value(self.slot(slots, i)) & self.mask).collect();
        t.iter().all(|&v| v != 0).then_some(t)
    }

    /// The single-stamp list gpuprof brackets the present with
    /// (`stamp_list`): timestamp `i` of `slots` and its resolve.
    pub fn stamp_alone(&self, list: &mut D::List, slots: &Slots, i: u32) {
        let slot = self.slot(slots, i);
        list.timestamp(&self.heap.pool, slot);
        list.resolve_queries(&self.heap.pool, slot, 1, &self.heap.back, u64::from(slot) * 8);
    }
}

/// A captured list's timestamps: its `i`-th is at `chunks[i / chunk] + i % chunk`.
#[derive(Debug, Default)]
pub struct Slots {
    generation: u64,
    chunks: Vec<u32>,
}

/// cardzones' timestamps of one list: one for each mark, the close's, and
/// the one a close that measures its read-back takes; read back into the
/// first half of a buffer, or the second half first when measured.
pub struct ListStamps<D: Device> {
    heap: Heap<D>,
    count: u32,
    mask: u64,
}

impl<D: Device> ListStamps<D> {
    /// For a list on `queue` taking up to `count` timestamps.
    pub fn new(dev: &D, queue: larp_rhi::QueueKind, count: u32) -> Result<ListStamps<D>> {
        Ok(ListStamps {
            heap: Heap::new(dev, count, count * 2)?,
            count,
            mask: crate::clock::mask(dev.caps().timestamp_bits[queue as usize]),
        })
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    /// At the list's start (outside any render pass): its queries writable
    /// again (Vulkan; nothing on D3D12), its values unwritten. The list's
    /// last flight must have landed.
    pub fn begin(&self, list: &mut D::List) {
        list.reset_queries(&self.heap.pool, 0, self.count);
        self.heap.clear(0, self.heap.len);
    }

    /// Mark `at` (`at < count`).
    pub fn mark(&self, list: &mut D::List, at: u32) {
        list.timestamp(&self.heap.pool, at);
    }

    /// The close, behind everything recorded (outside a render pass): the
    /// last timestamp at `marks`, and all of them into the buffer. A
    /// `probed` close resolves them into the second half first and takes
    /// one more timestamp behind that read-back, which the counted one
    /// then holds too (`cardzones::close_on`).
    pub fn close(&self, list: &mut D::List, marks: u32, probed: bool) {
        assert!(marks + 1 + u32::from(probed) <= self.count);
        list.timestamp(&self.heap.pool, marks);
        if probed {
            list.resolve_queries(&self.heap.pool, 0, marks + 1, &self.heap.back, u64::from(self.count) * 8);
            list.timestamp(&self.heap.pool, marks + 1);
        }
        list.resolve_queries(&self.heap.pool, 0, marks + 1 + u32::from(probed), &self.heap.back, 0);
    }

    /// The first `n` values after the list's flight landed (masked).
    pub fn read(&self, n: u32) -> Vec<u64> {
        (0..n).map(|i| self.heap.value(i) & self.mask).collect()
    }
}
