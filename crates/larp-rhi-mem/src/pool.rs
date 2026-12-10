//! Host buffers cut from heaps of ours (port of `larp-gpu/src/heaps.rs` onto
//! the RHI).
//!
//! Same rules as the D3D12 module: a piece is whole multiples of 64 KiB
//! ([`STEP`]); it is taken from the fullest heap that has room, first fit in
//! it; a heap with every piece free is released unless it is its kind's one
//! spare; the heap is made with no lock held and installed afterwards in a
//! free number looked for again. What a piece holds when taken again is what
//! the buffer before it held, so only takers that write every byte they read
//! may use it (`heaps.rs`'s module comment lists them).
//!
//! What differs from D3D12: there a piece goes back through private data
//! the runtime releases with the buffer; here [`Pooled`] owns the buffer and
//! gives its piece back in `Drop`, after the buffer. The layer still drops a
//! buffer only once the submissions naming it have finished.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use larp_rhi::{BufferDesc, BufferUsage, Device, HeapDesc, HeapUse, MemKind, Placement};

/// What a piece is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`; a
/// whole number of sparse granules on every card we target).
pub const STEP: u64 = 64 << 10;
/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed by the caller, as before).
pub const HEAP: u64 = 128 << 20;
pub const MOST: u64 = 32 << 20;

/// Where a buffer's memory is and how it is reached (`heaps::Kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory, mapped for reading.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write.
    Shared = 3,
    /// Card memory backing 64 KiB tiles of reserved textures.
    TexTiles = 4,
}

pub const KINDS: usize = 5;

impl Kind {
    pub const ALL: [Kind; KINDS] = [
        Kind::Card,
        Kind::Upload,
        Kind::ReadBack,
        Kind::Shared,
        Kind::TexTiles,
    ];

    /// The RHI memory and heap use of this kind (as `heaps::take` picks
    /// the D3D12 heap properties).
    pub fn memory(self) -> (MemKind, HeapUse) {
        match self {
            Kind::Card => (MemKind::Device, HeapUse::Buffers),
            Kind::Upload => (MemKind::Upload, HeapUse::Buffers),
            Kind::ReadBack => (MemKind::Readback, HeapUse::Buffers),
            Kind::Shared => (MemKind::Shared, HeapUse::Buffers),
            Kind::TexTiles => (MemKind::Device, HeapUse::Textures),
        }
    }

    /// The CPU maps this kind's buffers.
    pub fn mapped(self) -> bool {
        matches!(self, Kind::Upload | Kind::ReadBack | Kind::Shared)
    }
}

/// The piece a buffer of `size` bytes takes (whole [`STEP`]s); `None` where
/// it is larger than `most` (the caller commits it).
pub fn piece_len(size: u64, most: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= most).then_some(len)
}

/// A heap's free pieces, apart from the heap (verbatim from `heaps.rs`).
#[derive(Debug)]
pub struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    pub fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first free piece at least `len` long: its offset and length.
    pub fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.pieces
            .iter()
            .find(|&(_, &n)| n >= len)
            .map(|(&at, &n)| (at, n))
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at`.
    pub fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    pub fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.pieces.get(&(at + len)) {
            self.pieces.remove(&(at + len));
            len += n;
        }
        self.pieces.insert(at, len);
    }

    pub fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

struct Heap<D: Device> {
    heap: Arc<D::Heap>,
    free: Free,
}

struct Pool<D: Device> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<D>>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
}

impl<D: Device> Default for Pool<D> {
    fn default() -> Self {
        Pool {
            heaps: Vec::new(),
            refused: false,
        }
    }
}

/// Counts, as `heaps::counts` gives them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub placed: u64,
    pub given_back: u64,
    pub heaps_made: u64,
    pub heaps_released: u64,
    /// Heaps alive per kind.
    pub heaps: [u64; KINDS],
}

/// The heaps of every kind on one device.
pub struct Pools<D: Device> {
    dev: Arc<D>,
    heap: u64,
    most: u64,
    pools: Mutex<[Pool<D>; KINDS]>,
    /// Placed, given back, heaps made, heaps released.
    count: [AtomicU64; 4],
}

impl<D: Device> Pools<D> {
    /// Heaps of [`HEAP`] bytes, pieces up to [`MOST`].
    pub fn new(dev: Arc<D>) -> Arc<Self> {
        Self::with_sizes(dev, HEAP, MOST)
    }

    /// Heaps of `heap` bytes (a multiple of [`STEP`]), pieces up to `most`.
    pub fn with_sizes(dev: Arc<D>, heap: u64, most: u64) -> Arc<Self> {
        assert!(heap.is_multiple_of(STEP) && most <= heap && most >= STEP);
        Arc::new(Pools {
            dev,
            heap,
            most,
            pools: Mutex::new(Default::default()),
            count: [const { AtomicU64::new(0) }; 4],
        })
    }

    pub fn device(&self) -> &Arc<D> {
        &self.dev
    }

    fn lock(&self) -> MutexGuard<'_, [Pool<D>; KINDS]> {
        self.pools.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A piece of `len` bytes of a heap of `kind`: the heap, its number and
    /// the offset (`heaps::take`).
    fn take(&self, kind: Kind, len: u64) -> Option<(Arc<D::Heap>, usize, u64)> {
        {
            let mut pools = self.lock();
            let pool = &mut pools[kind as usize];
            let fullest = pool
                .heaps
                .iter()
                .enumerate()
                .filter_map(|(i, h)| {
                    let h = h.as_ref()?;
                    let (at, n) = h.free.fit(len)?;
                    Some((h.free.bytes, i, at, n))
                })
                .min_by_key(|&(free, ..)| free);
            if let Some((_, i, at, n)) = fullest
                && let Some(h) = pool.heaps[i].as_mut()
            {
                h.free.take(at, n, len);
                return Some((h.heap.clone(), i, at));
            }
            if pool.refused {
                return None;
            }
        }
        let (mem, usage) = kind.memory();
        let made = self
            .dev
            .create_heap(&HeapDesc {
                size: self.heap,
                mem,
                usage,
            })
            .ok();
        let mut pools = self.lock();
        let pool = &mut pools[kind as usize];
        let Some(heap) = made else {
            pool.refused = true;
            return None;
        };
        self.count[2].fetch_add(1, Ordering::Relaxed);
        // As heaps.rs: card heaps Critical, system-memory heaps Low.
        let residency = if kind.mapped() {
            larp_rhi::Residency::Low
        } else {
            larp_rhi::Residency::Critical
        };
        self.dev.set_heap_residency(&heap, residency);
        let heap = Arc::new(heap);
        let entry = Heap {
            heap: heap.clone(),
            free: Free::first_taken(self.heap, len),
        };
        let number = match pool.heaps.iter().position(Option::is_none) {
            Some(i) => {
                pool.heaps[i] = Some(entry);
                i
            }
            None => {
                pool.heaps.push(Some(entry));
                pool.heaps.len() - 1
            }
        };
        Some((heap, number, 0))
    }

    /// A piece free again; a heap it leaves empty is released unless it is
    /// its kind's spare (`heaps::put_back`).
    fn put_back(&self, kind: usize, heap: usize, at: u64, len: u64) {
        let size = self.heap;
        let released = {
            let mut pools = self.lock();
            let pool = &mut pools[kind];
            let Some(Some(h)) = pool.heaps.get_mut(heap) else {
                return;
            };
            h.free.give_back(at, len);
            let other_empty = pool
                .heaps
                .iter()
                .enumerate()
                .any(|(i, h)| i != heap && h.as_ref().is_some_and(|h| h.free.empty(size)));
            if pool.heaps[heap]
                .as_ref()
                .is_some_and(|h| h.free.empty(size))
                && other_empty
            {
                pool.heaps[heap].take()
            } else {
                None
            }
        };
        if let Some(h) = released {
            self.count[3].fetch_add(1, Ordering::Relaxed);
            drop(h);
        }
    }

    /// A buffer of `size` bytes placed in a heap of `kind` (`heaps::buffer`).
    /// `None` where it is too large, the kind has no heaps, or the placement
    /// fails: the caller commits the buffer, as today.
    pub fn buffer(
        self: &Arc<Self>,
        kind: Kind,
        size: u64,
        usage: BufferUsage,
    ) -> Option<Pooled<D>> {
        if kind == Kind::TexTiles {
            return None;
        }
        let len = piece_len(size, self.most)?;
        let (mem, _) = kind.memory();
        let desc = BufferDesc {
            size: size.max(1),
            usage,
            mem,
        };
        let (_, align) = self.dev.buffer_footprint(&desc);
        if !STEP.is_multiple_of(align.max(1)) {
            return None;
        }
        let (heap, number, at) = self.take(kind, len)?;
        match self.dev.create_buffer(&desc, Placement::Placed(&heap, at)) {
            Ok(buffer) => {
                self.count[0].fetch_add(1, Ordering::Relaxed);
                let mapped = if kind.mapped() {
                    self.dev.mapped(&buffer)
                } else {
                    None
                };
                Some(Pooled {
                    buffer: Some(Arc::new(buffer)),
                    mapped,
                    piece: Piece {
                        pools: self.clone(),
                        heap,
                        kind,
                        number,
                        at,
                        len,
                    },
                })
            }
            Err(_) => {
                self.put_back(kind as usize, number, at, len);
                None
            }
        }
    }

    /// A piece of `len` bytes (whole [`STEP`]s) with no buffer in it: memory
    /// that tiles of a reserved resource are bound to (`heaps::tiles`).
    pub fn tiles(self: &Arc<Self>, kind: Kind, len: u64) -> Option<Tiles<D>> {
        if len == 0 || !len.is_multiple_of(STEP) || len > self.heap {
            return None;
        }
        let (heap, number, at) = self.take(kind, len)?;
        Some(Tiles {
            piece: Piece {
                pools: self.clone(),
                heap,
                kind,
                number,
                at,
                len,
            },
        })
    }

    pub fn counts(&self) -> Counts {
        let pools = self.lock();
        let mut heaps = [0; KINDS];
        for (i, p) in pools.iter().enumerate() {
            heaps[i] = p.heaps.iter().filter(|h| h.is_some()).count() as u64;
        }
        let c = |i: usize| self.count[i].load(Ordering::Relaxed);
        Counts {
            placed: c(0),
            given_back: c(1),
            heaps_made: c(2),
            heaps_released: c(3),
            heaps,
        }
    }

    /// Free bytes in each live heap of `kind`, by number.
    pub fn free_bytes(&self, kind: Kind) -> Vec<Option<u64>> {
        self.lock()[kind as usize]
            .heaps
            .iter()
            .map(|h| h.as_ref().map(|h| h.free.bytes))
            .collect()
    }
}

/// A taken piece; given back on drop.
struct Piece<D: Device> {
    pools: Arc<Pools<D>>,
    heap: Arc<D::Heap>,
    kind: Kind,
    number: usize,
    at: u64,
    len: u64,
}

impl<D: Device> Drop for Piece<D> {
    fn drop(&mut self) {
        self.pools
            .put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A buffer placed in a piece of a heap of ours. Dropping it destroys the
/// buffer, then gives the piece back.
pub struct Pooled<D: Device> {
    buffer: Option<Arc<D::Buffer>>,
    mapped: Option<*mut u8>,
    piece: Piece<D>,
}

// SAFETY: the mapping is of memory that lives as long as the buffer; the
// RHI's buffers and heaps are Send + Sync.
unsafe impl<D: Device> Send for Pooled<D> {}
// SAFETY: as above; writers through the pointer synchronise themselves.
unsafe impl<D: Device> Sync for Pooled<D> {}

impl<D: Device> Pooled<D> {
    pub fn buffer(&self) -> &D::Buffer {
        self.buffer.as_ref().expect("live")
    }
    /// The buffer, shared (a host handle's Vulkan arm). The piece goes back
    /// when this `Pooled` drops: drop it only once no other holder remains.
    pub fn shared(&self) -> Arc<D::Buffer> {
        self.buffer.clone().expect("live")
    }
    /// Its CPU mapping (upload, read-back and shared kinds).
    pub fn mapped(&self) -> Option<*mut u8> {
        self.mapped
    }
    pub fn kind(&self) -> Kind {
        self.piece.kind
    }
    /// Heap number and offset of its piece.
    pub fn place(&self) -> (usize, u64) {
        (self.piece.number, self.piece.at)
    }
    pub fn len(&self) -> u64 {
        self.piece.len
    }
    pub fn is_empty(&self) -> bool {
        false
    }
}

impl<D: Device> Drop for Pooled<D> {
    fn drop(&mut self) {
        drop(self.buffer.take());
        self.piece.pools.count[1].fetch_add(1, Ordering::Relaxed);
    }
}

/// A piece with no buffer in it: memory tiles are bound to.
pub struct Tiles<D: Device> {
    piece: Piece<D>,
}

impl<D: Device> Tiles<D> {
    pub fn heap(&self) -> &D::Heap {
        &self.piece.heap
    }
    pub fn at(&self) -> u64 {
        self.piece.at
    }
    pub fn len(&self) -> u64 {
        self.piece.len
    }
    pub fn is_empty(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_joins_neighbours() {
        let mut f = Free::first_taken(4 * STEP, STEP);
        assert_eq!(f.fit(STEP), Some((STEP, 3 * STEP)));
        f.take(STEP, 3 * STEP, STEP);
        f.take(2 * STEP, 2 * STEP, STEP);
        assert_eq!(f.bytes(), STEP);
        f.give_back(STEP, STEP);
        f.give_back(0, STEP);
        assert_eq!(f.fit(2 * STEP), Some((0, 2 * STEP)));
        f.give_back(2 * STEP, STEP);
        assert!(f.empty(4 * STEP));
        assert_eq!(f.fit(4 * STEP), Some((0, 4 * STEP)));
    }

    #[test]
    fn piece_len_steps() {
        assert_eq!(piece_len(0, MOST), Some(STEP));
        assert_eq!(piece_len(STEP + 1, MOST), Some(2 * STEP));
        assert_eq!(piece_len(MOST + 1, MOST), None);
    }
}
