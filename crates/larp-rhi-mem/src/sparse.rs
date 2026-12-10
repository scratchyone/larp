//! Reserved buffers whose memory follows their use (port of
//! `larp-gpu/src/sparse.rs` onto the RHI: `CreateReservedResource` +
//! `UpdateTileMappings` become `Placement::Reserved` + `Device::bind_sparse`,
//! which is `vkQueueBindSparse` on Vulkan).
//!
//! The rules are D3D12's module's: a buffer's range is its whole size; card
//! memory is bound chunk by chunk, a chunk being whole 64 KiB tiles from a
//! piece of a heap of ours ([`crate::pool::Tiles`], kind `Card`). What uses
//! bytes holds a [`Span`]: each chunk it touches counts one more user, and a
//! chunk with no memory takes its piece at the call (so a want of memory is
//! known where work can still be refused). A chunk is unmapped, taken (piece
//! held, bind not yet sent) or mapped. A taken chunk whose users go to none
//! gives its piece back at once; a mapped one with no user for [`IDLE_US`] is
//! unbound at a later [`SparseSet::send`]. A buffer that ends unbinds its
//! mapped chunks at the next send, and their pieces go back only once that
//! send's work has finished ([`Sent`]).
//!
//! **What Vulkan changes.** `UpdateTileMappings` is ordered in its queue like
<<<<<<< HEAD
//! any command list. `vkQueueBindSparse` is not: a sparse bind batch is
//! ordered against command buffers only by semaphores, even on the same
//! queue. So every send signals a timeline value ([`Sent::value`]), and
//! every submission after it that may touch the buffers must wait on it.
//! The layer's D3D12 path keeps its implicit queue order; the wait costs it
//! nothing on the RHI's D3D12 backend either.
=======
//! any command list. `vkQueueBindSparse` by itself is not, so larp-rhi
//! orders sparse binds on their queue through an order timeline (2c7f666a,
//! HOME-3124 H2). Each send here still signals a
//! timeline value ([`Sent::value`]) for submissions on other queues, or for a
//! layer that wants the dependency spelled out; waiting on it is cheap.
>>>>>>> b8932fa7

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Result, bail};
use larp_rhi::{BufferDesc, BufferUsage, Device, MemKind, Placement, QueueKind, SparseBind};

use crate::pool::{Kind, Pools, STEP, Tiles};

/// D3D12's tile.
pub const TILE: u64 = 64 << 10;
/// How long a mapped chunk stands with no user before it is unbound, in µs.
pub const IDLE_US: u64 = 2_000_000;

/// What a buffer is for, for the counts (`sparse::Class`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum Class {
    Positions = 0,
    Structures = 1,
    Geometry = 2,
}
const CLASSES: usize = 3;

/// Round a non-empty byte width up to whole chunks without overflowing.
pub fn round_up_to_chunk(size: u64, chunk: u64) -> Option<u64> {
    if chunk == 0 {
        return None;
    }
    let size = size.max(1);
    let remainder = size % chunk;
    if remainder == 0 {
        Some(size)
    } else {
        size.checked_add(chunk - remainder)
    }
}

/// The chunks `len` bytes at `at` touch (one byte for `len` 0), clamped to
/// the width; `None` past the end.
pub fn span_chunks(width: u64, chunk: u64, at: u64, len: u64) -> Option<(u32, u32)> {
    if chunk == 0 || at >= width {
        return None;
    }
    let end = at.saturating_add(len.max(1)).min(width);
    Some(((at / chunk) as u32, ((end - 1) / chunk) as u32))
}

struct Chunk<D: Device> {
    users: u32,
    tiles: Tiles<D>,
    mapped: bool,
    idle_at: Option<u64>,
}

struct Entry<D: Device> {
    buffer: Arc<D::Buffer>,
    chunk: u64,
    width: u64,
    class: Class,
    chunks: BTreeMap<u32, Chunk<D>>,
    dead: bool,
}

struct Registry<D: Device> {
    buffers: BTreeMap<u64, Entry<D>>,
    next: u64,
    to_map: BTreeSet<(u64, u32)>,
    idle: VecDeque<(u64, u64, u32)>,
    dead: Vec<u64>,
}

/// Per class: buffers alive, bytes reserved, bytes held (chunks taken or
/// mapped), chunks mapped, spans refused; since the start: maps, unmaps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub buffers: u64,
    pub reserved: u64,
    pub held: u64,
    pub mapped: u64,
    pub refused: u64,
    pub maps: u64,
    pub unmaps: u64,
}

/// Every reserved buffer of one device, and their pending binds.
pub struct SparseSet<D: Device> {
    pools: Arc<Pools<D>>,
    reg: Mutex<Registry<D>>,
    pending: AtomicBool,
    counts: Mutex<[Counts; CLASSES]>,
    clock: Clock,
}

/// Microseconds on a monotonic clock (the layer's `host::now_us`).
pub type Clock = Box<dyn Fn() -> u64 + Send + Sync>;

fn now_us() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
}

/// A reserved buffer, bound where it is used. Its memory goes when the
/// last holder (the owner and every [`Span`]) drops it.
pub struct Sparse<D: Device> {
    set: Arc<SparseSet<D>>,
    id: u64,
    buffer: Arc<D::Buffer>,
    width: u64,
    chunk: u64,
    class: Class,
}

/// Chunks `first..=last` of a [`Sparse`] in use: bound from the next send
/// on, and not unbound while held.
pub struct Span<D: Device> {
    sparse: Arc<Sparse<D>>,
    first: u32,
    last: u32,
}

/// What a [`SparseSet::send`] put on the queue: the timeline value every
/// later submission touching these buffers waits on, and what to drop once
/// the submission behind it has finished (the layer's `retire`): pieces
/// unbound, buffers ended. Buffers drop before pieces.
pub struct Sent<D: Device> {
    pub value: Option<u64>,
    pub ended: Vec<Arc<D::Buffer>>,
    pub back: Vec<Tiles<D>>,
    pub maps: usize,
    pub unmaps: usize,
}

impl<D: Device> SparseSet<D> {
    pub fn new(pools: Arc<Pools<D>>) -> Arc<Self> {
        Self::with_clock(pools, Box::new(now_us))
    }

    pub fn with_clock(pools: Arc<Pools<D>>, clock: Clock) -> Arc<Self> {
        Arc::new(SparseSet {
            clock,
            pools,
            reg: Mutex::new(Registry {
                buffers: BTreeMap::new(),
                next: 1,
                to_map: BTreeSet::new(),
                idle: VecDeque::new(),
                dead: Vec::new(),
            }),
            pending: AtomicBool::new(false),
            counts: Mutex::new([Counts::default(); CLASSES]),
        })
    }

    fn reg(&self) -> MutexGuard<'_, Registry<D>> {
        self.reg.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn count(&self, class: Class, f: impl FnOnce(&mut Counts)) {
        f(&mut self.counts.lock().unwrap_or_else(|e| e.into_inner())[class as usize]);
    }

    pub fn counts(&self, class: Class) -> Counts {
        self.counts.lock().unwrap_or_else(|e| e.into_inner())[class as usize]
    }

    /// A reserved buffer of `size` bytes in chunks of `chunk` (whole tiles).
    /// `None` where the device has no sparse buffers or the creation fails:
    /// the caller makes the buffer whole, as on D3D12 below tier 1.
    pub fn buffer(
        self: &Arc<Self>,
        class: Class,
        size: u64,
        chunk: u64,
        usage: BufferUsage,
    ) -> Option<Arc<Sparse<D>>> {
        let dev = self.pools.device();
        let caps = dev.caps();
        if !caps.sparse_buffers
            || chunk == 0
            || !chunk.is_multiple_of(TILE)
            || !chunk.is_multiple_of(caps.sparse_granule.max(1))
        {
            return None;
        }
        let width = round_up_to_chunk(size, chunk)?;
        let buffer = dev
            .create_buffer(
                &BufferDesc {
                    size: width,
                    usage,
                    mem: MemKind::Device,
                },
                Placement::Reserved,
            )
            .ok()?;
        let buffer = Arc::new(buffer);
        let id = {
            let mut r = self.reg();
            let id = r.next;
            r.next += 1;
            r.buffers.insert(
                id,
                Entry {
                    buffer: buffer.clone(),
                    chunk,
                    width,
                    class,
                    chunks: BTreeMap::new(),
                    dead: false,
                },
            );
            id
        };
        self.count(class, |c| {
            c.buffers += 1;
            c.reserved += width;
        });
        Some(Arc::new(Sparse {
            set: self.clone(),
            id,
            buffer,
            width,
            chunk,
            class,
        }))
    }

    /// Chunks `first..=last` of `id` count a user less; one with none gives
    /// its piece back if not bound, else stands idle from `now`.
    fn release(&self, r: &mut Registry<D>, id: u64, first: u32, last: u32) {
        let now = (self.clock)();
        let Registry {
            buffers,
            to_map,
            idle,
            ..
        } = r;
        let Some(entry) = buffers.get_mut(&id) else {
            return;
        };
        for c in first..=last {
            let Some(k) = entry.chunks.get_mut(&c) else {
                continue;
            };
            k.users = k.users.saturating_sub(1);
            if k.users > 0 {
                continue;
            }
            if k.mapped {
                k.idle_at = Some(now);
                idle.push_back((now, id, c));
                self.pending.store(true, Ordering::Release);
            } else {
                entry.chunks.remove(&c);
                to_map.remove(&(id, c));
                let chunk = entry.chunk;
                self.count(entry.class, |n| n.held -= chunk);
            }
        }
    }

    /// The pending binds, ahead of the lists of the submission being
    /// prepared (`sparse::send`): every taken chunk bound; every chunk idle
    /// for [`IDLE_US`], and every bound chunk of an ended
    /// buffer, unbound. Sent on `queue` as one bind batch per buffer, chained
    /// on `timeline`: each waits on the one before and signals `*next` (then
    /// advanced), so the last value covers them all.
    pub fn send(
        &self,
        queue: QueueKind,
        timeline: &D::Timeline,
        next: &mut u64,
        waits: &[(&D::Timeline, u64)],
    ) -> Result<Sent<D>> {
        let now = (self.clock)();
        let mut sent = Sent {
            value: None,
            ended: Vec::new(),
            back: Vec::new(),
            maps: 0,
            unmaps: 0,
        };
        if !self.pending.swap(false, Ordering::AcqRel) {
            return Ok(sent);
        }
        // Per buffer: (buffer, binds as (chunk index, Some(heap piece) | None)).
        type Op<'a, D> = (u32, Option<(&'a <D as Device>::Heap, u64)>);
        let mut r = self.reg();
        let Registry {
            buffers,
            to_map,
            idle,
            dead,
            ..
        } = &mut *r;
        // Unbinds first: pieces leaving go back only after this send.
        let mut unbind: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        while let Some(&(at, id, c)) = idle.front() {
            if at + IDLE_US > now {
                break;
            }
            idle.pop_front();
            let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else {
                continue;
            };
            if !e
                .chunks
                .get(&c)
                .is_some_and(|k| k.mapped && k.users == 0 && k.idle_at == Some(at))
            {
                continue;
            }
            if let Some(k) = e.chunks.remove(&c) {
                unbind.entry(id).or_default().push(c);
                sent.back.push(k.tiles);
                let chunk = e.chunk;
                self.count(e.class, |n| {
                    n.mapped -= 1;
                    n.unmaps += 1;
                    n.held -= chunk;
                });
            }
        }
        let mut ended_entries = Vec::new();
        for id in std::mem::take(dead) {
            let Some(mut e) = buffers.remove(&id) else {
                continue;
            };
            for (c, k) in std::mem::take(&mut e.chunks) {
                unbind.entry(id).or_default().push(c);
                sent.back.push(k.tiles);
                let chunk = e.chunk;
                self.count(e.class, |n| {
                    n.mapped -= 1;
                    n.unmaps += 1;
                    n.held -= chunk;
                });
            }
            let width = e.width;
            self.count(e.class, |n| {
                n.reserved -= width;
                n.buffers -= 1;
            });
            ended_entries.push((id, e));
        }
        let mut bind: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        for (id, c) in std::mem::take(to_map) {
            let Some(e) = buffers.get_mut(&id) else {
                continue;
            };
            let Some(k) = e.chunks.get_mut(&c) else {
                continue;
            };
            if k.mapped {
                continue;
            }
            k.mapped = true;
            bind.entry(id).or_default().push(c);
            self.count(e.class, |n| {
                n.mapped += 1;
                n.maps += 1;
            });
        }
        self.pending.store(
            !to_map.is_empty() || !idle.is_empty() || !dead.is_empty(),
            Ordering::Release,
        );

        let dev = self.pools.device();
        let mut prev: Option<u64> = None;
        let mut issue = |buffer: &D::Buffer, chunk: u64, ops: &[Op<'_, D>]| -> Result<()> {
            let binds: Vec<SparseBind<'_, D::Heap>> = ops
                .iter()
                .map(|&(c, memory)| SparseBind {
                    offset: c as u64 * chunk,
                    size: chunk,
                    memory,
                })
                .collect();
            let mut w: Vec<(&D::Timeline, u64)> = waits.to_vec();
            if let Some(p) = prev {
                w.push((timeline, p));
            }
            let v = *next;
            dev.bind_sparse(queue, buffer, &binds, &w, &[(timeline, v)])?;
            *next += 1;
            prev = Some(v);
            Ok(())
        };
        for (id, cs) in &unbind {
            let (buffer, chunk) = match buffers.get(id) {
                Some(e) => (&*e.buffer, e.chunk),
                None => match ended_entries.iter().find(|(i, _)| i == id) {
                    Some((_, e)) => (&*e.buffer, e.chunk),
                    None => continue,
                },
            };
            let ops: Vec<Op<'_, D>> = cs.iter().map(|&c| (c, None)).collect();
            issue(buffer, chunk, &ops)?;
            sent.unmaps += ops.len();
        }
        for (id, cs) in &bind {
            let Some(e) = buffers.get(id) else { continue };
            let ops: Vec<Op<'_, D>> = cs
                .iter()
                .filter_map(|c| {
                    e.chunks
                        .get(c)
                        .map(|k| (*c, Some((k.tiles.heap(), k.tiles.at()))))
                })
                .collect();
            issue(&e.buffer, e.chunk, &ops)?;
            sent.maps += ops.len();
        }
        sent.value = prev;
        sent.ended = ended_entries.into_iter().map(|(_, e)| e.buffer).collect();
        Ok(sent)
    }

    /// Whether a send has work.
    pub fn pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }
}

impl<D: Device> Sparse<D> {
    pub fn buffer(&self) -> &D::Buffer {
        &self.buffer
    }
    pub fn width(&self) -> u64 {
        self.width
    }
    pub fn chunk(&self) -> u64 {
        self.chunk
    }

    /// A span of the `len` bytes at `at`: every chunk they touch counts a
    /// user more, and one with no memory takes a piece now. `None` where a
    /// piece cannot be had (nothing is taken) or past the end.
    pub fn span(self: &Arc<Self>, at: u64, len: u64) -> Option<Span<D>> {
        let (first, last) = span_chunks(self.width, self.chunk, at, len)?;
        let set = &self.set;
        let mut r = set.reg();
        let Registry {
            buffers, to_map, ..
        } = &mut *r;
        let entry = buffers.get_mut(&self.id)?;
        for c in first..=last {
            if let Some(k) = entry.chunks.get_mut(&c) {
                k.users += 1;
                k.idle_at = None;
                continue;
            }
            match set.pools.tiles(Kind::Card, self.chunk) {
                Some(tiles) => {
                    entry.chunks.insert(
                        c,
                        Chunk {
                            users: 1,
                            tiles,
                            mapped: false,
                            idle_at: None,
                        },
                    );
                    to_map.insert((self.id, c));
                    set.count(self.class, |n| n.held += self.chunk);
                }
                None => {
                    if c > first {
                        set.release(&mut r, self.id, first, c - 1);
                    }
                    set.count(self.class, |n| n.refused += 1);
                    return None;
                }
            }
        }
        if !r.to_map.is_empty() {
            set.pending.store(true, Ordering::Release);
        }
        Some(Span {
            sparse: self.clone(),
            first,
            last,
        })
    }
}

impl<D: Device> Drop for Sparse<D> {
    /// Chunks not bound give their pieces back now; bound ones are unbound
    /// at the next send, and the buffer goes then (with [`Sent::ended`]).
    fn drop(&mut self) {
        let set = &self.set;
        let mut r = set.reg();
        let Some(entry) = r.buffers.get_mut(&self.id) else {
            return;
        };
        let before = entry.chunks.len() as u64;
        entry.chunks.retain(|_, k| k.mapped);
        let freed = before - entry.chunks.len() as u64;
        let (chunk, width, class) = (self.chunk, self.width, self.class);
        set.count(class, |n| n.held -= freed * chunk);
        if entry.chunks.is_empty() {
            r.buffers.remove(&self.id);
            set.count(class, |n| {
                n.reserved -= width;
                n.buffers -= 1;
            });
        } else {
            entry.dead = true;
            r.dead.push(self.id);
            set.pending.store(true, Ordering::Release);
        }
    }
}

impl<D: Device> Span<D> {
    /// Its buffer, first and last chunk.
    pub fn chunks(&self) -> (u32, u32) {
        (self.first, self.last)
    }
}

impl<D: Device> Drop for Span<D> {
    fn drop(&mut self) {
        let s = &self.sparse;
        s.set.release(&mut s.set.reg(), s.id, self.first, self.last);
    }
}

/// Checks a bind's ranges as both backends need them: on the device's
/// granule and inside the buffer.
pub fn check_binds<H>(binds: &[SparseBind<'_, H>], width: u64, granule: u64) -> Result<()> {
    for b in binds {
        if b.offset % granule != 0 || b.size % granule != 0 || b.offset + b.size > width {
            bail!(
                "bind {:#x}+{:#x} off the {granule:#x} granule or past {width:#x}",
                b.offset,
                b.size
            );
        }
    }
    Ok(())
}

const _: () = assert!(TILE == STEP);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_nonempty_width_without_overflow() {
        assert_eq!(round_up_to_chunk(0, 4), Some(4));
        assert_eq!(round_up_to_chunk(4, 4), Some(4));
        assert_eq!(round_up_to_chunk(5, 4), Some(8));
        assert_eq!(round_up_to_chunk(u64::MAX, 4), None);
        assert_eq!(round_up_to_chunk(1, 0), None);
    }

    #[test]
    fn span_uses_one_byte_for_zero_length_and_clamps_to_width() {
        assert_eq!(span_chunks(16, 4, 3, 0), Some((0, 0)));
        assert_eq!(span_chunks(16, 4, 3, 2), Some((0, 1)));
        assert_eq!(span_chunks(16, 4, 12, 100), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 16, 1), None);
    }

    #[test]
    fn overflowing_span_end_saturates_at_buffer_end() {
        assert_eq!(span_chunks(16, 4, 15, u64::MAX), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 8, u64::MAX), Some((2, 3)));
    }
}
