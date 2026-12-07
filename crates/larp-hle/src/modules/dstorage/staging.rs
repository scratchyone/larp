//! Bounded thread-local staging buffer pool for DirectStorage requests.
//!
//! Eliminates per-request `vec![0; size]` heap allocations, zero-fill memsets,
//! and OS page-fault / `VirtualAlloc` churn during plain file reads, Zlib
//! inflation, and BCPack decompression, while keeping retained memory strictly
//! bounded per slot, per worker thread, and globally across all workers.

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Maximum number of reusable buffers retained per worker thread (a single
/// Zlib+BCPack request holds at most two staging buffers concurrently: the
/// compressed source and the inflated intermediate).
const MAX_SLOTS_PER_THREAD: usize = 2;

/// Maximum capacity retained for any single pooled buffer (16 MiB). Larger
/// outlier requests are freed immediately on drop instead of staying resident.
const MAX_SLOT_BYTES: usize = 16 << 20;

/// Maximum total capacity retained across a single thread's local slots (24 MiB).
const MAX_THREAD_BYTES: usize = 24 << 20;

/// Hard global cap on pooled staging memory across all worker threads (64 MiB).
const MAX_GLOBAL_BYTES: usize = 64 << 20;

/// Total bytes currently accounted for by parked buffers plus live reservations.
static GLOBAL_RETAINED: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct ThreadPool {
    slots: Vec<Vec<u8>>,
    total_cap: usize,
}

impl ThreadPool {
    /// Pops the smallest parked buffer with `capacity >= size`, or else the
    /// largest parked buffer to grow in place, or `None` if the pool is empty.
    fn pop_best(&mut self, size: usize) -> Option<Vec<u8>> {
        if self.slots.is_empty() {
            return None;
        }
        let mut best_fit: Option<(usize, usize)> = None;
        let mut largest: (usize, usize) = (0, self.slots[0].capacity());
        for (i, v) in self.slots.iter().enumerate() {
            let cap = v.capacity();
            if cap >= size && best_fit.is_none_or(|(_, best_cap)| cap < best_cap) {
                best_fit = Some((i, cap));
            }
            if cap > largest.1 {
                largest = (i, cap);
            }
        }
        let idx = best_fit.map_or(largest.0, |(i, _)| i);
        let buf = self.slots.swap_remove(idx);
        self.total_cap -= buf.capacity();
        Some(buf)
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        if self.total_cap > 0 {
            GLOBAL_RETAINED.fetch_sub(self.total_cap, Ordering::Relaxed);
            self.total_cap = 0;
        }
    }
}

thread_local! {
    static POOL: RefCell<ThreadPool> = RefCell::new(ThreadPool::default());
}

fn try_reserve_global(delta: usize) -> bool {
    if delta == 0 {
        return true;
    }
    let mut cur = GLOBAL_RETAINED.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(delta) else {
            return false;
        };
        if next > MAX_GLOBAL_BYTES {
            return false;
        }
        match GLOBAL_RETAINED.compare_exchange_weak(
            cur,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

/// An owned staging buffer checked out from the current thread's bounded pool.
///
/// The backing `Vec<u8>` retains its initialized high-water length across
/// checkouts so repeat requests of `<= high_water` perform zero heap
/// allocations, zero OS page faults, and zero zero-fill memsets. Returning the
/// buffer to the pool on drop is automatic, including on early error returns.
pub(super) struct StagingBuf {
    buf: Vec<u8>,
    len: usize,
    /// Bytes already counted in `GLOBAL_RETAINED` for this buffer (0 for a
    /// freshly allocated buffer, or its capacity when popped from `POOL`).
    reserved: usize,
}

impl StagingBuf {
    /// Checks out a staging buffer with visible length `size`.
    ///
    /// Callers must overwrite the slice (or [`Self::truncate`] to the written
    /// prefix) before exposing its bytes.
    pub(super) fn acquire(size: usize) -> Self {
        if size == 0 {
            return Self {
                buf: Vec::new(),
                len: 0,
                reserved: 0,
            };
        }
        let popped = POOL.try_with(|p| p.borrow_mut().pop_best(size)).ok().flatten();
        match popped {
            Some(mut buf) => {
                let reserved = buf.capacity();
                if buf.len() < size {
                    buf.resize(size, 0);
                }
                Self {
                    buf,
                    len: size,
                    reserved,
                }
            }
            None => Self {
                buf: vec![0u8; size],
                len: size,
                reserved: 0,
            },
        }
    }

    /// Shrinks the visible slice length without discarding initialized backing
    /// memory.
    pub(super) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

impl Deref for StagingBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl DerefMut for StagingBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buf[..self.len]
    }
}

impl AsRef<[u8]> for StagingBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl Drop for StagingBuf {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        let cap = buf.capacity();
        let reserved = self.reserved;
        self.reserved = 0;

        if cap == 0 || cap > MAX_SLOT_BYTES {
            if reserved > 0 {
                GLOBAL_RETAINED.fetch_sub(reserved, Ordering::Relaxed);
            }
            return;
        }

        let parked = POOL.try_with(|p| {
            let mut pool = p.borrow_mut();
            if pool.slots.len() >= MAX_SLOTS_PER_THREAD
                || pool.total_cap.saturating_add(cap) > MAX_THREAD_BYTES
            {
                return false;
            }
            if cap == reserved {
                // Fast path: unchanged capacity, zero atomic traffic.
                pool.total_cap += cap;
                pool.slots.push(buf);
                return true;
            }
            if cap > reserved {
                if !try_reserve_global(cap - reserved) {
                    return false;
                }
            } else {
                GLOBAL_RETAINED.fetch_sub(reserved - cap, Ordering::Relaxed);
            }
            pool.total_cap += cap;
            pool.slots.push(buf);
            true
        });

        if !matches!(parked, Ok(true)) && reserved > 0 {
            GLOBAL_RETAINED.fetch_sub(reserved, Ordering::Relaxed);
        }
    }
}

/// Source bytes for a compressed DirectStorage request: either borrowed
/// directly from title memory or backed by a pooled staging buffer.
pub(super) enum SourceBuf {
    Borrowed(&'static [u8]),
    Pooled(StagingBuf),
}

impl Deref for SourceBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Pooled(b) => b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_backing_allocation_without_reallocating() {
        let ptr1 = {
            let mut b = StagingBuf::acquire(64 << 10);
            assert_eq!(b.len(), 64 << 10);
            b[0] = 0xAB;
            b.as_ptr() as usize
        };
        let ptr2 = {
            let mut b = StagingBuf::acquire(32 << 10);
            assert_eq!(b.len(), 32 << 10);
            b.truncate(1234);
            assert_eq!(b.len(), 1234);
            b.as_ptr() as usize
        };
        assert_eq!(ptr1, ptr2, "second checkout should reuse the same allocation");
    }

    #[test]
    fn holds_two_concurrent_buffers_and_reuses_both() {
        let (p1, p2) = {
            let a = StagingBuf::acquire(16 << 10);
            let b = StagingBuf::acquire(64 << 10);
            assert_ne!(a.as_ptr(), b.as_ptr());
            (a.as_ptr() as usize, b.as_ptr() as usize)
        };
        // Best-fit picks the 16 KiB slot for 8 KiB and 64 KiB slot for 48 KiB.
        let a2 = StagingBuf::acquire(8 << 10);
        let b2 = StagingBuf::acquire(48 << 10);
        assert_eq!(a2.as_ptr() as usize, p1);
        assert_eq!(b2.as_ptr() as usize, p2);
    }

    #[test]
    fn oversized_buffer_is_not_retained() {
        let before = POOL.with(|p| p.borrow().total_cap);
        {
            let big = StagingBuf::acquire(MAX_SLOT_BYTES + 4096);
            assert_eq!(big.len(), MAX_SLOT_BYTES + 4096);
        }
        let after = POOL.with(|p| p.borrow().total_cap);
        assert_eq!(after, before, "oversized buffers must not be retained in the pool");
    }

    #[test]
    fn thread_exit_releases_global_accounting() {
        let handle = std::thread::spawn(|| {
            let a = StagingBuf::acquire(256 << 10);
            let b = StagingBuf::acquire(512 << 10);
            drop((a, b));
            assert!(GLOBAL_RETAINED.load(Ordering::Relaxed) >= (768 << 10));
        });
        handle.join().unwrap();
        // Verify another thread can still allocate up to the global cap without leaks.
        let h2 = std::thread::spawn(|| {
            let mut bufs = Vec::new();
            for _ in 0..2 {
                bufs.push(StagingBuf::acquire(4 << 20));
            }
            drop(bufs);
            POOL.with(|p| assert!(p.borrow().total_cap <= MAX_THREAD_BYTES));
        });
        h2.join().unwrap();
    }

    #[test]
    fn global_cap_bounds_total_retained_across_threads() {
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(6));
        let mut handles = Vec::new();
        for _ in 0..6 {
            let b = barrier.clone();
            handles.push(std::thread::spawn(move || {
                // Each thread tries to retain 16 MiB (6 * 16 = 96 MiB > 64 MiB global cap).
                let buf = StagingBuf::acquire(16 << 20);
                drop(buf);
                b.wait();
                assert!(
                    GLOBAL_RETAINED.load(Ordering::Relaxed) <= MAX_GLOBAL_BYTES,
                    "global retained bytes exceeded cap"
                );
                b.wait();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn source_buf_derefs_for_borrowed_and_pooled() {
        static DATA: [u8; 4] = [1, 2, 3, 4];
        let borrowed = SourceBuf::Borrowed(&DATA);
        assert_eq!(&*borrowed, &DATA);
        let mut s = StagingBuf::acquire(4);
        s.copy_from_slice(&DATA);
        let pooled = SourceBuf::Pooled(s);
        assert_eq!(&*pooled, &DATA);
    }
}
