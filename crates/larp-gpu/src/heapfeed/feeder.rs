//! The direct feed's writer. An announcement does not write the card
//! buffer itself: it marks the heap's 256-byte blocks it covers dirty, one
//! atomic OR a 64-block word, on the announcing thread. A feeder thread
//! writes marked blocks from title memory into the mapped card buffer,
//! whole, and each host submission writes what is still marked before its
//! lists go ([`Feeder::flush`]), so the title's threads never wait on the
//! PCIe bus or on each other.
//!
//! The words are split into [`PARTS`] partitions (word `w` in `w % PARTS`),
//! each written by one thread at a time under its lock. A block's bit is
//! cleared before its bytes are read, so an announcement after that marks
//! it again, and the partition's next writer, which comes after this one,
//! reads the newer bytes: the newest read of a block lands last.
//!
//! The card's own ranges are cut out when blocks are written, under their
//! read lock ([`super::CARDS_OWN`]), as the copies cut them under the
//! feed's lock: a flip that makes a range the card's waits for bytes already
//! cut for it.
use super::*;

/// Writes `len` bytes from `src` (cached memory of ours) into the mapped
/// card buffer at `dst` (write-combined card memory through the BAR) without
/// ever reading `dst`: one `rep movsb`, as `take` writes it in place
/// (`crate::safecopy`), which on windy's Zen 4 streams the BAR faster than
/// 64-byte non-temporal stores (bar-probe on windy, 2026-12-10: 19.6 against
/// 14.8 GB/s for a frame's 9,300 pieces of 3.2 KB). The caller fences
/// ([`store_fence`]) before its partition's lock goes. Counted with its
/// time (`super::BAR`).
///
/// # Safety
/// `dst..dst + len` is mapped writable memory, `src..src + len` readable.
#[cfg(not(test))]
unsafe fn stream(dst: *mut u8, src: *const u8, len: usize) {
    let started = std::time::Instant::now();
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the caller's ranges.
    unsafe {
        std::arch::asm!("rep movsb", inout("rdi") dst => _, inout("rsi") src => _, inout("rcx") len => _, options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: the caller's ranges.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, len)
    };
    super::count(super::BAR, len as u64);
    super::count(super::BAR + 1, started.elapsed().as_nanos() as u64);
}

/// Bytes a dirty bit covers: 256.
const SHIFT: u32 = 8;
/// Partitions of the words, one writer each at a time.
const PARTS: usize = 8;

pub(super) struct Feeder {
    /// The heap's range in title memory, and the mapping's address of its
    /// first byte.
    hs: usize,
    he: usize,
    base: usize,
    /// The card's own ranges ([`super::CARDS_OWN`]; a test passes its own).
    cards: &'static std::sync::RwLock<Vec<(usize, usize)>>,
    dirty: Box<[AtomicU64]>,
    locks: [Mutex<()>; PARTS],
    /// Words marked from clean and not yet claimed. A claim can run ahead of
    /// the mark's count for a moment, so it may dip below zero.
    pending: std::sync::atomic::AtomicIsize,
    sleeping: AtomicBool,
    thread: OnceLock<std::thread::Thread>,
    /// Blocks written since the verifier last took them ([`Feeder::take_seen`]),
    /// with `LARP_FEED_VERIFY` only.
    seen: Option<Box<[AtomicU64]>>,
    /// What the feeder last wrote of each byte, with `LARP_FEED_DELTA`
    /// (`super::Delta`): the bytes of word `w`'s blocks are touched only under
    /// partition `w % PARTS`'s lock.
    mirror: usize,
    delta: super::Delta,
    /// Blocks the guard held back from the feeder (`super::writable`): the
    /// next flush writes or spills them.
    held: Box<[AtomicU64]>,
    /// The guard's test for the block at a title address, and the flush's
    /// way with a held-back piece (`super::writable`, `super::spill`; a test
    /// passes its own).
    writable: fn(usize, bool) -> bool,
    spill: fn(usize, usize),
}

// SAFETY: `mirror` is a leaked allocation of the heap's length, each block of
// it read and written only under its partition's lock.
unsafe impl Sync for Feeder {}
// SAFETY: as above.
unsafe impl Send for Feeder {}

static FEEDER: OnceLock<Feeder> = OnceLock::new();

pub(super) fn get() -> Option<&'static Feeder> {
    FEEDER.get()
}

/// The feeder over the heap `[hs, he)` mapped at `base`, made before the
/// direct feed is published ([`fill_direct`] stores [`DIRECT`] after this),
/// so every announcement the direct feed takes marks. Its thread, when it
/// can be made; without it each submission writes all that is marked.
pub(super) fn start(hs: usize, he: usize, base: usize) {
    let mut f = Feeder::new(hs, he, base, &CARDS_OWN);
    if super::verify_asked() {
        f.seen = Some((0..f.dirty.len()).map(|_| AtomicU64::new(0)).collect());
    }
    f.delta = super::delta_mode();
    if super::guard_on() {
        f.writable = super::writable;
        f.spill = super::spill;
    }
    if f.delta != super::Delta::Off {
        let mut m = vec![0u8; he - hs].into_boxed_slice();
        take(hs, m.as_mut_ptr(), he - hs);
        f.mirror = Box::leak(m).as_mut_ptr() as usize;
    }
    if FEEDER.set(f).is_err() {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-heapfeeder".into()).spawn(|| {
        if let Some(f) = FEEDER.get() {
            let _ = f.thread.set(std::thread::current());
            f.run();
        }
    });
    if spawned.is_err() {
        tracing::warn!("the fed graphics heap: the feeder's thread could not be made; submissions write the announced blocks");
    }
}

impl Feeder {
    fn new(hs: usize, he: usize, base: usize, cards: &'static std::sync::RwLock<Vec<(usize, usize)>>) -> Feeder {
        Feeder {
            hs,
            he,
            base,
            cards,
            dirty: (0..(he - hs).div_ceil(1 << SHIFT).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            locks: [const { Mutex::new(()) }; PARTS],
            pending: std::sync::atomic::AtomicIsize::new(0),
            sleeping: AtomicBool::new(false),
            thread: OnceLock::new(),
            seen: None,
            mirror: 0,
            delta: super::Delta::Off,
            held: (0..(he - hs).div_ceil(1 << SHIFT).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            writable: |_, _| true,
            spill: |_, _| {},
        }
    }

    /// The announcement: title bytes `[from, to)`, inside the heap, changed.
    pub(super) fn mark(&self, from: usize, to: usize) {
        let (mut blk, last) = ((from - self.hs) >> SHIFT, (to - 1 - self.hs) >> SHIFT);
        while blk <= last {
            let w = blk / 64;
            let lo = blk % 64;
            let hi = (last - w * 64).min(63);
            let n = hi - lo + 1;
            let mask = if n == 64 { !0 } else { ((1u64 << n) - 1) << lo };
            // Always the read-modify-write, never a load first: the title's
            // stores before it must be visible to whoever clears the bit
            // and reads them (a load would let them sit in the store buffer).
            if self.dirty[w].fetch_or(mask, Ordering::SeqCst) == 0 {
                self.pending.fetch_add(1, Ordering::SeqCst);
                if self.sleeping.swap(false, Ordering::SeqCst) {
                    if let Some(t) = self.thread.get() {
                        t.unpark();
                    }
                }
            }
            blk = w * 64 + hi + 1;
        }
    }

    /// Partition `p`'s marked blocks written; its lock held by the caller.
    /// Whether it found any.
    fn pass_locked(&self, p: usize, flushing: bool) -> bool {
        let mut any = false;
        let mut w = p;
        while w < self.dirty.len() {
            let held = flushing && self.held[w].load(Ordering::Relaxed) != 0;
            if self.dirty[w].load(Ordering::Relaxed) != 0 || held {
                let mut bits = self.dirty[w].swap(0, Ordering::SeqCst);
                if bits != 0 {
                    self.pending.fetch_sub(1, Ordering::SeqCst);
                    any = true;
                }
                if held {
                    bits |= self.held[w].swap(0, Ordering::SeqCst);
                    any = true;
                }
                // Held over the cut and the writes, as an announcement held
                // it before ([`super::CARDS_OWN`]).
                let own = self.cards.read().unwrap_or_else(|e| e.into_inner());
                let (mut wrote, mut cut) = (0u64, 0u64);
                // The guard: the blocks that may not be written straight
                // now. The feeder holds them back for the flush; the flush
                // spills them (their bytes now, copied ahead of its lists).
                let mut kept_back = 0u64;
                let mut b0 = bits;
                while b0 != 0 {
                    let i = b0.trailing_zeros() as usize;
                    b0 &= b0 - 1;
                    let at = (self.hs + ((w * 64 + i) << SHIFT)).min(self.he);
                    if !(self.writable)(at, flushing) {
                        kept_back |= 1 << i;
                    }
                }
                if kept_back != 0 {
                    bits &= !kept_back;
                    if flushing {
                        let mut k = kept_back;
                        while k != 0 {
                            let lo = k.trailing_zeros() as usize;
                            let run = (k >> lo).trailing_ones() as usize;
                            k &= if run == 64 { 0 } else { !(((1u64 << run) - 1) << lo) };
                            let a = (self.hs + ((w * 64 + lo) << SHIFT)).min(self.he);
                            let b = (self.hs + ((w * 64 + lo + run) << SHIFT)).min(self.he);
                            for (x, y) in outside(a, b, &own) {
                                (self.spill)(x, y);
                            }
                        }
                    } else {
                        self.held[w].fetch_or(kept_back, Ordering::SeqCst);
                        count(super::GUARD + 3, u64::from(kept_back.count_ones()));
                    }
                }
                while bits != 0 {
                    let lo = bits.trailing_zeros() as usize;
                    let run = (bits >> lo).trailing_ones() as usize;
                    bits &= if run == 64 { 0 } else { !(((1u64 << run) - 1) << lo) };
                    let a = (self.hs + ((w * 64 + lo) << SHIFT)).min(self.he);
                    let b = (self.hs + ((w * 64 + lo + run) << SHIFT)).min(self.he);
                    let mut kept = 0;
                    for (x, y) in outside(a, b, &own) {
                        let dst = (self.base + (x - self.hs)) as *mut u8;
                        // Tests: read, wait a little, then write, to widen the window
                        // in which an older read could land after a newer one.
                        #[cfg(test)]
                        {
                            let mut read = vec![0u8; y - x];
                            take(x, read.as_mut_ptr(), y - x);
                            if (w ^ x) & 3 == 0 {
                                for _ in 0..2000 {
                                    std::hint::spin_loop();
                                }
                                std::thread::yield_now();
                            }
                            // SAFETY: `[x, y)` lies in the heap the test's card buffer holds.
                            unsafe { std::ptr::copy_nonoverlapping(read.as_ptr(), dst, y - x) };
                        }
                        #[cfg(not(test))]
                        if self.mirror != 0 {
                            self.write_delta(x, y, dst);
                        } else {
                            let started = std::time::Instant::now();
                            take(x, dst, y - x);
                            super::count(super::BAR, (y - x) as u64);
                            super::count(super::BAR + 1, started.elapsed().as_nanos() as u64);
                        }
                        kept += y - x;
                    }
                    wrote += kept as u64;
                    cut += (b - a - kept) as u64;
                    if let Some(seen) = &self.seen {
                        let mask = if run == 64 { !0 } else { ((1u64 << run) - 1) << lo };
                        seen[w].fetch_or(mask, Ordering::SeqCst);
                    }
                }
                store_fence();
                drop(own);
                count(WRITTEN, 1);
                count(WRITTEN + 1, wrote);
                if cut > 0 {
                    count(REFUSED, 1);
                    count(REFUSED + 1, cut);
                }
            }
            w += PARTS;
        }
        any
    }

    /// Title bytes `[x, y)` into the card buffer at `dst`, against the
    /// mirror of what was written there last: 16-byte chunks compared,
    /// counted as changed at 16, 64 and 256 bytes (`super::DELTA`). With
    /// [`super::Delta::Write`] only the 64-byte lines that changed are
    /// written (and the mirror with them); with [`super::Delta::Stats`] all
    /// of it is, as without the mirror. Called under the block's partition
    /// lock.
    #[cfg(not(test))]
    fn write_delta(&self, x: usize, y: usize, dst: *mut u8) {
        let len = y - x;
        let mut fresh = [0u8; 4096];
        let mut done = 0;
        let (mut c16, mut c64, mut c256) = (0u64, 0u64, 0u64);
        // The 256-byte block (of the heap) being looked at, its bytes in this
        // piece, and whether any changed.
        let (mut blk, mut blk_len, mut blk_changed) = (usize::MAX, 0u64, false);
        while done < len {
            let n = (len - done).min(fresh.len());
            take(x + done, fresh.as_mut_ptr(), n);
            // SAFETY: the mirror holds the heap's range; `[x, y)` lies in it,
            // and its blocks are this partition's (see the field).
            let old = unsafe { std::slice::from_raw_parts_mut((self.mirror + (x + done - self.hs)) as *mut u8, n) };
            let mut line = 0;
            // Lines to write, joined while they touch: one streamed run each.
            let mut run: Option<usize> = None;
            let flush = |from: usize, to: usize, old: &mut [u8]| {
                // SAFETY: the mapped card buffer holds `[x, y)`; this
                // partition's writer alone writes these blocks.
                unsafe { stream(dst.add(done + from), fresh.as_ptr().add(from), to - from) };
                old[from..to].copy_from_slice(&fresh[from..to]);
                super::count(super::DELTA + 4, (to - from) as u64);
            };
            while line < n {
                let e = (line + 64).min(n);
                let mut changed_line = false;
                let mut c = line;
                while c < e {
                    let ce = (c + 16).min(e);
                    let here = (x + done + c - self.hs) >> SHIFT;
                    if here != blk {
                        if blk_changed {
                            c256 += blk_len;
                        }
                        (blk, blk_len, blk_changed) = (here, 0, false);
                    }
                    blk_len += (ce - c) as u64;
                    if fresh[c..ce] != old[c..ce] {
                        c16 += (ce - c) as u64;
                        changed_line = true;
                        blk_changed = true;
                    }
                    c = ce;
                }
                if changed_line {
                    c64 += (e - line) as u64;
                }
                if self.delta == super::Delta::Stats || changed_line {
                    run.get_or_insert(line);
                } else if let Some(from) = run.take() {
                    flush(from, line, old);
                }
                line = e;
            }
            if let Some(from) = run.take() {
                flush(from, n, old);
            }
            done += n;
        }
        if blk_changed {
            c256 += blk_len;
        }
        super::count(super::DELTA, len as u64);
        super::count(super::DELTA + 1, c16);
        super::count(super::DELTA + 2, c64);
        super::count(super::DELTA + 3, c256);
    }

    /// With `LARP_FEED_VERIFY`: the blocks written since the last call, one
    /// bit each in 32-bit words (word `i` covers blocks `32 i ..`), into
    /// `out`, cleared here. False without the verifier.
    pub(super) fn take_seen(&self, out: &mut [u32]) -> bool {
        let Some(seen) = &self.seen else { return false };
        for (i, w) in seen.iter().enumerate() {
            let v = if w.load(Ordering::Relaxed) != 0 { w.swap(0, Ordering::SeqCst) } else { 0 };
            if 2 * i + 1 < out.len() {
                out[2 * i] = v as u32;
                out[2 * i + 1] = (v >> 32) as u32;
            }
        }
        true
    }

    pub(super) fn words(&self) -> usize {
        self.dirty.len()
    }

    fn sweep(&self, flushing: bool) -> bool {
        let mut any = false;
        for (p, lock) in self.locks.iter().enumerate() {
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            any |= self.pass_locked(p, flushing);
        }
        any
    }

    fn run(&self) {
        loop {
            if self.pending.load(Ordering::SeqCst) > 0 {
                let busy = std::time::Instant::now();
                self.sweep(false);
                count(FEEDER_NS, busy.elapsed().as_nanos() as u64);
                continue;
            }
            self.sleeping.store(true, Ordering::SeqCst);
            if self.pending.load(Ordering::SeqCst) > 0 {
                self.sleeping.store(false, Ordering::SeqCst);
                continue;
            }
            std::thread::park_timeout(std::time::Duration::from_millis(5));
            self.sleeping.store(false, Ordering::SeqCst);
        }
    }

    /// Ahead of a host submission's lists: back once every block marked
    /// before it is in the card buffer. What is still marked it writes
    /// itself, partition by partition beside the feeder; with nothing marked
    /// it only waits for writes under way (each partition's lock taken once).
    pub(super) fn flush(&self) {
        let waited = std::time::Instant::now();
        count(FLUSHES, 1);
        // Every partition passed under its lock (writes under way waited
        // out), the blocks held back by the guard with the marked ones.
        if self.sweep(true) {
            count(FLUSHES + 1, 1);
            while self.sweep(true) {}
        }
        count(FLUSH_NS, waited.elapsed().as_nanos() as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU8;

    /// The card's own ranges for one test: its own lock, kept for the run.
    fn cards(ranges: Vec<(usize, usize)>) -> &'static std::sync::RwLock<Vec<(usize, usize)>> {
        Box::leak(Box::new(std::sync::RwLock::new(ranges)))
    }

    fn atomics(len: usize, value: impl Fn(usize) -> u8) -> Vec<AtomicU8> {
        (0..len).map(|i| AtomicU8::new(value(i))).collect()
    }

    /// Writers race over overlapping ranges of title memory, announcing what
    /// they wrote, beside two threads sweeping as the feeder does; after each
    /// flush the card buffer equals title memory everywhere: the newest bytes
    /// always land, never an older read after them.
    #[test]
    fn the_newest_bytes_land() {
        let len = 1 << 20;
        let title = atomics(len, |_| 0);
        let card = atomics(len, |_| 0);
        let f = Feeder::new(title.as_ptr() as usize, title.as_ptr() as usize + len, card.as_ptr() as usize, cards(Vec::new()));
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..2 {
                let (f, stop) = (&f, &stop);
                s.spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        f.sweep(false);
                        std::thread::yield_now();
                    }
                });
            }
            for round in 0..200u64 {
                std::thread::scope(|w| {
                    for t in 0..6u64 {
                        let (f, title) = (&f, &title);
                        w.spawn(move || {
                            let mut x = 0x9E37_79B9u64 ^ (round << 8) ^ (t + 1);
                            for i in 0..300u64 {
                                x ^= x << 13;
                                x ^= x >> 7;
                                x ^= x << 17;
                                let a = (x as usize) % (len - 4096);
                                let b = a + 1 + (x >> 32) as usize % 4095;
                                let v = ((t * 31 + i + round) % 255 + 1) as u8;
                                for byte in &title[a..b] {
                                    byte.store(v, Ordering::Relaxed);
                                }
                                f.mark(f.hs + a, f.hs + b);
                            }
                        });
                    }
                });
                f.flush();
                let wrong = (0..len).find(|&i| card[i].load(Ordering::Relaxed) != title[i].load(Ordering::Relaxed));
                if let Some(i) = wrong {
                    stop.store(true, Ordering::Relaxed);
                    panic!(
                        "byte {i}, round {round}: card {} title {}",
                        card[i].load(Ordering::Relaxed),
                        title[i].load(Ordering::Relaxed)
                    );
                }
            }
            stop.store(true, Ordering::Relaxed);
        });
    }

    /// Marks cover exactly the blocks the range meets, across words, and a
    /// flush clears them.
    #[test]
    fn marks_cover_the_blocks_met() {
        let len = 64 * 256 * 3;
        let title = atomics(len, |_| 1);
        let card = atomics(len, |_| 0);
        let f = Feeder::new(title.as_ptr() as usize, title.as_ptr() as usize + len, card.as_ptr() as usize, cards(Vec::new()));
        f.mark(f.hs + 255, f.hs + 257);
        assert_eq!(f.dirty[0].load(Ordering::Relaxed), 0b11);
        f.mark(f.hs + 63 * 256, f.hs + 65 * 256 + 1);
        assert_eq!(f.dirty[0].load(Ordering::Relaxed), 0b11 | 1 << 63);
        assert_eq!(f.dirty[1].load(Ordering::Relaxed), 0b11);
        assert_eq!(f.pending.load(Ordering::Relaxed), 2);
        f.flush();
        assert!(f.dirty.iter().all(|d| d.load(Ordering::Relaxed) == 0));
        assert_eq!(f.pending.load(Ordering::Relaxed), 0);
    }

    /// With no feeder thread, a submission's flush writes everything marked;
    /// the ranges the card owns are left as they are, though whole blocks
    /// around them are written.
    #[test]
    fn written_blocks_skip_the_cards_own_ranges() {
        let len = 4 * 64 * 256;
        let title = atomics(len, |i| (i % 251) as u8 + 1);
        let card = atomics(len, |_| 0xEE);
        let hs = title.as_ptr() as usize;
        // Inside a block, across a block boundary, across a word boundary.
        let owned = vec![(hs + 100, hs + 200), (hs + 1000, hs + 1100), (hs + 64 * 256 - 40, hs + 64 * 256 + 40)];
        let f = Feeder::new(hs, hs + len, card.as_ptr() as usize, cards(owned.clone()));
        f.mark(hs, hs + len);
        f.flush();
        for i in 0..len {
            let mine = owned.iter().any(|&(a, b)| (a - hs..b - hs).contains(&i));
            let got = card[i].load(Ordering::Relaxed);
            if mine {
                assert_eq!(got, 0xEE, "byte {i} is the card's and was written");
            } else {
                assert_eq!(got, title[i].load(Ordering::Relaxed), "byte {i} was not written");
            }
        }
    }

    /// Announcements over the whole heap and sweeps race with flips that
    /// make a range the card's: once a flip's write lock is let go (as
    /// [`cards_own`] does), no block is written into the range it owns, until
    /// the next flip gives it back.
    #[test]
    fn no_block_lands_in_a_range_while_the_card_owns_it() {
        let len = 3 * 64 * 256;
        let title = atomics(len, |i| (i % 251) as u8 + 1);
        let card = atomics(len, |_| 0);
        let hs = title.as_ptr() as usize;
        let own = cards(Vec::new());
        let f = Feeder::new(hs, hs + len, card.as_ptr() as usize, own);
        // The owned range: across a block and a word boundary.
        let (oa, ob) = (64 * 256 - 300, 64 * 256 + 300);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 0..4usize {
                let (f, stop) = (&f, &stop);
                s.spawn(move || {
                    let mut n = 0usize;
                    while !stop.load(Ordering::Relaxed) {
                        let (a, b) = if (n + t) % 2 == 0 { (hs, hs + len) } else { (hs + 128, hs + len - 8) };
                        f.mark(a, b);
                        if t < 2 {
                            f.sweep(false);
                        }
                        n += 1;
                    }
                });
            }
            let at = |i: usize| card[i].load(Ordering::Relaxed);
            for _ in 0..200 {
                // The flip: the range is the card's from here on.
                own.write().unwrap().clone_from(&vec![(hs + oa, hs + ob)]);
                // The card writes its own bytes (0 is never a title byte), and
                // they must stay while it owns them.
                for i in oa..ob {
                    card[i].store(0, Ordering::Relaxed);
                }
                for _ in 0..20 {
                    std::thread::yield_now();
                    if !(oa..ob).all(|i| at(i) == 0) {
                        stop.store(true, Ordering::Relaxed);
                        panic!("a block landed in a range the card owns");
                    }
                }
                // The next flip gives it back.
                own.write().unwrap().clear();
                std::thread::yield_now();
            }
            stop.store(true, Ordering::Relaxed);
        });
    }

    /// The guard (the hazard of reusing ring memory early): a block that a
    /// submission still in flight reads is never written straight. The
    /// title has refilled it for a later frame; the feeder holds it back,
    /// the flush spills it (its bytes then, for a copy ordered behind the
    /// reader) and leaves the card's bytes alone; once the reader has
    /// finished, a new announcement of it is written straight. Without the
    /// guard the feeder wrote the new bytes under the reader at once.
    #[test]
    fn a_block_an_unfinished_submission_reads_is_not_written_under_it() {
        static READER_DONE: AtomicBool = AtomicBool::new(false);
        static SPILLED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
        let len = 2 * 64 * 256;
        let title = atomics(len, |_| 1);
        let card = atomics(len, |_| 1);
        let hs = title.as_ptr() as usize;
        let mut f = Feeder::new(hs, hs + len, card.as_ptr() as usize, cards(Vec::new()));
        // Segment: the first 64 blocks, read by submission 7 (unfinished).
        let reader_block = hs + 3 * 256;
        f.writable = |at, _| READER_DONE.load(Ordering::SeqCst) || !in_first_segment(at);
        f.spill = |x, y| SPILLED.lock().unwrap().push((x, y));
        fn in_first_segment(at: usize) -> bool {
            FIRST.with(|v| {
                let (a, b) = *v.borrow();
                at >= a && at < b
            })
        }
        thread_local! { static FIRST: std::cell::RefCell<(usize, usize)> = const { std::cell::RefCell::new((0, 0)) }; }
        FIRST.with(|v| *v.borrow_mut() = (hs, hs + 64 * 256));
        // The title refills the block (and one outside the busy segment).
        for i in 3 * 256..4 * 256 {
            title[i].store(2, Ordering::Relaxed);
        }
        for i in 70 * 256..71 * 256 {
            title[i].store(3, Ordering::Relaxed);
        }
        f.mark(reader_block, reader_block + 256);
        f.mark(hs + 70 * 256, hs + 71 * 256);
        // The feeder's pass: the free block goes, the busy one is held.
        f.sweep(false);
        assert_eq!(card[70 * 256].load(Ordering::Relaxed), 3, "a block no reader holds is written straight");
        assert_eq!(card[3 * 256].load(Ordering::Relaxed), 1, "written under a submission still reading it");
        assert_eq!(f.held[0].load(Ordering::Relaxed), 1 << 3);
        // The flush: the busy block is spilled, not written.
        f.flush();
        assert_eq!(card[3 * 256].load(Ordering::Relaxed), 1, "the flush wrote under a submission still reading it");
        assert_eq!(*SPILLED.lock().unwrap(), vec![(reader_block, reader_block + 256)]);
        assert!(f.held.iter().all(|h| h.load(Ordering::Relaxed) == 0));
        // The reader finished: the next announcement is written straight.
        READER_DONE.store(true, Ordering::SeqCst);
        for i in 3 * 256..4 * 256 {
            title[i].store(4, Ordering::Relaxed);
        }
        f.mark(reader_block, reader_block + 256);
        f.flush();
        assert_eq!(card[3 * 256].load(Ordering::Relaxed), 4);
        assert_eq!(SPILLED.lock().unwrap().len(), 1);
    }

}
