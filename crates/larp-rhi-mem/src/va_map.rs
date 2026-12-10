//! Host GPU addresses to buffers (P5's part of the P3 seam, HOME-3062
//! 2026-12-10): the layer names memory by D3D12 GPU virtual address (root
//! views, `GetGPUVirtualAddress` of shadows, pieces, read-backs). On the
//! Vulkan host each such range is a buffer of ours, and a root view or a
//! copy needs it as `(buffer, offset)` or as the buffer's device address
//! plus the offset.
//!
//! Ranges may overlap: placed resources over the same heap bytes share
//! addresses on D3D12 (`heaps.rs`, `Host::uav_buffer_from`). An address
//! resolves to the most recently registered range that holds it, which is
//! the resource the layer made last over those bytes: the one it names.
//! Nothing guesses: an address in no range resolves to `None`, and the
//! caller counts a skip.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

/// A registered range, given back to [`VaMap::forget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Token {
    start: u64,
    seq: u64,
}

struct Range<B> {
    len: u64,
    target: Arc<B>,
    /// The target's own address (its device address on Vulkan), so
    /// `address + (va - start)` is the same byte.
    address: u64,
}

struct Inner<B> {
    ranges: BTreeMap<Token, Range<B>>,
    next: u64,
    /// The longest range ever registered: how far below an address a
    /// holding range can start.
    longest: u64,
}

pub struct VaMap<B> {
    inner: RwLock<Inner<B>>,
}

impl<B> Default for VaMap<B> {
    fn default() -> Self {
        VaMap {
            inner: RwLock::new(Inner {
                ranges: BTreeMap::new(),
                next: 0,
                longest: 0,
            }),
        }
    }
}

impl<B> VaMap<B> {
    pub fn new() -> Self {
        Self::default()
    }

    /// `len` bytes from host address `start` are `target`'s, starting at its
    /// own address `address`.
    pub fn register(&self, start: u64, len: u64, target: Arc<B>, address: u64) -> Token {
        let mut i = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let token = Token { start, seq: i.next };
        i.next += 1;
        i.longest = i.longest.max(len);
        i.ranges.insert(
            token,
            Range {
                len,
                target,
                address,
            },
        );
        token
    }

    /// The range is gone (its resource was released).
    pub fn forget(&self, token: Token) -> bool {
        self.inner
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .ranges
            .remove(&token)
            .is_some()
    }

    fn find<T>(&self, va: u64, f: impl FnOnce(&Range<B>, u64) -> T) -> Option<T> {
        let i = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let lowest = va.saturating_sub(i.longest);
        let hi = Token {
            start: va,
            seq: u64::MAX,
        };
        let lo = Token {
            start: lowest,
            seq: 0,
        };
        // Latest registration wins among holders: scan holders, keep the
        // highest seq.
        let mut best: Option<(&Token, &Range<B>)> = None;
        for (t, r) in i.ranges.range(lo..=hi) {
            if va - t.start < r.len && best.is_none_or(|(b, _)| t.seq > b.seq) {
                best = Some((t, r));
            }
        }
        best.map(|(t, r)| f(r, va - t.start))
    }

    /// The buffer holding `va` and the offset of `va` in it.
    pub fn resolve(&self, va: u64) -> Option<(Arc<B>, u64)> {
        self.find(va, |r, off| (r.target.clone(), off))
    }

    /// `va` as the target's address (a Vulkan device address).
    pub fn address(&self, va: u64) -> Option<u64> {
        self.find(va, |r, off| r.address + off)
    }

    /// `len` bytes from `va` lie in one range: the buffer and offset.
    pub fn resolve_span(&self, va: u64, len: u64) -> Option<(Arc<B>, u64)> {
        self.find(va, |r, off| {
            (off.checked_add(len)? <= r.len).then(|| (r.target.clone(), off))
        })
        .flatten()
    }

    pub fn len(&self) -> usize {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .ranges
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_latest_holder_and_nothing_outside() {
        let m: VaMap<&'static str> = VaMap::new();
        let a = m.register(0x1000_0000, 0x10000, Arc::new("a"), 0xa000_0000);
        let _b = m.register(0x1000_8000, 0x1000, Arc::new("b"), 0xb000_0000);
        assert_eq!(
            m.resolve(0x1000_0010).map(|(b, o)| (*b, o)),
            Some(("a", 0x10))
        );
        // b was registered later over a's bytes: it wins where it lies.
        assert_eq!(m.resolve(0x1000_8004).map(|(b, o)| (*b, o)), Some(("b", 4)));
        assert_eq!(m.address(0x1000_8004), Some(0xb000_0004));
        assert_eq!(
            m.resolve(0x1000_9000).map(|(b, o)| (*b, o)),
            Some(("a", 0x9000))
        );
        assert_eq!(m.resolve(0x0fff_ffff), None);
        assert_eq!(m.resolve(0x1001_0000), None);
        assert_eq!(
            m.resolve_span(0x1000_fff0, 0x10).map(|(b, o)| (*b, o)),
            Some(("a", 0xfff0))
        );
        assert!(m.resolve_span(0x1000_fff0, 0x11).is_none());
        assert!(m.forget(a));
        assert!(!m.forget(a));
        assert_eq!(m.resolve(0x1000_0010), None);
        assert_eq!(m.resolve(0x1000_8000).map(|(b, _)| *b), Some("b"));
    }

    #[test]
    fn short_range_far_below_a_long_one_is_not_a_holder() {
        let m: VaMap<u32> = VaMap::new();
        m.register(0, 0x100, Arc::new(1), 0);
        m.register(0x10_0000, 0x10_0000, Arc::new(2), 0x5000);
        assert_eq!(
            m.resolve(0x1f_ffff).map(|(b, o)| (*b, o)),
            Some((2, 0xf_ffff))
        );
        assert_eq!(m.resolve(0x200), None);
        assert_eq!(m.address(0x10_0010), Some(0x5010));
    }
}
