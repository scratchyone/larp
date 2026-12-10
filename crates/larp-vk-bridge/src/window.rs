//! The flat GPU address window: one range of title addresses that a single
//! buffer device address range stands for, at a constant offset
//! (`docs/vulkan-unified-memory-rfc.md` 3.1).
//!
//! A program's pointer is `title_va + va_base`; `va_base` is
//! `device_base - title_base` (wrapping). Only the parts of the window that
//! have memory bound behind them may be reached: a dispatch whose footprint
//! is not wholly bound runs on D3D12 instead.

use std::collections::BTreeMap;
use std::fmt;

/// A range of title addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Range {
    pub start: u64,
    pub len: u64,
}

impl Range {
    pub const fn new(start: u64, len: u64) -> Self {
        Self { start, len }
    }

    /// One past the last byte, `None` when the range wraps the address space.
    pub fn end(&self) -> Option<u64> {
        self.start.checked_add(self.len)
    }
}

/// Where a bound part of the window gets its memory from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Backing {
    /// The owner's number for the memory object (an imported D3D12 heap, or
    /// memory the bridge allocated).
    pub memory: u64,
    /// Byte offset of the bound range's first byte in that memory.
    pub offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WindowError {
    /// The granule is not a power of two, or the window is empty.
    BadShape { granule: u64, len: u64 },
    /// A range (or backing offset) not on the window's binding granule.
    Unaligned { range: Range, granule: u64 },
    /// A range that leaves the window.
    Outside { range: Range },
    /// A range that overlaps one already bound.
    Overlap { range: Range, bound: Range },
    /// Nothing is bound at that start.
    NotBound { start: u64 },
}

impl fmt::Display for WindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadShape { granule, len } => {
                write!(f, "window of {len:#x} bytes with granule {granule:#x}")
            }
            Self::Unaligned { range, granule } => {
                write!(
                    f,
                    "{:#x}+{:#x} is not on the {granule:#x} granule",
                    range.start, range.len
                )
            }
            Self::Outside { range } => {
                write!(f, "{:#x}+{:#x} leaves the window", range.start, range.len)
            }
            Self::Overlap { range, bound } => write!(
                f,
                "{:#x}+{:#x} overlaps {:#x}+{:#x}",
                range.start, range.len, bound.start, bound.len
            ),
            Self::NotBound { start } => write!(f, "nothing bound at {start:#x}"),
        }
    }
}

impl std::error::Error for WindowError {}

/// The window's bookkeeping: which title ranges have memory bound behind the
/// device address range, and the constant offset between the two.
#[derive(Debug, Clone)]
pub struct VaWindow {
    title_base: u64,
    len: u64,
    device_base: u64,
    granule: u64,
    /// Bound ranges by title start: length and backing.
    bound: BTreeMap<u64, (u64, Backing)>,
}

impl VaWindow {
    /// A window for title addresses `title_base..title_base + len`, standing
    /// at device address `device_base`, bound in pieces of `granule` bytes
    /// (the sparse buffer's alignment).
    pub fn new(
        title_base: u64,
        len: u64,
        device_base: u64,
        granule: u64,
    ) -> Result<Self, WindowError> {
        if len == 0 || !granule.is_power_of_two() {
            return Err(WindowError::BadShape { granule, len });
        }
        let whole = Range::new(title_base, len);
        if !title_base.is_multiple_of(granule) || !len.is_multiple_of(granule) {
            return Err(WindowError::Unaligned {
                range: whole,
                granule,
            });
        }
        if whole.end().is_none() || device_base.checked_add(len).is_none() {
            return Err(WindowError::Outside { range: whole });
        }
        Ok(Self {
            title_base,
            len,
            device_base,
            granule,
            bound: BTreeMap::new(),
        })
    }

    pub fn title_range(&self) -> Range {
        Range::new(self.title_base, self.len)
    }

    pub fn device_base(&self) -> u64 {
        self.device_base
    }

    pub fn granule(&self) -> u64 {
        self.granule
    }

    /// The push constant a program adds to every title address it reaches:
    /// device address minus title address, as a wrapping 64-bit add.
    pub fn va_base(&self) -> u64 {
        self.device_base.wrapping_sub(self.title_base)
    }

    fn inside(&self, r: Range) -> bool {
        r.end()
            .is_some_and(|end| r.start >= self.title_base && end <= self.title_base + self.len)
    }

    /// The device address of title address `va`, if it is inside the window.
    pub fn translate(&self, va: u64) -> Option<u64> {
        self.inside(Range::new(va, 1))
            .then(|| va.wrapping_add(self.va_base()))
    }

    /// The title address of device address `at`, if it is inside the window.
    pub fn to_title(&self, at: u64) -> Option<u64> {
        let va = at.wrapping_sub(self.va_base());
        self.inside(Range::new(va, 1)).then_some(va)
    }

    /// Records memory bound behind `range`.
    pub fn bind(&mut self, range: Range, backing: Backing) -> Result<(), WindowError> {
        let g = self.granule;
        if range.len == 0
            || !range.start.is_multiple_of(g)
            || !range.len.is_multiple_of(g)
            || !backing.offset.is_multiple_of(g)
        {
            return Err(WindowError::Unaligned { range, granule: g });
        }
        if !self.inside(range) {
            return Err(WindowError::Outside { range });
        }
        let end = range.start + range.len;
        if let Some((&s, &(l, _))) = self.bound.range(..end).next_back()
            && s + l > range.start
        {
            return Err(WindowError::Overlap {
                range,
                bound: Range::new(s, l),
            });
        }
        self.bound.insert(range.start, (range.len, backing));
        Ok(())
    }

    /// Forgets the range bound at `start`, giving back what it was.
    pub fn unbind(&mut self, start: u64) -> Result<(Range, Backing), WindowError> {
        self.bound
            .remove(&start)
            .map(|(len, b)| (Range::new(start, len), b))
            .ok_or(WindowError::NotBound { start })
    }

    /// Whether every byte of `r` has memory bound behind it.
    pub fn covers(&self, r: Range) -> bool {
        if r.len == 0 {
            return true;
        }
        if !self.inside(r) {
            return false;
        }
        let end = r.start + r.len;
        let mut at = r.start;
        let first = self
            .bound
            .range(..=at)
            .next_back()
            .map(|(&s, &(l, _))| (s, l));
        let Some((s, l)) = first else { return false };
        if s + l <= at {
            return false;
        }
        at = s + l;
        while at < end {
            match self.bound.get(&at) {
                Some(&(l, _)) => at += l,
                None => return false,
            }
        }
        true
    }

    /// Bytes bound.
    pub fn bound_bytes(&self) -> u64 {
        self.bound.values().map(|(l, _)| l).sum()
    }

    /// Bound ranges in address order.
    pub fn bound(&self) -> impl Iterator<Item = (Range, Backing)> + '_ {
        self.bound.iter().map(|(&s, &(l, b))| (Range::new(s, l), b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 64 * 1024;
    const TITLE: u64 = 0x80_0000_0000;
    const DEVICE: u64 = 0x0000_7f12_3400_0000;

    fn window() -> VaWindow {
        VaWindow::new(TITLE, 64 * G, DEVICE, G).unwrap()
    }

    fn b(memory: u64) -> Backing {
        Backing { memory, offset: 0 }
    }

    #[test]
    fn va_base_is_one_wrapping_add() {
        let w = window();
        assert_eq!(TITLE.wrapping_add(w.va_base()), DEVICE);
        assert_eq!(w.translate(TITLE + 0x1234), Some(DEVICE + 0x1234));
        assert_eq!(w.translate(TITLE + 64 * G - 1), Some(DEVICE + 64 * G - 1));
        assert_eq!(w.translate(TITLE + 64 * G), None);
        assert_eq!(w.translate(TITLE - 1), None);
        assert_eq!(w.to_title(DEVICE + 0x40), Some(TITLE + 0x40));
        assert_eq!(w.to_title(DEVICE - 4), None);
    }

    #[test]
    fn va_base_wraps_when_the_device_window_is_below_the_title_window() {
        // The device address is lower than the title address: the offset is
        // "negative", and the program's one 64-bit add still lands right.
        let w = VaWindow::new(0x7f_0000_0000, 16 * G, 0x1_0000, G).unwrap();
        assert!(w.va_base() > 1 << 63);
        for off in [0, 4, G - 4, 16 * G - 16] {
            let va = 0x7f_0000_0000 + off;
            assert_eq!(va.wrapping_add(w.va_base()), 0x1_0000 + off);
            assert_eq!(w.translate(va), Some(0x1_0000 + off));
        }
    }

    #[test]
    fn shapes_that_cannot_be_a_window_are_refused() {
        assert!(matches!(
            VaWindow::new(TITLE, 0, DEVICE, G),
            Err(WindowError::BadShape { .. })
        ));
        assert!(matches!(
            VaWindow::new(TITLE, G, DEVICE, 3 * 1024),
            Err(WindowError::BadShape { .. })
        ));
        assert!(matches!(
            VaWindow::new(TITLE + 4, G, DEVICE, G),
            Err(WindowError::Unaligned { .. })
        ));
        assert!(matches!(
            VaWindow::new(u64::MAX - G + 1, 2 * G, DEVICE, G),
            Err(WindowError::Outside { .. })
        ));
        assert!(matches!(
            VaWindow::new(TITLE, 2 * G, u64::MAX - G, G),
            Err(WindowError::Outside { .. })
        ));
    }

    #[test]
    fn binding_needs_granules_inside_and_no_overlap() {
        let mut w = window();
        w.bind(Range::new(TITLE + 2 * G, 4 * G), b(1)).unwrap();
        assert!(matches!(
            w.bind(Range::new(TITLE, G / 2), b(2)),
            Err(WindowError::Unaligned { .. })
        ));
        assert!(matches!(
            w.bind(
                Range::new(TITLE, G),
                Backing {
                    memory: 2,
                    offset: 8
                }
            ),
            Err(WindowError::Unaligned { .. })
        ));
        assert!(matches!(
            w.bind(Range::new(TITLE + 63 * G, 2 * G), b(2)),
            Err(WindowError::Outside { .. })
        ));
        assert!(matches!(
            w.bind(Range::new(TITLE + 5 * G, G), b(2)),
            Err(WindowError::Overlap { .. })
        ));
        assert!(matches!(
            w.bind(Range::new(TITLE + G, 2 * G), b(2)),
            Err(WindowError::Overlap { .. })
        ));
        assert!(matches!(
            w.bind(Range::new(TITLE, 64 * G), b(2)),
            Err(WindowError::Overlap { .. })
        ));
        // Touching on either side is fine.
        w.bind(Range::new(TITLE + G, G), b(2)).unwrap();
        w.bind(Range::new(TITLE + 6 * G, G), b(3)).unwrap();
        assert_eq!(w.bound_bytes(), 6 * G);
        let starts: Vec<u64> = w.bound().map(|(r, _)| r.start - TITLE).collect();
        assert_eq!(starts, [G, 2 * G, 6 * G]);
    }

    #[test]
    fn coverage_follows_contiguous_bound_ranges() {
        let mut w = window();
        assert!(!w.covers(Range::new(TITLE, 4)));
        w.bind(Range::new(TITLE, 2 * G), b(1)).unwrap();
        w.bind(Range::new(TITLE + 2 * G, G), b(2)).unwrap();
        w.bind(Range::new(TITLE + 4 * G, G), b(3)).unwrap();
        assert!(w.covers(Range::new(TITLE, 3 * G)));
        assert!(w.covers(Range::new(TITLE + G + 8, G)));
        assert!(w.covers(Range::new(TITLE + 4 * G, G)));
        // The hole at 3G.
        assert!(!w.covers(Range::new(TITLE + 2 * G, 2 * G)));
        assert!(!w.covers(Range::new(TITLE + 3 * G + 4, 4)));
        // Outside the window entirely.
        assert!(!w.covers(Range::new(TITLE - 4, 8)));
        assert!(!w.covers(Range::new(u64::MAX, 2)));
        let (r, back) = w.unbind(TITLE + 2 * G).unwrap();
        assert_eq!((r, back), (Range::new(TITLE + 2 * G, G), b(2)));
        assert!(!w.covers(Range::new(TITLE, 3 * G)));
        assert!(matches!(
            w.unbind(TITLE + 2 * G),
            Err(WindowError::NotBound { .. })
        ));
    }
}
