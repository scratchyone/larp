//! Title memory heaps: the memory bound into the window, in blocks of title
//! addresses (`docs/vulkan-unified-memory-rfc.md` 3.1 and 3.3).
//!
//! The window is one sparse buffer for all title addresses; memory goes
//! behind it where a dispatch on Vulkan reaches. A block is a fixed, aligned
//! run of title addresses with one memory object of its own behind it: on
//! Windows a D3D12 heap created shared (`D3D12_HEAP_FLAG_SHARED`), imported
//! into Vulkan and bound into the window at the block's title address, with
//! a D3D12 buffer placed over the whole heap so that D3D12 lists write and
//! read the same bytes (`crate::d3d12`). A title range lies in one or more
//! blocks, each at the same offset from the block's start as the address
//! from the block's title address: one byte of title memory, one byte in
//! one block, for both APIs.
//!
//! Blocks are made the first time a range in them is asked for and stay
//! (until the bridge goes): what the title's GPU memory is made of is
//! decided once, as the console decides it.

use std::collections::BTreeMap;

use crate::window::Range;

/// Title addresses a block stands for (16 MiB): a power of two and a
/// multiple of every sparse granule the bridge has met (64 KiB).
pub const BLOCK: u64 = 16 << 20;

/// A part of a title range inside one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    /// Title address of the part's first byte.
    pub title: u64,
    pub len: u64,
    /// The block's title address.
    pub block: u64,
    /// Byte offset of the part in the block's memory.
    pub offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeapError {
    /// The block size is not a power of two.
    BadBlock(u64),
    /// The range is empty or wraps the address space.
    BadRange(Range),
    /// Making a block's memory failed (the source's reason).
    Make { block: u64, why: String },
}

impl std::fmt::Display for HeapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadBlock(b) => write!(f, "block of {b:#x} bytes"),
            Self::BadRange(r) => write!(f, "range {:#x}+{:#x}", r.start, r.len),
            Self::Make { block, why } => write!(f, "block at {block:#x}: {why}"),
        }
    }
}

impl std::error::Error for HeapError {}

/// The blocks made, by title address, each with what its source made
/// (`B`: the memory and whatever its owner keeps of it).
#[derive(Debug)]
pub struct TitleHeaps<B> {
    block: u64,
    blocks: BTreeMap<u64, B>,
}

impl<B> TitleHeaps<B> {
    pub fn new(block: u64) -> Result<Self, HeapError> {
        if !block.is_power_of_two() {
            return Err(HeapError::BadBlock(block));
        }
        Ok(Self {
            block,
            blocks: BTreeMap::new(),
        })
    }

    pub fn block_size(&self) -> u64 {
        self.block
    }

    /// The title addresses of the blocks `r` lies in, in order.
    pub fn blocks_of(&self, r: Range) -> Result<impl Iterator<Item = u64> + use<B>, HeapError> {
        let end = r
            .end()
            .filter(|_| r.len > 0)
            .ok_or(HeapError::BadRange(r))?;
        let first = r.start & !(self.block - 1);
        let step = self.block;
        Ok((0..)
            .map(move |k: u64| first + k * step)
            .take_while(move |&b| b < end))
    }

    /// Makes the blocks `r` lies in that are not made yet, each by
    /// `make(block's title range)`. On a failure the blocks made before it
    /// stay; the error names the block.
    pub fn ensure(
        &mut self,
        r: Range,
        mut make: impl FnMut(Range) -> Result<B, String>,
    ) -> Result<usize, HeapError> {
        let mut made = 0;
        for b in self.blocks_of(r)? {
            if self.blocks.contains_key(&b) {
                continue;
            }
            let block =
                make(Range::new(b, self.block)).map_err(|why| HeapError::Make { block: b, why })?;
            self.blocks.insert(b, block);
            made += 1;
        }
        Ok(made)
    }

    /// Whether every block `r` lies in is made.
    pub fn holds(&self, r: Range) -> bool {
        self.blocks_of(r)
            .is_ok_and(|mut it| it.all(|b| self.blocks.contains_key(&b)))
    }

    /// `r` cut at the blocks' edges, in order, each part with its block; `None`
    /// when a block is not made.
    pub fn pieces(&self, r: Range) -> Option<Vec<(Piece, &B)>> {
        let end = r.end()?;
        let mut out = Vec::new();
        for b in self.blocks_of(r).ok()? {
            let block = self.blocks.get(&b)?;
            let from = r.start.max(b);
            let to = end.min(b + self.block);
            out.push((
                Piece {
                    title: from,
                    len: to - from,
                    block: b,
                    offset: from - b,
                },
                block,
            ));
        }
        Some(out)
    }

    pub fn get(&self, block: u64) -> Option<&B> {
        self.blocks.get(&block)
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Bytes of memory made.
    pub fn bytes(&self) -> u64 {
        self.blocks.len() as u64 * self.block
    }

    /// Takes every block out (teardown).
    pub fn drain(&mut self) -> Vec<(u64, B)> {
        std::mem::take(&mut self.blocks).into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: u64 = 1 << 20;

    #[test]
    fn blocks_are_made_once_each_where_ranges_reach() {
        let mut h = TitleHeaps::<u64>::new(B).unwrap();
        let mut asked = Vec::new();
        let mut make = |r: Range| {
            asked.push(r.start);
            Ok(r.start)
        };
        assert_eq!(h.ensure(Range::new(B + 16, 32), &mut make), Ok(1));
        // Crossing into the next two blocks makes only those.
        assert_eq!(h.ensure(Range::new(2 * B - 8, B + 16), &mut make), Ok(2));
        assert_eq!(h.ensure(Range::new(B, 3 * B), &mut make), Ok(0));
        assert_eq!(asked, [B, 2 * B, 3 * B]);
        assert_eq!(h.len(), 3);
        assert_eq!(h.bytes(), 3 * B);
        assert!(h.holds(Range::new(B, 3 * B)));
        assert!(!h.holds(Range::new(0, B + 1)));
    }

    #[test]
    fn a_range_is_cut_at_block_edges_at_its_own_offsets() {
        let mut h = TitleHeaps::<&'static str>::new(B).unwrap();
        let names = ["a", "b"];
        let mut k = 0;
        h.ensure(Range::new(4 * B, 2 * B), |_| {
            k += 1;
            Ok(names[k - 1])
        })
        .unwrap();
        let p = h.pieces(Range::new(5 * B - 0x100, 0x300)).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(
            p[0].0,
            Piece {
                title: 5 * B - 0x100,
                len: 0x100,
                block: 4 * B,
                offset: B - 0x100
            }
        );
        assert_eq!(*p[0].1, "a");
        assert_eq!(
            p[1].0,
            Piece {
                title: 5 * B,
                len: 0x200,
                block: 5 * B,
                offset: 0
            }
        );
        assert_eq!(*p[1].1, "b");
        assert!(h.pieces(Range::new(6 * B, 1)).is_none(), "no block there");
    }

    #[test]
    fn failures_name_the_block_and_keep_what_was_made() {
        let mut h = TitleHeaps::<u64>::new(B).unwrap();
        let r = h.ensure(Range::new(0, 3 * B), |r| {
            if r.start == 2 * B {
                Err("E_OUTOFMEMORY".into())
            } else {
                Ok(r.start)
            }
        });
        assert_eq!(
            r,
            Err(HeapError::Make {
                block: 2 * B,
                why: "E_OUTOFMEMORY".into()
            })
        );
        assert_eq!(h.len(), 2);
        assert!(matches!(
            h.ensure(Range::new(u64::MAX, 2), |_| Ok(0)),
            Err(HeapError::BadRange(_))
        ));
        assert!(matches!(
            h.ensure(Range::new(0, 0), |_| Ok(0)),
            Err(HeapError::BadRange(_))
        ));
        assert!(matches!(
            TitleHeaps::<u64>::new(3 << 20),
            Err(HeapError::BadBlock(_))
        ));
    }
}
