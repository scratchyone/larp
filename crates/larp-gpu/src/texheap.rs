//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps sized by
//! [`choose_block_sizes`] in four lifetime-segregated pools of the layer's
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_STATES, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        perm_block: u64,
        transient_block: u64,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        transient: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
}

/// Pool block sizes on VRAM-constrained discrete cards (<= 10 GiB) or when
/// `--card-budget <= 10 GiB` is explicitly requested: 32 MiB for permanent/RT
/// pools, 16 MiB for transient streamed mip and 4 KiB pools so empty blocks
/// return to the OS at finer granularity.
const SMALL_VRAM_PERM_BLOCK: u64 = 32 << 20;
const SMALL_VRAM_TRANSIENT_BLOCK: u64 = 16 << 20;
/// Pool block size on larger discrete cards (> 10 GiB) and UMA adapters:
/// preserves the original 64 MiB block size across all four pools (zero extra
/// dedicated heaps or heap-count growth) while retaining 4-pool lifetime
/// segregation.
const LARGE_VRAM_BLOCK: u64 = 64 << 20;
/// Discrete cards at or below this dedicated VRAM / `--card-budget` threshold
/// use the smaller block sizes for finer heap reclamation.
const SMALL_VRAM_THRESHOLD: u64 = 10 << 30;

/// Whether D3D12 reports the host adapter as unified-memory architecture (UMA).
fn adapter_is_uma(host: &crate::host::Host) -> bool {
    let mut architecture = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: CheckFeatureSupport fills the correctly sized architecture
    // structure for node zero on this live device.
    unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&raw mut architecture).cast(),
            size_of_val(&architecture) as u32,
        )
    }
    .is_ok()
        && architecture.UMA.0 != 0
}

/// Selects `(perm_block, transient_block)` from the adapter's memory model,
/// dedicated VRAM, and optional `--card-budget` override.
///
/// On UMA adapters, `DXGI_ADAPTER_DESC::DedicatedVideoMemory` is often only a
/// small preallocated reservation (e.g. 128 MiB) rather than total usable GPU
/// memory (#3722). Avoid treating that reservation as total capacity: preserve
/// upstream's 64 MiB blocks on UMA unless `--card-budget` explicitly requests
/// a `<= 10 GiB` tier.
pub(crate) fn choose_block_sizes(
    dedicated_vram: Option<u64>,
    card_budget: Option<u64>,
    uma: bool,
) -> (u64, u64) {
    let effective = if uma {
        match card_budget {
            Some(b) => b,
            None => return (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK),
        }
    } else {
        let dedicated = dedicated_vram.filter(|&v| v > 0);
        match (dedicated, card_budget) {
            (Some(v), Some(b)) => v.min(b),
            (Some(v), None) => v,
            (None, Some(b)) => b,
            (None, None) => return (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK),
        }
    };
    if effective <= SMALL_VRAM_THRESHOLD {
        (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK)
    } else {
        (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK)
    }
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator {
    ptr: *mut c_void,
    perm_block: u64,
    transient_block: u64,
}
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

/// The active transient pool block size chosen for the adapter.
pub(crate) fn base_block() -> u64 {
    ALLOCATOR
        .get()
        .and_then(|a| a.as_ref())
        .map_or(LARGE_VRAM_BLOCK, |a| a.transient_block)
}

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            let uma = adapter_is_uma(host);
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<(Allocator, Option<u64>)> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let dedicated = adapter.GetDesc().ok().map(|d| d.DedicatedVideoMemory as u64);
                    let (perm_block, transient_block) = choose_block_sizes(dedicated, crate::cardmem::asked(), uma);
                    let mut ptr = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), perm_block, transient_block, &mut ptr)
                        .ok()?;
                    Ok((Allocator { ptr, perm_block, transient_block }, dedicated))
                })()
            };
            match made {
                Ok((allocator, dedicated)) => {
                    tracing::info!(
                        uma,
                        dedicated_mb = dedicated.map_or(0, |v| v >> 20),
                        "placed textures: 4-pool tiered D3D12MA ({} MB permanent/RT, {} MB transient mip & 4 KiB), a \
                         heap made while the card's budget allows",
                        allocator.perm_block >> 20,
                        allocator.transient_block >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `transient`: true for streamed mip handles (placed in
/// separate transient heaps so leaving a scene lets blocks empty cleanly).
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    transient: bool,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(if transient {
        allocator.transient_block
    } else {
        allocator.perm_block
    });
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.ptr,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            i32::from(transient),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.ptr, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.ptr, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.ptr, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

#[cfg(test)]
mod block_size_tests {
    use super::{
        LARGE_VRAM_BLOCK, SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK, choose_block_sizes,
    };

    #[test]
    fn discrete_selects_smaller_blocks_at_or_below_10g_and_preserves_64m_above_10g() {
        let small = (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK);
        let large = (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK);
        assert_eq!(choose_block_sizes(Some(8 << 30), None, false), small);
        assert_eq!(choose_block_sizes(Some(10 << 30), None, false), small);
        assert_eq!(choose_block_sizes(Some(12 << 30), None, false), large);
        assert_eq!(choose_block_sizes(Some(24 << 30), None, false), large);
        // `--card-budget` simulating an 8 GiB card on a 24 GiB discrete GPU uses the smaller blocks.
        assert_eq!(
            choose_block_sizes(Some(24 << 30), Some(8 << 30), false),
            small
        );
        // `--card-budget` higher than dedicated VRAM does not raise an 8 GiB discrete card out of the small tier.
        assert_eq!(
            choose_block_sizes(Some(8 << 30), Some(12 << 30), false),
            small
        );
    }

    #[test]
    fn uma_ignores_small_dedicated_reservation_and_preserves_64m_without_override() {
        let small = (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK);
        let large = (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK);
        // A UMA adapter reporting a small preallocated reservation (e.g. 128 MiB or 512 MiB)
        // must not be forced into the <= 10 GiB discrete block tier (#3722).
        assert_eq!(choose_block_sizes(Some(128 << 20), None, true), large);
        assert_eq!(choose_block_sizes(Some(512 << 20), None, true), large);
        assert_eq!(choose_block_sizes(Some(0), None, true), large);
        assert_eq!(choose_block_sizes(None, None, true), large);
        // Explicit `--card-budget` override still selects the matching tier on UMA.
        assert_eq!(
            choose_block_sizes(Some(128 << 20), Some(8 << 30), true),
            small
        );
        assert_eq!(
            choose_block_sizes(Some(128 << 20), Some(16 << 30), true),
            large
        );
    }

    #[test]
    fn unknown_discrete_adapter_preserves_64m_default_unless_card_budget_set() {
        let small = (SMALL_VRAM_PERM_BLOCK, SMALL_VRAM_TRANSIENT_BLOCK);
        let large = (LARGE_VRAM_BLOCK, LARGE_VRAM_BLOCK);
        assert_eq!(choose_block_sizes(None, None, false), large);
        assert_eq!(choose_block_sizes(Some(0), None, false), large);
        assert_eq!(choose_block_sizes(None, Some(8 << 30), false), small);
        assert_eq!(choose_block_sizes(None, Some(12 << 30), false), large);
    }
}

#[cfg(test)]
mod search_tests {
    //! The allocator's search of one heap (`BlockMetadata_TLSF::
    //! CreateAllocationRequest`), on virtual blocks: no device.
    use std::ffi::c_void;
    use std::time::{Duration, Instant};

    unsafe extern "C" {
        fn larp_d3d12ma_test_heap(pieces: u32, piece: u64) -> *mut c_void;
        fn larp_d3d12ma_test_ask(heap: *mut c_void, bytes: u64, align: u64, rounds: u32) -> u32;
        fn larp_d3d12ma_test_heap_of(sizes: *const u64, count: u32, holes: u32) -> *mut c_void;
        fn larp_d3d12ma_test_place(heap: *mut c_void, bytes: u64, align: u64, flags: u32) -> u64;
        fn larp_d3d12ma_test_heap_free(heap: *mut c_void);
    }

    /// `ALLOCATION_FLAG_STRATEGY_MIN_MEMORY` and `_MIN_TIME`.
    const MIN_MEMORY: u32 = 0x0001_0000;
    const MIN_TIME: u32 = 0x0002_0000;

    const PIECE: u64 = 64 << 10;

    /// A heap of `pieces` 64 KiB pieces with every other one free.
    struct Fragmented(*mut c_void);

    impl Fragmented {
        fn new(pieces: u32) -> Self {
            // SAFETY: a plain function of the shim's; no device is used.
            let heap = unsafe { larp_d3d12ma_test_heap(pieces, PIECE) };
            assert!(!heap.is_null());
            Self(heap)
        }

        /// How many of `rounds` requests for `bytes` the heap refuses.
        fn refused(&self, bytes: u64, rounds: u32) -> u32 {
            // SAFETY: the heap is live until drop.
            unsafe { larp_d3d12ma_test_ask(self.0, bytes, PIECE, rounds) }
        }

        /// What one refusal of two pieces' bytes takes: the least of
        /// several timed runs.
        fn refusal(&self, rounds: u32) -> Duration {
            let run = || {
                let from = Instant::now();
                assert_eq!(self.refused(2 * PIECE, rounds), rounds);
                from.elapsed() / rounds
            };
            (0..7).map(|_| run()).min().unwrap()
        }
    }

    impl Drop for Fragmented {
        fn drop(&mut self) {
            // SAFETY: made by `new`, freed once.
            unsafe { larp_d3d12ma_test_heap_free(self.0) }
        }
    }

    #[test]
    fn a_fragmented_heap_places_what_fits_and_refuses_what_does_not() {
        let heap = Fragmented::new(1024);
        assert_eq!(heap.refused(PIECE / 4, 64), 0);
        assert_eq!(heap.refused(PIECE, 64), 0);
        assert_eq!(heap.refused(PIECE + 1, 64), 64);
        assert_eq!(heap.refused(2 * PIECE, 64), 64);
        assert_eq!(
            heap.refused(PIECE, 64),
            0,
            "a refusal leaves the heap as it was"
        );
    }

    /// The search still goes on to the lists of larger pieces when the
    /// first one it finds does not fit: a 96 KiB hole at 64 KiB cannot
    /// hold 64 KiB on 256 KiB, the 128 KiB hole at 256 KiB can, and it is
    /// in a later list.
    #[test]
    fn a_piece_in_a_later_list_is_found_when_the_first_fails_alignment() {
        const K: u64 = 1 << 10;
        let sizes = [64 * K, 96 * K, 96 * K, 128 * K, 128 * K];
        // SAFETY: plain functions of the shim's; no device is used.
        let heap = Fragmented(unsafe { larp_d3d12ma_test_heap_of(sizes.as_ptr(), 5, 0b01010) });
        assert!(!heap.0.is_null());
        // SAFETY: the heap is live until drop.
        let place =
            |bytes, align, flags| unsafe { larp_d3d12ma_test_place(heap.0, bytes, align, flags) };
        assert_eq!(
            place(96 * K, 1, MIN_MEMORY),
            64 * K,
            "the first hole is where the test means it to be"
        );
        assert_eq!(place(128 * K, 1, MIN_MEMORY), 256 * K, "and the second");
        for (flags, name) in [
            (0, "default"),
            (MIN_TIME, "MIN_TIME"),
            (MIN_MEMORY, "MIN_MEMORY"),
        ] {
            assert_eq!(place(64 * K, 256 * K, flags), 256 * K, "{name}");
        }
        assert_eq!(
            place(64 * K, 512 * K, 0),
            u64::MAX,
            "no hole starts on 512 KiB"
        );
    }

    /// The search gives the same answers as the released file's, so
    /// only its cost can be told apart: it must not walk every free
    /// piece of a heap to refuse. The assertion is on the ratio of two
    /// times measured here, each the least of seven runs: about 1 now,
    /// about 300 with the released file (113 us against 0.36 us).
    #[test]
    fn a_refusal_does_not_walk_the_free_pieces() {
        let (few, many) = (Fragmented::new(16), Fragmented::new(64 << 10));
        let (few, many) = (few.refusal(20_000), many.refusal(200));
        println!("a refusal by a heap of 8 free pieces {few:?}, of 32,768 free pieces {many:?}");
        assert!(
            many < few * 32,
            "8 free pieces {few:?}, 32,768 free pieces {many:?}"
        );
    }
}
