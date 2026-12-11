//! D3D12 Tier 4 Tiled Resources Mip Streaming (`LARP_TILED_MIPS=1`).
//!
//! Instead of allocating a fresh placed host texture and GPU-copying every
//! inherited mip level (`Op::Copy`) whenever a streamed texture handle changes
//! its resident mip range (`mips::set_levels`), a Tier 4 tiled handle allocates
//! a single persistent `CreateReservedResource` texture covering the full mip
//! chain (`D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE`) and maps/unmaps 64 KiB
//! tiles in place via `ID3D12CommandQueue::UpdateTileMappings`:
//!
//! - **Streaming in finer mips (`new_first < old_first`):** allocates 64 KiB
//!   tile chunks from `heaps::Kind::TexTiles` (`D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES`)
//!   only for the newly-resident mips (plus the packed mip tail once), maps
//!   them on `GRAPHICS` ahead of the upload command list, uploads ONLY the new
//!   mips, and remakes SRVs with `MostDetailedMip = new_first` (`base = 0`).
//!   Zero texture reallocation; zero `Op::Copy` of inherited mips.
//! - **Evicting finer mips (`new_first > old_first`):** remakes SRVs first to
//!   clamp `MostDetailedMip = new_first`, then defers unmapping the evicted
//!   mips' tiles (`D3D12_TILE_RANGE_FLAG_NULL`) until submissions that may have
//!   bound the old SRVs finish (`finished() >= after_submission`), cancelling
//!   the pending unmap in place if those mips stream back in before eviction.
//!
//! Opt-in via `LARP_TILED_MIPS=1`. Requires native D3D12 `TiledResourcesTier >= 4`
//! (disabled under Wine/vkd3d by default, matching `crate::sparse`). Unsupported
//! textures (1D, single-mip, MSAA, RT/DS/UAV, or refused by driver) fall back
//! cleanly to the existing placed-texture path.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// D3D12 standard tile size in bytes (64 KiB).
pub(crate) const TILE_BYTES: u64 = 64 * 1024;

/// Maximum tiles requested in a single `heaps::tiles` allocation (16 MiB,
/// comfortably under `heaps::MOST = 32 MiB`). Larger mips split cleanly across
/// multiple `heaps::Tiles` chunks mapped sequentially via `UpdateTileMappings`.
pub(crate) const MAX_TILE_CHUNK: u32 = 256;

/// Cached device tiled resources tier (-1: unprobed).
static TIER: AtomicI32 = AtomicI32::new(-1);

/// Telemetry counters.
static RESERVED_CREATED: AtomicU64 = AtomicU64::new(0);
static RESERVED_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static TILES_MAPPED: AtomicU64 = AtomicU64::new(0);
static TILES_UNMAPPED: AtomicU64 = AtomicU64::new(0);
static UNMAPS_CANCELLED: AtomicU64 = AtomicU64::new(0);
static COPIES_AVOIDED: AtomicU64 = AtomicU64::new(0);
static COPY_BYTES_AVOIDED: AtomicU64 = AtomicU64::new(0);

/// Returns `[created, fallbacks, tiles_mapped, tiles_unmapped, unmaps_cancelled, copies_avoided, copy_bytes_avoided]`.
pub(crate) fn stats() -> [u64; 7] {
    [
        RESERVED_CREATED.load(Ordering::Relaxed),
        RESERVED_FALLBACKS.load(Ordering::Relaxed),
        TILES_MAPPED.load(Ordering::Relaxed),
        TILES_UNMAPPED.load(Ordering::Relaxed),
        UNMAPS_CANCELLED.load(Ordering::Relaxed),
        COPIES_AVOIDED.load(Ordering::Relaxed),
        COPY_BYTES_AVOIDED.load(Ordering::Relaxed),
    ]
}

pub(crate) fn note_copy_avoided(subresources: u64, bytes: u64) {
    COPIES_AVOIDED.fetch_add(subresources, Ordering::Relaxed);
    COPY_BYTES_AVOIDED.fetch_add(bytes, Ordering::Relaxed);
}

/// Whether `LARP_TILED_MIPS=1` is enabled (opt-in, off by default).
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::gpu_detile::parse_opt_in(std::env::var("LARP_TILED_MIPS").ok().as_deref());
        if on {
            tracing::info!("tiled_mips: D3D12 Tier 4 reserved-resource mip streaming enabled (LARP_TILED_MIPS=1)");
        }
        on
    })
}

/// Evaluates whether a device tiled resources tier and Wine sparse guard
/// qualify for Tier 4 tiled mip streaming.
pub(crate) fn qualifies_tier4(tier: i32, on_wine: bool, wine_no_sparse: Option<&str>) -> bool {
    if tier < D3D12_TILED_RESOURCES_TIER_4.0 {
        return false;
    }
    let blocked_by_wine = match wine_no_sparse {
        Some(v) => v.trim() != "0",
        None => on_wine,
    };
    !blocked_by_wine
}

/// Probes the host device once for native D3D12 Tier 4 tiled resource support.
pub(crate) fn supported() -> bool {
    if !is_enabled() {
        return false;
    }
    let known = TIER.load(Ordering::Relaxed);
    if known >= 0 {
        return known >= D3D12_TILED_RESOURCES_TIER_4.0;
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: plain feature query into a struct of its size.
    let asked = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    let raw_tier = if asked.is_ok() {
        options.TiledResourcesTier.0
    } else {
        0
    };
    let wine_guard = std::env::var("LARP_WINE_NO_SPARSE").ok();
    let ok = qualifies_tier4(raw_tier, crate::host::on_wine(), wine_guard.as_deref());
    let effective = if ok { raw_tier } else { 0 };
    TIER.store(effective, Ordering::Relaxed);
    if ok {
        tracing::info!(
            tier = raw_tier,
            "tiled_mips: Tier 4 tiled resources confirmed on host device"
        );
    } else {
        tracing::warn!(
            tier = raw_tier,
            on_wine = crate::host::on_wine(),
            "tiled_mips: LARP_TILED_MIPS=1 requested, but native D3D12 Tier 4 is unavailable; falling back to placed textures"
        );
    }
    ok
}

/// Tile dimensions of one standard subresource returned by `GetResourceTiling`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SubresourceTileDims {
    pub(crate) width_in_tiles: u32,
    pub(crate) height_in_tiles: u32,
    pub(crate) depth_in_tiles: u32,
}

impl SubresourceTileDims {
    pub(crate) fn total_tiles(self) -> u32 {
        self.width_in_tiles
            .saturating_mul(self.height_in_tiles)
            .saturating_mul(self.depth_in_tiles)
    }

    /// Converts a linear tile index `tile_idx` within this subresource into its
    /// D3D12 `(X, Y, Z)` tile coordinate for `UseBox = FALSE` row-major mapping.
    pub(crate) fn coord_of(self, tile_idx: u32) -> (u32, u32, u32) {
        let w = self.width_in_tiles.max(1);
        let h = self.height_in_tiles.max(1);
        let plane = w * h;
        let z = tile_idx / plane;
        let rem = tile_idx % plane;
        let y = rem / w;
        let x = rem % w;
        (x, y, z)
    }
}

/// Pure-data tiling geometry of a reserved texture (mirroring D3D12 `GetResourceTiling`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TilingLayout {
    pub(crate) mips: u32,
    pub(crate) slices: u32,
    pub(crate) num_standard_mips: u32,
    pub(crate) num_packed_mips: u32,
    pub(crate) num_tiles_for_packed_mips: u32,
    /// One entry per subresource (`slice * mips + mip`). Only standard mips
    /// (`mip < num_standard_mips`) carry non-zero tile dimensions.
    pub(crate) subresources: Vec<SubresourceTileDims>,
}

impl TilingLayout {
    /// Classifies `(mip, slice)` into either its own standard subresource or
    /// its slice's shared packed mip tail.
    pub(crate) fn key_for(&self, mip: u32, slice: u32) -> Option<SubresourceKey> {
        if mip >= self.mips || slice >= self.slices {
            return None;
        }
        if mip < self.num_standard_mips {
            Some(SubresourceKey::Standard { mip, slice })
        } else if self.num_packed_mips > 0 && self.num_tiles_for_packed_mips > 0 {
            Some(SubresourceKey::PackedTail { slice })
        } else {
            None
        }
    }

    /// Number of 64 KiB tiles required to back `key`.
    pub(crate) fn tiles_for(&self, key: SubresourceKey) -> u32 {
        match key {
            SubresourceKey::Standard { mip, slice } => {
                let sub = (slice * self.mips + mip) as usize;
                self.subresources.get(sub).map_or(0, |d| d.total_tiles())
            }
            SubresourceKey::PackedTail { .. } => self.num_tiles_for_packed_mips,
        }
    }

    /// D3D12 `(subresource, X, Y, Z)` starting coordinate for tile index `start_tile` of `key`.
    pub(crate) fn coord_for(&self, key: SubresourceKey, start_tile: u32) -> (u32, u32, u32, u32) {
        match key {
            SubresourceKey::Standard { mip, slice } => {
                let sub = slice * self.mips + mip;
                let dims = self.subresources[sub as usize];
                let (x, y, z) = dims.coord_of(start_tile);
                (sub, x, y, z)
            }
            SubresourceKey::PackedTail { slice } => {
                // D3D12 spec: packed mips of slice `slice` are addressed via the
                // first packed mip subresource with linear X tile offset.
                let sub = slice * self.mips + self.num_standard_mips;
                (sub, start_tile, 0, 0)
            }
        }
    }
}

/// Independent residency unit inside a reserved texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SubresourceKey {
    /// One standard (non-packed) mip level of one slice (or 3D mip).
    Standard { mip: u32, slice: u32 },
    /// The shared packed mip tail (`num_standard_mips..mips`) of one slice.
    /// Mapped once when any tail mip is uploaded and retained until release.
    PackedTail { slice: u32 },
}

/// One planned tile range to map onto a reserved texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedMap {
    pub(crate) subresource: u32,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) z: u32,
    pub(crate) num_tiles: u32,
}

/// One planned tile range to unmap (`D3D12_TILE_RANGE_FLAG_NULL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedUnmap {
    pub(crate) subresource: u32,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) z: u32,
    pub(crate) num_tiles: u32,
}

/// Generic in-place mip tile residency state machine, parameterized over the
/// backing tile-memory handle `T` (`crate::heaps::Tiles` in production, mock
/// tokens in unit tests).
pub(crate) struct ResidencyState<T> {
    layout: TilingLayout,
    /// Currently mapped units -> list of `(start_tile, tile_count, backing_tiles)`.
    mapped: BTreeMap<SubresourceKey, Vec<(u32, u32, T)>>,
    /// Units scheduled for deferred unmap once `finished_submission >= after_submission`.
    pending_unmap: BTreeMap<SubresourceKey, u64>,
    /// Total 64 KiB tiles currently mapped.
    mapped_tiles: u64,
    /// Whether the owning handle has been released.
    released: bool,
}

impl<T> ResidencyState<T> {
    pub(crate) fn new(layout: TilingLayout) -> Self {
        Self {
            layout,
            mapped: BTreeMap::new(),
            pending_unmap: BTreeMap::new(),
            mapped_tiles: 0,
            released: false,
        }
    }

    pub(crate) fn mapped_tiles(&self) -> u64 {
        self.mapped_tiles
    }

    pub(crate) fn has_pending_unmaps(&self) -> bool {
        !self.pending_unmap.is_empty()
    }

    pub(crate) fn is_released(&self) -> bool {
        self.released
    }

    /// Ensures every `(mip, slice)` in `pieces` has backing tiles mapped.
    ///
    /// - Reuses already-mapped units with zero allocations.
    /// - Cancels pending deferred unmaps if a previously evicted mip streams
    ///   back in before its grace fence passes.
    /// - Splits large mips into `<= max_chunk` tile allocations.
    /// - Rolls back any partial allocations cleanly if `alloc_chunk` returns `None`.
    pub(crate) fn ensure_mapped<F>(
        &mut self,
        pieces: &[(u32, u32)],
        max_chunk: u32,
        mut alloc_chunk: F,
    ) -> Result<(Vec<(PlannedMap, usize)>, u64), ()>
    where
        F: FnMut(u32) -> Option<T>,
    {
        let mut needed_keys = BTreeSet::new();
        for &(mip, slice) in pieces {
            let Some(key) = self.layout.key_for(mip, slice) else {
                return Err(());
            };
            needed_keys.insert(key);
        }

        let mut cancelled = 0u64;
        let mut to_alloc = Vec::new();
        for key in needed_keys {
            if self.pending_unmap.remove(&key).is_some() {
                cancelled += 1;
            }
            if !self.mapped.contains_key(&key) {
                let count = self.layout.tiles_for(key);
                if count == 0 {
                    return Err(());
                }
                to_alloc.push((key, count));
            }
        }

        // Allocate all missing chunks up front so an OOM leaves state unchanged.
        let mut newly_allocated: Vec<(SubresourceKey, Vec<(u32, u32, T)>)> =
            Vec::with_capacity(to_alloc.len());
        for (key, total_tiles) in to_alloc {
            let mut chunks = Vec::new();
            let mut start = 0u32;
            while start < total_tiles {
                let n = (total_tiles - start).min(max_chunk.max(1));
                let Some(handle) = alloc_chunk(n) else {
                    // Roll back: drop already allocated chunks cleanly.
                    drop(chunks);
                    drop(newly_allocated);
                    return Err(());
                };
                chunks.push((start, n, handle));
                start += n;
            }
            newly_allocated.push((key, chunks));
        }

        let mut planned = Vec::new();
        for (key, chunks) in newly_allocated {
            for (idx, &(start, n, _)) in chunks.iter().enumerate() {
                let (subresource, x, y, z) = self.layout.coord_for(key, start);
                planned.push((
                    PlannedMap {
                        subresource,
                        x,
                        y,
                        z,
                        num_tiles: n,
                    },
                    idx,
                ));
                self.mapped_tiles += u64::from(n);
            }
            self.mapped.insert(key, chunks);
        }
        Ok((planned, cancelled))
    }

    /// Schedules all mapped standard mips strictly finer than `keep_from`
    /// (`mip < keep_from`) for deferred unmap after `after_submission`.
    /// Packed mip tails are never unmapped while the texture stays alive.
    pub(crate) fn schedule_unmap_finer_than(
        &mut self,
        keep_from: u32,
        after_submission: u64,
    ) -> usize {
        let mut scheduled = 0usize;
        for &key in self.mapped.keys() {
            if let SubresourceKey::Standard { mip, .. } = key
                && mip < keep_from
            {
                self.pending_unmap
                    .entry(key)
                    .and_modify(|s| *s = (*s).max(after_submission))
                    .or_insert(after_submission);
                scheduled += 1;
            }
        }
        scheduled
    }

    /// Marks the texture released and schedules every mapped unit (standard
    /// mips and packed tails) for deferred unmap after `after_submission`.
    pub(crate) fn schedule_unmap_all(&mut self, after_submission: u64) -> usize {
        self.released = true;
        let mut scheduled = 0usize;
        for &key in self.mapped.keys() {
            self.pending_unmap
                .entry(key)
                .and_modify(|s| *s = (*s).max(after_submission))
                .or_insert(after_submission);
            scheduled += 1;
        }
        scheduled
    }

    /// Extracts every pending unmap whose grace fence `after_submission <= finished_submission`,
    /// returning the `UpdateTileMappings(NULL)` descriptors and the backing tile handles to retire.
    pub(crate) fn take_ready_unmaps(
        &mut self,
        finished_submission: u64,
    ) -> (Vec<PlannedUnmap>, Vec<T>) {
        let ready_keys: Vec<SubresourceKey> = self
            .pending_unmap
            .iter()
            .filter_map(|(&k, &after)| (after <= finished_submission).then_some(k))
            .collect();
        let mut unmaps = Vec::new();
        let mut retired = Vec::new();
        for key in ready_keys {
            self.pending_unmap.remove(&key);
            if let Some(chunks) = self.mapped.remove(&key) {
                for (start, n, handle) in chunks {
                    let (subresource, x, y, z) = self.layout.coord_for(key, start);
                    unmaps.push(PlannedUnmap {
                        subresource,
                        x,
                        y,
                        z,
                        num_tiles: n,
                    });
                    self.mapped_tiles = self.mapped_tiles.saturating_sub(u64::from(n));
                    retired.push(handle);
                }
            }
        }
        (unmaps, retired)
    }

    /// Inspects the backing tile handles currently mapped for `key`.
    pub(crate) fn mapped_chunks(&self, key: SubresourceKey) -> Option<&[(u32, u32, T)]> {
        self.mapped.get(&key).map(Vec::as_slice)
    }
}

/// One concrete `UpdateTileMappings` tile-map operation ready for `GRAPHICS`.
pub(crate) struct TileMapRange {
    pub(crate) subresource: u32,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) z: u32,
    pub(crate) num_tiles: u32,
    pub(crate) heap: ID3D12Heap,
    pub(crate) heap_tile_offset: u32,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for TileMapRange {}

/// One persistent D3D12 Tier 4 reserved texture owned by a streaming mip handle
/// and shared across all its `Hosted` residency view wrappers.
pub(crate) struct TiledTexture {
    resource: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    /// True once the first drain has transitioned the reserved resource from
    /// `D3D12_RESOURCE_STATE_COPY_DEST` into its resting shader-read state.
    ready: AtomicBool,
    state: Mutex<ResidencyState<crate::heaps::Tiles>>,
}

// SAFETY: D3D12 resources and heaps are free-threaded.
unsafe impl Send for TiledTexture {}
// SAFETY: as above.
unsafe impl Sync for TiledTexture {}

impl TiledTexture {
    /// Attempts to allocate a Tier 4 reserved texture for the full mip chain of
    /// console description `key`. Returns `None` if `LARP_TILED_MIPS` is off,
    /// Tier 4 is unavailable, or the texture shape is ineligible (1D, single-mip,
    /// MSAA, RT/DS/UAV, or driver refusal).
    pub(crate) fn try_new(key: &[u32; 14]) -> Option<Arc<TiledTexture>> {
        if !supported() {
            return None;
        }
        let host = crate::host::host()?;
        let mut desc = crate::resource::placed_host_desc(key)?;
        let eligible = matches!(
            desc.Dimension,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D | D3D12_RESOURCE_DIMENSION_TEXTURE3D
        ) && desc.MipLevels > 1
            && desc.SampleDesc.Count <= 1
            && desc.Flags == D3D12_RESOURCE_FLAG_NONE;
        if !eligible {
            RESERVED_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        desc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
        desc.Alignment = 0;

        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: valid device, reserved texture desc, initial COPY_DEST state.
        let created = unsafe {
            host.device.CreateReservedResource(
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut made,
            )
        };
        let Some(resource) = created.ok().and(made) else {
            RESERVED_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return None;
        };

        let mips = u32::from(desc.MipLevels).max(1);
        let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(desc.DepthOrArraySize).max(1)
        };
        let total_subs = mips.checked_mul(slices)?;
        let mut total_tiles = 0u32;
        let mut packed = D3D12_PACKED_MIP_INFO::default();
        let mut tile_shape = D3D12_TILE_SHAPE::default();
        let mut sub_count = total_subs;
        let mut raw_tilings = vec![D3D12_SUBRESOURCE_TILING::default(); total_subs as usize];
        // SAFETY: live reserved resource and properly sized tiling output buffers.
        unsafe {
            host.device.GetResourceTiling(
                &resource,
                Some(&mut total_tiles),
                Some(&mut packed),
                Some(&mut tile_shape),
                Some(&mut sub_count),
                0,
                raw_tilings.as_mut_ptr(),
            );
        }
        let num_standard_mips = u32::from(packed.NumStandardMips);
        let num_packed_mips = u32::from(packed.NumPackedMips);
        if total_tiles == 0 || num_standard_mips + num_packed_mips != mips {
            RESERVED_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let subresources = raw_tilings
            .into_iter()
            .map(|t| SubresourceTileDims {
                width_in_tiles: t.WidthInTiles,
                height_in_tiles: u32::from(t.HeightInTiles),
                depth_in_tiles: u32::from(t.DepthInTiles),
            })
            .collect();
        let tiling = TilingLayout {
            mips,
            slices,
            num_standard_mips,
            num_packed_mips,
            num_tiles_for_packed_mips: packed.NumTilesForPackedMips,
            subresources,
        };
        crate::host::name(&resource, || {
            format!(
                "tiled mip {}x{}x{} mips={} f={}",
                desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0
            )
        });
        RESERVED_CREATED.fetch_add(1, Ordering::Relaxed);
        Some(Arc::new(TiledTexture {
            resource,
            desc,
            ready: AtomicBool::new(false),
            state: Mutex::new(ResidencyState::new(tiling)),
        }))
    }

    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
    }

    pub(crate) fn drained(&self) {
        self.ready.store(true, Ordering::Relaxed);
    }

    pub(crate) fn mapped_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mapped_tiles()
            * TILE_BYTES
    }

    /// Allocates and records backing 64 KiB tile chunks for every `(mip, slice)`
    /// in `pieces` not yet mapped, returning the `UpdateTileMappings` ranges to
    /// submit ahead of the upload list. Returns `None` if tile allocation fails.
    pub(crate) fn ensure_mapped(&self, pieces: &[(u32, u32)]) -> Option<Vec<TileMapRange>> {
        let host = crate::host::host()?;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut keys_for_pieces = BTreeSet::new();
        for &(mip, slice) in pieces {
            keys_for_pieces.insert(st.layout.key_for(mip, slice)?);
        }
        let already: BTreeSet<SubresourceKey> = keys_for_pieces
            .iter()
            .copied()
            .filter(|k| st.mapped.contains_key(k))
            .collect();

        let (planned, cancelled) = st
            .ensure_mapped(pieces, MAX_TILE_CHUNK, |n_tiles| {
                crate::heaps::tiles(
                    &host.device,
                    crate::heaps::Kind::TexTiles,
                    crate::hostmem::Pool::Streamed,
                    u64::from(n_tiles) * TILE_BYTES,
                )
            })
            .ok()?;

        if cancelled > 0 {
            UNMAPS_CANCELLED.fetch_add(cancelled, Ordering::Relaxed);
        }
        if planned.is_empty() {
            return Some(Vec::new());
        }

        let mut ranges = Vec::with_capacity(planned.len());
        let mut mapped_count = 0u64;
        for key in keys_for_pieces {
            if already.contains(&key) {
                continue;
            }
            let Some(chunks) = st.mapped_chunks(key) else {
                continue;
            };
            for (start, n, tiles) in chunks {
                let (subresource, x, y, z) = st.layout.coord_for(key, *start);
                ranges.push(TileMapRange {
                    subresource,
                    x,
                    y,
                    z,
                    num_tiles: *n,
                    heap: tiles.heap().clone(),
                    heap_tile_offset: (tiles.at() / TILE_BYTES) as u32,
                });
                mapped_count += u64::from(*n);
            }
        }
        TILES_MAPPED.fetch_add(mapped_count, Ordering::Relaxed);
        Some(ranges)
    }

    /// Defers unmapping standard mips `0..keep_from` until `finished >= after_submission`.
    pub(crate) fn schedule_unmap_finer_than(
        self: &Arc<Self>,
        keep_from: u32,
        after_submission: u64,
    ) {
        let scheduled = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .schedule_unmap_finer_than(keep_from, after_submission);
        if scheduled > 0 {
            enqueue_pending_unmap(self.clone());
        }
    }

    /// Marks the texture released and defers unmapping all tiles until `finished >= after_submission`.
    pub(crate) fn release_after(self: &Arc<Self>, after_submission: u64) {
        let scheduled = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .schedule_unmap_all(after_submission);
        if scheduled > 0 {
            enqueue_pending_unmap(self.clone());
        }
    }
}

/// Global queue of `TiledTexture` instances with pending deferred unmaps.
static UNMAP_QUEUE: Mutex<Vec<Arc<TiledTexture>>> = Mutex::new(Vec::new());
static HAS_PENDING_UNMAPS: AtomicBool = AtomicBool::new(false);

fn enqueue_pending_unmap(tiled: Arc<TiledTexture>) {
    let mut q = UNMAP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if !q.iter().any(|t| Arc::ptr_eq(t, &tiled)) {
        q.push(tiled);
    }
    HAS_PENDING_UNMAPS.store(true, Ordering::Release);
}

/// Executes `UpdateTileMappings` on `queue` to map `mappings` onto `resource`,
/// grouped by backing `ID3D12Heap` (one D3D12 call per distinct heap).
pub(crate) fn execute_map_tiles(
    queue: &ID3D12CommandQueue,
    resource: &ID3D12Resource,
    mappings: &[TileMapRange],
) {
    if mappings.is_empty() {
        return;
    }
    let mut order: Vec<usize> = (0..mappings.len()).collect();
    order.sort_by_key(|&i| mappings[i].heap.as_raw() as usize);
    let mut i = 0;
    while i < order.len() {
        let heap_raw = mappings[order[i]].heap.as_raw() as usize;
        let mut end = i + 1;
        while end < order.len() && mappings[order[end]].heap.as_raw() as usize == heap_raw {
            end += 1;
        }
        let group = &order[i..end];
        let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = group
            .iter()
            .map(|&idx| {
                let m = &mappings[idx];
                D3D12_TILED_RESOURCE_COORDINATE {
                    X: m.x,
                    Y: m.y,
                    Z: m.z,
                    Subresource: m.subresource,
                }
            })
            .collect();
        let sizes: Vec<D3D12_TILE_REGION_SIZE> = group
            .iter()
            .map(|&idx| D3D12_TILE_REGION_SIZE {
                NumTiles: mappings[idx].num_tiles,
                UseBox: false.into(),
                ..Default::default()
            })
            .collect();
        let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; group.len()];
        let offsets: Vec<u32> = group
            .iter()
            .map(|&idx| mappings[idx].heap_tile_offset)
            .collect();
        let counts: Vec<u32> = group.iter().map(|&idx| mappings[idx].num_tiles).collect();
        let n = group.len() as u32;
        let heap = &mappings[group[0]].heap;
        // SAFETY: live queue, reserved texture, and backing texture-tile heap;
        // parallel arrays of length `n` within resource and heap bounds.
        unsafe {
            queue.UpdateTileMappings(
                resource,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                Some(heap),
                n,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        i = end;
    }
}

/// Drains all matured deferred tile unmaps (`after_submission <= finished`) on
/// `queue` via `UpdateTileMappings(..., D3D12_TILE_RANGE_FLAG_NULL)` and
/// retires their backing `heaps::Tiles` chunks safely until the next submission
/// completes.
pub(crate) fn drain_unmaps(queue: &ID3D12CommandQueue, finished: u64) {
    if !HAS_PENDING_UNMAPS.load(Ordering::Acquire) {
        return;
    }
    let candidates: Vec<Arc<TiledTexture>> = {
        let mut q = UNMAP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    let mut keep = Vec::new();
    let mut to_retire_tiles: Vec<crate::heaps::Tiles> = Vec::new();
    let mut to_retire_resources: Vec<ID3D12Resource> = Vec::new();
    let mut unmapped_count = 0u64;

    for tiled in candidates {
        let (unmaps, retired, still_pending, released) = {
            let mut st = tiled.state.lock().unwrap_or_else(|e| e.into_inner());
            let (u, r) = st.take_ready_unmaps(finished);
            (u, r, st.has_pending_unmaps(), st.is_released())
        };
        if !unmaps.is_empty() {
            let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = unmaps
                .iter()
                .map(|u| D3D12_TILED_RESOURCE_COORDINATE {
                    X: u.x,
                    Y: u.y,
                    Z: u.z,
                    Subresource: u.subresource,
                })
                .collect();
            let sizes: Vec<D3D12_TILE_REGION_SIZE> = unmaps
                .iter()
                .map(|u| D3D12_TILE_REGION_SIZE {
                    NumTiles: u.num_tiles,
                    UseBox: false.into(),
                    ..Default::default()
                })
                .collect();
            let flags = vec![D3D12_TILE_RANGE_FLAG_NULL; unmaps.len()];
            let offsets = vec![0u32; unmaps.len()];
            let counts: Vec<u32> = unmaps.iter().map(|u| u.num_tiles).collect();
            let n = unmaps.len() as u32;
            // SAFETY: live queue and reserved texture; unmapping to NULL.
            unsafe {
                queue.UpdateTileMappings(
                    tiled.resource(),
                    n,
                    Some(coords.as_ptr()),
                    Some(sizes.as_ptr()),
                    None,
                    n,
                    Some(flags.as_ptr()),
                    Some(offsets.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            unmapped_count += unmaps.iter().map(|u| u64::from(u.num_tiles)).sum::<u64>();
            to_retire_tiles.extend(retired);
            if released && !still_pending {
                // Keep resource alive until the NULL UpdateTileMappings completes.
                to_retire_resources.push(tiled.resource().clone());
            }
        }
        if still_pending {
            keep.push(tiled);
        }
    }

    if unmapped_count > 0 {
        TILES_UNMAPPED.fetch_add(unmapped_count, Ordering::Relaxed);
    }
    if !to_retire_resources.is_empty() || !to_retire_tiles.is_empty() {
        // Retire resources ahead of their backing tile pieces so no resource
        // can outlive the heap memory it was unmapped from.
        crate::host::retire((to_retire_resources, to_retire_tiles));
    }
    if !keep.is_empty() {
        let mut q = UNMAP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        for t in keep {
            if !q.iter().any(|existing| Arc::ptr_eq(existing, &t)) {
                q.push(t);
            }
        }
        HAS_PENDING_UNMAPS.store(true, Ordering::Release);
    } else {
        let q = UNMAP_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        HAS_PENDING_UNMAPS.store(!q.is_empty(), Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bc7_array_layout() -> TilingLayout {
        // 2048x2048 BC7 Texture2DArray (2 slices, 12 mips):
        // Standard tile for BC7 is 256x256 texels (64x64 4x4 blocks = 64 KiB).
        // Mip 0: 8x8 = 64 tiles
        // Mip 1: 4x4 = 16 tiles
        // Mip 2: 2x2 = 4 tiles
        // Mip 3: 1x1 = 1 tile
        // Mips 4..12: 8 packed mips in 1 tile per slice.
        let mips = 12u32;
        let slices = 2u32;
        let std_dims = [
            SubresourceTileDims {
                width_in_tiles: 8,
                height_in_tiles: 8,
                depth_in_tiles: 1,
            },
            SubresourceTileDims {
                width_in_tiles: 4,
                height_in_tiles: 4,
                depth_in_tiles: 1,
            },
            SubresourceTileDims {
                width_in_tiles: 2,
                height_in_tiles: 2,
                depth_in_tiles: 1,
            },
            SubresourceTileDims {
                width_in_tiles: 1,
                height_in_tiles: 1,
                depth_in_tiles: 1,
            },
        ];
        let mut subresources = Vec::with_capacity((mips * slices) as usize);
        for _ in 0..slices {
            for m in 0..mips {
                subresources.push(if (m as usize) < std_dims.len() {
                    std_dims[m as usize]
                } else {
                    SubresourceTileDims {
                        width_in_tiles: 0,
                        height_in_tiles: 0,
                        depth_in_tiles: 0,
                    }
                });
            }
        }
        TilingLayout {
            mips,
            slices,
            num_standard_mips: 4,
            num_packed_mips: 8,
            num_tiles_for_packed_mips: 1,
            subresources,
        }
    }

    #[test]
    fn tier4_gate_requires_tier4_and_respects_wine_guard() {
        assert!(!qualifies_tier4(0, false, None));
        assert!(!qualifies_tier4(3, false, None));
        assert!(qualifies_tier4(4, false, None));
        assert!(!qualifies_tier4(4, true, None));
        assert!(!qualifies_tier4(4, true, Some("1")));
        assert!(qualifies_tier4(4, true, Some("0")));
        assert!(!qualifies_tier4(4, false, Some("1")));
    }

    #[test]
    fn residency_stream_in_evict_repromote_and_release_lifecycle() {
        let mut state = ResidencyState::<u32>::new(sample_bc7_array_layout());
        let mut next_tok = 1u32;
        let mut alloc = |_n: u32| -> Option<u32> {
            let t = next_tok;
            next_tok += 1;
            Some(t)
        };

        // 1. Initial load: mips 3..12 (mip 3 standard + packed tail mips 4..12) across 2 slices.
        let initial_pieces: Vec<(u32, u32)> = (3..12).flat_map(|m| [(m, 0), (m, 1)]).collect();
        let (maps, cancelled) = state
            .ensure_mapped(&initial_pieces, MAX_TILE_CHUNK, &mut alloc)
            .unwrap();
        assert_eq!(cancelled, 0);
        // 2 slices * (1 tile for mip 3 + 1 tile for packed tail) = 4 map ops, 4 tiles total.
        assert_eq!(maps.len(), 4);
        assert_eq!(state.mapped_tiles(), 4);

        // Verify packed tail mapped on first packed mip subresource (slice * 12 + 4).
        assert!(
            maps.iter()
                .any(|(m, _)| m.subresource == 4 && m.num_tiles == 1)
        );
        assert!(
            maps.iter()
                .any(|(m, _)| m.subresource == 16 && m.num_tiles == 1)
        );

        // 2. Stream in finer mips 1..3 (mips 1 and 2) in-place:
        //    Inherited mips 3..12 stay mapped with ZERO copy and ZERO remap!
        let upgrade_pieces = [(1, 0), (1, 1), (2, 0), (2, 1)];
        let (maps, cancelled) = state
            .ensure_mapped(&upgrade_pieces, MAX_TILE_CHUNK, &mut alloc)
            .unwrap();
        assert_eq!(cancelled, 0);
        assert_eq!(maps.len(), 4);
        // Added: 2 slices * (16 + 4) = 40 tiles -> total 44 tiles.
        assert_eq!(state.mapped_tiles(), 44);

        // 3. Evict mips 1..3 back to first=3 at submission 10 (grace until submission 11).
        let scheduled = state.schedule_unmap_finer_than(3, 11);
        assert_eq!(scheduled, 4);
        // Not yet matured at finished=10 -> nothing unmapped.
        let (unmaps, retired) = state.take_ready_unmaps(10);
        assert!(unmaps.is_empty());
        assert!(retired.is_empty());
        assert_eq!(state.mapped_tiles(), 44);

        // 4. Before submission 11 finishes, mip 2 streams back in -> cancels pending unmap in-place!
        let (maps, cancelled) = state
            .ensure_mapped(&[(2, 0), (2, 1)], MAX_TILE_CHUNK, &mut alloc)
            .unwrap();
        assert!(
            maps.is_empty(),
            "mip 2 tiles must be reused in-place without remap"
        );
        assert_eq!(cancelled, 2);

        // 5. Submission 11 finishes -> only mip 1 (2 slices * 16 = 32 tiles) unmaps!
        let (unmaps, retired) = state.take_ready_unmaps(11);
        assert_eq!(unmaps.len(), 2);
        assert_eq!(retired.len(), 2);
        assert_eq!(unmaps.iter().map(|u| u.num_tiles).sum::<u32>(), 32);
        assert_eq!(state.mapped_tiles(), 12); // 4 (mip3+tail) + 8 (mip2)
        assert!(!state.has_pending_unmaps());

        // 6. Release handle at submission 20 -> unmaps remaining 12 tiles including packed tails.
        assert_eq!(state.schedule_unmap_all(21), 6); // 2*mip2 + 2*mip3 + 2*packed
        let (unmaps, retired) = state.take_ready_unmaps(21);
        assert_eq!(unmaps.len(), 6);
        assert_eq!(retired.len(), 6);
        assert_eq!(state.mapped_tiles(), 0);
        assert!(state.is_released());
    }

    #[test]
    fn large_mip_splits_across_chunks_with_exact_3d_tile_coords_and_rolls_back_on_oom() {
        // 3D texture mip 0 with 4x3x2 = 24 tiles, split with max_chunk = 10 -> chunks of 10, 10, 4.
        let layout = TilingLayout {
            mips: 2,
            slices: 1,
            num_standard_mips: 1,
            num_packed_mips: 1,
            num_tiles_for_packed_mips: 1,
            subresources: vec![
                SubresourceTileDims {
                    width_in_tiles: 4,
                    height_in_tiles: 3,
                    depth_in_tiles: 2,
                },
                SubresourceTileDims {
                    width_in_tiles: 0,
                    height_in_tiles: 0,
                    depth_in_tiles: 0,
                },
            ],
        };
        let mut state = ResidencyState::<u32>::new(layout);

        // OOM on 3rd chunk must roll back completely (0 tiles mapped).
        let mut calls = 0u32;
        let res = state.ensure_mapped(&[(0, 0)], 10, |_| {
            calls += 1;
            if calls < 3 { Some(calls) } else { None }
        });
        assert!(res.is_err());
        assert_eq!(state.mapped_tiles(), 0);

        // Full allocation succeeds with exact (X, Y, Z) tile coordinates:
        // tile 0 -> (0,0,0), tile 10 -> (2,2,0), tile 20 -> (0,2,1).
        let (maps, _) = state.ensure_mapped(&[(0, 0)], 10, |n| Some(n)).unwrap();
        assert_eq!(maps.len(), 3);
        assert_eq!(
            (maps[0].0.x, maps[0].0.y, maps[0].0.z, maps[0].0.num_tiles),
            (0, 0, 0, 10)
        );
        assert_eq!(
            (maps[1].0.x, maps[1].0.y, maps[1].0.z, maps[1].0.num_tiles),
            (2, 2, 0, 10)
        );
        assert_eq!(
            (maps[2].0.x, maps[2].0.y, maps[2].0.z, maps[2].0.num_tiles),
            (0, 2, 1, 4)
        );
        assert_eq!(state.mapped_tiles(), 24);
    }
}
