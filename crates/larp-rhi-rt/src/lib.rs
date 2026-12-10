//! P7 of the Vulkan backend: what `larp-gpu`'s `rt.rs` does with host DXR,
//! on larp-rhi's acceleration structures ([`larp_rhi::accel`]).
//!
//! DXR names a structure by a GPU address: a build writes "the structure at
//! `dest`", a copy reads "the structure at `source`", an instance points at
//! one by address. Vulkan names it by a `VkAccelerationStructureKHR` made over
//! a buffer range. [`Dxr`] keeps that map, so `rt.rs`'s calls go through with
//! the descriptions it already makes:
//!
//! - structure memory is registered as [`Dxr::add_region`] (rt.rs's blocks,
//!   arena and slabs: every buffer the title's structures live in) and
//!   dropped with [`Dxr::remove_region`] / [`Dxr::free`] (`xmem_free_bvh`);
//! - [`Dxr::build`] takes a D3D12-shaped [`BuildDesc`] (the geometry
//!   descriptions as their 56 bytes, `PERFORM_UPDATE` in the flags) and makes
//!   or reuses the structure object at `dest`, one per (address, kind, length);
//! - [`Dxr::copy`] takes D3D12's copy modes (clone 0, compact 1);
//! - an update keeps its source's flags (`ALLOW_COMPACTION` included,
//!   larp#1690). An update Vulkan cannot do (no structure at `source`, a
//!   different kind, flags other than the source build's, or no
//!   `ALLOW_UPDATE` there) is a full build, counted, as `rt.rs` counts it.
//!
//! Structure objects that leave the map ([`Dxr::take_retired`]) must be
//! held until the lists that used them have run, as `rt.rs` holds buffers.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail, ensure};
use larp_rhi::accel::*;

/// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE values `rt.rs` uses.
pub const COPY_CLONE: u32 = 0;
pub const COPY_COMPACT: u32 = 1;

pub enum Inputs<'a> {
    /// `D3D12_RAYTRACING_GEOMETRY_DESC`s, as bytes.
    Bottom(&'a [[u8; 56]]),
    Top {
        instances: u64,
        count: u32,
    },
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`, plus the length of
/// the range at `dest` (rt.rs's `range_at`), which Vulkan's object needs.
pub struct BuildDesc<'a> {
    pub dest: u64,
    pub dest_len: u64,
    /// 0: none.
    pub source: u64,
    pub scratch: u64,
    pub kind: AccelKind,
    /// D3D12 build flags, `PERFORM_UPDATE` included.
    pub flags: u32,
    pub inputs: Inputs<'a>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub objects_made: u64,
    pub builds: u64,
    pub updates: u64,
    /// Updates asked for that were full builds.
    pub update_fallbacks: u64,
    pub copies: u64,
    pub compactions: u64,
    /// Structures whose device address is not their buffer address plus
    /// offset (then instance descriptions must be written with
    /// [`Dxr::address`], not buffer addresses).
    pub address_mismatches: u64,
}

struct Region<D: AccelDevice> {
    len: u64,
    buffer: Arc<D::Buffer>,
}

struct Live<D: AccelDevice> {
    kind: AccelKind,
    len: u64,
    /// The flags of its last build (copies take their source's).
    flags: u32,
    built: bool,
    accel: Arc<D::Accel>,
}

pub struct Dxr<D: AccelDevice> {
    regions: BTreeMap<u64, Region<D>>,
    live: BTreeMap<u64, Live<D>>,
    retired: Vec<Arc<D::Accel>>,
    pub stats: Stats,
}

impl<D: AccelDevice> Default for Dxr<D> {
    fn default() -> Self {
        Dxr {
            regions: BTreeMap::new(),
            live: BTreeMap::new(),
            retired: Vec::new(),
            stats: Stats::default(),
        }
    }
}

/// The geometry descriptions as larp-rhi takes them; an error names the first
/// one Vulkan's path does not build (rt.rs answers its prebuild 0).
pub fn triangles(descs: &[[u8; 56]]) -> Result<Vec<Triangles>> {
    descs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            triangles_from_d3d12(d)
                .ok_or_else(|| anyhow!("geometry {i}: not a tier-1.0 triangle description"))
        })
        .collect()
}

impl<D: AccelDevice> Dxr<D> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Structure memory: `buffer`, whose device address is the start.
    pub fn add_region(&mut self, dev: &D, buffer: Arc<D::Buffer>, len: u64) {
        let base = dev.device_address(&buffer);
        self.regions.insert(base, Region { len, buffer });
    }

    /// The region at `base` goes; every structure in it ends.
    pub fn remove_region(&mut self, base: u64) {
        if let Some(r) = self.regions.remove(&base) {
            self.free(base, r.len);
        }
    }

    /// The title frees `at..at + len`: the structures there end.
    pub fn free(&mut self, at: u64, len: u64) {
        let gone: Vec<u64> = self
            .live
            .range(at..at.saturating_add(len))
            .map(|(k, _)| *k)
            .collect();
        for k in gone {
            if let Some(l) = self.live.remove(&k) {
                self.retired.push(l.accel);
            }
        }
    }

    /// Structure objects that left the map: hold them until the lists that
    /// used them have run.
    pub fn take_retired(&mut self) -> Vec<Arc<D::Accel>> {
        std::mem::take(&mut self.retired)
    }

    /// The structure at `at`, if one was built or copied there.
    pub fn get(&self, at: u64) -> Option<&Arc<D::Accel>> {
        self.live.get(&at).filter(|l| l.built).map(|l| &l.accel)
    }

    /// What an instance or a shader names the structure at `at` by.
    pub fn address(&self, dev: &D, at: u64) -> Option<u64> {
        self.get(at).map(|a| dev.accel_address(a))
    }

    /// D3D12's prebuild of the same inputs.
    pub fn prebuild(
        &self,
        dev: &D,
        kind: AccelKind,
        flags: u32,
        inputs: &Inputs<'_>,
    ) -> Result<AccelSizes> {
        let tris;
        let i = match inputs {
            Inputs::Bottom(d) => {
                tris = triangles(d)?;
                AccelInputs::Bottom(&tris)
            }
            Inputs::Top { instances, count } => AccelInputs::Top {
                instances: *instances,
                count: *count,
            },
        };
        Ok(dev.accel_sizes(kind, flags & flags::ALL, &i))
    }

    /// The object for `at..at + len` of `kind`: the one there, or a new one
    /// (what was there before, of another kind or length, is retired).
    fn object(&mut self, dev: &D, at: u64, kind: AccelKind, len: u64) -> Result<Arc<D::Accel>> {
        if let Some(l) = self.live.get(&at)
            && l.kind == kind
            && l.len == len
        {
            return Ok(l.accel.clone());
        }
        let (base, r) = self
            .regions
            .range(..=at)
            .next_back()
            .ok_or_else(|| anyhow!("{at:#x}: in no structure region"))?;
        let offset = at - base;
        ensure!(
            offset + len <= r.len,
            "{at:#x}+{len:#x}: past its region ({base:#x}+{:#x})",
            r.len
        );
        let accel = Arc::new(dev.create_accel(kind, &r.buffer, offset, len)?);
        self.stats.objects_made += 1;
        if dev.accel_address(&accel) != at {
            self.stats.address_mismatches += 1;
        }
        if let Some(old) = self.live.insert(
            at,
            Live {
                kind,
                len,
                flags: 0,
                built: false,
                accel: accel.clone(),
            },
        ) {
            self.retired.push(old.accel);
        }
        Ok(accel)
    }

    /// A build or update on `list`. With `compacted_size_to`, the compacted
    /// size is written there (D3D12's post-build `COMPACTED_SIZE`).
    pub fn build(
        &mut self,
        dev: &D,
        list: &mut D::List,
        desc: &BuildDesc<'_>,
        compacted_size_to: Option<(&D::Buffer, u64)>,
    ) -> Result<()>
    where
        D::List: AccelList<D>,
    {
        let tris;
        let inputs = match &desc.inputs {
            Inputs::Bottom(d) => {
                tris = triangles(d)?;
                AccelInputs::Bottom(&tris)
            }
            Inputs::Top { instances, count } => AccelInputs::Top {
                instances: *instances,
                count: *count,
            },
        };
        let need = dev
            .accel_sizes(desc.kind, desc.flags & flags::ALL, &inputs)
            .result;
        ensure!(
            need <= desc.dest_len,
            "{:#x}: {need} bytes needed, {} given",
            desc.dest,
            desc.dest_len
        );
        let source = if desc.source != 0 {
            desc.source
        } else {
            desc.dest
        };
        let can_update = self.live.get(&source).is_some_and(|s| {
            s.built
                && s.kind == desc.kind
                && s.flags & flags::ALLOW_UPDATE != 0
                && s.flags == desc.flags & flags::ALL
        });
        let (flags, updating, fell_back) = split_update(desc.flags, can_update);
        if compacted_size_to.is_some() && flags & flags::ALLOW_COMPACTION == 0 {
            bail!(
                "{:#x}: a compacted size without ALLOW_COMPACTION",
                desc.dest
            );
        }
        let src = if updating {
            Some(self.live[&source].accel.clone())
        } else {
            None
        };
        let dst = self.object(dev, desc.dest, desc.kind, desc.dest_len)?;
        list.build_accel(
            &dst,
            src.as_deref(),
            desc.kind,
            flags,
            &inputs,
            desc.scratch,
            compacted_size_to,
        );
        let l = self.live.get_mut(&desc.dest).expect("made above");
        l.flags = flags;
        l.built = true;
        self.stats.builds += 1;
        self.stats.updates += u64::from(updating);
        self.stats.update_fallbacks += u64::from(fell_back);
        Ok(())
    }

    /// `CopyRaytracingAccelerationStructure` in `mode` ([`COPY_CLONE`],
    /// [`COPY_COMPACT`]) into `dest..dest + dest_len`.
    pub fn copy(
        &mut self,
        dev: &D,
        list: &mut D::List,
        dest: u64,
        dest_len: u64,
        source: u64,
        mode: u32,
    ) -> Result<()>
    where
        D::List: AccelList<D>,
    {
        let compact = match mode {
            COPY_CLONE => false,
            COPY_COMPACT => true,
            m => bail!("copy mode {m} is not taken"),
        };
        let s = self
            .live
            .get(&source)
            .filter(|s| s.built)
            .ok_or_else(|| anyhow!("{source:#x}: no structure to copy"))?;
        let (kind, flags, src) = (s.kind, s.flags, s.accel.clone());
        if compact {
            ensure!(
                flags & flags::ALLOW_COMPACTION != 0,
                "{source:#x}: compacting a structure built without ALLOW_COMPACTION"
            );
        } else {
            ensure!(
                dest_len >= s.len,
                "{dest:#x}: a clone of {} bytes into {dest_len}",
                s.len
            );
        }
        let dst = self.object(dev, dest, kind, dest_len)?;
        list.copy_accel(&dst, &src, compact);
        let l = self.live.get_mut(&dest).expect("made above");
        l.flags = flags;
        l.built = true;
        self.stats.copies += 1;
        self.stats.compactions += u64::from(compact);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
