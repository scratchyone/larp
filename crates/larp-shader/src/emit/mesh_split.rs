//! The VS-split of a mesh program (`LARP_MESH_AS_VS`): a template mesh
//! program lowered to a vertex program keyed by `SV_VertexID` and an index
//! compute program that writes the group's triangles into an index buffer.
//!
//! Binding contract with the host (`larp-gpu`):
//! - [`MeshSplit::vs`] and [`MeshSplit::index_cs`] carry the mesh program's
//!   own binding vectors (user data, samplers, root views, tables, ...) and
//!   declare the same resources at the same registers and spaces, so the
//!   host binds them with the mesh program's root parameters in its order.
//! - The index program also declares `u<SPLIT_INDEX_SLOT>` in
//!   [`SPLIT_INDEX_SPACE`] (the host's root view space), a raw buffer bound as
//!   a root UAV after the mesh program's own (the last of
//!   [`MeshSplit::index_cs`]'s `root_uavs`): index `k` of slot `p` of group `g` is the
//!   `u32` at byte `((g * max_prims + p) * 3 + k) * 4`, value
//!   `g * lanes + local`. Every slot `0..max_prims` of the group is written;
//!   an unused or culled slot is `(g * lanes, g * lanes, g * lanes)`.
//!   `g` is `SV_GroupID.x` of `Dispatch(x, 1, 1)`.
//! - The vertex program reads only `SV_VertexID` (no input layout):
//!   `g = id / lanes`, `lane = id % lanes`. The host draws
//!   `DrawIndexedInstanced(x * max_prims * 3, 1, 0, 0, 0)`, `R32_UINT`
//!   indices, triangle lists.

//!
//! How the two programs are made, and what is refused: `bitcode::opt::mesh_split`.

use super::{HostShader, HwStage, translate_mesh_for};
use crate::ShaderError;

/// The register space of the index program's index buffer.
pub const SPLIT_INDEX_SPACE: u32 = super::bitcode::opt::SPLIT_INDEX_SPACE;
/// The register (`u<SPLIT_INDEX_SLOT>`) of the index program's index buffer.
pub const SPLIT_INDEX_SLOT: u8 = super::bitcode::opt::SPLIT_INDEX_SLOT;

/// A mesh program split into a vertex program and an index program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshSplit {
    /// The vertex program (stage vertex).
    pub vs: HostShader,
    /// The index program (stage compute, `numthreads(lanes, 1, 1)`).
    pub index_cs: HostShader,
    /// Vertices a group owns in the vertex numbering.
    pub lanes: u32,
    /// Triangle slots a group writes.
    pub max_prims: u32,
    /// The index program for a run of draws in one dispatch (None: not made
    /// yet): group `g` finds its draw in a table (`t0` in
    /// [`SPLIT_BATCH_SPACE`]), and reads that draw's user data (`t1` there).
    pub index_cs_batched: Option<HostShader>,
}

/// The register space of a batched index program's run of draws: `b0`
/// (draws, groups), `t0` (the draw table), `t1` (the draws' user data).
pub const SPLIT_BATCH_SPACE: u32 = 8;

/// The VS-split of the mesh program `container` for a pipeline with the
/// pixel stage `pixel` (as [`super::translate_mesh_for`]). An error when the
/// split is not provably exact: the host keeps the mesh pipeline.
pub fn translate_mesh_split(container: &[u8], pixel: Option<&[u8]>) -> Result<MeshSplit, ShaderError> {
    split_of(|| translate_mesh_for(container, pixel)).map(|(_, split)| split)
}

/// Whether the uncut split of a mesh program ([`split_mesh_program`]: every
/// vertex output kept) serves a pipeline with the pixel stage `pixel`,
/// without translating anything. Not `translate_mesh_split(ms, None)`: that
/// is the split for a pipeline with no pixel stage, every varying cut. It makes
/// the refusals [`translate_mesh_split`] makes for a pixel stage. `ms` is the
/// mesh program's translation's container, `pixel` the pixel stage's. The
/// vertex program keeps every output of the mesh program at its row and
/// channels, as the uncut mesh program the host links with every pixel
/// stage.
pub fn split_pixel_compatible(ms: &[u8], pixel: &[u8]) -> Result<(), ShaderError> {
    use crate::dxbc::{Container, FourCC};
    let sig = |c: &[u8], part| -> Result<Vec<super::container::SigElement>, ShaderError> {
        Container::parse(c)?.part(part).map_or(Ok(Vec::new()), |p| super::signature(p.data))
    };
    let prims = sig(ms, FourCC::PSG1)?;
    for i in sig(pixel, FourCC::ISG1)? {
        // render target and viewport array indices, the primitive's id
        if matches!(i.kind, 4 | 5 | 10) {
            return Err(refused("the pixel stage reads a primitive's system value"));
        }
        if prims.iter().any(|p| p.index == i.index && p.name.eq_ignore_ascii_case(&i.name)) {
            return Err(refused("the pixel stage reads a per-primitive output"));
        }
    }
    Ok(())
}

/// [`translate_mesh_split`] of the mesh program as [`super::translate`] makes it
/// (every output kept: no pixel stage to cut them for), with that translation.
pub fn split_mesh_program(container: &[u8]) -> Result<(HostShader, MeshSplit), ShaderError> {
    split_of(|| super::translate(container))
}

fn split_of(translate: impl FnOnce() -> Result<HostShader, ShaderError>) -> Result<(HostShader, MeshSplit), ShaderError> {
    let (ms, splits) = super::shader::splitting(translate);
    let ms = ms?;
    if ms.stage != HwStage::Ms {
        return Err(refused("not a mesh program"));
    }
    let (_, split) = only(splits)?;
    let split = split.map_err(refused)?;
    let stage = |stage, dxil| HostShader { stage, dxil, ..ms.clone() };
    let mut index_cs = stage(HwStage::Cs, split.cs);
    index_cs.root_uavs.push(SPLIT_INDEX_SLOT);
    let split = MeshSplit {
        vs: stage(HwStage::Vs, split.vs),
        index_cs,
        lanes: split.lanes,
        max_prims: split.max_prims,
        index_cs_batched: None,
    };
    Ok((ms, split))
}

/// A key of the computation of the position (and depth) outputs of the mesh
/// program in `container` (as [`super::translate`] makes it): a hash of what
/// their stores need, by operation and type down to constants, inputs and
/// memory reads, before the clean-up. Two programs that compute their
/// positions by the same operations from the same inputs have the same key,
/// whether or not they split; programs that differ only in branches may share
/// one (a key groups more programs, never fewer). None: not a mesh program,
/// one that does not translate, or one that stores no position.
pub fn mesh_position_class(container: &[u8]) -> Option<[u8; 32]> {
    let (ms, splits) = super::shader::splitting(|| super::translate(container));
    ms.ok()?;
    only(splits).ok()?.0
}

/// The one mesh program a translation finished: refused when it finished
/// none, or more than one (which of them it returned is not known).
fn only<T>(splits: Vec<T>) -> Result<T, ShaderError> {
    let mut splits = splits.into_iter();
    match (splits.next(), splits.next()) {
        (Some(one), None) => Ok(one),
        (None, _) => Err(refused("the translation was not split")),
        (Some(_), Some(_)) => Err(refused("the translation finished more than one mesh program")),
    }
}

static SPLIT_DEBUG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether splits print why they stop, on stderr (a diagnostic for offline
/// tools: no translation reads it).
pub fn set_split_debug(on: bool) {
    SPLIT_DEBUG.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn split_debug() -> bool {
    SPLIT_DEBUG.load(std::sync::atomic::Ordering::Relaxed)
}

fn refused(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}
