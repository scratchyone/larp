//! The VS-split of a mesh program (`LARP_MESH_AS_VS`): a template mesh
//! program lowered to a vertex program keyed by `SV_VertexID` and an index
//! compute program that writes the group's triangles into an index buffer.
//!
//! Binding contract with the host (`larp-gpu`):
//! - [`MeshSplit::vs`] and [`MeshSplit::index_cs`] carry the mesh program's
//!   own binding vectors (user data, samplers, root views, tables, ...) and
//!   declare the same resources at the same registers and spaces, so the
//!   host binds them with the mesh program's root parameters in its order.
//! - The index program also declares `u0` in [`SPLIT_INDEX_SPACE`], a raw
//!   buffer bound as a root UAV: index `k` of slot `p` of group `g` is the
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

/// The register space of the index program's index buffer (`u0`).
pub const SPLIT_INDEX_SPACE: u32 = super::bitcode::opt::SPLIT_INDEX_SPACE;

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
    let (_, _, split) = splits
        .into_iter()
        .rev()
        .find(|(dxil, ..)| *dxil == ms.dxil)
        .ok_or(refused("the translation was not split"))?;
    let split = split.map_err(refused)?;
    let stage = |stage, dxil| HostShader { stage, dxil, ..ms.clone() };
    let split = MeshSplit {
        vs: stage(HwStage::Vs, split.vs),
        index_cs: stage(HwStage::Cs, split.cs),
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
    let ms = ms.ok()?;
    splits.into_iter().rev().find(|(dxil, ..)| *dxil == ms.dxil).and_then(|(_, class, _)| class)
}

fn refused(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}
