//! Mesh dispatches drawn as vertex-split indexed draws (`LARP_MESH_AS_VS`).
//!
//! The title's template mesh programs are vertex programs keyed by group
//! and lane plus a small index program
//! (`larp_shader::emit::translate_mesh_split`). A mesh pipeline whose
//! program splits gets two host pipelines more when it is made
//! (`crate::pipeline::host`): a compute pipeline of the index program and
//! a graphics pipeline of the vertex program with the title's pixel stage
//! and fixed-function state. A `DispatchMesh(x, 1, 1)` through it is drawn
//! (`crate::draw`) as:
//!
//! 1. the graphics pipeline bound as the mesh pipeline would be (the same
//!    root parameters in the same order; the mesh program's are visible to
//!    the vertex stage);
//! 2. the graphics root arguments of the mesh program's parameters set
//!    again at the compute bind point, the list's index place as the index
//!    program's root UAV, and `Dispatch(x, 1, 1)` of the index program;
//! 3. a barrier from its writes to the index fetch;
//! 4. `DrawIndexedInstanced(x * max_prims * 3, 1, 0, 0, 0)` of 32-bit
//!    indices, a triangle list;
//! 5. what the title set put back: the compute root signature and pipeline
//!    are set again by its next dispatch, the index buffer and topology by
//!    its next draw.
//!
//! Anything else (dispatches over more than one row of groups, indirect
//! mesh dispatches, a pipeline whose split was refused or not made) runs
//! the mesh pipeline as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Mesh programs whose split translated, and those it refused.
pub(crate) static TRANSLATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Mesh pipelines that got their split pipelines, and those whose split
/// pipelines the host did not make.
pub(crate) static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Mesh dispatches drawn split; through a split pipeline but run as mesh
/// dispatches (see [`Fallback`]).
pub(crate) static DRAWN: AtomicU64 = AtomicU64::new(0);
pub(crate) static FELL_BACK: [AtomicU64; Fallback::COUNT] = [const { AtomicU64::new(0) }; Fallback::COUNT];

/// Why a mesh dispatch through a pipeline with a split ran as a mesh
/// dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// More than one row of groups (the vertex program numbers groups by x alone).
    Rows = 0,
    /// The index count passes 32 bits.
    TooMany,
    /// No index place on the list.
    NoPlace,
    /// A root argument of the mesh program not known on the list.
    Unknown,
    /// An indirect mesh dispatch.
    Indirect,
}

impl Fallback {
    pub(crate) const COUNT: usize = 5;
}

/// Counts a mesh dispatch run as one for `why`, said once a reason.
pub(crate) fn fell_back(why: Fallback) {
    let n = FELL_BACK[why as usize].fetch_add(1, Relaxed);
    if n == 0 {
        tracing::info!(?why, "mesh as vs: a dispatch through a split pipeline ran as a mesh dispatch");
    }
}

/// The split of the mesh program `hash` translated (`Ok`) or was refused.
pub(crate) fn translated(hash: &str, result: Result<(), &larp_shader::ShaderError>) {
    match result {
        Ok(()) => {
            TRANSLATED[0].fetch_add(1, Relaxed);
            tracing::debug!(hash, "mesh as vs: split");
        }
        Err(e) => {
            TRANSLATED[1].fetch_add(1, Relaxed);
            tracing::debug!(hash, error = %e, "mesh as vs: not split");
        }
    }
}

/// A split mesh dispatch was drawn: said at the first and every power of
/// two after, with the counts so far.
pub(crate) fn drawn() {
    let n = DRAWN.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let fell: Vec<u64> = FELL_BACK.iter().map(|c| c.load(Relaxed)).collect();
        tracing::info!(
            drawn = n,
            programs_split = TRANSLATED[0].load(Relaxed),
            programs_refused = TRANSLATED[1].load(Relaxed),
            pipelines_split = MADE[0].load(Relaxed),
            pipelines_unmade = MADE[1].load(Relaxed),
            ?fell,
            "mesh as vs: split dispatches drawn"
        );
    }
}

/// The host pipelines of a mesh pipeline's split.
pub(crate) struct SplitHost {
    /// The vertex program, the title's pixel stage and its state, bound as
    /// the mesh pipeline binds (its stages are the mesh pipeline's).
    pub(crate) gfx: crate::pipeline::host::HostPipeline,
    /// The index program and its root signature: the mesh program's root
    /// parameters `0..mirrored`, visible to it, and the index place's root
    /// UAV at `out_param`.
    pub(crate) cs: ID3D12PipelineState,
    pub(crate) cs_root: ID3D12RootSignature,
    pub(crate) cs_unk: Option<windows::core::IUnknown>,
    pub(crate) cs_root_unk: Option<windows::core::IUnknown>,
    pub(crate) mirrored: u32,
    pub(crate) out_param: u32,
    /// The triangle slots a group writes.
    pub(crate) max_prims: u32,
}

// SAFETY: D3D12 pipeline states and root signatures are free-threaded.
unsafe impl Send for SplitHost {}
// SAFETY: as above.
unsafe impl Sync for SplitHost {}

impl SplitHost {
    /// The indices a dispatch of `groups` draws and the bytes of its index
    /// place, or why it runs as a mesh dispatch.
    pub(crate) fn plan(&self, groups: [u32; 3]) -> Result<(u32, u64), Fallback> {
        plan(groups, self.max_prims)
    }
}

/// [`SplitHost::plan`] for `max_prims` slots a group.
pub(crate) fn plan(groups: [u32; 3], max_prims: u32) -> Result<(u32, u64), Fallback> {
    if groups[1] != 1 || groups[2] != 1 {
        return Err(Fallback::Rows);
    }
    let count = u64::from(groups[0]) * u64::from(max_prims) * 3;
    let count = u32::try_from(count).map_err(|_| Fallback::TooMany)?;
    // Root UAV addresses are 4-byte aligned; places are 256-aligned anyway.
    Ok((count, (u64::from(count) * 4).next_multiple_of(256)))
}

/// The view of `bytes` of the index place at `gpu`, 32-bit indices.
pub(crate) fn index_view(gpu: u64, count: u32) -> D3D12_INDEX_BUFFER_VIEW {
    D3D12_INDEX_BUFFER_VIEW {
        BufferLocation: gpu,
        SizeInBytes: count.saturating_mul(4),
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
    }
}

/// A root argument the graphics bind point has for a mesh program's
/// parameter, set again at the compute bind point for the index program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mirror<'a> {
    Constants(&'a [u32]),
    Srv(u64),
    Cbv(u64),
    Uav(u64),
    Table(u64),
}

/// Records a split mesh dispatch of `x` groups into `l`, whose graphics
/// bind point has the split's graphics pipeline, root signature and
/// arguments set: the index program (`cs` under `cs_root`) with `args` at
/// its parameters `0..`, the index place at `gpu` as its root UAV
/// `out_param`, `Dispatch(x, 1, 1)`; `between` (the barrier from its
/// writes to the index fetch); then `gfx` set again and `count` 32-bit
/// indices drawn from the place as a triangle list.
///
/// # Safety
/// An open direct list; live pipelines and root signatures whose
/// parameters `args` fit; `gpu` a place of `count` indices (rounded to
/// 256 bytes) the list owns.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record<'a>(
    l: &ID3D12GraphicsCommandList,
    cs_root: &ID3D12RootSignature,
    cs: &ID3D12PipelineState,
    gfx: &ID3D12PipelineState,
    args: impl Iterator<Item = Mirror<'a>>,
    out_param: u32,
    (x, count, gpu): (u32, u32, u64),
    between: impl FnOnce(),
) {
    // SAFETY: the caller's.
    unsafe {
        l.SetComputeRootSignature(cs_root);
        l.SetPipelineState(cs);
        for (i, a) in args.enumerate() {
            let i = i as u32;
            match a {
                Mirror::Constants(words) => l.SetComputeRoot32BitConstants(i, words.len() as u32, words.as_ptr().cast(), 0),
                Mirror::Srv(v) => l.SetComputeRootShaderResourceView(i, v),
                Mirror::Cbv(v) => l.SetComputeRootConstantBufferView(i, v),
                Mirror::Uav(v) => l.SetComputeRootUnorderedAccessView(i, v),
                Mirror::Table(v) => l.SetComputeRootDescriptorTable(i, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: v }),
            }
        }
        l.SetComputeRootUnorderedAccessView(out_param, gpu);
        l.Dispatch(x, 1, 1);
    }
    between();
    // SAFETY: the caller's.
    unsafe {
        l.SetPipelineState(gfx);
        l.IASetIndexBuffer(Some(&index_view(gpu, count)));
        l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        l.DrawIndexedInstanced(count, 1, 0, 0, 0);
    }
}

/// The root parameter visibility a mesh program's parameter takes in the
/// split's graphics root signature: the vertex stage's for the mesh
/// stage's, others as they were.
pub(crate) fn vertex_visibility(v: i32) -> i32 {
    if v == D3D12_SHADER_VISIBILITY_MESH.0 { D3D12_SHADER_VISIBILITY_VERTEX.0 } else { v }
}

/// The blend state of a pipeline made without its pixel stage
/// (`LARP_MESH_NULL_PS`): no target written.
pub(crate) fn null_blend(mut blend: D3D12_BLEND_DESC) -> D3D12_BLEND_DESC {
    for rt in &mut blend.RenderTarget {
        rt.RenderTargetWriteMask = 0;
    }
    blend
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_split_plan_sizes_one_row_of_groups() {
        assert_eq!(plan([1, 1, 1], 128), Ok((384, 1536)));
        assert_eq!(plan([3, 1, 1], 1), Ok((9, 256)));
        assert_eq!(plan([0, 1, 1], 128), Ok((0, 0)));
        assert_eq!(plan([65_535, 1, 1], 128), Ok((65_535 * 384, (65_535u64 * 384 * 4).next_multiple_of(256))));
    }

    #[test]
    fn mesh_split_plan_refuses_rows_and_overflow() {
        assert_eq!(plan([4, 2, 1], 128), Err(Fallback::Rows));
        assert_eq!(plan([4, 1, 3], 128), Err(Fallback::Rows));
        assert_eq!(plan([u32::MAX, 1, 1], 128), Err(Fallback::TooMany));
    }

    #[test]
    fn mesh_split_visibility_moves_mesh_to_vertex_only() {
        assert_eq!(vertex_visibility(D3D12_SHADER_VISIBILITY_MESH.0), D3D12_SHADER_VISIBILITY_VERTEX.0);
        assert_eq!(vertex_visibility(D3D12_SHADER_VISIBILITY_PIXEL.0), D3D12_SHADER_VISIBILITY_PIXEL.0);
        assert_eq!(vertex_visibility(D3D12_SHADER_VISIBILITY_ALL.0), D3D12_SHADER_VISIBILITY_ALL.0);
    }

    #[test]
    fn mesh_split_null_blend_writes_no_target() {
        let mut b = D3D12_BLEND_DESC::default();
        for rt in &mut b.RenderTarget {
            rt.RenderTargetWriteMask = 0xf;
            rt.BlendEnable = true.into();
        }
        let n = null_blend(b);
        assert!(n.RenderTarget.iter().all(|rt| rt.RenderTargetWriteMask == 0));
        assert!(n.RenderTarget.iter().all(|rt| rt.BlendEnable.as_bool()));
    }
}
