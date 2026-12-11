//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use larp_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::{Shader, Translated};
use crate::host::host;

#[cfg(test)]
#[path = "host/tests.rs"]
mod tests;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    described: OnceLock<String>,
}

// SAFETY: `inputs`'s `SemanticName` pointers reference the `CString` heap buffers owned by
// `names`; after construction the state is only read.
unsafe impl Send for GraphicsState {}
// SAFETY: as above.
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            described: OnceLock::new(),
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

/// The blend of a pipeline's "under" variant, of a pipeline that blends
/// into `targets` targets as `blend` says: its source term taken out
/// (source factor zero), so that drawn over a target cleared to one, its
/// red channel is the factor the pipeline's blend gives what lies under
/// (`out = src * f(src) + under * g(src)` leaves `g(src)`). Exactly what
/// the pipeline's draw over white less its draw over black leaves, in one
/// draw into one channel. None where the pipeline draws into several
/// targets, does not blend, blends by a logic operation, gives what lies
/// under a factor that is not one number for all channels of the source
/// alone (one of the destination, a colour) or combines the terms other
/// than by adding them or taking the source term from the other.
pub(crate) fn under_blend(blend: &D3D12_BLEND_DESC, targets: u32) -> Option<D3D12_BLEND_DESC> {
    let title = blend.RenderTarget[0];
    if targets != 1 || !title.BlendEnable.as_bool() || title.LogicOpEnable.as_bool() {
        return None;
    }
    let per_pixel = matches!(
        title.DestBlend,
        D3D12_BLEND_ZERO
            | D3D12_BLEND_ONE
            | D3D12_BLEND_SRC_ALPHA
            | D3D12_BLEND_INV_SRC_ALPHA
            | D3D12_BLEND_SRC1_ALPHA
            | D3D12_BLEND_INV_SRC1_ALPHA
    );
    if !per_pixel || !matches!(title.BlendOp, D3D12_BLEND_OP_ADD | D3D12_BLEND_OP_REV_SUBTRACT) {
        return None;
    }
    let ours = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        LogicOpEnable: false.into(),
        SrcBlend: D3D12_BLEND_ZERO,
        DestBlend: title.DestBlend,
        BlendOp: title.BlendOp,
        SrcBlendAlpha: D3D12_BLEND_ZERO,
        DestBlendAlpha: D3D12_BLEND_ONE,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_RED.0 as u8,
    };
    Some(D3D12_BLEND_DESC {
        AlphaToCoverageEnable: blend.AlphaToCoverageEnable,
        IndependentBlendEnable: false.into(),
        RenderTarget: [ours; 8],
    })
}

impl GraphicsState {
    /// Whether a draw can set the quad sample mask with this pipeline (the
    /// title's dithered fade-in, `super::quad_pipeline`): depth-tested,
    /// depth format 20, triangles, one sample. Every quad mask variant seen
    /// in a catalog was of such a pipeline, but most pipelines of that kind
    /// never get one asked for.
    pub(crate) fn takes_quad_mask(&self) -> bool {
        self.depth.DepthEnable.as_bool() && self.depth_format.0 == 20 && self.topology.0 == 3 && self.samples.Count == 1
    }

    /// Whether `mask` (from `State::set_quad_mask`) leaves out some — but not
    /// all — pixels of the 2x2 quad relative to this pipeline's sample count
    /// and sample mask, matching `draw::State::quad_class_of` before the host
    /// pipeline is created.
    pub(crate) fn quad_mask_needs_variant(&self, mask: u64) -> bool {
        let samples = self.samples.Count.max(1);
        let all = if samples >= 16 { 0xffff } else { (1u32 << samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == self.sample_mask & all) {
            return false;
        }
        fields.iter().any(|&f| f != 0)
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        self.described.take();
        true
    }

    /// Installs input layout elements directly from owned semantic names and
    /// `[semantic_index, format, input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`
    /// records (matching `read(12, ...)` without an intermediate copy).
    pub(crate) fn set_input_layout(
        &mut self,
        names: Vec<CString>,
        fields: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.names = names;
        self.inputs = self
            .names
            .iter()
            .zip(fields)
            .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
    }

    /// The state of the "under" variant of a pipeline drawing into one
    /// target ([`under_blend`]): the same but for its blend and its one
    /// target, of `format`. None where its blend gives what lies under no
    /// factor of the source alone, or it draws into several targets or
    /// samples.
    pub(crate) fn under_variant(&self, format: DXGI_FORMAT) -> Option<GraphicsState> {
        if self.samples.Count != 1 {
            return None;
        }
        let blend = under_blend(&self.blend, self.targets.NumRenderTargets)?;
        let names = self.names.clone();
        let inputs = self
            .inputs
            .iter()
            .zip(&names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC { SemanticName: PCSTR(name.as_ptr().cast()), ..*e })
            .collect();
        let mut targets = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
        targets.RTFormats[0] = format;
        Some(GraphicsState {
            blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            depth_bounds: self.depth_bounds,
            inputs,
            names,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets,
            depth_format: self.depth_format,
            samples: self.samples,
            described: OnceLock::new(),
        })
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    /// Cached across calls for the current state.
    pub(crate) fn describe(&self) -> &str {
        self.described.get_or_init(|| self.format_description())
    }

    fn format_description(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(512);
        let bounds = if self.depth_bounds { " depth-bounds" } else { "" };
        let _ = write!(
            out,
            "{:?} {} {:?} {:?}{bounds} [",
            self.blend, self.sample_mask, self.rasterizer, self.depth,
        );
        let mut input = String::with_capacity(64);
        for (i, (e, name)) in self.inputs.iter().zip(&self.names).enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            input.clear();
            let _ = write!(
                input,
                "{name:?} {} {} {} {} {} {}",
                e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
            );
            let _ = write!(out, "{input:?}");
        }
        let _ = write!(
            out,
            "] {} {} {:?} {} {:?}",
            self.strip_cut.0, self.topology.0, self.targets, self.depth_format.0, self.samples
        );
        out
    }

    #[cfg(test)]
    fn describe_legacy(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // Saturating: a catalog record can name an offset near
                // u32::MAX, which wrapped (or panicked in debug) here.
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
#[derive(Clone)]
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`larp_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// When serving an old-gen rolling PSO without running the new-gen CPU translator,
    /// carries the exact old-gen `Translated` whose DXIL and bindings match `HostPipeline::pso`.
    pub(crate) override_translated: Option<Arc<super::Translated>>,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Arc<Plan>,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<larp_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
    /// The program's user data (`HostShader::user_data`) in order, each run
    /// of root constants that lands on consecutive dwords one copy.
    pub(crate) user: Vec<UserOp>,
    /// The user data `user` was laid out from (its address and length):
    /// a bind with another program's reads its entries one by one.
    pub(crate) user_of: (usize, usize),
}

/// One step of a stage's user data ([`Plan::user`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UserOp {
    /// Dwords `dword..dword + len` of the root constants at root
    /// parameter `slot`, to user-data dwords `index..index + len`.
    Constants { index: u32, slot: u8, dword: u32, len: u32 },
    /// One entry, read as the program gives it.
    One(larp_shader::emit::UserData),
}

/// [`Plan::user`] of `user_data`.
pub(crate) fn user_ops(user_data: &[larp_shader::emit::UserData]) -> Vec<UserOp> {
    use larp_shader::RootType;
    let mut ops: Vec<UserOp> = Vec::new();
    for u in user_data {
        if u.root == RootType::Constants {
            if let Some(UserOp::Constants { index, slot, dword, len }) = ops.last_mut()
                && *slot == u.slot
                && index.checked_add(*len) == Some(u.index)
                && dword.checked_add(*len) == Some(u.dword)
            {
                *len += 1;
                continue;
            }
            ops.push(UserOp::Constants { index: u.index, slot: u.slot, dword: u.dword, len: 1 });
        } else {
            ops.push(UserOp::One(*u));
        }
    }
    ops
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<larp_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    pub(super) fn of(t: &Translated) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != larp_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
            user: user_ops(&host.user_data),
            user_of: (host.user_data.as_ptr() as usize, host.user_data.len()),
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        if let Some(ref tr) = self.override_translated {
            return tr;
        }
        // As made: a reload since gives a pipeline made after it a stage of its own.
        if self.quad { self.shader.quad_made() } else { self.shader.base_translated() }
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Pre-cast `IUnknown` handles so `State::bind` skips COM `QueryInterface` per switch.
    pub(crate) pso_unk: Option<windows::core::IUnknown>,
    pub(crate) root_unk: Option<windows::core::IUnknown>,
    /// Created on the first indirect dispatch that needs a group base.
    pub(crate) split_signature: std::sync::OnceLock<Option<ID3D12CommandSignature>>,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`larp_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: std::sync::Arc<str>,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
    /// Precomputed `(root_param, dword_index)` for `USER_GROUP_BASE` on compute pipelines.
    pub(crate) group_base: Option<(u32, u32)>,
    /// A mesh pipeline's vertex split (`crate::meshsplit`), made with it
    /// under `LARP_MESH_AS_VS`.
    pub(crate) mesh_split: Option<Box<LazySplit>>,
}

static HOST_PIPELINES_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn host_pipelines_alive() -> u64 {
    HOST_PIPELINES_ALIVE.load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for HostPipeline {
    fn drop(&mut self) {
        HOST_PIPELINES_ALIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Controls whether `HostPipeline::new_with_mode` may serve an ABI-compatible
/// old-gen PSO from `.plib` while the new-translator DXIL compiles in the background.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BuildMode {
    Normal,
    ForceNewGen,
}

/// Output of [`HostPipeline::new_with_mode`].
pub(crate) struct BuiltPipeline {
    pub(crate) host: HostPipeline,
    /// `true` when `host.pso` was loaded from an ABI-compatible previous-gen
    /// `.plib` / `VICBLOB1` entry and needs a background rolling upgrade.
    pub(crate) used_old_gen: bool,
}

struct OldGenCandidate {
    plib_name: String,
    stage_dxils: Vec<Vec<u8>>,
    stage_shader_keys: Vec<[u8; 32]>,
    from_legacy_95bc573: bool,
}

fn root_keys_for_stage(
    t: &larp_shader::emit::HostShader,
    visibility: D3D12_SHADER_VISIBILITY,
    param_keys: &mut Vec<RootParamKey>,
    sampler_keys: &mut Vec<StaticSamplerKey>,
) {
    let dwords = t.user_data_dwords();
    if dwords > 0 {
        param_keys.push(RootParamKey::Constants {
            shader_register: 0,
            register_space: USER_DATA_SPACE,
            num_32bit_values: dwords,
            visibility: visibility.0,
        });
    }
    for (slots, kind) in [
        (&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV),
        (&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
        (&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
    ] {
        for &slot in slots {
            let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
            let tabled = if uav {
                !(slot == larp_shader::emit::SLOT_FAULTS
                    || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                    || crate::rt::is_positions_slot(slot))
            } else {
                kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == larp_shader::emit::SLOT_TABLES
            };
            if tabled {
                param_keys.push(RootParamKey::Table {
                    uav,
                    base_register: u32::from(slot),
                    register_space: ROOT_CBV_SPACE,
                    visibility: visibility.0,
                });
            } else {
                param_keys.push(RootParamKey::Descriptor {
                    kind: kind.0,
                    shader_register: u32::from(slot),
                    register_space: ROOT_CBV_SPACE,
                    visibility: visibility.0,
                });
            }
        }
    }
    for (n, s) in t.static_samplers.iter().enumerate() {
        sampler_keys.push(StaticSamplerKey {
            filter: s.filter as i32,
            address: [s.address[0] as i32, s.address[1] as i32, s.address[2] as i32],
            mip_lod_bias_bits: s.mip_lod_bias.to_bits(),
            max_anisotropy: s.max_anisotropy,
            comparison: s.comparison as i32,
            border: s.border as i32,
            min_lod_bits: s.min_lod.to_bits(),
            max_lod_bits: s.max_lod.to_bits(),
            shader_register: n as u32,
            register_space: SAMPLER_SPACE,
            visibility: visibility.0,
        });
    }
}

/// Resolves an ABI-verified previous-gen `.plib` / `VICBLOB1` fallback for a
/// pipeline whose current-gen DXIL is not yet compiled in `.plib`.
///
/// Checks `rolling-fallback.bin` first; if absent (first jump from Rachel's
/// existing `95bc573` / `bb09b20` cache), probes `shaders/` in O(1) for the
/// `95bc573` `VSH1` entries and verifies both root-signature equality and
/// per-pipeline `abi_hash` equality before accepting the fallback.
#[allow(clippy::too_many_arguments)]
fn resolve_old_gen_fallback(
    pending_key_str: Option<&str>,
    kind: &str,
    domain_kind: &str,
    root_blob: &[u8],
    new_params: &[RootParamKey],
    new_samplers: &[StaticSamplerKey],
    state: &str,
    quad_stage: Option<&Arc<Shader>>,
    rects: bool,
    new_abi_hash: [u8; 16],
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    new_translations: &[&super::Translated],
) -> Option<OldGenCandidate> {
    use std::sync::atomic::Ordering::Relaxed;
    let pending_key = pending_key_str.and_then(super::blobs::parse_hex_key_16)?;
    // Real stages that came from title containers (excluding synthetic quad_mask_stage).
    if quad_stage.is_some() {
        return None;
    }

    let verify_old_shaders = |old_hosts: Vec<larp_shader::emit::HostShader>,
                              old_keys: Vec<[u8; 32]>,
                              expected_plib: Option<&str>,
                              from_legacy: bool|
     -> Option<OldGenCandidate> {
        if old_hosts.len() != stages.len() {
            return None;
        }
        // Verify exact D3D12 root signature equality in memory.
        let mut old_params = Vec::with_capacity(new_params.len());
        let mut old_samplers = Vec::with_capacity(new_samplers.len());
        for (h, &(_, vis, _)) in old_hosts.iter().zip(stages.iter()) {
            root_keys_for_stage(h, vis, &mut old_params, &mut old_samplers);
        }
        if old_params != new_params || old_samplers != new_samplers {
            super::rolling::METRICS.abi_refused.fetch_add(1, Relaxed);
            static LOGGED_ROOT_REFUSED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_ROOT_REFUSED.swap(true, Relaxed) {
                tracing::info!(
                    kind,
                    from_legacy,
                    params_match = old_params == new_params,
                    samplers_match = old_samplers == new_samplers,
                    old_params = old_params.len(),
                    new_params = new_params.len(),
                    old_samplers = old_samplers.len(),
                    new_samplers = new_samplers.len(),
                    "rolling shaders: first ABI refusal (root signature mismatch)"
                );
            }
            return None;
        }
        // Verify exact per-pipeline host ABI equality.
        let old_stage_abis: Vec<super::rolling::StageAbi<'_>> = old_hosts
            .iter()
            .zip(stages.iter())
            .zip(new_translations.iter())
            .map(|((h, &(_, _, stage_quad)), t)| super::rolling::StageAbi {
                stage: h.stage,
                user_data: &h.user_data,
                root_cbvs: &h.root_cbvs,
                root_srvs: &h.root_srvs,
                root_uavs: &h.root_uavs,
                root_indexed_views: &h.root_indexed_views,
                half_views: &h.half_views,
                half_accesses: h.half_accesses,
                slot_views: &h.slot_views,
                threads: t.threads,
                stores: t.stores,
                stores_by_address: t.stores_by_address,
                stores_images: t.stores_images,
                quad: stage_quad,
            })
            .collect();
        let old_abi_hash = super::rolling::compute_pipeline_abi_hash(
            kind,
            root_blob,
            state,
            false,
            rects,
            &old_stage_abis,
        );
        if old_abi_hash != new_abi_hash {
            super::rolling::METRICS.abi_refused.fetch_add(1, Relaxed);
            static LOGGED_ABI_REFUSED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_ABI_REFUSED.swap(true, Relaxed) {
                let first_diff = old_hosts
                    .iter()
                    .zip(new_translations.iter())
                    .enumerate()
                    .find_map(|(i, (o, n))| {
                        let nh = &n.host;
                        if o.stage != nh.stage { Some((i, "stage")) }
                        else if o.user_data != nh.user_data { Some((i, "user_data")) }
                        else if o.root_cbvs != nh.root_cbvs { Some((i, "root_cbvs")) }
                        else if o.root_srvs != nh.root_srvs { Some((i, "root_srvs")) }
                        else if o.root_uavs != nh.root_uavs { Some((i, "root_uavs")) }
                        else if o.root_indexed_views != nh.root_indexed_views { Some((i, "root_indexed_views")) }
                        else if o.half_views != nh.half_views { Some((i, "half_views")) }
                        else if o.half_accesses != nh.half_accesses { Some((i, "half_accesses")) }
                        else if o.slot_views != nh.slot_views { Some((i, "slot_views")) }
                        else { None }
                    });
                tracing::info!(
                    kind,
                    from_legacy,
                    first_diff = ?first_diff,
                    "rolling shaders: first ABI refusal (stage ABI mismatch)"
                );
            }
            return None;
        }
        // Build the exact DXIL stage byte slices (including optional rectangle GS).
        let has_ps = stages.len() >= 2;
        let mut stage_dxils: Vec<Vec<u8>> = old_hosts.into_iter().map(|h| h.dxil).collect();
        if rects {
            let ps = if has_ps { stage_dxils.get(1).map(|v| v.as_slice()) } else { None };
            let gs = larp_shader::emit::rect_list_gs(&stage_dxils[0], ps).ok()?;
            if !has_ps {
                // Keep index 1 reserved for PS (empty) so GS is always at index 2.
                stage_dxils.push(Vec::new());
            }
            stage_dxils.push(gs);
        }
        // Compute exact content-addressed `.plib` name for the old-gen DXIL.
        let dxil_slices: Vec<&[u8]> = if kind == "compute" {
            vec![stage_dxils[0].as_slice()]
        } else if kind == "graphics rectangles" {
            vec![
                stage_dxils[0].as_slice(),
                stage_dxils.get(1).map_or(&[][..], |v| v.as_slice()),
                stage_dxils.get(2).map_or(&[][..], |v| v.as_slice()),
            ]
        } else {
            vec![
                stage_dxils[0].as_slice(),
                stage_dxils.get(1).map_or(&[][..], |v| v.as_slice()),
            ]
        };
        let computed_name = super::rolling::content_pso_name(kind, root_blob, &dxil_slices, state);
        if let Some(exp) = expected_plib
            && computed_name != exp
        {
            return None;
        }
        if !super::blobs::has_on_disk_or_library(&computed_name, domain_kind) {
            static LOGGED_OLD_MISS: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_OLD_MISS.swap(true, Relaxed) {
                tracing::info!(
                    kind,
                    domain_kind,
                    from_legacy,
                    computed_name = %computed_name,
                    "rolling shaders: legacy/old-gen shader matched ABI, but PSO blob not in .plib or VICBLOB1 store"
                );
            }
            return None;
        }
        static LOGGED_FIRST_FALLBACK: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !LOGGED_FIRST_FALLBACK.swap(true, Relaxed) {
            tracing::info!(
                kind,
                domain_kind,
                from_legacy_95bc573 = from_legacy,
                plib_name = %computed_name,
                "rolling shaders: first old-gen PSO fallback resolved cleanly"
            );
        }
        Some(OldGenCandidate {
            plib_name: computed_name,
            stage_dxils,
            stage_shader_keys: old_keys,
            from_legacy_95bc573: from_legacy,
        })
    };

    if let Some(idx) = super::rolling::index() {
        match idx.lookup(&pending_key, &new_abi_hash) {
            super::rolling::FallbackLookup::AbiMismatch { .. } => {
                super::rolling::METRICS.abi_refused.fetch_add(1, Relaxed);
                return None;
            }
            super::rolling::FallbackLookup::Compatible(entry) => {
                let expected_name = entry.plib_name_hex();
                if !super::blobs::has_on_disk_or_library(&expected_name, domain_kind) {
                    return None;
                }
                let mut old_hosts = Vec::with_capacity(entry.stage_shader_keys.len());
                for key in &entry.stage_shader_keys {
                    old_hosts.push(crate::shader_cache::load_by_key(key)?);
                }
                return verify_old_shaders(
                    old_hosts,
                    entry.stage_shader_keys,
                    Some(&expected_name),
                    false,
                );
            }
            super::rolling::FallbackLookup::Missing => {}
        }
    }

    // First-jump migration from Rachel's existing `95bc573` / `bb09b20` shader + `.plib` cache:
    // O(1) probe per stage in `shaders/` without scanning the directory.
    let mut legacy_hosts = Vec::with_capacity(stages.len());
    let mut legacy_keys = Vec::with_capacity(stages.len());
    for &(shader, _, stage_quad) in stages {
        let Some((mut h, key)) =
            crate::shader_cache::legacy_95bc573_host_shader(shader.container(), stage_quad)
        else {
            static LOGGED_LEGACY_MISS: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_LEGACY_MISS.swap(true, Relaxed) {
                tracing::info!(
                    kind,
                    stage = shader.stage,
                    hash = %shader.hash,
                    stage_quad,
                    wave32 = larp_shader::emit::host_uses_wave32(),
                    "rolling shaders: first legacy 95bc573 shader-cache probe missed"
                );
            }
            return None;
        };
        let _ = crate::shader_replace::apply(&shader.hash, shader.stage, &mut h);
        legacy_hosts.push(h);
        legacy_keys.push(key);
    }
    verify_old_shaders(legacy_hosts, legacy_keys, None, true)
}

enum OldGenFastResult {
    Served(BuiltPipeline),
    PassedOver,
    Miss,
}

/// Zero-new-gen-translation startup fast path for rolling shaders:
/// when the new-gen `VSH1` shader entry is not yet cached on disk, immediately
/// probes `rolling-fallback.bin` / legacy `95bc573` `shaders/` + `.plib` / `VICBLOB1`
/// WITHOUT running the new-gen GCN->DXIL CPU translator.
///
/// - During menu-hold warming (`warming_now() == true`): validates the old-gen `.plib`
///   presence in O(1), marks `passed_over_by_rolling`, and returns `PassedOver` in ~0.02 ms
///   with zero CPU translation and zero D3D12 PSO load.
/// - When a live PSO is needed (`warming_now() == false`): loads the old-gen PSO from
///   `.plib` (~0.2 ms) and binds each `Stage` with `override_translated` pointing to the
///   exact old-gen `Translated`, deferring BOTH new-gen CPU translation and new-gen PSO
///   compilation to the post-load `THREAD_PRIORITY_LOWEST` background lane.
#[allow(clippy::too_many_arguments)]
/// Whether a mesh pipeline may be served from the old-gen caches (the
/// zero-translation fast path, the rolling fallback): always but under
/// `LARP_MESH_NULL_PS`, whose pipelines are made without their pixel stage.
/// Under `LARP_MESH_AS_VS` an old-gen pipeline draws as its mesh program and
/// keeps its class on the mesh path (`crate::meshsplit::Classes`).
fn mesh_old_gen_allowed(null_ps: bool) -> bool {
    !null_ps
}

fn try_serve_old_gen_without_new_translation(
    host: &crate::host::Host,
    shaders: &[Arc<Shader>],
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    is_compute: bool,
    is_mesh: bool,
    g: Option<&GraphicsState>,
    quad: bool,
    pending_key_str: Option<&str>,
) -> OldGenFastResult {
    use std::borrow::Cow;
    use std::sync::atomic::Ordering::Relaxed;

    let Some(pending_key) = pending_key_str.and_then(super::blobs::parse_hex_key_16) else {
        return OldGenFastResult::Miss;
    };
    if is_mesh && !mesh_old_gen_allowed(crate::perf_flags::mesh_null_ps()) {
        return OldGenFastResult::Miss;
    }
    let domain_kind = if is_compute {
        "compute"
    } else if is_mesh {
        "mesh"
    } else {
        "graphics"
    };
    let rolling_domain = if is_compute {
        super::rolling::DOMAIN_COMPUTE
    } else {
        super::rolling::DOMAIN_GRAPHICS
    };

    // Resolve old-gen HostShaders from `rolling-fallback.bin` first, then O(1) per-Shader
    // cached `95bc573` `shaders/` probe (never invoking the new-gen translator).
    let mut from_legacy = false;
    let mut expected_plib: Option<String> = None;
    let mut old_hosts: Vec<Arc<larp_shader::emit::HostShader>> = Vec::with_capacity(stages.len());
    let mut old_keys: Vec<[u8; 32]> = Vec::with_capacity(stages.len());

    if let Some(idx) = super::rolling::index()
        && let Some(entry) = idx.lookup_any(&pending_key)
        && entry.stage_shader_keys.len() == stages.len()
    {
        let exp = entry.plib_name_hex();
        if super::blobs::has_on_disk_or_library(&exp, domain_kind) {
            let mut loaded_all = true;
            for (&(shader, _, _), key) in stages.iter().zip(entry.stage_shader_keys.iter()) {
                let Some(mut h) = crate::shader_cache::load_by_key(key) else {
                    loaded_all = false;
                    break;
                };
                let _ = crate::shader_replace::apply(&shader.hash, shader.stage, &mut h);
                old_hosts.push(Arc::new(h));
                old_keys.push(*key);
            }
            if loaded_all {
                expected_plib = Some(exp);
            } else {
                old_hosts.clear();
                old_keys.clear();
            }
        }
    }

    if old_hosts.is_empty() {
        for &(shader, _, stage_quad) in stages {
            let Some((h, key)) = shader.legacy_95bc573_host(stage_quad) else {
                return OldGenFastResult::Miss;
            };
            old_hosts.push(h);
            old_keys.push(key);
        }
        from_legacy = true;
    }

    // Build old-gen root signature (O(1) cached in-memory) and compute exact old-gen `.plib` key.
    let mut param_keys: Vec<RootParamKey> = Vec::new();
    let mut sampler_keys: Vec<StaticSamplerKey> = Vec::new();
    let mut places = Vec::new();
    for (h, &(_, vis, _)) in old_hosts.iter().zip(stages.iter()) {
        places.extend(super::samplers::places(&host.device, &h.static_samplers));
        super::samplers::know(&host.device, &h.static_samplers);
        root_keys_for_stage(h, vis, &mut param_keys, &mut sampler_keys);
    }
    let Ok(cached_root) = cached_root_signature(
        &host.device,
        RootSignatureKey {
            device: host.device.as_raw() as usize,
            compute: is_compute,
            params: param_keys,
            samplers: sampler_keys,
        },
    ) else {
        return OldGenFastResult::Miss;
    };
    let root = cached_root.root.clone();
    // Named as `HostPipeline::new_with_mode_once` names them: with the static
    // samplers' places.
    let named_root: Vec<u8>;
    let root_blob: &[u8] = if places.is_empty() {
        &cached_root.blob
    } else {
        named_root = [&cached_root.blob[..], &places[..]].concat();
        &named_root
    };

    if is_compute {
        let cs_bytes = old_hosts[0].dxil.as_slice();
        let plib_name = super::rolling::content_pso_name("compute", root_blob, &[cs_bytes], "");
        if let Some(exp) = &expected_plib
            && plib_name != *exp
        {
            return OldGenFastResult::Miss;
        }
        if !super::blobs::has_on_disk_or_library(&plib_name, "compute") {
            return OldGenFastResult::Miss;
        }
        if super::blobs::warming_now() {
            super::rolling::METRICS.fallback_hits.fetch_add(1, Relaxed);
            if from_legacy {
                super::rolling::METRICS.legacy_95bc573_hits.fetch_add(1, Relaxed);
            }
            log_first_zero_translate_hit("compute", true, from_legacy, &plib_name);
            super::blobs::mark_passed_over_by_rolling();
            return OldGenFastResult::PassedOver;
        }
        let old_cs = D3D12_SHADER_BYTECODE {
            pShaderBytecode: cs_bytes.as_ptr().cast(),
            BytecodeLength: cs_bytes.len(),
        };
        let old_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer never released by desc.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            CS: old_cs,
            ..Default::default()
        };
        let Some(old_pso) = super::blobs::try_load_cached_only(
            &plib_name,
            "compute",
            super::blobs::LibraryLoad::Compute(&host.device, &old_desc),
            |cached| unsafe {
                host.device.CreateComputePipelineState(
                    &*with_cached(&old_desc, Some(cached), |d, c| d.CachedPSO = c),
                )
            },
        ) else {
            return OldGenFastResult::Miss;
        };
        let Some((bound, old_trs)) = build_old_gen_stages(stages, &old_hosts, &old_keys, from_legacy) else {
            return OldGenFastResult::Miss;
        };
        if from_legacy {
            let old_abi = compute_old_abi_hash("compute", root_blob, "", false, stages, &old_trs);
            super::rolling::record_compiled_or_loaded(
                pending_key_str,
                &plib_name,
                old_abi,
                rolling_domain,
                old_keys,
            );
        }
        super::rolling::METRICS.fallback_hits.fetch_add(1, Relaxed);
        if from_legacy {
            super::rolling::METRICS.legacy_95bc573_hits.fetch_add(1, Relaxed);
        }
        log_first_zero_translate_hit("compute", false, from_legacy, &plib_name);
        crate::host::name(&old_pso, || format!("{shaders:?} (rolling)"));
        HOST_PIPELINES_ALIVE.fetch_add(1, Relaxed);
        let group_base = bound.first().and_then(|stage| {
            let (param, _) = stage.user_data?;
            let base = larp_shader::RootType::Other(larp_shader::emit::USER_GROUP_BASE);
            let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
            Some((param, word.index))
        });
        return OldGenFastResult::Served(BuiltPipeline {
            host: HostPipeline {
                compute: true,
                mesh: false,
                pso_unk: old_pso.cast::<windows::core::IUnknown>().ok(),
                root_unk: root.cast::<windows::core::IUnknown>().ok(),
                pso: old_pso,
                root,
                stages: bound,
                name: std::sync::Arc::from(format!("{shaders:?}")),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                split_signature: std::sync::OnceLock::new(),
                card_name: std::sync::OnceLock::new(),
                group_base,
                mesh_split: None,
            },
            used_old_gen: true,
        });
    }

    let Some(g) = g else {
        return OldGenFastResult::Miss;
    };
    let depth_bounds = g.depth_bounds && host.depth_bounds();
    let sample_mask = if quad { u32::MAX } else { g.sample_mask };
    let state: Cow<'_, str> = if quad {
        Cow::Owned(format!("{} quad mask", g.describe()))
    } else {
        Cow::Borrowed(g.describe())
    };

    if is_mesh {
        let ms_bytes = old_hosts[0].dxil.as_slice();
        let ps_bytes = old_hosts.get(1).map_or(&[][..], |h| h.dxil.as_slice());
        let plib_name =
            super::rolling::content_pso_name("mesh triangles", root_blob, &[ms_bytes, ps_bytes], &state);
        if let Some(exp) = &expected_plib
            && plib_name != *exp
        {
            return OldGenFastResult::Miss;
        }
        if !super::blobs::has_on_disk_or_library(&plib_name, "mesh") {
            return OldGenFastResult::Miss;
        }
        if super::blobs::warming_now() {
            super::rolling::METRICS.fallback_hits.fetch_add(1, Relaxed);
            if from_legacy {
                super::rolling::METRICS.legacy_95bc573_hits.fetch_add(1, Relaxed);
            }
            log_first_zero_translate_hit("mesh triangles", true, from_legacy, &plib_name);
            super::blobs::mark_passed_over_by_rolling();
            return OldGenFastResult::PassedOver;
        }
        let old_ms = D3D12_SHADER_BYTECODE {
            pShaderBytecode: ms_bytes.as_ptr().cast(),
            BytecodeLength: ms_bytes.len(),
        };
        let old_ps = if ps_bytes.is_empty() {
            D3D12_SHADER_BYTECODE::default()
        } else {
            D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps_bytes.as_ptr().cast(),
                BytecodeLength: ps_bytes.len(),
            }
        };
        let Some(old_pso) = mesh_pipeline_cached_only(
            &host.device,
            &root,
            old_ms,
            old_ps,
            g,
            sample_mask,
            depth_bounds,
            &plib_name,
        ) else {
            return OldGenFastResult::Miss;
        };
        let Some((bound, old_trs)) = build_old_gen_stages(stages, &old_hosts, &old_keys, from_legacy) else {
            return OldGenFastResult::Miss;
        };
        if from_legacy {
            let old_abi = compute_old_abi_hash("mesh triangles", root_blob, &state, false, stages, &old_trs);
            super::rolling::record_compiled_or_loaded(
                pending_key_str,
                &plib_name,
                old_abi,
                rolling_domain,
                old_keys,
            );
        }
        super::rolling::METRICS.fallback_hits.fetch_add(1, Relaxed);
        if from_legacy {
            super::rolling::METRICS.legacy_95bc573_hits.fetch_add(1, Relaxed);
        }
        log_first_zero_translate_hit("mesh triangles", false, from_legacy, &plib_name);
        crate::host::name(&old_pso, || format!("{shaders:?} (rolling)"));
        HOST_PIPELINES_ALIVE.fetch_add(1, Relaxed);
        return OldGenFastResult::Served(BuiltPipeline {
            host: HostPipeline {
                compute: false,
                mesh: true,
                pso_unk: old_pso.cast::<windows::core::IUnknown>().ok(),
                root_unk: root.cast::<windows::core::IUnknown>().ok(),
                pso: old_pso,
                root,
                stages: bound,
                name: std::sync::Arc::from(format!("{shaders:?}")),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: false,
                split_signature: std::sync::OnceLock::new(),
                card_name: std::sync::OnceLock::new(),
                group_base: None,
                mesh_split: None,
            },
            used_old_gen: true,
        });
    }

    // Standard graphics pipeline (VS + optional PS + optional rectangle GS).
    let vs_bytes = old_hosts[0].dxil.as_slice();
    let ps_bytes = old_hosts.get(1).map_or(&[][..], |h| h.dxil.as_slice());
    let rect_gs = if g.topology.0 == RECTANGLES {
        let ps_opt = (!ps_bytes.is_empty()).then_some(ps_bytes);
        larp_shader::emit::rect_list_gs(vs_bytes, ps_opt).ok()
    } else {
        None
    };
    let gfx_kind = if rect_gs.is_some() {
        "graphics rectangles"
    } else {
        "graphics"
    };
    let plib_name = match &rect_gs {
        Some(gs) => super::rolling::content_pso_name(
            "graphics rectangles",
            root_blob,
            &[vs_bytes, ps_bytes, gs.as_slice()],
            &state,
        ),
        None => super::rolling::content_pso_name("graphics", root_blob, &[vs_bytes, ps_bytes], &state),
    };
    if let Some(exp) = &expected_plib
        && plib_name != *exp
    {
        return OldGenFastResult::Miss;
    }
    if !super::blobs::has_on_disk_or_library(&plib_name, "graphics") {
        return OldGenFastResult::Miss;
    }
    if super::blobs::warming_now() {
        super::rolling::METRICS.fallback_hits.fetch_add(1, Relaxed);
        if from_legacy {
            super::rolling::METRICS.legacy_95bc573_hits.fetch_add(1, Relaxed);
        }
        log_first_zero_translate_hit(gfx_kind, true, from_legacy, &plib_name);
        super::blobs::mark_passed_over_by_rolling();
        return OldGenFastResult::PassedOver;
    }
    let old_desc = std::mem::ManuallyDrop::new(D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: borrowed pointer never released by desc.
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs_bytes.as_ptr().cast(),
            BytecodeLength: vs_bytes.len(),
        },
        PS: if ps_bytes.is_empty() {
            D3D12_SHADER_BYTECODE::default()
        } else {
            D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps_bytes.as_ptr().cast(),
                BytecodeLength: ps_bytes.len(),
            }
        },
        GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
            D3D12_SHADER_BYTECODE {
                pShaderBytecode: gs.as_ptr().cast(),
                BytecodeLength: gs.len(),
            }
        }),
        BlendState: host_blend(&g.blend, &g.targets),
        SampleMask: sample_mask,
        RasterizerState: g.rasterizer,
        DepthStencilState: g.depth,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: g.inputs.as_ptr(),
            NumElements: g.inputs.len() as u32,
        },
        IBStripCutValue: g.strip_cut,
        PrimitiveTopologyType: match g.topology.0 {
            RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            _ => g.topology,
        },
        NumRenderTargets: g.targets.NumRenderTargets,
        RTVFormats: g.targets.RTFormats,
        DSVFormat: g.depth_format,
        SampleDesc: g.samples,
        ..Default::default()
    });
    let loaded_old = if depth_bounds {
        graphics_depth_bounds_pipeline_cached_only(
            &host.device,
            &root,
            &old_desc,
            g.depth1(),
            &plib_name,
        )
    } else {
        super::blobs::try_load_cached_only(
            &plib_name,
            "graphics",
            super::blobs::LibraryLoad::Graphics(&host.device, &old_desc),
            |cached| unsafe {
                host.device.CreateGraphicsPipelineState(
                    &*with_cached(&*old_desc, Some(cached), |d, c| d.CachedPSO = c),
                )
            },
        )
    };
    let Some(old_pso) = loaded_old else {
        return OldGenFastResult::Miss;
    };
    let Some((bound, old_trs)) = build_old_gen_stages(stages, &old_hosts, &old_keys, from_legacy) else {
        return OldGenFastResult::Miss;
    };
    if from_legacy {
        let old_abi =
            compute_old_abi_hash(gfx_kind, root_blob, &state, rect_gs.is_some(), stages, &old_trs);
        super::rolling::record_compiled_or_loaded(
            pending_key_str,
            &plib_name,
            old_abi,
            rolling_domain,
            old_keys,
        );
    }
    super::rolling::METRICS.fallback_hits.fetch_add(1, Relaxed);
    if from_legacy {
        super::rolling::METRICS.legacy_95bc573_hits.fetch_add(1, Relaxed);
    }
    log_first_zero_translate_hit(gfx_kind, false, from_legacy, &plib_name);
    crate::host::name(&old_pso, || format!("{shaders:?} (rolling)"));
    HOST_PIPELINES_ALIVE.fetch_add(1, Relaxed);
    OldGenFastResult::Served(BuiltPipeline {
        host: HostPipeline {
            compute: false,
            mesh: false,
            pso_unk: old_pso.cast::<windows::core::IUnknown>().ok(),
            root_unk: root.cast::<windows::core::IUnknown>().ok(),
            pso: old_pso,
            root,
            stages: bound,
            name: std::sync::Arc::from(format!("{shaders:?}")),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: false,
            split_signature: std::sync::OnceLock::new(),
            card_name: std::sync::OnceLock::new(),
            group_base: None,
            mesh_split: None,
            state: String::new(),
        },
        used_old_gen: true,
    })
}

fn log_first_zero_translate_hit(kind: &str, passed_over: bool, from_legacy: bool, plib_name: &str) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    static LOGGED_PASS: AtomicBool = AtomicBool::new(false);
    static LOGGED_LOAD: AtomicBool = AtomicBool::new(false);
    let flag = if passed_over { &LOGGED_PASS } else { &LOGGED_LOAD };
    if !flag.swap(true, Relaxed) {
        tracing::info!(
            kind,
            passed_over,
            from_legacy_95bc573 = from_legacy,
            plib_name = %plib_name,
            "rolling shaders: zero-translation startup .plib hit (deferred new-gen CPU translation + PSO compile to background)"
        );
    }
}

fn build_old_gen_stages(
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    old_hosts: &[Arc<larp_shader::emit::HostShader>],
    old_keys: &[[u8; 32]],
    from_legacy: bool,
) -> Option<(Vec<Stage>, Vec<Arc<super::Translated>>)> {
    let mut param_count = 0u32;
    let mut bound = Vec::with_capacity(stages.len());
    let mut old_trs = Vec::with_capacity(stages.len());
    for ((&(shader, _, quad), h), &key) in stages.iter().zip(old_hosts.iter()).zip(old_keys.iter()) {
        let tr = if from_legacy {
            shader.legacy_95bc573_translated(quad)?
        } else {
            shader.translated_from_old_host((**h).clone(), key)
        };
        let t = &tr.host;
        let mut stage = Stage {
            shader: shader.clone(),
            user_data: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                && u64::from_str_radix(&shader.hash, 16).is_ok_and(larp_shader::emit::sites::listed),
            heap_structures: crate::shader_replace::heap_structures(&shader.hash),
            quad,
            override_translated: Some(Arc::clone(&tr)),
            plan: tr.plan(),
        };
        let dwords = t.user_data_dwords();
        if dwords > 0 {
            stage.user_data = Some((param_count, dwords));
            param_count += 1;
        }
        for (slots, out) in [
            (&t.root_cbvs, &mut stage.root_cbvs),
            (&t.root_srvs, &mut stage.root_srvs),
            (&t.root_uavs, &mut stage.root_uavs),
        ] {
            for &slot in slots {
                out.push((slot, param_count));
                param_count += 1;
            }
        }
        bound.push(stage);
        old_trs.push(tr);
    }
    Some((bound, old_trs))
}

fn compute_old_abi_hash(
    kind: &str,
    root_blob: &[u8],
    state: &str,
    rects: bool,
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
    old_trs: &[Arc<super::Translated>],
) -> [u8; 16] {
    let abis: Vec<super::rolling::StageAbi<'_>> = old_trs
        .iter()
        .zip(stages.iter())
        .map(|(tr, &(_, _, stage_quad))| super::rolling::StageAbi {
            stage: tr.host.stage,
            user_data: &tr.host.user_data,
            root_cbvs: &tr.host.root_cbvs,
            root_srvs: &tr.host.root_srvs,
            root_uavs: &tr.host.root_uavs,
            root_indexed_views: &tr.host.root_indexed_views,
            half_views: &tr.host.half_views,
            half_accesses: tr.host.half_accesses,
            slot_views: &tr.host.slot_views,
            threads: tr.threads,
            stores: tr.stores,
            stores_by_address: tr.stores_by_address,
            stores_images: tr.stores_images,
            quad: stage_quad,
        })
        .collect();
    super::rolling::compute_pipeline_abi_hash(kind, root_blob, state, false, rects, &abis)
}

/// How [`with_rect_fallback`] ended.
#[derive(Debug)]
enum Fallback<T> {
    /// Made, with the rectangle geometry stage if the `bool`.
    Made(T, bool),
    /// Its blob is on disk: not made now (`super::blobs::unless_on_disk`),
    /// and not refused.
    PassedOver,
    /// The host refused it.
    Refused(windows::core::Error),
}

/// A graphics pipeline by `make(with_gs)`: with the rectangle geometry
/// stage if `gs`, once more without it (after `retrying`) if the host
/// refused that. A creation `passed_over` says was passed over, the first
/// or the one without the geometry stage, is neither tried again nor
/// refused.
fn with_rect_fallback<T>(
    gs: bool,
    mut make: impl FnMut(bool) -> windows::core::Result<T>,
    passed_over: impl Fn() -> bool,
    retrying: impl FnOnce(),
) -> Fallback<T> {
    let made = make(gs);
    if made.is_err() && passed_over() {
        return Fallback::PassedOver;
    }
    let (made, gs) = match made {
        Err(_) if gs => {
            retrying();
            (make(false), false)
        }
        made => (made, gs),
    };
    match made {
        Ok(pso) => Fallback::Made(pso, gs),
        Err(_) if passed_over() => Fallback::PassedOver,
        Err(e) => Fallback::Refused(e),
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<BuiltPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    #[allow(dead_code)]
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        Self::new_with_mode(shaders, g, quad, BuildMode::Normal, None).map(|b| b.host)
    }

    /// Like [`HostPipeline::new`], with rolling shader/PSO upgrade control and
    /// the title pipeline's invariant `pending_key`.
    ///
    /// Made with one set of shader replacements throughout: a build a reload
    /// of them commits during (`crate::shader_replace::seq` moved) is made
    /// again. A shader whose replacement a reload changed is never served
    /// from an older translator's pipeline (`BuildMode::ForceNewGen`): those
    /// hold the replacement as it was.
    pub(crate) fn new_with_mode(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        mode: BuildMode,
        pending_key: Option<&str>,
    ) -> Option<BuiltPipeline> {
        let mut tries = 0;
        loop {
            let seq = crate::shader_replace::seq();
            if seq % 2 == 1 {
                std::thread::yield_now();
                continue;
            }
            let mode = if shaders.iter().any(|s| s.hot_reloaded()) { BuildMode::ForceNewGen } else { mode };
            let built = Self::new_with_mode_once(shaders, g, quad, mode, pending_key);
            tries += 1;
            if crate::shader_replace::seq() == seq || tries >= 4 {
                return built;
            }
            tracing::debug!(?shaders, "host pipeline: shader replacements reloaded while it was made, made again");
        }
    }

    fn new_with_mode_once(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        mode: BuildMode,
        pending_key: Option<&str>,
    ) -> Option<BuiltPipeline> {
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        // Initialize host device BEFORE translating any shader so `set_host_max_wave`,
        // `set_host_hw_f16_rtz`, `set_host_native16`, and `probe_view_limit` are always
        // set before `shader_cache::build()` or `legacy_95bc573_builds()` freeze their OnceLocks.
        let host = host()?;
        if mesh.is_some() && !host.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        // ZERO-TRANSLATION STARTUP FAST PATH: when rolling shaders are enabled (normal boot,
        // NOT `BuildMode::ForceNewGen` background upgrades) and any stage's new-gen `VSH1` is
        // not yet cached on disk, probe the old-gen `.plib` / `VICBLOB1` fallback FIRST so
        // startup never blocks on synchronous new-gen CPU shader translation (~400-500ms/shader).
        if mode == BuildMode::Normal
            && super::rolling::enabled()
            && pending_key.is_some()
            && quad_stage.is_none()
            && (mesh.is_none() || mesh_old_gen_allowed(crate::perf_flags::mesh_null_ps()))
            && !stages.iter().all(|&(s, _, sq)| s.is_new_gen_cached(sq))
        {
            match try_serve_old_gen_without_new_translation(
                host,
                shaders,
                &stages,
                compute.is_some(),
                mesh.is_some(),
                g,
                quad,
                pending_key,
            ) {
                OldGenFastResult::Served(built) => return Some(built),
                OldGenFastResult::PassedOver => return None,
                OldGenFastResult::Miss => {}
            }
        }
        fn translation(s: &Shader, quad: bool) -> Option<&Translated> {
            if quad { s.quad_translated() } else { s.translated() }
        }
        for &(s, _, quad) in &stages {
            translation(s, quad)?;
        }

        // The root signature the translated shaders' bindings define.
        let mut param_keys: Vec<RootParamKey> = Vec::new();
        let mut sampler_keys: Vec<StaticSamplerKey> = Vec::new();
        let mut bound = Vec::new();
        // Where the driver keeps the static samplers (`super::samplers`).
        let mut places = Vec::new();
        // The root parameters and static samplers of the first stage (the
        // mesh stage's, for the split's index program).
        let mut first_stage_keys = (0, 0);
        for &(shader, visibility, quad) in &stages {
            let (translated, pinned) =
                if quad { (translation(shader, quad)?, None) } else { shader.current_translation()? };
            let t = &translated.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                walks_listed: !t.root_srvs.iter().any(|&s| larp_shader::emit::sites::is_rtas_slot(s))
                    && u64::from_str_radix(&shader.hash, 16).is_ok_and(larp_shader::emit::sites::listed),
                heap_structures: crate::shader_replace::heap_structures(&shader.hash),
                quad,
                override_translated: pinned,
                plan: translated.plan(),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((param_keys.len() as u32, dwords));
                param_keys.push(RootParamKey::Constants {
                    shader_register: 0,
                    register_space: USER_DATA_SPACE,
                    num_32bit_values: dwords,
                    visibility: visibility.0,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // A one-view table: the title's root UAVs, a view of
                    // the buffer's host copy whose size bounds the shader's
                    // writes, and our table lists (`SLOT_TABLES`), which the
                    // view of the scratch chunk bounds. Everything else is a
                    // root descriptor: the title's root SRVs and constant
                    // views, at their bytes in the host copy
                    // (`crate::draw`), and ours (the tables of strides and
                    // of raw view shifts, the directory of title memory by
                    // address and its fault notes, ray tracing's).
                    let tabled = if uav {
                        !(slot == larp_shader::emit::SLOT_FAULTS
                            || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                            || crate::rt::is_positions_slot(slot))
                    } else {
                        kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == larp_shader::emit::SLOT_TABLES
                    };
                    out.push((slot, param_keys.len() as u32));
                    if tabled {
                        param_keys.push(RootParamKey::Table {
                            uav,
                            base_register: u32::from(slot),
                            register_space: ROOT_CBV_SPACE,
                            visibility: visibility.0,
                        });
                    } else {
                        param_keys.push(RootParamKey::Descriptor {
                            kind: kind.0,
                            shader_register: u32::from(slot),
                            register_space: ROOT_CBV_SPACE,
                            visibility: visibility.0,
                        });
                    }
                }
            }
            places.extend(super::samplers::places(&host.device, &t.static_samplers));
            super::samplers::know(&host.device, &t.static_samplers);
            for (n, s) in t.static_samplers.iter().enumerate() {
                sampler_keys.push(StaticSamplerKey {
                    filter: s.filter as i32,
                    address: [s.address[0] as i32, s.address[1] as i32, s.address[2] as i32],
                    mip_lod_bias_bits: s.mip_lod_bias.to_bits(),
                    max_anisotropy: s.max_anisotropy,
                    comparison: s.comparison as i32,
                    border: s.border as i32,
                    min_lod_bits: s.min_lod.to_bits(),
                    max_lod_bits: s.max_lod.to_bits(),
                    shader_register: n as u32,
                    register_space: SAMPLER_SPACE,
                    visibility: visibility.0,
                });
            }
            if bound.is_empty() {
                first_stage_keys = (param_keys.len(), sampler_keys.len());
            }
            bound.push(stage);
        }
        let new_translations: Vec<&super::Translated> = stages
            .iter()
            .map(|&(s, _, stage_quad)| translation(s, stage_quad))
            .collect::<Option<Vec<_>>>()?;
        let new_stage_abis: Vec<super::rolling::StageAbi<'_>> = new_translations
            .iter()
            .zip(stages.iter())
            .map(|(tr, &(_, _, stage_quad))| super::rolling::StageAbi {
                stage: tr.host.stage,
                user_data: &tr.host.user_data,
                root_cbvs: &tr.host.root_cbvs,
                root_srvs: &tr.host.root_srvs,
                root_uavs: &tr.host.root_uavs,
                root_indexed_views: &tr.host.root_indexed_views,
                half_views: &tr.host.half_views,
                half_accesses: tr.host.half_accesses,
                slot_views: &tr.host.slot_views,
                threads: tr.threads,
                stores: tr.stores,
                stores_by_address: tr.stores_by_address,
                stores_images: tr.stores_images,
                quad: stage_quad,
            })
            .collect();
        let new_stage_shader_keys: Option<Vec<[u8; 32]>> = if quad_stage.is_some() {
            None
        } else {
            new_translations.iter().map(|tr| tr.cache_key).collect()
        };
        let root_params_ref = param_keys.clone();
        let root_samplers_ref = sampler_keys.clone();
        let cached_root = match cached_root_signature(
            &host.device,
            RootSignatureKey {
                device: host.device.as_raw() as usize,
                compute: compute.is_some(),
                params: param_keys,
                samplers: sampler_keys,
            },
        ) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return None;
            }
        };
        let root = cached_root.root.clone();
        super::probe::root(&cached_root.blob);
        // Only names the cached blobs from here on: the static samplers'
        // places (`super::samplers::places`) follow the root signature.
        let named_root: Vec<u8>;
        let root_blob: &[u8] = if places.is_empty() {
            &cached_root.blob
        } else {
            named_root = [&cached_root.blob[..], &places[..]].concat();
            &named_root
        };
        let rolling_allowed =
            mode == BuildMode::Normal && super::rolling::enabled() && pending_key.is_some();
        // A mesh program over D3D12's output limit, cut to what this
        // pipeline's pixel stage reads.
        let mesh_code = mesh.and_then(|ms| {
            ms.mesh_code_for(stages.get(1).and_then(|&(s, _, quad)| translation(s, quad)).map(|t| t.host.dxil.as_slice()))
        });
        let code = |i: usize| {
            if i == 0
                && let Some(c) = &mesh_code
            {
                return D3D12_SHADER_BYTECODE { pShaderBytecode: c.as_ptr().cast(), BytecodeLength: c.len() };
            }
            stages.get(i).and_then(|&(s, _, quad)| translation(s, quad)).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute.is_some() {
            let cs = code(0);
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: cs,
                ..Default::default()
            };
            // SAFETY: `cs` points into `Shader`'s `OnceLock`-cached DXIL bytes alive for this scope.
            let name = super::rolling::content_pso_name("compute", root_blob, &[unsafe { code_slice(&cs) }], "");
            let abi_hash = super::rolling::compute_pipeline_abi_hash(
                "compute",
                root_blob,
                "",
                false,
                false,
                &new_stage_abis,
            );
            let content_hit = super::blobs::has_on_disk_or_library(&name, "compute");
            if content_hit {
                super::rolling::METRICS
                    .content_hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if rolling_allowed
                && let Some(cand) = resolve_old_gen_fallback(
                    pending_key,
                    "compute",
                    "compute",
                    root_blob,
                    &root_params_ref,
                    &root_samplers_ref,
                    "",
                    None,
                    false,
                    abi_hash,
                    &stages,
                    &new_translations,
                )
            {
                if cand.from_legacy_95bc573 {
                    super::rolling::record_compiled_or_loaded(
                        pending_key,
                        &cand.plib_name,
                        abi_hash,
                        super::rolling::DOMAIN_COMPUTE,
                        cand.stage_shader_keys.clone(),
                    );
                }
                if super::blobs::warming_now() {
                    super::rolling::METRICS
                        .fallback_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if cand.from_legacy_95bc573 {
                        super::rolling::METRICS
                            .legacy_95bc573_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    super::blobs::mark_passed_over_by_rolling();
                    return None;
                }
                let old_cs = D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cand.stage_dxils[0].as_ptr().cast(),
                    BytecodeLength: cand.stage_dxils[0].len(),
                };
                let old_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    // SAFETY: borrowed pointer never released by desc.
                    pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                    CS: old_cs,
                    ..Default::default()
                };
                if let Some(old_pso) = super::blobs::try_load_cached_only(
                    &cand.plib_name,
                    "compute",
                    super::blobs::LibraryLoad::Compute(&host.device, &old_desc),
                    |cached| unsafe {
                        host.device.CreateComputePipelineState(
                            &*with_cached(&old_desc, Some(cached), |d, c| d.CachedPSO = c),
                        )
                    },
                ) {
                    super::rolling::METRICS
                        .fallback_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if cand.from_legacy_95bc573 {
                        super::rolling::METRICS
                            .legacy_95bc573_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    crate::host::name(&old_pso, || format!("{shaders:?} (rolling)"));
                    HOST_PIPELINES_ALIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let group_base = bound.first().and_then(|stage| {
                        let (param, _) = stage.user_data?;
                        let base = larp_shader::RootType::Other(larp_shader::emit::USER_GROUP_BASE);
                        let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
                        Some((param, word.index))
                    });
                    return Some(BuiltPipeline {
                        host: HostPipeline {
                            compute: true,
                            mesh: false,
                            pso_unk: old_pso.cast::<windows::core::IUnknown>().ok(),
                            root_unk: root.cast::<windows::core::IUnknown>().ok(),
                            pso: old_pso,
                            root,
                            stages: bound,
                            name: std::sync::Arc::from(format!("{shaders:?}")),
                            slots: 0,
                            inputs: Vec::new(),
                            rects: false,
                            state: String::new(),
                            samples: 1,
                            sample_mask: u32::MAX,
                            quad_stage: false,
                            split_signature: std::sync::OnceLock::new(),
                            card_name: std::sync::OnceLock::new(),
                            group_base,
                            mesh_split: None,
                        },
                        used_old_gen: true,
                    });
                }
            }
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            if super::ram_fix_enabled()
                && super::blobs::warming_now()
                && super::blobs::dir().is_some()
                && !crate::host::on_wine()
            {
                if super::blobs::pass_over_if_on_disk(&name) {
                    if let Some(keys) = new_stage_shader_keys {
                        super::rolling::record_compiled_or_loaded(
                            pending_key,
                            &name,
                            abi_hash,
                            super::rolling::DOMAIN_COMPUTE,
                            keys,
                        );
                    }
                    return None;
                }
                let shader_hash = shaders.first().map_or("<none>", |s| s.hash.as_str());
                let started = std::time::Instant::now();
                // SAFETY: `cs` points into `Shader`'s `OnceLock`-cached DXIL bytes alive for this scope.
                // The child makes the root signature from its serialized
                // bytes: the blob without the places that only name it.
                match compile_compute_isolated(shader_hash, &name, &cached_root.blob, unsafe { code_slice(&cs) }) {
                    Ok(Some(blob)) => {
                        super::blobs::record_compiled(&name, "compute", Arc::from(blob), started.elapsed());
                        if let Some(keys) = new_stage_shader_keys {
                            super::rolling::record_compiled_or_loaded(
                                pending_key,
                                &name,
                                abi_hash,
                                super::rolling::DOMAIN_COMPUTE,
                                keys,
                            );
                        }
                        super::blobs::mark_passed_over();
                        return None;
                    }
                    Ok(None) | Err(()) => {
                        // Recorded in failed list + file; do not fall back to
                        // in-process compilation or defer silently to gameplay.
                        return None;
                    }
                }
            }
            let made = super::blobs::pipeline_with_library(
                &name,
                "compute",
                super::blobs::LibraryLoad::Compute(&host.device, &desc),
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    super::probe::compute(&name, &desc.CS, cached);
                    host.device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            if made.is_err() && super::blobs::passed_over() {
                if let Some(keys) = new_stage_shader_keys {
                    super::rolling::record_compiled_or_loaded(
                        pending_key,
                        &name,
                        abi_hash,
                        super::rolling::DOMAIN_COMPUTE,
                        keys,
                    );
                }
                return None;
            }
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            if let Some(keys) = new_stage_shader_keys {
                super::rolling::record_compiled_or_loaded(
                    pending_key,
                    &name,
                    abi_hash,
                    super::rolling::DOMAIN_COMPUTE,
                    keys,
                );
            }
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            HOST_PIPELINES_ALIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let group_base = bound.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let base = larp_shader::RootType::Other(larp_shader::emit::USER_GROUP_BASE);
                let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
                Some((param, word.index))
            });
            return Some(BuiltPipeline {
                host: HostPipeline {
                    compute: true,
                    mesh: false,
                    pso_unk: pso.cast::<windows::core::IUnknown>().ok(),
                    root_unk: root.cast::<windows::core::IUnknown>().ok(),
                    pso,
                    root,
                    stages: bound,
                    name: std::sync::Arc::from(format!("{shaders:?}")),
                    slots: 0,
                    inputs: Vec::new(),
                    rects: false,
                    state: String::new(),
                    samples: 1,
                    sample_mask: u32::MAX,
                    quad_stage: false,
                    split_signature: std::sync::OnceLock::new(),
                    card_name: std::sync::OnceLock::new(),
                    group_base,
                    mesh_split: None,
                },
                used_old_gen: false,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state: Cow<'_, str> = if quad {
            Cow::Owned(format!("{} quad mask", g.describe()))
        } else {
            Cow::Borrowed(g.describe())
        };
        if mesh.is_some() {
            let ms = code(0);
            let title_ps = code(1);
            // `LARP_MESH_NULL_PS` (diagnostic): no pixel stage, no target written.
            let null_ps = crate::perf_flags::mesh_null_ps() && title_ps.BytecodeLength > 0;
            let ps = if null_ps { D3D12_SHADER_BYTECODE::default() } else { title_ps };
            // "triangles": the stream names its topology (`mesh_pipeline`).
            // SAFETY: `ms` and `ps` point into `Shader`'s `OnceLock`-cached DXIL bytes alive for this scope.
            let name = super::rolling::content_pso_name(
                "mesh triangles",
                root_blob,
                &[unsafe { code_slice(&ms) }, unsafe { code_slice(&ps) }],
                &state,
            );
            let abi_hash = super::rolling::compute_pipeline_abi_hash(
                "mesh triangles",
                root_blob,
                &state,
                quad_stage.is_some(),
                false,
                &new_stage_abis,
            );
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            if std::env::var_os("LARP_TEST_SKIP_COMPUTE_PSO").is_some() {
                return None;
            }
            let content_hit = super::blobs::has_on_disk_or_library(&name, "mesh");
            if content_hit {
                super::rolling::METRICS
                    .content_hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if rolling_allowed
                && mesh_old_gen_allowed(null_ps)
                && let Some(cand) = resolve_old_gen_fallback(
                    pending_key,
                    "mesh triangles",
                    "mesh",
                    root_blob,
                    &root_params_ref,
                    &root_samplers_ref,
                    &state,
                    quad_stage.as_ref(),
                    false,
                    abi_hash,
                    &stages,
                    &new_translations,
                )
            {
                if cand.from_legacy_95bc573 {
                    super::rolling::record_compiled_or_loaded(
                        pending_key,
                        &cand.plib_name,
                        abi_hash,
                        super::rolling::DOMAIN_GRAPHICS,
                        cand.stage_shader_keys.clone(),
                    );
                }
                if super::blobs::warming_now() {
                    super::rolling::METRICS
                        .fallback_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if cand.from_legacy_95bc573 {
                        super::rolling::METRICS
                            .legacy_95bc573_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    super::blobs::mark_passed_over_by_rolling();
                    return None;
                }
                let old_ms = D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cand.stage_dxils[0].as_ptr().cast(),
                    BytecodeLength: cand.stage_dxils[0].len(),
                };
                let old_ps = cand.stage_dxils.get(1).map_or(
                    D3D12_SHADER_BYTECODE::default(),
                    |b| D3D12_SHADER_BYTECODE {
                        pShaderBytecode: b.as_ptr().cast(),
                        BytecodeLength: b.len(),
                    },
                );
                if let Some(old_pso) = mesh_pipeline_cached_only(
                    &host.device,
                    &root,
                    old_ms,
                    old_ps,
                    g,
                    sample_mask,
                    depth_bounds,
                    &cand.plib_name,
                ) {
                    super::rolling::METRICS
                        .fallback_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if cand.from_legacy_95bc573 {
                        super::rolling::METRICS
                            .legacy_95bc573_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    crate::host::name(&old_pso, || format!("{shaders:?} (rolling)"));
                    HOST_PIPELINES_ALIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Some(BuiltPipeline {
                        host: HostPipeline {
                            compute: false,
                            mesh: true,
                            pso_unk: old_pso.cast::<windows::core::IUnknown>().ok(),
                            root_unk: root.cast::<windows::core::IUnknown>().ok(),
                            pso: old_pso,
                            root,
                            stages: bound,
                            name: std::sync::Arc::from(format!("{shaders:?}")),
                            slots: 0,
                            inputs: Vec::new(),
                            rects: false,
                            state: String::new(),
                            samples: g.samples.Count.max(1),
                            sample_mask: g.sample_mask,
                            quad_stage: quad_stage.is_some(),
                            split_signature: std::sync::OnceLock::new(),
                            card_name: std::sync::OnceLock::new(),
                            group_base: None,
                            mesh_split: None,
                        },
                        used_old_gen: true,
                    });
                }
            }
            let pso = match mesh_pipeline(&host.device, &root, ms, ps, g, sample_mask, depth_bounds, null_ps, &name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => {
                    if let Some(keys) = new_stage_shader_keys {
                        super::rolling::record_compiled_or_loaded(
                            pending_key,
                            &name,
                            abi_hash,
                            super::rolling::DOMAIN_GRAPHICS,
                            keys,
                        );
                    }
                    return None;
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            if let Some(keys) = new_stage_shader_keys {
                super::rolling::record_compiled_or_loaded(
                    pending_key,
                    &name,
                    abi_hash,
                    super::rolling::DOMAIN_GRAPHICS,
                    keys,
                );
            }
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            HOST_PIPELINES_ALIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // What its split is made from, at its first draw (`crate::meshsplit::route`).
            let mesh_split = match mesh {
                Some(ms) if crate::perf_flags::mesh_as_vs() => Some(Box::new(LazySplit::new(
                    &host.device,
                    ms,
                    stages.get(1).map(|&(s, _, q)| (s.clone(), q)),
                    &root_params_ref,
                    &root_samplers_ref,
                    first_stage_keys,
                    &bound,
                    g,
                    sample_mask,
                    &state,
                    shaders,
                ))),
                _ => None,
            };
            return Some(BuiltPipeline {
                host: HostPipeline {
                    compute: false,
                    mesh: true,
                    pso_unk: pso.cast::<windows::core::IUnknown>().ok(),
                    root_unk: root.cast::<windows::core::IUnknown>().ok(),
                    pso,
                    root,
                    stages: bound,
                    name: std::sync::Arc::from(format!("{shaders:?}")),
                    slots: 0,
                    inputs: Vec::new(),
                    rects: false,
                    state: String::new(),
                    samples: g.samples.Count.max(1),
                    sample_mask: g.sample_mask,
                    quad_stage: quad_stage.is_some(),
                    split_signature: std::sync::OnceLock::new(),
                    card_name: std::sync::OnceLock::new(),
                    group_base: None,
                    mesh_split,
                },
                used_old_gen: false,
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|&(s, _, quad)| translation(s, quad));
            let vs = &stages[0].0.translated()?.host.dxil;
            match larp_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        // SAFETY: `desc.VS` and `desc.PS` point into `Shader`'s `OnceLock`-cached DXIL bytes alive for this scope.
        let vs_slice = unsafe { code_slice(&desc.VS) };
        // SAFETY: see above.
        let ps_slice = unsafe { code_slice(&desc.PS) };
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::rolling::content_pso_name("graphics rectangles", root_blob, &[vs_slice, ps_slice, &gs[..]], &state),
            None => super::rolling::content_pso_name("graphics", root_blob, &[vs_slice, ps_slice], &state),
        };
        let gfx_kind = if rect_gs.is_some() { "graphics rectangles" } else { "graphics" };
        let gfx_name = name(rect_gs.as_ref());
        let gfx_abi_hash = super::rolling::compute_pipeline_abi_hash(
            gfx_kind,
            root_blob,
            &state,
            quad_stage.is_some(),
            rect_gs.is_some(),
            &new_stage_abis,
        );
        let content_hit = super::blobs::has_on_disk_or_library(&gfx_name, "graphics");
        if content_hit {
            super::rolling::METRICS
                .content_hits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if rolling_allowed
            && let Some(cand) = resolve_old_gen_fallback(
                pending_key,
                gfx_kind,
                "graphics",
                root_blob,
                &root_params_ref,
                &root_samplers_ref,
                &state,
                quad_stage.as_ref(),
                rect_gs.is_some(),
                gfx_abi_hash,
                &stages,
                &new_translations,
            )
        {
            if cand.from_legacy_95bc573 {
                super::rolling::record_compiled_or_loaded(
                    pending_key,
                    &cand.plib_name,
                    gfx_abi_hash,
                    super::rolling::DOMAIN_GRAPHICS,
                    cand.stage_shader_keys.clone(),
                );
            }
            if super::blobs::warming_now() {
                super::rolling::METRICS
                    .fallback_hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cand.from_legacy_95bc573 {
                    super::rolling::METRICS
                        .legacy_95bc573_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                super::blobs::mark_passed_over_by_rolling();
                return None;
            }
            // SAFETY: desc holds borrowed pointers; old_desc replaces only VS/PS/GS with cand's slices.
            let mut old_desc = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&desc) });
            old_desc.VS = D3D12_SHADER_BYTECODE {
                pShaderBytecode: cand.stage_dxils[0].as_ptr().cast(),
                BytecodeLength: cand.stage_dxils[0].len(),
            };
            old_desc.PS = cand.stage_dxils.get(1).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |b| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: b.as_ptr().cast(),
                    BytecodeLength: b.len(),
                },
            );
            old_desc.GS = if rect_gs.is_some() {
                cand.stage_dxils.get(2).map_or(
                    D3D12_SHADER_BYTECODE::default(),
                    |b| D3D12_SHADER_BYTECODE {
                        pShaderBytecode: b.as_ptr().cast(),
                        BytecodeLength: b.len(),
                    },
                )
            } else {
                D3D12_SHADER_BYTECODE::default()
            };
            let loaded_old = if depth_bounds {
                graphics_depth_bounds_pipeline_cached_only(
                    &host.device,
                    &root,
                    &old_desc,
                    g.depth1(),
                    &cand.plib_name,
                )
            } else {
                super::blobs::try_load_cached_only(
                    &cand.plib_name,
                    "graphics",
                    super::blobs::LibraryLoad::Graphics(&host.device, &old_desc),
                    |cached| unsafe {
                        host.device.CreateGraphicsPipelineState(
                            &*with_cached(&*old_desc, Some(cached), |d, c| d.CachedPSO = c),
                        )
                    },
                )
            };
            if let Some(old_pso) = loaded_old {
                super::rolling::METRICS
                    .fallback_hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cand.from_legacy_95bc573 {
                    super::rolling::METRICS
                        .legacy_95bc573_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                crate::host::name(&old_pso, || format!("{shaders:?} (rolling)"));
                HOST_PIPELINES_ALIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(BuiltPipeline {
                    host: HostPipeline {
                        compute: false,
                        mesh: false,
                        pso_unk: old_pso.cast::<windows::core::IUnknown>().ok(),
                        root_unk: root.cast::<windows::core::IUnknown>().ok(),
                        pso: old_pso,
                        root,
                        stages: bound,
                        name: std::sync::Arc::from(format!("{shaders:?}")),
                        slots: g.slots(),
                        inputs: g.elements(),
                        rects: rect_gs.is_some(),
                        samples: g.samples.Count.max(1),
                        sample_mask: g.sample_mask,
                        quad_stage: quad_stage.is_some(),
                        split_signature: std::sync::OnceLock::new(),
                        card_name: std::sync::OnceLock::new(),
                        group_base: None,
                        mesh_split: None,
                        state: String::new(),
                    },
                    used_old_gen: true,
                });
            }
        }
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline_with_library(
                name,
                "graphics",
                super::blobs::LibraryLoad::Graphics(&host.device, desc),
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    super::probe::graphics(name, desc, cached);
                    host.device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let mut final_name = gfx_name;
        let mut final_abi_hash = gfx_abi_hash;
        let made = with_rect_fallback(
            rect_gs.is_some(),
            |with_gs| {
                if !with_gs {
                    desc.GS = D3D12_SHADER_BYTECODE::default();
                    final_name = name(None);
                    final_abi_hash = super::rolling::compute_pipeline_abi_hash(
                        "graphics",
                        root_blob,
                        &state,
                        quad_stage.is_some(),
                        false,
                        &new_stage_abis,
                    );
                }
                make(&desc, &final_name)
            },
            super::blobs::passed_over,
            || {
                tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
                host.log_messages();
            },
        );
        let pso = match made {
            Fallback::Made(pso, with_gs) => {
                if !with_gs {
                    rect_gs = None;
                }
                pso
            }
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            Fallback::PassedOver => {
                if let Some(keys) = new_stage_shader_keys {
                    super::rolling::record_compiled_or_loaded(
                        pending_key,
                        &final_name,
                        final_abi_hash,
                        super::rolling::DOMAIN_GRAPHICS,
                        keys,
                    );
                }
                return None;
            }
            Fallback::Refused(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages();
                return None;
            }
        };
        if let Some(keys) = new_stage_shader_keys {
            super::rolling::record_compiled_or_loaded(
                pending_key,
                &final_name,
                final_abi_hash,
                super::rolling::DOMAIN_GRAPHICS,
                keys,
            );
        }
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        HOST_PIPELINES_ALIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        Some(BuiltPipeline {
            host: HostPipeline {
                compute: false,
                mesh: false,
                pso_unk: pso.cast::<windows::core::IUnknown>().ok(),
                root_unk: root.cast::<windows::core::IUnknown>().ok(),
                pso,
                root,
                stages: bound,
                name: std::sync::Arc::from(format!("{shaders:?}")),
                slots: g.slots(),
                inputs: g.elements(),
                rects: rect_gs.is_some(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                split_signature: std::sync::OnceLock::new(),
                card_name: std::sync::OnceLock::new(),
                group_base: None,
                mesh_split: None,
                state: {
                    let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                    let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                        format!(
                            "fail {} depth-fail {} pass {} func {}",
                            f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                        )
                    };
                    let bounds = if depth_bounds { " bounds true" } else { "" };
                    format!(
                        "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                        d.DepthEnable.as_bool(),
                        d.DepthWriteMask.0,
                        d.DepthFunc.0,
                        d.StencilEnable.as_bool(),
                        d.StencilReadMask,
                        d.StencilWriteMask,
                        face(&d.FrontFace),
                        face(&d.BackFace),
                        r.CullMode.0,
                        r.FrontCounterClockwise.as_bool(),
                        b.BlendEnable.as_bool(),
                        b.SrcBlend.0,
                        b.DestBlend.0,
                        b.BlendOp.0,
                        b.RenderTargetWriteMask
                    )
                },
            },
            used_old_gen: false,
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device_base = device;
    let cast;
    let device = match device2(device) {
        Some(device) => device,
        None => {
            cast = device.cast::<ID3D12Device2>()?;
            &cast
        }
    };
    super::blobs::pipeline_with_library(
        name,
        kind,
        super::blobs::LibraryLoad::Stream(device_base, desc),
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                // SAFETY: the stream's pointers are live for the creation.
                unsafe {
                    let kind = if kind == "mesh" { super::probe::MESH } else { super::probe::GRAPHICS_BOUNDS };
                    super::probe::stream(kind, name, &*stream, cached);
                }
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// The host device's `ID3D12Device2`, asked of it once rather than at each
/// stream pipeline (mesh pipelines and those with the depth bounds test).
/// Shared between threads: D3D12 devices are free-threaded (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct Device2(ID3D12Device2);

/// The `ID3D12Device2` of `device` if it is the device the first stream
/// pipeline was made on and has one; `None` for any other (a test's second
/// device), whose caller asks it afresh. The kept interface holds a
/// reference on that device, so its address is never reused by another.
fn device2(device: &ID3D12Device) -> Option<&'static ID3D12Device2> {
    use windows::core::Interface;
    static DEVICE2: OnceLock<(usize, Option<Device2>)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    let (saved, device2) = DEVICE2.get_or_init(|| (raw, device.cast::<ID3D12Device2>().ok().map(Device2)));
    if *saved == raw { device2.as_ref().map(|d| &d.0) } else { None }
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
#[allow(clippy::too_many_arguments)]
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    null_ps: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let blend = host_blend(&g.blend, &g.targets);
    let blend = if null_ps { crate::meshsplit::null_blend(blend) } else { blend };
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh")
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

impl RootParamKey {
    /// The parameter with its visibility mapped by `to`.
    fn seen_by(self, to: impl Fn(i32) -> i32) -> RootParamKey {
        match self {
            RootParamKey::Constants { shader_register, register_space, num_32bit_values, visibility } => {
                RootParamKey::Constants { shader_register, register_space, num_32bit_values, visibility: to(visibility) }
            }
            RootParamKey::Table { uav, base_register, register_space, visibility } => {
                RootParamKey::Table { uav, base_register, register_space, visibility: to(visibility) }
            }
            RootParamKey::Descriptor { kind, shader_register, register_space, visibility } => {
                RootParamKey::Descriptor { kind, shader_register, register_space, visibility: to(visibility) }
            }
        }
    }
}

/// The root signatures of a mesh pipeline's vertex split (`crate::meshsplit`)
/// from the mesh pipeline's root parameters `params` and static samplers
/// `samplers`, the first `first.0` and `first.1` of them the mesh stage's:
/// the graphics one (the same parameters in the same order, the mesh
/// stage's visible to the vertex stage), and the compute one (the mesh
/// stage's parameters in their places, then the index place's root UAV,
/// `u<SPLIT_INDEX_SLOT>` in `larp_shader::emit::SPLIT_INDEX_SPACE`).
fn split_root_keys(
    params: &[RootParamKey],
    samplers: &[StaticSamplerKey],
    first: (usize, usize),
) -> Option<((Vec<RootParamKey>, Vec<StaticSamplerKey>), (Vec<RootParamKey>, Vec<StaticSamplerKey>))> {
    let (ms_params, ms_samplers) = (params.get(..first.0)?, samplers.get(..first.1)?);
    let vertex = crate::meshsplit::vertex_visibility;
    let graphics = (
        params.iter().map(|p| p.seen_by(vertex)).collect(),
        samplers.iter().map(|s| StaticSamplerKey { visibility: vertex(s.visibility), ..*s }).collect(),
    );
    let all = |_| D3D12_SHADER_VISIBILITY_ALL.0;
    let mut compute_params: Vec<RootParamKey> = ms_params.iter().map(|p| p.seen_by(all)).collect();
    compute_params.push(RootParamKey::Descriptor {
        kind: D3D12_ROOT_PARAMETER_TYPE_UAV.0,
        shader_register: u32::from(larp_shader::emit::SPLIT_INDEX_SLOT),
        register_space: larp_shader::emit::SPLIT_INDEX_SPACE,
        visibility: D3D12_SHADER_VISIBILITY_ALL.0,
    });
    let compute = (
        compute_params,
        ms_samplers.iter().map(|s| StaticSamplerKey { visibility: all(s.visibility), ..*s }).collect(),
    );
    Some((graphics, compute))
}

/// The root signature of a split's batched index program from its
/// per-dispatch one's (`compute`, [`split_root_keys`]): the same, then the
/// batch constants (`b0`, two words), the draw table (`t0`) and the user
/// words (`t1`), all in `larp_shader::emit::SPLIT_BATCH_SPACE`.
#[cfg_attr(not(test), allow(dead_code))]
fn batched_root_keys(params: &[RootParamKey], samplers: &[StaticSamplerKey]) -> (Vec<RootParamKey>, Vec<StaticSamplerKey>) {
    let mut params = params.to_vec();
    let space = larp_shader::emit::SPLIT_BATCH_SPACE;
    let all = D3D12_SHADER_VISIBILITY_ALL.0;
    params.push(RootParamKey::Constants { shader_register: 0, register_space: space, num_32bit_values: 2, visibility: all });
    for register in 0..2 {
        params.push(RootParamKey::Descriptor {
            kind: D3D12_ROOT_PARAMETER_TYPE_SRV.0,
            shader_register: register,
            register_space: space,
            visibility: all,
        });
    }
    (params, samplers.to_vec())
}

/// What a mesh pipeline's vertex split (`crate::meshsplit`) is made from,
/// kept with the pipeline when it is made under `LARP_MESH_AS_VS`, and the
/// split once made ([`LazySplit::build`], on the split builder's threads,
/// queued at the pipeline's first draw): the pipeline's making never waits
/// on a split.
pub(crate) struct LazySplit {
    device: ID3D12Device,
    ms: Arc<Shader>,
    /// The pixel stage and whether it runs its quad mask variant.
    pixel: Option<(Arc<Shader>, bool)>,
    params: Vec<RootParamKey>,
    samplers: Vec<StaticSamplerKey>,
    first: (usize, usize),
    bound: Vec<Stage>,
    look: SplitLook,
    title_sample_mask: u32,
    shaders: Vec<Arc<Shader>>,
    queued: std::sync::atomic::AtomicBool,
    made: OnceLock<Option<Box<crate::meshsplit::SplitHost>>>,
}

// SAFETY: D3D12 devices are free-threaded; the rest is plain data and
// shared shaders, read only.
unsafe impl Send for LazySplit {}
// SAFETY: as above.
unsafe impl Sync for LazySplit {}

/// What [`mesh_split`] came to.
enum Made {
    Split(Box<crate::meshsplit::SplitHost>),
    /// Not now (a blob the warm start passes over): asked again at a later draw.
    Later,
    Refused,
}

impl LazySplit {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &ID3D12Device,
        ms: &Arc<Shader>,
        pixel: Option<(Arc<Shader>, bool)>,
        params: &[RootParamKey],
        samplers: &[StaticSamplerKey],
        first: (usize, usize),
        bound: &[Stage],
        g: &GraphicsState,
        sample_mask: u32,
        state: &str,
        shaders: &[Arc<Shader>],
    ) -> LazySplit {
        LazySplit {
            device: device.clone(),
            ms: ms.clone(),
            pixel,
            params: params.to_vec(),
            samplers: samplers.to_vec(),
            first,
            bound: bound.to_vec(),
            look: SplitLook::new(g, sample_mask, state),
            title_sample_mask: g.sample_mask,
            shaders: shaders.to_vec(),
            queued: std::sync::atomic::AtomicBool::new(false),
            made: OnceLock::new(),
        }
    }

    /// Whether this call is the one to queue the split's making (once, and
    /// again after a [`Made::Later`]).
    pub(crate) fn queue_once(&self) -> bool {
        self.made.get().is_none() && !self.queued.swap(true, std::sync::atomic::Ordering::AcqRel)
    }

    /// The split, once made.
    pub(crate) fn ready(&self) -> Option<&crate::meshsplit::SplitHost> {
        self.made.get().and_then(|m| m.as_deref())
    }

    /// The mesh program's class if it is known already.
    pub(crate) fn known_class(&self) -> Option<u64> {
        self.ms.known_mesh_class()
    }

    /// Makes the split (on the split builder's threads): a refusal keeps the
    /// program's class on the mesh path (`crate::meshsplit::mesh_only`).
    pub(crate) fn build(&self) {
        if self.made.get().is_some() {
            return;
        }
        let pixel = self
            .pixel
            .as_ref()
            .and_then(|(s, quad)| if *quad { s.quad_translated() } else { s.translated() })
            .map(|t| t.host.dxil.as_slice());
        // One split a mesh program (its outputs whole, which links with any
        // pixel stage: a vertex stage has no output limit), and the pixel
        // stage's own refusals checked against it.
        let Some(ms) = self.ms.translated().map(|t| t.host.dxil.as_slice()) else {
            crate::meshsplit::refused_at(0, &self.ms.hash);
            return self.refuse();
        };
        if larp_shader::emit::mesh_outputs_over_limit(ms) {
            crate::meshsplit::refused_at(1, &self.ms.hash);
            return self.refuse();
        }
        if let Some(px) = pixel
            && let Err(e) = larp_shader::emit::split_pixel_compatible(ms, px)
        {
            crate::meshsplit::refused_at(2, &format!("{}: {e}", self.ms.hash));
            return self.refuse();
        }
        match mesh_split(self, pixel) {
            Made::Split(split) => {
                crate::meshsplit::member(split.class, &self.ms.hash);
                crate::meshsplit::SEEN[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let _ = self.made.set(Some(split));
            }
            Made::Later => self.queued.store(false, std::sync::atomic::Ordering::Release),
            Made::Refused => self.refuse(),
        }
    }

    /// This pipeline does not split: its program's class stays on the mesh path.
    fn refuse(&self) {
        crate::meshsplit::SEEN[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::meshsplit::mesh_only(self.ms.mesh_class(), &self.ms.hash, "a pipeline of it does not split");
        let _ = self.made.set(None);
    }
}

/// The title's graphics state a split's graphics pipeline is made with.
struct SplitLook {
    blend: D3D12_BLEND_DESC,
    targets: D3D12_RT_FORMAT_ARRAY,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth1: D3D12_DEPTH_STENCIL_DESC1,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    sample_mask: u32,
    state: String,
}

impl SplitLook {
    fn new(g: &GraphicsState, sample_mask: u32, state: &str) -> SplitLook {
        SplitLook {
            blend: g.blend,
            targets: g.targets,
            rasterizer: g.rasterizer,
            depth: g.depth,
            depth1: g.depth1(),
            depth_format: g.depth_format,
            samples: g.samples,
            sample_mask,
            state: state.to_owned(),
        }
    }
}

/// A split's root signatures and pipelines ([`split_pipelines`]).
struct SplitPipelines {
    groot: Arc<CachedRootSignature>,
    croot: Arc<CachedRootSignature>,
    cs: ID3D12PipelineState,
    gfx: ID3D12PipelineState,
    /// The mesh stage's root parameters, mirrored first in the index program's.
    mirrored: u32,
    /// The index program's root parameter of its output.
    out_param: u32,
}

/// The root signatures ([`split_root_keys`]) and the two pipelines of a
/// mesh pipeline's split `split`: its index program's compute pipeline, and
/// its graphics pipeline (the vertex program, the pixel stage's code `pixel`,
/// the title's state `look`), each through the pipeline cache. A refusal
/// names the step that refused.
#[allow(clippy::type_complexity)]
fn split_pipelines(
    device: &ID3D12Device,
    params: &[RootParamKey],
    samplers: &[StaticSamplerKey],
    first: (usize, usize),
    look: &SplitLook,
    split: &crate::meshsplit::SplitCode,
    pixel: Option<&[u8]>,
) -> Result<SplitPipelines, (&'static str, Option<windows::core::Error>)> {
    use windows::core::Interface;
    let Some(((gp, gs), (cp, cs))) = split_root_keys(params, samplers, first) else {
        return Err(("root parameters", None));
    };
    let mirrored = first.0 as u32;
    let out_param = cp.len() as u32 - 1;
    let key = |compute, params, samplers| RootSignatureKey { device: device.as_raw() as usize, compute, params, samplers };
    let groot = cached_root_signature(device, key(false, gp, gs)).map_err(|e| ("graphics root signature", Some(e)))?;
    let croot = cached_root_signature(device, key(true, cp, cs)).map_err(|e| ("compute root signature", Some(e)))?;
    let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
    let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(&croot.root) },
        CS: code(&split.cs),
        ..Default::default()
    };
    let cs_name = super::rolling::content_pso_name("mesh split index", &croot.blob, &[&split.cs], "");
    let cs = super::blobs::pipeline_with_library(
        &cs_name,
        "compute",
        super::blobs::LibraryLoad::Compute(device, &cs_desc),
        // SAFETY: the description points at live data; the cached blob outlives the call.
        |cached| unsafe { device.CreateComputePipelineState(&*with_cached(&cs_desc, cached, |d, c| d.CachedPSO = c)) },
    )
    .map_err(|e| ("index program", Some(e)))?;
    let ps_bytes = pixel.unwrap_or_default();
    let null_ps = crate::perf_flags::mesh_null_ps() && !ps_bytes.is_empty();
    let blend = host_blend(&look.blend, &look.targets);
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(&groot.root) },
        VS: code(&split.vs),
        PS: if null_ps || ps_bytes.is_empty() { D3D12_SHADER_BYTECODE::default() } else { code(ps_bytes) },
        BlendState: if null_ps { crate::meshsplit::null_blend(blend) } else { blend },
        SampleMask: look.sample_mask,
        RasterizerState: look.rasterizer,
        DepthStencilState: look.depth,
        IBStripCutValue: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: look.targets.NumRenderTargets,
        RTVFormats: look.targets.RTFormats,
        DSVFormat: look.depth_format,
        SampleDesc: look.samples,
        ..Default::default()
    };
    let ps_named: &[u8] = if null_ps { &[] } else { ps_bytes };
    let gfx_name = super::rolling::content_pso_name("mesh split graphics", &groot.blob, &[&split.vs, ps_named], &look.state);
    let gfx = graphics_depth_bounds_pipeline(device, &groot.root, &desc, look.depth1, &gfx_name)
        .map_err(|e| ("graphics pipeline", Some(e)))?;
    Ok(SplitPipelines { groot, croot, cs, gfx, mirrored, out_param })
}

/// The vertex split of a mesh pipeline (`crate::meshsplit`) from what it
/// keeps for it (`l`): its mesh stage's split for the pixel stage's code
/// `pixel` (`Shader::split_code`, kept on the disk), the split's root
/// signatures ([`split_root_keys`]), its index program's compute pipeline
/// and its graphics pipeline (the vertex program, the pixel stage, the
/// title's state), each through the pipeline cache.
fn mesh_split(l: &LazySplit, pixel: Option<&[u8]>) -> Made {
    use windows::core::Interface;
    let (device, shaders, g_samples) = (&l.device, &l.shaders, l.look.samples);
    // The split's first-lane reads are proven for host waves of 32 that run
    // aligned runs of the group's threads.
    if !larp_shader::emit::host_uses_wave32() {
        crate::meshsplit::MADE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::meshsplit::refused_at(4, &l.ms.hash);
        return Made::Refused;
    }
    // (A refusal of the split translation is counted where it is made.)
    let Some(split) = l.ms.split_code(None) else {
        return Made::Refused;
    };
    let SplitPipelines { groot, croot, cs, gfx, mirrored, out_param } =
        match split_pipelines(device, &l.params, &l.samplers, l.first, &l.look, &split, pixel) {
            Ok(made) => made,
            Err((what, e)) => {
                if super::blobs::passed_over() {
                    return Made::Later;
                }
                crate::meshsplit::MADE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let step = match what {
                    "index program" => 6,
                    "graphics pipeline" => 7,
                    _ => 5,
                };
                crate::meshsplit::refused_at(step, &format!("{what}: {e:?} {shaders:?}"));
                return Made::Refused;
            }
        };
    crate::host::name(&gfx, || format!("{shaders:?} split"));
    crate::host::name(&cs, || format!("{shaders:?} split index"));
    crate::meshsplit::MADE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    HOST_PIPELINES_ALIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Made::Split(Box::new(crate::meshsplit::SplitHost {
        gfx: HostPipeline {
            compute: false,
            mesh: false,
            pso_unk: gfx.cast::<windows::core::IUnknown>().ok(),
            root_unk: groot.root.cast::<windows::core::IUnknown>().ok(),
            pso: gfx,
            root: groot.root.clone(),
            stages: l.bound.clone(),
            name: std::sync::Arc::from(format!("{shaders:?} split")),
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            state: String::new(),
            samples: g_samples.Count.max(1),
            sample_mask: l.title_sample_mask,
            quad_stage: false,
            split_signature: std::sync::OnceLock::new(),
            card_name: std::sync::OnceLock::new(),
            group_base: None,
            mesh_split: None,
        },
        cs_unk: cs.cast::<windows::core::IUnknown>().ok(),
        cs_root_unk: croot.root.cast::<windows::core::IUnknown>().ok(),
        cs,
        cs_root: croot.root.clone(),
        mirrored,
        out_param,
        params: l.params.len() as u32,
        max_prims: split.max_prims,
        class: l.ms.mesh_class(),
        batched: None,
        user_param: l.bound.first().and_then(|s| s.user_data).map(|(param, _)| param),
    }))
}

fn stream_pipeline_cached_only<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> Option<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device_base = device;
    let cast;
    let device = match device2(device) {
        Some(device) => device,
        None => {
            cast = device.cast::<ID3D12Device2>().ok()?;
            &cast
        }
    };
    super::blobs::try_load_cached_only(
        name,
        kind,
        super::blobs::LibraryLoad::Stream(device_base, desc),
        |cached| {
            let mut with = Cached {
                // SAFETY: subobjects of plain data and borrowed pointers, never dropped.
                stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(Some(cached))),
            };
            let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                SizeInBytes: size_of::<Cached<S>>(),
                pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
            };
            // SAFETY: stream pointers and cached blob outlive this call.
            unsafe { device.CreatePipelineState(&desc) }
        },
    )
}

fn graphics_depth_bounds_pipeline_cached_only(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> Option<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline_cached_only(device, &mut stream, name, "graphics")
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline_cached_only(device, &mut stream, name, "graphics")
    }
}

#[allow(clippy::too_many_arguments)]
fn mesh_pipeline_cached_only(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> Option<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline_cached_only(device, &mut stream, name, "mesh")
    } else {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline_cached_only(device, &mut stream, name, "mesh")
    }
}

/// Borrows the bytes of shader code without allocating (empty for an absent stage).
///
/// # Safety
/// If `code.pShaderBytecode` is non-null and `code.BytecodeLength > 0`, it must
/// point to `code.BytecodeLength` initialized bytes valid for `'a`.
unsafe fn code_slice<'a>(code: &D3D12_SHADER_BYTECODE) -> &'a [u8] {
    if code.pShaderBytecode.is_null() || code.BytecodeLength == 0 {
        return &[];
    }
    // SAFETY: caller guarantees `pShaderBytecode` points to `BytecodeLength` valid bytes for `'a`.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RootParamKey {
    Constants {
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
        visibility: i32,
    },
    Table {
        uav: bool,
        base_register: u32,
        register_space: u32,
        visibility: i32,
    },
    Descriptor {
        kind: i32,
        shader_register: u32,
        register_space: u32,
        visibility: i32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StaticSamplerKey {
    filter: i32,
    address: [i32; 3],
    mip_lod_bias_bits: u32,
    max_anisotropy: u32,
    comparison: i32,
    border: i32,
    min_lod_bits: u32,
    max_lod_bits: u32,
    shader_register: u32,
    register_space: u32,
    visibility: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RootSignatureKey {
    device: usize,
    compute: bool,
    params: Vec<RootParamKey>,
    samplers: Vec<StaticSamplerKey>,
}

struct CachedRootSignature {
    root: ID3D12RootSignature,
    blob: Arc<[u8]>,
}

// SAFETY: D3D12 root signatures are immutable and free-threaded; the
// serialized blob bytes are immutable behind `Arc`.
unsafe impl Send for CachedRootSignature {}
// SAFETY: as above.
unsafe impl Sync for CachedRootSignature {}

/// Returns a cached `(ID3D12RootSignature, serialized blob)` for `key`, creating
/// and inserting it on a miss outside the cache write lock.
fn cached_root_signature(device: &ID3D12Device, key: RootSignatureKey) -> windows::core::Result<Arc<CachedRootSignature>> {
    static CACHE: OnceLock<RwLock<HashMap<RootSignatureKey, Arc<CachedRootSignature>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(Arc::clone(hit));
    }

    let table_count = key.params.iter().filter(|p| matches!(p, RootParamKey::Table { .. })).count();
    let mut ranges: Vec<D3D12_DESCRIPTOR_RANGE1> = Vec::with_capacity(table_count);
    for p in &key.params {
        if let RootParamKey::Table { uav, base_register, register_space, .. } = *p {
            ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                RangeType: if uav { D3D12_DESCRIPTOR_RANGE_TYPE_UAV } else { D3D12_DESCRIPTOR_RANGE_TYPE_SRV },
                NumDescriptors: 1,
                BaseShaderRegister: base_register,
                RegisterSpace: register_space,
                Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                OffsetInDescriptorsFromTableStart: 0,
            });
        }
    }
    let mut range_idx = 0usize;
    let params: Vec<D3D12_ROOT_PARAMETER1> = key
        .params
        .iter()
        .map(|p| match *p {
            RootParamKey::Constants { shader_register, register_space, num_32bit_values, visibility } => {
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: shader_register,
                            RegisterSpace: register_space,
                            Num32BitValues: num_32bit_values,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY(visibility),
                }
            }
            RootParamKey::Table { visibility, .. } => {
                let range: *const D3D12_DESCRIPTOR_RANGE1 = &ranges[range_idx];
                range_idx += 1;
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: range,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY(visibility),
                }
            }
            RootParamKey::Descriptor { kind, shader_register, register_space, visibility } => D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE(kind),
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: shader_register,
                        RegisterSpace: register_space,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY(visibility),
            },
        })
        .collect();
    let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = key
        .samplers
        .iter()
        .map(|s| D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER(s.filter),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0]),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1]),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2]),
            MipLODBias: f32::from_bits(s.mip_lod_bias_bits),
            MaxAnisotropy: s.max_anisotropy,
            ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison),
            BorderColor: D3D12_STATIC_BORDER_COLOR(s.border),
            MinLOD: f32::from_bits(s.min_lod_bits),
            MaxLOD: f32::from_bits(s.max_lod_bits),
            ShaderRegister: s.shader_register,
            RegisterSpace: s.register_space,
            ShaderVisibility: D3D12_SHADER_VISIBILITY(s.visibility),
        })
        .collect();

    let (root, blob) = root_signature(device, &params, &samplers, key.compute)?;
    let created = Arc::new(CachedRootSignature { root, blob });
    let mut write = cache.write().unwrap_or_else(|e| e.into_inner());
    Ok(Arc::clone(write.entry(key).or_insert(created)))
}

const COMPILER_MIB: u64 = 1024 * 1024;
const COMPILER_GIB: u64 = 1024 * COMPILER_MIB;
const DEFAULT_COMPILER_RECYCLE: u32 = 64;
const MAX_CHILD_REUSE_COMMIT: u64 = COMPILER_GIB;
const MIN_FREE_RAM_BYTES: u64 = 4 * COMPILER_GIB;
const MAX_DEFAULT_COMPILER_CHILDREN: usize = 8;

fn compiler_children_env() -> usize {
    static CHILDREN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHILDREN.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let children = std::env::var("LARP_COMPILER_CHILDREN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map_or_else(
                || default_compiler_children(logical, crate::host::available_physical_ram()),
                |n| n.clamp(1, 32),
            );
        tracing::info!(children, logical, "compute compiler: parallel children");
        children
    })
}

/// Children by default: one per [`CHILD_RAM_SHARE`] of the RAM free above
/// [`MIN_FREE_RAM_BYTES`], between a quarter and half of the logical
/// processors (at most [`MAX_DEFAULT_COMPILER_CHILDREN`]). The pipeline
/// workers not waiting on a child make graphics pipelines meanwhile
/// (`make::Queue::pop`).
fn default_compiler_children(logical: usize, avail_phys: Option<u64>) -> usize {
    let least = (logical / 4).clamp(1, MAX_DEFAULT_COMPILER_CHILDREN);
    let most = (logical / 2).clamp(least, MAX_DEFAULT_COMPILER_CHILDREN);
    let by_ram = avail_phys.map_or(least, |avail| {
        (avail.saturating_sub(MIN_FREE_RAM_BYTES) / CHILD_RAM_SHARE) as usize
    });
    by_ram.clamp(least, most)
}

/// Free RAM counted for each compiler child by default.
const CHILD_RAM_SHARE: u64 = 2 * COMPILER_GIB;

/// How many queued compute pipelines may be making at once, or `None`
/// when they are made in this process. Queued ones are asked for by
/// nothing, so they are made for their blob alone (`make::Pending::make`),
/// in compiler children ([`compile_compute_isolated`]) when the RAM fix
/// is on. (Asked by `make::Queue::pop` between makes, so not by
/// `blobs::warming_now`, which holds only on the thread during a make.)
pub(crate) fn isolated_compute_slots() -> Option<usize> {
    compute_slots(
        super::ram_fix_enabled(),
        super::blobs::dir().is_some(),
        crate::host::on_wine(),
        compiler_children_env,
    )
}

fn compute_slots(ram_fix: bool, blob_dir: bool, wine: bool, children: impl FnOnce() -> usize) -> Option<usize> {
    (ram_fix && blob_dir && !wine).then(children)
}

fn compiler_mem_mb_env() -> Option<u64> {
    std::env::var("LARP_COMPILER_MEM_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb > 0)
}

fn compiler_recycle_env() -> u32 {
    std::env::var("LARP_COMPILER_RECYCLE")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_COMPILER_RECYCLE)
}

/// Computes the Job Object memory cap for an isolated compute compiler child.
/// Global ceiling is half of physical RAM, capped at `free_ram - 4 GiB` (with a 512 MiB floor).
/// For parallel children, divides the global ceiling by `children` so their sum never exceeds it.
/// On solo retry after a limit hit, uses the full `free_ram - 4 GiB` ceiling.
fn compiler_mem_limit_bytes(
    retry: bool,
    children: usize,
    env_mb: Option<u64>,
    ram: Option<(u64, u64)>,
) -> u64 {
    let (total_phys, avail_phys) = ram.unwrap_or((32 * COMPILER_GIB, 16 * COMPILER_GIB));
    let max_safe = avail_phys.saturating_sub(MIN_FREE_RAM_BYTES).max(512 * COMPILER_MIB);
    if retry {
        return max_safe;
    }
    let default_bytes = total_phys / 2;
    let requested = env_mb.map_or(default_bytes, |mb| mb.saturating_mul(COMPILER_MIB).max(512 * COMPILER_MIB));
    let global_ceiling = requested.min(max_safe);
    let count = children.max(1) as u64;
    (global_ceiling / count).max(256 * COMPILER_MIB).min(global_ceiling)
}

struct JobHandle(windows_sys::Win32::Foundation::HANDLE);

// SAFETY: Windows Job Object handles are kernel handles safe to send across threads.
unsafe impl Send for JobHandle {}

impl Drop for JobHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: valid handle owned exclusively by this JobHandle.
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(self.0, 1);
                windows_sys::Win32::Foundation::CloseHandle(self.0);
            }
        }
    }
}

impl JobHandle {
    fn create(limit_bytes: u64) -> Option<Self> {
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
        };
        // SAFETY: unnamed job with default security attributes.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return None;
        }
        let job = Self(handle);
        // SAFETY: plain zeroed Win32 struct.
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        info.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        info.ProcessMemoryLimit = limit_bytes as usize;
        // SAFETY: valid job handle and sized JOBOBJECT_EXTENDED_LIMIT_INFORMATION.
        let ok = unsafe {
            SetInformationJobObject(
                job.0,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if ok == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                limit_mb = limit_bytes / COMPILER_MIB,
                "compute compiler: SetInformationJobObject failed"
            );
            return None;
        }
        Some(job)
    }

    fn assign(&self, child: &std::process::Child) -> bool {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
        // SAFETY: valid job handle and live child process handle.
        let ok = unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle()) };
        if ok == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "compute compiler: AssignProcessToJobObject failed"
            );
            return false;
        }
        true
    }

    fn peak_memory(&self) -> u64 {
        use windows_sys::Win32::System::JobObjects::{
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, QueryInformationJobObject,
        };
        // SAFETY: plain zeroed Win32 struct.
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid job handle and sized output buffer.
        let ok = unsafe {
            QueryInformationJobObject(
                self.0,
                JobObjectExtendedLimitInformation,
                (&raw mut info).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                std::ptr::null_mut(),
            )
        };
        if ok != 0 { info.PeakProcessMemoryUsed as u64 } else { 0 }
    }
}

struct BlobCompilerChild {
    child: std::process::Child,
    job: Option<JobHandle>,
    limit_bytes: u64,
    stdin: std::process::ChildStdin,
    stdout: std::process::ChildStdout,
    uses: u32,
}

impl Drop for BlobCompilerChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_blob_compiler(limit_bytes: u64) -> Option<(BlobCompilerChild, u64)> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let started = std::time::Instant::now();
    let exe = std::env::current_exe().ok()?;
    let job = JobHandle::create(limit_bytes);
    let mut child = std::process::Command::new(exe)
        .env("LARP_BLOB_COMPILER", "1")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .ok()?;
    if let Some(ref j) = job {
        j.assign(&child);
    }
    let stdin = child.stdin.take()?;
    let stdout = child.stdout.take()?;
    let spawn_ms = started.elapsed().as_millis() as u64;
    Some((
        BlobCompilerChild {
            child,
            job,
            limit_bytes,
            stdin,
            stdout,
            uses: 0,
        },
        spawn_ms,
    ))
}

fn free_ram_below_floor(avail_phys: Option<u64>) -> bool {
    avail_phys.is_some_and(|avail| avail < MIN_FREE_RAM_BYTES)
}

fn wait_for_free_ram() {
    let mut paused = false;
    while free_ram_below_floor(crate::host::available_physical_ram()) {
        if !paused {
            let free_mb = crate::host::available_physical_ram().unwrap_or(0) / COMPILER_MIB;
            tracing::warn!(
                free_mb,
                floor_mb = MIN_FREE_RAM_BYTES / COMPILER_MIB,
                "compute compiler: free RAM below 4 GiB, pausing children"
            );
            paused = true;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    if paused {
        let free_mb = crate::host::available_physical_ram().unwrap_or(0) / COMPILER_MIB;
        tracing::info!(free_mb, "compute compiler: free RAM recovered, resuming children");
    }
}

#[derive(Default)]
struct GateState {
    active_parallel: usize,
    solo_active: bool,
    solo_waiters: usize,
}

static COMPUTE_GATE: (std::sync::Mutex<GateState>, std::sync::Condvar) =
    (std::sync::Mutex::new(GateState {
        active_parallel: 0,
        solo_active: false,
        solo_waiters: 0,
    }), std::sync::Condvar::new());

struct ParallelGuard;
impl Drop for ParallelGuard {
    fn drop(&mut self) {
        let mut state = COMPUTE_GATE.0.lock().unwrap_or_else(|e| e.into_inner());
        state.active_parallel = state.active_parallel.saturating_sub(1);
        COMPUTE_GATE.1.notify_all();
    }
}

struct SoloGuard;
impl Drop for SoloGuard {
    fn drop(&mut self) {
        let mut state = COMPUTE_GATE.0.lock().unwrap_or_else(|e| e.into_inner());
        state.solo_active = false;
        COMPUTE_GATE.1.notify_all();
    }
}

/// Acquires one of up to `max_children` parallel compiler slots, yielding to
/// any pending or active solo retry.
fn acquire_parallel_slot(max_children: usize) -> ParallelGuard {
    let (lock, cvar) = &COMPUTE_GATE;
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    while state.solo_active || state.solo_waiters > 0 || state.active_parallel >= max_children {
        state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    state.active_parallel += 1;
    ParallelGuard
}

/// Acquires exclusive solo access after all active parallel children finish.
fn acquire_solo_slot() -> SoloGuard {
    let (lock, cvar) = &COMPUTE_GATE;
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    state.solo_waiters += 1;
    while state.solo_active || state.active_parallel > 0 {
        state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    state.solo_waiters -= 1;
    state.solo_active = true;
    SoloGuard
}

struct FailedComputePipeline {
    shader_hash: String,
    pipeline_name: String,
    peak_bytes: u64,
    elapsed_ms: u64,
    reason: &'static str,
}

static FAILED_COMPUTE: std::sync::Mutex<Vec<FailedComputePipeline>> = std::sync::Mutex::new(Vec::new());

fn record_failed_compute(
    shader_hash: &str,
    pipeline_name: &str,
    peak_bytes: u64,
    elapsed_ms: u64,
    reason: &'static str,
) {
    let peak_mb = peak_bytes as f64 / (1024.0 * 1024.0);
    tracing::error!(
        shader = shader_hash,
        pipeline = pipeline_name,
        peak_mb = format_args!("{peak_mb:.1}"),
        elapsed_ms,
        reason,
        "compute precompile failed: could not compile even in empty child; skipping"
    );
    if let Some(dir) = super::blobs::dir() {
        use std::io::Write;
        let path = dir.join("failed_compute_pipelines.txt");
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(
                file,
                "shader={shader_hash} pipeline={pipeline_name} peak_mb={peak_mb:.1} elapsed_ms={elapsed_ms} reason={reason}"
            );
        }
    }
    FAILED_COMPUTE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(FailedComputePipeline {
            shader_hash: shader_hash.to_owned(),
            pipeline_name: pipeline_name.to_owned(),
            peak_bytes,
            elapsed_ms,
            reason,
        });
}

pub(crate) fn log_failed_compute_pipelines() {
    let list = FAILED_COMPUTE.lock().unwrap_or_else(|e| e.into_inner());
    if list.is_empty() {
        tracing::info!("compute precompile: 0 pipelines failed/skipped");
        return;
    }
    let file_hint = super::blobs::dir()
        .map(|d| d.join("failed_compute_pipelines.txt").display().to_string())
        .unwrap_or_else(|| "<no cache dir>".to_owned());
    tracing::warn!(
        count = list.len(),
        file = %file_hint,
        "compute precompile: some pipelines could not be compiled"
    );
    for entry in list.iter() {
        tracing::warn!(
            shader = %entry.shader_hash,
            pipeline = %entry.pipeline_name,
            peak_mb = format_args!("{:.1}", entry.peak_bytes as f64 / (1024.0 * 1024.0)),
            elapsed_ms = entry.elapsed_ms,
            reason = entry.reason,
            "compute precompile: uncompiled pipeline"
        );
    }
}

struct ChildCompileReply {
    status: u8,
    elapsed_ms: u64,
    commit_before: u64,
    commit_after: u64,
    payload: Vec<u8>,
}

fn send_compile_request(
    worker: &mut BlobCompilerChild,
    root_blob: &[u8],
    cs_dxil: &[u8],
) -> std::io::Result<ChildCompileReply> {
    use std::io::{Read, Write};
    worker.stdin.write_all(&(root_blob.len() as u32).to_le_bytes())?;
    worker.stdin.write_all(root_blob)?;
    worker.stdin.write_all(&(cs_dxil.len() as u32).to_le_bytes())?;
    worker.stdin.write_all(cs_dxil)?;
    worker.stdin.flush()?;
    // Response header: status (1) + elapsed_ms (8) + commit_before (8) + commit_after (8) + len (4) = 29 bytes.
    let mut hdr = [0u8; 29];
    worker.stdout.read_exact(&mut hdr)?;
    let status = hdr[0];
    let elapsed_ms = u64::from_le_bytes(hdr[1..9].try_into().unwrap_or_default());
    let commit_before = u64::from_le_bytes(hdr[9..17].try_into().unwrap_or_default());
    let commit_after = u64::from_le_bytes(hdr[17..25].try_into().unwrap_or_default());
    let len = u32::from_le_bytes(hdr[25..29].try_into().unwrap_or_default()) as usize;
    let mut payload = vec![0u8; len];
    if len > 0 {
        worker.stdout.read_exact(&mut payload)?;
    }
    Ok(ChildCompileReply {
        status,
        elapsed_ms,
        commit_before,
        commit_after,
        payload,
    })
}

fn log_child_compiled(
    shader_hash: &str,
    attempt: u32,
    uses: u32,
    wall_ms: u64,
    spawn_ms: Option<u64>,
    reply: &ChildCompileReply,
    (job_peak, limit_mb): (u64, u64),
) {
    let before_mb = reply.commit_before as f64 / (1024.0 * 1024.0);
    let after_mb = reply.commit_after as f64 / (1024.0 * 1024.0);
    let delta_mb = (reply.commit_after as i64 - reply.commit_before as i64) as f64 / (1024.0 * 1024.0);
    let peak_mb = job_peak.max(reply.commit_after) as f64 / (1024.0 * 1024.0);
    let startup_ms = spawn_ms.map(|s| s + wall_ms.saturating_sub(reply.elapsed_ms));
    tracing::info!(
        shader = shader_hash,
        attempt,
        child_uses = uses,
        elapsed_ms = reply.elapsed_ms,
        wall_ms,
        startup_ms,
        commit_before_mb = format_args!("{before_mb:.1}"),
        commit_after_mb = format_args!("{after_mb:.1}"),
        delta_mb = format_args!("{delta_mb:+.1}"),
        job_peak_mb = format_args!("{peak_mb:.1}"),
        limit_mb,
        "compute compiler: shader compiled"
    );
}

/// Compiles a compute PSO in a short-lived, Job-Object-capped child process so
/// the NVIDIA D3D12 driver's compiler heap is bounded and reclaimed by the OS.
/// Up to `LARP_COMPILER_CHILDREN` children run in parallel, each capped so
/// their sum stays within the global RAM ceiling. A shader that hits its
/// per-child ceiling is retried solo in an empty child with the full ceiling.
fn compile_compute_isolated(
    shader_hash: &str,
    pipeline_name: &str,
    root_blob: &[u8],
    cs_dxil: &[u8],
) -> Result<Option<Vec<u8>>, ()> {
    use std::cell::RefCell;
    thread_local! {
        static CHILD: RefCell<Option<BlobCompilerChild>> = const { RefCell::new(None) };
    }
    let max_children = compiler_children_env();
    let recycle_every = compiler_recycle_env();
    let env_mb = compiler_mem_mb_env();

    static LOGGED_CFG: std::sync::Once = std::sync::Once::new();
    LOGGED_CFG.call_once(|| {
        let per_child_mb = compiler_mem_limit_bytes(
            false,
            max_children,
            env_mb,
            crate::host::physical_ram_status(),
        ) / COMPILER_MIB;
        tracing::info!(
            children = max_children,
            recycle_every,
            max_reuse_mb = MAX_CHILD_REUSE_COMMIT / COMPILER_MIB,
            per_child_mb,
            "compute compiler: pool configured"
        );
    });

    wait_for_free_ram();
    let parallel_res = {
        let _parallel = acquire_parallel_slot(max_children);
        CHILD.with(|cell| {
            let mut slot = cell.borrow_mut();
            let mut spawn_ms = None;
            if slot.is_none() {
                let limit_bytes = compiler_mem_limit_bytes(
                    false,
                    max_children,
                    env_mb,
                    crate::host::physical_ram_status(),
                );
                if let Some((child, ms)) = spawn_blob_compiler(limit_bytes) {
                    *slot = Some(child);
                    spawn_ms = Some(ms);
                }
            }
            let Some(worker) = slot.as_mut() else {
                return Err("spawn_failed");
            };
            let started = std::time::Instant::now();
            let req = send_compile_request(worker, root_blob, cs_dxil);
            let wall_ms = started.elapsed().as_millis() as u64;
            let job_peak = worker.job.as_ref().map_or(0, JobHandle::peak_memory);
            let limit_mb = worker.limit_bytes / COMPILER_MIB;

            match req {
                Ok(reply) if reply.status == 0 => {
                    worker.uses += 1;
                    log_child_compiled(
                        shader_hash,
                        1,
                        worker.uses,
                        wall_ms,
                        spawn_ms,
                        &reply,
                        (job_peak, limit_mb),
                    );
                    if worker.uses >= recycle_every || reply.commit_after >= MAX_CHILD_REUSE_COMMIT {
                        *slot = None;
                    }
                    Ok(reply.payload)
                }
                Ok(reply) => {
                    let after_mb = reply.commit_after as f64 / (1024.0 * 1024.0);
                    let peak = job_peak.max(reply.commit_after);
                    tracing::warn!(
                        shader = shader_hash,
                        attempt = 1,
                        elapsed_ms = reply.elapsed_ms,
                        commit_after_mb = format_args!("{after_mb:.1}"),
                        job_peak_mb = format_args!("{:.1}", peak as f64 / (1024.0 * 1024.0)),
                        limit_mb,
                        "compute compiler: shader refused by D3D12; will retry solo"
                    );
                    *slot = None;
                    Err("d3d12_refused")
                }
                Err(_) => {
                    tracing::warn!(
                        shader = shader_hash,
                        attempt = 1,
                        elapsed_ms = wall_ms,
                        job_peak_mb = format_args!("{:.1}", job_peak as f64 / (1024.0 * 1024.0)),
                        limit_mb,
                        "compute compiler: child terminated or hit memory limit; will retry solo"
                    );
                    *slot = None;
                    Err("child_terminated_or_oom")
                }
            }
        })
    };

    if let Ok(payload) = parallel_res {
        return Ok(Some(payload));
    }

    // Solo retry in an empty child with the full ceiling and no other children running.
    wait_for_free_ram();
    let _solo = acquire_solo_slot();
    let limit_bytes = compiler_mem_limit_bytes(true, 1, env_mb, crate::host::physical_ram_status());
    let limit_mb = limit_bytes / COMPILER_MIB;
    tracing::info!(shader = shader_hash, limit_mb, "compute compiler: retrying solo in empty child");
    let Some((mut solo_worker, spawn_ms)) = spawn_blob_compiler(limit_bytes) else {
        record_failed_compute(shader_hash, pipeline_name, 0, 0, "spawn_failed");
        return Err(());
    };
    let started = std::time::Instant::now();
    let req = send_compile_request(&mut solo_worker, root_blob, cs_dxil);
    let wall_ms = started.elapsed().as_millis() as u64;
    let job_peak = solo_worker.job.as_ref().map_or(0, JobHandle::peak_memory);
    drop(solo_worker);

    match req {
        Ok(reply) if reply.status == 0 => {
            log_child_compiled(
                shader_hash,
                2,
                1,
                wall_ms,
                Some(spawn_ms),
                &reply,
                (job_peak, limit_mb),
            );
            Ok(Some(reply.payload))
        }
        Ok(reply) => {
            let after_mb = reply.commit_after as f64 / (1024.0 * 1024.0);
            let peak = job_peak.max(reply.commit_after);
            tracing::warn!(
                shader = shader_hash,
                attempt = 2,
                elapsed_ms = reply.elapsed_ms,
                commit_after_mb = format_args!("{after_mb:.1}"),
                job_peak_mb = format_args!("{:.1}", peak as f64 / (1024.0 * 1024.0)),
                limit_mb,
                "compute compiler: shader refused by D3D12 on solo retry"
            );
            record_failed_compute(shader_hash, pipeline_name, peak, reply.elapsed_ms, "d3d12_refused");
            Ok(None)
        }
        Err(_) => {
            tracing::warn!(
                shader = shader_hash,
                attempt = 2,
                elapsed_ms = wall_ms,
                job_peak_mb = format_args!("{:.1}", job_peak as f64 / (1024.0 * 1024.0)),
                limit_mb,
                "compute compiler: solo child terminated or hit memory limit"
            );
            record_failed_compute(
                shader_hash,
                pipeline_name,
                job_peak,
                wall_ms,
                "child_terminated_or_oom",
            );
            Err(())
        }
    }
}

/// Entry point for the short-lived out-of-process compute PSO compiler
/// (`LARP_BLOB_COMPILER=1`). Exits after `LARP_COMPILER_RECYCLE` (default 64)
/// compiles or 1 GiB private commit so the driver's compiler allocations are
/// returned to the OS.
pub fn run_blob_compiler() {
    use std::io::{Read, Write};
    let recycle_every = compiler_recycle_env();

    let mut dev: Option<ID3D12Device> = None;
    // SAFETY: standard D3D12CreateDevice on the default adapter.
    let ok = unsafe {
        D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut dev)
    };
    let Some(device) = ok.ok().and(dev) else {
        return;
    };

    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    let mut count = 0u32;

    loop {
        let mut len_buf = [0u8; 4];
        if stdin.read_exact(&mut len_buf).is_err() {
            break;
        }
        let root_len = u32::from_le_bytes(len_buf) as usize;
        let mut root_blob = vec![0u8; root_len];
        if root_len > 0 && stdin.read_exact(&mut root_blob).is_err() {
            break;
        }
        if stdin.read_exact(&mut len_buf).is_err() {
            break;
        }
        let cs_len = u32::from_le_bytes(len_buf) as usize;
        let mut cs_dxil = vec![0u8; cs_len];
        if cs_len > 0 && stdin.read_exact(&mut cs_dxil).is_err() {
            break;
        }

        let commit_before = crate::host::private_commit();
        let started = std::time::Instant::now();
        // SAFETY: `root_blob` and `cs_dxil` are live for the duration of the calls.
        let compiled = unsafe {
            device.CreateRootSignature::<ID3D12RootSignature>(0, &root_blob).ok().and_then(|root| {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: cs_dxil.as_ptr().cast(),
                        BytecodeLength: cs_dxil.len(),
                    },
                    ..Default::default()
                };
                let pso: ID3D12PipelineState = device.CreateComputePipelineState(&desc).ok()?;
                let blob = pso.GetCachedBlob().ok()?;
                let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                Some(bytes.to_vec())
            })
        };
        let elapsed_ms = started.elapsed().as_millis() as u64;
        let commit_after = crate::host::private_commit();

        let mut hdr = [0u8; 29];
        hdr[1..9].copy_from_slice(&elapsed_ms.to_le_bytes());
        hdr[9..17].copy_from_slice(&commit_before.to_le_bytes());
        hdr[17..25].copy_from_slice(&commit_after.to_le_bytes());
        let write_res = match compiled {
            Some(bytes) => {
                hdr[0] = 0;
                hdr[25..29].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
                stdout.write_all(&hdr).and_then(|()| stdout.write_all(&bytes))
            }
            None => {
                hdr[0] = 1;
                hdr[25..29].copy_from_slice(&0u32.to_le_bytes());
                stdout.write_all(&hdr)
            }
        };
        if write_res.and_then(|()| stdout.flush()).is_err() {
            break;
        }

        count += 1;
        if count >= recycle_every || commit_after >= MAX_CHILD_REUSE_COMMIT {
            break;
        }
    }
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((cached_root(device, bytes)?, Arc::from(bytes)))
    }
}

/// A root signature shared by every host pipeline whose serialized root
/// signature is the same. Made once, never changed after, and only read:
/// D3D12 root signatures are free-threaded immutable objects (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct SharedRoot(ID3D12RootSignature);

/// The root signature `device` makes of the serialized `bytes`, made once
/// per device and bytes: many title pipelines translate to the same few
/// root signatures, and the host makes each anew otherwise. A failure is
/// not kept. Keyed by the device's address as well, so a second device (a
/// test's) never gets the first one's; the host itself makes one device for
/// the run (`crate::host::host`).
///
/// Keying by the raw address is sound although the map holds no reference
/// to the device itself: every root signature kept under an address is a
/// child of that device, and a D3D12 device child holds a reference on the
/// device that made it (`ID3D12DeviceChild::GetDevice` hands it back). The
/// entries are never removed, so a device with an entry here stays alive
/// for the process, and its address can never be freed and reused by
/// another device that would then be served the first one's root signatures.
fn cached_root(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    use windows::core::Interface;
    type Roots = HashMap<usize, HashMap<Vec<u8>, SharedRoot>>;
    static ROOTS: LazyLock<RwLock<Roots>> = LazyLock::new(Default::default);
    let raw = device.as_raw() as usize;
    if let Some(root) = ROOTS.read().unwrap_or_else(|e| e.into_inner()).get(&raw).and_then(|roots| roots.get(bytes)) {
        return Ok(root.0.clone());
    }
    // Made outside the lock: the driver may take a while.
    // SAFETY: `bytes` is a whole serialized root signature.
    let made: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes)? };
    let mut roots = ROOTS.write().unwrap_or_else(|e| e.into_inner());
    // Another thread may have made the same one meanwhile: every caller
    // takes the one kept first.
    let kept = roots.entry(raw).or_default().entry(bytes.to_vec()).or_insert(SharedRoot(made));
    Ok(kept.0.clone())
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn borrowed_code_names_blobs_as_copied_code_did() {
        let vs: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let ps: Vec<u8> = (0..777u32).map(|i| (i * 7 % 13) as u8).collect();
        // The copies the names were made of before: a stage's bytes out of
        // its description, none for an absent stage.
        let copied = |code: Option<&[u8]>| -> Vec<u8> {
            let desc = code.map_or(D3D12_SHADER_BYTECODE::default(), |c| D3D12_SHADER_BYTECODE {
                pShaderBytecode: c.as_ptr().cast(),
                BytecodeLength: c.len(),
            });
            if desc.pShaderBytecode.is_null() {
                return Vec::new();
            }
            // SAFETY: points at `code`, alive here.
            unsafe { std::slice::from_raw_parts(desc.pShaderBytecode.cast::<u8>(), desc.BytecodeLength) }.to_vec()
        };
        let root = [9u8, 8, 7];
        let gs = [5u8; 33];
        for (kind, code, state) in [
            ("compute", vec![Some(&vs[..])], ""),
            ("graphics", vec![Some(&vs[..]), Some(&ps[..])], "state"),
            ("graphics", vec![Some(&vs[..]), None], "state"),
            ("mesh triangles", vec![Some(&ps[..]), Some(&vs[..])], "mesh state"),
        ] {
            let borrowed: Vec<&[u8]> = code.iter().map(|c| c.unwrap_or(&[])).collect();
            let copies: Vec<Vec<u8>> = code.iter().map(|&c| copied(c)).collect();
            let copies: Vec<&[u8]> = copies.iter().map(|c| &c[..]).collect();
            assert_eq!(
                super::super::blobs::name(kind, &root, &borrowed, state),
                super::super::blobs::name(kind, &root, &copies, state),
                "{kind}"
            );
            let mut with_gs = borrowed.clone();
            with_gs.push(&gs);
            let mut copies_gs = copies.clone();
            copies_gs.push(&gs);
            assert_eq!(
                super::super::blobs::name(kind, &root, &with_gs, state),
                super::super::blobs::name(kind, &root, &copies_gs, state),
            );
        }
        // SAFETY: an absent stage: a null pointer, never read.
        assert!(unsafe { code_slice(&D3D12_SHADER_BYTECODE::default()) }.is_empty());
    }

    /// A serialized root signature with `constants` root constants.
    fn serialized_root(constants: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: constants },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: &param, ..Default::default() },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: the description points at `param`, alive here.
        unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("serialized");
            let blob = blob.expect("blob");
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
        }
    }

    #[test]
    #[ignore = "requires a D3D12 hardware adapter and WARP"]
    fn root_signatures_and_device2_are_kept_per_device() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;
        let device = |adapter: Option<&windows::core::IUnknown>| {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: a plain device creation.
            unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.expect("device");
            device.expect("device")
        };
        let hardware = device(None);
        // SAFETY: plain DXGI calls.
        let warp: IDXGIAdapter = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().expect("factory").EnumWarpAdapter() }
            .expect("WARP");
        let warp = device(Some(&warp.cast().expect("IUnknown")));
        // vkd3d-proton (larp under Wine) hands back the hardware device for
        // the WARP adapter, so there is no second device to compare with.
        let two_devices = hardware.as_raw() != warp.as_raw();
        if !two_devices {
            eprintln!("WARP gave the hardware device itself; the cross-device checks are skipped");
        }

        let (four, eight) = (serialized_root(4), serialized_root(8));
        let a = cached_root(&hardware, &four).expect("made");
        let b = cached_root(&hardware, &four).expect("kept");
        assert_eq!(a.as_raw(), b.as_raw(), "one root signature per device and bytes");
        assert_ne!(a.as_raw(), cached_root(&hardware, &eight).expect("made").as_raw());
        if two_devices {
            let w = cached_root(&warp, &four).expect("made on WARP");
            assert_ne!(a.as_raw(), w.as_raw(), "another device makes its own");
            assert_eq!(
                w.as_raw(),
                cached_root(&warp, &four).expect("kept").as_raw()
            );
        }
        assert!(cached_root(&hardware, b"not a root signature").is_err());
        assert!(cached_root(&hardware, b"not a root signature").is_err(), "a failure is not kept");

        let first = device2(&hardware).expect("ID3D12Device2");
        assert!(std::ptr::eq(first, device2(&hardware).expect("kept")));
        if two_devices {
            assert!(device2(&warp).is_none(), "another device asks afresh");
        }
    }
}

#[cfg(test)]
mod quad_mask_tests {
    use super::*;

    /// A state that takes the quad mask: depth test on, depth format 20
    /// (`DXGI_FORMAT_D32_FLOAT_S8X24_UINT`), triangles, one sample.
    fn eligible() -> GraphicsState {
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = true.into();
        g.depth_format = DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(3);
        g.samples.Count = 1;
        g
    }

    #[test]
    fn takes_quad_mask_accepts_depth_tested_single_sample_triangles() {
        assert!(eligible().takes_quad_mask());
    }

    #[test]
    fn takes_quad_mask_rejects_each_other_case() {
        let mut g = eligible();
        g.depth.DepthEnable = false.into();
        assert!(!g.takes_quad_mask(), "depth test off");

        let mut g = eligible();
        g.depth_format = DXGI_FORMAT(40); // D32_FLOAT
        assert!(!g.takes_quad_mask(), "other depth format");
        g.depth_format = DXGI_FORMAT(0);
        assert!(!g.takes_quad_mask(), "no depth format");

        for topology in [0, 1, 2, 4] {
            let mut g = eligible();
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology);
            assert!(!g.takes_quad_mask(), "topology type {topology}");
        }

        for count in [2, 4, 8] {
            let mut g = eligible();
            g.samples.Count = count;
            assert!(!g.takes_quad_mask(), "{count} samples");
        }
    }

    #[test]
    fn the_default_state_does_not_take_the_quad_mask() {
        // Topology undefined and no depth format: not prewarmed.
        assert!(!GraphicsState::default().takes_quad_mask());
    }
}

#[cfg(test)]
mod fork_tests {
    use super::*;

    #[test]
    fn root_signature_key_distinguishes_device_compute_params_samplers_and_float_bits() {
        let base_sampler = StaticSamplerKey {
            filter: 0,
            address: [1, 1, 1],
            mip_lod_bias_bits: 0.0f32.to_bits(),
            max_anisotropy: 1,
            comparison: 0,
            border: 0,
            min_lod_bits: 0.0f32.to_bits(),
            max_lod_bits: 100.0f32.to_bits(),
            shader_register: 0,
            register_space: SAMPLER_SPACE,
            visibility: D3D12_SHADER_VISIBILITY_PIXEL.0,
        };
        let a = RootSignatureKey {
            device: 0x1000,
            compute: false,
            params: vec![RootParamKey::Constants {
                shader_register: 0,
                register_space: USER_DATA_SPACE,
                num_32bit_values: 8,
                visibility: D3D12_SHADER_VISIBILITY_VERTEX.0,
            }],
            samplers: vec![base_sampler],
        };
        let mut same = a.clone();
        assert_eq!(a, same);

        same.compute = true;
        assert_ne!(a, same);
        same.compute = false;
        same.device = 0x2000;
        assert_ne!(a, same);
        same.device = 0x1000;
        same.samplers[0].min_lod_bits = (-0.0f32).to_bits();
        assert_ne!(a, same);
    }

    #[test]
    fn code_slice_handles_null_empty_and_valid_buffers() {
        let null_code = D3D12_SHADER_BYTECODE { pShaderBytecode: std::ptr::null(), BytecodeLength: 16 };
        // SAFETY: null pointer is handled without dereferencing.
        assert!(unsafe { code_slice(&null_code) }.is_empty());

        let buf = [1u8, 2, 3, 4];
        let zero_len = D3D12_SHADER_BYTECODE { pShaderBytecode: buf.as_ptr().cast(), BytecodeLength: 0 };
        // SAFETY: zero-length slice does not dereference pointer.
        assert!(unsafe { code_slice(&zero_len) }.is_empty());

        let valid = D3D12_SHADER_BYTECODE { pShaderBytecode: buf.as_ptr().cast(), BytecodeLength: buf.len() };
        // SAFETY: `buf` is valid for the duration of the call.
        assert_eq!(unsafe { code_slice(&valid) }, &buf);
    }

    #[test]
    fn queued_compute_takes_slots_whenever_children_make_it() {
        assert_eq!(compute_slots(true, true, false, || 6), Some(6));
        assert_eq!(compute_slots(false, true, false, || 6), None);
        assert_eq!(compute_slots(true, false, false, || 6), None);
        assert_eq!(compute_slots(true, true, true, || 6), None);
    }

    #[test]
    fn default_compiler_children_follow_free_ram_within_a_quarter_and_half_of_the_processors() {
        assert_eq!(default_compiler_children(12, Some(25 * COMPILER_GIB)), 6);
        assert_eq!(default_compiler_children(12, Some(9 * COMPILER_GIB)), 3);
        assert_eq!(default_compiler_children(12, Some(2 * COMPILER_GIB)), 3);
        assert_eq!(default_compiler_children(12, Some(12 * COMPILER_GIB)), 4);
        assert_eq!(default_compiler_children(32, Some(60 * COMPILER_GIB)), 8);
        assert_eq!(default_compiler_children(4, Some(60 * COMPILER_GIB)), 2);
        assert_eq!(default_compiler_children(2, None), 1);
    }

    #[test]
    fn compiler_mem_limit_defaults_to_half_ram_and_caps_at_free_minus_4gb() {
        let ram = Some((32 * COMPILER_GIB, 24 * COMPILER_GIB));
        // Single child: full global ceiling (16 GiB) or solo retry (20 GiB).
        assert_eq!(compiler_mem_limit_bytes(false, 1, None, ram), 16 * COMPILER_GIB);
        assert_eq!(compiler_mem_limit_bytes(true, 1, None, ram), 20 * COMPILER_GIB);

        // 8 parallel children: sum never exceeds global ceiling (16 GiB / 8 = 2 GiB each).
        assert_eq!(compiler_mem_limit_bytes(false, 8, None, ram), 2 * COMPILER_GIB);
        assert_eq!(compiler_mem_limit_bytes(true, 8, None, ram), 20 * COMPILER_GIB);

        let tight = Some((32 * COMPILER_GIB, 14 * COMPILER_GIB));
        assert_eq!(compiler_mem_limit_bytes(false, 1, None, tight), 10 * COMPILER_GIB);
        assert_eq!(compiler_mem_limit_bytes(false, 8, None, tight), (10 * COMPILER_GIB) / 8);
        assert_eq!(compiler_mem_limit_bytes(true, 8, None, tight), 10 * COMPILER_GIB);

        assert_eq!(compiler_mem_limit_bytes(false, 1, Some(8192), ram), 8192 * COMPILER_MIB);
        assert_eq!(compiler_mem_limit_bytes(false, 4, Some(8192), ram), 2048 * COMPILER_MIB);
        assert_eq!(compiler_mem_limit_bytes(true, 4, Some(8192), ram), 20 * COMPILER_GIB);
    }

    #[test]
    fn free_ram_floor_pauses_below_4gb() {
        assert!(free_ram_below_floor(Some(MIN_FREE_RAM_BYTES - 1)));
        assert!(!free_ram_below_floor(Some(MIN_FREE_RAM_BYTES)));
        assert!(!free_ram_below_floor(Some(MIN_FREE_RAM_BYTES + 1)));
        assert!(!free_ram_below_floor(None));
    }

    #[test]
    fn compute_gate_allows_parallel_and_excludes_during_solo() {
        let p1 = acquire_parallel_slot(4);
        let p2 = acquire_parallel_slot(4);
        drop(p1);
        drop(p2);
        let solo = acquire_solo_slot();
        drop(solo);
    }

    fn push_input(g: &mut GraphicsState, name: &str, index: u32, format: DXGI_FORMAT, slot: u32, offset: u32) {
        let cname = CString::new(name).unwrap();
        g.names.push(cname);
        let ptr = g.names.last().unwrap().as_ptr();
        g.inputs.push(D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(ptr.cast()),
            SemanticIndex: index,
            Format: format,
            InputSlot: slot,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        });
    }

    #[test]
    fn graphics_state_describe_matches_legacy_format() {
        let default_state = GraphicsState::default();
        assert_eq!(default_state.describe(), default_state.describe_legacy());

        let mut custom = GraphicsState::default();
        custom.depth_bounds = true;
        custom.sample_mask = 0x0F0F_00FF;
        custom.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        custom.depth.DepthEnable = false.into();
        custom.targets.NumRenderTargets = 2;
        custom.targets.RTFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        custom.targets.RTFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
        custom.depth_format = DXGI_FORMAT_D32_FLOAT;
        custom.samples = DXGI_SAMPLE_DESC { Count: 4, Quality: 1 };
        custom.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
        custom.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        push_input(&mut custom, "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0);
        assert_eq!(custom.describe(), custom.describe_legacy());

        push_input(&mut custom, "TEXCOORD", 1, DXGI_FORMAT_R16G16_FLOAT, 1, 12);
        push_input(&mut custom, "COLOR\"SPECIAL", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 24);
        custom.described.take();
        assert_eq!(custom.describe(), custom.describe_legacy());
        // Cached pointer stays stable across repeated calls.
        assert_eq!(custom.describe().as_ptr(), custom.describe().as_ptr());
    }
}

#[cfg(test)]
mod mesh_split_tests {
    use super::*;

    #[test]
    fn mesh_split_flag_leaves_old_gen_mesh_pipelines_and_null_ps_does_not() {
        // `LARP_MESH_AS_VS` leaves old-gen mesh pipelines as they are; only the
        // diagnostic `LARP_MESH_NULL_PS` makes every mesh pipeline anew.
        assert!(mesh_old_gen_allowed(false));
        assert!(!mesh_old_gen_allowed(true));
    }

    const MESH: i32 = D3D12_SHADER_VISIBILITY_MESH.0;
    const PIXEL: i32 = D3D12_SHADER_VISIBILITY_PIXEL.0;
    const VERTEX: i32 = D3D12_SHADER_VISIBILITY_VERTEX.0;
    const ALL: i32 = D3D12_SHADER_VISIBILITY_ALL.0;

    fn constants(n: u32, visibility: i32) -> RootParamKey {
        RootParamKey::Constants { shader_register: 0, register_space: USER_DATA_SPACE, num_32bit_values: n, visibility }
    }

    fn view(kind: D3D12_ROOT_PARAMETER_TYPE, register: u32, visibility: i32) -> RootParamKey {
        RootParamKey::Descriptor { kind: kind.0, shader_register: register, register_space: ROOT_CBV_SPACE, visibility }
    }

    fn sampler(visibility: i32) -> StaticSamplerKey {
        StaticSamplerKey {
            filter: 0,
            address: [1; 3],
            mip_lod_bias_bits: 0,
            max_anisotropy: 1,
            comparison: 1,
            border: 0,
            min_lod_bits: 0,
            max_lod_bits: f32::MAX.to_bits(),
            shader_register: 0,
            register_space: SAMPLER_SPACE,
            visibility,
        }
    }

    #[test]
    fn mesh_split_root_keys_show_the_mesh_stage_to_vertex_and_mirror_it_for_compute() {
        let params = vec![
            constants(4, MESH),
            view(D3D12_ROOT_PARAMETER_TYPE_SRV, 3, MESH),
            RootParamKey::Table { uav: true, base_register: 5, register_space: ROOT_CBV_SPACE, visibility: MESH },
            constants(2, PIXEL),
            view(D3D12_ROOT_PARAMETER_TYPE_CBV, 2, PIXEL),
        ];
        let samplers = vec![sampler(MESH), sampler(PIXEL)];
        let ((gp, gs), (cp, cs)) = split_root_keys(&params, &samplers, (3, 1)).expect("keys");
        assert_eq!(
            gp,
            vec![
                constants(4, VERTEX),
                view(D3D12_ROOT_PARAMETER_TYPE_SRV, 3, VERTEX),
                RootParamKey::Table { uav: true, base_register: 5, register_space: ROOT_CBV_SPACE, visibility: VERTEX },
                constants(2, PIXEL),
                view(D3D12_ROOT_PARAMETER_TYPE_CBV, 2, PIXEL),
            ]
        );
        assert_eq!(gs, vec![sampler(VERTEX), sampler(PIXEL)]);
        assert_eq!(
            cp,
            vec![
                constants(4, ALL),
                view(D3D12_ROOT_PARAMETER_TYPE_SRV, 3, ALL),
                RootParamKey::Table { uav: true, base_register: 5, register_space: ROOT_CBV_SPACE, visibility: ALL },
                RootParamKey::Descriptor {
                    kind: D3D12_ROOT_PARAMETER_TYPE_UAV.0,
                    shader_register: u32::from(larp_shader::emit::SPLIT_INDEX_SLOT),
                    register_space: larp_shader::emit::SPLIT_INDEX_SPACE,
                    visibility: ALL,
                },
            ]
        );
        assert_eq!(cs, vec![sampler(ALL)]);
        assert!(split_root_keys(&params, &samplers, (6, 1)).is_none());
        assert!(split_root_keys(&params, &samplers, (3, 3)).is_none());
    }

    /// A synthetic split (hand-written index and vertex programs keeping
    /// the binding contract of `larp_shader::emit::mesh_split`) recorded as
    /// `crate::draw` records a segment of split mesh dispatches
    /// (`crate::meshsplit::execute`), on the root signatures
    /// [`split_root_keys`] makes: a dispatch of two groups and one of one,
    /// each group a four-lane quad (two triangles and a degenerate slot)
    /// over a 64x16 viewport of four 16-pixel columns, the second dispatch's
    /// user data placing it at column 2. The index program reads the lanes
    /// and slots from the mirrored user data, so the columns are covered only
    /// if each dispatch's graphics arguments reached the compute bind point
    /// and each draw fetched its own place; the pixel stage's parameter sits
    /// at the same register as the vertex stage's.
    #[test]
    #[ignore = "needs a D3D12 GPU with enhanced barriers and FXC (windy)"]
    fn mesh_split_synthetic_pair_draws_what_the_index_program_wrote() {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        const INDEX: &str = r"
cbuffer U : register(b0, space0) { uint L; uint P; };
RWByteAddressBuffer idx : register(u240, space1);
[numthreads(4, 1, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupThreadID) {
    if (t >= P) return;
    uint3 local = t == 0 ? uint3(0, 1, 2) : t == 1 ? uint3(2, 1, 3) : uint3(0, 0, 0);
    idx.Store3(((g.x * P + t) * 3) * 4, g.x * L + local);
}";
        const BATCHED: &str = r"
cbuffer B : register(b0, space8) { uint draws; uint groups_total; };
ByteAddressBuffer table : register(t0, space8);
ByteAddressBuffer user : register(t1, space8);
RWByteAddressBuffer idx : register(u240, space1);
[numthreads(4, 1, 1)]
void main(uint3 gid : SV_GroupID, uint t : SV_GroupThreadID) {
    uint d = 0;
    for (uint k = 1; k < draws; ++k) { if (table.Load(k * 4) <= gid.x) d = k; }
    uint gl = gid.x - table.Load(d * 4);
    uint index_base = table.Load((draws + d) * 4);
    uint user_base = table.Load((2 * draws + d) * 4);
    uint L = user.Load(user_base * 4), P = user.Load((user_base + 1) * 4);
    if (t >= P) return;
    uint3 local = t == 0 ? uint3(0, 1, 2) : t == 1 ? uint3(2, 1, 3) : uint3(0, 0, 0);
    idx.Store3((index_base + (gl * P + t) * 3) * 4, gl * L + local);
}";
        const VS: &str = r"
cbuffer U : register(b0, space0) { uint L; uint P; uint column; };
float4 main(uint id : SV_VertexID) : SV_Position {
    uint g = id / L, lane = id % L;
    float x0 = -1.0 + 0.5 * (g + column);
    return float4((lane & 1) ? x0 + 0.5 : x0, (lane & 2) ? 1.0 : -1.0, 0.0, 1.0);
}";
        const PS: &str = r"
cbuffer U : register(b0, space0) { uint scale; };
RWByteAddressBuffer hits : register(u3, space1);
void main(float4 pos : SV_Position) {
    uint dummy;
    hits.InterlockedAdd((uint(pos.x) / 16) * 4, scale, dummy);
}";
        fn compile(src: &str, target: &str) -> ID3DBlob {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            let target_c = CString::new(target).unwrap();
            // SAFETY: the source and names live through the call.
            let r = unsafe {
                D3DCompile(
                    src.as_ptr().cast(),
                    src.len(),
                    PCSTR::null(),
                    None,
                    None,
                    windows::core::s!("main"),
                    PCSTR(target_c.as_ptr().cast()),
                    0,
                    0,
                    &mut code,
                    Some(&mut errors),
                )
            };
            if r.is_err() {
                // SAFETY: the blob's own bytes.
                let text = errors.map(|e| unsafe {
                    String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()))
                        .into_owned()
                });
                panic!("compile {target}: {r:?} {text:?}");
            }
            code.unwrap()
        }
        fn bytes(b: &ID3DBlob) -> D3D12_SHADER_BYTECODE {
            // SAFETY: the blob's own bytes, alive while `b` is.
            unsafe { D3D12_SHADER_BYTECODE { pShaderBytecode: b.GetBufferPointer(), BytecodeLength: b.GetBufferSize() } }
        }

        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
        let device = device.unwrap();

        // The mesh pipeline's root parameters: the mesh stage's user data,
        // then the pixel stage's (the same register, another visibility).
        let params = vec![constants(3, MESH), constants(1, PIXEL), view(D3D12_ROOT_PARAMETER_TYPE_UAV, 3, PIXEL)];
        let ((gp, gs), (cp, csm)) = split_root_keys(&params, &[], (1, 0)).unwrap();
        let key = |compute, params, samplers| RootSignatureKey { device: device.as_raw() as usize, compute, params, samplers };
        let groot = cached_root_signature(&device, key(false, gp, gs)).expect("graphics root signature");
        let (bp, bs) = batched_root_keys(&cp, &csm);
        let croot = cached_root_signature(&device, key(true, cp, csm)).expect("compute root signature");
        let broot = cached_root_signature(&device, key(true, bp, bs)).expect("batched root signature");

        let (index_code, vs_code, ps_code) = (compile(INDEX, "cs_5_1"), compile(VS, "vs_5_1"), compile(PS, "ps_5_1"));
        let batched_code = compile(BATCHED, "cs_5_1");
        // SAFETY: a description of live code and a live root signature.
        let bcs: ID3D12PipelineState = unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&broot.root),
                CS: bytes(&batched_code),
                ..Default::default()
            })
        }
        .expect("batched index pipeline");
        // SAFETY: descriptions of live code and root signatures.
        let cs: ID3D12PipelineState = unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&croot.root),
                CS: bytes(&index_code),
                ..Default::default()
            })
        }
        .expect("index pipeline");
        let raster = D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        };
        // SAFETY: as above.
        let gfx: ID3D12PipelineState = unsafe {
            device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&groot.root),
                VS: bytes(&vs_code),
                PS: bytes(&ps_code),
                SampleMask: u32::MAX,
                RasterizerState: raster,
                IBStripCutValue: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            })
        }
        .expect("split graphics pipeline");

        let shared = |size: u64| -> (ID3D12Resource, *mut u32) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut b: Option<ID3D12Resource> = None;
            let mut at = std::ptr::null_mut();
            // SAFETY: creation and mapping of a CPU-visible buffer.
            unsafe {
                device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b)
                    .expect("buffer");
                let b = b.unwrap();
                b.Map(0, None, Some(&mut at)).expect("map");
                std::ptr::write_bytes(at.cast::<u8>(), 0xcd, size as usize);
                (b, at.cast())
            }
        };
        let (lanes, slots) = (4u32, 3u32);
        for batch in [false, true] {
            let mut segment = crate::meshsplit::Segment::default();
            let (hits, hits_at) = shared(256);
            // SAFETY: within the mapped 256 bytes.
            unsafe { std::ptr::write_bytes(hits_at, 0, 64) };
            // SAFETY: a live buffer.
            let hits_gpu = unsafe { hits.GetGPUVirtualAddress() };
            let ids = [groot.root.as_raw() as usize, gfx.as_raw() as usize, croot.root.as_raw() as usize, cs.as_raw() as usize];
            let users = [[lanes, slots, 0], [lanes, slots, 2]];
            for (x, user) in [(2u32, &users[0]), (1, &users[1])] {
                let (count, bytes) = crate::meshsplit::plan([x, 1, 1], slots).unwrap();
                let args = [
                    Some(crate::meshsplit::Mirror::Constants(user)),
                    Some(crate::meshsplit::Mirror::Constants(&[1])),
                    Some(crate::meshsplit::Mirror::Uav(hits_gpu)),
                ];
                segment.push(1, ids, (1, 1), (x, count, bytes), args.into_iter());
                segment.batched([broot.root.as_raw() as usize, bcs.as_raw() as usize], Some(0));
            }
            assert_eq!(segment.bytes, 512);
            let plan = segment.plan_with(batch);
            let words = crate::meshsplit::table_words(&plan);
            assert_eq!(words > 0, batch, "a batched dispatch for the run");
            let (indices, indices_at) = shared(segment.bytes);
            let (table, table_at) = shared(((words.max(1) * 4) as u64).next_multiple_of(256));

            // SAFETY: plain creation of a direct queue, allocator, list and fence.
            let (queue, alloc, list, fence): (ID3D12CommandQueue, ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12Fence) = unsafe {
                let queue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                    .unwrap();
                let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                (queue, alloc, list, device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap())
            };
            // SAFETY: an open list; live pipelines, root signatures and buffers.
            unsafe {
                list.RSSetViewports(&[D3D12_VIEWPORT { Width: 64.0, Height: 16.0, MaxDepth: 1.0, ..Default::default() }]);
                list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: 64, bottom: 16 }]);
                let list7: ID3D12GraphicsCommandList7 = list.cast().unwrap();
                let objects = |_| crate::meshsplit::Objects {
                    cs_root: &croot.root,
                    cs: &cs,
                    gfx_root: &groot.root,
                    gfx: &gfx,
                    batched: Some((&broot.root, &bcs)),
                };
                let table = batch.then(|| (table.GetGPUVirtualAddress(), table_at));
                crate::meshsplit::execute(&list, &segment, &plan, objects, indices.GetGPUVirtualAddress(), table, || {
                    crate::barriers::record_wait(&list7, crate::barriers::Wait::SplitAfter)
                });
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&fence, 1).unwrap();
                let event = CreateEventW(None, false, false, None).unwrap();
                fence.SetEventOnCompletion(1, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }
            drop(alloc);
            // SAFETY: the mapped buffers, the GPU done with them.
            let (first, second, counted) = unsafe {
                (
                    std::slice::from_raw_parts(indices_at, 18).to_vec(),
                    std::slice::from_raw_parts(indices_at.add(64), 9).to_vec(),
                    std::slice::from_raw_parts(hits_at, 4).to_vec(),
                )
            };
            let quad = |b: u32| [b, b + 1, b + 2, b + 2, b + 1, b + 3, b, b, b];
            assert_eq!(first, [quad(0), quad(lanes)].concat(), "the first dispatch's indices (batched {batch})");
            assert_eq!(second, quad(0).to_vec(), "the second dispatch's indices, at its own place (batched {batch})");
            assert_eq!(counted, vec![256, 256, 256, 0], "pixels drawn a column (batched {batch})");
        }
    }

    /// A value of a `{:#?}` print: a struct, a tuple (named or not), a list or a word.
    #[derive(Debug)]
    enum Printed {
        Struct(Vec<(String, Printed)>),
        Tuple(String, Vec<Printed>),
        List(Vec<Printed>),
        Word(String),
    }

    impl Printed {
        fn parse(text: &str) -> Printed {
            let mut tokens = Vec::new();
            let mut word = String::new();
            for c in text.chars() {
                if c.is_alphanumeric() || matches!(c, '_' | '.' | '-' | '+') {
                    word.push(c);
                    continue;
                }
                if !word.is_empty() {
                    tokens.push(std::mem::take(&mut word));
                }
                if "{}[](),:".contains(c) {
                    tokens.push(c.to_string());
                }
            }
            if !word.is_empty() {
                tokens.push(word);
            }
            let mut at = 0;
            Self::value(&tokens, &mut at)
        }

        fn value(t: &[String], at: &mut usize) -> Printed {
            let items = |t: &[String], at: &mut usize, close: &str| {
                let mut v = Vec::new();
                while t[*at] != close {
                    v.push(Self::value(t, at));
                    if t[*at] == "," {
                        *at += 1;
                    }
                }
                *at += 1;
                v
            };
            let head = t[*at].clone();
            *at += 1;
            match head.as_str() {
                "[" => Printed::List(items(t, at, "]")),
                "(" => Printed::Tuple(String::new(), items(t, at, ")")),
                _ if t.get(*at).is_some_and(|n| n == "(") => {
                    *at += 1;
                    Printed::Tuple(head, items(t, at, ")"))
                }
                _ if t.get(*at).is_some_and(|n| n == "{") => {
                    *at += 1;
                    let mut fields = Vec::new();
                    while t[*at] != "}" {
                        let name = t[*at].clone();
                        assert_eq!(t[*at + 1], ":", "a field name before {name}");
                        *at += 2;
                        fields.push((name, Self::value(t, at)));
                        if t[*at] == "," {
                            *at += 1;
                        }
                    }
                    *at += 1;
                    Printed::Struct(fields)
                }
                _ => Printed::Word(head),
            }
        }

        fn field(&self, name: &str) -> &Printed {
            match self {
                Printed::Struct(fields) => &fields.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no field {name}")).1,
                _ => panic!("not a struct: {self:?}"),
            }
        }

        fn list(&self) -> &[Printed] {
            match self {
                Printed::List(v) => v,
                _ => panic!("not a list: {self:?}"),
            }
        }

        fn num<T: std::str::FromStr>(&self) -> T {
            match self {
                Printed::Word(w) => w.parse().unwrap_or_else(|_| panic!("not a number: {w}")),
                _ => panic!("not a word: {self:?}"),
            }
        }
    }

    /// The bindings of a translated program from its `{:#?}` print
    /// (`<stage>.host.txt` of a replay case) and its DXIL.
    fn printed_host(text: &str, dxil: Vec<u8>) -> larp_shader::emit::HostShader {
        let p = Printed::parse(text.split("\n(dxil").next().unwrap_or(text));
        let bytes = |name: &str| p.field(name).list().iter().map(Printed::num::<u8>).collect::<Vec<u8>>();
        let stage = match p.field("stage") {
            Printed::Word(w) => match w.as_str() {
                "Vs" => larp_shader::HwStage::Vs,
                "Ps" => larp_shader::HwStage::Ps,
                "Ms" => larp_shader::HwStage::Ms,
                "Cs" => larp_shader::HwStage::Cs,
                other => panic!("stage {other}"),
            },
            other => panic!("stage {other:?}"),
        };
        let user_data = p
            .field("user_data")
            .list()
            .iter()
            .map(|u| larp_shader::emit::UserData {
                index: u.field("index").num(),
                slot: u.field("slot").num(),
                root: match u.field("root") {
                    Printed::Word(w) => match w.as_str() {
                        "Constants" => larp_shader::RootType::Constants,
                        "Descriptor" => larp_shader::RootType::Descriptor,
                        "Table" => larp_shader::RootType::Table,
                        "ImmediateSampler" => larp_shader::RootType::ImmediateSampler,
                        "ResourceHeap" => larp_shader::RootType::ResourceHeap,
                        "SamplerHeap" => larp_shader::RootType::SamplerHeap,
                        other => panic!("root {other}"),
                    },
                    Printed::Tuple(name, v) if name == "Other" => larp_shader::RootType::Other(v[0].num()),
                    other => panic!("root {other:?}"),
                },
                dword: u.field("dword").num(),
            })
            .collect();
        let static_samplers = p
            .field("static_samplers")
            .list()
            .iter()
            .map(|s| {
                let address: Vec<u32> = s.field("address").list().iter().map(Printed::num).collect();
                larp_shader::emit::StaticSampler {
                    filter: s.field("filter").num(),
                    address: [address[0], address[1], address[2]],
                    mip_lod_bias: s.field("mip_lod_bias").num(),
                    max_anisotropy: s.field("max_anisotropy").num(),
                    comparison: s.field("comparison").num(),
                    border: s.field("border").num(),
                    min_lod: s.field("min_lod").num(),
                    max_lod: s.field("max_lod").num(),
                }
            })
            .collect();
        assert!(p.field("root_indexed_views").list().is_empty(), "root indexed views are not replayed");
        larp_shader::emit::HostShader {
            stage,
            dxil,
            user_data,
            samplers: Vec::new(),
            static_samplers,
            root_cbvs: bytes("root_cbvs"),
            root_srvs: bytes("root_srvs"),
            root_uavs: bytes("root_uavs"),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    #[test]
    fn mesh_split_printed_host_reads_bindings_and_samplers() {
        let text = "HostShader {\n    stage: Ms,\n    dxil: [],\n    user_data: [\n        UserData {\n            index: 13,\n            slot: 4,\n            root: Constants,\n            dword: 0,\n        },\n        UserData {\n            index: 17,\n            slot: 0,\n            root: Other(\n                266,\n            ),\n            dword: 0,\n        },\n    ],\n    samplers: [],\n    static_samplers: [\n        StaticSampler {\n            filter: 149,\n            address: [\n                4,\n                4,\n                3,\n            ],\n            mip_lod_bias: -0.5,\n            max_anisotropy: 16,\n            comparison: 1,\n            border: 0,\n            min_lod: 0.0,\n            max_lod: 3.4028235e38,\n        },\n    ],\n    root_cbvs: [],\n    root_srvs: [\n        252,\n        3,\n    ],\n    root_uavs: [\n        240,\n    ],\n    root_indexed_views: [],\n    half_views: [],\n    half_accesses: 0,\n    lds_meetings: [\n        0,\n        0,\n    ],\n    constant_reads: [\n        (\n            1,\n            72,\n            480,\n            0,\n        ),\n    ],\n    slot_views: [],\n}\n(dxil: 26698 bytes, in the .dxil file)\n";
        let h = printed_host(text, vec![1, 2]);
        assert_eq!(h.stage, larp_shader::HwStage::Ms);
        assert_eq!(h.user_data_dwords(), 20);
        assert_eq!(h.user_data[1].root, larp_shader::RootType::Other(266));
        assert_eq!((h.root_srvs.as_slice(), h.root_uavs.as_slice(), h.dxil.as_slice()), (&[252, 3][..], &[240][..], &[1, 2][..]));
        assert_eq!(
            h.static_samplers,
            vec![larp_shader::emit::StaticSampler {
                filter: 149,
                address: [4, 4, 3],
                mip_lod_bias: -0.5,
                max_anisotropy: 16,
                comparison: 1,
                border: 0,
                min_lod: 0.0,
                max_lod: f32::MAX,
            }]
        );
    }

    /// Makes, for every case under `LARP_REPLAY_CASES` (a directory of
    /// `<ms>_<ps>/` with the programs' `.dxil`, `<stage>.host.txt`,
    /// `case.json` and, for the split the host makes (`crate::pipeline::split_record`),
    /// the title's mesh program `ms.container`), the mesh pipeline and its split's pipelines as the host
    /// makes them (`root_keys_for_stage`, `mesh_pipeline`, `split_pipelines`)
    /// on a device with the debug layer, and writes what each came to with
    /// the debug layer's messages to `LARP_REPLAY_CSV` (default
    /// `replay.csv` in the cases' directory). The title's graphics state is
    /// not in the cases: one render target of RGBA8, a 32-bit float depth
    /// target, the rest D3D12's defaults.
    /// The view heap's size on windy (`crate::descriptor::host`'s portable heap).
    const PORTABLE_VIEWS_FOR_REPLAY: u32 = 1_000_000;

    #[test]
    #[ignore = "needs a D3D12 GPU with mesh shaders and LARP_REPLAY_CASES (windy)"]
    fn split_pso_replay() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let dir = std::path::PathBuf::from(std::env::var("LARP_REPLAY_CASES").expect("LARP_REPLAY_CASES"));
        let csv_path = std::env::var("LARP_REPLAY_CSV").map_or_else(|_| dir.join("replay.csv"), std::path::PathBuf::from);
        let printed: usize = std::fs::read_dir(&dir)
            .expect("the cases")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .flat_map(|case| ["ms", "ps", "ps_quad", "vs", "cs"].map(|stage| case.join(format!("{stage}.host.txt"))))
            .filter_map(|path| std::fs::read_to_string(path).ok())
            .map(|text| usize::from(printed_host(&text, Vec::new()).stage != larp_shader::HwStage::Ls))
            .sum();
        println!("{printed} programs' bindings read");
        if std::env::var("LARP_REPLAY_OFFLINE").is_ok_and(|v| v == "1") {
            // No device: the split the host makes under windy's settings
            // (NVIDIA, waves of 32, native 16-bit), against the case's.
            larp_shader::emit::set_host_max_wave(32);
            larp_shader::emit::set_host_native16(true);
            larp_shader::emit::set_host_hw_f16_rtz(true);
            larp_shader::emit::set_host_nvidia(true);
            crate::descriptor::translate_as_host(PORTABLE_VIEWS_FOR_REPLAY - 1);
            let mut cases: Vec<_> = std::fs::read_dir(&dir).expect("the cases").filter_map(|e| e.ok().map(|e| e.path())).collect();
            cases.sort();
            let (mut same, mut total) = (0, 0);
            for case in cases.iter().filter(|c| c.join("ms.container").is_file()) {
                let read = |f: &str| std::fs::read(case.join(f)).ok();
                let record = crate::pipeline::split_record(&read("ms.container").unwrap(), None);
                let line = match &record {
                    crate::meshsplit::SplitRecord::Split(code) => {
                        let equal = read("vs.dxil").as_ref() == Some(&code.vs) && read("cs.dxil").as_ref() == Some(&code.cs);
                        if let Ok(out) = std::env::var("LARP_REPLAY_DUMP") {
                            let out = std::path::Path::new(&out).join(case.file_name().unwrap());
                            let _ = std::fs::create_dir_all(&out);
                            let _ = std::fs::write(out.join("vs.dxil"), &code.vs);
                            let _ = std::fs::write(out.join("cs.dxil"), &code.cs);
                        }
                        same += usize::from(equal);
                        format!("vs and cs equal the case's: {equal}")
                    }
                    crate::meshsplit::SplitRecord::Refused(why) => format!("refused: {why}"),
                };
                total += 1;
                println!("{} runtime_split: {line}", case.file_name().unwrap().to_string_lossy());
            }
            println!("runtime splits equal to the cases': {same} of {total}");
            return;
        }
        // SAFETY: plain debug layer and device creation on the default adapter.
        let (device, queue) = unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            let layer = D3D12GetDebugInterface(&mut debug);
            match (&layer, &debug) {
                (Ok(()), Some(debug)) => debug.EnableDebugLayer(),
                _ => println!("no debug layer ({layer:?}): results without its messages"),
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("D3D12CreateDevice");
            let device = device.unwrap();
            let queue: Option<ID3D12InfoQueue> = device.cast().ok();
            (device, queue)
        };
        // The translator's host settings as `crate::host` sets them for this
        // device, for the split the host makes (`ms.container`).
        // SAFETY: feature queries into plain structures of their size.
        unsafe {
            let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            if device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32).is_ok() {
                larp_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            }
            let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
            if device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, (&raw mut o4).cast(), size_of_val(&o4) as u32).is_ok() {
                larp_shader::emit::set_host_native16(o4.Native16BitShaderOpsSupported.as_bool());
            }
            use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter3, IDXGIFactory4};
            let nvidia = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
                .and_then(|a| a.GetDesc1())
                .is_ok_and(|d| d.VendorId == 0x10de);
            larp_shader::emit::set_host_hw_f16_rtz(nvidia);
            larp_shader::emit::set_host_nvidia(nvidia);
            println!("host settings: wave {} native16 {} nvidia {nvidia}", o1.WaveLaneCountMax, o4.Native16BitShaderOpsSupported.as_bool());
        }
        let views = std::env::var("LARP_REPLAY_VIEWS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(PORTABLE_VIEWS_FOR_REPLAY);
        crate::descriptor::translate_as_host(views - 1);
        let drain = || -> Vec<String> {
            let mut out = Vec::new();
            let Some(queue) = &queue else {
                return out;
            };
            // SAFETY: each message is read into a buffer of the size the queue reports.
            unsafe {
                for i in 0..queue.GetNumStoredMessages() {
                    let mut size = 0;
                    if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                        continue;
                    }
                    let mut buffer = vec![0u64; size.div_ceil(8)];
                    let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if queue.GetMessage(i, Some(m), &mut size).is_ok() {
                        let m = &*m;
                        let text = String::from_utf8_lossy(std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength));
                        out.push(format!("[{} sev{}] {}", m.ID.0, m.Severity.0, text.trim_end_matches('\0')));
                    }
                }
                queue.ClearStoredMessages();
            }
            out
        };
        let g = GraphicsState {
            targets: D3D12_RT_FORMAT_ARRAY {
                RTFormats: [
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                ],
                NumRenderTargets: 1,
            },
            depth_format: DXGI_FORMAT_D32_FLOAT,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ..GraphicsState::default()
        };
        let look = SplitLook::new(&g, u32::MAX, "replay");
        let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
        let mut rows = vec!["case,pso,result,messages".to_owned()];
        let mut cases: Vec<_> = std::fs::read_dir(&dir)
            .expect("the cases")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("case.json").is_file())
            .collect();
        cases.sort();
        let (mut split_ok, mut split_tried) = (0, 0);
        for case in &cases {
            let name = case.file_name().unwrap().to_string_lossy().into_owned();
            let read = |f: &str| std::fs::read(case.join(f)).ok();
            let host = |stage: &str| {
                let dxil = read(&format!("{stage}.dxil"))?;
                let text = std::fs::read_to_string(case.join(format!("{stage}.host.txt"))).ok()?;
                Some(printed_host(&text, dxil))
            };
            let json = String::from_utf8(read("case.json").expect("case.json")).expect("case.json is text");
            let field = |key: &str| {
                let at = json.find(&format!("\"{key}\":"))? + key.len() + 3;
                let rest = &json[at..];
                Some(rest[..rest.find([',', '}'])?].trim().to_owned())
            };
            let mut row = |pso: &str, result: String, messages: Vec<String>| {
                let messages = messages.join(" | ").replace('"', "'");
                println!("{name} {pso}: {result} {messages}");
                rows.push(format!("{name},{pso},\"{result}\",\"{messages}\""));
            };
            let (Some(ms), Some(ps)) = (host("ms"), host("ps")) else {
                row("case", "no ms or ps".to_owned(), Vec::new());
                continue;
            };
            // The split as the host makes it, from the title's mesh program
            // when the case has it; else the case's own.
            let runtime = read("ms.container").map(|c| crate::pipeline::split_record(&c, None));
            if let Some(record) = &runtime {
                let same = match record {
                    crate::meshsplit::SplitRecord::Split(code) => {
                        format!("vs same as vs.dxil: {}; cs same as cs.dxil: {}", read("vs.dxil").as_ref() == Some(&code.vs), read("cs.dxil").as_ref() == Some(&code.cs))
                    }
                    crate::meshsplit::SplitRecord::Refused(why) => format!("refused: {why}"),
                };
                row("runtime_split", same, Vec::new());
            }
            let split = match runtime {
                Some(crate::meshsplit::SplitRecord::Split(code)) => Some(code),
                Some(crate::meshsplit::SplitRecord::Refused(_)) => None,
                None => match (read("vs.dxil"), read("cs.dxil")) {
                (Some(vs), Some(cs)) => Some(crate::meshsplit::SplitCode {
                    vs,
                    cs,
                    lanes: field("lanes").and_then(|v| v.parse().ok()).unwrap_or(0),
                    max_prims: field("max_prims").and_then(|v| v.parse().ok()).unwrap_or(0),
                }),
                    _ => None,
                },
            };
            let over = larp_shader::emit::mesh_outputs_over_limit(&ms.dxil);
            let mut pixels = vec![("", ps)];
            if field("ps_quad").as_deref() == Some("true")
                && let Some(quad) = host("ps_quad")
            {
                pixels.push(("_quad", quad));
            }
            for (suffix, ps) in &pixels {
                let (mut params, mut samplers) = (Vec::new(), Vec::new());
                root_keys_for_stage(&ms, D3D12_SHADER_VISIBILITY_MESH, &mut params, &mut samplers);
                let first = (params.len(), samplers.len());
                root_keys_for_stage(ps, D3D12_SHADER_VISIBILITY_PIXEL, &mut params, &mut samplers);
                drain();
                let key = RootSignatureKey { device: device.as_raw() as usize, compute: false, params: params.clone(), samplers: samplers.clone() };
                let control = cached_root_signature(&device, key).and_then(|root| {
                    mesh_pipeline(&device, &root.root, code(&ms.dxil), code(&ps.dxil), &g, u32::MAX, false, false, &format!("replay {name} control{suffix}"))
                });
                row(&format!("control{suffix}"), match &control {
                    Ok(_) => "ok".to_owned(),
                    Err(e) => format!("{:#010x} {}", e.code().0, e.message()),
                }, drain());
                let Some(split) = &split else {
                    row(&format!("split{suffix}"), "no vs/cs in the case".to_owned(), Vec::new());
                    continue;
                };
                let compatible = larp_shader::emit::split_pixel_compatible(&ms.dxil, &ps.dxil);
                row(&format!("checks{suffix}"), format!("over_limit={over} pixel_compatible={compatible:?}"), Vec::new());
                for (pso, pixel) in [(format!("split{suffix}"), Some(ps.dxil.as_slice())), (format!("split_vs_only{suffix}"), None)] {
                    let made = split_pipelines(&device, &params, &samplers, first, &look, split, pixel);
                    if pixel.is_some() {
                        split_tried += 1;
                        split_ok += usize::from(made.is_ok());
                    }
                    if let (Ok(made), true) = (&made, pixel.is_some()) {
                        let signature = crate::meshsplit::ei_index_signature(&device, &made.croot.root, made.out_param);
                        row(&format!("ei_index_signature{suffix}"), if signature.is_some() { "ok".to_owned() } else { "refused".to_owned() }, drain());
                    }
                    row(&pso, match &made {
                        Ok(_) => "ok".to_owned(),
                        Err((what, Some(e))) => format!("{what}: {:#010x} {}", e.code().0, e.message()),
                        Err((what, None)) => format!("{what}: refused"),
                    }, drain());
                }
            }
        }
        rows.push(format!("summary,split,\"{split_ok} of {split_tried} ok\",\"\""));
        let csv = rows.join("\n") + "\n";
        let beside_exe = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("replay.csv")));
        let written = [Some(csv_path), beside_exe, Some(std::env::temp_dir().join("replay.csv"))]
            .into_iter()
            .flatten()
            .find(|path| match std::fs::write(path, &csv) {
                Ok(()) => true,
                Err(e) => {
                    println!("the csv not written at {}: {e}", path.display());
                    false
                }
            });
        println!("split pipelines made: {split_ok} of {split_tried}; csv: {}", written.map_or_else(|| "nowhere".to_owned(), |p| p.display().to_string()));
    }

    /// The prep program of the title's indirect mesh executions
    /// (`crate::meshsplit::EI_PREP`) run on the card, on a device with the
    /// debug layer, for every execution of a dump (`LARP_REPLAY_EI_DUMP`, the
    /// `ei-dump.csv` of `LARP_MESH_EI_DUMP`), against its computation on the
    /// CPU (`crate::meshsplit::ei_plan`): the counts, and every record of
    /// the index program's and the draw's, word for word.
    #[test]
    #[ignore = "needs a D3D12 GPU and LARP_REPLAY_EI_DUMP (windy)"]
    fn split_ei_replay() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        let path = std::env::var("LARP_REPLAY_EI_DUMP").expect("LARP_REPLAY_EI_DUMP");
        let text = std::fs::read_to_string(&path).expect("the dump");
        // SAFETY: plain debug layer and device creation on the default adapter.
        let (device, queue) = unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(debug) = &debug
            {
                debug.EnableDebugLayer();
            } else {
                println!("no debug layer");
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("D3D12CreateDevice");
            let device = device.unwrap();
            let queue: Option<ID3D12InfoQueue> = device.cast().ok();
            (device, queue)
        };
        let messages = || -> Vec<String> {
            let Some(queue) = &queue else { return Vec::new() };
            let mut out = Vec::new();
            // SAFETY: each message read into a buffer of its reported size.
            unsafe {
                for i in 0..queue.GetNumStoredMessages() {
                    let mut size = 0;
                    if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                        continue;
                    }
                    let mut buffer = vec![0u64; size.div_ceil(8)];
                    let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if queue.GetMessage(i, Some(m), &mut size).is_ok() && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_WARNING.0 {
                        let m = &*m;
                        out.push(String::from_utf8_lossy(std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength)).trim_end_matches('\0').to_owned());
                    }
                }
                queue.ClearStoredMessages();
            }
            out
        };
        let prep = crate::meshsplit::ei_prep_for(&device).expect("the prep program");
        println!("prep program made; messages: {:?}", messages());
        let draw_args = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, ..Default::default() };
        let mut draw_signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: one argument, no root arguments.
        unsafe {
            device.CreateCommandSignature(
                &D3D12_COMMAND_SIGNATURE_DESC { ByteStride: crate::meshsplit::EI_DRAW_STRIDE, NumArgumentDescs: 1, pArgumentDescs: &draw_args, NodeMask: 0 },
                None::<&ID3D12RootSignature>,
                &mut draw_signature,
            )
        }
        .expect("the draw signature");
        let shared = |size: u64| -> (ID3D12Resource, *mut u8) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.next_multiple_of(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut b: Option<ID3D12Resource> = None;
            let mut at = std::ptr::null_mut();
            // SAFETY: creation and mapping of a CPU-visible buffer.
            unsafe {
                device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b).expect("buffer");
                let b = b.unwrap();
                b.Map(0, None, Some(&mut at)).expect("map");
                std::ptr::write_bytes(at.cast::<u8>(), 0xcd, size.next_multiple_of(256) as usize);
                (b, at.cast())
            }
        };
        let (mut calls, mut equal, mut split_calls) = (0, 0, 0);
        for line in text.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            if f.len() < 10 {
                continue;
            }
            let (stride, max): (u32, u32) = (f[4].parse().unwrap(), f[5].parse().unwrap());
            let count: Option<u32> = (f[6] == "1").then(|| f[7].parse().unwrap_or(0));
            let max_prims: u32 = f[8].parse().unwrap_or(0);
            if max_prims == 0 || stride < 12 || max == 0 {
                println!("{}: no split made at the dump ({} {}): skipped", f[0], f[2], f[3]);
                continue;
            }
            let records: Vec<u8> = (0..f[9].len() / 2).map(|i| u8::from_str_radix(&f[9][2 * i..2 * i + 2], 16).unwrap()).collect();
            let place = (u64::from(crate::meshsplit::ei_groups()) * u64::from(max_prims) * 12).next_multiple_of(256);
            let base: u64 = 0x0000_0001_ffff_ff00;
            let out_bytes = crate::meshsplit::EI_HEAD + u64::from(max) * u64::from(crate::meshsplit::EI_DISPATCH_STRIDE + crate::meshsplit::EI_DRAW_STRIDE);
            let (rec, rec_at) = shared(records.len() as u64);
            let (cnt, cnt_at) = shared(4);
            let (out, out_at) = shared(out_bytes);
            // SAFETY: within the mapped buffers.
            unsafe {
                std::ptr::copy_nonoverlapping(records.as_ptr(), rec_at, records.len());
                std::ptr::copy_nonoverlapping(count.unwrap_or(0).to_le_bytes().as_ptr(), cnt_at, 4);
            }
            // SAFETY: plain creation of a direct queue, allocator, list and fence; an open list of live objects.
            unsafe {
                let q: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
                let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                list.SetComputeRootSignature(&prep.root);
                list.SetPipelineState(&prep.pso);
                let consts = [stride, max, u32::from(count.is_some()), max_prims, place as u32, base as u32, (base >> 32) as u32, 0];
                list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, rec.GetGPUVirtualAddress());
                list.SetComputeRootShaderResourceView(2, cnt.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(3, out.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(4, prep.stats.GetGPUVirtualAddress());
                list.Dispatch(1, 1, 1);
                list.Close().unwrap();
                q.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                q.Signal(&fence, 1).unwrap();
                let event = CreateEventW(None, false, false, None).unwrap();
                fence.SetEventOnCompletion(1, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }
            let plan = crate::meshsplit::ei_plan(&records, stride, max, count, max_prims, place);
            // SAFETY: the mapped output, the card done with it.
            let got = unsafe { std::slice::from_raw_parts(out_at.cast_const(), out_bytes as usize).to_vec() };
            let word = |at: usize| u32::from_le_bytes([got[at], got[at + 1], got[at + 2], got[at + 3]]);
            let mut same = (word(0), word(4)) == (plan.split, plan.mesh);
            for i in 0..plan.split as usize {
                let d = 16 + i * 20;
                let r = 16 + max as usize * 20 + i * 20;
                let (at, groups) = plan.dispatches[i];
                let (n, first) = plan.draws[i];
                let va = base + at;
                same &= [word(d), word(d + 4), word(d + 8), word(d + 12), word(d + 16)] == [va as u32, (va >> 32) as u32, groups, 1, 1];
                same &= [word(r), word(r + 4), word(r + 8), word(r + 12), word(r + 16)] == [n, 1, first, 0, 0];
            }
            let groups: u64 = plan.dispatches.iter().map(|d| u64::from(d.1)).sum();
            calls += 1;
            equal += usize::from(same);
            split_calls += usize::from(plan.split > 0);
            println!(
                "{} {} stride {stride} max {max} count {count:?}: plan split {} mesh {} groups {groups}; card {} {}: {}; messages {:?}",
                f[0],
                f[2],
                plan.split,
                plan.mesh,
                word(0),
                word(4),
                if same { "EQUAL" } else { "DIFFERENT" },
                messages()
            );
        }
        println!("prep on the card equal to ei_plan: {equal} of {calls} executions ({split_calls} drawn split); run counts {:?}", prep.counts());
        assert_eq!(equal, calls);
    }
}
