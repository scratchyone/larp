#![allow(dead_code)] // the creation sites call these from the lead's hook pass (handoffs/vulkan/V2-hooks.md)
//! Title pipelines on the Vulkan host (lane P2/V2, feature `vulkan`, `handoffs/vulkan/`).
//!
//! The same descriptions larp hands D3D12 (a root signature's serialized bytes, and a pipeline
//! stream or a graphics/compute description) are written out as `(subobject type, bytes)` the
//! way `probe` writes them. Each stage's DXIL goes through dxil-spirv with larp's remap
//! (`larp_vkpipe::dxil`: root views as device addresses, constants and tables at P3's push
//! offsets), once per stage and root signature however many pipelines share it. The pipeline
//! is made by `larp_rhi::vk::pipe` in the form `LARP_VK_PIPELINE_FORM` names
//! (`larp_vkpipe::config`).
//!
//! Nothing here runs unless the Vulkan host has called [`install`]: the makers return `None`
//! and the D3D12 path goes on as before.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use larp_rhi::vk::VkDevice;
use larp_rhi::vk::pipe::{TitleDesc, TitleForm, TitleLibrary};
use larp_vkpipe::config::{self, Form};
use larp_vkpipe::d3d;
use larp_vkpipe::dxil::{DxilSpirv, Heaps, Plan};
use larp_vkpipe::root::Root;
use windows::Win32::Graphics::Direct3D12::*;

use crate::host_handle::HostPipeline;

struct World {
    device: Arc<VkDevice>,
    library: TitleLibrary,
    dxil: DxilSpirv,
    heaps: Heaps,
    form: TitleForm,
    /// SPIR-V by (stage key, root signature key, input layout key).
    spirv: Mutex<HashMap<(u64, u64, u64), Arc<Vec<u32>>>>,
}

static WORLD: OnceLock<World> = OnceLock::new();

thread_local! {
    static ROOT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The serialized root signature of the pipeline this thread makes next (set where
/// `probe::root` is, so the creation sites need no new argument).
pub(crate) fn root(blob: &[u8]) {
    if WORLD.get().is_some() {
        ROOT.with(|r| {
            let mut r = r.borrow_mut();
            r.clear();
            r.extend_from_slice(blob);
        });
    }
}

fn current_root() -> Vec<u8> {
    ROOT.with(|r| r.borrow().clone())
}

/// Called once by the Vulkan host when its device is made: where the DXIL path's descriptors
/// live (`heaps`, V1/P4's), and the device. Loads dxil-spirv and the pipeline cache.
pub fn install(device: Arc<VkDevice>, heaps: Heaps) -> Result<(), String> {
    let dxil = DxilSpirv::load(&config::dxil_spirv())?;
    let library = device.title_library(Some(&config::cache_dir())).map_err(|e| format!("{e:#}"))?;
    let form = match config::form() {
        Form::Monolithic => TitleForm::Monolithic,
        Form::FastLink => TitleForm::FastLink,
        Form::Optimised => TitleForm::OptimisedLink,
    };
    tracing::info!(?form, "vulkan title pipelines");
    WORLD
        .set(World { device, library, dxil, heaps, form, spirv: Mutex::new(HashMap::new()) })
        .map_err(|_| "the Vulkan pipeline world is installed already".to_string())
}

/// Writes the pipeline cache (at exit, or after a warm-up).
pub fn save_cache() {
    if let Some(w) = WORLD.get() {
        match w.library.save(&config::cache_dir()) {
            Ok(n) => tracing::info!(bytes = n, "vulkan pipeline cache saved"),
            Err(e) => tracing::warn!(%e, "vulkan pipeline cache not saved"),
        }
    }
}

fn raw<T>(v: &T) -> &[u8] {
    // SAFETY: a plain description struct, read as bytes.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(v).cast::<u8>(), size_of::<T>()) }
}

fn code(c: &D3D12_SHADER_BYTECODE) -> &[u8] {
    if c.pShaderBytecode.is_null() {
        return &[];
    }
    // SAFETY: a translation's code, alive for the creation.
    unsafe { std::slice::from_raw_parts(c.pShaderBytecode.cast::<u8>(), c.BytecodeLength) }
}

/// An input layout as `probe` writes it: count, then per element its name and six dwords.
fn layout(l: &D3D12_INPUT_LAYOUT_DESC) -> Vec<u8> {
    let mut out = Vec::new();
    let elements: &[D3D12_INPUT_ELEMENT_DESC] = if l.pInputElementDescs.is_null() {
        &[]
    } else {
        // SAFETY: the description's elements, alive for the creation.
        unsafe { std::slice::from_raw_parts(l.pInputElementDescs, l.NumElements as usize) }
    };
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    for e in elements {
        // SAFETY: element names are C strings alive for the creation.
        let name = unsafe { std::ffi::CStr::from_ptr(e.SemanticName.0.cast()) }.to_bytes();
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name);
        for f in [e.SemanticIndex, e.Format.0 as u32, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0 as u32, e.InstanceDataStepRate] {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

fn is_shader(t: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE) -> bool {
    matches!(
        t,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS
    )
}

/// A subobject type's data in a stream: its size and alignment.
fn sized(ty: i32) -> Option<(usize, usize)> {
    let t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(ty);
    Some(match t {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => (8, 8),
        _ if is_shader(t) => (size_of::<D3D12_SHADER_BYTECODE>(), 8),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => (size_of::<D3D12_BLEND_DESC>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER => (size_of::<D3D12_RASTERIZER_DESC>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => (size_of::<D3D12_DEPTH_STENCIL_DESC>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => (size_of::<D3D12_DEPTH_STENCIL_DESC1>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT => (size_of::<D3D12_INPUT_LAYOUT_DESC>(), 8),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => (size_of::<D3D12_RT_FORMAT_ARRAY>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => (size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT => (size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => (4, 4),
        _ => return None,
    })
}

/// A pipeline stream's subobjects, their pointers' data written out.
///
/// # Safety
/// `stream` is a whole stream of subobjects whose pointers are live.
unsafe fn stream_subobjects<S>(stream: &S) -> Option<Vec<(i32, Vec<u8>)>> {
    let bytes = raw(stream);
    let up = |at: usize, to: usize| at.div_ceil(to) * to;
    let mut subs = Vec::new();
    let mut at = 0;
    while at + 4 <= bytes.len() {
        let ty = i32::from_le_bytes(bytes[at..at + 4].try_into().ok()?);
        let (size, align) = sized(ty)?;
        let data = up(at + 4, align);
        let payload = bytes.get(data..data + size)?;
        let t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(ty);
        let out = if t == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE {
            Vec::new()
        } else if t == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT {
            // SAFETY: an input layout subobject's data.
            layout(unsafe { &*payload.as_ptr().cast::<D3D12_INPUT_LAYOUT_DESC>() })
        } else if is_shader(t) {
            // SAFETY: a bytecode subobject's data.
            code(unsafe { &*payload.as_ptr().cast::<D3D12_SHADER_BYTECODE>() }).to_vec()
        } else {
            payload.to_vec()
        };
        subs.push((ty, out));
        at = up(data + size, 8);
    }
    Some(subs)
}

fn graphics_subobjects(d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Vec<(i32, Vec<u8>)> {
    let mut targets = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: d.NumRenderTargets, ..Default::default() };
    targets.RTFormats = d.RTVFormats;
    let mut subs = vec![(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS.0, code(&d.VS).to_vec())];
    for (ty, c) in [
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &d.PS),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, &d.DS),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, &d.HS),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, &d.GS),
    ] {
        if !c.pShaderBytecode.is_null() {
            subs.push((ty.0, code(c).to_vec()));
        }
    }
    subs.extend([
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0, raw(&d.BlendState).to_vec()),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK.0, raw(&d.SampleMask).to_vec()),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER.0, raw(&d.RasterizerState).to_vec()),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0, raw(&d.DepthStencilState).to_vec()),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0, layout(&d.InputLayout)),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE.0, raw(&d.IBStripCutValue).to_vec()),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0, raw(&d.PrimitiveTopologyType).to_vec()),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS.0, raw(&targets).to_vec()),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0, raw(&d.DSVFormat).to_vec()),
        (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC.0, raw(&d.SampleDesc).to_vec()),
    ]);
    subs
}

fn failed(e: String) -> windows::core::Error {
    windows::core::Error::new(windows::Win32::Foundation::E_FAIL, e)
}

fn make(root: &[u8], subs: Vec<(i32, Vec<u8>)>, name: &str) -> windows::core::Result<HostPipeline> {
    let w = WORLD.get().ok_or_else(|| failed("no Vulkan pipeline world".into()))?;
    let parsed = Root::parse(root).ok_or_else(|| failed(format!("{name}: root signature not readable")))?;
    let root_key = d3d::key(&[root]);
    let il = subs.iter().find(|s| s.0 == d3d::INPUT_LAYOUT).map(|s| s.1.as_slice()).unwrap_or(&[]);
    let il_key = d3d::key(&[il]);
    let inputs = d3d::semantics(il);
    let plan = Plan { root: &parsed, inputs: &inputs, heaps: w.heaps, invariant_position: true };
    // Convert every stage first (memoised), so the creation below borrows stable words.
    let mut words: HashMap<u64, Arc<Vec<u32>>> = HashMap::new();
    for (kind, data) in &subs {
        if !d3d::is_shader(*kind) || data.is_empty() {
            continue;
        }
        let stage = d3d::shader_key(*kind, data);
        let memo = (stage, root_key, if *kind == d3d::VS { il_key } else { 0 });
        let hit = w.spirv.lock().unwrap().get(&memo).cloned();
        let spv = match hit {
            Some(s) => s,
            None => {
                let s = Arc::new(w.dxil.convert(data, &plan).map_err(|e| failed(format!("{name}: {e}")))?);
                w.spirv.lock().unwrap().insert(memo, s.clone());
                s
            }
        };
        words.insert(stage, spv);
    }
    let spirv = |k: u64| words.get(&k).map(|v| v.as_slice());
    let refs: Vec<(i32, &[u8])> = subs.iter().map(|(k, b)| (*k, b.as_slice())).collect();
    let desc = TitleDesc { subobjects: &refs, spirv: &spirv, static_samplers: &parsed.samplers, label: name };
    let pipeline = w.device.create_title_pipeline(&w.library, &desc, w.form).map_err(|e| failed(format!("{e:#}")))?;
    Ok(HostPipeline::Vk(Arc::new(pipeline)))
}

/// A stream pipeline (graphics with depth bounds, mesh) on Vulkan; `None` when the Vulkan
/// host has not installed its world.
///
/// # Safety
/// `stream` is a whole stream of subobjects whose pointers are live.
pub(crate) unsafe fn stream<S>(stream: &S, name: &str) -> Option<windows::core::Result<HostPipeline>> {
    WORLD.get()?;
    let root = current_root();
    // SAFETY: the caller's guarantee.
    let subs = unsafe { stream_subobjects(stream) };
    Some(subs.ok_or_else(|| failed(format!("{name}: a stream subobject this layer does not know"))).and_then(|s| make(&root, s, name)))
}

/// A graphics pipeline from its description on Vulkan; `None` without the Vulkan world.
pub(crate) fn graphics(desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str) -> Option<windows::core::Result<HostPipeline>> {
    WORLD.get()?;
    Some(make(&current_root(), graphics_subobjects(desc), name))
}

/// A compute pipeline on Vulkan; `None` without the Vulkan world.
pub(crate) fn compute(cs: &D3D12_SHADER_BYTECODE, name: &str) -> Option<windows::core::Result<HostPipeline>> {
    WORLD.get()?;
    Some(make(&current_root(), vec![(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0, code(cs).to_vec())], name))
}
