//! Title DXIL to SPIR-V with dxil-spirv (vkd3d-proton's converter), through its C API loaded at
//! run time (`dxil-spirv-c-shared`), remapped to larp's Vulkan binding model:
//!
//! - **Root views** become buffer device addresses in push data, at the offsets
//!   [`root::Root::push`] gives (P3's `PushLayout::packed`): dxil-spirv's root descriptors.
//! - **Root constants and tables** are dwords after the views: dxil-spirv's root constant words.
//!   A table's resources read the bindless heap at `push[table word] + offset in the table +
//!   register − range base`.
//! - **Directly indexed heaps** (SM 6.6, which larp's title shaders use) read the same heap
//!   bindings with the index the shader computes.
//! - **Static samplers** become an embedded immutable-sampler set, one binding per sampler.
//! - **Vertex inputs** get the location of the input-layout element with the same semantic, so
//!   `state` can give element `i` location `i`.
//!
//! The heap's sets and bindings are V1/V4's (`Heaps`), passed in, not assumed here.

use std::ffi::{CStr, c_char, c_void};

use crate::root::{Param, Root};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3dBinding {
    stage: u32,
    kind: u32,
    resource_index: u32,
    register_space: u32,
    register_index: u32,
    range_size: u32,
    alignment: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Bindless {
    heap_root_offset: u32,
    use_heap: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkBinding {
    set: u32,
    binding: u32,
    root_constant_index: u32,
    bindless: Bindless,
    descriptor_type: u32,
}

#[repr(C)]
struct UavD3dBinding {
    d3d: D3dBinding,
    has_counter: u8,
}

#[repr(C)]
struct SrvVkBinding {
    buffer: VkBinding,
    offset: VkBinding,
}

#[repr(C)]
struct UavVkBinding {
    buffer: VkBinding,
    counter: VkBinding,
    offset: VkBinding,
}

#[repr(C)]
union CbvVulkan {
    uniform: VkBinding,
    push_offset_in_words: u32,
}

#[repr(C)]
struct CbvVkBinding {
    vulkan: CbvVulkan,
    push_constant: u8,
}

#[repr(C)]
struct D3dVertexInput {
    semantic: *const c_char,
    semantic_index: u32,
    start_row: u32,
    rows: u32,
}

#[repr(C)]
struct Compiled {
    data: *const c_void,
    size: usize,
}

#[repr(C)]
struct OptionBool {
    ty: u32,
    enabled: u8,
}

const OPTION_PHYSICAL_STORAGE_BUFFER: u32 = 7;
const OPTION_INVARIANT_POSITION: u32 = 19;
const DESCRIPTOR_TYPE_IDENTITY: u32 = 0;
const DESCRIPTOR_TYPE_SSBO: u32 = 1;
const DESCRIPTOR_TYPE_BDA: u32 = 3;
const KIND_TYPED_BUFFER: u32 = 10;
const KIND_RAW_BUFFER: u32 = 11;
const KIND_STRUCTURED_BUFFER: u32 = 12;
const KIND_RTAS: u32 = 16;
/// D3D12_ROOT_PARAMETER_TYPE / D3D12_DESCRIPTOR_RANGE_TYPE of a class.
const CBV: u32 = 2;
const SRV: u32 = 3;
const UAV: u32 = 4;
const RANGE_SRV: u32 = 0;
const RANGE_UAV: u32 = 1;
const RANGE_CBV: u32 = 2;
const RANGE_SAMPLER: u32 = 3;

type Remap<D, V> = unsafe extern "C" fn(*mut c_void, *const D, *mut V) -> u8;

struct Api {
    _lib: libloading::Library,
    parse: unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> i32,
    blob_free: unsafe extern "C" fn(*mut c_void),
    create: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
    free: unsafe extern "C" fn(*mut c_void),
    srv: unsafe extern "C" fn(*mut c_void, Remap<D3dBinding, SrvVkBinding>, *mut c_void),
    sampler: unsafe extern "C" fn(*mut c_void, Remap<D3dBinding, VkBinding>, *mut c_void),
    uav: unsafe extern "C" fn(*mut c_void, Remap<UavD3dBinding, UavVkBinding>, *mut c_void),
    cbv: unsafe extern "C" fn(*mut c_void, Remap<D3dBinding, CbvVkBinding>, *mut c_void),
    vertex: unsafe extern "C" fn(*mut c_void, Remap<D3dVertexInput, u32>, *mut c_void),
    words: unsafe extern "C" fn(*mut c_void, u32),
    descriptors: unsafe extern "C" fn(*mut c_void, u32),
    option: unsafe extern "C" fn(*mut c_void, *const c_void) -> i32,
    run: unsafe extern "C" fn(*mut c_void) -> i32,
    compiled: unsafe extern "C" fn(*mut c_void, *mut Compiled) -> i32,
}

/// The loaded converter. One per process; [`DxilSpirv::convert`] may run on many threads.
pub struct DxilSpirv {
    api: Api,
}

/// Where the bindless heap's arrays live: (set, binding) per descriptor class. V1/V4 own these.
#[derive(Clone, Copy, Debug)]
pub struct Heaps {
    pub srv_image: (u32, u32),
    pub srv_buffer: (u32, u32),
    /// Acceleration structures (raytracing SRVs).
    pub rtas: (u32, u32),
    pub uav_image: (u32, u32),
    pub uav_buffer: (u32, u32),
    pub cbv: (u32, u32),
    pub sampler: (u32, u32),
    /// The set of the embedded immutable samplers; static sampler `i` is binding `i`.
    pub static_samplers: u32,
    /// dxil-spirv's offset buffer for heap SSBOs (each descriptor's element offset and size,
    /// vkd3d-proton's descriptor offsets); where the heap's buffer descriptors keep it.
    pub buffer_offsets: (u32, u32),
}

/// What one conversion needs besides the DXIL.
pub struct Plan<'a> {
    pub root: &'a Root,
    /// The input layout's elements as (semantic, index), in element order (vertex shaders).
    pub inputs: &'a [(String, u32)],
    pub heaps: Heaps,
    /// Position is `Invariant`, so a vertex shader in a fast-linked pipeline or a shader object
    /// computes bit-identical depth to the same shader in a monolithic one (the depth-exact rule).
    pub invariant_position: bool,
}

struct Ctx<'a> {
    plan: &'a Plan<'a>,
    /// Push byte offset where the root-constant words start (after the views).
    words_at: u32,
    offsets: Vec<u32>,
    /// The view index (dxil-spirv's root descriptor index) of each view parameter.
    view_index: Vec<Option<u32>>,
}

fn is_buffer(kind: u32) -> bool {
    matches!(kind, KIND_TYPED_BUFFER | KIND_RAW_BUFFER | KIND_STRUCTURED_BUFFER | KIND_RTAS)
}

fn global_heap(b: &D3dBinding) -> bool {
    b.register_index == u32::MAX && b.register_space == u32::MAX && b.range_size == u32::MAX
}

impl Ctx<'_> {
    /// The root view parameter of `class` at (space, register): its root descriptor index.
    fn view(&self, class: u32, b: &D3dBinding) -> Option<u32> {
        self.plan.root.params.iter().enumerate().find_map(|(i, p)| match p {
            Param::View { kind, register, space } if *kind == class && *register == b.register_index && *space == b.register_space => self.view_index[i],
            _ => None,
        })
    }

    /// The table holding (space, register) of `range_kind`: (push word of the table, descriptor
    /// offset of the binding from the table's start).
    fn table(&self, range_kind: u32, b: &D3dBinding) -> Option<(u32, u32)> {
        for (i, p) in self.plan.root.params.iter().enumerate() {
            let Param::Table { ranges } = p else { continue };
            let mut next = 0u32;
            for r in ranges {
                let start = if r.offset == u32::MAX { next } else { r.offset };
                next = start.saturating_add(r.count);
                let inside = b.register_space == r.space
                    && b.register_index >= r.base_register
                    && (r.count == u32::MAX || b.register_index < r.base_register + r.count);
                if r.kind == range_kind && inside {
                    return Some(((self.offsets[i] - self.words_at) / 4, start + (b.register_index - r.base_register)));
                }
            }
        }
        None
    }

    fn heap(&self, range_kind: u32, b: &D3dBinding, (set, binding): (u32, u32)) -> Option<VkBinding> {
        let mut v = VkBinding { set, binding, descriptor_type: DESCRIPTOR_TYPE_IDENTITY, ..Default::default() };
        v.bindless.use_heap = 1;
        if global_heap(b) {
            return Some(v);
        }
        let (word, offset) = self.table(range_kind, b)?;
        v.root_constant_index = word;
        v.bindless.heap_root_offset = offset;
        Some(v)
    }
}

unsafe extern "C" fn remap_srv(u: *mut c_void, b: *const D3dBinding, out: *mut SrvVkBinding) -> u8 {
    let (c, b) = unsafe { (&*(u as *const Ctx), &*b) };
    let buffer = if let Some(i) = c.view(SRV, b) {
        VkBinding { root_constant_index: i, descriptor_type: DESCRIPTOR_TYPE_BDA, ..Default::default() }
    } else {
        let h = c.plan.heaps;
        let target = if b.kind == KIND_RTAS {
            h.rtas
        } else if is_buffer(b.kind) {
            h.srv_buffer
        } else {
            h.srv_image
        };
        match c.heap(RANGE_SRV, b, target) {
            Some(mut v) => {
                if matches!(b.kind, KIND_RAW_BUFFER | KIND_STRUCTURED_BUFFER) {
                    v.descriptor_type = DESCRIPTOR_TYPE_SSBO;
                }
                v
            }
            None => return 0,
        }
    };
    let (set, binding) = c.plan.heaps.buffer_offsets;
    unsafe { out.write(SrvVkBinding { buffer, offset: VkBinding { set, binding, ..Default::default() } }) };
    1
}

unsafe extern "C" fn remap_uav(u: *mut c_void, b: *const UavD3dBinding, out: *mut UavVkBinding) -> u8 {
    let (c, b) = unsafe { (&*(u as *const Ctx), &(*b).d3d) };
    let buffer = if let Some(i) = c.view(UAV, b) {
        VkBinding { root_constant_index: i, descriptor_type: DESCRIPTOR_TYPE_BDA, ..Default::default() }
    } else {
        let h = c.plan.heaps;
        let target = if is_buffer(b.kind) { h.uav_buffer } else { h.uav_image };
        match c.heap(RANGE_UAV, b, target) {
            Some(mut v) => {
                if matches!(b.kind, KIND_RAW_BUFFER | KIND_STRUCTURED_BUFFER) {
                    v.descriptor_type = DESCRIPTOR_TYPE_SSBO;
                }
                v
            }
            None => return 0,
        }
    };
    let (set, binding) = c.plan.heaps.buffer_offsets;
    unsafe { out.write(UavVkBinding { buffer, counter: VkBinding::default(), offset: VkBinding { set, binding, ..Default::default() } }) };
    1
}

unsafe extern "C" fn remap_cbv(u: *mut c_void, b: *const D3dBinding, out: *mut CbvVkBinding) -> u8 {
    let (c, b) = unsafe { (&*(u as *const Ctx), &*b) };
    for (i, p) in c.plan.root.params.iter().enumerate() {
        if let Param::Constants { register, space, .. } = p
            && *register == b.register_index
            && *space == b.register_space
        {
            let words = (c.offsets[i] - c.words_at) / 4;
            unsafe { out.write(CbvVkBinding { vulkan: CbvVulkan { push_offset_in_words: words }, push_constant: 1 }) };
            return 1;
        }
    }
    let uniform = if let Some(i) = c.view(CBV, b) {
        VkBinding { root_constant_index: i, descriptor_type: DESCRIPTOR_TYPE_BDA, ..Default::default() }
    } else {
        match c.heap(RANGE_CBV, b, c.plan.heaps.cbv) {
            Some(v) => v,
            None => return 0,
        }
    };
    unsafe { out.write(CbvVkBinding { vulkan: CbvVulkan { uniform }, push_constant: 0 }) };
    1
}

unsafe extern "C" fn remap_sampler(u: *mut c_void, b: *const D3dBinding, out: *mut VkBinding) -> u8 {
    let (c, b) = unsafe { (&*(u as *const Ctx), &*b) };
    if let Some(n) = c.plan.root.samplers.iter().position(|s| s.register == b.register_index && s.space == b.register_space) {
        unsafe { out.write(VkBinding { set: c.plan.heaps.static_samplers, binding: n as u32, ..Default::default() }) };
        return 1;
    }
    match c.heap(RANGE_SAMPLER, b, c.plan.heaps.sampler) {
        Some(v) => {
            unsafe { out.write(v) };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn remap_vertex(u: *mut c_void, d: *const D3dVertexInput, out: *mut u32) -> u8 {
    let (c, d) = unsafe { (&*(u as *const Ctx), &*d) };
    let semantic = unsafe { CStr::from_ptr(d.semantic) }.to_string_lossy();
    let at = c.plan.inputs.iter().position(|(s, i)| s.eq_ignore_ascii_case(&semantic) && *i == d.semantic_index);
    // An input the layout lacks reads location past every element (D3D12 reads zeros there).
    unsafe { out.write(at.unwrap_or(c.plan.inputs.len() + d.start_row as usize) as u32) };
    1
}

impl DxilSpirv {
    /// Loads `dxil-spirv-c-shared` from `path`.
    pub fn load(path: &std::path::Path) -> Result<DxilSpirv, String> {
        // SAFETY: dxil-spirv's C library has no load-time side effects beyond its own statics.
        let lib = unsafe { libloading::Library::new(path) }.map_err(|e| format!("{}: {e}", path.display()))?;
        macro_rules! f {
            ($n:literal) => {
                // SAFETY: the symbol's type is the one dxil_spirv_c.h (API 2.x) declares.
                *unsafe { lib.get(concat!($n, "\0").as_bytes()) }.map_err(|e| format!("{}: {e}", $n))?
            };
        }
        let api = Api {
            parse: f!("dxil_spv_parse_dxil_blob"),
            blob_free: f!("dxil_spv_parsed_blob_free"),
            create: f!("dxil_spv_create_converter"),
            free: f!("dxil_spv_converter_free"),
            srv: f!("dxil_spv_converter_set_srv_remapper"),
            sampler: f!("dxil_spv_converter_set_sampler_remapper"),
            uav: f!("dxil_spv_converter_set_uav_remapper"),
            cbv: f!("dxil_spv_converter_set_cbv_remapper"),
            vertex: f!("dxil_spv_converter_set_vertex_input_remapper"),
            words: f!("dxil_spv_converter_set_root_constant_word_count"),
            descriptors: f!("dxil_spv_converter_set_root_descriptor_count"),
            option: f!("dxil_spv_converter_add_option"),
            run: f!("dxil_spv_converter_run"),
            compiled: f!("dxil_spv_converter_get_compiled_spirv"),
            _lib: lib,
        };
        Ok(DxilSpirv { api })
    }

    /// Converts one DXIL shader (a DXBC container) under `plan`.
    pub fn convert(&self, dxil: &[u8], plan: &Plan<'_>) -> Result<Vec<u32>, String> {
        let push = plan.root.push(0, u32::MAX).map_err(|e| format!("{e:?}"))?;
        let words_at = 8 * push.views.len() as u32;
        let mut view_index = vec![None; plan.root.params.len()];
        for (n, &i) in push.views.iter().enumerate() {
            view_index[i as usize] = Some(n as u32);
        }
        let ctx = Ctx { plan, words_at, offsets: push.offsets, view_index };
        let a = &self.api;
        let u = (&ctx as *const Ctx).cast_mut().cast::<c_void>();
        // SAFETY: the calls follow dxil_spirv_c.h; `ctx` outlives the converter, which only
        // calls the remappers inside `run`; every object made here is freed here.
        unsafe {
            let mut blob = std::ptr::null_mut();
            if (a.parse)(dxil.as_ptr().cast(), dxil.len(), &mut blob) != 0 {
                return Err("dxil-spirv could not parse the DXIL".into());
            }
            let mut conv = std::ptr::null_mut();
            if (a.create)(blob, &mut conv) != 0 {
                (a.blob_free)(blob);
                return Err("dxil-spirv could not make a converter".into());
            }
            (a.descriptors)(conv, push.views.len() as u32);
            (a.words)(conv, (push.end.max(words_at) - words_at) / 4);
            (a.srv)(conv, remap_srv, u);
            (a.uav)(conv, remap_uav, u);
            (a.cbv)(conv, remap_cbv, u);
            (a.sampler)(conv, remap_sampler, u);
            (a.vertex)(conv, remap_vertex, u);
            let psb = OptionBool { ty: OPTION_PHYSICAL_STORAGE_BUFFER, enabled: 1 };
            (a.option)(conv, (&psb as *const OptionBool).cast());
            if plan.invariant_position {
                let inv = OptionBool { ty: OPTION_INVARIANT_POSITION, enabled: 1 };
                (a.option)(conv, (&inv as *const OptionBool).cast());
            }
            let r = (a.run)(conv);
            let out = if r != 0 {
                Err(format!("dxil-spirv failed ({r})"))
            } else {
                let mut c = Compiled { data: std::ptr::null(), size: 0 };
                if (a.compiled)(conv, &mut c) != 0 || c.data.is_null() {
                    Err("dxil-spirv gave no SPIR-V".into())
                } else {
                    let bytes = std::slice::from_raw_parts(c.data.cast::<u8>(), c.size);
                    Ok(bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
                }
            };
            (a.free)(conv);
            (a.blob_free)(blob);
            out
        }
    }
}
