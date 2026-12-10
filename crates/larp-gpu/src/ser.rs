//! SM 6.9 Shader Execution Reordering for compute replacements that trace
//! rays (`LARP_SER_RAYGEN=1`, opt-in).
//!
//! `dx::MaybeReorderThread` exists only in ray generation shaders, so a
//! compute replacement cannot reorder. A program listed in [`PROGRAMS`] whose
//! replacements' folder has `ser\<hash>.raygen.dxil` (`ser\heap-2097152\`
//! with the wide view heap; built from `shaders\ser\<hash>.raygen.hlsl` by
//! `tools\ser\build.sh`) runs that library instead: its compute dispatch of
//! `x * y * z` groups of 32 threads becomes `DispatchRays(32 * x, y, z)` of
//! the export `main_rg`, under the compute pipeline's root signature as the
//! global root signature, with the root arguments the compute bind set. The
//! compute pipeline is set again after it, so the bound state stays what
//! `crate::draw` recorded.
//!
//! A compute dispatch of more groups than the host takes in one dimension
//! (65,535, run in parts with a group base: `crate::draw`) is one
//! `DispatchRays`: it takes up to 2^30 rays, and the ray generation build
//! derives the group from the ray's index with the base left at 0.
//!
//! Nothing changes without the switch, without a compute replacement of the
//! program in use or the file beside it, on a device below shader model
//! 6.9, for a dispatch larger than `DispatchRays` takes, or when the state
//! object cannot be made: the compute dispatch runs as before, and each
//! reason is logged as a warning, once, with what it was for.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{Interface, w};

use crate::host::HostList;
use crate::pipeline::host::HostPipeline;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// The programs with a ray generation build, each a compute program of
/// 32x1x1 groups (the raygen derives a group and its thread from the ray's
/// index on that size).
const PROGRAMS: [&str; 1] = ["6d7fe7745ab9c6d8"];

/// `D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT`.
const TABLE_ALIGN: u64 = 64;

/// `D3D_SHADER_MODEL_6_9`.
const SHADER_MODEL_6_9: i32 = 0x69;

/// `DispatchRays`' limit on width x height x depth.
const MAX_RAYS: u64 = 1 << 30;

/// Threads per group of the [`PROGRAMS`].
const GROUP: u32 = 32;

/// A ray generation build ready to launch.
pub(crate) struct Rays {
    state: ID3D12StateObject,
    /// The shader table: the one ray generation record. Kept alive with it.
    _table: ID3D12Resource,
    record: u64,
}

/// `LARP_SER_RAYGEN=1`.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_SER_RAYGEN");
        tracing::info!(on, "SER: ray generation builds of compute replacements (LARP_SER_RAYGEN, opt-in)");
        on
    })
}

/// Whether the host device runs shader model 6.9 (checked once).
fn device_runs_6_9(device: &ID3D12Device) -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL(SHADER_MODEL_6_9),
        };
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
        };
        let ok = asked.is_ok() && model.HighestShaderModel.0 >= SHADER_MODEL_6_9;
        tracing::info!(
            ok,
            highest = format_args!("{:#x}", model.HighestShaderModel.0),
            "SER: the host device's shader model for ray generation builds (6.9 needed)"
        );
        ok
    })
}

/// Made builds by (root signature, file): `None` where making one failed,
/// so it is tried once. The root signature is held so its address is not
/// reused while it keys an entry.
type Made = HashMap<(usize, std::path::PathBuf), (ID3D12RootSignature, Option<Arc<Rays>>)>;
static MADE: Mutex<Option<Made>> = Mutex::new(None);

/// Why a dispatch of a listed program runs as compute before its build is
/// looked for (each logged once: [`fell_back`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// No group, or more rays than `DispatchRays` takes.
    Size,
    /// No compute replacement of the program in use: the ray generation
    /// build is the replacement's and is looked for beside it.
    NoReplacement,
}

/// The `DispatchRays` grid of a compute dispatch of `[x, y, z]` groups of
/// [`GROUP`] threads, whatever the host's limit on groups (no parts).
pub(crate) fn grid([x, y, z]: [u32; 3]) -> Result<[u32; 3], Fallback> {
    let width = u64::from(x) * u64::from(GROUP);
    let rays = width * u64::from(y) * u64::from(z);
    if rays == 0 || rays > MAX_RAYS || width > u64::from(u32::MAX) {
        return Err(Fallback::Size);
    }
    Ok([width as u32, y, z])
}

/// Says, once per reason, why a dispatch of `hash` runs as compute.
fn fell_back(why: Fallback, hash: &str, groups: [u32; 3]) {
    static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
    let [x, y, z] = groups;
    SAID[why as usize].call_once(|| {
        let what = match why {
            Fallback::Size => "a dispatch DispatchRays cannot take (no rays, or over 2^30)",
            Fallback::NoReplacement => {
                "no compute replacement of the program is in use (its ray generation build is looked for in \
                 ser\\ beside it)"
            }
        };
        tracing::warn!(hash, groups = format_args!("{x}x{y}x{z}"), "SER: the program runs as compute: {what} (said once)");
    });
}

/// The ray generation build to run in place of `p`'s compute dispatch of
/// `groups`, if there is one to run (see the module's comment).
pub(crate) fn rays(p: &HostPipeline, groups: [u32; 3]) -> Option<Arc<Rays>> {
    if !on() {
        return None;
    }
    let hash = match p.stages.as_slice() {
        [stage] => stage.shader.hash.as_str(),
        _ => return None,
    };
    if !PROGRAMS.contains(&hash) {
        return None;
    }
    if let Err(why) = grid(groups) {
        fell_back(why, hash, groups);
        return None;
    }
    let Some(path) = crate::shader_replace::raygen_path(hash) else {
        fell_back(Fallback::NoReplacement, hash, groups);
        return None;
    };
    let key = (p.root.as_raw() as usize, path);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if let Some((_, rays)) = made.get(&key) {
        return rays.clone();
    }
    let built = make(&p.root, &key.1, hash).map(Arc::new);
    made.insert(key, (p.root.clone(), built.clone()));
    built
}

/// The state object and shader table of the library at `path` under `root`.
fn make(root: &ID3D12RootSignature, path: &std::path::Path, hash: &str) -> Option<Rays> {
    let Some(host) = crate::host::host() else {
        tracing::warn!(hash, "SER: the program runs as compute: no host device");
        return None;
    };
    if !device_runs_6_9(&host.device) {
        tracing::warn!(hash, "SER: the program runs as compute: the host device runs no shader model 6.9");
        return None;
    }
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) => {
            tracing::warn!(hash, path = %path.display(), error = %e, "SER: the program runs as compute: no ray generation build");
            return None;
        }
    };
    let device5: ID3D12Device5 = match host.device.cast() {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!(error = %e, "SER: no ID3D12Device5; the program runs as compute");
            return None;
        }
    };
    let library = D3D12_DXIL_LIBRARY_DESC {
        DXILLibrary: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
        NumExports: 0,
        pExports: std::ptr::null_mut(),
    };
    let global = D3D12_GLOBAL_ROOT_SIGNATURE {
        // SAFETY: borrowed for the call; `root` outlives it and no reference is taken or dropped.
        pGlobalRootSignature: unsafe { std::mem::transmute_copy(root) },
    };
    let shader = D3D12_RAYTRACING_SHADER_CONFIG { MaxPayloadSizeInBytes: 4, MaxAttributeSizeInBytes: 8 };
    let pipeline = D3D12_RAYTRACING_PIPELINE_CONFIG { MaxTraceRecursionDepth: 1 };
    let subobjects = [
        D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, pDesc: (&raw const library).cast() },
        D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
            pDesc: (&raw const global).cast(),
        },
        D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG,
            pDesc: (&raw const shader).cast(),
        },
        D3D12_STATE_SUBOBJECT {
            Type: D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG,
            pDesc: (&raw const pipeline).cast(),
        },
    ];
    let desc = D3D12_STATE_OBJECT_DESC {
        Type: D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
        NumSubobjects: subobjects.len() as u32,
        pSubobjects: subobjects.as_ptr(),
    };
    // SAFETY: every pointer in `desc` is to a local that lives through the call.
    let state: ID3D12StateObject = match unsafe { device5.CreateStateObject(&desc) } {
        Ok(state) => state,
        Err(e) => {
            tracing::warn!(hash, path = %path.display(), error = %e, "SER: the ray generation state object was refused; the program runs as compute");
            return None;
        }
    };
    let properties: ID3D12StateObjectProperties = match state.cast() {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(hash, error = %e, "SER: the program runs as compute: the state object has no properties");
            return None;
        }
    };
    // SAFETY: a live state object; the export is the library's.
    let id = unsafe { properties.GetShaderIdentifier(w!("main_rg")) };
    if id.is_null() {
        tracing::warn!(hash, "SER: the library has no export main_rg; the program runs as compute");
        return None;
    }
    let Some(table) = table(&host.device, id.cast()) else {
        tracing::warn!(hash, "SER: the program runs as compute: its shader table could not be made");
        return None;
    };
    // SAFETY: a live buffer.
    let record = unsafe { table.GetGPUVirtualAddress() };
    tracing::info!(
        hash,
        path = %path.display(),
        bytes = bytes.len(),
        "SER: the program runs as its ray generation build (DispatchRays, 32 rays a group)"
    );
    Some(Rays { state, _table: table, record })
}

/// An upload buffer holding the ray generation record: the shader
/// identifier at `id`.
fn table(device: &ID3D12Device, id: *const u8) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: TABLE_ALIGN,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of an upload buffer.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut buffer,
        )
    }
    .ok()?;
    let buffer = buffer?;
    let mut data = std::ptr::null_mut();
    // SAFETY: a live upload buffer of TABLE_ALIGN bytes, mapped whole; the
    // identifier is D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES bytes.
    unsafe {
        buffer.Map(0, None, Some(&mut data)).ok()?;
        std::ptr::copy_nonoverlapping(id, data.cast::<u8>(), D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES as usize);
        buffer.Unmap(0, None);
    }
    Some(buffer)
}

impl Rays {
    /// Launches it for a compute dispatch of `groups` on `list`, whose
    /// compute root signature and arguments are `p`'s, then sets `p`'s
    /// pipeline again.
    pub(crate) fn dispatch(&self, list: &HostList, p: &HostPipeline, [x, y, z]: [u32; 3]) {
        let Ok([width, height, depth]) = grid([x, y, z]) else {
            // SAFETY: an open list with everything set ([`rays`] took only a grid that fits).
            unsafe { list.list.Dispatch(x, y, z) };
            return;
        };
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            once!("SER: no ID3D12GraphicsCommandList4; the dispatch runs as compute");
            // SAFETY: an open list with everything set.
            unsafe { list.list.Dispatch(x, y, z) };
            return;
        };
        let desc = D3D12_DISPATCH_RAYS_DESC {
            RayGenerationShaderRecord: D3D12_GPU_VIRTUAL_ADDRESS_RANGE {
                StartAddress: self.record,
                SizeInBytes: u64::from(D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES),
            },
            Width: width,
            Height: height,
            Depth: depth,
            ..Default::default()
        };
        // SAFETY: an open list with the root signature and arguments set;
        // the state object and table are alive while `self` is (held by MADE).
        unsafe {
            list4.SetPipelineState1(&self.state);
            list4.DispatchRays(&desc);
            list.list.SetPipelineState(&p.pso);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_listed_programs_have_ray_generation_builds() {
        assert!(PROGRAMS.iter().all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())));
        assert_eq!(TABLE_ALIGN, u64::from(D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT));
        assert!(u64::from(D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES) <= TABLE_ALIGN);
    }

    /// A dispatch the host runs in parts (over 65,535 groups in x, with a
    /// group base) is one DispatchRays: the overnight run's `6d7fe774`
    /// stayed compute with no reason logged when it went in parts.
    #[test]
    fn a_dispatch_in_parts_is_one_dispatch_rays() {
        let part = crate::indirect::PART;
        assert_eq!(grid([part + 1, 1, 1]), Ok([(part + 1) * GROUP, 1, 1]));
        assert_eq!(grid([259_200, 1, 1]), Ok([259_200 * GROUP, 1, 1]));
        assert_eq!(grid([4, 3, 2]), Ok([4 * GROUP, 3, 2]));
    }

    #[test]
    fn dispatches_dispatch_rays_cannot_take_say_why() {
        assert_eq!(grid([0, 1, 1]), Err(Fallback::Size));
        assert_eq!(grid([1, 0, 1]), Err(Fallback::Size));
        let most = (MAX_RAYS / u64::from(GROUP)) as u32;
        assert_eq!(grid([most, 1, 1]), Ok([most * GROUP, 1, 1]));
        assert_eq!(grid([most + 1, 1, 1]), Err(Fallback::Size));
        assert_eq!(grid([most, 2, 1]), Err(Fallback::Size));
        assert_eq!(grid([u32::MAX, 1, 1]), Err(Fallback::Size));
    }
}
