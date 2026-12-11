//! The pipeline probe (`LARP_PSO_PROBE_DIR`): a pack of host pipelines made
//! from their cached blobs, for `tools/pso-probe`, which makes them again
//! outside the game with and without the blob (does the driver honour it?).
//!
//! Per kind (compute, graphics, mesh, graphics with depth bounds), the
//! first `LARP_PSO_PROBE_MAX` (150) pipelines created with a blob are
//! written to `probe.bin` in that folder: the root signature, every
//! subobject of the description (the shaders' code in place of their
//! pointers, an input layout's elements with their names), and the blob.
//! Nothing is read back by the game; off unless the variable is set.

use std::cell::RefCell;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

const MAGIC: &[u8; 8] = b"LPPROBE1";

pub(super) const COMPUTE: u8 = 0;
pub(super) const GRAPHICS: u8 = 1;
pub(super) const MESH: u8 = 2;
pub(super) const GRAPHICS_BOUNDS: u8 = 3;

struct Probe {
    file: PathBuf,
    most: u32,
}

fn probe() -> Option<&'static Probe> {
    static PROBE: OnceLock<Option<Probe>> = OnceLock::new();
    PROBE
        .get_or_init(|| {
            let dir = PathBuf::from(std::env::var_os("LARP_PSO_PROBE_DIR").filter(|v| !v.is_empty())?);
            std::fs::create_dir_all(&dir).ok()?;
            let file = dir.join("probe.bin");
            std::fs::write(&file, MAGIC).ok()?;
            let most = std::env::var("LARP_PSO_PROBE_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(150);
            tracing::info!(file = %file.display(), most, "pipeline probe: writing pipelines made from their blobs");
            Some(Probe { file, most })
        })
        .as_ref()
}

pub(super) fn on() -> bool {
    probe().is_some()
}

static TAKEN: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
static WRITING: Mutex<()> = Mutex::new(());

thread_local! {
    static ROOT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// The serialized root signature of the pipeline this thread makes next.
pub(super) fn root(blob: &[u8]) {
    if on() {
        ROOT.with_borrow_mut(|r| {
            r.clear();
            r.extend_from_slice(blob);
        });
    }
}

struct Body(Vec<u8>);

impl Body {
    fn new(kind: u8, name: &str, cached: &[u8]) -> Body {
        let mut b = vec![kind];
        let name = &name.as_bytes()[..name.len().min(u16::MAX as usize)];
        b.extend_from_slice(&(name.len() as u16).to_le_bytes());
        b.extend_from_slice(name);
        let mut body = Body(b);
        ROOT.with_borrow(|r| body.bytes(r));
        body.bytes(cached);
        body
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.0
            .extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        self.0.extend_from_slice(bytes);
    }
}

/// A plain value's bytes.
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
        for f in [
            e.SemanticIndex,
            e.Format.0 as u32,
            e.InputSlot,
            e.AlignedByteOffset,
            e.InputSlotClass.0 as u32,
            e.InstanceDataStepRate,
        ] {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

/// Writes one record unless its kind has its share or there is no blob.
fn take(
    kind: u8,
    name: &str,
    cached: Option<&[u8]>,
    subs: impl FnOnce() -> Option<Vec<(i32, Vec<u8>)>>,
) {
    let (Some(p), Some(cached)) = (probe(), cached) else {
        return;
    };
    if TAKEN[kind as usize].fetch_add(1, Relaxed) >= p.most {
        return;
    }
    let Some(subs) = subs() else { return };
    let mut body = Body::new(kind, name, cached);
    body.0.extend_from_slice(&(subs.len() as u32).to_le_bytes());
    for (ty, data) in subs {
        body.0.extend_from_slice(&ty.to_le_bytes());
        body.bytes(&data);
    }
    let _held = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let written = std::fs::OpenOptions::new()
        .append(true)
        .open(&p.file)
        .and_then(|mut f| {
            f.write_all(&(body.0.len() as u32).to_le_bytes())?;
            f.write_all(&body.0)
        });
    if let Err(e) = written {
        tracing::warn!(error = %e, "pipeline probe: not written");
    }
}

pub(super) fn compute(name: &str, cs: &D3D12_SHADER_BYTECODE, cached: Option<&[u8]>) {
    take(COMPUTE, name, cached, || {
        Some(vec![
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE.0,
                Vec::new(),
            ),
            (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0, code(cs).to_vec()),
        ])
    });
}

pub(super) fn graphics(name: &str, d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, cached: Option<&[u8]>) {
    take(GRAPHICS, name, cached, || {
        let mut targets = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: d.NumRenderTargets,
            ..Default::default()
        };
        targets.RTFormats = d.RTVFormats;
        let mut subs = vec![
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE.0,
                Vec::new(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS.0,
                code(&d.VS).to_vec(),
            ),
        ];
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
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND.0,
                raw(&d.BlendState).to_vec(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK.0,
                raw(&d.SampleMask).to_vec(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER.0,
                raw(&d.RasterizerState).to_vec(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL.0,
                raw(&d.DepthStencilState).to_vec(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0,
                layout(&d.InputLayout),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE.0,
                raw(&d.IBStripCutValue).to_vec(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0,
                raw(&d.PrimitiveTopologyType).to_vec(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS.0,
                raw(&targets).to_vec(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT.0,
                raw(&d.DSVFormat).to_vec(),
            ),
            (
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC.0,
                raw(&d.SampleDesc).to_vec(),
            ),
        ]);
        Some(subs)
    });
}

fn shader(t: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE) -> bool {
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

/// A subobject type's data: its size and alignment in a stream.
fn sized(ty: i32) -> Option<(usize, usize)> {
    let t = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(ty);
    Some(match t {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => (8, 8),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS => (size_of::<D3D12_SHADER_BYTECODE>(), 8),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => (size_of::<D3D12_BLEND_DESC>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER => (size_of::<D3D12_RASTERIZER_DESC>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => {
            (size_of::<D3D12_DEPTH_STENCIL_DESC>(), 4)
        }
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => {
            (size_of::<D3D12_DEPTH_STENCIL_DESC1>(), 4)
        }
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT => {
            (size_of::<D3D12_INPUT_LAYOUT_DESC>(), 8)
        }
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => {
            (size_of::<D3D12_RT_FORMAT_ARRAY>(), 4)
        }
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => (
            size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
            4,
        ),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT => (size_of::<DXGI_FORMAT>(), 4),
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK
        | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => (4, 4),
        _ => return None,
    })
}

/// A stream of `Sub`s (`super::host`), its pointers' data written out.
///
/// # Safety
/// `stream` is a whole stream of subobjects whose pointers are live.
pub(super) unsafe fn stream<S>(kind: u8, name: &str, stream: &S, cached: Option<&[u8]>) {
    take(kind, name, cached, || {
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
            } else if shader(t) {
                // SAFETY: a bytecode subobject's data.
                code(unsafe { &*payload.as_ptr().cast::<D3D12_SHADER_BYTECODE>() }).to_vec()
            } else {
                payload.to_vec()
            };
            subs.push((ty, out));
            at = up(data + size, 8);
        }
        Some(subs)
    });
}
