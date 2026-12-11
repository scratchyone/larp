//! Persistent native Windows `ID3D12PipelineLibrary1` cache (`compute.plib`
//! and `graphics.plib`), storing driver-compiled PSOs in two memory-mapped
//! files per adapter/driver/PIX identity instead of tens of thousands of
//! per-PSO `VICBLOB1` files.
//!
//! File layout (`VICPLIB1`):
//! - `[0..128]`  128-byte header:
//!   - `0..8`:   magic `b"VICPLIB1"`
//!   - `8..16`:  `d3d_blob_len: u64` (LE)
//!   - `16..32`: `d3d_blob_blake3_128: [u8; 16]`
//!   - `32..36`: `stored_count: u32` (LE)
//!   - `36..40`: `warm_count: u32` (LE)
//!   - `40..72`: `warm_stamp: [u8; 32]`
//!   - `72..88`: `index_blake3_128: [u8; 16]`
//!   - `88..128`: 40 zero reserved bytes
//! - `[128..128 + d3d_blob_len]`  128-byte aligned D3D12 serialized library blob
//!   inside a read-only `MapViewOfFile` (64 KiB aligned base).
//! - `stored_names: [[u8; 16]; stored_count]`
//! - `warm_keys: [[u8; 16]; warm_count]`

use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{
    D3D12_ERROR_ADAPTER_NOT_FOUND, D3D12_ERROR_DRIVER_VERSION_MISMATCH, D3D12_ERROR_INVALID_REDIST,
    E_INVALIDARG, E_NOINTERFACE, ERROR_ALREADY_EXISTS,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
};
use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
use windows::core::{HRESULT, Interface, PCWSTR, w};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY,
    UnmapViewOfFile,
};

use super::blobs::{Found, LibraryLoad};

#[cfg(test)]
#[path = "library/tests.rs"]
mod tests;

const MAGIC: &[u8; 8] = b"VICPLIB1";
const HEADER_SIZE: usize = 128;
const COMPUTE_FILE: &str = "compute.plib";
const COMPUTE_PREV_FILE: &str = "compute.prev.plib";
const GRAPHICS_FILE: &str = "graphics.plib";
const GRAPHICS_PREV_FILE: &str = "graphics.prev.plib";

/// `LARP_PIPELINE_LIBRARY`: `0` or `off` disables the pipeline library and
/// falls back to individual `VICBLOB1` entries.
pub(super) fn library_switch(value: Option<&str>) -> bool {
    !value
        .map(str::trim)
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

fn library_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = library_switch(std::env::var("LARP_PIPELINE_LIBRARY").ok().as_deref());
        if !on {
            tracing::info!(
                "pipeline library: off (LARP_PIPELINE_LIBRARY=0), using individual blobs"
            );
        }
        on
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct Header {
    pub(super) d3d_blob_len: u64,
    pub(super) d3d_blob_blake3_128: [u8; 16],
    pub(super) stored_count: u32,
    pub(super) warm_count: u32,
    pub(super) warm_stamp: [u8; 32],
    pub(super) index_blake3_128: [u8; 16],
}

pub(super) struct DecodedSlice<'a> {
    pub(super) header: Header,
    pub(super) d3d_blob: &'a [u8],
    pub(super) stored_names: Vec<[u8; 16]>,
    pub(super) warm_keys: Vec<[u8; 16]>,
}

pub(super) fn blake3_128(data: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out.copy_from_slice(&blake3::hash(data).as_bytes()[..16]);
    out
}

struct PreparedLibrary {
    header: [u8; HEADER_SIZE],
    sorted_stored: Vec<[u8; 16]>,
    sorted_warm: Vec<[u8; 16]>,
    total_len: usize,
}

fn prepare_library(
    d3d_blob: &[u8],
    stored_names: &[[u8; 16]],
    warm_keys: &[[u8; 16]],
    warm_stamp: Option<[u8; 32]>,
) -> PreparedLibrary {
    let (stamp_bytes, effective_warm): ([u8; 32], &[[u8; 16]]) = match warm_stamp {
        Some(stamp) => (stamp, warm_keys),
        None => ([0u8; 32], &[]),
    };
    let mut sorted_stored = stored_names.to_vec();
    sorted_stored.sort_unstable();
    sorted_stored.dedup();
    let mut sorted_warm = effective_warm.to_vec();
    sorted_warm.sort_unstable();
    sorted_warm.dedup();

    let mut index_hasher = blake3::Hasher::new();
    for entry in &sorted_stored {
        index_hasher.update(entry);
    }
    for entry in &sorted_warm {
        index_hasher.update(entry);
    }
    let mut index_blake3_128 = [0u8; 16];
    index_blake3_128.copy_from_slice(&index_hasher.finalize().as_bytes()[..16]);

    let d3d_blob_blake3_128 = blake3_128(d3d_blob);
    let stored_count = u32::try_from(sorted_stored.len()).unwrap_or(u32::MAX);
    let warm_count = u32::try_from(sorted_warm.len()).unwrap_or(u32::MAX);

    let mut header = [0u8; HEADER_SIZE];
    header[0..8].copy_from_slice(MAGIC);
    header[8..16].copy_from_slice(&(d3d_blob.len() as u64).to_le_bytes());
    header[16..32].copy_from_slice(&d3d_blob_blake3_128);
    header[32..36].copy_from_slice(&stored_count.to_le_bytes());
    header[36..40].copy_from_slice(&warm_count.to_le_bytes());
    header[40..72].copy_from_slice(&stamp_bytes);
    header[72..88].copy_from_slice(&index_blake3_128);

    let total_len =
        HEADER_SIZE + d3d_blob.len() + sorted_stored.len() * 16 + sorted_warm.len() * 16;
    PreparedLibrary {
        header,
        sorted_stored,
        sorted_warm,
        total_len,
    }
}

/// Streams a `VICPLIB1` file directly to `writer` without allocating a second
/// full-size copy of `d3d_blob` (which can exceed 1.8–3.0 GB on large caches).
#[cfg(test)]
pub(super) fn write_library_streaming<W: Write>(
    writer: &mut W,
    d3d_blob: &[u8],
    stored_names: &[[u8; 16]],
    warm_keys: &[[u8; 16]],
    warm_stamp: Option<[u8; 32]>,
) -> std::io::Result<usize> {
    let prepared = prepare_library(d3d_blob, stored_names, warm_keys, warm_stamp);
    writer.write_all(&prepared.header)?;
    writer.write_all(d3d_blob)?;
    for entry in &prepared.sorted_stored {
        writer.write_all(entry)?;
    }
    for entry in &prepared.sorted_warm {
        writer.write_all(entry)?;
    }
    Ok(prepared.total_len)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn encode_library(
    d3d_blob: &[u8],
    stored_names: &[[u8; 16]],
    warm_keys: &[[u8; 16]],
    warm_stamp: Option<[u8; 32]>,
) -> Vec<u8> {
    let prepared = prepare_library(d3d_blob, stored_names, warm_keys, warm_stamp);
    let mut out = Vec::with_capacity(prepared.total_len);
    out.extend_from_slice(&prepared.header);
    out.extend_from_slice(d3d_blob);
    for entry in &prepared.sorted_stored {
        out.extend_from_slice(entry);
    }
    for entry in &prepared.sorted_warm {
        out.extend_from_slice(entry);
    }
    out
}

pub(super) fn decode_library(bytes: &[u8]) -> Result<DecodedSlice<'_>, &'static str> {
    if bytes.len() < HEADER_SIZE {
        return Err("file shorter than 128-byte header");
    }
    if &bytes[..8] != MAGIC {
        return Err("magic mismatch");
    }
    let d3d_blob_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let mut d3d_blob_blake3_128 = [0u8; 16];
    d3d_blob_blake3_128.copy_from_slice(&bytes[16..32]);
    let stored_count = u32::from_le_bytes(bytes[32..36].try_into().unwrap());
    let warm_count = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
    let mut warm_stamp = [0u8; 32];
    warm_stamp.copy_from_slice(&bytes[40..72]);
    let mut index_blake3_128 = [0u8; 16];
    index_blake3_128.copy_from_slice(&bytes[72..88]);
    if bytes[88..128].iter().any(|&b| b != 0) {
        return Err("non-zero reserved header bytes");
    }

    let d3d_len_usize =
        usize::try_from(d3d_blob_len).map_err(|_| "d3d_blob_len exceeds address space")?;
    let d3d_end = HEADER_SIZE
        .checked_add(d3d_len_usize)
        .ok_or("d3d_blob_len overflow")?;
    let stored_bytes = (stored_count as usize)
        .checked_mul(16)
        .ok_or("stored_count overflow")?;
    let warm_bytes = (warm_count as usize)
        .checked_mul(16)
        .ok_or("warm_count overflow")?;
    let stored_end = d3d_end
        .checked_add(stored_bytes)
        .ok_or("stored_names offset overflow")?;
    let total_len = stored_end
        .checked_add(warm_bytes)
        .ok_or("warm_keys offset overflow")?;

    if bytes.len() < total_len {
        return Err("truncated pipeline library payload");
    }
    if bytes.len() != total_len {
        return Err("unexpected trailing bytes in pipeline library");
    }

    let d3d_blob = &bytes[HEADER_SIZE..d3d_end];
    if blake3_128(d3d_blob) != d3d_blob_blake3_128 {
        return Err("d3d_blob BLAKE3-128 checksum mismatch");
    }
    let index_slice = &bytes[d3d_end..total_len];
    if blake3_128(index_slice) != index_blake3_128 {
        return Err("index BLAKE3-128 checksum mismatch");
    }

    let mut stored_names = Vec::with_capacity(stored_count as usize);
    for chunk in bytes[d3d_end..stored_end].chunks_exact(16) {
        let mut entry = [0u8; 16];
        entry.copy_from_slice(chunk);
        stored_names.push(entry);
    }
    let mut warm_keys = Vec::with_capacity(warm_count as usize);
    for chunk in bytes[stored_end..total_len].chunks_exact(16) {
        let mut entry = [0u8; 16];
        entry.copy_from_slice(chunk);
        warm_keys.push(entry);
    }

    Ok(DecodedSlice {
        header: Header {
            d3d_blob_len,
            d3d_blob_blake3_128,
            stored_count,
            warm_count,
            warm_stamp,
            index_blake3_128,
        },
        d3d_blob,
        stored_names,
        warm_keys,
    })
}

/// Host capability bits included in `warm_stamp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HostStamp {
    pub(super) mesh_shaders: bool,
    pub(super) depth_bounds: bool,
    pub(super) is_amd: bool,
}

impl HostStamp {
    fn from_global_or_device(device: Option<&ID3D12Device>) -> Option<Self> {
        if let Some(host) = crate::host::host() {
            return Some(Self {
                mesh_shaders: host.mesh_shaders(),
                depth_bounds: host.depth_bounds(),
                is_amd: host.is_amd(),
            });
        }
        let device = device?;
        Some(Self::from_device(device))
    }

    fn from_device(device: &ID3D12Device) -> Self {
        let mut options7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        let mut options2 = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
        // SAFETY: each feature query fills its own output struct of the exact size.
        let (mesh_ok, bounds_ok) = unsafe {
            let m = device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options7).cast(),
                    size_of_val(&options7) as u32,
                )
                .is_ok()
                && device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_SHADER_MODEL,
                        (&raw mut model).cast(),
                        size_of_val(&model) as u32,
                    )
                    .is_ok();
            let b = device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS2,
                    (&raw mut options2).cast(),
                    size_of_val(&options2) as u32,
                )
                .is_ok();
            (m, b)
        };
        let mesh_shaders = mesh_ok
            && options7.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
            && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
        let depth_bounds = bounds_ok && options2.DepthBoundsTestSupported.as_bool();
        // SAFETY: queries DXGI adapter vendor ID from the device's own LUID.
        let is_amd = unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
                .and_then(|a| a.GetDesc1())
                .is_ok_and(|d| d.VendorId == 0x1002)
        };
        Self {
            mesh_shaders,
            depth_bounds,
            is_amd,
        }
    }
}

fn normalize_shader_list(value: &str) -> Vec<String> {
    let mut items: Vec<String> = value
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect();
    items.sort();
    items.dedup();
    items
}

pub(super) fn compute_warm_stamp(
    translator: Option<[u8; 32]>,
    replace_fingerprint: [u8; 32],
    host: HostStamp,
    leave_out: &str,
    amd_glass_prepass: bool,
    skip_pipelines: &str,
) -> Option<[u8; 32]> {
    let translator = translator?;
    let mut h = blake3::Hasher::new();
    h.update(b"VICPLIB1-WARM-STAMP-v1");
    h.update(&translator);
    h.update(&replace_fingerprint);
    h.update(&[
        u8::from(host.mesh_shaders),
        u8::from(host.depth_bounds),
        u8::from(host.is_amd),
        u8::from(amd_glass_prepass),
    ]);
    for list in [
        normalize_shader_list(leave_out),
        normalize_shader_list(skip_pipelines),
    ] {
        h.update(&(list.len() as u64).to_le_bytes());
        for item in list {
            h.update(&(item.len() as u64).to_le_bytes());
            h.update(item.as_bytes());
        }
    }
    Some(*h.finalize().as_bytes())
}

fn current_warm_stamp(device: Option<&ID3D12Device>) -> Option<[u8; 32]> {
    let host = HostStamp::from_global_or_device(device)?;
    // Never key the pipeline library on the larp.exe binary; every entry in
    // `stored_names` is keyed strictly by translated DXIL bytecode + root
    // signature + pipeline state + GPU adapter/driver identity.
    let translator: Option<[u8; 32]> = None;
    let replace = crate::shader_replace::fingerprint();
    let leave_out = std::env::var("LARP_LEAVE_OUT").unwrap_or_default();
    let amd_glass_prepass = std::env::var_os("LARP_AMD_GLASS_PREPASS").is_some_and(|v| v == "1");
    let skip_pipelines = std::env::var("LARP_SKIP_PIPELINES").unwrap_or_default();
    compute_warm_stamp(
        translator,
        replace,
        host,
        &leave_out,
        amd_glass_prepass,
        &skip_pipelines,
    )
}

/// Read-only memory-mapped view of a `.plib` file, kept alive for the lifetime
/// of the `ID3D12PipelineLibrary` created from its `d3d_blob` slice.
struct MappedFile {
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    mapping: HANDLE,
    _file: std::fs::File,
}

// SAFETY: opened with PAGE_READONLY and FILE_MAP_READ; immutable until Drop.
unsafe impl Send for MappedFile {}
// SAFETY: as above.
unsafe impl Sync for MappedFile {}

impl Drop for MappedFile {
    fn drop(&mut self) {
        // SAFETY: `view` and `mapping` were created together in `MappedFile::open`.
        unsafe {
            let _ = UnmapViewOfFile(self.view);
            let _ = CloseHandle(self.mapping);
        }
    }
}

impl MappedFile {
    fn open(path: &Path) -> std::io::Result<Self> {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;

        // FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
        const SHARE_ALL: u32 = 0x1 | 0x2 | 0x4;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(SHARE_ALL)
            .open(path)?;
        let len_u64 = file.metadata()?.len();
        if len_u64 < HEADER_SIZE as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pipeline library file shorter than 128-byte header",
            ));
        }
        let len = usize::try_from(len_u64).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pipeline library exceeds address space",
            )
        })?;
        // SAFETY: `file` is open for reading; null security/name creates an anonymous mapping.
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: offset 0 maps the full file (64 KiB aligned base, so offset 128 is 128-byte aligned).
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        if view.Value.is_null() {
            let err = std::io::Error::last_os_error();
            // SAFETY: `mapping` was created above and has no view.
            unsafe {
                let _ = CloseHandle(mapping);
            }
            return Err(err);
        }
        Ok(Self {
            view,
            len,
            mapping,
            _file: file,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `view.Value` is mapped read-only for `len` bytes and outlives `&self`.
        unsafe { std::slice::from_raw_parts(self.view.Value.cast::<u8>(), self.len) }
    }
}

struct LoadedMapping {
    mapping: MappedFile,
    d3d_end: usize,
}

impl LoadedMapping {
    fn d3d_blob(&self) -> &[u8] {
        &self.mapping.as_slice()[HEADER_SIZE..self.d3d_end]
    }
}

enum PrewarmState {
    Unloaded,
    NoFile,
    NeedsRebuild,
    Mapped(LoadedMapping),
}

enum LibraryBacking {
    Mapped(LoadedMapping),
    Owned(Vec<u8>),
}

impl LibraryBacking {
    /// The serialized D3D12 library the live library was created from.
    fn d3d_blob(&self) -> &[u8] {
        match self {
            Self::Mapped(m) => m.d3d_blob(),
            Self::Owned(v) => v,
        }
    }
}

struct LiveLibrary {
    lib1: Option<ID3D12PipelineLibrary1>,
    lib: ID3D12PipelineLibrary,
    // Declared last so `lib1` and `lib` are released BEFORE backing memory drops.
    // Shared: a recycled `.prev` library is made again from the same bytes.
    backing: Option<Arc<LibraryBacking>>,
}

impl LiveLibrary {
    fn from_lib(lib: ID3D12PipelineLibrary, backing: Option<Arc<LibraryBacking>>) -> Self {
        let lib1 = lib.cast::<ID3D12PipelineLibrary1>().ok();
        Self { lib1, lib, backing }
    }
}

/// The live library of a domain, replaceable while the title runs.
///
/// A native `ID3D12PipelineLibrary` holds an internal reference to every
/// PSO stored into it or loaded from it until the library itself is
/// released (the runtime hands the same object back on a second load, and
/// the PSO outlives its last public reference). Holding the library for the
/// whole process therefore holds every PSO it ever saw: old-generation
/// PSOs a rolling upgrade superseded, PSOs evicted for residency, and
/// warm-and-drop PSOs. [`Domain::flush`] replaces the library with one made
/// again from its own serialized bytes ([`Domain::recycle_asked`]); the
/// old one goes once its last user lets it go, taking every PSO only it
/// still held with it. Users hold an `Arc` for the length of one call.
struct LiveSlot<T> {
    state: RwLock<SlotState<T>>,
}

enum SlotState<T> {
    Unopened,
    Closed,
    Open(Arc<T>),
}

impl<T> LiveSlot<T> {
    const fn new() -> Self {
        Self {
            state: RwLock::new(SlotState::Unopened),
        }
    }

    /// Whether an open was tried (whatever it gave). Never waits: while an
    /// open or a replace holds the slot, as not opened (the prewarm a caller
    /// then looks at is taken already, and left as it is).
    fn opened(&self) -> bool {
        match self.state.try_read() {
            Ok(state) => !matches!(*state, SlotState::Unopened),
            Err(std::sync::TryLockError::Poisoned(e)) => {
                !matches!(*e.into_inner(), SlotState::Unopened)
            }
            Err(std::sync::TryLockError::WouldBlock) => false,
        }
    }

    /// The live value now, if open.
    fn current(&self) -> Option<Arc<T>> {
        match &*self.state.read().unwrap_or_else(|e| e.into_inner()) {
            SlotState::Open(v) => Some(Arc::clone(v)),
            _ => None,
        }
    }

    /// The live value, opened by `open` on first use (once: a failed open
    /// stays closed).
    fn get_or_open(&self, open: impl FnOnce() -> Option<T>) -> Option<Arc<T>> {
        {
            match &*self.state.read().unwrap_or_else(|e| e.into_inner()) {
                SlotState::Open(v) => return Some(Arc::clone(v)),
                SlotState::Closed => return None,
                SlotState::Unopened => {}
            }
        }
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        if matches!(*state, SlotState::Unopened) {
            *state = match open() {
                Some(v) => SlotState::Open(Arc::new(v)),
                None => SlotState::Closed,
            };
        }
        match &*state {
            SlotState::Open(v) => Some(Arc::clone(v)),
            _ => None,
        }
    }

    /// Puts `next` in place of the open value and hands back the one it
    /// replaced; `None` (and `next` dropped) when nothing is open.
    fn replace(&self, next: T) -> Option<Arc<T>> {
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        match &mut *state {
            SlotState::Open(v) => Some(std::mem::replace(v, Arc::new(next))),
            _ => None,
        }
    }

    fn take(&self) -> Option<Arc<T>> {
        let mut state = self.state.write().unwrap_or_else(|e| e.into_inner());
        match std::mem::replace(&mut *state, SlotState::Unopened) {
            SlotState::Open(v) => Some(v),
            _ => None,
        }
    }
}

/// Returns the loaded `D3D12Core.dll` path and `VS_FIXEDFILEINFO` version (if available),
/// so logs immediately distinguish Agility SDK 1.620.x from Windows System32 inbox D3D12Core.
pub(crate) fn d3d12core_info() -> String {
    // SAFETY: queries the already-loaded D3D12Core.dll module handle and path.
    let Ok(module) = (unsafe { GetModuleHandleW(w!("D3D12Core.dll")) }) else {
        return "D3D12Core.dll not loaded".to_owned();
    };
    let mut buf = [0u16; 520];
    let len = unsafe { GetModuleFileNameW(Some(module), &mut buf) } as usize;
    if len == 0 || len >= buf.len() {
        return "D3D12Core.dll (path unavailable)".to_owned();
    }
    let path = String::from_utf16_lossy(&buf[..len]);
    let ver = std::fs::read(&path)
        .ok()
        .and_then(|bytes| pe_fixed_file_version(&bytes))
        .map_or_else(
            || "unknown".to_owned(),
            |(a, b, c, d)| format!("{a}.{b}.{c}.{d}"),
        );
    format!("{path} ({ver})")
}

fn pe_fixed_file_version(dll: &[u8]) -> Option<(u16, u16, u16, u16)> {
    let sig = 0xFEEF_04BD_u32.to_le_bytes();
    let at = dll.windows(4).position(|w| w == sig)?;
    let ms = u32::from_le_bytes(dll.get(at + 8..at + 12)?.try_into().ok()?);
    let ls = u32::from_le_bytes(dll.get(at + 12..at + 16)?.try_into().ok()?);
    Some((
        (ms >> 16) as u16,
        (ms & 0xffff) as u16,
        (ls >> 16) as u16,
        (ls & 0xffff) as u16,
    ))
}

/// Safely preserves a refused/unreadable `.plib` file on disk by renaming it to
/// `<file>.rejected` (never clobbering an existing larger `.rejected` backup).
pub(super) fn preserve_rejected_file(
    dir: &Path,
    file_name: &str,
) -> std::io::Result<Option<PathBuf>> {
    let src = dir.join(file_name);
    let src_len = match std::fs::metadata(&src) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let default_dst = dir.join(format!("{file_name}.rejected"));
    let dst = match std::fs::metadata(&default_dst) {
        Ok(m) if m.len() >= src_len => {
            // Keep the larger existing `.rejected` backup intact; preserve this file beside it.
            let pid = std::process::id();
            dir.join(format!("{file_name}.rejected.{pid}"))
        }
        Ok(_) => {
            let _ = std::fs::remove_file(&default_dst);
            default_dst
        }
        Err(_) => default_dst,
    };
    if dst.exists() {
        let _ = std::fs::remove_file(&dst);
    }
    std::fs::rename(&src, &dst)?;
    Ok(Some(dst))
}

/// Attempts `CreatePipelineLibrary` on the zero-copy mmap slice first; if the driver/runtime
/// refuses it (e.g. `E_INVALIDARG` on a `PAGE_READONLY` file mapping), copies the blob to
/// an owned heap buffer and retries once before returning the error.
fn open_library_with_fallback(
    device1: &ID3D12Device1,
    loaded: LoadedMapping,
) -> Result<
    (ID3D12PipelineLibrary, LibraryBacking, bool),
    (windows::core::Error, Option<windows::core::Error>, usize),
> {
    let blob_len = loaded.d3d_blob().len();
    // SAFETY: `loaded.d3d_blob()` is 128-byte aligned and outlives `lib` inside `LibraryBacking::Mapped`.
    match unsafe { device1.CreatePipelineLibrary::<ID3D12PipelineLibrary>(loaded.d3d_blob()) } {
        Ok(lib) => Ok((lib, LibraryBacking::Mapped(loaded), false)),
        Err(first_err) => {
            if blob_len == 0 {
                drop(loaded);
                return Err((first_err, None, 0));
            }
            let heap_blob = loaded.d3d_blob().to_vec();
            drop(loaded);
            // SAFETY: `heap_blob` is owned heap memory kept alive inside `LibraryBacking::Owned`.
            match unsafe { device1.CreatePipelineLibrary::<ID3D12PipelineLibrary>(&heap_blob) } {
                Ok(lib) => Ok((lib, LibraryBacking::Owned(heap_blob), true)),
                Err(heap_err) => Err((first_err, Some(heap_err), blob_len)),
            }
        }
    }
}

/// A library made on `old`'s device from `backing`'s bytes, kept alive by it.
fn remake_library(
    old: &ID3D12PipelineLibrary,
    backing: &Arc<LibraryBacking>,
) -> windows::core::Result<LiveLibrary> {
    let mut device1: Option<ID3D12Device1> = None;
    // SAFETY: a plain query on a live object, into a local.
    unsafe { old.GetDevice(&mut device1) }?;
    let device1 = device1.ok_or_else(windows::core::Error::empty)?;
    let blob = backing.d3d_blob();
    let lib = if blob.is_empty() {
        let mut out: Option<ID3D12PipelineLibrary> = None;
        // SAFETY: MSDN specifies `pLibraryBlob = NULL, BlobLength = 0` for an empty library.
        unsafe {
            (device1.vtable().CreatePipelineLibrary)(
                device1.as_raw(),
                std::ptr::null(),
                0,
                &ID3D12PipelineLibrary::IID,
                (&raw mut out).cast(),
            )
        }
        .ok()?;
        out.ok_or_else(windows::core::Error::empty)?
    } else {
        // SAFETY: `blob` lives in `backing`, which the library made here keeps
        // (`LiveLibrary::backing`, released after the library).
        unsafe { device1.CreatePipelineLibrary::<ID3D12PipelineLibrary>(blob) }?
    };
    Ok(LiveLibrary::from_lib(lib, Some(Arc::clone(backing))))
}

// SAFETY: D3D12 pipeline libraries are free-threaded; serialization is gated by
// `Domain::serialize_gate`.
unsafe impl Send for LiveLibrary {}
// SAFETY: as above.
unsafe impl Sync for LiveLibrary {}

/// Minimum new `.plib` entries before a periodic gameplay sweep flushes the library.
pub(super) const PERIODIC_FLUSH_MIN_STORES: u64 = 256;
/// Maximum interval (5 minutes) before a periodic gameplay sweep flushes a dirty `.plib`.
pub(super) const PERIODIC_FLUSH_MAX_INTERVAL_MS: u64 = 300_000;
/// Stored-entry threshold above which a `.plib` is multi-hundred-MB to multi-GB
/// (e.g. 10k compute = ~1.8 GB, 200k graphics = ~3.0 GB) and periodic gameplay
/// flushes batch more aggressively to avoid multi-GB serialize/fsync hitches.
pub(super) const LARGE_LIBRARY_STORED_THRESHOLD: usize = 4_096;
pub(super) const LARGE_LIBRARY_FLUSH_MIN_STORES: u64 = 4_096;
pub(super) const LARGE_LIBRARY_FLUSH_MAX_INTERVAL_MS: u64 = 900_000;

pub(super) fn effective_periodic_flush_thresholds(stored_count: usize) -> (u64, u64) {
    if stored_count >= LARGE_LIBRARY_STORED_THRESHOLD {
        (
            LARGE_LIBRARY_FLUSH_MIN_STORES,
            LARGE_LIBRARY_FLUSH_MAX_INTERVAL_MS,
        )
    } else {
        (PERIODIC_FLUSH_MIN_STORES, PERIODIC_FLUSH_MAX_INTERVAL_MS)
    }
}

/// Milliseconds with no title submission before a background `.plib` flush
/// or recycle may take a library exclusively (`LARP_PLIB_FLUSH_QUIET_MS`).
///
/// `ID3D12PipelineLibrary` synchronizes internally: while `Serialize` (or a
/// recycle's `CreatePipelineLibrary` over the same bytes) runs, every
/// `Load*Pipeline`/`StorePipeline` on that library waits for it, the title's
/// thread making a pipeline in a draw included. Over a multi-hundred-MB
/// library that is a 100-200 ms frame. So gameplay never sees one: the flush
/// thread waits for the title to stop submitting (a load, a pause that stops
/// presenting, alt-tab, minimize) and the end of the title flushes what is
/// left synchronously ([`flush`]).
pub(super) const DEFAULT_FLUSH_QUIET_MS: u64 = 1_500;
/// How often a deferred flush looks again for a quiet window.
const QUIET_POLL_MS: u64 = 100;

/// `LARP_PLIB_FLUSH_QUIET_MS`: unset or unparsable is the default; `0`
/// flushes as soon as asked, during gameplay too (the old behavior).
pub(super) fn parse_flush_quiet_ms(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_FLUSH_QUIET_MS, |ms| ms.min(60_000))
}

fn flush_quiet_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = parse_flush_quiet_ms(std::env::var("LARP_PLIB_FLUSH_QUIET_MS").ok().as_deref());
        tracing::info!(
            quiet_ms = ms,
            "pipeline library: background .plib flushes and recycles wait for no title submission this long \
             (LARP_PLIB_FLUSH_QUIET_MS); the title's end flushes the rest"
        );
        ms
    })
}

/// `crate::host::now_ms` at the title's last submission (0: none yet).
static LAST_SUBMISSION_MS: AtomicU64 = AtomicU64::new(0);

/// The title submits: a background flush keeps off the libraries for
/// [`DEFAULT_FLUSH_QUIET_MS`] from now.
#[inline]
pub(crate) fn note_submission() {
    LAST_SUBMISSION_MS.store(crate::host::now_ms().max(1), Ordering::Relaxed);
}

/// Whether gameplay is quiet at `now_ms`: no submission yet, none for
/// `quiet_ms`, or `quiet_ms` 0 (never wait).
pub(super) fn quiet_at(now_ms: u64, last_submission_ms: u64, quiet_ms: u64) -> bool {
    quiet_ms == 0
        || last_submission_ms == 0
        || now_ms.saturating_sub(last_submission_ms) >= quiet_ms
}

fn gameplay_quiet() -> bool {
    quiet_at(
        crate::host::now_ms(),
        LAST_SUBMISSION_MS.load(Ordering::Relaxed),
        flush_quiet_ms(),
    )
}

/// Sleeps on the calling (background) thread until [`gameplay_quiet`].
pub(super) fn wait_for_quiet() {
    while !gameplay_quiet() {
        std::thread::sleep(Duration::from_millis(QUIET_POLL_MS));
    }
}

/// A `StorePipeline` a thread could not make at once because a flush held
/// the library exclusively: made after it lets go ([`Domain::apply_deferred_stores`]).
struct DeferredStore {
    name_id: [u8; 16],
    pso: ID3D12PipelineState,
    pending_key: Option<[u8; 16]>,
}

// SAFETY: D3D12 pipeline states are free-threaded COM objects.
unsafe impl Send for DeferredStore {}

/// Raises a background-mode thread to normal for as long as it holds a
/// library exclusively, so the flush thread's I/O and memory priority never
/// stretch the window every loading thread waits through. A no-op on a
/// thread not in background mode.
struct ForegroundWhileExclusive(bool);

impl ForegroundWhileExclusive {
    fn begin() -> Self {
        // SAFETY: plain priority adjustment of the calling thread.
        let ended = unsafe {
            use windows::Win32::System::Threading::*;
            SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END).is_ok()
        };
        Self(ended)
    }
}

impl Drop for ForegroundWhileExclusive {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: as above; restores the mode `begin` ended.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
            }
        }
    }
}

/// Commits every page of a freshly allocated (lazily zeroed) buffer, so
/// `Serialize` takes no demand-zero page faults while it holds the library.
fn prefault(buf: &mut [u8]) {
    const PAGE: usize = 4096;
    let mut at = 0;
    while at < buf.len() {
        // SAFETY: `at` is in bounds.
        unsafe { std::ptr::write_volatile(buf.as_mut_ptr().add(at), 0) };
        at += PAGE;
    }
}

/// What [`Domain::flush_when`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FlushOutcome {
    /// Flushed, recycled, or there was nothing to do.
    Done,
    /// Gameplay was not quiet: nothing taken, everything left to do stays asked.
    Deferred,
}

pub(super) struct Domain {
    kind_name: &'static str,
    file_name: &'static str,
    prev_file_name: &'static str,
    dir: Option<PathBuf>,
    is_graphics: bool,
    fixed_warm_stamp: Option<Option<[u8; 32]>>,
    cached_warm_stamp: OnceLock<Option<[u8; 32]>>,
    serialize_gate: RwLock<()>,
    stripes: [Mutex<()>; 256],
    stored_names: RwLock<HashSet<[u8; 16]>>,
    stored_count: AtomicUsize,
    prev_stored_names: RwLock<HashSet<[u8; 16]>>,
    warm_keys: RwLock<HashSet<[u8; 16]>>,
    has_warm_keys: AtomicBool,
    dirty: AtomicBool,
    dirty_stores: AtomicU64,
    last_flush_ms: AtomicU64,
    rotate_on_end: AtomicBool,
    delete_prev_on_end: AtomicBool,
    prewarm: Mutex<PrewarmState>,
    prev_prewarm: Mutex<PrewarmState>,
    live: LiveSlot<LiveLibrary>,
    prev_live: LiveSlot<LiveLibrary>,
    /// The next [`Domain::flush`] replaces the live libraries with ones made
    /// again from their bytes ([`LiveSlot`]), letting go of every PSO only
    /// the old ones held.
    recycle_asked: AtomicBool,
    write_lock: Mutex<()>,
    write_seq: AtomicU64,
    /// When a refused `.plib` could not be renamed to `.plib.rejected`, holds its byte size
    /// so `flush()` never overwrites a larger existing file on disk with an empty/smaller one.
    min_preserve_bytes: AtomicU64,
    pending_deletes: Mutex<Vec<PathBuf>>,
    /// Stores that found the library held by a flush ([`store_pipeline`]).
    deferred_stores: Mutex<Vec<DeferredStore>>,
    has_deferred: AtomicBool,
}

impl Drop for Domain {
    fn drop(&mut self) {
        // Drop live COM objects and their file mappings before removing `.old` files.
        drop(self.live.take());
        drop(self.prev_live.take());
        *self.prewarm.get_mut().unwrap_or_else(|e| e.into_inner()) = PrewarmState::Unloaded;
        *self
            .prev_prewarm
            .get_mut()
            .unwrap_or_else(|e| e.into_inner()) = PrewarmState::Unloaded;
        let deletes = std::mem::take(
            self.pending_deletes
                .get_mut()
                .unwrap_or_else(|e| e.into_inner()),
        );
        for path in deletes {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Domain {
    fn new(
        kind_name: &'static str,
        file_name: &'static str,
        dir: Option<PathBuf>,
        is_graphics: bool,
        fixed_warm_stamp: Option<Option<[u8; 32]>>,
    ) -> Self {
        let prev_file_name = if is_graphics {
            GRAPHICS_PREV_FILE
        } else {
            COMPUTE_PREV_FILE
        };
        Self {
            kind_name,
            file_name,
            prev_file_name,
            dir,
            is_graphics,
            fixed_warm_stamp,
            cached_warm_stamp: OnceLock::new(),
            serialize_gate: RwLock::new(()),
            stripes: [const { Mutex::new(()) }; 256],
            stored_names: RwLock::new(HashSet::new()),
            stored_count: AtomicUsize::new(0),
            prev_stored_names: RwLock::new(HashSet::new()),
            warm_keys: RwLock::new(HashSet::new()),
            has_warm_keys: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
            dirty_stores: AtomicU64::new(0),
            last_flush_ms: AtomicU64::new(0),
            rotate_on_end: AtomicBool::new(false),
            delete_prev_on_end: AtomicBool::new(false),
            prewarm: Mutex::new(PrewarmState::Unloaded),
            prev_prewarm: Mutex::new(PrewarmState::Unloaded),
            live: LiveSlot::new(),
            prev_live: LiveSlot::new(),
            recycle_asked: AtomicBool::new(false),
            write_lock: Mutex::new(()),
            write_seq: AtomicU64::new(0),
            min_preserve_bytes: AtomicU64::new(0),
            pending_deletes: Mutex::new(Vec::new()),
            deferred_stores: Mutex::new(Vec::new()),
            has_deferred: AtomicBool::new(false),
        }
    }

    fn effective_warm_stamp(&self, device: Option<&ID3D12Device>) -> Option<[u8; 32]> {
        if let Some(fixed) = self.fixed_warm_stamp {
            return fixed;
        }
        if let Some(&cached) = self.cached_warm_stamp.get() {
            return cached;
        }
        let stamp = current_warm_stamp(device);
        if crate::host::host().is_some() || device.is_some() {
            return *self.cached_warm_stamp.get_or_init(|| stamp);
        }
        stamp
    }

    fn load_file_into_prewarm(&self, prewarm: &mut PrewarmState, device: Option<&ID3D12Device>) {
        if !matches!(prewarm, PrewarmState::Unloaded) {
            return;
        }
        let Some(dir) = &self.dir else {
            *prewarm = PrewarmState::NoFile;
            return;
        };
        cleanup_stale_temps(dir, self.file_name);
        let path = dir.join(self.file_name);
        let mapping = match MappedFile::open(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                *prewarm = PrewarmState::NoFile;
                return;
            }
            Err(e) => {
                tracing::warn!(
                    domain = self.kind_name,
                    path = %path.display(),
                    error = %e,
                    "pipeline library: failed to map existing file, rebuilding"
                );
                *prewarm = PrewarmState::NeedsRebuild;
                return;
            }
        };
        let decoded = match decode_library(mapping.as_slice()) {
            Ok(d) => d,
            Err(reason) => {
                tracing::warn!(
                    domain = self.kind_name,
                    path = %path.display(),
                    reason,
                    "pipeline library: corrupt or truncated file, rebuilding"
                );
                drop(mapping);
                *prewarm = PrewarmState::NeedsRebuild;
                return;
            }
        };
        {
            let mut stored = self.stored_names.write().unwrap_or_else(|e| e.into_inner());
            stored.clear();
            stored.extend(decoded.stored_names.iter().copied());
            self.stored_count.store(stored.len(), Ordering::Release);
        }
        let warm_stamp = self.effective_warm_stamp(device);
        if self.is_graphics {
            let mut warm = self.warm_keys.write().unwrap_or_else(|e| e.into_inner());
            warm.clear();
            if let Some(expected_stamp) = warm_stamp {
                if decoded.header.warm_stamp == expected_stamp {
                    warm.extend(decoded.warm_keys.iter().copied());
                } else if !decoded.warm_keys.is_empty() {
                    tracing::info!(
                        domain = self.kind_name,
                        stored = decoded.stored_names.len(),
                        cleared_warm = decoded.warm_keys.len(),
                        "pipeline library: warm_stamp changed, clearing warm_keys while keeping stored_names"
                    );
                }
            }
            self.has_warm_keys
                .store(!warm.is_empty(), Ordering::Release);
        }
        let d3d_end = HEADER_SIZE + decoded.d3d_blob.len();
        *prewarm = PrewarmState::Mapped(LoadedMapping { mapping, d3d_end });
    }

    fn is_warm_key(&self, key: &[u8; 16]) -> bool {
        if !self.is_graphics || self.dir.is_none() {
            return false;
        }
        if !self.live.opened() {
            let mut prewarm = self.prewarm.lock().unwrap_or_else(|e| e.into_inner());
            self.load_file_into_prewarm(&mut prewarm, None);
        }
        if !self.has_warm_keys.load(Ordering::Acquire) {
            return false;
        }
        self.warm_keys
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(key)
    }

    fn open(&self, device: &ID3D12Device) -> Option<Arc<LiveLibrary>> {
        self.dir.as_ref()?;
        self.live
            .get_or_open(|| {
                let device1 = match device.cast::<ID3D12Device1>() {
                    Ok(d) => d,
                    Err(e) => {
                        tracing::warn!(
                            domain = self.kind_name,
                            error = %e,
                            "pipeline library: ID3D12Device1 unavailable, falling back to blobs"
                        );
                        return None;
                    }
                };
                let prewarm_state = {
                    let mut prewarm = self.prewarm.lock().unwrap_or_else(|e| e.into_inner());
                    self.load_file_into_prewarm(&mut prewarm, Some(device));
                    std::mem::replace(&mut *prewarm, PrewarmState::NoFile)
                };
                {
                    let mut prev = self.prev_prewarm.lock().unwrap_or_else(|e| e.into_inner());
                    self.load_prev_into_prewarm(&mut prev);
                }
                match prewarm_state {
                    PrewarmState::Mapped(loaded) => {
                        let stored_before = self
                            .stored_names
                            .read()
                            .unwrap_or_else(|e| e.into_inner())
                            .len();
                        match open_library_with_fallback(&device1, loaded) {
                            Ok((lib, backing, used_heap)) => {
                                let lib1 = lib.cast::<ID3D12PipelineLibrary1>().ok();
                                let stored_count = self
                                    .stored_names
                                    .read()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .len();
                                let warm_count = self
                                    .warm_keys
                                    .read()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .len();
                                tracing::info!(
                                    domain = self.kind_name,
                                    stored_count,
                                    warm_count,
                                    has_lib1 = lib1.is_some(),
                                    via = if used_heap { "heap_copy" } else { "mmap" },
                                    "pipeline library: opened"
                                );
                                Some(LiveLibrary {
                                    lib1,
                                    lib,
                                    backing: Some(Arc::new(backing)),
                                })
                            }
                            Err((e, heap_err, d3d_blob_len)) => {
                                // `loaded` is already dropped inside `open_library_with_fallback`.
                                // Preserve the refused `.plib` as `.plib.rejected` so we NEVER
                                // overwrite a working cache file with an empty/smaller library.
                                let preserved = self.preserve_refused_on_disk();
                                tracing::warn!(
                                    domain = self.kind_name,
                                    reason = describe_open_error(e.code()),
                                    error = %e,
                                    heap_retry = heap_err.as_ref().map(|he| describe_open_error(he.code())),
                                    d3d_blob_len,
                                    stored_count = stored_before,
                                    d3d12core = %d3d12core_info(),
                                    preserved_to = %preserved,
                                    "pipeline library: CreatePipelineLibrary refused blob, preserved existing file and created clean library"
                                );
                                self.clear_indexes();
                                // Do NOT mark dirty on an empty library; only flush once new PSOs are stored.
                                Self::create_empty(&device1, self.kind_name)
                            }
                        }
                    }
                    PrewarmState::NeedsRebuild => {
                        let preserved = self.preserve_refused_on_disk();
                        tracing::warn!(
                            domain = self.kind_name,
                            preserved_to = %preserved,
                            "pipeline library: preserved unreadable file and created clean library"
                        );
                        self.clear_indexes();
                        Self::create_empty(&device1, self.kind_name)
                    }
                    PrewarmState::NoFile | PrewarmState::Unloaded => {
                        Self::create_empty(&device1, self.kind_name)
                    }
                }
            })
    }

    fn preserve_refused_on_disk(&self) -> String {
        let Some(dir) = &self.dir else {
            return "<no dir>".to_owned();
        };
        let src = dir.join(self.file_name);
        let existing_len = std::fs::metadata(&src).map(|m| m.len()).unwrap_or(0);
        match preserve_rejected_file(dir, self.file_name) {
            Ok(Some(dst)) => dst.display().to_string(),
            Ok(None) => "<missing>".to_owned(),
            Err(e) => {
                if existing_len > 0 {
                    self.min_preserve_bytes
                        .fetch_max(existing_len, Ordering::AcqRel);
                }
                format!("<rename failed: {e}; overwrite guarded >= {existing_len} B>")
            }
        }
    }

    fn create_empty(device1: &ID3D12Device1, kind_name: &'static str) -> Option<LiveLibrary> {
        // SAFETY: MSDN specifies `pLibraryBlob = NULL, BlobLength = 0` for an empty library.
        // Calling the raw vtable avoids passing Rust's non-null dangling `&[]` pointer (0x1).
        let mut out: Option<ID3D12PipelineLibrary> = None;
        let hr = unsafe {
            (device1.vtable().CreatePipelineLibrary)(
                device1.as_raw(),
                std::ptr::null(),
                0,
                &ID3D12PipelineLibrary::IID,
                (&raw mut out).cast(),
            )
        };
        match hr
            .ok()
            .and_then(|()| out.ok_or_else(windows::core::Error::empty))
        {
            Ok(lib) => {
                let lib1 = lib.cast::<ID3D12PipelineLibrary1>().ok();
                tracing::debug!(
                    domain = kind_name,
                    has_lib1 = lib1.is_some(),
                    "pipeline library: created empty"
                );
                Some(LiveLibrary {
                    lib1,
                    lib,
                    backing: None,
                })
            }
            Err(e) => {
                tracing::warn!(
                    domain = kind_name,
                    error = %e,
                    "pipeline library: CreatePipelineLibrary(NULL, 0) failed, disabling library"
                );
                None
            }
        }
    }

    fn clear_indexes(&self) {
        self.stored_names
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.warm_keys
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.has_warm_keys.store(false, Ordering::Release);
    }

    fn load_prev_into_prewarm(&self, prewarm: &mut PrewarmState) {
        if !matches!(prewarm, PrewarmState::Unloaded) {
            return;
        }
        let Some(dir) = &self.dir else {
            *prewarm = PrewarmState::NoFile;
            return;
        };
        let path = dir.join(self.prev_file_name);
        let mapping = match MappedFile::open(&path) {
            Ok(m) => m,
            Err(_) => {
                *prewarm = PrewarmState::NoFile;
                return;
            }
        };
        let decoded = match decode_library(mapping.as_slice()) {
            Ok(d) => d,
            Err(reason) => {
                tracing::warn!(
                    domain = self.kind_name,
                    path = %path.display(),
                    reason,
                    "pipeline library: corrupt prev file, ignoring"
                );
                *prewarm = PrewarmState::NoFile;
                return;
            }
        };
        {
            let mut stored = self
                .prev_stored_names
                .write()
                .unwrap_or_else(|e| e.into_inner());
            stored.clear();
            stored.extend(decoded.stored_names.iter().copied());
        }
        let d3d_end = HEADER_SIZE + decoded.d3d_blob.len();
        *prewarm = PrewarmState::Mapped(LoadedMapping { mapping, d3d_end });
    }

    fn ensure_prewarmed(&self) {
        if self.dir.is_none() {
            return;
        }
        if !self.live.opened() {
            let mut prewarm = self.prewarm.lock().unwrap_or_else(|e| e.into_inner());
            self.load_file_into_prewarm(&mut prewarm, None);
        }
        if !self.prev_live.opened() {
            let mut prev = self.prev_prewarm.lock().unwrap_or_else(|e| e.into_inner());
            self.load_prev_into_prewarm(&mut prev);
        }
    }

    fn open_prev(&self, device: &ID3D12Device) -> Option<Arc<LiveLibrary>> {
        self.dir.as_ref()?;
        self.prev_live
            .get_or_open(|| {
                let device1 = device.cast::<ID3D12Device1>().ok()?;
                let prewarm_state = {
                    let mut prev = self.prev_prewarm.lock().unwrap_or_else(|e| e.into_inner());
                    self.load_prev_into_prewarm(&mut prev);
                    std::mem::replace(&mut *prev, PrewarmState::NoFile)
                };
                match prewarm_state {
                    PrewarmState::Mapped(loaded) => {
                        match open_library_with_fallback(&device1, loaded) {
                            Ok((lib, backing, used_heap)) => {
                                let lib1 = lib.cast::<ID3D12PipelineLibrary1>().ok();
                                let prev_count = self
                                    .prev_stored_names
                                    .read()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .len();
                                tracing::info!(
                                    domain = self.kind_name,
                                    prev_count,
                                    via = if used_heap { "heap_copy" } else { "mmap" },
                                    "pipeline library: opened previous-generation compaction library"
                                );
                                Some(LiveLibrary {
                                    lib1,
                                    lib,
                                    backing: Some(Arc::new(backing)),
                                })
                            }
                            Err((e, heap_err, d3d_blob_len)) => {
                                tracing::warn!(
                                    domain = self.kind_name,
                                    reason = describe_open_error(e.code()),
                                    error = %e,
                                    heap_retry = heap_err.as_ref().map(|he| describe_open_error(he.code())),
                                    d3d_blob_len,
                                    "pipeline library: prev file refused by driver, ignoring"
                                );
                                self.prev_stored_names
                                    .write()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .clear();
                                None
                            }
                        }
                    }
                    _ => None,
                }
            })
    }

    fn has_stored_primary(&self, name_id: &[u8; 16]) -> bool {
        self.stored_names
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(name_id)
    }

    fn has_stored_prev(&self, name_id: &[u8; 16]) -> bool {
        self.prev_stored_names
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(name_id)
    }

    fn has_stored(&self, name_id: &[u8; 16]) -> bool {
        self.has_stored_primary(name_id) || self.has_stored_prev(name_id)
    }

    fn evaluate_compaction(&self, active_names: &HashSet<[u8; 16]>) {
        let primary = self.stored_names.read().unwrap_or_else(|e| e.into_inner());
        let prev = self
            .prev_stored_names
            .read()
            .unwrap_or_else(|e| e.into_inner());
        match super::rolling::compaction_decision(
            &primary,
            &prev,
            active_names,
            super::rolling::COMPACT_MIN_ORPHANS,
        ) {
            super::rolling::CompactionPlan::None => {}
            super::rolling::CompactionPlan::DeleteRedundantPrev => {
                self.delete_prev_on_end.store(true, Ordering::Release);
                tracing::info!(
                    domain = self.kind_name,
                    primary = primary.len(),
                    prev = prev.len(),
                    "pipeline library: prev generation fully migrated, scheduling cleanup"
                );
            }
            super::rolling::CompactionPlan::RotatePrimaryToPrev { orphans, stored } => {
                self.rotate_on_end.store(true, Ordering::Release);
                tracing::info!(
                    domain = self.kind_name,
                    stored,
                    orphans,
                    "pipeline library: orphan threshold reached, scheduling rotation to prev on exit"
                );
            }
        }
    }

    fn apply_compaction_on_end(&self) {
        let Some(dir) = &self.dir else { return };
        let plib = dir.join(self.file_name);
        let prev = dir.join(self.prev_file_name);
        if self.delete_prev_on_end.swap(false, Ordering::AcqRel) {
            if std::fs::remove_file(&prev).is_err() {
                self.pending_deletes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(prev.clone());
            }
        }
        if self.rotate_on_end.swap(false, Ordering::AcqRel) && plib.exists() && !prev.exists() {
            if let Err(e) = std::fs::rename(&plib, &prev) {
                tracing::debug!(
                    domain = self.kind_name,
                    error = %e,
                    "pipeline library: deferred compaction rotation failed"
                );
            } else {
                tracing::info!(
                    domain = self.kind_name,
                    "pipeline library: rotated bloated library to prev; next launch builds compact primary lazily"
                );
            }
        }
    }

    fn record_stored(&self, name_id: [u8; 16]) {
        let mut stored = self.stored_names.write().unwrap_or_else(|e| e.into_inner());
        if stored.insert(name_id) {
            self.stored_count.store(stored.len(), Ordering::Release);
            self.dirty_stores.fetch_add(1, Ordering::Relaxed);
            self.dirty.store(true, Ordering::Release);
        }
    }

    /// A store that found the library held by a flush: made once it lets go.
    fn defer_store(
        &self,
        name_id: [u8; 16],
        pso: ID3D12PipelineState,
        pending_key: Option<[u8; 16]>,
    ) {
        self.deferred_stores
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(DeferredStore {
                name_id,
                pso,
                pending_key,
            });
        self.has_deferred.store(true, Ordering::Release);
    }

    /// Makes the deferred stores, unless a flush holds the library now
    /// (then they wait for its end, which makes them).
    fn apply_deferred_stores(&self) {
        if !self.has_deferred.load(Ordering::Acquire) {
            return;
        }
        let gate = match self.serialize_gate.try_read() {
            Ok(gate) => gate,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        let batch = {
            let mut queue = self
                .deferred_stores
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.has_deferred.store(false, Ordering::Release);
            std::mem::take(&mut *queue)
        };
        let mut warm = Vec::new();
        for d in &batch {
            let name_w = hex_utf16(&d.name_id);
            if store_now(&d.name_id, &name_w, &d.pso, self)
                && let Some(pk) = d.pending_key
            {
                warm.push(pk);
            }
        }
        drop(gate);
        for pk in warm {
            self.record_warm_key(pk);
        }
    }

    #[cfg(test)]
    fn deferred_len(&self) -> usize {
        self.deferred_stores
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    fn record_warm_key(&self, key: [u8; 16]) {
        if !self.is_graphics {
            return;
        }
        // Only record warm keys when warm_stamp is active (translator_stamp() is Some).
        if self.effective_warm_stamp(None).is_none() {
            return;
        }
        let mut warm = self.warm_keys.write().unwrap_or_else(|e| e.into_inner());
        if warm.insert(key) {
            self.has_warm_keys.store(true, Ordering::Release);
            self.dirty_stores.fetch_add(1, Ordering::Relaxed);
            self.dirty.store(true, Ordering::Release);
        }
    }

    fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Periodic background `.plib` flush gate used during active gameplay.
    ///
    /// Serializing a large `graphics.plib` (hundreds of MB) holds `serialize_gate.write()`
    /// and NVIDIA's internal pipeline library lock while copying, hashing, and fsyncing
    /// the entire library. Defer periodic gameplay flushes until either `PERIODIC_FLUSH_MIN_STORES`
    /// new entries accumulate or `PERIODIC_FLUSH_MAX_INTERVAL_MS` elapses; explicit flushes
    /// (preload completion, rolling upgrade completion, shutdown) always flush immediately.
    fn periodic_flush_due(&self, now_ms: u64) -> bool {
        if !self.is_dirty() {
            return false;
        }
        let (min_stores, max_interval_ms) =
            effective_periodic_flush_thresholds(self.stored_count.load(Ordering::Acquire));
        if self.dirty_stores.load(Ordering::Acquire) >= min_stores {
            return true;
        }
        let last = self.last_flush_ms.load(Ordering::Acquire);
        if last == 0 {
            let _ = self.last_flush_ms.compare_exchange(
                0,
                now_ms.max(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            return false;
        }
        now_ms.saturating_sub(last) >= max_interval_ms
    }

    /// Flushes (and recycles, if asked) now, whatever gameplay is doing:
    /// the title's end, preload tools and tests.
    fn flush(&self) {
        let _ = self.flush_when(|| true);
    }

    /// Flushes (and recycles, if asked) only while `quiet()` holds when the
    /// library would be taken exclusively; otherwise leaves everything
    /// asked and says [`FlushOutcome::Deferred`]. Stores that found the
    /// library held are made before the bytes are taken and after the
    /// library is let go.
    fn flush_when(&self, quiet: impl Fn() -> bool) -> FlushOutcome {
        let outcome = self.flush_inner(&quiet);
        self.apply_deferred_stores();
        outcome
    }

    fn flush_inner(&self, quiet: &dyn Fn() -> bool) -> FlushOutcome {
        let Some(dir) = &self.dir else {
            return FlushOutcome::Done;
        };
        let asked = || self.is_dirty() || self.recycle_asked.load(Ordering::Acquire);
        if !asked() {
            return FlushOutcome::Done;
        }
        if !quiet() {
            return FlushOutcome::Deferred;
        }
        let Some(live) = self.live.current() else {
            return FlushOutcome::Done;
        };
        let _write_guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.apply_deferred_stores();
        if !asked() {
            return FlushOutcome::Done;
        }

        // Query the serialized size briefly under exclusive `serialize_gate`, then
        // allocate and commit the multi-GB buffer OUTSIDE the lock, so neither
        // VirtualAlloc nor demand-zero page faults happen while the library is held.
        let est_size = {
            let _gate = self
                .serialize_gate
                .write()
                .unwrap_or_else(|e| e.into_inner());
            // SAFETY: exclusive `serialize_gate` prevents concurrent `StorePipeline`.
            unsafe { live.lib.GetSerializedSize() }
        };
        let mut buf = vec![0u8; est_size];
        prefault(&mut buf);
        // The allocation took a while: gameplay may have come back meanwhile.
        if !quiet() {
            return FlushOutcome::Deferred;
        }

        let _flushing = crate::gpuprof::retro::Flushing::begin();
        let recycle = self.recycle_asked.swap(false, Ordering::AcqRel);
        let dirty = self.is_dirty();
        if !dirty && !recycle {
            return FlushOutcome::Done;
        }

        // Snapshot serialized library + indexes under exclusive serialize_gate,
        // then drop the gate BEFORE hashing or touching disk. A recycle puts the library
        // made again from these bytes in place under the same gate, so no
        // `StorePipeline` lands in the old library after its bytes were taken
        // (stores arriving meanwhile are deferred, never waited for: `store_pipeline`).
        let (d3d_blob, stored_vec, warm_vec, warm_stamp, retired) = {
            let _gate = self
                .serialize_gate
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let _foreground = ForegroundWhileExclusive::begin();
            // SAFETY: exclusive `serialize_gate` prevents concurrent `StorePipeline`.
            let size = unsafe { live.lib.GetSerializedSize() };
            if buf.len() != size {
                buf.resize(size, 0);
            }
            if size > 0 {
                // SAFETY: `buf` has exact size reported by `GetSerializedSize`.
                if let Err(e) = unsafe { live.lib.Serialize(&mut buf) } {
                    tracing::warn!(
                        domain = self.kind_name,
                        error = %e,
                        "pipeline library: Serialize failed"
                    );
                    return FlushOutcome::Done;
                }
            }
            let backing = Arc::new(LibraryBacking::Owned(buf));
            let retired = if recycle {
                self.recycle_primary(&live, &backing)
            } else {
                None
            };
            let stored_vec: Vec<[u8; 16]> = self
                .stored_names
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .collect();
            let warm_vec: Vec<[u8; 16]> = self
                .warm_keys
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .collect();
            let warm_stamp = self.effective_warm_stamp(None);
            if dirty {
                self.dirty.store(false, Ordering::Release);
                self.dirty_stores.store(0, Ordering::Release);
                self.last_flush_ms
                    .store(crate::host::now_ms().max(1), Ordering::Release);
            }
            (backing, stored_vec, warm_vec, warm_stamp, retired)
        };
        drop(live);
        if recycle {
            let prev_retired = self.recycle_prev();
            let recycled = retired.is_some() || prev_retired.is_some();
            if recycled {
                tracing::info!(
                    domain = self.kind_name,
                    primary = retired.is_some(),
                    prev = prev_retired.is_some(),
                    mb = format_args!("{:.1}", d3d_blob.d3d_blob().len() as f64 / 1e6),
                    "pipeline library: recycled; PSOs only the old library held (superseded, evicted, warmed) are let go"
                );
            }
            // Every PSO a recorded list names holds its own reference
            // (`crate::host::HostList::keep`); the retirement waits for the
            // submissions running now all the same.
            if let Some(old) = retired {
                crate::host::retire(old);
            }
            if let Some(old) = prev_retired {
                crate::host::retire(old);
            }
        }
        if !dirty {
            return FlushOutcome::Done;
        }

        let prepared = prepare_library(d3d_blob.d3d_blob(), &stored_vec, &warm_vec, warm_stamp);
        let total_len = prepared.total_len;
        let min_preserve = self.min_preserve_bytes.load(Ordering::Acquire);
        if min_preserve > 0 {
            let existing_len = std::fs::metadata(dir.join(self.file_name))
                .map(|m| m.len())
                .unwrap_or(0);
            if existing_len > total_len as u64 {
                tracing::warn!(
                    domain = self.kind_name,
                    existing_bytes = existing_len,
                    new_bytes = total_len,
                    "pipeline library: skipping flush to avoid overwriting larger refused .plib on disk"
                );
                return FlushOutcome::Done;
            }
        }
        if let Err(e) = self.write_atomic_prepared(dir, prepared, d3d_blob) {
            self.dirty.store(true, Ordering::Release);
            tracing::warn!(
                domain = self.kind_name,
                error = %e,
                "pipeline library: failed to flush to disk"
            );
        } else {
            tracing::debug!(
                domain = self.kind_name,
                stored = stored_vec.len(),
                warm = if warm_stamp.is_some() {
                    warm_vec.len()
                } else {
                    0
                },
                mb = format_args!("{:.1}", total_len as f64 / 1e6),
                "pipeline library: flushed"
            );
        }
        FlushOutcome::Done
    }

    /// Under `serialize_gate.write()`: puts a library made from `backing`
    /// (the bytes `live` serialized to just now) in place of `live`, handing
    /// back the old one. `None`: `live` was replaced already or the driver
    /// refused its own bytes (the old library stays, as before a recycle).
    fn recycle_primary(
        &self,
        live: &Arc<LiveLibrary>,
        backing: &Arc<LibraryBacking>,
    ) -> Option<Arc<LiveLibrary>> {
        if !self
            .live
            .current()
            .is_some_and(|now| Arc::ptr_eq(&now, live))
        {
            return None;
        }
        let next = match remake_library(&live.lib, backing) {
            Ok(next) => next,
            Err(e) => {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        domain = self.kind_name,
                        error = %e,
                        "pipeline library: recycle refused, the live library is kept (said once)"
                    );
                }
                return None;
            }
        };
        self.live.replace(next)
    }

    /// Puts a library made again from the `.prev` file's bytes in place of
    /// the open one. Nothing is stored into it, so its bytes are the same.
    fn recycle_prev(&self) -> Option<Arc<LiveLibrary>> {
        let old = self.prev_live.current()?;
        let backing = old.backing.clone()?;
        let next = remake_library(&old.lib, &backing).ok()?;
        drop(old);
        self.prev_live.replace(next)
    }

    #[cfg(test)]
    fn write_atomic(&self, dir: &Path, encoded: &[u8]) -> std::io::Result<()> {
        self.write_atomic_with(dir, |file| file.write_all(encoded))
    }

    fn write_atomic_prepared(
        &self,
        dir: &Path,
        prepared: PreparedLibrary,
        d3d_blob: Arc<LibraryBacking>,
    ) -> std::io::Result<()> {
        self.write_atomic_with(dir, move |file| {
            let mut writer = BufWriter::with_capacity(1 << 20, file);
            writer.write_all(&prepared.header)?;
            writer.write_all(d3d_blob.d3d_blob())?;
            drop(d3d_blob);
            for entry in &prepared.sorted_stored {
                writer.write_all(entry)?;
            }
            for entry in &prepared.sorted_warm {
                writer.write_all(entry)?;
            }
            writer.flush()
        })
    }

    fn write_atomic_with(
        &self,
        dir: &Path,
        write_body: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let seq = self.write_seq.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp = dir.join(format!("{}.{pid}.{seq}.tmp", self.file_name));
        let plib = dir.join(self.file_name);
        let default_old = dir.join(format!("{}.old", self.file_name));

        let write_res = (|| -> std::io::Result<()> {
            let mut file = std::fs::File::create(&tmp)?;
            write_body(&mut file)?;
            file.sync_data()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }

        // Move any live `.plib` out of the way before swapping `.tmp` into place.
        // If `default_old` is still memory-mapped by this process from an earlier
        // flush, fall back to a unique `.old` name and track it for cleanup on Drop.
        let moved_old = if plib.exists() {
            let _ = std::fs::remove_file(&default_old);
            if std::fs::rename(&plib, &default_old).is_ok() {
                Some(default_old)
            } else {
                let unique_old = dir.join(format!("{}.{pid}.{seq}.old", self.file_name));
                std::fs::rename(&plib, &unique_old)?;
                Some(unique_old)
            }
        } else {
            None
        };

        if let Err(e) = std::fs::rename(&tmp, &plib) {
            if let Some(old) = &moved_old {
                let _ = std::fs::rename(old, &plib);
            }
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }

        if let Some(old) = moved_old
            && std::fs::remove_file(&old).is_err()
        {
            self.pending_deletes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(old);
        }
        Ok(())
    }
}

fn cleanup_stale_temps(dir: &Path, file_name: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let prefix = format!("{file_name}.");
    for entry in entries.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if name.starts_with(&prefix) && (name.ends_with(".tmp") || name.ends_with(".old")) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

pub(super) fn describe_open_error(code: HRESULT) -> &'static str {
    if code == D3D12_ERROR_DRIVER_VERSION_MISMATCH {
        "D3D12_ERROR_DRIVER_VERSION_MISMATCH"
    } else if code == D3D12_ERROR_ADAPTER_NOT_FOUND {
        "D3D12_ERROR_ADAPTER_NOT_FOUND"
    } else if code == D3D12_ERROR_INVALID_REDIST {
        "D3D12_ERROR_INVALID_REDIST"
    } else if code == E_INVALIDARG {
        "E_INVALIDARG"
    } else {
        "D3D12 CreatePipelineLibrary error"
    }
}

/// Pair of independent `compute.plib` and `graphics.plib` domains for a single
/// native Windows adapter/driver/mode directory (or `None` when identity is
/// unavailable, meaning no disk access).
pub(super) struct LibraryBackend {
    compute: Domain,
    graphics: Domain,
}

impl LibraryBackend {
    pub(super) fn new(dir: Option<PathBuf>, fixed_warm_stamp: Option<Option<[u8; 32]>>) -> Self {
        Self {
            compute: Domain::new(
                "compute",
                COMPUTE_FILE,
                dir.clone(),
                false,
                fixed_warm_stamp,
            ),
            graphics: Domain::new("graphics", GRAPHICS_FILE, dir, true, fixed_warm_stamp),
        }
    }

    pub(super) fn warm_graphics_on_disk(&self, key: &[u8; 16]) -> bool {
        self.graphics.is_warm_key(key)
    }

    pub(super) fn any_dirty(&self) -> bool {
        self.compute.is_dirty() || self.graphics.is_dirty()
    }

    pub(super) fn any_periodic_flush_due(&self, now_ms: u64) -> bool {
        self.compute.periodic_flush_due(now_ms) || self.graphics.periodic_flush_due(now_ms)
    }

    pub(super) fn flush(&self) {
        self.compute.flush();
        self.graphics.flush();
    }

    /// [`LibraryBackend::flush`] with each library taken only while `quiet()`.
    pub(super) fn flush_quiet(&self, quiet: &dyn Fn() -> bool) -> FlushOutcome {
        let compute = self.compute.flush_when(quiet);
        let graphics = self.graphics.flush_when(quiet);
        if compute == FlushOutcome::Deferred || graphics == FlushOutcome::Deferred {
            FlushOutcome::Deferred
        } else {
            FlushOutcome::Done
        }
    }

    /// The libraries whose periodic flush is due at `now_ms`, each taken
    /// only while `quiet()`.
    pub(super) fn flush_periodic(&self, now_ms: u64, quiet: &dyn Fn() -> bool) -> FlushOutcome {
        let mut outcome = FlushOutcome::Done;
        for domain in [&self.compute, &self.graphics] {
            if domain.periodic_flush_due(now_ms)
                && domain.flush_when(quiet) == FlushOutcome::Deferred
            {
                outcome = FlushOutcome::Deferred;
            }
        }
        outcome
    }

    /// Makes the stores deferred by a flush, where no flush holds a library now.
    pub(super) fn apply_deferred_stores(&self) {
        self.compute.apply_deferred_stores();
        self.graphics.apply_deferred_stores();
    }

    pub(super) fn evaluate_compaction(&self) {
        let active_compute = super::rolling::active_plib_names(super::rolling::DOMAIN_COMPUTE);
        let active_graphics = super::rolling::active_plib_names(super::rolling::DOMAIN_GRAPHICS);
        self.compute.evaluate_compaction(&active_compute);
        self.graphics.evaluate_compaction(&active_graphics);
    }

    pub(super) fn apply_compaction_on_end(&self) {
        self.compute.apply_compaction_on_end();
        self.graphics.apply_compaction_on_end();
    }
}

static BACKEND: OnceLock<Option<LibraryBackend>> = OnceLock::new();

pub(super) fn backend() -> Option<&'static LibraryBackend> {
    if !library_on() {
        return None;
    }
    let dir = super::blobs::windows_library_dir()?;
    BACKEND
        .get_or_init(|| Some(LibraryBackend::new(Some(dir), None)))
        .as_ref()
}

pub(super) fn has_stored_compute(name_id: &[u8; 16]) -> bool {
    has_stored_in_domain(false, name_id)
}

pub(super) fn has_stored_in_domain(is_graphics: bool, name_id: &[u8; 16]) -> bool {
    backend().is_some_and(|b| {
        let domain = if is_graphics { &b.graphics } else { &b.compute };
        domain.ensure_prewarmed();
        domain.has_stored(name_id)
    })
}

pub(crate) fn evaluate_compaction() {
    if let Some(Some(b)) = BACKEND.get() {
        b.evaluate_compaction();
    }
}

pub(crate) fn apply_compaction_on_end() {
    if let Some(Some(b)) = BACKEND.get() {
        b.apply_compaction_on_end();
    }
}

#[allow(dead_code)]
pub(crate) fn warm_graphics_on_disk(key: [u8; 16]) -> bool {
    backend().is_some_and(|b| b.warm_graphics_on_disk(&key))
}

pub(crate) fn any_dirty() -> bool {
    BACKEND
        .get()
        .and_then(Option::as_ref)
        .is_some_and(LibraryBackend::any_dirty)
}

pub(crate) fn any_periodic_flush_due() -> bool {
    let now_ms = crate::host::now_ms();
    BACKEND
        .get()
        .and_then(Option::as_ref)
        .is_some_and(|b| b.any_periodic_flush_due(now_ms))
}

pub(crate) fn flush() {
    if let Some(Some(b)) = BACKEND.get() {
        b.flush();
    }
}

/// The flush thread's flush of everything asked, in a quiet window only.
fn flush_in_quiet() -> FlushOutcome {
    match BACKEND.get() {
        Some(Some(b)) => b.flush_quiet(&gameplay_quiet),
        _ => FlushOutcome::Done,
    }
}

/// The flush thread's periodic flush, in a quiet window only.
fn flush_periodic_in_quiet() -> FlushOutcome {
    let now_ms = crate::host::now_ms();
    match BACKEND.get() {
        Some(Some(b)) => b.flush_periodic(now_ms, &gameplay_quiet),
        _ => FlushOutcome::Done,
    }
}

/// Makes the stores a flush deferred (the host's once-a-second sweep):
/// never waits for a flush that holds a library now.
pub(crate) fn apply_deferred_stores() {
    if let Some(Some(b)) = BACKEND.get() {
        b.apply_deferred_stores();
    }
}

/// PSOs the layer let go of since the last recycle: superseded by a
/// rolling upgrade, replaced, evicted for residency, or warmed and dropped.
/// Each is still held by the library that stored or loaded it ([`LiveSlot`]).
static LET_GO: AtomicU64 = AtomicU64::new(0);
/// `crate::host::now_ms` at the last recycle asked; 0: none yet.
static LAST_RECYCLE_MS: AtomicU64 = AtomicU64::new(0);

/// PSOs let go between two recycles in the ordinary course.
pub(super) const RECYCLE_MIN_LET_GO: u64 = 1024;
/// PSOs let go between two recycles while the card's memory is short
/// (`crate::cardmem::pressure`) or once a rolling upgrade completes.
pub(super) const RECYCLE_PRESSURE_MIN_LET_GO: u64 = 64;
/// The least time between two recycles in the ordinary course: each
/// serializes the whole library (as a periodic flush does).
pub(super) const RECYCLE_MIN_INTERVAL_MS: u64 = 60_000;
/// The least time between two recycles under pressure or when asked.
pub(super) const RECYCLE_PRESSURE_INTERVAL_MS: u64 = 15_000;

/// The layer let go of `n` PSOs: once a library recycle lets go of them
/// too, their memory on the card is freed ([`LiveSlot`]).
pub(crate) fn note_let_go(n: u64) {
    LET_GO.fetch_add(n, Ordering::Relaxed);
}

/// PSOs let go since the last recycle was asked ([`note_let_go`]), which
/// the libraries still hold (the memory log line, `crate::hostmem`).
pub(crate) fn let_go_held() -> u64 {
    LET_GO.load(Ordering::Relaxed)
}

/// Whether a recycle is due with `let_go` PSOs let go since the last one,
/// `since_ms` after it, the card's memory short (`pressure`) or a recycle
/// asked for (`urgent`, a rolling upgrade's end).
pub(super) fn recycle_due(let_go: u64, since_ms: u64, pressure: bool, urgent: bool) -> bool {
    if pressure || urgent {
        let_go >= RECYCLE_PRESSURE_MIN_LET_GO && since_ms >= RECYCLE_PRESSURE_INTERVAL_MS
    } else {
        let_go >= RECYCLE_MIN_LET_GO && since_ms >= RECYCLE_MIN_INTERVAL_MS
    }
}

/// Asks the flush thread to recycle both libraries when [`recycle_due`];
/// called once a second by the host's sweep (`urgent` false) and when a
/// rolling upgrade completes (`urgent` true).
pub(crate) fn recycle_soon(urgent: bool) {
    let Some(Some(b)) = BACKEND.get() else { return };
    let let_go = LET_GO.load(Ordering::Relaxed);
    if let_go == 0 {
        return;
    }
    let now = crate::host::now_ms();
    let last = LAST_RECYCLE_MS.load(Ordering::Relaxed);
    let since = if last == 0 {
        u64::MAX
    } else {
        now.saturating_sub(last)
    };
    let pressure = !urgent && crate::cardmem::pressure();
    if !recycle_due(let_go, since, pressure, urgent) {
        return;
    }
    LAST_RECYCLE_MS.store(now.max(1), Ordering::Relaxed);
    LET_GO.fetch_sub(let_go, Ordering::Relaxed);
    tracing::debug!(let_go, pressure, urgent, "pipeline library: recycle asked");
    b.compute.recycle_asked.store(true, Ordering::Release);
    b.graphics.recycle_asked.store(true, Ordering::Release);
    flush_soon();
}

fn any_recycle_asked() -> bool {
    BACKEND.get().and_then(Option::as_ref).is_some_and(|b| {
        b.compute.recycle_asked.load(Ordering::Acquire)
            || b.graphics.recycle_asked.load(Ordering::Acquire)
    })
}

fn enqueue_background_flush(all_domains: bool) {
    static FLUSH_ALL_REQUESTED: AtomicBool = AtomicBool::new(false);
    static SENDER: OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = OnceLock::new();
    if all_domains {
        FLUSH_ALL_REQUESTED.store(true, Ordering::Release);
    }
    let sender = SENDER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
        let spawned = std::thread::Builder::new()
            .name("larp-pipeline-library-flush".into())
            .spawn(move || {
                // SAFETY: plain priority adjustment on our own background thread.
                // `THREAD_MODE_BACKGROUND_BEGIN` lowers CPU, I/O, and memory priority
                // so multi-GB `.plib` flushes do not starve DirectStorage reads or
                // evict gameplay working set.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                }
                while rx.recv().is_ok() {
                    let mut do_all = FLUSH_ALL_REQUESTED.swap(false, Ordering::AcqRel);
                    loop {
                        // Gameplay never sees a flush: wait (here, on this
                        // thread only) for the title to stop submitting.
                        wait_for_quiet();
                        let outcome = unsafe {
                            use windows::Win32::System::Threading::*;
                            let bg =
                                SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)
                                    .is_ok();
                            let outcome = if do_all {
                                flush_in_quiet()
                            } else {
                                flush_periodic_in_quiet()
                            };
                            if bg {
                                let _ = SetThreadPriority(
                                    GetCurrentThread(),
                                    THREAD_MODE_BACKGROUND_END,
                                );
                            }
                            outcome
                        };
                        if outcome == FlushOutcome::Done {
                            break;
                        }
                        tracing::trace!("pipeline library: flush deferred, gameplay resumed");
                        do_all |= FLUSH_ALL_REQUESTED.swap(false, Ordering::AcqRel);
                    }
                }
            });
        match spawned {
            Ok(_) => Some(tx),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "pipeline library: failed to start background flush thread"
                );
                None
            }
        }
    });
    if let Some(tx) = sender {
        let _ = tx.try_send(());
    }
}

pub(crate) fn flush_soon() {
    if !any_dirty() && !any_recycle_asked() {
        return;
    }
    enqueue_background_flush(true);
}

pub(crate) fn flush_periodic_soon() {
    if !any_periodic_flush_due() {
        return;
    }
    enqueue_background_flush(false);
}

pub(super) enum LibraryOutcome {
    PassedOver,
    LoadedFromLibrary {
        pso: ID3D12PipelineState,
        elapsed: Duration,
    },
    MigratedFromBlob {
        pso: ID3D12PipelineState,
        blob_len: usize,
        elapsed: Duration,
    },
    Compiled {
        pso: ID3D12PipelineState,
        note: String,
        refused_code: Option<i32>,
        damaged_blob: bool,
        absent_blob: bool,
        elapsed: Duration,
    },
    Fallback,
}

pub(super) fn hex_utf16(id: &[u8; 16]) -> [u16; 33] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u16; 33];
    for (i, &byte) in id.iter().enumerate() {
        out[i * 2] = u16::from(HEX[usize::from(byte >> 4)]);
        out[i * 2 + 1] = u16::from(HEX[usize::from(byte & 0xf)]);
    }
    out
}

pub(super) fn migrate_on_warm() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = |name: &str| {
            std::env::var(name).is_ok_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "on" | "true" | "yes"
                )
            })
        };
        on("LARP_PRELOAD") || on("LARP_LIBRARY_MIGRATE")
    })
}

fn load_from_live(
    live: &LiveLibrary,
    name_w: &[u16; 33],
    load: &LibraryLoad<'_>,
) -> windows::core::Result<ID3D12PipelineState> {
    match load {
        LibraryLoad::Compute(_, desc) => unsafe {
            live.lib
                .LoadComputePipeline::<_, ID3D12PipelineState>(PCWSTR(name_w.as_ptr()), *desc)
        },
        LibraryLoad::Graphics(_, desc) => unsafe {
            live.lib
                .LoadGraphicsPipeline::<_, ID3D12PipelineState>(PCWSTR(name_w.as_ptr()), *desc)
        },
        LibraryLoad::Stream(_, desc) => match &live.lib1 {
            Some(lib1) => unsafe {
                lib1.LoadPipeline::<_, ID3D12PipelineState>(PCWSTR(name_w.as_ptr()), desc)
            },
            None => Err(windows::core::Error::from(E_NOINTERFACE)),
        },
    }
}

/// Attempts to load an already-cached PSO from `.plib` (primary or `.prev`) or
/// legacy `VICBLOB1` without ever compiling from scratch. Used by Layer 2
/// rolling fallback so loading an old-gen PSO is strictly O(1) (~0.2 ms) and
/// never blocks on driver compilation.
pub(super) fn try_load_existing_only(
    backend: &LibraryBackend,
    name_id: [u8; 16],
    name: &str,
    kind: &str,
    load: &LibraryLoad<'_>,
    read_legacy_blob: impl FnOnce() -> Found,
    create_with_blob: impl Fn(&[u8]) -> windows::core::Result<ID3D12PipelineState>,
) -> Option<(ID3D12PipelineState, Duration, bool)> {
    let domain = if kind == "compute" {
        &backend.compute
    } else {
        &backend.graphics
    };
    let device = match load {
        LibraryLoad::Compute(dev, _)
        | LibraryLoad::Graphics(dev, _)
        | LibraryLoad::Stream(dev, _) => *dev,
    };
    let live = domain.open(device)?;
    let name_w = hex_utf16(&name_id);
    try_load_existing_in_domain(
        domain,
        &name_id,
        name,
        || load_from_live(&live, &name_w, load).ok(),
        || {
            let prev_live = domain.open_prev(device)?;
            load_from_live(&prev_live, &name_w, load).ok()
        },
        read_legacy_blob,
        |blob| create_with_blob(blob).ok(),
    )
}

/// Lock-free read path shared by `try_load_existing_only` and unit tests.
/// Per MSDN, `ID3D12PipelineLibrary::Load*Pipeline` is 100% free-threaded (read-only)
/// and never mutates the library. Never holds `serialize_gate` or `stripes` across
/// `Load*Pipeline` / `read_legacy_blob` / `create_with_blob`, so all worker threads run
/// concurrently and never convoy-stall behind `flush()`'s `serialize_gate.write()`.
fn try_load_existing_in_domain<T>(
    domain: &Domain,
    name_id: &[u8; 16],
    name: &str,
    load_primary: impl FnOnce() -> Option<T>,
    load_prev: impl FnOnce() -> Option<T>,
    read_legacy_blob: impl FnOnce() -> Found,
    create_with_blob: impl Fn(&[u8]) -> Option<T>,
) -> Option<(T, Duration, bool)> {
    if domain.has_stored_primary(name_id) {
        let began = Instant::now();
        let _call = super::blobs::call("load", name);
        if let Some(pso) = load_primary() {
            return Some((pso, began.elapsed(), false));
        }
    }
    if domain.has_stored_prev(name_id) {
        let began = Instant::now();
        let _call = super::blobs::call("load", name);
        if let Some(pso) = load_prev() {
            // Do NOT copy stale old-gen PSOs into primary during a fallback load;
            // the new-gen PSO will be stored into primary once rolling upgrade finishes.
            return Some((pso, began.elapsed(), false));
        }
    }
    if let Found::Blob(blob) = read_legacy_blob() {
        let began = Instant::now();
        let _call = super::blobs::call("load", name);
        if let Some(pso) = create_with_blob(&blob) {
            return Some((pso, began.elapsed(), true));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_with_library(
    backend: &LibraryBackend,
    name_id: [u8; 16],
    name: &str,
    kind: &str,
    load: &LibraryLoad<'_>,
    warming: bool,
    pending_key: Option<[u8; 16]>,
    read_legacy_blob: impl FnOnce() -> Found,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<LibraryOutcome> {
    let domain = if kind == "compute" {
        &backend.compute
    } else {
        &backend.graphics
    };
    let device = match load {
        LibraryLoad::Compute(dev, _)
        | LibraryLoad::Graphics(dev, _)
        | LibraryLoad::Stream(dev, _) => *dev,
    };
    let Some(live) = domain.open(device) else {
        return Ok(LibraryOutcome::Fallback);
    };

    if warming && (super::ram_fix_enabled() || kind != "compute") && domain.has_stored(&name_id) {
        if let Some(pk) = pending_key {
            domain.record_warm_key(pk);
        }
        return Ok(LibraryOutcome::PassedOver);
    }

    // Per MSDN, `Load*Pipeline` and `Create*PipelineState` are free-threaded; only
    // `store_pipeline()` mutates the library and acquires `serialize_gate.read()` + stripe
    // briefly (~5 us) after the PSO is already loaded/compiled.
    let name_w = hex_utf16(&name_id);

    if domain.has_stored_primary(&name_id) {
        let began = Instant::now();
        let loaded = {
            let _call = super::blobs::call("load", name);
            load_from_live(&live, &name_w, load)
        };
        match loaded {
            Ok(pso) => {
                if let Some(pk) = pending_key {
                    domain.record_warm_key(pk);
                }
                return Ok(LibraryOutcome::LoadedFromLibrary {
                    pso,
                    elapsed: began.elapsed(),
                });
            }
            Err(e) => {
                if matches!(load, LibraryLoad::Stream(..)) && live.lib1.is_none() {
                    return Ok(LibraryOutcome::Fallback);
                }
                tracing::debug!(
                    domain = domain.kind_name,
                    name,
                    error = %e,
                    "pipeline library: Load*Pipeline missed, recreating"
                );
            }
        }
    } else if domain.has_stored_prev(&name_id)
        && let Some(prev_live) = domain.open_prev(device)
    {
        let began = Instant::now();
        let loaded = {
            let _call = super::blobs::call("load", name);
            load_from_live(&prev_live, &name_w, load)
        };
        match loaded {
            Ok(pso) => {
                // Lazily migrate live entry from `.prev.plib` into compact primary `.plib`.
                store_pipeline(&name_id, &name_w, &pso, domain, pending_key);
                return Ok(LibraryOutcome::LoadedFromLibrary {
                    pso,
                    elapsed: began.elapsed(),
                });
            }
            Err(e) => {
                tracing::debug!(
                    domain = domain.kind_name,
                    name,
                    error = %e,
                    "pipeline library: prev Load*Pipeline missed, recreating"
                );
            }
        }
    } else if matches!(load, LibraryLoad::Stream(..)) && live.lib1.is_none() {
        return Ok(LibraryOutcome::Fallback);
    }

    let (refused_code, note, damaged_blob, absent_blob) = match read_legacy_blob() {
        Found::Blob(blob) => {
            let began = Instant::now();
            let made = {
                let _call = super::blobs::call("load", name);
                create(Some(&blob))
            };
            match made {
                Ok(pso) => {
                    store_pipeline(&name_id, &name_w, &pso, domain, pending_key);
                    return Ok(LibraryOutcome::MigratedFromBlob {
                        pso,
                        blob_len: blob.len(),
                        elapsed: began.elapsed(),
                    });
                }
                Err(e) => (
                    Some(e.code().0),
                    format!("its blob refused: {e}"),
                    false,
                    false,
                ),
            }
        }
        Found::Damaged => (None, "its blob damaged".to_owned(), true, false),
        Found::Absent => (None, "no blob".to_owned(), false, true),
    };

    let began = Instant::now();
    let pso = {
        let _call = super::blobs::call("make", name);
        create(None)?
    };
    let elapsed = began.elapsed();
    store_pipeline(&name_id, &name_w, &pso, domain, pending_key);
    Ok(LibraryOutcome::Compiled {
        pso,
        note,
        refused_code,
        damaged_blob,
        absent_blob,
        elapsed,
    })
}

fn store_pipeline(
    name_id: &[u8; 16],
    name_w: &[u16; 33],
    pso: &ID3D12PipelineState,
    domain: &Domain,
    pending_key: Option<[u8; 16]>,
) {
    // Hold `serialize_gate.read()` (excluding `Serialize()`) and the per-stripe lock
    // (deduplicating concurrent stores of the same key) ONLY for this ~5 us `StorePipeline`
    // call — never across `Load*Pipeline` or driver compilation. Never WAIT for the gate:
    // a flush holds it for the whole `Serialize()` (and a recycle's remake), and the
    // thread storing may be the title's, making a pipeline its draw waits for. The PSO
    // is already made; its store is deferred until the flush lets go.
    let gate = match domain.serialize_gate.try_read() {
        Ok(gate) => gate,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            domain.defer_store(*name_id, pso.clone(), pending_key);
            return;
        }
    };
    let stored = store_now(name_id, name_w, pso, domain);
    drop(gate);
    if stored && let Some(pk) = pending_key {
        domain.record_warm_key(pk);
    }
    if domain.has_deferred.load(Ordering::Acquire) {
        domain.apply_deferred_stores();
    }
}

/// `StorePipeline` into the library live now; the caller holds `serialize_gate.read()`.
fn store_now(
    name_id: &[u8; 16],
    name_w: &[u16; 33],
    pso: &ID3D12PipelineState,
    domain: &Domain,
) -> bool {
    let _stripe = domain.stripes[usize::from(name_id[0])]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if domain.has_stored_primary(name_id) {
        return true;
    }
    // The library live now, not the one the caller loaded with: a recycle
    // puts a new one in place under `serialize_gate.write()`, and a store
    // into the old one after that would be recorded but never serialized.
    let Some(live) = domain.live.current() else {
        return false;
    };
    // SAFETY: `name_w` is NUL-terminated UTF-16 and `pso` is a live COM object.
    match unsafe { live.lib.StorePipeline(PCWSTR(name_w.as_ptr()), pso) } {
        Ok(()) => {
            domain.record_stored(*name_id);
            true
        }
        Err(e) if e.code() == HRESULT::from(ERROR_ALREADY_EXISTS) => {
            domain.record_stored(*name_id);
            true
        }
        Err(e) if e.code() == E_INVALIDARG => {
            tracing::trace!(
                domain = domain.kind_name,
                error = %e,
                "pipeline library: StorePipeline returned E_INVALIDARG"
            );
            domain.has_stored(name_id)
        }
        Err(e) => {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    domain = domain.kind_name,
                    error = %e,
                    "pipeline library: StorePipeline failed"
                );
            }
            false
        }
    }
}
