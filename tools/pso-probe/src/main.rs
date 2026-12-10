//! pso-probe: does the host driver honour larp's cached pipeline blobs?
//!
//! Reads a probe pack that larp writes with `LARP_PSO_PROBE_DIR` (each
//! record: a pipeline's root signature, its subobjects with the translated
//! shaders' code, and the cached blob larp handed the driver), then makes
//! every pipeline in one of these modes and prints a CSV line per pipeline:
//!
//! - `caps`: the adapter, its driver and the device's shader cache support.
//! - `noblob`: created without a cached blob.
//! - `blob`: created with larp's blob (`D3D12_CACHED_PIPELINE_STATE`).
//! - `libstore <file>`: created with larp's blob, stored in an
//!   `ID3D12PipelineLibrary` and the library serialized to `<file>`.
//! - `libload <file>`: each pipeline loaded from the library in `<file>`.
//!
//! Options: `--repeat` makes each pipeline a second time in the same
//! process (the driver's in-memory cache); `--nodisk` first asks the
//! runtime to switch the driver's own disk cache off for this process
//! (`ShaderCacheControl`, needs Windows developer mode; its result is
//! printed); `--limit N`; `--only compute|graphics|mesh`.
//!
//! The driver keys its own disk cache by the executable, so a copy of this
//! program under a new name starts with a cold driver cache.

mod samplertest;

use std::time::Instant;

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1};
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
use windows::Win32::System::Threading::GetCurrentProcess;
use windows::core::{HSTRING, Interface, PCSTR};

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: u32 = 620;

#[repr(transparent)]
pub struct SdkPath(*const u8);
// SAFETY: it points to a constant.
unsafe impl Sync for SdkPath {}

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr().cast());

const MAGIC: &[u8; 8] = b"LPPROBE1";

/// One subobject as the pack holds it.
struct Sub {
    kind: i32,
    data: Vec<u8>,
}

struct Record {
    kind: u8,
    name: String,
    root: Vec<u8>,
    blob: Vec<u8>,
    subs: Vec<Sub>,
}

const KINDS: [&str; 4] = ["compute", "graphics", "mesh", "graphics-bounds"];

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn bytes32(&mut self) -> Option<Vec<u8>> {
        let n = self.u32()? as usize;
        Some(self.take(n)?.to_vec())
    }
}

fn read_pack(path: &str) -> Vec<Record> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("reading {path}: {e}"));
    assert!(bytes.starts_with(MAGIC), "{path} is not a probe pack");
    let mut r = Reader(&bytes[MAGIC.len()..]);
    let mut out = Vec::new();
    while let Some(body) = r.bytes32() {
        let parse = || -> Option<Record> {
            let mut b = Reader(&body);
            let kind = b.u8()?;
            let n = b.u16()? as usize;
            let name = String::from_utf8_lossy(b.take(n)?).into_owned();
            let root = b.bytes32()?;
            let blob = b.bytes32()?;
            let count = b.u32()?;
            let mut subs = Vec::new();
            for _ in 0..count {
                let kind = b.u32()? as i32;
                let data = b.bytes32()?;
                subs.push(Sub { kind, data });
            }
            Some(Record { kind, name, root, blob, subs })
        };
        match parse() {
            Some(rec) => out.push(rec),
            None => break,
        }
    }
    out
}

fn is_shader(kind: i32) -> bool {
    [
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
    ]
    .iter()
    .any(|k| k.0 == kind)
}

/// A pipeline state stream built from a record, and what its pointers
/// point at (kept alive with it).
struct Stream {
    words: Vec<u64>,
    len: usize,
    _names: Vec<std::ffi::CString>,
    _elements: Vec<Vec<D3D12_INPUT_ELEMENT_DESC>>,
}

impl Stream {
    fn desc(&mut self) -> D3D12_PIPELINE_STATE_STREAM_DESC {
        D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: self.len,
            pPipelineStateSubobjectStream: self.words.as_mut_ptr().cast(),
        }
    }
}

struct StreamOpts {
    no_topo: bool,
    with_empty_as: bool,
    node_mask: bool,
}

fn build_stream(rec: &Record, root: &ID3D12RootSignature, cached: Option<&[u8]>, opts: &StreamOpts) -> Stream {
    let mut bytes: Vec<u8> = Vec::new();
    let mut names = Vec::new();
    let mut elements = Vec::new();
    let put = |bytes: &mut Vec<u8>, kind: i32, align: usize, payload: &[u8]| {
        while bytes.len() % 8 != 0 {
            bytes.push(0);
        }
        bytes.extend_from_slice(&kind.to_le_bytes());
        while bytes.len() % align != 0 {
            bytes.push(0);
        }
        bytes.extend_from_slice(payload);
    };
    let ptr_bytes = |p: *const std::ffi::c_void| (p as usize as u64).to_le_bytes();
    let mut has_as = false;
    for s in &rec.subs {
        if opts.no_topo && s.kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0 {
            continue;
        }
        if s.kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 {
            has_as = true;
        }
        if s.kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE.0 {
            put(&mut bytes, s.kind, 8, &ptr_bytes(root.as_raw()));
        } else if is_shader(s.kind) {
            let mut p = Vec::new();
            p.extend_from_slice(&ptr_bytes(s.data.as_ptr().cast()));
            p.extend_from_slice(&(s.data.len() as u64).to_le_bytes());
            put(&mut bytes, s.kind, 8, &p);
        } else if s.kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 {
            let mut r = Reader(&s.data);
            let n = r.u32().unwrap_or(0);
            let mut el = Vec::new();
            for _ in 0..n {
                let len = r.u32().unwrap() as usize;
                let name = std::ffi::CString::new(r.take(len).unwrap().to_vec()).unwrap();
                let f: Vec<u32> = (0..6).map(|_| r.u32().unwrap()).collect();
                el.push(D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(name.as_ptr().cast()),
                    SemanticIndex: f[0],
                    Format: DXGI_FORMAT(f[1] as i32),
                    InputSlot: f[2],
                    AlignedByteOffset: f[3],
                    InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                    InstanceDataStepRate: f[5],
                });
                names.push(name);
            }
            let mut p = Vec::new();
            p.extend_from_slice(&ptr_bytes(el.as_ptr().cast()));
            p.extend_from_slice(&(el.len() as u32).to_le_bytes());
            p.extend_from_slice(&[0; 4]);
            put(&mut bytes, s.kind, 8, &p);
            elements.push(el);
        } else {
            put(&mut bytes, s.kind, 4, &s.data);
        }
    }
    if opts.with_empty_as && !has_as {
        put(&mut bytes, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0, 8, &[0u8; 16]);
    }
    if opts.node_mask {
        put(&mut bytes, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK.0, 4, &0u32.to_le_bytes());
        put(&mut bytes, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS.0, 4, &0u32.to_le_bytes());
    }
    if let Some(blob) = cached {
        let mut p = Vec::new();
        p.extend_from_slice(&ptr_bytes(blob.as_ptr().cast()));
        p.extend_from_slice(&(blob.len() as u64).to_le_bytes());
        put(&mut bytes, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO.0, 8, &p);
    }
    while bytes.len() % 8 != 0 {
        bytes.push(0);
    }
    let len = bytes.len();
    let words = bytes.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    Stream { words, len, _names: names, _elements: elements }
}

fn private_bytes() -> u64 {
    let mut c = PROCESS_MEMORY_COUNTERS_EX::default();
    // SAFETY: a counters struct of its own size.
    unsafe {
        let _ = GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&raw mut c).cast(),
            size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        );
    }
    c.PrivateUsage as u64
}

fn hr_of<T>(r: &windows::core::Result<T>) -> String {
    match r {
        Ok(_) => "0".into(),
        Err(e) => format!("{:#010x}", e.code().0 as u32),
    }
}

fn adapter() -> Option<IDXGIAdapter1> {
    // SAFETY: plain DXGI calls.
    unsafe {
        let f: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        f.EnumAdapters1(0).ok()
    }
}

fn caps(device: &ID3D12Device) {
    if let Some(a) = adapter() {
        // SAFETY: plain DXGI calls.
        unsafe {
            if let Ok(d) = a.GetDesc1() {
                let n = String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_owned();
                println!("adapter,{n},vendor {:#x},device {:#x}", d.VendorId, d.DeviceId);
            }
            if let Ok(v) = a.CheckInterfaceSupport(&windows::Win32::Graphics::Dxgi::IDXGIDevice::IID) {
                let v = v as u64;
                println!(
                    "umd version,{}.{}.{}.{}",
                    v >> 48,
                    (v >> 32) & 0xffff,
                    (v >> 16) & 0xffff,
                    v & 0xffff
                );
            }
        }
    }
    let mut sc = D3D12_FEATURE_DATA_SHADER_CACHE::default();
    // SAFETY: the struct of the feature asked.
    let r = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_CACHE,
            (&raw mut sc).cast(),
            size_of::<D3D12_FEATURE_DATA_SHADER_CACHE>() as u32,
        )
    };
    let flags = sc.SupportFlags.0;
    let names = [
        (D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO.0, "SINGLE_PSO"),
        (D3D12_SHADER_CACHE_SUPPORT_LIBRARY.0, "LIBRARY"),
        (D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_INPROC_CACHE.0, "AUTOMATIC_INPROC_CACHE"),
        (D3D12_SHADER_CACHE_SUPPORT_AUTOMATIC_DISK_CACHE.0, "AUTOMATIC_DISK_CACHE"),
        (D3D12_SHADER_CACHE_SUPPORT_DRIVER_MANAGED_CACHE.0, "DRIVER_MANAGED_CACHE"),
        (D3D12_SHADER_CACHE_SUPPORT_SHADER_CONTROL_CLEAR.0, "SHADER_CONTROL_CLEAR"),
        (D3D12_SHADER_CACHE_SUPPORT_SHADER_SESSION_DELETE.0, "SHADER_SESSION_DELETE"),
    ];
    let set: Vec<&str> = names.iter().filter(|(b, _)| flags & b != 0).map(|(_, n)| *n).collect();
    println!("shader cache support,{},{:#x},{}", hr_of(&r), flags, set.join("|"));
}

fn no_disk(device: &ID3D12Device) {
    let r = device.cast::<ID3D12Device9>().and_then(|d9| unsafe {
        d9.ShaderCacheControl(
            D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED | D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER,
            D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE,
        )
    });
    println!("disable driver disk cache,{}", hr_of(&r));
}

/// A new, empty pipeline library (a null blob, which the binding's slice
/// form cannot pass).
fn empty_library(device: &ID3D12Device) -> ID3D12PipelineLibrary1 {
    let d1: ID3D12Device1 = device.cast().expect("ID3D12Device1");
    let mut out = std::ptr::null_mut();
    // SAFETY: a null blob of size 0 asks for an empty library.
    unsafe {
        (Interface::vtable(&d1).CreatePipelineLibrary)(
            Interface::as_raw(&d1),
            std::ptr::null(),
            0,
            &ID3D12PipelineLibrary1::IID,
            &mut out,
        )
        .ok()
        .expect("CreatePipelineLibrary");
        ID3D12PipelineLibrary1::from_raw(out)
    }
}

/// Takes `n` of the driver's static sampler slots before any pipeline: a
/// root signature of `n` samplers no title sampler has (odd LOD biases), so
/// every later static sampler lands `n` slots further than in a run without.
fn perturb(device: &ID3D12Device, n: u32) -> Option<ID3D12RootSignature> {
    let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = (0..n)
        .map(|i| D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MipLODBias: 0.123 + i as f32 * 0.01,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
            MinLOD: 0.0,
            MaxLOD: 1000.0,
            ShaderRegister: i,
            RegisterSpace: 77,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        })
        .collect();
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumStaticSamplers: n,
                pStaticSamplers: samplers.as_ptr(),
                ..Default::default()
            },
        },
    };
    let mut blob = None;
    // SAFETY: a description of live samplers.
    unsafe {
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).ok()?;
        let blob = blob?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let r = device.CreateRootSignature(0, bytes).ok();
        println!("perturbed static sampler slots,{n},{}", r.is_some());
        r
    }
}

fn write_pack(path: &str, records: &[Record]) {
    let mut out = MAGIC.to_vec();
    for r in records {
        let mut b = vec![r.kind];
        b.extend_from_slice(&(r.name.len() as u16).to_le_bytes());
        b.extend_from_slice(r.name.as_bytes());
        for v in [&r.root, &r.blob] {
            b.extend_from_slice(&(v.len() as u32).to_le_bytes());
            b.extend_from_slice(v);
        }
        b.extend_from_slice(&(r.subs.len() as u32).to_le_bytes());
        for s in &r.subs {
            b.extend_from_slice(&s.kind.to_le_bytes());
            b.extend_from_slice(&(s.data.len() as u32).to_le_bytes());
            b.extend_from_slice(&s.data);
        }
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(&b);
    }
    std::fs::write(path, out).expect("writing the pack");
}

fn read_aligned_128(path: &str) -> &'static [u8] {
    let raw = std::fs::read(path).expect("reading the library");
    let len = raw.len();
    if len == 0 {
        return &[];
    }
    let layout = std::alloc::Layout::from_size_align(len, 128).expect("aligned layout");
    // SAFETY: leaked read-only buffer kept alive for the ID3D12PipelineLibrary1's lifetime.
    let ptr = unsafe { std::alloc::alloc(layout) };
    assert!(!ptr.is_null(), "allocating aligned library buffer");
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), ptr, len);
        std::slice::from_raw_parts(ptr, len)
    }
}

fn fnv1a64(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for p in parts {
        for &b in *p {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "pso-probe <pack> caps|samplertest write|read <dir>|noblob|blob|capture <outpack>|libstore <file>|libload <file> [--repeat] [--nodisk] [--drop] [--noblob] [--fromblob] [--no-topo] [--with-empty-as] [--node-mask] [--perturb N] [--reverse] [--limit N] [--only KIND]";
    let (Some(pack), Some(mode)) = (args.get(1), args.get(2)) else {
        eprintln!("{usage}");
        std::process::exit(2);
    };
    let lib_file = matches!(mode.as_str(), "libstore" | "libload" | "capture").then(|| args.get(3).cloned().expect(usage));
    let flag = |f: &str| args.iter().any(|a| a == f);
    let value = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let limit: usize = value("--limit").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let only = value("--only");
    let drop_pso = flag("--drop");
    let opts = StreamOpts {
        no_topo: flag("--no-topo"),
        with_empty_as: flag("--with-empty-as"),
        node_mask: flag("--node-mask"),
    };

    let mut dev: Option<ID3D12Device> = None;
    // SAFETY: the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.expect("D3D12CreateDevice");
    let device = dev.expect("a device");
    let exe = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default();
    println!("exe,{exe},tag={}", option_env!("PSO_PROBE_TAG").unwrap_or("default"));
    caps(&device);
    if flag("--nodisk") {
        no_disk(&device);
    }
    if mode == "caps" {
        return;
    }
    if mode == "samplertest" {
        let slots = value("--perturb").and_then(|n| n.parse().ok()).and_then(|n| perturb(&device, n));
        let rest: Vec<String> = args[3..].iter().take_while(|a| !a.starts_with("--")).cloned().collect();
        samplertest::run(&device, &rest, slots);
        return;
    }
    if mode == "par" {
        par(&device, pack, only.as_deref(), limit, &opts, value("--threads"), value("--shard"));
        return;
    }
    let device2: ID3D12Device2 = device.cast().expect("ID3D12Device2");

    let _slots = value("--perturb").and_then(|n| n.parse().ok()).and_then(|n| perturb(&device, n));
    let mut records: Vec<Record> = read_pack(pack)
        .into_iter()
        .filter(|r| only.as_deref().is_none_or(|o| KINDS.get(r.kind as usize) == Some(&o)))
        .take(limit)
        .collect();
    if flag("--reverse") {
        records.reverse();
    }
    println!("records,{}", records.len());
    let mut captured: Vec<Vec<u8>> = vec![Vec::new(); records.len()];

    let library: Option<ID3D12PipelineLibrary1> = match mode.as_str() {
        "libstore" => Some(empty_library(&device)),
        "libload" => {
            let file = lib_file.as_ref().unwrap();
            let bytes = read_aligned_128(file);
            let t = Instant::now();
            let lib = unsafe { device.cast::<ID3D12Device1>().unwrap().CreatePipelineLibrary::<ID3D12PipelineLibrary1>(bytes) };
            println!("library opened,{},{:.2} ms,{} MB", hr_of(&lib), t.elapsed().as_secs_f64() * 1e3, bytes.len() / 1_000_000);
            Some(lib.expect("CreatePipelineLibrary"))
        }
        _ => None,
    };

    println!("i,kind,mode,pass,hr,ms,private_kb,blob_kb,name");
    let started_private = private_bytes();
    let mut kept = Vec::new();
    let (mut ok, mut total_ms) = (0usize, 0f64);
    let mut seen_s0_root = std::collections::HashSet::<u64>::new();
    let mut seen_ps_root = std::collections::HashSet::<u64>::new();
    let mut first_s0_ms = Vec::<f64>::new();
    let mut seen_s0_new_ps_ms = Vec::<f64>::new();
    let mut seen_both_ms = Vec::<f64>::new();
    for (i, rec) in records.iter().enumerate() {
        // SAFETY: a serialized root signature from the same host.
        let root: ID3D12RootSignature = match unsafe { device.CreateRootSignature(0, &rec.root) } {
            Ok(r) => r,
            Err(e) => {
                println!("{i},{},{mode},1,{:#010x},0,0,0,{} (root signature)", KINDS[rec.kind as usize % 4], e.code().0 as u32, rec.name);
                continue;
            }
        };
        let s0 = rec.subs.iter().find(|s| {
            s.kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0
                || s.kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS.0
                || s.kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0
        }).map(|s| s.data.as_slice()).unwrap_or(&[]);
        let ps = rec.subs.iter().find(|s| s.kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0)
            .map(|s| s.data.as_slice()).unwrap_or(&[]);
        let s0_key = fnv1a64(&[s0, &rec.root]);
        let ps_key = fnv1a64(&[ps, &rec.root]);
        let s0_was_seen = seen_s0_root.contains(&s0_key);
        let ps_was_seen = ps.is_empty() || seen_ps_root.contains(&ps_key);
        let passes = if flag("--repeat") { 2 } else { 1 };
        for pass in 1..=passes {
            let with_blob = mode == "blob"
                || (mode == "libstore" && !flag("--noblob"))
                || (mode == "capture" && flag("--fromblob"));
            let cached = with_blob.then_some(&rec.blob[..]).filter(|b| !b.is_empty());
            let mut stream = build_stream(rec, &root, cached, &opts);
            let desc = stream.desc();
            let wide = HSTRING::from(rec.name.as_str());
            let before = private_bytes();
            let t = Instant::now();
            let made: windows::core::Result<ID3D12PipelineState> = match (mode.as_str(), &library) {
                ("libload", Some(lib)) => unsafe { lib.LoadPipeline(&wide, &desc) },
                _ => unsafe { device2.CreatePipelineState(&desc) },
            };
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let kb = (private_bytes() as i64 - before as i64) / 1024;
            println!(
                "{i},{},{mode},{pass},{},{ms:.2},{kb},{},{}",
                KINDS[rec.kind as usize % 4],
                hr_of(&made),
                rec.blob.len() / 1024,
                rec.name
            );
            if let Ok(pso) = made {
                if pass == 1 {
                    ok += 1;
                    total_ms += ms;
                    if !s0_was_seen {
                        first_s0_ms.push(ms);
                    } else if !ps_was_seen {
                        seen_s0_new_ps_ms.push(ms);
                    } else {
                        seen_both_ms.push(ms);
                    }
                    seen_s0_root.insert(s0_key);
                    if !ps.is_empty() {
                        seen_ps_root.insert(ps_key);
                    }
                }
                if mode == "capture" && pass == 1 {
                    if let Ok(b) = unsafe { pso.GetCachedBlob() } {
                        captured[i] = unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) }.to_vec();
                    }
                }
                if let (Some(lib), "libstore", 1) = (&library, mode.as_str(), pass) {
                    if let Err(e) = unsafe { lib.StorePipeline(&wide, &pso) } {
                        println!("{i},store,{:#010x}", e.code().0 as u32);
                    }
                }
                if !drop_pso {
                    kept.push(pso);
                }
            }
        }
    }
    let mean = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    let maxv = |v: &[f64]| v.iter().copied().fold(0.0f64, f64::max);
    let private_mb = (private_bytes() as i64 - started_private as i64) as f64 / 1e6;
    println!(
        "summary,{mode},made {ok} of {},mean {:.2} ms,private +{private_mb:.1} MB,{:.3} MB per pipeline kept",
        records.len(),
        if ok > 0 { total_ms / ok as f64 } else { 0.0 },
        if kept.is_empty() { 0.0 } else { private_mb / kept.len() as f64 }
    );
    println!(
        "breakdown,{mode},first_s0={} mean {:.2} ms max {:.2} ms,seen_s0_new_ps={} mean {:.2} ms max {:.2} ms,seen_both={} mean {:.2} ms",
        first_s0_ms.len(), mean(&first_s0_ms), maxv(&first_s0_ms),
        seen_s0_new_ps_ms.len(), mean(&seen_s0_new_ps_ms), maxv(&seen_s0_new_ps_ms),
        seen_both_ms.len(), mean(&seen_both_ms),
    );
    if mode == "capture" {
        let out: Vec<Record> = records
            .into_iter()
            .zip(captured)
            .map(|(mut r, b)| {
                r.blob = b;
                r
            })
            .collect();
        write_pack(lib_file.as_ref().unwrap(), &out);
        println!("pack written,{}", lib_file.unwrap());
        return;
    }
    if let (Some(lib), "libstore") = (&library, mode.as_str()) {
        let size = unsafe { lib.GetSerializedSize() };
        let mut buf = vec![0u8; size];
        let t = Instant::now();
        let r = unsafe { lib.Serialize(&mut buf) };
        println!("library serialized,{},{:.1} ms,{} MB", hr_of(&r), t.elapsed().as_secs_f64() * 1e3, size / 1_000_000);
        std::fs::write(lib_file.unwrap(), &buf).expect("writing the library");
    }
}

struct Shared<T>(T);
// SAFETY: D3D12 devices are free-threaded.
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

/// Whether the driver makes pipelines side by side in one process: every
/// record compiled without a blob by `threads` threads pulling from one
/// queue, `shard` k/n keeping every n-th record from the k-th (for one
/// process of n). Prints per-pipeline times, then the wall time and the sum.
fn par(
    device: &ID3D12Device,
    pack: &str,
    only: Option<&str>,
    limit: usize,
    opts: &StreamOpts,
    threads: Option<String>,
    shard: Option<String>,
) {
    let threads: usize = threads.and_then(|t| t.parse().ok()).unwrap_or(1).max(1);
    let (k, n) = shard
        .and_then(|s| s.split_once('/').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))))
        .unwrap_or((0, 1));
    let records: Vec<Record> = read_pack(pack)
        .into_iter()
        .filter(|r| only.is_none_or(|o| KINDS.get(r.kind as usize) == Some(&o)))
        .take(limit)
        .enumerate()
        .filter(|(i, _)| i % n == k)
        .map(|(_, r)| r)
        .collect();
    println!("records,{},threads,{threads},shard,{k}/{n}", records.len());
    println!("i,kind,thread,hr,ms,name");
    let device2: Shared<ID3D12Device2> = Shared(device.cast().expect("ID3D12Device2"));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(Vec::<(usize, usize, String, f64)>::new());
    let began = Instant::now();
    std::thread::scope(|s| {
        for t in 0..threads {
            let (device2, next, rows, records) = (&device2, &next, &rows, &records);
            s.spawn(move || {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(rec) = records.get(i) else { break };
                    let t0 = Instant::now();
                    // SAFETY: a serialized root signature from the same host.
                    let hr = match unsafe { device2.0.CreateRootSignature::<ID3D12RootSignature>(0, &rec.root) } {
                        Ok(root) => {
                            let mut stream = build_stream(rec, &root, None, opts);
                            let desc = stream.desc();
                            let made: windows::core::Result<ID3D12PipelineState> =
                                unsafe { device2.0.CreatePipelineState(&desc) };
                            hr_of(&made)
                        }
                        Err(e) => format!("{:#010x} (root)", e.code().0 as u32),
                    };
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    rows.lock().unwrap().push((i, t, hr, ms));
                }
            });
        }
    });
    let wall = began.elapsed().as_secs_f64() * 1e3;
    let rows = rows.into_inner().unwrap();
    let mut sum = 0.0;
    let mut ok = 0;
    for (i, t, hr, ms) in &rows {
        let rec = &records[*i];
        println!("{i},{},{t},{hr},{ms:.2},{}", KINDS[rec.kind as usize % 4], rec.name);
        sum += ms;
        ok += usize::from(hr == "0");
    }
    println!(
        "summary,par,made {ok} of {},threads {threads},wall {wall:.0} ms,sum {sum:.0} ms,parallelism {:.2}",
        rows.len(),
        sum / wall.max(1.0)
    );
}
