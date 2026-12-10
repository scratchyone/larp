//! bw-oracle: certifies, on the machine's own GPU and driver, whether a native
//! hardware operation gives exactly the bits of the emulation larp-shader emits
//! today for a console operation. Headless (no window), compute queue only.
//!
//! Tests:
//! - f16: every one of the 2^32 f32 bit patterns through the native f32 -> f16
//!   conversions (DXIL legacy f32tof16, and a native 16-bit `(half)` cast),
//!   against the console narrowing (lower.rs `f16_bits`, to nearest even and
//!   toward zero), with and without a NaN fix-up.
//! - minmax: FMax/FMin against lower.rs `max_min` (which orders -0 below +0) on
//!   all pairs of special values, in ten code contexts.
//! - fmt: every code of each typed buffer format through the host's format unit,
//!   against the console decode (lower.rs `format_load`: normalized codes give
//!   the float nearest the exact quotient).
//!
//! Usage: bw-oracle [report-path]

use std::ffi::c_void;
use std::fmt::Write as _;
use std::mem::ManuallyDrop;
use std::time::Instant;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::{Interface, Result};

static F16_LEGACY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/f16_legacy.dxil"));
static F16_HALF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/f16_half.dxil"));
static MINMAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/minmax.dxil"));
static FMT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fmt.dxil"));
static MED3: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/med3.dxil"));
static H2F: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/h2f.dxil"));
const MED3_CTX: [&str; 7] = ["(0,1)", "(1,0)", "(-1,1)", "(-0,1)", "(0,-0)", "(0.5,2)", "(-65504,65504)"];

const NCLASS: usize = 8;
const NLOG: usize = 16;
const LOG_BASE: usize = 1024;
const F16_OUT: usize = LOG_BASE + 9 * (4 + NLOG * 12);
const CLASSES: [&str; 7] = ["zero", "f32-denormal", "f16-denormal-range", "f16-normal-range", "overflow", "infinity", "nan"];
const F16_CMPS: [&str; 9] = [
    "legacy f32tof16 vs console RTZ",
    "legacy f32tof16 vs console RNE",
    "legacy f32tof16 + NaN/inf/overflow fix (rtz_full) vs console RTZ",
    "RNE built from legacy f32tof16 + exact neighbour compare (rne_from_rtz) vs console RNE",
    "decomp/base F16_HW_NEAREST form ((|x|+c)-c, then legacy f32tof16) vs console RNE",
    "native (half) cast vs console RNE",
    "native (half) cast vs console RTZ",
    "native (half) cast + NaN fix vs console RNE",
    "native (half) cast + NaN fix vs console RTZ",
];
const MINMAX_CTX: [&str; 10] = [
    "max(a,b)",
    "min(a,b)",
    "max(a,+0 imm)",
    "max(a,-0 imm)",
    "min(a,+0 imm)",
    "min(a,-0 imm)",
    "max(max(a,b),c)",
    "min(min(a,b),c)",
    "saturate(max(a,b))",
    "min(max(a,b),c)",
];

struct Gpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_value: u64,
}

fn heap(kind: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: kind, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() }
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    }
}

impl Gpu {
    fn buffer(&self, size: usize, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS) -> Result<ID3D12Resource> {
        let mut r: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(&heap(kind), D3D12_HEAP_FLAG_NONE, &buffer_desc(size as u64, flags), state, None, &mut r)?;
        }
        Ok(r.unwrap())
    }

    fn uav_buffer(&self, size: usize) -> Result<ID3D12Resource> {
        self.buffer(size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    }

    /// Records with `f` into the list, runs it, and waits for it.
    fn run(&mut self, f: impl FnOnce(&ID3D12GraphicsCommandList) -> Result<()>) -> Result<()> {
        unsafe {
            self.alloc.Reset()?;
            self.list.Reset(&self.alloc, None)?;
            f(&self.list)?;
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>()?)]);
            self.fence_value += 1;
            self.queue.Signal(&self.fence, self.fence_value)?;
            self.fence.SetEventOnCompletion(self.fence_value, HANDLE::default())?;
            if let Err(e) = self.device.GetDeviceRemovedReason() {
                return Err(e);
            }
        }
        Ok(())
    }

    /// A default-heap buffer holding `data`.
    fn upload(&mut self, data: &[u8], flags: D3D12_RESOURCE_FLAGS) -> Result<ID3D12Resource> {
        let up = self.buffer(data.len(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE)?;
        unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), p as *mut u8, data.len());
            up.Unmap(0, None);
        }
        let dst = self.buffer(data.len(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, flags)?;
        let (d, u) = (dst.clone(), up.clone());
        self.run(|l| unsafe {
            l.CopyBufferRegion(&d, 0, &u, 0, data.len() as u64);
            Ok(())
        })?;
        Ok(dst)
    }

    fn readback(&mut self, src: &ID3D12Resource, size: usize) -> Result<Vec<u8>> {
        let rb = self.buffer(size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE)?;
        let (r, s) = (rb.clone(), src.clone());
        self.run(|l| unsafe {
            l.CopyBufferRegion(&r, 0, &s, 0, size as u64);
            Ok(())
        })?;
        let mut out = vec![0u8; size];
        unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p))?;
            std::ptr::copy_nonoverlapping(p as *const u8, out.as_mut_ptr(), size);
            rb.Unmap(0, None);
        }
        Ok(out)
    }

    fn pipeline(&self, dxil: &[u8]) -> Result<(ID3D12RootSignature, ID3D12PipelineState)> {
        unsafe {
            let rs: ID3D12RootSignature = self.device.CreateRootSignature(0, dxil)?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const c_void, BytecodeLength: dxil.len() },
                NodeMask: 0,
                CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
                Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
            };
            let pso = self.device.CreateComputePipelineState(&desc);
            let _ = ManuallyDrop::into_inner(desc.pRootSignature);
            Ok((rs, pso?))
        }
    }
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

// ---- CPU references (the console decode as lower.rs `format_load` defines it) ----

/// The f32 nearest `num / den` (den odd, so never a tie unless exact).
fn nearest(num: u64, den: u64) -> f32 {
    let f = (num as f64 / den as f64) as f32;
    let err = |c: f32| ((c as f64) * den as f64 - num as f64).abs();
    let mut best = f;
    for c in [f32::from_bits(f.to_bits().wrapping_sub(1)), f32::from_bits(f.to_bits() + 1)] {
        if c.is_finite() && c >= 0.0 && err(c) < err(best) {
            best = c;
        }
    }
    best
}

fn unorm_ref(c: u32, w: u32) -> u32 {
    let top = (1u64 << w) - 1;
    if c as u64 == top { 1.0f32.to_bits() } else { nearest(c as u64, top).to_bits() }
}

fn snorm_ref(c: u32, w: u32) -> u32 {
    let s = ((c << (32 - w)) as i32) >> (32 - w);
    let top = (1i64 << (w - 1)) - 1;
    let s = s as i64;
    if s >= top {
        1.0f32.to_bits()
    } else if s <= -top {
        (-1.0f32).to_bits()
    } else {
        let q = nearest(s.unsigned_abs(), top as u64).to_bits();
        if s < 0 { q | 0x8000_0000 } else { q }
    }
}

/// Exact value of a 16-bit float (None for a NaN, whose bits are the host's).
fn half_ref(h: u32) -> Option<u32> {
    let s = (h >> 15) & 1;
    let e = (h >> 10) & 0x1F;
    let m = h & 0x3FF;
    let v = if e == 31 {
        if m != 0 {
            return None;
        }
        f32::INFINITY
    } else if e == 0 {
        m as f32 * 2f32.powi(-24)
    } else {
        (1024 + m) as f32 * 2f32.powi(e as i32 - 25)
    };
    Some(v.to_bits() | (s << 31))
}

#[derive(Clone, Copy)]
enum Num {
    Unorm,
    Snorm,
    Float,
}

struct Fmt {
    name: &'static str,
    format: DXGI_FORMAT,
    bytes: usize,
    chans: &'static [(u32, Num)],
}

const FORMATS: &[Fmt] = &[
    Fmt { name: "R8_UNORM", format: DXGI_FORMAT_R8_UNORM, bytes: 1, chans: &[(8, Num::Unorm)] },
    Fmt { name: "R8_SNORM", format: DXGI_FORMAT_R8_SNORM, bytes: 1, chans: &[(8, Num::Snorm)] },
    Fmt { name: "R8G8B8A8_UNORM", format: DXGI_FORMAT_R8G8B8A8_UNORM, bytes: 4, chans: &[(8, Num::Unorm); 4] },
    Fmt { name: "R8G8B8A8_SNORM", format: DXGI_FORMAT_R8G8B8A8_SNORM, bytes: 4, chans: &[(8, Num::Snorm); 4] },
    Fmt { name: "R16_UNORM", format: DXGI_FORMAT_R16_UNORM, bytes: 2, chans: &[(16, Num::Unorm)] },
    Fmt { name: "R16_SNORM", format: DXGI_FORMAT_R16_SNORM, bytes: 2, chans: &[(16, Num::Snorm)] },
    Fmt { name: "R16G16_UNORM", format: DXGI_FORMAT_R16G16_UNORM, bytes: 4, chans: &[(16, Num::Unorm); 2] },
    Fmt { name: "R16G16_SNORM", format: DXGI_FORMAT_R16G16_SNORM, bytes: 4, chans: &[(16, Num::Snorm); 2] },
    Fmt { name: "R16G16B16A16_SNORM", format: DXGI_FORMAT_R16G16B16A16_SNORM, bytes: 8, chans: &[(16, Num::Snorm); 4] },
    Fmt { name: "R16G16B16A16_UNORM", format: DXGI_FORMAT_R16G16B16A16_UNORM, bytes: 8, chans: &[(16, Num::Unorm); 4] },
    Fmt { name: "R16_FLOAT", format: DXGI_FORMAT_R16_FLOAT, bytes: 2, chans: &[(16, Num::Float)] },
    Fmt { name: "R16G16_FLOAT", format: DXGI_FORMAT_R16G16_FLOAT, bytes: 4, chans: &[(16, Num::Float); 2] },
    Fmt {
        name: "R10G10B10A2_UNORM",
        format: DXGI_FORMAT_R10G10B10A2_UNORM,
        bytes: 4,
        chans: &[(10, Num::Unorm), (10, Num::Unorm), (10, Num::Unorm), (2, Num::Unorm)],
    },
    Fmt {
        name: "R11G11B10_FLOAT",
        format: DXGI_FORMAT_R11G11B10_FLOAT,
        bytes: 4,
        chans: &[(11, Num::Float), (11, Num::Float), (10, Num::Float)],
    },
];

/// The code of channel `k` in element `i`: every code of the channel's width
/// appears over the elements, shifted per channel.
fn code(i: u32, k: u32, w: u32) -> u32 {
    (i + k * ((1 << w) / 3 + 1)) & ((1u32 << w) - 1)
}

fn reference(num: Num, w: u32, c: u32) -> Option<u32> {
    match num {
        Num::Unorm => Some(unorm_ref(c, w)),
        Num::Snorm => Some(snorm_ref(c, w)),
        Num::Float => match w {
            16 => half_ref(c),
            11 => half_ref(c << 4),
            10 => half_ref(c << 5),
            _ => unreachable!(),
        },
    }
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "bw-oracle-report.txt".into());
    let mut rep = String::new();
    let r = run(&mut rep);
    if let Err(e) = r {
        let _ = writeln!(rep, "ERROR: {e:?}");
    }
    print!("{rep}");
    std::fs::write(&path, &rep).expect("write report");
}

fn run(rep: &mut String) -> Result<()> {
    let t0 = Instant::now();
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let mut adapter = None;
        for i in 0.. {
            let Ok(a) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) else { break };
            let d = a.GetDesc1()?;
            if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0 {
                adapter = Some(a);
                break;
            }
        }
        let adapter = adapter.expect("no hardware adapter");
        let d = adapter.GetDesc1()?;
        let len = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
        let name = String::from_utf16_lossy(&d.Description[..len]);
        let umd = adapter.CheckInterfaceSupport(&IDXGIDevice::IID).unwrap_or(0) as u64;
        writeln!(rep, "bw-oracle report").unwrap();
        writeln!(rep, "adapter: {name} (vendor {:04x} device {:04x})", d.VendorId, d.DeviceId).unwrap();
        writeln!(rep, "umd version: {}.{}.{}.{}", umd >> 48, (umd >> 32) & 0xFFFF, (umd >> 16) & 0xFFFF, umd & 0xFFFF).unwrap();

        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
        let device = device.unwrap();
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        let _ = device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut sm as *mut _ as *mut c_void, std::mem::size_of_val(&sm) as u32);
        let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
        let _ = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &mut o4 as *mut _ as *mut c_void, std::mem::size_of_val(&o4) as u32);
        writeln!(rep, "shader model: 0x{:x}; native 16-bit ops: {}", sm.HighestShaderModel.0, o4.Native16BitShaderOpsSupported.as_bool()).unwrap();

        let qd = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() };
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&qd)?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None)?;
        list.Close()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let mut g = Gpu { device, queue, alloc, list, fence, fence_value: 0 };

        // Cheapest first; each test reports its own failure and the rest still run.
        if let Err(e) = minmax_test(&mut g, rep) {
            writeln!(rep, "minmax ERROR: {e:?}").unwrap();
        }
        if let Err(e) = med3_test(&mut g, rep) {
            writeln!(rep, "med3 ERROR: {e:?}").unwrap();
        }
        if let Err(e) = h2f_test(&mut g, rep) {
            writeln!(rep, "h2f ERROR: {e:?}").unwrap();
        }
        if let Err(e) = fmt_test(&mut g, rep) {
            writeln!(rep, "fmt ERROR: {e:?}").unwrap();
        }
        if let Err(e) = f16_test(&mut g, rep, o4.Native16BitShaderOpsSupported.as_bool()) {
            writeln!(rep, "f16 ERROR: {e:?} (device removed reason: {:?})", g.device.GetDeviceRemovedReason()).unwrap();
        }
    }
    writeln!(rep, "total {:.2} s", t0.elapsed().as_secs_f64()).unwrap();
    Ok(())
}

unsafe fn f16_test(g: &mut Gpu, rep: &mut String, native16: bool) -> Result<()> {
    writeln!(rep, "\n== f16: all 2^32 f32 inputs ==").unwrap();
    let out = g.upload(&vec![0u8; F16_OUT], D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
    let va = unsafe { out.GetGPUVirtualAddress() };
    let mut shaders = vec![("legacy", F16_LEGACY)];
    if native16 {
        shaders.push(("half", F16_HALF));
    } else {
        writeln!(rep, "native 16-bit ops not supported: (half) cast skipped").unwrap();
    }
    for (label, dxil) in shaders {
        let (rs, pso) = g.pipeline(dxil)?;
        let t = Instant::now();
        // 16 dispatches of 2^28 inputs: 512 x 32 groups x 256 threads x 64 each.
        for d in 0..16u32 {
            let (rs, pso) = (rs.clone(), pso.clone());
            g.run(|l| unsafe {
                l.SetComputeRootSignature(&rs);
                l.SetPipelineState(&pso);
                l.SetComputeRoot32BitConstant(0, d << 28, 0);
                l.SetComputeRootUnorderedAccessView(1, va);
                l.Dispatch(512, 32, 1);
                Ok(())
            })?;
        }
        writeln!(rep, "{label}: 2^32 inputs in {:.3} s", t.elapsed().as_secs_f64()).unwrap();
    }
    let w = u32s(&g.readback(&out, F16_OUT)?);
    for (c, name) in F16_CMPS.iter().enumerate() {
        if c >= 5 && !native16 {
            continue;
        }
        let counts = &w[c * NCLASS..c * NCLASS + 7];
        let total: u64 = counts.iter().map(|&x| x as u64).sum();
        let per: Vec<String> = CLASSES.iter().zip(counts).filter(|x| *x.1 != 0).map(|(k, v)| format!("{k}={v}")).collect();
        writeln!(rep, "[{c}] {name}: {} mismatches of 4294967296 {}", total, if total == 0 { "EXACT".into() } else { format!("({})", per.join(", ")) }).unwrap();
        let at = (LOG_BASE + c * (4 + NLOG * 12)) / 4;
        let n = (w[at] as usize).min(NLOG);
        for k in 0..n.min(6) {
            let e = &w[at + 1 + k * 3..at + 4 + k * 3];
            writeln!(rep, "      x=0x{:08x} got=0x{:04x} want=0x{:04x}", e[0], e[1], e[2]).unwrap();
        }
    }
    Ok(())
}

fn specials() -> Vec<u32> {
    let mut v = vec![
        0x0000_0000, 0x8000_0000, // +-0
        0x0000_0001, 0x8000_0001, 0x007F_FFFF, 0x807F_FFFF, // denormals
        0x0080_0000, 0x8080_0000, // smallest normals
        0x3F80_0000, 0xBF80_0000, 0x3F00_0000, 0xBF00_0000, // +-1, +-0.5
        0x7F7F_FFFF, 0xFF7F_FFFF, // +-max
        0x7F80_0000, 0xFF80_0000, // +-inf
        0x7FC0_0000, 0xFFC0_0000, 0x7FC0_1234, // quiet NaNs
        0x7F80_0001, 0xFF80_0001, 0x7FA0_0000, // signalling NaNs
        0x4049_0FDB, 0xC049_0FDB, 0x3380_0000, 0xB380_0000, 0x4780_0000, 0xC780_0000,
    ];
    let mut x = 0x1234_5678u32;
    while v.len() < 48 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v.push(x);
    }
    v
}

unsafe fn minmax_test(g: &mut Gpu, rep: &mut String) -> Result<()> {
    writeln!(rep, "\n== minmax: FMax/FMin vs max_min (-0 below +0), all pairs of 48 special values ==").unwrap();
    let v = specials();
    let n = v.len();
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let src = g.upload(&bytes, D3D12_RESOURCE_FLAG_NONE)?;
    let size = n * n * MINMAX_CTX.len() * 8;
    let out = g.uav_buffer(size)?;
    let (rs, pso) = g.pipeline(MINMAX)?;
    let (sva, ova) = unsafe { (src.GetGPUVirtualAddress(), out.GetGPUVirtualAddress()) };
    g.run(|l| unsafe {
        l.SetComputeRootSignature(&rs);
        l.SetPipelineState(&pso);
        l.SetComputeRoot32BitConstant(0, n as u32, 0);
        l.SetComputeRootShaderResourceView(1, sva);
        l.SetComputeRootUnorderedAccessView(2, ova);
        l.Dispatch(((n * n) as u32).div_ceil(64), 1, 1);
        Ok(())
    })?;
    let w = u32s(&g.readback(&out, size)?);
    for (k, ctx) in MINMAX_CTX.iter().enumerate() {
        let mut bad = Vec::new();
        let mut zero_cases = 0;
        for p in 0..n * n {
            let (nat, refv) = (w[(p * MINMAX_CTX.len() + k) * 2], w[(p * MINMAX_CTX.len() + k) * 2 + 1]);
            let (i, j) = (p / n, p % n);
            if (v[i] | v[j]) & 0x7FFF_FFFF == 0 {
                zero_cases += 1;
            }
            if nat != refv {
                bad.push((v[i], v[j], nat, refv));
            }
        }
        writeln!(rep, "{ctx}: {} mismatches of {} pairs ({} both-zero pairs){}", bad.len(), n * n, zero_cases, if bad.is_empty() { " EXACT" } else { "" }).unwrap();
        for (a, b, nat, r) in bad.iter().take(6) {
            writeln!(rep, "      a=0x{a:08x} b=0x{b:08x} native=0x{nat:08x} today=0x{r:08x}").unwrap();
        }
    }
    Ok(())
}

unsafe fn med3_test(g: &mut Gpu, rep: &mut String) -> Result<()> {
    writeln!(rep, "\n== med3: console median vs native clamp min(max(x,lo),hi), constant pairs x 3 operand orders ==").unwrap();
    let v = specials();
    let n = v.len();
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let src = g.upload(&bytes, D3D12_RESOURCE_FLAG_NONE)?;
    let nctx = MED3_CTX.len() * 3;
    let size = n * nctx * 8;
    let out = g.uav_buffer(size)?;
    let (rs, pso) = g.pipeline(MED3)?;
    let (sva, ova) = unsafe { (src.GetGPUVirtualAddress(), out.GetGPUVirtualAddress()) };
    g.run(|l| unsafe {
        l.SetComputeRootSignature(&rs);
        l.SetPipelineState(&pso);
        l.SetComputeRoot32BitConstant(0, n as u32, 0);
        l.SetComputeRootShaderResourceView(1, sva);
        l.SetComputeRootUnorderedAccessView(2, ova);
        l.Dispatch((n as u32).div_ceil(64), 1, 1);
        Ok(())
    })?;
    let w = u32s(&g.readback(&out, size)?);
    for k in 0..nctx {
        let bad: Vec<(u32, u32, u32)> =
            (0..n).filter_map(|i| { let (a, b) = (w[(i * nctx + k) * 2], w[(i * nctx + k) * 2 + 1]); (a != b).then_some((v[i], a, b)) }).collect();
        writeln!(rep, "pair {} order {}: {} mismatches of {}{}", MED3_CTX[k / 3], k % 3, bad.len(), n, if bad.is_empty() { " EXACT" } else { "" }).unwrap();
        for (x, a, b) in bad.iter().take(4) {
            writeln!(rep, "      x=0x{x:08x} native=0x{a:08x} today=0x{b:08x}").unwrap();
        }
    }
    Ok(())
}

unsafe fn h2f_test(g: &mut Gpu, rep: &mut String) -> Result<()> {
    writeln!(rep, "\n== h2f: legacy f16tof32 on all 65536 halves vs exact value ==").unwrap();
    let size = 65536 * 4;
    let out = g.uav_buffer(size)?;
    let (rs, pso) = g.pipeline(H2F)?;
    let ova = unsafe { out.GetGPUVirtualAddress() };
    g.run(|l| unsafe {
        l.SetComputeRootSignature(&rs);
        l.SetPipelineState(&pso);
        l.SetComputeRootUnorderedAccessView(0, ova);
        l.Dispatch(1024, 1, 1);
        Ok(())
    })?;
    let w = u32s(&g.readback(&out, size)?);
    let (mut bad, mut nans) = (Vec::new(), std::collections::BTreeMap::<u32, u32>::new());
    for h in 0..65536u32 {
        match half_ref(h) {
            Some(want) => {
                if w[h as usize] != want {
                    bad.push((h, w[h as usize], want));
                }
            }
            None => *nans.entry(w[h as usize]).or_default() += 1,
        }
    }
    writeln!(rep, "{} mismatches of {} non-NaN halves{}", bad.len(), 65536 - 2046, if bad.is_empty() { " EXACT" } else { "" }).unwrap();
    for (h, got, want) in bad.iter().take(6) {
        writeln!(rep, "      h=0x{h:04x} got=0x{got:08x} want=0x{want:08x}").unwrap();
    }
    let keeps = (0..65536u32).filter(|&h| half_ref(h).is_none()).all(|h| w[h as usize] == (((h & 0x8000) << 16) | 0x7F80_0000 | ((h & 0x3FF) << 13)));
    writeln!(rep, "NaN halves: {} distinct results; payload and sign kept exactly (no quieting): {keeps}", nans.len()).unwrap();
    Ok(())
}

unsafe fn fmt_test(g: &mut Gpu, rep: &mut String) -> Result<()> {
    writeln!(rep, "\n== fmt: typed buffer loads, every code ==").unwrap();
    let (rs, pso) = g.pipeline(FMT)?;
    let hd = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: FORMATS.len() as u32,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    let dh: ID3D12DescriptorHeap = unsafe { g.device.CreateDescriptorHeap(&hd)? };
    let inc = unsafe { g.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
    for (fi, f) in FORMATS.iter().enumerate() {
        let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: f.format, ..Default::default() };
        let _ = unsafe { g.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut fs as *mut _ as *mut c_void, std::mem::size_of_val(&fs) as u32) };
        if (fs.Support1.0 & D3D12_FORMAT_SUPPORT1_BUFFER.0) == 0 || (fs.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0) == 0 {
            writeln!(rep, "{}: typed buffer load not supported, skipped", f.name).unwrap();
            continue;
        }
        let wmax = f.chans.iter().map(|c| c.0).max().unwrap();
        let count = 1u32 << wmax;
        let mut data = vec![0u8; count as usize * f.bytes];
        for i in 0..count {
            let mut word: u64 = 0;
            let mut at = 0;
            for (k, &(w, _)) in f.chans.iter().enumerate() {
                word |= (code(i, k as u32, w) as u64) << at;
                at += w;
            }
            data[i as usize * f.bytes..(i as usize + 1) * f.bytes].copy_from_slice(&word.to_le_bytes()[..f.bytes]);
        }
        let src = g.upload(&data, D3D12_RESOURCE_FLAG_NONE)?;
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: f.format,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: count, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_NONE },
            },
        };
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { dh.GetCPUDescriptorHandleForHeapStart() }.ptr + fi * inc };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: unsafe { dh.GetGPUDescriptorHandleForHeapStart() }.ptr + (fi * inc) as u64 };
        unsafe { g.device.CreateShaderResourceView(&src, Some(&srv), cpu) };
        let size = count as usize * 16;
        let out = g.uav_buffer(size)?;
        let ova = unsafe { out.GetGPUVirtualAddress() };
        let (rs2, pso2, dh2) = (rs.clone(), pso.clone(), dh.clone());
        g.run(|l| unsafe {
            l.SetDescriptorHeaps(&[Some(dh2.clone())]);
            l.SetComputeRootSignature(&rs2);
            l.SetPipelineState(&pso2);
            l.SetComputeRoot32BitConstant(0, count, 0);
            l.SetComputeRootDescriptorTable(1, gpu);
            l.SetComputeRootUnorderedAccessView(2, ova);
            l.Dispatch(count.div_ceil(64), 1, 1);
            Ok(())
        })?;
        let w = u32s(&g.readback(&out, size)?);
        let (mut checked, mut nan, mut bad) = (0u64, 0u64, Vec::new());
        for i in 0..count {
            for (k, &(cw, num)) in f.chans.iter().enumerate() {
                let c = code(i, k as u32, cw);
                let got = w[i as usize * 4 + k];
                match reference(num, cw, c) {
                    Some(want) => {
                        checked += 1;
                        if got != want {
                            bad.push((k, c, got, want));
                        }
                    }
                    None => nan += 1,
                }
            }
        }
        writeln!(
            rep,
            "{}: {} mismatches of {} channel codes{} ({} NaN codes not compared)",
            f.name,
            bad.len(),
            checked,
            if bad.is_empty() { " EXACT" } else { "" },
            nan
        )
        .unwrap();
        for (k, c, got, want) in bad.iter().take(6) {
            writeln!(rep, "      ch{k} code=0x{c:x} got=0x{got:08x} want=0x{want:08x}").unwrap();
        }
    }
    Ok(())
}
