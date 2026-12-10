//! callbench: what the D3D12 driver costs on the CPU per host call class,
//! and what replaying a recurring command segment costs instead (bundle,
//! ExecuteIndirect with a CPU-patched argument buffer, a re-submitted
//! command list). Synthetic shaders and data only. Headless: no window, no
//! swap chain; it renders into a 64x64 offscreen target.
//!
//! Usage: callbench [--frames N] [--lists N] [--draws N] [--dispatches N]
//!                  [--run-max N] [--threads N] [--only MODE[,MODE]]
//! Output: CSV lines on stdout (`iso,...`, `mode,...`, `summary,...`).

use std::ffi::c_void;
use std::time::Instant;

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, PCSTR, s};

const HLSL: &str = include_str!("bench.hlsl");

include!(concat!(env!("OUT_DIR"), "/dxil.rs"));

const VARIANTS: usize = 16;
const ROOTS: usize = 16;
const PSOS: usize = 64;
const CPSOS: usize = 8;
const RT: u32 = 64;
const CB_SLOTS: u64 = 4096;

/// The shader: DXIL built by `DXC` at build time when it was set (signed by
/// its libdxil), else compiled now by d3dcompiler (SM 5.1).
fn compile(entry: PCSTR, target: PCSTR, variant: usize) -> Vec<u8> {
    if let Some(dxil) = DXIL {
        // SAFETY: a static C string.
        let name = unsafe { entry.to_string() }.unwrap_or_default();
        return dxil(&name, variant).to_vec();
    }
    let value = format!("{}.0\0", variant + 1);
    let macros = [
        D3D_SHADER_MACRO { Name: s!("VARIANT"), Definition: PCSTR(value.as_ptr()) },
        D3D_SHADER_MACRO::default(),
    ];
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: a source string, macros ending in a null entry, live out pointers.
    unsafe {
        let r = D3DCompile(HLSL.as_ptr().cast(), HLSL.len(), None, Some(macros.as_ptr()), None, entry, target, 0, 0, &mut code, Some(&mut errors));
        if let Err(e) = r {
            let text = errors
                .map(|b| String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).into_owned())
                .unwrap_or_default();
            panic!("D3DCompile: {e} {text}");
        }
        blob_bytes(&code.unwrap())
    }
}

fn blob_bytes(b: &ID3DBlob) -> Vec<u8> {
    // SAFETY: a live blob.
    unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec() }
}

fn serialize(device: &ID3D12Device, desc: &D3D12_ROOT_SIGNATURE_DESC) -> ID3D12RootSignature {
    let mut blob: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    // SAFETY: a valid description; live out pointers.
    unsafe {
        if let Err(e) = D3D12SerializeRootSignature(desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut err)) {
            panic!("serialize root signature: {e} {:?}", err.map(|b| String::from_utf8_lossy(&blob_bytes(&b)).into_owned()));
        }
        device.CreateRootSignature(0, &blob_bytes(&blob.unwrap())).expect("root signature")
    }
}

fn constants(reg: u32, n: u32, vis: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: reg, RegisterSpace: 0, Num32BitValues: n },
        },
        ShaderVisibility: vis,
    }
}

fn descriptor(kind: D3D12_ROOT_PARAMETER_TYPE, reg: u32, vis: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 } },
        ShaderVisibility: vis,
    }
}

/// Graphics root layout `extra`: p0 8 constants (b0), p1 root CBV (b1),
/// p2 4 constants (b2, pixel), p3 an SRV table (t0, pixel), then `extra`
/// unused 1-dword constants so every layout is a distinct object (larp gives
/// each program its own layout, HOME-2946).
fn graphics_root(device: &ID3D12Device, extra: usize) -> ID3D12RootSignature {
    let range = D3D12_DESCRIPTOR_RANGE { RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV, NumDescriptors: 1, ..Default::default() };
    let mut params = vec![
        constants(0, 8, D3D12_SHADER_VISIBILITY_ALL),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 1, D3D12_SHADER_VISIBILITY_ALL),
        constants(2, 4, D3D12_SHADER_VISIBILITY_PIXEL),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
    ];
    for k in 0..extra {
        params.push(constants(3 + k as u32, 1, D3D12_SHADER_VISIBILITY_ALL));
    }
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        ..Default::default()
    };
    serialize(device, &desc)
}

fn compute_root(device: &ID3D12Device) -> ID3D12RootSignature {
    let params = [
        constants(0, 12, D3D12_SHADER_VISIBILITY_ALL),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: params.as_ptr(), ..Default::default() };
    serialize(device, &desc)
}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES, uav: bool) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions.
    unsafe {
        device
            .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)
            .expect("buffer");
    }
    r.unwrap()
}

/// One title-like command, already translated to what reaches the host.
#[derive(Clone, Copy)]
enum Cmd {
    Pso(u16),
    Root(u16),
    CRoot,
    Const8([u32; 8]),
    Const4([u32; 4]),
    Cbv(u64),
    Table(u32),
    Draw(u32),
    DrawIndexed(u32),
    MPso(u16),
    Mesh(u32),
    CPso(u16),
    CConst([u32; 12]),
    Uav,
    Dispatch(u32),
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

struct Shape {
    lists: usize,
    draws: usize,
    dispatches: usize,
    run_max: u64,
    mesh: bool,
}

/// One frame's lists, title-shaped: compute first (a pipeline every two
/// dispatches, 12 constants each), then draws whose pipeline changes every
/// 1..=run_max draws (HOME-2862/2933: 1-7), the root layout with it, per-draw
/// constants and a constant buffer every draw, a material every 4 draws, an
/// SRV table at each pipeline change. Pipelines with an even index draw
/// indexed. `frame` varies the parameters (constants, buffer addresses) and
/// not the structure, as a recurring frame would.
fn generate(shape: &Shape, frame: u64) -> Vec<Vec<Cmd>> {
    (0..shape.lists)
        .map(|k| {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (k as u64 + 1).wrapping_mul(0xd1b5_4a32_d192_ed03));
            let mut par = Rng(0x2545_f491_4f6c_dd1d ^ (k as u64 + 1).wrapping_mul(31) ^ frame.wrapping_mul(0x9e37_79b9));
            let mut v = Vec::new();
            for d in 0..shape.dispatches {
                if d % 2 == 0 {
                    if d == 0 {
                        v.push(Cmd::CRoot);
                        v.push(Cmd::Uav);
                    }
                    v.push(Cmd::CPso(rng.below(CPSOS as u64) as u16));
                }
                let mut c = [0u32; 12];
                for w in &mut c {
                    *w = par.next() as u32 & 0xffff;
                }
                c[0] = d as u32;
                v.push(Cmd::CConst(c));
                v.push(Cmd::Dispatch(1 + rng.below(4) as u32));
            }
            let base = rng.below(PSOS as u64);
            let mut left = 0;
            let mut root = u16::MAX;
            let mut pso = 0u16;
            for d in 0..shape.draws {
                if left == 0 {
                    pso = ((base + rng.below(16)) % PSOS as u64) as u16;
                    left = 1 + rng.below(shape.run_max);
                    v.push(if shape.mesh && pso % 4 == 3 { Cmd::MPso(pso) } else { Cmd::Pso(pso) });
                    let r = pso % ROOTS as u16;
                    if r != root {
                        root = r;
                        v.push(Cmd::Root(r));
                        v.push(Cmd::Const4([par.next() as u32; 4]));
                    }
                    v.push(Cmd::Table(rng.below(64) as u32));
                }
                left -= 1;
                let mut c = [0u32; 8];
                for w in &mut c {
                    *w = par.next() as u32;
                }
                c[0] = d as u32;
                v.push(Cmd::Const8(c));
                if d % 4 == 3 {
                    v.push(Cmd::Const4([par.next() as u32; 4]));
                }
                v.push(Cmd::Cbv(par.below(CB_SLOTS)));
                let n = 3 * (1 + rng.below(4) as u32);
                v.push(if shape.mesh && pso % 4 == 3 {
                    Cmd::Mesh(n / 3)
                } else if pso % 2 == 0 {
                    Cmd::DrawIndexed(n)
                } else {
                    Cmd::Draw(n)
                });
            }
            v
        })
        .collect()
}

struct Kit {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    fence_value: u64,
    event: HANDLE,
    roots: Vec<ID3D12RootSignature>,
    psos: Vec<ID3D12PipelineState>,
    /// Mesh pipelines at the indices `generate` makes mesh (every 4th), when
    /// the device has mesh shaders and the shaders are DXIL.
    mesh_psos: Vec<Option<ID3D12PipelineState>>,
    croot: ID3D12RootSignature,
    cpsos: Vec<ID3D12PipelineState>,
    heap: ID3D12DescriptorHeap,
    srv_base: u64,
    srv_step: u64,
    _cb: ID3D12Resource,
    cb_base: u64,
    uav: ID3D12Resource,
    ib_view: D3D12_INDEX_BUFFER_VIEW,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    _rt: ID3D12Resource,
    _rtv_heap: ID3D12DescriptorHeap,
    ei_sig_draw: Vec<ID3D12CommandSignature>,
    ei_sig_indexed: Vec<ID3D12CommandSignature>,
    ei_sig_mesh: Vec<Option<ID3D12CommandSignature>>,
    queries: ID3D12QueryHeap,
    readback: ID3D12Resource,
    ts_freq: u64,
}

/// EI argument layout per draw: p0 8 constants, p1 CBV, p2 4 constants, the draw.
const EI_HEAD: usize = 8 * 4 + 8 + 4 * 4;
const EI_DRAW: usize = EI_HEAD + 16;
const EI_INDEXED: usize = EI_HEAD + 20;
const EI_MESH: usize = EI_HEAD + 12;

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

#[repr(C)]
struct MeshStream {
    root: Sub<*mut c_void>,
    ms: Sub<D3D12_SHADER_BYTECODE>,
    ps: Sub<D3D12_SHADER_BYTECODE>,
    blend: Sub<D3D12_BLEND_DESC>,
    mask: Sub<u32>,
    raster: Sub<D3D12_RASTERIZER_DESC>,
    targets: Sub<D3D12_RT_FORMAT_ARRAY>,
    samples: Sub<DXGI_SAMPLE_DESC>,
}

fn has_mesh(device: &ID3D12Device) -> bool {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    // SAFETY: the matching structure and size.
    let ok = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, std::ptr::from_mut(&mut o).cast(), size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() as u32)
    };
    ok.is_ok() && o.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED && DXIL.is_some()
}

fn make_kit(debug: bool) -> Kit {
    if debug {
        let mut d: Option<ID3D12Debug> = None;
        // SAFETY: an out pointer.
        match unsafe { D3D12GetDebugInterface(&mut d) } {
            Ok(()) => unsafe { d.unwrap().EnableDebugLayer() },
            Err(e) => println!("debug,no debug layer: {e}"),
        }
    }
    let mut dev: Option<ID3D12Device> = None;
    // SAFETY: the default adapter.
    // (11_0: what a software Vulkan under vkd3d offers, for a smoke run.)
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev).or_else(|_| D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev)) }
        .expect("D3D12CreateDevice");
    let device = dev.unwrap();
    // SAFETY: standard object creation with valid descriptions.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        let roots: Vec<_> = (0..ROOTS).map(|r| graphics_root(&device, r)).collect();
        let vs: Vec<_> = (0..VARIANTS).map(|i| compile(s!("vs"), s!("vs_5_1"), i)).collect();
        let ps: Vec<_> = (0..VARIANTS).map(|i| compile(s!("ps"), s!("ps_5_1"), i)).collect();
        let cs: Vec<_> = (0..CPSOS).map(|i| compile(s!("cs"), s!("cs_5_1"), i)).collect();
        let psos = (0..PSOS)
            .map(|i| {
                let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&roots[i % ROOTS]),
                    VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs[i % VARIANTS].as_ptr().cast(), BytecodeLength: vs[i % VARIANTS].len() },
                    PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps[(i / 4) % VARIANTS].as_ptr().cast(), BytecodeLength: ps[(i / 4) % VARIANTS].len() },
                    SampleMask: u32::MAX,
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
                desc.RasterizerState = D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthBias: i as i32,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                };
                desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
                desc.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
                desc.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ZERO;
                desc.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
                desc.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
                desc.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
                desc.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
                desc.BlendState.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_NOOP;
                let p: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc).expect("graphics pso");
                p
            })
            .collect::<Vec<_>>();
        let mesh = has_mesh(&device);
        let msc: Vec<_> = if mesh { (0..VARIANTS).map(|i| compile(s!("ms"), s!("ms_6_5"), i)).collect() } else { Vec::new() };
        let mesh_psos = (0..PSOS)
            .map(|i| {
                if !mesh || i % 4 != 3 {
                    return None;
                }
                let mut blend = D3D12_BLEND_DESC::default();
                blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
                blend.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
                blend.RenderTarget[0].DestBlend = D3D12_BLEND_ZERO;
                blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
                blend.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
                blend.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ZERO;
                blend.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
                blend.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_NOOP;
                let mut targets = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
                targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
                let mut stream = MeshStream {
                    root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, roots[i % ROOTS].as_raw()),
                    ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, D3D12_SHADER_BYTECODE { pShaderBytecode: msc[(i / 4) % VARIANTS].as_ptr().cast(), BytecodeLength: msc[(i / 4) % VARIANTS].len() }),
                    ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_SHADER_BYTECODE { pShaderBytecode: ps[(i / 4) % VARIANTS].as_ptr().cast(), BytecodeLength: ps[(i / 4) % VARIANTS].len() }),
                    blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
                    mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
                    raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthBias: i as i32,
                        DepthClipEnable: true.into(),
                        ..Default::default()
                    }),
                    targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
                    samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<MeshStream>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
                };
                let d2: ID3D12Device2 = device.cast().unwrap();
                let p: ID3D12PipelineState = d2.CreatePipelineState(&desc).expect("mesh pso");
                Some(p)
            })
            .collect();
        let croot = compute_root(&device);
        let cpsos = (0..CPSOS)
            .map(|i| {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&croot),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs[i].as_ptr().cast(), BytecodeLength: cs[i].len() },
                    ..Default::default()
                };
                let p: ID3D12PipelineState = device.CreateComputePipelineState(&desc).expect("compute pso");
                p
            })
            .collect();
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 64,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let srv_step = u64::from(device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV));
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let null_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 0x1688,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        for i in 0..64 {
            device.CreateShaderResourceView(None, Some(&null_srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * srv_step as usize });
        }
        let srv_base = heap.GetGPUDescriptorHandleForHeapStart().ptr;
        let cb = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, CB_SLOTS * 256, D3D12_RESOURCE_STATE_COMMON, false);
        let cb_base = cb.GetGPUVirtualAddress();
        let uav = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 1 << 20, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        let ib = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 64 * 1024, D3D12_RESOURCE_STATE_INDEX_BUFFER, false);
        let ib_view = D3D12_INDEX_BUFFER_VIEW { BufferLocation: ib.GetGPUVirtualAddress(), SizeInBytes: 64 * 1024, Format: DXGI_FORMAT_R16_UINT };
        std::mem::forget(ib);
        let rt_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(RT),
            Height: RT,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut rt: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &rt_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut rt,
            )
            .unwrap();
        let rt = rt.unwrap();
        let rtv_heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .unwrap();
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&rt, None, rtv);
        let sig = |root: &ID3D12RootSignature, kind: u8| -> ID3D12CommandSignature {
            let args = [
                D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                        Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 { RootParameterIndex: 0, DestOffsetIn32BitValues: 0, Num32BitValuesToSet: 8 },
                    },
                },
                D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 { ConstantBufferView: D3D12_INDIRECT_ARGUMENT_DESC_0_2 { RootParameterIndex: 1 } },
                },
                D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                        Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 { RootParameterIndex: 2, DestOffsetIn32BitValues: 0, Num32BitValuesToSet: 4 },
                    },
                },
                D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: [D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH][kind as usize],
                    ..Default::default()
                },
            ];
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: [EI_DRAW, EI_INDEXED, EI_MESH][kind as usize] as u32,
                NumArgumentDescs: 4,
                pArgumentDescs: args.as_ptr(),
                NodeMask: 0,
            };
            let mut out: Option<ID3D12CommandSignature> = None;
            device.CreateCommandSignature(&desc, root, &mut out).expect("command signature");
            out.unwrap()
        };
        let ei_sig_draw = roots.iter().map(|r| sig(r, 0)).collect();
        let ei_sig_indexed = roots.iter().map(|r| sig(r, 1)).collect();
        let ei_sig_mesh = roots.iter().map(|r| mesh.then(|| sig(r, 2))).collect();
        let mut queries: Option<ID3D12QueryHeap> = None;
        device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut queries)
            .unwrap();
        let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_STATE_COPY_DEST, false);
        let ts_freq = queue.GetTimestampFrequency().unwrap();
        Kit {
            device,
            queue,
            fence,
            fence_value: 0,
            event,
            roots,
            psos,
            mesh_psos,
            croot,
            cpsos,
            heap,
            srv_base,
            srv_step,
            _cb: cb,
            cb_base,
            uav,
            ib_view,
            rtv,
            _rt: rt,
            _rtv_heap: rtv_heap,
            ei_sig_draw,
            ei_sig_indexed,
            ei_sig_mesh,
            queries: queries.unwrap(),
            readback,
            ts_freq,
        }
    }
}

impl Kit {
    fn wait(&mut self) {
        self.fence_value += 1;
        // SAFETY: live queue, fence and event.
        unsafe {
            self.queue.Signal(&self.fence, self.fence_value).unwrap();
            if self.fence.GetCompletedValue() < self.fence_value {
                self.fence.SetEventOnCompletion(self.fence_value, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
            }
        }
    }

    /// The state every list starts with (once per list, not timed apart).
    fn prologue(&self, l: &ID3D12GraphicsCommandList) {
        // SAFETY: a recording list; live objects.
        unsafe {
            l.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            l.OMSetRenderTargets(1, Some(&self.rtv), false, None);
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: RT as f32, Height: RT as f32, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: RT as i32, bottom: RT as i32 }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l.IASetIndexBuffer(Some(&self.ib_view));
        }
    }

    /// Records `cmds` as direct host calls into `l` (a direct list or a bundle).
    fn play(&self, l: &ID3D12GraphicsCommandList, cmds: &[Cmd]) -> u64 {
        let l6: Option<ID3D12GraphicsCommandList6> =
            if cmds.iter().any(|c| matches!(c, Cmd::Mesh(_))) { l.cast().ok() } else { None };
        // SAFETY: a recording list; every argument is valid for the layouts.
        unsafe {
            for c in cmds {
                match *c {
                    Cmd::Pso(p) => l.SetPipelineState(&self.psos[p as usize]),
                    Cmd::Root(r) => l.SetGraphicsRootSignature(&self.roots[r as usize]),
                    Cmd::CRoot => l.SetComputeRootSignature(&self.croot),
                    Cmd::Const8(v) => l.SetGraphicsRoot32BitConstants(0, 8, v.as_ptr().cast(), 0),
                    Cmd::Const4(v) => l.SetGraphicsRoot32BitConstants(2, 4, v.as_ptr().cast(), 0),
                    Cmd::Cbv(slot) => l.SetGraphicsRootConstantBufferView(1, self.cb_base + slot * 256),
                    Cmd::Table(i) => l.SetGraphicsRootDescriptorTable(3, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.srv_base + u64::from(i) * self.srv_step }),
                    Cmd::Draw(n) => l.DrawInstanced(n, 1, 0, 0),
                    Cmd::DrawIndexed(n) => l.DrawIndexedInstanced(n, 1, 0, 0, 0),
                    Cmd::MPso(p) => l.SetPipelineState(self.mesh_psos[p as usize].as_ref().unwrap()),
                    Cmd::Mesh(x) => l6.as_ref().unwrap().DispatchMesh(x, 1, 1),
                    Cmd::CPso(p) => l.SetPipelineState(&self.cpsos[p as usize]),
                    Cmd::CConst(v) => l.SetComputeRoot32BitConstants(0, 12, v.as_ptr().cast(), 0),
                    Cmd::Uav => l.SetComputeRootUnorderedAccessView(1, self.uav.GetGPUVirtualAddress()),
                    Cmd::Dispatch(x) => l.Dispatch(x, 1, 1),
                }
            }
        }
        cmds.len() as u64
    }
}

/// A run of same-pipeline draws compiled to one ExecuteIndirect: the head
/// (pipeline, layout, table) is replayed as host calls, the per-draw
/// arguments are written into the argument buffer.
struct EiRun {
    head: Vec<Cmd>,
    root: u16,
    /// 0 draw, 1 indexed, 2 mesh.
    kind: u8,
    args: Vec<u8>,
    count: u32,
}

/// Splits a list into its compute prefix (kept direct) and EI runs. The
/// root constants and CBV are carried forward per draw, as the host state
/// they model would be; that is the patch the JIT applies each frame.
fn compile_ei(cmds: &[Cmd], cb_base: u64) -> (Vec<Cmd>, Vec<EiRun>) {
    let mut direct = Vec::new();
    let mut runs: Vec<EiRun> = Vec::new();
    let (mut c8, mut c4, mut cbv) = ([0u32; 8], [0u32; 4], 0u64);
    let mut root = 0u16;
    let mut open = false;
    for c in cmds {
        match *c {
            Cmd::CRoot | Cmd::CPso(_) | Cmd::CConst(_) | Cmd::Uav | Cmd::Dispatch(_) => direct.push(*c),
            Cmd::Pso(_) | Cmd::MPso(_) | Cmd::Table(_) | Cmd::Root(_) => {
                if let Cmd::Root(r) = *c {
                    root = r;
                }
                if !open {
                    runs.push(EiRun { head: Vec::new(), root, kind: 0, args: Vec::new(), count: 0 });
                    open = true;
                }
                let run = runs.last_mut().unwrap();
                run.root = root;
                run.head.push(*c);
            }
            Cmd::Const8(v) => c8 = v,
            Cmd::Const4(v) => c4 = v,
            Cmd::Cbv(slot) => cbv = cb_base + slot * 256,
            Cmd::Draw(n) | Cmd::DrawIndexed(n) | Cmd::Mesh(n) => {
                open = false;
                let run = runs.last_mut().unwrap();
                run.kind = match c {
                    Cmd::Draw(_) => 0,
                    Cmd::DrawIndexed(_) => 1,
                    _ => 2,
                };
                for w in c8 {
                    run.args.extend_from_slice(&w.to_le_bytes());
                }
                run.args.extend_from_slice(&cbv.to_le_bytes());
                for w in c4 {
                    run.args.extend_from_slice(&w.to_le_bytes());
                }
                if run.kind == 2 {
                    for w in [n, 1, 1] {
                        run.args.extend_from_slice(&w.to_le_bytes());
                    }
                } else if run.kind == 1 {
                    for w in [n, 1, 0, 0, 0] {
                        run.args.extend_from_slice(&w.to_le_bytes());
                    }
                } else {
                    for w in [n, 1, 0, 0] {
                        run.args.extend_from_slice(&w.to_le_bytes());
                    }
                }
                run.count += 1;
            }
        }
    }
    (direct, runs)
}

struct Lists {
    allocs: Vec<ID3D12CommandAllocator>,
    lists: Vec<ID3D12GraphicsCommandList>,
}

fn lists(kit: &Kit, n: usize, kind: D3D12_COMMAND_LIST_TYPE) -> Lists {
    // SAFETY: standard creation.
    unsafe {
        let allocs: Vec<ID3D12CommandAllocator> = (0..n).map(|_| kit.device.CreateCommandAllocator(kind).unwrap()).collect();
        let lists = allocs
            .iter()
            .map(|a| {
                let l: ID3D12GraphicsCommandList = kit.device.CreateCommandList(0, kind, a, None).unwrap();
                l.Close().unwrap();
                l
            })
            .collect();
        Lists { allocs, lists }
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn now_ns(t: Instant) -> f64 {
    t.elapsed().as_nanos() as f64
}

/// Submits `ls` between two timestamps; GPU ms of the frame.
fn submit(kit: &mut Kit, ls: &[ID3D12GraphicsCommandList], ts: &Lists) -> (f64, f64) {
    // SAFETY: closed lists; the timestamp lists bracket them.
    unsafe {
        let mut all: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(ls.len() + 2);
        all.push(Some(ts.lists[0].cast().unwrap()));
        all.extend(ls.iter().map(|l| Some(l.cast::<ID3D12CommandList>().unwrap())));
        all.push(Some(ts.lists[1].cast().unwrap()));
        let t0 = Instant::now();
        kit.queue.ExecuteCommandLists(&all);
        let submit_ns = now_ns(t0);
        kit.wait();
        let mut p: *mut c_void = std::ptr::null_mut();
        kit.readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut p)).unwrap();
        let t = std::slice::from_raw_parts(p.cast::<u64>(), 2);
        let gpu_ms = (t[1].wrapping_sub(t[0])) as f64 * 1e3 / kit.ts_freq as f64;
        kit.readback.Unmap(0, None);
        (submit_ns, gpu_ms)
    }
}

fn timestamp_lists(kit: &Kit) -> Lists {
    let ts = lists(kit, 2, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: recording two tiny lists.
    unsafe {
        for (i, l) in ts.lists.iter().enumerate() {
            ts.allocs[i].Reset().unwrap();
            l.Reset(&ts.allocs[i], None).unwrap();
            l.EndQuery(&kit.queries, D3D12_QUERY_TYPE_TIMESTAMP, i as u32);
            if i == 1 {
                l.ResolveQueryData(&kit.queries, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &kit.readback, 0);
            }
            l.Close().unwrap();
        }
    }
    ts
}

struct Row {
    mode: &'static str,
    record_ns_per_draw: f64,
    submit_ns_per_draw: f64,
    host_calls_per_draw: f64,
    gpu_ms: f64,
}

fn print_row(r: &Row, draws: f64) {
    println!(
        "mode,{},{:.1},{:.1},{:.2},{:.3},{:.0}",
        r.mode, r.record_ns_per_draw, r.submit_ns_per_draw, r.host_calls_per_draw, r.gpu_ms, draws
    );
}

/// Every list only reset, given its fixed state and closed, each frame: the
/// per-list cost every mode pays, per command of `shape`.
fn run_empty(kit: &mut Kit, shape: &Shape, frames: usize, ts: &Lists) -> Row {
    let ls = lists(kit, shape.lists, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let draws = (shape.lists * (shape.draws + shape.dispatches)) as f64;
    let (mut rec, mut sub, mut gpu) = (Vec::new(), Vec::new(), Vec::new());
    for f in 0..frames + 3 {
        let t0 = Instant::now();
        // SAFETY: the GPU finished the previous frame (submit waits).
        unsafe {
            for (i, l) in ls.lists.iter().enumerate() {
                ls.allocs[i].Reset().unwrap();
                l.Reset(&ls.allocs[i], None).unwrap();
                kit.prologue(l);
                l.Close().unwrap();
            }
        }
        let t = now_ns(t0);
        let (s, g) = submit(kit, &ls.lists, ts);
        if f >= 3 {
            rec.push(t / draws);
            sub.push(s / draws);
            gpu.push(g);
        }
    }
    Row { mode: "empty", record_ns_per_draw: median(rec), submit_ns_per_draw: median(sub), host_calls_per_draw: 0.0, gpu_ms: median(gpu) }
}

/// Direct: every list re-recorded from its host calls each frame.
fn run_direct(kit: &mut Kit, shape: &Shape, frames: usize, ts: &Lists) -> Row {
    let ls = lists(kit, shape.lists, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let (mut rec, mut sub, mut gpu, mut calls) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
    let draws = (shape.lists * (shape.draws + shape.dispatches)) as f64;
    for f in 0..frames + 3 {
        let frame = generate(shape, f as u64);
        let t0 = Instant::now();
        let mut n = 0;
        // SAFETY: the GPU finished the previous frame (submit waits).
        unsafe {
            for (i, l) in ls.lists.iter().enumerate() {
                ls.allocs[i].Reset().unwrap();
                l.Reset(&ls.allocs[i], None).unwrap();
                kit.prologue(l);
                n += kit.play(l, &frame[i]);
                l.Close().unwrap();
            }
        }
        let t = now_ns(t0);
        let (s, g) = submit(kit, &ls.lists, ts);
        if f >= 3 {
            rec.push(t / draws);
            sub.push(s / draws);
            gpu.push(g);
            calls = n;
        }
    }
    Row { mode: "direct", record_ns_per_draw: median(rec), submit_ns_per_draw: median(sub), host_calls_per_draw: calls as f64 / draws, gpu_ms: median(gpu) }
}

/// ExecuteIndirect replay: pipeline/layout/table heads as host calls, the
/// per-draw arguments patched into a persistently mapped upload buffer (the
/// memcpy is timed), one ExecuteIndirect per same-pipeline run.
fn run_ei(kit: &mut Kit, shape: &Shape, frames: usize, ts: &Lists) -> Row {
    let ls = lists(kit, shape.lists, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let frame0 = generate(shape, 0);
    let bytes: usize = frame0.iter().map(|c| compile_ei(c, kit.cb_base).1.iter().map(|r| r.args.len()).sum::<usize>()).sum();
    let argbuf = buffer(&kit.device, D3D12_HEAP_TYPE_UPLOAD, (bytes as u64 + 4096).next_multiple_of(65536), D3D12_RESOURCE_STATE_GENERIC_READ, false);
    let mut mapped: *mut c_void = std::ptr::null_mut();
    // SAFETY: an upload buffer, mapped for the run.
    unsafe { argbuf.Map(0, None, Some(&mut mapped)).unwrap() };
    let (mut rec, mut sub, mut gpu, mut calls) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
    let draws = (shape.lists * (shape.draws + shape.dispatches)) as f64;
    for f in 0..frames + 3 {
        let frame = generate(shape, f as u64);
        let compiled: Vec<_> = frame.iter().map(|c| compile_ei(c, kit.cb_base)).collect();
        let t0 = Instant::now();
        let mut n = 0u64;
        let mut at = 0usize;
        // SAFETY: the GPU finished the previous frame; `at` stays inside the buffer.
        unsafe {
            for (i, l) in ls.lists.iter().enumerate() {
                ls.allocs[i].Reset().unwrap();
                l.Reset(&ls.allocs[i], None).unwrap();
                kit.prologue(l);
                let (direct, runs) = &compiled[i];
                n += kit.play(l, direct);
                for r in runs {
                    n += kit.play(l, &r.head);
                    std::ptr::copy_nonoverlapping(r.args.as_ptr(), mapped.cast::<u8>().add(at), r.args.len());
                    let sig = match r.kind {
                        0 => &kit.ei_sig_draw[r.root as usize],
                        1 => &kit.ei_sig_indexed[r.root as usize],
                        _ => kit.ei_sig_mesh[r.root as usize].as_ref().unwrap(),
                    };
                    l.ExecuteIndirect(sig, r.count, &argbuf, at as u64, None, 0);
                    at += r.args.len();
                    n += 1;
                }
                l.Close().unwrap();
            }
        }
        let t = now_ns(t0);
        let (s, g) = submit(kit, &ls.lists, ts);
        if f >= 3 {
            rec.push(t / draws);
            sub.push(s / draws);
            gpu.push(g);
            calls = n;
        }
    }
    Row { mode: "ei", record_ns_per_draw: median(rec), submit_ns_per_draw: median(sub), host_calls_per_draw: calls as f64 / draws, gpu_ms: median(gpu) }
}

/// Bundles: each list's commands pre-recorded once into a bundle (only valid
/// for segments whose parameters repeat bit for bit: a bundle bakes root
/// arguments, and ExecuteIndirect in a bundle may not change them). Per
/// frame: the prologue, the list's dispatches direct, one ExecuteBundle
/// for its draws. Also reports what
/// recording the bundles cost (the compile cost of a segment).
fn run_bundle(kit: &mut Kit, shape: &Shape, frames: usize, ts: &Lists) -> (Row, Row) {
    let ls = lists(kit, shape.lists, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let bs = lists(kit, shape.lists, D3D12_COMMAND_LIST_TYPE_BUNDLE);
    let frame = generate(shape, 0);
    let draws = (shape.lists * (shape.draws + shape.dispatches)) as f64;
    let mut brec = Vec::new();
    let mut bcalls = 0;
    for _ in 0..4 {
        let t0 = Instant::now();
        bcalls = 0;
        // SAFETY: bundles not in use (the GPU is idle here).
        unsafe {
            for (i, b) in bs.lists.iter().enumerate() {
                bs.allocs[i].Reset().unwrap();
                // (A bundle may only change to pipelines whose render target
                // setup matches its initial one: every graphics pipeline here.)
                b.Reset(&bs.allocs[i], &kit.psos[0]).unwrap();
                b.SetDescriptorHeaps(&[Some(kit.heap.clone())]);
                b.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                b.IASetIndexBuffer(Some(&kit.ib_view));
                bcalls += kit.play(b, graphics_part(&frame[i]));
                b.Close().unwrap();
            }
        }
        brec.push(now_ns(t0) / draws);
    }
    let (mut rec, mut sub, mut gpu, mut calls) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
    for f in 0..frames + 3 {
        let t0 = Instant::now();
        let mut n = 0;
        // SAFETY: as in `run_direct`; the bundles stay valid for the run.
        unsafe {
            for (i, l) in ls.lists.iter().enumerate() {
                ls.allocs[i].Reset().unwrap();
                l.Reset(&ls.allocs[i], None).unwrap();
                kit.prologue(l);
                n += kit.play(l, compute_part(&frame[i]));
                l.ExecuteBundle(&bs.lists[i]);
                n += 1;
                l.Close().unwrap();
            }
        }
        let t = now_ns(t0);
        let (s, g) = submit(kit, &ls.lists, ts);
        if f >= 3 {
            rec.push(t / draws);
            sub.push(s / draws);
            gpu.push(g);
            calls = n;
        }
    }
    (
        Row { mode: "bundle", record_ns_per_draw: median(rec), submit_ns_per_draw: median(sub), host_calls_per_draw: calls as f64 / draws, gpu_ms: median(gpu) },
        Row { mode: "bundle_compile", record_ns_per_draw: median(brec), submit_ns_per_draw: 0.0, host_calls_per_draw: bcalls as f64 / draws, gpu_ms: 0.0 },
    )
}

/// A list's compute prefix (its dispatches, recorded before its draws).
fn compute_part(cmds: &[Cmd]) -> &[Cmd] {
    &cmds[..cmds.iter().position(|c| matches!(c, Cmd::Pso(_) | Cmd::MPso(_))).unwrap_or(cmds.len())]
}

/// The rest: its draws, what a bundle holds (bundles replay graphics work
/// under one render target setup).
fn graphics_part(cmds: &[Cmd]) -> &[Cmd] {
    &cmds[compute_part(cmds).len()..]
}

/// A recorded frame re-submitted as is (the limit: zero recording).
fn run_reuse(kit: &mut Kit, shape: &Shape, frames: usize, ts: &Lists) -> Row {
    let ls = lists(kit, shape.lists, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let frame = generate(shape, 0);
    let draws = (shape.lists * (shape.draws + shape.dispatches)) as f64;
    // SAFETY: recorded once.
    unsafe {
        for (i, l) in ls.lists.iter().enumerate() {
            ls.allocs[i].Reset().unwrap();
            l.Reset(&ls.allocs[i], None).unwrap();
            kit.prologue(l);
            kit.play(l, &frame[i]);
            l.Close().unwrap();
        }
    }
    let (mut sub, mut gpu) = (Vec::new(), Vec::new());
    for f in 0..frames + 3 {
        let (s, g) = submit(kit, &ls.lists, ts);
        if f >= 3 {
            sub.push(s / draws);
            gpu.push(g);
        }
    }
    Row { mode: "reuse", record_ns_per_draw: 0.0, submit_ns_per_draw: median(sub), host_calls_per_draw: 0.0, gpu_ms: median(gpu) }
}

/// One call class in a tight loop of `n` calls into one list, after the
/// state it needs: ns per call (median of `reps`), Close included.
fn iso(kit: &mut Kit, name: &str, n: usize, reps: usize, f: &dyn Fn(&Kit, &ID3D12GraphicsCommandList6, usize)) {
    let ls = lists(kit, 1, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let l6: ID3D12GraphicsCommandList6 = ls.lists[0].cast().expect("a list 6");
    let l = &ls.lists[0];
    let mut v = Vec::new();
    for _ in 0..reps + 2 {
        // SAFETY: the GPU is idle between reps (waited below).
        unsafe {
            ls.allocs[0].Reset().unwrap();
            l.Reset(&ls.allocs[0], None).unwrap();
            kit.prologue(l);
            l.SetGraphicsRootSignature(&kit.roots[0]);
            l.SetPipelineState(&kit.psos[0]);
            l.SetGraphicsRootDescriptorTable(3, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: kit.srv_base });
            l.SetGraphicsRootConstantBufferView(1, kit.cb_base);
            l.SetComputeRootSignature(&kit.croot);
            l.SetComputeRootUnorderedAccessView(1, kit.uav.GetGPUVirtualAddress());
            let t0 = Instant::now();
            for i in 0..n {
                f(kit, &l6, i);
            }
            l.Close().unwrap();
            v.push(now_ns(t0) / n as f64);
            kit.queue.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
        }
        kit.wait();
    }
    v.drain(..2);
    println!("iso,{name},{:.1}", median(v));
}

/// The debug layer's stored messages (`--debug`), printed and counted.
fn debug_messages(device: &ID3D12Device, phase: &str) {
    let Ok(q) = device.cast::<ID3D12InfoQueue>() else {
        println!("debug,no info queue");
        return;
    };
    // SAFETY: sizes from the queue; buffers of those sizes.
    unsafe {
        let n = q.GetNumStoredMessages();
        let mut seen: Vec<(String, u32)> = Vec::new();
        for i in 0..n {
            let mut len = 0usize;
            let _ = q.GetMessage(i, None, &mut len);
            let mut buf = vec![0u64; len.div_ceil(8)];
            let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if q.GetMessage(i, Some(m), &mut len).is_ok() {
                let text = format!("{:?},{}", (*m).Severity, std::ffi::CStr::from_ptr((*m).pDescription.cast()).to_string_lossy());
                match seen.iter_mut().find(|e| e.0 == text) {
                    Some(e) => e.1 += 1,
                    None => seen.push((text, 1)),
                }
            }
        }
        println!("debug,{phase},messages={n}");
        for (text, k) in seen {
            println!("debug,{phase},x{k},{text}");
        }
        q.ClearStoredMessages();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<u64>().ok());
    let only: Vec<String> = args
        .iter()
        .position(|a| a == "--only")
        .and_then(|i| args.get(i + 1))
        .map(|v| v.split(',').map(str::to_string).collect())
        .unwrap_or_default();
    let want = |m: &str| only.is_empty() || only.iter().any(|o| o == m);
    let frames = value("--frames").unwrap_or(20) as usize;
    let shape = Shape {
        lists: value("--lists").unwrap_or(200) as usize,
        draws: value("--draws").unwrap_or(50) as usize,
        dispatches: value("--dispatches").unwrap_or(15) as usize,
        run_max: value("--run-max").unwrap_or(7),
        mesh: false,
    };
    let started = Instant::now();
    let debug = args.iter().any(|a| a == "--debug");
    let mut kit = make_kit(debug);
    let mut shape = shape;
    shape.mesh = kit.mesh_psos.iter().any(Option::is_some) && !args.iter().any(|a| a == "--no-mesh");
    // SAFETY: an adapter description query.
    let adapter = unsafe {
        let luid = kit.device.GetAdapterLuid();
        let f: windows::Win32::Graphics::Dxgi::IDXGIFactory4 = windows::Win32::Graphics::Dxgi::CreateDXGIFactory1().unwrap();
        let a: windows::Win32::Graphics::Dxgi::IDXGIAdapter1 = f.EnumAdapterByLuid(luid).unwrap();
        let d = a.GetDesc1().unwrap();
        String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_string()
    };
    println!("adapter,{adapter}");
    println!(
        "shape,lists={},draws={},dispatches={},run_max={},mesh={},frames={frames}",
        shape.lists, shape.draws, shape.dispatches, shape.run_max, shape.mesh
    );
    let ts = timestamp_lists(&kit);
    if want("iso") {
        let n = 20_000;
        let reps = 9;
        let c8 = [7u32; 8];
        iso(&mut kit, "SetPipelineState(graphics, 64 alternating, same root)", n, reps, &|k, l, i| unsafe {
            l.SetPipelineState(&k.psos[(i * ROOTS) % PSOS])
        });
        iso(&mut kit, "SetGraphicsRootSignature(16 alternating)", n, reps, &|k, l, i| unsafe { l.SetGraphicsRootSignature(&k.roots[i % ROOTS]) });
        iso(&mut kit, "SetGraphicsRoot32BitConstants(8)", n, reps, &|_, l, i| unsafe {
            let mut v = c8;
            v[0] = i as u32;
            l.SetGraphicsRoot32BitConstants(0, 8, v.as_ptr().cast(), 0)
        });
        iso(&mut kit, "SetGraphicsRoot32BitConstant", n, reps, &|_, l, i| unsafe { l.SetGraphicsRoot32BitConstant(2, i as u32, 0) });
        iso(&mut kit, "SetGraphicsRootConstantBufferView", n, reps, &|k, l, i| unsafe {
            l.SetGraphicsRootConstantBufferView(1, k.cb_base + (i as u64 % CB_SLOTS) * 256)
        });
        iso(&mut kit, "SetGraphicsRootDescriptorTable", n, reps, &|k, l, i| unsafe {
            l.SetGraphicsRootDescriptorTable(3, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: k.srv_base + (i as u64 % 64) * k.srv_step })
        });
        iso(&mut kit, "DrawInstanced(no state change)", n, reps, &|_, l, _| unsafe { l.DrawInstanced(3, 1, 0, 0) });
        iso(&mut kit, "DrawIndexedInstanced(no state change)", n, reps, &|_, l, _| unsafe { l.DrawIndexedInstanced(3, 1, 0, 0, 0) });
        iso(&mut kit, "Constants(8)+DrawInstanced pair", n, reps, &|_, l, i| unsafe {
            let mut v = c8;
            v[0] = i as u32;
            l.SetGraphicsRoot32BitConstants(0, 8, v.as_ptr().cast(), 0);
            l.DrawInstanced(3, 1, 0, 0)
        });
        iso(&mut kit, "CBV+DrawInstanced pair", n, reps, &|k, l, i| unsafe {
            l.SetGraphicsRootConstantBufferView(1, k.cb_base + (i as u64 % CB_SLOTS) * 256);
            l.DrawInstanced(3, 1, 0, 0)
        });
        iso(&mut kit, "SetPipelineState+DrawInstanced pair(same root)", n, reps, &|k, l, i| unsafe {
            l.SetPipelineState(&k.psos[(i * ROOTS) % PSOS]);
            l.DrawInstanced(3, 1, 0, 0)
        });
        if shape.mesh {
            iso(&mut kit, "Constants(8)+DispatchMesh pair", n, reps, &|k, l, i| unsafe {
                if i == 0 {
                    l.SetGraphicsRootSignature(&k.roots[3 % ROOTS]);
                    l.SetPipelineState(k.mesh_psos[3].as_ref().unwrap());
                }
                let mut v = c8;
                v[0] = i as u32;
                l.SetGraphicsRoot32BitConstants(0, 8, v.as_ptr().cast(), 0);
                l.DispatchMesh(1, 1, 1)
            });
        }
        iso(&mut kit, "SetComputeRoot32BitConstants(12)+Dispatch pair", n, reps, &|k, l, i| unsafe {
            if i == 0 {
                l.SetPipelineState(&k.cpsos[0]);
            }
            let v = [i as u32; 12];
            l.SetComputeRoot32BitConstants(0, 12, v.as_ptr().cast(), 0);
            l.Dispatch(1, 1, 1)
        });
    }
    if debug {
        debug_messages(&kit.device, "iso");
    }
    let draws = (shape.lists * (shape.draws + shape.dispatches)) as f64;
    let mut rows = Vec::new();
    if want("empty") {
        rows.push(run_empty(&mut kit, &shape, frames, &ts));
    }
    if want("direct") {
        rows.push(run_direct(&mut kit, &shape, frames, &ts));
    }
    if want("ei") {
        rows.push(run_ei(&mut kit, &shape, frames, &ts));
    }
    if want("bundle") {
        let (a, b) = run_bundle(&mut kit, &shape, frames, &ts);
        rows.push(a);
        rows.push(b);
    }
    if want("reuse") {
        rows.push(run_reuse(&mut kit, &shape, frames, &ts));
    }
    if debug {
        debug_messages(&kit.device, "modes");
    }
    println!("# mode,name,record ns/command,submit ns/command,host calls/command,gpu ms/frame,commands/frame");
    for r in &rows {
        print_row(r, draws);
    }
    // SAFETY: the event this run made.
    unsafe {
        let _ = CloseHandle(kit.event);
    }
    println!("summary,seconds={:.1}", started.elapsed().as_secs_f64());
}
