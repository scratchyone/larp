//! The D3D12 arm, shaped like larp's Build #13 path: NGX SR/RR through the
//! core's D3D12 exports, Streamline DLSS-G + Reflex through the device
//! proxy, a direct queue made on the proxy and the swap chain made on the
//! proxied DXGI factory (manual hooking), HDR10 via SetColorSpace1, Present(0,
//! ALLOW_TEARING). Same synthetic inputs and passes as the Vulkan arm.

use crate::json::Json;
use crate::scene;
use crate::sl;
use crate::sl_abi as abi;
use crate::stats;
use crate::vkapp::{Arm, Run, Upscaler};
use crate::{Opts, say};
use std::ffi::c_void;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};
use windows::core::Interface;

const GEN_DXIL: &[u8] = include_bytes!("../shaders/out/gen.dxil");
const ENCODE_DXIL: &[u8] = include_bytes!("../shaders/out/encode.dxil");
const LOAD_DXIL: &[u8] = include_bytes!("../shaders/out/load.dxil");

const DEPTH_RING: usize = 8;
const HUD_RING: usize = 6;
const IN_FLIGHT: usize = 3;
const TS_PER_FRAME: u32 = 8;
const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

fn tex(d: &ID3D12Device, w: u32, h: u32, f: DXGI_FORMAT) -> ID3D12Resource {
    let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w as u64,
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: f,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        Alignment: 0,
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { d.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, UAV, None, &mut r) }.unwrap();
    r.unwrap()
}

fn buf(d: &ID3D12Device, size: u64, kind: D3D12_HEAP_TYPE, uav: bool) -> ID3D12Resource {
    let hp = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        Alignment: 0,
    };
    let state = if kind == D3D12_HEAP_TYPE_READBACK { D3D12_RESOURCE_STATE_COPY_DEST } else if uav { UAV } else { D3D12_RESOURCE_STATE_COMMON };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { d.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.unwrap();
    r.unwrap()
}

fn transition(cl: &ID3D12GraphicsCommandList, r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
    if from == to {
        return;
    }
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    };
    unsafe { cl.ResourceBarrier(&[b]) };
}

fn uav_barrier(cl: &ID3D12GraphicsCommandList) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
    };
    unsafe { cl.ResourceBarrier(&[b]) };
}

struct Pso {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pso(d: &ID3D12Device, dxil: &[u8], uavs: u32, consts: u32, buffer: bool) -> Pso {
    unsafe {
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: uavs,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: consts } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            if buffer {
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                }
            } else {
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range } },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                }
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: params.as_ptr(), ..Default::default() };
        let mut blob = None;
        let mut err = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut err)).unwrap();
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = d.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
        let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const c_void, BytecodeLength: dxil.len() },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = d.CreateComputePipelineState(&pd).unwrap();
        Pso { root, pso }
    }
}

pub fn run(o: &Opts, arm: &Arm) -> Result<Run, String> {
    let mut rep = Json::obj()
        .set("api", Json::from("d3d12"))
        .set("upscaler", Json::from(format!("{:?}", arm.upscaler)))
        .set("fg", Json::from(arm.fg))
        .set("reflex", Json::from(arm.reflex))
        .set("frames", Json::from(arm.frames));
    let use_sl = arm.fg || arm.reflex;
    let window = crate::win::Window::new(o.output[0] as i32, o.output[1] as i32, o.onscreen)?;
    let slx = if use_sl {
        let s = sl::load(&o.sl_dir)?;
        sl::init(&s, &[o.sl_dir.as_path(), o.dlss_dir.as_path()], sl::RENDER_API_D3D12, o.sl_log.as_deref())?;
        Some(s)
    } else {
        None
    };
    let factory: IDXGIFactory6 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.map_err(|e| e.to_string())?;
    let adapter: IDXGIAdapter1 = (0..8)
        .filter_map(|i| unsafe { factory.EnumAdapters1(i) }.ok())
        .find(|a| unsafe { a.GetDesc1() }.map(|d| d.VendorId == 0x10de).unwrap_or(false))
        .ok_or("no NVIDIA adapter")?;
    let ad = unsafe { adapter.GetDesc1() }.unwrap();
    let luid = ad.AdapterLuid;
    let mut luid_b = [0u8; 8];
    luid_b[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
    luid_b[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
    rep.put("adapter", Json::from(String::from_utf16_lossy(&ad.Description).trim_end_matches('\0').to_string()));
    let mut dev: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev) }.map_err(|e| format!("D3D12CreateDevice: {e}"))?;
    let device = dev.unwrap();

    let mut slf = None;
    let mut proxy_queue: Option<ID3D12CommandQueue> = None;
    let mut proxy_factory: Option<IDXGIFactory2> = None;
    if let Some(s) = &slx {
        let mut sup = Json::obj();
        for (feat, name) in [(abi::FEATURE_DLSS_G, "dlss_g"), (abi::FEATURE_REFLEX, "reflex"), (abi::FEATURE_PCL, "pcl")] {
            let code = sl::supported_luid(s, feat, &luid_b);
            sup.put(name, Json::from(abi::result_name(code)));
            if let Ok(r) = sl::requirements(s, feat) {
                sup.put(&format!("{name}_requirements"), r.json());
            }
        }
        rep.put("sl_supported", sup);
        let f = s.set_d3d_device.ok_or("no slSetD3DDevice")?;
        let code = unsafe { f(device.as_raw()) };
        if code != 0 {
            return Err(format!("slSetD3DDevice: {}", abi::result_name(code)));
        }
        slf = Some(sl::features(s)?);
        // queue on the device proxy; swap chain on the factory proxy (larp's slfg path)
        let mut raw = device.clone().into_raw();
        let code = unsafe { (s.upgrade_interface)(&mut raw) };
        if code != 0 {
            return Err(format!("slUpgradeInterface(device): {}", abi::result_name(code)));
        }
        let proxy_dev = unsafe { ID3D12Device::from_raw(raw) };
        let q: ID3D12CommandQueue = unsafe { proxy_dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.map_err(|e| e.to_string())?;
        proxy_queue = Some(q);
        let f2: IDXGIFactory2 = factory.cast().unwrap();
        let mut raw = f2.into_raw();
        let code = unsafe { (s.upgrade_interface)(&mut raw) };
        if code != 0 {
            return Err(format!("slUpgradeInterface(factory): {}", abi::result_name(code)));
        }
        proxy_factory = Some(unsafe { IDXGIFactory2::from_raw(raw) });
    }
    let (queue, present_queue): (ID3D12CommandQueue, ID3D12CommandQueue) = match &proxy_queue {
        Some(pq) => {
            let s = slx.as_ref().unwrap();
            let mut native = std::ptr::null_mut();
            let code = unsafe { (s.get_native_interface)(pq.as_raw(), &mut native) };
            if code != 0 || native.is_null() {
                return Err(format!("slGetNativeInterface(queue): {}", abi::result_name(code)));
            }
            (unsafe { ID3D12CommandQueue::from_raw(native) }, pq.clone())
        }
        None => {
            let q: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }.unwrap();
            (q.clone(), q)
        }
    };
    let freq = unsafe { queue.GetTimestampFrequency() }.unwrap_or(1) as f64;

    // NGX
    let mut ngx_rep = Json::obj();
    let ngx_fns = if arm.upscaler != Upscaler::None {
        let core = crate::ngx::load_core()?;
        ngx_rep.put("core", Json::from(core.path.clone()));
        Some(ngx_init(&core, &device, &o.dlss_dir, &mut ngx_rep)?)
    } else {
        None
    };
    rep.put("ngx", ngx_rep);

    // swap chain
    let [rw, rh] = o.render;
    let th = o.tex_h;
    let [ow, oh] = o.output;
    let mut allow_tearing = windows::core::BOOL(0);
    unsafe { factory.CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &mut allow_tearing as *mut _ as *mut c_void, 4) }.ok();
    let tearing = allow_tearing.as_bool();
    let scd = DXGI_SWAP_CHAIN_DESC1 {
        Width: ow,
        Height: oh,
        Format: DXGI_FORMAT_R10G10B10A2_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 4,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        Flags: if tearing { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32 } else { 0 },
        ..Default::default()
    };
    let f2: IDXGIFactory2 = proxy_factory.clone().unwrap_or_else(|| factory.cast().unwrap());
    let sc1: IDXGISwapChain1 = unsafe { f2.CreateSwapChainForHwnd(&present_queue, window.hwnd, &scd, None, None) }.map_err(|e| format!("CreateSwapChainForHwnd: {e}"))?;
    let sc: IDXGISwapChain3 = sc1.cast().unwrap();
    let cs_support = unsafe { sc.CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) }.unwrap_or(0);
    rep.put("hdr10_colorspace_present_support", Json::from(cs_support & 1 != 0));
    if arm.hdr {
        let r = unsafe { sc.SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) };
        rep.put("set_colorspace_hdr10", Json::from(format!("{r:?}")));
    }
    rep.put("tearing", Json::from(tearing));
    let backbuffers: Vec<ID3D12Resource> = (0..4).map(|i| unsafe { sc.GetBuffer(i) }.unwrap()).collect();

    // resources
    let color = tex(&device, rw, th, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let depth = tex(&device, rw, th, DXGI_FORMAT_R32_FLOAT);
    let mv = tex(&device, rw, th, DXGI_FORMAT_R16G16_FLOAT);
    let albedo = tex(&device, rw, th, DXGI_FORMAT_R8G8B8A8_UNORM);
    let specular = tex(&device, rw, th, DXGI_FORMAT_R8G8B8A8_UNORM);
    let normals = tex(&device, rw, th, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let hitd = tex(&device, rw, th, DXGI_FORMAT_R16_FLOAT);
    let out = tex(&device, ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT);
    let final_ = tex(&device, ow, oh, DXGI_FORMAT_R10G10B10A2_UNORM);
    let depth_ring: Vec<_> = (0..DEPTH_RING).map(|_| tex(&device, rw, th, DXGI_FORMAT_R32_FLOAT)).collect();
    let mv_ring: Vec<_> = (0..DEPTH_RING).map(|_| tex(&device, rw, th, DXGI_FORMAT_R16G16_FLOAT)).collect();
    let hud_ring: Vec<_> = (0..HUD_RING).map(|_| tex(&device, ow, oh, DXGI_FORMAT_R10G10B10A2_UNORM)).collect();
    let ui_ring: Vec<_> = (0..HUD_RING).map(|_| tex(&device, ow, oh, DXGI_FORMAT_R8G8B8A8_UNORM)).collect();
    let load_threads = 128 * 1024u32;
    let load_buf = buf(&device, load_threads as u64 * 4, D3D12_HEAP_TYPE_DEFAULT, true);
    let row_pitch = |w: u32, bpp: u32| (w * bpp).div_ceil(256) * 256;
    let out_rb = buf(&device, row_pitch(ow, 8) as u64 * oh as u64, D3D12_HEAP_TYPE_READBACK, false);
    let enc_rb = buf(&device, row_pitch(ow, 4) as u64 * oh as u64, D3D12_HEAP_TYPE_READBACK, false);
    let in_rb = buf(&device, (row_pitch(rw, 8) + row_pitch(rw, 4) * 2) as u64 * th as u64, D3D12_HEAP_TYPE_READBACK, false);
    let ts_rb = buf(&device, 8 * (TS_PER_FRAME * IN_FLIGHT as u32) as u64, D3D12_HEAP_TYPE_READBACK, false);

    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 64, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 })
    }
    .unwrap();
    let inc = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
    let cpu0 = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let gpu0 = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
    let uav_at = |slot: usize, r: &ID3D12Resource| unsafe {
        device.CreateUnorderedAccessView(r, None, None, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + slot * inc });
    };
    for (i, r) in [&color, &depth, &mv, &albedo, &specular, &normals, &hitd].into_iter().enumerate() {
        uav_at(i, r);
    }
    for h in 0..HUD_RING {
        let b = 8 + h * 4;
        uav_at(b, &out);
        uav_at(b + 1, &ui_ring[h]);
        uav_at(b + 2, &hud_ring[h]);
        uav_at(b + 3, &final_);
    }
    let gpu_at = |slot: usize| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + (slot * inc) as u64 };
    let gen_p = pso(&device, GEN_DXIL, 7, (size_of::<scene::GenParams>() / 4) as u32, false);
    let enc_p = pso(&device, ENCODE_DXIL, 4, (size_of::<scene::EncodeParams>() / 4) as u32, false);
    let load_p = pso(&device, LOAD_DXIL, 1, 4, true);

    let qheap: ID3D12QueryHeap = {
        let mut q: Option<ID3D12QueryHeap> = None;
        unsafe { device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: TS_PER_FRAME * IN_FLIGHT as u32, NodeMask: 0 }, &mut q) }.unwrap();
        q.unwrap()
    };
    let allocs: Vec<ID3D12CommandAllocator> = (0..=IN_FLIGHT).map(|_| unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap()).collect();
    let lists: Vec<ID3D12GraphicsCommandList> =
        (0..=IN_FLIGHT).map(|i| { let l: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocs[i], None) }.unwrap(); unsafe { l.Close() }.unwrap(); l }).collect();
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    let mut fence_val = 0u64;
    let wait_val = |v: u64| unsafe {
        if fence.GetCompletedValue() < v {
            fence.SetEventOnCompletion(v, event).unwrap();
            WaitForSingleObject(event, INFINITE);
        }
    };
    let heaps = [Some(heap.clone())];
    let ts_ms = |a: u64, b: u64| b.wrapping_sub(a) as f64 * 1000.0 / freq;

    // one-off list helper
    let mut once = |f: &mut dyn FnMut(&ID3D12GraphicsCommandList)| {
        let l = &lists[IN_FLIGHT];
        unsafe {
            allocs[IN_FLIGHT].Reset().unwrap();
            l.Reset(&allocs[IN_FLIGHT], None).unwrap();
        }
        f(l);
        unsafe {
            l.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            fence_val += 1;
            queue.Signal(&fence, fence_val).unwrap();
        }
        wait_val(fence_val);
    };

    // load calibration
    let mut iters = 0u32;
    if arm.load_ms > 0.0 {
        let mut probe = 4096u32;
        for pass in 0..4 {
            once(&mut |l| unsafe {
                l.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                l.SetComputeRootSignature(&load_p.root);
                l.SetPipelineState(&load_p.pso);
                let pc = [probe, load_threads, 0, 0];
                l.SetComputeRoot32BitConstants(0, 4, pc.as_ptr() as *const c_void, 0);
                l.SetComputeRootUnorderedAccessView(1, load_buf.GetGPUVirtualAddress());
                l.Dispatch(load_threads / 64, 1, 1);
                l.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                l.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &ts_rb, 0);
            });
            let ts = read_u64s(&ts_rb, 2);
            let ms = ts_ms(ts[0], ts[1]);
            if pass == 3 {
                rep.put("load_calibration", Json::from(format!("{probe} iterations = {ms:.2} ms (target {:.1})", arm.load_ms)));
                iters = probe;
            } else {
                probe = ((probe as f64 * arm.load_ms / ms.max(0.01)) as u32).clamp(16, 1 << 24);
            }
        }
    }

    // NGX feature
    let mut feature: *mut c_void = std::ptr::null_mut();
    if let Some(n) = &ngx_fns {
        let mut params = std::ptr::null_mut();
        unsafe { (n.allocate)(&mut params) };
        let map = crate::ngx::Map { params, layout: n.layout };
        let flags = crate::ngx::DLSS_IS_HDR | crate::ngx::DLSS_MV_LOW_RES | crate::ngx::DLSS_DEPTH_INVERTED | crate::ngx::DLSS_AUTO_EXPOSURE;
        let rr = arm.upscaler == Upscaler::Rr;
        crate::ngx::set_create(&map, [rw, rh], [ow, oh], flags, rr.then_some(true), if rr { crate::ngx::PRESET_E } else { crate::ngx::PRESET_M });
        let mut r = 0u32;
        let t0 = std::time::Instant::now();
        once(&mut |l| unsafe {
            let feat = if rr { crate::ngx::FEATURE_SUPER_SAMPLING_DENOISING } else { crate::ngx::FEATURE_SUPER_SAMPLING };
            r = (n.create)(l.as_raw(), feat, params, &mut feature);
        });
        rep.put("ngx_create", Json::from(format!("{} in {:.1} ms", crate::ngx::result_text(r), t0.elapsed().as_secs_f64() * 1000.0)));
        unsafe { (n.destroy)(params) };
        if !crate::ngx::succeeded(r) || feature.is_null() {
            return Err(format!("NGX D3D12 CreateFeature: {}", crate::ngx::result_text(r)));
        }
    }

    let viewport = abi::ViewportHandle::new(0);
    if let Some(f) = &slf {
        if arm.reflex {
            rep.put("reflex_set_options", Json::from(abi::result_name(sl::reflex_options(f, abi::REFLEX_LOW_LATENCY, o.frame_limit_us))));
        }
        if arm.fg {
            let mut opt = abi::DlssgOptions::new(if arm.dynamic_fps > 0.0 { abi::DLSSG_DYNAMIC } else { abi::DLSSG_ON });
            opt.dynamic_target_frame_rate = arm.dynamic_fps;
            opt.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
            opt.enable_user_interface_recomposition = abi::TRUE;
            opt.num_back_buffers = 4;
            opt.mvec_depth_width = rw;
            opt.mvec_depth_height = rh;
            opt.color_width = ow;
            opt.color_height = oh;
            opt.color_buffer_format = DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32;
            opt.mvec_buffer_format = DXGI_FORMAT_R16G16_FLOAT.0 as u32;
            opt.depth_buffer_format = DXGI_FORMAT_R32_FLOAT.0 as u32;
            opt.hud_less_buffer_format = DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32;
            opt.ui_buffer_format = DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32;
            rep.put("dlssg_set_options", Json::from(abi::result_name(unsafe { (f.dlssg_set_options)(&viewport, &opt) })));
            let mut stt = abi::DlssgState::default();
            let mut vo = opt;
            vo.flags |= 1 << 2;
            unsafe { (f.dlssg_get_state)(&viewport, &mut stt, &vo) };
            rep.put("dlssg_vram_estimate_mb", Json::from(stt.estimated_vram_usage_in_bytes as f64 / 1048576.0));
            rep.put("dlssg_vsync_support_available", Json::from(stt.is_vsync_support_available != 0));
            rep.put("dlssg_max_generated", Json::from(stt.num_frames_to_generate_max));
            rep.put("dlssg_dynamic_mfg_supported", Json::from(stt.is_dynamic_mfg_supported != 0));
        }
    }

    let (mut ts_load, mut ts_gen, mut ts_ngx, mut ts_enc, mut ts_frame, mut ts_gap) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut cpu_frame, mut present_ms, mut dlssg_shown) = (vec![], vec![], vec![]);
    let mut dlssg_status = std::collections::BTreeMap::<u32, u32>::new();
    let mut frame_fence = [0u64; IN_FLIGHT];
    let mut last_end: Option<u64> = None;
    let (mut output_bytes, mut input_hash, mut encoded_hash) = (None, None, None);
    let frame_dt = 1.0e6 / o.frame_limit_us.max(1) as f64;
    let start = std::time::Instant::now();
    let mut last = std::time::Instant::now();
    let mut ready_readback = false;
    for i in 0..arm.frames {
        window.pump();
        let slot = i as usize % IN_FLIGHT;
        let fr = scene::frame(i, frame_dt.max(1.0), rw, rh);
        let token = slx.as_ref().map(|s| sl::frame_token(s, i)).unwrap_or(std::ptr::null_mut());
        if let (Some(f), true) = (&slf, arm.reflex) {
            unsafe {
                (f.reflex_sleep)(token);
                (f.pcl_set_marker)(abi::SIMULATION_START, token);
                (f.pcl_set_marker)(abi::SIMULATION_END, token);
                (f.pcl_set_marker)(abi::RENDER_SUBMIT_START, token);
            }
        } else if !arm.reflex {
            let target = std::time::Duration::from_micros(o.frame_limit_us as u64);
            let el = last.elapsed();
            if el < target {
                std::thread::sleep(target - el);
            }
        }
        cpu_frame.push(last.elapsed().as_secs_f64() * 1000.0);
        last = std::time::Instant::now();
        wait_val(frame_fence[slot]);
        if i as usize >= IN_FLIGHT {
            let ts = read_u64s_at(&ts_rb, slot as u32 * TS_PER_FRAME, TS_PER_FRAME);
            if i as usize > IN_FLIGHT + 8 {
                ts_load.push(ts_ms(ts[0], ts[1]));
                ts_gen.push(ts_ms(ts[1], ts[2]));
                ts_ngx.push(ts_ms(ts[2], ts[3]));
                ts_enc.push(ts_ms(ts[3], ts[4]));
                ts_frame.push(ts_ms(ts[0], ts[5]));
                if let Some(e) = last_end {
                    ts_gap.push(ts_ms(e, ts[0]));
                }
            }
            last_end = Some(ts[5]);
        }
        if ready_readback {
            let outb = read_rows(&out_rb, oh, row_pitch(ow, 8), ow * 8);
            let enc = read_rows(&enc_rb, oh, row_pitch(ow, 4), ow * 4);
            let mut inb = read_rows_at(&in_rb, 0, th, row_pitch(rw, 8), rw * 8);
            let off1 = row_pitch(rw, 8) as u64 * th as u64;
            inb.extend(read_rows_at(&in_rb, off1, th, row_pitch(rw, 4), rw * 4));
            inb.extend(read_rows_at(&in_rb, off1 + row_pitch(rw, 4) as u64 * th as u64, th, row_pitch(rw, 4), rw * 4));
            input_hash = Some(stats::fnv(&inb));
            encoded_hash = Some(stats::fnv(&enc));
            if let Some(dir) = &o.dump_dir {
                let _ = std::fs::write(dir.join(format!("d3d12_{:?}_out.rgba16f", arm.upscaler)), &outb);
                let _ = std::fs::write(dir.join(format!("d3d12_{:?}_swap.r10g10b10a2", arm.upscaler)), &enc);
            }
            output_bytes = Some(outb);
            ready_readback = false;
        }
        let index = unsafe { sc.GetCurrentBackBufferIndex() } as usize;
        let bb = &backbuffers[index];
        let ring = i as usize % DEPTH_RING;
        let hud = i as usize % HUD_RING;
        let l = &lists[slot];
        let q0 = slot as u32 * TS_PER_FRAME;
        unsafe {
            allocs[slot].Reset().unwrap();
            l.Reset(&allocs[slot], None).unwrap();
            l.SetDescriptorHeaps(&heaps);
            l.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0);
            if iters > 0 {
                l.SetComputeRootSignature(&load_p.root);
                l.SetPipelineState(&load_p.pso);
                let pc = [iters, load_threads, 0, 0];
                l.SetComputeRoot32BitConstants(0, 4, pc.as_ptr() as *const c_void, 0);
                l.SetComputeRootUnorderedAccessView(1, load_buf.GetGPUVirtualAddress());
                l.Dispatch(load_threads / 64, 1, 1);
            }
            l.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 1);
            uav_barrier(l);
            l.SetComputeRootSignature(&gen_p.root);
            l.SetPipelineState(&gen_p.pso);
            let gp = scene::gen_params(&fr, i, [rw, rh], th);
            l.SetComputeRoot32BitConstants(0, (size_of::<scene::GenParams>() / 4) as u32, &gp as *const _ as *const c_void, 0);
            l.SetComputeRootDescriptorTable(1, gpu_at(0));
            l.Dispatch(rw.div_ceil(8), th.div_ceil(8), 1);
            uav_barrier(l);
            l.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 2);
            if let Some(n) = &ngx_fns {
                let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                for r in [&color, &depth, &mv, &albedo, &specular, &normals, &hitd] {
                    transition(l, r, UAV, srv);
                }
                let mut params = std::ptr::null_mut();
                (n.allocate)(&mut params);
                let map = crate::ngx::Map { params, layout: n.layout };
                map.set_d3d12(c"Color", color.as_raw());
                map.set_d3d12(c"Output", out.as_raw());
                map.set_d3d12(c"Depth", depth.as_raw());
                map.set_d3d12(c"MotionVectors", mv.as_raw());
                map.set_d3d12(c"ExposureTexture", std::ptr::null_mut());
                crate::ngx::set_eval_scalars(&map, [fr.jitter[0] as f32, fr.jitter[1] as f32], [1.0, 1.0], [rw, rh], frame_dt.recip() as f32 * 1000.0, i == 0);
                let wtv = scene::f32m(&scene::transpose(&fr.view));
                let vtc = scene::f32m(&scene::transpose(&fr.proj));
                if arm.upscaler == Upscaler::Rr {
                    map.set_d3d12(c"DLSS.Input.DiffuseAlbedo", albedo.as_raw());
                    map.set_d3d12(c"DLSS.Input.SpecularAlbedo", specular.as_raw());
                    map.set_d3d12(c"GBuffer.Normals", normals.as_raw());
                    map.set_d3d12(c"GBuffer.Roughness", std::ptr::null_mut());
                    map.set_d3d12(c"DLSSD.SpecularHitDistance", hitd.as_raw());
                    map.set_d3d12(c"GBuffer.SpecularMvec", std::ptr::null_mut());
                    map.set_pointer(c"WorldToViewMatrix", wtv.as_ptr().cast());
                    map.set_pointer(c"ViewToClipMatrix", vtc.as_ptr().cast());
                }
                let r = (n.evaluate)(l.as_raw(), feature, params, std::ptr::null());
                (n.destroy)(params);
                if !crate::ngx::succeeded(r) {
                    return Err(format!("NGX D3D12 evaluate frame {i}: {}", crate::ngx::result_text(r)));
                }
                l.SetDescriptorHeaps(&heaps);
                for r in [&color, &depth, &mv, &albedo, &specular, &normals, &hitd] {
                    transition(l, r, srv, UAV);
                }
            }
            uav_barrier(l);
            l.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 3);
            for (src, dst) in [(&depth, &depth_ring[ring]), (&mv, &mv_ring[ring])] {
                transition(l, src, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
                transition(l, dst, UAV, D3D12_RESOURCE_STATE_COPY_DEST);
                l.CopyResource(dst, src);
                transition(l, src, D3D12_RESOURCE_STATE_COPY_SOURCE, UAV);
                transition(l, dst, D3D12_RESOURCE_STATE_COPY_DEST, UAV);
            }
            l.SetComputeRootSignature(&enc_p.root);
            l.SetPipelineState(&enc_p.pso);
            let ep = scene::EncodeParams { size: [ow, oh, i, 0], nits: [100.0, 1000.0, 200.0, 0.0] };
            l.SetComputeRoot32BitConstants(0, (size_of::<scene::EncodeParams>() / 4) as u32, &ep as *const _ as *const c_void, 0);
            l.SetComputeRootDescriptorTable(1, gpu_at(8 + hud * 4));
            l.Dispatch(ow.div_ceil(8), oh.div_ceil(8), 1);
            uav_barrier(l);
            l.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 4);
            transition(l, bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
            transition(l, &final_, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
            l.CopyResource(bb, &final_);
            transition(l, &final_, D3D12_RESOURCE_STATE_COPY_SOURCE, UAV);
            if i == arm.readback_frame {
                transition(l, bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
                copy_to_rb(l, bb, &enc_rb, 0, ow, oh, DXGI_FORMAT_R10G10B10A2_UNORM, row_pitch(ow, 4));
                transition(l, bb, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
                transition(l, &out, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
                copy_to_rb(l, &out, &out_rb, 0, ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, row_pitch(ow, 8));
                transition(l, &out, D3D12_RESOURCE_STATE_COPY_SOURCE, UAV);
                let mut off = 0u64;
                for (r, f, bpp) in [(&color, DXGI_FORMAT_R16G16B16A16_FLOAT, 8u32), (&depth, DXGI_FORMAT_R32_FLOAT, 4), (&mv, DXGI_FORMAT_R16G16_FLOAT, 4)] {
                    transition(l, r, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    copy_to_rb(l, r, &in_rb, off, rw, th, f, row_pitch(rw, bpp));
                    transition(l, r, D3D12_RESOURCE_STATE_COPY_SOURCE, UAV);
                    off += row_pitch(rw, bpp) as u64 * th as u64;
                }
            }
            transition(l, bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
            l.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0 + 5);
            l.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, q0, 6, &ts_rb, q0 as u64 * 8);
            l.Close().unwrap();
        }
        if let (Some(s), true) = (&slx, arm.fg) {
            let r = |x: &ID3D12Resource| abi::Resource::texture(x.as_raw(), UAV.0 as u32);
            let (mut rd, mut rm, mut rhud, mut rui) = (r(&depth_ring[ring]), r(&mv_ring[ring]), r(&hud_ring[hud]), r(&ui_ring[hud]));
            let tags = [
                abi::ResourceTag::new(&mut rd, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized([rw, rh])),
                abi::ResourceTag::new(&mut rm, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized([rw, rh])),
                abi::ResourceTag::new(&mut rhud, abi::BUFFER_HUDLESS_COLOR, abi::VALID_UNTIL_PRESENT, abi::Extent::sized([ow, oh])),
                abi::ResourceTag::new(&mut rui, abi::BUFFER_UI_COLOR_AND_ALPHA, abi::VALID_UNTIL_PRESENT, abi::Extent::sized([ow, oh])),
                abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_BACKBUFFER, abi::ONLY_VALID_NOW, abi::Extent::sized([ow, oh])),
            ];
            let code = unsafe { (s.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
            if code != 0 && i < 3 {
                say!("d3d12 slSetTagForFrame frame {i}: {}", abi::result_name(code));
            }
            let k = scene::sl_constants(&fr, [rw, rh], i == 0);
            unsafe { (s.set_constants)(&k, token, &viewport) };
        }
        unsafe {
            queue.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            fence_val += 1;
            queue.Signal(&fence, fence_val).unwrap();
            frame_fence[slot] = fence_val;
        }
        if i == arm.readback_frame {
            wait_val(fence_val);
            ready_readback = true;
        }
        if let (Some(f), true) = (&slf, arm.reflex) {
            unsafe {
                (f.pcl_set_marker)(abi::RENDER_SUBMIT_END, token);
                (f.pcl_set_marker)(abi::PRESENT_START, token);
            }
        }
        let t = std::time::Instant::now();
        let hr = unsafe { sc.Present(0, if tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) }) };
        present_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        if let (Some(f), true) = (&slf, arm.reflex) {
            unsafe { (f.pcl_set_marker)(abi::PRESENT_END, token) };
        }
        if hr.is_err() {
            return Err(format!("Present frame {i}: {hr:?}"));
        }
        if let (Some(f), true) = (&slf, arm.fg) {
            let mut stt = abi::DlssgState::default();
            unsafe { (f.dlssg_get_state)(&viewport, &mut stt, std::ptr::null()) };
            *dlssg_status.entry(stt.status).or_default() += 1;
            dlssg_shown.push(stt.num_frames_actually_presented as f64);
        }
    }
    let wall = start.elapsed().as_secs_f64();
    wait_val(fence_val);
    if ready_readback {
        let outb = read_rows(&out_rb, oh, row_pitch(ow, 8), ow * 8);
        output_bytes = Some(outb);
    }
    rep.put(
        "gpu",
        Json::obj()
            .set("load_ms", stats::summary(&mut ts_load))
            .set("gen_ms", stats::summary(&mut ts_gen))
            .set("ngx_eval_ms", stats::summary(&mut ts_ngx))
            .set("encode_ms", stats::summary(&mut ts_enc))
            .set("title_frame_ms", stats::summary(&mut ts_frame))
            .set("title_queue_gap_ms", stats::summary(&mut ts_gap)),
    );
    rep.put(
        "cpu",
        Json::obj()
            .set("frame_ms", stats::summary(&mut cpu_frame))
            .set("present_call_ms", stats::summary(&mut present_ms))
            .set("wall_s", Json::from(wall))
            .set("title_fps", Json::from(arm.frames as f64 / wall)),
    );
    if arm.fg {
        rep.put(
            "dlssg",
            Json::obj()
                .set("frames_presented_per_title_frame", stats::summary(&mut dlssg_shown))
                .set("status_counts", Json::strs(&dlssg_status.iter().map(|(k, v)| format!("0x{k:x}: {v}")).collect::<Vec<_>>())),
        );
    }
    if let (Some(f), true) = (&slf, arm.reflex) {
        rep.put("reflex_state", sl::reflex_summary(f));
    }
    if let (Some(n), false) = (&ngx_fns, feature.is_null()) {
        unsafe { (n.release)(feature) };
    }
    drop(backbuffers);
    drop(sc);
    if let Some(s) = &slx {
        unsafe { (s.shutdown)() };
    }
    Ok(Run { report: rep, output: output_bytes, input_hash, encoded_hash })
}

#[allow(clippy::too_many_arguments)]
fn copy_to_rb(l: &ID3D12GraphicsCommandList, src: &ID3D12Resource, dst: &ID3D12Resource, offset: u64, w: u32, h: u32, f: DXGI_FORMAT, pitch: u32) {
    unsafe {
        let s = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(src), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        let d = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(dst),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offset, Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: f, Width: w, Height: h, Depth: 1, RowPitch: pitch } },
            },
        };
        l.CopyTextureRegion(&d, 0, 0, 0, &s, None);
    }
}

fn map_read(r: &ID3D12Resource) -> *const u8 {
    let mut p = std::ptr::null_mut();
    unsafe { r.Map(0, None, Some(&mut p)) }.unwrap();
    p as *const u8
}

fn read_u64s(r: &ID3D12Resource, n: u32) -> Vec<u64> {
    read_u64s_at(r, 0, n)
}

fn read_u64s_at(r: &ID3D12Resource, first: u32, n: u32) -> Vec<u64> {
    let p = map_read(r);
    let v = unsafe { std::slice::from_raw_parts((p as *const u64).add(first as usize), n as usize) }.to_vec();
    unsafe { r.Unmap(0, None) };
    v
}

fn read_rows(r: &ID3D12Resource, h: u32, pitch: u32, row: u32) -> Vec<u8> {
    read_rows_at(r, 0, h, pitch, row)
}

fn read_rows_at(r: &ID3D12Resource, offset: u64, h: u32, pitch: u32, row: u32) -> Vec<u8> {
    let p = map_read(r);
    let mut out = Vec::with_capacity((h * row) as usize);
    for y in 0..h {
        let s = unsafe { std::slice::from_raw_parts(p.add(offset as usize + (y * pitch) as usize), row as usize) };
        out.extend_from_slice(s);
    }
    unsafe { r.Unmap(0, None) };
    out
}

struct NgxD3d {
    allocate: crate::ngx::GetParams,
    destroy: crate::ngx::DestroyParams,
    create: crate::ngx::CreateFeature,
    evaluate: crate::ngx::EvaluateFeature,
    release: crate::ngx::ReleaseFeature,
    layout: crate::ngx::Layout,
}

fn ngx_init(core: &crate::ngx::Core, device: &ID3D12Device, dlss_dir: &std::path::Path, rep: &mut Json) -> Result<NgxD3d, String> {
    use crate::ngx::*;
    let e = |n: &std::ffi::CStr| export(core.module, n).ok_or(format!("NGX core has no {}", n.to_string_lossy()));
    let init: D3d12InitProjectId = unsafe { std::mem::transmute(e(c"NVSDK_NGX_D3D12_Init_ProjectID")?) };
    let caps: GetParams = unsafe { std::mem::transmute(e(c"NVSDK_NGX_D3D12_GetCapabilityParameters")?) };
    let allocate: GetParams = unsafe { std::mem::transmute(e(c"NVSDK_NGX_D3D12_AllocateParameters")?) };
    let destroy: DestroyParams = unsafe { std::mem::transmute(e(c"NVSDK_NGX_D3D12_DestroyParameters")?) };
    let create: CreateFeature = unsafe { std::mem::transmute(e(c"NVSDK_NGX_D3D12_CreateFeature")?) };
    let evaluate: EvaluateFeature = unsafe { std::mem::transmute(e(c"NVSDK_NGX_D3D12_EvaluateFeature")?) };
    let release: ReleaseFeature = unsafe { std::mem::transmute(e(c"NVSDK_NGX_D3D12_ReleaseFeature")?) };
    let dir = wide(&dlss_dir.to_string_lossy());
    let paths = [dir.as_ptr()];
    let info = CommonInfo { paths: paths.as_ptr(), path_count: 1, internal: std::ptr::null_mut(), log: None, log_level: 0, other_sinks_off: false };
    let data = wide(&std::env::temp_dir().to_string_lossy());
    let r = unsafe { init(c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10".as_ptr().cast(), 0, c"1.0".as_ptr().cast(), data.as_ptr(), device.as_raw(), VERSION_API, &info) };
    rep.put("d3d12_init", Json::from(result_text(r)));
    if !succeeded(r) {
        return Err(format!("NVSDK_NGX_D3D12_Init_ProjectID: {}", result_text(r)));
    }
    let layout = probe(allocate, destroy).ok_or("NGX parameter map layout unknown")?;
    let mut cp = std::ptr::null_mut();
    unsafe { caps(&mut cp) };
    if !cp.is_null() {
        let m = Map { params: cp, layout };
        rep.put("sr_available", Json::from(format!("{:?}", m.get_i32(c"SuperSampling.Available"))));
        rep.put("rr_available", Json::from(format!("{:?}", m.get_i32(c"SuperSamplingDenoising.Available"))));
        unsafe { destroy(cp) };
    }
    Ok(NgxD3d { allocate, destroy, create, evaluate, release, layout })
}
