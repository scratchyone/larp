//! vk-pso-bench: the same real host pipelines larp hands the D3D12 driver, made on Vulkan in
//! the ways a native Vulkan backend could make them, timed on the same card.
//!
//! Reads a pipeline probe pack (`LARP_PSO_PROBE_DIR`, the input of `tools/pso-probe`), turns
//! each record's DXIL into SPIR-V with dxil-spirv (vkd3d-proton's converter, `--bindless`), and
//! then, per mode, in a process of its own (the driver keys its disk cache by executable, so a
//! renamed copy starts cold):
//!
//! - `caps`: the device and the features the modes need.
//! - `convert`: DXIL to SPIR-V for every distinct shader, kept in `<out>/spv` for the others.
//! - `pipe`: one monolithic pipeline per distinct record (what vkd3d-proton does for a PSO).
//! - `shobj`: one `VK_EXT_shader_object` per distinct shader, unlinked; then every record is
//!   recorded as a draw (bind, all dynamic state, draw) twice, never submitted, to show any
//!   cost the driver moves to first use.
//! - `gpl`: graphics pipeline libraries (vertex input, pre-rasterization, fragment shader,
//!   fragment output) per distinct part, then a fast link (no link-time optimisation) per record.
//!
//! Nothing is submitted to the GPU, no window is made, and nothing but `<out>` is written.

mod map;
mod pack;
mod reflect;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ash::vk;

use pack::{Blend, Depth, Element, Raster};

struct Args {
    pack: String,
    mode: String,
    out: PathBuf,
    dxil_spirv: PathBuf,
    only: Option<String>,
    limit: usize,
    threads: usize,
    cache: Option<PathBuf>,
    stats: bool,
    lto: bool,
    binaries: Option<PathBuf>,
    per_kind: usize,
}

static OUT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

fn args() -> Args {
    let a: Vec<String> = std::env::args().collect();
    let usage = "vk-pso-bench <pack> caps|subset|convert|pipe|shobj|gpl [--out DIR] [--dxil-spirv EXE] [--only compute|graphics|mesh] [--limit N] [--threads N] [--cache FILE] [--stats] [--lto] [--binaries DIR] [--per-kind N]";
    if a.len() < 3 {
        eprintln!("{usage}");
        std::process::exit(2);
    }
    let value = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
    Args {
        pack: a[1].clone(),
        mode: a[2].clone(),
        out: value("--out").map_or_else(|| PathBuf::from("vk-pso-bench-out"), PathBuf::from),
        dxil_spirv: value("--dxil-spirv").map_or_else(
            || {
                let w = exe_dir.join("dxil-spirv.exe");
                if w.exists() { w } else { exe_dir.join("dxil-spirv") }
            },
            PathBuf::from,
        ),
        only: value("--only"),
        limit: value("--limit").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
        threads: value("--threads").and_then(|v| v.parse().ok()).unwrap_or(1).max(1),
        cache: value("--cache").map(PathBuf::from),
        stats: a.iter().any(|x| x == "--stats"),
        lto: a.iter().any(|x| x == "--lto"),
        binaries: value("--binaries").map(PathBuf::from),
        per_kind: value("--per-kind").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
    }
}

/// One distinct shader: its stage and DXIL.
struct Shader {
    stage: vk::ShaderStageFlags,
    dxil: Vec<u8>,
    spv: Option<Vec<u32>>,
}

/// One distinct pipeline of the pack, decoded.
struct Pipe {
    /// Index in the loaded (and `subset`) order.
    idx: usize,
    kind: u8,
    stages: Vec<(vk::ShaderStageFlags, u64)>,
    blend: Blend,
    raster: Raster,
    depth: Depth,
    elements: Vec<Element>,
    topo: u32,
    rt: Vec<vk::Format>,
    ds: vk::Format,
    samples: u32,
    sample_mask: u32,
    vi_key: u64,
    pre_key: u64,
    fs_key: u64,
    fo_key: u64,
}

impl Pipe {
    fn shader(&self, s: vk::ShaderStageFlags) -> Option<u64> {
        self.stages.iter().find(|(st, _)| *st == s).map(|(_, h)| *h)
    }
    fn is_mesh(&self) -> bool {
        self.shader(vk::ShaderStageFlags::MESH_EXT).is_some()
    }
    fn is_compute(&self) -> bool {
        self.shader(vk::ShaderStageFlags::COMPUTE).is_some()
    }
}

fn stage_of(kind: i32) -> Option<vk::ShaderStageFlags> {
    Some(match kind {
        pack::VS => vk::ShaderStageFlags::VERTEX,
        pack::PS => vk::ShaderStageFlags::FRAGMENT,
        pack::DS => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        pack::HS => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        pack::GS => vk::ShaderStageFlags::GEOMETRY,
        pack::CS => vk::ShaderStageFlags::COMPUTE,
        pack::AS => vk::ShaderStageFlags::TASK_EXT,
        pack::MS => vk::ShaderStageFlags::MESH_EXT,
        _ => return None,
    })
}

fn load(a: &Args) -> (Vec<Pipe>, HashMap<u64, Shader>, usize, Vec<Vec<u8>>) {
    let records = pack::read(&a.pack);
    let total = records.len();
    let mut shaders: HashMap<u64, Shader> = HashMap::new();
    let mut seen = std::collections::HashSet::new();
    let mut per_kind: HashMap<u8, usize> = HashMap::new();
    let mut pipes = Vec::new();
    let mut raws = Vec::new();
    for r in records {
        let kind = pack::KINDS.get(r.kind as usize).copied().unwrap_or("?");
        if let Some(o) = &a.only
            && !(kind == o || (o == "graphics" && kind == "graphics-bounds"))
        {
            continue;
        }
        let mut whole = Vec::new();
        for s in &r.subs {
            whole.extend_from_slice(&s.kind.to_le_bytes());
            whole.extend_from_slice(&(s.data.len() as u32).to_le_bytes());
            whole.extend_from_slice(&s.data);
        }
        if !seen.insert(pack::hash(&[&whole])) {
            continue;
        }
        if pipes.len() >= a.limit {
            break;
        }
        let taken = per_kind.entry(r.kind).or_insert(0usize);
        if *taken >= a.per_kind {
            continue;
        }
        *taken += 1;
        let sub = |k: i32| r.subs.iter().find(|s| s.kind == k).map(|s| s.data.as_slice());
        let mut stages = Vec::new();
        for s in &r.subs {
            if !pack::is_shader(s.kind) || s.data.is_empty() {
                continue;
            }
            let Some(stage) = stage_of(s.kind) else { continue };
            let h = pack::hash(&[&s.kind.to_le_bytes(), &s.data]);
            shaders.entry(h).or_insert_with(|| Shader { stage, dxil: s.data.clone(), spv: None });
            stages.push((stage, h));
        }
        let empty: &[u8] = &[];
        let rtf = sub(pack::RT_FORMATS).unwrap_or(empty);
        let count = pack::u32_of(rtf, 8).min(8);
        let rt = (0..count).map(|i| map::format(pack::u32_of(rtf, i as usize)).0).collect();
        let ds = map::format(sub(pack::DS_FORMAT).map_or(0, |d| pack::u32_of(d, 0))).0;
        let (depth_bytes, bounds) = match sub(pack::DEPTH_STENCIL1) {
            Some(d) => (d, true),
            None => (sub(pack::DEPTH_STENCIL).unwrap_or(empty), false),
        };
        let samples = sub(pack::SAMPLE_DESC).map_or(1, |d| pack::u32_of(d, 0)).max(1);
        let sample_mask = sub(pack::SAMPLE_MASK).map_or(u32::MAX, |d| pack::u32_of(d, 0));
        let shader_hash = |k: i32| {
            r.subs
                .iter()
                .find(|s| s.kind == k && !s.data.is_empty())
                .map_or(0, |s| pack::hash(&[&s.kind.to_le_bytes(), &s.data]))
                .to_le_bytes()
        };
        let il = sub(pack::INPUT_LAYOUT).unwrap_or(empty);
        let topo = sub(pack::TOPOLOGY).map_or(3, |d| pack::u32_of(d, 0));
        let strip = sub(pack::IB_STRIP_CUT).unwrap_or(empty);
        let ras = sub(pack::RASTERIZER).unwrap_or(empty);
        let bl = sub(pack::BLEND).unwrap_or(empty);
        let sd = sub(pack::SAMPLE_DESC).unwrap_or(empty);
        let sm = sub(pack::SAMPLE_MASK).unwrap_or(empty);
        let dsf = sub(pack::DS_FORMAT).unwrap_or(empty);
        raws.push(r.raw.clone());
        pipes.push(Pipe {
            idx: pipes.len(),
            kind: r.kind,
            vi_key: pack::hash(&[il, &topo.to_le_bytes(), strip, &shader_hash(pack::VS)]),
            pre_key: pack::hash(&[&shader_hash(pack::VS), &shader_hash(pack::AS), &shader_hash(pack::MS), ras, &topo.to_le_bytes()]),
            fs_key: pack::hash(&[&shader_hash(pack::PS), depth_bytes, sd, sm, dsf, &[bounds as u8]]),
            fo_key: pack::hash(&[rtf, dsf, bl, sd, sm]),
            stages,
            blend: pack::blend(bl),
            raster: pack::raster(ras),
            depth: pack::depth(depth_bytes, bounds),
            elements: pack::input_layout(il),
            topo,
            rt,
            ds,
            samples,
            sample_mask,
        });
    }
    (pipes, shaders, total, raws)
}

/// Runs `f` over `0..n` on `threads` threads; each item's milliseconds and result, and the wall time.
fn timed<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> Result<T, String> + Sync) -> (Vec<(f64, Result<T, String>)>, f64) {
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<(f64, Result<T, String>)>>> = Mutex::new((0..n).map(|_| None).collect());
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads.min(n.max(1)) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let t = Instant::now();
                    let r = f(i);
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    out.lock().unwrap()[i] = Some((ms, r));
                }
            });
        }
    });
    let wall = start.elapsed().as_secs_f64() * 1e3;
    (out.into_inner().unwrap().into_iter().map(|x| x.expect("every item ran")).collect(), wall)
}

fn summary<T>(what: &str, threads: usize, items: &[(f64, Result<T, String>)], wall: f64) -> f64 {
    let mut ms: Vec<f64> = items.iter().filter(|(_, r)| r.is_ok()).map(|(m, _)| *m).collect();
    ms.sort_by(f64::total_cmp);
    let failed = items.len() - ms.len();
    let sum: f64 = ms.iter().sum();
    let q = |p: f64| if ms.is_empty() { 0.0 } else { ms[((ms.len() - 1) as f64 * p).round() as usize] };
    println!(
        "summary,{what},ok {},failed {failed},sum {sum:.1} ms,mean {:.3} ms,p50 {:.3},p90 {:.3},p99 {:.3},max {:.3},threads {threads},wall {wall:.1} ms",
        ms.len(),
        if ms.is_empty() { 0.0 } else { sum / ms.len() as f64 },
        q(0.5),
        q(0.9),
        q(0.99),
        q(1.0),
    );
    let mut errors: BTreeMap<String, usize> = BTreeMap::new();
    for (_, r) in items {
        if let Err(e) = r {
            *errors.entry(e.clone()).or_default() += 1;
        }
    }
    for (e, n) in errors.iter().take(8) {
        println!("error,{what},{n},{e}");
    }
    if let Some(dir) = OUT.get() {
        let mut csv = String::from("i,ms,ok\n");
        for (i, (ms, r)) in items.iter().enumerate() {
            csv += &format!("{i},{ms:.4},{}\n", r.is_ok() as u8);
        }
        let _ = std::fs::write(dir.join(format!("items-{what}.csv")), csv);
    }
    sum
}

fn spv_path(a: &Args, h: u64) -> PathBuf {
    a.out.join("spv").join(format!("{h:016x}.spv"))
}

fn convert_one(a: &Args, h: u64, dxil: &[u8]) -> Result<Vec<u32>, String> {
    let dir = a.out.join("spv");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let input = dir.join(format!("{h:016x}.dxil"));
    let output = spv_path(a, h);
    if dxil.starts_with(&0x0723_0203u32.to_le_bytes()) {
        // A synthetic test pack carries SPIR-V where DXIL would be.
        std::fs::write(&output, dxil).map_err(|e| e.to_string())?;
        return read_spv(&output);
    }
    std::fs::write(&input, dxil).map_err(|e| e.to_string())?;
    let run = std::process::Command::new(&a.dxil_spirv).arg(&input).arg("--output").arg(&output).arg("--bindless").output();
    let _ = std::fs::remove_file(&input);
    match run {
        Ok(o) if o.status.success() => read_spv(&output),
        Ok(o) => {
            let _ = std::fs::remove_file(&output);
            Err(format!("dxil-spirv: {}", String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or("failed").replace(',', ";")))
        }
        Err(e) => Err(format!("dxil-spirv: {e}")),
    }
}

fn read_spv(p: &Path) -> Result<Vec<u32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("no spv: {e}"))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

struct Ctx {
    /// Keeps the loader library mapped: dropping it unloads the trampolines the device calls.
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    family: u32,
    so: Option<ash::ext::shader_object::Device>,
    mesh: Option<ash::ext::mesh_shader::Device>,
    mem: vk::PhysicalDeviceMemoryProperties,
    pd: vk::PhysicalDevice,
    logic_op: bool,
    max_push: u32,
    fast_link: bool,
    cache: vk::PipelineCache,
    pflags: vk::PipelineCreateFlags,
    retain: bool,
    pexec: Option<ash::khr::pipeline_executable_properties::Device>,
    binary_uuid: [u8; 16],
}

fn has(exts: &[String], name: &std::ffi::CStr) -> bool {
    exts.iter().any(|e| e.as_bytes() == name.to_bytes())
}

unsafe fn context(a: &Args) -> Result<Ctx, String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("no Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3).application_name(c"vk-pso-bench");
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("vkCreateInstance: {e}"))?;
        let pds = instance.enumerate_physical_devices().map_err(|e| e.to_string())?;
        let pd = *pds
            .iter()
            .find(|&&p| instance.get_physical_device_properties(p).vendor_id == 0x10de)
            .or_else(|| pds.iter().find(|&&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU))
            .or(pds.first())
            .ok_or("no Vulkan device")?;
        let props = instance.get_physical_device_properties(pd);
        println!(
            "device,{},driver {}.{},api {}.{}.{}",
            props.device_name_as_c_str().unwrap_or_default().to_string_lossy(),
            props.driver_version >> 22,
            (props.driver_version >> 14) & 0xFF,
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version)
        );
        let exts: Vec<String> = instance
            .enumerate_device_extension_properties(pd)
            .map_err(|e| e.to_string())?
            .iter()
            .map(|e| e.extension_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned())
            .collect();
        let wanted: Vec<&std::ffi::CStr> = [
            ash::ext::mesh_shader::NAME,
            ash::ext::shader_object::NAME,
            ash::khr::pipeline_library::NAME,
            ash::ext::graphics_pipeline_library::NAME,
            ash::ext::extended_dynamic_state3::NAME,
            ash::ext::vertex_input_dynamic_state::NAME,
            ash::ext::robustness2::NAME,
            ash::khr::deferred_host_operations::NAME,
            ash::khr::acceleration_structure::NAME,
            ash::khr::ray_query::NAME,
            ash::nv::compute_shader_derivatives::NAME,
            ash::khr::fragment_shader_barycentric::NAME,
            ash::ext::fragment_shader_interlock::NAME,
            ash::ext::shader_image_atomic_int64::NAME,
            ash::ext::shader_stencil_export::NAME,
            ash::ext::mutable_descriptor_type::NAME,
            ash::khr::pipeline_executable_properties::NAME,
        ]
        .into_iter()
        .filter(|n| has(&exts, n))
        .collect();
        let on = |n: &std::ffi::CStr| wanted.iter().any(|w| *w == n);
        for n in &wanted {
            println!("extension,{}", n.to_string_lossy());
        }

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut so = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
        let mut gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut vid = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
        let mut rob = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut lock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        let mut a64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
        let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut so_props = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
        let mut pexec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default();

        macro_rules! chain {
            () => {{
                f11.p_next = std::ptr::null_mut();
                f12.p_next = std::ptr::null_mut();
                f13.p_next = std::ptr::null_mut();
                mesh.p_next = std::ptr::null_mut();
                so.p_next = std::ptr::null_mut();
                gpl.p_next = std::ptr::null_mut();
                eds3.p_next = std::ptr::null_mut();
                vid.p_next = std::ptr::null_mut();
                rob.p_next = std::ptr::null_mut();
                accel.p_next = std::ptr::null_mut();
                rq.p_next = std::ptr::null_mut();
                deriv.p_next = std::ptr::null_mut();
                bary.p_next = std::ptr::null_mut();
                lock.p_next = std::ptr::null_mut();
                a64.p_next = std::ptr::null_mut();
                mutable.p_next = std::ptr::null_mut();
                pexec.p_next = std::ptr::null_mut();
                f2.p_next = std::ptr::null_mut();
                let mut c = &mut f2;
                let mut link = |p: *mut vk::BaseOutStructure<'static>| {
                    (*p).p_next = c.p_next.cast();
                    c.p_next = p.cast();
                };
                link((&mut f11 as *mut vk::PhysicalDeviceVulkan11Features).cast());
                link((&mut f12 as *mut vk::PhysicalDeviceVulkan12Features).cast());
                link((&mut f13 as *mut vk::PhysicalDeviceVulkan13Features).cast());
                if on(ash::ext::mesh_shader::NAME) { link((&mut mesh as *mut vk::PhysicalDeviceMeshShaderFeaturesEXT).cast()); }
                if on(ash::ext::shader_object::NAME) { link((&mut so as *mut vk::PhysicalDeviceShaderObjectFeaturesEXT).cast()); }
                if on(ash::ext::graphics_pipeline_library::NAME) { link((&mut gpl as *mut vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT).cast()); }
                if on(ash::ext::extended_dynamic_state3::NAME) { link((&mut eds3 as *mut vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT).cast()); }
                if on(ash::ext::vertex_input_dynamic_state::NAME) { link((&mut vid as *mut vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT).cast()); }
                if on(ash::ext::robustness2::NAME) { link((&mut rob as *mut vk::PhysicalDeviceRobustness2FeaturesEXT).cast()); }
                if on(ash::khr::acceleration_structure::NAME) { link((&mut accel as *mut vk::PhysicalDeviceAccelerationStructureFeaturesKHR).cast()); }
                if on(ash::khr::ray_query::NAME) { link((&mut rq as *mut vk::PhysicalDeviceRayQueryFeaturesKHR).cast()); }
                if on(ash::nv::compute_shader_derivatives::NAME) { link((&mut deriv as *mut vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV).cast()); }
                if on(ash::khr::fragment_shader_barycentric::NAME) { link((&mut bary as *mut vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR).cast()); }
                if on(ash::ext::fragment_shader_interlock::NAME) { link((&mut lock as *mut vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT).cast()); }
                if on(ash::ext::shader_image_atomic_int64::NAME) { link((&mut a64 as *mut vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT).cast()); }
                if on(ash::ext::mutable_descriptor_type::NAME) { link((&mut mutable as *mut vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT).cast()); }
                if on(ash::khr::pipeline_executable_properties::NAME) { link((&mut pexec as *mut vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR).cast()); }
                let _ = &mut c;
            }};
        }
        chain!();
        instance.get_physical_device_features2(pd, &mut f2);
        // As the game runs: no robustness the D3D12 path does not have, nothing multi-device.
        f2.features.robust_buffer_access = vk::FALSE;
        f12.buffer_device_address_capture_replay = vk::FALSE;
        f12.buffer_device_address_multi_device = vk::FALSE;
        f13.robust_image_access = vk::FALSE;
        mesh.multiview_mesh_shader = vk::FALSE;
        mesh.primitive_fragment_shading_rate_mesh_shader = vk::FALSE;
        rob.robust_buffer_access2 = vk::FALSE;
        rob.robust_image_access2 = vk::FALSE;
        accel.acceleration_structure_capture_replay = vk::FALSE;
        println!(
            "features,shaderObject {},graphicsPipelineLibrary {},meshShader {},taskShader {},logicOp {},descriptorIndexing UAB storage {} uniform {} sampled {}",
            so.shader_object, gpl.graphics_pipeline_library, mesh.mesh_shader, mesh.task_shader, f2.features.logic_op,
            f12.descriptor_binding_storage_buffer_update_after_bind, f12.descriptor_binding_uniform_buffer_update_after_bind, f12.descriptor_binding_sampled_image_update_after_bind
        );
        let mut p2 = vk::PhysicalDeviceProperties2::default();
        if on(ash::ext::graphics_pipeline_library::NAME) {
            p2 = p2.push_next(&mut gpl_props);
        }
        if on(ash::ext::shader_object::NAME) {
            p2 = p2.push_next(&mut so_props);
        }
        instance.get_physical_device_properties2(pd, &mut p2);
        let fast_link = gpl_props.graphics_pipeline_library_fast_linking == vk::TRUE;
        println!(
            "gpl,fastLinking {},independentInterpolationDecoration {}",
            gpl_props.graphics_pipeline_library_fast_linking, gpl_props.graphics_pipeline_library_independent_interpolation_decoration
        );
        let logic_op = f2.features.logic_op == vk::TRUE;
        let max_push = props.limits.max_push_constants_size.min(256);

        let family = instance
            .get_physical_device_queue_family_properties(pd)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .ok_or("no graphics queue")? as u32;
        let prio = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        chain!();
        let names: Vec<*const i8> = wanted.iter().map(|n| n.as_ptr()).collect();
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&names);
        info.p_next = (&f2 as *const vk::PhysicalDeviceFeatures2).cast();
        let device = instance.create_device(pd, &info, None).map_err(|e| format!("vkCreateDevice: {e}"))?;
        let so_on = on(ash::ext::shader_object::NAME) && so.shader_object == vk::TRUE;
        let pexec_on = a.stats && on(ash::khr::pipeline_executable_properties::NAME) && pexec.pipeline_executable_info == vk::TRUE;
        if a.stats && !pexec_on {
            println!("note,stats,VK_KHR_pipeline_executable_properties is not available");
        }
        println!("shader-object,binaryVersion {},uuid {}", so_props.shader_binary_version, so_props.shader_binary_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>());
        let mut cache = vk::PipelineCache::null();
        if let Some(path) = &a.cache {
            let initial = std::fs::read(path).unwrap_or_default();
            let t = Instant::now();
            cache = device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&initial), None)
                .map_err(|e| format!("vkCreatePipelineCache: {e}"))?;
            println!("cache,loaded,{} bytes,{:.2} ms", initial.len(), t.elapsed().as_secs_f64() * 1e3);
        }
        let mut pflags = vk::PipelineCreateFlags::empty();
        if pexec_on {
            pflags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        }
        let mesh_on = on(ash::ext::mesh_shader::NAME) && mesh.mesh_shader == vk::TRUE;
        Ok(Ctx {
            _entry: entry,
            pexec: pexec_on.then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device)),
            so: so_on.then(|| ash::ext::shader_object::Device::new(&instance, &device)),
            mesh: mesh_on.then(|| ash::ext::mesh_shader::Device::new(&instance, &device)),
            mem: instance.get_physical_device_memory_properties(pd),
            instance,
            device,
            family,
            pd,
            logic_op,
            max_push,
            fast_link,
            cache,
            pflags,
            retain: a.lto,
            binary_uuid: so_props.shader_binary_uuid,
        })
    }
}

/// One pipeline layout for every module of the run: the union of their bindings (dxil-spirv's
/// bindless sets are the same for every module), every stage, update-after-bind.
struct Layout {
    sets: Vec<vk::DescriptorSetLayout>,
    pipeline: vk::PipelineLayout,
    push: Vec<vk::PushConstantRange>,
    conflicts: usize,
    descriptor_sets: Vec<vk::DescriptorSet>,
}

unsafe fn layout(c: &Ctx, modules: &[&[u32]]) -> Result<Layout, String> {
    let mut all: BTreeMap<(u32, u32), (vk::DescriptorType, u32)> = BTreeMap::new();
    let mut conflicts = 0;
    for m in modules {
        for (k, v) in reflect::layout(m).bindings {
            match all.get(&k) {
                Some(old) if old.0 != v.0 => conflicts += 1,
                Some(old) if v.1 == 0 || (old.1 != 0 && v.1 > old.1) => {
                    all.insert(k, v);
                }
                Some(_) => {}
                None => {
                    all.insert(k, v);
                }
            }
        }
    }
    let count_of = |n: u32| if n == 0 { 4096 } else { n };
    let set_count = all.keys().map(|&(s, _)| s + 1).max().unwrap_or(0);
    let d = &c.device;
    unsafe {
        let mut sets = Vec::new();
        let mut sizes: HashMap<vk::DescriptorType, u32> = HashMap::new();
        for set in 0..set_count {
            let mut b = Vec::new();
            let mut flags = Vec::new();
            for (&(s, binding), &(ty, n)) in &all {
                if s != set {
                    continue;
                }
                b.push(vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(ty).descriptor_count(count_of(n)).stage_flags(vk::ShaderStageFlags::ALL));
                flags.push(vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND);
                *sizes.entry(ty).or_default() += count_of(n);
            }
            let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let l = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).bindings(&b).push_next(&mut bf),
                    None,
                )
                .map_err(|e| format!("vkCreateDescriptorSetLayout(set {set}): {e}"))?;
            sets.push(l);
        }
        let push = vec![vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(c.max_push)];
        let pipeline = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None)
            .map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;
        let mut descriptor_sets = Vec::new();
        if !sets.is_empty() {
            let pool_sizes: Vec<vk::DescriptorPoolSize> = sizes.iter().map(|(&ty, &n)| vk::DescriptorPoolSize { ty, descriptor_count: n }).collect();
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(sets.len() as u32).pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;
            descriptor_sets = d
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets))
                .map_err(|e| format!("vkAllocateDescriptorSets: {e}"))?;
        }
        println!("layout,sets {},bindings {},conflicts {conflicts},push {}", sets.len(), all.len(), c.max_push);
        Ok(Layout { sets, pipeline, push, conflicts, descriptor_sets })
    }
}

/// The fixed-function state of a record, owned, so the create infos can point into it.
struct State {
    bindings: Vec<vk::VertexInputBindingDescription>,
    attributes: Vec<vk::VertexInputAttributeDescription>,
    bindings2: Vec<vk::VertexInputBindingDescription2EXT<'static>>,
    attributes2: Vec<vk::VertexInputAttributeDescription2EXT<'static>>,
    topology: vk::PrimitiveTopology,
    raster: vk::PipelineRasterizationStateCreateInfo<'static>,
    depth: vk::PipelineDepthStencilStateCreateInfo<'static>,
    samples: vk::SampleCountFlags,
    mask: [u32; 1],
    a2c: bool,
    blends: Vec<vk::PipelineColorBlendAttachmentState>,
    logic: Option<vk::LogicOp>,
    colors: Vec<vk::Format>,
    depth_format: vk::Format,
    stencil_format: vk::Format,
}

fn samples(n: u32) -> vk::SampleCountFlags {
    match n {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

fn state(c: &Ctx, p: &Pipe, vs: Option<&[u32]>) -> State {
    let locations = vs.map(reflect::input_locations).unwrap_or_default();
    let mut bindings: BTreeMap<u32, (u32, bool, u32)> = BTreeMap::new();
    let mut attributes = Vec::new();
    let mut running: HashMap<u32, u32> = HashMap::new();
    for (i, e) in p.elements.iter().enumerate() {
        let (format, size) = map::format(e.format);
        let at = running.entry(e.slot).or_default();
        let offset = if e.offset == u32::MAX { *at } else { e.offset };
        *at = offset + size;
        let b = bindings.entry(e.slot).or_insert((0, e.instance, e.step));
        b.0 = b.0.max(offset + size);
        if let Some(&location) = locations.get(i) {
            attributes.push(vk::VertexInputAttributeDescription {
                location,
                binding: e.slot,
                format: if format == vk::Format::UNDEFINED { vk::Format::R32G32B32A32_SFLOAT } else { format },
                offset,
            });
        }
    }
    for &l in locations.iter().skip(p.elements.len()) {
        bindings.entry(0).or_insert((16, false, 0));
        attributes.push(vk::VertexInputAttributeDescription { location: l, binding: 0, format: vk::Format::R32G32B32A32_SFLOAT, offset: 0 });
    }
    let bindings: Vec<vk::VertexInputBindingDescription> = bindings
        .iter()
        .map(|(&slot, &(stride, inst, _))| vk::VertexInputBindingDescription {
            binding: slot,
            stride: stride.max(4).next_multiple_of(4),
            input_rate: if inst { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX },
        })
        .collect();
    let bindings2 = bindings
        .iter()
        .map(|b| vk::VertexInputBindingDescription2EXT::default().binding(b.binding).stride(b.stride).input_rate(b.input_rate).divisor(1))
        .collect();
    let attributes2 = attributes
        .iter()
        .map(|a| vk::VertexInputAttributeDescription2EXT::default().location(a.location).binding(a.binding).format(a.format).offset(a.offset))
        .collect();
    let r = &p.raster;
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(!r.clip)
        .polygon_mode(if r.fill == 2 { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
        .cull_mode(map::cull(r.cull))
        .front_face(if r.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE })
        .depth_bias_enable(r.bias != 0 || r.slope != 0.0)
        .depth_bias_constant_factor(r.bias as f32)
        .depth_bias_clamp(r.bias_clamp)
        .depth_bias_slope_factor(r.slope)
        .line_width(1.0);
    let dd = &p.depth;
    let face = |f: &pack::StencilFace| vk::StencilOpState {
        fail_op: map::stencil_op(f.fail),
        pass_op: map::stencil_op(f.pass),
        depth_fail_op: map::stencil_op(f.depth_fail),
        compare_op: map::compare(f.func),
        compare_mask: dd.read_mask,
        write_mask: dd.write_mask,
        reference: 0,
    };
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(dd.enable)
        .depth_write_enable(dd.enable && dd.write)
        .depth_compare_op(map::compare(dd.func))
        .depth_bounds_test_enable(dd.bounds)
        .stencil_test_enable(dd.stencil)
        .front(face(&dd.front))
        .back(face(&dd.back))
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);
    let blends = p
        .rt
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let b = p.blend.rt[i];
            vk::PipelineColorBlendAttachmentState {
                blend_enable: (b.enable as u32),
                src_color_blend_factor: map::blend_factor(b.src),
                dst_color_blend_factor: map::blend_factor(b.dst),
                color_blend_op: map::blend_op(b.op),
                src_alpha_blend_factor: map::blend_factor(b.src_a),
                dst_alpha_blend_factor: map::blend_factor(b.dst_a),
                alpha_blend_op: map::blend_op(b.op_a),
                color_write_mask: vk::ColorComponentFlags::from_raw(b.mask),
            }
        })
        .collect();
    let logic = (c.logic_op && p.blend.rt[0].logic).then(|| map::logic_op(p.blend.rt[0].logic_op));
    State {
        bindings,
        attributes,
        bindings2,
        attributes2,
        topology: map::topology(p.topo),
        raster,
        depth,
        samples: samples(p.samples),
        mask: [p.sample_mask],
        a2c: p.blend.alpha_to_coverage,
        blends,
        logic,
        colors: p.rt.clone(),
        depth_format: if map::is_depth(p.ds) { p.ds } else { vk::Format::UNDEFINED },
        stencil_format: if map::has_stencil(p.ds) { p.ds } else { vk::Format::UNDEFINED },
    }
}

/// The list state D3D12 keeps out of a PSO (HOME-3073's draw-state contract).
const DYNAMIC: [vk::DynamicState; 7] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::DEPTH_BOUNDS,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
];

unsafe fn module(c: &Ctx, words: &[u32]) -> Result<vk::ShaderModule, String> {
    unsafe { c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None).map_err(|e| format!("vkCreateShaderModule: {e}")) }
}

fn spv<'a>(shaders: &'a HashMap<u64, Shader>, h: u64) -> Result<&'a [u32], String> {
    shaders.get(&h).and_then(|s| s.spv.as_deref()).ok_or_else(|| "shader did not convert".to_string())
}

/// Which parts of a graphics pipeline a create call makes.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Whole,
    VertexInput,
    PreRaster,
    Fragment,
    Output,
}

unsafe fn graphics(c: &Ctx, l: &Layout, p: &Pipe, shaders: &HashMap<u64, Shader>, part: Part, libraries: &[vk::Pipeline]) -> Result<vk::Pipeline, String> {
    let d = &c.device;
    let vs = p.shader(vk::ShaderStageFlags::VERTEX).map(|h| spv(shaders, h)).transpose()?;
    let st = state(c, p, vs);
    let wants = |s: vk::ShaderStageFlags| match part {
        Part::Whole => true,
        Part::PreRaster => s != vk::ShaderStageFlags::FRAGMENT,
        Part::Fragment => s == vk::ShaderStageFlags::FRAGMENT,
        _ => false,
    };
    unsafe {
        let mut modules = Vec::new();
        let mut stages = Vec::new();
        for &(s, h) in &p.stages {
            if !wants(s) {
                continue;
            }
            let m = module(c, spv(shaders, h)?)?;
            modules.push(m);
            stages.push(vk::PipelineShaderStageCreateInfo::default().stage(s).module(m).name(c"main"));
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&st.bindings).vertex_attribute_descriptions(&st.attributes);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(st.topology);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(st.samples).sample_mask(&st.mask).alpha_to_coverage_enable(st.a2c);
        let mut cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&st.blends);
        if let Some(op) = st.logic {
            cb = cb.logic_op_enable(true).logic_op(op);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(if p.is_mesh() { &DYNAMIC[..5] } else { &DYNAMIC[..] });
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        if matches!(part, Part::Whole | Part::Output) {
            rendering = rendering.color_attachment_formats(&st.colors).depth_attachment_format(st.depth_format).stencil_attachment_format(st.stencil_format);
        }
        let lib_flags = vk::PipelineCreateFlags::LIBRARY_KHR
            | c.pflags
            | if c.retain { vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT } else { vk::PipelineCreateFlags::empty() };
        let mut info = vk::GraphicsPipelineCreateInfo::default().flags(c.pflags).layout(l.pipeline).dynamic_state(&dynamic).push_next(&mut rendering);
        let mesh = p.is_mesh();
        let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default();
        let mut link = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
        match part {
            Part::Whole => {
                info = info.stages(&stages).viewport_state(&vp).rasterization_state(&st.raster).multisample_state(&ms).depth_stencil_state(&st.depth).color_blend_state(&cb);
                if !mesh {
                    info = info.vertex_input_state(&vi).input_assembly_state(&ia);
                }
                if !libraries.is_empty() {
                    info = info.push_next(&mut link);
                }
            }
            Part::VertexInput => {
                lib = lib.flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
                info = info.flags(lib_flags).vertex_input_state(&vi).input_assembly_state(&ia).push_next(&mut lib);
            }
            Part::PreRaster => {
                lib = lib.flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
                info = info.flags(lib_flags).stages(&stages).viewport_state(&vp).rasterization_state(&st.raster).push_next(&mut lib);
            }
            Part::Fragment => {
                lib = lib.flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
                info = info.flags(lib_flags).stages(&stages).multisample_state(&ms).depth_stencil_state(&st.depth).push_next(&mut lib);
            }
            Part::Output => {
                lib = lib.flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
                info = info.flags(lib_flags).multisample_state(&ms).color_blend_state(&cb).push_next(&mut lib);
            }
        }
        let made = d.create_graphics_pipelines(c.cache, &[info], None);
        for m in modules {
            d.destroy_shader_module(m, None);
        }
        match made {
            Ok(v) => Ok(v[0]),
            Err((_, e)) => Err(format!("vkCreateGraphicsPipelines: {e}")),
        }
    }
}

unsafe fn compute(c: &Ctx, l: &Layout, words: &[u32]) -> Result<vk::Pipeline, String> {
    unsafe {
        let m = module(c, words)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main");
        let made = c.device.create_compute_pipelines(c.cache, &[vk::ComputePipelineCreateInfo::default().flags(c.pflags).stage(stage).layout(l.pipeline)], None);
        c.device.destroy_shader_module(m, None);
        made.map(|v| v[0]).map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
    }
}

unsafe fn shader_object(c: &Ctx, l: &Layout, sh: &Shader, no_task: bool, binary: Option<&[u8]>) -> Result<vk::ShaderEXT, String> {
    let so = c.so.as_ref().ok_or("no VK_EXT_shader_object")?;
    let words = sh.spv.as_deref().ok_or("shader did not convert")?;
    let next = match sh.stage {
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TESSELLATION_EVALUATION | vk::ShaderStageFlags::GEOMETRY => {
            vk::ShaderStageFlags::FRAGMENT
        }
        vk::ShaderStageFlags::TASK_EXT => vk::ShaderStageFlags::MESH_EXT,
        _ => vk::ShaderStageFlags::empty(),
    };
    let mut flags = vk::ShaderCreateFlagsEXT::empty();
    if sh.stage == vk::ShaderStageFlags::MESH_EXT && no_task {
        flags |= vk::ShaderCreateFlagsEXT::NO_TASK_SHADER;
    }
    let spirv: &[u8] = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) };
    let (ty, bytes) = match binary {
        Some(b) => (vk::ShaderCodeTypeEXT::BINARY, b),
        None => (vk::ShaderCodeTypeEXT::SPIRV, spirv),
    };
    let info = vk::ShaderCreateInfoEXT::default()
        .flags(flags)
        .stage(sh.stage)
        .next_stage(next)
        .code_type(ty)
        .code(bytes)
        .name(c"main")
        .set_layouts(&l.sets)
        .push_constant_ranges(&l.push);
    unsafe {
        match so.create_shaders(&[info], None) {
            Ok(v) => Ok(v[0]),
            Err((_, e)) => Err(format!("vkCreateShadersEXT: {e}")),
        }
    }
}

/// Small attachments to record draws against, by format and sample count.
struct Targets {
    views: Mutex<HashMap<(vk::Format, u32), vk::ImageView>>,
}

unsafe fn target(c: &Ctx, t: &Targets, f: vk::Format, n: vk::SampleCountFlags) -> Result<vk::ImageView, String> {
    let key = (f, n.as_raw());
    if let Some(v) = t.views.lock().unwrap().get(&key) {
        return Ok(*v);
    }
    let d = &c.device;
    let depth = map::is_depth(f);
    unsafe {
        let image = d
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(f)
                    .extent(vk::Extent3D { width: 64, height: 64, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(n)
                    .usage(if depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT }),
                None,
            )
            .map_err(|e| format!("vkCreateImage {f:?}: {e}"))?;
        let req = d.get_image_memory_requirements(image);
        let ty = (0..c.mem.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && c.mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
            .ok_or("no memory type")?;
        let mem = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).map_err(|e| e.to_string())?;
        d.bind_image_memory(image, mem, 0).map_err(|e| e.to_string())?;
        let mut aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        if map::has_stencil(f) {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(f)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }),
                None,
            )
            .map_err(|e| e.to_string())?;
        t.views.lock().unwrap().insert(key, view);
        Ok(view)
    }
}

/// Records one draw of `p` with shader objects: attachments, every shader stage bound (unused
/// ones unbound), all the state shader objects leave dynamic, and one draw. Not submitted.
unsafe fn record(c: &Ctx, l: &Layout, t: &Targets, cb: vk::CommandBuffer, p: &Pipe, objects: &HashMap<u64, vk::ShaderEXT>, shaders: &HashMap<u64, Shader>) -> Result<(), String> {
    let so = c.so.as_ref().ok_or("no VK_EXT_shader_object")?;
    let d = &c.device;
    let vs = p.shader(vk::ShaderStageFlags::VERTEX).map(|h| spv(shaders, h)).transpose()?;
    let st = state(c, p, vs);
    unsafe {
        let mut colors = Vec::new();
        for &f in &st.colors {
            if f == vk::Format::UNDEFINED {
                colors.push(vk::RenderingAttachmentInfo::default());
                continue;
            }
            let v = target(c, t, f, st.samples)?;
            colors.push(vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE));
        }
        let ds = if st.depth_format != vk::Format::UNDEFINED {
            Some(vk::RenderingAttachmentInfo::default().image_view(target(c, t, st.depth_format, st.samples)?).image_layout(vk::ImageLayout::GENERAL))
        } else {
            None
        };
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 64, height: 64 } };
        let mut ri = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors);
        if let Some(ds) = &ds {
            ri = ri.depth_attachment(ds);
            if st.stencil_format != vk::Format::UNDEFINED {
                ri = ri.stencil_attachment(ds);
            }
        }
        d.cmd_begin_rendering(cb, &ri);
        if !l.descriptor_sets.is_empty() {
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, l.pipeline, 0, &l.descriptor_sets, &[]);
        }
        let all = [
            vk::ShaderStageFlags::VERTEX,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            vk::ShaderStageFlags::GEOMETRY,
            vk::ShaderStageFlags::FRAGMENT,
            vk::ShaderStageFlags::TASK_EXT,
            vk::ShaderStageFlags::MESH_EXT,
        ];
        let bound: Vec<vk::ShaderEXT> = all.iter().map(|&s| p.shader(s).and_then(|h| objects.get(&h).copied()).unwrap_or(vk::ShaderEXT::null())).collect();
        for (&s, &o) in all.iter().zip(&bound) {
            if o == vk::ShaderEXT::null() && p.shader(s).is_some() {
                return Err("a stage's shader object was not made".into());
            }
        }
        so.cmd_bind_shaders(cb, &all, &bound);
        so.cmd_set_viewport_with_count(cb, &[vk::Viewport { x: 0.0, y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }]);
        so.cmd_set_scissor_with_count(cb, &[area]);
        so.cmd_set_rasterizer_discard_enable(cb, false);
        so.cmd_set_cull_mode(cb, st.raster.cull_mode);
        so.cmd_set_front_face(cb, st.raster.front_face);
        so.cmd_set_depth_test_enable(cb, st.depth.depth_test_enable == vk::TRUE);
        so.cmd_set_depth_write_enable(cb, st.depth.depth_write_enable == vk::TRUE);
        so.cmd_set_depth_compare_op(cb, st.depth.depth_compare_op);
        so.cmd_set_depth_bounds_test_enable(cb, st.depth.depth_bounds_test_enable == vk::TRUE);
        so.cmd_set_depth_bias_enable(cb, st.raster.depth_bias_enable == vk::TRUE);
        d.cmd_set_depth_bias(cb, st.raster.depth_bias_constant_factor, st.raster.depth_bias_clamp, st.raster.depth_bias_slope_factor);
        so.cmd_set_stencil_test_enable(cb, st.depth.stencil_test_enable == vk::TRUE);
        for (face, s) in [(vk::StencilFaceFlags::FRONT, st.depth.front), (vk::StencilFaceFlags::BACK, st.depth.back)] {
            so.cmd_set_stencil_op(cb, face, s.fail_op, s.pass_op, s.depth_fail_op, s.compare_op);
            d.cmd_set_stencil_compare_mask(cb, face, s.compare_mask);
            d.cmd_set_stencil_write_mask(cb, face, s.write_mask);
            d.cmd_set_stencil_reference(cb, face, 0);
        }
        so.cmd_set_primitive_topology(cb, st.topology);
        so.cmd_set_primitive_restart_enable(cb, false);
        so.cmd_set_polygon_mode(cb, st.raster.polygon_mode);
        so.cmd_set_rasterization_samples(cb, st.samples);
        so.cmd_set_sample_mask(cb, st.samples, &st.mask);
        so.cmd_set_alpha_to_coverage_enable(cb, st.a2c);
        so.cmd_set_depth_clamp_enable(cb, st.raster.depth_clamp_enable == vk::TRUE);
        d.cmd_set_line_width(cb, 1.0);
        d.cmd_set_blend_constants(cb, &[0.0; 4]);
        d.cmd_set_depth_bounds(cb, 0.0, 1.0);
        if c.logic_op {
            so.cmd_set_logic_op_enable(cb, st.logic.is_some());
            so.cmd_set_alpha_to_one_enable(cb, false);
            if let Some(op) = st.logic {
                so.cmd_set_logic_op(cb, op);
            }
        }
        if !st.blends.is_empty() {
            let enables: Vec<vk::Bool32> = st.blends.iter().map(|b| b.blend_enable).collect();
            let eq: Vec<vk::ColorBlendEquationEXT> = st
                .blends
                .iter()
                .map(|b| vk::ColorBlendEquationEXT {
                    src_color_blend_factor: b.src_color_blend_factor,
                    dst_color_blend_factor: b.dst_color_blend_factor,
                    color_blend_op: b.color_blend_op,
                    src_alpha_blend_factor: b.src_alpha_blend_factor,
                    dst_alpha_blend_factor: b.dst_alpha_blend_factor,
                    alpha_blend_op: b.alpha_blend_op,
                })
                .collect();
            let masks: Vec<vk::ColorComponentFlags> = st.blends.iter().map(|b| b.color_write_mask).collect();
            so.cmd_set_color_blend_enable(cb, 0, &enables);
            so.cmd_set_color_blend_equation(cb, 0, &eq);
            so.cmd_set_color_write_mask(cb, 0, &masks);
        }
        if p.is_mesh() {
            c.mesh.as_ref().ok_or("no VK_EXT_mesh_shader")?.cmd_draw_mesh_tasks(cb, 1, 1, 1);
        } else {
            so.cmd_set_vertex_input(cb, &st.bindings2, &st.attributes2);
            d.cmd_draw(cb, 3, 1, 0, 0);
        }
        d.cmd_end_rendering(cb);
    }
    Ok(())
}

fn main() {
    let a = args();
    let t0 = Instant::now();
    let _ = std::fs::create_dir_all(&a.out);
    let _ = OUT.set(a.out.clone());
    let (pipes, mut shaders, total, raws) = load(&a);
    if a.mode == "subset" {
        let path = a.out.join("subset.bin");
        let bodies: Vec<&[u8]> = raws.iter().map(Vec::as_slice).collect();
        match pack::write(&path, &bodies) {
            Ok(()) => println!("subset,{} records,{}", bodies.len(), path.display()),
            Err(e) => println!("error,subset,{e}"),
        }
        return;
    }
    drop(raws);
    let mut by_stage: BTreeMap<String, usize> = BTreeMap::new();
    for s in shaders.values() {
        *by_stage.entry(format!("{:?}", s.stage)).or_default() += 1;
    }
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for p in &pipes {
        *kinds.entry(pack::KINDS.get(p.kind as usize).copied().unwrap_or("?")).or_default() += 1;
    }
    println!("pack,{} records,{} distinct pipelines {:?},{} distinct shaders {:?}", total, pipes.len(), kinds, shaders.len(), by_stage);
    let distinct = |f: fn(&Pipe) -> u64| pipes.iter().filter(|p| !p.is_compute()).map(f).collect::<std::collections::HashSet<_>>().len();
    println!(
        "parts,vertex-input {},pre-raster {},fragment-shader {},fragment-output {}",
        distinct(|p| if p.is_mesh() { 0 } else { p.vi_key }),
        distinct(|p| p.pre_key),
        distinct(|p| p.fs_key),
        distinct(|p| p.fo_key)
    );

    let keys: Vec<u64> = {
        let mut k: Vec<u64> = shaders.keys().copied().collect();
        k.sort_unstable();
        k
    };
    if a.mode != "convert" {
        let mut csv = String::from("i,hash,stage,dxil_bytes,spirv_words\n");
        for (i, k) in keys.iter().enumerate() {
            let sh = &shaders[k];
            let words = read_spv(&spv_path(&a, *k)).map_or(0, |w| w.len());
            csv += &format!("{i},{k:016x},{},{},{words}\n", sh.stage.as_raw(), sh.dxil.len());
        }
        let _ = std::fs::write(a.out.join("shaders.csv"), csv);
    }
    if a.mode == "convert" {
        std::fs::create_dir_all(a.out.join("spv")).expect("out dir");
        let (items, wall) = timed(keys.len(), a.threads, |i| convert_one(&a, keys[i], &shaders[&keys[i]].dxil).map(|w| w.len()));
        summary("convert", a.threads, &items, wall);
        let words: usize = items.iter().filter_map(|(_, r)| r.as_ref().ok()).sum();
        let dxil: usize = keys.iter().map(|k| shaders[k].dxil.len()).sum();
        println!("sizes,dxil {dxil} bytes,spirv {} bytes", words * 4);
        return;
    }
    let mut missing = 0;
    for k in &keys {
        match read_spv(&spv_path(&a, *k)) {
            Ok(w) => shaders.get_mut(k).unwrap().spv = Some(w),
            Err(_) => missing += 1,
        }
    }
    println!("spirv,{} of {} shaders converted", keys.len() - missing, keys.len());
    // SAFETY: Vulkan calls on objects this process made.
    let tc = Instant::now();
    let c = match unsafe { context(&a) } {
        Ok(c) => {
            println!("context,{:.1} ms", tc.elapsed().as_secs_f64() * 1e3);
            c
        }
        Err(e) => {
            println!("error,context,{e}");
            std::process::exit(1);
        }
    };
    if a.mode == "caps" {
        return;
    }
    let modules: Vec<&[u32]> = shaders.values().filter_map(|s| s.spv.as_deref()).collect();
    let l = match unsafe { layout(&c, &modules) } {
        Ok(l) => l,
        Err(e) => {
            println!("error,layout,{e}");
            std::process::exit(1);
        }
    };
    let _ = l.conflicts;
    let graphics_pipes: Vec<&Pipe> = pipes.iter().filter(|p| !p.is_compute()).collect();
    let compute_pipes: Vec<&Pipe> = pipes.iter().filter(|p| p.is_compute()).collect();
    {
        let mut csv = String::from("list,i,pack_i,kind,stages,vi,pre,fs,fo\n");
        for (list, v) in [("graphics", &graphics_pipes), ("compute", &compute_pipes)] {
            for (i, p) in v.iter().enumerate() {
                let stages: Vec<String> = p.stages.iter().map(|(st, h)| format!("{}:{h:016x}", st.as_raw())).collect();
                csv += &format!(
                    "{list},{i},{},{},{},{:016x},{:016x},{:016x},{:016x}\n",
                    p.idx,
                    pack::KINDS.get(p.kind as usize).copied().unwrap_or("?"),
                    stages.join(" "),
                    p.vi_key,
                    p.pre_key,
                    p.fs_key,
                    p.fo_key
                );
            }
        }
        let _ = std::fs::write(a.out.join("records.csv"), csv);
    }
    match a.mode.as_str() {
        "pipe" => {
            let (g, wall) = timed(graphics_pipes.len(), a.threads, |i| unsafe { graphics(&c, &l, graphics_pipes[i], &shaders, Part::Whole, &[]) });
            let gs = summary("pipe-graphics", a.threads, &g, wall);
            write_stats(&c, "pipe-graphics", &g);
            let (k, wall) = timed(compute_pipes.len(), a.threads, |i| {
                let h = compute_pipes[i].shader(vk::ShaderStageFlags::COMPUTE).unwrap();
                unsafe { compute(&c, &l, spv(&shaders, h)?) }
            });
            let ks = summary("pipe-compute", a.threads, &k, wall);
            write_stats(&c, "pipe-compute", &k);
            println!("total,pipe,{:.1} ms", gs + ks);
        }
        "shobj" => {
            let mesh_with_task: std::collections::HashSet<u64> = pipes
                .iter()
                .filter(|p| p.shader(vk::ShaderStageFlags::TASK_EXT).is_some())
                .filter_map(|p| p.shader(vk::ShaderStageFlags::MESH_EXT))
                .collect();
            let uuid_hex: String = c.binary_uuid.iter().map(|b| format!("{b:02x}")).collect();
            let loading = a.binaries.as_ref().is_some_and(|d| std::fs::read_to_string(d.join("uuid")).is_ok_and(|u| u.trim() == uuid_hex));
            let bin_path = |k: u64| a.binaries.as_ref().map(|d| d.join(format!("{k:016x}.bin")));
            if loading {
                println!("note,shobj,creating from shader binaries in {}", a.binaries.as_ref().unwrap().display());
            }
            let (items, wall) = timed(keys.len(), a.threads, |i| {
                let k = keys[i];
                let bin = if loading { bin_path(k).and_then(|p| std::fs::read(p).ok()) } else { None };
                if loading && bin.is_none() {
                    return Err("no binary".to_string());
                }
                unsafe { shader_object(&c, &l, &shaders[&k], !mesh_with_task.contains(&k), bin.as_deref()) }
            });
            if let (Some(dir), false) = (&a.binaries, loading) {
                let _ = std::fs::create_dir_all(dir);
                let so = c.so.as_ref().unwrap();
                let t = Instant::now();
                let mut bytes = 0usize;
                let mut n = 0usize;
                for (k, (_, r)) in keys.iter().zip(&items) {
                    if let Ok(o) = r
                        && let Ok(b) = unsafe { so.get_shader_binary_data(*o) }
                    {
                        bytes += b.len();
                        n += 1;
                        let _ = std::fs::write(bin_path(*k).unwrap(), b);
                    }
                }
                let _ = std::fs::write(dir.join("uuid"), &uuid_hex);
                println!("binaries,saved {n},{bytes} bytes,{:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            }
            let mut per_stage: BTreeMap<String, Vec<(f64, Result<(), String>)>> = BTreeMap::new();
            for (k, (ms, r)) in keys.iter().zip(&items) {
                per_stage.entry(format!("{:?}", shaders[k].stage)).or_default().push((*ms, r.as_ref().map(|_| ()).map_err(Clone::clone)));
            }
            let s = summary("shobj-create", a.threads, &items, wall);
            for (stage, v) in &per_stage {
                summary(&format!("shobj-create-{stage}"), a.threads, v, 0.0);
            }
            let objects: HashMap<u64, vk::ShaderEXT> = keys.iter().zip(&items).filter_map(|(k, (_, r))| r.as_ref().ok().map(|o| (*k, *o))).collect();
            let targets = Targets { views: Mutex::new(HashMap::new()) };
            unsafe {
                let pool = c
                    .device
                    .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                    .expect("command pool");
                let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("command buffer")[0];
                for pass in ["first", "again"] {
                    let mut out = Vec::new();
                    let start = Instant::now();
                    for p in &graphics_pipes {
                        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
                        let t = Instant::now();
                        let r = record(&c, &l, &targets, cb, p, &objects, &shaders);
                        out.push((t.elapsed().as_secs_f64() * 1e3, r));
                        let _ = c.device.end_command_buffer(cb);
                        let _ = c.device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty());
                    }
                    summary(&format!("shobj-record-{pass}"), 1, &out, start.elapsed().as_secs_f64() * 1e3);
                }
            }
            println!("total,shobj,{s:.1} ms");
        }
        "gpl" => {
            if !c.fast_link {
                println!("note,gpl,the device does not report graphicsPipelineLibraryFastLinking");
            }
            let parts = [
                ("vertex-input", Part::VertexInput, (|p: &Pipe| p.vi_key) as fn(&Pipe) -> u64),
                ("pre-raster", Part::PreRaster, |p: &Pipe| p.pre_key),
                ("fragment-shader", Part::Fragment, |p: &Pipe| p.fs_key),
                ("fragment-output", Part::Output, |p: &Pipe| p.fo_key),
            ];
            let mut libs: Vec<HashMap<u64, vk::Pipeline>> = Vec::new();
            let mut sum = 0.0;
            for (name, part, key) in parts {
                let mut firsts: Vec<&Pipe> = Vec::new();
                let mut seen = std::collections::HashSet::new();
                for p in &graphics_pipes {
                    if part == Part::VertexInput && p.is_mesh() {
                        continue;
                    }
                    if seen.insert(key(p)) {
                        firsts.push(p);
                    }
                }
                let (items, wall) = timed(firsts.len(), a.threads, |i| unsafe { graphics(&c, &l, firsts[i], &shaders, part, &[]) });
                sum += summary(&format!("gpl-{name}"), a.threads, &items, wall);
                libs.push(firsts.iter().zip(&items).filter_map(|(p, (_, r))| r.as_ref().ok().map(|x| (key(p), *x))).collect());
            }
            let (items, wall) = timed(graphics_pipes.len(), a.threads, |i| {
                let p = graphics_pipes[i];
                let mut ls = Vec::new();
                for (j, k) in [p.vi_key, p.pre_key, p.fs_key, p.fo_key].into_iter().enumerate() {
                    if j == 0 && p.is_mesh() {
                        continue;
                    }
                    ls.push(*libs[j].get(&k).ok_or("a library was not made")?);
                }
                let empty = Pipe {
                    idx: p.idx,
                    kind: p.kind,
                    stages: Vec::new(),
                    blend: p.blend.clone(),
                    raster: p.raster.clone(),
                    depth: p.depth.clone(),
                    elements: Vec::new(),
                    topo: p.topo,
                    rt: p.rt.clone(),
                    ds: p.ds,
                    samples: p.samples,
                    sample_mask: p.sample_mask,
                    vi_key: 0,
                    pre_key: 0,
                    fs_key: 0,
                    fo_key: 0,
                };
                let _ = empty;
                unsafe { link(&c, &l, &ls, false) }
            });
            sum += summary("gpl-link", a.threads, &items, wall);
            write_stats(&c, "gpl-link", &items);
            println!("total,gpl,{sum:.1} ms");
            if a.lto {
                if !c.retain {
                    println!("note,gpl,--lto needs libraries made with RETAIN_LINK_TIME_OPTIMIZATION_INFO");
                }
                let (opt, wall) = timed(graphics_pipes.len(), a.threads, |i| {
                    let p = graphics_pipes[i];
                    let mut ls = Vec::new();
                    for (j, k) in [p.vi_key, p.pre_key, p.fs_key, p.fo_key].into_iter().enumerate() {
                        if j == 0 && p.is_mesh() {
                            continue;
                        }
                        ls.push(*libs[j].get(&k).ok_or("a library was not made")?);
                    }
                    unsafe { link(&c, &l, &ls, true) }
                });
                let o = summary("gpl-optimised-link", a.threads, &opt, wall);
                write_stats(&c, "gpl-optimised-link", &opt);
                println!("total,gpl-optimised-link,{o:.1} ms");
            }
        }
        m => println!("error,mode,unknown mode {m}"),
    }
    if let Some(path) = &a.cache {
        let t = Instant::now();
        match unsafe { c.device.get_pipeline_cache_data(c.cache) } {
            Ok(data) => {
                let _ = std::fs::write(path, &data);
                println!("cache,saved,{} bytes,{:.2} ms", data.len(), t.elapsed().as_secs_f64() * 1e3);
            }
            Err(e) => println!("error,cache,vkGetPipelineCacheData: {e}"),
        }
    }
    println!("done,{:.1} s", t0.elapsed().as_secs_f64());
}

/// A link of graphics pipeline libraries: fast (no link-time optimisation), or optimised
/// (`LINK_TIME_OPTIMIZATION`, from libraries made with `RETAIN_LINK_TIME_OPTIMIZATION_INFO`).
unsafe fn link(c: &Ctx, l: &Layout, libraries: &[vk::Pipeline], optimise: bool) -> Result<vk::Pipeline, String> {
    let mut li = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
    let flags = c.pflags | if optimise { vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT } else { vk::PipelineCreateFlags::empty() };
    let info = vk::GraphicsPipelineCreateInfo::default().flags(flags).layout(l.pipeline).push_next(&mut li);
    unsafe {
        c.device
            .create_graphics_pipelines(c.cache, &[info], None)
            .map(|v| v[0])
            .map_err(|(_, e)| format!("link vkCreateGraphicsPipelines: {e}"))
    }
}

#[allow(dead_code)]
fn unused(c: &Ctx) {
    let _ = (&c.instance, c.pd);
}

/// Each pipeline's executable statistics (`--stats`) to `<out>/stats-<what>.csv`.
fn write_stats(c: &Ctx, what: &str, items: &[(f64, Result<vk::Pipeline, String>)]) {
    let (Some(px), Some(dir)) = (c.pexec.as_ref(), OUT.get()) else { return };
    let mut csv = String::from("i,executable,stat,value\n");
    for (i, (_, r)) in items.iter().enumerate() {
        let Ok(p) = r else { continue };
        // SAFETY: a pipeline this process made with CAPTURE_STATISTICS.
        let Ok(exes) = (unsafe { px.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(*p)) }) else { continue };
        for (e, x) in exes.iter().enumerate() {
            let name = x.name_as_c_str().unwrap_or_default().to_string_lossy().replace(',', ";");
            let Ok(st) = (unsafe { px.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(*p).executable_index(e as u32)) }) else { continue };
            for v in st {
                let n = v.name_as_c_str().unwrap_or_default().to_string_lossy().replace(',', ";");
                // SAFETY: the union member the format names.
                let val = unsafe {
                    match v.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => v.value.b32 as f64,
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => v.value.i64 as f64,
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => v.value.u64 as f64,
                        _ => v.value.f64,
                    }
                };
                csv += &format!("{i},{name},{n},{val}\n");
            }
        }
    }
    let _ = std::fs::write(dir.join(format!("stats-{what}.csv")), csv);
}
