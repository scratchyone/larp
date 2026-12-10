//! Headless facts for the V1 binding ABI (HOME-3065), no window, no dispatch:
//! with VK_EXT_descriptor_heap, are one image view's sampled and storage descriptors the
//! same bytes (Mode A: one resource-heap slot serves both), and is sparse residency strict
//! (unbound window pages read 0)?
//!
//! The descriptor-heap structs are laid by hand from vk.xml (extension 136); ash 0.38 has none.

use ash::vk;
use std::ffi::{CStr, c_void};

const ST_IMAGE_DESCRIPTOR_INFO: i32 = 1_000_135_001;
const ST_RESOURCE_DESCRIPTOR_INFO: i32 = 1_000_135_002;
const ST_HEAP_FEATURES: i32 = 1_000_135_009;

#[repr(C)]
struct HeapFeatures {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    descriptor_heap: vk::Bool32,
    descriptor_heap_capture_replay: vk::Bool32,
}

#[repr(C)]
struct ImageDescriptorInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    p_view: *const vk::ImageViewCreateInfo<'static>,
    layout: vk::ImageLayout,
}

#[repr(C)]
struct ResourceDescriptorInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    ty: vk::DescriptorType,
    // union VkResourceDescriptorDataEXT: every member is a pointer
    data: *const c_void,
}

#[repr(C)]
struct HostAddressRange {
    address: *mut c_void,
    size: usize,
}

type WriteResourceDescriptors =
    unsafe extern "system" fn(vk::Device, u32, *const ResourceDescriptorInfo, *const HostAddressRange) -> vk::Result;

struct Case {
    name: &'static str,
    ty: vk::ImageType,
    view: vk::ImageViewType,
    format: vk::Format,
    extent: [u32; 3],
    layers: u32,
    mips: u32,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().join("")
}

fn main() {
    let size: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(32);
    unsafe { run(size) }
}

unsafe fn run(size: usize) {
    let entry = unsafe { ash::Entry::load() }.expect("vulkan loader");
    let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }
        .expect("instance");
    let pds = unsafe { instance.enumerate_physical_devices() }.expect("devices");
    let pd = *pds
        .iter()
        .find(|&&p| unsafe { instance.get_physical_device_properties(p) }.vendor_id == 0x10de)
        .unwrap_or(&pds[0]);
    let props = unsafe { instance.get_physical_device_properties(pd) };
    let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
    println!("device: {name} (vendor {:#x}), api {}.{}.{}, driver raw {:#x}",
        props.vendor_id, vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version),
        vk::api_version_patch(props.api_version), props.driver_version);
    let sp = props.sparse_properties;
    println!(
        "sparse: residencyNonResidentStrict={} residencyStandard2DBlockShape={} residencyAlignedMipSize={}",
        sp.residency_non_resident_strict, sp.residency_standard2_d_block_shape, sp.residency_aligned_mip_size
    );
    let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
    let has = |n: &str| exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_str() == Ok(n));
    if !has("VK_EXT_descriptor_heap") {
        println!("VERDICT: no VK_EXT_descriptor_heap");
        return;
    }
    let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) }
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .unwrap() as u32;
    let prio = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
    let mut names: Vec<*const i8> = vec![c"VK_EXT_descriptor_heap".as_ptr()];
    if has("VK_KHR_maintenance5") {
        names.push(c"VK_KHR_maintenance5".as_ptr());
    }
    if has("VK_KHR_shader_untyped_pointers") {
        names.push(c"VK_KHR_shader_untyped_pointers".as_ptr());
    }
    let mut heap = HeapFeatures {
        s_type: vk::StructureType::from_raw(ST_HEAP_FEATURES),
        p_next: std::ptr::null_mut(),
        descriptor_heap: vk::TRUE,
        descriptor_heap_capture_replay: vk::FALSE,
    };
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
    v12.p_next = (&raw mut heap).cast();
    let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
    if has("VK_KHR_maintenance5") {
        m5.p_next = (&raw mut v12).cast();
    }
    let head: *const c_void = if has("VK_KHR_maintenance5") { (&raw const m5).cast() } else { (&raw const v12).cast() };
    let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&names);
    dci.p_next = head;
    let device = match unsafe { instance.create_device(pd, &dci, None) } {
        Ok(d) => d,
        Err(e) => {
            println!("VERDICT: device with descriptorHeap failed: {e:?}");
            return;
        }
    };
    let f = unsafe { instance.get_device_proc_addr(device.handle(), c"vkWriteResourceDescriptorsEXT".as_ptr()) };
    let Some(f) = f else {
        println!("VERDICT: vkWriteResourceDescriptorsEXT missing");
        return;
    };
    let write: WriteResourceDescriptors = unsafe { std::mem::transmute(f) };
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };

    let cases = [
        Case { name: "2d rgba8_unorm", ty: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D, format: vk::Format::R8G8B8A8_UNORM, extent: [256, 128, 1], layers: 1, mips: 1 },
        Case { name: "2d rgba16f mips", ty: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D, format: vk::Format::R16G16B16A16_SFLOAT, extent: [512, 512, 1], layers: 1, mips: 4 },
        Case { name: "2d r32f", ty: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D, format: vk::Format::R32_SFLOAT, extent: [1920, 1088, 1], layers: 1, mips: 1 },
        Case { name: "2d r32ui", ty: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D, format: vk::Format::R32_UINT, extent: [64, 64, 1], layers: 1, mips: 1 },
        Case { name: "2d b10g11r11", ty: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D, format: vk::Format::B10G11R11_UFLOAT_PACK32, extent: [960, 544, 1], layers: 1, mips: 1 },
        Case { name: "2d_array rgba16f x6", ty: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D_ARRAY, format: vk::Format::R16G16B16A16_SFLOAT, extent: [128, 128, 1], layers: 6, mips: 1 },
        Case { name: "3d rgba16f", ty: vk::ImageType::TYPE_3D, view: vk::ImageViewType::TYPE_3D, format: vk::Format::R16G16B16A16_SFLOAT, extent: [64, 64, 32], layers: 1, mips: 1 },
        Case { name: "1d r32f", ty: vk::ImageType::TYPE_1D, view: vk::ImageViewType::TYPE_1D, format: vk::Format::R32_SFLOAT, extent: [1024, 1, 1], layers: 1, mips: 1 },
    ];
    let (mut same, mut differ, mut failed) = (0, 0, 0);
    for c in &cases {
        let fp = unsafe { instance.get_physical_device_format_properties(pd, c.format) };
        if !fp.optimal_tiling_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
            println!("{:24} skip: format not storage-capable", c.name);
            continue;
        }
        let ici = vk::ImageCreateInfo::default()
            .image_type(c.ty)
            .format(c.format)
            .extent(vk::Extent3D { width: c.extent[0], height: c.extent[1], depth: c.extent[2] })
            .mip_levels(c.mips)
            .array_layers(c.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&ici, None) }.expect("image");
        let req = unsafe { device.get_image_memory_requirements(image) };
        let ty = (0..mem_props.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .unwrap();
        let mem = unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None) }
            .expect("memory");
        unsafe { device.bind_image_memory(image, mem, 0) }.expect("bind");
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: c.mips,
            base_array_layer: 0,
            layer_count: c.layers,
        };
        let view: vk::ImageViewCreateInfo<'static> = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(c.view)
            .format(c.format)
            .subresource_range(range);
        // A storage descriptor names one level: compare it with a sampled view of level 0 only too.
        let view0: vk::ImageViewCreateInfo<'static> = view.subresource_range(vk::ImageSubresourceRange { level_count: 1, ..range });
        let kinds: [(&str, vk::DescriptorType, &vk::ImageViewCreateInfo<'static>, vk::ImageLayout); 4] = [
            ("sampled/RO", vk::DescriptorType::SAMPLED_IMAGE, &view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            ("sampled/GENERAL", vk::DescriptorType::SAMPLED_IMAGE, &view, vk::ImageLayout::GENERAL),
            ("sampled/GENERAL mip0", vk::DescriptorType::SAMPLED_IMAGE, &view0, vk::ImageLayout::GENERAL),
            ("storage/GENERAL mip0", vk::DescriptorType::STORAGE_IMAGE, &view0, vk::ImageLayout::GENERAL),
        ];
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut ok = true;
        for (label, dt, v, layout) in kinds {
            let info = ImageDescriptorInfo {
                s_type: vk::StructureType::from_raw(ST_IMAGE_DESCRIPTOR_INFO),
                p_next: std::ptr::null(),
                p_view: v,
                layout,
            };
            let res = ResourceDescriptorInfo {
                s_type: vk::StructureType::from_raw(ST_RESOURCE_DESCRIPTOR_INFO),
                p_next: std::ptr::null(),
                ty: dt,
                data: (&raw const info).cast(),
            };
            let mut buf = vec![0xAAu8; size];
            let dst = HostAddressRange { address: buf.as_mut_ptr().cast(), size };
            let r = unsafe { write(device.handle(), 1, &res, &dst) };
            if r != vk::Result::SUCCESS {
                println!("{:24} {label:22} write failed: {r:?}", c.name);
                ok = false;
            } else {
                println!("{:24} {label:22} {}", c.name, hex(&buf));
            }
            out.push(buf);
        }
        if !ok {
            failed += 1;
        } else if out[2] == out[3] {
            same += 1;
            println!("{:24} => storage == sampled (same view, GENERAL)", c.name);
        } else {
            differ += 1;
            let diff: Vec<usize> = (0..size).filter(|&i| out[2][i] != out[3][i]).collect();
            println!("{:24} => storage != sampled, differing bytes {diff:?}", c.name);
        }
        unsafe {
            device.destroy_image(image, None);
            device.free_memory(mem, None);
        }
    }
    println!(
        "VERDICT: Mode {} (cases same={same} differ={differ} failed={failed}, descriptor bytes compared={size})",
        if differ == 0 && failed == 0 && same > 0 { "A" } else { "B" }
    );
    unsafe {
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
}
