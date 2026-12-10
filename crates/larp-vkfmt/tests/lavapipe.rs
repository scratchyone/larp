//! The plans on a real Vulkan device (lavapipe on the boats and cloud
//! machines; any device with `LARP_VKFMT_DEVICE` unset picks the first).
//! Skipped, with a note, when no Vulkan loader or device is present.

use ash::vk;
use larp_vkfmt::{clear, footprint, image, table, view};

struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    mem: vk::PhysicalDeviceMemoryProperties,
}

impl Gpu {
    fn new() -> Option<Self> {
        // SAFETY: loading the system Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.ok()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        // SAFETY: plain Vulkan setup with valid create infos throughout.
        unsafe {
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .ok()?;
            let pdev = *instance.enumerate_physical_devices().ok()?.first()?;
            let qfi = instance
                .get_physical_device_queue_family_properties(pdev)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))?
                as u32;
            let prio = [1.0];
            let q = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qfi)
                .queue_priorities(&prio)];
            let device = instance
                .create_device(
                    pdev,
                    &vk::DeviceCreateInfo::default().queue_create_infos(&q),
                    None,
                )
                .ok()?;
            let queue = device.get_device_queue(qfi, 0);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(qfi),
                    None,
                )
                .ok()?;
            let mem = instance.get_physical_device_memory_properties(pdev);
            Some(Gpu {
                _entry: entry,
                instance,
                pdev,
                device,
                queue,
                pool,
                mem,
            })
        }
    }

    fn features(&self, f: vk::Format) -> vk::FormatFeatureFlags {
        // SAFETY: a plain query.
        unsafe {
            self.instance
                .get_physical_device_format_properties(self.pdev, f)
        }
        .optimal_tiling_features
    }

    fn memory(
        &self,
        req: vk::MemoryRequirements,
        want: vk::MemoryPropertyFlags,
    ) -> vk::DeviceMemory {
        let t = (0..self.mem.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && self.mem.memory_types[i as usize]
                        .property_flags
                        .contains(want)
            })
            .unwrap();
        // SAFETY: a valid allocation.
        unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(t),
                None,
            )
        }
        .unwrap()
    }

    /// A host-visible buffer of `size` bytes and its mapping.
    fn buffer(&self, size: u64) -> (vk::Buffer, *mut u8) {
        // SAFETY: valid create infos; the memory stays mapped for the test.
        unsafe {
            let b = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(
                        vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::STORAGE_BUFFER,
                    ),
                    None,
                )
                .unwrap();
            let req = self.device.get_buffer_memory_requirements(b);
            let m = self.memory(
                req,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
            self.device.bind_buffer_memory(b, m, 0).unwrap();
            let p = self
                .device
                .map_memory(m, 0, size, vk::MemoryMapFlags::empty())
                .unwrap() as *mut u8;
            std::ptr::write_bytes(p, 0, size as usize);
            (b, p)
        }
    }

    fn image(&self, plan: &image::ImagePlan) -> vk::Image {
        let mut list = vk::ImageFormatListCreateInfo::default();
        let info = plan.create_info(&mut list);
        // SAFETY: the plan's create info.
        unsafe {
            let i = self.device.create_image(&info, None).unwrap();
            let req = self.device.get_image_memory_requirements(i);
            let m = self.memory(req, vk::MemoryPropertyFlags::DEVICE_LOCAL);
            self.device.bind_image_memory(i, m, 0).unwrap();
            i
        }
    }

    fn view(&self, image: vk::Image, v: &view::ImageView) -> vk::ImageView {
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(v.usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(v.view_type)
            .format(v.format)
            .components(v.swizzle.mapping())
            .subresource_range(v.range())
            .push_next(&mut usage);
        // SAFETY: a view the plan made for this image.
        unsafe { self.device.create_image_view(&info, None) }.unwrap()
    }

    /// Records and runs `f` once.
    fn run(&self, f: impl FnOnce(vk::CommandBuffer)) {
        // SAFETY: one primary command buffer, waited on before returning.
        unsafe {
            let cb = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            self.device
                .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            f(cb);
            self.device.end_command_buffer(cb).unwrap();
            let cbs = [cb];
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cbs)],
                    vk::Fence::null(),
                )
                .unwrap();
            self.device.queue_wait_idle(self.queue).unwrap();
        }
    }

    fn barrier(
        &self,
        cb: vk::CommandBuffer,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        let b = [vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(from)
            .new_layout(to)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: vk::REMAINING_MIP_LEVELS,
                base_array_layer: 0,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
            })];
        // SAFETY: a valid barrier in a recording command buffer.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &b,
            )
        }
    }

    /// Runs compute shader `spv` over `w x h` with descriptor 0 = `img` (sampled
    /// or storage) and 1 = `buf`, and 4 bytes of push data.
    fn dispatch(
        &self,
        spv: &[u8],
        storage: bool,
        img: vk::ImageView,
        buf: Option<vk::Buffer>,
        push: u32,
        w: u32,
        h: u32,
    ) {
        let d = &self.device;
        let words: Vec<u32> = spv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let kind = if storage {
            vk::DescriptorType::STORAGE_IMAGE
        } else {
            vk::DescriptorType::SAMPLED_IMAGE
        };
        // SAFETY: plain compute setup with valid infos; objects leak with the test device.
        unsafe {
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let mut bindings = vec![
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(kind)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            if buf.is_some() {
                bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                );
            }
            let set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .unwrap();
            let ranges = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 4,
            }];
            let layouts = [set_layout];
            let pl = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&ranges),
                    None,
                )
                .unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let pipe = d
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(pl)],
                    None,
                )
                .unwrap()[0];
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: kind,
                    descriptor_count: 1,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                },
            ];
            let dp = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .unwrap();
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(dp)
                        .set_layouts(&layouts),
                )
                .unwrap()[0];
            let ii = [vk::DescriptorImageInfo::default()
                .image_view(img)
                .image_layout(vk::ImageLayout::GENERAL)];
            let mut writes = vec![
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(kind)
                    .image_info(&ii),
            ];
            let bi = buf.map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b)
                    .range(vk::WHOLE_SIZE)]
            });
            if let Some(bi) = &bi {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(bi),
                );
            }
            d.update_descriptor_sets(&writes, &[]);
            self.run(|cb| {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
                d.cmd_push_constants(
                    cb,
                    pl,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push.to_le_bytes(),
                );
                d.cmd_dispatch(cb, w, h, 1);
            });
        }
    }
}

fn gpu() -> Option<Gpu> {
    let g = Gpu::new();
    if g.is_none() {
        eprintln!("no Vulkan device: skipped");
    }
    g
}

fn ask(format: u32, flags: u32, casts: &[u32], w: u32, h: u32) -> image::ImageAsk<'_> {
    image::ImageAsk {
        format,
        dim: image::Dim::D2,
        cube: false,
        width: w,
        height: h,
        depth_or_layers: 1,
        mips: 1,
        samples: 1,
        flags,
        casts,
    }
}

/// DXGI's R9G9B9E5_SHAREDEXP: R bits 0..9, G 9..18, B 18..27, exponent 27..32,
/// value = mantissa * 2^(exponent - 15 - 9).
fn r9g9b9e5(t: u32) -> [f32; 3] {
    let e = (t >> 27) as i32;
    let s = 2f32.powi(e - 24);
    [t & 0x1ff, t >> 9 & 0x1ff, t >> 18 & 0x1ff].map(|m| m as f32 * s)
}

fn upload(
    g: &Gpu,
    img: vk::Image,
    aspect: vk::ImageAspectFlags,
    buf: vk::Buffer,
    regions: &[vk::BufferImageCopy],
    to: vk::ImageLayout,
) {
    g.run(|cb| {
        g.barrier(
            cb,
            img,
            aspect,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        // SAFETY: regions inside both resources.
        unsafe {
            g.device.cmd_copy_buffer_to_image(
                cb,
                buf,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                regions,
            )
        };
        g.barrier(cb, img, aspect, vk::ImageLayout::TRANSFER_DST_OPTIMAL, to);
    });
}

/// The title's R32_UINT-written, R9G9B9E5-read textures (larp-gpu
/// `formatviews`): bits written as R32_UINT read back through the cast view
/// as DXGI decodes R9G9B9E5, for every exponent and corner mantissa.
#[test]
fn r32_uint_bits_read_through_r9g9b9e5_as_dxgi_decodes_them() {
    let Some(g) = gpu() else { return };
    let (w, h) = (32u32, 8u32);
    let plan = image::plan(
        &ask(42, image::flags::UNORDERED_ACCESS, &[67], w, h),
        &|f| g.features(f),
    )
    .unwrap();
    let img = g.image(&plan);
    let mut words = Vec::new();
    for e in 0..32u32 {
        for (i, m) in [0u32, 1, 0x100, 0x1ff, 0x0aa, 0x155, 0x0f0, 0x10f]
            .into_iter()
            .enumerate()
        {
            let (r, gg, b) = (m, (m + i as u32 * 37) & 0x1ff, (0x1ff - m) & 0x1ff);
            words.push(e << 27 | b << 18 | gg << 9 | r);
        }
    }
    assert_eq!(words.len() as u32, w * h);
    let desc = footprint::Desc {
        format: 42,
        dim3: false,
        width: w,
        height: h,
        depth_or_layers: 1,
        mips: 1,
    };
    let (f, total) = footprint::copyable(&desc, 0, 1, 0).unwrap();
    let (src, p) = g.buffer(total);
    for (i, t) in words.iter().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        // SAFETY: inside the mapped buffer.
        unsafe {
            (p.add((f[0].offset + u64::from(y * f[0].row_pitch + x * 4)) as usize) as *mut u32)
                .write_unaligned(*t)
        };
    }
    let r = footprint::regions(&desc, &f[0], (0, 0, 0), (w, h, 1)).unwrap();
    upload(
        &g,
        img,
        vk::ImageAspectFlags::COLOR,
        src,
        &r,
        vk::ImageLayout::GENERAL,
    );

    let views = view::plan(&view::ViewAsk {
        resource: 42,
        format: 67,
        kind: view::ViewKind::Srv,
        shape: view::Shape::D2,
        mip: 0,
        mips: 1,
        layer: 0,
        layers: 1,
    })
    .unwrap();
    assert_eq!(views[0].format, vk::Format::E5B9G9R9_UFLOAT_PACK32);
    let v = g.view(img, &views[0]);
    let (out, o) = g.buffer(u64::from(w * h) * 16);
    g.dispatch(
        include_bytes!("shaders/fetch_float.spv"),
        false,
        v,
        Some(out),
        w,
        w,
        h,
    );
    for (i, t) in words.iter().enumerate() {
        // SAFETY: inside the mapped buffer.
        let got = unsafe { (o.add(i * 16) as *const [f32; 4]).read_unaligned() };
        let want = r9g9b9e5(*t);
        assert_eq!(
            [got[0].to_bits(), got[1].to_bits(), got[2].to_bits()],
            want.map(f32::to_bits),
            "texel {i} {t:#x}"
        );
        assert_eq!(got[3], 1.0);
    }
}

/// ClearUnorderedAccessViewUint on R11G11B10_FLOAT: the clear's packed word,
/// stored through the image's R32_UINT twin, is the texel's bits.
#[test]
fn uint_clear_of_r11g11b10_through_its_twin_is_the_packed_word() {
    let Some(g) = gpu() else { return };
    let (w, h) = (4u32, 4u32);
    let plan = image::plan(&ask(26, image::flags::UNORDERED_ACCESS, &[], w, h), &|f| {
        g.features(f)
    })
    .unwrap();
    let img = g.image(&plan);
    let c = clear::uav(26, clear::Value::Uint([0x3c0, 0x7ff, 0x155, 0])).unwrap();
    let packed = clear::bits(&c.value)[0];
    assert_eq!(packed, 0x3c0 | 0x7ff << 11 | 0x155 << 22);
    let views = view::plan(&view::ViewAsk {
        resource: 26,
        format: c.format,
        kind: view::ViewKind::Uav,
        shape: view::Shape::D2,
        mip: 0,
        mips: 1,
        layer: 0,
        layers: 1,
    })
    .unwrap();
    let storage = views
        .iter()
        .find(|v| {
            v.usage == vk::ImageUsageFlags::STORAGE && v.view_type == vk::ImageViewType::TYPE_2D
        })
        .unwrap();
    let v = g.view(img, storage);
    g.run(|cb| {
        g.barrier(
            cb,
            img,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::GENERAL,
        )
    });
    g.dispatch(
        include_bytes!("shaders/store_uint.spv"),
        true,
        v,
        None,
        packed,
        w,
        h,
    );
    let desc = footprint::Desc {
        format: 26,
        dim3: false,
        width: w,
        height: h,
        depth_or_layers: 1,
        mips: 1,
    };
    let (f, total) = footprint::copyable(&desc, 0, 1, 0).unwrap();
    let (dst, p) = g.buffer(total);
    let r = footprint::regions(&desc, &f[0], (0, 0, 0), (w, h, 1)).unwrap();
    g.run(|cb| {
        g.barrier(
            cb,
            img,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        // SAFETY: regions inside both resources.
        unsafe {
            g.device.cmd_copy_image_to_buffer(
                cb,
                img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                &r,
            )
        };
    });
    for y in 0..h {
        for x in 0..w {
            // SAFETY: inside the mapped buffer.
            let t = unsafe {
                (p.add((y * f[0].row_pitch + x * 4) as usize) as *const u32).read_unaligned()
            };
            assert_eq!(t, packed, "({x}, {y})");
        }
    }
}

/// A D24S8 texture's stencil plane, copied in at its D3D12 footprint and read
/// through an X24_TYPELESS_G8_UINT view: (0, stencil, 0, 1), as on D3D12.
#[test]
fn stencil_plane_reads_in_green_through_its_view() {
    let Some(g) = gpu() else { return };
    let ds =
        vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    let format = [(45u32, 47u32), (20, 22)]
        .into_iter()
        .find(|&(f, _)| g.features(table::info(f).unwrap().vk).contains(ds));
    let Some((res, sv)) = format else {
        eprintln!("no sampled depth-stencil format: skipped");
        return;
    };
    let (w, h) = (8u32, 4u32);
    let plan = image::plan(&ask(res, image::flags::DEPTH_STENCIL, &[], w, h), &|f| {
        g.features(f)
    })
    .unwrap();
    let img = g.image(&plan);
    let desc = footprint::Desc {
        format: res,
        dim3: false,
        width: w,
        height: h,
        depth_or_layers: 1,
        mips: 1,
    };
    let (f, total) = footprint::copyable(&desc, 0, 2, 0).unwrap();
    let (src, p) = g.buffer(total);
    for y in 0..h {
        for x in 0..w {
            // SAFETY: inside the mapped buffer.
            unsafe {
                p.add((f[1].offset + u64::from(y * f[1].row_pitch + x)) as usize)
                    .write((y * w + x) as u8 * 7 + 1)
            };
        }
    }
    let mut r = footprint::regions(&desc, &f[0], (0, 0, 0), (w, h, 1)).unwrap();
    r.extend(footprint::regions(&desc, &f[1], (0, 0, 0), (w, h, 1)).unwrap());
    let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    upload(&g, img, both, src, &r, vk::ImageLayout::GENERAL);
    let views = view::plan(&view::ViewAsk {
        resource: plan.dxgi,
        format: sv,
        kind: view::ViewKind::Srv,
        shape: view::Shape::D2,
        mip: 0,
        mips: 1,
        layer: 0,
        layers: 1,
    })
    .unwrap();
    let v = g.view(img, &views[0]);
    let (out, o) = g.buffer(u64::from(w * h) * 16);
    g.dispatch(
        include_bytes!("shaders/fetch_uint.spv"),
        false,
        v,
        Some(out),
        w,
        w,
        h,
    );
    for i in 0..w * h {
        // SAFETY: inside the mapped buffer.
        let got = unsafe { (o.add(i as usize * 16) as *const [u32; 4]).read_unaligned() };
        assert_eq!(got, [0, (i as u8 * 7 + 1) as u32, 0, 1], "texel {i}");
    }
}

/// Every image plan the table and the device allow is a valid image:
/// vkGetPhysicalDeviceImageFormatProperties2 accepts it with its format list.
#[test]
fn every_plan_the_device_allows_is_a_valid_image() {
    let Some(g) = gpu() else { return };
    let (mut checked, mut extended) = (0, 0);
    for format in 1..=191u32 {
        if table::info(format).is_none() {
            continue;
        }
        for flags in [
            0,
            image::flags::RENDER_TARGET,
            image::flags::UNORDERED_ACCESS,
            image::flags::DEPTH_STENCIL,
        ] {
            let Ok(plan) = image::plan(&ask(format, flags, &[], 64, 64), &|f| g.features(f)) else {
                continue;
            };
            let mut list =
                vk::ImageFormatListCreateInfo::default().view_formats(&plan.view_formats);
            let mut info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(plan.format)
                .ty(plan.image_type)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(plan.usage)
                .flags(plan.flags);
            if !plan.view_formats.is_empty() {
                info = info.push_next(&mut list);
            }
            let mut out = vk::ImageFormatProperties2::default();
            // SAFETY: a plain query.
            let r = unsafe {
                g.instance
                    .get_physical_device_image_format_properties2(g.pdev, &info, &mut out)
            };
            if r.is_err() && plan.flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE) {
                // Some drivers (lavapipe) check an EXTENDED_USAGE image's
                // usage against its own format only. The rule is that each
                // usage is supported by a format views can have: check that.
                for u in [
                    vk::ImageUsageFlags::SAMPLED,
                    vk::ImageUsageFlags::STORAGE,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                ] {
                    if !plan.usage.contains(u) {
                        continue;
                    }
                    let some = plan.view_formats.iter().any(|&f| {
                        let i = vk::PhysicalDeviceImageFormatInfo2::default()
                            .format(f)
                            .ty(plan.image_type)
                            .tiling(vk::ImageTiling::OPTIMAL)
                            .usage(u);
                        let mut o = vk::ImageFormatProperties2::default();
                        // SAFETY: a plain query.
                        unsafe {
                            g.instance
                                .get_physical_device_image_format_properties2(g.pdev, &i, &mut o)
                        }
                        .is_ok()
                    });
                    assert!(
                        some,
                        "{} flags {flags:#x}: no view format has {u:?}",
                        table::info(format).unwrap().name
                    );
                }
                extended += 1;
                continue;
            }
            assert!(
                r.is_ok(),
                "{} flags {flags:#x}: {plan:?} {r:?}",
                table::info(format).unwrap().name
            );
            // And the image itself.
            let img = g.image(&plan);
            // SAFETY: never used.
            unsafe { g.device.destroy_image(img, None) };
            checked += 1;
        }
    }
    eprintln!(
        "{checked} plans made as images, {extended} extended-usage plans checked per view format"
    );
    assert!(checked > 100);
}
