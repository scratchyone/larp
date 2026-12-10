//! Minimal Vulkan 1.3 compute context for the NRC kernels: device with
//! VK_KHR_cooperative_matrix + float atomics, buffers, the three pipelines,
//! and recording of training steps and queries with timestamp queries.

use crate::model::{Config, N_WEIGHTS, Params, Push};
use ash::{khr, vk};
use std::ffi::CStr;

mod spv {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

pub struct Buf {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub size: u64,
}

pub struct Kernel {
    pub layout: vk::PipelineLayout,
    pub pipe: vk::Pipeline,
    pub dsl: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
}

pub struct Ctx {
    _entry: ash::Entry,
    _instance: ash::Instance,
    pub dev: ash::Device,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    pub dpool: vk::DescriptorPool,
    pub qpool: vk::QueryPool,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    pub driver: String,
    pub subgroup: u32,
    pub shared_max: u32,
    pub ts_period: f64,
    pub acc16: bool,
    pub tile: u32,
    pub sg_query: u32,
    pub sg_train: u32,
    pub size_control: bool,
    pub coop_props: Vec<String>,
}

fn ty_name(t: vk::ComponentTypeKHR) -> &'static str {
    match t {
        vk::ComponentTypeKHR::FLOAT16 => "f16",
        vk::ComponentTypeKHR::FLOAT32 => "f32",
        vk::ComponentTypeKHR::SINT8 => "s8",
        vk::ComponentTypeKHR::UINT8 => "u8",
        vk::ComponentTypeKHR::SINT32 => "s32",
        vk::ComponentTypeKHR::UINT32 => "u32",
        _ => "other",
    }
}

impl Ctx {
    pub fn new(device_index: Option<usize>) -> Result<Ctx, String> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("loading the Vulkan loader: {e}"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3).application_name(c"nrc-vk-bench");
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
                .map_err(|e| format!("vkCreateInstance: {e}"))?;
            let pdevs = instance.enumerate_physical_devices().map_err(|e| e.to_string())?;
            let coop_inst = khr::cooperative_matrix::Instance::new(&entry, &instance);
            let has_ext = |p: vk::PhysicalDevice, name: &CStr| {
                instance
                    .enumerate_device_extension_properties(p)
                    .unwrap_or_default()
                    .iter()
                    .any(|e| e.extension_name_as_c_str().ok() == Some(name))
            };
            let mut cands: Vec<(usize, vk::PhysicalDevice)> = pdevs
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, p)| has_ext(p, khr::cooperative_matrix::NAME) && has_ext(p, ash::ext::shader_atomic_float::NAME))
                .collect();
            if cands.is_empty() {
                return Err("no Vulkan device exposes VK_KHR_cooperative_matrix and VK_EXT_shader_atomic_float".into());
            }
            let pdev = if let Some(i) = device_index {
                *pdevs.get(i).ok_or("--device out of range")?
            } else {
                cands.sort_by_key(|&(_, p)| {
                    let t = instance.get_physical_device_properties(p).device_type;
                    if t == vk::PhysicalDeviceType::DISCRETE_GPU { 0 } else if t == vk::PhysicalDeviceType::INTEGRATED_GPU { 1 } else { 2 }
                });
                cands[0].1
            };

            let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
            let mut ssc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut drv = vk::PhysicalDeviceDriverProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub).push_next(&mut ssc).push_next(&mut drv);
            instance.get_physical_device_properties2(pdev, &mut props2);
            let props = props2.properties;
            let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
            let driver = format!(
                "{} {}",
                drv.driver_name_as_c_str().unwrap_or(c"?").to_string_lossy(),
                drv.driver_info_as_c_str().unwrap_or(c"?").to_string_lossy()
            );
            let subgroup = sub.subgroup_size;
            let shared_max = props.limits.max_compute_shared_memory_size;
            let ts_period = props.limits.timestamp_period as f64;

            let cps = coop_inst.get_physical_device_cooperative_matrix_properties(pdev).map_err(|e| e.to_string())?;
            let mut coop_props = Vec::new();
            let mut f16_acc16 = [false; 2];
            let mut f16_acc32 = [false; 2];
            for c in &cps {
                coop_props.push(format!(
                    "{}x{}x{} A={} B={} C={} R={} scope={:?}",
                    c.m_size,
                    c.n_size,
                    c.k_size,
                    ty_name(c.a_type),
                    ty_name(c.b_type),
                    ty_name(c.c_type),
                    ty_name(c.result_type),
                    c.scope
                ));
                let square = c.m_size == c.n_size && c.n_size == c.k_size;
                let ti = match c.m_size {
                    16 => 0,
                    8 => 1,
                    _ => continue,
                };
                let base = square && c.a_type == vk::ComponentTypeKHR::FLOAT16 && c.b_type == vk::ComponentTypeKHR::FLOAT16 && c.scope == vk::ScopeKHR::SUBGROUP;
                if base && c.c_type == vk::ComponentTypeKHR::FLOAT16 && c.result_type == vk::ComponentTypeKHR::FLOAT16 {
                    f16_acc16[ti] = true;
                }
                if base && c.c_type == vk::ComponentTypeKHR::FLOAT32 && c.result_type == vk::ComponentTypeKHR::FLOAT32 {
                    f16_acc32[ti] = true;
                }
            }
            // Prefer 16x16x16 (the Tensor Core shape on NVIDIA); 8x8x8 is the
            // fallback some software drivers (lavapipe) expose.
            let ti = if f16_acc32[0] {
                0
            } else if f16_acc32[1] {
                1
            } else {
                return Err(format!("device lacks 16x16x16 (or 8x8x8) f16*f16+f32 subgroup cooperative matrices: {coop_props:?}"));
            };
            let tile = [16u32, 8][ti];

            // Features.
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut faf = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13)
                .push_next(&mut fcm)
                .push_next(&mut faf);
            instance.get_physical_device_features2(pdev, &mut f2);
            let need = [
                ("storageBuffer16BitAccess", f11.storage_buffer16_bit_access),
                ("shaderFloat16", f12.shader_float16),
                ("vulkanMemoryModel", f12.vulkan_memory_model),
                ("cooperativeMatrix", fcm.cooperative_matrix),
                ("shaderBufferFloat32AtomicAdd", faf.shader_buffer_float32_atomic_add),
            ];
            for (n, v) in need {
                if v == 0 {
                    return Err(format!("device lacks feature {n}"));
                }
            }
            let size_control = f13.subgroup_size_control != 0
                && f13.compute_full_subgroups != 0
                && ssc.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
                && (ssc.min_subgroup_size..=ssc.max_subgroup_size).contains(&subgroup);

            let mut e11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(true)
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(f12.vulkan_memory_model_device_scope != 0);
            let mut e13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(size_control).compute_full_subgroups(size_control);
            let mut ecm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut eaf = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default().shader_buffer_float32_atomic_add(true);

            let qf = instance
                .get_physical_device_queue_family_properties(pdev)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.timestamp_valid_bits > 0)
                .ok_or("no compute queue with timestamps")? as u32;
            let prio = [1.0];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
            let exts = [khr::cooperative_matrix::NAME.as_ptr(), ash::ext::shader_atomic_float::NAME.as_ptr()];
            let dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&exts)
                .push_next(&mut e11)
                .push_next(&mut e12)
                .push_next(&mut e13)
                .push_next(&mut ecm)
                .push_next(&mut eaf);
            let dev = instance.create_device(pdev, &dci, None).map_err(|e| format!("vkCreateDevice: {e}"))?;
            let queue = dev.get_device_queue(qf, 0);
            let pool = dev
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(qf).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 64 }];
            let dpool = dev
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET).max_sets(8).pool_sizes(&sizes), None)
                .map_err(|e| e.to_string())?;
            let qpool = dev
                .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(64), None)
                .map_err(|e| e.to_string())?;
            let mem_props = instance.get_physical_device_memory_properties(pdev);

            // Variant choice by shared memory: 4 subgroups per workgroup when they fit, else 2.
            let sg_query = if query_shared(tile, 4) <= shared_max { 4 } else { 2 };
            let sg_train = if train_shared(tile, 4) <= shared_max { 4 } else { 2 };
            Ok(Ctx {
                _entry: entry,
                _instance: instance,
                dev,
                queue,
                pool,
                dpool,
                qpool,
                mem_props,
                name,
                driver,
                subgroup,
                shared_max,
                ts_period,
                acc16: f16_acc16[ti],
                tile,
                sg_query,
                sg_train,
                size_control,
                coop_props,
            })
        }
    }

    fn mem_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
        (0..self.mem_props.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(flags))
            .expect("no memory type")
    }

    pub fn buffer(&self, size: u64, host: bool) -> Buf {
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size.max(16)).usage(usage), None).unwrap();
            let req = self.dev.get_buffer_memory_requirements(buf);
            let flags = if host {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let mem = self
                .dev
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(self.mem_type(req.memory_type_bits, flags)), None)
                .unwrap();
            self.dev.bind_buffer_memory(buf, mem, 0).unwrap();
            Buf { buf, mem, size: size.max(16) }
        }
    }

    pub fn one_shot(&self, f: impl FnOnce(vk::CommandBuffer)) {
        unsafe {
            let cb = self
                .dev
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1))
                .unwrap()[0];
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            f(cb);
            self.dev.end_command_buffer(cb).unwrap();
            let cbs = [cb];
            self.dev.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).unwrap();
            self.dev.queue_wait_idle(self.queue).unwrap();
            self.dev.free_command_buffers(self.pool, &cbs);
        }
    }

    pub fn upload(&self, dst: &Buf, bytes: &[u8]) {
        let st = self.buffer(bytes.len() as u64, true);
        unsafe {
            let p = self.dev.map_memory(st.mem, 0, st.size, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            self.dev.unmap_memory(st.mem);
            self.one_shot(|cb| {
                self.dev.cmd_copy_buffer(cb, st.buf, dst.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes.len() as u64 }])
            });
            self.free(st);
        }
    }

    pub fn download(&self, src: &Buf, len: u64) -> Vec<u8> {
        let st = self.buffer(len, true);
        unsafe {
            self.one_shot(|cb| self.dev.cmd_copy_buffer(cb, src.buf, st.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: len }]));
            let p = self.dev.map_memory(st.mem, 0, st.size, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
            let v = std::slice::from_raw_parts(p, len as usize).to_vec();
            self.dev.unmap_memory(st.mem);
            self.free(st);
            v
        }
    }

    pub fn free(&self, b: Buf) {
        unsafe {
            self.dev.destroy_buffer(b.buf, None);
            self.dev.free_memory(b.mem, None);
        }
    }

    pub fn kernel(&self, code: &[u8], bufs: &[&Buf], local: Option<u32>, iter: Option<u32>) -> Kernel {
        unsafe {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(code)).unwrap();
            let module = self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
            let binds: Vec<_> = (0..bufs.len() as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl = self.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).unwrap();
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: size_of::<Push>() as u32 }];
            let dsls = [dsl];
            let layout = self
                .dev
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)
                .unwrap();
            let data = [local.unwrap_or(0), iter.unwrap_or(1)];
            let entries = [
                vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 },
                vk::SpecializationMapEntry { constant_id: 1, offset: 4, size: 4 },
            ];
            let n_entries = if local.is_some() { 2 } else { 0 };
            let bytes: &[u8] = std::slice::from_raw_parts(data.as_ptr() as *const u8, 8);
            let spec = vk::SpecializationInfo::default().map_entries(&entries[..n_entries]).data(bytes);
            let mut rss = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(self.subgroup);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec);
            if local.is_some() && self.size_control {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut rss);
            }
            let pipe = self
                .dev
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
                .map_err(|(_, e)| e)
                .expect("vkCreateComputePipelines")[0];
            self.dev.destroy_shader_module(module, None);
            let set = self.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.dpool).set_layouts(&dsls)).unwrap()[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                bufs.iter().map(|b| [vk::DescriptorBufferInfo { buffer: b.buf, offset: 0, range: vk::WHOLE_SIZE }]).collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, inf)| {
                    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(inf)
                })
                .collect();
            self.dev.update_descriptor_sets(&writes, &[]);
            Kernel { layout, pipe, dsl, set }
        }
    }

    pub fn free_kernel(&self, k: Kernel) {
        unsafe {
            self.dev.free_descriptor_sets(self.dpool, &[k.set]).ok();
            self.dev.destroy_pipeline(k.pipe, None);
            self.dev.destroy_pipeline_layout(k.layout, None);
            self.dev.destroy_descriptor_set_layout(k.dsl, None);
        }
    }

    pub fn barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
        unsafe {
            self.dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    pub fn dispatch(&self, cb: vk::CommandBuffer, k: &Kernel, push: &Push, groups: u32) {
        unsafe {
            self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipe);
            self.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &[k.set], &[]);
            let bytes = std::slice::from_raw_parts(push as *const Push as *const u8, size_of::<Push>());
            self.dev.cmd_push_constants(cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            self.dev.cmd_dispatch(cb, groups, 1, 1);
        }
    }

    pub fn query_spv(&self, acc16: bool) -> &'static [u8] {
        match (self.tile, self.sg_query, acc16) {
            (16, 4, true) => spv::QUERY_T16_SG4_ACC16,
            (16, 4, false) => spv::QUERY_T16_SG4_ACC32,
            (16, _, true) => spv::QUERY_T16_SG2_ACC16,
            (16, _, false) => spv::QUERY_T16_SG2_ACC32,
            (_, 4, true) => spv::QUERY_T8_SG4_ACC16,
            (_, 4, false) => spv::QUERY_T8_SG4_ACC32,
            (_, _, true) => spv::QUERY_T8_SG2_ACC16,
            (_, _, false) => spv::QUERY_T8_SG2_ACC32,
        }
    }
    pub fn train_spv(&self) -> &'static [u8] {
        match (self.tile, self.sg_train) {
            (16, 4) => spv::TRAIN_T16_SG4,
            (16, _) => spv::TRAIN_T16_SG2,
            (_, 4) => spv::TRAIN_T8_SG4,
            _ => spv::TRAIN_T8_SG2,
        }
    }
    pub fn rows_per_query_group(&self, iter: u32) -> usize {
        (self.sg_query * self.tile * iter) as usize
    }
    pub fn rows_per_train_group(&self, iter: u32) -> usize {
        (self.sg_train * self.tile * iter) as usize
    }
}

/// Shared memory of the query kernel: padded fp16 weights + 2 activation tiles per subgroup.
fn query_shared(tile: u32, sg: u32) -> u32 {
    let pad = if sg == 4 { 8 } else { 0 };
    2 * (48 * (64 + pad) + 2 * 64 * (64 + pad) + 64 * (16 + pad)) + sg * 2 * tile * (64 + pad) * 2
}

/// Shared memory of the train kernel: X, H1..H3, T, D fp16 tiles + fp32 output tile per subgroup.
fn train_shared(tile: u32, sg: u32) -> u32 {
    sg * (2 * tile * (48 + 4 * 64 + 16) + 4 * tile * 16)
}

pub fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
pub fn from_bytes<T: Copy + Default>(b: &[u8]) -> Vec<T> {
    let n = b.len() / size_of::<T>();
    let mut v = vec![T::default(); n];
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * size_of::<T>()) };
    v
}

/// The cache: parameters, optimizer state, I/O buffers and the kernels.
pub struct Nrc {
    pub cfg: Config,
    pub wf: Buf,
    pub wmv: Buf,
    pub wh: Buf,
    pub grid_f: Buf,
    pub grid_mv: Buf,
    pub grid_grad: Buf,
    pub grid_h: Buf,
    pub partials: Buf,
    pub loss: Buf,
    pub samples: Buf,
    pub targets: Buf,
    pub queries: Buf,
    pub out: Buf,
    pub step: u32,
    pub lr: f32,
}

pub struct Kernels {
    pub query: Kernel,
    pub query_iter: u32,
    pub train: Kernel,
    pub train_iter: u32,
    pub adam: Kernel,
}

impl Nrc {
    pub fn new(ctx: &Ctx, cfg: Config, max_batch: usize, max_query: usize) -> Nrc {
        let ge = cfg.grid_entries() as u64;
        let max_wg = max_batch.div_ceil(ctx.rows_per_train_group(1)) as u64;
        Nrc {
            wf: ctx.buffer(N_WEIGHTS as u64 * 4, false),
            wmv: ctx.buffer(N_WEIGHTS as u64 * 8, false),
            wh: ctx.buffer(N_WEIGHTS as u64 * 2, false),
            grid_f: ctx.buffer(ge * 8, false),
            grid_mv: ctx.buffer(ge * 16, false),
            grid_grad: ctx.buffer(ge * 8, false),
            grid_h: ctx.buffer(ge * 4, false),
            partials: ctx.buffer(max_wg * N_WEIGHTS as u64 * 4, false),
            loss: ctx.buffer(16, false),
            samples: ctx.buffer(max_batch as u64 * 16, false),
            targets: ctx.buffer(max_batch as u64 * 16, false),
            queries: ctx.buffer(max_query as u64 * 16, false),
            out: ctx.buffer(max_query as u64 * 8, false),
            cfg,
            step: 0,
            lr: 1e-2,
        }
    }

    pub fn kernels(&self, ctx: &Ctx, acc16: bool, query_iter: u32, train_iter: u32) -> Kernels {
        let q = ctx.kernel(
            ctx.query_spv(acc16),
            &[&self.queries, &self.wh, &self.grid_h, &self.out],
            Some(ctx.sg_query * ctx.subgroup),
            Some(query_iter),
        );
        let t = ctx.kernel(
            ctx.train_spv(),
            &[&self.samples, &self.wh, &self.grid_h, &self.targets, &self.partials, &self.grid_grad, &self.loss],
            Some(ctx.sg_train * ctx.subgroup),
            Some(train_iter),
        );
        let a = ctx.kernel(
            spv::ADAM,
            &[&self.partials, &self.wf, &self.wmv, &self.wh, &self.grid_f, &self.grid_mv, &self.grid_grad, &self.grid_h],
            None,
            None,
        );
        Kernels { query: q, query_iter, train: t, train_iter, adam: a }
    }

    pub fn free_kernels(ctx: &Ctx, k: Kernels) {
        ctx.free_kernel(k.query);
        ctx.free_kernel(k.train);
        ctx.free_kernel(k.adam);
    }

    pub fn set_params(&mut self, ctx: &Ctx, p: &Params) {
        let wh: Vec<half::f16> = p.w.iter().map(|&x| half::f16::from_f32(x)).collect();
        let gh: Vec<half::f16> = p.grid.iter().flat_map(|g| [half::f16::from_f32(g[0]), half::f16::from_f32(g[1])]).collect();
        ctx.upload(&self.wf, bytes(&p.w));
        ctx.upload(&self.wh, bytes(&wh));
        ctx.upload(&self.grid_f, bytes(&p.grid));
        ctx.upload(&self.grid_h, bytes(&gh));
        ctx.one_shot(|cb| unsafe {
            for b in [&self.wmv, &self.grid_mv, &self.grid_grad, &self.loss] {
                ctx.dev.cmd_fill_buffer(cb, b.buf, 0, vk::WHOLE_SIZE, 0);
            }
        });
        self.step = 0;
    }

    pub fn train_groups(&self, ctx: &Ctx, k: &Kernels, rows: usize) -> u32 {
        rows.div_ceil(ctx.rows_per_train_group(k.train_iter)) as u32
    }

    /// Records one optimisation step on `rows` samples at `offset` rows into the
    /// sample buffer (the kernel reads rows [0, rows) of a buffer region, so the
    /// caller uploads each step's batch first). Optional timestamps around
    /// train and Adam.
    pub fn record_step(&mut self, ctx: &Ctx, cb: vk::CommandBuffer, k: &Kernels, rows: usize, ts: Option<(u32, u32, u32)>) {
        self.step += 1;
        let groups = self.train_groups(ctx, k, rows);
        let mut p = self.cfg.push(rows as u32);
        let (b1, b2) = (0.9f32, 0.99f32);
        p.lr = self.lr;
        p.beta1 = b1;
        p.beta2 = b2;
        p.eps = 1e-10;
        p.inv_batch = 1.0 / rows as f32;
        p.bc1 = 1.0 / (1.0 - b1.powi(self.step as i32));
        p.bc2 = 1.0 / (1.0 - b2.powi(self.step as i32));
        p.n_partials = groups;
        unsafe {
            if let Some((a, _, _)) = ts {
                ctx.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, ctx.qpool, a);
            }
            ctx.dispatch(cb, &k.train, &p, groups);
            ctx.barrier(cb);
            if let Some((_, b, _)) = ts {
                ctx.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, ctx.qpool, b);
            }
            let n = (N_WEIGHTS + self.cfg.grid_entries()) as u32;
            ctx.dispatch(cb, &k.adam, &p, n.div_ceil(256));
            ctx.barrier(cb);
            if let Some((_, _, c)) = ts {
                ctx.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, ctx.qpool, c);
            }
        }
    }

    pub fn record_query(&self, ctx: &Ctx, cb: vk::CommandBuffer, k: &Kernels, rows: usize) {
        let p = self.cfg.push(rows as u32);
        ctx.dispatch(cb, &k.query, &p, rows.div_ceil(ctx.rows_per_query_group(k.query_iter)) as u32);
        ctx.barrier(cb);
    }

    pub fn read_out(&self, ctx: &Ctx, rows: usize) -> Vec<[f32; 3]> {
        let raw: Vec<u16> = from_bytes(&ctx.download(&self.out, rows as u64 * 8));
        raw.chunks(4).map(|c| [half::f16::from_bits(c[0]).to_f32(), half::f16::from_bits(c[1]).to_f32(), half::f16::from_bits(c[2]).to_f32()]).collect()
    }
}

