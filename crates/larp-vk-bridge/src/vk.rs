//! The Vulkan side: one device on the D3D12 device's adapter (matched by
//! LUID), a compute queue, the sparse window buffer, compute pipelines and
//! the timeline-ordered dispatch submitter.

use std::ffi::CStr;
use std::fmt;
use std::sync::Mutex;

use ash::vk;

use crate::qualify::{DeviceCaps, Requirements};
use crate::window::{Backing, Range, VaWindow};

/// A Vulkan call that failed, with what was being done.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VkError {
    pub what: &'static str,
    pub result: Option<vk::Result>,
    pub detail: String,
}

impl VkError {
    fn vk(what: &'static str, result: vk::Result) -> Self {
        Self {
            what,
            result: Some(result),
            detail: String::new(),
        }
    }

    fn other(what: &'static str, detail: impl Into<String>) -> Self {
        Self {
            what,
            result: None,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for VkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.result {
            Some(r) => write!(f, "{}: {r:?}", self.what)?,
            None => write!(f, "{}", self.what)?,
        }
        if !self.detail.is_empty() {
            write!(f, " ({})", self.detail)?;
        }
        Ok(())
    }
}

impl std::error::Error for VkError {}

type VkResult<T> = Result<T, VkError>;

/// How to open the device.
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    /// The D3D12 adapter's LUID: only the Vulkan device with the same LUID
    /// can share its memory and fences.
    pub luid: Option<[u8; 8]>,
    /// Ask for the Win32 external memory and semaphore extensions.
    pub interop: bool,
}

/// The opened device.
pub struct Vk {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub(crate) device: ash::Device,
    pub(crate) queue: Mutex<vk::Queue>,
    pub(crate) family: u32,
    /// The queue for sparse binds, when the compute family cannot bind.
    sparse: Option<(Mutex<vk::Queue>, u32)>,
    pub(crate) caps: DeviceCaps,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Nanoseconds per timestamp tick (`VkPhysicalDeviceLimits::timestampPeriod`).
    timestamp_period: f32,
    cache: vk::PipelineCache,
    pub(crate) mem_win32: Option<ash::khr::external_memory_win32::Device>,
    pub(crate) sem_win32: Option<ash::khr::external_semaphore_win32::Device>,
}

// SAFETY: Vulkan handles are plain values; the queues (externally
// synchronised objects) are behind mutexes, and the pipeline cache is
// internally synchronised.
unsafe impl Send for Vk {}
unsafe impl Sync for Vk {}

fn has(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
}

impl Vk {
    /// Opens the Vulkan device on the adapter `opts.luid` names (or the first
    /// device with a compute queue, preferring a discrete card).
    pub fn open(opts: &OpenOptions) -> VkResult<Self> {
        // SAFETY: loading the system's Vulkan loader.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| VkError::other("loading Vulkan", e.to_string()))?;
        // SAFETY: plain query.
        let version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|r| VkError::vk("vkEnumerateInstanceVersion", r))?
            .unwrap_or(vk::API_VERSION_1_0);
        if version < vk::API_VERSION_1_3 {
            return Err(VkError::other(
                "instance",
                format!(
                    "Vulkan {}.{} loader, 1.3 needed",
                    vk::api_version_major(version),
                    vk::api_version_minor(version)
                ),
            ));
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"larp")
            .engine_name(c"larp-vk-bridge")
            .api_version(vk::API_VERSION_1_3);
        // SAFETY: a valid create info.
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
        }
        .map_err(|r| VkError::vk("vkCreateInstance", r))?;
        match Self::open_device(entry.clone(), instance.clone(), opts) {
            Ok(v) => Ok(v),
            Err(e) => {
                // SAFETY: nothing made from the instance survives.
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    fn open_device(
        entry: ash::Entry,
        instance: ash::Instance,
        opts: &OpenOptions,
    ) -> VkResult<Self> {
        // SAFETY: plain queries on a live instance.
        let devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|r| VkError::vk("vkEnumeratePhysicalDevices", r))?;
        let mut best: Option<(vk::PhysicalDevice, u32, DeviceCaps)> = None;
        for pd in devices {
            let caps = read_caps(&instance, pd);
            if let Some(want) = opts.luid
                && caps.luid != Some(want)
            {
                continue;
            }
            // SAFETY: plain query.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let rank = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                _ => 1,
            };
            if best.as_ref().is_none_or(|(_, r, _)| rank > *r) {
                best = Some((pd, rank, caps));
            }
        }
        let Some((physical, _, mut caps)) = best else {
            return Err(VkError::other(
                "choosing a device",
                match opts.luid {
                    Some(l) => format!("no Vulkan device with the D3D12 adapter's LUID {l:02x?}"),
                    None => "no Vulkan device".into(),
                },
            ));
        };
        // SAFETY: plain queries.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let compute =
            |f: &vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let sparse =
            |f: &vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING);
        // An async compute family (no graphics) first, as D3D12's COMPUTE queue.
        let family = families
            .iter()
            .position(|f| compute(f) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| families.iter().position(compute))
            .ok_or_else(|| VkError::other("choosing a queue", "no compute queue family"))?
            as u32;
        let sparse_family = if sparse(&families[family as usize]) {
            Some(family)
        } else {
            families.iter().position(sparse).map(|i| i as u32)
        };
        caps.sparse_buffer &= sparse_family.is_some();
        // SAFETY: plain query.
        let exts = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(|r| VkError::vk("vkEnumerateDeviceExtensionProperties", r))?;
        let mut names = Vec::new();
        let interop = opts.interop
            && has(&exts, ash::khr::external_memory_win32::NAME)
            && has(&exts, ash::khr::external_semaphore_win32::NAME);
        if interop {
            names.push(ash::khr::external_memory_win32::NAME.as_ptr());
            names.push(ash::khr::external_semaphore_win32::NAME.as_ptr());
        }
        caps.win32_interop = interop;

        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(caps.buffer_device_address)
            .timeline_semaphore(caps.timeline_semaphore)
            .shader_float16(caps.shader_float16);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(caps.subgroup32)
            .compute_full_subgroups(caps.subgroup32);
        let base = vk::PhysicalDeviceFeatures::default()
            .shader_int64(caps.shader_int64)
            .sparse_binding(caps.sparse_buffer)
            .sparse_residency_buffer(caps.sparse_buffer);
        let priority = [1.0f32];
        let mut queues = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priority),
        ];
        if let Some(s) = sparse_family
            && s != family
            && caps.sparse_buffer
        {
            queues.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(s)
                    .queue_priorities(&priority),
            );
        }
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names)
            .enabled_features(&base)
            .push_next(&mut f12)
            .push_next(&mut f13);
        // SAFETY: a valid create info whose features were read as supported.
        let device = unsafe { instance.create_device(physical, &info, None) }
            .map_err(|r| VkError::vk("vkCreateDevice", r))?;
        // SAFETY: the queues asked for above.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let sparse = match sparse_family {
            Some(s) if s != family && caps.sparse_buffer => {
                Some((Mutex::new(unsafe { device.get_device_queue(s, 0) }), s))
            }
            _ => None,
        };
        // SAFETY: plain query.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        // SAFETY: plain query.
        let timestamp_period =
            unsafe { instance.get_physical_device_properties(physical) }.limits.timestamp_period;
        // SAFETY: a valid create info.
        let cache = match unsafe {
            device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
        } {
            Ok(c) => c,
            Err(r) => {
                // SAFETY: nothing was made from the device.
                unsafe { device.destroy_device(None) };
                return Err(VkError::vk("vkCreatePipelineCache", r));
            }
        };
        let (mem_win32, sem_win32) = if interop {
            (
                Some(ash::khr::external_memory_win32::Device::new(
                    &instance, &device,
                )),
                Some(ash::khr::external_semaphore_win32::Device::new(
                    &instance, &device,
                )),
            )
        } else {
            (None, None)
        };
        tracing::info!(
            device = %caps.name,
            family,
            sparse = caps.sparse_buffer,
            interop,
            subgroup = caps.subgroup_size,
            subgroup32 = caps.subgroup32,
            "vk-bridge: Vulkan device opened"
        );
        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue: Mutex::new(queue),
            family,
            sparse,
            caps,
            memory,
            timestamp_period,
            cache,
            mem_win32,
            sem_win32,
        })
    }

    pub fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    pub(crate) fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && self.memory.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
    }

    // ---- pipelines -------------------------------------------------------

    /// Makes the compute pipeline of a translated program.
    pub fn make_pipeline(&self, words: &[u32], req: &Requirements) -> VkResult<Pipeline> {
        let d = &self.device;
        // SAFETY: valid create infos; the module is destroyed once the pipeline is made.
        unsafe {
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
                .map_err(|r| VkError::vk("vkCreateShaderModule", r))?;
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(req.push_bytes)];
            let layout = match d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
                None,
            ) {
                Ok(l) => l,
                Err(r) => {
                    d.destroy_shader_module(module, None);
                    return Err(VkError::vk("vkCreatePipelineLayout", r));
                }
            };
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if req.subgroup32 {
                stage = stage
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut size);
            }
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);
            let made = d.create_compute_pipelines(self.cache, &[info], None);
            d.destroy_shader_module(module, None);
            match made {
                Ok(p) => Ok(Pipeline {
                    pipeline: p[0],
                    layout,
                    push_bytes: req.push_bytes,
                    local_size: req.local_size,
                }),
                Err((_, r)) => {
                    d.destroy_pipeline_layout(layout, None);
                    Err(VkError::vk("vkCreateComputePipelines", r))
                }
            }
        }
    }

    pub fn destroy_pipeline(&self, p: Pipeline) {
        // SAFETY: the caller no longer submits work using it.
        unsafe {
            self.device.destroy_pipeline(p.pipeline, None);
            self.device.destroy_pipeline_layout(p.layout, None);
        }
    }

    /// The pipeline cache's data, to keep across runs.
    pub fn pipeline_cache_data(&self) -> VkResult<Vec<u8>> {
        // SAFETY: a live cache.
        unsafe { self.device.get_pipeline_cache_data(self.cache) }
            .map_err(|r| VkError::vk("vkGetPipelineCacheData", r))
    }

    // ---- memory and the window ------------------------------------------

    /// Device-local memory usable behind device addresses (the window's own
    /// backing, where nothing is imported).
    pub fn allocate(&self, size: u64, host_visible: bool) -> VkResult<Memory> {
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let want = if host_visible {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let ty = self
            .memory_type(u32::MAX, want)
            .ok_or_else(|| VkError::other("allocating", format!("no memory type with {want:?}")))?;
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty)
            .push_next(&mut flags);
        // SAFETY: a valid allocate info.
        let memory = unsafe { self.device.allocate_memory(&info, None) }
            .map_err(|r| VkError::vk("vkAllocateMemory", r))?;
        Ok(Memory {
            memory,
            size,
            type_index: ty,
            imported: false,
        })
    }

    pub fn free(&self, m: Memory) {
        // SAFETY: nothing bound to it is used any more.
        unsafe { self.device.free_memory(m.memory, None) };
    }

    /// Maps host-visible memory.
    pub fn map(&self, m: &Memory) -> VkResult<*mut u8> {
        // SAFETY: host-visible memory, mapped once.
        unsafe {
            self.device
                .map_memory(m.memory, 0, m.size, vk::MemoryMapFlags::empty())
        }
        .map(|p| p.cast::<u8>())
        .map_err(|r| VkError::vk("vkMapMemory", r))
    }

    pub fn unmap(&self, m: &Memory) {
        // SAFETY: mapped by `map`.
        unsafe { self.device.unmap_memory(m.memory) };
    }

    /// The window: one sparse buffer with a device address, standing for the
    /// title addresses `title_base..title_base + len` (both on the buffer's
    /// sparse granule, 64 KiB on the cards this is for). `external` lets
    /// D3D12 heaps be bound into it.
    pub fn create_window(
        &self,
        title_base: u64,
        len: u64,
        external: bool,
    ) -> VkResult<DeviceWindow> {
        if !self.caps.sparse_buffer {
            return Err(VkError::other("the window", "no sparse buffer binding"));
        }
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::D3D12_HEAP);
        let mut info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if external {
            info = info.push_next(&mut ext);
        }
        let d = &self.device;
        // SAFETY: valid create infos; destroyed on every failure path.
        unsafe {
            let buffer = d
                .create_buffer(&info, None)
                .map_err(|r| VkError::vk("vkCreateBuffer (window)", r))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let granule = req.alignment.max(1);
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            let window = match VaWindow::new(title_base, len, address, granule) {
                Ok(w) => w,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(VkError::other("the window", e.to_string()));
                }
            };
            Ok(DeviceWindow {
                buffer,
                memory_bits: req.memory_type_bits,
                window,
            })
        }
    }

    pub fn destroy_window(&self, w: DeviceWindow) {
        // SAFETY: no work using it is in flight.
        unsafe { self.device.destroy_buffer(w.buffer, None) };
    }

    /// Binds `memory` (from `offset`) behind the title range `range` of the
    /// window, or unbinds the range with `memory` `None`. Waits for the bind.
    pub fn bind(
        &self,
        w: &mut DeviceWindow,
        range: Range,
        memory: Option<(&Memory, u64)>,
    ) -> VkResult<()> {
        let title = w.window.title_range();
        if range.start < title.start {
            return Err(VkError::other("binding", "below the window"));
        }
        match memory {
            Some((m, offset)) => {
                if w.memory_bits & (1 << m.type_index) == 0 {
                    return Err(VkError::other(
                        "binding",
                        format!("memory type {} cannot back the window", m.type_index),
                    ));
                }
                if offset.checked_add(range.len).is_none_or(|end| end > m.size) {
                    return Err(VkError::other("binding", "range beyond the memory"));
                }
                w.window
                    .bind(
                        range,
                        Backing {
                            memory: vk::Handle::as_raw(m.memory),
                            offset,
                        },
                    )
                    .map_err(|e| VkError::other("binding", e.to_string()))?;
                if let Err(e) = self.sparse_bind(
                    w.buffer,
                    range.start - title.start,
                    range.len,
                    m.memory,
                    offset,
                ) {
                    let _ = w.window.unbind(range.start);
                    return Err(e);
                }
            }
            None => {
                let (r, b) = w
                    .window
                    .unbind(range.start)
                    .map_err(|e| VkError::other("unbinding", e.to_string()))?;
                if let Err(e) = self.sparse_bind(
                    w.buffer,
                    r.start - title.start,
                    r.len,
                    vk::DeviceMemory::null(),
                    0,
                ) {
                    let _ = w.window.bind(r, b);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    fn sparse_bind(
        &self,
        buffer: vk::Buffer,
        at: u64,
        len: u64,
        memory: vk::DeviceMemory,
        offset: u64,
    ) -> VkResult<()> {
        let binds = [vk::SparseMemoryBind::default()
            .resource_offset(at)
            .size(len)
            .memory(memory)
            .memory_offset(offset)];
        let infos = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(buffer)
            .binds(&binds)];
        let bind = vk::BindSparseInfo::default().buffer_binds(&infos);
        let d = &self.device;
        // SAFETY: valid infos; the queue is held for the call; the fence is waited for and destroyed.
        unsafe {
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|r| VkError::vk("vkCreateFence", r))?;
            let queue = self.sparse.as_ref().map_or(&self.queue, |(q, _)| q);
            let sent = {
                let q = queue.lock().unwrap_or_else(|e| e.into_inner());
                d.queue_bind_sparse(*q, &[bind], fence)
            };
            let done = sent.and_then(|()| d.wait_for_fences(&[fence], true, 10_000_000_000));
            d.destroy_fence(fence, None);
            done.map_err(|r| VkError::vk("vkQueueBindSparse", r))
        }
    }

    // ---- timeline semaphores ---------------------------------------------

    /// A timeline semaphore of the bridge's own, at `start`.
    pub fn timeline_semaphore(&self, start: u64) -> VkResult<vk::Semaphore> {
        let mut t = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(start);
        // SAFETY: a valid create info.
        unsafe {
            self.device
                .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None)
        }
        .map_err(|r| VkError::vk("vkCreateSemaphore (timeline)", r))
    }

    pub fn destroy_semaphore(&self, s: vk::Semaphore) {
        // SAFETY: no pending work uses it.
        unsafe { self.device.destroy_semaphore(s, None) };
    }

    pub fn semaphore_value(&self, s: vk::Semaphore) -> VkResult<u64> {
        // SAFETY: a live timeline semaphore.
        unsafe { self.device.get_semaphore_counter_value(s) }
            .map_err(|r| VkError::vk("vkGetSemaphoreCounterValue", r))
    }

    /// Waits on the CPU (tests and teardown only) until `s` reaches `value`.
    pub fn wait_semaphore(&self, s: vk::Semaphore, value: u64, timeout_ns: u64) -> VkResult<()> {
        let sems = [s];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&values);
        // SAFETY: a live timeline semaphore.
        unsafe { self.device.wait_semaphores(&info, timeout_ns) }
            .map_err(|r| VkError::vk("vkWaitSemaphores", r))
    }

    /// Signals `s` to `value` from the CPU (tests standing in for the other API).
    pub fn signal_semaphore(&self, s: vk::Semaphore, value: u64) -> VkResult<()> {
        let info = vk::SemaphoreSignalInfo::default().semaphore(s).value(value);
        // SAFETY: a live timeline semaphore, `value` above its current one.
        unsafe { self.device.signal_semaphore(&info) }
            .map_err(|r| VkError::vk("vkSignalSemaphore", r))
    }

    /// Imports a shared `ID3D12Fence` as a timeline semaphore.
    pub fn import_fence(&self, handle: &crate::handle::SharedHandle) -> VkResult<vk::Semaphore> {
        let Some(ext) = &self.sem_win32 else {
            return Err(VkError::other(
                "importing a fence",
                "no VK_KHR_external_semaphore_win32",
            ));
        };
        let sem = self.timeline_semaphore(0)?;
        let info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
            .semaphore(sem)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE)
            .handle(handle.raw() as vk::HANDLE);
        // SAFETY: a valid import of an open NT handle; the handle stays ours.
        let r =
            unsafe { (ext.fp().import_semaphore_win32_handle_khr)(self.device.handle(), &info) };
        if r != vk::Result::SUCCESS {
            self.destroy_semaphore(sem);
            return Err(VkError::vk("vkImportSemaphoreWin32HandleKHR", r));
        }
        Ok(sem)
    }

    /// Imports a shared `ID3D12Heap` of `size` bytes.
    pub fn import_heap(&self, handle: &crate::handle::SharedHandle, size: u64) -> VkResult<Memory> {
        let Some(ext) = &self.mem_win32 else {
            return Err(VkError::other(
                "importing a heap",
                "no VK_KHR_external_memory_win32",
            ));
        };
        let ty = vk::ExternalMemoryHandleTypeFlags::D3D12_HEAP;
        let raw = handle.raw() as vk::HANDLE;
        let mut props = vk::MemoryWin32HandlePropertiesKHR::default();
        // SAFETY: plain query on an open handle.
        let r = unsafe {
            (ext.fp().get_memory_win32_handle_properties_khr)(
                self.device.handle(),
                ty,
                raw,
                &mut props,
            )
        };
        if r != vk::Result::SUCCESS {
            return Err(VkError::vk("vkGetMemoryWin32HandlePropertiesKHR", r));
        }
        let index = self
            .memory_type(
                props.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| self.memory_type(props.memory_type_bits, vk::MemoryPropertyFlags::empty()))
            .ok_or_else(|| VkError::other("importing a heap", "no memory type for it"))?;
        let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(ty)
            .handle(raw);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(index)
            .push_next(&mut import)
            .push_next(&mut flags);
        // SAFETY: a valid import; the handle stays ours to close.
        let memory = unsafe { self.device.allocate_memory(&info, None) }
            .map_err(|r| VkError::vk("vkAllocateMemory (D3D12 heap import)", r))?;
        Ok(Memory {
            memory,
            size,
            type_index: index,
            imported: true,
        })
    }

    pub(crate) fn raw(&self) -> &ash::Device {
        &self.device
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        // SAFETY: the owner destroyed what it made first (the bridge drops its
        // submitter and pipelines before the device).
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline_cache(self.cache, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn read_caps(instance: &ash::Instance, pd: vk::PhysicalDevice) -> DeviceCaps {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut size = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut id)
        .push_next(&mut sub)
        .push_next(&mut size)
        .push_next(&mut p12);
    // SAFETY: plain query into a valid chain.
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    let props = p2.properties;
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f12)
        .push_next(&mut f13);
    // SAFETY: plain query into a valid chain.
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    let base = f2.features;
    let ops = vk::SubgroupFeatureFlags::BASIC
        | vk::SubgroupFeatureFlags::VOTE
        | vk::SubgroupFeatureFlags::BALLOT
        | vk::SubgroupFeatureFlags::SHUFFLE;
    let subgroup32 = f13.subgroup_size_control == vk::TRUE
        && f13.compute_full_subgroups == vk::TRUE
        && size
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && (size.min_subgroup_size..=size.max_subgroup_size).contains(&32);
    DeviceCaps {
        name: props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        api_version: props.api_version,
        luid: (id.device_luid_valid == vk::TRUE).then_some(id.device_luid),
        buffer_device_address: f12.buffer_device_address == vk::TRUE,
        timeline_semaphore: f12.timeline_semaphore == vk::TRUE,
        shader_float16: f12.shader_float16 == vk::TRUE,
        shader_int64: base.shader_int64 == vk::TRUE,
        subgroup_ops: sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
            && sub.supported_operations.contains(ops),
        subgroup_size: sub.subgroup_size,
        subgroup32,
        sparse_buffer: base.sparse_binding == vk::TRUE && base.sparse_residency_buffer == vk::TRUE,
        win32_interop: false,
        max_push_constants: props.limits.max_push_constants_size,
        max_workgroup_size: props.limits.max_compute_work_group_size,
        max_workgroup_invocations: props.limits.max_compute_work_group_invocations,
        float_controls: larp_spirv::Options {
            shader_denorm_flush_to_zero_float32: p12.shader_denorm_flush_to_zero_float32
                == vk::TRUE,
            shader_denorm_preserve_float16: p12.shader_denorm_preserve_float16 == vk::TRUE,
            shader_rounding_mode_rte_float32: p12.shader_rounding_mode_rte_float32 == vk::TRUE,
            shader_rounding_mode_rte_float16: p12.shader_rounding_mode_rte_float16 == vk::TRUE,
        },
    }
}

/// A made compute pipeline.
#[derive(Debug)]
pub struct Pipeline {
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    pub push_bytes: u32,
    pub local_size: [u32; 3],
}

/// A memory object (allocated, or imported from a D3D12 heap).
#[derive(Debug)]
pub struct Memory {
    pub(crate) memory: vk::DeviceMemory,
    pub size: u64,
    pub type_index: u32,
    pub imported: bool,
}

/// The window's sparse buffer and its bookkeeping.
#[derive(Debug)]
pub struct DeviceWindow {
    pub(crate) buffer: vk::Buffer,
    memory_bits: u32,
    pub window: VaWindow,
}

/// What a dispatch pushes: the title-to-device offset, the heaps' title
/// addresses, the program's code address, the program's user SGPRs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushConstants {
    pub va_base: u64,
    pub view_heap: u64,
    pub sampler_heap: u64,
    /// The title address of the program's code (what `s_getpc_b64` reads).
    pub code: u64,
    pub user: Vec<u32>,
}

impl PushConstants {
    /// The bytes, at `larp-spirv`'s offsets, padded to `size`.
    pub fn bytes(&self, size: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(size as usize);
        out.extend_from_slice(&self.va_base.to_le_bytes());
        out.extend_from_slice(&self.view_heap.to_le_bytes());
        out.extend_from_slice(&self.sampler_heap.to_le_bytes());
        out.extend_from_slice(&self.code.to_le_bytes());
        for u in &self.user {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out.resize(size as usize, 0);
        out
    }
}

/// One dispatch to record.
#[derive(Debug, Clone)]
pub struct Dispatch<'a> {
    pub pipeline: &'a Pipeline,
    pub push: PushConstants,
    pub groups: [u32; 3],
    /// What the dispatch's GPU time is reported under ([`take_times`]): the first eight
    /// bytes of its program's id, big-endian.
    pub label: u64,
}

/// GPU time of submissions on the bridge's queue, by label: (label of each dispatch, the
/// submission's nanoseconds from its first dispatch's start to its last one's end, number of
/// dispatches). Read once a submission's slot comes round again.
static TIMES: Mutex<Vec<(Vec<u64>, u64)>> = Mutex::new(Vec::new());

/// The submission times gathered since the last call ([`TIMES`]).
pub fn take_times() -> Vec<(Vec<u64>, u64)> {
    std::mem::take(&mut *TIMES.lock().unwrap_or_else(|e| e.into_inner()))
}

struct Slot {
    cmd: vk::CommandBuffer,
    /// The timeline value whose signal says the slot's work is done.
    done_at: u64,
    /// Two timestamps around the slot's dispatches, and their labels while unread.
    query: vk::QueryPool,
    labels: Vec<u64>,
}

/// Records and submits dispatches on the compute queue, each submission
/// waiting for one timeline value and signalling another.
pub struct Submitter {
    pool: vk::CommandPool,
    slots: Mutex<Vec<Slot>>,
    /// The timeline whose values gate the slots (the shared fence's semaphore).
    timeline: vk::Semaphore,
}

impl Submitter {
    pub fn new(vk: &Vk, timeline: vk::Semaphore) -> VkResult<Self> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(vk.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: a valid create info.
        let pool = unsafe { vk.raw().create_command_pool(&info, None) }
            .map_err(|r| VkError::vk("vkCreateCommandPool", r))?;
        Ok(Self {
            pool,
            slots: Mutex::new(Vec::new()),
            timeline,
        })
    }

    pub fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    /// Submits `dispatches`, after the timeline reaches `wait`, and signals
    /// it to `signal` behind them. Nothing waits on the CPU.
    pub fn submit(
        &self,
        vk: &Vk,
        dispatches: &[Dispatch<'_>],
        wait: u64,
        signal: u64,
    ) -> VkResult<()> {
        if signal <= wait {
            return Err(VkError::other(
                "submitting",
                format!("signal {signal} not above wait {wait}"),
            ));
        }
        let d = vk.raw();
        let reached = vk.semaphore_value(self.timeline)?;
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let free = slots.iter().position(|s| s.done_at <= reached);
        let at = match free {
            Some(i) => i,
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: a valid allocate info; the pool is used under the slots' lock only.
                let cmd = unsafe { d.allocate_command_buffers(&info) }
                    .map_err(|r| VkError::vk("vkAllocateCommandBuffers", r))?[0];
                let qi = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2);
                // SAFETY: a valid create info.
                let query = unsafe { d.create_query_pool(&qi, None) }
                    .map_err(|r| VkError::vk("vkCreateQueryPool", r))?;
                slots.push(Slot { cmd, done_at: 0, query, labels: Vec::new() });
                slots.len() - 1
            }
        };
        let cmd = slots[at].cmd;
        let query = slots[at].query;
        if !slots[at].labels.is_empty() {
            let mut t = [0u64; 2];
            // SAFETY: the slot's last submission is done (its value is reached).
            if unsafe { d.get_query_pool_results(query, 0, &mut t, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                let ns = (t[1].wrapping_sub(t[0]) as f64 * f64::from(vk.timestamp_period)) as u64;
                let labels = std::mem::take(&mut slots[at].labels);
                TIMES.lock().unwrap_or_else(|e| e.into_inner()).push((labels, ns));
            }
        }
        // SAFETY: the slot's last work is done (its value is reached); the
        // pool is used under the slots' lock; every handle is live.
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|r| VkError::vk("vkResetCommandBuffer", r))?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|r| VkError::vk("vkBeginCommandBuffer", r))?;
            d.cmd_reset_query_pool(cmd, query, 0, 2);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, query, 0);
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            for (k, x) in dispatches.iter().enumerate() {
                if k > 0 {
                    // Console dispatches on one queue see each other's writes.
                    d.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, x.pipeline.pipeline);
                let bytes = x.push.bytes(x.pipeline.push_bytes);
                d.cmd_push_constants(
                    cmd,
                    x.pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &bytes,
                );
                d.cmd_dispatch(cmd, x.groups[0], x.groups[1], x.groups[2]);
            }
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, query, 1);
            let release = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::MEMORY_READ
                        | vk::AccessFlags::MEMORY_WRITE
                        | vk::AccessFlags::HOST_READ,
                )];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &release,
                &[],
                &[],
            );
            d.end_command_buffer(cmd)
                .map_err(|r| VkError::vk("vkEndCommandBuffer", r))?;
            let waits = [self.timeline];
            let wait_values = [wait];
            let signals = [self.timeline];
            let signal_values = [signal];
            let stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
            let cmds = [cmd];
            let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_values)
                .signal_semaphore_values(&signal_values);
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&stages)
                .command_buffers(&cmds)
                .signal_semaphores(&signals)
                .push_next(&mut tl);
            let q = vk.queue.lock().unwrap_or_else(|e| e.into_inner());
            d.queue_submit(*q, &[submit], vk::Fence::null())
                .map_err(|r| VkError::vk("vkQueueSubmit", r))?;
        }
        slots[at].done_at = signal;
        slots[at].labels = dispatches.iter().map(|x| x.label).collect();
        Ok(())
    }

    /// Command buffers made so far (reused once their value is reached).
    pub fn slots(&self) -> usize {
        self.slots.lock().map(|s| s.len()).unwrap_or(0)
    }

    pub fn destroy(self, vk: &Vk) {
        // SAFETY: the device is idle for this (teardown).
        unsafe {
            let _ = vk.raw().device_wait_idle();
            for slot in self.slots.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                vk.raw().destroy_query_pool(slot.query, None);
            }
            vk.raw().destroy_command_pool(self.pool, None);
        }
    }
}
