// costprobe_vk: the Vulkan twin of d3d12/costprobe_d3d12.cpp. Runs SPIR-V compute kernels
// on a Vulkan device: "exact" kernels read an input file and write their output words
// back to a file, "time" kernels are dispatched between timestamp queries. Headless: no
// window, no surface, no swap chain. Loads vulkan-1.dll (or libvulkan.so.1) at run time.
//
// Usage: costprobe_vk MANIFEST.tsv OUTDIR [--device nvidia|N]
// MANIFEST lines (tab separated, '#' comments), paths relative to the manifest:
//   exact NAME SPV INPUT.bin THREADS OUTWORDS_PER_THREAD
//   time  NAME SPV GROUPS ITERS REPS
// Binding contract (what dxil-spirv makes of the D3D12 kernels' root signature, and what
// the hand-written SPIR-V kernels use): every storage buffer of the module is bound by
// (set, binding) from its decorations; the one with the lower binding number in the
// highest set is the input, the next the output. Params {iters, n, 0, 0} go to a push
// constant block if the module has one, else to the uniform buffer it declares.
// Output: OUTDIR/vk.tsv (name, mode, status, create_ms, gpu_ms) and OUTDIR/exact/NAME.out.
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#define F(name) static PFN_##name name;
F(vkGetInstanceProcAddr) F(vkCreateInstance) F(vkEnumeratePhysicalDevices) F(vkGetPhysicalDeviceProperties)
F(vkGetPhysicalDeviceQueueFamilyProperties) F(vkGetPhysicalDeviceMemoryProperties) F(vkCreateDevice)
F(vkGetDeviceQueue) F(vkCreateBuffer) F(vkGetBufferMemoryRequirements) F(vkAllocateMemory) F(vkBindBufferMemory)
F(vkMapMemory) F(vkCreateShaderModule) F(vkDestroyShaderModule) F(vkCreateDescriptorSetLayout) F(vkCreatePipelineLayout)
F(vkCreateComputePipelines) F(vkDestroyPipeline) F(vkDestroyPipelineLayout) F(vkDestroyDescriptorSetLayout)
F(vkCreateDescriptorPool) F(vkAllocateDescriptorSets) F(vkUpdateDescriptorSets) F(vkResetDescriptorPool)
F(vkCreateCommandPool) F(vkAllocateCommandBuffers) F(vkBeginCommandBuffer) F(vkEndCommandBuffer) F(vkResetCommandBuffer)
F(vkCmdBindPipeline) F(vkCmdBindDescriptorSets) F(vkCmdPushConstants) F(vkCmdDispatch) F(vkCmdPipelineBarrier)
F(vkCmdWriteTimestamp) F(vkCmdResetQueryPool) F(vkCreateQueryPool) F(vkGetQueryPoolResults) F(vkQueueSubmit)
F(vkQueueWaitIdle) F(vkCmdFillBuffer) F(vkGetPhysicalDeviceFeatures2) F(vkGetPhysicalDeviceProperties2)
#undef F

static std::vector<uint8_t> read_file(const std::string &p)
{
	std::ifstream f(p, std::ios::binary);
	return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Binding
{
	uint32_t set, binding;
	VkDescriptorType type;
};

// Minimal SPIR-V reflection: storage buffers, uniform buffers, push constants.
struct Reflect
{
	std::vector<Binding> bindings;
	bool push = false;
	uint32_t push_bytes = 16;
};

static Reflect reflect(const std::vector<uint32_t> &w)
{
	Reflect r;
	std::vector<uint32_t> set(w.size(), ~0u), bind(w.size(), ~0u), ptr_sc(w.size(), ~0u), ptr_ty(w.size(), 0),
	    block(w.size(), 0);
	std::vector<std::pair<uint32_t, uint32_t>> vars; // (id, pointer type)
	for (size_t at = 5; at < w.size();)
	{
		uint32_t n = w[at] >> 16, op = w[at] & 0xffff;
		if (!n)
			break;
		const uint32_t *o = &w[at];
		if (op == 71 && n >= 4) // OpDecorate
		{
			if (o[2] == 34)
				set[o[1]] = o[3];
			if (o[2] == 33)
				bind[o[1]] = o[3];
		}
		if (op == 71 && n >= 3 && (o[2] == 2 || o[2] == 3)) // Block / BufferBlock
			block[o[1]] = o[2];
		if (op == 32) // OpTypePointer
		{
			ptr_sc[o[1]] = o[2];
			ptr_ty[o[1]] = o[3];
		}
		if (op == 59) // OpVariable
			vars.push_back({o[2], o[1]});
		at += n;
	}
	for (auto [id, pt] : vars)
	{
		uint32_t sc = ptr_sc[pt];
		uint32_t pointee = ptr_ty[pt];
		// arrays of blocks are not used by these kernels
		if (sc == 9)
			r.push = true;
		else if (sc == 12)
			r.bindings.push_back({set[id], bind[id], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
		else if (sc == 2)
			r.bindings.push_back({set[id], bind[id],
			                      block[pointee] == 3 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER});
	}
	return r;
}

struct Buf
{
	VkBuffer b = VK_NULL_HANDLE;
	VkDeviceMemory m = VK_NULL_HANDLE;
	void *p = nullptr;
	VkDeviceSize size = 0;
};

struct Gpu
{
	VkInstance inst;
	VkPhysicalDevice pd;
	VkDevice dev;
	VkQueue q;
	uint32_t qf;
	VkCommandPool pool;
	VkCommandBuffer cb;
	VkQueryPool qp;
	VkDescriptorPool dp;
	VkPhysicalDeviceMemoryProperties mp;
	double ts_period;
};

#define VK(x)                                                                                      \
	do                                                                                             \
	{                                                                                              \
		VkResult r_ = (x);                                                                         \
		if (r_ != VK_SUCCESS)                                                                      \
		{                                                                                          \
			fprintf(stderr, "%s failed: %d (line %d)\n", #x, (int)r_, __LINE__);                   \
			return false;                                                                          \
		}                                                                                          \
	} while (0)

static bool make_buf(Gpu &g, VkDeviceSize size, Buf &out)
{
	VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	bi.size = size;
	bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	VK(vkCreateBuffer(g.dev, &bi, nullptr, &out.b));
	VkMemoryRequirements mr;
	vkGetBufferMemoryRequirements(g.dev, out.b, &mr);
	uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	uint32_t ti = ~0u;
	for (uint32_t i = 0; i < g.mp.memoryTypeCount; i++)
		if ((mr.memoryTypeBits & (1u << i)) && (g.mp.memoryTypes[i].propertyFlags & want) == want)
		{
			ti = i;
			break;
		}
	if (ti == ~0u)
		return false;
	VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	ai.allocationSize = mr.size;
	ai.memoryTypeIndex = ti;
	VK(vkAllocateMemory(g.dev, &ai, nullptr, &out.m));
	VK(vkBindBufferMemory(g.dev, out.b, out.m, 0));
	VK(vkMapMemory(g.dev, out.m, 0, VK_WHOLE_SIZE, 0, &out.p));
	out.size = size;
	return true;
}

static bool load_vulkan()
{
#ifdef _WIN32
	HMODULE h = LoadLibraryA("vulkan-1.dll");
	if (!h)
		return false;
	vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(h, "vkGetInstanceProcAddr");
#else
	void *h = dlopen("libvulkan.so.1", RTLD_NOW);
	if (!h)
		return false;
	vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
#endif
	return vkGetInstanceProcAddr != nullptr;
}

static bool init(Gpu &g, const std::string &want, FILE *info)
{
	if (!load_vulkan())
	{
		fprintf(stderr, "no Vulkan loader\n");
		return false;
	}
	vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(nullptr, "vkCreateInstance");
	VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
	app.pApplicationName = "costprobe_vk";
	app.apiVersion = VK_API_VERSION_1_3;
	VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	ici.pApplicationInfo = &app;
	VK(vkCreateInstance(&ici, nullptr, &g.inst));
#define L(name) name = (PFN_##name)vkGetInstanceProcAddr(g.inst, #name);
	L(vkEnumeratePhysicalDevices) L(vkGetPhysicalDeviceProperties) L(vkGetPhysicalDeviceQueueFamilyProperties)
	L(vkGetPhysicalDeviceMemoryProperties) L(vkCreateDevice) L(vkGetDeviceQueue) L(vkCreateBuffer)
	L(vkGetBufferMemoryRequirements) L(vkAllocateMemory) L(vkBindBufferMemory) L(vkMapMemory) L(vkCreateShaderModule)
	L(vkDestroyShaderModule) L(vkCreateDescriptorSetLayout) L(vkCreatePipelineLayout) L(vkCreateComputePipelines)
	L(vkDestroyPipeline) L(vkDestroyPipelineLayout) L(vkDestroyDescriptorSetLayout) L(vkCreateDescriptorPool)
	L(vkAllocateDescriptorSets) L(vkUpdateDescriptorSets) L(vkResetDescriptorPool) L(vkCreateCommandPool)
	L(vkAllocateCommandBuffers) L(vkBeginCommandBuffer) L(vkEndCommandBuffer) L(vkResetCommandBuffer)
	L(vkCmdBindPipeline) L(vkCmdBindDescriptorSets) L(vkCmdPushConstants) L(vkCmdDispatch) L(vkCmdPipelineBarrier)
	L(vkCmdWriteTimestamp) L(vkCmdResetQueryPool) L(vkCreateQueryPool) L(vkGetQueryPoolResults) L(vkQueueSubmit)
	L(vkQueueWaitIdle) L(vkCmdFillBuffer) L(vkGetPhysicalDeviceFeatures2) L(vkGetPhysicalDeviceProperties2)
#undef L
	uint32_t n = 0;
	vkEnumeratePhysicalDevices(g.inst, &n, nullptr);
	std::vector<VkPhysicalDevice> pds(n);
	vkEnumeratePhysicalDevices(g.inst, &n, pds.data());
	if (!n)
		return false;
	g.pd = pds[0];
	for (uint32_t i = 0; i < n; i++)
	{
		VkPhysicalDeviceProperties p;
		vkGetPhysicalDeviceProperties(pds[i], &p);
		if ((want == "nvidia" && p.vendorID == 0x10de) || want == std::to_string(i))
		{
			g.pd = pds[i];
			break;
		}
	}
	VkPhysicalDeviceFloatControlsProperties fc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
	VkPhysicalDeviceDriverProperties dr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
	dr.pNext = &fc;
	VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
	p2.pNext = &dr;
	vkGetPhysicalDeviceProperties2(g.pd, &p2);
	g.ts_period = p2.properties.limits.timestampPeriod;
	fprintf(info, "device\t%s\nvendor\t0x%x\tdevice_id\t0x%x\ndriver\t%s %s\n", p2.properties.deviceName,
	        p2.properties.vendorID, p2.properties.deviceID, dr.driverName, dr.driverInfo);
	fprintf(info, "denorm_ftz32\t%d\tdenorm_preserve32\t%d\tdenorm_ftz16\t%d\tdenorm_preserve16\t%d\n",
	        fc.shaderDenormFlushToZeroFloat32, fc.shaderDenormPreserveFloat32, fc.shaderDenormFlushToZeroFloat16,
	        fc.shaderDenormPreserveFloat16);
	fprintf(info, "rte32\t%d\trtz32\t%d\trte16\t%d\trtz16\t%d\tsigned_zero_inf_nan32\t%d\n",
	        fc.shaderRoundingModeRTEFloat32, fc.shaderRoundingModeRTZFloat32, fc.shaderRoundingModeRTEFloat16,
	        fc.shaderRoundingModeRTZFloat16, fc.shaderSignedZeroInfNanPreserveFloat32);
	vkGetPhysicalDeviceMemoryProperties(g.pd, &g.mp);
	uint32_t qn = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &qn, nullptr);
	std::vector<VkQueueFamilyProperties> qfs(qn);
	vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &qn, qfs.data());
	g.qf = 0;
	for (uint32_t i = 0; i < qn; i++)
		if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
		{
			g.qf = i;
			break;
		}
	float prio = 1.0f;
	VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
	qci.queueFamilyIndex = g.qf;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;
	// Everything the kernels may use: f16/i16/i64, 16-bit storage, float controls are core 1.2.
	VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
	VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
	VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
	f13.pNext = &f12;
	f12.pNext = &f11;
	VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
	f2.pNext = &f13;
	vkGetPhysicalDeviceFeatures2(g.pd, &f2);
	VkPhysicalDeviceVulkan13Features w13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
	VkPhysicalDeviceVulkan12Features w12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
	VkPhysicalDeviceVulkan11Features w11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
	w13.pNext = &w12;
	w12.pNext = &w11;
	w13.subgroupSizeControl = f13.subgroupSizeControl;
	w13.computeFullSubgroups = f13.computeFullSubgroups;
	w13.maintenance4 = f13.maintenance4;
	w12.shaderFloat16 = f12.shaderFloat16;
	w12.shaderInt8 = f12.shaderInt8;
	w12.bufferDeviceAddress = f12.bufferDeviceAddress;
	w12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
	w12.vulkanMemoryModel = f12.vulkanMemoryModel;
	w11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
	VkPhysicalDeviceFeatures2 w2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
	w2.pNext = &w13;
	w2.features.shaderInt64 = f2.features.shaderInt64;
	w2.features.shaderInt16 = f2.features.shaderInt16;
	w2.features.shaderFloat64 = f2.features.shaderFloat64;
	VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
	dci.pNext = &w2;
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	VK(vkCreateDevice(g.pd, &dci, nullptr, &g.dev));
	vkGetDeviceQueue(g.dev, g.qf, 0, &g.q);
	VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
	cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	cpi.queueFamilyIndex = g.qf;
	VK(vkCreateCommandPool(g.dev, &cpi, nullptr, &g.pool));
	VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	cbi.commandPool = g.pool;
	cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cbi.commandBufferCount = 1;
	VK(vkAllocateCommandBuffers(g.dev, &cbi, &g.cb));
	VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
	qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
	qpi.queryCount = 2;
	VK(vkCreateQueryPool(g.dev, &qpi, nullptr, &g.qp));
	VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8}};
	VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
	dpi.maxSets = 8;
	dpi.poolSizeCount = 2;
	dpi.pPoolSizes = ps;
	VK(vkCreateDescriptorPool(g.dev, &dpi, nullptr, &g.dp));
	return true;
}

struct Kernel
{
	VkPipeline pipe = VK_NULL_HANDLE;
	VkPipelineLayout layout = VK_NULL_HANDLE;
	std::vector<VkDescriptorSetLayout> sls;
	Reflect r;
	double create_ms = 0;
};

static bool make_kernel(Gpu &g, const std::string &spv_path, Kernel &k)
{
	auto bytes = read_file(spv_path);
	if (bytes.size() < 20 || bytes.size() % 4)
		return false;
	std::vector<uint32_t> words(bytes.size() / 4);
	memcpy(words.data(), bytes.data(), bytes.size());
	k.r = reflect(words);
	uint32_t max_set = 0;
	for (auto &b : k.r.bindings)
		max_set = std::max(max_set, b.set);
	for (uint32_t s = 0; s <= max_set; s++)
	{
		std::vector<VkDescriptorSetLayoutBinding> lb;
		for (auto &b : k.r.bindings)
			if (b.set == s)
				lb.push_back({b.binding, b.type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
		VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
		li.bindingCount = uint32_t(lb.size());
		li.pBindings = lb.data();
		VkDescriptorSetLayout sl;
		VK(vkCreateDescriptorSetLayout(g.dev, &li, nullptr, &sl));
		k.sls.push_back(sl);
	}
	VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
	VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	pli.setLayoutCount = uint32_t(k.sls.size());
	pli.pSetLayouts = k.sls.data();
	pli.pushConstantRangeCount = k.r.push ? 1 : 0;
	pli.pPushConstantRanges = &pcr;
	VK(vkCreatePipelineLayout(g.dev, &pli, nullptr, &k.layout));
	VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
	smi.codeSize = bytes.size();
	smi.pCode = words.data();
	VkShaderModule sm;
	VK(vkCreateShaderModule(g.dev, &smi, nullptr, &sm));
	VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
	cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
	cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	cpi.stage.module = sm;
	cpi.stage.pName = "main";
	cpi.layout = k.layout;
	auto t0 = std::chrono::steady_clock::now();
	VkResult r = vkCreateComputePipelines(g.dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &k.pipe);
	k.create_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	vkDestroyShaderModule(g.dev, sm, nullptr);
	VK(r);
	return true;
}

static void destroy(Gpu &g, Kernel &k)
{
	if (k.pipe)
		vkDestroyPipeline(g.dev, k.pipe, nullptr);
	if (k.layout)
		vkDestroyPipelineLayout(g.dev, k.layout, nullptr);
	for (auto s : k.sls)
		vkDestroyDescriptorSetLayout(g.dev, s, nullptr);
}

// Binds src/dst/params; returns false when the module's bindings are not the contract.
static bool bind(Gpu &g, Kernel &k, Buf &src, Buf &dst, Buf &params, uint32_t iters, uint32_t n)
{
	uint32_t pc[4] = {iters, n, 0, 0};
	memcpy(params.p, pc, 16);
	vkResetDescriptorPool(g.dev, g.dp, 0);
	std::vector<VkDescriptorSet> sets(k.sls.size());
	VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
	ai.descriptorPool = g.dp;
	ai.descriptorSetCount = uint32_t(sets.size());
	ai.pSetLayouts = k.sls.data();
	if (!sets.empty())
		VK(vkAllocateDescriptorSets(g.dev, &ai, sets.data()));
	std::vector<Binding> ssbo;
	for (auto &b : k.r.bindings)
		if (b.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
			ssbo.push_back(b);
	std::sort(ssbo.begin(), ssbo.end(), [](const Binding &a, const Binding &b) {
		return a.set != b.set ? a.set > b.set : a.binding < b.binding;
	});
	if (ssbo.size() < 2)
	{
		fprintf(stderr, "expected 2 storage buffers, found %zu\n", ssbo.size());
		return false;
	}
	std::vector<VkDescriptorBufferInfo> infos;
	infos.reserve(k.r.bindings.size());
	std::vector<VkWriteDescriptorSet> ws;
	for (auto &b : k.r.bindings)
	{
		Buf *buf = &params;
		if (b.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
			buf = (b.set == ssbo[0].set && b.binding == ssbo[0].binding) ? &src : &dst;
		infos.push_back({buf->b, 0, VK_WHOLE_SIZE});
		VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
		w.dstSet = sets[b.set];
		w.dstBinding = b.binding;
		w.descriptorCount = 1;
		w.descriptorType = b.type;
		w.pBufferInfo = &infos.back();
		ws.push_back(w);
	}
	vkUpdateDescriptorSets(g.dev, uint32_t(ws.size()), ws.data(), 0, nullptr);
	vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe);
	if (!sets.empty())
		vkCmdBindDescriptorSets(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, uint32_t(sets.size()), sets.data(), 0,
		                        nullptr);
	if (k.r.push)
		vkCmdPushConstants(g.cb, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
	return true;
}

static bool submit(Gpu &g)
{
	VK(vkEndCommandBuffer(g.cb));
	VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
	si.commandBufferCount = 1;
	si.pCommandBuffers = &g.cb;
	VK(vkQueueSubmit(g.q, 1, &si, VK_NULL_HANDLE));
	VK(vkQueueWaitIdle(g.q));
	return true;
}

static bool begin(Gpu &g)
{
	VK(vkResetCommandBuffer(g.cb, 0));
	VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	VK(vkBeginCommandBuffer(g.cb, &bi));
	return true;
}

int main(int argc, char **argv)
{
	if (argc < 3)
	{
		fprintf(stderr, "usage: costprobe_vk MANIFEST.tsv OUTDIR [--device nvidia|N]\n");
		return 2;
	}
	std::string manifest = argv[1], out = argv[2], want = "nvidia";
	for (int i = 3; i + 1 < argc; i++)
		if (!strcmp(argv[i], "--device"))
			want = argv[i + 1];
#ifdef _WIN32
	CreateDirectoryA(out.c_str(), nullptr);
	CreateDirectoryA((out + "/exact").c_str(), nullptr);
#else
	(void)!system(("mkdir -p '" + out + "/exact'").c_str());
#endif
	FILE *info = fopen((out + "/vk_device.txt").c_str(), "w");
	Gpu g{};
	if (!info || !init(g, want, info))
		return 1;
	fclose(info);
	FILE *res = fopen((out + "/vk.tsv").c_str(), "w");
	fprintf(res, "name\tmode\tstatus\tcreate_ms\tgpu_ms\n");
	auto base = manifest.substr(0, manifest.find_last_of("/\\") + 1);
	auto rel = [&](const std::string &p) { return base + p; };
	Buf src, dst, params;
	const VkDeviceSize big = 64ull << 20;
	if (!make_buf(g, big, src) || !make_buf(g, big, dst) || !make_buf(g, 256, params))
		return 1;
	std::ifstream mf(manifest);
	std::string line;
	int fails = 0, done = 0;
	while (std::getline(mf, line))
	{
		if (line.empty() || line[0] == '#')
			continue;
		std::vector<std::string> f;
		std::stringstream ss(line);
		std::string x;
		while (std::getline(ss, x, '\t'))
			f.push_back(x);
		if (f.size() < 3)
			continue;
		const std::string &mode = f[0], &name = f[1];
		Kernel k;
		bool ok = make_kernel(g, rel(f[2]), k);
		double gpu_ms = 0;
		if (ok && mode == "exact" && f.size() >= 6)
		{
			auto in = read_file(rel(f[3]));
			uint32_t threads = uint32_t(std::stoul(f[4])), words = uint32_t(std::stoul(f[5]));
			size_t outn = size_t(threads) * words * 4;
			ok = in.size() <= big && outn <= big;
			if (ok)
			{
				memcpy(src.p, in.data(), in.size());
				memset(dst.p, 0xcd, outn);
				ok = begin(g) && bind(g, k, src, dst, params, 1, threads);
				if (ok)
				{
					vkCmdDispatch(g.cb, (threads + 63) / 64, 1, 1);
					ok = submit(g);
				}
				if (ok)
				{
					FILE *o = fopen((out + "/exact/" + name + ".out").c_str(), "wb");
					fwrite(dst.p, 1, outn, o);
					fclose(o);
				}
			}
		}
		else if (ok && mode == "time" && f.size() >= 6)
		{
			uint32_t groups = uint32_t(std::stoul(f[3])), iters = uint32_t(std::stoul(f[4])),
			         reps = uint32_t(std::stoul(f[5]));
			memset(src.p, 0, 1 << 20);
			double best = 1e30;
			for (uint32_t r = 0; ok && r < reps; r++)
			{
				ok = begin(g);
				if (!ok)
					break;
				vkCmdResetQueryPool(g.cb, g.qp, 0, 2);
				ok = bind(g, k, src, dst, params, iters, groups * 64);
				if (!ok)
					break;
				vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g.qp, 0);
				vkCmdDispatch(g.cb, groups, 1, 1);
				vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g.qp, 1);
				ok = submit(g);
				uint64_t ts[2];
				if (ok && vkGetQueryPoolResults(g.dev, g.qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
					best = std::min(best, double(ts[1] - ts[0]) * g.ts_period * 1e-6);
			}
			gpu_ms = best;
		}
		fprintf(res, "%s\t%s\t%s\t%.3f\t%.4f\n", name.c_str(), mode.c_str(), ok ? "ok" : "FAIL", k.create_ms, gpu_ms);
		fflush(res);
		fails += !ok;
		done++;
		destroy(g, k);
	}
	fclose(res);
	printf("%d kernels, %d failed\n", done, fails);
	return fails ? 1 : 0;
}
