// DXIL -> SPIR-V for blackwell-probe, on top of dxil-spirv's C API (the
// converter vkd3d-proton uses). The descriptor layout follows larp's host
// binding model (crates/larp-shader/src/emit/mod.rs):
//
//   b0 space0                  root constants   -> push constants
//   b<i>/t<i>/u<i> space1      root descriptors -> buffer device addresses
//   ResourceDescriptorHeap[]   SM 6.6 heap      -> bindless arrays, one set per type
//   SamplerDescriptorHeap[]    SM 6.6 heap      -> set 0
//   s<n> space0                static samplers  -> set 7, binding n
//
// Heap sets: 0 samplers, 1 SRV images, 2 SRV buffers (0 texel, 1 SSBO),
// 3 UAV images, 4 UAV buffers (0 texel, 1 SSBO), 5 CBVs, 6 acceleration
// structures. Other table-bound views go to sets 8 (SRV), 9 (UAV), 10 (CBV)
// at their register index.

#include "dxil_spirv_c.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{
constexpr unsigned kRootSpace = 1;

struct RootDesc
{
	dxil_spv_resource_class cls;
	unsigned space;
	unsigned reg;
};

struct State
{
	std::vector<RootDesc> roots;
	bool has_b0 = false;
	unsigned root_constant_words = 0;
	std::string log;
};

bool is_global_heap(const dxil_spv_d3d_binding &b)
{
	return b.register_index == UINT32_MAX && b.register_space == UINT32_MAX && b.range_size == UINT32_MAX;
}

bool is_buffer(dxil_spv_resource_kind k)
{
	return k == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || k == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER ||
	       k == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER;
}

bool is_raw(dxil_spv_resource_kind k)
{
	return k == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || k == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER;
}

int root_index(State *s, dxil_spv_resource_class cls, const dxil_spv_d3d_binding &b)
{
	for (size_t i = 0; i < s->roots.size(); i++)
		if (s->roots[i].cls == cls && s->roots[i].space == b.register_space && s->roots[i].reg == b.register_index)
			return int(i);
	return -1;
}

void note_root(State *s, dxil_spv_resource_class cls, const dxil_spv_d3d_binding &b)
{
	if (!is_global_heap(b) && b.register_space == kRootSpace && root_index(s, cls, b) < 0)
		s->roots.push_back({ cls, b.register_space, b.register_index });
}

// Pass 1: learn which bindings exist, so the push-constant block is exact.
dxil_spv_bool scan_srv(void *u, const dxil_spv_d3d_binding *b, dxil_spv_srv_vulkan_binding *)
{
	if (is_buffer(b->kind))
		note_root(static_cast<State *>(u), DXIL_SPV_RESOURCE_CLASS_SRV, *b);
	return DXIL_SPV_TRUE;
}
dxil_spv_bool scan_sampler(void *, const dxil_spv_d3d_binding *, dxil_spv_vulkan_binding *)
{
	return DXIL_SPV_TRUE;
}
dxil_spv_bool scan_cbv(void *u, const dxil_spv_d3d_binding *b, dxil_spv_cbv_vulkan_binding *)
{
	auto *s = static_cast<State *>(u);
	if (!is_global_heap(*b) && b->register_space == 0 && b->register_index == 0)
		s->has_b0 = true;
	else
		note_root(s, DXIL_SPV_RESOURCE_CLASS_CBV, *b);
	return DXIL_SPV_TRUE;
}
dxil_spv_bool scan_uav(void *u, const dxil_spv_uav_d3d_binding *b, dxil_spv_uav_vulkan_binding *)
{
	if (is_buffer(b->d3d_binding.kind) && !b->has_counter)
		note_root(static_cast<State *>(u), DXIL_SPV_RESOURCE_CLASS_UAV, b->d3d_binding);
	return DXIL_SPV_TRUE;
}

// Pass 2: the real mapping.
void heap_or_table(dxil_spv_vulkan_binding &vk, const dxil_spv_d3d_binding &b, unsigned heap_set,
                   unsigned heap_binding, unsigned table_set)
{
	if (is_global_heap(b))
	{
		vk.bindless.use_heap = DXIL_SPV_TRUE;
		vk.set = heap_set;
		vk.binding = heap_binding;
	}
	else
	{
		vk.bindless.use_heap = DXIL_SPV_FALSE;
		vk.set = table_set;
		vk.binding = b.register_index;
	}
}

dxil_spv_bool map_srv(void *u, const dxil_spv_d3d_binding *b, dxil_spv_srv_vulkan_binding *vk)
{
	auto *s = static_cast<State *>(u);
	*vk = {};
	int root = is_buffer(b->kind) ? root_index(s, DXIL_SPV_RESOURCE_CLASS_SRV, *b) : -1;
	if (root >= 0 && !is_global_heap(*b))
	{
		vk->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS;
		vk->buffer_binding.root_constant_index = unsigned(root);
		return DXIL_SPV_TRUE;
	}
	if (b->kind == DXIL_SPV_RESOURCE_KIND_RT_ACCELERATION_STRUCTURE)
		heap_or_table(vk->buffer_binding, *b, 6, 0, 8);
	else if (is_raw(b->kind))
	{
		heap_or_table(vk->buffer_binding, *b, 2, 1, 8);
		vk->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
	}
	else if (b->kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER)
		heap_or_table(vk->buffer_binding, *b, 2, 0, 8);
	else
		heap_or_table(vk->buffer_binding, *b, 1, 0, 8);
	vk->offset_binding.set = 15;
	vk->offset_binding.binding = 0;
	return DXIL_SPV_TRUE;
}

dxil_spv_bool map_sampler(void *, const dxil_spv_d3d_binding *b, dxil_spv_vulkan_binding *vk)
{
	*vk = {};
	heap_or_table(*vk, *b, 0, 0, 7);
	return DXIL_SPV_TRUE;
}

dxil_spv_bool map_uav(void *u, const dxil_spv_uav_d3d_binding *ub, dxil_spv_uav_vulkan_binding *vk)
{
	auto *s = static_cast<State *>(u);
	const auto &b = ub->d3d_binding;
	*vk = {};
	int root = is_buffer(b.kind) && !ub->has_counter ? root_index(s, DXIL_SPV_RESOURCE_CLASS_UAV, b) : -1;
	if (root >= 0 && !is_global_heap(b))
	{
		vk->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS;
		vk->buffer_binding.root_constant_index = unsigned(root);
		return DXIL_SPV_TRUE;
	}
	if (is_raw(b.kind))
	{
		heap_or_table(vk->buffer_binding, b, 4, 1, 9);
		vk->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
	}
	else if (b.kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER)
		heap_or_table(vk->buffer_binding, b, 4, 0, 9);
	else
		heap_or_table(vk->buffer_binding, b, 3, 0, 9);
	if (ub->has_counter)
	{
		vk->counter_binding.bindless.use_heap = DXIL_SPV_FALSE;
		vk->counter_binding.set = 11;
		vk->counter_binding.binding = b.resource_index;
		vk->counter_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
	}
	vk->offset_binding.set = 15;
	vk->offset_binding.binding = 0;
	return DXIL_SPV_TRUE;
}

dxil_spv_bool map_cbv(void *u, const dxil_spv_d3d_binding *b, dxil_spv_cbv_vulkan_binding *vk)
{
	auto *s = static_cast<State *>(u);
	*vk = {};
	if (!is_global_heap(*b) && b->register_space == 0 && b->register_index == 0 && s->root_constant_words)
	{
		vk->push_constant = DXIL_SPV_TRUE;
		vk->vulkan.push_constant.offset_in_words = 0;
		return DXIL_SPV_TRUE;
	}
	int root = root_index(s, DXIL_SPV_RESOURCE_CLASS_CBV, *b);
	if (root >= 0 && !is_global_heap(*b))
	{
		vk->vulkan.uniform_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS;
		vk->vulkan.uniform_binding.root_constant_index = unsigned(root);
		return DXIL_SPV_TRUE;
	}
	heap_or_table(vk->vulkan.uniform_binding, *b, 5, 0, 10);
	return DXIL_SPV_TRUE;
}

void log_cb(void *u, dxil_spv_log_level level, const char *msg)
{
	if (level >= DXIL_SPV_LOG_LEVEL_WARN)
		static_cast<State *>(u)->log += msg;
}

char *dup(const std::string &s)
{
	char *p = static_cast<char *>(malloc(s.size() + 1));
	memcpy(p, s.c_str(), s.size() + 1);
	return p;
}
} // namespace

extern "C" {

struct bwp_options
{
	// Push-constant budget in bytes (NVIDIA: 256). Root descriptors take 8
	// bytes each; b0's constants get what is left, capped at max_root_words.
	uint32_t push_constant_bytes;
	uint32_t max_root_words;
	uint32_t ssbo_alignment;
};

struct bwp_result
{
	uint32_t *spirv;
	size_t spirv_words;
	uint32_t stage;
	uint32_t workgroup[3];
	uint32_t wave_size;
	uint32_t root_descriptors;
	uint32_t root_constant_words;
	char *error;
	char *warnings;
};

void bwp_free(bwp_result *r)
{
	free(r->spirv);
	free(r->error);
	free(r->warnings);
	*r = {};
}

int bwp_convert(const void *dxil, size_t size, const bwp_options *opts, bwp_result *out)
{
	*out = {};
	State state;
	dxil_spv_set_thread_log_callback(log_cb, &state);
	dxil_spv_begin_thread_allocator_context();

	auto fail = [&](const char *what) {
		out->error = dup(std::string(what) + (state.log.empty() ? "" : ": " + state.log));
		dxil_spv_end_thread_allocator_context();
		dxil_spv_set_thread_log_callback(nullptr, nullptr);
		return 1;
	};

	dxil_spv_parsed_blob blob = nullptr;
	if (dxil_spv_parse_dxil_blob(dxil, size, &blob) != DXIL_SPV_SUCCESS)
		return fail("dxil-spirv could not parse the DXIL container");

	dxil_spv_parsed_blob_scan_resources(blob, scan_srv, scan_sampler, scan_cbv, scan_uav, &state);
	unsigned root_bytes = unsigned(state.roots.size()) * 8;
	if (root_bytes > opts->push_constant_bytes)
	{
		dxil_spv_parsed_blob_free(blob);
		return fail("more root descriptors than the push-constant budget holds");
	}
	state.root_constant_words =
	    state.has_b0 ? std::min(opts->max_root_words, (opts->push_constant_bytes - root_bytes) / 4) : 0;

	dxil_spv_converter conv = nullptr;
	if (dxil_spv_create_converter(blob, &conv) != DXIL_SPV_SUCCESS)
	{
		dxil_spv_parsed_blob_free(blob);
		return fail("dxil-spirv could not create a converter");
	}
	dxil_spv_converter_set_srv_remapper(conv, map_srv, &state);
	dxil_spv_converter_set_sampler_remapper(conv, map_sampler, &state);
	dxil_spv_converter_set_uav_remapper(conv, map_uav, &state);
	dxil_spv_converter_set_cbv_remapper(conv, map_cbv, &state);
	dxil_spv_converter_set_root_constant_word_count(conv, state.root_constant_words);
	dxil_spv_converter_set_root_descriptor_count(conv, unsigned(state.roots.size()));

	const dxil_spv_option_shader_demote_to_helper demote = { { DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER },
		                                                     DXIL_SPV_TRUE };
	dxil_spv_converter_add_option(conv, &demote.base);
	const dxil_spv_option_physical_storage_buffer phys = { { DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER },
		                                                   DXIL_SPV_TRUE };
	dxil_spv_converter_add_option(conv, &phys.base);
	const dxil_spv_option_ssbo_alignment align = { { DXIL_SPV_OPTION_SSBO_ALIGNMENT }, opts->ssbo_alignment };
	dxil_spv_converter_add_option(conv, &align.base);
	const dxil_spv_option_typed_uav_read_without_format typed = {
		{ DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT }, DXIL_SPV_TRUE
	};
	dxil_spv_converter_add_option(conv, &typed.base);

	if (dxil_spv_converter_run(conv) != DXIL_SPV_SUCCESS)
	{
		dxil_spv_converter_free(conv);
		dxil_spv_parsed_blob_free(blob);
		return fail("dxil-spirv failed to convert the shader");
	}

	dxil_spv_compiled_spirv compiled = {};
	dxil_spv_converter_get_compiled_spirv(conv, &compiled);
	out->spirv_words = compiled.size / 4;
	out->spirv = static_cast<uint32_t *>(malloc(compiled.size));
	memcpy(out->spirv, compiled.data, compiled.size);
	out->stage = uint32_t(dxil_spv_parsed_blob_get_shader_stage(blob));
	unsigned x = 0, y = 0, z = 0;
	if (dxil_spv_converter_get_compute_workgroup_dimensions(conv, &x, &y, &z) == DXIL_SPV_SUCCESS)
	{
		out->workgroup[0] = x;
		out->workgroup[1] = y;
		out->workgroup[2] = z;
	}
	unsigned wave = 0;
	if (dxil_spv_converter_get_compute_required_wave_size(conv, &wave) == DXIL_SPV_SUCCESS)
		out->wave_size = wave;
	out->root_descriptors = unsigned(state.roots.size());
	out->root_constant_words = state.root_constant_words;
	if (!state.log.empty())
		out->warnings = dup(state.log);

	dxil_spv_converter_free(conv);
	dxil_spv_parsed_blob_free(blob);
	dxil_spv_end_thread_allocator_context();
	dxil_spv_set_thread_log_callback(nullptr, nullptr);
	return 0;
}
}
