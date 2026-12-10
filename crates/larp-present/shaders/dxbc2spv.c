/* dxbc2spv <in.dxbc> <out.spv> <srvs> <uavs> <samplers> <push bytes>
 * FXC's DXBC for one of larp's own passes -> SPIR-V on larp-rhi's bindless
 * Vulkan layout (crates/larp-rhi/src/vk.rs), register k = heap slot k:
 *   t0..t<srvs-1>     set 0 binding 0 (sampled images), element k; raw or
 *                     structured buffer SRVs set 2 binding 0 (read-only
 *                     storage buffers; needs vkd3d-srv-ssbo.patch), element k
 *   u0..u<uavs-1>     set 1 binding 0 (storage images) or, for buffer UAVs,
 *                     set 2 binding 0 (storage buffers), element k
 *   s0..s<samplers-1> set 3 binding 0, element k
 *   cb0 (space 0)     push constants at offset 0
 * vkd3d-shader does the translation, as vkd3d-proton does for DXBC. Build: cc dxbc2spv.c $(pkg-config --cflags --libs vkd3d-shader)
 */
#include <stdio.h>
#include <stdlib.h>
#include <vkd3d_shader.h>

static void *slurp(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END); *size = ftell(f); fseek(f, 0, SEEK_SET);
    void *p = malloc(*size);
    if (fread(p, 1, *size, f) != *size) exit(2);
    fclose(f);
    return p;
}

int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage: dxbc2spv in.dxbc out.spv srvs uavs samplers push_bytes\n"); return 2; }
    unsigned srvs = atoi(argv[3]), uavs = atoi(argv[4]), samplers = atoi(argv[5]), push_bytes = atoi(argv[6]);
    struct vkd3d_shader_resource_binding bindings[5];
    unsigned n = 0;
    if (srvs) {
        bindings[n++] = (struct vkd3d_shader_resource_binding){ VKD3D_SHADER_DESCRIPTOR_TYPE_SRV, 0, 0, VKD3D_SHADER_VISIBILITY_ALL, VKD3D_SHADER_BINDING_FLAG_IMAGE, { 0, 0, srvs } };
        bindings[n++] = (struct vkd3d_shader_resource_binding){ VKD3D_SHADER_DESCRIPTOR_TYPE_SRV, 0, 0, VKD3D_SHADER_VISIBILITY_ALL, VKD3D_SHADER_BINDING_FLAG_BUFFER, { 2, 0, srvs } };
    }
    if (uavs) {
        bindings[n++] = (struct vkd3d_shader_resource_binding){ VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, 0, 0, VKD3D_SHADER_VISIBILITY_ALL, VKD3D_SHADER_BINDING_FLAG_IMAGE, { 1, 0, uavs } };
        bindings[n++] = (struct vkd3d_shader_resource_binding){ VKD3D_SHADER_DESCRIPTOR_TYPE_UAV, 0, 0, VKD3D_SHADER_VISIBILITY_ALL, VKD3D_SHADER_BINDING_FLAG_BUFFER, { 2, 0, uavs } };
    }
    if (samplers) bindings[n++] = (struct vkd3d_shader_resource_binding){ VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER, 0, 0, VKD3D_SHADER_VISIBILITY_ALL, 0, { 3, 0, samplers } };
    struct vkd3d_shader_push_constant_buffer push = { 0, 0, VKD3D_SHADER_VISIBILITY_ALL, 0, push_bytes };
    struct vkd3d_shader_interface_info iface = {
        .type = VKD3D_SHADER_STRUCTURE_TYPE_INTERFACE_INFO,
        .bindings = bindings, .binding_count = n,
        .push_constant_buffers = &push, .push_constant_buffer_count = 1,
    };
    enum vkd3d_shader_spirv_extension ext[] = { VKD3D_SHADER_SPIRV_EXTENSION_EXT_DESCRIPTOR_INDEXING };
    struct vkd3d_shader_spirv_target_info target = {
        .type = VKD3D_SHADER_STRUCTURE_TYPE_SPIRV_TARGET_INFO, .next = &iface,
        .entry_point = "main", .environment = VKD3D_SHADER_SPIRV_ENVIRONMENT_VULKAN_1_1,
        .extensions = ext, .extension_count = 1,
    };
    struct vkd3d_shader_compile_option opts[] = {
        { VKD3D_SHADER_COMPILE_OPTION_STRIP_DEBUG, 1 },
        { VKD3D_SHADER_COMPILE_OPTION_BUFFER_UAV, VKD3D_SHADER_COMPILE_OPTION_BUFFER_UAV_STORAGE_BUFFER },
        { VKD3D_SHADER_COMPILE_OPTION_TYPED_UAV, VKD3D_SHADER_COMPILE_OPTION_TYPED_UAV_READ_FORMAT_UNKNOWN },
    };
    struct vkd3d_shader_compile_info info = {
        .type = VKD3D_SHADER_STRUCTURE_TYPE_COMPILE_INFO, .next = &target,
        .source_type = VKD3D_SHADER_SOURCE_DXBC_TPF, .target_type = VKD3D_SHADER_TARGET_SPIRV_BINARY,
        .options = opts, .option_count = 3, .log_level = VKD3D_SHADER_LOG_WARNING,
    };
    info.source.code = slurp(argv[1], &info.source.size);
    struct vkd3d_shader_code out = {0};
    char *messages = NULL;
    int rc = vkd3d_shader_compile(&info, &out, &messages);
    if (messages && *messages) fputs(messages, stderr);
    if (rc < 0) { fprintf(stderr, "vkd3d_shader_compile: %d\n", rc); return 1; }
    FILE *o = fopen(argv[2], "wb");
    fwrite(out.code, 1, out.size, o);
    fclose(o);
    return 0;
}
