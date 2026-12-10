/* dxbc2spv <in.dxbc> <out.spv>
 * FXC's DXBC for the plane composite -> SPIR-V on larp-rhi's Vulkan layout
 * (crates/larp-rhi/src/vk.rs): set 0 binding 0 sampled images (t0 = element
 * 0, t1 = element 1), set 3 binding 0 samplers (s0 = element 0), cb0 = push
 * constants at offset 0. vkd3d-shader does the translation, as vkd3d-proton
 * does for DXBC. Build: cc dxbc2spv.c $(pkg-config --cflags --libs vkd3d-shader)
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
    if (argc != 3) { fprintf(stderr, "usage: dxbc2spv in.dxbc out.spv\n"); return 2; }
    struct vkd3d_shader_resource_binding bindings[] = {
        { VKD3D_SHADER_DESCRIPTOR_TYPE_SRV, 0, 0, VKD3D_SHADER_VISIBILITY_ALL, VKD3D_SHADER_BINDING_FLAG_IMAGE, { 0, 0, 2 } },
        { VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER, 0, 0, VKD3D_SHADER_VISIBILITY_ALL, 0, { 3, 0, 1 } },
    };
    struct vkd3d_shader_push_constant_buffer push = { 0, 0, VKD3D_SHADER_VISIBILITY_ALL, 0, 96 };
    struct vkd3d_shader_interface_info iface = {
        .type = VKD3D_SHADER_STRUCTURE_TYPE_INTERFACE_INFO,
        .bindings = bindings, .binding_count = 2,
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
    };
    struct vkd3d_shader_compile_info info = {
        .type = VKD3D_SHADER_STRUCTURE_TYPE_COMPILE_INFO, .next = &target,
        .source_type = VKD3D_SHADER_SOURCE_DXBC_TPF, .target_type = VKD3D_SHADER_TARGET_SPIRV_BINARY,
        .options = opts, .option_count = 1, .log_level = VKD3D_SHADER_LOG_WARNING,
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
