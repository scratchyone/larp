/* dxbc2spv_local <in.dxbc> <out.spv> <push bytes> [T|U|S|C:lo:hi ...]
 * FXC's DXBC for one of larp's own passes -> SPIR-V on a classic per-pipeline
 * layout (larp-rhi PipelineLayout::Local; register space 0 only): each range
 * the DXBC declares (FXC's dcl_*: class, first and last register) is one
 * binding of that many descriptors, the numbers tools/hlsl-spirv/census.py
 * gives dxc:
 *   cb0                        push data at 0 when <push bytes> > 0, else binding 0
 *   cb_k (k >= 1)              set 0 binding k (uniform buffer)
 *   t_k                        set 0 binding 1000 + k (image, raw/structured buffer
 *                              as a read-only storage buffer, typed buffer as texel buffer)
 *   u_k                        set 0 binding 2000 + k
 *   s_k                        set 0 binding 3000 + k
 * For the passes larp-rhi's Bindless layout cannot take (HOME-3077's dxbc2spv):
 * t and u buffers at the same k, root views, or more than one constant buffer.
 * vkd3d-shader does the translation, with HOME-3077's vkd3d-srv-ssbo.patch.
 * Raw/structured UAVs are storage buffers, typed ones texel buffers, unless
 * DXBC2SPV_TEXEL_UAV=1 makes every buffer UAV a texel buffer.
 * Build: cc dxbc2spv_local.c $(pkg-config --cflags --libs vkd3d-shader)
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
    if (argc < 4) { fprintf(stderr, "usage: dxbc2spv_local in.dxbc out.spv push_bytes [T|U|S|C:lo:hi ...]\n"); return 2; }
    unsigned push_bytes = atoi(argv[3]), n = 0;
    /* DXBC2SPV_TEXEL_UAV=1: buffer UAVs as storage texel buffers (vkd3d-proton's
     * default), for a pass with typed buffer UAVs: vkd3d-shader's storage-buffer
     * form of a typed ld_uav_typed fails spirv-val (mvfg passes 3 and 6). */
    const char *te = getenv("DXBC2SPV_TEXEL_UAV");
    int texel = te && *te == '1';
    struct vkd3d_shader_resource_binding *b = calloc(argc, sizeof *b);
    for (int i = 4; i < argc; i++) {
        char cls; unsigned lo, hi;
        if (sscanf(argv[i], "%c:%u:%u", &cls, &lo, &hi) != 3 || hi < lo) { fprintf(stderr, "bad range %s\n", argv[i]); return 2; }
        unsigned any = VKD3D_SHADER_BINDING_FLAG_IMAGE | VKD3D_SHADER_BINDING_FLAG_BUFFER;
        struct vkd3d_shader_resource_binding r = { 0, 0, lo, VKD3D_SHADER_VISIBILITY_ALL, any, { 0, 0, hi - lo + 1 } };
        switch (cls) {
        case 'T': r.type = VKD3D_SHADER_DESCRIPTOR_TYPE_SRV; r.binding.binding = 1000 + lo; break;
        case 'U': r.type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV; r.binding.binding = 2000 + lo; break;
        case 'S': r.type = VKD3D_SHADER_DESCRIPTOR_TYPE_SAMPLER; r.flags = 0; r.binding.binding = 3000 + lo; break;
        case 'C':
            if (lo == 0 && push_bytes) {
                if (hi == 0) continue;
                lo = r.register_index = 1;
            }
            r.type = VKD3D_SHADER_DESCRIPTOR_TYPE_CBV; r.flags = VKD3D_SHADER_BINDING_FLAG_BUFFER;
            r.binding.binding = lo; r.binding.count = hi - lo + 1; break;
        default: fprintf(stderr, "bad class %c\n", cls); return 2;
        }
        b[n++] = r;
    }
    struct vkd3d_shader_push_constant_buffer push = { 0, 0, VKD3D_SHADER_VISIBILITY_ALL, 0, push_bytes };
    struct vkd3d_shader_interface_info iface = {
        .type = VKD3D_SHADER_STRUCTURE_TYPE_INTERFACE_INFO,
        .bindings = b, .binding_count = n,
        .push_constant_buffers = &push, .push_constant_buffer_count = push_bytes ? 1 : 0,
    };
    enum vkd3d_shader_spirv_extension ext[] = { VKD3D_SHADER_SPIRV_EXTENSION_EXT_DESCRIPTOR_INDEXING };
    struct vkd3d_shader_spirv_target_info target = {
        .type = VKD3D_SHADER_STRUCTURE_TYPE_SPIRV_TARGET_INFO, .next = &iface,
        .entry_point = "main", .environment = VKD3D_SHADER_SPIRV_ENVIRONMENT_VULKAN_1_1,
        .extensions = ext, .extension_count = 1,
    };
    struct vkd3d_shader_compile_option opts[] = {
        { VKD3D_SHADER_COMPILE_OPTION_STRIP_DEBUG, 1 },
        { VKD3D_SHADER_COMPILE_OPTION_BUFFER_UAV, texel ? VKD3D_SHADER_COMPILE_OPTION_BUFFER_UAV_STORAGE_TEXEL_BUFFER
                                                        : VKD3D_SHADER_COMPILE_OPTION_BUFFER_UAV_STORAGE_BUFFER },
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
