// Shared definitions for the NRC cooperative-matrix kernels.
//
// Network: 48 inputs (16 hash-grid features, 16 SH4(direction), 16 SH4(normal))
// -> 64 -> 64 -> 64 (ReLU) -> 16 (first 3 = linear RGB radiance).
// Weights are row-major [in][out] per layer, concatenated W1|W2|W3|W4.
// All matrix products are TILE^3 FP16 cooperative-matrix MMAs at subgroup scope
// (TILE = 16 on NVIDIA; the TILE = 8 build exists for drivers that only expose
// 8x8x8, e.g. Mesa lavapipe, which the tests run on).

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require

#ifndef SG
#define SG 4 // subgroups per workgroup
#endif
#ifndef PAD
#define PAD 8 // fp16 elements of row padding in shared tiles (bank-conflict skew)
#endif

#define N_IN 48
#define N_HID 64
#define N_OUT 16
#define N_LEVELS 8
#ifndef TILE
#define TILE 16 // M = N = K of every cooperative-matrix MMA
#endif

#define W1_OFF 0
#define W2_OFF (W1_OFF + N_IN * N_HID)
#define W3_OFF (W2_OFF + N_HID * N_HID)
#define W4_OFF (W3_OFF + N_HID * N_HID)
#define N_WEIGHTS (W4_OFF + N_HID * N_OUT) // 12288

#define S_IN (N_IN + PAD)
#define S_HID (N_HID + PAD)
#define S_OUT (N_OUT + PAD)

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor

#define MatA coopmat<float16_t, gl_ScopeSubgroup, TILE, TILE, gl_MatrixUseA>
#define MatB coopmat<float16_t, gl_ScopeSubgroup, TILE, TILE, gl_MatrixUseB>
#define Acc32 coopmat<float, gl_ScopeSubgroup, TILE, TILE, gl_MatrixUseAccumulator>
#define Acc16 coopmat<float16_t, gl_ScopeSubgroup, TILE, TILE, gl_MatrixUseAccumulator>

// One query / training record: world position, octahedral normal and view
// direction (2 x unorm8 each, packed into .w), 16 bytes.
struct Query {
    vec3 pos;
    uint nd;
};

layout(push_constant) uniform Push {
    vec4 aabb_min;      // xyz, w = unused
    vec4 aabb_inv_ext;  // xyz = 1/extent, w = unused
    vec4 res_lo;        // grid resolution of levels 0..3
    vec4 res_hi;        // grid resolution of levels 4..7
    uint n_rows;        // rows in this dispatch
    uint grid_log2;     // log2 entries per level
    // Adam (nrc_adam only)
    float lr;
    float beta1;
    float beta2;
    float eps;
    float inv_batch;    // 1 / training rows of this step
    float bc1;          // 1 / (1 - beta1^t)
    float bc2;          // 1 / (1 - beta2^t)
    uint n_partials;    // training workgroups whose partial dW are summed
} pc;

vec3 oct_decode(vec2 e) {
    e = e * 2.0 - 1.0;
    vec3 v = vec3(e.xy, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-v.z, 0.0);
    v.x += v.x >= 0.0 ? -t : t;
    v.y += v.y >= 0.0 ? -t : t;
    return normalize(v);
}

void unpack_nd(uint nd, out vec3 n, out vec3 d) {
    vec4 u = unpackUnorm4x8(nd);
    n = oct_decode(u.xy);
    d = oct_decode(u.zw);
}

// Real spherical harmonics, bands 0..3 (16 coefficients), tiny-cuda-nn ordering.
void sh4(vec3 v, out float o[16]) {
    float x = v.x, y = v.y, z = v.z;
    float xy = x * y, xz = x * z, yz = y * z, x2 = x * x, y2 = y * y, z2 = z * z;
    o[0] = 0.28209479177387814;
    o[1] = -0.48860251190291987 * y;
    o[2] = 0.48860251190291987 * z;
    o[3] = -0.48860251190291987 * x;
    o[4] = 1.0925484305920792 * xy;
    o[5] = -1.0925484305920792 * yz;
    o[6] = 0.94617469575755997 * z2 - 0.31539156525251999;
    o[7] = -1.0925484305920792 * xz;
    o[8] = 0.54627421529603959 * x2 - 0.54627421529603959 * y2;
    o[9] = 0.59004358992664352 * y * (-3.0 * x2 + y2);
    o[10] = 2.8906114426405538 * xy * z;
    o[11] = 0.45704579946446572 * y * (1.0 - 5.0 * z2);
    o[12] = 0.3731763325901154 * z * (5.0 * z2 - 3.0);
    o[13] = 0.45704579946446572 * x * (1.0 - 5.0 * z2);
    o[14] = 1.4453057213202769 * z * (x2 - y2);
    o[15] = 0.59004358992664352 * x * (-x2 + 3.0 * y2);
}

// Multi-resolution hash grid: level l has resolution res_lo/res_hi[l] (host-computed);
// levels whose (res+1)^3 vertices fit the table are indexed densely, the rest
// use the instant-NGP spatial hash. Returns the 8 corner entry indices (within
// the level) and trilinear weights.
void grid_corners(vec3 p01, uint level, out uint idx[8], out float w[8]) {
    float res = level < 4u ? pc.res_lo[level] : pc.res_hi[level - 4u];
    vec3 x = clamp(p01, 0.0, 1.0) * res;
    vec3 c0 = min(floor(x), vec3(res - 1.0));
    vec3 f = x - c0;
    uvec3 ic = uvec3(c0);
    uint size = 1u << pc.grid_log2;
    uint r1 = uint(res) + 1u;
    bool dense = float(r1) * float(r1) * float(r1) <= float(size);
    [[unroll]] for (uint k = 0u; k < 8u; ++k) {
        uvec3 o = uvec3(k & 1u, (k >> 1) & 1u, (k >> 2) & 1u);
        uvec3 c = ic + o;
        uint h = dense ? (c.x + c.y * r1 + c.z * r1 * r1)
                       : (c.x ^ (c.y * 2654435761u) ^ (c.z * 805459861u));
        idx[k] = h & (size - 1u);
        vec3 wf = mix(1.0 - f, f, vec3(o));
        w[k] = wf.x * wf.y * wf.z;
    }
}
