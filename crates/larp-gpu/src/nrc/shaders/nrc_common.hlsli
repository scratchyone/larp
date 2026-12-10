// The online neural radiance cache's shared declarations (`crates/larp-gpu/src/nrc`).
// Shader Model 6.6 with native 16-bit types (`-enable-16bit-types`).
//
// Every number here is also a constant of `nrc/layout.rs`; a test there reads
// the `#define`s of this file and checks each against Rust.

#define NRC_LEVELS 8
#define NRC_FEATURES 2
#define NRC_TABLE_LOG2 16
#define NRC_TABLE 65536
#define NRC_COARSEST 16.0
#define NRC_SH 16
#define NRC_INPUT 32
#define NRC_HIDDEN 64
#define NRC_OUTPUT_ROWS 4
#define NRC_LAYER0_AT 0
#define NRC_LAYER1_AT 2048
#define NRC_LAYER2_AT 6144
#define NRC_LAYER3_AT 10240
#define NRC_MLP_PARAMS 10496
#define NRC_GRID_AT 10496
#define NRC_GRID_PARAMS 1048576
#define NRC_PARAMS 1059072
#define NRC_TRAIN_GROUP 32
#define NRC_OPTIMIZE_GROUP 256
#define NRC_QUERY_GROUP 64
#define NRC_SAMPLE_BYTES 48
#define NRC_QUERY_BYTES 32
#define NRC_ANSWER_BYTES 16
#define NRC_LOSS_EPSILON 0.01
// 2^40: the grid's gradient sums are 64-bit fixed point.
#define NRC_GRID_GRAD_SCALE 1099511627776.0

// The passes' settings (root constants b0).
struct NrcConstants {
    uint count;      // samples of this step (training), queries (query)
    uint groups;     // training groups whose partial gradients the optimizer sums
    float lr_mlp;
    float lr_grid;
    float beta1;
    float beta2;
    float c1;        // 1 / (1 - beta1^t)
    float c2;        // 1 / (1 - beta2^t)
    float epsilon;
};
ConstantBuffer<NrcConstants> nrc : register(b0);

// Half parameters: the network's weights, then the grid's features.
RWByteAddressBuffer nrc_half : register(u0);

float nrc_weight(uint p) {
    return (float)nrc_half.Load<float16_t>(p * 2);
}

uint nrc_hash(int3 c) {
    uint h = uint(c.x) ^ (uint(c.y) * 2654435761u) ^ (uint(c.z) * 805459861u);
    return h & (NRC_TABLE - 1);
}

float nrc_cell(uint level) {
    return NRC_COARSEST / float(1u << level);
}

// The grid parameter of feature `k` of entry `e` on `level`.
uint nrc_grid_param(uint level, uint e, uint k) {
    return NRC_GRID_AT + (level * NRC_TABLE + e) * NRC_FEATURES + k;
}

// Corner `corner` (bits x, y, z) of the cell around `pos` on `level`: its
// entry and trilinear weight.
void nrc_corner(float3 pos, uint level, uint corner, out uint e, out float w) {
    float3 s = pos / nrc_cell(level);
    float3 c0 = floor(s);
    float3 f = s - c0;
    uint3 bit = uint3(corner & 1, (corner >> 1) & 1, (corner >> 2) & 1);
    float3 t = select(bit != 0, f, 1.0 - f);
    w = t.x * t.y * t.z;
    e = nrc_hash(int3(c0) + int3(bit));
}

// Real spherical harmonics of degree 4 of unit `d` (tiny-cuda-nn's).
void nrc_sh4(float3 d, out float sh[NRC_SH]) {
    float x = d.x, y = d.y, z = d.z;
    float xx = x * x, yy = y * y, zz = z * z;
    sh[0] = 0.2820948;
    sh[1] = -0.4886025 * y;
    sh[2] = 0.4886025 * z;
    sh[3] = -0.4886025 * x;
    sh[4] = 1.0925484 * x * y;
    sh[5] = -1.0925484 * y * z;
    sh[6] = 0.9461747 * zz - 0.31539157;
    sh[7] = -1.0925484 * x * z;
    sh[8] = 0.5462742 * (xx - yy);
    sh[9] = 0.5900436 * y * (-3.0 * xx + yy);
    sh[10] = 2.8906114 * x * y * z;
    sh[11] = 0.4570458 * y * (1.0 - 5.0 * zz);
    sh[12] = 0.37317633 * z * (5.0 * zz - 3.0);
    sh[13] = 0.4570458 * x * (1.0 - 5.0 * zz);
    sh[14] = 1.4453057 * z * (xx - yy);
    sh[15] = 0.5900436 * x * (-xx + 3.0 * yy);
}

// The network input of `pos` looking along `dir`, as halves.
void nrc_encode(float3 pos, float3 dir, out float16_t input[NRC_INPUT]) {
    [unroll]
    for (uint level = 0; level < NRC_LEVELS; ++level) {
        float2 feat = 0.0;
        [unroll]
        for (uint corner = 0; corner < 8; ++corner) {
            uint e;
            float w;
            nrc_corner(pos, level, corner, e, w);
            vector<float16_t, 2> v = nrc_half.Load<vector<float16_t, 2> >(nrc_grid_param(level, e, 0) * 2);
            feat += w * float2(v);
        }
        input[level * NRC_FEATURES] = (float16_t)feat.x;
        input[level * NRC_FEATURES + 1] = (float16_t)feat.y;
    }
    float sh[NRC_SH];
    nrc_sh4(dir, sh);
    [unroll]
    for (uint i = 0; i < NRC_SH; ++i) {
        input[NRC_LEVELS * NRC_FEATURES + i] = (float16_t)sh[i];
    }
}

uint nrc_layer_at(uint l) {
    return l == 0 ? NRC_LAYER0_AT : l == 1 ? NRC_LAYER1_AT : l == 2 ? NRC_LAYER2_AT : NRC_LAYER3_AT;
}

uint nrc_layer_rows(uint l) {
    return l == 3 ? NRC_OUTPUT_ROWS : NRC_HIDDEN;
}

uint nrc_layer_cols(uint l) {
    return l == 0 ? NRC_INPUT : NRC_HIDDEN;
}
