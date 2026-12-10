// The cache's training pass: one thread per sample, NRC_TRAIN_GROUP samples a
// group. Forward through the grid and the network, the relative L2 loss's
// gradient, then backward one layer at a time: each group writes its own slot
// of the network's partial gradients (no atomics; the optimizer sums the
// slots in order) and adds the grid's gradients as 64-bit fixed point
// (integer adds, so the sum does not depend on the order groups run in).

#include "nrc_common.hlsli"

// Optimizer state (unused here), partial gradients, grid gradients.
RWByteAddressBuffer nrc_partial : register(u2);
RWByteAddressBuffer nrc_grid_grad : register(u3);
// Training samples: position, direction, target radiance (float4 each).
ByteAddressBuffer nrc_samples : register(t0);

groupshared float16_t gs_in[NRC_TRAIN_GROUP][NRC_INPUT];
groupshared float16_t gs_h[3][NRC_TRAIN_GROUP][NRC_HIDDEN];
// Deltas, two buffers: a layer's (read for its weight gradient) and the one
// below it (written meanwhile).
groupshared float gs_d[2][NRC_TRAIN_GROUP][NRC_HIDDEN];

float nrc_layer_input(uint l, uint s, uint c) {
    if (l == 0) {
        return (float)gs_in[s][c];
    }
    return (float)gs_h[l - 1][s][c];
}

[numthreads(NRC_TRAIN_GROUP, 1, 1)]
void main(uint3 group : SV_GroupID, uint s : SV_GroupIndex) {
    uint sample = group.x * NRC_TRAIN_GROUP + s;
    bool live = sample < nrc.count;
    float3 pos = 0.0, dir = float3(0.0, 0.0, 1.0), target = 0.0;
    if (live) {
        uint at = sample * NRC_SAMPLE_BYTES;
        pos = nrc_samples.Load<float4>(at).xyz;
        dir = nrc_samples.Load<float4>(at + 16).xyz;
        target = nrc_samples.Load<float4>(at + 32).xyz;
    }

    float16_t input[NRC_INPUT];
    nrc_encode(pos, dir, input);
    [unroll]
    for (uint i = 0; i < NRC_INPUT; ++i) {
        gs_in[s][i] = input[i];
    }

    // Forward: the thread's own sample, its activations kept in groupshared.
    [loop]
    for (uint l = 0; l < 3; ++l) {
        uint cols = nrc_layer_cols(l), at = nrc_layer_at(l);
        [loop]
        for (uint r = 0; r < NRC_HIDDEN; ++r) {
            float acc = 0.0;
            [loop]
            for (uint c = 0; c < cols; ++c) {
                acc += nrc_weight(at + r * cols + c) * nrc_layer_input(l, s, c);
            }
            gs_h[l][s][r] = (float16_t)max(acc, 0.0);
        }
    }
    float3 y = 0.0;
    [loop]
    for (uint c = 0; c < NRC_HIDDEN; ++c) {
        float h = (float)gs_h[2][s][c];
        y.x += nrc_weight(NRC_LAYER3_AT + c) * h;
        y.y += nrc_weight(NRC_LAYER3_AT + NRC_HIDDEN + c) * h;
        y.z += nrc_weight(NRC_LAYER3_AT + 2 * NRC_HIDDEN + c) * h;
    }

    // The relative L2 loss's gradient (the prediction's square under it is
    // held constant), averaged over the step's samples: layer 3's delta.
    float scale = 1.0 / float(nrc.count);
    float3 dy = live ? 2.0 * (y - target) / (y * y + NRC_LOSS_EPSILON) * scale : 0.0;
    gs_d[1][s][0] = dy.x;
    gs_d[1][s][1] = dy.y;
    gs_d[1][s][2] = dy.z;
    gs_d[1][s][3] = 0.0;
    GroupMemoryBarrierWithGroupSync();

    [loop]
    for (int L = 3; L >= 0; --L) {
        uint rows = nrc_layer_rows(L), cols = nrc_layer_cols(L), at = nrc_layer_at(L);
        uint cur = uint(L) & 1, below = cur ^ 1;
        // The delta one layer down, through its ReLU (at the bottom, the
        // input's gradient), into the other delta buffer.
        [loop]
        for (uint c = 0; c < cols; ++c) {
            float acc = 0.0;
            [loop]
            for (uint r = 0; r < rows; ++r) {
                acc += nrc_weight(at + r * cols + c) * gs_d[cur][s][r];
            }
            if (L > 0) {
                if (gs_h[L - 1][s][c] <= 0.0) {
                    acc = 0.0;
                }
            }
            gs_d[below][s][c] = acc;
        }
        // This layer's weight gradient over the group's samples, in order.
        uint slot = group.x * NRC_MLP_PARAMS + at;
        [loop]
        for (uint e = s; e < rows * cols; e += NRC_TRAIN_GROUP) {
            uint r = e / cols, c = e % cols;
            float acc = 0.0;
            [loop]
            for (uint t = 0; t < NRC_TRAIN_GROUP; ++t) {
                acc += gs_d[cur][t][r] * nrc_layer_input(L, t, c);
            }
            nrc_partial.Store((slot + e) * 4, asuint(acc));
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // The grid's gradients: the input's gradient (in delta buffer 1, this
    // thread's own row) spread over each level's eight corners.
    if (live) {
        [loop]
        for (uint level = 0; level < NRC_LEVELS; ++level) {
            [unroll]
            for (uint corner = 0; corner < 8; ++corner) {
                uint e;
                float w;
                nrc_corner(pos, level, corner, e, w);
                [unroll]
                for (uint k = 0; k < NRC_FEATURES; ++k) {
                    float g = gs_d[1][s][level * NRC_FEATURES + k] * w;
                    int64_t q = (int64_t)round(g * (float)NRC_GRID_GRAD_SCALE);
                    if (q != 0) {
                        nrc_grid_grad.InterlockedAdd64((nrc_grid_param(level, e, k) - NRC_GRID_AT) * 8, q);
                    }
                }
            }
        }
    }
}
