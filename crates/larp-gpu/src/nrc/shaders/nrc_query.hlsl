// The cache's query pass: one thread per query, the grid and the network
// forward (weights read as halves, sums in float, activations stored as
// halves in groupshared), answering RGB radiance not below zero.

#include "nrc_common.hlsli"

// Queries: position, direction (float4 each).
ByteAddressBuffer nrc_queries : register(t0);
// Answers: RGB radiance and 1.
RWByteAddressBuffer nrc_answers : register(u5);

groupshared float16_t gs_a[2][NRC_QUERY_GROUP][NRC_HIDDEN];

[numthreads(NRC_QUERY_GROUP, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint s : SV_GroupIndex) {
    if (id.x >= nrc.count) {
        return;
    }
    uint at = id.x * NRC_QUERY_BYTES;
    float3 pos = nrc_queries.Load<float4>(at).xyz;
    float3 dir = nrc_queries.Load<float4>(at + 16).xyz;

    float16_t input[NRC_INPUT];
    nrc_encode(pos, dir, input);
    [loop]
    for (uint r = 0; r < NRC_HIDDEN; ++r) {
        float acc = 0.0;
        [unroll]
        for (uint c = 0; c < NRC_INPUT; ++c) {
            acc += nrc_weight(NRC_LAYER0_AT + r * NRC_INPUT + c) * (float)input[c];
        }
        gs_a[0][s][r] = (float16_t)max(acc, 0.0);
    }
    [unroll]
    for (uint l = 1; l < 3; ++l) {
        uint from = (l - 1) & 1, to = l & 1, w0 = nrc_layer_at(l);
        [loop]
        for (uint r = 0; r < NRC_HIDDEN; ++r) {
            float acc = 0.0;
            [loop]
            for (uint c = 0; c < NRC_HIDDEN; ++c) {
                acc += nrc_weight(w0 + r * NRC_HIDDEN + c) * (float)gs_a[from][s][c];
            }
            gs_a[to][s][r] = (float16_t)max(acc, 0.0);
        }
    }
    float3 y = 0.0;
    [loop]
    for (uint c = 0; c < NRC_HIDDEN; ++c) {
        float h = (float)gs_a[0][s][c];
        y.x += nrc_weight(NRC_LAYER3_AT + c) * h;
        y.y += nrc_weight(NRC_LAYER3_AT + NRC_HIDDEN + c) * h;
        y.z += nrc_weight(NRC_LAYER3_AT + 2 * NRC_HIDDEN + c) * h;
    }
    nrc_answers.Store<float4>(id.x * NRC_ANSWER_BYTES, float4(max(y, 0.0), 1.0));
}
