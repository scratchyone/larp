// The cache's optimizer pass: Adam on two parameters a thread (so each thread
// writes a whole dword of the half copy). A network parameter's gradient is
// the sum of the training groups' partial slots, in group order; a grid
// parameter's is its fixed-point sum, which the pass clears for the next step.
// Float master weights and both moments are kept; parameters with no gradient
// and no moment are left as they are.

#include "nrc_common.hlsli"

// Float master weights, first moments, second moments: NRC_PARAMS floats each.
RWByteAddressBuffer nrc_state : register(u1);
RWByteAddressBuffer nrc_partial : register(u2);
RWByteAddressBuffer nrc_grid_grad : register(u3);

float nrc_gradient(uint p) {
    if (p < NRC_MLP_PARAMS) {
        float g = 0.0;
        [loop]
        for (uint i = 0; i < nrc.groups; ++i) {
            g += asfloat(nrc_partial.Load((i * NRC_MLP_PARAMS + p) * 4));
        }
        return g;
    }
    uint at = (p - NRC_GRID_AT) * 8;
    int64_t sum = nrc_grid_grad.Load<int64_t>(at);
    if (sum != 0) {
        nrc_grid_grad.Store<int64_t>(at, 0);
    }
    return (float)sum * (float)(1.0 / NRC_GRID_GRAD_SCALE);
}

float nrc_adam(uint p, float old_half) {
    float g = nrc_gradient(p);
    float m = asfloat(nrc_state.Load((NRC_PARAMS + p) * 4));
    float v = asfloat(nrc_state.Load((2 * NRC_PARAMS + p) * 4));
    if (g == 0.0 && m == 0.0 && v == 0.0) {
        return old_half;
    }
    float lr = p < NRC_MLP_PARAMS ? nrc.lr_mlp : nrc.lr_grid;
    m = nrc.beta1 * m + (1.0 - nrc.beta1) * g;
    v = nrc.beta2 * v + (1.0 - nrc.beta2) * g * g;
    float w = asfloat(nrc_state.Load(p * 4)) - lr * (m * nrc.c1) / (sqrt(v * nrc.c2) + nrc.epsilon);
    nrc_state.Store(p * 4, asuint(w));
    nrc_state.Store((NRC_PARAMS + p) * 4, asuint(m));
    nrc_state.Store((2 * NRC_PARAMS + p) * 4, asuint(v));
    return w;
}

[numthreads(NRC_OPTIMIZE_GROUP, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x * 2;
    if (p >= NRC_PARAMS) {
        return;
    }
    vector<float16_t, 2> old = nrc_half.Load<vector<float16_t, 2> >(p * 2);
    float a = nrc_adam(p, (float)old.x);
    float b = nrc_adam(p + 1, (float)old.y);
    nrc_half.Store<vector<float16_t, 2> >(p * 2, vector<float16_t, 2>((float16_t)a, (float16_t)b));
}
