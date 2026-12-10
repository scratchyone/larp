// lower.rs med3 (the console's median with its NaN rule) against the native clamp
// decomp/base emits under LARP_HOST_FLOAT bit 2 (min(max(v, lo), hi) for two constant
// operands), for each operand order and several constant pairs.
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0)"

cbuffer C : register(b0) { uint n; };
ByteAddressBuffer v : register(t0);
RWByteAddressBuffer o : register(u0);

bool isnan_(float x) { return (asuint(x) & 0x7FFFFFFFu) > 0x7F800000u; }

float med3(float a, float b, float c)
{
    float lo = min(a, b);
    float hi = max(a, b);
    float t = min(hi, c);
    float median = max(lo, t);
    float least = min(lo, c);
    return (isnan_(a) || isnan_(b) || isnan_(c)) ? least : median;
}

#define PAIR(k, K1, K2, LO, HI) \
    nat[k * 3 + 0] = min(max(x, LO), HI); ref[k * 3 + 0] = med3(x, K1, K2); \
    nat[k * 3 + 1] = min(max(x, LO), HI); ref[k * 3 + 1] = med3(K1, x, K2); \
    nat[k * 3 + 2] = min(max(x, LO), HI); ref[k * 3 + 2] = med3(K1, K2, x);
#define NCTX 21

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= n) return;
    float x = asfloat(v.Load(id.x * 4));
    float nat[NCTX], ref[NCTX];
    PAIR(0, 0.0f, 1.0f, 0.0f, 1.0f)
    PAIR(1, 1.0f, 0.0f, 0.0f, 1.0f)
    PAIR(2, -1.0f, 1.0f, -1.0f, 1.0f)
    PAIR(3, -0.0f, 1.0f, -0.0f, 1.0f)
    PAIR(4, 0.0f, -0.0f, -0.0f, 0.0f)
    PAIR(5, 0.5f, 2.0f, 0.5f, 2.0f)
    PAIR(6, -65504.0f, 65504.0f, -65504.0f, 65504.0f)
    [unroll] for (uint k = 0; k < NCTX; k++)
        o.Store2((id.x * NCTX + k) * 8, uint2(asuint(nat[k]), asuint(ref[k])));
}
