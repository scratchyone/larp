// FMax/FMin against today's max_min (lower.rs): FMax/FMin, then -0 ordered below +0
// when both operands are zeros. All pairs of a list of special values, in several
// code contexts (register operands, +-0 immediates, 3-operand chains, saturate).
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0)"
#define NCTX 10

cbuffer C : register(b0) { uint n; };
ByteAddressBuffer v : register(t0);
RWByteAddressBuffer o : register(u0);

float fixmax(float a, float b)
{
    uint ia = asuint(a), ib = asuint(b);
    float r = max(a, b);
    return (((ia | ib) & 0x7FFFFFFFu) == 0u) ? asfloat(ia & ib) : r;
}

float fixmin(float a, float b)
{
    uint ia = asuint(a), ib = asuint(b);
    float r = min(a, b);
    return (((ia | ib) & 0x7FFFFFFFu) == 0u) ? asfloat(ia | ib) : r;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint p = id.x;
    if (p >= n * n) return;
    uint i = p / n, j = p % n;
    float a = asfloat(v.Load(i * 4));
    float b = asfloat(v.Load(j * 4));
    float c = asfloat(v.Load(((i + j) % n) * 4));
    float nat[NCTX], ref[NCTX];
    nat[0] = max(a, b);               ref[0] = fixmax(a, b);
    nat[1] = min(a, b);               ref[1] = fixmin(a, b);
    nat[2] = max(a, 0.0f);            ref[2] = fixmax(a, 0.0f);
    nat[3] = max(a, -0.0f);           ref[3] = fixmax(a, -0.0f);
    nat[4] = min(a, 0.0f);            ref[4] = fixmin(a, 0.0f);
    nat[5] = min(a, -0.0f);           ref[5] = fixmin(a, -0.0f);
    nat[6] = max(max(a, b), c);       ref[6] = fixmax(fixmax(a, b), c);
    nat[7] = min(min(a, b), c);       ref[7] = fixmin(fixmin(a, b), c);
    nat[8] = saturate(max(a, b));     ref[8] = saturate(fixmax(a, b));
    nat[9] = min(max(a, b), c);       ref[9] = fixmin(fixmax(a, b), c);
    [unroll] for (uint k = 0; k < NCTX; k++)
        o.Store2((p * NCTX + k) * 8, uint2(asuint(nat[k]), asuint(ref[k])));
}
