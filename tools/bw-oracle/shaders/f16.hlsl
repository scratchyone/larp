// Exhaustive f32 -> f16 check: every f32 bit pattern through the host's native
// conversion, against the console narrowing today's translator emits (f16_bits).
// Built twice: cs_6_0 with the legacy f32tof16 (comparisons 0-3), and cs_6_2
// -enable-16bit-types -DHALF with a native (half) cast (comparisons 4-7).
#include "f16ref.hlsli"

#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0)"
#define PER_THREAD 64
#define NCLASS 8
#define NLOG 16
#define LOG_BASE 1024

cbuffer C : register(b0) { uint base; };
RWByteAddressBuffer o : register(u0);

#ifdef HALF
#define CMP0 5
#define NC 4
uint native16(uint x) { half h = (half)asfloat(x); return (uint)asuint16(h); }
#else
#define CMP0 0
#define NC 5
uint native16(uint x) { return f32tof16(asfloat(x)) & 0xFFFFu; }
#endif

// Toward zero from the host's f32tof16 (if that rounds toward zero): NaN, infinity
// and overflow (|x| >= 65536 gives the largest half) fixed up.
uint rtz_full(uint x, uint n)
{
    uint a = x & 0x7FFFFFFFu, sg = (x >> 16) & 0x8000u;
    if (a > 0x7F800000u) return f16_nan(x);
    if (a == 0x7F800000u) return 0x7C00u | sg;
    if (a >= 0x47800000u) return 0x7BFFu | sg;
    return n;
}

// lower.rs f16_bits_nearest under F16_HW_NEAREST: (|x| + c) - c rounds to the
// half grid in f32, then the host's f32tof16 of the now exact half.
uint hw_nearest(uint x)
{
    uint a = x & 0x7FFFFFFFu, sg = (x >> 16) & 0x8000u;
    if (a > 0x7F800000u) return f16_nan(x);
    if (a >= 0x477FF000u) return 0x7C00u | sg;
    uint e = max((int)(a & 0x7F800000u), (int)0x38800000u) + (13u << 23);
    float magic = asfloat(e);
    precise float up = asfloat(a) + magic;
    precise float r = up - magic;
    return (f32tof16(r) & 0x7FFFu) | sg;
}

// To nearest even from a toward-zero result n: the two neighbours are exact as
// f32, and so are the distances to them.
uint rne_from_rtz(uint x, uint n)
{
    uint a = x & 0x7FFFFFFFu, sg = (x >> 16) & 0x8000u;
    if (a > 0x7F800000u) return f16_nan(x);
    if (a >= 0x477FF000u) return 0x7C00u | sg;
    uint h = n & 0x7FFFu;
    float ax = asfloat(a);
    float lo = f16tof32(h);
    float hi = f16tof32(h + 1u);
    precise float d1 = ax - lo;
    precise float d2 = hi - ax;
    bool up = (d1 > d2) || (d1 == d2 && (h & 1u) != 0u);
    return (h + (up ? 1u : 0u)) | sg;
}

void log_mismatch(uint cmp, uint x, uint got, uint want)
{
    uint at = LOG_BASE + cmp * (4 + NLOG * 12);
    if (o.Load(at) >= NLOG) return;
    uint n;
    o.InterlockedAdd(at, 1u, n);
    if (n < NLOG) o.Store3(at + 4 + n * 12, uint3(x, got, want));
}

[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupIndex)
{
    uint cnt[NC * NCLASS];
    [unroll] for (uint i = 0; i < NC * NCLASS; i++) cnt[i] = 0;
    uint first = base + ((g.y * 512u + g.x) * 256u + t) * PER_THREAD;
    for (uint k = 0; k < PER_THREAD; k++) {
        uint x = first + k;
        uint rtz = f16_bits(x, true);
        uint rne = f16_bits(x, false);
        uint cls = f16_class(x, rne);
        uint n = native16(x);
        bool isnan_ = (x & 0x7FFFFFFFu) > 0x7F800000u;
        uint nf = isnan_ ? f16_nan(x) : n;
#ifdef HALF
        uint got[NC] = { n, n, nf, nf };
#else
        uint got[NC] = { n, n, rtz_full(x, n), rne_from_rtz(x, n), hw_nearest(x) };
#endif
#ifdef HALF
        uint want[NC] = { rne, rtz, rne, rtz };
#else
        uint want[NC] = { rtz, rne, rtz, rne, rne };
#endif
        [unroll] for (uint c = 0; c < NC; c++) {
            if (got[c] != want[c]) {
                cnt[c * NCLASS + cls]++;
                log_mismatch(CMP0 + c, x, got[c], want[c]);
            }
        }
    }
    [unroll] for (uint j = 0; j < NC * NCLASS; j++) {
        uint s = WaveActiveSum(cnt[j]);
        if (WaveIsFirstLane() && s != 0) o.InterlockedAdd(((CMP0 * NCLASS) + j) * 4, s);
    }
}
