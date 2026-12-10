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
#define CMP0 4
uint native16(uint x) { half h = (half)asfloat(x); return (uint)asuint16(h); }
#else
#define CMP0 0
uint native16(uint x) { return f32tof16(asfloat(x)) & 0xFFFFu; }
#endif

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
    uint cnt[4 * NCLASS];
    [unroll] for (uint i = 0; i < 4 * NCLASS; i++) cnt[i] = 0;
    uint first = base + ((g.y * 512u + g.x) * 256u + t) * PER_THREAD;
    for (uint k = 0; k < PER_THREAD; k++) {
        uint x = first + k;
        uint rtz = f16_bits(x, true);
        uint rne = f16_bits(x, false);
        uint cls = f16_class(x, rne);
        uint n = native16(x);
        bool isnan_ = (x & 0x7FFFFFFFu) > 0x7F800000u;
        uint nf = isnan_ ? f16_nan(x) : n;
        uint got[4] = { n, n, nf, nf };
#ifdef HALF
        uint want[4] = { rne, rtz, rne, rtz };
#else
        uint want[4] = { rtz, rne, rtz, rne };
#endif
        [unroll] for (uint c = 0; c < 4; c++) {
            if (got[c] != want[c]) {
                cnt[c * NCLASS + cls]++;
                log_mismatch(CMP0 + c, x, got[c], want[c]);
            }
        }
    }
    [unroll] for (uint j = 0; j < 4 * NCLASS; j++) {
        uint s = WaveActiveSum(cnt[j]);
        if (WaveIsFirstLane() && s != 0) o.InterlockedAdd(((CMP0 * NCLASS) + j) * 4, s);
    }
}
