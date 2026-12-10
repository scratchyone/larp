#include "common.hlsli"
// For each texel of texs[a.x] (size b.xy): Load and point-Sample with samps[a.y],
// written as raw float bits to bufs[a.z], 8 words a texel.
[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID) {
    if (p.x >= push.b.x || p.y >= push.b.y) return;
    float4 l = texs[push.a.x].Load(int3(p, 0));
    float2 uv = (float2(p) + 0.5) / float2(push.b.xy);
    float4 s = texs[push.a.x].SampleLevel(samps[push.a.y], uv, 0);
    uint o = (p.y * push.b.x + p.x) * 32;
    bufs[push.a.z].Store4(o, asuint(l));
    bufs[push.a.z].Store4(o + 16, asuint(s));
}
