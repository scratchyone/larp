// Vulkan only: the title layout (V1-abi v3), as a translated program binds it:
// every image type aliases set 0 binding 0 (sampled) or 1 (storage).
// Results go out by pointer, as title memory does.
struct P {
    uint2 out_addr;
    uint slot_f;
    uint slot_u;
    uint slot_uav;
    uint smp;
    uint w;
};
[[vk::push_constant]] P p;
[[vk::binding(0, 0)]] Texture2D<float4> t2d[];
[[vk::binding(0, 0)]] Texture2D<uint4> t2du[];
[[vk::binding(1, 0)]] RWTexture2D<float4> s2d[];
[[vk::binding(2, 0)]] SamplerState smp[];
[[vk::binding(0, 1)]] SamplerState stat[1];
[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID) {
    if (id.x >= p.w || id.y >= p.w) return;
    float4 a = t2d[p.slot_f].Load(int3(id, 0));
    uint4 b = t2du[p.slot_u].Load(int3(id, 0));
    float2 uv = (float2(id) + 0.5) / float(p.w);
    float4 c = t2d[p.slot_f].SampleLevel(smp[p.smp], uv, 0);
    float4 d = t2d[p.slot_f].SampleLevel(stat[0], uv, 0);
    s2d[p.slot_uav][id] = a.wzyx;
    uint64_t at = (uint64_t(p.out_addr.y) << 32 | p.out_addr.x) + (id.y * p.w + id.x) * 64;
    vk::RawBufferStore<uint4>(at, asuint(a));
    vk::RawBufferStore<uint4>(at + 16, b);
    vk::RawBufferStore<uint4>(at + 32, asuint(c));
    vk::RawBufferStore<uint4>(at + 48, asuint(d));
}
