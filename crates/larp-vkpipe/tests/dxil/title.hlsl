// Synthetic shaders shaped like larp's title pipelines: user-data root constants, root views,
// descriptor tables, a static sampler and SM 6.6 directly indexed heaps. Not game code.
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT | CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED), " \
  "RootConstants(num32BitConstants=6, b0, space=7), CBV(b1, space=9), SRV(t2, space=9), UAV(u3, space=9), " \
  "DescriptorTable(UAV(u8, space=9, numDescriptors=unbounded)), DescriptorTable(SRV(t30, space=9, numDescriptors=4)), " \
  "StaticSampler(s0, space=2, filter=FILTER_MIN_MAG_MIP_LINEAR)"
cbuffer User : register(b0, space7) { uint4 u0; uint2 u1; };
cbuffer Root : register(b1, space9) { float4 k; };
ByteAddressBuffer rootSrv : register(t2, space9);
RWByteAddressBuffer rootUav : register(u3, space9);
RWStructuredBuffer<uint> tabled[] : register(u8, space9);
Texture2D<float4> tables[4] : register(t30, space9);
SamplerState stat : register(s0, space2);
struct VOut { float4 pos : SV_Position; float4 c : COLOR0; };
[RootSignature(RS)]
VOut vs(float4 p : POSITION, float2 uv : TEXCOORD1)
{
    VOut o; o.pos = p * k.x + rootSrv.Load4(u0.x * 16); o.c = float4(uv, asfloat(u1)); return o;
}
[RootSignature(RS)]
float4 ps(VOut i) : SV_Target0
{
    Texture2D<float4> h = ResourceDescriptorHeap[u0.y];
    SamplerState s = SamplerDescriptorHeap[u0.z];
    return i.c * h.Sample(s, i.c.xy) + tables[u0.w & 3].Sample(stat, i.c.zw);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void cs(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer h = ResourceDescriptorHeap[u0.y];
    uint v = rootSrv.Load(id.x * 4) + tabled[u0.x][id.x];
    rootUav.Store(id.x * 4, v);
    h.Store(id.x * 4, v ^ u1.x);
}
