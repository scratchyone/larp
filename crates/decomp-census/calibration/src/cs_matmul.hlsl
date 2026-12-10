StructuredBuffer<float4> a : register(t0); StructuredBuffer<float4> b : register(t1); RWStructuredBuffer<float4> c : register(u0);
groupshared float4 ta[64]; groupshared float4 tb[64];
[numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
  float4 acc = 0;
  for (uint k = 0; k < 16; k++) { ta[gi] = a[k * 64 + gi]; tb[gi] = b[k * 64 + gi]; GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint j = 0; j < 8; j++) acc += ta[(gi + j) & 63] * tb[(gi * 3 + j) & 63].wzyx;
    GroupMemoryBarrierWithGroupSync(); }
  c[id.x] = acc; }
