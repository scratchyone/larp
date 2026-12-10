StructuredBuffer<float> i0 : register(t0); RWStructuredBuffer<float> o : register(u0);
groupshared float sh[256];
[numthreads(256,1,1)] void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex, uint3 g : SV_GroupID) {
  sh[gi] = i0[id.x]; GroupMemoryBarrierWithGroupSync();
  for (uint s = 128; s > 0; s >>= 1) { if (gi < s) sh[gi] += sh[gi + s]; GroupMemoryBarrierWithGroupSync(); }
  if (gi == 0) o[g.x] = sh[0]; }
