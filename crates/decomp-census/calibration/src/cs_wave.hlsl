StructuredBuffer<uint> keys : register(t0); RWStructuredBuffer<uint> bins : register(u0); RWStructuredBuffer<uint> list : register(u1);
[numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  uint k = keys[id.x] & 15; uint n = 0;
  for (uint b = 0; b < 16; b++) { bool m = k == b; uint c = WaveActiveCountBits(m); uint base = 0;
    if (WaveIsFirstLane() && c > 0) InterlockedAdd(bins[b], c, base);
    base = WaveReadLaneFirst(base); if (m) list[b * 4096 + base + WavePrefixCountBits(m)] = id.x; n += c; }
  if (WaveIsFirstLane()) InterlockedAdd(bins[16], n); }
