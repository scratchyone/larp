StructuredBuffer<uint2> i0 : register(t0); RWStructuredBuffer<uint> o : register(u0);
[numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  uint2 v = i0[id.x]; uint x = (v.x >> 3) & 0x3ff; uint y = (v.y >> 10) & 0x3ff;
  uint m = 0; for (uint b = 0; b < 10; b++) m |= ((x >> b) & 1) << (2*b) | ((y >> b) & 1) << (2*b+1);
  o[id.x] = m ^ firstbithigh(v.x | 1) ^ countbits(v.y) ^ reversebits(v.x); }
