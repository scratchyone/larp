#include "common.hlsli"
[RootSignature(RS)] [numthreads(64,1,1)]
void main(uint id : SV_DispatchThreadID) {
  float v = (float)id * 1e-3f + ka;
  [loop] for (uint i = 0; i < iters; i++) { v = (((v + 1.5f) + 2.25f) - 3.0f) * 0.5f * 1.999f; }
  outb[id] = v;
}
