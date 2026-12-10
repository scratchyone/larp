#include "common.hlsli"
[RootSignature(RS)] [numthreads(64,1,1)]
void main(uint id : SV_DispatchThreadID) {
  float v = (float)id * 1e-3f + ka;
  [loop] for (uint i = 0; i < iters; i++) { v = 1.0f / v + kb; }
  outb[id] = v;
}
