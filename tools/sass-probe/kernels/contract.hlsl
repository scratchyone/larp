#include "common.hlsli"
[RootSignature(RS)] [numthreads(64,1,1)]
void main(uint id : SV_DispatchThreadID) {
  float v = (float)id * 1e-3f + ka;
  float w = kb;
  [loop] for (uint i = 0; i < iters; i++) { float m = v * ka; v = m + kb; w = w * kc + m; }
  outb[id] = v + w;
}
