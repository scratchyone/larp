#include "common.hlsli"
[RootSignature(RS)] [numthreads(64,1,1)]
void main(uint id : SV_DispatchThreadID) {
  float v = (float)id * 1e-3f + ka;
  [loop] for (uint i = 0; i < iters; i++) { float m = v * kc; v = ((v == 0.0f) || (kc == 0.0f)) ? 0.0f : m; v = v + kb; }
  outb[id] = v;
}
