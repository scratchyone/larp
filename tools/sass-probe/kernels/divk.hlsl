#include "common.hlsli"
[RootSignature(RS)] [numthreads(64,1,1)]
void main(uint id : SV_DispatchThreadID) {
  float v = (float)id * 1e-3f + ka;
  [loop] for (uint i = 0; i < iters; i++) { v = v / 3.0f + kb; v = v / kc; }
  outb[id] = v;
}
