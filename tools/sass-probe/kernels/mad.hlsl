#include "common.hlsli"
[RootSignature(RS)] [numthreads(64,1,1)]
void main(uint id : SV_DispatchThreadID) {
  float v = (float)id * 1e-3f + ka;
  [loop] for (uint i = 0; i < iters; i++) { v = mad(v, ka, kb); v = mad(v, kc, ka); }
  outb[id] = v;
}
