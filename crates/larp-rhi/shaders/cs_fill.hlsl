#include "common.hlsli"
// bufs[a.x][i] = i * a.y + a.z for i < a.w
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    if (i < push.a.w) bufs[push.a.x].Store(i * 4, i * push.a.y + push.a.z);
}
