#include "common.hlsli"
// imgs[a.x][p] = (x, y, a.y, 255) / 255 for p < b.xy
[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID) {
    if (p.x >= push.b.x || p.y >= push.b.y) return;
    imgs[push.a.x][p] = float4(p.x, p.y, push.a.y, 255) / 255.0;
}
