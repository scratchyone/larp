#include "common.hlsli"
// Vulkan only: raw pointer stores. Address a.xy, n = a.z: word i = i ^ b.x.
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    if (i < push.a.z) vk::RawBufferStore<uint>((uint64_t(push.a.y) << 32 | push.a.x) + i * 4, i ^ push.b.x);
}
