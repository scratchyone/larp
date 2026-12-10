#define RS "UAV(u0), RootConstants(num32BitConstants=4, b0)"
RWStructuredBuffer<uint> outb : register(u0);
cbuffer K : register(b0) { float ka; float kb; float kc; uint n; };
static const uint ZT[8] = { 0x00000000u, 0x80000000u, 0x7fc00000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0x80000001u, 0x00000001u };
float spread(uint id) { return asfloat((id * 2654435761u) & 0x7fffffffu); }
float spread2(uint id) { return asfloat(((id ^ 0x9e3779b9u) * 40503u) & 0x7fffffffu); }
float tz(uint i) { return asfloat(ZT[i & 7]); }
#define K(body) [RootSignature(RS)] [numthreads(64,1,1)] void main(uint id : SV_DispatchThreadID) { if (id >= n) return; body }
