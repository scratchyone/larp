struct B { float3 c; float r; }; StructuredBuffer<B> bounds : register(t0); RWStructuredBuffer<uint> vis : register(u0); RWStructuredBuffer<uint> cnt : register(u1);
cbuffer C : register(b0) { float4 planes[6]; uint n; };
[numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= n) return; B b = bounds[id.x]; bool in_ = true;
  [unroll] for (int i = 0; i < 6; i++) in_ = in_ && dot(planes[i].xyz, b.c) + planes[i].w > -b.r;
  if (in_) { uint at; InterlockedAdd(cnt[0], 1, at); vis[at] = id.x; } }
