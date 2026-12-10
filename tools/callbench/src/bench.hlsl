cbuffer D : register(b0) { uint4 d0; uint4 d1; };
cbuffer M : register(b1) { float4 m[4]; };
cbuffer P : register(b2) { float4 pc; };
Texture2D<float4> T : register(t0);
struct O { float4 pos : SV_Position; float4 c : C; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 xy = float2(id & 1, id >> 1) * 1e-4 + float2(d0.x & 1, d1.y & 1) * 1e-5;
    o.pos = float4(xy, 0.5, 1);
    o.c = m[d1.x & 3] * VARIANT;
    return o;
}
float4 ps(O i) : SV_Target { return i.c + pc * VARIANT + T.Load(int3(0, 0, 0)); }
RWByteAddressBuffer U : register(u0);
cbuffer C : register(b0) { uint4 c[3]; };
[numthreads(64, 1, 1)]
void cs(uint3 t : SV_DispatchThreadID) {
    if (c[0].x == 0xdeadbeef) U.Store(t.x * 4, c[1].y + VARIANT);
}
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void ms(out vertices O v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; i++) {
        v[i].pos = float4(float2(i & 1, i >> 1) * 1e-4 + float2(d0.x & 1, d1.y & 1) * 1e-5, 0.5, 1);
        v[i].c = m[d1.x & 3] * VARIANT;
    }
    t[0] = uint3(0, 1, 2);
}
