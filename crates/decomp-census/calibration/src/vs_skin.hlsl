cbuffer C : register(b0) { float4x4 vp; float4x3 bones[64]; };
struct I { float3 p : POSITION; float3 n : NORMAL; float2 uv : TEXCOORD0; uint4 bi : BLENDINDICES; float4 bw : BLENDWEIGHT; };
struct O { float4 pos : SV_Position; float3 n : NORMAL; float2 uv : TEXCOORD0; };
O main(I i) { float4x3 m = bones[i.bi.x] * i.bw.x + bones[i.bi.y] * i.bw.y + bones[i.bi.z] * i.bw.z + bones[i.bi.w] * i.bw.w;
  O o; float3 wp = mul(float4(i.p, 1), m); o.pos = mul(vp, float4(wp, 1)); o.n = normalize(mul(i.n, (float3x3)m)); o.uv = i.uv; return o; }
