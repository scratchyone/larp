struct L { float3 pos; float r; float3 col; float pad; };
StructuredBuffer<L> lights : register(t0); Texture2D<float4> gb0 : register(t1); Texture2D<float> depth : register(t2);
RWTexture2D<float4> o : register(u0);
cbuffer C : register(b0) { float4x4 invVP; float3 cam; uint nl; float2 inv; };
[numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {
  float d = depth[id.xy]; float4 n4 = gb0[id.xy]; float3 n = normalize(n4.xyz * 2 - 1);
  float4 p = mul(invVP, float4((id.xy + 0.5) * inv * 2 - 1, d, 1)); float3 wp = p.xyz / p.w;
  float3 v = normalize(cam - wp); float3 acc = 0;
  for (uint i = 0; i < nl; i++) { L l = lights[i]; float3 dl = l.pos - wp; float dist = length(dl);
    if (dist < l.r) { float3 ld = dl / dist; float3 h = normalize(ld + v);
      float att = saturate(1 - dist / l.r); att *= att;
      acc += l.col * att * (saturate(dot(n, ld)) + pow(saturate(dot(n, h)), 32 * n4.w)); } }
  o[id.xy] = float4(acc, 1); }
