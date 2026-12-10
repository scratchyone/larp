Texture2D<float4> albedo : register(t0); Texture2D<float4> nrm : register(t1); SamplerState s : register(s0);
cbuffer C : register(b0) { float3 ldir; float amb; float3 lcol; float spec; };
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0, float3 n : NORMAL, float3 tg : TANGENT, float3 v : VIEW) : SV_Target {
  float4 a = albedo.Sample(s, uv); float3 tn = nrm.Sample(s, uv).xyz * 2 - 1; float3 b = cross(n, tg);
  float3 N = normalize(tn.x * tg + tn.y * b + tn.z * n); float3 H = normalize(ldir + normalize(v));
  float3 c = a.rgb * (amb + lcol * saturate(dot(N, ldir))) + lcol * pow(saturate(dot(N, H)), spec);
  return float4(c, a.a); }
