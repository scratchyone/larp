Texture2D<float4> t0 : register(t0); Texture2D<float4> t1 : register(t1); Texture2D<float4> t2 : register(t2);
TextureCube<float4> env : register(t3); Texture2D<float2> lut : register(t4); SamplerState s : register(s0);
cbuffer C : register(b0) { float3 L; float pad; float3 Lc; float mips; float3 cam; };
float D(float a, float nh) { float a2 = a*a*a*a; float d = nh*nh*(a2-1)+1; return a2/(3.14159*d*d); }
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0, float3 wp : WORLDPOS, float3 n : NORMAL) : SV_Target {
  float4 base = t0.Sample(s, uv); float4 orm = t1.Sample(s, uv); float3 em = t2.Sample(s, uv).rgb;
  float3 N = normalize(n), V = normalize(cam - wp), H = normalize(V + L); float nl = saturate(dot(N, L)), nv = saturate(dot(N, V)) + 1e-4;
  float3 F0 = lerp(0.04, base.rgb, orm.b); float3 F = F0 + (1 - F0) * pow(1 - saturate(dot(H, V)), 5);
  float k = (orm.g + 1) * (orm.g + 1) / 8; float G = nl / (nl * (1-k) + k) * nv / (nv * (1-k) + k);
  float3 spec = D(orm.g, saturate(dot(N, H))) * F * G / (4 * nl * nv + 1e-4);
  float3 kd = (1 - F) * (1 - orm.b); float2 ab = lut.Sample(s, float2(nv, orm.g));
  float3 R = reflect(-V, N); float3 ibl = env.SampleLevel(s, R, orm.g * mips).rgb * (F0 * ab.x + ab.y);
  return float4((kd * base.rgb / 3.14159 + spec) * Lc * nl + ibl * orm.r + em, base.a); }
