Texture2D<float> sm : register(t0); SamplerComparisonState cs : register(s0); Texture2D<float4> t : register(t1); SamplerState s : register(s1);
cbuffer C : register(b0) { float4x4 lvp[4]; float4 splits; float2 texel; };
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0, float3 wp : WORLDPOS, float vz : DEPTH) : SV_Target {
  uint c = (uint)dot(vz > splits, 1); float4 lp = mul(lvp[min(c, 3)], float4(wp, 1)); lp.xyz /= lp.w;
  float2 suv = lp.xy * float2(0.5, -0.5) + 0.5; float sh = 0;
  [unroll] for (int y = -1; y <= 1; y++) [unroll] for (int x = -1; x <= 1; x++) sh += sm.SampleCmpLevelZero(cs, suv + float2(x, y) * texel, lp.z);
  return t.Sample(s, uv) * (sh / 9); }
