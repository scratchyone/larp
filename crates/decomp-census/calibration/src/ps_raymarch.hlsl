Texture3D<float> vol : register(t0); SamplerState s : register(s0); cbuffer C : register(b0) { float3 cam; float stepLen; float3 lightDir; float dens; };
float4 main(float4 pos : SV_Position, float3 wp : WORLDPOS) : SV_Target {
  float3 d = normalize(wp - cam); float3 p = wp; float T = 1; float3 c = 0;
  for (int i = 0; i < 64; i++) { float v = vol.SampleLevel(s, p * 0.01, 0) * dens; if (v > 0.001) {
      float l = vol.SampleLevel(s, (p + lightDir * 4) * 0.01, 1); c += T * v * exp(-l * dens) * stepLen; T *= exp(-v * stepLen); if (T < 0.01) break; }
    p += d * stepLen; }
  return float4(c, 1 - T); }
