Texture2D<float4> t : register(t0); RWTexture2D<float4> o : register(u0); SamplerState s : register(s0);
cbuffer C : register(b0) { float2 texel; float w[9]; };
[numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {
  float2 uv = (id.xy + 0.5) * texel; float4 acc = 0;
  [unroll] for (int i = -4; i <= 4; i++) acc += t.SampleLevel(s, uv + float2(i * texel.x, 0), 0) * w[i + 4];
  o[id.xy] = acc; }
