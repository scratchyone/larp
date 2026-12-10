Texture2D<float4> t : register(t0); SamplerState s : register(s0); cbuffer C : register(b0) { float cut; float4 tint; };
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0, float4 col : COLOR) : SV_Target {
  float4 c = t.Sample(s, uv) * col * tint; clip(c.a - cut); return c; }
