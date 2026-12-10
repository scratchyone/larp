Texture2D<float4> t : register(t0); RWTexture2D<float4> o : register(u0);
[numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {
  min16float4 c = (min16float4)t[id.xy]; min16float l = dot(c.rgb, min16float3(0.2126, 0.7152, 0.0722));
  min16float4 r = c / (1 + l); r.rgb = pow(r.rgb, 1/2.2); o[id.xy] = (float4)r; }
