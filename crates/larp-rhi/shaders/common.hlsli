// The bindless interface every larp-rhi pipeline sees (docs/backend-rhi.md).
struct Push {
    uint4 a;
    uint4 b;
    float4 color;
};
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0, space0);
Texture2D<float4> texs[] : register(t0, space0);
RWTexture2D<float4> imgs[] : register(u0, space1);
RWByteAddressBuffer bufs[] : register(u0, space2);
SamplerState samps[] : register(s0, space3);
