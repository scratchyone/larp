// Typed buffer loads: the host's format unit converts each code of a typed view.
#define RS "RootConstants(num32BitConstants=1, b0), DescriptorTable(SRV(t0)), UAV(u0)"

cbuffer C : register(b0) { uint n; };
Buffer<float4> t : register(t0);
RWByteAddressBuffer o : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= n) return;
    o.Store4(id.x * 16, asuint(t[id.x]));
}
