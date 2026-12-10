// The host's f16tof32 (legacyF16ToF32) on every half.
#define RS "UAV(u0)"
RWByteAddressBuffer o : register(u0);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    o.Store(id.x * 4, asuint(f16tof32(id.x)));
}
