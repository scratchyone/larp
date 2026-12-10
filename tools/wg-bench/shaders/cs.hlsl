// Plain compute kernel for the Dispatch() baseline, compiled once per
// VARIANT (0..31) with `-T cs_6_6 -D VARIANT=n`.
#include "common.hlsli"

cbuffer Args : register(b0)
{
    uint DispatchIndex;
    uint Seed;
    uint Parent;
    uint Level;
};

[numthreads(GROUP, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint prev = Parent == NO_PARENT ? 0u : Out[Parent * SLOT + tid.x];
    Out[DispatchIndex * SLOT + tid.x] = Work(VARIANT, Seed, prev, tid.x);
}
