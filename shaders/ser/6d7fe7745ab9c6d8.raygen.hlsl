// 6d7fe7745ab9c6d8 as a DXR ray generation shader, for SM 6.9 Shader Execution Reordering.
//
// SER (dx::MaybeReorderThread, dx::HitObject) exists only in raygeneration shaders (HitObject also in
// closesthit and miss); dxc rejects both in a compute shader. This file runs the replacement's compute
// code (../replace/6d7fe7745ab9c6d8.compute.hlsl, included with LARP_RAYGEN) from a raygen entry that
// crates/larp-gpu/src/ser.rs launches with DispatchRays in place of the compute dispatch, under the
// compute pipeline's root signature as the global root signature.
//
// - A compute group of 32 threads is 32 consecutive rays in x: DispatchRays(32 * x, y, z) for
//   Dispatch(x, y, z). The group's id and the thread's index in it come from DispatchRaysIndex, not from
//   the wave: a raygen wave is not a group, and after a reorder point it holds other groups' rays.
// - The program's wave operations do not need a wave to be a group: the per-bin counter adds at the end
//   (WaveReadLaneFirst waterfall, one InterlockedAdd per distinct bin of the active lanes) and the
//   LARP_RT_COUNTS counters are correct for any set of lanes. The lane index of the walks' group-shared
//   stack (_12675 and its like) is dead. WaveActiveBallot(..).x takes 32 lanes, as NVIDIA's waves are.
// - A reorder point follows each site's query (LARP_REORDER, before the committed hit is read): the
//   HitObject of the committed hit, with a hint of hit or miss (most significant) and the hit instance's
//   contribution (the material records' base), so the code after an exit (facing test, vertex and record
//   reads, the next site's trace for a miss) runs in waves of like rays.
//
// LARP_SER_SITES: bit (site - 1) set for each site that reorders (default all seven; 0 is the raygen
// launch without reordering, the baseline for the reorder's own cost). LARP_SER_HINT 0 reorders by the
// HitObject alone.

#define LARP_RAYGEN 1

#ifndef LARP_SER_SITES
#define LARP_SER_SITES 0x7Fu
#endif
#ifndef LARP_SER_HINT
#define LARP_SER_HINT 1
#endif

static const uint SER_HINT_BITS = 16u;

void ser_reorder(uint site, dx::HitObject h, bool hit, uint contribution)
{
    if (((LARP_SER_SITES >> (site - 1u)) & 1u) == 0u)
    {
        return;
    }
#if LARP_SER_HINT
    dx::MaybeReorderThread(h, (hit ? 0x8000u : 0u) | (contribution & 0x7FFFu), SER_HINT_BITS);
#else
    dx::MaybeReorderThread(h);
#endif
}

#define LARP_REORDER(site, q)                                                                      \
    ser_reorder(site, dx::HitObject::FromRayQuery(q), q.CommittedStatus() == COMMITTED_TRIANGLE_HIT, \
                q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedInstanceContributionToHitGroupIndex() : 0u)

#include "../replace/6d7fe7745ab9c6d8.compute.hlsl"

[shader("raygeneration")]
void main_rg()
{
    uint3 ray = DispatchRaysIndex();
    gl_WorkGroupID = uint3(ray.x >> 5u, ray.y, ray.z);
    gl_LocalInvocationIndex = ray.x & 31u;
    comp_main();
}
