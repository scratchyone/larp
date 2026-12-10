// One ray per thread against t0's top level; 8 dwords per ray into u0:
// kind (0 miss, 1 triangle), instance index, instance id, primitive index,
// geometry index, asuint(t), asuint(barycentrics.x), asuint(barycentrics.y)
// with front face in bit 31 of the kind. Non-opaque candidates are committed
// when their t is below 4.5 (exercises the candidate path).
// (y is offset by 0.0131 so no ray runs along a grid diagonal.)
// Root constants: grid width, ray mask, origin z, flip (0/1).
[[vk::binding(0, 0)]] RaytracingAccelerationStructure scene : register(t0);
[[vk::binding(1, 0)]] RWByteAddressBuffer hits : register(u0);
struct Params { uint width; uint mask; float z; uint flip; };
[[vk::push_constant]] ConstantBuffer<Params> p : register(b0);

[numthreads(32, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint x = id.x % p.width;
    uint y = id.x / p.width;
    RayDesc r;
    r.Origin = float3(-1.2f + 2.4f * (x + 0.5f) / p.width, -1.2f + 2.4f * (y + 0.5f) / p.width + 0.0131f, p.z);
    r.Direction = float3(0.0f, 0.0f, p.flip != 0 ? -1.0f : 1.0f);
    r.TMin = 0.001f;
    r.TMax = 100.0f;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, p.mask, r);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && q.CandidateTriangleRayT() < 4.5f)
            q.CommitNonOpaqueTriangleHit();
    }
    uint o[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        o[0] = 1u | (q.CommittedTriangleFrontFace() ? 0x80000000u : 0u);
        o[1] = q.CommittedInstanceIndex();
        o[2] = q.CommittedInstanceID();
        o[3] = q.CommittedPrimitiveIndex();
        o[4] = q.CommittedGeometryIndex();
        o[5] = asuint(q.CommittedRayT());
        float2 b = q.CommittedTriangleBarycentrics();
        o[6] = asuint(b.x);
        o[7] = asuint(b.y);
    }
    [unroll] for (uint i = 0; i < 8; i++)
        hits.Store(id.x * 32 + i * 4, o[i]);
}
