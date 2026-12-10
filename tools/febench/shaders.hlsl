// febench synthetic shaders. V_PSO selects one of 16 distinct programs.
#ifndef V_PSO
#define V_PSO 0
#endif

struct RC { uint draw; uint pso; uint groups; uint pad; uint4 more[3]; };
ConstantBuffer<RC> rc : register(b0);
struct CBD { uint4 v; };
ConstantBuffer<CBD> cbv : register(b1);
Buffer<uint> mat : register(t0);

struct V { float4 pos : SV_Position; nointerpolation uint col : COLOR0; };

[outputtopology("triangle")]
[numthreads(4, 1, 1)]
void ms(uint gtid : SV_GroupThreadID, uint gid : SV_GroupID, out vertices V v[4], out indices uint3 t[2]) {
    SetMeshOutputCounts(4, 2);
    uint h = (rc.draw * 9781u + gid * 6271u + 17u) * 2654435761u;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    float x = (float)(h & 1023u) / 1024.0 * 2.0 - 1.0;
    float y = (float)((h >> 10) & 1023u) / 1024.0 * 2.0 - 1.0;
    float s = 16.0 / 1920.0;
    float2 o = float2(gtid & 1u, gtid >> 1) * s;
    v[gtid].pos = float4(x + o.x, y + o.y, 0.5, 1.0);
    v[gtid].col = rc.draw ^ (cbv.v.x * 3u) ^ (mat[0] << 8) ^ ((uint)V_PSO << 24) ^ rc.more[2].w;
    if (gtid < 2) t[gtid] = gtid == 0 ? uint3(0, 1, 2) : uint3(1, 3, 2);
}

uint ps(V i) : SV_Target { return i.col + (uint)V_PSO; }

RWByteAddressBuffer outb : register(u0);
[numthreads(64, 1, 1)]
void cs(uint tid : SV_DispatchThreadID) {
    uint slot = (rc.draw * 256u + tid) % (1u << 21);
    uint prev = outb.Load(slot * 4);
    outb.Store(slot * 4, prev * 31u + rc.draw + (uint)V_PSO + rc.more[2].w);
}
