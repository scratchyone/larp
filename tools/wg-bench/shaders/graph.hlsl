// Work graph library (`-T lib_6_8`): the same 32 kernels as cs.hlsl as
// broadcasting nodes, plus the fan-out and join nodes.
//
// Graphs the host builds from this one library (wg-bench/src/main.rs):
//  - "multi": Leaf[0..31] are the entry points; the CPU hands one record
//    per dispatch (grid + per-dispatch arguments) in one DispatchGraph.
//  - "fanout": one CPU record into `root`, which reads the dispatch table
//    (t0) and sends each dispatch to Leaf[variant] from the GPU.
//  - "chain": levels of independent dispatches with a full dependency
//    between levels. Fan<l> fans level l out to CLeaf<l>[v]; every
//    CLeaf group joins on a per-level counter and the last one sends
//    Fan<l+1> its record (or Sink after the last level). The host makes
//    the per-level node copies by renaming (D3D12_SHADER_NODE overrides),
//    a name per level: nodes of one name are one node array to the
//    runtime, and Fan[l] -> CLeaf[..] -> Fan[l+1] would be a cycle.
#include "common.hlsli"

struct LeafRec
{
    uint3 grid : SV_DispatchGrid;
    uint dispatchIndex;
    uint seed;
    uint parent;
    uint level;
};

struct FanRec
{
    uint3 grid : SV_DispatchGrid;
    uint first;
    uint count;
    uint level;
};

struct Desc
{
    uint variant;
    uint groups;
    uint dispatchIndex;
    uint seed;
    uint parent;
    uint level;
    uint pad0;
    uint pad1;
};

struct Level
{
    uint first;
    uint count;
    uint groups;
    uint levels;
};

StructuredBuffer<Desc> Table : register(t0);
StructuredBuffer<Level> Levels : register(t1);
RWByteAddressBuffer Counters : register(u1);
// The chain's leaves pass data from one level to the next through memory:
// across nodes, only globally coherent stores and loads (or atomics) are
// visible (work graphs spec, "Producer - consumer dataflow through UAVs").
globallycoherent RWStructuredBuffer<uint> OutC : register(u2);

groupshared uint gsLast;

#define LEAF(V)                                                               \
    [Shader("node")]                                                          \
    [NodeLaunch("broadcasting")]                                              \
    [NodeMaxDispatchGrid(4, 1, 1)]                                            \
    [NumThreads(GROUP, 1, 1)]                                                 \
    [NodeID("Leaf", V)]                                                       \
    void leaf_##V(DispatchNodeInputRecord<LeafRec> r,                         \
                  uint3 tid : SV_DispatchThreadID)                            \
    {                                                                         \
        LeafRec a = r.Get();                                                  \
        uint prev = a.parent == NO_PARENT ? 0u : Out[a.parent * SLOT + tid.x]; \
        Out[a.dispatchIndex * SLOT + tid.x] = Work(V, a.seed, prev, tid.x);   \
    }

#define CLEAF(V)                                                              \
    [Shader("node")]                                                          \
    [NodeLaunch("broadcasting")]                                              \
    [NodeMaxDispatchGrid(4, 1, 1)]                                            \
    [NumThreads(GROUP, 1, 1)]                                                 \
    [NodeID("CLeaf", V)]                                                      \
    void cleaf_##V(DispatchNodeInputRecord<LeafRec> r,                        \
                   [MaxRecords(1)] [NodeID("Fan")] NodeOutput<FanRec> next,   \
                   uint3 tid : SV_DispatchThreadID,                           \
                   uint gi : SV_GroupIndex)                                   \
    {                                                                         \
        LeafRec a = r.Get();                                                  \
        uint prev = a.parent == NO_PARENT ? 0u : OutC[a.parent * SLOT + tid.x]; \
        OutC[a.dispatchIndex * SLOT + tid.x] = Work(V, a.seed, prev, tid.x);  \
        Barrier(OutC, DEVICE_SCOPE | GROUP_SYNC);                             \
        if (gi == 0) {                                                        \
            uint before;                                                      \
            Counters.InterlockedAdd(a.level * 4, 1, before);                  \
            Level l = Levels[a.level];                                        \
            gsLast = (before + 1 == l.groups && a.level + 1 < l.levels) ? 1u : 0u; \
        }                                                                     \
        Barrier(GROUP_SHARED_MEMORY, GROUP_SCOPE | GROUP_SYNC);               \
        bool last = gsLast != 0;                                              \
        GroupNodeOutputRecords<FanRec> o = next.GetGroupNodeOutputRecords(last ? 1 : 0); \
        if (last && gi == 0) {                                                \
            Level n = Levels[a.level + 1];                                    \
            o.Get().grid = uint3((n.count + GROUP - 1) / GROUP, 1, 1);        \
            o.Get().first = n.first;                                          \
            o.Get().count = n.count;                                          \
            o.Get().level = a.level + 1;                                      \
        }                                                                     \
        o.OutputComplete();                                                   \
    }

#define EACH(M) \
    M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15) \
    M(16) M(17) M(18) M(19) M(20) M(21) M(22) M(23) M(24) M(25) M(26) M(27) M(28) M(29) M(30) M(31)

EACH(LEAF)
EACH(CLEAF)

// One thread per dispatch in Table[first .. first + count): a record to
// Leaf[variant]. Up to 64 groups of 64 threads (4,096 dispatches).
[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(64, 1, 1)]
[NumThreads(GROUP, 1, 1)]
[NodeIsProgramEntry]
void root(DispatchNodeInputRecord<FanRec> r,
          [MaxRecords(GROUP)] [NodeArraySize(32)] [NodeID("Leaf")] NodeOutputArray<LeafRec> leaves,
          uint3 tid : SV_DispatchThreadID)
{
    FanRec f = r.Get();
    bool live = tid.x < f.count;
    Desc d = Table[f.first + min(tid.x, f.count - 1)];
    ThreadNodeOutputRecords<LeafRec> o = leaves[d.variant].GetThreadNodeOutputRecords(live ? 1 : 0);
    if (live) {
        o.Get().grid = uint3(d.groups, 1, 1);
        o.Get().dispatchIndex = d.dispatchIndex;
        o.Get().seed = d.seed;
        o.Get().parent = d.parent;
        o.Get().level = d.level;
    }
    o.OutputComplete();
}

// The chain's fan-out of one level; renamed to Fan<l> per level, its
// output to CLeaf<l>[0].
[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(64, 1, 1)]
[NumThreads(GROUP, 1, 1)]
[NodeID("Fan", 0)]
void fan(DispatchNodeInputRecord<FanRec> r,
         [MaxRecords(GROUP)] [NodeArraySize(32)] [NodeID("CLeaf")] NodeOutputArray<LeafRec> leaves,
         uint3 tid : SV_DispatchThreadID)
{
    FanRec f = r.Get();
    bool live = tid.x < f.count;
    Desc d = Table[f.first + min(tid.x, f.count - 1)];
    ThreadNodeOutputRecords<LeafRec> o = leaves[d.variant].GetThreadNodeOutputRecords(live ? 1 : 0);
    if (live) {
        o.Get().grid = uint3(d.groups, 1, 1);
        o.Get().dispatchIndex = d.dispatchIndex;
        o.Get().seed = d.seed;
        o.Get().parent = d.parent;
        o.Get().level = d.level;
    }
    o.OutputComplete();
}

// Where the last level's join points: takes the record, does nothing.
[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(64, 1, 1)]
[NumThreads(1, 1, 1)]
[NodeID("Sink", 0)]
void sink(DispatchNodeInputRecord<FanRec> r)
{
}
