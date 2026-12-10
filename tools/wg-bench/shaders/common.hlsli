// Shared by the plain compute kernels (cs.hlsl, one per VARIANT) and the
// work graph nodes (graph.hlsl): the same integer work, so the two paths
// write bit-identical results and the host can compare them.

#define GROUP 64
// Output slot per dispatch: up to 4 groups of 64 threads.
#define SLOT 256
#define NO_PARENT 0xffffffffu

RWStructuredBuffer<uint> Out : register(u0);

uint Mix(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// `variant` is a literal at every call site, so each of the 32 kernels
// and nodes compiles to its own code (length and constants differ).
uint Work(uint variant, uint seed, uint prev, uint t)
{
    uint v = prev ^ (seed + t * 0x9e3779b9u) ^ (variant * 0x85ebca6bu);
    [unroll]
    for (uint i = 0; i < 4 + (variant & 7); ++i) {
        v = Mix(v + i * (variant | 1u));
    }
    return v;
}
