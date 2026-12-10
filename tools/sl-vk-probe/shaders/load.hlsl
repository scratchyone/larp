// Stand-in for the title's own frame work: a fixed amount of ALU per
// thread, so the probe can hold the GPU busy for a set time per frame (the
// title's ~25-30 ms at 30 fps) and see what DLSS-G's queue mode does to it.

struct Params { uint4 n; };   // x = iterations, y = threads

[[vk::push_constant]] ConstantBuffer<Params> P : register(b0);
[[vk::binding(0)]] RWStructuredBuffer<float> Out : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= P.n.y) return;
    float a = (float)id.x * 1.0e-6, b = 1.0001, c = 0.9999;
    for (uint i = 0; i < P.n.x; i++) {
        a = a * b + c;
        b = b * c + a * 1.0e-9;
        c = c * a - b * 1.0e-9;
    }
    Out[id.x] = a + b + c;
}
