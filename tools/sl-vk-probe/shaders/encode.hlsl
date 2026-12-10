// Output-resolution HDR10 composite, shaped like the title's HDR path:
// the interface (UIColorAndAlpha, premultiplied) blends into the linear
// scene, then tone curve, Rec.709 -> Rec.2020, PQ, into an A2B10G10R10 /
// R10G10B10A2 texture. The same encode without the interface is the
// HUD-less colour DLSS-G takes. Also writes the interface texture itself.

struct Params {
    uint4 size;     // x, y = output size; z = frame; w = flags (1: no UI)
    float4 nits;    // x = scene nits per unit, y = peak, z = paper white
};

[[vk::push_constant]] ConstantBuffer<Params> P : register(b0);

[[vk::binding(0)]] RWTexture2D<float4> Scene : register(u0);
[[vk::binding(1)]] RWTexture2D<float4> Ui : register(u1);
[[vk::binding(2)]] RWTexture2D<float4> Hudless : register(u2);
[[vk::binding(3)]] RWTexture2D<float4> Final : register(u3);

float3 pq(precise float3 nits) {
    precise float3 y = saturate(nits / 10000.0);
    precise float3 p = pow(y, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}

float3 encode(precise float3 lin) {
    precise float3 c2020 = float3(
        dot(float3(0.6274040, 0.3292820, 0.0433136), lin),
        dot(float3(0.0690970, 0.9195400, 0.0113612), lin),
        dot(float3(0.0163916, 0.0880132, 0.8955950), lin));
    precise float3 nits = max(c2020, 0.0) * P.nits.x;
    precise float peak = P.nits.y;
    nits = nits * peak / (nits + peak);
    return pq(nits);
}

float4 ui_at(uint2 p) {
    uint w = P.size.x, h = P.size.y;
    float4 c = float4(0, 0, 0, 0);
    // minimap, bottom left
    uint mx = w / 40, my = h - h / 4 - h / 30, ms = h / 4;
    if (p.x >= mx && p.x < mx + ms && p.y >= my && p.y < my + ms) c = float4(0.05, 0.08, 0.05, 0.75);
    // text-like bars, top right
    for (uint i = 0; i < 6; i++) {
        uint y0 = h / 20 + i * (h / 60);
        uint x0 = w - w / 4 + ((i * 37U + P.size.z / 3U) % 41U);
        if (p.y >= y0 && p.y < y0 + h / 120 && p.x >= x0 && p.x < x0 + w / 6 - i * 20) c = float4(0.9, 0.9, 0.85, 1.0);
    }
    // crosshair
    uint cx = w / 2, cy = h / 2;
    if ((p.x + 1 >= cx && p.x <= cx + 1 && p.y + 12 >= cy && p.y <= cy + 12) ||
        (p.y + 1 >= cy && p.y <= cy + 1 && p.x + 12 >= cx && p.x <= cx + 12)) c = float4(1, 1, 1, 0.9);
    c.rgb *= c.a; // premultiplied
    return c;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= P.size.x || id.y >= P.size.y) return;
    precise float3 scene = Scene[id.xy].rgb;
    float4 ui = (P.size.w & 1U) != 0U ? float4(0, 0, 0, 0) : ui_at(id.xy);
    Ui[id.xy] = ui;
    Hudless[id.xy] = float4(encode(scene), 1.0);
    precise float paper = P.nits.z / P.nits.x;
    precise float3 comp = scene * (1.0 - ui.a) + ui.rgb * paper;
    Final[id.xy] = float4(encode(comp), 1.0);
}
