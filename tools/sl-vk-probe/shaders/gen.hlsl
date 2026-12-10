// Synthetic larp-shaped DLSS inputs at render resolution: a ray-cast scene
// (ground, spheres, emitter, sky) seen through a moving camera, jittered.
// Writes HDR colour, reverse-Z depth, pixel motion vectors and the Ray
// Reconstruction guides. Every float op is `precise` so DXIL and SPIR-V give
// the same bits; the probe hashes the inputs of both APIs to check that.
// Rows at and below `render_h` (the 16-px grid padding, 1080..1088) get
// stale-looking garbage, as the title leaves them.

struct Params {
    float4x4 inv_view_proj;   // jittered clip -> world (row-major, mul(M, v))
    float4x4 view_proj;       // world -> unjittered clip
    float4x4 prev_view_proj;  // previous frame, unjittered
    float4 cam_pos;           // xyz, w = time
    float4 jitter;            // xy = jitter in pixels, zw = render size
    uint4 frame;              // x = frame index, y = texture height, z = render height
};

[[vk::push_constant]] ConstantBuffer<Params> P : register(b0);

[[vk::binding(0)]] RWTexture2D<float4> Color : register(u0);
[[vk::binding(1)]] RWTexture2D<float> Depth : register(u1);
[[vk::binding(2)]] RWTexture2D<float2> Mv : register(u2);
[[vk::binding(3)]] RWTexture2D<float4> Albedo : register(u3);
[[vk::binding(4)]] RWTexture2D<float4> Specular : register(u4);
[[vk::binding(5)]] RWTexture2D<float4> Normals : register(u5);
[[vk::binding(6)]] RWTexture2D<float> HitDist : register(u6);

uint hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

struct Hit { precise float t; precise float3 n; uint id; };

void sphere(precise float3 ro, precise float3 rd, precise float3 c, precise float r, uint id, inout Hit h) {
    precise float3 oc = ro - c;
    precise float b = dot(oc, rd);
    precise float cc = dot(oc, oc) - r * r;
    precise float disc = b * b - cc;
    if (disc > 0.0) {
        precise float t = -b - sqrt(disc);
        if (t > 0.01 && t < h.t) { h.t = t; h.n = (ro + rd * t - c) / r; h.id = id; }
    }
}

Hit trace(precise float3 ro, precise float3 rd) {
    Hit h; h.t = 1.0e30; h.n = float3(0, 1, 0); h.id = 0;
    if (rd.y < -1.0e-4) {
        precise float t = -ro.y / rd.y;
        if (t > 0.01) { h.t = t; h.n = float3(0, 1, 0); h.id = 1; }
    }
    [unroll] for (uint i = 0; i < 6; i++) {
        precise float fi = (float)i;
        precise float3 c = float3(fi * 7.0 - 17.5, 1.0 + 0.5 * fi, 18.0 + 3.0 * fi);
        sphere(ro, rd, c, 1.0 + 0.4 * fi, 2 + i, h);
    }
    sphere(ro, rd, float3(4.0, 6.0, 40.0), 2.5, 8, h);
    return h;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint w = (uint)P.jitter.z;
    uint th = P.frame.y;
    uint rh = P.frame.z;
    if (id.x >= w || id.y >= th) return;
    if (id.y >= rh) {
        // Grid padding: stale garbage the title never writes this frame.
        uint g = hash(id.x * 977U + id.y * 131U + (P.frame.x / 7U) * 7919U);
        precise float v = (float)(g & 0xffffU) * (64.0 / 65535.0);
        Color[id.xy] = float4(v, 0.0, v, 1.0);
        Depth[id.xy] = (float)(g >> 16) * (1.0 / 65535.0);
        Mv[id.xy] = float2(v * 8.0, -v * 8.0);
        Albedo[id.xy] = float4(1, 0, 1, 1);
        Specular[id.xy] = float4(0, 1, 0, 1);
        Normals[id.xy] = float4(0, 0, 1, 0.5);
        HitDist[id.xy] = v;
        return;
    }
    precise float2 px = float2((float)id.x, (float)id.y) + 0.5 + P.jitter.xy;
    precise float2 ndc = float2(px.x / P.jitter.z * 2.0 - 1.0, 1.0 - px.y / (float)rh * 2.0);
    precise float4 near4 = mul(P.inv_view_proj, float4(ndc, 1.0, 1.0));
    precise float4 far4 = mul(P.inv_view_proj, float4(ndc, 0.5, 1.0));
    precise float3 nearp = near4.xyz / near4.w;
    precise float3 farp = far4.xyz / far4.w;
    precise float3 ro = P.cam_pos.xyz;
    precise float3 rd = normalize(farp - nearp);
    Hit h = trace(ro, rd);

    precise float3 sun = normalize(float3(0.4, 0.8, 0.3));
    precise float3 col;
    precise float3 alb = float3(0, 0, 0);
    precise float3 spec = float3(0.04, 0.04, 0.04);
    precise float rough = 1.0;
    precise float hitd = 0.0;
    precise float depth = 0.0;
    precise float2 mv = float2(0, 0);
    if (h.id == 0) {
        precise float s = saturate(rd.y * 0.5 + 0.5);
        col = lerp(float3(2.0, 2.2, 2.6), float3(0.5, 0.9, 2.4), s) + (dot(rd, sun) > 0.9995 ? float3(400, 380, 330) : float3(0, 0, 0));
        precise float4 pc = mul(P.prev_view_proj, float4(ro + rd * 1.0e4, 1.0));
        precise float4 cc = mul(P.view_proj, float4(ro + rd * 1.0e4, 1.0));
        precise float2 prev = float2((pc.x / pc.w * 0.5 + 0.5) * P.jitter.z, (0.5 - pc.y / pc.w * 0.5) * (float)rh);
        precise float2 cur = float2((cc.x / cc.w * 0.5 + 0.5) * P.jitter.z, (0.5 - cc.y / cc.w * 0.5) * (float)rh);
        mv = prev - cur;
    } else {
        precise float3 p = ro + rd * h.t;
        precise float3 n = h.n;
        if (h.id == 1) {
            uint cx = (uint)(int)floor(p.x * 0.5 + 1000.0);
            uint cz = (uint)(int)floor(p.z * 0.5 + 1000.0);
            bool chk = ((cx ^ cz) & 1U) != 0U;
            alb = chk ? float3(0.7, 0.7, 0.68) : float3(0.12, 0.13, 0.15);
            rough = chk ? 0.8 : 0.25;
        } else if (h.id == 8) {
            alb = float3(0.0, 0.0, 0.0);
        } else {
            precise float fi = (float)(h.id - 2);
            alb = float3(0.9 - fi * 0.12, 0.3 + fi * 0.1, 0.2 + fi * 0.13);
            rough = 0.05 + fi * 0.17;
            spec = lerp(float3(0.04, 0.04, 0.04), alb, fi / 6.0);
        }
        Hit sh = trace(p + n * 0.02, sun);
        precise float vis = sh.id == 0 ? 1.0 : 0.0;
        precise float ndl = saturate(dot(n, sun));
        precise float3 hv = normalize(sun - rd);
        precise float ndh = saturate(dot(n, hv));
        precise float sp = 1.0 / (rough * rough + 0.02);
        col = alb * (ndl * vis * 3.0 + 0.35) + spec * (ndh * ndh * ndh * ndh * sp * vis * 2.0);
        if (h.id == 8) col = float3(60.0, 45.0, 20.0);
        precise float3 rr = reflect(rd, n);
        Hit rh2 = trace(p + n * 0.02, rr);
        hitd = rh2.id == 0 ? 1000.0 : rh2.t;
        precise float4 cc = mul(P.view_proj, float4(p, 1.0));
        precise float4 pc = mul(P.prev_view_proj, float4(p, 1.0));
        depth = cc.z / cc.w;
        precise float2 prev = float2((pc.x / pc.w * 0.5 + 0.5) * P.jitter.z, (0.5 - pc.y / pc.w * 0.5) * (float)rh);
        precise float2 cur = float2((cc.x / cc.w * 0.5 + 0.5) * P.jitter.z, (0.5 - cc.y / cc.w * 0.5) * (float)rh);
        mv = prev - cur;
    }
    Color[id.xy] = float4(col, 1.0);
    Depth[id.xy] = depth;
    Mv[id.xy] = mv;
    Albedo[id.xy] = float4(alb, 1.0);
    Specular[id.xy] = float4(spec, 1.0);
    Normals[id.xy] = float4(h.n, rough);
    HitDist[id.xy] = hitd;
}
