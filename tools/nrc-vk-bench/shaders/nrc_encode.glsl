// Input encoding of one subgroup's 16 rows into a shared fp16 tile.
// Requires: shared float16_t array ENC_DST, readonly buffers q[] (Query) and grid_h[] (f16vec2).

// Writes row r (0..15) of the tile at dst_off, stride dst_stride.
// Item k of a row: 0..7 = hash-grid level k, 8 = SH4(dir), 9 = SH4(normal).
void encode_item(uint row, bool valid, uint k, uint dst) {
    if (!valid) {
        if (k < 8u) {
            ENC_DST[dst + 2u * k] = float16_t(0.0);
            ENC_DST[dst + 2u * k + 1u] = float16_t(0.0);
        } else {
            uint o = k == 8u ? 16u : 32u;
            [[unroll]] for (uint i = 0u; i < 16u; ++i) ENC_DST[dst + o + i] = float16_t(0.0);
        }
        return;
    }
    Query qq = q[row];
    if (k < 8u) {
        vec3 p01 = (qq.pos - pc.aabb_min.xyz) * pc.aabb_inv_ext.xyz;
        uint idx[8];
        float w[8];
        grid_corners(p01, k, idx, w);
        uint lvl = k << pc.grid_log2;
        vec2 f = vec2(0.0);
        [[unroll]] for (uint c = 0u; c < 8u; ++c) f += w[c] * vec2(grid_h[lvl + idx[c]]);
        ENC_DST[dst + 2u * k] = float16_t(f.x);
        ENC_DST[dst + 2u * k + 1u] = float16_t(f.y);
    } else {
        vec3 n, d;
        unpack_nd(qq.nd, n, d);
        float s[16];
        sh4(k == 8u ? d : n, s);
        uint o = k == 8u ? 16u : 32u;
        [[unroll]] for (uint i = 0u; i < 16u; ++i) ENC_DST[dst + o + i] = float16_t(s[i]);
    }
}

void encode_tile(uint row0, uint dst_off, uint dst_stride) {
    for (uint it = gl_SubgroupInvocationID; it < TILE * 10u; it += gl_SubgroupSize) {
        uint r = it / 10u, k = it % 10u;
        uint row = row0 + r;
        encode_item(row, row < pc.n_rows, k, dst_off + r * dst_stride);
    }
}
