// Internal RDNA2 (GFX10.3) GPU compute texture detiling shader (LARP_GPU_DETILE=1).
//
// Decodes AMD GFX10/RDNA2 micro/macro tile swizzling (256B/4KB/64KB S & D,
// thin 1D/2D/Array/Cube/3D and thick 3D, including mip tails) for 1B, 2B, 4B,
// 8B, and 16B elements directly into D3D12 linear CopyTextureRegion footprints.
//
// Uses StructuredBuffer<uint> / RWStructuredBuffer<uint> (identical root SRV/UAV
// binding to raw byte-address buffers in D3D12) for compatibility with both
// Microsoft d3dcompiler_47.dll / DXC and vkd3d-shader.

StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);

cbuffer Params : register(b0) {
    uint src_base;
    uint src_slice_size;
    uint dst_base;
    uint dst_row_pitch;
    uint dst_depth_pitch;
    uint width;
    uint height;
    uint depth;
    uint pitch_blocks;
    uint tail_xy;
    uint pack_dims;
    uint pack_mode;
    uint x_bits;
    uint y_bits;
    uint z_bits;
    uint linear_words_x;
};

uint spread8(uint coord, uint bit_map) {
    uint acc = 0u;
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        uint dst_bit = (bit_map >> (i * 4u)) & 0xFu;
        acc |= ((coord >> i) & 1u) << dst_bit;
    }
    return acc;
}

uint tiled_offset(uint x, uint y, uint z) {
    uint bw_log2 = (pack_dims >> 8u) & 0xFFu;
    uint bh_log2 = (pack_dims >> 16u) & 0xFFu;
    uint bd_log2 = (pack_dims >> 24u) & 0xFFu;
    uint block_log2 = pack_mode & 0xFFu;
    uint thick = (pack_mode >> 8u) & 1u;

    uint tail_x = tail_xy & 0xFFFFu;
    uint tail_y = tail_xy >> 16u;

    uint slab = thick != 0u ? (z >> bd_log2) : z;
    uint inner_z = thick != 0u ? (z & ((1u << bd_log2) - 1u)) : 0u;

    uint tx = x + tail_x;
    uint ty = y + tail_y;

    uint bx = tx >> bw_log2;
    uint by = ty >> bh_log2;
    uint ix = tx & ((1u << bw_log2) - 1u);
    uint iy = ty & ((1u << bh_log2) - 1u);

    uint macro_blocks = by * pitch_blocks + bx;
    uint intra = spread8(ix, x_bits) | spread8(iy, y_bits) | spread8(inner_z, z_bits);
    return src_base + slab * src_slice_size + (macro_blocks << block_log2) + intra;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint gx = id.x;
    uint y = id.y;
    uint z = id.z;
    if (gx >= linear_words_x || y >= height || z >= depth) {
        return;
    }

    uint elem_bytes = pack_dims & 0xFFu;
    uint row_word = (dst_base + z * dst_depth_pitch + y * dst_row_pitch) >> 2u;

    if (elem_bytes == 16u) {
        uint sw = tiled_offset(gx, y, z) >> 2u;
        uint dw = row_word + gx * 4u;
        dst[dw + 0u] = src[sw + 0u];
        dst[dw + 1u] = src[sw + 1u];
        dst[dw + 2u] = src[sw + 2u];
        dst[dw + 3u] = src[sw + 3u];
    } else if (elem_bytes == 8u) {
        uint sw = tiled_offset(gx, y, z) >> 2u;
        uint dw = row_word + gx * 2u;
        dst[dw + 0u] = src[sw + 0u];
        dst[dw + 1u] = src[sw + 1u];
    } else if (elem_bytes == 4u) {
        uint sw = tiled_offset(gx, y, z) >> 2u;
        dst[row_word + gx] = src[sw];
    } else if (elem_bytes == 2u) {
        uint x0 = gx * 2u;
        uint s0 = tiled_offset(x0, y, z);
        uint w0 = (src[s0 >> 2u] >> ((s0 & 3u) * 8u)) & 0xFFFFu;
        uint w1 = 0u;
        if (x0 + 1u < width) {
            uint s1 = tiled_offset(x0 + 1u, y, z);
            w1 = (src[s1 >> 2u] >> ((s1 & 3u) * 8u)) & 0xFFFFu;
        }
        dst[row_word + gx] = w0 | (w1 << 16u);
    } else {
        uint x0 = gx * 4u;
        uint packed = 0u;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint xk = x0 + k;
            if (xk < width) {
                uint sk = tiled_offset(xk, y, z);
                uint b = (src[sk >> 2u] >> ((sk & 3u) * 8u)) & 0xFFu;
                packed |= b << (k * 8u);
            }
        }
        dst[row_word + gx] = packed;
    }
}
