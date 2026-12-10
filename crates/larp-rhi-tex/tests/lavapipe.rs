//! The detiler on a real Vulkan device (lavapipe here), word for word against
//! a CPU transcription of gpu_detile.hlsl, for every element size, thin and
//! thick blocks, mip-tail offsets and slices. Skipped when no device.

use larp_rhi::conformance::Harness;
use larp_rhi::vk::{Options, VkDevice};
use larp_rhi::{Access, Stage};
use larp_rhi::{BufferUsage, CommandList, Device, GlobalBarrier, QueueKind};
use larp_rhi_tex::{Constants, Detiler, Dispatch};

/// gpu_detile.hlsl's `spread8`.
fn spread8(coord: u32, map: u32) -> u32 {
    (0..8).fold(0, |acc, i| {
        acc | ((coord >> i) & 1) << ((map >> (i * 4)) & 0xf)
    })
}

/// gpu_detile.hlsl's `tiled_offset`, with `c` its constants.
fn tiled_offset(c: &Constants, x: u32, y: u32, z: u32) -> u32 {
    let [
        src_base,
        src_slice_size,
        _,
        _,
        _,
        _,
        _,
        _,
        pitch_blocks,
        tail_xy,
        pack_dims,
        pack_mode,
        x_bits,
        y_bits,
        z_bits,
        _,
    ] = *c;
    let (bw, bh, bd) = (
        (pack_dims >> 8) & 0xff,
        (pack_dims >> 16) & 0xff,
        (pack_dims >> 24) & 0xff,
    );
    let block_log2 = pack_mode & 0xff;
    let thick = (pack_mode >> 8) & 1 != 0;
    let (slab, inner_z) = if thick {
        (z >> bd, z & ((1 << bd) - 1))
    } else {
        (z, 0)
    };
    let (tx, ty) = (x + (tail_xy & 0xffff), y + (tail_xy >> 16));
    let (bx, by) = (tx >> bw, ty >> bh);
    let (ix, iy) = (tx & ((1 << bw) - 1), ty & ((1 << bh) - 1));
    let intra = spread8(ix, x_bits) | spread8(iy, y_bits) | spread8(inner_z, z_bits);
    src_base
        .wrapping_add(slab.wrapping_mul(src_slice_size))
        .wrapping_add((by * pitch_blocks + bx) << block_log2)
        .wrapping_add(intra)
}

/// gpu_detile.hlsl's `main` over the whole dispatch, into `dst` (words).
fn detile_cpu(c: &Constants, src: &[u32], dst: &mut [u32]) {
    let [
        _,
        _,
        dst_base,
        dst_row_pitch,
        dst_depth_pitch,
        width,
        height,
        depth,
        _,
        _,
        pack_dims,
        _,
        _,
        _,
        _,
        linear_words_x,
    ] = *c;
    let elem = pack_dims & 0xff;
    let s = |w: u32| src[w as usize];
    for z in 0..depth {
        for y in 0..height {
            let row = ((dst_base + z * dst_depth_pitch + y * dst_row_pitch) >> 2) as usize;
            for gx in 0..linear_words_x {
                match elem {
                    16 | 8 | 4 => {
                        let n = elem / 4;
                        let sw = tiled_offset(c, gx, y, z) >> 2;
                        for k in 0..n {
                            dst[row + (gx * n + k) as usize] = s(sw + k);
                        }
                    }
                    2 => {
                        let x0 = gx * 2;
                        let s0 = tiled_offset(c, x0, y, z);
                        let w0 = (s(s0 >> 2) >> ((s0 & 3) * 8)) & 0xffff;
                        let w1 = if x0 + 1 < width {
                            let s1 = tiled_offset(c, x0 + 1, y, z);
                            (s(s1 >> 2) >> ((s1 & 3) * 8)) & 0xffff
                        } else {
                            0
                        };
                        dst[row + gx as usize] = w0 | (w1 << 16);
                    }
                    _ => {
                        let mut packed = 0;
                        for k in 0..4 {
                            let xk = gx * 4 + k;
                            if xk < width {
                                let sk = tiled_offset(c, xk, y, z);
                                packed |= ((s(sk >> 2) >> ((sk & 3) * 8)) & 0xff) << (k * 8);
                            }
                        }
                        dst[row + gx as usize] = packed;
                    }
                }
            }
        }
    }
}

/// A small xorshift, so the cases are the same every run.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// A bit map putting coordinate bit i at `bits[i]` (unused bits at 15).
fn map(bits: &[u32]) -> u32 {
    (0..8).fold(0, |m, i| m | bits.get(i).copied().unwrap_or(15) << (i * 4))
}

const SRC_WORDS: usize = 1 << 18;
const DST_WORDS: usize = 1 << 18;

/// One case: an element size, block shape and tile-bit permutation, a size,
/// slices, a tail offset; constants as gpu_detile::plan lays them out.
fn case(r: &mut Rng, elem: u32, thick: bool) -> Dispatch {
    let elem_log2 = elem.trailing_zeros();
    let block_log2 = 8 + 4 * r.below(2); // 256 B or 4 KiB blocks
    let texel_bits = block_log2 - elem_log2;
    let bd = if thick { 2 } else { 0 };
    let bw = (texel_bits - bd).div_ceil(2);
    let bh = texel_bits - bd - bw;
    // Block-internal byte bits for x, y and z coordinate bits: a shuffle of
    // the bits above the element's own.
    let mut slots: Vec<u32> = (elem_log2..block_log2).collect();
    for i in (1..slots.len()).rev() {
        slots.swap(i, r.below(i as u32 + 1) as usize);
    }
    let (xs, rest) = slots.split_at(bw as usize);
    let (ys, zs) = rest.split_at(bh as usize);
    let width = 1 + r.below(40);
    let height = 1 + r.below(24);
    let depth = 1 + r.below(if thick { 6 } else { 3 });
    let tail = if r.below(2) == 0 {
        0
    } else {
        r.below(4) | r.below(4) << 16
    };
    let pitch_blocks = ((width + 4) >> bw) + 1;
    let rows_blocks = ((height + 4) >> bh) + 1;
    let slab_bytes = (pitch_blocks * rows_blocks) << block_log2;
    // gpu_detile::plan_dispatch: words of 1- and 2-byte texels, else texels.
    let linear_words_x = match elem {
        1 => width.div_ceil(4),
        2 => width.div_ceil(2),
        _ => width,
    };
    let row_pitch = (width * elem).div_ceil(256) * 256;
    let c: Constants = [
        r.below(4) * 256,
        slab_bytes,
        r.below(2) * 512,
        row_pitch,
        row_pitch * height,
        width,
        height,
        depth,
        pitch_blocks,
        tail,
        elem | bw << 8 | bh << 16 | bd << 24,
        block_log2 | u32::from(thick) << 8,
        map(xs),
        map(ys),
        map(zs),
        linear_words_x,
    ];
    Dispatch {
        constants: c,
        groups: [linear_words_x.div_ceil(8), height.div_ceil(8), depth],
    }
}

#[test]
fn the_detiler_matches_gpu_detile_hlsl_word_for_word() {
    let dev = match VkDevice::new(&Options {
        resource_slots: 4096,
        sampler_slots: 64,
        ..Default::default()
    }) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no Vulkan device ({e}): skipped");
            return;
        }
    };
    let h = Harness::new(dev).unwrap();
    let det = Detiler::new(&h.dev).unwrap();
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let src: Vec<u32> = (0..SRC_WORDS).map(|_| r.next()).collect();
    let src_bytes: Vec<u8> = src.iter().flat_map(|w| w.to_le_bytes()).collect();
    let up = h.upload(&src_bytes).unwrap();
    let src_buf = h
        .device_buffer(
            src_bytes.len() as u64,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        )
        .unwrap();
    let dst_buf = h
        .device_buffer(
            (DST_WORDS * 4) as u64,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        )
        .unwrap();
    let sentinel: Vec<u8> = (0..DST_WORDS)
        .flat_map(|i| (0xa5a5_0000u32 | i as u32).to_le_bytes())
        .collect();
    let fill = h.upload(&sentinel).unwrap();
    let rb = h.readback((DST_WORDS * 4) as u64).unwrap();
    let flush = GlobalBarrier {
        sync_before: Stage::ALL,
        sync_after: Stage::ALL,
        access_before: Access::UNORDERED_ACCESS | Access::COPY_DEST,
        access_after: Access::UNORDERED_ACCESS
            | Access::SHADER_RESOURCE
            | Access::COPY_SOURCE
            | Access::COPY_DEST,
    };
    h.run(QueueKind::Graphics, |l| {
        l.copy_buffer(&up, 0, &src_buf, 0, src_bytes.len() as u64)
    })
    .unwrap();
    let (sa, da) = (
        h.dev.device_address(&src_buf),
        h.dev.device_address(&dst_buf),
    );
    let mut cases = 0;
    for elem in [1u32, 2, 4, 8, 16] {
        for thick in [false, true] {
            for _ in 0..6 {
                let d = case(&mut r, elem, thick);
                let c = &d.constants;
                // Every read and write inside the buffers.
                let mut want: Vec<u32> = (0..DST_WORDS).map(|i| 0xa5a5_0000 | i as u32).collect();
                let last_src = (0..c[7])
                    .flat_map(|z| (0..c[6]).flat_map(move |y| (0..c[5]).map(move |x| (x, y, z))))
                    .map(|(x, y, z)| tiled_offset(c, x, y, z) + 16)
                    .max()
                    .unwrap();
                assert!(
                    (last_src as usize) < SRC_WORDS * 4,
                    "case reads past the source: {c:?}"
                );
                assert!(
                    ((c[2] + c[7] * c[4]) as usize) < DST_WORDS * 4,
                    "case writes past the destination: {c:?}"
                );
                detile_cpu(c, &src, &mut want);
                h.run(QueueKind::Graphics, |l| {
                    l.copy_buffer(&fill, 0, &dst_buf, 0, (DST_WORDS * 4) as u64);
                    l.barriers(&[flush], &[], &[]);
                    det.record(l, sa, da, &[d]);
                    l.barriers(&[flush], &[], &[]);
                    l.copy_buffer(&dst_buf, 0, &rb, 0, (DST_WORDS * 4) as u64);
                })
                .unwrap();
                let got = h.read(&rb, DST_WORDS * 4);
                let got: Vec<u32> = got
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                if let Some(i) = (0..DST_WORDS).find(|&i| got[i] != want[i]) {
                    panic!(
                        "elem {elem} thick {thick} {c:?}: word {i} = {:#x}, want {:#x}",
                        got[i], want[i]
                    );
                }
                cases += 1;
            }
        }
    }
    eprintln!("{cases} detile cases word-exact");
}

#[test]
fn the_spirv_is_from_the_shipped_hlsl() {
    // The SPIR-V must be rebuilt (shaders/build.sh) when gpu_detile.hlsl changes.
    let src = include_bytes!("../../larp-gpu/src/gpu_detile.hlsl");
    let want = larp_rhi_tex::DETILE_SOURCE_SHA256.trim();
    let got = std::process::Command::new("sha256sum")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(src)?;
            c.wait_with_output()
        });
    let Ok(out) = got else {
        eprintln!("no sha256sum: skipped");
        return;
    };
    assert_eq!(
        String::from_utf8_lossy(&out.stdout)
            .split_whitespace()
            .next(),
        Some(want)
    );
}

/// `larp-gpu` `gpu_detile::plan_dispatch`'s constants for mip `mip` of slice
/// `slice` of `layout`, into rows `row_pitch` bytes apart (the checks it makes
/// that matter here: a supported element size and an addressable mode).
fn plan(
    layout: &larp_formats::texture::Layout,
    mip: u32,
    slice: u32,
    row_pitch: u32,
) -> Option<Dispatch> {
    let g = layout.gpu_subresource(mip, slice)?;
    let elem = g.element_bytes;
    if !matches!(elem, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    let linear_words_x = match elem {
        1 => g.width.div_ceil(4),
        2 => g.width.div_ceil(2),
        _ => g.width,
    };
    let c: Constants = [
        g.base_offset as u32,
        g.slice_size as u32,
        0,
        row_pitch,
        row_pitch * g.height,
        g.width,
        g.height,
        g.depth,
        g.pitch_blocks,
        g.tail_x | (g.tail_y << 16),
        elem | (g.block_w_log2 << 8) | (g.block_h_log2 << 16) | (g.block_d_log2 << 24),
        g.block_log2 | (u32::from(g.thick) << 8),
        g.x_bits,
        g.y_bits,
        g.z_bits,
        linear_words_x,
    ];
    Some(Dispatch {
        constants: c,
        groups: [linear_words_x.div_ceil(8), g.height.div_ceil(8), g.depth],
    })
}

/// Real GFX10 layouts (larp-formats' addrlib transcription): every mip and
/// slice the GPU path takes, detiled on the device, byte for byte against
/// `Layout::detile`, the CPU detiler larp uses when the GPU path declines.
#[test]
fn the_detiler_matches_larp_formats_on_real_layouts() {
    use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let dev = match VkDevice::new(&Options {
        resource_slots: 4096,
        sampler_slots: 64,
        ..Default::default()
    }) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no Vulkan device ({e}): skipped");
            return;
        }
    };
    let h = Harness::new(dev).unwrap();
    let det = Detiler::new(&h.dev).unwrap();
    let flush = GlobalBarrier {
        sync_before: Stage::ALL,
        sync_after: Stage::ALL,
        access_before: Access::UNORDERED_ACCESS | Access::COPY_DEST,
        access_after: Access::UNORDERED_ACCESS
            | Access::SHADER_RESOURCE
            | Access::COPY_SOURCE
            | Access::COPY_DEST,
    };
    let mut r = Rng(0x2545_f491_4f6c_dd1d);
    let shapes = [
        (Dimension::Tex2d, 300, 170, 3, 9),
        (Dimension::Tex2d, 64, 64, 1, 7),
        (Dimension::Tex2d, 1024, 8, 2, 4),
        (Dimension::Tex3d, 40, 36, 20, 4),
        (Dimension::Tex1d, 500, 1, 2, 3),
    ];
    let swizzles = [
        Swizzle::SW_256B_S,
        Swizzle::SW_256B_D,
        Swizzle::SW_4KB_S,
        Swizzle::SW_4KB_D,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_D,
        Swizzle::SW_64KB_S_T,
        Swizzle::SW_64KB_D_T,
    ];
    let (mut done, mut declined) = (0, 0);
    for (dimension, width, height, depth, mips) in shapes {
        for swizzle in swizzles {
            for (element_bytes, block) in [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (8, 4), (16, 4)]
            {
                let desc = Desc {
                    dimension,
                    width,
                    height,
                    depth,
                    mips,
                    element_bytes,
                    block,
                    samples: 1,
                    swizzle,
                };
                let Ok(layout) = Layout::new(&desc) else {
                    continue;
                };
                if layout.size > 64 << 20 {
                    continue;
                }
                let tiled: Vec<u8> = (0..layout.size).map(|_| r.next() as u8).collect();
                let src = h.upload(&tiled).unwrap();
                let slices = if dimension == Dimension::Tex3d {
                    1
                } else {
                    depth
                };
                for mip in 0..layout.mips.len() as u32 {
                    for slice in 0..slices {
                        let w = (width >> mip).max(1).div_ceil(block);
                        let hh = (height >> mip).max(1).div_ceil(block);
                        let d = layout.subresource_depth(mip);
                        let row = (w * element_bytes).div_ceil(256) * 256;
                        let Some(plan) = plan(&layout, mip, slice, row) else {
                            declined += 1;
                            continue;
                        };
                        let bytes = (row * hh * d) as usize;
                        let mut want = vec![0u8; bytes];
                        layout
                            .detile(
                                &tiled,
                                mip,
                                slice,
                                &mut want,
                                row as usize,
                                (row * hh) as usize,
                            )
                            .unwrap();
                        let dst = h
                            .device_buffer(
                                bytes as u64,
                                BufferUsage::STORAGE
                                    | BufferUsage::COPY_SRC
                                    | BufferUsage::COPY_DST,
                            )
                            .unwrap();
                        let rb = h.readback(bytes as u64).unwrap();
                        let zero = h.upload(&vec![0u8; bytes]).unwrap();
                        let (sa, da) = (h.dev.device_address(&src), h.dev.device_address(&dst));
                        h.run(QueueKind::Graphics, |l| {
                            l.copy_buffer(&zero, 0, &dst, 0, bytes as u64);
                            l.barriers(&[flush], &[], &[]);
                            det.record(l, sa, da, &[plan]);
                            l.barriers(&[flush], &[], &[]);
                            l.copy_buffer(&dst, 0, &rb, 0, bytes as u64);
                        })
                        .unwrap();
                        let got = h.read(&rb, bytes);
                        // The rows' texels (padding past them is the copy's own).
                        let row_bytes = (w * element_bytes) as usize;
                        for z in 0..d as usize {
                            for y in 0..hh as usize {
                                let o = (z * hh as usize + y) * row as usize;
                                assert!(
                                    got[o..o + row_bytes] == want[o..o + row_bytes],
                                    "{desc:?} mip {mip} slice {slice} row {y} depth {z} differs"
                                );
                            }
                        }
                        done += 1;
                    }
                }
            }
        }
    }
    eprintln!(
        "{done} real subresources byte-exact against larp-formats' detile; {declined} declined by the GPU plan"
    );
    assert!(done > 100);
}
