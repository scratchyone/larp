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

mod through {
    use super::*;
    use larp_rhi::{
        ClearValue, Format, Layout, Placement, Rect, TexRegion, TextureBarrier, TextureDesc,
        TextureDim, TextureUsage, TextureView,
    };
    use larp_rhi_tex::through;
    use larp_vkfmt::footprint::Placed;

    fn harness() -> Option<Harness<VkDevice>> {
        match VkDevice::new(&Options {
            resource_slots: 4096,
            sampler_slots: 64,
            ..Default::default()
        }) {
            Ok(d) => Some(Harness::new(d).unwrap()),
            Err(e) => {
                eprintln!("no Vulkan device ({e}): skipped");
                None
            }
        }
    }

    fn tb<'a>(
        t: &'a <VkDevice as Device>::Texture,
        from: Layout,
        to: Layout,
        discard: bool,
    ) -> TextureBarrier<'a, VkDevice> {
        TextureBarrier {
            sync_before: Stage::ALL,
            sync_after: Stage::ALL,
            access_before: if from == Layout::Undefined {
                Access::NONE
            } else {
                Access::COMMON
            },
            access_after: Access::COMMON,
            layout_before: from,
            layout_after: to,
            texture: t,
            range: larp_rhi::SubRange::ALL,
            discard,
        }
    }

    /// `from` filled with random bytes at its footprints, copied into `to`
    /// through a buffer, read back at `to`'s footprints: every part's rows
    /// hold the bytes put in.
    fn alias(h: &Harness<VkDevice>, from_desc: TextureDesc, to_desc: TextureDesc) {
        let plan = through::plan(&from_desc, 0, &to_desc).expect("plan");
        let from = h
            .dev
            .create_texture(&from_desc, Placement::Committed)
            .unwrap();
        let to = h
            .dev
            .create_texture(&to_desc, Placement::Committed)
            .unwrap();
        let mut r = Rng(plan.bytes ^ 0x1234_5678);
        let bytes: Vec<u8> = (0..plan.bytes).map(|_| r.next() as u8).collect();
        let up = h.upload(&bytes).unwrap();
        let mid = h
            .device_buffer(plan.bytes, BufferUsage::COPY_SRC | BufferUsage::COPY_DST)
            .unwrap();
        let rb = h.readback(plan.bytes).unwrap();
        h.run(QueueKind::Graphics, |l| {
            l.barriers(
                &[],
                &[],
                &[
                    tb(&from, Layout::Undefined, Layout::CopyDest, true),
                    tb(&to, Layout::Undefined, Layout::CopyDest, true),
                ],
            );
            for (p, _) in &plan.parts {
                let region = TexRegion {
                    ..TexRegion::whole(&from_desc, p.mip, p.layer)
                };
                l.copy_buffer_to_texture(
                    &up,
                    larp_rhi::BufferLayout {
                        offset: p.offset,
                        row_pitch: p.row_pitch,
                        rows: p.height,
                    },
                    &from,
                    region,
                );
            }
            l.barriers(
                &[],
                &[],
                &[tb(&from, Layout::CopyDest, Layout::CopySource, false)],
            );
            through::record::<VkDevice>(l, &plan, &from, &from_desc, 0, &to, &to_desc, &mid);
            l.barriers(
                &[],
                &[],
                &[tb(&to, Layout::CopyDest, Layout::CopySource, false)],
            );
            for (q, p) in &plan.parts {
                let p = &Placed {
                    mip: p.mip,
                    layer: p.layer,
                    ..*q
                };
                l.copy_texture_to_buffer(
                    &to,
                    TexRegion::whole(&to_desc, p.mip, p.layer),
                    &rb,
                    larp_rhi::BufferLayout {
                        offset: p.offset,
                        row_pitch: p.row_pitch,
                        rows: p.height,
                    },
                );
            }
        })
        .unwrap();
        let got = h.read(&rb, plan.bytes as usize);
        for (a, b) in &plan.parts {
            for z in 0..a.depth as u64 {
                for y in 0..a.rows as u64 {
                    // Read back at the source's footprints too (`through::Plan`).
                    let _ = b;
                    let (oa, ob) = (a.offset + (z * a.rows as u64 + y) * a.row_pitch as u64, 0);
                    let ob = ob + oa;
                    assert_eq!(
                        &got[ob as usize..(ob + a.row_bytes) as usize],
                        &bytes[oa as usize..(oa + a.row_bytes) as usize],
                        "{:?} -> {:?}: mip {} layer {} row {y} slice {z}",
                        from_desc.format,
                        to_desc.format,
                        a.mip,
                        a.layer
                    );
                }
            }
        }
    }

    fn d(
        format: Format,
        dim: TextureDim,
        w: u32,
        h: u32,
        d: u32,
        mips: u32,
        usage: TextureUsage,
    ) -> TextureDesc {
        TextureDesc {
            dim,
            depth_or_layers: d,
            mips,
            ..TextureDesc::d2(format, w, h, usage)
        }
    }

    #[test]
    fn alias_copies_move_every_level_and_layer_as_it_is() {
        let Some(h) = harness() else { return };
        let s = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        // The title's pair: R32_UINT written, read as R9G9B9E5 (when the
        // texture's host copy is not castable).
        alias(
            &h,
            d(Format::Dxgi(42), TextureDim::D2, 37, 19, 3, 4, s),
            d(
                Format::Dxgi(67),
                TextureDim::D2,
                37,
                19,
                3,
                4,
                TextureUsage::SAMPLED,
            ),
        );
        // A volume (its slices are one part), and block compression with odd sizes.
        alias(
            &h,
            d(Format::Dxgi(42), TextureDim::D3, 20, 12, 9, 3, s),
            d(Format::Dxgi(41), TextureDim::D3, 20, 12, 9, 3, s),
        );
        alias(
            &h,
            d(
                Format::Dxgi(71),
                TextureDim::D2,
                37,
                19,
                2,
                3,
                TextureUsage::SAMPLED,
            ),
            d(
                Format::Dxgi(72),
                TextureDim::D2,
                37,
                19,
                2,
                3,
                TextureUsage::SAMPLED,
            ),
        );
        // A part count texture::alias declines.
        assert!(
            through::plan(
                &d(Format::Dxgi(42), TextureDim::D2, 8, 8, 1, 2, s),
                0,
                &d(Format::Dxgi(67), TextureDim::D2, 8, 8, 1, 1, s)
            )
            .is_none()
        );
    }

    /// `host::record_twin_copy`'s stencil route: a D24S8 texture's stencil
    /// plane into its R8 typeless twin, through a buffer.
    #[test]
    fn a_stencil_plane_goes_into_its_twin() {
        let Some(h) = harness() else { return };
        let (w, ht) = (24u32, 10u32);
        let dd = TextureDesc::d2(
            Format::D24UnormS8Uint,
            w,
            ht,
            TextureUsage::DEPTH_STENCIL | TextureUsage::SAMPLED,
        );
        let td = TextureDesc::d2(
            Format::Dxgi(60),
            w,
            ht,
            TextureUsage::STORAGE | TextureUsage::SAMPLED,
        );
        let plan = through::plan(&dd, 1, &td).expect("plan");
        let depth = h.dev.create_texture(&dd, Placement::Committed).unwrap();
        let twin = h.dev.create_texture(&td, Placement::Committed).unwrap();
        let mid = h
            .device_buffer(plan.bytes, BufferUsage::COPY_SRC | BufferUsage::COPY_DST)
            .unwrap();
        let rb = h.readback(256 * ht as u64).unwrap();
        let v = TextureView::target(&depth, 0, 0);
        h.run(QueueKind::Graphics, |l| {
            l.barriers(
                &[],
                &[],
                &[
                    tb(&depth, Layout::Undefined, Layout::DepthWrite, true),
                    tb(&twin, Layout::Undefined, Layout::CopyDest, true),
                ],
            );
            l.clear_texture(
                v,
                Layout::DepthWrite,
                ClearValue::DepthStencil(Some(0.5), Some(7)),
                &[],
            );
            l.clear_texture(
                v,
                Layout::DepthWrite,
                ClearValue::DepthStencil(None, Some(0xe1)),
                &[Rect {
                    x: 4,
                    y: 1,
                    width: 9,
                    height: 5,
                }],
            );
            l.barriers(
                &[],
                &[],
                &[tb(&depth, Layout::DepthWrite, Layout::CopySource, false)],
            );
            through::record::<VkDevice>(l, &plan, &depth, &dd, 1, &twin, &td, &mid);
            l.barriers(
                &[],
                &[],
                &[tb(&twin, Layout::CopyDest, Layout::CopySource, false)],
            );
            l.copy_texture_to_buffer(
                &twin,
                TexRegion::whole(&td, 0, 0),
                &rb,
                larp_rhi::BufferLayout {
                    offset: 0,
                    row_pitch: 256,
                    rows: ht,
                },
            );
        })
        .unwrap();
        let got = h.read(&rb, 256 * ht as usize);
        for y in 0..ht {
            for x in 0..w {
                let want = if (4..13).contains(&x) && (1..6).contains(&y) {
                    0xe1
                } else {
                    7
                };
                assert_eq!(got[(y * 256 + x) as usize], want, "({x}, {y})");
            }
        }
    }
}

/// `tiled_mips`' runs on a reserved texture: mip 0's tiles bound in three
/// runs of the D3D12 shape onto consecutive heap tiles, filled and read
/// back whole.
#[test]
fn tile_runs_bind_a_reserved_mip() {
    use larp_rhi::{
        BufferLayout, Format, HeapDesc, HeapUse, Layout, MemKind, Placement, SubRange, TexRegion,
        TextureBarrier, TextureDesc, TextureUsage,
    };
    use larp_rhi_tex::tiles;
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
    let desc = TextureDesc {
        mips: 3,
        ..TextureDesc::d2(Format::Rgba8Unorm, 600, 300, TextureUsage::SAMPLED)
    };
    let Some(shape) = h.dev.texture_tiles(&desc) else {
        eprintln!("no reserved textures: skipped");
        return;
    };
    let t = tiles::Tiling::new(&desc, shape);
    let [w, hh, d] = t.tiles(0).unwrap();
    let total = w * hh * d;
    let heap = h
        .dev
        .create_heap(&HeapDesc {
            size: u64::from(total) * shape.tile_bytes,
            mem: MemKind::Device,
            usage: HeapUse::Textures,
        })
        .unwrap();
    let tex = h.dev.create_texture(&desc, Placement::Reserved).unwrap();
    // Three runs: from tile 0, a ragged middle, the rest.
    let cuts = [0, (w + 1).min(total), (2 * w + w / 2).min(total), total];
    let mut binds = Vec::new();
    for c in cuts.windows(2) {
        binds.extend(tiles::run(
            &t,
            0,
            0,
            c[0],
            c[1] - c[0],
            Some((&heap, u64::from(c[0]) * shape.tile_bytes)),
        ));
    }
    // The heap's bytes, seen through a buffer placed over them: filled with a
    // sentinel first, so a tile no run binds stays the sentinel (lavapipe
    // lands writes to unbound tiles somewhere, so the texture alone can't
    // tell).
    let heap_bytes = u64::from(total) * shape.tile_bytes;
    let view = h
        .dev
        .create_buffer(
            &larp_rhi::BufferDesc {
                size: heap_bytes,
                usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                mem: MemKind::Device,
            },
            Placement::Placed(&heap, 0),
        )
        .ok();
    if let Some(v) = &view {
        let fill = h.upload(&vec![0x5au8; heap_bytes as usize]).unwrap();
        h.run(QueueKind::Graphics, |l| {
            l.copy_buffer(&fill, 0, v, 0, heap_bytes)
        })
        .unwrap();
    }
    let tl = h.dev.create_timeline(0).unwrap();
    h.dev
        .bind_sparse_texture(QueueKind::Graphics, &tex, &binds, &[], &[], &[(&tl, 1)])
        .unwrap();
    assert!(h.dev.wait_timeline(&tl, 1, 10_000).unwrap());
    let pitch = (600 * 4u32).div_ceil(256) * 256;
    let mut r = Rng(77);
    let data: Vec<u8> = (0..pitch * 300).map(|_| r.next() as u8).collect();
    let up = h.upload(&data).unwrap();
    let rb = h.readback(u64::from(pitch * 300)).unwrap();
    let tb = |from, to| TextureBarrier {
        sync_before: Stage::ALL,
        sync_after: Stage::ALL,
        access_before: Access::COMMON,
        access_after: Access::COMMON,
        layout_before: from,
        layout_after: to,
        texture: &tex,
        range: SubRange {
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
        },
        discard: from == Layout::Undefined,
    };
    let lay = BufferLayout {
        offset: 0,
        row_pitch: pitch,
        rows: 300,
    };
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tb(Layout::Undefined, Layout::CopyDest)]);
        l.copy_buffer_to_texture(&up, lay, &tex, TexRegion::whole(&desc, 0, 0));
        l.barriers(&[], &[], &[tb(Layout::CopyDest, Layout::CopySource)]);
        l.copy_texture_to_buffer(&tex, TexRegion::whole(&desc, 0, 0), &rb, lay);
    })
    .unwrap();
    let got = h.read(&rb, (pitch * 300) as usize);
    for y in 0..300usize {
        let o = y * pitch as usize;
        assert!(
            got[o..o + 2400] == data[o..o + 2400],
            "row {y} differs ({} binds, tiles {w}x{hh})",
            binds.len()
        );
    }
    if let Some(v) = &view {
        let hb = h.readback(heap_bytes).unwrap();
        h.run(QueueKind::Graphics, |l| {
            l.copy_buffer(v, 0, &hb, 0, heap_bytes)
        })
        .unwrap();
        let mem = h.read(&hb, heap_bytes as usize);
        for (i, tile) in mem.chunks(shape.tile_bytes as usize).enumerate() {
            assert!(
                tile.iter().any(|&b| b != 0x5a),
                "heap tile {i} never written: no run bound it"
            );
        }
    } else {
        eprintln!("no buffer over a texture heap: heap check skipped");
    }
    eprintln!(
        "{} binds over {total} tiles of {:?}",
        binds.len(),
        shape.tile
    );
}
