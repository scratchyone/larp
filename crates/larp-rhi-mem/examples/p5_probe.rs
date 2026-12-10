//! `p5_probe [vulkan|d3d12]`: what the P5 memory lane needs to know about a
//! card, one `key value` line each. No window, no swapchain, a few MB of
//! memory, about a second. Questions it answers (P5-memory.md "Unverified"):
//! the large-BAR type, what an unbound sparse page reads as, reserved
//! texture tile shapes and mip tails, and the memory budget.

use std::sync::Arc;

use anyhow::{Context, Result};
use larp_rhi::{
    BufferDesc, BufferUsage, CommandList, Device, Format, MemKind, Placement, QueueKind,
    SparseBind, TextureDesc, TextureDim, TextureUsage,
};
use larp_rhi_mem::Memory;

fn probe<D: Device>(dev: D) -> Result<()> {
    let dev = Arc::new(dev);
    let c = dev.caps().clone();
    println!(
        "backend {} adapter {} driver {}",
        dev.backend(),
        c.adapter,
        c.driver
    );
    println!("gpu_upload {} bytes {}", c.gpu_upload, c.gpu_upload_bytes);
    println!(
        "sparse_buffers {} granule {:#x} sparse_textures {:?} queues {:?}",
        c.sparse_buffers, c.sparse_granule, c.sparse_textures, c.queues
    );
    println!("budget {:?}", dev.memory_budget());
<<<<<<< HEAD
=======
    println!("caps_sparse_unbound_zero {}", c.sparse_unbound_zero);
>>>>>>> b8932fa7

    for (name, dim, format, w, h, d, mips) in [
        (
            "rgba8_2d_4096",
            TextureDim::D2,
            Format::Rgba8Unorm,
            4096,
            4096,
            1,
            13,
        ),
        (
            "rgba8_2d_4096_x6",
            TextureDim::D2,
            Format::Rgba8Unorm,
            4096,
            4096,
            6,
            13,
        ),
        (
            "rgba16f_2d_2048",
            TextureDim::D2,
            Format::Rgba16Float,
            2048,
            2048,
            1,
            12,
        ),
        (
            "r8_2d_2048",
            TextureDim::D2,
            Format::R8Unorm,
            2048,
            2048,
            1,
            12,
        ),
        (
            "rgba32f_2d_1024",
            TextureDim::D2,
            Format::Rgba32Float,
            1024,
            1024,
            1,
            11,
        ),
        (
            "rgba8_3d_256",
            TextureDim::D3,
            Format::Rgba8Unorm,
            256,
            256,
            256,
            9,
        ),
    ] {
        let desc = TextureDesc {
            dim,
            format,
            width: w,
            height: h,
            depth_or_layers: d,
            mips,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
<<<<<<< HEAD
=======
            samples: 1,
            cube: false,
            casts: larp_rhi::Casts::NONE,
>>>>>>> b8932fa7
        };
        println!("tiles {name} {:?}", dev.texture_tiles(&desc));
    }

    if c.sparse_buffers {
        let g = c.sparse_granule.max(65536);
        let usage = BufferUsage::COPY_SRC | BufferUsage::COPY_DST | BufferUsage::STORAGE;
        let r = dev.create_buffer(
            &BufferDesc {
                size: 2 * g,
                usage,
                mem: MemKind::Device,
            },
            Placement::Reserved,
        )?;
        let heap = dev.create_heap(&larp_rhi::HeapDesc {
            size: g,
            mem: MemKind::Device,
            usage: larp_rhi::HeapUse::Buffers,
        })?;
        let tl = dev.create_timeline(0)?;
        dev.bind_sparse(
            QueueKind::Graphics,
            &r,
            &[SparseBind {
                offset: 0,
                size: g,
                memory: Some((&heap, 0)),
            }],
            &[],
            &[(&tl, 1)],
        )?;
        let mem = Memory::new(dev.clone());
        let back = mem.readback(2 * g)?;
        let ones = mem.upload(2 * g)?;
        let p = ones.mapped().context("map")?;
        // SAFETY: a live mapping of 2 * g bytes.
        unsafe { std::ptr::write_bytes(p, 0xab, 2 * g as usize) };
        let mut l = dev.create_list(QueueKind::Graphics)?;
        l.begin()?;
        // Write both halves (the second is unbound), then read both back.
        l.copy_buffer(ones.buffer(), 0, &r, 0, 2 * g);
        l.barriers(
            &[larp_rhi::GlobalBarrier {
                sync_before: larp_rhi::Stage::COPY,
                sync_after: larp_rhi::Stage::COPY,
                access_before: larp_rhi::Access::COPY_DEST,
                access_after: larp_rhi::Access::COPY_SOURCE,
            }],
            &[],
            &[],
        );
        l.copy_buffer(&r, 0, back.buffer(), 0, 2 * g);
        l.end()?;
        dev.submit(QueueKind::Graphics, &[&l], &[(&tl, 1)], &[(&tl, 2)])?;
        let done = dev.wait_timeline(&tl, 2, 20_000)?;
        let p = back.mapped().context("map")?;
        // SAFETY: a live mapping of 2 * g bytes the card no longer writes.
        let out = unsafe { std::slice::from_raw_parts(p, 2 * g as usize) };
        let bound_ok = out[..g as usize].iter().all(|&b| b == 0xab);
        let unbound = &out[g as usize..];
        let zeros = unbound.iter().filter(|&&b| b == 0).count();
        println!(
            "sparse_unbound done {done} bound_ok {bound_ok} unbound_zero_bytes {zeros}/{} first {:02x?}",
            unbound.len(),
            &unbound[..16]
        );
    }

    if c.gpu_upload {
        let mem = Memory::new(dev.clone());
        let b = mem
            .card_mapped_buffer(64 << 20, true)
            .context("gpu upload buffer")?;
        let t = std::time::Instant::now();
        let p = b.mapped().context("map")?;
        // SAFETY: a live mapping of 64 MiB.
        unsafe { std::ptr::write_bytes(p, 0x5a, 64 << 20) };
        println!(
            "gpu_upload_write_64mib_ms {:.2}",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    println!("budget_end {:?}", dev.memory_budget());
    Ok(())
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "vulkan".into());
    let r = match arg.as_str() {
        #[cfg(windows)]
        "d3d12" => larp_rhi::d3d12::D3d12Device::new(&Default::default()).and_then(probe),
        _ => larp_rhi::vk::VkDevice::new(&Default::default()).and_then(probe),
    };
    if let Err(e) = r {
        println!("FAIL {e:#}");
        std::process::exit(1);
    }
}
