//! `rhi bench [vulkan|d3d12] [ops] [reps]`: CPU cost of recording the same
//! op stream on each backend, shaped like a frame of the layer's own
//! recording: draw packets (pipeline switch every 4th, push 16 words,
//! index buffer, indexed draw) and dispatch packets (pipeline, push,
//! dispatch), a barrier every 16 packets, all inside one list.
//!
//! Prints per-op nanoseconds (median of `reps` recordings) for recording
//! alone, and for the submission plus the GPU running it (the list is
//! submitted once per rep and waited for, so the GPU work stays tiny).

use std::time::Instant;

use crate::conformance::{Harness, shaders};
use crate::*;

struct Stream<D: Device> {
    gfx: Vec<D::Pipeline>,
    cs: Vec<D::Pipeline>,
    rt: D::Texture,
    ib: D::Buffer,
}

fn setup<D: Device>(h: &Harness<D>) -> Result<Stream<D>> {
    let mut gfx = Vec::new();
    for cull in [Cull::None, Cull::Back, Cull::Front] {
        for compare in [Compare::Less, Compare::LessEqual] {
            gfx.push(h.dev.create_graphics_pipeline(&GraphicsDesc {
                vs: shaders::VS_PULL,
                ps: Some(shaders::PS_COLOR),
                topology: Topology::TriangleList,
                cull,
                front_ccw: false,
                depth_clip: true,
                targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: None, write_mask: 0xf }],
                depth: Some(DepthState { format: Format::D32Float, test: true, write: true, compare }),
                label: "bench",
            })?);
        }
    }
    let cs = (0..4)
        .map(|_| h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_FILL, subgroup: None, label: "bench" }))
        .collect::<Result<Vec<_>>>()?;
    let rt = h.dev.create_texture(&TextureDesc::d2(Format::Rgba8Unorm, 4, 4, TextureUsage::RENDER_TARGET), Placement::Committed)?;
    let idx: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
    let ib = h.upload(&idx)?;
    // Vertices and the compute target: a storage buffer at slot 30 the shaders may touch.
    let b = h.device_buffer(1 << 16, BufferUsage::STORAGE)?;
    h.dev.write_descriptor(&h.res, 30, View::StorageBuffer { buffer: &b, offset: 0, size: 1 << 16 });
    std::mem::forget(b);
    Ok(Stream { gfx, cs, rt, ib })
}

fn record<D: Device>(h: &Harness<D>, s: &Stream<D>, l: &mut D::List, ops: u32, depth: &D::Texture) {
    l.barriers(
        &[],
        &[],
        &[
            TextureBarrier {
                sync_before: Stage::NONE,
                sync_after: Stage::ALL,
                access_before: Access::NONE,
                access_after: Access::RENDER_TARGET,
                layout_before: Layout::Undefined,
                layout_after: Layout::RenderTarget,
                texture: &s.rt,
                range: SubRange::ALL,
                discard: true,
            },
            TextureBarrier {
                sync_before: Stage::NONE,
                sync_after: Stage::ALL,
                access_before: Access::NONE,
                access_after: Access::DEPTH_WRITE,
                layout_before: Layout::Undefined,
                layout_after: Layout::DepthWrite,
                texture: depth,
                range: SubRange::ALL,
                discard: true,
            },
        ],
    );
    l.set_descriptor_heaps(&h.res, &h.smp);
    let words = [30u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let half = ops / 2;
    // Draw half.
    l.begin_render(&RenderDesc {
        colors: &[RenderTarget { view: TextureView::target(&s.rt, 0, 0), load: LoadOp::Clear([0.0; 4]), store: true }],
        depth: Some(DepthTarget { view: TextureView::target(depth, 0, 0), load: DepthLoad::Clear(1.0, 0), store: true, read_only: false }),
        width: 4,
        height: 4,
        shading_rate_image: None,
    });
    l.set_viewport(Viewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 });
    l.set_scissor(Rect { x: 0, y: 0, width: 4, height: 4 });
    for i in 0..half {
        if i % 4 == 0 {
            l.set_pipeline(&s.gfx[(i / 4) as usize % s.gfx.len()]);
        }
        l.push(0, &words);
        l.set_index_buffer(&s.ib, 0, IndexFormat::U16);
        l.draw_indexed(3, 1, 0, 0, 0);
    }
    l.end_render();
    // Dispatch half.
    for i in 0..ops - half {
        if i % 16 == 0 {
            l.barriers(
                &[GlobalBarrier {
                    sync_before: Stage::COMPUTE_SHADING,
                    sync_after: Stage::COMPUTE_SHADING,
                    access_before: Access::UNORDERED_ACCESS,
                    access_after: Access::UNORDERED_ACCESS,
                }],
                &[],
                &[],
            );
        }
        l.set_pipeline(&s.cs[i as usize % s.cs.len()]);
        l.push(0, &[30, 1, i, 64]);
        l.dispatch(1, 1, 1);
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

pub fn run<D: Device>(dev: D, ops: u32, reps: u32) -> Result<String> {
    let name = dev.backend();
    let adapter = dev.caps().adapter.clone();
    let h = Harness::new(dev)?;
    let s = setup(&h)?;
    let depth = h.dev.create_texture(&TextureDesc::d2(Format::D32Float, 4, 4, TextureUsage::DEPTH_STENCIL), Placement::Committed)?;
    let mut list = h.dev.create_list(QueueKind::Graphics)?;
    let mut rec = Vec::new();
    let mut sub = Vec::new();
    for _ in 0..reps + 2 {
        let t0 = Instant::now();
        list.begin()?;
        record(&h, &s, &mut list, ops, &depth);
        list.end()?;
        let t1 = Instant::now();
        let v = h.fence_value();
        h.dev.submit(QueueKind::Graphics, &[&list], &[], &[(&h.tl, v)])?;
        anyhow::ensure!(h.dev.wait_timeline(&h.tl, v, 60_000)?, "bench list not done");
        let t2 = Instant::now();
        rec.push((t1 - t0).as_nanos() as f64 / ops as f64);
        sub.push((t2 - t1).as_nanos() as f64 / ops as f64);
    }
    // The first two are warm-up.
    rec.drain(..2);
    sub.drain(..2);
    let (rmin, rmed) = (rec.iter().cloned().fold(f64::MAX, f64::min), median(rec));
    Ok(format!(
        "bench {name} adapter \"{adapter}\" ops {ops} reps {reps}: record ns/op median {rmed:.1} min {rmin:.1}; submit+gpu ns/op median {:.1}",
        median(sub)
    ))
}

pub fn main(backend: BackendKind, args: &[String]) {
    let ops = args.first().and_then(|a| a.parse().ok()).unwrap_or(20_000);
    let reps = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(15);
    let r = match backend {
        BackendKind::Vulkan => crate::vk::VkDevice::new(&crate::vk::Options { resource_slots: 4096, sampler_slots: 64, ..Default::default() })
            .and_then(|d| run(d, ops, reps)),
        #[cfg(windows)]
        BackendKind::D3d12 => crate::d3d12::D3d12Device::new(&crate::d3d12::Options { debug: std::env::var_os("LARP_RHI_DEBUG").is_some(), ..Default::default() }).and_then(|d| run(d, ops, reps)),
        #[cfg(not(windows))]
        BackendKind::D3d12 => Err(anyhow::anyhow!("D3D12 needs Windows")),
    };
    match r {
        Ok(line) => println!("{line}"),
        Err(e) => {
            println!("bench FAIL {e:#}");
            std::process::exit(2);
        }
    }
}
