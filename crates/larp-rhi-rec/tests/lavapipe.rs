//! The recorder on a real Vulkan device (lavapipe on the boats and Capy
//! machines, the 5070 Ti on windy): what the shaders read back must be the
//! D3D12 semantics the mock tests check call by call. Skipped (with a
//! line) where no Vulkan device can be made.

use larp_rhi::conformance::Harness;
use larp_rhi::vk::VkDevice;
use larp_rhi::*;
use larp_rhi_rec::*;

const CS: &[u8] = include_bytes!("../shaders/cs_push.spv");
const VS: &[u8] = include_bytes!("../shaders/vs_tri.spv");
const PS: &[u8] = include_bytes!("../shaders/ps_push.spv");
const W: u32 = 16;

fn harness() -> Option<Harness<VkDevice>> {
    match VkDevice::new(&Default::default()).and_then(Harness::new) {
        Ok(h) => Some(h),
        Err(e) => {
            eprintln!("skipped: no Vulkan device ({e:#})");
            None
        }
    }
}

fn code(spirv: &[u8]) -> ShaderCode<'_> {
    ShaderCode { dxil: &[], spirv }
}

struct Kit {
    h: Harness<VkDevice>,
    cs: vk::Pipeline,
    gfx: vk::Pipeline,
    out: vk::Buffer,
    rt: vk::Texture,
    g: PushLayout,
    c: PushLayout,
}

fn kit() -> Option<Kit> {
    let h = harness()?;
    let cs = h.dev.create_compute_pipeline(&ComputeDesc { code: code(CS), subgroup: None, label: "cs_push" }).unwrap();
    let add = Blend {
        src: BlendFactor::One,
        dst: BlendFactor::One,
        op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::One,
        op_alpha: BlendOp::Add,
    };
    let gfx = h
        .dev
        .create_graphics_pipeline(&GraphicsDesc {
            vs: code(VS),
            ps: Some(code(PS)),
            topology: Topology::TriangleList,
            cull: Cull::None,
            front_ccw: false,
            depth_clip: true,
            targets: &[ColorTarget { format: Format::Rgba32Float, blend: Some(add), write_mask: 0xf }],
            depth: None,
            label: "push colour",
        })
        .unwrap();
    let out = h.device_buffer(4096, BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST).unwrap();
    let rt = h
        .dev
        .create_texture(&TextureDesc::d2(Format::Rgba32Float, W, W, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC), Placement::Committed)
        .unwrap();
    let g = PushLayout::packed(&[ParamKind::Constants(2)], 0, PUSH_BYTES).unwrap();
    let c = PushLayout::packed(&[ParamKind::View, ParamKind::Constants(4)], 0, PUSH_BYTES).unwrap();
    Some(Kit { h, cs, gfx, out, rt, g, c })
}

fn rt_barrier(t: &vk::Texture, before: Layout, after: Layout) -> TextureBarrier<'_, VkDevice> {
    TextureBarrier {
        sync_before: Stage::ALL,
        sync_after: Stage::ALL,
        access_before: if before == Layout::Undefined { Access::NONE } else { Access::RENDER_TARGET },
        access_after: if after == Layout::RenderTarget { Access::RENDER_TARGET } else { Access::COPY_SOURCE },
        layout_before: before,
        layout_after: after,
        texture: t,
        range: SubRange::ALL,
        discard: before == Layout::Undefined,
    }
}

const FLUSH: GlobalBarrier = GlobalBarrier {
    sync_before: Stage::ALL,
    sync_after: Stage::ALL,
    access_before: Access::UNORDERED_ACCESS.union(Access::RENDER_TARGET).union(Access::COPY_DEST),
    access_after: Access::COPY_SOURCE.union(Access::UNORDERED_ACCESS).union(Access::INDIRECT_ARGUMENT),
};

impl Kit {
    /// Records `body` between a cleared target and the readback of the out
    /// buffer (`words` u32s) and the target's first pixel.
    fn run(&self, words: usize, body: impl FnOnce(&mut Recorder<VkDevice>, &mut vk::List)) -> (Vec<u32>, [f32; 4]) {
        let rb = self.h.readback(4096 + 256).unwrap();
        let addr = self.h.dev.device_address(&self.out);
        self.h
            .run(QueueKind::Graphics, |l| {
                let mut r: Recorder<VkDevice> = Recorder::new();
                l.barriers(&[], &[], &[rt_barrier(&self.rt, Layout::Undefined, Layout::RenderTarget)]);
                r.clear(l, TextureView::target(&self.rt, 0, 0), Layout::RenderTarget, ClearValue::Float([0.0; 4]), &[]);
                r.set_layout(Point::Compute, &self.c);
                r.set_layout(Point::Graphics, &self.g);
                r.root_view(Point::Compute, 0, addr, &Identity).unwrap();
                r.set_viewport(l, Viewport { x: 0.0, y: 0.0, width: W as f32, height: W as f32, min_depth: 0.0, max_depth: 1.0 });
                r.set_scissor(l, Rect { x: 0, y: 0, width: W, height: W });
                unsafe { r.set_targets(l, &[Target { view: TextureView::target(&self.rt, 0, 0) }], None, W, W) };
                body(&mut r, l);
                r.outside_render(l);
                l.barriers(&[FLUSH], &[], &[rt_barrier(&self.rt, Layout::RenderTarget, Layout::CopySource)]);
                l.copy_buffer(&self.out, 0, &rb, 0, 4 * words as u64);
                let desc = TextureDesc::d2(Format::Rgba32Float, W, W, TextureUsage::RENDER_TARGET);
                l.copy_texture_to_buffer(
                    &self.rt,
                    TexRegion { width: 1, height: 1, ..TexRegion::whole(&desc, 0, 0) },
                    &rb,
                    BufferLayout { offset: 4096, row_pitch: 256, rows: 1 },
                );
                r.finish(l);
            })
            .unwrap();
        let b = self.h.read(&rb, 4096 + 16);
        let w = b[..4 * words].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let px = std::array::from_fn(|i| f32::from_le_bytes(b[4096 + 4 * i..4100 + 4 * i].try_into().unwrap()));
        (w, px)
    }
}

/// Graphics and compute pushes interleave in one list: each draw and
/// dispatch sees its own bind point's arguments, including after the other
/// point overwrote the shared push range and only one word changed.
#[test]
fn bind_points_keep_their_arguments_across_shared_push_data() {
    let Some(k) = kit() else { return };
    let (out, px) = k.run(8, |r, l| {
        r.root_constants(Point::Graphics, 0, &[3, 5], 0).unwrap();
        r.root_constants(Point::Compute, 1, &[0, 11, 12, 13], 0).unwrap();
        r.set_pipeline(l, &k.cs);
        r.action(l, Action::Dispatch, &[1, 1, 1, 0, 0]);
        r.set_pipeline(l, &k.gfx);
        r.action(l, Action::Draw, &[3, 1, 0, 0, 0]);
        r.root_constants(Point::Compute, 1, &[1], 0).unwrap();
        r.set_pipeline(l, &k.cs);
        r.action(l, Action::Dispatch, &[1, 1, 1, 0, 0]);
        r.set_pipeline(l, &k.gfx);
        r.action(l, Action::Draw, &[3, 1, 0, 0, 0]);
    });
    assert_eq!(out, [0, 11, 12, 13, 1, 11, 12, 13]);
    assert_eq!(px, [6.0, 10.0, 0.0, 2.0]);
}

/// A CPU-written ExecuteIndirect (root constants + dispatch per record)
/// runs every record with its own constants.
#[test]
fn cpu_records_each_run_with_their_constants() {
    let Some(k) = kit() else { return };
    let args = [RecordArg::Constant { param: 1, dest_offset: 0, count: 4 }];
    let mut records = Vec::new();
    for slot in 0..4u32 {
        for w in [slot, 100 + slot, 200 + slot, 300 + slot, 1, 1, 1] {
            records.extend(w.to_ne_bytes());
        }
    }
    let (out, _) = k.run(16, |r, l| {
        r.set_pipeline(l, &k.cs);
        assert_eq!(r.execute_records(l, Action::Dispatch, &args, 28, &records, &Identity), Ok(4));
    });
    let want: Vec<u32> = (0..4).flat_map(|s| [s, 100 + s, 200 + s, 300 + s]).collect();
    assert_eq!(out, want);
}

/// GPU-written draw records bounded by a count buffer draw `min(max,
/// count)` of them; indirect dispatch records run in order.
#[test]
fn gpu_records_respect_the_count() {
    let Some(k) = kit() else { return };
    let mut a: Vec<u32> = Vec::new();
    for _ in 0..4 {
        a.extend([3, 1, 0, 0, 0xffff_ffff]); // draw records, stride 20
    }
    let dispatch_at = a.len() as u64 * 4;
    a.extend([1, 1, 1]);
    let count_at = a.len() as u64 * 4;
    a.push(2);
    let bytes: Vec<u8> = a.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let args = k
        .h
        .dev
        .create_buffer(&BufferDesc { size: bytes.len() as u64, usage: BufferUsage::INDIRECT, mem: MemKind::Upload }, Placement::Committed)
        .unwrap();
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), k.h.dev.mapped(&args).unwrap(), bytes.len()) };
    let (out, px) = k.run(4, |r, l| {
        r.root_constants(Point::Graphics, 0, &[1, 2], 0).unwrap();
        r.set_pipeline(l, &k.gfx);
        r.execute_indirect(l, Action::Draw, &args, 0, 20, 4, Some(IndirectCount { buffer: &args, offset: count_at })).unwrap();
        r.root_constants(Point::Compute, 1, &[0, 7, 8, 9], 0).unwrap();
        r.set_pipeline(l, &k.cs);
        r.execute_indirect(l, Action::Dispatch, &args, dispatch_at, 12, 1, None).unwrap();
    });
    assert_eq!(px, [2.0, 4.0, 0.0, 2.0]);
    assert_eq!(out, [0, 7, 8, 9]);
}
