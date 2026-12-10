//! Checks every backend must pass, with outputs both backends must produce
//! byte for byte. Each check verifies what it can against values computed
//! here and returns the bytes it read back; `rhi conform` prints their
//! blake3 per check so two backends' runs diff line by line.

use anyhow::{Context, bail, ensure};

use crate::*;

pub mod shaders {
    use crate::ShaderCode;
    macro_rules! shader {
        ($name:ident, $file:literal) => {
            pub const $name: ShaderCode<'static> = ShaderCode {
                dxil: include_bytes!(concat!("../shaders/", $file, ".dxil")),
                spirv: include_bytes!(concat!("../shaders/", $file, ".spv")),
            };
        };
    }
    shader!(CS_FILL, "cs_fill");
    shader!(CS_TEX, "cs_tex");
    shader!(CS_IMG, "cs_img");
    shader!(VS_PULL, "vs_pull");
    shader!(PS_COLOR, "ps_color");
    shader!(PS_POS, "ps_pos");
    /// Vulkan only (no DXIL): the title layout.
    pub const CS_TITLE: ShaderCode<'static> = ShaderCode { dxil: &[], spirv: include_bytes!("../shaders/cs_title.spv") };
}

/// One check's result: the bytes it read back.
pub struct Outcome {
    pub name: &'static str,
    pub result: Result<Vec<u8>>,
}

pub type Check<D> = (&'static str, fn(&Harness<D>) -> Result<Vec<u8>>);

/// What every check shares: the device, its heaps and a timeline.
pub struct Harness<D: Device> {
    pub dev: D,
    pub res: D::DescriptorHeap,
    pub smp: D::DescriptorHeap,
    pub tl: D::Timeline,
    next: std::sync::atomic::AtomicU64,
}

impl<D: Device> Harness<D> {
    pub fn new(dev: D) -> Result<Self> {
        let res = dev.create_descriptor_heap(DescriptorHeapKind::Resource, 1024)?;
        let smp = dev.create_descriptor_heap(DescriptorHeapKind::Sampler, 16)?;
        let tl = dev.create_timeline(0)?;
        Ok(Harness { dev, res, smp, tl, next: std::sync::atomic::AtomicU64::new(1) })
    }

    pub fn upload(&self, bytes: &[u8]) -> Result<D::Buffer> {
        let b = self.dev.create_buffer(
            &BufferDesc { size: bytes.len().max(4) as u64, usage: BufferUsage::COPY_SRC | BufferUsage::INDEX, mem: MemKind::Upload },
            Placement::Committed,
        )?;
        let p = self.dev.mapped(&b).context("upload buffer not mapped")?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        Ok(b)
    }

    pub fn readback(&self, size: u64) -> Result<D::Buffer> {
        self.dev.create_buffer(&BufferDesc { size, usage: BufferUsage::COPY_DST, mem: MemKind::Readback }, Placement::Committed)
    }

    pub fn read(&self, b: &D::Buffer, size: usize) -> Vec<u8> {
        let p = self.dev.mapped(b).expect("readback not mapped");
        unsafe { std::slice::from_raw_parts(p, size) }.to_vec()
    }

    pub fn device_buffer(&self, size: u64, usage: BufferUsage) -> Result<D::Buffer> {
        self.dev.create_buffer(&BufferDesc { size, usage, mem: MemKind::Device }, Placement::Committed)
    }

    /// Records one list on `queue`, submits it and waits for it.
    pub fn run(&self, queue: QueueKind, record: impl FnOnce(&mut D::List)) -> Result<()> {
        let mut list = self.dev.create_list(queue)?;
        list.begin()?;
        record(&mut list);
        list.end()?;
        let v = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.dev.submit(queue, &[&list], &[], &[(&self.tl, v)])?;
        ensure!(self.dev.wait_timeline(&self.tl, v, 20_000)?, "timeline {v} not reached in 20 s");
        Ok(())
    }

    pub fn fence_value(&self) -> u64 {
        self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn uav_flush<D: Device>() -> GlobalBarrier {
    GlobalBarrier {
        sync_before: Stage::ALL,
        sync_after: Stage::ALL,
        access_before: Access::UNORDERED_ACCESS | Access::COPY_DEST | Access::RENDER_TARGET | Access::DEPTH_WRITE,
        access_after: Access::UNORDERED_ACCESS
            | Access::COPY_SOURCE
            | Access::COPY_DEST
            | Access::SHADER_RESOURCE
            | Access::INDIRECT_ARGUMENT
            | Access::INDEX_BUFFER,
    }
}

fn tex_barrier<'a, D: Device>(t: &'a D::Texture, from: Layout, to: Layout) -> TextureBarrier<'a, D> {
    let acc = |l: Layout| match l {
        Layout::Undefined => Access::NONE,
        Layout::Common => Access::COMMON,
        Layout::RenderTarget => Access::RENDER_TARGET,
        Layout::UnorderedAccess => Access::UNORDERED_ACCESS,
        Layout::DepthWrite => Access::DEPTH_WRITE,
        Layout::DepthRead => Access::DEPTH_READ,
        Layout::ShaderResource => Access::SHADER_RESOURCE,
        Layout::CopySource => Access::COPY_SOURCE,
        Layout::CopyDest => Access::COPY_DEST,
        Layout::Present => Access::NONE,
        Layout::ShadingRate => Access::SHADING_RATE_SOURCE,
    };
    TextureBarrier {
        sync_before: if from == Layout::Undefined { Stage::NONE } else { Stage::ALL },
        sync_after: Stage::ALL,
        access_before: acc(from),
        access_after: acc(to),
        layout_before: from,
        layout_after: to,
        texture: t,
        range: SubRange::ALL,
        discard: from == Layout::Undefined,
    }
}

/// Push words: a (4), b (4), color (4 floats).
fn push_words(a: [u32; 4], b: [u32; 4], color: [f32; 4]) -> [u32; 12] {
    let mut w = [0u32; 12];
    w[..4].copy_from_slice(&a);
    w[4..8].copy_from_slice(&b);
    for i in 0..4 {
        w[8 + i] = color[i].to_bits();
    }
    w
}

pub fn checks<D: Device>() -> Vec<Check<D>> {
    vec![
        ("buffer_copy", buffer_copy::<D>),
        ("compute_fill", compute_fill::<D>),
        ("compute_queue_timeline", compute_queue_timeline::<D>),
        ("dispatch_indirect", dispatch_indirect::<D>),
        ("placed_alias", placed_alias::<D>),
        ("sparse_buffer", sparse_buffer::<D>),
        ("texture_roundtrip", texture_roundtrip::<D>),
        ("texture_copy", texture_copy::<D>),
        ("sample_texture", sample_texture::<D>),
        ("storage_image", storage_image::<D>),
        ("draw_cull_winding", draw_cull_winding::<D>),
        ("draw_depth", draw_depth::<D>),
        ("draw_quad", draw_quad::<D>),
        ("draw_indexed", draw_indexed::<D>),
        ("draw_indexed_indirect", draw_indexed_indirect::<D>),
        ("timestamps", timestamps::<D>),
        ("timestamps_reuse_calibrate", timestamps_reuse_calibrate::<D>),
        ("cast_view_r9g9b9e5", cast_view_r9g9b9e5::<D>),
        ("clear_uav_uint_packed", clear_uav_uint_packed::<D>),
        ("clear_rtv_integer", clear_rtv_integer::<D>),
        ("clear_depth_stencil", clear_depth_stencil::<D>),
        ("resolve_average", resolve_average::<D>),
        ("resolve_cast", resolve_cast::<D>),
        ("title_layout", title_layout::<D>),
        ("depth_twin_copy", depth_twin_copy::<D>),
        ("timeline_three_queues", timeline_three_queues::<D>),
        ("alias_texture_reuse", alias_texture_reuse::<D>),
        ("alias_buffer_overlap", alias_buffer_overlap::<D>),
        ("sparse_unbind_reads", sparse_unbind_reads::<D>),
        ("descriptor_slot_kinds", descriptor_slot_kinds::<D>),
        ("draw_indirect_count", draw_indirect_count::<D>),
        ("copy_texture_regions", copy_texture_regions::<D>),
        ("timestamps_queues", timestamps_queues::<D>),
        ("occlusion", occlusion::<D>),
        ("vrs", vrs::<D>),
    ]
}

pub fn run_all<D: Device>(h: &Harness<D>, filter: Option<&str>) -> Vec<Outcome> {
    run_all_marked(h, filter, |_, _| {})
}

/// [`run_all`], calling `mark(index, name)` before each check (the tape's frame marks).
pub fn run_all_marked<D: Device>(h: &Harness<D>, filter: Option<&str>, mark: impl Fn(u64, &str)) -> Vec<Outcome> {
    checks::<D>()
        .into_iter()
        .enumerate()
        .filter(|(_, (n, _))| filter.is_none_or(|f| n.contains(f)))
        .map(|(i, (name, f))| (i, name, f))
        .map(|(i, name, f)| { mark(i as u64, name); (name, f) })
        .map(|(name, f)| Outcome {
            name,
            result: std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(h)))
                .unwrap_or_else(|p| Err(anyhow::anyhow!("panic: {:?}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))))),
        })
        .collect()
}

fn buffer_copy<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let data: Vec<u8> = (0..65536u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let up = h.upload(&data)?;
    let mid = h.device_buffer(data.len() as u64, BufferUsage::COPY_SRC | BufferUsage::COPY_DST)?;
    let rb = h.readback(data.len() as u64)?;
    h.run(QueueKind::Copy, |l| {
        l.copy_buffer(&up, 0, &mid, 0, data.len() as u64);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&mid, 0, &rb, 0, data.len() as u64);
    })?;
    let out = h.read(&rb, data.len());
    ensure!(out == data, "copied bytes differ");
    Ok(out)
}

fn fill_pipeline<D: Device>(h: &Harness<D>) -> Result<D::Pipeline> {
    h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_FILL, subgroup: None, label: "cs_fill" })
}

fn compute_fill<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let n = 1000u32;
    let p = fill_pipeline(h)?;
    let b = h.device_buffer(4096, BufferUsage::STORAGE)?;
    let rb = h.readback(4096)?;
    h.dev.write_descriptor(&h.res, 3, View::StorageBuffer { buffer: &b, offset: 0, size: 4096 });
    h.run(QueueKind::Graphics, |l| {
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([3, 7, 11, n], [0; 4], [0.0; 4]));
        l.dispatch(n.div_ceil(64), 1, 1);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&b, 0, &rb, 0, 4096);
    })?;
    let out = h.read(&rb, n as usize * 4);
    for (i, w) in words(&out).iter().enumerate() {
        ensure!(*w == i as u32 * 7 + 11, "word {i} = {w}");
    }
    Ok(out)
}

fn compute_queue_timeline<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let n = 4096u32;
    let p = fill_pipeline(h)?;
    let b = h.device_buffer(n as u64 * 4, BufferUsage::STORAGE)?;
    let rb = h.readback(n as u64 * 4)?;
    h.dev.write_descriptor(&h.res, 4, View::StorageBuffer { buffer: &b, offset: 0, size: n as u64 * 4 });
    let t = h.dev.create_timeline(0)?;
    let mut a = h.dev.create_list(QueueKind::Compute)?;
    a.begin()?;
    a.set_pipeline(&p);
    a.set_descriptor_heaps(&h.res, &h.smp);
    a.push(0, &push_words([4, 3, 5, n], [0; 4], [0.0; 4]));
    a.dispatch(n / 64, 1, 1);
    a.end()?;
    let mut c = h.dev.create_list(QueueKind::Graphics)?;
    c.begin()?;
    c.barriers(&[uav_flush::<D>()], &[], &[]);
    c.copy_buffer(&b, 0, &rb, 0, n as u64 * 4);
    c.end()?;
    // Both go in before the host signal they hang on: order comes from the
    // timeline only (compute first, so a device whose kinds share one queue
    // cannot deadlock).
    h.dev.submit(QueueKind::Compute, &[&a], &[(&t, 1)], &[(&t, 2)])?;
    h.dev.submit(QueueKind::Graphics, &[&c], &[(&t, 2)], &[(&t, 3)])?;
    ensure!(h.dev.timeline_value(&t) == 0, "timeline moved before the host signal");
    h.dev.signal_timeline(&t, 1)?;
    ensure!(h.dev.wait_timeline(&t, 3, 20_000)?, "timeline 3 not reached");
    let out = h.read(&rb, n as usize * 4);
    for (i, w) in words(&out).iter().enumerate() {
        ensure!(*w == i as u32 * 3 + 5, "word {i} = {w}");
    }
    Ok(out)
}

fn dispatch_indirect<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let p = fill_pipeline(h)?;
    let args = h.upload(&[2u32, 1, 1].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?;
    let argb = h.device_buffer(12, BufferUsage::INDIRECT | BufferUsage::COPY_DST)?;
    let b = h.device_buffer(1024, BufferUsage::STORAGE)?;
    let rb = h.readback(1024)?;
    h.dev.write_descriptor(&h.res, 5, View::StorageBuffer { buffer: &b, offset: 0, size: 1024 });
    h.run(QueueKind::Graphics, |l| {
        l.copy_buffer(&args, 0, &argb, 0, 12);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([5, 1, 100, 256], [0; 4], [0.0; 4]));
        l.dispatch_indirect(&argb, 0);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&b, 0, &rb, 0, 1024);
    })?;
    let out = h.read(&rb, 1024);
    for (i, w) in words(&out).iter().enumerate() {
        let want = if i < 128 { i as u32 + 100 } else { 0 };
        if i < 128 {
            ensure!(*w == want, "word {i} = {w}, want {want}");
        }
    }
    Ok(out[..512].to_vec())
}

fn placed_alias<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let desc = BufferDesc { size: 65536, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, mem: MemKind::Device };
    let (size, align) = h.dev.buffer_footprint(&desc);
    ensure!(size >= 65536 && align.is_power_of_two(), "footprint {size} {align}");
    let heap = h.dev.create_heap(&HeapDesc { size: 1 << 20, mem: MemKind::Device, usage: HeapUse::Buffers })?;
    let a = h.dev.create_buffer(&desc, Placement::Placed(&heap, 65536))?;
    let b = h.dev.create_buffer(&desc, Placement::Placed(&heap, 65536))?;
    ensure!(h.dev.device_address(&a) != 0, "placed buffer without an address");
    let p = fill_pipeline(h)?;
    let rb = h.readback(65536)?;
    h.dev.write_descriptor(&h.res, 6, View::StorageBuffer { buffer: &a, offset: 0, size: 65536 });
    h.run(QueueKind::Graphics, |l| {
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([6, 0x9e37_79b9, 1, 16384], [0; 4], [0.0; 4]));
        l.dispatch(16384 / 64, 1, 1);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&b, 0, &rb, 0, 65536);
    })?;
    let out = h.read(&rb, 65536);
    for (i, w) in words(&out).iter().enumerate() {
        let want = (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(1);
        ensure!(*w == want, "alias word {i} = {w:#x}, want {want:#x}");
    }
    Ok(out)
}

fn sparse_buffer<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let caps = h.dev.caps();
    if !caps.sparse_buffers {
        bail!("no sparse buffers");
    }
    let g = caps.sparse_granule;
    ensure!(g.is_power_of_two() && g >= 4096, "granule {g:#x}");
    let desc = BufferDesc { size: 4 * g, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST, mem: MemKind::Device };
    let r = h.dev.create_buffer(&desc, Placement::Reserved)?;
    let heap = h.dev.create_heap(&HeapDesc { size: 2 * g, mem: MemKind::Device, usage: HeapUse::Buffers })?;
    let v = h.fence_value();
    h.dev.bind_sparse(
        QueueKind::Graphics,
        &r,
        &[
            SparseBind { offset: g, size: g, memory: Some((&heap, 0)) },
            SparseBind { offset: 3 * g, size: g, memory: Some((&heap, g)) },
        ],
        &[],
        &[(&h.tl, v)],
    )?;
    ensure!(h.dev.wait_timeline(&h.tl, v, 20_000)?, "bind not done");
    // Bytes depend on (range, offset in range), never on the granule.
    let gs = g as usize;
    let pattern: Vec<u8> = (0..2 * gs).map(|i| ((i % gs) * 7 + (i / gs) * 13 + ((i % gs) >> 9)) as u8).collect();
    let up = h.upload(&pattern)?;
    let rb = h.readback(2 * g)?;
    h.run(QueueKind::Graphics, |l| {
        l.copy_buffer(&up, 0, &r, g, g);
        l.copy_buffer(&up, g, &r, 3 * g, g);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&r, 3 * g, &rb, 0, g);
        l.copy_buffer(&r, g, &rb, g, g);
    })?;
    let out = h.read(&rb, 2 * g as usize);
    let g = g as usize;
    ensure!(out[..g] == pattern[g..], "second bound range differs");
    ensure!(out[g..] == pattern[..g], "first bound range differs");
    // The first 4 KiB: the same bytes whatever the granule, so backends compare.
    Ok(out[..4096].to_vec())
}

fn texels(w: u32, h: u32) -> Vec<u8> {
    (0..w * h * 4).map(|i| ((i * 37) ^ (i >> 3)) as u8).collect()
}

/// Uploads RGBA8 texels into a new texture, left in `ends`.
fn make_texture<D: Device>(h: &Harness<D>, w: u32, ht: u32, usage: TextureUsage, ends: Layout) -> Result<(D::Texture, Vec<u8>)> {
    let desc = TextureDesc::d2(Format::Rgba8Unorm, w, ht, usage);
    let t = h.dev.create_texture(&desc, Placement::Committed)?;
    let data = texels(w, ht);
    let pitch = aligned_row_pitch(Format::Rgba8Unorm, w);
    let mut staged = vec![0u8; (pitch * ht) as usize];
    for y in 0..ht as usize {
        staged[y * pitch as usize..][..w as usize * 4].copy_from_slice(&data[y * w as usize * 4..][..w as usize * 4]);
    }
    let up = h.upload(&staged)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::CopyDest)]);
        l.copy_buffer_to_texture(&up, BufferLayout { offset: 0, row_pitch: pitch, rows: ht }, &t, TexRegion::whole(&desc, 0, 0));
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::CopyDest, ends)]);
    })?;
    Ok((t, data))
}

/// Reads an RGBA8-sized texture back, packed rows.
fn read_texture<D: Device>(h: &Harness<D>, t: &D::Texture, desc: &TextureDesc, from: Layout) -> Result<Vec<u8>> {
    let bpt = desc.format.bytes();
    let pitch = aligned_row_pitch(desc.format, desc.width);
    let rb = h.readback((pitch * desc.height) as u64)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(t, from, Layout::CopySource)]);
        l.copy_texture_to_buffer(t, TexRegion::whole(desc, 0, 0), &rb, BufferLayout { offset: 0, row_pitch: pitch, rows: desc.height });
    })?;
    let raw = h.read(&rb, (pitch * desc.height) as usize);
    let row = (desc.width * bpt) as usize;
    Ok((0..desc.height as usize).flat_map(|y| raw[y * pitch as usize..][..row].to_vec()).collect())
}

fn texture_roundtrip<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (t, data) = make_texture(h, 37, 19, TextureUsage::SAMPLED, Layout::CopyDest)?;
    let desc = TextureDesc::d2(Format::Rgba8Unorm, 37, 19, TextureUsage::SAMPLED);
    let out = read_texture(h, &t, &desc, Layout::CopyDest)?;
    ensure!(out == data, "texture bytes differ");
    Ok(out)
}

fn texture_copy<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (src, data) = make_texture(h, 32, 16, TextureUsage::SAMPLED, Layout::CopySource)?;
    let desc = TextureDesc::d2(Format::Rgba8Unorm, 32, 16, TextureUsage::SAMPLED);
    let dst = h.dev.create_texture(&desc, Placement::Committed)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&dst, Layout::Undefined, Layout::CopyDest)]);
        let r = TexRegion::whole(&desc, 0, 0);
        l.copy_texture(&src, r, &dst, r);
    })?;
    let out = read_texture(h, &dst, &desc, Layout::CopyDest)?;
    ensure!(out == data, "texture copy differs");
    Ok(out)
}

fn sample_texture<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (w, ht) = (16u32, 8u32);
    let (t, data) = make_texture(h, w, ht, TextureUsage::SAMPLED, Layout::ShaderResource)?;
    let p = h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_TEX, subgroup: None, label: "cs_tex" })?;
    let size = (w * ht * 32) as u64;
    let b = h.device_buffer(size, BufferUsage::STORAGE)?;
    let rb = h.readback(size)?;
    h.dev.write_descriptor(&h.res, 10, View::SampledTexture(TextureView::mips(&t, 0, 1)));
    h.dev.write_descriptor(&h.res, 11, View::StorageBuffer { buffer: &b, offset: 0, size });
    h.dev.write_descriptor(&h.smp, 2, View::Sampler(SamplerDesc { filter: Filter::Point, address: AddressMode::Clamp }));
    h.run(QueueKind::Graphics, |l| {
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([10, 2, 11, 0], [w, ht, 0, 0], [0.0; 4]));
        l.dispatch(w / 8, ht / 8, 1);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&b, 0, &rb, 0, size);
    })?;
    let out = h.read(&rb, size as usize);
    let f = words(&out);
    for i in 0..(w * ht) as usize {
        for c in 0..4 {
            let want = data[i * 4 + c] as f32 / 255.0;
            let (load, smp) = (f32::from_bits(f[i * 8 + c]), f32::from_bits(f[i * 8 + 4 + c]));
            ensure!((load - want).abs() < 1e-6, "texel {i}.{c}: load {load} want {want}");
            ensure!(load.to_bits() == smp.to_bits(), "texel {i}.{c}: sample {smp} != load {load}");
        }
    }
    Ok(out)
}

fn storage_image<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (w, ht) = (24u32, 16u32);
    let desc = TextureDesc::d2(Format::Rgba8Unorm, w, ht, TextureUsage::STORAGE);
    let t = h.dev.create_texture(&desc, Placement::Committed)?;
    let p = h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_IMG, subgroup: None, label: "cs_img" })?;
    h.dev.write_descriptor(&h.res, 12, View::StorageTexture(TextureView::target(&t, 0, 0)));
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::UnorderedAccess)]);
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([12, 77, 0, 0], [w, ht, 0, 0], [0.0; 4]));
        l.dispatch(w / 8, ht / 8, 1);
    })?;
    let out = read_texture(h, &t, &desc, Layout::UnorderedAccess)?;
    for y in 0..ht {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            ensure!(out[o..o + 4] == [x as u8, y as u8, 77, 255], "texel {x},{y} = {:?}", &out[o..o + 4]);
        }
    }
    Ok(out)
}

fn vertex_buffer<D: Device>(h: &Harness<D>, verts: &[[f32; 4]], slot: u32) -> Result<D::Buffer> {
    let bytes: Vec<u8> = verts.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    let up = h.upload(&bytes)?;
    let b = h.device_buffer(bytes.len() as u64, BufferUsage::STORAGE)?;
    h.run(QueueKind::Graphics, |l| {
        l.copy_buffer(&up, 0, &b, 0, bytes.len() as u64);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
    })?;
    h.dev.write_descriptor(&h.res, slot, View::StorageBuffer { buffer: &b, offset: 0, size: bytes.len() as u64 });
    Ok(b)
}

fn color_pipeline<D: Device>(h: &Harness<D>, cull: Cull, depth: Option<DepthState>) -> Result<D::Pipeline> {
    h.dev.create_graphics_pipeline(&GraphicsDesc {
        vs: shaders::VS_PULL,
        ps: Some(shaders::PS_COLOR),
        topology: Topology::TriangleList,
        cull,
        front_ccw: false,
        depth_clip: true,
        targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: None, write_mask: 0xf }],
        depth,
        label: "color",
    })
}

const W: u32 = 16;

fn viewport<D: Device>(l: &mut D::List, w: u32) {
    l.set_viewport(Viewport { x: 0.0, y: 0.0, width: w as f32, height: w as f32, min_depth: 0.0, max_depth: 1.0 });
    l.set_scissor(Rect { x: 0, y: 0, width: w, height: w });
}

/// The lower-left triangle (clockwise on screen) drawn with back culling and
/// with front culling; red where drawn.
fn draw_cull_winding<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let vb = vertex_buffer(h, &[[-1.0, -1.0, 0.5, 1.0], [-1.0, 1.0, 0.5, 1.0], [1.0, -1.0, 0.5, 1.0]], 20)?;
    let mut out = Vec::new();
    for (cull, drawn) in [(Cull::Back, true), (Cull::Front, false)] {
        let p = color_pipeline(h, cull, None)?;
        let desc = TextureDesc::d2(Format::Rgba8Unorm, W, W, TextureUsage::RENDER_TARGET);
        let rt = h.dev.create_texture(&desc, Placement::Committed)?;
        h.run(QueueKind::Graphics, |l| {
            l.barriers(&[], &[], &[tex_barrier::<D>(&rt, Layout::Undefined, Layout::RenderTarget)]);
            l.begin_render(&RenderDesc {
                colors: &[RenderTarget { view: TextureView::target(&rt, 0, 0), load: LoadOp::Clear([0.0, 0.0, 1.0, 1.0]), store: true }],
                depth: None,
                width: W,
                height: W,
            shading_rate_image: None,
            });
            l.set_pipeline(&p);
            l.set_descriptor_heaps(&h.res, &h.smp);
            l.push(0, &push_words([20, 0, 0, 0], [0; 4], [1.0, 0.0, 0.0, 1.0]));
            viewport::<D>(l, W);
            l.draw(3, 1, 0, 0);
            l.end_render();
        })?;
        let px = read_texture(h, &rt, &desc, Layout::RenderTarget)?;
        for y in 0..W {
            for x in 0..W {
                if x == y {
                    continue;
                }
                let o = ((y * W + x) * 4) as usize;
                let red = px[o..o + 4] == [255, 0, 0, 255];
                let want = drawn && x < y;
                ensure!(red == want, "{cull:?}: pixel {x},{y} = {:?}", &px[o..o + 4]);
            }
        }
        out.extend(px);
    }
    let _ = vb;
    Ok(out)
}

fn draw_depth<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let full = |z: f32| [[-1.0, -1.0, z, 1.0], [-1.0, 3.0, z, 1.0], [3.0, -1.0, z, 1.0]];
    let mut v = Vec::new();
    v.extend(full(0.5));
    v.extend(full(0.75));
    v.extend([[-1.0, -1.0, 0.25, 1.0], [-1.0, 1.0, 0.25, 1.0], [1.0, -1.0, 0.25, 1.0]]);
    let _vb = vertex_buffer(h, &v, 21)?;
    let ds = DepthState { format: Format::D32Float, test: true, write: true, compare: Compare::Less };
    let p = color_pipeline(h, Cull::None, Some(ds))?;
    let cdesc = TextureDesc::d2(Format::Rgba8Unorm, W, W, TextureUsage::RENDER_TARGET);
    let ddesc = TextureDesc::d2(Format::D32Float, W, W, TextureUsage::DEPTH_STENCIL);
    let rt = h.dev.create_texture(&cdesc, Placement::Committed)?;
    let db = h.dev.create_texture(&ddesc, Placement::Committed)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(
            &[],
            &[],
            &[
                tex_barrier::<D>(&rt, Layout::Undefined, Layout::RenderTarget),
                tex_barrier::<D>(&db, Layout::Undefined, Layout::DepthWrite),
            ],
        );
        l.begin_render(&RenderDesc {
            colors: &[RenderTarget { view: TextureView::target(&rt, 0, 0), load: LoadOp::Clear([0.0; 4]), store: true }],
            depth: Some(DepthTarget { view: TextureView::target(&db, 0, 0), load: DepthLoad::Clear(1.0, 0), store: true, read_only: false }),
            width: W,
            height: W,
            shading_rate_image: None,
        });
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        viewport::<D>(l, W);
        for (i, c) in [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]].iter().enumerate() {
            l.push(0, &push_words([21, i as u32 * 3, 0, 0], [0; 4], *c));
            l.draw(3, 1, 0, 0);
        }
        l.end_render();
    })?;
    let color = read_texture(h, &rt, &cdesc, Layout::RenderTarget)?;
    let depth = read_texture(h, &db, &ddesc, Layout::DepthWrite)?;
    let dz = words(&depth);
    for y in 0..W {
        for x in 0..W {
            if x == y {
                continue;
            }
            let i = (y * W + x) as usize;
            let (wc, wz) = if x < y { ([0u8, 0, 255, 255], 0.25f32) } else { ([255, 0, 0, 255], 0.5) };
            ensure!(color[i * 4..i * 4 + 4] == wc, "color {x},{y} = {:?}", &color[i * 4..i * 4 + 4]);
            ensure!(dz[i] == wz.to_bits(), "depth {x},{y} = {}", f32::from_bits(dz[i]));
        }
    }
    let mut out = color;
    out.extend(depth);
    Ok(out)
}

fn draw_quad<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    quad::<D>(h, 0)
}

fn draw_indexed<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    quad::<D>(h, 1)
}

fn draw_indexed_indirect<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    quad::<D>(h, 2)
}

const QUAD_COLOR: [f32; 4] = [0.2, 0.4, 0.6, 0.8];
const QUAD_UNORM: [u8; 4] = [51, 102, 153, 204];

fn quad<D: Device>(h: &Harness<D>, mode: u32) -> Result<Vec<u8>> {
    // A quad as two indexed triangles from four vertices, drawn indirectly.
    // One corner sits a third of a pixel low, so no pixel centre moves: lavapipe's
    // axis-aligned-rectangle fast path (Mesa 25.2.8) writes 0 instead of a push-constant
    // colour, and this test is about draws, not that path.
    let skew = 0.04;
    let corners = [[-0.5, -0.5, 0.5, 1.0], [-0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0], [0.5, -0.5 - skew, 0.5, 1.0]];
    let mut verts = corners.to_vec();
    verts.extend([0usize, 1, 2, 0, 2, 3].map(|i| corners[i]));
    let _vb = vertex_buffer(h, &verts, 22)?;
    let idx: Vec<u8> = [0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
    let ib = h.upload(&idx)?;
    let args: Vec<u8> = [6u32, 1, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let up = h.upload(&args)?;
    let ab = h.device_buffer(20, BufferUsage::INDIRECT | BufferUsage::COPY_DST)?;
    let p = color_pipeline(h, Cull::None, None)?;
    let desc = TextureDesc::d2(Format::Rgba8Unorm, W, W, TextureUsage::RENDER_TARGET);
    let rt = h.dev.create_texture(&desc, Placement::Committed)?;
    h.run(QueueKind::Graphics, |l| {
        l.copy_buffer(&up, 0, &ab, 0, 20);
        l.barriers(&[uav_flush::<D>()], &[], &[tex_barrier::<D>(&rt, Layout::Undefined, Layout::RenderTarget)]);
        l.begin_render(&RenderDesc {
            colors: &[RenderTarget { view: TextureView::target(&rt, 0, 0), load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), store: true }],
            depth: None,
            width: W,
            height: W,
            shading_rate_image: None,
        });
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([22, 0, 0, 0], [0; 4], QUAD_COLOR));
        viewport::<D>(l, W);
        l.set_index_buffer(&ib, 0, IndexFormat::U16);
        match mode {
            0 => {
                l.push(4, &[4]);
                l.draw(6, 1, 0, 0);
            }
            1 => l.draw_indexed(6, 1, 0, 0, 0),
            _ => l.draw_indexed_indirect(&ab, 0, 1),
        }
        l.end_render();
    })?;
    let px = read_texture(h, &rt, &desc, Layout::RenderTarget)?;
    let mut bad = Vec::new();
    for y in 0..W {
        for x in 0..W {
            let o = ((y * W + x) * 4) as usize;
            let inside = (4..12).contains(&x) && (4..12).contains(&y);
            let want: [u8; 4] = if inside { QUAD_UNORM } else { [0, 0, 0, 255] };
            if px[o..o + 4] != want {
                bad.push(format!("{x},{y}={:?}", &px[o..o + 4]));
            }
        }
    }
    ensure!(bad.is_empty(), "{} pixels differ: {}", bad.len(), bad.iter().take(6).cloned().collect::<Vec<_>>().join(" "));
    Ok(px)
}

fn timestamps<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let pool = h.dev.create_query_pool(QueryKind::Timestamp, 4)?;
    let rb = h.readback(32)?;
    let p = fill_pipeline(h)?;
    let b = h.device_buffer(1 << 20, BufferUsage::STORAGE)?;
    h.dev.write_descriptor(&h.res, 7, View::StorageBuffer { buffer: &b, offset: 0, size: 1 << 20 });
    h.run(QueueKind::Graphics, |l| {
        l.reset_queries(&pool, 0, 2);
        l.timestamp(&pool, 0);
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([7, 1, 0, 1 << 18], [0; 4], [0.0; 4]));
        l.dispatch((1 << 18) / 64, 1, 1);
        l.timestamp(&pool, 1);
        l.resolve_queries(&pool, 0, 2, &rb, 0);
    })?;
    let out = h.read(&rb, 16);
    let t0 = u64::from_le_bytes(out[..8].try_into().unwrap());
    let t1 = u64::from_le_bytes(out[8..16].try_into().unwrap());
    ensure!(t1 >= t0 && t0 != 0, "timestamps {t0} {t1}");
    ensure!(h.dev.caps().timestamp_hz[0] > 0, "no timestamp frequency");
    // Times differ run to run: nothing to compare across backends.
    Ok(Vec::new())
}

/// What gpuprof needs of timestamps beyond one list's: a pool reset from the
/// CPU and written again (a capture reuses its chunks), the valid bits, and
/// one calibration per queue that brackets the card's stamps.
fn timestamps_reuse_calibrate<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let caps = h.dev.caps().clone();
    ensure!(caps.timestamp_bits[0] > 0, "graphics queue takes no timestamps");
    let mask = if caps.timestamp_bits[0] >= 64 { u64::MAX } else { (1u64 << caps.timestamp_bits[0]) - 1 };
    let pool = h.dev.create_query_pool(QueryKind::Timestamp, 64)?;
    let rb = h.readback(64 * 8)?;
    let mut last = 0u64;
    for round in 0..2 {
        h.dev.reset_queries_host(&pool, 32, 32);
        let before = h.dev.calibrate(QueueKind::Graphics);
        h.run(QueueKind::Graphics, |l| {
            if round == 0 {
                l.reset_queries(&pool, 0, 32);
            }
            for i in 0..4 {
                l.timestamp(&pool, 32 + i);
            }
            l.resolve_queries(&pool, 32, 4, &rb, 32 * 8);
        })?;
        let after = h.dev.calibrate(QueueKind::Graphics);
        let out = h.read(&rb, 64 * 8);
        let t: Vec<u64> = (32..36).map(|i| u64::from_le_bytes(out[i * 8..i * 8 + 8].try_into().unwrap()) & mask).collect();
        ensure!(t.windows(2).all(|w| w[1] >= w[0]) && t[0] != 0, "round {round}: stamps {t:?}");
        ensure!(t[0] >= last, "round {round}: stamps went back ({} after {last})", t[0]);
        last = t[3];
        if let (Some((g0, c0)), Some((g1, c1))) = (before, after) {
            ensure!(g0 <= t[0] && t[3] <= g1, "round {round}: stamps {t:?} outside calibrations {g0}..{g1}");
            ensure!(c1 >= c0, "round {round}: CPU clock went back");
        }
    }
    Ok(Vec::new())
}

/// A texture of DXGI `format` with `words` (4 bytes a texel) copied in.
fn words_texture<D: Device>(h: &Harness<D>, desc: &TextureDesc, words: &[u32], ends: Layout) -> Result<D::Texture> {
    let t = h.dev.create_texture(desc, Placement::Committed)?;
    let pitch = aligned_row_pitch(desc.format, desc.width);
    let mut staged = vec![0u8; (pitch * desc.height) as usize];
    for (i, w) in words.iter().enumerate() {
        let (x, y) = (i as u32 % desc.width, i as u32 / desc.width);
        staged[(y * pitch + x * 4) as usize..][..4].copy_from_slice(&w.to_le_bytes());
    }
    let up = h.upload(&staged)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::CopyDest)]);
        l.copy_buffer_to_texture(&up, BufferLayout { offset: 0, row_pitch: pitch, rows: desc.height }, &t, TexRegion::whole(desc, 0, 0));
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::CopyDest, ends)]);
    })?;
    Ok(t)
}

/// The title's R32_UINT textures read through R9G9B9E5 views (larp-gpu
/// `formatviews`): one texture made castable, its bits read as DXGI decodes
/// R9G9B9E5 (mantissa * 2^(exponent - 24)), exactly.
fn cast_view_r9g9b9e5<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (w, ht) = (16u32, 8u32);
    let bits: Vec<u32> = (0..w * ht)
        .map(|i| {
            let e = i % 32;
            let m = [0u32, 1, 0x100, 0x1ff][(i / 32) as usize % 4];
            e << 27 | ((0x1ff - m) & 0x1ff) << 18 | ((m * 7) & 0x1ff) << 9 | m
        })
        .collect();
    let mut desc = TextureDesc::d2(Format::Dxgi(42), w, ht, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    desc.casts = Casts::of(&[Format::Dxgi(67)]);
    let t = words_texture(h, &desc, &bits, Layout::ShaderResource)?;
    let p = h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_TEX, subgroup: None, label: "cs_tex" })?;
    let size = (w * ht * 32) as u64;
    let b = h.device_buffer(size, BufferUsage::STORAGE)?;
    let rb = h.readback(size)?;
    h.dev.write_descriptor(&h.res, 10, View::SampledTexture(TextureView { format: Some(Format::Dxgi(67)), ..TextureView::mips(&t, 0, 1) }));
    h.dev.write_descriptor(&h.res, 11, View::StorageBuffer { buffer: &b, offset: 0, size });
    h.dev.write_descriptor(&h.smp, 2, View::Sampler(SamplerDesc { filter: Filter::Point, address: AddressMode::Clamp }));
    h.run(QueueKind::Graphics, |l| {
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([10, 2, 11, 0], [w, ht, 0, 0], [0.0; 4]));
        l.dispatch(w / 8, ht / 8, 1);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&b, 0, &rb, 0, size);
    })?;
    let out = h.read(&rb, size as usize);
    let f = words(&out);
    for (i, t) in bits.iter().enumerate() {
        let s = 2f32.powi((t >> 27) as i32 - 24);
        let want = [t & 0x1ff, t >> 9 & 0x1ff, t >> 18 & 0x1ff].map(|m| (m as f32 * s).to_bits());
        ensure!(f[i * 8..i * 8 + 3] == want, "texel {i} ({t:#x}): load {:?} want {want:?}", &f[i * 8..i * 8 + 3]);
        ensure!(f[i * 8 + 4..i * 8 + 7] == want, "texel {i} ({t:#x}): sample {:?} want {want:?}", &f[i * 8 + 4..i * 8 + 7]);
    }
    Ok(out)
}

/// ClearUnorderedAccessViewUint on R11G11B10_FLOAT: raw low bits packed into
/// the texel, whole texture and then one rect.
fn clear_uav_uint_packed<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (w, ht) = (8u32, 8u32);
    let desc = TextureDesc::d2(Format::Dxgi(26), w, ht, TextureUsage::STORAGE | TextureUsage::SAMPLED);
    let t = h.dev.create_texture(&desc, Placement::Committed)?;
    let v = TextureView::target(&t, 0, 0);
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::UnorderedAccess)]);
        l.clear_texture(v, Layout::UnorderedAccess, ClearValue::Uint([0x3c0, 0xfff, 0x155, 9]), &[]);
        l.clear_texture(v, Layout::UnorderedAccess, ClearValue::Uint([1, 2, 3, 0]), &[Rect { x: 2, y: 3, width: 4, height: 2 }]);
    })?;
    let out = read_texture(h, &t, &desc, Layout::UnorderedAccess)?;
    let all = 0x3c0 | 0x7ff << 11 | 0x155 << 22;
    let rect = 1 | 2 << 11 | 3 << 22;
    for (i, got) in words(&out).into_iter().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        let want = if (2..6).contains(&x) && (3..5).contains(&y) { rect } else { all };
        ensure!(got == want, "({x}, {y}): {got:#x} want {want:#x}");
    }
    Ok(out)
}

/// ClearRenderTargetView on R8G8B8A8_UINT: floats saturated and truncated,
/// NaN and negatives to 0.
fn clear_rtv_integer<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let desc = TextureDesc::d2(Format::Dxgi(30), 4, 4, TextureUsage::RENDER_TARGET);
    let t = h.dev.create_texture(&desc, Placement::Committed)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::RenderTarget)]);
        l.clear_texture(TextureView::target(&t, 0, 0), Layout::RenderTarget, ClearValue::Float([300.5, 3.9, -1.0, f32::NAN]), &[]);
    })?;
    let out = read_texture(h, &t, &desc, Layout::RenderTarget)?;
    ensure!(out.chunks(4).all(|c| c == [255, 3, 0, 0]), "texels {:?}", &out[..8]);
    Ok(out)
}

/// ClearDepthStencilView on D24S8, read back plane by plane as D3D12 copies
/// them: depth as 4 bytes a texel (24 bits used), stencil as 1.
fn clear_depth_stencil<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (w, ht) = (8u32, 4u32);
    let desc = TextureDesc::d2(Format::D24UnormS8Uint, w, ht, TextureUsage::DEPTH_STENCIL);
    let t = h.dev.create_texture(&desc, Placement::Committed)?;
    let rb = h.readback(2 * 256 * ht as u64)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::DepthWrite)]);
        l.clear_texture(TextureView::target(&t, 0, 0), Layout::DepthWrite, ClearValue::DepthStencil(Some(0.25), Some(0x5a)), &[]);
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::DepthWrite, Layout::CopySource)]);
        let r = TexRegion::whole(&desc, 0, 0);
        l.copy_texture_to_buffer(&t, r, &rb, BufferLayout { offset: 0, row_pitch: 256, rows: ht });
        l.copy_texture_to_buffer(&t, TexRegion { plane: 1, ..r }, &rb, BufferLayout { offset: 256 * ht as u64, row_pitch: 256, rows: ht });
    })?;
    let raw = h.read(&rb, 2 * 256 * ht as usize);
    // Only the defined bits: the depth texel's top byte and row padding aren't.
    let mut out = Vec::new();
    for y in 0..ht as usize {
        for x in 0..w as usize {
            let d = u32::from_le_bytes(raw[y * 256 + x * 4..][..4].try_into().unwrap()) & 0xff_ffff;
            out.extend_from_slice(&d.to_le_bytes());
            out.push(raw[256 * ht as usize + y * 256 + x]);
        }
    }
    let out_ = &raw;
    for y in 0..ht as usize {
        for x in 0..w as usize {
            let d = u32::from_le_bytes(out_[y * 256 + x * 4..][..4].try_into().unwrap()) & 0xff_ffff;
            ensure!(d == 0x40_0000, "depth ({x}, {y}) = {d:#x}");
            let s = out_[256 * ht as usize + y * 256 + x];
            ensure!(s == 0x5a, "stencil ({x}, {y}) = {s:#x}");
        }
    }
    Ok(out)
}

fn ms_desc(format: Format, samples: u32) -> TextureDesc {
    TextureDesc { samples, ..TextureDesc::d2(format, 8, 8, TextureUsage::RENDER_TARGET) }
}

/// ResolveSubresource of a 4-sample RGBA8 target (vkCmdResolveImage).
fn resolve_average<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    resolve_through(h, Format::Rgba8Unorm, None)
}

/// ResolveSubresource of a typeless 4-sample target through its UNORM view
/// (a resolve attachment of a cast view).
fn resolve_cast<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    resolve_through(h, Format::Dxgi(27), Some(Format::Dxgi(28)))
}

fn resolve_through<D: Device>(h: &Harness<D>, format: Format, view: Option<Format>) -> Result<Vec<u8>> {
    let src = h.dev.create_texture(&ms_desc(format, 4), Placement::Committed)?;
    let desc = ms_desc(format, 1);
    let dst = h.dev.create_texture(&desc, Placement::Committed)?;
    let c = [51.0 / 255.0, 102.0 / 255.0, 204.0 / 255.0, 1.0];
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&src, Layout::Undefined, Layout::RenderTarget), tex_barrier::<D>(&dst, Layout::Undefined, Layout::CopyDest)]);
        let v = TextureView { format: view, ..TextureView::target(&src, 0, 0) };
        l.clear_texture(v, Layout::RenderTarget, ClearValue::Float(c), &[]);
        l.barriers(&[], &[], &[tex_barrier::<D>(&src, Layout::RenderTarget, Layout::CopySource)]);
        l.resolve_texture(v, TextureView { format: view, ..TextureView::target(&dst, 0, 0) }, ResolveMode::Average, None);
    })?;
    let out = read_texture(h, &dst, &desc, Layout::CopyDest)?;
    ensure!(out.chunks(4).all(|t| t == [51, 102, 204, 255]), "texels {:?}", &out[..8]);
    Ok(out)
}

/// The title layout (V1-abi v2): a float and a uint view, a sampler slot, an
/// embedded static sampler and a UAV slot, read and written by title slot;
/// results out by pointer. Vulkan only: other backends answer "skip".
fn title_layout<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let heap = match h.dev.create_descriptor_heap(DescriptorHeapKind::Title, 64) {
        Ok(heap) => heap,
        Err(e) => bail!("skip: {e:#}"),
    };
    let w = 8u32;
    let (tf, data) = make_texture(h, w, w, TextureUsage::SAMPLED, Layout::ShaderResource)?;
    let uwords: Vec<u32> = (0..w * w).map(|i| i.wrapping_mul(0x9e37_79b9) ^ 0x55).collect();
    let udesc = TextureDesc::d2(Format::R32Uint, w, w, TextureUsage::SAMPLED);
    let tu = words_texture(h, &udesc, &uwords, Layout::ShaderResource)?;
    let sdesc = TextureDesc::d2(Format::Rgba8Unorm, w, w, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let ts = h.dev.create_texture(&sdesc, Placement::Committed)?;
    h.dev.write_descriptor(&heap, 5, View::SampledTexture(TextureView::all(&tf)));
    h.dev.write_descriptor(&heap, 6, View::SampledTexture(TextureView::all(&tu)));
    h.dev.write_descriptor(&heap, 9, View::SampledTexture(TextureView::all(&ts)));
    h.dev.write_descriptor(&heap, 3, View::Sampler(SamplerDesc { filter: Filter::Point, address: AddressMode::Clamp }));
    let p = h.dev.create_title_compute_pipeline(
        &ComputeDesc { code: shaders::CS_TITLE, subgroup: None, label: "cs_title" },
        &[SamplerDesc { filter: Filter::Point, address: AddressMode::Wrap }],
    )?;
    let size = (w * w * 64) as u64;
    let out = h.device_buffer(size, BufferUsage::STORAGE)?;
    let rb = h.readback(size)?;
    let a = h.dev.device_address(&out);
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&ts, Layout::Undefined, Layout::UnorderedAccess)]);
        l.set_pipeline(&p);
        l.set_title_heap(&heap);
        l.push(0, &[a as u32, (a >> 32) as u32, 5, 6, 9, 3, w]);
        l.dispatch(1, 1, 1);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&out, 0, &rb, 0, size);
    })?;
    let got = h.read(&rb, size as usize);
    let f = words(&got);
    for i in 0..(w * w) as usize {
        let t = &f[i * 16..i * 16 + 16];
        for c in 0..4 {
            let want = data[i * 4 + c] as f32 / 255.0;
            ensure!((f32::from_bits(t[c]) - want).abs() < 1e-6, "texel {i}.{c}: load {}", f32::from_bits(t[c]));
            ensure!(t[8 + c] == t[c] && t[12 + c] == t[c], "texel {i}.{c}: sampled {:#x}/{:#x} != load {:#x}", t[8 + c], t[12 + c], t[c]);
        }
        ensure!(t[4] == uwords[i], "texel {i}: uint {:#x} want {:#x}", t[4], uwords[i]);
    }
    let stored = read_texture(h, &ts, &sdesc, Layout::UnorderedAccess)?;
    for i in 0..(w * w) as usize {
        let want = [data[i * 4 + 3], data[i * 4 + 2], data[i * 4 + 1], data[i * 4]];
        ensure!(stored[i * 4..i * 4 + 4] == want, "uav texel {i} = {:?}", &stored[i * 4..i * 4 + 4]);
    }
    let mut all = got;
    all.extend(stored);
    Ok(all)
}

/// larp-gpu's colour twins of depth textures (`resource::twin_texture`,
/// `host::record_twin_copy`): a depth plane copied as it is into an R32
/// typeless colour texture, and a stencil plane into an R8 typeless one, each
/// through a buffer at its copy footprint (Vulkan copies no depth aspect into
/// a colour image without VK_KHR_maintenance8; the buffer route is exact on
/// both APIs). The twins hold the planes' bits.
fn depth_twin_copy<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (w, ht) = (16u32, 8u32);
    let mut out = Vec::new();
    for (format, depth_twin) in [(Format::D32Float, Format::Dxgi(39)), (Format::D24UnormS8Uint, Format::Dxgi(39))] {
        let desc = TextureDesc::d2(format, w, ht, TextureUsage::DEPTH_STENCIL | TextureUsage::SAMPLED);
        let d = h.dev.create_texture(&desc, Placement::Committed)?;
        let colour_desc = TextureDesc::d2(depth_twin, w, ht, TextureUsage::STORAGE | TextureUsage::SAMPLED);
        let colour = h.dev.create_texture(&colour_desc, Placement::Committed)?;
        let stencil_desc = TextureDesc::d2(Format::Dxgi(60), w, ht, TextureUsage::STORAGE | TextureUsage::SAMPLED);
        let stencil = h.dev.create_texture(&stencil_desc, Placement::Committed)?;
        let through = h.device_buffer(2 * 256 * ht as u64, BufferUsage::COPY_SRC | BufferUsage::COPY_DST)?;
        let stencil_at = 256 * ht as u64;
        let v = TextureView::target(&d, 0, 0);
        h.run(QueueKind::Graphics, |l| {
            l.barriers(
                &[],
                &[],
                &[
                    tex_barrier::<D>(&d, Layout::Undefined, Layout::DepthWrite),
                    tex_barrier::<D>(&colour, Layout::Undefined, Layout::CopyDest),
                    tex_barrier::<D>(&stencil, Layout::Undefined, Layout::CopyDest),
                ],
            );
            l.clear_texture(v, Layout::DepthWrite, ClearValue::DepthStencil(Some(0.375), Some(0x21)), &[]);
            l.clear_texture(v, Layout::DepthWrite, ClearValue::DepthStencil(Some(0.8125), Some(0xc4)), &[Rect { x: 3, y: 2, width: 5, height: 4 }]);
            l.barriers(&[], &[], &[tex_barrier::<D>(&d, Layout::DepthWrite, Layout::CopySource)]);
            let r = TexRegion::whole(&desc, 0, 0);
            l.copy_texture_to_buffer(&d, r, &through, BufferLayout { offset: 0, row_pitch: 256, rows: ht });
            if format.has_stencil() {
                l.copy_texture_to_buffer(&d, TexRegion { plane: 1, ..r }, &through, BufferLayout { offset: stencil_at, row_pitch: 256, rows: ht });
            }
            l.barriers(&[uav_flush::<D>()], &[], &[]);
            l.copy_buffer_to_texture(&through, BufferLayout { offset: 0, row_pitch: 256, rows: ht }, &colour, TexRegion::whole(&colour_desc, 0, 0));
            if format.has_stencil() {
                l.copy_buffer_to_texture(&through, BufferLayout { offset: stencil_at, row_pitch: 256, rows: ht }, &stencil, TexRegion::whole(&stencil_desc, 0, 0));
            }
        })?;
        let words_out = words(&read_texture(h, &colour, &colour_desc, Layout::CopyDest)?);
        let inside = |x: u32, y: u32| (3..8).contains(&x) && (2..6).contains(&y);
        for (i, got) in words_out.iter().enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            let z = if inside(x, y) { 0.8125f32 } else { 0.375 };
            // D32: the float's bits. D24: the UNORM value in the low 24 bits
            // (the top byte is undefined on both APIs: not compared).
            let (want, mask) = if format.has_stencil() { (((z as f64) * 16777215.0).round() as u32, 0xff_ffff) } else { (z.to_bits(), u32::MAX) };
            ensure!(got & mask == want, "{format:?} twin ({x}, {y}): {got:#x} want {want:#x}");
            out.extend_from_slice(&(got & mask).to_le_bytes());
        }
        if format.has_stencil() {
            let s = read_texture(h, &stencil, &stencil_desc, Layout::CopyDest)?;
            for (i, got) in s.iter().enumerate() {
                let (x, y) = (i as u32 % w, i as u32 / w);
                let want = if inside(x, y) { 0xc4 } else { 0x21 };
                ensure!(*got == want, "stencil twin ({x}, {y}): {got:#x} want {want:#x}");
            }
            out.extend_from_slice(&s);
        }
    }
    Ok(out)
}
fn record<D: Device>(h: &Harness<D>, queue: QueueKind, f: impl FnOnce(&mut D::List)) -> Result<D::List> {
    let mut l = h.dev.create_list(queue)?;
    l.begin()?;
    f(&mut l);
    l.end()?;
    Ok(l)
}

/// A texture barrier that starts a placed texture's life over memory another
/// resource used: waits for everything before it, keeps nothing.
fn activate<D: Device>(t: &D::Texture, to: Layout) -> TextureBarrier<'_, D> {
    TextureBarrier { sync_before: Stage::ALL, ..tex_barrier::<D>(t, Layout::Undefined, to) }
}

/// Copy -> compute -> graphics -> copy, each step overwriting part of what
/// the one before left, with a second timeline on the compute -> copy edge.
/// Submitted in dependency order, all held by one host signal.
fn timeline_three_queues<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let n = 4096u32;
    let bytes = n as u64 * 4;
    let seed: Vec<u32> = (0..n).map(|i| (i ^ 0x5a5a_0000).wrapping_mul(0x0100_0193)).collect();
    let up = h.upload(&seed.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?;
    let p = fill_pipeline(h)?;
    let b = h.device_buffer(bytes, BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST)?;
    let rb = h.readback(bytes)?;
    h.dev.write_descriptor(&h.res, 60, View::StorageBuffer { buffer: &b, offset: 0, size: bytes });
    let t = h.dev.create_timeline(0)?;
    let t2 = h.dev.create_timeline(0)?;
    let fill = |l: &mut D::List, a: [u32; 4]| {
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words(a, [0; 4], [0.0; 4]));
        l.dispatch(a[3] / 64, 1, 1);
    };
    let copy_in = record(h, QueueKind::Copy, |l| l.copy_buffer(&up, 0, &b, 0, bytes))?;
    let compute = record(h, QueueKind::Compute, |l| fill(l, [60, 3, 5, n / 2]))?;
    let graphics = record(h, QueueKind::Graphics, |l| fill(l, [60, 7, 1, n / 4]))?;
    let copy_out = record(h, QueueKind::Copy, |l| {
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&b, 0, &rb, 0, bytes);
    })?;
    h.dev.submit(QueueKind::Copy, &[&copy_in], &[(&t, 1)], &[(&t, 2)])?;
    h.dev.submit(QueueKind::Compute, &[&compute], &[(&t, 2)], &[(&t, 3), (&t2, 7)])?;
    h.dev.submit(QueueKind::Graphics, &[&graphics], &[(&t, 3)], &[(&t, 4)])?;
    h.dev.submit(QueueKind::Copy, &[&copy_out], &[(&t, 4), (&t2, 7)], &[(&t, 5)])?;
    ensure!(h.dev.timeline_value(&t) == 0 && h.dev.timeline_value(&t2) == 0, "timelines moved before the host signal");
    h.dev.signal_timeline(&t, 1)?;
    ensure!(h.dev.wait_timeline(&t, 5, 20_000)?, "timeline 5 not reached");
    ensure!(h.dev.timeline_value(&t2) == 7, "second timeline at {}", h.dev.timeline_value(&t2));
    let out = h.read(&rb, bytes as usize);
    for (i, w) in words(&out).iter().enumerate() {
        let u = i as u32;
        let want = if u < n / 4 {
            u * 7 + 1
        } else if u < n / 2 {
            u * 3 + 5
        } else {
            seed[i]
        };
        ensure!(*w == want, "word {i} = {w:#x}, want {want:#x}");
    }
    Ok(out)
}

/// Two textures placed over the same heap bytes, each started with a discard
/// barrier after the other's use: A written, B uploaded, A written again.
fn alias_texture_reuse<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let n = 32u32;
    let da = TextureDesc::d2(Format::Rgba8Unorm, n, n, TextureUsage::STORAGE | TextureUsage::COPY_SRC);
    let db = TextureDesc::d2(Format::Rgba8Unorm, n, n, TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST);
    let ((sa, aa), (sb, ab)) = (h.dev.texture_footprint(&da), h.dev.texture_footprint(&db));
    ensure!(aa.is_power_of_two() && ab.is_power_of_two(), "footprint alignments {aa} {ab}");
    let heap = h.dev.create_heap(&HeapDesc { size: sa.max(sb).next_multiple_of(65536), mem: MemKind::Device, usage: HeapUse::Textures })?;
    let a = h.dev.create_texture(&da, Placement::Placed(&heap, 0))?;
    let b = h.dev.create_texture(&db, Placement::Placed(&heap, 0))?;
    let p = h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_IMG, subgroup: None, label: "cs_img" })?;
    h.dev.write_descriptor(&h.res, 61, View::StorageTexture(TextureView::target(&a, 0, 0)));
    let pitch = aligned_row_pitch(Format::Rgba8Unorm, n);
    let data = texels(n, n);
    let mut staged = vec![0u8; (pitch * n) as usize];
    for y in 0..n as usize {
        staged[y * pitch as usize..][..n as usize * 4].copy_from_slice(&data[y * n as usize * 4..][..n as usize * 4]);
    }
    let up = h.upload(&staged)?;
    let size = (pitch * n) as u64;
    let rb = h.readback(3 * size)?;
    let at = |i: u64| BufferLayout { offset: i * size, row_pitch: pitch, rows: n };
    h.run(QueueKind::Graphics, |l| {
        for (round, tag) in [(0u64, 11u32), (2, 22)] {
            l.barriers(&[uav_flush::<D>()], &[], &[activate::<D>(&a, Layout::UnorderedAccess)]);
            l.set_pipeline(&p);
            l.set_descriptor_heaps(&h.res, &h.smp);
            l.push(0, &push_words([61, tag, 0, 0], [n, n, 0, 0], [0.0; 4]));
            l.dispatch(n / 8, n / 8, 1);
            l.barriers(&[], &[], &[tex_barrier::<D>(&a, Layout::UnorderedAccess, Layout::CopySource)]);
            l.copy_texture_to_buffer(&a, TexRegion::whole(&da, 0, 0), &rb, at(round));
            if round == 0 {
                l.barriers(&[uav_flush::<D>()], &[], &[activate::<D>(&b, Layout::CopyDest)]);
                l.copy_buffer_to_texture(&up, BufferLayout { offset: 0, row_pitch: pitch, rows: n }, &b, TexRegion::whole(&db, 0, 0));
                l.barriers(&[], &[], &[tex_barrier::<D>(&b, Layout::CopyDest, Layout::CopySource)]);
                l.copy_texture_to_buffer(&b, TexRegion::whole(&db, 0, 0), &rb, at(1));
            }
        }
    })?;
    let raw = h.read(&rb, 3 * size as usize);
    let row = n as usize * 4;
    let out: Vec<u8> = (0..3 * n as usize).flat_map(|y| raw[y * pitch as usize..][..row].to_vec()).collect();
    let img = n as usize * row;
    for (k, tag) in [(0usize, 11u8), (2, 22)] {
        for y in 0..n as usize {
            for x in 0..n as usize {
                let o = k * img + (y * n as usize + x) * 4;
                ensure!(out[o..o + 4] == [x as u8, y as u8, tag, 255], "A round {k}: texel {x},{y} = {:?}", &out[o..o + 4]);
            }
        }
    }
    ensure!(out[img..2 * img] == data[..], "B differs after taking A's memory");
    Ok(out)
}

/// Two buffers over overlapping heap bytes (B is A's second half), written in
/// turn with barriers between: each sees the other's writes byte for byte.
fn alias_buffer_overlap<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let probe = BufferDesc { size: 65536, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, mem: MemKind::Device };
    let (_, align) = h.dev.buffer_footprint(&probe);
    ensure!(align.is_power_of_two(), "alignment {align}");
    let half = 65536u64.next_multiple_of(align);
    let heap = h.dev.create_heap(&HeapDesc { size: (2 * half).next_multiple_of(65536), mem: MemKind::Device, usage: HeapUse::Buffers })?;
    let a = h.dev.create_buffer(&BufferDesc { size: 2 * half, ..probe }, Placement::Placed(&heap, 0))?;
    let b = h.dev.create_buffer(&BufferDesc { size: half, ..probe }, Placement::Placed(&heap, half))?;
    h.dev.write_descriptor(&h.res, 62, View::StorageBuffer { buffer: &a, offset: 0, size: 2 * half });
    h.dev.write_descriptor(&h.res, 63, View::StorageBuffer { buffer: &b, offset: 0, size: half });
    let p = fill_pipeline(h)?;
    let nw = (half / 4) as u32;
    let rb = h.readback(3 * half)?;
    let fill = |l: &mut D::List, a: [u32; 4]| {
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words(a, [0; 4], [0.0; 4]));
        l.dispatch(a[3].div_ceil(64), 1, 1);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
    };
    h.run(QueueKind::Graphics, |l| {
        fill(l, [62, 0x9e37_79b9, 3, 2 * nw]);
        l.copy_buffer(&b, 0, &rb, 0, half);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        fill(l, [63, 5, 0x1234, nw]);
        l.copy_buffer(&a, 0, &rb, half, 2 * half);
    })?;
    let out = h.read(&rb, 3 * half as usize);
    let f1 = |i: u32| i.wrapping_mul(0x9e37_79b9).wrapping_add(3);
    for (i, w) in words(&out).iter().enumerate() {
        let i = i as u32;
        let want = if i < nw {
            f1(nw + i)
        } else if i < 2 * nw {
            f1(i - nw)
        } else {
            (i - 2 * nw) * 5 + 0x1234
        };
        ensure!(*w == want, "word {i} = {w:#x}, want {want:#x}");
    }
    // Only the first 64 KiB halves when the alignment is above 64 KiB.
    Ok(if half == 65536 { out } else { Vec::new() })
}

/// Bind two pages, fill them, unbind one and bind its memory at another page:
/// the data moves with the memory. Where the device reads unbound pages as
/// zero (residencyNonResidentStrict, D3D12 tiled tier 2) the unbound pages,
/// one of them written while unbound, read zero; elsewhere they are not read.
fn sparse_unbind_reads<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let caps = h.dev.caps();
    if !caps.sparse_buffers {
        bail!("no sparse buffers");
    }
    let strict = caps.sparse_unbound_zero;
    let g = caps.sparse_granule;
    ensure!(g.is_power_of_two() && g >= 4096, "granule {g:#x}");
    let desc = BufferDesc { size: 4 * g, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST, mem: MemKind::Device };
    let r = h.dev.create_buffer(&desc, Placement::Reserved)?;
    let heap = h.dev.create_heap(&HeapDesc { size: 2 * g, mem: MemKind::Device, usage: HeapUse::Buffers })?;
    let v = h.fence_value();
    h.dev.bind_sparse(
        QueueKind::Graphics,
        &r,
        &[SparseBind { offset: 0, size: g, memory: Some((&heap, 0)) }, SparseBind { offset: g, size: g, memory: Some((&heap, g)) }],
        &[],
        &[(&h.tl, v)],
    )?;
    ensure!(h.dev.wait_timeline(&h.tl, v, 20_000)?, "bind not done");
    let gs = g as usize;
    let pattern: Vec<u8> = (0..2 * gs).map(|i| ((i % gs) * 11 + (i / gs) * 29 + ((i % gs) >> 8)) as u8).collect();
    let up = h.upload(&pattern)?;
    h.run(QueueKind::Graphics, |l| l.copy_buffer(&up, 0, &r, 0, 2 * g))?;
    let v1 = h.fence_value();
    h.dev.bind_sparse(QueueKind::Graphics, &r, &[SparseBind { offset: 0, size: g, memory: None }], &[], &[(&h.tl, v1)])?;
    let v2 = h.fence_value();
    h.dev.bind_sparse(QueueKind::Graphics, &r, &[SparseBind { offset: 2 * g, size: g, memory: Some((&heap, 0)) }], &[(&h.tl, v1)], &[(&h.tl, v2)])?;
    ensure!(h.dev.wait_timeline(&h.tl, v2, 20_000)?, "rebind not done");
    let rb = h.readback(4 * g)?;
    h.run(QueueKind::Graphics, |l| {
        if strict {
            l.copy_buffer(&up, 0, &r, 3 * g, g);
            l.barriers(&[uav_flush::<D>()], &[], &[]);
            l.copy_buffer(&r, 0, &rb, 0, 4 * g);
        } else {
            l.copy_buffer(&r, g, &rb, g, 2 * g);
        }
    })?;
    let out = h.read(&rb, 4 * gs);
    ensure!(out[gs..2 * gs] == pattern[gs..], "page 1 (still bound) differs");
    ensure!(out[2 * gs..3 * gs] == pattern[..gs], "page 2 (page 0's memory, rebound) differs");
    if strict {
        ensure!(out[..gs].iter().all(|&b| b == 0), "unbound page 0 does not read zero");
        ensure!(out[3 * gs..].iter().all(|&b| b == 0), "page 3, written while unbound, does not read zero");
    }
    // The first 4 KiB of each page, unbound ones zero either way: the same
    // bytes whatever the granule and strictness.
    let mut keep = Vec::with_capacity(4 * 4096);
    for p in 0..4 {
        if !strict && (p == 0 || p == 3) {
            keep.extend([0u8; 4096]);
        } else {
            keep.extend(&out[p * gs..p * gs + 4096]);
        }
    }
    Ok(keep)
}

/// One slot number rewritten through every resource kind between
/// submissions (storage buffer, storage texture, sampled texture, storage
/// buffer again): each shader reaches what the last write put there, as on
/// D3D12's single heap, though Vulkan keeps one array per kind (V1 3a).
fn descriptor_slot_kinds<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    const S: u32 = 64;
    let n = 16u32;
    let fill = fill_pipeline(h)?;
    let img = h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_IMG, subgroup: None, label: "cs_img" })?;
    let tex = h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_TEX, subgroup: None, label: "cs_tex" })?;
    let desc = TextureDesc::d2(Format::Rgba8Unorm, n, n, TextureUsage::STORAGE | TextureUsage::SAMPLED);
    let t = h.dev.create_texture(&desc, Placement::Committed)?;
    let sb = h.device_buffer(1024, BufferUsage::STORAGE | BufferUsage::COPY_SRC)?;
    let size = (n * n * 32) as u64;
    let ob = h.device_buffer(size, BufferUsage::STORAGE | BufferUsage::COPY_SRC)?;
    let rb = h.readback(size + 1024)?;
    h.dev.write_descriptor(&h.res, 65, View::StorageBuffer { buffer: &ob, offset: 0, size });
    h.dev.write_descriptor(&h.smp, 5, View::Sampler(SamplerDesc { filter: Filter::Point, address: AddressMode::Clamp }));
    let dispatch = |l: &mut D::List, p: &D::Pipeline, a: [u32; 4], b: [u32; 4], groups: (u32, u32)| {
        l.set_pipeline(p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words(a, b, [0.0; 4]));
        l.dispatch(groups.0, groups.1, 1);
    };
    h.dev.write_descriptor(&h.res, S, View::StorageBuffer { buffer: &sb, offset: 0, size: 1024 });
    h.run(QueueKind::Graphics, |l| dispatch(l, &fill, [S, 13, 9, 256], [0; 4], (4, 1)))?;
    h.dev.write_descriptor(&h.res, S, View::StorageTexture(TextureView::target(&t, 0, 0)));
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[uav_flush::<D>()], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::UnorderedAccess)]);
        dispatch(l, &img, [S, 99, 0, 0], [n, n, 0, 0], (n / 8, n / 8));
    })?;
    h.dev.write_descriptor(&h.res, S, View::SampledTexture(TextureView::mips(&t, 0, 1)));
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::UnorderedAccess, Layout::ShaderResource)]);
        dispatch(l, &tex, [S, 5, 65, 0], [n, n, 0, 0], (n / 8, n / 8));
    })?;
    h.dev.write_descriptor(&h.res, S, View::StorageBuffer { buffer: &sb, offset: 0, size: 1024 });
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        dispatch(l, &fill, [S, 1, 0x40, 64], [0; 4], (1, 1));
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_buffer(&ob, 0, &rb, 0, size);
        l.copy_buffer(&sb, 0, &rb, size, 1024);
    })?;
    let out = h.read(&rb, size as usize + 1024);
    let f = words(&out);
    for y in 0..n {
        for x in 0..n {
            let i = (y * n + x) as usize;
            let want = [x, y, 99, 255].map(|c| c as f32 / 255.0);
            for c in 0..4 {
                let (load, smp) = (f32::from_bits(f[i * 8 + c]), f32::from_bits(f[i * 8 + 4 + c]));
                ensure!((load - want[c]).abs() < 1e-6, "texel {x},{y}.{c}: load {load} want {}", want[c]);
                ensure!(load.to_bits() == smp.to_bits(), "texel {x},{y}.{c}: sample {smp} != load {load}");
            }
        }
    }
    for (i, w) in f[(size / 4) as usize..].iter().enumerate() {
        let i = i as u32;
        let want = if i < 64 { i + 0x40 } else { i * 13 + 9 };
        ensure!(*w == want, "buffer word {i} = {w}, want {want}");
    }
    Ok(out)
}

/// draw_indirect_count with a GPU-written count: under max (2 of 4), over
/// max (9, clamped to 3) and zero. Draw k of a call draws triangles 0..=k
/// from the call's push offset, so only the count decides what shows.
/// Skewed triangles, never axis-aligned rects (lavapipe's rect fast path).
fn draw_indirect_count<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    const N: u32 = 48;
    let cell = 16.0f32;
    let shape = [[1.7f32, 2.3], [14.2, 4.9], [5.1, 14.6]];
    let ndc = |px: f32, py: f32| [px / N as f32 * 2.0 - 1.0, 1.0 - py / N as f32 * 2.0, 0.5, 1.0];
    let mut verts = Vec::new();
    for k in 0..12u32 {
        for [sx, sy] in shape {
            verts.push(if k < 9 { ndc((k % 3) as f32 * cell + sx, (k / 3) as f32 * cell + sy) } else { [4.0, 4.0, 0.5, 1.0] });
        }
    }
    let _vb = vertex_buffer(h, &verts, 66)?;
    let mut args = Vec::new();
    for r in 0..4u32 {
        args.extend([3 * (r + 1), 1, 0, 0, 0xdead_0000 + r, 0, 0, 0]);
    }
    let up = h.upload(&args.iter().chain(&[0u32; 4]).flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?;
    let ab = h.device_buffer(128, BufferUsage::INDIRECT | BufferUsage::COPY_DST)?;
    let cb = h.device_buffer(16, BufferUsage::INDIRECT | BufferUsage::STORAGE | BufferUsage::COPY_DST)?;
    h.dev.write_descriptor(&h.res, 67, View::StorageBuffer { buffer: &cb, offset: 0, size: 16 });
    let fill = fill_pipeline(h)?;
    let p = color_pipeline(h, Cull::None, None)?;
    let desc = TextureDesc::d2(Format::Rgba8Unorm, N, N, TextureUsage::RENDER_TARGET);
    let rt = h.dev.create_texture(&desc, Placement::Committed)?;
    let (red, green, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
    h.run(QueueKind::Graphics, |l| {
        l.copy_buffer(&up, 0, &ab, 0, 128);
        l.copy_buffer(&up, 128, &cb, 0, 16);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.set_pipeline(&fill);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([67, 7, 2, 2], [0; 4], [0.0; 4]));
        l.dispatch(1, 1, 1);
        l.barriers(&[uav_flush::<D>()], &[], &[tex_barrier::<D>(&rt, Layout::Undefined, Layout::RenderTarget)]);
        l.begin_render(&RenderDesc {
            colors: &[RenderTarget { view: TextureView::target(&rt, 0, 0), load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), store: true }],
            depth: None,
            width: N,
            height: N,
            shading_rate_image: None,
        });
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        viewport::<D>(l, N);
        for (first, color, count_at, max) in [(0u32, red, 0u64, 4u32), (12, green, 4, 3), (24, blue, 8, 4)] {
            l.push(0, &push_words([66, first, 0, 0], [0; 4], color));
            l.draw_indirect_count(&ab, 0, max, 32, Some(IndirectCount { buffer: &cb, offset: count_at }));
        }
        l.end_render();
    })?;
    let px = read_texture(h, &rt, &desc, Layout::RenderTarget)?;
    let (r, g, k) = ([255u8, 0, 0, 255], [0u8, 255, 0, 255], [0u8, 0, 0, 255]);
    let want = [r, r, k, k, g, g, g, k, k];
    let (cx, cy) = (shape.iter().map(|v| v[0]).sum::<f32>() / 3.0, shape.iter().map(|v| v[1]).sum::<f32>() / 3.0);
    for (t, w) in want.iter().enumerate() {
        let x = (t % 3) as u32 * 16 + cx as u32;
        let y = (t / 3) as u32 * 16 + cy as u32;
        let o = ((y * N + x) * 4) as usize;
        ensure!(px[o..o + 4] == *w, "triangle {t}: centre {x},{y} = {:?}, want {w:?}", &px[o..o + 4]);
    }
    ensure!(px.chunks_exact(4).all(|c| c == r || c == g || c == k), "a pixel neither cleared, red nor green");
    Ok(px)
}

/// Timestamps written on every queue that takes them (copy and compute
/// included), resolved later on the graphics queue next to bytes the resolve
/// must leave alone. Stamps vary run to run; only those bytes are compared.
fn timestamps_queues<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let caps = h.dev.caps().clone();
    let pool = h.dev.create_query_pool(QueryKind::Timestamp, 6)?;
    h.dev.reset_queries_host(&pool, 0, 6);
    let p = fill_pipeline(h)?;
    let sb = h.device_buffer(1 << 16, BufferUsage::STORAGE | BufferUsage::COPY_DST)?;
    let cb = h.device_buffer(1 << 16, BufferUsage::COPY_SRC)?;
    h.dev.write_descriptor(&h.res, 68, View::StorageBuffer { buffer: &sb, offset: 0, size: 1 << 16 });
    let queues: Vec<(usize, QueueKind)> = QueueKind::ALL.into_iter().enumerate().filter(|(i, _)| caps.timestamp_bits[*i] > 0).collect();
    ensure!(queues.iter().any(|(_, q)| *q == QueueKind::Graphics), "graphics queue takes no timestamps");
    for &(i, q) in &queues {
        let first = 2 * i as u32;
        h.run(q, |l| {
            l.timestamp(&pool, first);
            if q == QueueKind::Copy {
                l.copy_buffer(&cb, 0, &sb, 0, 1 << 16);
            } else {
                l.set_pipeline(&p);
                l.set_descriptor_heaps(&h.res, &h.smp);
                l.push(0, &push_words([68, 1, 0, 1 << 14], [0; 4], [0.0; 4]));
                l.dispatch((1 << 14) / 64, 1, 1);
            }
            l.timestamp(&pool, first + 1);
        })?;
    }
    let sentinel: Vec<u8> = (0..64u32).map(|i| (0xa5 ^ (i * 7)) as u8).collect();
    let up = h.upload(&sentinel)?;
    let rb = h.readback(64)?;
    h.run(QueueKind::Graphics, |l| {
        l.copy_buffer(&up, 0, &rb, 0, 64);
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        for &(i, _) in &queues {
            l.resolve_queries(&pool, 2 * i as u32, 2, &rb, 8 + 16 * i as u64);
        }
    })?;
    let out = h.read(&rb, 64);
    for i in 0..3 {
        let at = 8 + 16 * i;
        if let Some(&(_, q)) = queues.iter().find(|(j, _)| *j == i) {
            let bits = caps.timestamp_bits[i];
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            let t0 = u64::from_le_bytes(out[at..at + 8].try_into().unwrap()) & mask;
            let t1 = u64::from_le_bytes(out[at + 8..at + 16].try_into().unwrap()) & mask;
            ensure!(t0 != 0 && t1 >= t0, "{q:?}: stamps {t0} {t1}");
        } else {
            ensure!(out[at..at + 16] == sentinel[at..at + 16], "queue {i}: unresolved bytes changed");
        }
    }
    ensure!(out[..8] == sentinel[..8] && out[56..] == sentinel[56..], "resolve wrote outside its range");
    Ok([&out[..8], &out[56..]].concat())
}

/// Sub-rectangles between textures of different sizes and into a second mip,
/// a buffer->texture copy from a 512-aligned offset with a wide row pitch,
/// and a texture->buffer readback of an offset box: every footprint the
/// lanes build by hand.
fn copy_texture_regions<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let (src, sdata) = make_texture(h, 40, 24, TextureUsage::SAMPLED, Layout::CopySource)?;
    let desc = TextureDesc { mips: 2, ..TextureDesc::d2(Format::Rgba8Unorm, 64, 32, TextureUsage::SAMPLED) };
    let dst = h.dev.create_texture(&desc, Placement::Committed)?;
    let dims = [(64usize, 32usize), (32, 16)];
    let mut img: Vec<Vec<u8>> = dims
        .iter()
        .enumerate()
        .map(|(m, &(w, ht))| (0..ht).flat_map(|y| (0..w).flat_map(move |x| [(x * 3) as u8, (y * 5) as u8, 0x30 + m as u8 * 0x40, 0xff - x as u8])).collect())
        .collect();
    let patch: Vec<u8> = (0..5usize).flat_map(|y| (0..11usize).flat_map(move |x| [0xd0 ^ x as u8, 0x11 * y as u8, (x + y) as u8, 0x7f])).collect();
    let (d_at, d_pitch) = (13312usize, 512usize);
    let mut staged = vec![0u8; d_at + d_pitch * 5];
    staged[..8192].copy_from_slice(&img[0]);
    for y in 0..16 {
        staged[8192 + y * 256..][..128].copy_from_slice(&img[1][y * 128..][..128]);
    }
    for y in 0..5 {
        staged[d_at + y * d_pitch..][..44].copy_from_slice(&patch[y * 44..][..44]);
    }
    let up = h.upload(&staged)?;
    let region = |mip, x, y, width, height| TexRegion { plane: 0, mip, layer: 0, x, y, z: 0, width, height, depth: 1 };
    let b_src = region(0, 5, 3, 17, 9);
    let b_dst = region(0, 30, 20, 17, 9);
    let c_src = region(0, 0, 10, 13, 7);
    let c_dst = region(1, 19, 9, 13, 7);
    let d_dst = region(0, 2, 25, 11, 5);
    let sub = region(0, 29, 19, 19, 11);
    let rb = h.readback(12288 + 256 * 11)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&dst, Layout::Undefined, Layout::CopyDest)]);
        l.copy_buffer_to_texture(&up, BufferLayout { offset: 0, row_pitch: 256, rows: 32 }, &dst, TexRegion::whole(&desc, 0, 0));
        l.copy_buffer_to_texture(&up, BufferLayout { offset: 8192, row_pitch: 256, rows: 16 }, &dst, TexRegion::whole(&desc, 1, 0));
        l.barriers(&[uav_flush::<D>()], &[], &[]);
        l.copy_texture(&src, b_src, &dst, b_dst);
        l.copy_texture(&src, c_src, &dst, c_dst);
        l.copy_buffer_to_texture(&up, BufferLayout { offset: d_at as u64, row_pitch: d_pitch as u32, rows: 5 }, &dst, d_dst);
        l.barriers(&[], &[], &[tex_barrier::<D>(&dst, Layout::CopyDest, Layout::CopySource)]);
        l.copy_texture_to_buffer(&dst, TexRegion::whole(&desc, 0, 0), &rb, BufferLayout { offset: 0, row_pitch: 256, rows: 32 });
        l.copy_texture_to_buffer(&dst, TexRegion::whole(&desc, 1, 0), &rb, BufferLayout { offset: 8192, row_pitch: 256, rows: 16 });
        l.copy_texture_to_buffer(&dst, sub, &rb, BufferLayout { offset: 12288, row_pitch: 256, rows: 11 });
    })?;
    let put = |img: &mut Vec<u8>, w: usize, r: TexRegion, get: &dyn Fn(usize, usize) -> [u8; 4]| {
        for y in 0..r.height as usize {
            for x in 0..r.width as usize {
                let o = ((r.y as usize + y) * w + r.x as usize + x) * 4;
                img[o..o + 4].copy_from_slice(&get(x, y));
            }
        }
    };
    let texel = |data: &[u8], w: usize, x: usize, y: usize| -> [u8; 4] { data[(y * w + x) * 4..][..4].try_into().unwrap() };
    put(&mut img[0], 64, b_dst, &|x, y| texel(&sdata, 40, b_src.x as usize + x, b_src.y as usize + y));
    put(&mut img[1], 32, c_dst, &|x, y| texel(&sdata, 40, c_src.x as usize + x, c_src.y as usize + y));
    put(&mut img[0], 64, d_dst, &|x, y| texel(&patch, 11, x, y));
    let raw = h.read(&rb, 12288 + 256 * 11);
    let rows = |at: usize, n: usize, row: usize| -> Vec<u8> { (0..n).flat_map(|y| raw[at + y * 256..][..row].to_vec()).collect() };
    let (m0, m1, s) = (rows(0, 32, 256), rows(8192, 16, 128), rows(12288, 11, 19 * 4));
    let i0 = &img[0];
    let want_s: Vec<u8> = (0..11).flat_map(|y| (0..19).flat_map(move |x| texel(i0, 64, 29 + x, 19 + y))).collect();
    for (name, got, want) in [("mip 0", &m0, &img[0]), ("mip 1", &m1, &img[1]), ("box", &s, &want_s)] {
        if let Some(i) = got.iter().zip(want.iter()).position(|(a, b)| a != b) {
            bail!("{name}: byte {i} (texel {}) = {}, want {}", i / 4, got[i], want[i]);
        }
    }
    Ok([m0, m1, s].concat())
}

/// An occlusion query around the quad (64 pixels) and one around nothing,
/// resolved: D3D12's OCCLUSION counts samples exactly; so does Vulkan with
/// occlusionQueryPrecise, else it only says zero or not.
fn occlusion<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let skew = 0.04;
    let corners = [[-0.5, -0.5, 0.5, 1.0], [-0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0], [0.5, -0.5 - skew, 0.5, 1.0]];
    let mut verts = corners.to_vec();
    verts.extend([0usize, 1, 2, 0, 2, 3].map(|i| corners[i]));
    let _vb = vertex_buffer(h, &verts, 22)?;
    let p = color_pipeline(h, Cull::None, None)?;
    let desc = TextureDesc::d2(Format::Rgba8Unorm, W, W, TextureUsage::RENDER_TARGET);
    let rt = h.dev.create_texture(&desc, Placement::Committed)?;
    let pool = h.dev.create_query_pool(QueryKind::Occlusion, 2)?;
    let rb = h.readback(16)?;
    h.run(QueueKind::Graphics, |l| {
        l.reset_queries(&pool, 0, 2);
        l.barriers(&[], &[], &[tex_barrier::<D>(&rt, Layout::Undefined, Layout::RenderTarget)]);
        l.begin_render(&RenderDesc {
            colors: &[RenderTarget { view: TextureView::target(&rt, 0, 0), load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), store: true }],
            depth: None,
            width: W,
            height: W,
            shading_rate_image: None,
        });
        l.set_pipeline(&p);
        l.set_descriptor_heaps(&h.res, &h.smp);
        l.push(0, &push_words([22, 0, 0, 0], [0; 4], QUAD_COLOR));
        viewport::<D>(l, W);
        l.push(4, &[4]);
        l.begin_query(&pool, 0);
        l.draw(6, 1, 0, 0);
        l.end_query(&pool, 0);
        l.begin_query(&pool, 1);
        l.end_query(&pool, 1);
        l.end_render();
        l.resolve_queries(&pool, 0, 2, &rb, 0);
    })?;
    let out = h.read(&rb, 16);
    let n = [0, 1].map(|i| u64::from_le_bytes(out[i * 8..i * 8 + 8].try_into().unwrap()));
    ensure!(n[1] == 0, "empty query counted {}", n[1]);
    if h.dev.caps().occlusion_precise {
        ensure!(n[0] == 64, "quad counted {} samples, not 64", n[0]);
    } else {
        ensure!(n[0] > 0, "quad counted none");
    }
    Ok(out)
}

/// Variable rate shading (D3D12 tier 2 / VK_KHR_fragment_shading_rate): a
/// full-target quad whose colour is its fragment position, three ways: the
/// list's rate 2x2; a rate image (left half of the tiles 2x2, right half 1x1)
/// that overrides the list's 1x1; and 1x1. Each 2x2 block is one colour where
/// the rate is 2x2, and neighbours differ where it is 1x1. Nothing to check
/// without VRS (the bytes are then empty, on every backend).
fn vrs<D: Device>(h: &Harness<D>) -> Result<Vec<u8>> {
    let Some(caps) = h.dev.caps().vrs else { return Ok(Vec::new()) };
    const S: u32 = 64;
    let tile = caps.tile.max(1);
    ensure!(!caps.image || S % (2 * tile) == 0, "tile {tile} does not divide the {S}-pixel target in halves");
    let quad = [[-1.0, -1.0, 0.5, 1.0], [-1.0, 3.0, 0.5, 1.0], [3.0, -1.0, 0.5, 1.0]];
    let _vb = vertex_buffer(h, &quad, 23)?;
    let p = h.dev.create_graphics_pipeline(&GraphicsDesc {
        vs: shaders::VS_PULL,
        ps: Some(shaders::PS_POS),
        topology: Topology::TriangleList,
        cull: Cull::None,
        front_ccw: false,
        depth_clip: true,
        targets: &[ColorTarget { format: Format::Rgba8Unorm, blend: None, write_mask: 0xf }],
        depth: None,
        label: "vrs",
    })?;
    // The rate image: one R8 texel per tile, left half 2x2, right half 1x1.
    let (iw, ih) = (S / tile, S / tile);
    let img_desc = TextureDesc::d2(Format::R8Uint, iw, ih, TextureUsage::SHADING_RATE | TextureUsage::COPY_DST);
    let img = if caps.image {
        let t = h.dev.create_texture(&img_desc, Placement::Committed)?;
        let pitch = aligned_row_pitch(Format::R8Uint, iw);
        let mut staged = vec![0u8; (pitch * ih) as usize];
        for y in 0..ih as usize {
            for x in 0..iw as usize {
                staged[y * pitch as usize + x] = if (x as u32) < iw / 2 { ShadingRate::R2X2.0 } else { ShadingRate::R1X1.0 };
            }
        }
        let up = h.upload(&staged)?;
        h.run(QueueKind::Graphics, |l| {
            l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::CopyDest)]);
            l.copy_buffer_to_texture(&up, BufferLayout { offset: 0, row_pitch: pitch, rows: ih }, &t, TexRegion::whole(&img_desc, 0, 0));
            l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::CopyDest, Layout::ShadingRate)]);
        })?;
        Some(t)
    } else {
        None
    };
    let mut out = Vec::new();
    for mode in 0..3 {
        if mode == 1 && img.is_none() {
            continue;
        }
        let desc = TextureDesc::d2(Format::Rgba8Unorm, S, S, TextureUsage::RENDER_TARGET);
        let rt = h.dev.create_texture(&desc, Placement::Committed)?;
        h.run(QueueKind::Graphics, |l| {
            l.barriers(&[], &[], &[tex_barrier::<D>(&rt, Layout::Undefined, Layout::RenderTarget)]);
            l.begin_render(&RenderDesc {
                colors: &[RenderTarget { view: TextureView::target(&rt, 0, 0), load: LoadOp::Clear([0.0; 4]), store: true }],
                depth: None,
                width: S,
                height: S,
                shading_rate_image: if mode == 1 { img.as_ref() } else { None },
            });
            l.set_pipeline(&p);
            l.set_descriptor_heaps(&h.res, &h.smp);
            l.push(0, &push_words([23, 0, 0, 0], [0; 4], [0.0, 0.0, 0.25, 1.0]));
            viewport::<D>(l, S);
            match mode {
                0 => l.set_shading_rate(ShadingRate::R2X2, [ShadingCombiner::Passthrough; 2]),
                1 => l.set_shading_rate(ShadingRate::R1X1, [ShadingCombiner::Passthrough, ShadingCombiner::Override]),
                _ => l.set_shading_rate(ShadingRate::R1X1, [ShadingCombiner::Passthrough; 2]),
            }
            l.draw(3, 1, 0, 0);
            l.end_render();
        })?;
        let px = read_texture(h, &rt, &desc, Layout::RenderTarget)?;
        let at = |x: u32, y: u32| &px[((y * S + x) * 4) as usize..][..4];
        for by in (0..S).step_by(2) {
            for bx in (0..S).step_by(2) {
                let coarse = mode == 0 || (mode == 1 && bx < S / 2);
                let same = at(bx, by) == at(bx + 1, by) && at(bx, by) == at(bx, by + 1) && at(bx, by) == at(bx + 1, by + 1);
                ensure!(same == coarse, "mode {mode}: block at {bx},{by} {} one colour", if coarse { "is not" } else { "is" });
            }
        }
        out.extend(px);
    }
    Ok(out)
}
