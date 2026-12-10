//! P5 memory services on a real Vulkan device (lavapipe on the boats and
//! cloud machines; the 5070 Ti through HOME-3062's batch). No shaders: every
//! check moves bytes with copies and compares them on the CPU.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, ensure};
use larp_rhi::vk::VkDevice;
use larp_rhi::{BufferUsage, CommandList, Device, QueueKind};
use larp_rhi_mem::copy_sender::{BufferCopy, CopySender, plan};
use larp_rhi_mem::pool::{Kind, Pools, STEP};
use larp_rhi_mem::sparse::{Class, IDLE_US, SparseSet};
use larp_rhi_mem::{HOST_USAGE, Memory, ReadBack, Shadow};

type D = VkDevice;

fn device() -> Arc<D> {
    let options = larp_rhi::vk::Options {
        validation: std::env::var_os("LARP_VK_VALIDATION").is_some(),
        ..Default::default()
    };
    Arc::new(VkDevice::new(&options).expect("Vulkan device"))
}

fn pattern(n: usize, seed: u32) -> Vec<u8> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 13) as u8)
        .collect()
}

fn fill(p: *mut u8, bytes: &[u8]) {
    // SAFETY: tests write inside mappings they made of at least that size.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
}

fn read(p: *mut u8, n: usize) -> Vec<u8> {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
}

/// Records one list, submits it waiting on `waits`, signals and waits.
fn run(
    dev: &D,
    tl: &<D as Device>::Timeline,
    v: u64,
    waits: &[(&<D as Device>::Timeline, u64)],
    record: impl FnOnce(&mut <D as Device>::List),
) -> Result<()> {
    let mut l = dev.create_list(QueueKind::Graphics)?;
    l.begin()?;
    record(&mut l);
    l.end()?;
    dev.submit(QueueKind::Graphics, &[&l], waits, &[(tl, v)])?;
    ensure!(dev.wait_timeline(tl, v, 20_000)?, "value {v} not reached");
    Ok(())
}

#[test]
fn placed_buffers_round_trip_and_do_not_overlap() -> Result<()> {
    let dev = device();
    let mem = Memory::with_pools(Pools::with_sizes(dev.clone(), 8 * STEP, 4 * STEP));
    let tl = dev.create_timeline(0)?;
    let n = (STEP + 4096) as usize;
    let a_bytes = pattern(n, 1);
    let b_bytes = pattern(n, 2);
    let up_a = mem.upload(n as u64)?;
    let up_b = mem.upload(n as u64)?;
    ensure!(up_a.pooled() && up_b.pooled(), "upload buffers not placed");
    fill(up_a.mapped().context("map")?, &a_bytes);
    fill(up_b.mapped().context("map")?, &b_bytes);
    let card_a = mem.card_scratch(n as u64, HOST_USAGE)?;
    let card_b = mem.card_scratch(n as u64, HOST_USAGE)?;
    ensure!(
        card_a.pooled() && card_b.pooled(),
        "card buffers not placed"
    );
    let back = mem.readback(2 * n as u64)?;
    run(&dev, &tl, 1, &[], |l| {
        l.copy_buffer(up_a.buffer(), 0, card_a.buffer(), 0, n as u64);
        l.copy_buffer(up_b.buffer(), 0, card_b.buffer(), 0, n as u64);
        l.barriers(&[all_copies()], &[], &[]);
        l.copy_buffer(card_a.buffer(), 0, back.buffer(), 0, n as u64);
        l.copy_buffer(card_b.buffer(), 0, back.buffer(), n as u64, n as u64);
    })?;
    let out = read(back.mapped().context("map")?, 2 * n);
    ensure!(out[..n] == a_bytes[..], "first placed buffer differs");
    ensure!(out[n..] == b_bytes[..], "second placed buffer differs");
    let c = mem.pools.counts();
    ensure!(
        c.heaps[Kind::Card as usize] == 1 && c.heaps[Kind::Upload as usize] == 1,
        "heaps {c:?}"
    );
    Ok(())
}

fn all_copies() -> larp_rhi::GlobalBarrier {
    use larp_rhi::{Access, Stage};
    larp_rhi::GlobalBarrier {
        sync_before: Stage::COPY,
        sync_after: Stage::COPY,
        access_before: Access::COPY_DEST,
        access_after: Access::COPY_SOURCE,
    }
}

#[test]
fn pools_fill_the_fullest_heap_and_keep_one_spare() -> Result<()> {
    let dev = device();
    let pools = Pools::with_sizes(dev.clone(), 4 * STEP, 2 * STEP);
    let mut held = Vec::new();
    for _ in 0..4 {
        held.push(
            pools
                .buffer(Kind::Card, STEP, BufferUsage::COPY_DST)
                .context("piece")?,
        );
    }
    ensure!(
        pools.counts().heaps[0] == 1,
        "4 pieces should fill one heap: {:?}",
        pools.counts()
    );
    held.push(
        pools
            .buffer(Kind::Card, 2 * STEP, BufferUsage::COPY_DST)
            .context("piece")?,
    );
    ensure!(pools.counts().heaps[0] == 2, "{:?}", pools.counts());
    // Free one piece of the first heap: the next small piece goes to the
    // fuller heap with room (the first, 1 free) rather than the second (2 free).
    let (n0, at0) = held[1].place();
    held.remove(1);
    let again = pools
        .buffer(Kind::Card, STEP, BufferUsage::COPY_DST)
        .context("piece")?;
    ensure!(
        again.place() == (n0, at0),
        "reused {:?}, want {:?}",
        again.place(),
        (n0, at0)
    );
    held.push(again);
    // Everything back: one heap stays as the spare, the other is released.
    held.clear();
    let c = pools.counts();
    ensure!(c.heaps[0] == 1 && c.heaps_released == 1, "{c:?}");
    ensure!(
        pools
            .buffer(Kind::Card, 8 * STEP, BufferUsage::COPY_DST)
            .is_none(),
        "larger than MOST must commit"
    );
    Ok(())
}

#[test]
fn shared_buffers_are_zeroed_and_shadows_round_trip() -> Result<()> {
    let dev = device();
    let mem = Memory::new(dev.clone());
    let tl = dev.create_timeline(0)?;
    // Dirty a shared piece, give it back, then a committed shared buffer
    // must still read as zero (D3D12's committed-memory promise).
    {
        let s = mem.shared_scratch(STEP)?;
        fill(s.mapped().context("map")?, &pattern(STEP as usize, 9));
    }
    let z = mem.shared_buffer(STEP)?;
    ensure!(
        read(z.mapped().context("map")?, STEP as usize)
            .iter()
            .all(|&b| b == 0),
        "shared buffer not zeroed"
    );

    let size = 3 * STEP;
    let shadow = Shadow::new(&mem, 0x1_2340_0000, size)?;
    ensure!(
        shadow.gpu != 0 && shadow.address_of(0x1_2340_0010) == Some(shadow.gpu + 0x10),
        "addresses"
    );
    let title = pattern(size as usize, 5);
    shadow.write(0, &title);
    // The card copies the shadow into card memory and back into its second
    // half: the write-back path of a shadow the card wrote.
    let card = mem.card_scratch(size, HOST_USAGE)?;
    run(&dev, &tl, 1, &[], |l| {
        l.copy_buffer(shadow.buffer.buffer(), 0, card.buffer(), 0, size);
        l.barriers(&[all_copies()], &[], &[]);
        l.copy_buffer(card.buffer(), 0, shadow.buffer.buffer(), STEP, STEP);
    })?;
    let mut got = vec![0; STEP as usize];
    shadow.read(STEP, &mut got);
    ensure!(
        got[..] == title[..STEP as usize],
        "shadow write-back differs"
    );

    let rb = ReadBack {
        buffer: mem.readback(size)?,
        size,
        value: 2,
    };
    ensure!(rb.bytes(&dev, &tl).is_none(), "read-back early");
    run(&dev, &tl, 2, &[], |l| {
        l.copy_buffer(card.buffer(), 0, rb.buffer.buffer(), 0, size)
    })?;
    ensure!(
        rb.bytes(&dev, &tl).context("read-back")? == title,
        "read-back differs"
    );
    Ok(())
}

static CLOCK: OnceLock<Arc<AtomicU64>> = OnceLock::new();

#[test]
fn sparse_spans_bind_use_and_unbind() -> Result<()> {
    let dev = device();
    if !dev.caps().sparse_buffers {
        eprintln!("no sparse buffers on this device: skipped");
        return Ok(());
    }
    let clock = CLOCK.get_or_init(|| Arc::new(AtomicU64::new(1))).clone();
    let c2 = clock.clone();
    let pools = Pools::with_sizes(dev.clone(), 8 * STEP, 4 * STEP);
    let set = SparseSet::with_clock(pools.clone(), Box::new(move || c2.load(Ordering::SeqCst)));
    let chunk = 2 * STEP;
    let usage = BufferUsage::COPY_SRC | BufferUsage::COPY_DST | BufferUsage::STORAGE;
    let sparse = set
        .buffer(Class::Structures, 4 * chunk - 100, chunk, usage)
        .context("reserved buffer")?;
    ensure!(sparse.width() == 4 * chunk, "width {}", sparse.width());
    let tl = dev.create_timeline(0)?;
    let mut next = 1;

    // Spans over chunk 1 and chunk 3 (a 0-byte span holds its byte).
    let s1 = sparse.span(chunk + 10, chunk - 10).context("span 1")?;
    let s3 = sparse.span(3 * chunk, 0).context("span 3")?;
    ensure!(s1.chunks() == (1, 1) && s3.chunks() == (3, 3), "chunks");
    ensure!(
        set.counts(Class::Structures).held == 2 * chunk,
        "{:?}",
        set.counts(Class::Structures)
    );
    let sent = set.send(QueueKind::Graphics, &tl, &mut next, &[])?;
    ensure!(
        sent.maps == 2 && sent.unmaps == 0,
        "maps {} unmaps {}",
        sent.maps,
        sent.unmaps
    );
    let bound = sent.value.context("a send signals")?;

    let mem = Memory::with_pools(pools.clone());
    let bytes = pattern(2 * chunk as usize, 3);
    let up = mem.upload(2 * chunk)?;
    fill(up.mapped().context("map")?, &bytes);
    let back = mem.readback(2 * chunk)?;
    let v = next;
    next += 1;
    // Waits on the bind's value: Vulkan orders sparse binds only so.
    run(&dev, &tl, v, &[(&tl, bound)], |l| {
        l.copy_buffer(up.buffer(), 0, sparse.buffer(), chunk, chunk);
        l.copy_buffer(up.buffer(), chunk, sparse.buffer(), 3 * chunk, chunk);
        l.barriers(&[all_copies()], &[], &[]);
        l.copy_buffer(sparse.buffer(), 3 * chunk, back.buffer(), 0, chunk);
        l.copy_buffer(sparse.buffer(), chunk, back.buffer(), chunk, chunk);
    })?;
    let out = read(back.mapped().context("map")?, 2 * chunk as usize);
    let c = chunk as usize;
    ensure!(
        out[..c] == bytes[c..] && out[c..] == bytes[..c],
        "sparse bytes differ"
    );

    // Idle: not unbound before IDLE_US, unbound after; pieces go back with
    // the Sent (once its value is reached).
    clock.store(10, Ordering::SeqCst);
    drop(s1);
    drop(s3);
    let early = set.send(QueueKind::Graphics, &tl, &mut next, &[])?;
    ensure!(early.unmaps == 0, "unbound before idle time");
    clock.store(10 + IDLE_US, Ordering::SeqCst);
    let late = set.send(QueueKind::Graphics, &tl, &mut next, &[])?;
    ensure!(
        late.unmaps == 2 && late.back.len() == 2,
        "unmaps {}",
        late.unmaps
    );
    ensure!(
        dev.wait_timeline(&tl, late.value.context("value")?, 20_000)?,
        "unbind not done"
    );
    let held_before = pools.free_bytes(Kind::Card);
    drop(late);
    ensure!(
        pools.free_bytes(Kind::Card) != held_before,
        "pieces not given back"
    );
    ensure!(
        set.counts(Class::Structures).held == 0 && set.counts(Class::Structures).mapped == 0,
        "{:?}",
        set.counts(Class::Structures)
    );

    // A buffer dropped with a bound chunk ends at the next send.
    let s0 = sparse.span(0, 1).context("span 0")?;
    let sent = set.send(QueueKind::Graphics, &tl, &mut next, &[])?;
    ensure!(sent.maps == 1, "map");
    drop(s0);
    drop(sparse);
    let end = set.send(QueueKind::Graphics, &tl, &mut next, &[])?;
    ensure!(
        end.unmaps == 1 && end.ended.len() == 1,
        "end: unmaps {} ended {}",
        end.unmaps,
        end.ended.len()
    );
    ensure!(
        dev.wait_timeline(&tl, end.value.context("value")?, 20_000)?,
        "end not done"
    );
    ensure!(
        set.counts(Class::Structures).buffers == 0,
        "{:?}",
        set.counts(Class::Structures)
    );
    Ok(())
}

#[test]
fn copy_sender_orders_batches_and_joins_runs() -> Result<()> {
    let dev = device();
    let mem = Memory::new(dev.clone());
    let copy_tl = Arc::new(dev.create_timeline(0)?);
    let sender = CopySender::new(dev.clone(), copy_tl.clone(), 0);
    let n = 64 * 1024usize;
    let src_bytes = pattern(n, 7);
    let up = mem.upload(n as u64)?;
    fill(up.mapped().context("map")?, &src_bytes);
    let HostBufferArc { src, dst } = HostBufferArc::new(&dev, n as u64, &src_bytes)?;
    // 64 batches of 16 consecutive 64-byte copies each: planning joins each
    // batch into one copy. Later batches overwrite the first 64 bytes, so
    // order matters: the last batch's value must win.
    let mut last = 0;
    for b in 0..64u64 {
        let copies: Vec<BufferCopy<D>> = (0..16u64)
            .map(|i| BufferCopy {
                src: src.clone(),
                src_offset: b * 1024 + i * 64,
                dst: dst.clone(),
                dst_offset: b * 1024 + i * 64,
                size: 64,
            })
            .collect();
        last = sender.send(copies, vec![]);
        if b % 2 == 1 {
            let tail = vec![BufferCopy {
                src: src.clone(),
                src_offset: b * 1024,
                dst: dst.clone(),
                dst_offset: 0,
                size: 64,
            }];
            last = sender.send(tail, vec![]);
        }
    }
    // Another user of the timeline: behind every batch handed over.
    let (before, mine) = sender.reserve()?;
    ensure!(
        before == last && mine == last + 1,
        "reserve {before} {mine} after {last}"
    );
    let back = mem.readback(n as u64)?;
    let gtl = dev.create_timeline(0)?;
    run(&dev, &gtl, 1, &[(&*copy_tl, last)], |l| {
        l.copy_buffer(&dst, 0, back.buffer(), 0, n as u64)
    })?;
    // The reserved value is ours to signal: do it, as the other user would.
    dev.signal_timeline(&copy_tl, mine)?;
    let out = read(back.mapped().context("map")?, n);
    let mut want = src_bytes.clone();
    want[..64].copy_from_slice(&src_bytes[63 * 1024..63 * 1024 + 64]);
    ensure!(out == want, "copy sender result differs");
    let (sent, recorded) = sender.counts();
    ensure!(
        sent == 64 * 16 + 32 && recorded == 64 + 32,
        "sent {sent} recorded {recorded}"
    );
    // After the reservation, the sender continues past it.
    let after = sender.send(
        vec![BufferCopy {
            src: src.clone(),
            src_offset: 0,
            dst: dst.clone(),
            dst_offset: 0,
            size: 64,
        }],
        vec![],
    );
    ensure!(after == mine + 1, "after {after}");
    ensure!(
        dev.wait_timeline(&copy_tl, after, 20_000)?,
        "copy after the reservation not done"
    );
    sender.stop();
    Ok(())
}

struct HostBufferArc {
    src: Arc<<D as Device>::Buffer>,
    dst: Arc<<D as Device>::Buffer>,
}

impl HostBufferArc {
    fn new(dev: &D, n: u64, bytes: &[u8]) -> Result<Self> {
        use larp_rhi::{BufferDesc, MemKind, Placement};
        let src = dev.create_buffer(
            &BufferDesc {
                size: n,
                usage: BufferUsage::COPY_SRC,
                mem: MemKind::Upload,
            },
            Placement::Committed,
        )?;
        fill(dev.mapped(&src).context("map")?, bytes);
        let dst = dev.create_buffer(
            &BufferDesc {
                size: n,
                usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                mem: MemKind::Device,
            },
            Placement::Committed,
        )?;
        Ok(HostBufferArc {
            src: Arc::new(src),
            dst: Arc::new(dst),
        })
    }
}

#[test]
fn plan_joins_only_continuations() {
    let dev = device();
    let a = Arc::new(
        dev.create_buffer(
            &larp_rhi::BufferDesc {
                size: 4096,
                usage: BufferUsage::COPY_SRC,
                mem: larp_rhi::MemKind::Upload,
            },
            larp_rhi::Placement::Committed,
        )
        .unwrap(),
    );
    let b = Arc::new(
        dev.create_buffer(
            &larp_rhi::BufferDesc {
                size: 4096,
                usage: BufferUsage::COPY_DST,
                mem: larp_rhi::MemKind::Device,
            },
            larp_rhi::Placement::Committed,
        )
        .unwrap(),
    );
    let c = |s, d, n| BufferCopy::<D> {
        src: a.clone(),
        src_offset: s,
        dst: b.clone(),
        dst_offset: d,
        size: n,
    };
    let p = plan(vec![
        c(0, 0, 16),
        c(16, 16, 16),
        c(32, 64, 16),
        c(48, 80, 0),
        c(48, 80, 16),
        c(0, 0, 4),
    ]);
    let got: Vec<(u64, u64, u64)> = p
        .iter()
        .map(|x| (x.src_offset, x.dst_offset, x.size))
        .collect();
    assert_eq!(got, vec![(0, 0, 32), (32, 64, 32), (0, 0, 4)]);
}

#[test]
fn gpu_upload_buffers_are_card_memory_the_cpu_writes() -> Result<()> {
    let dev = device();
    let mem = Memory::new(dev.clone());
    let Some(b) = mem.card_mapped_buffer(STEP, true) else {
        ensure!(!dev.caps().gpu_upload, "caps say GPU_UPLOAD but no buffer");
        eprintln!("no large-BAR memory on this device: skipped");
        return Ok(());
    };
    let bytes = pattern(STEP as usize, 11);
    fill(b.mapped().context("map")?, &bytes);
    let tl = dev.create_timeline(0)?;
    let back = mem.readback(STEP)?;
    run(&dev, &tl, 1, &[], |l| {
        l.copy_buffer(b.buffer(), 0, back.buffer(), 0, STEP)
    })?;
    ensure!(
        read(back.mapped().context("map")?, STEP as usize) == bytes,
        "GPU_UPLOAD bytes differ"
    );
    Ok(())
}

#[test]
fn reserved_texture_tiles_bind_and_hold_texels() -> Result<()> {
    use larp_rhi::{
        Access, BufferLayout, Format, Layout, Placement, Stage, SubRange, TailBind, TexRegion,
        TextureBarrier, TextureDesc, TextureDim, TextureSparseBind, TextureUsage,
    };
    let dev = device();
    let desc = TextureDesc {
        dim: TextureDim::D2,
        format: Format::Rgba8Unorm,
        width: 512,
        height: 256,
        depth_or_layers: 1,
        mips: 10,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
<<<<<<< HEAD
=======
        samples: 1,
        cube: false,
        casts: larp_rhi::Casts::NONE,
>>>>>>> b8932fa7
    };
    let Some(shape) = dev.texture_tiles(&desc) else {
        ensure!(
            !dev.caps().sparse_textures.0,
            "caps say reserved 2D textures but no tile shape"
        );
        eprintln!("no reserved textures on this device: skipped");
        return Ok(());
    };
    eprintln!("tile shape {shape:?}");
    ensure!(
        shape.tile_bytes == STEP && shape.tile[0] * shape.tile[1] * 4 == STEP as u32,
        "not a 64 KiB tile: {shape:?}"
    );
    let tex = dev.create_texture(&desc, Placement::Reserved)?;
    let pools = Pools::with_sizes(dev.clone(), 16 * STEP, 8 * STEP);
    let tile = pools.tiles(Kind::TexTiles, STEP).context("tile memory")?;
    let tail_len = shape.tail_bytes.next_multiple_of(STEP);
    let tail = if shape.tail_bytes > 0 {
        Some(
            pools
                .tiles(Kind::TexTiles, tail_len)
                .context("tail memory")?,
        )
    } else {
        None
    };
    let tl = dev.create_timeline(0)?;
    // Tile (1, 0) of mip 0, and the packed tail.
    let tails: Vec<TailBind<'_, _>> = tail
        .iter()
        .map(|t| TailBind {
            offset: shape.tail_offset,
            size: shape.tail_bytes,
            memory: Some((t.heap(), t.at())),
        })
        .collect();
    dev.bind_sparse_texture(
        QueueKind::Graphics,
        &tex,
        &[TextureSparseBind {
            mip: 0,
            layer: 0,
            at: [1, 0, 0],
            size: [1, 1, 1],
            memory: Some((tile.heap(), tile.at())),
        }],
        &tails,
        &[],
        &[(&tl, 1)],
    )?;
    let (tw, th) = (shape.tile[0], shape.tile[1]);
    let pitch = tw * 4;
    let bytes = pattern((pitch * th) as usize, 21);
    let mem = Memory::with_pools(pools.clone());
    let up = mem.upload(bytes.len() as u64)?;
    fill(up.mapped().context("map")?, &bytes);
    let back = mem.readback(bytes.len() as u64)?;
    let region = TexRegion {
        mip: 0,
        layer: 0,
        x: tw,
        y: 0,
        z: 0,
        width: tw,
        height: th,
        depth: 1,
<<<<<<< HEAD
=======
        plane: 0,
>>>>>>> b8932fa7
    };
    let bar = |from: Layout, to: Layout, a0: Access, a1: Access| TextureBarrier::<'_, D> {
        sync_before: if from == Layout::Undefined {
            Stage::NONE
        } else {
            Stage::ALL
        },
        sync_after: Stage::ALL,
        access_before: a0,
        access_after: a1,
        layout_before: from,
        layout_after: to,
        texture: &tex,
        range: SubRange::ALL,
        discard: from == Layout::Undefined,
    };
    run(&dev, &tl, 2, &[(&tl, 1)], |l| {
        l.barriers(
            &[],
            &[],
            &[bar(
                Layout::Undefined,
                Layout::CopyDest,
                Access::NONE,
                Access::COPY_DEST,
            )],
        );
        l.copy_buffer_to_texture(
            up.buffer(),
            BufferLayout {
                offset: 0,
                row_pitch: pitch,
                rows: th,
            },
            &tex,
            region,
        );
        l.barriers(
            &[],
            &[],
            &[bar(
                Layout::CopyDest,
                Layout::CopySource,
                Access::COPY_DEST,
                Access::COPY_SOURCE,
            )],
        );
        l.copy_texture_to_buffer(
            &tex,
            region,
            back.buffer(),
            BufferLayout {
                offset: 0,
                row_pitch: pitch,
                rows: th,
            },
        );
    })?;
    ensure!(
        read(back.mapped().context("map")?, bytes.len()) == bytes,
        "texels of the bound tile differ"
    );
    // Unbind before the memory goes back.
    dev.bind_sparse_texture(
        QueueKind::Graphics,
        &tex,
        &[TextureSparseBind {
            mip: 0,
            layer: 0,
            at: [1, 0, 0],
            size: [1, 1, 1],
            memory: None,
        }],
        &[],
        &[(&tl, 2)],
        &[(&tl, 3)],
    )?;
    ensure!(dev.wait_timeline(&tl, 3, 20_000)?, "unbind not done");
    Ok(())
}

#[test]
fn zeroing_and_heap_views_alias_like_d3d12() -> Result<()> {
    let dev = device();
    let mem = Memory::new(dev.clone());
    let tl = dev.create_timeline(0)?;
    let size = 2 * STEP;
    let lead = STEP;
    let (z, heap) = mem.uav_buffer_in_heap(size, lead)?;
    let whole = mem.uav_buffer_from(&heap, 0, lead + size)?;
    let back = mem.readback(lead + size)?;
    // Zero first (wait on the zeroing), then dirty bytes 100..300 of the
    // buffer from `lead`, and read the heap through the view from 0.
    let bytes = pattern(200, 4);
    let up = mem.upload(200)?;
    fill(up.mapped().context("map")?, &bytes);
    run(&dev, &tl, 1, &[(&*z.timeline, z.value)], |l| {
        l.copy_buffer(up.buffer(), 0, z.buffer(), 100, 200);
        l.barriers(&[all_copies()], &[], &[]);
        l.copy_buffer(&whole, 0, back.buffer(), 0, lead + size);
    })?;
    let out = read(back.mapped().context("map")?, (lead + size) as usize);
    let at = (lead + 100) as usize;
    ensure!(
        out[at..at + 200] == bytes[..],
        "the view from 0 does not show the buffer's bytes"
    );
    ensure!(
        out[..at].iter().chain(&out[at + 200..]).all(|&b| b == 0),
        "heap not zero around the write"
    );
    // zero() over a dirty range clears exactly that range.
    let (t, v) = mem.zero(z.buffer(), 150, 100)?;
    run(&dev, &tl, 2, &[(&*t, v)], |l| {
        l.copy_buffer(&whole, 0, back.buffer(), 0, lead + size)
    })?;
    let out = read(back.mapped().context("map")?, (lead + size) as usize);
    ensure!(
        out[at..at + 50] == bytes[..50] && out[at + 150..at + 200] == bytes[150..],
        "zero() cleared too much"
    );
    ensure!(
        out[at + 50..at + 150].iter().all(|&b| b == 0),
        "zero() did not clear its range"
    );
    Ok(())
}

#[test]
fn memory_budget_has_the_dxgi_shape() -> Result<()> {
    let dev = device();
    let Some(before) = dev.memory_budget() else {
        eprintln!("no memory budget on this device: skipped");
        return Ok(());
    };
    eprintln!("budget {before:?}");
    // lavapipe's budget does not track this process's allocations (its
    // use stays put); a card's driver does. Here only the shape is checked.
    ensure!(
        before.local_budget > 0 && before.local_usage <= before.local_budget,
        "budget {before:?}"
    );
    let mem = Memory::new(dev.clone());
    let z = mem.uav_buffer(16 << 20)?;
    ensure!(
        dev.wait_timeline(&z.timeline, z.value, 20_000)?,
        "zeroing not done"
    );
    ensure!(dev.memory_budget().is_some(), "budget gone");
    Ok(())
}
