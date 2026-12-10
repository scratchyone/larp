//! Conformance for [`crate::accel`]: what `rt.rs` does with structures, end to
//! end, checked by tracing rays with `RayQuery`.
//!
//! Scene (one bottom level, two geometries, three instances):
//! - geometry 0: an 8x8 grid of quads over x, y in [-1, 1] at z = 0, 16-bit
//!   indices, opaque;
//! - geometry 1: two non-indexed triangles over [-0.5, 0.5]^2 at z = -1, moved
//!   +0.25 in x by its 3x4 transform, non-opaque (the probe commits it when
//!   t < 4.5);
//! - instance 0: identity, id 7, mask 0x01; instance 1: +1 in x and +1 in z, id
//!   9, mask 0x02, `FRONT_COUNTERCLOCKWISE`; instance 2: identity at z = -2,
//!   mask 0x04, which the rays (mask 0x03) must never see.
//!
//! Each step's hits are compared with the scene's own answer computed here
//! (which triangle, which instance, t within 1e-5), and the traces through
//! the built, compacted and cloned bottom level must be byte-identical. The
//! bytes returned are every trace's raw output, for the cross-API diff (on
//! windy, D3D12 and Vulkan on the same card must match bit for bit).

use anyhow::{Context, ensure};

use crate::accel::*;
use crate::conformance::Harness;
use crate::*;

pub const GRID: u32 = 32;
pub const RAYS: u32 = GRID * GRID;
pub const HIT_BYTES: u64 = 32;
pub const BUILD_FLAGS: u32 =
    flags::ALLOW_UPDATE | flags::ALLOW_COMPACTION | flags::PREFER_FAST_TRACE;

pub fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Grid vertices at `z`.
pub fn grid_vertices(z: f32) -> Vec<f32> {
    let mut v = Vec::new();
    for j in 0..9 {
        for i in 0..9 {
            v.extend_from_slice(&[-1.0 + 0.25 * i as f32, -1.0 + 0.25 * j as f32, z]);
        }
    }
    v
}

pub fn grid_indices() -> Vec<u8> {
    let mut idx: Vec<u16> = Vec::new();
    for j in 0..8u16 {
        for i in 0..8u16 {
            let v00 = j * 9 + i;
            let (v10, v01, v11) = (v00 + 1, v00 + 9, v00 + 10);
            idx.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        }
    }
    idx.iter().flat_map(|i| i.to_le_bytes()).collect()
}

pub fn quad_vertices() -> Vec<f32> {
    vec![
        -0.5, -0.5, -1.0, 0.5, -0.5, -1.0, 0.5, 0.5, -1.0, -0.5, -0.5, -1.0, 0.5, 0.5, -1.0, -0.5,
        0.5, -1.0,
    ]
}

pub fn transform(tx: f32, ty: f32, tz: f32) -> [f32; 12] {
    [1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, ty, 0.0, 0.0, 1.0, tz]
}

pub fn instance(t: [f32; 12], id: u32, mask: u32, flags: u32, blas: u64) -> Vec<u8> {
    let mut b = f32s(&t);
    b.extend_from_slice(&(id & 0xff_ffff | mask << 24).to_le_bytes());
    b.extend_from_slice(&(flags << 24).to_le_bytes());
    b.extend_from_slice(&blas.to_le_bytes());
    b
}

/// The scene's answer for ray `n`: (instance index, primitive index, geometry index, t).
fn expected(n: u32, grid_z: f32) -> Option<(u32, u32, u32, f32)> {
    let (x, y) = (n % GRID, n / GRID);
    let ox = -1.2 + 2.4 * (x as f32 + 0.5) / GRID as f32;
    let oy = -1.2 + 2.4 * (y as f32 + 0.5) / GRID as f32 + 0.0131;
    let oz = -5.0f32;
    let in_grid = |x: f32, y: f32| (-1.0..=1.0).contains(&x) && (-1.0..=1.0).contains(&y);
    let prim = |x: f32, y: f32| {
        let i = (((x + 1.0) / 0.25) as u32).min(7);
        let j = (((y + 1.0) / 0.25) as u32).min(7);
        let (lx, ly) = (x + 1.0 - 0.25 * i as f32, y + 1.0 - 0.25 * j as f32);
        2 * (j * 8 + i) + u32::from(ly > lx)
    };
    // Instance 0, geometry 1 (non-opaque, committed: t = 4 < 4.5).
    if (-0.25..=0.75).contains(&ox) && (-0.5..=0.5).contains(&oy) {
        let lx = ox - 0.25;
        return Some((0, u32::from(oy - -0.5 > lx - -0.5), 1, -1.0 - oz));
    }
    if in_grid(ox, oy) {
        return Some((0, prim(ox, oy), 0, grid_z - oz));
    }
    // Instance 1 (+1 x, +1 z): its geometry 1 is at t = 5, not committed.
    if in_grid(ox - 1.0, oy) {
        return Some((1, prim(ox - 1.0, oy), 0, grid_z + 1.0 - oz));
    }
    None
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap())
}

fn compare(what: &str, hits: &[u8], grid_z: f32) -> Result<()> {
    let mut bad = Vec::new();
    for n in 0..RAYS {
        let h = &hits[(n as u64 * HIT_BYTES) as usize..][..HIT_BYTES as usize];
        let got = (word(h, 0) & 1 != 0).then(|| {
            (
                word(h, 1),
                word(h, 3),
                word(h, 4),
                f32::from_bits(word(h, 5)),
            )
        });
        let want = expected(n, grid_z);
        let ok = match (got, want) {
            (None, None) => true,
            (Some(g), Some(w)) => {
                g.0 == w.0 && g.1 == w.1 && g.2 == w.2 && (g.3 - w.3).abs() <= 1e-5
            }
            _ => false,
        };
        if ok && let Some(g) = got {
            let id = word(h, 2);
            ensure!(
                id == [7, 9][g.0 as usize],
                "{what}: ray {n} instance id {id}"
            );
        }
        if !ok {
            bad.push(format!("ray {n}: got {got:?} want {want:?}"));
        }
    }
    ensure!(
        bad.is_empty(),
        "{what}: {} of {RAYS} rays differ, first {}",
        bad.len(),
        bad[0]
    );
    let count = |f: &dyn Fn(Option<(u32, u32, u32, f32)>) -> bool| {
        (0..RAYS).filter(|&n| f(expected(n, grid_z))).count()
    };
    eprintln!(
        "# {what}: {RAYS} rays match: {} miss, {} instance 0 grid, {} instance 0 non-opaque, {} instance 1",
        count(&|e| e.is_none()),
        count(&|e| e.is_some_and(|e| e.0 == 0 && e.2 == 0)),
        count(&|e| e.is_some_and(|e| e.2 == 1)),
        count(&|e| e.is_some_and(|e| e.0 == 1)),
    );
    Ok(())
}

/// A device buffer for compacted sizes: D3D12 writes post-build information
/// only into a buffer it can write as unordered access, never a readback one.
pub fn post_buffer<D: Device>(h: &Harness<D>, bytes: u64) -> Result<D::Buffer> {
    h.dev.create_buffer(
        &BufferDesc {
            size: bytes,
            usage: BufferUsage::STORAGE,
            mem: MemKind::Device,
        },
        Placement::Committed,
    )
}

/// The first `n` qwords of `post`, after the builds that wrote them.
pub fn read_post<D>(h: &Harness<D>, post: &D::Buffer, n: usize) -> Result<Vec<u64>>
where
    D: AccelDevice,
    D::List: AccelList<D>,
{
    let rb = h.readback(8 * n as u64)?;
    h.run(QueueKind::Graphics, |l| {
        l.accel_barrier();
        l.copy_buffer(post, 0, &rb, 0, 8 * n as u64);
    })?;
    Ok(h.read(&rb, 8 * n)
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// The traces' bytes, and the problems that did not stop them (compacted sizes).
pub fn rayquery<D>(h: &Harness<D>) -> Result<(Vec<u8>, Vec<String>)>
where
    D: RayQueryProbe,
    D::List: AccelList<D>,
{
    let dev = &h.dev;
    ensure!(dev.ray_query(), "no ray query on this device");
    let up = |bytes: &[u8]| -> Result<D::Buffer> {
        let b = dev.create_buffer(
            &BufferDesc {
                size: bytes.len() as u64,
                usage: BufferUsage::ACCEL_INPUT | BufferUsage::STORAGE,
                mem: MemKind::Upload,
            },
            Placement::Committed,
        )?;
        let p = dev.mapped(&b).context("upload not mapped")?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        Ok(b)
    };
    let grid_v = up(&f32s(&grid_vertices(0.0)))?;
    let grid_i = up(&grid_indices())?;
    let quad_v = up(&f32s(&quad_vertices()))?;
    let xform = up(&f32s(&transform(0.25, 0.0, 0.0)))?;
    let a = |b: &D::Buffer| dev.device_address(b);
    let geoms = [
        Triangles {
            vertices: a(&grid_v),
            stride: 12,
            format: VertexFormat::R32G32B32Float,
            vertex_count: 81,
            indices: a(&grid_i),
            index_format: Some(IndexFormat::U16),
            index_count: 384,
            transform: 0,
            flags: geometry_flags::OPAQUE,
        },
        Triangles {
            vertices: a(&quad_v),
            stride: 12,
            format: VertexFormat::R32G32B32Float,
            vertex_count: 6,
            indices: 0,
            index_format: None,
            index_count: 0,
            transform: a(&xform),
            flags: 0,
        },
    ];
    let bottom = AccelInputs::Bottom(&geoms);
    let bs = dev.accel_sizes(AccelKind::Bottom, BUILD_FLAGS, &bottom);
    ensure!(bs.result > 0 && bs.build_scratch > 0, "bottom sizes {bs:?}");
    let store = |size: u64| {
        dev.create_buffer(
            &BufferDesc {
                size,
                usage: BufferUsage::ACCEL_STORAGE,
                mem: MemKind::Device,
            },
            Placement::Committed,
        )
    };
    let align = dev.accel_scratch_align().max(256);
    // Shared by every build here, the top levels' too (theirs are smaller).
    let scratch_len = bs
        .build_scratch
        .max(bs.update_scratch)
        .max(1 << 20)
        .next_multiple_of(align);
    let scratch = dev.create_buffer(
        &BufferDesc {
            size: scratch_len + align,
            usage: BufferUsage::STORAGE,
            mem: MemKind::Device,
        },
        Placement::Committed,
    )?;
    let scratch_at = a(&scratch).next_multiple_of(align);
    // Two structures in one buffer at 256-byte placements, as rt.rs's arena does.
    let first = bs.result.next_multiple_of(ACCEL_ALIGN);
    let blas_buf = store(first * 2)?;
    let blas = dev.create_accel(AccelKind::Bottom, &blas_buf, 0, bs.result)?;
    let clone = dev.create_accel(AccelKind::Bottom, &blas_buf, first, bs.result)?;
    let sizes = post_buffer(h, 16)?;
    eprintln!(
        "# structure address == buffer address + offset: {} {}",
        dev.accel_address(&blas) == a(&blas_buf),
        dev.accel_address(&clone) == a(&blas_buf) + first
    );
    h.run(QueueKind::Graphics, |l| {
        l.build_accel(
            &blas,
            None,
            AccelKind::Bottom,
            BUILD_FLAGS,
            &bottom,
            scratch_at,
            Some((&sizes, 0)),
        );
        l.accel_barrier();
        l.copy_accel(&clone, &blas, false);
        l.accel_barrier();
    })?;
    // A bad compacted size is a problem of its own; the traversal checks go on
    // without the compacted copy, so two backends' traces still compare.
    let mut problems = Vec::new();
    let compacted = read_post(h, &sizes, 1)?[0];
    let compact = if compacted > 0 && compacted <= bs.result {
        let compact_buf = store(compacted.next_multiple_of(ACCEL_ALIGN))?;
        let compact = dev.create_accel(AccelKind::Bottom, &compact_buf, 0, compacted)?;
        h.run(QueueKind::Graphics, |l| {
            l.copy_accel(&compact, &blas, true);
            l.accel_barrier();
        })?;
        Some((compact_buf, compact))
    } else {
        problems.push(format!("compacted size {compacted} of {}", bs.result));
        None
    };

    let probe = dev.create_probe()?;
    let hits = dev.create_buffer(
        &BufferDesc {
            size: RAYS as u64 * HIT_BYTES,
            usage: BufferUsage::STORAGE,
            mem: MemKind::Device,
        },
        Placement::Committed,
    )?;
    let out = h.readback(RAYS as u64 * HIT_BYTES)?;
    let mut all = Vec::new();
    // Top level over `b`, traced; its own buffers live until the trace is read.
    let trace = |b: &D::Accel, update_top: bool| -> Result<Vec<u8>> {
        let ba = dev.accel_address(b);
        let mut inst = instance(transform(0.0, 0.0, 0.0), 7, 0x01, 0, ba);
        inst.extend(instance(transform(1.0, 0.0, 1.0), 9, 0x02, 0x2, ba));
        inst.extend(instance(transform(0.0, 0.0, -2.0), 11, 0x04, 0, ba));
        let ib = up(&inst)?;
        let top = AccelInputs::Top {
            instances: a(&ib),
            count: 3,
        };
        let ts = dev.accel_sizes(AccelKind::Top, BUILD_FLAGS, &top);
        let tbuf = store(ts.result)?;
        let tlas = dev.create_accel(AccelKind::Top, &tbuf, 0, ts.result)?;
        h.run(QueueKind::Graphics, |l| {
            l.build_accel(
                &tlas,
                None,
                AccelKind::Top,
                BUILD_FLAGS,
                &top,
                scratch_at,
                None,
            );
            if update_top {
                // An in-place update keeping ALLOW_COMPACTION (larp#1690), its
                // compacted size asked for (the native path's query).
                l.accel_barrier();
                l.build_accel(
                    &tlas,
                    Some(&tlas),
                    AccelKind::Top,
                    BUILD_FLAGS,
                    &top,
                    scratch_at,
                    Some((&sizes, 8)),
                );
            }
            l.accel_barrier();
            dev.trace_probe(
                l,
                &probe,
                &tlas,
                &hits,
                [GRID, 0x03, (-5.0f32).to_bits(), 0],
                RAYS / 32,
            );
            l.barriers(
                &[GlobalBarrier {
                    sync_before: Stage::COMPUTE_SHADING,
                    sync_after: Stage::COPY,
                    access_before: Access::UNORDERED_ACCESS,
                    access_after: Access::COPY_SOURCE,
                }],
                &[],
                &[],
            );
            l.copy_buffer(&hits, 0, &out, 0, RAYS as u64 * HIT_BYTES);
        })?;
        Ok(h.read(&out, (RAYS as u64 * HIT_BYTES) as usize))
    };
    let built = trace(&blas, false)?;
    compare("built", &built, 0.0)?;
    let cloned = trace(&clone, false)?;
    ensure!(
        cloned == built,
        "the clone traces differently from its source"
    );
    let compacted_hits = trace(compact.as_ref().map_or(&clone, |c| &c.1), true)?;
    ensure!(
        compacted_hits == built,
        "the compacted structure (or the updated top level) traces differently"
    );
    let top_compacted = read_post(h, &sizes, 2)?[1];
    if top_compacted == 0 {
        problems.push("no compacted size after the top level's update".into());
    }
    all.extend_from_slice(&built);

    // Bottom-level update in place: the grid moves to z = 0.25.
    let moved = f32s(&grid_vertices(0.25));
    let p = dev.mapped(&grid_v).context("vertices not mapped")?;
    unsafe { std::ptr::copy_nonoverlapping(moved.as_ptr(), p, moved.len()) };
    h.run(QueueKind::Graphics, |l| {
        l.build_accel(
            &blas,
            Some(&blas),
            AccelKind::Bottom,
            BUILD_FLAGS,
            &bottom,
            scratch_at,
            Some((&sizes, 0)),
        );
        l.accel_barrier();
    })?;
    let updated = trace(&blas, false)?;
    compare("updated", &updated, 0.25)?;
    all.extend_from_slice(&updated);
    Ok((all, problems))
}

/// Build cost of one bottom level of `n` x `n` quads (2n^2 triangles), in ms of
/// wall time per build (submit to wait, `runs` builds each in its own list).
pub fn build_cost<D>(h: &Harness<D>, n: u32, runs: u32) -> Result<(AccelSizes, u64, f64)>
where
    D: AccelDevice,
    D::List: AccelList<D>,
{
    let dev = &h.dev;
    let mut v = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            v.extend_from_slice(&[
                i as f32 / n as f32,
                j as f32 / n as f32,
                ((i * 7 + j * 13) % 17) as f32 * 0.01,
            ]);
        }
    }
    let mut idx: Vec<u32> = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let v00 = j * (n + 1) + i;
            idx.extend_from_slice(&[v00, v00 + 1, v00 + n + 2, v00, v00 + n + 2, v00 + n + 1]);
        }
    }
    let up = |bytes: &[u8]| -> Result<D::Buffer> {
        let b = dev.create_buffer(
            &BufferDesc {
                size: bytes.len() as u64,
                usage: BufferUsage::ACCEL_INPUT,
                mem: MemKind::Upload,
            },
            Placement::Committed,
        )?;
        let p = dev.mapped(&b).context("upload not mapped")?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        Ok(b)
    };
    let vb = up(&f32s(&v))?;
    let ib = up(&idx
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect::<Vec<u8>>())?;
    let geoms = [Triangles {
        vertices: dev.device_address(&vb),
        stride: 12,
        format: VertexFormat::R32G32B32Float,
        vertex_count: (n + 1) * (n + 1),
        indices: dev.device_address(&ib),
        index_format: Some(IndexFormat::U32),
        index_count: idx.len() as u32,
        transform: 0,
        flags: geometry_flags::OPAQUE,
    }];
    let inputs = AccelInputs::Bottom(&geoms);
    let s = dev.accel_sizes(AccelKind::Bottom, BUILD_FLAGS, &inputs);
    let align = dev.accel_scratch_align().max(256);
    let buf = dev.create_buffer(
        &BufferDesc {
            size: s.result,
            usage: BufferUsage::ACCEL_STORAGE,
            mem: MemKind::Device,
        },
        Placement::Committed,
    )?;
    let scratch = dev.create_buffer(
        &BufferDesc {
            size: s.build_scratch + align,
            usage: BufferUsage::STORAGE,
            mem: MemKind::Device,
        },
        Placement::Committed,
    )?;
    let at = dev.device_address(&scratch).next_multiple_of(align);
    let accel = dev.create_accel(AccelKind::Bottom, &buf, 0, s.result)?;
    let sizes = post_buffer(h, 8)?;
    let start = std::time::Instant::now();
    for _ in 0..runs {
        h.run(QueueKind::Graphics, |l| {
            l.build_accel(
                &accel,
                None,
                AccelKind::Bottom,
                BUILD_FLAGS,
                &inputs,
                at,
                Some((&sizes, 0)),
            );
        })?;
    }
    let ms = start.elapsed().as_secs_f64() * 1e3 / runs as f64;
    let compacted = read_post(h, &sizes, 1)?[0];
    Ok((s, compacted, ms))
}
