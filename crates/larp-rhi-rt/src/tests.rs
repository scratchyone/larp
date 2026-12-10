//! rt.rs's call sequence through [`Dxr`] on the Vulkan backend (lavapipe on
//! the boats), checked against `larp_rhi::accel_check::rayquery`'s traces of
//! the same scene built through the traits directly: byte-identical.

use std::sync::Arc;

use anyhow::{Context, Result};
use larp_rhi::accel_check::*;
use larp_rhi::conformance::Harness;
use larp_rhi::vk::VkDevice;
use larp_rhi::*;

use super::*;

fn device() -> Option<Harness<VkDevice>> {
    let dev = match VkDevice::new(&Default::default()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no Vulkan device ({e:#}): skipped");
            return None;
        }
    };
    if !dev.ray_query() {
        eprintln!("no ray query on {}: skipped", dev.caps().adapter);
        return None;
    }
    Some(Harness::new(dev).expect("harness"))
}

/// A D3D12_RAYTRACING_GEOMETRY_DESC of triangles.
#[allow(clippy::too_many_arguments)]
fn desc(
    flags: u32,
    transform: u64,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    indices: u64,
    vertices: u64,
    stride: u64,
) -> [u8; 56] {
    let mut d = [0u8; 56];
    d[4..8].copy_from_slice(&flags.to_le_bytes());
    d[8..16].copy_from_slice(&transform.to_le_bytes());
    d[16..20].copy_from_slice(&index_format.to_le_bytes());
    d[20..24].copy_from_slice(&vertex_format.to_le_bytes());
    d[24..28].copy_from_slice(&index_count.to_le_bytes());
    d[28..32].copy_from_slice(&vertex_count.to_le_bytes());
    d[32..40].copy_from_slice(&indices.to_le_bytes());
    d[40..48].copy_from_slice(&vertices.to_le_bytes());
    d[48..56].copy_from_slice(&stride.to_le_bytes());
    d
}

fn upload(dev: &VkDevice, bytes: &[u8]) -> Result<Buffer> {
    let b = dev.create_buffer(
        &BufferDesc {
            size: bytes.len() as u64,
            usage: BufferUsage::ACCEL_INPUT | BufferUsage::STORAGE,
            mem: MemKind::Upload,
        },
        Placement::Committed,
    )?;
    let p = dev.mapped(&b).context("not mapped")?;
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
    Ok(b)
}

use larp_rhi::vk::Buffer;

#[test]
fn rt_sequence_matches_direct_traces() -> Result<()> {
    let Some(h) = device() else { return Ok(()) };
    let (reference, problems) = rayquery(&h)?;
    assert!(problems.is_empty(), "{problems:?}");
    let dev = &h.dev;
    let a = |b: &Buffer| dev.device_address(b);

    // The title's arena: one structure buffer, structures at 256-byte ranges.
    const ARENA: u64 = 16 << 20;
    let arena = Arc::new(dev.create_buffer(
        &BufferDesc {
            size: ARENA,
            usage: BufferUsage::ACCEL_STORAGE,
            mem: MemKind::Device,
        },
        Placement::Committed,
    )?);
    let mut dxr: Dxr<VkDevice> = Dxr::new();
    dxr.add_region(dev, arena.clone(), ARENA);
    let base = a(&arena);
    let scratch = dev.create_buffer(
        &BufferDesc {
            size: 4 << 20,
            usage: BufferUsage::STORAGE,
            mem: MemKind::Device,
        },
        Placement::Committed,
    )?;
    let scratch_at = a(&scratch).next_multiple_of(dev.accel_scratch_align().max(256));

    let grid_v = upload(dev, &f32s(&grid_vertices(0.0)))?;
    let grid_i = upload(dev, &grid_indices())?;
    let quad_v = upload(dev, &f32s(&quad_vertices()))?;
    let xform = upload(dev, &f32s(&transform(0.25, 0.0, 0.0)))?;
    // DXGI_FORMAT_R16_UINT 57, R32G32B32_FLOAT 6, UNKNOWN 0.
    let geoms = [
        desc(
            geometry_flags::OPAQUE,
            0,
            57,
            6,
            384,
            81,
            a(&grid_i),
            a(&grid_v),
            12,
        ),
        desc(0, a(&xform), 0, 6, 0, 6, 0, a(&quad_v), 12),
    ];
    let bottom = Inputs::Bottom(&geoms);
    let sizes = dxr.prebuild(dev, AccelKind::Bottom, BUILD_FLAGS, &bottom)?;
    let blas_len = sizes.result.next_multiple_of(256);
    let blas_at = base;
    let post = post_buffer(&h, 16)?;
    h.run(QueueKind::Graphics, |l| {
        let d = BuildDesc {
            dest: blas_at,
            dest_len: blas_len,
            source: 0,
            scratch: scratch_at,
            kind: AccelKind::Bottom,
            flags: BUILD_FLAGS,
            inputs: Inputs::Bottom(&geoms),
        };
        dxr.build(dev, l, &d, Some((&post, 0))).expect("build");
        l.accel_barrier();
    })?;
    let compacted = read_post(&h, &post, 1)?[0];
    let compact_at = blas_at + blas_len;
    let compact_len = compacted.next_multiple_of(256);
    h.run(QueueKind::Graphics, |l| {
        dxr.copy(dev, l, compact_at, compact_len, blas_at, COPY_COMPACT)
            .expect("compact");
        l.accel_barrier();
    })?;
    assert_eq!(
        dxr.stats.address_mismatches, 0,
        "structure addresses differ from buffer addresses: {:?}",
        dxr.stats
    );
    assert_eq!(dxr.address(dev, compact_at), Some(compact_at));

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
    let tlas_at = compact_at + compact_len;
    let trace = |dxr: &mut Dxr<VkDevice>, blas: u64| -> Result<Vec<u8>> {
        // The instance pass writes the host structure's address: here its arena address.
        let mut inst = instance(transform(0.0, 0.0, 0.0), 7, 0x01, 0, blas);
        inst.extend(instance(transform(1.0, 0.0, 1.0), 9, 0x02, 0x2, blas));
        inst.extend(instance(transform(0.0, 0.0, -2.0), 11, 0x04, 0, blas));
        let ib = upload(dev, &inst)?;
        let top = Inputs::Top {
            instances: a(&ib),
            count: 3,
        };
        let ts = dxr.prebuild(dev, AccelKind::Top, BUILD_FLAGS, &top)?;
        h.run(QueueKind::Graphics, |l| {
            let d = BuildDesc {
                dest: tlas_at,
                dest_len: ts.result.next_multiple_of(256),
                source: 0,
                scratch: scratch_at,
                kind: AccelKind::Top,
                flags: BUILD_FLAGS,
                inputs: top,
            };
            dxr.build(dev, l, &d, None).expect("top build");
            l.accel_barrier();
            let tlas = dxr.get(tlas_at).expect("top level").clone();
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
    let half = (RAYS as u64 * HIT_BYTES) as usize;
    let built = trace(&mut dxr, compact_at)?;
    assert!(
        built == reference[..half],
        "traces through the compacted structure differ from the direct path's"
    );

    // In-place update as rt.rs asks for it: PERFORM_UPDATE, source 0 (dest), flags kept.
    let moved = f32s(&grid_vertices(0.25));
    unsafe {
        std::ptr::copy_nonoverlapping(moved.as_ptr(), dev.mapped(&grid_v).unwrap(), moved.len())
    };
    h.run(QueueKind::Graphics, |l| {
        let d = BuildDesc {
            dest: blas_at,
            dest_len: blas_len,
            source: 0,
            scratch: scratch_at,
            kind: AccelKind::Bottom,
            flags: BUILD_FLAGS | flags::PERFORM_UPDATE,
            inputs: Inputs::Bottom(&geoms),
        };
        dxr.build(dev, l, &d, Some((&post, 8))).expect("update");
        l.accel_barrier();
    })?;
    assert_eq!((dxr.stats.updates, dxr.stats.update_fallbacks), (1, 0));
    let updated = trace(&mut dxr, blas_at)?;
    assert!(
        updated == reference[half..],
        "traces after the in-place update differ from the direct path's"
    );

    // An update whose flags differ from its source build's is a full build (VUID-03759).
    h.run(QueueKind::Graphics, |l| {
        let d = BuildDesc {
            dest: blas_at,
            dest_len: blas_len,
            source: 0,
            scratch: scratch_at,
            kind: AccelKind::Bottom,
            flags: flags::ALLOW_UPDATE | flags::PERFORM_UPDATE,
            inputs: Inputs::Bottom(&geoms),
        };
        dxr.build(dev, l, &d, None).expect("fallback");
    })?;
    assert_eq!(dxr.stats.update_fallbacks, 1);

    // The title frees the bottom levels' range: both structures leave the map.
    dxr.free(blas_at, blas_len + compact_len);
    assert!(dxr.get(blas_at).is_none() && dxr.get(compact_at).is_none());
    assert_eq!(dxr.take_retired().len(), 2);
    Ok(())
}

#[test]
fn refusals() -> Result<()> {
    let Some(h) = device() else { return Ok(()) };
    let dev = &h.dev;
    let mut dxr: Dxr<VkDevice> = Dxr::new();
    let procedural = {
        let mut d = [0u8; 56];
        d[0] = 1;
        d
    };
    assert!(
        dxr.prebuild(dev, AccelKind::Bottom, 0, &Inputs::Bottom(&[procedural]))
            .is_err()
    );
    let mut list = dev.create_list(QueueKind::Graphics)?;
    list.begin()?;
    // No region at the address.
    let d = BuildDesc {
        dest: 0x1000,
        dest_len: 1 << 20,
        source: 0,
        scratch: 0,
        kind: AccelKind::Top,
        flags: 0,
        inputs: Inputs::Top {
            instances: 0,
            count: 0,
        },
    };
    assert!(dxr.build(dev, &mut list, &d, None).is_err());
    // Copy of nothing.
    assert!(
        dxr.copy(dev, &mut list, 0x1000, 256, 0x2000, COPY_CLONE)
            .is_err()
    );
    list.end()?;
    Ok(())
}
