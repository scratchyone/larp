//! `rhi conform [vulkan|d3d12] [filter]`: the conformance checks, one line
//! each (`name ok|FAIL blake3`), for diffing two backends' runs.
//! `rhi bench [vulkan|d3d12]`: CPU cost of recording the same op stream.

use larp_rhi::conformance::{Harness, run_all};
use larp_rhi::{BackendKind, Device};

fn conform<D: Device>(dev: D, filter: Option<&str>) -> i32 {
    let caps = dev.caps().clone();
    println!("# backend {} adapter {} driver {}", dev.backend(), caps.adapter, caps.driver);
    println!("# descriptors {:?} sizes {:?} sparse {} granule {:#x} subgroups {:?} ts_hz {:?} queues {:?}",
        caps.descriptors, caps.descriptor_sizes, caps.sparse_buffers, caps.sparse_granule, caps.subgroup_sizes, caps.timestamp_hz, caps.queues);
    for (n, v) in &caps.limits {
        println!("# limit {n} {v}");
    }
    let h = match Harness::new(dev) {
        Ok(h) => h,
        Err(e) => { println!("harness FAIL {e:#}"); return 2; }
    };
    let mut bad = 0;
    for o in run_all(&h, filter) {
        match o.result {
            Ok(bytes) => println!("{:<24} ok   {} {}", o.name, blake3::hash(&bytes).to_hex(), bytes.len()),
            Err(e) if format!("{e}").starts_with("skip:") => println!("{:<24} skip {e:#}", o.name),
            Err(e) => { bad += 1; println!("{:<24} FAIL {e:#}", o.name) }
        }
    }
    bad
}

/// `rhi accel [vulkan]`: the ray-tracing checks (larp_rhi::accel_check) and
/// bottom-level build cost at three sizes.
fn accel<D>(dev: D) -> i32
where
    D: larp_rhi::accel::RayQueryProbe,
    D::List: larp_rhi::accel::AccelList<D>,
{
    let caps = dev.caps().clone();
    println!("# backend {} adapter {} driver {} ray_query {}", dev.backend(), caps.adapter, caps.driver, dev.ray_query());
    let h = match Harness::new(dev) {
        Ok(h) => h,
        Err(e) => { println!("harness FAIL {e:#}"); return 2; }
    };
    let mut bad = 0;
    match larp_rhi::accel_check::rayquery(&h) {
        Ok((bytes, problems)) => {
            println!("{:<24} ok   {} {}", "rayquery", blake3::hash(&bytes).to_hex(), bytes.len());
            for p in &problems {
                bad += 1;
                println!("{:<24} FAIL {p}", "compaction");
            }
        }
        Err(e) => { bad += 1; println!("{:<24} FAIL {e:#}", "rayquery") }
    }
    for n in [16u32, 128, 512] {
        match larp_rhi::accel_check::build_cost(&h, n, 5) {
            Ok((s, compacted, ms)) => println!(
                "build_cost tris {:>7} result {} scratch {} update_scratch {} compacted {} ms/build {:.3}",
                2 * n * n, s.result, s.build_scratch, s.update_scratch, compacted, ms
            ),
            Err(e) => { bad += 1; println!("build_cost tris {} FAIL {e:#}", 2 * n * n) }
        }
    }
    bad
}

/// Runs the conformance checks through a recording device and writes the tape.
fn tape_record<D: Device>(dev: D, path: &str) -> i32 {
    let backend = dev.backend();
    let h = match Harness::new(larp_rhi::tape::Recorder::new(dev)) {
        Ok(h) => h,
        Err(e) => { println!("harness FAIL {e:#}"); return 2; }
    };
    let names: Vec<&str> = larp_rhi::conformance::checks::<larp_rhi::tape::Recorder<D>>().iter().map(|c| c.0).collect();
    // LARP_TAPE_SKIP=name,name: checks left out (on devices without address capture, the ones that keep device addresses in data).
    let skip: Vec<String> = std::env::var("LARP_TAPE_SKIP").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(str::to_owned).collect();
    let out: Vec<_> = larp_rhi::conformance::checks::<larp_rhi::tape::Recorder<D>>()
        .into_iter()
        .enumerate()
        .filter(|(_, (n, _))| !skip.iter().any(|s| s == n))
        .map(|(i, (name, f))| {
            h.dev.frame(i as u64);
            larp_rhi::conformance::Outcome { name, result: f(&h) }
        })
        .collect();
    let bad = out.iter().filter(|o| o.result.is_err()).count();
    for o in out.iter().filter(|o| o.result.is_err()) {
        println!("{} FAIL {:#}", o.name, o.result.as_ref().err().unwrap());
    }
    h.dev.frame(names.len() as u64);
    let tape = h.dev.tape();
    let ops = h.dev.op_count();
    drop(h);
    if let Err(e) = std::fs::write(path, &tape) {
        println!("write FAIL {e}");
        return 2;
    }
    println!("tape recorded on {backend}: {} checks ({bad} failed), {ops} ops, {} bytes -> {path}", names.len(), tape.len());
    for (i, n) in names.iter().enumerate() {
        println!("# frame {i} = {n}");
    }
    bad as i32
}

fn tape_play<D: Device>(dev: D, path: &str) -> i32 {
    let backend = dev.backend();
    let tape = match std::fs::read(path) {
        Ok(t) => t,
        Err(e) => { println!("read FAIL {e}"); return 2; }
    };
    let t0 = std::time::Instant::now();
    match larp_rhi::tape::play(&dev, &tape) {
        Ok(r) => {
            println!("tape played on {backend}: {} ops, {} frames, {} submits, {} checks, {} mismatches, {} buffers relocated ({} with their address taken), {:.1} ms",
                r.ops, r.frames, r.submits, r.checks, r.mismatches.len(), r.relocated, r.moved_taken, t0.elapsed().as_secs_f64() * 1e3);
            for m in &r.mismatches {
                println!("mismatch {m}");
            }
            0
        }
        Err(e) => { println!("play FAIL {e:#}"); 2 }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("conform");
    let backend = match args.get(2).map(String::as_str) {
        Some("vulkan") | Some("vk") => BackendKind::Vulkan,
        Some("d3d12") => BackendKind::D3d12,
        _ => BackendKind::from_env(),
    };
    let filter = args.get(3).map(String::as_str);
    let code = match (cmd, backend) {
        ("conform", BackendKind::Vulkan) => match larp_rhi::vk::VkDevice::new(&larp_rhi::vk::Options { resource_slots: 4096, sampler_slots: 64, title_slots: (64, 16), ..Default::default() }) {
            Ok(d) => conform(d, filter),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        #[cfg(windows)]
        ("conform", BackendKind::D3d12) => match larp_rhi::d3d12::D3d12Device::new(&larp_rhi::d3d12::Options { debug: std::env::var_os("LARP_RHI_DEBUG").is_some(), ..Default::default() }) {
            Ok(d) => conform(d, filter),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        ("accel", BackendKind::Vulkan) => match larp_rhi::vk::VkDevice::new(&Default::default()) {
            Ok(d) => accel(d),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        ("tape-record", BackendKind::Vulkan) => match larp_rhi::vk::VkDevice::new(&larp_rhi::vk::Options { resource_slots: 4096, sampler_slots: 64, title_slots: (64, 16), capture_replay: true, ..Default::default() }) {
            Ok(d) => tape_record(d, filter.unwrap_or("conform.tape")),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        #[cfg(windows)]
        ("tape-record", BackendKind::D3d12) => match larp_rhi::d3d12::D3d12Device::new(&Default::default()) {
            Ok(d) => tape_record(d, filter.unwrap_or("conform.tape")),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        ("tape-play", BackendKind::Vulkan) => match larp_rhi::vk::VkDevice::new(&larp_rhi::vk::Options { resource_slots: 4096, sampler_slots: 64, title_slots: (64, 16), capture_replay: true, ..Default::default() }) {
            Ok(d) => tape_play(d, filter.unwrap_or("conform.tape")),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        #[cfg(windows)]
        ("tape-play", BackendKind::D3d12) => match larp_rhi::d3d12::D3d12Device::new(&Default::default()) {
            Ok(d) => tape_play(d, filter.unwrap_or("conform.tape")),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        #[cfg(windows)]
        ("accel", BackendKind::D3d12) => match larp_rhi::d3d12::D3d12Device::new(&Default::default()) {
            Ok(d) => accel(d),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        ("probe-mutable", _) => match larp_rhi::vk::VkDevice::new(&Default::default()) {
            Ok(d) => {
                let mut bad = 0;
                for n in [65_536u32, 1_000_000, 1 << 20, 2_000_000] {
                    match d.probe_mutable(n) {
                        Ok((size, per)) => println!("mutable {n:>9} ok   layout {size} bytes, {per} bytes each"),
                        Err(e) => { bad += 1; println!("mutable {n:>9} FAIL {e:#}") }
                    }
                }
                bad
            }
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        ("bench", _) => { larp_rhi::bench::main(backend, &args[3..]); 0 }
        _ => { eprintln!("usage: rhi conform|bench [vulkan|d3d12] [filter]"); 2 }
    };
    std::process::exit(code);
}
