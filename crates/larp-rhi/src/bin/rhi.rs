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
    let h = match Harness::new(dev) {
        Ok(h) => h,
        Err(e) => { println!("harness FAIL {e:#}"); return 2; }
    };
    let mut bad = 0;
    for o in run_all(&h, filter) {
        match o.result {
            Ok(bytes) => println!("{:<24} ok   {} {}", o.name, blake3::hash(&bytes).to_hex(), bytes.len()),
            Err(e) => { bad += 1; println!("{:<24} FAIL {e:#}", o.name) }
        }
    }
    bad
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
        ("conform", BackendKind::Vulkan) => match larp_rhi::vk::VkDevice::new(&larp_rhi::vk::Options { resource_slots: 4096, sampler_slots: 64, ..Default::default() }) {
            Ok(d) => conform(d, filter),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        #[cfg(windows)]
        ("conform", BackendKind::D3d12) => match larp_rhi::d3d12::D3d12Device::new(&Default::default()) {
            Ok(d) => conform(d, filter),
            Err(e) => { println!("device FAIL {e:#}"); 2 }
        },
        ("bench", _) => { larp_rhi::bench::main(backend, &args[3..]); 0 }
        _ => { eprintln!("usage: rhi conform|bench [vulkan|d3d12] [filter]"); 2 }
    };
    std::process::exit(code);
}
