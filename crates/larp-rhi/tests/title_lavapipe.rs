//! Title pipelines on lavapipe: D3D12 stream subobjects (as larp builds them) made monolithic,
//! fast-linked and optimised-linked, with GPL parts shared between pipelines and the pipeline
//! cache written and read back. Skips when no Vulkan device with the features is there.

use larp_rhi::vk::pipe::{TitleDesc, TitleForm};
use larp_rhi::vk::{Options, VkDevice};
use larp_vkpipe::d3d;
use larp_vkpipe::root::StaticSampler;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn u32s(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

const VS: &[u8] = include_bytes!("title/vs.spv");
const PS: &[u8] = include_bytes!("title/ps.spv");
const CS: &[u8] = include_bytes!("title/cs.spv");

/// A D3D12 blend desc: no alpha-to-coverage, one RT blend for all, `enable` alpha blending.
fn blend(enable: u32) -> Vec<u8> {
    let mut w = vec![0, 0];
    for _ in 0..8 {
        w.extend([enable, 0, 5, 6, 1, 2, 1, 1, 0, 0xF]);
    }
    u32s(&w)
}

fn input_layout() -> Vec<u8> {
    let mut b = u32s(&[1, 8]);
    b.extend_from_slice(b"POSITION");
    b.extend(u32s(&[0, 2, 0, 0, 0, 0]));
    b
}

#[test]
fn title_pipelines_in_every_form() {
    every_form(Options { resource_slots: 256, sampler_slots: 16, ..Default::default() }, &[]);
}

/// On the title layout (H3): set 0 and an embedded static sampler set 1 per pipeline.
#[test]
fn title_pipelines_on_the_title_layout() {
    let linear_clamp = StaticSampler {
        filter: 0x15,
        address: [3; 3],
        mip_lod_bias: 0,
        max_anisotropy: 1,
        compare: 0,
        border: 0,
        min_lod: 0,
        max_lod: f32::MAX.to_bits(),
        register: 0,
        space: 2,
        visibility: 0,
    };
    every_form(Options { resource_slots: 256, sampler_slots: 16, title_slots: (64, 16), ..Default::default() }, &[linear_clamp]);
}

fn every_form(options: Options, static_samplers: &[StaticSampler]) {
    let Ok(dev) = VkDevice::new(&options) else {
        eprintln!("no Vulkan device: skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("larp-title-{}", std::process::id()));
    let lib = dev.title_library(Some(&dir)).expect("library");
    let (vs, ps, cs) = (words(VS), words(PS), words(CS));
    let spirv = |k: u64| {
        if k == d3d::shader_key(d3d::VS, VS) {
            Some(vs.as_slice())
        } else if k == d3d::shader_key(d3d::PS, PS) {
            Some(ps.as_slice())
        } else if k == d3d::shader_key(d3d::CS, CS) {
            Some(cs.as_slice())
        } else {
            None
        }
    };
    let (b0, b1, il) = (blend(0), blend(1), input_layout());
    let raster = u32s(&[3, 3, 0, 0, 0, 0, 1]);
    let depth = u32s(&[1, 1, 2, 0, 0xFFFF, 1, 1, 1, 8, 1, 1, 1, 8]);
    let rtf = u32s(&[28, 0, 0, 0, 0, 0, 0, 0, 1]);
    let (mask, topo, dsf, sd) = (u32s(&[u32::MAX]), u32s(&[3]), u32s(&[40]), u32s(&[1, 0]));
    let graphics = |bl: &[u8]| -> Vec<(i32, Vec<u8>)> {
        vec![
            (d3d::VS, VS.to_vec()),
            (d3d::PS, PS.to_vec()),
            (d3d::BLEND, bl.to_vec()),
            (d3d::SAMPLE_MASK, mask.clone()),
            (d3d::RASTERIZER, raster.clone()),
            (d3d::DEPTH_STENCIL, depth.clone()),
            (d3d::INPUT_LAYOUT, il.clone()),
            (d3d::TOPOLOGY, topo.clone()),
            (d3d::RT_FORMATS, rtf.clone()),
            (d3d::DS_FORMAT, dsf.clone()),
            (d3d::SAMPLE_DESC, sd.clone()),
        ]
    };
    for form in [TitleForm::Monolithic, TitleForm::FastLink, TitleForm::OptimisedLink] {
        for bl in [&b0, &b1] {
            let owned = graphics(bl);
            let subs: Vec<(i32, &[u8])> = owned.iter().map(|(k, b)| (*k, b.as_slice())).collect();
            let desc = TitleDesc { subobjects: &subs, spirv: &spirv, static_samplers, label: "test" };
            dev.create_title_pipeline(&lib, &desc, form).unwrap_or_else(|e| panic!("{form:?}: {e:#}"));
        }
    }
    let subs: Vec<(i32, &[u8])> = vec![(d3d::CS, CS)];
    dev.create_title_pipeline(&lib, &TitleDesc { subobjects: &subs, spirv: &spirv, static_samplers, label: "cs" }, TitleForm::Monolithic).expect("compute");
    let written = lib.save(&dir).expect("cache saved");
    assert!(written >= 32, "a cache has at least its header");
    drop(lib);
    let again = dev.title_library(Some(&dir)).expect("library from the saved cache");
    drop(again);
    let _ = std::fs::remove_dir_all(&dir);
}
