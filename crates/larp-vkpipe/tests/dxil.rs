//! The root signature and push layout of synthetic title-shaped DXIL (tests/dxil/title.hlsl,
//! compiled with dxc 1.10 for SM 6.6), and, when `LARP_DXIL_SPIRV` names a
//! dxil-spirv-c-shared library, its conversion under larp's remap (each module is written to
//! `LARP_SPV_OUT` when set, for spirv-val and pipeline tests).

use larp_vkpipe::dxil::{DxilSpirv, Heaps, Plan};
use larp_vkpipe::root::{Param, Range, Root};

const VS: &[u8] = include_bytes!("dxil/title-vs.dxil");
const PS: &[u8] = include_bytes!("dxil/title-ps.dxil");
const CS: &[u8] = include_bytes!("dxil/title-cs.dxil");

/// larp-rhi's Vulkan sets: sampled images 0, storage images 1, storage buffers 2, samplers 3.
pub const RHI_HEAPS: Heaps = Heaps {
    srv_image: (0, 0),
    srv_buffer: (2, 0),
    rtas: (2, 1),
    uav_image: (1, 0),
    uav_buffer: (2, 0),
    cbv: (2, 0),
    sampler: (3, 0),
    static_samplers: 4,
    buffer_offsets: (5, 0),
};

#[test]
fn root_signature_and_push_offsets() {
    let root = Root::parse(VS).expect("RTS0");
    assert_eq!(
        root.params,
        [
            Param::Constants { register: 0, space: 7, dwords: 6 },
            Param::View { kind: 2, register: 1, space: 9 },
            Param::View { kind: 3, register: 2, space: 9 },
            Param::View { kind: 4, register: 3, space: 9 },
            Param::Table { ranges: vec![Range { kind: 1, count: u32::MAX, base_register: 8, space: 9, offset: u32::MAX }] },
            Param::Table { ranges: vec![Range { kind: 0, count: 4, base_register: 30, space: 9, offset: u32::MAX }] },
        ]
    );
    assert_eq!(root.samplers.len(), 1);
    assert_eq!((root.samplers[0].register, root.samplers[0].space), (0, 2));
    let push = root.push(0, 248).unwrap();
    assert_eq!(push.offsets, [24, 0, 8, 16, 48, 52]);
    assert_eq!(push.end, 56);
    assert_eq!(Root::parse(PS), Some(root.clone()));
    assert_eq!(Root::parse(CS), Some(root));
}

#[test]
fn converts_with_the_remap() {
    let Some(lib) = std::env::var_os("LARP_DXIL_SPIRV") else {
        eprintln!("LARP_DXIL_SPIRV not set: skipped");
        return;
    };
    let d = DxilSpirv::load(std::path::Path::new(&lib)).expect("dxil-spirv");
    let root = Root::parse(VS).unwrap();
    let inputs = vec![("POSITION".to_string(), 0), ("TEXCOORD".to_string(), 1)];
    for (name, dxil) in [("vs", VS), ("ps", PS), ("cs", CS)] {
        let plan = Plan { root: &root, inputs: &inputs, heaps: RHI_HEAPS, invariant_position: true };
        let words = d.convert(dxil, &plan).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(words[0], 0x0723_0203, "{name}: SPIR-V magic");
        if let Some(dir) = std::env::var_os("LARP_SPV_OUT") {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join(format!("title-{name}.spv")), bytes).unwrap();
        }
    }
}

#[test]
fn input_semantics_in_element_order() {
    let mut il = 2u32.to_le_bytes().to_vec();
    for (name, index, slot) in [("POSITION", 0u32, 0u32), ("TEXCOORD", 1, 1)] {
        il.extend((name.len() as u32).to_le_bytes());
        il.extend(name.as_bytes());
        for w in [index, 2, slot, 0, 0, 0] {
            il.extend(w.to_le_bytes());
        }
    }
    assert_eq!(larp_vkpipe::d3d::semantics(&il), [("POSITION".to_string(), 0), ("TEXCOORD".to_string(), 1)]);
    assert_eq!(larp_vkpipe::d3d::input_layout(&il).len(), 2);
}
