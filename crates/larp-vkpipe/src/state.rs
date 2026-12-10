//! A title pipeline's D3D12 state as Vulkan state.

use std::collections::{BTreeMap, HashMap};

use ash::vk;

use crate::d3d::{self, Title};
use crate::{map, reflect};

/// A title pipeline's state as Vulkan create-info pieces.
pub struct State {
    pub bindings: Vec<vk::VertexInputBindingDescription>,
    pub attributes: Vec<vk::VertexInputAttributeDescription>,
    pub bindings2: Vec<vk::VertexInputBindingDescription2EXT<'static>>,
    pub attributes2: Vec<vk::VertexInputAttributeDescription2EXT<'static>>,
    pub topology: vk::PrimitiveTopology,
    pub raster: vk::PipelineRasterizationStateCreateInfo<'static>,
    pub depth: vk::PipelineDepthStencilStateCreateInfo<'static>,
    pub samples: vk::SampleCountFlags,
    pub mask: [u32; 1],
    pub a2c: bool,
    pub blends: Vec<vk::PipelineColorBlendAttachmentState>,
    pub logic: Option<vk::LogicOp>,
    pub colors: Vec<vk::Format>,
    pub depth_format: vk::Format,
    pub stencil_format: vk::Format,
}

pub fn samples(n: u32) -> vk::SampleCountFlags {
    match n {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

/// How a vertex shader's inputs meet the input layout's elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inputs {
    /// The shader's input locations, sorted, take the elements in order (dxil-spirv's default
    /// mapping, as `dxil-spirv --bindless` gives it).
    ByOrder,
    /// Element `i` is location `i` (the [`crate::dxil`] remap, by semantic).
    ByElement,
}

/// `vs` is the vertex shader's SPIR-V; `logic_op` is whether the device has the logicOp
/// feature.
pub fn state(p: &Title, vs: Option<&[u32]>, inputs: Inputs, logic_op: bool) -> State {
    let declared = vs.map(reflect::input_locations).unwrap_or_default();
    let locations: Vec<u32> = match inputs {
        Inputs::ByOrder => declared,
        Inputs::ByElement => {
            let n = p.elements.len() as u32;
            let mut l: Vec<u32> = (0..n).collect();
            l.extend(declared.iter().copied().filter(|&x| x >= n));
            l
        }
    };
    let used = |l: u32| match inputs {
        Inputs::ByOrder => true,
        Inputs::ByElement => vs.is_some_and(|w| reflect::input_locations(w).contains(&l)),
    };
    let mut bindings: BTreeMap<u32, (u32, bool, u32)> = BTreeMap::new();
    let mut attributes = Vec::new();
    let mut running: HashMap<u32, u32> = HashMap::new();
    for (i, e) in p.elements.iter().enumerate() {
        let (format, size) = map::format(e.format);
        let at = running.entry(e.slot).or_default();
        let offset = if e.offset == u32::MAX { *at } else { e.offset };
        *at = offset + size;
        let b = bindings.entry(e.slot).or_insert((0, e.instance, e.step));
        b.0 = b.0.max(offset + size);
        if let Some(&location) = locations.get(i)
            && used(location)
        {
            attributes.push(vk::VertexInputAttributeDescription {
                location,
                binding: e.slot,
                format: if format == vk::Format::UNDEFINED { vk::Format::R32G32B32A32_SFLOAT } else { format },
                offset,
            });
        }
    }
    for &l in locations.iter().skip(p.elements.len()) {
        bindings.entry(0).or_insert((16, false, 0));
        attributes.push(vk::VertexInputAttributeDescription { location: l, binding: 0, format: vk::Format::R32G32B32A32_SFLOAT, offset: 0 });
    }
    let bindings: Vec<vk::VertexInputBindingDescription> = bindings
        .iter()
        .map(|(&slot, &(stride, inst, _))| vk::VertexInputBindingDescription {
            binding: slot,
            stride: stride.max(4).next_multiple_of(4),
            input_rate: if inst { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX },
        })
        .collect();
    let bindings2 = bindings
        .iter()
        .map(|b| vk::VertexInputBindingDescription2EXT::default().binding(b.binding).stride(b.stride).input_rate(b.input_rate).divisor(1))
        .collect();
    let attributes2 = attributes
        .iter()
        .map(|a| vk::VertexInputAttributeDescription2EXT::default().location(a.location).binding(a.binding).format(a.format).offset(a.offset))
        .collect();
    let r = &p.raster;
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(!r.clip)
        .polygon_mode(if r.fill == 2 { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
        .cull_mode(map::cull(r.cull))
        .front_face(if r.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE })
        .depth_bias_enable(r.bias != 0 || r.slope != 0.0)
        .depth_bias_constant_factor(r.bias as f32)
        .depth_bias_clamp(r.bias_clamp)
        .depth_bias_slope_factor(r.slope)
        .line_width(1.0);
    let dd = &p.depth;
    let face = |f: &d3d::StencilFace| vk::StencilOpState {
        fail_op: map::stencil_op(f.fail),
        pass_op: map::stencil_op(f.pass),
        depth_fail_op: map::stencil_op(f.depth_fail),
        compare_op: map::compare(f.func),
        compare_mask: dd.read_mask,
        write_mask: dd.write_mask,
        reference: 0,
    };
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(dd.enable)
        .depth_write_enable(dd.enable && dd.write)
        .depth_compare_op(map::compare(dd.func))
        .depth_bounds_test_enable(dd.bounds)
        .stencil_test_enable(dd.stencil)
        .front(face(&dd.front))
        .back(face(&dd.back))
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);
    let blends = p
        .rt
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let b = p.blend.rt[i];
            vk::PipelineColorBlendAttachmentState {
                blend_enable: (b.enable as u32),
                src_color_blend_factor: map::blend_factor(b.src),
                dst_color_blend_factor: map::blend_factor(b.dst),
                color_blend_op: map::blend_op(b.op),
                src_alpha_blend_factor: map::blend_factor(b.src_a),
                dst_alpha_blend_factor: map::blend_factor(b.dst_a),
                alpha_blend_op: map::blend_op(b.op_a),
                color_write_mask: vk::ColorComponentFlags::from_raw(b.mask),
            }
        })
        .collect();
    let ds = map::format(p.ds).0;
    let logic = (logic_op && p.blend.rt[0].logic).then(|| map::logic_op(p.blend.rt[0].logic_op));
    State {
        bindings,
        attributes,
        bindings2,
        attributes2,
        topology: map::topology(p.topo),
        raster,
        depth,
        samples: samples(p.samples),
        mask: [p.sample_mask],
        a2c: p.blend.alpha_to_coverage,
        blends,
        logic,
        colors: p.rt.iter().map(|&f| map::format(f).0).collect(),
        depth_format: if map::is_depth(ds) { ds } else { vk::Format::UNDEFINED },
        stencil_format: if map::has_stencil(ds) { ds } else { vk::Format::UNDEFINED },
    }
}

/// The list state D3D12 keeps out of a PSO (HOME-3073's draw-state contract).
pub const DYNAMIC: [vk::DynamicState; 7] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::DEPTH_BOUNDS,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
];

