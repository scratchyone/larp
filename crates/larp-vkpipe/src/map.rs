//! D3D12 values to their Vulkan counterparts, as vkd3d-proton maps them.

use ash::vk;

/// A DXGI format as larp-vkfmt maps it (the same bit layout), and its size in bytes (0 when
/// unknown).
pub fn format(dxgi: u32) -> (vk::Format, u32) {
    match larp_vkfmt::table::info(dxgi) {
        Some(i) if dxgi != 0 => (i.vk, if i.block == 1 { i.bytes } else { 0 }),
        _ => (vk::Format::UNDEFINED, 0),
    }
}

pub fn is_depth(f: vk::Format) -> bool {
    larp_vkfmt::table::is_depth_vk(f)
}

pub fn has_stencil(f: vk::Format) -> bool {
    matches!(f, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT)
}

pub fn blend_factor(b: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match b {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => B::ONE,
    }
}

pub fn blend_op(o: u32) -> vk::BlendOp {
    match o {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

pub fn compare(f: u32) -> vk::CompareOp {
    use vk::CompareOp as C;
    match f {
        1 => C::NEVER,
        2 => C::LESS,
        3 => C::EQUAL,
        4 => C::LESS_OR_EQUAL,
        5 => C::GREATER,
        6 => C::NOT_EQUAL,
        7 => C::GREATER_OR_EQUAL,
        _ => C::ALWAYS,
    }
}

pub fn stencil_op(o: u32) -> vk::StencilOp {
    use vk::StencilOp as S;
    match o {
        2 => S::ZERO,
        3 => S::REPLACE,
        4 => S::INCREMENT_AND_CLAMP,
        5 => S::DECREMENT_AND_CLAMP,
        6 => S::INVERT,
        7 => S::INCREMENT_AND_WRAP,
        8 => S::DECREMENT_AND_WRAP,
        _ => S::KEEP,
    }
}

pub fn cull(c: u32) -> vk::CullModeFlags {
    match c {
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => vk::CullModeFlags::NONE,
    }
}

pub fn topology(t: u32) -> vk::PrimitiveTopology {
    match t {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        4 => vk::PrimitiveTopology::PATCH_LIST,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

/// D3D12_LOGIC_OP to VkLogicOp.
pub fn logic_op(o: u32) -> vk::LogicOp {
    use vk::LogicOp as L;
    match o {
        0 => L::CLEAR,
        1 => L::SET,
        2 => L::COPY,
        3 => L::COPY_INVERTED,
        4 => L::NO_OP,
        5 => L::INVERT,
        6 => L::AND,
        7 => L::NAND,
        8 => L::OR,
        9 => L::NOR,
        10 => L::XOR,
        11 => L::EQUIVALENT,
        12 => L::AND_REVERSE,
        13 => L::AND_INVERTED,
        14 => L::OR_REVERSE,
        15 => L::OR_INVERTED,
        _ => L::NO_OP,
    }
}

/// A D3D12 static sampler as Vulkan sampler state, and its reduction mode (min/max filters).
pub fn sampler(s: &crate::root::StaticSampler) -> (vk::SamplerCreateInfo<'static>, Option<vk::SamplerReductionMode>) {
    let f = s.filter;
    let linear = |bit: u32| if f & bit != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let aniso = f & 0x40 != 0;
    let address = |a: u32| match a {
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::REPEAT,
    };
    let border = match s.border {
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        3 => vk::BorderColor::INT_OPAQUE_BLACK,
        4 => vk::BorderColor::INT_OPAQUE_WHITE,
        _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
    };
    let reduction = match (f >> 7) & 3 {
        2 => Some(vk::SamplerReductionMode::MIN),
        3 => Some(vk::SamplerReductionMode::MAX),
        _ => None,
    };
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(if aniso { vk::Filter::LINEAR } else { linear(0x4) })
        .min_filter(if aniso { vk::Filter::LINEAR } else { linear(0x10) })
        .mipmap_mode(if aniso || f & 0x1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
        .address_mode_u(address(s.address[0]))
        .address_mode_v(address(s.address[1]))
        .address_mode_w(address(s.address[2]))
        .mip_lod_bias(f32::from_bits(s.mip_lod_bias))
        .anisotropy_enable(aniso)
        .max_anisotropy(s.max_anisotropy.clamp(1, 16) as f32)
        .compare_enable((f >> 7) & 3 == 1)
        .compare_op(compare(s.compare))
        .min_lod(f32::from_bits(s.min_lod))
        .max_lod(f32::from_bits(s.max_lod))
        .border_color(border);
    (info, reduction)
}
