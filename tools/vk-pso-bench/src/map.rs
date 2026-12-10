//! D3D12 values to their Vulkan counterparts, as vkd3d-proton maps them.

use ash::vk;

/// A DXGI format as a Vulkan format and its size in bytes (0 when unknown or block-compressed).
pub fn format(dxgi: u32) -> (vk::Format, u32) {
    use vk::Format as F;
    match dxgi {
        2 => (F::R32G32B32A32_SFLOAT, 16),
        3 => (F::R32G32B32A32_UINT, 16),
        4 => (F::R32G32B32A32_SINT, 16),
        6 => (F::R32G32B32_SFLOAT, 12),
        7 => (F::R32G32B32_UINT, 12),
        8 => (F::R32G32B32_SINT, 12),
        10 => (F::R16G16B16A16_SFLOAT, 8),
        11 => (F::R16G16B16A16_UNORM, 8),
        12 => (F::R16G16B16A16_UINT, 8),
        13 => (F::R16G16B16A16_SNORM, 8),
        14 => (F::R16G16B16A16_SINT, 8),
        16 => (F::R32G32_SFLOAT, 8),
        17 => (F::R32G32_UINT, 8),
        18 => (F::R32G32_SINT, 8),
        20 => (F::D32_SFLOAT_S8_UINT, 8),
        24 => (F::A2B10G10R10_UNORM_PACK32, 4),
        25 => (F::A2B10G10R10_UINT_PACK32, 4),
        26 => (F::B10G11R11_UFLOAT_PACK32, 4),
        28 => (F::R8G8B8A8_UNORM, 4),
        29 => (F::R8G8B8A8_SRGB, 4),
        30 => (F::R8G8B8A8_UINT, 4),
        31 => (F::R8G8B8A8_SNORM, 4),
        32 => (F::R8G8B8A8_SINT, 4),
        34 => (F::R16G16_SFLOAT, 4),
        35 => (F::R16G16_UNORM, 4),
        36 => (F::R16G16_UINT, 4),
        37 => (F::R16G16_SNORM, 4),
        38 => (F::R16G16_SINT, 4),
        40 => (F::D32_SFLOAT, 4),
        41 => (F::R32_SFLOAT, 4),
        42 => (F::R32_UINT, 4),
        43 => (F::R32_SINT, 4),
        45 => (F::D24_UNORM_S8_UINT, 4),
        49 => (F::R8G8_UNORM, 2),
        50 => (F::R8G8_UINT, 2),
        51 => (F::R8G8_SNORM, 2),
        52 => (F::R8G8_SINT, 2),
        54 => (F::R16_SFLOAT, 2),
        55 => (F::D16_UNORM, 2),
        56 => (F::R16_UNORM, 2),
        57 => (F::R16_UINT, 2),
        58 => (F::R16_SNORM, 2),
        59 => (F::R16_SINT, 2),
        61 => (F::R8_UNORM, 1),
        62 => (F::R8_UINT, 1),
        63 => (F::R8_SNORM, 1),
        64 => (F::R8_SINT, 1),
        65 => (F::R8_UNORM, 1),
        67 => (F::E5B9G9R9_UFLOAT_PACK32, 4),
        87 => (F::B8G8R8A8_UNORM, 4),
        88 => (F::B8G8R8A8_UNORM, 4),
        91 => (F::B8G8R8A8_SRGB, 4),
        _ => (F::UNDEFINED, 0),
    }
}

pub fn is_depth(f: vk::Format) -> bool {
    matches!(f, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM)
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

pub fn logic_op(o: u32) -> vk::LogicOp {
    vk::LogicOp::from_raw(match o {
        0 => 0,
        1 => 15,
        2 => 3,
        3 => 12,
        4 => 5,
        _ => 3,
    } as i32)
}
