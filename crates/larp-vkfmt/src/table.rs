//! Every DXGI format larp's host textures can have, as Vulkan has it.
//!
//! The Vulkan format of each row has the same bits in the same places as the
//! DXGI one (DXGI names channels from the least significant bit, Vulkan's
//! `_PACKnn` formats from the most significant), so a copy of texels between
//! the two APIs moves the same bytes and a sampler decodes the same values.
//! Where Vulkan has no format with the DXGI layout the row is absent
//! ([`info`] gives `None`) rather than approximated: the caller must stand
//! another format in, as the D3D12 path does ([`crate::image::host_format`]).

use ash::vk;

/// What the bits of a format mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Typeless,
    Float,
    Unorm,
    Snorm,
    Srgb,
    Uint,
    Sint,
    /// A depth format, with or without stencil (the resource's own).
    Depth,
    /// A view of the depth plane of a depth-stencil (or typeless depth) resource.
    DepthPlane,
    /// A view of the stencil plane; D3D12 returns the stencil in `.g`.
    StencilPlane,
}

/// The numeric type a shader reads a view of the format as (larp-spirv's `Num`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Num {
    Float = 0,
    Uint = 1,
    Sint = 2,
}

/// A component swizzle, applied by the view (VkComponentMapping).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Swizzle {
    Identity,
    /// B8G8R8X8: alpha reads one.
    OneAlpha,
    /// A8 without VK_FORMAT_A8_UNORM_KHR: an R8 image read as (0, 0, 0, R).
    AlphaFromRed,
    /// A stencil plane: (0, S, 0, 1), D3D12's X24_G8 / X32_G8X24 layout.
    StencilInGreen,
}

impl Swizzle {
    pub fn mapping(self) -> vk::ComponentMapping {
        use vk::ComponentSwizzle as S;
        let (r, g, b, a) = match self {
            Swizzle::Identity => (S::IDENTITY, S::IDENTITY, S::IDENTITY, S::IDENTITY),
            Swizzle::OneAlpha => (S::IDENTITY, S::IDENTITY, S::IDENTITY, S::ONE),
            Swizzle::AlphaFromRed => (S::ZERO, S::ZERO, S::ZERO, S::R),
            Swizzle::StencilInGreen => (S::ZERO, S::R, S::ZERO, S::ONE),
        };
        vk::ComponentMapping { r, g, b, a }
    }
}

/// One DXGI format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Info {
    pub dxgi: u32,
    pub name: &'static str,
    /// The Vulkan format of an image or view. For a typeless format, the
    /// image format larp creates the resource in (its family's UINT member,
    /// or the depth format for depth families), always made mutable.
    pub vk: vk::Format,
    /// Texels per block (4 for block compression).
    pub block: u32,
    /// Bytes per block of the whole format (both planes for depth-stencil).
    pub bytes: u32,
    pub kind: Kind,
    pub swizzle: Swizzle,
}

impl Info {
    pub const fn num(&self) -> Num {
        match self.kind {
            Kind::Uint | Kind::StencilPlane => Num::Uint,
            Kind::Sint => Num::Sint,
            _ => Num::Float,
        }
    }
    pub const fn is_depth(&self) -> bool {
        matches!(
            self.kind,
            Kind::Depth | Kind::DepthPlane | Kind::StencilPlane
        ) || is_depth_vk(self.vk)
    }
    pub const fn compressed(&self) -> bool {
        self.block > 1
    }
    /// The aspects of an image of this format.
    pub const fn aspects(&self) -> vk::ImageAspectFlags {
        aspects_vk(self.vk)
    }
    /// The aspect a view of this format shows.
    pub fn view_aspect(&self) -> vk::ImageAspectFlags {
        match self.kind {
            Kind::StencilPlane => vk::ImageAspectFlags::STENCIL,
            Kind::DepthPlane => vk::ImageAspectFlags::DEPTH,
            _ if is_depth_vk(self.vk) => vk::ImageAspectFlags::DEPTH,
            _ => vk::ImageAspectFlags::COLOR,
        }
    }
}

pub const fn is_depth_vk(f: vk::Format) -> bool {
    matches!(
        f,
        vk::Format::D16_UNORM
            | vk::Format::D32_SFLOAT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::X8_D24_UNORM_PACK32
    )
}

pub const fn aspects_vk(f: vk::Format) -> vk::ImageAspectFlags {
    match f {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => {
            vk::ImageAspectFlags::DEPTH
        }
        vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT
        | vk::Format::D16_UNORM_S8_UINT => vk::ImageAspectFlags::from_raw(
            vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw(),
        ),
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// The DXGI format, as Vulkan has it. `None`: Vulkan has no format with its
/// layout (R1, the XR-bias and 4:2:2 packed formats, video formats, the
/// console's 7e3/6e4 floats and signed 10-bit colour), or the code is no
/// format.
pub const fn info(dxgi: u32) -> Option<Info> {
    use Kind::*;
    use Swizzle::*;
    use vk::Format as F;
    let (name, vk, block, bytes, kind, swizzle) = match dxgi {
        1 => (
            "R32G32B32A32_TYPELESS",
            F::R32G32B32A32_UINT,
            1,
            16,
            Typeless,
            Identity,
        ),
        2 => (
            "R32G32B32A32_FLOAT",
            F::R32G32B32A32_SFLOAT,
            1,
            16,
            Float,
            Identity,
        ),
        3 => (
            "R32G32B32A32_UINT",
            F::R32G32B32A32_UINT,
            1,
            16,
            Uint,
            Identity,
        ),
        4 => (
            "R32G32B32A32_SINT",
            F::R32G32B32A32_SINT,
            1,
            16,
            Sint,
            Identity,
        ),
        5 => (
            "R32G32B32_TYPELESS",
            F::R32G32B32_UINT,
            1,
            12,
            Typeless,
            Identity,
        ),
        6 => (
            "R32G32B32_FLOAT",
            F::R32G32B32_SFLOAT,
            1,
            12,
            Float,
            Identity,
        ),
        7 => ("R32G32B32_UINT", F::R32G32B32_UINT, 1, 12, Uint, Identity),
        8 => ("R32G32B32_SINT", F::R32G32B32_SINT, 1, 12, Sint, Identity),
        9 => (
            "R16G16B16A16_TYPELESS",
            F::R16G16B16A16_UINT,
            1,
            8,
            Typeless,
            Identity,
        ),
        10 => (
            "R16G16B16A16_FLOAT",
            F::R16G16B16A16_SFLOAT,
            1,
            8,
            Float,
            Identity,
        ),
        11 => (
            "R16G16B16A16_UNORM",
            F::R16G16B16A16_UNORM,
            1,
            8,
            Unorm,
            Identity,
        ),
        12 => (
            "R16G16B16A16_UINT",
            F::R16G16B16A16_UINT,
            1,
            8,
            Uint,
            Identity,
        ),
        13 => (
            "R16G16B16A16_SNORM",
            F::R16G16B16A16_SNORM,
            1,
            8,
            Snorm,
            Identity,
        ),
        14 => (
            "R16G16B16A16_SINT",
            F::R16G16B16A16_SINT,
            1,
            8,
            Sint,
            Identity,
        ),
        15 => ("R32G32_TYPELESS", F::R32G32_UINT, 1, 8, Typeless, Identity),
        16 => ("R32G32_FLOAT", F::R32G32_SFLOAT, 1, 8, Float, Identity),
        17 => ("R32G32_UINT", F::R32G32_UINT, 1, 8, Uint, Identity),
        18 => ("R32G32_SINT", F::R32G32_SINT, 1, 8, Sint, Identity),
        19 => (
            "R32G8X24_TYPELESS",
            F::D32_SFLOAT_S8_UINT,
            1,
            8,
            Typeless,
            Identity,
        ),
        20 => (
            "D32_FLOAT_S8X24_UINT",
            F::D32_SFLOAT_S8_UINT,
            1,
            8,
            Depth,
            Identity,
        ),
        21 => (
            "R32_FLOAT_X8X24_TYPELESS",
            F::D32_SFLOAT_S8_UINT,
            1,
            8,
            DepthPlane,
            Identity,
        ),
        22 => (
            "X32_TYPELESS_G8X24_UINT",
            F::D32_SFLOAT_S8_UINT,
            1,
            8,
            StencilPlane,
            StencilInGreen,
        ),
        23 => (
            "R10G10B10A2_TYPELESS",
            F::A2B10G10R10_UINT_PACK32,
            1,
            4,
            Typeless,
            Identity,
        ),
        24 => (
            "R10G10B10A2_UNORM",
            F::A2B10G10R10_UNORM_PACK32,
            1,
            4,
            Unorm,
            Identity,
        ),
        25 => (
            "R10G10B10A2_UINT",
            F::A2B10G10R10_UINT_PACK32,
            1,
            4,
            Uint,
            Identity,
        ),
        26 => (
            "R11G11B10_FLOAT",
            F::B10G11R11_UFLOAT_PACK32,
            1,
            4,
            Float,
            Identity,
        ),
        27 => (
            "R8G8B8A8_TYPELESS",
            F::R8G8B8A8_UINT,
            1,
            4,
            Typeless,
            Identity,
        ),
        28 => ("R8G8B8A8_UNORM", F::R8G8B8A8_UNORM, 1, 4, Unorm, Identity),
        29 => (
            "R8G8B8A8_UNORM_SRGB",
            F::R8G8B8A8_SRGB,
            1,
            4,
            Srgb,
            Identity,
        ),
        30 => ("R8G8B8A8_UINT", F::R8G8B8A8_UINT, 1, 4, Uint, Identity),
        31 => ("R8G8B8A8_SNORM", F::R8G8B8A8_SNORM, 1, 4, Snorm, Identity),
        32 => ("R8G8B8A8_SINT", F::R8G8B8A8_SINT, 1, 4, Sint, Identity),
        33 => ("R16G16_TYPELESS", F::R16G16_UINT, 1, 4, Typeless, Identity),
        34 => ("R16G16_FLOAT", F::R16G16_SFLOAT, 1, 4, Float, Identity),
        35 => ("R16G16_UNORM", F::R16G16_UNORM, 1, 4, Unorm, Identity),
        36 => ("R16G16_UINT", F::R16G16_UINT, 1, 4, Uint, Identity),
        37 => ("R16G16_SNORM", F::R16G16_SNORM, 1, 4, Snorm, Identity),
        38 => ("R16G16_SINT", F::R16G16_SINT, 1, 4, Sint, Identity),
        39 => ("R32_TYPELESS", F::R32_UINT, 1, 4, Typeless, Identity),
        40 => ("D32_FLOAT", F::D32_SFLOAT, 1, 4, Depth, Identity),
        41 => ("R32_FLOAT", F::R32_SFLOAT, 1, 4, Float, Identity),
        42 => ("R32_UINT", F::R32_UINT, 1, 4, Uint, Identity),
        43 => ("R32_SINT", F::R32_SINT, 1, 4, Sint, Identity),
        44 => (
            "R24G8_TYPELESS",
            F::D24_UNORM_S8_UINT,
            1,
            4,
            Typeless,
            Identity,
        ),
        45 => (
            "D24_UNORM_S8_UINT",
            F::D24_UNORM_S8_UINT,
            1,
            4,
            Depth,
            Identity,
        ),
        46 => (
            "R24_UNORM_X8_TYPELESS",
            F::D24_UNORM_S8_UINT,
            1,
            4,
            DepthPlane,
            Identity,
        ),
        47 => (
            "X24_TYPELESS_G8_UINT",
            F::D24_UNORM_S8_UINT,
            1,
            4,
            StencilPlane,
            StencilInGreen,
        ),
        48 => ("R8G8_TYPELESS", F::R8G8_UINT, 1, 2, Typeless, Identity),
        49 => ("R8G8_UNORM", F::R8G8_UNORM, 1, 2, Unorm, Identity),
        50 => ("R8G8_UINT", F::R8G8_UINT, 1, 2, Uint, Identity),
        51 => ("R8G8_SNORM", F::R8G8_SNORM, 1, 2, Snorm, Identity),
        52 => ("R8G8_SINT", F::R8G8_SINT, 1, 2, Sint, Identity),
        53 => ("R16_TYPELESS", F::R16_UINT, 1, 2, Typeless, Identity),
        54 => ("R16_FLOAT", F::R16_SFLOAT, 1, 2, Float, Identity),
        55 => ("D16_UNORM", F::D16_UNORM, 1, 2, Depth, Identity),
        56 => ("R16_UNORM", F::R16_UNORM, 1, 2, Unorm, Identity),
        57 => ("R16_UINT", F::R16_UINT, 1, 2, Uint, Identity),
        58 => ("R16_SNORM", F::R16_SNORM, 1, 2, Snorm, Identity),
        59 => ("R16_SINT", F::R16_SINT, 1, 2, Sint, Identity),
        60 => ("R8_TYPELESS", F::R8_UINT, 1, 1, Typeless, Identity),
        61 => ("R8_UNORM", F::R8_UNORM, 1, 1, Unorm, Identity),
        62 => ("R8_UINT", F::R8_UINT, 1, 1, Uint, Identity),
        63 => ("R8_SNORM", F::R8_SNORM, 1, 1, Snorm, Identity),
        64 => ("R8_SINT", F::R8_SINT, 1, 1, Sint, Identity),
        65 => ("A8_UNORM", F::A8_UNORM_KHR, 1, 1, Unorm, Identity),
        67 => (
            "R9G9B9E5_SHAREDEXP",
            F::E5B9G9R9_UFLOAT_PACK32,
            1,
            4,
            Float,
            Identity,
        ),
        70 => (
            "BC1_TYPELESS",
            F::BC1_RGBA_UNORM_BLOCK,
            4,
            8,
            Typeless,
            Identity,
        ),
        71 => ("BC1_UNORM", F::BC1_RGBA_UNORM_BLOCK, 4, 8, Unorm, Identity),
        72 => (
            "BC1_UNORM_SRGB",
            F::BC1_RGBA_SRGB_BLOCK,
            4,
            8,
            Srgb,
            Identity,
        ),
        73 => (
            "BC2_TYPELESS",
            F::BC2_UNORM_BLOCK,
            4,
            16,
            Typeless,
            Identity,
        ),
        74 => ("BC2_UNORM", F::BC2_UNORM_BLOCK, 4, 16, Unorm, Identity),
        75 => ("BC2_UNORM_SRGB", F::BC2_SRGB_BLOCK, 4, 16, Srgb, Identity),
        76 => (
            "BC3_TYPELESS",
            F::BC3_UNORM_BLOCK,
            4,
            16,
            Typeless,
            Identity,
        ),
        77 => ("BC3_UNORM", F::BC3_UNORM_BLOCK, 4, 16, Unorm, Identity),
        78 => ("BC3_UNORM_SRGB", F::BC3_SRGB_BLOCK, 4, 16, Srgb, Identity),
        79 => ("BC4_TYPELESS", F::BC4_UNORM_BLOCK, 4, 8, Typeless, Identity),
        80 => ("BC4_UNORM", F::BC4_UNORM_BLOCK, 4, 8, Unorm, Identity),
        81 => ("BC4_SNORM", F::BC4_SNORM_BLOCK, 4, 8, Snorm, Identity),
        82 => (
            "BC5_TYPELESS",
            F::BC5_UNORM_BLOCK,
            4,
            16,
            Typeless,
            Identity,
        ),
        83 => ("BC5_UNORM", F::BC5_UNORM_BLOCK, 4, 16, Unorm, Identity),
        84 => ("BC5_SNORM", F::BC5_SNORM_BLOCK, 4, 16, Snorm, Identity),
        85 => (
            "B5G6R5_UNORM",
            F::R5G6B5_UNORM_PACK16,
            1,
            2,
            Unorm,
            Identity,
        ),
        86 => (
            "B5G5R5A1_UNORM",
            F::A1R5G5B5_UNORM_PACK16,
            1,
            2,
            Unorm,
            Identity,
        ),
        87 => ("B8G8R8A8_UNORM", F::B8G8R8A8_UNORM, 1, 4, Unorm, Identity),
        88 => ("B8G8R8X8_UNORM", F::B8G8R8A8_UNORM, 1, 4, Unorm, OneAlpha),
        90 => (
            "B8G8R8A8_TYPELESS",
            F::B8G8R8A8_UNORM,
            1,
            4,
            Typeless,
            Identity,
        ),
        91 => (
            "B8G8R8A8_UNORM_SRGB",
            F::B8G8R8A8_SRGB,
            1,
            4,
            Srgb,
            Identity,
        ),
        92 => (
            "B8G8R8X8_TYPELESS",
            F::B8G8R8A8_UNORM,
            1,
            4,
            Typeless,
            OneAlpha,
        ),
        93 => (
            "B8G8R8X8_UNORM_SRGB",
            F::B8G8R8A8_SRGB,
            1,
            4,
            Srgb,
            OneAlpha,
        ),
        94 => (
            "BC6H_TYPELESS",
            F::BC6H_UFLOAT_BLOCK,
            4,
            16,
            Typeless,
            Identity,
        ),
        95 => ("BC6H_UF16", F::BC6H_UFLOAT_BLOCK, 4, 16, Float, Identity),
        96 => ("BC6H_SF16", F::BC6H_SFLOAT_BLOCK, 4, 16, Float, Identity),
        97 => (
            "BC7_TYPELESS",
            F::BC7_UNORM_BLOCK,
            4,
            16,
            Typeless,
            Identity,
        ),
        98 => ("BC7_UNORM", F::BC7_UNORM_BLOCK, 4, 16, Unorm, Identity),
        99 => ("BC7_UNORM_SRGB", F::BC7_SRGB_BLOCK, 4, 16, Srgb, Identity),
        115 => (
            "B4G4R4A4_UNORM",
            F::A4R4G4B4_UNORM_PACK16,
            1,
            2,
            Unorm,
            Identity,
        ),
        // The console's 16-bit depth with stencil and its plane views. The
        // D3D12 path never creates these (`larp-gpu` `resource::pc_format`
        // stands D24S8 in), and neither may this one: see `image::host_format`.
        118 => (
            "D16_UNORM_S8_UINT",
            F::D16_UNORM_S8_UINT,
            1,
            3,
            Depth,
            Identity,
        ),
        119 => (
            "R16_UNORM_X8_TYPELESS",
            F::D16_UNORM_S8_UINT,
            1,
            3,
            DepthPlane,
            Identity,
        ),
        120 => (
            "X16_TYPELESS_G8_UINT",
            F::D16_UNORM_S8_UINT,
            1,
            3,
            StencilPlane,
            StencilInGreen,
        ),
        191 => (
            "A4B4G4R4_UNORM",
            F::R4G4B4A4_UNORM_PACK16,
            1,
            2,
            Unorm,
            Identity,
        ),
        _ => return None,
    };
    Some(Info {
        dxgi,
        name,
        vk,
        block,
        bytes,
        kind,
        swizzle,
    })
}

/// The typeless format of a format's family (itself if it has none). The
/// same families as `larp-gpu` `resource::family`, plus the depth-plane
/// views, which D3D12 also puts in their typeless depth family.
pub fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 65),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// The members of a family (all formats whose [`family`] is `typeless`) that
/// Vulkan has.
pub fn members(typeless: u32) -> impl Iterator<Item = Info> {
    (1..=191u32)
        .filter(move |&f| f != typeless && family(f) == typeless)
        .filter_map(info)
}

/// The DXGI format with the same bits read as unsigned integers: what a
/// ClearUnorderedAccessViewUint writes through, and what a cast to raw
/// bits uses. Packed formats get the single-channel integer of their size.
pub fn uint_twin(dxgi: u32) -> Option<u32> {
    let i = info(dxgi)?;
    if i.is_depth() || i.compressed() {
        return None;
    }
    if i.kind == Kind::Uint {
        return Some(dxgi);
    }
    Some(match family(dxgi) {
        1 => 3,
        5 => 7,
        9 => 12,
        15 => 17,
        23 => 25,
        27 => 30,
        33 => 36,
        39 => 42,
        48 => 50,
        53 => 57,
        60 => 62,
        // Packed formats with channels of unequal width: raw bits.
        26 | 67 | 90 | 92 => 42,
        85 | 86 | 115 | 191 => 57,
        _ => return None,
    })
}

/// Whether the format's channels in a [`uint_twin`] view line up with its
/// own channels (so a UINT clear's channel `i` is channel `i` of the twin),
/// as opposed to a packed format whose channels must be packed on the CPU.
pub fn twin_is_per_channel(dxgi: u32) -> bool {
    !matches!(family(dxgi), 26 | 67 | 85 | 86 | 90 | 92 | 115 | 191)
}

/// Bits per channel, in DXGI (red, green, blue, alpha) order; 0 for an
/// absent channel. Used to pack and mask UINT clears exactly.
pub fn channel_bits(dxgi: u32) -> Option<[u32; 4]> {
    Some(match family(dxgi) {
        1 => [32, 32, 32, 32],
        5 => [32, 32, 32, 0],
        9 => [16, 16, 16, 16],
        15 => [32, 32, 0, 0],
        23 => [10, 10, 10, 2],
        26 => [11, 11, 10, 0],
        27 | 90 => [8, 8, 8, 8],
        92 => [8, 8, 8, 0],
        33 => [16, 16, 0, 0],
        39 => [32, 0, 0, 0],
        48 => [8, 8, 0, 0],
        53 => [16, 0, 0, 0],
        60 => [8, 0, 0, 0],
        85 => [5, 6, 5, 0],
        86 => [5, 5, 5, 1],
        115 | 191 => [4, 4, 4, 4],
        _ => return None,
    })
}

/// Bit offset of each channel (red, green, blue, alpha) in a packed texel,
/// for the packed formats whose UINT clear is packed on the CPU.
pub fn packed_offsets(dxgi: u32) -> Option<[u32; 4]> {
    Some(match family(dxgi) {
        // R11G11B10: R 0..11, G 11..22, B 22..32.
        26 => [0, 11, 22, 32],
        // B8G8R8A8 / B8G8R8X8: B 0..8, G 8..16, R 16..24, A 24..32.
        90 | 92 => [16, 8, 0, 24],
        // B5G6R5: B 0..5, G 5..11, R 11..16.
        85 => [11, 5, 0, 16],
        // B5G5R5A1: B 0..5, G 5..10, R 10..15, A 15.
        86 => [10, 5, 0, 15],
        // B4G4R4A4: B 0..4, G 4..8, R 8..12, A 12..16.
        115 => [8, 4, 0, 12],
        // A4B4G4R4 (DXGI order from bit 0: A, B, G, R).
        191 => [12, 8, 4, 0],
        _ => return None,
    })
}
