//! Host images: the title's D3D12 texture description as a Vulkan image.
//!
//! The decisions follow the D3D12 path in `larp-gpu` one for one, so both
//! backends hold the same bits:
//! - the console's own formats become the host's (`resource::pc_format`:
//!   16-bit depth with stencil becomes D24S8), see [`host_format`];
//! - formats the host can neither render to nor write get a stand-in
//!   (`resource::target_format`: B5G5R5A1 and B4G4R4A4 as RGBA8,
//!   R9G9B9E5 as RGBA16F), see [`stand_in`];
//! - typeless and castable textures (`formatviews`: R32_UINT written, read as
//!   R9G9B9E5) become MUTABLE_FORMAT images with an explicit format list, and
//!   EXTENDED_USAGE where the image's own format lacks a usage a view has.

use ash::vk;

use crate::table::{self, Info, Kind};

/// D3D12_RESOURCE_FLAGS bits the plan reads.
pub mod flags {
    pub const RENDER_TARGET: u32 = 0x1;
    pub const DEPTH_STENCIL: u32 = 0x2;
    pub const UNORDERED_ACCESS: u32 = 0x4;
    pub const DENY_SHADER_RESOURCE: u32 = 0x8;
}

/// The format a title format has on the host (`larp-gpu` `resource::pc_format`):
/// the console's 16-bit depth with 8-bit stencil and its plane views have no
/// PC format and the 24-bit ones stand in. Vulkan has D16_UNORM_S8_UINT, but
/// using it would make Vulkan's depth differ from the D3D12 path's.
pub fn host_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The stand-in for a format the host GPU can't render to or write
/// (`larp-gpu` `resource::target_format`, same pairs): B5G5R5A1 (86) and
/// B4G4R4A4 (115) as R8G8B8A8_UNORM (28), and R9G9B9E5 (67) as
/// R16G16B16A16_FLOAT (10).
pub const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];

/// The stand-in for `format`, if the format has one and the device can't
/// both render to and write it (D3D12's RENDER_TARGET + TYPED_UNORDERED_ACCESS
/// check, as COLOR_ATTACHMENT + STORAGE_IMAGE). `features` gives the
/// optimal-tiling features of a Vulkan format.
pub fn stand_in(
    format: u32,
    features: &dyn Fn(vk::Format) -> vk::FormatFeatureFlags,
) -> Option<u32> {
    let &(_, to) = STAND_INS.iter().find(|&&(f, _)| f == format)?;
    let vk = table::info(format)?.vk;
    let both = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::STORAGE_IMAGE;
    (!features(vk).contains(both)).then_some(to)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    D1,
    D2,
    D3,
}

/// What larp asks for: the title texture after `host_format` / `target_format`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageAsk<'a> {
    pub format: u32,
    pub dim: Dim,
    /// A 2D texture the title views as a cube (D3D12 needs nothing; Vulkan
    /// needs CUBE_COMPATIBLE only for cube views, which larp-spirv never makes:
    /// kept for RTVs and the layer's own passes).
    pub cube: bool,
    pub width: u32,
    pub height: u32,
    pub depth_or_layers: u32,
    pub mips: u32,
    pub samples: u32,
    /// D3D12_RESOURCE_FLAGS.
    pub flags: u32,
    /// Other formats views will have (the title's castable list in host
    /// formats, `formatviews::casts_for`).
    pub casts: &'a [u32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub format: vk::Format,
    /// The DXGI format the image is made in (a typed member for a typeless ask).
    pub dxgi: u32,
    pub image_type: vk::ImageType,
    pub flags: vk::ImageCreateFlags,
    pub usage: vk::ImageUsageFlags,
    /// VkImageFormatListCreateInfo (empty: not mutable).
    pub view_formats: Vec<vk::Format>,
    pub extent: vk::Extent3D,
    pub layers: u32,
    pub mips: u32,
    pub samples: vk::SampleCountFlags,
}

impl ImagePlan {
    /// The create info, with `list` (which must outlive it) chained when the
    /// image is mutable.
    pub fn create_info<'a>(
        &'a self,
        list: &'a mut vk::ImageFormatListCreateInfo<'a>,
    ) -> vk::ImageCreateInfo<'a> {
        let info = vk::ImageCreateInfo::default()
            .flags(self.flags)
            .image_type(self.image_type)
            .format(self.format)
            .extent(self.extent)
            .mip_levels(self.mips)
            .array_layers(self.layers)
            .samples(self.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(self.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if self.view_formats.is_empty() {
            info
        } else {
            *list = vk::ImageFormatListCreateInfo::default().view_formats(&self.view_formats);
            info.push_next(list)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// Vulkan has no format with the DXGI layout.
    NoFormat(u32),
    /// A cast Vulkan can't make (different texel sizes, depth to colour).
    Incompatible { image: u32, view: u32 },
    /// No format in the list supports a usage the texture needs.
    Unsupported {
        format: u32,
        usage: vk::ImageUsageFlags,
    },
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for PlanError {}

/// The typed depth format a typeless depth family is made in when the
/// texture is a depth target (`larp-gpu` `resource::DEPTH_FORMATS`).
pub fn depth_of(typeless: u32) -> Option<u32> {
    match typeless {
        19 => Some(20),
        39 => Some(40),
        44 => Some(45),
        53 => Some(55),
        _ => None,
    }
}

fn needs(usage: vk::ImageUsageFlags) -> vk::FormatFeatureFlags {
    let mut f = vk::FormatFeatureFlags::empty();
    let pairs = [
        (
            vk::ImageUsageFlags::SAMPLED,
            vk::FormatFeatureFlags::SAMPLED_IMAGE,
        ),
        (
            vk::ImageUsageFlags::STORAGE,
            vk::FormatFeatureFlags::STORAGE_IMAGE,
        ),
        (
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::FormatFeatureFlags::COLOR_ATTACHMENT,
        ),
        (
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
        ),
        (
            vk::ImageUsageFlags::TRANSFER_SRC,
            vk::FormatFeatureFlags::TRANSFER_SRC,
        ),
        (
            vk::ImageUsageFlags::TRANSFER_DST,
            vk::FormatFeatureFlags::TRANSFER_DST,
        ),
    ];
    for (u, feat) in pairs {
        if usage.contains(u) {
            f |= feat;
        }
    }
    f
}

const USAGES: [vk::ImageUsageFlags; 6] = [
    vk::ImageUsageFlags::SAMPLED,
    vk::ImageUsageFlags::STORAGE,
    vk::ImageUsageFlags::COLOR_ATTACHMENT,
    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    vk::ImageUsageFlags::TRANSFER_SRC,
    vk::ImageUsageFlags::TRANSFER_DST,
];

/// Whether a view of `view` can be made of an image of `image` (same texel
/// block bytes and shape, neither a depth format unless both are the same).
fn compatible(image: &Info, view: &Info) -> bool {
    if image.is_depth() || view.is_depth() {
        return image.vk == view.vk;
    }
    image.bytes == view.bytes && image.block == view.block
}

/// Plans the Vulkan image for a title texture.
pub fn plan(
    ask: &ImageAsk<'_>,
    features: &dyn Fn(vk::Format) -> vk::FormatFeatureFlags,
) -> Result<ImagePlan, PlanError> {
    let asked = table::info(ask.format).ok_or(PlanError::NoFormat(ask.format))?;
    let depth_target = ask.flags & flags::DEPTH_STENCIL != 0;
    let dxgi = match (asked.kind, depth_target) {
        (Kind::Typeless, true) => depth_of(ask.format).unwrap_or(ask.format),
        _ => ask.format,
    };
    let own = table::info(dxgi).ok_or(PlanError::NoFormat(dxgi))?;

    let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    // A UAV is also fetched through the sampled arrays (larp-spirv lowers
    // every image_load to them), so it is sampled even if the title denies it.
    if ask.flags & flags::DENY_SHADER_RESOURCE == 0 || ask.flags & flags::UNORDERED_ACCESS != 0 {
        usage |= vk::ImageUsageFlags::SAMPLED;
    }
    if ask.flags & flags::UNORDERED_ACCESS != 0 {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    if ask.flags & flags::RENDER_TARGET != 0 {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if depth_target {
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }

    // The formats views will have.
    let mut list: Vec<Info> = vec![own];
    let add = |i: Info, list: &mut Vec<Info>| {
        if !list.iter().any(|l| l.vk == i.vk) {
            list.push(i);
        }
    };
    if !own.is_depth() {
        if asked.kind == Kind::Typeless {
            for m in table::members(ask.format) {
                if !m.is_depth() {
                    add(m, &mut list);
                }
            }
        }
        for &c in ask.casts {
            let c = host_format(c);
            let i = table::info(c).ok_or(PlanError::NoFormat(c))?;
            if !compatible(&own, &i) {
                return Err(PlanError::Incompatible {
                    image: dxgi,
                    view: c,
                });
            }
            add(i, &mut list);
        }
        // ClearUnorderedAccessViewUint writes raw bits through the UINT twin.
        if ask.flags & flags::UNORDERED_ACCESS != 0
            && own.kind != Kind::Uint
            && let Some(t) = table::uint_twin(dxgi).and_then(table::info)
        {
            add(t, &mut list);
        }
    }

    // UAV clears (`crate::clear`) render through an attachment view of the
    // clear format, which works in GENERAL and with rects: a UAV image is
    // also an attachment when its own format or its UINT twin can be one.
    if ask.flags & flags::UNORDERED_ACCESS != 0
        && ask.samples <= 1
        && list
            .iter()
            .any(|i| features(i.vk).contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT))
    {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    let mut flags = vk::ImageCreateFlags::empty();
    if list.len() > 1 {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
    }
    // A usage the image's own format lacks but a view format has: the image
    // may have it only with EXTENDED_USAGE, and each view then names the
    // usages it has (VkImageViewUsageCreateInfo, `crate::view`).
    let own_features = features(own.vk);
    for u in USAGES {
        if !usage.contains(u) {
            continue;
        }
        let need = needs(u);
        if own_features.contains(need) {
            continue;
        }
        if list.iter().skip(1).any(|i| features(i.vk).contains(need)) {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        } else {
            return Err(PlanError::Unsupported {
                format: dxgi,
                usage: u,
            });
        }
    }
    if ask.cube {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if ask.dim == Dim::D3 && ask.flags & (flags::RENDER_TARGET | flags::UNORDERED_ACCESS) != 0 {
        // RTVs of a volume's slices are 2D-array views on Vulkan.
        flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }

    let (image_type, extent, layers) = match ask.dim {
        Dim::D1 => (
            vk::ImageType::TYPE_1D,
            vk::Extent3D {
                width: ask.width,
                height: 1,
                depth: 1,
            },
            ask.depth_or_layers.max(1),
        ),
        Dim::D2 => (
            vk::ImageType::TYPE_2D,
            vk::Extent3D {
                width: ask.width,
                height: ask.height,
                depth: 1,
            },
            ask.depth_or_layers.max(1),
        ),
        Dim::D3 => (
            vk::ImageType::TYPE_3D,
            vk::Extent3D {
                width: ask.width,
                height: ask.height,
                depth: ask.depth_or_layers.max(1),
            },
            1,
        ),
    };
    let mips = if ask.mips == 0 {
        32 - ask
            .width
            .max(ask.height)
            .max(if ask.dim == Dim::D3 {
                ask.depth_or_layers
            } else {
                1
            })
            .max(1)
            .leading_zeros()
    } else {
        ask.mips
    };
    let samples = vk::SampleCountFlags::from_raw(ask.samples.max(1));
    let view_formats = if flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT) {
        list.iter().map(|i| i.vk).collect()
    } else {
        Vec::new()
    };
    Ok(ImagePlan {
        format: own.vk,
        dxgi,
        image_type,
        flags,
        usage,
        view_formats,
        extent,
        layers,
        mips,
        samples,
    })
}
