//! Views: a title SRV/UAV/RTV/DSV as the Vulkan image views it needs, and for
//! shader views, the descriptor-buffer arrays each must be written into
//! (V1-abi.md §3a/§6: one array per image shape and kind, all indexed by the
//! title slot; larp-spirv picks the array from the instruction's dim, so a 2D
//! view is also written as a one-layer 2D array, a cube as a 6n-layer 2D
//! array, and a UAV into the sampled arrays as well as the storage ones).

use ash::vk;

use crate::table::{self, Info, Kind, Num, Swizzle};

/// larp-spirv's image array classes (`larp-spirv` `image::Class`): the binding
/// of an array is its class plus 16 (unsigned) or 32 (signed integer views).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    Sampled2d = 0,
    Sampled2dArray = 1,
    Sampled3d = 2,
    Storage2d = 3,
    Storage2dArray = 4,
    Storage3d = 5,
    Sampled1d = 6,
    Sampled1dArray = 7,
    Storage1d = 8,
    Storage1dArray = 9,
}

impl Class {
    pub fn binding(self, num: Num) -> u32 {
        self as u32 + 16 * num as u32
    }
    pub fn storage(self) -> bool {
        matches!(
            self,
            Class::Storage2d
                | Class::Storage2dArray
                | Class::Storage3d
                | Class::Storage1d
                | Class::Storage1dArray
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewKind {
    Srv,
    Uav,
    Rtv,
    Dsv,
}

/// D3D12's view dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    D1,
    D1Array,
    D2,
    D2Array,
    D2Ms,
    D2MsArray,
    D3,
    Cube,
    CubeArray,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewAsk {
    /// The host format of the resource (the image's DXGI format, `ImagePlan::dxgi`).
    pub resource: u32,
    /// The view's DXGI format; 0 for the resource's own.
    pub format: u32,
    pub kind: ViewKind,
    pub shape: Shape,
    pub mip: u32,
    /// Mips from `mip` (1 for UAV/RTV/DSV).
    pub mips: u32,
    /// First layer (first W slice for an RTV/UAV of a volume).
    pub layer: u32,
    /// Layers (cubes: cubes, not faces).
    pub layers: u32,
}

/// One Vulkan image view, and the descriptor array it goes into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageView {
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub swizzle: Swizzle,
    /// VkImageViewUsageCreateInfo: only what this view is used for, so a view
    /// format lacking another of the image's usages is legal.
    pub usage: vk::ImageUsageFlags,
    pub mip: u32,
    pub mips: u32,
    pub layer: u32,
    pub layers: u32,
    /// Descriptor-buffer binding (class + numeric offset); `None` for
    /// attachments, and for shader views larp-spirv has no array for (MSAA).
    pub binding: Option<u32>,
}

impl ImageView {
    pub fn range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.aspect,
            base_mip_level: self.mip,
            level_count: self.mips,
            base_array_layer: self.layer,
            layer_count: self.layers,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViewError {
    NoFormat(u32),
    /// The view format can't view the resource (a depth plane of a colour
    /// texture, a colour format of a depth texture, different texel sizes).
    Mismatch {
        resource: u32,
        view: u32,
    },
}

/// The view format as Vulkan has it, with its aspect: a view of a depth
/// resource names the image's own depth format and picks the plane by aspect.
fn view_format(
    resource: &Info,
    view: &Info,
) -> Result<(vk::Format, vk::ImageAspectFlags, Swizzle, Num), ViewError> {
    let mismatch = || ViewError::Mismatch {
        resource: resource.dxgi,
        view: view.dxgi,
    };
    if resource.is_depth() {
        // Which planes this resource has, and which the view format names.
        let r = table::family(resource.dxgi);
        let v = table::family(view.dxgi);
        if r != v {
            return Err(mismatch());
        }
        return Ok(match view.kind {
            Kind::StencilPlane => {
                if !resource.aspects().contains(vk::ImageAspectFlags::STENCIL) {
                    return Err(mismatch());
                }
                (
                    resource.vk,
                    vk::ImageAspectFlags::STENCIL,
                    Swizzle::StencilInGreen,
                    Num::Uint,
                )
            }
            // R32_FLOAT of D32, R16_UNORM of D16, R24_UNORM_X8 / R32_FLOAT_X8X24
            // planes, and the depth format itself.
            Kind::DepthPlane | Kind::Depth | Kind::Float | Kind::Unorm => (
                resource.vk,
                vk::ImageAspectFlags::DEPTH,
                Swizzle::Identity,
                Num::Float,
            ),
            _ => return Err(mismatch()),
        });
    }
    if view.is_depth() || view.bytes != resource.bytes || view.block != resource.block {
        return Err(mismatch());
    }
    Ok((
        view.vk,
        vk::ImageAspectFlags::COLOR,
        view.swizzle,
        view.num(),
    ))
}

/// The Vulkan views (one per descriptor array, or the one attachment view)
/// for a title view.
pub fn plan(ask: &ViewAsk) -> Result<Vec<ImageView>, ViewError> {
    let resource = table::info(ask.resource).ok_or(ViewError::NoFormat(ask.resource))?;
    let fmt = if ask.format == 0 {
        ask.resource
    } else {
        crate::image::host_format(ask.format)
    };
    let view = table::info(fmt).ok_or(ViewError::NoFormat(fmt))?;
    let (format, aspect, swizzle, num) = view_format(&resource, &view)?;
    let one = |view_type, usage, layer, layers, binding| ImageView {
        view_type,
        format,
        aspect,
        swizzle,
        usage,
        mip: ask.mip,
        mips: ask.mips.max(1),
        layer,
        layers,
        binding,
    };
    use vk::ImageViewType as T;
    let (l, n) = (ask.layer, ask.layers.max(1));
    let sampled = vk::ImageUsageFlags::SAMPLED;
    let storage = vk::ImageUsageFlags::STORAGE;
    match ask.kind {
        ViewKind::Rtv | ViewKind::Dsv => {
            let usage = if ask.kind == ViewKind::Rtv {
                vk::ImageUsageFlags::COLOR_ATTACHMENT
            } else {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            };
            // A DSV names the whole depth(-stencil) format; both planes.
            let aspect = if ask.kind == ViewKind::Dsv {
                resource.aspects()
            } else {
                aspect
            };
            let vt = match ask.shape {
                Shape::D1 => T::TYPE_1D,
                Shape::D1Array => T::TYPE_1D_ARRAY,
                Shape::D2 | Shape::D2Ms => T::TYPE_2D,
                // Volume slices too (the image is 2D_ARRAY_COMPATIBLE).
                _ => T::TYPE_2D_ARRAY,
            };
            let mut v = one(vt, usage, l, n, None);
            v.aspect = aspect;
            v.swizzle = Swizzle::Identity;
            v.mips = 1;
            Ok(vec![v])
        }
        ViewKind::Srv | ViewKind::Uav => {
            let b = |c: Class| Some(c.binding(num));
            let mut out = Vec::new();
            // The sampled arrays (every shader view, UAVs included).
            match ask.shape {
                Shape::D1 => {
                    out.push(one(T::TYPE_1D, sampled, l, 1, b(Class::Sampled1d)));
                    out.push(one(
                        T::TYPE_1D_ARRAY,
                        sampled,
                        l,
                        1,
                        b(Class::Sampled1dArray),
                    ));
                }
                Shape::D1Array => {
                    if n == 1 {
                        out.push(one(T::TYPE_1D, sampled, l, 1, b(Class::Sampled1d)));
                    }
                    out.push(one(
                        T::TYPE_1D_ARRAY,
                        sampled,
                        l,
                        n,
                        b(Class::Sampled1dArray),
                    ));
                }
                Shape::D2 => {
                    out.push(one(T::TYPE_2D, sampled, l, 1, b(Class::Sampled2d)));
                    out.push(one(
                        T::TYPE_2D_ARRAY,
                        sampled,
                        l,
                        1,
                        b(Class::Sampled2dArray),
                    ));
                }
                Shape::D2Array => {
                    if n == 1 {
                        out.push(one(T::TYPE_2D, sampled, l, 1, b(Class::Sampled2d)));
                    }
                    out.push(one(
                        T::TYPE_2D_ARRAY,
                        sampled,
                        l,
                        n,
                        b(Class::Sampled2dArray),
                    ));
                }
                Shape::Cube | Shape::CubeArray => {
                    out.push(one(
                        T::TYPE_2D_ARRAY,
                        sampled,
                        l * 6,
                        n * 6,
                        b(Class::Sampled2dArray),
                    ));
                }
                Shape::D3 => out.push(one(T::TYPE_3D, sampled, 0, 1, b(Class::Sampled3d))),
                Shape::D2Ms | Shape::D2MsArray => {
                    let vt = if ask.shape == Shape::D2Ms {
                        T::TYPE_2D
                    } else {
                        T::TYPE_2D_ARRAY
                    };
                    out.push(one(vt, sampled, l, n, None));
                }
            }
            if ask.kind == ViewKind::Uav {
                for v in &mut out {
                    v.mips = 1;
                }
                match ask.shape {
                    Shape::D1 => out.push(one(T::TYPE_1D, storage, l, 1, b(Class::Storage1d))),
                    Shape::D1Array => out.push(one(
                        T::TYPE_1D_ARRAY,
                        storage,
                        l,
                        n,
                        b(Class::Storage1dArray),
                    )),
                    Shape::D2 => {
                        out.push(one(T::TYPE_2D, storage, l, 1, b(Class::Storage2d)));
                        out.push(one(
                            T::TYPE_2D_ARRAY,
                            storage,
                            l,
                            1,
                            b(Class::Storage2dArray),
                        ));
                    }
                    Shape::D2Array => {
                        if n == 1 {
                            out.push(one(T::TYPE_2D, storage, l, 1, b(Class::Storage2d)));
                        }
                        out.push(one(
                            T::TYPE_2D_ARRAY,
                            storage,
                            l,
                            n,
                            b(Class::Storage2dArray),
                        ));
                    }
                    // A UAV of a volume's W slices: the whole volume (D3D12's
                    // FirstWSlice/WSize are a bound larp-spirv does not apply).
                    Shape::D3 => out.push(one(T::TYPE_3D, storage, 0, 1, b(Class::Storage3d))),
                    _ => {}
                }
                // Storage views take no swizzle (B8G8R8X8's alpha is written as is).
                for v in out.iter_mut().filter(|v| v.usage == storage) {
                    v.swizzle = Swizzle::Identity;
                }
            }
            Ok(out)
        }
    }
}
